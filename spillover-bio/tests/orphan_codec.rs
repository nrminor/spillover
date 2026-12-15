//! Exercise tagged orphan-tolerant temporary runs.

use std::{
    cell::{Cell, RefCell},
    cmp::Ordering,
    io::{self, Read, Write},
    rc::Rc,
    sync::atomic::{AtomicBool, AtomicUsize, Ordering as AtomicOrdering},
};

use dryice::{DryIceError, RecordKey};
use get_size2::GetSize;
use spillover::{
    codec::{
        Codec, CodecCursor, CodecWriter, EncodeKeyedRun, EncodeRun, KeyedCodec, KeyedCodecCursor,
        KeyedCodecWriter, TakeOwned,
    },
    key::{DeriveKey, Keyed, KeyedOrder},
};
use spillover_bio::{
    codec::{DryIceCodec, OrphanPairCodec, OrphanPairCodecError},
    key::PackedSequenceKey,
    record::{ReadPair, SeqRecord},
};

fn unit_run<C: EncodeRun<Unit>>(codec: &C, units: &[Unit]) -> Result<Vec<u8>, C::Error> {
    let mut bytes = Vec::new();
    let mut writer = codec.writer(&mut bytes);
    for item in units {
        writer.write(item)?;
    }
    writer.finish()?;
    Ok(bytes)
}

#[test]
fn ordinary_mixed_units_round_trip_across_one_record_blocks() {
    for block in [1, 2, 3] {
        let codec = OrphanPairCodec::new(DryIceCodec::new().with_block_records(block));
        let units = [
            unit("pair-first", true).expect("pair"),
            unit("single", false).expect("single"),
            unit("pair-second", true).expect("pair"),
            unit("last", false).expect("single"),
        ];
        let bytes = unit_run(&codec, &units).expect("write units");
        let mut cursor = codec.cursor(bytes.as_slice()).expect("cursor");
        assert!(cursor.take_owned().expect("before").is_none());
        for item in units {
            assert!(cursor.advance().expect("advance"));
            assert_eq!(cursor.take_owned().expect("take"), Some(item));
            assert!(cursor.take_owned().expect("repeat").is_none());
        }
        assert!(!cursor.advance().expect("end"));
        assert!(cursor.take_owned().expect("after end").is_none());
        assert!(!cursor.advance().expect("fused"));
    }
}

#[test]
fn singleton_transfer_leaves_the_second_buffer_for_the_next_pair() {
    let codec = DryIceCodec::new().with_block_records(1).orphan_pairs();
    let large = SeqRecord::new([b'x'; 4096], b"GG", b"##");
    let first = SeqRecord::new(b"first", b"A", b"!");
    let pair = ReadPair::from_optional_mates(Some(first), Some(large)).expect("pair");
    let single = unit("single", false).expect("singleton");
    let last = unit("last", true).expect("pair");

    let units = [pair, single, last];
    let bytes = unit_run(&codec, &units).expect("write units");

    let mate_storage = |item: &Unit| {
        let mate = item.r2().as_ref().expect("second mate");
        (mate.name().as_ptr(), mate.get_heap_size())
    };
    let mut cursor = codec.cursor(bytes.as_slice()).expect("open");
    assert!(cursor.advance().expect("pair"));
    let initial = cursor
        .with_current(mate_storage)
        .expect("visit")
        .expect("pair");
    assert!(cursor.advance().expect("singleton"));
    assert_eq!(cursor.take_owned().expect("take").as_ref(), Some(&units[1]));
    assert!(cursor.advance().expect("next pair"));
    assert_eq!(
        cursor.with_current(mate_storage).expect("visit"),
        Some(initial)
    );
    assert_eq!(cursor.take_owned().expect("take").as_ref(), Some(&units[2]));
}

#[derive(Clone)]
struct Supplied<K>(K);

impl<K: Ord + Clone> KeyedOrder for Supplied<K> {
    type StoredKey = K;
    fn compare_keys(&self, left: &K, right: &K) -> Ordering {
        left.cmp(right)
    }
}

impl<I, K: Ord + Clone> DeriveKey<I> for Supplied<K> {
    fn derive_key(&self, _: &I) -> K {
        self.0.clone()
    }
}

type Unit = ReadPair<SeqRecord, Option<SeqRecord>>;
type LogicalKey = PackedSequenceKey<38>;

fn unit(name: &str, has_mate: bool) -> Option<Unit> {
    let first = SeqRecord::new(name, "A", "!");
    let second = has_mate.then(|| SeqRecord::new("mate", "C", "#"));
    ReadPair::from_optional_mates(Some(first), second)
}

#[test]
fn keyed_mixed_units_preserve_supplied_keys_without_derivation() {
    for block in [1, 2, 3] {
        let codec = OrphanPairCodec::new(
            DryIceCodec::new()
                .with_block_records(block)
                .with_record_key::<LogicalKey>(),
        );
        let first = SeqRecord::new("longer read/1", "AACG", "####");
        let second = SeqRecord::new("longer read/2", "CC", "!!");
        let units = [
            ReadPair::from_optional_mates(Some(first), Some(second)).expect("pair"),
            unit("single", false).expect("leading read"),
            unit("pair-second", true).expect("leading read"),
            unit("last", false).expect("leading read"),
        ];
        let keys = [
            PackedSequenceKey([7; 38]),
            PackedSequenceKey([19; 38]),
            PackedSequenceKey([31; 38]),
            PackedSequenceKey([42; 38]),
        ];
        let mut bytes = Vec::new();
        let mut writer = EncodeKeyedRun::<Unit>::keyed_writer(&codec, &mut bytes);
        for (item, key) in units.iter().zip(keys) {
            let entry = Keyed::derive(item, &Supplied(key));
            writer.write_keyed(entry.borrowed()).expect("write");
        }
        KeyedCodecWriter::<Unit, LogicalKey>::finish(writer).expect("finish");

        let mut borrowed = codec.keyed_cursor(bytes.as_slice()).expect("open");
        let mut initial = None;
        for (item, key) in units.iter().zip(keys) {
            assert!(borrowed.advance().expect("advance borrowed"));
            assert_eq!(borrowed.current_key().expect("current key"), Some(key));
            let address = borrowed
                .with_current(|read| {
                    assert_eq!(read, item);
                    read.r1().name().as_ptr()
                })
                .expect("visit")
                .expect("positioned");
            assert_eq!(address, *initial.get_or_insert(address));
        }
        assert!(!borrowed.advance().expect("end"));
        assert_eq!(borrowed.current_key().expect("no stale key"), None);

        let mut cursor = codec.keyed_cursor(bytes.as_slice()).expect("open");
        assert_eq!(cursor.take_owned().expect("before first"), None);
        for (item, key) in units.iter().zip(keys) {
            assert!(cursor.advance().expect("advance"));
            assert_eq!(cursor.current_key().expect("key"), Some(key));
            assert_eq!(
                cursor.with_current(Clone::clone).expect("visit").as_ref(),
                Some(item)
            );
            assert_eq!(cursor.take_owned().expect("take").as_ref(), Some(item));
            assert_eq!(cursor.take_owned().expect("repeat"), None);
            assert_eq!(cursor.current_key().expect("cleared key"), None);
            assert_eq!(cursor.with_current(|_| ()).expect("cleared item"), None);
        }
        assert!(!cursor.advance().expect("end"));
        assert_eq!(cursor.take_owned().expect("after end"), None);
        assert!(!cursor.advance().expect("fused"));
    }
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct PhysicalTag(u8);

impl RecordKey for PhysicalTag {
    const WIDTH: u16 = 1;
    const TYPE_TAG: [u8; 16] = *b"spill:frames:v01";
    fn encode_into(&self, output: &mut [u8]) {
        output.copy_from_slice(&[self.0]);
    }
    fn decode_from(bytes: &[u8]) -> Result<Self, DryIceError> {
        match bytes {
            [tag] => Ok(Self(*tag)),
            _ => Err(DryIceError::InvalidRecordKeyEncoding {
                message: "invalid test key",
            }),
        }
    }
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct PhysicalKey {
    tag: u8,
    key: LogicalKey,
}

impl RecordKey for PhysicalKey {
    const WIDTH: u16 = 39;
    const TYPE_TAG: [u8; 16] = [
        0x80, 0xda, 0x31, 0x05, 0x8e, 0x7d, 0xed, 0x78, 0x53, 0x6c, 0xd0, 0xd2, 0x09, 0x80, 0xcf,
        0x77,
    ];
    fn encode_into(&self, output: &mut [u8]) {
        let (frame, key) = output.split_at_mut(1);
        frame.copy_from_slice(&[self.tag]);
        self.key.encode_into(key);
    }
    fn decode_from(bytes: &[u8]) -> Result<Self, DryIceError> {
        if bytes.len() != usize::from(Self::WIDTH) {
            return Err(DryIceError::InvalidRecordKeyEncoding {
                message: "invalid test key",
            });
        }
        let (frame, key) = bytes.split_at(1);
        let [tag] = frame else {
            return Err(DryIceError::InvalidRecordKeyEncoding {
                message: "invalid frame",
            });
        };
        Ok(Self {
            tag: *tag,
            key: LogicalKey::decode_from(key)?,
        })
    }
}

fn physical_run<K: RecordKey + Clone>(keys: &[K]) -> Result<Vec<u8>, DryIceError> {
    let codec = DryIceCodec::new()
        .with_block_records(1)
        .with_record_key::<K>();
    let mut bytes = Vec::new();
    let mut writer = EncodeKeyedRun::<SeqRecord>::keyed_writer(&codec, &mut bytes);
    for key in keys {
        let record = SeqRecord::new("control-like", "A", "!");
        let entry = Keyed::derive(&record, &Supplied(key.clone()));
        writer.write_keyed(entry.borrowed())?;
    }
    KeyedCodecWriter::<SeqRecord, K>::finish(writer)?;
    Ok(bytes)
}

#[test]
fn malformed_ordinary_frames_are_terminal_and_never_published() {
    for tags in [vec![3], vec![2], vec![1], vec![1, 0], vec![1, 1]] {
        let keys: Vec<_> = tags.iter().copied().map(PhysicalTag).collect();
        let bytes = physical_run(&keys).expect("physical run");
        let codec = OrphanPairCodec::new(DryIceCodec::new());
        let mut cursor = codec.cursor(bytes.as_slice()).expect("open");
        assert!(cursor.take_owned().expect("before").is_none());
        let error = cursor.advance().expect_err("malformed");
        match tags.as_slice() {
            [3] => assert!(matches!(
                error,
                OrphanPairCodecError::DryIce(DryIceError::InvalidRecordKeyEncoding { .. })
            )),
            [1] => assert!(matches!(error, OrphanPairCodecError::TruncatedUnit)),
            _ => assert!(matches!(error, OrphanPairCodecError::UnexpectedFrame)),
        }
        assert_eq!(cursor.with_current(|_| ()).expect("visit"), None);
        assert!(cursor.take_owned().expect("take after failure").is_none());
        assert!(!cursor.advance().expect("fused"));
    }
}

#[test]
fn malformed_keyed_frames_and_mismatched_keys_are_terminal() {
    let key = PackedSequenceKey([4; 38]);
    let other = PackedSequenceKey([5; 38]);
    for (frames, mismatch) in [
        (vec![3], false),
        (vec![2], false),
        (vec![1], false),
        (vec![1, 0], false),
        (vec![1, 1], false),
        (vec![1, 2], true),
    ] {
        let keys: Vec<_> = frames
            .iter()
            .enumerate()
            .map(|(index, tag)| PhysicalKey {
                tag: *tag,
                key: if mismatch && index == 1 { other } else { key },
            })
            .collect();
        let bytes = physical_run(&keys).expect("physical run");
        let codec = OrphanPairCodec::new(DryIceCodec::new().with_record_key::<LogicalKey>());
        let mut cursor = codec.keyed_cursor(bytes.as_slice()).expect("open");
        let error = cursor.advance().expect_err("malformed");
        if mismatch {
            assert!(matches!(error, OrphanPairCodecError::MismatchedKeys));
        } else {
            match frames.as_slice() {
                [3] => assert!(matches!(
                    error,
                    OrphanPairCodecError::DryIce(DryIceError::InvalidRecordKeyEncoding { .. })
                )),
                [1] => assert!(matches!(error, OrphanPairCodecError::TruncatedUnit)),
                _ => assert!(matches!(error, OrphanPairCodecError::UnexpectedFrame)),
            }
        }
        assert_eq!(cursor.with_current(|_| ()).expect("visit"), None);
        assert_eq!(cursor.current_key().expect("key"), None);
        assert!(cursor.take_owned().expect("take").is_none());
        assert!(!cursor.advance().expect("fused"));
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct DifferentKey([u8; 38]);

impl RecordKey for DifferentKey {
    const WIDTH: u16 = 38;
    const TYPE_TAG: [u8; 16] = *b"other-key-tag-38";
    fn encode_into(&self, output: &mut [u8]) {
        output.copy_from_slice(&self.0);
    }
    fn decode_from(bytes: &[u8]) -> Result<Self, DryIceError> {
        let array = bytes
            .try_into()
            .map_err(|_| DryIceError::InvalidRecordKeyEncoding {
                message: "wrong key width",
            })?;
        Ok(Self(array))
    }
}

#[test]
fn logical_key_identity_mismatch_is_rejected_on_nonempty_run() {
    let source = OrphanPairCodec::new(DryIceCodec::new().with_record_key::<LogicalKey>());
    let target = OrphanPairCodec::new(DryIceCodec::new().with_record_key::<DifferentKey>());
    let item = unit("read", false).expect("leading read");
    let entry = Keyed::derive(&item, &Supplied(PackedSequenceKey([0; 38])));
    let mut bytes = Vec::new();
    let mut writer = EncodeKeyedRun::<Unit>::keyed_writer(&source, &mut bytes);
    writer.write_keyed(entry.borrowed()).expect("write");
    KeyedCodecWriter::<Unit, LogicalKey>::finish(writer).expect("finish");
    let mut cursor = target.keyed_cursor(bytes.as_slice()).expect("open");
    let result = cursor.advance();
    assert!(result.is_err());
    assert_eq!(cursor.current_key().expect("cleared"), None);
    assert!(!cursor.advance().expect("terminal"));
}

static WRITER_CLONES: AtomicUsize = AtomicUsize::new(0);

#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct CountingKey(u8);

impl Clone for CountingKey {
    fn clone(&self) -> Self {
        WRITER_CLONES.fetch_add(1, AtomicOrdering::SeqCst);
        Self(self.0)
    }
}

impl RecordKey for CountingKey {
    const WIDTH: u16 = 1;
    const TYPE_TAG: [u8; 16] = *b"counting-key-v01";
    fn encode_into(&self, output: &mut [u8]) {
        output.copy_from_slice(&[self.0]);
    }
    fn decode_from(bytes: &[u8]) -> Result<Self, DryIceError> {
        match bytes {
            [value] => Ok(Self(*value)),
            _ => Err(DryIceError::InvalidRecordKeyEncoding {
                message: "wrong key width",
            }),
        }
    }
}

#[test]
fn writer_clones_each_supplied_key_once_before_any_read() {
    let codec = OrphanPairCodec::new(DryIceCodec::new().with_record_key::<CountingKey>());
    let items = [
        unit("single", false).expect("leading read"),
        unit("pair", true).expect("leading read"),
    ];
    let entries: Vec<_> = items
        .iter()
        .map(|item| Keyed::derive(item, &Supplied(CountingKey(4))))
        .collect();
    let mut bytes = Vec::new();
    let mut writer = EncodeKeyedRun::<Unit>::keyed_writer(&codec, &mut bytes);
    WRITER_CLONES.store(0, AtomicOrdering::SeqCst);
    for entry in &entries {
        let before = WRITER_CLONES.load(AtomicOrdering::SeqCst);
        writer.write_keyed(entry.borrowed()).expect("write");
        let after = WRITER_CLONES.load(AtomicOrdering::SeqCst);
        assert_eq!(after.checked_sub(before), Some(1));
    }
    let before_finish = WRITER_CLONES.load(AtomicOrdering::SeqCst);
    KeyedCodecWriter::<Unit, CountingKey>::finish(writer).expect("finish");
    let after_finish = WRITER_CLONES.load(AtomicOrdering::SeqCst);
    assert_eq!(after_finish, before_finish);
}

#[test]
fn empty_runs_have_no_logical_records() {
    let ordinary = OrphanPairCodec::new(DryIceCodec::new());
    let mut bytes = Vec::new();
    let writer = EncodeRun::<Unit>::writer(&ordinary, &mut bytes);
    CodecWriter::<Unit>::finish(writer).expect("finish");
    let mut cursor = ordinary.cursor(bytes.as_slice()).expect("open");
    assert!(cursor.take_owned().expect("ready").is_none());
    assert!(!cursor.advance().expect("end"));
    assert!(cursor.take_owned().expect("ended").is_none());
    assert!(!cursor.advance().expect("fused"));
    let keyed = OrphanPairCodec::new(DryIceCodec::new().with_record_key::<LogicalKey>());
    let mut bytes = Vec::new();
    let writer = EncodeKeyedRun::<Unit>::keyed_writer(&keyed, &mut bytes);
    KeyedCodecWriter::<Unit, LogicalKey>::finish(writer).expect("finish");
    let mut cursor = keyed.keyed_cursor(bytes.as_slice()).expect("open");
    assert!(cursor.take_owned().expect("ready").is_none());
    assert!(!cursor.advance().expect("end"));
    assert!(cursor.take_owned().expect("ended").is_none());
    assert!(!cursor.advance().expect("fused"));
}

struct BoundaryReader<'a> {
    bytes: &'a [u8],
    position: usize,
    boundary: usize,
    calls: Rc<Cell<usize>>,
    require_drop: bool,
    observed: Rc<Cell<bool>>,
}

impl Read for BoundaryReader<'_> {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        self.calls.set(self.calls.get().saturating_add(1));
        if self.position >= self.boundary {
            self.observed.set(true);
            if self.require_drop && !DROPPED_KEY.load(AtomicOrdering::SeqCst) {
                return Err(io::Error::other("previous key was retained"));
            }
            return Err(io::Error::other("injected read failure"));
        }
        let remaining = self.boundary.saturating_sub(self.position);
        let count = output.len().min(remaining);
        let end = self.position.saturating_add(count);
        let source = self
            .bytes
            .get(self.position..end)
            .ok_or_else(|| io::Error::other("invalid input range"))?;
        let target = output
            .get_mut(..count)
            .ok_or_else(|| io::Error::other("invalid output range"))?;
        target.copy_from_slice(source);
        self.position = end;
        Ok(count)
    }
}

struct FailingWriter(Rc<Cell<bool>>);
impl Write for FailingWriter {
    fn write(&mut self, input: &[u8]) -> io::Result<usize> {
        if self.0.get() {
            Err(io::Error::other("injected write failure"))
        } else {
            Ok(input.len())
        }
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn buffered_finalization_write_failure_is_reported() {
    let codec = OrphanPairCodec::new(DryIceCodec::new());
    let armed = Rc::new(Cell::new(false));
    let mut writer = EncodeRun::<Unit>::writer(&codec, FailingWriter(Rc::clone(&armed)));
    writer
        .write(&unit("read", false).expect("leading read"))
        .expect("buffered write");
    armed.set(true);
    assert!(matches!(
        CodecWriter::<Unit>::finish(writer),
        Err(OrphanPairCodecError::DryIce(DryIceError::Io(_)))
    ));
}

#[test]
fn block_write_failure_is_reported() {
    let codec = OrphanPairCodec::new(DryIceCodec::new().with_block_records(1));
    let armed = Rc::new(Cell::new(false));
    let mut writer = EncodeRun::<Unit>::writer(&codec, FailingWriter(Rc::clone(&armed)));
    writer
        .write(&unit("first", false).expect("unit"))
        .expect("first");
    armed.set(true);
    let result = writer.write(&unit("second", true).expect("unit"));
    assert!(matches!(
        result,
        Err(OrphanPairCodecError::DryIce(DryIceError::Io(_)))
    ));
}

struct PrefixWriter {
    bytes: Rc<RefCell<Vec<u8>>>,
    limit: usize,
}

impl Write for PrefixWriter {
    fn write(&mut self, input: &[u8]) -> io::Result<usize> {
        let mut bytes = self.bytes.borrow_mut();
        let remaining = self.limit.saturating_sub(bytes.len());
        if remaining == 0 {
            return Err(io::Error::other("second frame write failed"));
        }
        let count = remaining.min(input.len());
        let prefix = input
            .get(..count)
            .ok_or_else(|| io::Error::other("invalid prefix"))?;
        bytes.extend_from_slice(prefix);
        Ok(count)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn ordinary_pair_second_frame_write_failure_preserves_error() {
    let expected = physical_run(&[PhysicalTag(1)]).expect("first-frame fixture");
    let captured = Rc::new(RefCell::new(Vec::new()));
    let destination = PrefixWriter {
        bytes: Rc::clone(&captured),
        limit: expected.len(),
    };
    let codec = OrphanPairCodec::new(DryIceCodec::new().with_block_records(1));
    let mut writer = EncodeRun::<Unit>::writer(&codec, destination);
    let first = SeqRecord::new("control-like", "A", "!");
    let second = SeqRecord::new("second", "C", "#");
    let pair = ReadPair::from_optional_mates(Some(first), Some(second)).expect("pair");
    let error = writer.write(&pair).expect_err("second frame fails");
    assert!(
        matches!(error, OrphanPairCodecError::DryIce(DryIceError::Io(ref inner)) if inner.to_string() == "second frame write failed")
    );
    assert_eq!(*captured.borrow(), expected);
    let bytes = captured.borrow();
    let physical = DryIceCodec::new().with_record_key::<PhysicalTag>();
    let mut cursor = physical
        .keyed_cursor(bytes.as_slice())
        .expect("open prefix");
    assert!(cursor.advance().expect("first frame"));
    assert_eq!(cursor.current_key().expect("tag").map(|tag| tag.0), Some(1));
    assert_eq!(
        cursor.take_owned().expect("take").expect("record"),
        *pair.r1()
    );
    assert!(!cursor.advance().expect("end"));
}

#[test]
fn keyed_pair_second_frame_write_failure_preserves_error() {
    let key = PackedSequenceKey([7; 38]);
    let first_key = PhysicalKey { tag: 1, key };
    let expected = physical_run(&[first_key]).expect("first-frame fixture");
    let captured = Rc::new(RefCell::new(Vec::new()));
    let destination = PrefixWriter {
        bytes: Rc::clone(&captured),
        limit: expected.len(),
    };
    let codec = OrphanPairCodec::new(
        DryIceCodec::new()
            .with_block_records(1)
            .with_record_key::<LogicalKey>(),
    );
    let mut writer = EncodeKeyedRun::<Unit>::keyed_writer(&codec, destination);
    let first = SeqRecord::new("control-like", "A", "!");
    let second = SeqRecord::new("second", "C", "#");
    let pair = ReadPair::from_optional_mates(Some(first), Some(second)).expect("pair");
    let entry = Keyed::derive(&pair, &Supplied(key));
    let error = writer
        .write_keyed(entry.borrowed())
        .expect_err("second frame fails");
    assert!(
        matches!(error, OrphanPairCodecError::DryIce(DryIceError::Io(ref inner)) if inner.to_string() == "second frame write failed")
    );
    assert_eq!(*captured.borrow(), expected);
    let bytes = captured.borrow();
    let physical = DryIceCodec::new().with_record_key::<PhysicalKey>();
    let mut cursor = physical
        .keyed_cursor(bytes.as_slice())
        .expect("open prefix");
    assert!(cursor.advance().expect("first frame"));
    let actual = cursor.current_key().expect("key").expect("positioned key");
    assert_eq!(actual.tag, 1);
    assert_eq!(actual.key, key);
    assert_eq!(
        cursor.take_owned().expect("take").expect("record"),
        *pair.r1()
    );
    assert!(!cursor.advance().expect("end"));
}

static DROPPED_KEY: AtomicBool = AtomicBool::new(false);

#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct DropKey(u8);

impl Clone for DropKey {
    fn clone(&self) -> Self {
        Self(self.0)
    }
}

impl Drop for DropKey {
    fn drop(&mut self) {
        DROPPED_KEY.store(true, AtomicOrdering::SeqCst);
    }
}

impl RecordKey for DropKey {
    const WIDTH: u16 = 1;
    const TYPE_TAG: [u8; 16] = *b"drop-key-test-v1";
    fn encode_into(&self, output: &mut [u8]) {
        output.copy_from_slice(&[self.0]);
    }
    fn decode_from(bytes: &[u8]) -> Result<Self, DryIceError> {
        match bytes {
            [value] => Ok(Self(*value)),
            _ => Err(DryIceError::InvalidRecordKeyEncoding {
                message: "wrong width",
            }),
        }
    }
}

fn drop_key_run(count: usize) -> Result<Vec<u8>, OrphanPairCodecError> {
    let codec = OrphanPairCodec::new(
        DryIceCodec::new()
            .with_block_records(1)
            .with_record_key::<DropKey>(),
    );
    let mut bytes = Vec::new();
    let mut writer = EncodeKeyedRun::<Unit>::keyed_writer(&codec, &mut bytes);
    for _ in 0..count {
        let item = unit("read", false).ok_or(OrphanPairCodecError::MissingCurrent)?;
        let entry = Keyed::derive(&item, &Supplied(DropKey(9)));
        writer.write_keyed(entry.borrowed())?;
    }
    KeyedCodecWriter::<Unit, DropKey>::finish(writer)?;
    Ok(bytes)
}

#[test]
fn prior_keyed_unit_is_dropped_before_next_failing_read() {
    let first_run = drop_key_run(1).expect("first run");
    let bytes = drop_key_run(2).expect("second run");
    let observed = Rc::new(Cell::new(false));
    let source = BoundaryReader {
        bytes: &bytes,
        position: 0,
        boundary: first_run.len(),
        calls: Rc::new(Cell::new(0)),
        require_drop: true,
        observed: Rc::clone(&observed),
    };
    let codec = OrphanPairCodec::new(DryIceCodec::new().with_record_key::<DropKey>());
    let mut cursor = codec.keyed_cursor(source).expect("open");
    assert!(cursor.advance().expect("first"));
    DROPPED_KEY.store(false, AtomicOrdering::SeqCst);
    let error = cursor.advance().expect_err("failure");
    match error {
        OrphanPairCodecError::DryIce(DryIceError::Io(error)) => {
            assert_eq!(error.to_string(), "injected read failure");
        }
        _ => panic!("expected injected read failure"),
    }
    assert!(observed.get());
    assert!(DROPPED_KEY.load(AtomicOrdering::SeqCst));
    assert!(cursor.take_owned().expect("terminal take").is_none());
    assert!(!cursor.advance().expect("fused"));
}

#[test]
fn ordinary_cursor_read_failure_clears_position_and_stays_terminal() {
    let first = physical_run(&[PhysicalTag(0)]).expect("physical run");
    let bytes = physical_run(&[PhysicalTag(0), PhysicalTag(0)]).expect("physical run");
    let observed = Rc::new(Cell::new(false));
    let source = BoundaryReader {
        bytes: &bytes,
        position: 0,
        boundary: first.len(),
        calls: Rc::new(Cell::new(0)),
        require_drop: false,
        observed: Rc::clone(&observed),
    };
    let codec = OrphanPairCodec::new(DryIceCodec::new());
    let mut cursor = codec.cursor(source).expect("open");
    assert!(cursor.take_owned().expect("before first").is_none());
    assert!(cursor.advance().expect("first"));
    assert!(cursor.advance().is_err());
    assert!(observed.get());
    assert_eq!(cursor.with_current(|_| ()).expect("cleared"), None);
    assert!(cursor.take_owned().expect("terminal take").is_none());
    assert!(!cursor.advance().expect("fused"));
}

#[test]
fn valid_frame_substitution_is_not_authenticated() {
    let physical = DryIceCodec::new().with_record_key::<PhysicalKey>();
    let mut bytes = Vec::new();
    let mut writer = EncodeKeyedRun::<SeqRecord>::keyed_writer(&physical, &mut bytes);
    for (name, frame) in [("original first", 1), ("substituted mate", 2)] {
        let record = SeqRecord::new(name, "A", "!");
        let physical_key = PhysicalKey {
            tag: frame,
            key: PackedSequenceKey([7; 38]),
        };
        let entry = Keyed::derive(&record, &Supplied(physical_key));
        writer
            .write_keyed(entry.borrowed())
            .expect("physical write");
    }
    KeyedCodecWriter::<SeqRecord, PhysicalKey>::finish(writer).expect("finish");
    let codec = OrphanPairCodec::new(DryIceCodec::new().with_record_key::<LogicalKey>());
    let mut cursor = codec.keyed_cursor(bytes.as_slice()).expect("open");
    assert!(cursor.advance().expect("pair"));
    assert_eq!(
        cursor.current_key().expect("key"),
        Some(PackedSequenceKey([7; 38]))
    );
    let item = cursor.take_owned().expect("take").expect("unit");
    assert_eq!(item.r1().name(), b"original first");
    assert_eq!(
        item.r2().as_ref().expect("mate").name(),
        b"substituted mate"
    );
    assert!(!cursor.advance().expect("end"));
}

#[test]
fn read_failure_during_declared_pair_is_terminal_for_both_cursor_modes() {
    let first = physical_run(&[PhysicalTag(1)]).expect("first frame");
    let bytes = physical_run(&[PhysicalTag(1), PhysicalTag(2)]).expect("pair frames");
    let calls = Rc::new(Cell::new(0));
    let source = BoundaryReader {
        bytes: &bytes,
        position: 0,
        boundary: first.len(),
        calls: Rc::clone(&calls),
        require_drop: false,
        observed: Rc::new(Cell::new(false)),
    };
    let codec = OrphanPairCodec::new(DryIceCodec::new());
    let mut cursor = codec.cursor(source).expect("open");
    assert!(matches!(
        cursor.advance(),
        Err(OrphanPairCodecError::DryIce(DryIceError::Io(_)))
    ));
    let reads = calls.get();
    assert!(cursor.take_owned().expect("take").is_none());
    assert!(!cursor.advance().expect("fused"));
    assert_eq!(calls.get(), reads);

    let first_key = PhysicalKey {
        tag: 1,
        key: PackedSequenceKey([8; 38]),
    };
    let second_key = PhysicalKey {
        tag: 2,
        key: PackedSequenceKey([8; 38]),
    };
    let first = physical_run(std::slice::from_ref(&first_key)).expect("first frame");
    let bytes = physical_run(&[first_key, second_key]).expect("pair frames");
    let calls = Rc::new(Cell::new(0));
    let source = BoundaryReader {
        bytes: &bytes,
        position: 0,
        boundary: first.len(),
        calls: Rc::clone(&calls),
        require_drop: false,
        observed: Rc::new(Cell::new(false)),
    };
    let codec = OrphanPairCodec::new(DryIceCodec::new().with_record_key::<LogicalKey>());
    let mut cursor = codec.keyed_cursor(source).expect("open");
    assert!(matches!(
        cursor.advance(),
        Err(OrphanPairCodecError::DryIce(DryIceError::Io(_)))
    ));
    let reads = calls.get();
    assert!(cursor.take_owned().expect("take").is_none());
    assert_eq!(cursor.current_key().expect("key"), None);
    assert!(!cursor.advance().expect("fused"));
    assert_eq!(calls.get(), reads);
}
