use std::{
    cell::Cell,
    io::{Read, Write},
};

use proptest::{prelude::*, test_runner::FileFailurePersistence};

use crate::{codec::DeriveKey, compare::Natural};

use super::*;

#[test]
fn fan_in_requires_at_least_two_runs() {
    assert_eq!(FanIn::new(0), None);
    assert_eq!(FanIn::new(1), None);
    assert_eq!(FanIn::new(2).map(FanIn::get), Some(2));
    assert_eq!(FanIn::new(usize::MAX).map(FanIn::get), Some(usize::MAX));
}

#[derive(Clone, Copy)]
enum TransportFailure {
    None,
    WriteAfter(usize),
    Flush,
}

struct DirectWriter<W: Write>(W);

impl<W: Write> CodecWriter<u64> for DirectWriter<W> {
    type Error = std::io::Error;

    fn write(&mut self, item: &u64) -> Result<(), Self::Error> {
        self.0.write_all(&item.to_le_bytes())
    }

    fn finish(self) -> Result<(), Self::Error> {
        Ok(())
    }
}

fn encode_test_run(destination: &mut impl Write) -> MergeResult<(), std::io::Error> {
    let mut writer = DirectWriter(destination);
    writer
        .write(&7)
        .and_then(|()| writer.finish())
        .map_err(MergeError::Codec)
}

struct ShortDestination {
    bytes: Vec<u8>,
    failure: TransportFailure,
}

impl Write for ShortDestination {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        if matches!(self.failure, TransportFailure::WriteAfter(limit) if self.bytes.len() >= limit)
        {
            return Err(std::io::Error::other("outer write failed"));
        }
        let accepted = bytes.len().min(3);
        self.bytes.extend_from_slice(&bytes[..accepted]);
        Ok(accepted)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        if matches!(self.failure, TransportFailure::Flush) {
            return Err(std::io::Error::other("outer flush failed"));
        }
        Ok(())
    }
}

#[test]
fn transport_completes_short_writes_and_classifies_outer_failures() {
    for failure in [
        TransportFailure::None,
        TransportFailure::WriteAfter(3),
        TransportFailure::Flush,
    ] {
        let (result, bytes) = {
            let mut destination = ShortDestination {
                bytes: Vec::new(),
                failure,
            };
            let result = write_and_flush_run(&mut destination, 64, encode_test_run);
            (result, destination.bytes)
        };

        match failure {
            TransportFailure::None => {
                result.expect("complete all short transport writes");
                assert_eq!(bytes, 7_u64.to_le_bytes(), "preserve every encoded byte");
            }
            TransportFailure::WriteAfter(_) | TransportFailure::Flush => {
                let expected = if matches!(failure, TransportFailure::WriteAfter(_)) {
                    "outer write failed"
                } else {
                    "outer flush failed"
                };
                assert!(
                    matches!(result, Err(MergeError::Io(error)) if error.to_string() == expected),
                    "outer transport failure must retain its I/O classification"
                );
            }
        }
    }
}

#[test]
fn transport_failure_during_encoding_remains_a_codec_error() {
    let mut destination = ShortDestination {
        bytes: Vec::new(),
        failure: TransportFailure::WriteAfter(0),
    };
    let result = write_and_flush_run(&mut destination, 0, encode_test_run);
    assert!(
        matches!(result, Err(MergeError::Codec(error)) if error.to_string() == "outer write failed"),
        "transport failure encountered by codec must remain a codec error"
    );
}

#[test]
fn temporary_file_creation_and_lazy_reopen_errors_are_io() {
    let directory = tempfile::tempdir().expect("create directory for temporary file failures");
    let missing = directory.path().join("missing");
    let config = MergeConfig {
        temp_dir: Some(missing),
        ..MergeConfig::default()
    };
    let merger = RunMerger::new(U64Codec, Natural, config);
    assert!(
        matches!(merger.spill_sorted([7_u64]), Err(MergeError::Io(error)) if error.kind() == std::io::ErrorKind::NotFound),
        "missing temporary directory must fail during creation"
    );

    let config = MergeConfig {
        temp_dir: Some(directory.path().to_path_buf()),
        ..MergeConfig::default()
    };
    let merger = RunMerger::new(U64Codec, Natural, config);
    let run = merger
        .spill_sorted([7_u64])
        .expect("create run for reopen failure");
    std::fs::remove_file(&run.path).expect("remove run before lazy reopen");
    let mut output = merger.merge(vec![run]).expect("construct lazy merge");
    assert!(
        matches!(output.next(), Some(Err(MergeError::Io(error))) if error.kind() == std::io::ErrorKind::NotFound),
        "missing run must fail on lazy reopen"
    );
    assert!(
        output.next().is_none(),
        "reopen failure must terminate the merge"
    );
    let entries = std::fs::read_dir(directory.path()).expect("inspect temporary directory");
    assert_eq!(entries.count(), 0, "run path must be cleaned up");
}

#[test]
fn buffer_error_preserves_display_and_source() {
    let error: MergeError<std::io::Error> = BufferError::CapacityOverflow.into();
    assert_eq!(
        error.to_string(),
        "run buffer error: buffer capacity overflow"
    );
    let source = std::error::Error::source(&error).expect("buffer source");
    assert_eq!(source.to_string(), "buffer capacity overflow");
    assert!(matches!(
        error,
        MergeError::Buffer(BufferError::CapacityOverflow)
    ));
}

#[test]
fn heap_orders_entries_with_odd_and_even_lengths() {
    let mut heap = Vec::new();
    for value in [4, 1, 3, 1, 2, 5] {
        heap_push_by(&mut heap, value, |left, right| {
            Ok::<_, MergeError<std::io::Error>>(left.cmp(right))
        })
        .expect("push");
    }
    let mut actual = Vec::new();
    while let Some(value) = heap_pop_by(&mut heap, |left, right| {
        Ok::<_, MergeError<std::io::Error>>(left.cmp(right))
    })
    .expect("pop")
    {
        actual.push(value);
    }
    assert_eq!(actual, [1, 1, 2, 3, 4, 5]);
}

#[test]
fn heap_preserves_comparison_error() {
    let mut heap = vec![1];
    let result = heap_push_by(&mut heap, 2, |_, _| {
        Err(MergeError::Codec(std::io::Error::other("comparison fault")))
    });
    assert!(matches!(
        result,
        Err(MergeError::Codec(error)) if error.to_string() == "comparison fault"
    ));
    let mut heap = vec![1, 2, 3];
    let result = heap_pop_by(&mut heap, |_, _| {
        Err(MergeError::Codec(std::io::Error::other(
            "pop comparison fault",
        )))
    });
    assert!(matches!(
        result,
        Err(MergeError::Codec(error)) if error.to_string() == "pop comparison fault"
    ));
}

#[derive(Clone, Copy)]
struct U64Codec;

#[derive(Clone, Copy)]
struct U64KeyedCodec;

#[derive(Clone, Copy)]
struct U64View(u64);

struct U64Writer<W: Write> {
    inner: BufWriter<W>,
}

impl<W: Write> CodecWriter<u64> for U64Writer<W> {
    type Error = std::io::Error;

    fn write(&mut self, item: &u64) -> Result<(), Self::Error> {
        self.inner.write_all(&item.to_le_bytes())
    }

    fn finish(mut self) -> Result<(), Self::Error> {
        self.inner.flush()
    }
}

impl<W: Write> CodecWriter<U64View> for U64Writer<W> {
    type Error = std::io::Error;

    fn write(&mut self, item: &U64View) -> Result<(), Self::Error> {
        self.inner.write_all(&item.0.to_le_bytes())
    }

    fn finish(mut self) -> Result<(), Self::Error> {
        self.inner.flush()
    }
}

struct U64Reader<R: Read> {
    inner: R,
    current: Option<u64>,
}

impl<R: Read> CodecCursor for U64Reader<R> {
    type Error = std::io::Error;
    type Record = u64;

    fn advance(&mut self) -> Result<bool, Self::Error> {
        let mut buf = [0u8; 8];
        match self.inner.read(&mut buf[..1]) {
            Ok(0) => {
                self.current = None;
                Ok(false)
            }
            Ok(_) => {
                self.inner.read_exact(&mut buf[1..])?;
                self.current = Some(u64::from_le_bytes(buf));
                Ok(true)
            }
            Err(e) => Err(e),
        }
    }

    fn with_current<F>(
        &mut self,
        f: impl FnOnce(&Self::Record) -> F,
    ) -> Result<Option<F>, Self::Error> {
        Ok(self.current.as_ref().map(f))
    }
}

impl<R: Read> TakeOwned for U64Reader<R> {
    type Owned = u64;

    fn take_owned(&mut self) -> Result<Option<Self::Owned>, Self::Error> {
        Ok(self.current.take())
    }
}

impl Codec for U64Codec {
    type Error = std::io::Error;
    type Cursor<R: Read> = U64Reader<R>;

    fn cursor<R: Read>(&self, source: R) -> Result<U64Reader<R>, Self::Error> {
        Ok(U64Reader {
            inner: source,
            current: None,
        })
    }
}

impl EncodeRun<u64> for U64Codec {
    type Writer<W: Write> = U64Writer<W>;

    fn writer<W: Write>(&self, dest: W) -> U64Writer<W> {
        U64Writer {
            inner: BufWriter::new(dest),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FaultOperation {
    Write,
    Finish,
    Open,
    Advance,
    Current,
    Take,
    Key,
}

struct FaultState {
    operation: FaultOperation,
    ordinal: usize,
    calls: Cell<usize>,
    live: Cell<usize>,
    peak: Cell<usize>,
}

impl FaultState {
    fn check(&self, operation: FaultOperation) -> std::io::Result<()> {
        if operation == self.operation {
            let calls = self
                .calls
                .get()
                .checked_add(1)
                .expect("fault call count fits");
            self.calls.set(calls);
            if calls == self.ordinal {
                return Err(std::io::Error::other("selected cursor fault"));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct FaultCodec<'a>(&'a FaultState);

struct FaultReader<'a, R: Read> {
    inner: U64Reader<R>,
    state: &'a FaultState,
}

impl<R: Read> Drop for FaultReader<'_, R> {
    fn drop(&mut self) {
        let live = self
            .state
            .live
            .get()
            .checked_sub(1)
            .expect("live reader exists");
        self.state.live.set(live);
    }
}

impl<R: Read> CodecCursor for FaultReader<'_, R> {
    type Error = std::io::Error;
    type Record = u64;

    fn advance(&mut self) -> Result<bool, Self::Error> {
        self.state.check(FaultOperation::Advance)?;
        self.inner.advance()
    }

    fn with_current<T>(&mut self, f: impl FnOnce(&u64) -> T) -> Result<Option<T>, Self::Error> {
        self.state.check(FaultOperation::Current)?;
        self.inner.with_current(f)
    }
}

impl<R: Read> TakeOwned for FaultReader<'_, R> {
    type Owned = u64;

    fn take_owned(&mut self) -> Result<Option<u64>, Self::Error> {
        self.state.check(FaultOperation::Take)?;
        self.inner.take_owned()
    }
}

impl<'a> Codec for FaultCodec<'a> {
    type Error = std::io::Error;
    type Cursor<R: Read> = FaultReader<'a, R>;

    fn cursor<R: Read>(&self, source: R) -> Result<Self::Cursor<R>, Self::Error> {
        self.0.check(FaultOperation::Open)?;
        let live = self
            .0
            .live
            .get()
            .checked_add(1)
            .expect("live reader count fits");
        self.0.live.set(live);
        self.0.peak.set(self.0.peak.get().max(live));
        Ok(FaultReader {
            inner: U64Reader {
                inner: source,
                current: None,
            },
            state: self.0,
        })
    }
}

impl<'a> EncodeRun<u64> for FaultCodec<'a> {
    type Writer<W: Write> = FaultWriter<'a, W>;

    fn writer<W: Write>(&self, dest: W) -> Self::Writer<W> {
        FaultWriter {
            inner: U64Writer {
                inner: BufWriter::new(dest),
            },
            state: self.0,
        }
    }
}

struct FaultWriter<'a, W: Write> {
    inner: U64Writer<W>,
    state: &'a FaultState,
}

impl<W: Write> CodecWriter<u64> for FaultWriter<'_, W> {
    type Error = std::io::Error;

    fn write(&mut self, item: &u64) -> Result<(), Self::Error> {
        self.state.check(FaultOperation::Write)?;
        self.inner.write(item)
    }

    fn finish(self) -> Result<(), Self::Error> {
        self.state.check(FaultOperation::Finish)?;
        <U64Writer<W> as CodecWriter<u64>>::finish(self.inner)
    }
}

struct FaultKeyedReader<'a, R: Read> {
    inner: U64OnlyKeyedReader<R>,
    state: &'a FaultState,
}

impl<R: Read> Drop for FaultKeyedReader<'_, R> {
    fn drop(&mut self) {
        let live = self
            .state
            .live
            .get()
            .checked_sub(1)
            .expect("live reader exists");
        self.state.live.set(live);
    }
}

impl<R: Read> CodecCursor for FaultKeyedReader<'_, R> {
    type Error = std::io::Error;
    type Record = u64;

    fn advance(&mut self) -> Result<bool, Self::Error> {
        self.inner.advance()
    }

    fn with_current<T>(&mut self, f: impl FnOnce(&u64) -> T) -> Result<Option<T>, Self::Error> {
        self.inner.with_current(f)
    }
}

impl<R: Read> TakeOwned for FaultKeyedReader<'_, R> {
    type Owned = u64;

    fn take_owned(&mut self) -> Result<Option<u64>, Self::Error> {
        self.inner.take_owned()
    }
}

impl<R: Read> KeyedCodecCursor<u8> for FaultKeyedReader<'_, R> {
    fn current_key(&self) -> Result<Option<u8>, Self::Error> {
        self.state.check(FaultOperation::Key)?;
        self.inner.current_key()
    }
}

impl<'a> KeyedCodec for FaultCodec<'a> {
    type Key = u8;
    type KeyedCursor<R: Read> = FaultKeyedReader<'a, R>;

    fn keyed_cursor<R: Read>(&self, source: R) -> Result<Self::KeyedCursor<R>, Self::Error> {
        let live = self
            .0
            .live
            .get()
            .checked_add(1)
            .expect("live reader count fits");
        self.0.live.set(live);
        self.0.peak.set(self.0.peak.get().max(live));
        Ok(FaultKeyedReader {
            inner: U64OnlyKeyedReader {
                inner: source,
                current_key: None,
                current: None,
            },
            state: self.0,
        })
    }
}

impl EncodeKeyedRun<u64> for FaultCodec<'_> {
    type KeyedWriter<W: Write> = U64OnlyKeyedWriter<W>;

    fn keyed_writer<W: Write>(&self, dest: W) -> Self::KeyedWriter<W> {
        U64OnlyKeyedWriter {
            inner: BufWriter::new(dest),
        }
    }
}

impl DeriveKey<u64> for FaultCodec<'_> {
    fn derive_key(&self, item: &u64) -> u8 {
        U64KeyedCodec.derive_key(item)
    }
}

impl EncodeRun<U64View> for U64Codec {
    type Writer<W: Write> = U64Writer<W>;

    fn writer<W: Write>(&self, dest: W) -> U64Writer<W> {
        U64Writer {
            inner: BufWriter::new(dest),
        }
    }
}

struct U64KeyedReader<R: Read> {
    inner: R,
    current: Option<u64>,
}

impl<R: Read> CodecCursor for U64KeyedReader<R> {
    type Error = std::io::Error;
    type Record = u64;

    fn advance(&mut self) -> Result<bool, Self::Error> {
        let mut buf = [0u8; 8];
        match self.inner.read(&mut buf[..1]) {
            Ok(0) => {
                self.current = None;
                Ok(false)
            }
            Ok(_) => {
                self.inner.read_exact(&mut buf[1..])?;
                self.current = Some(u64::from_le_bytes(buf));
                Ok(true)
            }
            Err(e) => Err(e),
        }
    }

    fn with_current<F>(
        &mut self,
        f: impl FnOnce(&Self::Record) -> F,
    ) -> Result<Option<F>, Self::Error> {
        Ok(self.current.as_ref().map(f))
    }
}

impl<R: Read> TakeOwned for U64KeyedReader<R> {
    type Owned = u64;

    fn take_owned(&mut self) -> Result<Option<Self::Owned>, Self::Error> {
        Ok(self.current.take())
    }
}

impl Codec for U64KeyedCodec {
    type Error = std::io::Error;
    type Cursor<R: Read> = U64KeyedReader<R>;

    fn cursor<R: Read>(&self, source: R) -> Result<U64KeyedReader<R>, Self::Error> {
        Ok(U64KeyedReader {
            inner: source,
            current: None,
        })
    }
}

struct U64OnlyKeyedWriter<W: Write> {
    inner: BufWriter<W>,
}

impl<W: Write> KeyedCodecWriter<u64, u8> for U64OnlyKeyedWriter<W> {
    type Error = std::io::Error;

    fn write_keyed(&mut self, entry: crate::key::Keyed<&u64, &u8>) -> Result<(), Self::Error> {
        let item = *entry.item();
        let key = *entry.stored_key();
        self.inner.write_all(&[*key])?;
        self.inner.write_all(&item.to_le_bytes())
    }

    fn finish(mut self) -> Result<(), Self::Error> {
        self.inner.flush()
    }
}

impl<W: Write> KeyedCodecWriter<U64View, u8> for U64OnlyKeyedWriter<W> {
    type Error = std::io::Error;

    fn write_keyed(&mut self, entry: crate::key::Keyed<&U64View, &u8>) -> Result<(), Self::Error> {
        let item = *entry.item();
        let key = *entry.stored_key();
        self.inner.write_all(&[*key])?;
        self.inner.write_all(&item.0.to_le_bytes())
    }

    fn finish(mut self) -> Result<(), Self::Error> {
        self.inner.flush()
    }
}

struct U64OnlyKeyedReader<R: Read> {
    inner: R,
    current_key: Option<u8>,
    current: Option<u64>,
}

impl<R: Read> CodecCursor for U64OnlyKeyedReader<R> {
    type Error = std::io::Error;
    type Record = u64;

    fn advance(&mut self) -> Result<bool, Self::Error> {
        let mut key = [0u8; 1];
        match self.inner.read(&mut key) {
            Ok(0) => {
                self.current_key = None;
                self.current = None;
                Ok(false)
            }
            Ok(_) => {
                let mut item = [0u8; 8];
                self.inner.read_exact(&mut item)?;
                self.current_key = Some(key[0]);
                self.current = Some(u64::from_le_bytes(item));
                Ok(true)
            }
            Err(e) => Err(e),
        }
    }

    fn with_current<T>(
        &mut self,
        f: impl FnOnce(&Self::Record) -> T,
    ) -> Result<Option<T>, Self::Error> {
        Ok(self.current.as_ref().map(f))
    }
}

impl<R: Read> TakeOwned for U64OnlyKeyedReader<R> {
    type Owned = u64;

    fn take_owned(&mut self) -> Result<Option<Self::Owned>, Self::Error> {
        Ok(self.current.take())
    }
}

impl<R: Read> KeyedCodecCursor<u8> for U64OnlyKeyedReader<R> {
    fn current_key(&self) -> Result<Option<u8>, Self::Error> {
        Ok(self.current_key)
    }
}

impl KeyedCodec for U64KeyedCodec {
    type Key = u8;
    type KeyedCursor<R: Read> = U64OnlyKeyedReader<R>;

    fn keyed_cursor<R: Read>(&self, source: R) -> Result<Self::KeyedCursor<R>, Self::Error> {
        Ok(U64OnlyKeyedReader {
            inner: source,
            current_key: None,
            current: None,
        })
    }
}

impl EncodeKeyedRun<u64> for U64KeyedCodec {
    type KeyedWriter<W: Write> = U64OnlyKeyedWriter<W>;

    fn keyed_writer<W: Write>(&self, dest: W) -> Self::KeyedWriter<W> {
        U64OnlyKeyedWriter {
            inner: BufWriter::new(dest),
        }
    }
}

impl EncodeKeyedRun<U64View> for U64KeyedCodec {
    type KeyedWriter<W: Write> = U64OnlyKeyedWriter<W>;

    fn keyed_writer<W: Write>(&self, dest: W) -> Self::KeyedWriter<W> {
        U64OnlyKeyedWriter {
            inner: BufWriter::new(dest),
        }
    }
}

impl DeriveKey<u64> for U64KeyedCodec {
    fn derive_key(&self, item: &u64) -> u8 {
        // coarse key: values in the same decade tie
        u8::try_from(*item / 10).expect("test values should fit in u8")
    }
}

impl DeriveKey<U64View> for U64KeyedCodec {
    fn derive_key(&self, item: &U64View) -> u8 {
        u8::try_from(item.0 / 10).expect("test values should fit in u8")
    }
}

fn default_merger() -> RunMerger<U64Codec, Natural> {
    RunMerger::new(U64Codec, Natural, MergeConfig::default())
}

#[test]
fn missing_selected_record_is_source_not_sink() {
    let reader = U64Reader {
        inner: std::io::empty(),
        current: None,
    };
    let mut selection = Selection {
        readers: vec![reader],
        heap: Vec::<HeapEntry<()>>::new(),
    };
    let winner = HeapEntry { source: 0, key: () };
    let result = selection.with_record(&winner, |_| -> Result<(), &'static str> { Err("sink") });
    assert!(matches!(
        result,
        Err(SortedItemsError::Source(MergeError::MissingCurrent))
    ));
    selection.readers[0].current = Some(1);
    let result = selection.with_record(&winner, |_| -> Result<(), &'static str> { Err("sink") });
    assert!(matches!(result, Err(SortedItemsError::Sink("sink"))));
}

#[test]
fn missing_compared_record_and_key_are_not_codec_errors() {
    let mut readers = vec![
        U64Reader {
            inner: std::io::empty(),
            current: Some(1),
        },
        U64Reader {
            inner: std::io::empty(),
            current: None,
        },
    ];
    assert!(matches!(
        compare_records(&mut readers, 0, 1, &Natural),
        Err(MergeError::MissingCurrent)
    ));
    let context = KeyedContext {
        codec: U64KeyedCodec,
        config: MergeConfig::default(),
        primary: Natural,
        secondary: Natural,
        mode: std::marker::PhantomData,
    };
    let reader = U64OnlyKeyedReader {
        inner: std::io::BufReader::new(tempfile::tempfile().expect("open")),
        current_key: None,
        current: None,
    };
    assert!(matches!(
        context.current_key(&reader),
        Err(MergeError::MissingCurrent)
    ));
}

#[test]
fn spill_and_merge_single_run() {
    let merger = default_merger();
    let run = merger
        .spill_sorted(vec![1u64, 3, 5, 7, 9])
        .expect("spilling should succeed");

    let results: Vec<u64> = merger
        .merge(vec![run])
        .expect("merging should succeed")
        .map(|r| r.expect("reading should succeed"))
        .collect();

    assert_eq!(results, vec![1, 3, 5, 7, 9]);
}

#[test]
fn spill_sorted_accepts_write_side_items_that_differ_from_read_items() {
    let merger = default_merger();
    let run = merger
        .spill_sorted([U64View(1), U64View(3), U64View(5)])
        .expect("spilling views should succeed");

    let results: Vec<u64> = merger
        .merge(vec![run])
        .expect("merging should succeed")
        .map(|r| r.expect("reading should succeed"))
        .collect();

    assert_eq!(results, vec![1, 3, 5]);
}

#[test]
fn merge_two_interleaved_runs() {
    let merger = default_merger();
    let run_a = merger.spill_sorted(vec![1u64, 3, 5]).expect("spill A");
    let run_b = merger.spill_sorted(vec![2u64, 4, 6]).expect("spill B");

    let results: Vec<u64> = merger
        .merge(vec![run_a, run_b])
        .expect("merge")
        .map(|r| r.expect("read"))
        .collect();

    assert_eq!(results, vec![1, 2, 3, 4, 5, 6]);
}

#[test]
fn merge_preserves_duplicates_across_runs() {
    let merger = default_merger();
    let run_a = merger.spill_sorted(vec![1u64, 3, 5]).expect("spill");
    let run_b = merger.spill_sorted(vec![1u64, 3, 7]).expect("spill");

    let results: Vec<u64> = merger
        .merge(vec![run_a, run_b])
        .expect("merge")
        .map(|r| r.expect("read"))
        .collect();

    assert_eq!(results, vec![1, 1, 3, 3, 5, 7]);
}

#[test]
fn merge_empty_run_list() {
    let merger = default_merger();
    let mut results = merger.merge(vec![]).expect("merge zero runs");

    assert!(results.next().is_none());
}

#[test]
fn merge_single_empty_run() {
    let merger = default_merger();
    let run = merger
        .spill_sorted(std::iter::empty::<u64>())
        .expect("spill empty");

    let mut results = merger.merge(vec![run]).expect("merge");

    assert!(results.next().is_none());
}

#[test]
fn merge_three_runs() {
    let merger = default_merger();
    let a = merger.spill_sorted(vec![1u64, 4, 7]).expect("spill");
    let b = merger.spill_sorted(vec![2u64, 5, 8]).expect("spill");
    let c = merger.spill_sorted(vec![3u64, 6, 9]).expect("spill");

    let results: Vec<u64> = merger
        .merge(vec![a, b, c])
        .expect("merge")
        .map(|r| r.expect("read"))
        .collect();

    assert_eq!(results, vec![1, 2, 3, 4, 5, 6, 7, 8, 9]);
}

#[test]
fn merge_different_sized_runs() {
    let merger = default_merger();
    let a = merger.spill_sorted(vec![1u64]).expect("spill");
    let b = merger.spill_sorted(vec![2u64, 3, 4, 5, 6]).expect("spill");
    let c = merger.spill_sorted(vec![7u64, 8]).expect("spill");

    let results: Vec<u64> = merger
        .merge(vec![a, b, c])
        .expect("merge")
        .map(|r| r.expect("read"))
        .collect();

    assert_eq!(results, vec![1, 2, 3, 4, 5, 6, 7, 8]);
}

#[test]
fn bounded_fan_in_triggers_intermediate_spill() {
    let config = MergeConfig {
        max_fan_in: FanIn::new(2).expect("fan-in must be at least two"),
        ..MergeConfig::default()
    };
    let merger = RunMerger::new(U64Codec, Natural, config);

    let a = merger.spill_sorted(vec![1u64, 4]).expect("spill");
    let b = merger.spill_sorted(vec![2u64, 5]).expect("spill");
    let c = merger.spill_sorted(vec![3u64, 6]).expect("spill");

    let results: Vec<u64> = merger
        .merge(vec![a, b, c])
        .expect("merge with fan-in=2")
        .map(|r| r.expect("read"))
        .collect();

    assert_eq!(results, vec![1, 2, 3, 4, 5, 6]);
}

#[test]
fn merge_many_runs_with_small_fan_in() {
    let config = MergeConfig {
        max_fan_in: FanIn::new(3).expect("fan-in must be at least two"),
        ..MergeConfig::default()
    };
    let merger = RunMerger::new(U64Codec, Natural, config);

    let runs: Vec<SortedRun> = (0..10)
        .map(|i: u64| {
            let start = i.checked_mul(3).expect("test value fits");
            let second = start.checked_add(1).expect("test value fits");
            let third = start.checked_add(2).expect("test value fits");
            merger
                .spill_sorted(vec![start, second, third])
                .expect("spill")
        })
        .collect();

    let results: Vec<u64> = merger
        .merge(runs)
        .expect("merge 10 runs")
        .map(|r| r.expect("read"))
        .collect();

    let expected: Vec<u64> = (0..30).collect();
    assert_eq!(results, expected);
}

#[test]
fn merge_config_default_has_sensible_values() {
    let config = MergeConfig::default();
    assert_eq!(config.max_fan_in.get(), 128);
    assert_eq!(config.read_buffer_bytes, 64 * 1024);
    assert_eq!(config.write_buffer_bytes, 64 * 1024);
    assert!(config.temp_dir.is_none());
}

#[test]
fn custom_temp_dir_works() {
    let temp_dir = tempfile::tempdir().expect("create temp dir");
    let config = MergeConfig {
        temp_dir: Some(temp_dir.path().to_path_buf()),
        ..MergeConfig::default()
    };
    let merger = RunMerger::new(U64Codec, Natural, config);

    let run = merger.spill_sorted(vec![1u64, 2, 3]).expect("spill");
    let results: Vec<u64> = merger
        .merge(vec![run])
        .expect("merge")
        .map(|r| r.expect("read"))
        .collect();

    assert_eq!(results, vec![1, 2, 3]);
}

#[test]
fn keyed_merge_falls_back_to_full_record_order_when_keys_tie() {
    let merger = RunMerger::new(U64KeyedCodec, Natural, MergeConfig::default());

    // Keys are item/10, so 11/12/18/19 all tie on key=1 across runs.
    // Correct output requires fallback comparison on the full record.
    let run_a = merger
        .spill_sorted_with_keys(vec![11u64, 19, 25])
        .expect("spill A");
    let run_b = merger
        .spill_sorted_with_keys(vec![12u64, 18, 26])
        .expect("spill B");

    let results: Vec<u64> = merger
        .merge_keyed(vec![run_a, run_b], Natural)
        .expect("keyed merge")
        .map(|r| r.expect("read"))
        .collect();

    assert_eq!(results, vec![11, 12, 18, 19, 25, 26]);
}

#[test]
fn spill_sorted_with_keys_accepts_write_side_items_that_differ_from_read_items() {
    let merger = RunMerger::new(U64KeyedCodec, Natural, MergeConfig::default());
    let run = merger
        .spill_sorted_with_keys([U64View(11), U64View(19), U64View(25)])
        .expect("spilling keyed views should succeed");

    let results: Vec<u64> = merger
        .merge_keyed(vec![run], Natural)
        .expect("keyed merge should succeed")
        .map(|r| r.expect("reading should succeed"))
        .collect();

    assert_eq!(results, vec![11, 19, 25]);
}

#[test]
fn nonexistent_temp_dir_returns_io_error() {
    let config = MergeConfig {
        temp_dir: Some(PathBuf::from("/nonexistent/path/should/not/exist")),
        ..MergeConfig::default()
    };
    let merger = RunMerger::new(U64Codec, Natural, config);

    let result = merger.spill_sorted(vec![1u64, 2, 3]);
    assert!(
        matches!(result, Err(MergeError::Io(_))),
        "nonexistent temp dir should produce Io error, got: {result:?}"
    );
}

#[test]
fn intermediate_refill_fault_retires_all_runs_and_readers() {
    let directory = tempfile::tempdir().expect("create directory for intermediate refill fault");
    let state = FaultState {
        operation: FaultOperation::Advance,
        ordinal: 3,
        calls: Cell::new(0),
        live: Cell::new(0),
        peak: Cell::new(0),
    };
    let config = MergeConfig {
        max_fan_in: FanIn::new(2).expect("fan-in must be at least two"),
        temp_dir: Some(directory.path().to_path_buf()),
        ..MergeConfig::default()
    };
    let merger = RunMerger::new(FaultCodec(&state), Natural, config);
    let mut runs = Vec::new();
    for value in [0_u64, 1, 2] {
        let run = merger
            .spill_sorted([value])
            .expect("spill input for intermediate refill fault");
        runs.push(run);
    }

    let result = merger.merge(runs);

    match result {
        Err(MergeError::Codec(error)) => {
            assert_eq!(
                error.to_string(),
                "selected cursor fault",
                "intermediate refill error"
            );
        }
        Err(error) => panic!("unexpected intermediate refill error: {error:?}"),
        Ok(_) => panic!("intermediate refill should fail at advance ordinal 3"),
    }
    assert_eq!(state.calls.get(), 3, "intermediate refill fault reached");
    assert_eq!(state.live.get(), 0, "intermediate readers retired");
    assert!(state.peak.get() <= 2, "intermediate reader fan-in");
    let remaining = std::fs::read_dir(directory.path())
        .expect("inspect intermediate refill directory")
        .count();
    assert_eq!(remaining, 0, "intermediate and input run files retired");
}

mod proptests;
