use super::*;

struct Number(u8);

struct BorrowedNumberOrder<'a>(&'a Cell<bool>);

impl Compare<Number> for BorrowedNumberOrder<'_> {
    fn compare(&self, left: &Number, right: &Number) -> Ordering {
        let ordering = left.0.cmp(&right.0);
        if self.0.get() {
            ordering.reverse()
        } else {
            ordering
        }
    }
}

#[derive(Clone, Copy)]
struct NumberCodec;

struct NumberReader<R>(R);

struct NumberWriter<W>(W);

impl<R: Read> Iterator for NumberReader<R> {
    type Item = io::Result<Number>;

    fn next(&mut self) -> Option<Self::Item> {
        let mut byte = [0];
        match self.0.read(&mut byte) {
            Ok(0) => None,
            Ok(_) => Some(Ok(Number(byte[0]))),
            Err(error) => Some(Err(error)),
        }
    }
}

impl DecodeRun for NumberCodec {
    type Record = Number;
    type Error = io::Error;
    type Reader<R: Read> = NumberReader<R>;

    fn reader<R: Read>(&self, source: R) -> io::Result<Self::Reader<R>> {
        Ok(NumberReader(source))
    }
}

impl EncodeRun<Number> for NumberCodec {
    type Writer<W: Write> = NumberWriter<W>;

    fn writer<W: Write>(&self, destination: W) -> Self::Writer<W> {
        NumberWriter(destination)
    }
}

impl<W: Write> CodecWriter<Number> for NumberWriter<W> {
    type Error = io::Error;

    fn write(&mut self, item: &Number) -> io::Result<()> {
        self.0.write_all(&[item.0])
    }

    fn finish(mut self) -> io::Result<()> {
        self.0.flush()
    }
}

#[test]
fn unkeyed_item_spills_keep_locally_borrowed_whole_order() {
    let descending = Cell::new(true);
    let order = BorrowedNumberOrder(&descending);
    let mut sorter = spillover::sorter::Builder::new()
        .order(order)
        .codec(NumberCodec)
        .chunk_sort(ComparisonSort)
        .max_buffer_items(2)
        .build();

    for value in [1, 3, 2] {
        sorter.push(Number(value)).expect("push");
    }

    let output = sorter.finish().expect("finish");
    let values: Vec<u8> = output.map(|record| record.expect("decode").0).collect();
    assert_eq!(values, [3, 2, 1]);
}

#[test]
fn ordinary_decode_run_moves_non_clone_records_across_spills() {
    let sort_key = Owned(|record: &Number| record.0);
    let mut sorter = spillover::sorter::Builder::new()
        .key(sort_key)
        .codec(NumberCodec)
        .max_buffer_items(1)
        .build();

    for value in [3, 1, 2] {
        let record = Number(value);
        sorter.push(record).expect("push");
    }

    let output_stream = sorter.finish().expect("finish");
    let values: Vec<u8> = output_stream.map(|item| item.expect("decode").0).collect();
    assert_eq!(values, [1, 2, 3]);
}

#[derive(Clone, Copy)]
struct ByteCodec;

#[derive(Clone, Copy)]
struct ByteKey;

struct ByteCursor<R> {
    source: R,
    current: Vec<u8>,
    positioned: bool,
}

struct ByteWriter<W>(W);

impl Codec for ByteCodec {
    type Error = io::Error;
    type Cursor<R: Read> = ByteCursor<R>;

    fn cursor<R: Read>(&self, source: R) -> io::Result<Self::Cursor<R>> {
        Ok(ByteCursor {
            source,
            current: Vec::new(),
            positioned: false,
        })
    }
}

impl<R: Read> CodecCursor for ByteCursor<R> {
    type Record = [u8];
    type Error = io::Error;

    fn advance(&mut self) -> io::Result<bool> {
        self.positioned = false;
        self.current.clear();
        let mut length_prefix = [0_u8; 1];
        if self.source.read(&mut length_prefix)? == 0 {
            return Ok(false);
        }

        let record_length = usize::from(length_prefix[0]);
        self.current.resize(record_length, 0);
        self.source.read_exact(&mut self.current)?;
        self.positioned = true;
        Ok(true)
    }

    fn with_current<Output>(
        &mut self,
        visit: impl FnOnce(&Self::Record) -> Output,
    ) -> io::Result<Option<Output>> {
        Ok(self.positioned.then(|| visit(self.current.as_slice())))
    }
}

impl<I: ?Sized + AsRef<[u8]>> EncodeRun<I> for ByteCodec {
    type Writer<W: Write> = ByteWriter<W>;

    fn writer<W: Write>(&self, destination: W) -> Self::Writer<W> {
        ByteWriter(destination)
    }
}

impl<I: ?Sized + AsRef<[u8]>, W: Write> CodecWriter<I> for ByteWriter<W> {
    type Error = io::Error;

    fn write(&mut self, item: &I) -> io::Result<()> {
        let bytes = item.as_ref();
        let record_length = u8::try_from(bytes.len())
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidInput, error))?;
        let length_prefix = [record_length];
        self.0.write_all(&length_prefix)?;
        self.0.write_all(bytes)
    }

    fn finish(mut self) -> io::Result<()> {
        self.0.flush()
    }
}

impl<I: ?Sized + AsRef<[u8]>> SortKey<I> for ByteKey {
    type Key<'a>
        = &'a [u8]
    where
        I: 'a;

    fn key<'a>(&self, item: &'a I) -> Self::Key<'a> {
        item.as_ref()
    }
}

#[test]
fn advanced_unsized_records_support_borrowed_output_across_spills() {
    let mut sorter = spillover::sorter::Builder::new()
        .key(ByteKey)
        .codec(ByteCodec)
        .max_buffer_items(1)
        .build();

    for record in [vec![3], vec![1, 2], vec![1]] {
        sorter.push(record).expect("push");
    }

    let output_stream = sorter.finish().expect("finish");
    let mut observed = Vec::new();
    output_stream
        .visit_items(|record: &[u8]| -> Result<(), Infallible> {
            let copied_bytes = record.to_vec();
            observed.push(copied_bytes);
            Ok(())
        })
        .expect("borrowed output");

    assert_eq!(observed, vec![vec![1], vec![1, 2], vec![3]]);
}

struct ScoredRecord {
    identity: u8,
    score: u8,
}

#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
struct StoredScore(u8);

struct ScoreOrder;

impl Compare<ScoredRecord> for ScoreOrder {
    fn compare(&self, left: &ScoredRecord, right: &ScoredRecord) -> Ordering {
        left.score
            .cmp(&right.score)
            .then_with(|| left.identity.cmp(&right.identity))
    }
}

impl spillover::key::KeyedOrder for ScoreOrder {
    type StoredKey = StoredScore;

    fn compare_keys(&self, left: &StoredScore, right: &StoredScore) -> Ordering {
        left.cmp(right)
    }
}

impl spillover::key::DeriveKey<ScoredRecord> for ScoreOrder {
    fn derive_key(&self, item: &ScoredRecord) -> StoredScore {
        StoredScore(item.score)
    }
}

#[derive(Clone, Copy)]
struct ScoreCodec;

struct ScoreCursor<R> {
    source: R,
    current: Option<(ScoredRecord, u8)>,
}

struct ScoreWriter<W>(W);

#[derive(Debug, Error)]
enum ScoreCodecError {
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error("unknown record identity {0}")]
    UnknownIdentity(u8),
    #[error("record {identity} requires original key {expected}, received {supplied}")]
    KeyMismatch {
        identity: u8,
        expected: u8,
        supplied: u8,
    },
}

impl Codec for ScoreCodec {
    type Error = ScoreCodecError;
    type Cursor<R: Read> = ScoreCursor<R>;

    fn cursor<R: Read>(&self, source: R) -> Result<Self::Cursor<R>, Self::Error> {
        Ok(ScoreCursor {
            source,
            current: None,
        })
    }
}

impl KeyedCodec for ScoreCodec {
    type Key = StoredScore;
    type KeyedCursor<R: Read> = ScoreCursor<R>;

    fn keyed_cursor<R: Read>(&self, source: R) -> Result<Self::KeyedCursor<R>, Self::Error> {
        self.cursor(source)
    }
}

impl<R: Read> CodecCursor for ScoreCursor<R> {
    type Record = ScoredRecord;
    type Error = ScoreCodecError;

    fn advance(&mut self) -> Result<bool, Self::Error> {
        self.current = None;
        let mut encoded = [0_u8; 2];
        if self.source.read(&mut encoded[..1])? == 0 {
            return Ok(false);
        }
        self.source.read_exact(&mut encoded[1..])?;

        let [identity, stored_score] = encoded;
        let record = ScoredRecord { identity, score: 0 };
        self.current = Some((record, stored_score));
        Ok(true)
    }

    fn with_current<Output>(
        &mut self,
        visit: impl FnOnce(&Self::Record) -> Output,
    ) -> Result<Option<Output>, Self::Error> {
        Ok(self.current.as_ref().map(|(record, _)| visit(record)))
    }
}

impl<R: Read> KeyedCodecCursor<StoredScore> for ScoreCursor<R> {
    fn current_key(&self) -> Result<Option<StoredScore>, Self::Error> {
        Ok(self.current.as_ref().map(|(_, score)| StoredScore(*score)))
    }
}

impl EncodeKeyedRun<ScoredRecord> for ScoreCodec {
    type KeyedWriter<W: Write> = ScoreWriter<W>;

    fn keyed_writer<W: Write>(&self, destination: W) -> Self::KeyedWriter<W> {
        ScoreWriter(destination)
    }
}

impl<W: Write> KeyedCodecWriter<ScoredRecord, StoredScore> for ScoreWriter<W> {
    type Error = ScoreCodecError;

    fn write_keyed(
        &mut self,
        entry: spillover::key::Keyed<&ScoredRecord, &StoredScore>,
    ) -> Result<(), Self::Error> {
        let item = *entry.item();
        let key = *entry.stored_key();
        let expected = match item.identity {
            b'a' => 9,
            b'b' => 8,
            b'c' => 7,
            b'd' => 6,
            b'e' => 5,
            b'f' => 4,
            b'g' => 3,
            b'h' => 2,
            b'i' => 1,
            identity => return Err(ScoreCodecError::UnknownIdentity(identity)),
        };
        if key.0 != expected {
            return Err(ScoreCodecError::KeyMismatch {
                identity: item.identity,
                expected,
                supplied: key.0,
            });
        }

        let encoded = [item.identity, key.0];
        self.0.write_all(&encoded)?;
        Ok(())
    }

    fn finish(mut self) -> Result<(), Self::Error> {
        self.0.flush()?;
        Ok(())
    }
}

#[test]
fn keyed_merge_preserves_original_keys_across_multiple_spill_generations() {
    let mut merge_config = MergeConfig::default();
    let max_fan_in = FanIn::new(2).expect("fan-in must be at least two");
    merge_config.max_fan_in = max_fan_in;
    let mut sorter = spillover::sorter::Builder::new()
        .order(ScoreOrder)
        .keyed_codec(ScoreCodec)
        .merge_config(merge_config)
        .max_buffer_items(1)
        .build();

    for (identity, score) in [
        (b'a', 9),
        (b'b', 8),
        (b'c', 7),
        (b'd', 6),
        (b'e', 5),
        (b'f', 4),
        (b'g', 3),
        (b'h', 2),
        (b'i', 1),
    ] {
        let record = ScoredRecord { identity, score };
        sorter.push(record).expect("push with original key");
    }

    let output_stream = sorter.finish().expect("merge with original keys");
    let mut observed = Vec::new();
    output_stream
        .visit_items(|record: &ScoredRecord| -> Result<(), Infallible> {
            observed.push(record.identity);
            Ok(())
        })
        .expect("borrowed output");

    assert_eq!(
        observed,
        [b'i', b'h', b'g', b'f', b'e', b'd', b'c', b'b', b'a']
    );
}

#[derive(Clone, Copy)]
struct RejectTwoCodec;

struct RejectTwoReader<R>(R);

struct RejectTwoWriter<W>(W);

#[derive(Debug, Error)]
enum NumberDecodeError {
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error("rejected encoded byte {0}")]
    RejectedByte(u8),
}

impl<R: Read> Iterator for RejectTwoReader<R> {
    type Item = Result<Number, NumberDecodeError>;

    fn next(&mut self) -> Option<Self::Item> {
        let mut byte = [0_u8; 1];
        match self.0.read(&mut byte) {
            Ok(0) => None,
            Ok(_) if byte[0] == 2 => Some(Err(NumberDecodeError::RejectedByte(2))),
            Ok(_) => Some(Ok(Number(byte[0]))),
            Err(error) => Some(Err(error.into())),
        }
    }
}

impl DecodeRun for RejectTwoCodec {
    type Record = Number;
    type Error = NumberDecodeError;
    type Reader<R: Read> = RejectTwoReader<R>;

    fn reader<R: Read>(&self, source: R) -> Result<Self::Reader<R>, Self::Error> {
        Ok(RejectTwoReader(source))
    }
}

impl EncodeRun<Number> for RejectTwoCodec {
    type Writer<W: Write> = RejectTwoWriter<W>;

    fn writer<W: Write>(&self, destination: W) -> Self::Writer<W> {
        RejectTwoWriter(destination)
    }
}

impl<W: Write> CodecWriter<Number> for RejectTwoWriter<W> {
    type Error = NumberDecodeError;

    fn write(&mut self, item: &Number) -> Result<(), Self::Error> {
        let encoded = [item.0];
        self.0.write_all(&encoded)?;
        Ok(())
    }

    fn finish(mut self) -> Result<(), Self::Error> {
        self.0.flush()?;
        Ok(())
    }
}

#[test]
fn owned_delivery_precedes_refill_error_and_fuses() {
    let sort_key = Owned(|record: &Number| record.0);
    let mut sorter = spillover::sorter::Builder::new()
        .key(sort_key)
        .codec(RejectTwoCodec)
        .max_buffer_items(3)
        .build();

    let deliverable_record = Number(1);
    sorter.push(deliverable_record).expect("push one");
    let rejected_record = Number(2);
    sorter.push(rejected_record).expect("push two");
    let trailing_record = Number(3);
    sorter.push(trailing_record).expect("push three");
    let mut output_stream = sorter.finish().expect("finish");

    let first = output_stream.next();
    assert!(matches!(first, Some(Ok(Number(1)))));

    let failure = output_stream.next();
    assert!(matches!(
        failure,
        Some(Err(MergeError::Codec(NumberDecodeError::RejectedByte(2))))
    ));
    assert!(output_stream.next().is_none());
}

#[derive(Clone, Copy)]
struct MissingCurrentCodec;

struct MissingCurrentCursor<R> {
    reader: NumberReader<R>,
    current: Option<Number>,
}

impl Codec for MissingCurrentCodec {
    type Error = io::Error;
    type Cursor<R: Read> = MissingCurrentCursor<R>;

    fn cursor<R: Read>(&self, source: R) -> io::Result<Self::Cursor<R>> {
        let reader = NumberReader(source);
        Ok(MissingCurrentCursor {
            reader,
            current: None,
        })
    }
}

impl EncodeRun<Number> for MissingCurrentCodec {
    type Writer<W: Write> = NumberWriter<W>;

    fn writer<W: Write>(&self, destination: W) -> Self::Writer<W> {
        NumberWriter(destination)
    }
}

impl<R: Read> CodecCursor for MissingCurrentCursor<R> {
    type Record = Number;
    type Error = io::Error;

    fn advance(&mut self) -> io::Result<bool> {
        self.current = None;
        let decoded = self.reader.next().transpose()?;
        let positioned = decoded.is_some();
        self.current = decoded;
        Ok(positioned)
    }

    fn with_current<Output>(
        &mut self,
        visit: impl FnOnce(&Self::Record) -> Output,
    ) -> io::Result<Option<Output>> {
        Ok(self.current.as_ref().map(visit))
    }
}

impl<R: Read> TakeOwned for MissingCurrentCursor<R> {
    type Owned = Number;

    fn take_owned(&mut self) -> io::Result<Option<Self::Owned>> {
        let record = self.current.take().filter(|record| record.0 != 1);
        Ok(record)
    }
}

#[test]
fn selected_missing_current_is_terminal() {
    let sort_key = Owned(|record: &Number| record.0);
    let mut sorter = spillover::sorter::Builder::new()
        .key(sort_key)
        .codec(MissingCurrentCodec)
        .max_buffer_items(2)
        .build();

    let selected_record = Number(1);
    sorter.push(selected_record).expect("push one");
    let later_record = Number(2);
    sorter.push(later_record).expect("push two");
    let mut output_stream = sorter.finish().expect("finish");

    let failure = output_stream.next();
    assert!(matches!(failure, Some(Err(MergeError::MissingCurrent))));
    assert!(output_stream.next().is_none());
}

#[derive(Clone, Copy)]
struct DistinctProjectionCodec;

struct KeyedNumberCursor<R> {
    source: R,
    current: Option<(Number, u8)>,
}

struct KeyedNumberWriter<W>(W);

impl Codec for DistinctProjectionCodec {
    type Error = io::Error;
    type Cursor<R: Read> = ByteCursor<R>;

    fn cursor<R: Read>(&self, source: R) -> io::Result<Self::Cursor<R>> {
        ByteCodec.cursor(source)
    }
}

impl KeyedCodec for DistinctProjectionCodec {
    type Key = u8;
    type KeyedCursor<R: Read> = KeyedNumberCursor<R>;

    fn keyed_cursor<R: Read>(&self, source: R) -> io::Result<Self::KeyedCursor<R>> {
        Ok(KeyedNumberCursor {
            source,
            current: None,
        })
    }
}

impl<R: Read> CodecCursor for KeyedNumberCursor<R> {
    type Record = Number;
    type Error = io::Error;

    fn advance(&mut self) -> io::Result<bool> {
        self.current = None;
        let mut encoded = [0_u8; 2];
        if self.source.read(&mut encoded[..1])? == 0 {
            return Ok(false);
        }
        self.source.read_exact(&mut encoded[1..])?;

        let [value, stored_key] = encoded;
        let record = Number(value);
        self.current = Some((record, stored_key));
        Ok(true)
    }

    fn with_current<Output>(
        &mut self,
        visit: impl FnOnce(&Self::Record) -> Output,
    ) -> io::Result<Option<Output>> {
        Ok(self.current.as_ref().map(|(record, _)| visit(record)))
    }
}

impl<R: Read> KeyedCodecCursor<u8> for KeyedNumberCursor<R> {
    fn current_key(&self) -> io::Result<Option<u8>> {
        Ok(self.current.as_ref().map(|(_, key)| *key))
    }
}

impl DeriveKey<Number> for DistinctProjectionCodec {
    fn derive_key(&self, item: &Number) -> u8 {
        item.0 / 10
    }
}

impl EncodeKeyedRun<Number> for DistinctProjectionCodec {
    type KeyedWriter<W: Write> = KeyedNumberWriter<W>;

    fn keyed_writer<W: Write>(&self, destination: W) -> Self::KeyedWriter<W> {
        KeyedNumberWriter(destination)
    }
}

impl<W: Write> KeyedCodecWriter<Number, u8> for KeyedNumberWriter<W> {
    type Error = io::Error;

    fn write_keyed(&mut self, entry: spillover::key::Keyed<&Number, &u8>) -> io::Result<()> {
        let item = *entry.item();
        let key = *entry.stored_key();
        let encoded = [item.0, *key];
        self.0.write_all(&encoded)
    }

    fn finish(mut self) -> io::Result<()> {
        self.0.flush()
    }
}

#[test]
fn keyed_builder_uses_distinct_keyed_record_projection_across_spills() {
    let sort_key = Owned(|record: &Number| record.0);
    let mut sorter = spillover::sorter::Builder::new()
        .key(sort_key)
        .keyed_codec(DistinctProjectionCodec)
        .max_buffer_items(1)
        .build();

    for value in [31, 12, 11, 22] {
        let record = Number(value);
        sorter.push(record).expect("push");
    }

    let output_stream = sorter.finish().expect("finish");
    let mut observed = Vec::new();
    output_stream
        .visit_items(|record: &Number| -> Result<(), Infallible> {
            observed.push(record.0);
            Ok(())
        })
        .expect("borrowed output");

    assert_eq!(observed, [11, 12, 22, 31]);
}

struct ForwardedSource<S>(S);

impl<S: VisitSortedItems> VisitSortedItems for ForwardedSource<S> {
    type Record = S::Record;
    type Error = S::Error;

    fn visit_items<F, FE>(self, callback: F) -> Result<(), SortedItemsError<Self::Error, FE>>
    where
        F: FnMut(&Self::Record) -> Result<(), FE>,
    {
        self.0.visit_items(callback)
    }
}

#[test]
fn post_finish_adapter_forwards_typed_sink_error() {
    let sort_key = Owned(|record: &Number| record.0);
    let mut sorter = spillover::sorter::Builder::new()
        .key(sort_key)
        .codec(NumberCodec)
        .max_buffer_items(1)
        .build();

    for value in [3, 1, 2] {
        let record = Number(value);
        sorter.push(record).expect("push");
    }

    let output_stream = sorter.finish().map(ForwardedSource).expect("finish");
    let mut visited = Vec::new();
    let result = output_stream.visit_items(|record| {
        visited.push(record.0);
        if record.0 == 2 {
            return Err(Stop(42));
        }
        Ok(())
    });

    assert_eq!(visited, [1, 2]);
    assert!(matches!(result, Err(SortedItemsError::Sink(Stop(42)))));
}

#[test]
fn post_finish_adapter_forwards_typed_source_error() {
    let sort_key = Owned(|record: &Number| record.0);
    let mut sorter = spillover::sorter::Builder::new()
        .key(sort_key)
        .codec(RejectTwoCodec)
        .max_buffer_items(3)
        .build();

    for value in [1, 2, 3] {
        let record = Number(value);
        sorter.push(record).expect("push");
    }

    let output_stream = sorter.finish().map(ForwardedSource).expect("finish");
    let mut visited = Vec::new();
    let result = output_stream.visit_items(|record| -> Result<(), Infallible> {
        visited.push(record.0);
        Ok(())
    });

    assert_eq!(visited, [1]);
    assert!(matches!(
        result,
        Err(SortedItemsError::Source(MergeError::Codec(
            NumberDecodeError::RejectedByte(2)
        )))
    ));
}

struct BorrowedPriorityOrder<'a> {
    priority: &'a [u8],
}

impl Compare<Number> for BorrowedPriorityOrder<'_> {
    fn compare(&self, left: &Number, right: &Number) -> Ordering {
        let left_position = self.priority.iter().position(|&value| value == left.0);
        let right_position = self.priority.iter().position(|&value| value == right.0);

        match (left_position, right_position) {
            (Some(left_rank), Some(right_rank)) => left_rank.cmp(&right_rank),
            (Some(_), None) => Ordering::Less,
            (None, Some(_)) => Ordering::Greater,
            (None, None) => left.0.cmp(&right.0),
        }
    }
}

#[test]
fn borrowed_non_clone_order_survives_intermediate_and_terminal_merge() {
    let priority = [2, 3, 1];
    let comparator = BorrowedPriorityOrder {
        priority: &priority,
    };
    let max_fan_in = FanIn::new(2).expect("fan-in must be at least two");
    let mut config = MergeConfig::default();
    config.max_fan_in = max_fan_in;
    let merger = RunMerger::new(NumberCodec, comparator, config);
    let mut runs = Vec::new();

    for value in [1, 2, 3] {
        let records = [Number(value)];
        let run = merger.spill_sorted(records).expect("spill singleton");
        runs.push(run);
    }

    let output_stream = merger.merge(runs).expect("merge");
    let observed: Vec<u8> = output_stream
        .map(|item| {
            let record = item.expect("decode");
            record.0
        })
        .collect();

    assert_eq!(observed, [2, 3, 1]);
}

#[derive(Clone, Copy)]
struct AdmissionCodec;

struct AdmissionReader<R>(R);

struct AdmissionWriter<W>(W);

#[derive(Debug, Error)]
enum AdmissionCodecError {
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error("rejected record one")]
    RejectedOne,
    #[error("rejected record zero")]
    RejectedZero,
}

impl<R: Read> Iterator for AdmissionReader<R> {
    type Item = Result<u64, AdmissionCodecError>;

    fn next(&mut self) -> Option<Self::Item> {
        let mut encoded = [0_u8; 8];
        match self.0.read(&mut encoded[..1]) {
            Ok(0) => return None,
            Ok(_) => {}
            Err(error) => return Some(Err(error.into())),
        }
        if let Err(error) = self.0.read_exact(&mut encoded[1..]) {
            return Some(Err(error.into()));
        }

        let record = u64::from_le_bytes(encoded);
        Some(Ok(record))
    }
}

impl DecodeRun for AdmissionCodec {
    type Record = u64;
    type Error = AdmissionCodecError;
    type Reader<R: Read> = AdmissionReader<R>;

    fn reader<R: Read>(&self, source: R) -> Result<Self::Reader<R>, Self::Error> {
        Ok(AdmissionReader(source))
    }
}

impl EncodeRun<u64> for AdmissionCodec {
    type Writer<W: Write> = AdmissionWriter<W>;

    fn writer<W: Write>(&self, destination: W) -> Self::Writer<W> {
        AdmissionWriter(destination)
    }
}

impl<W: Write> CodecWriter<u64> for AdmissionWriter<W> {
    type Error = AdmissionCodecError;

    fn write(&mut self, item: &u64) -> Result<(), Self::Error> {
        match *item {
            1 => return Err(AdmissionCodecError::RejectedOne),
            0 => return Err(AdmissionCodecError::RejectedZero),
            _ => {}
        }

        let encoded = item.to_le_bytes();
        self.0.write_all(&encoded)?;
        Ok(())
    }

    fn finish(mut self) -> Result<(), Self::Error> {
        self.0.flush()?;
        Ok(())
    }
}

#[test]
fn unkeyed_byte_budget_preflushes_old_window_before_insertion() {
    let mut merge_config = MergeConfig::default();
    merge_config.write_buffer_bytes = 1009;
    let sort_key = Owned(|record: &u64| *record);
    let mut sorter = spillover::sorter::Builder::new()
        .key(sort_key)
        .codec(AdmissionCodec)
        .chunk_sort(Sequential)
        .merge_config(merge_config)
        .fixed_size_budget(1024)
        .build();

    // Modeled spill bytes: 1009 + 8 = 1017 for the old window, but
    // 1009 + 16 = 1025 with the incoming record. Growth-only overlap is
    // below 1024 and does not overlap the spill transport.
    let old_record = 1_u64;
    sorter.push(old_record).expect("first push should succeed");
    let incoming_record = 0_u64;
    let result = sorter.push(incoming_record);

    assert!(
        matches!(
            &result,
            Err(spillover::sorter::PushError::Run(MergeError::Codec(
                AdmissionCodecError::RejectedOne
            )))
        ),
        "expected old-window preflush to reject one, got {result:?}"
    );
}

#[test]
fn from_inputs_budget_includes_allocating_summary_envelope() {
    struct Summary(Box<[u8; 128]>);

    impl Add<&Summary> for &Summary {
        type Output = Summary;

        fn add(self, other: &Summary) -> Summary {
            let mut combined = Box::new([0; 128]);
            combined[0] = self.0[0].saturating_add(other.0[0]);
            Summary(combined)
        }
    }

    struct Algorithm;

    impl ChunkSorter<u64, Natural> for Algorithm {
        fn sort(&self, items: &mut [u64], order: &Natural) {
            Sequential.sort(items, order);
        }
    }

    impl SortMemorySummary for Algorithm {
        type Summary = Summary;

        fn summary(&self) -> Summary {
            Summary(Box::new([0; 128]))
        }

        fn summary_allowance(&self, _: Option<&Summary>) -> (usize, usize) {
            (128, 0)
        }
    }

    impl SummarizeSortInput<u64> for Algorithm {
        fn summarize(&self, _: &u64) -> Summary {
            Summary(Box::new([0; 128]))
        }

        fn summary_allowance_for(&self, _: &Summary, _: &u64) -> (usize, usize) {
            (128, 0)
        }
    }

    impl EstimateSortMemory<u64, Summary> for Algorithm {
        fn sort_memory(&self, _: usize, _: &Summary) -> SortMemory {
            SortMemory::NONE
        }
    }

    // One slot plus 3H is 392 > 388. The joined replacement and two
    // overlapping summaries are 24 + 256 = 280, below the budget.
    let mut merge_config = MergeConfig::default();
    merge_config.write_buffer_bytes = 1;
    let mut sorter = spillover::sorter::Builder::new()
        .order(Natural)
        .codec(AdmissionCodec)
        .chunk_sort(Algorithm)
        .merge_config(merge_config)
        .memory_budget(ByteLimit::new(388).from_inputs())
        .build();

    sorter.push(1_u64).expect("first input fits");
    let result = sorter.push(0_u64);
    assert!(
        matches!(
            &result,
            Err(spillover::sorter::PushError::Run(MergeError::Codec(
                AdmissionCodecError::RejectedOne
            )))
        ),
        "expected the old record to be rejected, got {result:?}"
    );
}

struct WitnessSummary(Box<[u8; 32]>);

impl Add<&WitnessSummary> for &WitnessSummary {
    type Output = WitnessSummary;

    fn add(self, other: &WitnessSummary) -> WitnessSummary {
        let mut combined = Box::new([0; 32]);
        let [first, ..] = combined.as_mut();
        let [left, ..] = self.0.as_ref();
        let [right, ..] = other.0.as_ref();
        *first = left.saturating_add(*right).min(63);
        WitnessSummary(combined)
    }
}

struct WitnessOrder;

impl Compare<u64> for WitnessOrder {
    fn compare(&self, left: &u64, right: &u64) -> Ordering {
        left.cmp(right)
    }
}

impl spillover::key::KeyedOrder for WitnessOrder {
    type StoredKey = Vec<u8>;

    fn compare_keys(&self, left: &Vec<u8>, right: &Vec<u8>) -> Ordering {
        left.cmp(right)
    }
}

impl spillover::key::DeriveKey<u64> for WitnessOrder {
    fn derive_key(&self, item: &u64) -> Vec<u8> {
        let mut key = vec![0; 256];
        let [weight, ..] = item.min(&63).to_le_bytes();
        if let Some(first) = key.first_mut() {
            *first = weight;
        }
        key
    }
}

impl spillover::key::EstimateKeyMemory<u64> for WitnessOrder {
    fn estimate_key_memory(&self, _: &u64) -> spillover::key::KeyMemory {
        spillover::key::KeyMemory::retained_heap(256)
    }
}

struct WitnessSort<'a>(&'a Cell<bool>);

impl<C: Compare<spillover::key::Keyed<usize, Vec<u8>>> + ?Sized>
    ChunkSorter<spillover::key::Keyed<usize, Vec<u8>>, C> for WitnessSort<'_>
{
    fn sort(&self, items: &mut [spillover::key::Keyed<usize, Vec<u8>>], cmp: &C) {
        let mut weight = 0_u8;
        for entry in items.iter() {
            let Some(&key_weight) = entry.stored_key().first() else {
                self.0.set(true);
                return;
            };
            weight = weight.saturating_add(key_weight).min(63);
        }
        let scratch = if weight >= 63 {
            vec![0_u8; 600]
        } else {
            Vec::new()
        };
        std::hint::black_box(&scratch);
        Sequential.sort(items, cmp);
        std::hint::black_box(scratch);
    }
}

impl SortMemorySummary for WitnessSort<'_> {
    type Summary = WitnessSummary;

    fn summary(&self) -> WitnessSummary {
        WitnessSummary(Box::new([0; 32]))
    }

    fn summary_allowance(&self, _: Option<&WitnessSummary>) -> (usize, usize) {
        (32, 0)
    }
}

impl SummarizeSortInput<u64> for WitnessSort<'_> {
    fn summarize(&self, input: &u64) -> WitnessSummary {
        let mut summary = Box::new([0; 32]);
        let [weight, ..] = input.min(&63).to_le_bytes();
        let [first, ..] = summary.as_mut();
        *first = weight;
        WitnessSummary(summary)
    }

    fn summary_allowance_for(&self, _: &WitnessSummary, _: &u64) -> (usize, usize) {
        (32, 0)
    }
}

impl EstimateSortMemory<spillover::key::Keyed<usize, Vec<u8>>, WitnessSummary> for WitnessSort<'_> {
    fn sort_memory(&self, _: usize, summary: &WitnessSummary) -> SortMemory {
        let [weight, ..] = summary.0.as_ref();
        let bytes = if *weight >= 63 { 600 } else { 0 };
        SortMemory::temporary(bytes)
    }
}

#[derive(Debug, Error)]
enum WitnessError {
    #[error("old rejected")]
    OldRejected,
    #[error("new rejected")]
    NewRejected,
    #[error("unexpected input {0}")]
    UnexpectedInput(u64),
    #[error("unexpected codec operation")]
    UnexpectedOperation,
}

#[derive(Clone, Copy)]
struct WitnessCodec;
struct WitnessCursor<R>(std::marker::PhantomData<R>);
struct WitnessWriter<W>(std::marker::PhantomData<W>);

impl Codec for WitnessCodec {
    type Error = WitnessError;
    type Cursor<R: Read> = WitnessCursor<R>;

    fn cursor<R: Read>(&self, _: R) -> Result<Self::Cursor<R>, Self::Error> {
        Err(WitnessError::UnexpectedOperation)
    }
}

impl KeyedCodec for WitnessCodec {
    type Key = Vec<u8>;
    type KeyedCursor<R: Read> = WitnessCursor<R>;

    fn keyed_cursor<R: Read>(&self, _: R) -> Result<Self::KeyedCursor<R>, Self::Error> {
        Err(WitnessError::UnexpectedOperation)
    }
}

impl<R: Read> CodecCursor for WitnessCursor<R> {
    type Record = u64;
    type Error = WitnessError;

    fn advance(&mut self) -> Result<bool, Self::Error> {
        Err(WitnessError::UnexpectedOperation)
    }

    fn with_current<Output>(
        &mut self,
        _: impl FnOnce(&u64) -> Output,
    ) -> Result<Option<Output>, Self::Error> {
        Err(WitnessError::UnexpectedOperation)
    }
}

impl<R: Read> KeyedCodecCursor<Vec<u8>> for WitnessCursor<R> {
    fn current_key(&self) -> Result<Option<Vec<u8>>, Self::Error> {
        Err(WitnessError::UnexpectedOperation)
    }
}

impl EncodeKeyedRun<u64> for WitnessCodec {
    type KeyedWriter<W: Write> = WitnessWriter<W>;

    fn keyed_writer<W: Write>(&self, _: W) -> Self::KeyedWriter<W> {
        WitnessWriter(std::marker::PhantomData)
    }
}

impl<W: Write> KeyedCodecWriter<u64, Vec<u8>> for WitnessWriter<W> {
    type Error = WitnessError;

    fn write_keyed(
        &mut self,
        entry: spillover::key::Keyed<&u64, &Vec<u8>>,
    ) -> Result<(), Self::Error> {
        match **entry.item() {
            32 => Err(WitnessError::OldRejected),
            31 => Err(WitnessError::NewRejected),
            value => Err(WitnessError::UnexpectedInput(value)),
        }
    }

    fn finish(self) -> Result<(), Self::Error> {
        Err(WitnessError::UnexpectedOperation)
    }
}

#[test]
fn keyed_from_inputs_preflushes_old_window_with_heap_and_scratch() {
    // The two key heaps and sort scratch alone require 1112 bytes.
    // On 64-bit layouts the singleton needs 329 bytes; omitting key heap
    // or sort scratch from the pair leaves 712 or 625 bytes, respectively.
    let mut merge_config = MergeConfig::default();
    merge_config.write_buffer_bytes = 1;
    let invalid_key = Cell::new(false);
    let mut sorter = spillover::sorter::Builder::new()
        .order(WitnessOrder)
        .keyed_codec(WitnessCodec)
        .chunk_sort(WitnessSort(&invalid_key))
        .merge_config(merge_config)
        .memory_budget(ByteLimit::new(1100).from_inputs())
        .build();

    sorter.push(32_u64).expect("first input fits");
    let result = sorter.push(31_u64);
    assert!(!invalid_key.get(), "witness keys must not be empty");
    assert!(
        matches!(
            result,
            Err(spillover::sorter::PushError::Run(MergeError::Codec(
                WitnessError::OldRejected
            )))
        ),
        "expected old-window rejection, got {result:?}"
    );
}

impl CompatibleWith<NumberCodec> for BorrowedNumberOrder<'_> {}

#[test]
fn bio_unkeyed_accepts_a_foreign_codec_and_borrowed_reversed_order() {
    let descending = Cell::new(false);
    let order = BorrowedNumberOrder(&descending);
    let mut sorter = Builder::new()
        .sort_by_unkeyed(Reverse(order))
        .codec(NumberCodec)
        .max_buffer_items(1)
        .build();
    for number in [2, 1, 3] {
        sorter.push(Number(number)).expect("stage");
    }
    let output = sorter.finish().expect("merge custom codec");
    let values: Vec<u8> = output.map(|row| row.expect("decode").0).collect();
    assert_eq!(values, [3, 2, 1]);
}

#[derive(Clone, Copy)]
struct SequenceRun;

impl Codec for SequenceRun {
    type Error = io::Error;
    type Cursor<R: Read> = ByteCursor<R>;

    fn cursor<R: Read>(&self, source: R) -> io::Result<Self::Cursor<R>> {
        ByteCodec.cursor(source)
    }
}

struct SequenceWriter<W>(ByteWriter<W>);

impl EncodeRun<SeqRecordView<'_>> for SequenceRun {
    type Writer<W: Write> = SequenceWriter<W>;

    fn writer<W: Write>(&self, dest: W) -> Self::Writer<W> {
        SequenceWriter(ByteWriter(dest))
    }
}

impl<W: Write> CodecWriter<SeqRecordView<'_>> for SequenceWriter<W> {
    type Error = io::Error;

    fn write(&mut self, record: &SeqRecordView<'_>) -> io::Result<()> {
        self.0.write(record.sequence())
    }

    fn finish(mut self) -> io::Result<()> {
        self.0.0.flush()
    }
}

impl EncodeRun<[u8]> for SequenceRun {
    type Writer<W: Write> = ByteWriter<W>;

    fn writer<W: Write>(&self, dest: W) -> Self::Writer<W> {
        ByteWriter(dest)
    }
}

struct ByBases;
impl CompatibleWith<SequenceRun> for ByBases {}
impl Compare<[u8]> for ByBases {
    fn compare(&self, a: &[u8], b: &[u8]) -> Ordering {
        a.cmp(b)
    }
}
impl Compare<SeqRecordView<'_>> for ByBases {
    fn compare(&self, a: &SeqRecordView<'_>, b: &SeqRecordView<'_>) -> Ordering {
        self.compare(a.sequence(), b.sequence())
    }
}

#[test]
fn unkeyed_arena_accepts_cursors_without_owned_output() {
    let mut arena = SeqRecordArena::new();
    macro_rules! check {
        ($limit:ident) => {{
            let mut sorter = Builder::new()
                .codec(SequenceRun)
                .sort_by_unkeyed(ByBases)
                .arena(&mut arena)
                .$limit(1)
                .build();
            for bases in [b"TG", b"AC", b"GA"] {
                let view = SeqRecordView::new(b"id", bases, b"!!");
                sorter.push(&view).expect("spill");
            }
            let sorted = sorter.finish().expect("merge");
            let mut seen = Vec::new();
            sorted
                .items()
                .try_for_each(|bases| {
                    seen.push(bases.to_vec());
                    Ok::<(), Infallible>(())
                })
                .expect("visit borrowed fields");
            assert_eq!(seen, [b"AC", b"GA", b"TG"]);
        }};
    }
    check!(max_buffer_items);
    check!(measured_budget);
}
