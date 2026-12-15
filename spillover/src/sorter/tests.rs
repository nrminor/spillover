use std::io::{BufWriter, Read, Write};

use proptest::{prelude::*, test_runner::FileFailurePersistence};

use crate::{
    chunk::{Sequential, SortMemory, SummarizeSortInput},
    codec::{CodecWriter, KeyedCodecCursor, KeyedCodecWriter, TakeOwned},
    compare::{Natural, Reverse},
    dedup::{AdjacentDedup, NoDedup},
    key::Owned,
};

use super::from_inputs::{Evidence, MemoryQuery};
use crate::SortedItemsError;

use super::*;

struct AdmissionStorage<'a> {
    values: Vec<u64>,
    failure: Option<&'a str>,
}

impl Buffer for AdmissionStorage<'_> {
    fn len(&self) -> usize {
        self.values.len()
    }
}

impl EstimateBufferMemory for AdmissionStorage<'_> {
    fn memory(&self) -> BufferMemory {
        let count = self.values.len();
        let bytes = count.saturating_mul(8);
        BufferMemory::new(count, bytes, bytes)
    }
}

impl<'a> ChunkBuffer for &'a mut AdmissionStorage<'_> {
    type Item = u64;
    type Items = &'a mut [u64];

    fn items(self) -> Self::Items {
        &mut self.values
    }

    fn clear(self) {
        self.values.clear();
    }
}

impl<'a> StageInput<&u64> for AdmissionStorage<'a> {
    type Error = &'a str;
    type Projection = BufferMemory;

    fn insert<E, F, Output>(&mut self, input: &u64, before: F) -> Result<Output, E>
    where
        E: From<Self::Error>,
        F: FnOnce(&mut Self, BufferMemory) -> Result<Output, E>,
    {
        let value = *input;
        let count = self.values.len().saturating_add(1);
        let bytes = count.saturating_mul(8);
        let projection = BufferMemory::new(count, bytes, bytes);
        let output = before(self, projection)?;
        if let Some(error) = self.failure {
            return Err(error.into());
        }
        let reserve_error: &'a str = "reserve";
        self.values.try_reserve(1).map_err(|_| reserve_error)?;
        self.values.push(value);
        Ok(output)
    }
}

impl<'a> StageInput<u64> for AdmissionStorage<'a> {
    type Error = &'a str;
    type Projection = BufferMemory;

    fn insert<E, F, Output>(&mut self, input: u64, before: F) -> Result<Output, E>
    where
        E: From<Self::Error>,
        F: FnOnce(&mut Self, BufferMemory) -> Result<Output, E>,
    {
        self.insert(&input, before)
    }
}

#[derive(Default)]
struct AdmissionRuns {
    runs: Vec<Vec<u64>>,
    fail: bool,
}

impl AccumulateItems<u64> for AdmissionRuns {
    type Error = &'static str;
    type Final = ();

    fn accumulate(&mut self, items: &mut [u64]) -> Result<(), Self::Error> {
        if self.fail {
            return Err("run");
        }
        self.runs.push(items.to_vec());
        Ok(())
    }

    fn finish(self) -> Result<(), Self::Error> {
        Ok(())
    }
}

#[test]
fn borrowed_count_admission_failure_boundaries() {
    let message = String::from("storage");
    let mut storage = AdmissionStorage {
        values: vec![1],
        failure: Some(&message),
    };
    let mut session = Session::new(
        WindowBuffer::borrowed(&mut storage),
        AdmissionRuns::default(),
    );
    let result = session.push_window_item(&2, 1);
    assert!(matches!(result, Err(PushError::Storage("storage"))));
    assert_eq!(session.accumulator.runs, [vec![1]]);
    assert!(session.buffer().is_empty());

    session.buffer.storage.values.push(3);
    session.accumulator.fail = true;
    let result = session.push_window_item(&4, 1);
    assert!(matches!(result, Err(PushError::Run("run"))));
    assert_eq!(session.buffer().values, [3]);
    assert_eq!(session.accumulator.runs, [vec![1]]);

    session.buffer.storage.values.clear();
    session.buffer.storage.failure = None;
    let result = session.push_window_item(&5, 1);
    assert!(matches!(result, Err(PushError::Run("run"))));
    assert_eq!(session.buffer().values, [5]);

    session.accumulator.fail = false;
    session.push_window_item(6, 2).expect("owned input");
    assert!(session.buffer().is_empty());
    assert_eq!(session.accumulator.runs, [vec![1], vec![5, 6]]);
}

#[test]
fn borrowed_keyed_storage_failure_does_not_install_accounting() {
    let message = String::from("storage");
    let mut storage = AdmissionStorage {
        values: Vec::new(),
        failure: None,
    };
    let accumulator = OrderedAccumulator {
        order: KeyOrder,
        codec: U64KeyedCodec,
        chunk_sort: Sequential,
        merge_config: MergeConfig::default(),
        runs: Vec::new(),
        pending: Vec::new(),
        accounting: ByteAccounting::empty(),
    };
    let mut session = Session::new(WindowBuffer::borrowed(&mut storage), accumulator);
    session
        .push_keyed_measured(&1, usize::MAX)
        .expect("first admission");
    let before = session.accumulator.accounting.clone();
    session.buffer.storage.failure = Some(&message);
    let result = session.push_keyed_measured(&2, usize::MAX);
    assert!(matches!(result, Err(PushError::Storage("storage"))));
    assert_eq!(session.buffer().values, [1]);
    assert_eq!(
        session.accumulator.accounting.missing_keys,
        before.missing_keys
    );
    assert_eq!(
        session.accumulator.accounting.derivation_scratch,
        before.derivation_scratch
    );

    let result = session.push_keyed_measured(&2, 1);
    assert!(matches!(result, Err(PushError::Storage("storage"))));
    assert!(session.buffer().is_empty());
    assert_eq!(session.accumulator.runs.len(), 1);
    assert_eq!(session.accumulator.accounting.derivation_scratch, 0);
}

fn populated_window() -> AdmissionStorage<'static> {
    AdmissionStorage {
        values: vec![99, 98],
        failure: None,
    }
}

#[test]
fn unkeyed_item_limit_uses_owned_window_storage() {
    let storage = populated_window();
    let allocation = storage.values.as_ptr();
    let holder = WindowBuffer::owned(storage);
    let builder = Builder::new()
        .order(Natural)
        .codec(U64Codec)
        .max_buffer_items(2);
    let mut sorter = builder.build_with(holder);

    assert!(sorter.session.buffer().is_empty());
    sorter.push(3_u64).expect("first input");
    assert_eq!(sorter.session.buffer().values.as_ptr(), allocation);
    sorter.push(1_u64).expect("spill first run");
    sorter.push(2_u64).expect("residual input");
    assert_eq!(sorter.session.buffer().values.as_ptr(), allocation);

    let output: Result<Vec<_>, _> = sorter.finish().expect("finish").collect();
    assert_eq!(output.expect("read output"), [1, 2, 3]);
}

#[test]
fn unkeyed_byte_limit_uses_owned_window_storage() {
    let holder = WindowBuffer::owned(populated_window());
    let builder = Builder::new()
        .order(Natural)
        .codec(U64Codec)
        .byte_limit(ByteLimit::new(usize::MAX));
    let mut sorter = builder.build_measured_with(holder);

    assert!(sorter.session.buffer().is_empty());
    sorter.push(2_u64).expect("first input");
    sorter.push(1_u64).expect("second input");
    assert_eq!(sorter.session.buffer().values, [2, 1]);

    let output: Result<Vec<_>, _> = sorter.finish().expect("finish").collect();
    assert_eq!(output.expect("read output"), [1, 2]);
}

#[test]
fn keyed_item_limit_uses_owned_window_storage() {
    let holder = WindowBuffer::owned(populated_window());
    let builder = Builder::new()
        .order(KeyOrder)
        .keyed_codec(U64KeyedCodec)
        .max_buffer_items(2);
    let mut sorter = builder.build_keyed_with(holder);

    assert!(sorter.session.buffer().is_empty());
    sorter.push(3_u64).expect("first input");
    sorter.push(1_u64).expect("spill first run");
    sorter.push(2_u64).expect("residual input");
    assert_eq!(sorter.session.buffer().values, [2]);

    let output: Result<Vec<_>, _> = sorter.finish().expect("finish").collect();
    assert_eq!(output.expect("read output"), [1, 2, 3]);
}

fn assert_keyed_measured_window<H: BorrowMut<AdmissionStorage<'static>>>(
    holder: WindowBuffer<AdmissionStorage<'static>, H>,
) {
    let builder = Builder::new()
        .order(KeyOrder)
        .keyed_codec(U64KeyedCodec)
        .byte_limit(ByteLimit::new(usize::MAX));
    let mut sorter = builder.build_keyed_measured_with(holder);

    assert!(sorter.session.buffer().is_empty());
    sorter.push(&2_u64).expect("first input");
    sorter.push(&1_u64).expect("second input");
    assert_eq!(sorter.session.buffer().values, [2, 1]);

    let output: Result<Vec<_>, _> = sorter.finish().expect("finish").collect();
    assert_eq!(output.expect("read output"), [1, 2]);
}

#[test]
fn keyed_byte_limit_infers_owned_and_borrowed_window_holders() {
    assert_keyed_measured_window(WindowBuffer::owned(populated_window()));

    let mut storage = populated_window();
    assert_keyed_measured_window(WindowBuffer::borrowed(&mut storage));
    assert!(storage.is_empty());
}

#[test]
fn keyed_reservation_failure_preserves_pending_and_accounting() {
    let mut sorter = Builder::new()
        .order(KeyOrder)
        .keyed_codec(U64KeyedCodec)
        .max_buffer_items(2)
        .build();
    sorter.push(3_u64).expect("first input");
    let comparison = KeyedEntryCompare::new(&sorter.session.buffer.items, &KeyOrder);
    comparison.prepare_missing_keys(&mut sorter.session.accumulator.pending);
    FAIL_KEY_RESERVATION.with(|failure| failure.set(true));
    let result = sorter.push(1);
    assert!(matches!(
        result,
        Err(PushError::Run(MergeError::Buffer(
            BufferError::CapacityOverflow
        )))
    ));
    assert_eq!(sorter.session.buffer.items, [3, 1]);
    assert_eq!(sorter.session.accumulator.pending.len(), 1);
    let entry = sorter
        .session
        .accumulator
        .pending
        .first()
        .expect("retained key");
    assert_eq!((*entry.item(), *entry.stored_key()), (0, 3));
    assert!(sorter.session.accumulator.runs.is_empty());

    // Owned storage retains slot identity on this retry, unlike arbitrary adapters.
    sorter.session.commit().expect("retry owned buffer");
    assert!(sorter.session.accumulator.pending.is_empty());
    sorter.push(2).expect("new chunk");
    let output = sorter.finish().expect("finish");
    let values: Vec<_> = output.map(|value| value.expect("record")).collect();
    assert_eq!(values, [1, 2, 3]);
}

#[test]
fn keyed_reservation_failure_leaves_byte_accounting_unchanged_and_reaches_finish() {
    let mut accumulator = OrderedAccumulator {
        order: KeyOrder,
        codec: U64KeyedCodec,
        chunk_sort: Sequential,
        merge_config: MergeConfig::default(),
        runs: Vec::new(),
        pending: Vec::new(),
        accounting: ByteAccounting::empty(),
    };
    accumulator
        .accounting
        .include_key(&KeyMemory::retained_heap(7).with_derivation_scratch(9));
    let before = accumulator.accounting.clone();
    let mut items = [4_u64];
    FAIL_KEY_RESERVATION.with(|failure| failure.set(true));
    let result = accumulator.accumulate(&mut items);
    assert!(matches!(
        result,
        Err(MergeError::Buffer(BufferError::CapacityOverflow))
    ));
    assert_eq!(accumulator.accounting.retained_keys, before.retained_keys);
    assert_eq!(accumulator.accounting.missing_keys, before.missing_keys);
    assert_eq!(
        accumulator.accounting.derivation_scratch,
        before.derivation_scratch
    );
    assert!(accumulator.pending.is_empty());

    let mut sorter = Builder::new()
        .order(KeyOrder)
        .keyed_codec(U64KeyedCodec)
        .max_buffer_items(2)
        .build();
    sorter.push(4_u64).expect("input");
    FAIL_KEY_RESERVATION.with(|failure| failure.set(true));
    let result = sorter.finish();
    assert!(matches!(
        result,
        Err(MergeError::Buffer(BufferError::CapacityOverflow))
    ));
}

#[test]
fn stage_owned_and_vec_admission() {
    let mut owned = OwnedBuffer::new(Some(Box::new(|value: &u32| {
        usize::try_from(*value).unwrap_or(0)
    })));
    let rejected: Result<(), BufferError> =
        owned.insert(4, |_, _| Err(BufferError::CapacityOverflow));
    assert!(rejected.is_err());
    assert_eq!(owned.items.capacity(), 0);
    assert_eq!(owned.active_bytes, 0);
    let result: Result<usize, BufferError> = owned.insert(7, |buffer, projection| {
        assert!(buffer.is_empty());
        assert_eq!(projection.item_count(), 1);
        Ok(19)
    });
    assert_eq!(result.expect("owned admission succeeds"), 19);
    assert_eq!(owned.items, [7]);
    assert_eq!(owned.active_bytes, 7);

    let mut values = Vec::new();
    let result: Result<&str, BufferError> = StageInput::insert(&mut values, 2, |_, ()| Ok("done"));
    assert_eq!(result.expect("vector admission succeeds"), "done");
    assert_eq!(values, [2]);
}

#[derive(Clone, Copy)]
struct U64Codec;

struct DoubleVisits<S>(S);

struct GrowingSummarySort;

struct KeyOrder;

impl Compare<u64> for KeyOrder {
    fn compare(&self, left: &u64, right: &u64) -> std::cmp::Ordering {
        left.cmp(right)
    }
}

impl crate::key::KeyedOrder for KeyOrder {
    type StoredKey = u8;

    fn compare_keys(&self, left: &u8, right: &u8) -> std::cmp::Ordering {
        left.cmp(right)
    }
}

impl crate::key::DeriveKey<u64> for KeyOrder {
    fn derive_key(&self, item: &u64) -> u8 {
        u8::try_from(*item).expect("test key fits in a byte")
    }
}

impl crate::key::EstimateKeyMemory<u64> for KeyOrder {
    fn estimate_key_memory(&self, _: &u64) -> crate::key::KeyMemory {
        crate::key::KeyMemory::NONE.with_derivation_scratch(100)
    }
}

impl<C: Compare<crate::key::Keyed<usize, u8>> + ?Sized> ChunkSorter<crate::key::Keyed<usize, u8>, C>
    for GrowingSummarySort
{
    fn sort(&self, items: &mut [crate::key::Keyed<usize, u8>], order: &C) {
        Sequential.sort(items, order);
    }
}

impl EstimateSortMemory<crate::key::Keyed<usize, u8>, usize> for GrowingSummarySort {
    fn sort_memory(&self, _: usize, _: &usize) -> SortMemory {
        SortMemory::temporary(80)
    }
}

impl ChunkSorter<u64, Natural> for GrowingSummarySort {
    fn sort(&self, items: &mut [u64], order: &Natural) {
        Sequential.sort(items, order);
    }
}

impl SortMemorySummary for GrowingSummarySort {
    type Summary = usize;

    fn summary(&self) -> usize {
        0
    }

    fn summary_allowance(&self, _: Option<&usize>) -> (usize, usize) {
        (0, 0)
    }
}

impl SummarizeSortInput<u64> for GrowingSummarySort {
    fn summarize(&self, _: &u64) -> usize {
        1
    }

    fn summary_allowance_for(&self, _: &usize, _: &u64) -> (usize, usize) {
        (0, 0)
    }
}

impl SummarizeSortInput<Vec<u8>> for GrowingSummarySort {
    fn summarize(&self, _: &Vec<u8>) -> usize {
        1
    }

    fn summary_allowance_for(&self, _: &usize, _: &Vec<u8>) -> (usize, usize) {
        (0, 0)
    }
}

impl EstimateSortMemory<Vec<u8>, usize> for GrowingSummarySort {
    fn sort_memory(&self, _: usize, _: &usize) -> SortMemory {
        SortMemory::NONE
    }
}

impl EstimateSortMemory<u64, usize> for GrowingSummarySort {
    fn sort_memory(&self, _: usize, summary: &usize) -> SortMemory {
        if *summary >= 2 {
            SortMemory::temporary(100)
        } else {
            SortMemory::NONE
        }
    }
}

impl<S: VisitSortedItems> VisitSortedItems for DoubleVisits<S> {
    type Record = S::Record;
    type Error = S::Error;

    fn visit_items<F, E>(self, mut sink: F) -> Result<(), SortedItemsError<S::Error, E>>
    where
        F: FnMut(&S::Record) -> Result<(), E>,
    {
        self.0.visit_items(|record| {
            sink(record)?;
            sink(record)
        })
    }
}

#[derive(Clone, Copy)]
struct U64KeyedCodec;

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

    fn with_current<F>(
        &mut self,
        f: impl FnOnce(&Self::Record) -> F,
    ) -> Result<Option<F>, Self::Error> {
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

impl Codec for U64KeyedCodec {
    type Error = std::io::Error;
    type Cursor<R: Read> = U64Reader<R>;

    fn cursor<R: Read>(&self, source: R) -> Result<U64Reader<R>, Self::Error> {
        Ok(U64Reader {
            inner: source,
            current: None,
        })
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

impl crate::codec::DeriveKey<u64> for U64KeyedCodec {
    fn derive_key(&self, item: &u64) -> u8 {
        u8::try_from(*item / 10).expect("test values should fit in u8")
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

type U64Sorter = Sorter<u64, Owned<fn(&u64) -> u64>, U64Codec, Natural, NoDedup, Sequential>;

const IDENTITY_KEY: fn(&u64) -> u64 = |value| *value;

#[allow(clippy::type_complexity)]
type U64KeyedSorter =
    Sorter<u64, Owned<fn(&u64) -> u64>, U64KeyedCodec, Natural, NoDedup, Sequential, Keyed>;

fn u64_sorter(max_items: usize) -> U64Sorter {
    Builder::new()
        .key(Owned(IDENTITY_KEY))
        .codec(U64Codec)
        .max_buffer_items::<u64>(max_items)
        .build()
}

fn u64_keyed_sorter(max_items: usize) -> U64KeyedSorter {
    Builder::new()
        .key(Owned(IDENTITY_KEY))
        .keyed_codec(U64KeyedCodec)
        .max_buffer_items::<u64>(max_items)
        .build()
}

#[allow(clippy::type_complexity)]
fn u64_accumulator(
    config: MergeConfig,
) -> RunAccumulator<Owned<fn(&u64) -> u64>, U64Codec, Natural, Sequential, Unkeyed> {
    RunAccumulator::new(Owned(IDENTITY_KEY), U64Codec, Natural, Sequential, config)
}

#[allow(clippy::type_complexity)]
fn u64_keyed_accumulator(
    config: MergeConfig,
) -> RunAccumulator<Owned<fn(&u64) -> u64>, U64KeyedCodec, Natural, Sequential, Keyed> {
    RunAccumulator::new(
        Owned(IDENTITY_KEY),
        U64KeyedCodec,
        Natural,
        Sequential,
        config,
    )
}

#[allow(clippy::type_complexity)]
fn u64_session(
    config: MergeConfig,
) -> Session<
    OwnedBuffer<u64>,
    RunAccumulator<Owned<fn(&u64) -> u64>, U64Codec, Natural, Sequential, Unkeyed>,
> {
    Session::new(
        OwnedBuffer::new(Some(Box::new(|_| 8))),
        u64_accumulator(config),
    )
}

#[allow(clippy::type_complexity)]
fn collect_unkeyed(
    merged: RunMerge<U64Codec, KeyCompare<Owned<fn(&u64) -> u64>, Natural>>,
) -> Vec<u64> {
    merged.map(|r| r.expect("read")).collect()
}

#[allow(clippy::type_complexity)]
fn collect_keyed(
    merged: KeyedRunMerge<U64KeyedCodec, Natural, KeyCompare<Owned<fn(&u64) -> u64>, Natural>>,
) -> Vec<u64> {
    merged.map(|r| r.expect("read")).collect()
}

struct TestVisitable {
    items: Vec<u64>,
}

impl VisitSortedItems for TestVisitable {
    type Record = u64;
    type Error = std::convert::Infallible;

    fn visit_items<F, FE>(self, mut f: F) -> Result<(), SortedItemsError<Self::Error, FE>>
    where
        F: FnMut(&u64) -> Result<(), FE>,
    {
        for item in self.items {
            f(&item).map_err(SortedItemsError::Sink)?;
        }

        Ok(())
    }
}

#[test]
fn sort_single_item() {
    let mut sorter = u64_sorter(100);
    sorter.push(42).expect("push");
    let results: Vec<u64> = sorter
        .finish()
        .expect("finish")
        .map(|r| r.expect("read"))
        .collect();
    assert_eq!(results, vec![42]);
}

#[test]
fn unkeyed_accumulator_sorts_and_finalizes_multiple_runs() {
    let mut accumulator = u64_accumulator(MergeConfig::default());
    let mut first = vec![9, 3, 7];
    let mut second = vec![8, 1, 5];

    accumulator.accumulate(&mut first).expect("first run");
    accumulator.accumulate(&mut second).expect("second run");
    assert_eq!(accumulator.runs.len(), 2);

    let merged = accumulator.finish().expect("finish");
    assert_eq!(collect_unkeyed(merged), vec![1, 3, 5, 7, 8, 9]);
}

#[test]
fn keyed_accumulator_sorts_and_finalizes_multiple_runs() {
    let mut accumulator = u64_keyed_accumulator(MergeConfig::default());
    let mut first = vec![24, 11, 19];
    let mut second = vec![12, 25, 18];

    accumulator.accumulate(&mut first).expect("first run");
    accumulator.accumulate(&mut second).expect("second run");
    assert_eq!(accumulator.runs.len(), 2);

    let merged = accumulator.finish().expect("finish");
    assert_eq!(collect_keyed(merged), vec![11, 12, 18, 19, 24, 25]);
}

#[test]
fn empty_accumulator_finalizes_to_empty_output() {
    let accumulator = u64_accumulator(MergeConfig::default());
    assert_eq!(accumulator.runs.len(), 0);

    let merged = accumulator.finish().expect("finish");
    assert!(collect_unkeyed(merged).is_empty());
}

#[test]
fn empty_keyed_accumulator_finalizes_to_empty_output() {
    let accumulator = u64_keyed_accumulator(MergeConfig::default());
    assert_eq!(accumulator.runs.len(), 0);

    let merged = accumulator.finish().expect("finish");
    assert!(collect_keyed(merged).is_empty());
}

#[test]
fn failed_accumulation_registers_zero_runs() {
    let temp_dir = tempfile::tempdir().expect("create temp dir");
    let config = MergeConfig {
        temp_dir: Some(temp_dir.path().join("missing")),
        ..MergeConfig::default()
    };
    let mut accumulator = u64_accumulator(config);
    let mut items = vec![3, 1, 2];

    let result = accumulator.accumulate(&mut items);
    assert!(matches!(result, Err(MergeError::Io(_))));
    assert_eq!(accumulator.runs.len(), 0);
}

#[test]
fn failed_keyed_accumulation_registers_zero_runs() {
    let temp_dir = tempfile::tempdir().expect("create temp dir");
    let config = MergeConfig {
        temp_dir: Some(temp_dir.path().join("missing")),
        ..MergeConfig::default()
    };
    let mut accumulator = u64_keyed_accumulator(config);
    let mut items = vec![24, 11, 19];

    let result = accumulator.accumulate(&mut items);
    assert!(matches!(result, Err(MergeError::Io(_))));
    assert_eq!(accumulator.runs.len(), 0);
}

#[test]
fn successful_session_commit_registers_one_run_and_clears_owned_buffer() {
    let mut session = u64_session(MergeConfig::default());
    for item in [3, 1, 2] {
        let result: Result<(), BufferError> = session.buffer.insert(item, |_, _| Ok(()));
        result.expect("admit item");
    }
    let capacity = session.buffer.items.capacity();

    session.commit().expect("commit");

    assert_eq!(session.accumulator.runs.len(), 1);
    assert!(session.buffer.items.is_empty());
    assert_eq!(session.buffer.active_bytes, 0);
    assert_eq!(session.buffer.items.capacity(), capacity);
}

#[test]
fn failed_session_commit_keeps_items_accounting_and_registers_no_run() {
    let temp_dir = tempfile::tempdir().expect("create temp dir");
    let config = MergeConfig {
        temp_dir: Some(temp_dir.path().join("missing")),
        ..MergeConfig::default()
    };
    let mut session = u64_session(config);
    for item in [3, 1, 2] {
        let result: Result<(), BufferError> = session.buffer.insert(item, |_, _| Ok(()));
        result.expect("admit item");
    }

    let result = session.commit();

    assert!(matches!(result, Err(MergeError::Io(_))));
    assert_eq!(session.accumulator.runs.len(), 0);
    assert_eq!(session.buffer.items.len(), 3);
    assert_eq!(session.buffer.active_bytes, 24);

    let mut retained = session.buffer.items.clone();
    retained.sort_unstable();
    assert_eq!(retained, vec![1, 2, 3]);
}

#[test]
fn session_finish_includes_nonempty_residual_chunk() {
    let mut session = u64_session(MergeConfig::default());
    for item in [5, 1, 3] {
        let result: Result<(), BufferError> = session.buffer.insert(item, |_, _| Ok(()));
        result.expect("admit item");
    }

    let merged = session.finish().expect("finish");

    assert_eq!(collect_unkeyed(merged), vec![1, 3, 5]);
}

#[test]
fn empty_session_commit_leaves_zero_private_runs() {
    let mut session = u64_session(MergeConfig::default());

    session.commit().expect("commit");

    assert_eq!(session.accumulator.runs.len(), 0);
    assert!(session.buffer.items.is_empty());
    assert_eq!(session.buffer.active_bytes, 0);
}

#[test]
fn empty_finish_creates_no_temp_run_artifact() {
    let temp_dir = tempfile::tempdir().expect("create temp dir");
    let sorter = Builder::new()
        .key(Owned(IDENTITY_KEY))
        .codec(U64Codec)
        .max_buffer_items::<u64>(2)
        .merge_config(MergeConfig {
            temp_dir: Some(temp_dir.path().to_path_buf()),
            ..MergeConfig::default()
        })
        .build();

    let mut results = sorter.finish().expect("finish").map(|r| r.expect("read"));
    let artifacts = std::fs::read_dir(temp_dir.path())
        .expect("read temp dir")
        .count();

    assert!(results.next().is_none());
    assert_eq!(artifacts, 0);
}

#[test]
fn unkeyed_public_push_commits_through_session() {
    let mut sorter = u64_sorter(2);

    sorter.push(2).expect("push");
    sorter.push(1).expect("push");

    assert_eq!(sorter.session.accumulator.runs.len(), 1);
    assert!(sorter.session.buffer.items.is_empty());
    assert_eq!(sorter.session.buffer.active_bytes, 0);
}

#[test]
fn keyed_public_push_commits_through_session() {
    let mut sorter = u64_keyed_sorter(2);

    sorter.push(22).expect("push");
    sorter.push(11).expect("push");

    assert_eq!(sorter.session.accumulator.runs.len(), 1);
    assert!(sorter.session.buffer.items.is_empty());
    assert_eq!(sorter.session.buffer.active_bytes, 0);
}

#[test]
fn typed_item_limit_replaces_byte_limit_and_previous_item_limit() {
    let mut sorter = Builder::new()
        .order(Natural)
        .codec(U64Codec)
        .memory_budget(ByteLimit::new(1 << 20))
        .item_limit(ItemLimit::new(9))
        .item_limit(ItemLimit::new(2))
        .build();

    sorter.push(2_u64).expect("first push");
    assert!(sorter.session.accumulator.runs.is_empty());
    sorter.push(1).expect("threshold push");
    assert_eq!(sorter.session.accumulator.runs.len(), 1);
    assert!(sorter.session.buffer.items.is_empty());

    let records: Result<Vec<u64>, _> = sorter.finish().expect("finish").collect();
    assert_eq!(records.expect("decode"), [1, 2]);
}

#[test]
fn typed_byte_limit_replaces_item_limit_and_previous_byte_limit() {
    let mut sorter = Builder::new()
        .order(Natural)
        .codec(U64Codec)
        .max_buffer_items(1)
        .byte_limit(ByteLimit::new(0))
        .byte_limit(ByteLimit::new(1 << 20))
        .build();

    sorter.push(2_u64).expect("first push");
    sorter.push(1).expect("second push");
    assert!(sorter.session.accumulator.runs.is_empty());
    assert_eq!(sorter.session.buffer.items, [2, 1]);

    let records: Result<Vec<u64>, _> = sorter.finish().expect("finish").collect();
    assert_eq!(records.expect("decode"), [1, 2]);
}

#[test]
fn item_count_sorter_carries_no_byte_sizing_operation() {
    let mut sorter = u64_sorter(3);

    sorter.push(10).expect("push");

    assert!(sorter.session.buffer.item_size.is_none());
    assert_eq!(sorter.session.buffer.active_bytes, 0);
    assert_eq!(sorter.session.buffer.items, vec![10]);
}

#[test]
fn byte_budget_sorter_accounts_and_commits_at_existing_threshold() {
    let mut sorter = Builder::new()
        .key(Owned(IDENTITY_KEY))
        .codec(U64Codec)
        .memory_budget::<u64>(10, |v| usize::try_from(*v).expect("test value fits usize"))
        .build();

    sorter.push(4).expect("first push");
    assert_eq!(sorter.session.accumulator.runs.len(), 0);
    assert_eq!(sorter.session.buffer.active_bytes, 4);
    assert_eq!(sorter.session.buffer.items, vec![4]);

    sorter.push(5).expect("second push");
    assert_eq!(sorter.session.accumulator.runs.len(), 0);
    assert_eq!(sorter.session.buffer.active_bytes, 9);
    assert_eq!(sorter.session.buffer.items, vec![4, 5]);

    sorter.push(1).expect("threshold push");
    assert_eq!(sorter.session.accumulator.runs.len(), 1);
    assert!(sorter.session.buffer.items.is_empty());
    assert_eq!(sorter.session.buffer.active_bytes, 0);
    assert!(sorter.session.buffer.item_size.is_some());
}

fn synthetic_item_size(value: u64) -> usize {
    match value {
        1 => usize::MAX - 1,
        2 => 2,
        3 => usize::MAX,
        _ => 1,
    }
}

#[test]
fn item_size_threshold_spills_and_resets_when_the_total_reaches_or_exceeds_max() {
    let mut sorter = Builder::new()
        .key(Owned(IDENTITY_KEY))
        .codec(U64Codec)
        .memory_budget(usize::MAX, |value| synthetic_item_size(*value))
        .build();

    sorter
        .push(3)
        .expect("insert and spill the item whose reported size equals the maximum budget");
    assert_eq!(sorter.session.accumulator.runs.len(), 1);
    assert_eq!(sorter.session.buffer.active_bytes, 0);
    assert!(sorter.session.buffer.items.is_empty());

    sorter
        .push(1)
        .expect("buffer the item whose reported size is one byte below the maximum budget");
    assert_eq!(sorter.session.buffer.active_bytes, usize::MAX - 1);
    assert_eq!(sorter.session.buffer.items, [1]);
    assert_eq!(sorter.session.accumulator.runs.len(), 1);

    sorter
        .push(2)
        .expect("insert the two-byte item and spill when the sum exceeds the maximum budget");
    assert_eq!(sorter.session.accumulator.runs.len(), 2);
    assert_eq!(sorter.session.buffer.active_bytes, 0);
    assert!(sorter.session.buffer.items.is_empty());

    sorter
        .push(4)
        .expect("buffer a one-byte item after the overflowing spill clears the total");
    assert_eq!(sorter.session.buffer.active_bytes, 1);
    assert_eq!(sorter.session.buffer.items, [4]);
    assert_eq!(sorter.session.accumulator.runs.len(), 2);

    let output = sorter
        .finish()
        .expect("finish the maximum-budget sort after two spills");
    let items: Result<Vec<u64>, _> = output.collect();
    assert_eq!(
        items.expect("read the four items from the maximum-budget sort"),
        [1, 2, 3, 4]
    );
}

#[test]
fn failed_spill_at_the_item_size_threshold_retains_the_items_and_saturated_total() {
    let temp_dir = tempfile::tempdir().expect("create parent directory for the missing spill path");
    let config = MergeConfig {
        temp_dir: Some(temp_dir.path().join("missing")),
        ..MergeConfig::default()
    };
    let mut sorter = Builder::new()
        .key(Owned(IDENTITY_KEY))
        .codec(U64Codec)
        .memory_budget(usize::MAX, |value| synthetic_item_size(*value))
        .merge_config(config)
        .build();

    sorter
        .push(1)
        .expect("buffer the first item without writing to the missing spill directory");
    let result = sorter.push(2);
    assert!(
        matches!(&result, Err(PushError::Run(MergeError::Io(error))) if error.kind() == std::io::ErrorKind::NotFound),
        "exceeding the maximum budget must trigger a spill to the missing directory; got {result:?}"
    );
    assert!(sorter.session.accumulator.runs.is_empty());
    assert_eq!(sorter.session.buffer.active_bytes, usize::MAX);
    let retained = {
        let mut items = sorter.session.buffer.items.clone();
        items.sort_unstable();
        items
    };
    assert_eq!(retained, [1, 2]);
}

#[test]
fn modeled_unkeyed_peak_includes_each_simultaneously_live_phase() {
    // Each row lists insertion storage, spill storage, retained workspace,
    // sort scratch, writer buffer, and the independently calculated peak.
    // Growth: 20 + 3 = 23; sort: 10 + 3 + 4 = 17;
    // write: 10 + 3 + 6 = 19. Other rows make sort or write decisive.
    let cases = [
        (20, 10, 3, 4, 6, 23),
        (10, 10, 3, 9, 6, 22),
        (10, 10, 3, 4, 12, 25),
    ];

    for (insertion, spill, retained, scratch, writer, expected) in cases {
        let report = BufferMemory::new(1, insertion, spill);
        let sort = crate::chunk::SortMemory::retained(retained).with_scratch(scratch);
        let peak = unkeyed_peak(&report, &sort, writer);

        assert_eq!(
            peak, expected,
            "modeled phase peak: insertion={insertion}, spill={spill}, retained={retained}, scratch={scratch}, writer={writer}"
        );
    }

    let report = BufferMemory::new(1, usize::MAX - 1, usize::MAX - 1);
    let sort = crate::chunk::SortMemory::retained(3);
    assert_eq!(
        unkeyed_peak(&report, &sort, 0),
        usize::MAX,
        "unrepresentable modeled cost saturates"
    );
}

#[test]
fn summary_projection_is_rebuilt_after_preflush() {
    // One item occupies 8 bytes and needs one writer byte. Two items
    // require 16 + 100 scratch = 116, forcing a preflush at budget 100.
    // Afterward the fresh singleton has no scratch and must stay buffered.
    let config = MergeConfig {
        write_buffer_bytes: 1,
        ..MergeConfig::default()
    };
    let mut sorter = Builder::new()
        .order(Natural)
        .codec(U64Codec)
        .chunk_sort(GrowingSummarySort)
        .merge_config(config)
        .memory_budget(ByteLimit::new(100).from_inputs())
        .build();

    sorter.push(1_u64).expect("admit first summary input");
    sorter.push(2_u64).expect("preflush first summary input");

    assert_eq!(
        sorter.session.accumulator.runs.len(),
        1,
        "the old window is spilled once"
    );
    assert_eq!(
        sorter.session.buffer.items,
        [2],
        "the fresh singleton remains buffered"
    );
    assert_eq!(
        sorter.session.accumulator.accounting,
        Some(1),
        "the fresh summary excludes the old window"
    );
}

#[test]
fn contextual_failed_admission_does_not_install_summary() {
    let config = MergeConfig {
        write_buffer_bytes: 1,
        ..MergeConfig::default()
    };
    let mut sorter = Builder::new()
        .order(Natural)
        .codec(U64Codec)
        .chunk_sort(GrowingSummarySort)
        .merge_config(config)
        .memory_budget(ByteLimit::new(1000).from_inputs())
        .build();
    sorter.push(1_u64).expect("first admission");

    FAIL_OWNED_ADMISSION.with(|fail| fail.set(true));
    let result = sorter.push(2);
    assert!(matches!(
        result,
        Err(PushError::Storage(BufferError::CapacityOverflow))
    ));
    assert_eq!(sorter.session.buffer.items, [1]);
    assert_eq!(sorter.session.accumulator.accounting, Some(1));
    assert!(sorter.session.accumulator.runs.is_empty());

    FAIL_OWNED_ADMISSION.with(|fail| fail.set(true));
    let result = sorter.session.push_contextual(2, 100);
    assert!(matches!(
        result,
        Err(PushError::Storage(BufferError::CapacityOverflow))
    ));
    assert!(sorter.session.buffer.items.is_empty());
    assert_eq!(sorter.session.accumulator.accounting, None);
    assert_eq!(sorter.session.accumulator.runs.len(), 1);
}

#[test]
fn replacement_overlap_controls_admission_at_its_boundary() {
    // Four occupied u64 slots use 32 bytes. Growing to eight slots
    // overlaps the old 32 and new 64 bytes; five occupied slots plus
    // the one-byte writer need only 41 bytes.
    for budget in [95, 96, 97] {
        let config = MergeConfig {
            write_buffer_bytes: 1,
            ..MergeConfig::default()
        };
        let mut sorter = Builder::new()
            .order(Natural)
            .codec(U64Codec)
            .merge_config(config)
            .memory_budget(ByteLimit::new(budget))
            .build();

        for value in 0_u64..5 {
            sorter.push(value).unwrap_or_else(|error| {
                panic!("admit replacement-overlap item {value}: budget={budget}: {error:?}")
            });
        }

        let expected_runs = usize::from(budget <= 96);
        assert_eq!(
            sorter.session.accumulator.runs.len(),
            expected_runs,
            "replacement-overlap preflush: budget={budget}, modeled peak=96"
        );
        let expected = if expected_runs == 1 {
            vec![4]
        } else {
            vec![0, 1, 2, 3, 4]
        };
        assert_eq!(
            sorter.session.buffer.items, expected,
            "replacement-overlap window: budget={budget}"
        );
    }
}

#[test]
fn zero_budget_admits_and_spills_an_oversized_singleton() {
    let mut sorter = Builder::new()
        .order(Natural)
        .codec(U64Codec)
        .memory_budget(ByteLimit::new(0))
        .build();

    sorter
        .push(7_u64)
        .expect("admit oversized singleton at zero budget");

    assert_eq!(
        sorter.session.accumulator.runs.len(),
        1,
        "oversized singleton spills"
    );
    assert!(
        sorter.session.buffer.items.is_empty(),
        "successful spill retires the active window"
    );
    let output: Result<Vec<_>, _> = sorter
        .finish()
        .expect("finish oversized singleton")
        .collect();
    assert_eq!(output.expect("decode oversized singleton"), [7]);
}

#[test]
fn keyed_summary_admission_counts_derivation_scratch_once() {
    // One u64 and one keyed entry remain live while deriving its key.
    // Their 8 + entry bytes overlap 100 derivation scratch. The alternate
    // sorting phase overlaps 80 scratch, and writing overlaps one byte.
    let entry_bytes = std::mem::size_of::<crate::key::Keyed<usize, u8>>();
    let peak = 8 + entry_bytes + 100;
    for budget in [peak - 1, peak, peak + 1] {
        let config = MergeConfig {
            write_buffer_bytes: 1,
            ..MergeConfig::default()
        };
        let mut sorter = Builder::new()
            .order(KeyOrder)
            .keyed_codec(U64KeyedCodec)
            .chunk_sort(GrowingSummarySort)
            .merge_config(config)
            .memory_budget(ByteLimit::new(budget).from_inputs())
            .build();

        sorter.push(7_u64).unwrap_or_else(|error| {
            panic!("admit keyed summary singleton: peak={peak}, budget={budget}: {error:?}")
        });

        let expected_runs = usize::from(budget <= peak);
        assert_eq!(
            sorter.session.accumulator.runs.len(),
            expected_runs,
            "key derivation threshold: peak={peak}, budget={budget}"
        );
        assert_eq!(
            sorter.session.buffer.items.len(),
            1 - expected_runs,
            "keyed active window: peak={peak}, budget={budget}"
        );
        let output: Result<Vec<_>, _> = sorter
            .finish()
            .expect("finish keyed summary singleton")
            .collect();
        assert_eq!(
            output.expect("decode keyed summary singleton"),
            [7],
            "keyed ownership preserved: budget={budget}"
        );
    }
}

#[test]
fn owned_payload_moves_from_pending_input_into_the_active_window_once() {
    let config = MergeConfig {
        write_buffer_bytes: 1,
        ..MergeConfig::default()
    };
    let accumulator = UnkeyedAccumulator {
        order: Natural,
        codec: U64Codec,
        chunk_sort: GrowingSummarySort,
        merge_config: config,
        runs: Vec::new(),
        accounting: None,
    };
    let buffer: OwnedBuffer<Vec<u8>> = OwnedBuffer::new(None);
    let mut session = Session::new(buffer, accumulator);
    let first = Vec::<u8>::with_capacity(8);
    let first_heap = first.get_heap_size();
    let first_input = MeasuredInput {
        input: first,
        heap: first_heap,
    };
    let first_result: Result<usize, BufferError> = session.buffer.insert(first_input, |_, _| Ok(1));
    let first_summary = first_result.expect("admit first");
    session.accumulator.accounting = Some(first_summary);
    let second = Vec::<u8>::with_capacity(16);
    let second_heap = second.get_heap_size();
    let incoming = MeasuredInput {
        input: second,
        heap: second_heap,
    };

    // Replacing one vector slot by two overlaps 1 + 2 slots and both
    // payloads. After transfer only two slots and the same payloads remain.
    let slot = std::mem::size_of::<Vec<u8>>();
    let accumulator = &session.accumulator;
    let result: Result<usize, BufferError> = session.buffer.insert(incoming, |_, projection| {
        let query: MemoryQuery<'_, Vec<u8>, _> = MemoryQuery {
            accumulator,
            evidence: Evidence::Projected(&2),
            storage: projection,
            summary_heap: 0,
        };
        Ok(query.peak_bytes())
    });
    let projected = result.expect("admit second");
    assert_eq!(
        projected,
        3 * slot + first_heap + second_heap,
        "pending input and replacement storage overlap"
    );
    session.accumulator.accounting = Some(2);
    let current = session.heap_report().memory();
    assert_eq!(
        current.spill_peak_bytes,
        2 * slot + first_heap + second_heap,
        "transferred payload is counted once"
    );
    assert_eq!(
        session.buffer.active_bytes,
        first_heap + second_heap,
        "both owned payloads remain in the active window"
    );
}

#[test]
fn sorted_items_visits_items_in_order() {
    let mut visited = Vec::new();
    Sorted::new(TestVisitable {
        items: vec![1, 2, 3],
    })
    .items()
    .try_for_each(|item| {
        visited.push(*item);
        Ok::<(), std::convert::Infallible>(())
    })
    .expect("visit items");

    assert_eq!(visited, vec![1, 2, 3]);
}

#[test]
fn sorted_items_stops_on_visitor_error() {
    #[derive(Debug, PartialEq, Eq)]
    struct SinkError;

    impl std::fmt::Display for SinkError {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("sink error")
        }
    }

    impl std::error::Error for SinkError {}

    let mut visited = Vec::new();
    let err = Sorted::new(TestVisitable {
        items: vec![1, 2, 3],
    })
    .items()
    .try_for_each(|item| {
        visited.push(*item);
        if *item == 2 { Err(SinkError) } else { Ok(()) }
    })
    .expect_err("sink error should stop traversal");

    assert!(matches!(err, SortedItemsError::Sink(SinkError)));
    assert_eq!(visited, vec![1, 2]);
}

#[test]
fn sort_already_sorted() {
    let mut sorter = u64_sorter(100);
    for v in [1, 2, 3, 4, 5] {
        sorter.push(v).expect("push");
    }
    let results: Vec<u64> = sorter
        .finish()
        .expect("finish")
        .map(|r| r.expect("read"))
        .collect();
    assert_eq!(results, vec![1, 2, 3, 4, 5]);
}

#[test]
fn sort_reverse_input() {
    let mut sorter = u64_sorter(100);
    for v in [5, 4, 3, 2, 1] {
        sorter.push(v).expect("push");
    }
    let results: Vec<u64> = sorter
        .finish()
        .expect("finish")
        .map(|r| r.expect("read"))
        .collect();
    assert_eq!(results, vec![1, 2, 3, 4, 5]);
}

#[test]
fn sort_with_spilling() {
    let mut sorter = u64_sorter(3);
    for v in [9, 7, 5, 3, 1, 2, 4, 6, 8, 10] {
        sorter.push(v).expect("push");
    }
    let results: Vec<u64> = sorter
        .finish()
        .expect("finish")
        .map(|r| r.expect("read"))
        .collect();
    assert_eq!(results, vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
}

#[test]
fn sort_empty_input() {
    let sorter = u64_sorter(100);
    let mut results = sorter.finish().expect("finish").map(|r| r.expect("read"));
    assert!(results.next().is_none());
}

#[test]
fn sort_preserves_duplicates() {
    let mut sorter = u64_sorter(3);
    for v in [3, 1, 2, 1, 3, 2] {
        sorter.push(v).expect("push");
    }
    let results: Vec<u64> = sorter
        .finish()
        .expect("finish")
        .map(|r| r.expect("read"))
        .collect();
    assert_eq!(results, vec![1, 1, 2, 2, 3, 3]);
}

#[test]
fn sort_with_reverse_comparator() {
    let mut sorter = Builder::new()
        .key(Owned(IDENTITY_KEY))
        .codec(U64Codec)
        .compare(Reverse(Natural))
        .max_buffer_items::<u64>(3)
        .build();

    for v in [1, 5, 3, 2, 4] {
        sorter.push(v).expect("push");
    }
    let results: Vec<u64> = sorter
        .finish()
        .expect("finish")
        .map(|r| r.expect("read"))
        .collect();
    assert_eq!(results, vec![5, 4, 3, 2, 1]);
}

#[test]
fn sort_with_dedup() {
    let mut sorter = Builder::new()
        .key(Owned(IDENTITY_KEY))
        .codec(U64Codec)
        .dedup(AdjacentDedup::new(|a: &u64, b: &u64| a == b))
        .max_buffer_items::<u64>(3)
        .build();

    for v in [3, 1, 2, 1, 3, 2] {
        sorter.push(v).expect("push");
    }
    let results: Vec<u64> = sorter
        .finish()
        .expect("finish")
        .map(|r: Result<u64, _>| r.expect("read"))
        .collect();
    assert_eq!(results, vec![1, 2, 3]);
}

#[test]
fn disabling_dedup_removes_algorithm_requirements_for_both_traversals() {
    struct NotAnAlgorithm;

    let mut sorter = Builder::new()
        .order(Natural)
        .codec(U64Codec)
        .dedup(NotAnAlgorithm)
        .without_dedup()
        .max_buffer_items(1)
        .build();
    for value in [1, 1, 2] {
        sorter.push(value).expect("push");
    }

    let mut output = sorter.finish().expect("finish");
    assert_eq!(output.next().transpose().expect("decode"), Some(1));

    let mut remaining = Vec::new();
    output
        .visit_items(|record| {
            remaining.push(*record);
            Ok::<_, std::convert::Infallible>(())
        })
        .expect("visit");
    assert_eq!(remaining, [1, 2]);
}

#[test]
fn compose_custom_borrowed_transform_after_finish() {
    let mut sorter = Builder::new()
        .order(Natural)
        .codec(U64Codec)
        .max_buffer_items(2)
        .build();
    for value in [2, 1] {
        sorter.push(value).expect("push");
    }
    let output = sorter.finish().map(DoubleVisits).expect("finish");
    let mut visited = Vec::new();
    output
        .visit_items(|record| {
            visited.push(*record);
            Ok::<_, std::convert::Infallible>(())
        })
        .expect("visit");
    assert_eq!(visited, [1, 1, 2, 2]);
}

#[test]
fn sort_with_byte_budget() {
    let mut sorter = Builder::new()
        .key(Owned(IDENTITY_KEY))
        .codec(U64Codec)
        .fixed_size_budget::<u64>(24)
        .build();

    for v in [9, 7, 5, 3, 1, 2, 4, 6, 8, 10] {
        sorter.push(v).expect("push");
    }
    let results: Vec<u64> = sorter
        .finish()
        .expect("finish")
        .map(|r: Result<u64, _>| r.expect("read"))
        .collect();
    assert_eq!(results, vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
}

#[test]
fn sort_all_in_memory_no_spill() {
    let mut sorter = u64_sorter(1000);
    for v in [5, 3, 1, 4, 2] {
        sorter.push(v).expect("push");
    }
    let results: Vec<u64> = sorter
        .finish()
        .expect("finish")
        .map(|r| r.expect("read"))
        .collect();
    assert_eq!(results, vec![1, 2, 3, 4, 5]);
}

mod proptests {
    use super::*;

    proptest! {
        #![proptest_config({
            let mut config = ProptestConfig::default();
            if std::env::var_os("PROPTEST_CASES").is_none() {
                config.cases = 32;
            }
            config.max_shrink_iters = 512;
            config.failure_persistence = Some(Box::new(FileFailurePersistence::Direct(concat!(
                env!("CARGO_MANIFEST_DIR"), "/proptest-regressions/sorter.txt"
            ))));
            config
        })]

        #[test]
        fn budget_boundaries_choose_whether_to_spill_the_old_window(
            writer_bytes in 32usize..256,
            boundary in 0usize..3,
        ) {
            // Singleton spill: 8 + writer. Two items: 16 + writer.
            // Growing one slot to two overlaps 8 + 16 = 24 bytes,
            // less than every writer-dominated budget in this case.
            let peak = writer_bytes.checked_add(16).expect("bounded writer size");
            let budget = peak.checked_add(boundary).and_then(|n| n.checked_sub(1))
                .expect("bounded budget");
            let config = MergeConfig {
                write_buffer_bytes: writer_bytes,
                ..MergeConfig::default()
            };
            let mut sorter = Builder::new()
                .order(Natural)
                .codec(U64Codec)
                .merge_config(config)
                .memory_budget(ByteLimit::new(budget))
                .build();

            sorter.push(1_u64).expect("admit first budget-boundary item");
            sorter.push(2_u64).expect("admit second budget-boundary item");

            let expected_runs = usize::from(boundary < 2);
            prop_assert_eq!(sorter.session.accumulator.runs.len(), expected_runs,
                "preflush decision: writer={}, peak={}, budget={}", writer_bytes, peak, budget);
            let expected_buffer = if expected_runs == 1 { vec![2] } else { vec![1, 2] };
            prop_assert_eq!(&sorter.session.buffer.items, &expected_buffer,
                "admitted window: writer={}, peak={}, budget={}", writer_bytes, peak, budget);
            let output: Result<Vec<_>, _> = sorter.finish().expect("finish budget-boundary sort").collect();
            prop_assert_eq!(output.expect("decode budget-boundary output"), vec![1, 2]);
        }
    }

    proptest! {
        #[test]
        fn output_is_always_sorted(
            data in proptest::collection::vec(0u64..10_000, 0..500),
            max_items in 3usize..50,
        ) {
            let mut sorter = u64_sorter(max_items);
            for v in &data {
                sorter.push(*v).expect("push");
            }
            let results: Vec<u64> = sorter
                .finish()
                .expect("finish")
                .map(|r| r.expect("read"))
                .collect();

            prop_assert!(
                results.windows(2).all(|w| w[0] <= w[1]),
                "output must be sorted"
            );
        }

        #[test]
        fn output_preserves_all_items(
            data in proptest::collection::vec(0u64..1_000, 0..200),
            max_items in 3usize..50,
        ) {
            let mut sorter = u64_sorter(max_items);
            for v in &data {
                sorter.push(*v).expect("push");
            }
            let mut results: Vec<u64> = sorter
                .finish()
                .expect("finish")
                .map(|r| r.expect("read"))
                .collect();

            let mut expected = data;
            expected.sort_unstable();
            results.sort_unstable();

            prop_assert_eq!(results, expected);
        }
    }
}
