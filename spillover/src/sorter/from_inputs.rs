use std::alloc::Layout;

use get_size2::GetSize;

use crate::{
    chunk::{ChunkSorter, EstimateSortMemory, SummarizeSortInput},
    codec::{Codec, EncodeKeyedRun, EncodeRun, KeyedCodec},
    compare::Compare,
    dedup::Deduplicated,
    error::BufferError,
    key::{DeriveKey, EstimateKeyMemory, KeyMemory, KeyedEntryCompare},
    merge::MergeError,
    merge_mode::{Keyed, Unkeyed},
    sorted::Sorted,
};

use super::{
    Accounting, AccumulateItems, Buffer, BufferMemory, ByteLimit, ChunkMemorySummary,
    EstimateBufferMemory, FromInputs, KeyPhaseMemory, KeyedRecord, MeasuredInput,
    OrderedAccumulator, OrderedOutput, OrdinaryRecord, OwnedBuffer, PushError, Session, Sorter,
    StageInput, UnkeyedAccumulator, UnkeyedOutput, commit_parts, unkeyed_peak,
};

impl<S> std::ops::Add for &ChunkMemorySummary<S>
where
    for<'a> &'a S: std::ops::Add<&'a S, Output = S>,
{
    type Output = ChunkMemorySummary<S>;

    fn add(self, incoming: Self) -> Self::Output {
        let key = self.key.as_ref().and_then(|left| {
            let right = incoming.key.as_ref()?;
            let heap = left
                .retained_heap_bytes()
                .checked_add(right.retained_heap_bytes())?;
            let scratch = left
                .derivation_scratch_bytes()
                .max(right.derivation_scratch_bytes());
            Some(KeyMemory::retained_heap(heap).with_derivation_scratch(scratch))
        });
        ChunkMemorySummary {
            key,
            prepared_heap: self
                .prepared_heap
                .and_then(|n| n.checked_add(incoming.prepared_heap?)),
            missing_scratch: self.missing_scratch.max(incoming.missing_scratch),
            algorithm: std::ops::Add::add(&self.algorithm, &incoming.algorithm),
        }
    }
}

impl<S> Accounting for Option<ChunkMemorySummary<S>> {
    fn prepared(&mut self) {
        if let Some(summary) = self {
            summary.prepared_heap = summary.key.as_ref().map(KeyMemory::retained_heap_bytes);
            summary.missing_scratch = 0;
        }
    }

    fn retire(&mut self) {
        *self = None;
    }
}

fn summary_envelope((heap, scratch): (usize, usize)) -> usize {
    heap.checked_mul(3)
        .and_then(|n| n.checked_add(scratch))
        .unwrap_or(usize::MAX)
}

pub(super) trait MeasureMemory<Input: ?Sized> {
    type Summary;

    fn memory_summary(&self, input: &Input) -> Self::Summary;
}

impl<T, O, C, CS> MeasureMemory<T> for UnkeyedAccumulator<O, C, CS, Option<CS::Summary>>
where
    CS: SummarizeSortInput<T>,
{
    type Summary = CS::Summary;

    fn memory_summary(&self, input: &T) -> Self::Summary {
        self.chunk_sort.summarize(input)
    }
}

impl<T, O, C, CS> MeasureMemory<T>
    for OrderedAccumulator<O, C, CS, Option<ChunkMemorySummary<CS::Summary>>>
where
    C: KeyedCodec,
    O: EstimateKeyMemory<T>,
    CS: SummarizeSortInput<T>,
{
    type Summary = ChunkMemorySummary<CS::Summary>;

    fn memory_summary(&self, input: &T) -> Self::Summary {
        let key = self.order.estimate_key_memory(input);
        let missing_scratch = key.derivation_scratch_bytes();
        let algorithm = self.chunk_sort.summarize(input);
        ChunkMemorySummary {
            key: Some(key),
            prepared_heap: Some(0),
            missing_scratch,
            algorithm,
        }
    }
}

pub(super) enum Evidence<'a, S> {
    Current(&'a S),
    Projected(&'a S),
}

impl<'a, S> Evidence<'a, S> {
    const fn summary(&self) -> &'a S {
        match self {
            Self::Current(summary) | Self::Projected(summary) => summary,
        }
    }

    const fn report(&self, storage: &BufferMemory, summary_heap: usize) -> BufferMemory {
        let insertion_summaries = match self {
            Self::Current(_) => summary_heap,
            Self::Projected(_) => summary_heap.saturating_mul(2),
        };
        BufferMemory::new(
            storage.item_count,
            storage
                .insertion_peak_bytes
                .saturating_add(insertion_summaries),
            storage.spill_peak_bytes.saturating_add(summary_heap),
        )
    }
}

pub(super) struct MemoryQuery<'a, T, A: MeasureMemory<T>> {
    pub(super) accumulator: &'a A,
    pub(super) evidence: Evidence<'a, A::Summary>,
    pub(super) storage: BufferMemory,
    pub(super) summary_heap: usize,
}

impl<T, A: ContextualMemory<T>> MemoryQuery<'_, T, A> {
    pub(super) fn peak_bytes(&self) -> usize {
        let report = self.evidence.report(&self.storage, self.summary_heap);
        self.accumulator
            .evaluate_peak(&report, self.evidence.summary())
    }
}

// For modeled budgets based on inputs, active_bytes tracks measured heap use.
// For an item-size threshold, it sums the sizes reported by the callback.
pub(super) struct OwnedHeapReport<'a, T> {
    buffer: &'a OwnedBuffer<T>,
}

impl<T> EstimateBufferMemory for OwnedHeapReport<'_, T> {
    fn memory(&self) -> BufferMemory {
        self.buffer.storage_memory(0, 0)
    }
}

pub(super) trait ContextualMemory<T>: MeasureMemory<T> {
    fn current_summary(&self) -> Option<&Self::Summary>;
    fn empty_summary(&self) -> Self::Summary;
    fn allowance_for(&self, current: &Self::Summary, input: &T) -> (usize, usize);
    fn retained_workspace(&self, count: usize) -> usize;
    fn evaluate_peak(&self, memory: &BufferMemory, summary: &Self::Summary) -> usize;
    fn install_and_peak(
        &mut self,
        summary: Self::Summary,
        fresh: Option<Self::Summary>,
        storage: BufferMemory,
    ) -> usize;
}

impl<T, O, C, CS> ContextualMemory<T> for UnkeyedAccumulator<O, C, CS, Option<CS::Summary>>
where
    CS: SummarizeSortInput<T> + EstimateSortMemory<T, CS::Summary>,
{
    fn current_summary(&self) -> Option<&Self::Summary> {
        self.accounting.as_ref()
    }

    fn empty_summary(&self) -> Self::Summary {
        self.chunk_sort.summary()
    }

    fn allowance_for(&self, current: &Self::Summary, input: &T) -> (usize, usize) {
        self.chunk_sort.summary_allowance_for(current, input)
    }

    fn retained_workspace(&self, count: usize) -> usize {
        self.accounting.as_ref().map_or(0, |summary| {
            self.chunk_sort.sort_memory(count, summary).retained_bytes()
        })
    }

    fn evaluate_peak(&self, memory: &BufferMemory, summary: &Self::Summary) -> usize {
        let sort = self.chunk_sort.sort_memory(memory.item_count, summary);
        unkeyed_peak(memory, &sort, self.merge_config.write_buffer_bytes)
    }

    fn install_and_peak(
        &mut self,
        summary: Self::Summary,
        fresh: Option<Self::Summary>,
        storage: BufferMemory,
    ) -> usize {
        let current = self.accounting.insert(summary);
        drop(fresh);
        let allowance = self.chunk_sort.summary_allowance(Some(current));
        let evidence = Evidence::Current(current);
        let report = evidence.report(&storage, allowance.0);
        let sort = self.chunk_sort.sort_memory(report.item_count, current);
        unkeyed_peak(&report, &sort, self.merge_config.write_buffer_bytes)
    }
}

impl<T, O, C, CS> ContextualMemory<T>
    for OrderedAccumulator<O, C, CS, Option<ChunkMemorySummary<CS::Summary>>>
where
    C: KeyedCodec,
    O: EstimateKeyMemory<T>,
    CS: SummarizeSortInput<T> + EstimateSortMemory<crate::key::Keyed<usize, C::Key>, CS::Summary>,
{
    fn current_summary(&self) -> Option<&Self::Summary> {
        self.accounting.as_ref()
    }

    fn empty_summary(&self) -> Self::Summary {
        ChunkMemorySummary {
            key: Some(KeyMemory::NONE),
            prepared_heap: Some(0),
            missing_scratch: 0,
            algorithm: self.chunk_sort.summary(),
        }
    }

    fn allowance_for(&self, current: &Self::Summary, input: &T) -> (usize, usize) {
        self.chunk_sort
            .summary_allowance_for(&current.algorithm, input)
    }

    fn retained_workspace(&self, count: usize) -> usize {
        let entries = Layout::array::<crate::key::Keyed<usize, C::Key>>(self.pending.len())
            .map_or(usize::MAX, |layout| layout.size());
        let Some(summary) = self.accounting.as_ref() else {
            return usize::MAX;
        };
        let keys = summary.prepared_heap.unwrap_or(usize::MAX);
        let workspace = {
            self.chunk_sort
                .sort_memory(count, &summary.algorithm)
                .retained_bytes()
        };
        entries.saturating_add(keys).saturating_add(workspace)
    }

    fn evaluate_peak(&self, memory: &BufferMemory, summary: &Self::Summary) -> usize {
        let prepared = summary.prepared_heap;
        let missing = summary
            .key
            .as_ref()
            .and_then(|key| key.retained_heap_bytes().checked_sub(prepared?));
        if self.pending.len() > memory.item_count
            || (self.accounting.is_none() && !self.pending.is_empty())
        {
            return usize::MAX;
        }
        let keys = KeyPhaseMemory {
            retained: prepared,
            missing,
            scratch: summary.missing_scratch,
        };
        let sort = self
            .chunk_sort
            .sort_memory(memory.item_count, &summary.algorithm);
        self.keyed_peak_with_sort(memory, &keys, || sort)
            .unwrap_or(usize::MAX)
    }

    fn install_and_peak(
        &mut self,
        summary: Self::Summary,
        fresh: Option<Self::Summary>,
        storage: BufferMemory,
    ) -> usize {
        let current = self.accounting.insert(summary);
        drop(fresh);
        let allowance = self.chunk_sort.summary_allowance(Some(&current.algorithm));
        let evidence = Evidence::Current(&*current);
        let report = evidence.report(&storage, allowance.0);
        let prepared = current.prepared_heap;
        let missing = current
            .key
            .as_ref()
            .and_then(|key| key.retained_heap_bytes().checked_sub(prepared?));
        if self.pending.len() > report.item_count {
            return usize::MAX;
        }
        let keys = KeyPhaseMemory {
            retained: prepared,
            missing,
            scratch: current.missing_scratch,
        };
        let sort = self
            .chunk_sort
            .sort_memory(report.item_count, &current.algorithm);
        self.keyed_peak_with_sort(&report, &keys, || sort)
            .unwrap_or(usize::MAX)
    }
}

impl<T, A> Session<OwnedBuffer<T>, A> {
    pub(super) fn heap_report(&self) -> OwnedHeapReport<'_, T>
    where
        A: ContextualMemory<T>,
    {
        debug_assert!(self.buffer.item_size.is_none());
        OwnedHeapReport {
            buffer: &self.buffer,
        }
    }

    fn guard(&self, heap: usize, allowance: (usize, usize)) -> usize
    where
        A: ContextualMemory<T>,
    {
        let storage = self.heap_report().memory();
        let retained = self.accumulator.retained_workspace(self.buffer.len());
        storage
            .spill_peak_bytes
            .saturating_add(heap)
            .saturating_add(retained)
            .saturating_add(summary_envelope(allowance))
    }

    pub(super) fn push_contextual(
        &mut self,
        item: T,
        budget: usize,
    ) -> Result<(), PushError<BufferError, A::Error>>
    where
        T: GetSize,
        A: ContextualMemory<T> + AccumulateItems<T>,
        for<'a> &'a A::Summary: std::ops::Add<&'a A::Summary, Output = A::Summary>,
    {
        let heap = item.get_heap_size();
        let mut empty = None;
        let current = if let Some(current) = self.accumulator.current_summary() {
            current
        } else {
            debug_assert!(self.buffer.is_empty());
            let fresh = self.accumulator.empty_summary();
            empty.insert(fresh)
        };
        let mut allowance = self.accumulator.allowance_for(current, &item);
        let preflush = !self.buffer.is_empty() && self.guard(heap, allowance) >= budget;
        let (summary, joined) = if preflush {
            self.commit().map_err(PushError::Run)?;
            let fresh = self.accumulator.empty_summary();
            allowance = self.accumulator.allowance_for(&fresh, &item);
            let current = empty.insert(fresh);
            let summary = self.accumulator.memory_summary(&item);
            let joined = std::ops::Add::add(&*current, &summary);
            (summary, joined)
        } else {
            let summary = self.accumulator.memory_summary(&item);
            let joined = std::ops::Add::add(current, &summary);
            (summary, joined)
        };
        let measured = MeasuredInput { input: item, heap };
        let accumulator = &mut self.accumulator;
        let joined = self.buffer.insert(
            measured,
            |storage, projection| -> Result<_, PushError<BufferError, A::Error>> {
                let peak = {
                    let query = MemoryQuery {
                        accumulator: &*accumulator,
                        evidence: Evidence::Projected(&joined),
                        storage: projection,
                        summary_heap: allowance.0,
                    };
                    query.peak_bytes()
                };
                let joined = if !storage.is_empty() && peak >= budget {
                    drop(joined);
                    commit_parts(storage, accumulator).map_err(PushError::Run)?;
                    let fresh = accumulator.empty_summary();
                    let joined = std::ops::Add::add(&fresh, &summary);
                    empty = Some(fresh);
                    joined
                } else {
                    joined
                };
                drop(summary);
                Ok(joined)
            },
        )?;
        let storage = self.heap_report().memory();
        let peak = self.accumulator.install_and_peak(joined, empty, storage);
        if peak >= budget {
            self.commit().map_err(PushError::Run)?;
        }
        Ok(())
    }
}

impl<T, O, C, D, CS> Sorter<T, O, C, (), D, CS, Unkeyed, ByteLimit<FromInputs>>
where
    T: GetSize,
    C: Codec + EncodeRun<T> + EncodeRun<OrdinaryRecord<C>>,
    O: Compare<T> + Compare<OrdinaryRecord<C>>,
    CS: ChunkSorter<T, O> + SummarizeSortInput<T> + EstimateSortMemory<T, CS::Summary>,
    for<'a> &'a CS::Summary: std::ops::Add<&'a CS::Summary, Output = CS::Summary>,
{
    /// Add an owned input.
    ///
    /// # Errors
    /// Returns a storage or run error. A failed preflush or reservation does
    /// not insert the input; a failed postflush retains it. Completed runs
    /// and successful reservations are not rolled back.
    pub fn push(&mut self, item: T) -> Result<(), PushError<BufferError, MergeError<C::Error>>> {
        self.session.push_contextual(item, self.flush)
    }

    /// Finish the sorted output.
    ///
    /// # Errors
    /// Returns an error if spilling or initializing the merge fails.
    pub fn finish(self) -> Result<UnkeyedOutput<C, O, D>, MergeError<C::Error>> {
        let merged = self.session.finish()?;
        Ok(Sorted::new(Deduplicated::new(merged, self.dedup)))
    }
}

impl<T, O, C, D, CS> Sorter<T, O, C, (), D, CS, Keyed, ByteLimit<FromInputs>>
where
    T: GetSize,
    C: KeyedCodec + EncodeKeyedRun<T> + EncodeKeyedRun<KeyedRecord<C>>,
    O: DeriveKey<T, StoredKey = C::Key>
        + EstimateKeyMemory<T>
        + Compare<T>
        + Compare<KeyedRecord<C>>,
    CS: SummarizeSortInput<T>
        + EstimateSortMemory<crate::key::Keyed<usize, C::Key>, CS::Summary>
        + for<'a> ChunkSorter<crate::key::Keyed<usize, C::Key>, KeyedEntryCompare<'a, T, O>>,
    for<'a> &'a CS::Summary: std::ops::Add<&'a CS::Summary, Output = CS::Summary>,
{
    /// Add an owned input.
    ///
    /// # Errors
    /// Returns a storage or run error. A failed preflush or reservation does
    /// not insert the input; a failed postflush retains it. Completed runs
    /// and successful reservations are not rolled back.
    pub fn push(&mut self, item: T) -> Result<(), PushError<BufferError, MergeError<C::Error>>> {
        self.session.push_contextual(item, self.flush)
    }

    /// Finish the sorted output.
    ///
    /// # Errors
    /// Returns an error if spilling or initializing the merge fails.
    pub fn finish(self) -> Result<OrderedOutput<C, O, D>, MergeError<C::Error>> {
        let merged = self.session.finish()?;
        Ok(Sorted::new(Deduplicated::new(merged, self.dedup)))
    }
}
