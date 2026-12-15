use std::{borrow::BorrowMut, fs::File, io::BufReader};

use get_size2::GetSize;

use crate::{
    chunk::{ChunkSorter, EstimateSortMemory, Sequential, SortMemorySummary, SummarizeSortInput},
    codec::{Codec, CodecCursor, EncodeKeyedRun, EncodeRun, KeyedCodec},
    compare::{Compare, Natural},
    dedup::NoDedup,
    key::{DeriveKey, EstimateKeyMemory, KeyCompare, KeyedEntryCompare, SortKey},
    merge::MergeConfig,
    merge_mode::{Keyed, Unkeyed},
};

use super::{
    Buffer, ByteAccounting, ChunkBuffer, EstimateBufferMemory, FlushStrategy, ItemSize,
    KeyedRecord, MaybeItemSize, MeasuredKeyed, MeasuredUnkeyed, OrderedAccumulator, OrdinaryRecord,
    OwnedBuffer, RunAccumulator, Session, Sorter, SorterConfig, StorageOwner, UnkeyedAccumulator,
    WindowBuffer, WindowKeyed, WindowUnkeyed,
};

/// Marker: no sort key provided yet.
pub struct NeedsSortKey;
/// Marker: sort key has been provided.
pub struct HasSortKey<SK>(SK);

/// Marker: a complete order has been selected.
pub struct HasOrder<O>(O);
/// Marker for a complete order that has not yet been selected.
#[doc(hidden)]
pub struct NeedsOrder;
/// Marker: the complete-order path needs a limit.
pub struct NeedsLimit;
/// Maximum number of buffered items on the complete-order path.
pub struct ItemLimit {
    max_items: usize,
}

impl ItemLimit {
    /// Construct an item-count limit.
    #[must_use]
    pub const fn new(max_items: usize) -> Self {
        Self { max_items }
    }

    /// Return the configured item limit.
    #[must_use]
    pub const fn max_items(&self) -> usize {
        self.max_items
    }
}

/// Count-based algorithm workspace estimation.
pub struct CountBased;

/// Select input-summary-based workspace estimation.
pub struct FromInputs;

/// A byte budget for the modeled active window and initial spill.
pub struct ByteLimit<M = CountBased> {
    bytes: usize,
    mode: std::marker::PhantomData<fn() -> M>,
}

impl ByteLimit {
    /// Construct a count-based byte budget.
    #[must_use]
    pub fn new(bytes: usize) -> Self {
        Self {
            bytes,
            mode: std::marker::PhantomData,
        }
    }

    /// Select input-summary estimation without changing the byte limit.
    #[must_use]
    pub fn from_inputs(self) -> ByteLimit<FromInputs> {
        ByteLimit {
            bytes: self.bytes,
            mode: std::marker::PhantomData,
        }
    }
}

impl<M> ByteLimit<M> {
    /// Return the configured byte budget.
    #[must_use]
    pub const fn max_bytes(&self) -> usize {
        self.bytes
    }
}

impl From<usize> for ByteLimit {
    fn from(bytes: usize) -> Self {
        Self::new(bytes)
    }
}

/// Marker: no codec provided yet.
pub struct NeedsCodec;
/// Marker: codec has been provided for the unkeyed merge path.
pub struct HasCodec<Cod>(Cod);
/// Marker: keyed codec has been provided (keyed merge path).
pub struct HasKeyedCodec<Cod>(Cod);

/// Marker: no flush strategy provided yet.
pub struct NeedsFlushStrategy;
/// Marker: flush strategy has been provided.
pub struct HasFlushStrategy<T>(FlushStrategy, MaybeItemSize<T>);

/// Type-state builder for [`Sorter`].
pub struct Builder<SK, Cod, Flush, Cmp = Natural, D = NoDedup, CS = Sequential> {
    sort_key: SK,
    codec: Cod,
    flush: Flush,
    compare: Cmp,
    dedup: Option<D>,
    chunk_sort: CS,
    config: SorterConfig,
}

impl<SK, C, L, Cmp, D, CS> Builder<SK, HasCodec<C>, L, Cmp, D, CS> {
    /// Transform an ordinary codec into a keyed codec while retaining configuration.
    #[must_use]
    pub fn map_keyed_codec<Next>(
        self,
        transform: impl FnOnce(C) -> Next,
    ) -> Builder<SK, HasKeyedCodec<Next>, L, Cmp, D, CS> {
        let HasCodec(codec) = self.codec;
        let keyed_codec = transform(codec);
        Builder {
            sort_key: self.sort_key,
            codec: HasKeyedCodec(keyed_codec),
            flush: self.flush,
            compare: self.compare,
            dedup: self.dedup,
            chunk_sort: self.chunk_sort,
            config: self.config,
        }
    }
}

impl Builder<NeedsSortKey, NeedsCodec, NeedsFlushStrategy> {
    /// Start building a new [`Sorter`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            sort_key: NeedsSortKey,
            codec: NeedsCodec,
            flush: NeedsFlushStrategy,
            compare: Natural,
            dedup: None,
            chunk_sort: Sequential,
            config: SorterConfig::default(),
        }
    }
}

impl Default for Builder<NeedsSortKey, NeedsCodec, NeedsFlushStrategy> {
    fn default() -> Self {
        Self::new()
    }
}

impl Builder<NeedsOrder, NeedsCodec, NeedsLimit, ()> {
    /// Start constructing a complete-order builder.
    #[doc(hidden)]
    #[must_use]
    pub fn for_order() -> Self {
        Self {
            sort_key: NeedsOrder,
            codec: NeedsCodec,
            flush: NeedsLimit,
            compare: (),
            dedup: None,
            chunk_sort: Sequential,
            config: SorterConfig::default(),
        }
    }
}

impl<Cod, L, D, CS> Builder<NeedsOrder, Cod, L, (), D, CS> {
    /// Select the complete order, retaining the configured limit.
    #[doc(hidden)]
    #[must_use]
    pub fn select_order<O>(self, order: O) -> Builder<HasOrder<O>, Cod, L, (), D, CS> {
        Builder {
            sort_key: HasOrder(order),
            codec: self.codec,
            flush: self.flush,
            compare: (),
            dedup: self.dedup,
            chunk_sort: self.chunk_sort,
            config: self.config,
        }
    }
}

impl<SK, Cod, L, D, CS> Builder<SK, Cod, L, (), D, CS> {
    /// Set the typed item limit without changing the order state.
    ///
    /// Replaces any previously selected item or byte limit. The final limit
    /// determines which capabilities construction requires.
    #[doc(hidden)]
    #[must_use]
    pub fn item_limit(self, limit: ItemLimit) -> Builder<SK, Cod, ItemLimit, (), D, CS> {
        Builder {
            sort_key: self.sort_key,
            codec: self.codec,
            flush: limit,
            compare: (),
            dedup: self.dedup,
            chunk_sort: self.chunk_sort,
            config: self.config,
        }
    }

    /// Set the typed byte limit without changing the order state.
    ///
    /// Replaces any previously selected item or byte limit. The final limit
    /// determines which capabilities construction requires.
    #[doc(hidden)]
    #[must_use]
    pub fn byte_limit<M>(self, limit: ByteLimit<M>) -> Builder<SK, Cod, ByteLimit<M>, (), D, CS> {
        Builder {
            sort_key: self.sort_key,
            codec: self.codec,
            flush: limit,
            compare: (),
            dedup: self.dedup,
            chunk_sort: self.chunk_sort,
            config: self.config,
        }
    }
}

impl<SK, Cod, Flush, Cmp, D, CS> Builder<SK, Cod, Flush, Cmp, D, CS> {
    /// Set the sort key extractor.
    #[must_use]
    pub fn key<SK2>(self, sort_key: SK2) -> Builder<HasSortKey<SK2>, Cod, Flush, Cmp, D, CS> {
        Builder {
            sort_key: HasSortKey(sort_key),
            codec: self.codec,
            flush: self.flush,
            compare: self.compare,
            dedup: self.dedup,
            chunk_sort: self.chunk_sort,
            config: self.config,
        }
    }

    /// Set the codec (unkeyed merge path).
    #[must_use]
    pub fn codec<Cod2>(self, codec: Cod2) -> Builder<SK, HasCodec<Cod2>, Flush, Cmp, D, CS> {
        Builder {
            sort_key: self.sort_key,
            codec: HasCodec(codec),
            flush: self.flush,
            compare: self.compare,
            dedup: self.dedup,
            chunk_sort: self.chunk_sort,
            config: self.config,
        }
    }

    /// Set a keyed codec (keyed merge path).
    #[must_use]
    pub fn keyed_codec<Cod2>(
        self,
        codec: Cod2,
    ) -> Builder<SK, HasKeyedCodec<Cod2>, Flush, Cmp, D, CS> {
        Builder {
            sort_key: self.sort_key,
            codec: HasKeyedCodec(codec),
            flush: self.flush,
            compare: self.compare,
            dedup: self.dedup,
            chunk_sort: self.chunk_sort,
            config: self.config,
        }
    }

    /// Set the comparator. Defaults to [`Natural`].
    #[must_use]
    pub fn compare<Cmp2>(self, compare: Cmp2) -> Builder<SK, Cod, Flush, Cmp2, D, CS> {
        Builder {
            sort_key: self.sort_key,
            codec: self.codec,
            flush: self.flush,
            compare,
            dedup: self.dedup,
            chunk_sort: self.chunk_sort,
            config: self.config,
        }
    }

    /// Set the optional adjacent deduplication algorithm.
    ///
    /// Pass an algorithm implementing [`AdjacentDeduplicator`] for the output
    /// record representation. Owned and borrowed traversal check their respective
    /// implementations when consumed, not when the sorter is built or finished.
    /// `None` needs an inferred or explicit algorithm type; use
    /// [`without_dedup`](Self::without_dedup) to disable without retaining that type.
    ///
    /// Whole-source transformations are composed after `finish`, rather than
    /// configured here. They receive [`Sorted`](super::Sorted) output, not the underlying merge
    /// source; a custom borrowed adapter exposes its own [`VisitSortedItems`](super::VisitSortedItems)
    /// implementation rather than automatically inheriting [`Sorted::items`](super::Sorted::items).
    ///
    /// [`AdjacentDeduplicator`]: crate::dedup::AdjacentDeduplicator
    #[must_use]
    pub fn dedup<D2>(self, dedup: impl Into<Option<D2>>) -> Builder<SK, Cod, Flush, Cmp, D2, CS> {
        Builder {
            sort_key: self.sort_key,
            codec: self.codec,
            flush: self.flush,
            compare: self.compare,
            dedup: dedup.into(),
            chunk_sort: self.chunk_sort,
            config: self.config,
        }
    }

    /// Disable deduplication and remove the algorithm's type requirements.
    #[must_use]
    pub fn without_dedup(self) -> Builder<SK, Cod, Flush, Cmp, NoDedup, CS> {
        Builder {
            sort_key: self.sort_key,
            codec: self.codec,
            flush: self.flush,
            compare: self.compare,
            dedup: None,
            chunk_sort: self.chunk_sort,
            config: self.config,
        }
    }

    /// Set the chunk sorting strategy. Defaults to [`Sequential`].
    #[must_use]
    pub fn chunk_sort<CS2>(self, chunk_sort: CS2) -> Builder<SK, Cod, Flush, Cmp, D, CS2> {
        Builder {
            sort_key: self.sort_key,
            codec: self.codec,
            flush: self.flush,
            compare: self.compare,
            dedup: self.dedup,
            chunk_sort,
            config: self.config,
        }
    }

    /// Override the merge configuration.
    #[must_use]
    pub fn merge_config(mut self, merge: MergeConfig) -> Self {
        self.config.merge = merge;
        self
    }
}

impl<Cod, D, CS> Builder<NeedsSortKey, Cod, NeedsFlushStrategy, Natural, D, CS> {
    /// Select one complete order for initial runs and merging.
    #[must_use]
    pub fn order<O>(self, order: O) -> Builder<HasOrder<O>, Cod, NeedsLimit, (), D, CS> {
        Builder {
            sort_key: HasOrder(order),
            codec: self.codec,
            flush: NeedsLimit,
            compare: (),
            dedup: self.dedup,
            chunk_sort: self.chunk_sort,
            config: self.config,
        }
    }
}

impl<O, Cod, D, CS> Builder<HasOrder<O>, Cod, NeedsLimit, (), D, CS> {
    /// Limit the number of buffered items.
    #[must_use]
    pub fn max_buffer_items(
        self,
        max_items: usize,
    ) -> Builder<HasOrder<O>, Cod, ItemLimit, (), D, CS> {
        let limit = ItemLimit::new(max_items);
        self.item_limit(limit)
    }
    /// Set the modeled byte budget for the complete-order path.
    #[must_use]
    pub fn memory_budget<M>(
        self,
        budget: impl Into<ByteLimit<M>>,
    ) -> Builder<HasOrder<O>, Cod, ByteLimit<M>, (), D, CS> {
        let limit: ByteLimit<M> = budget.into();
        self.byte_limit(limit)
    }
}

// Flush strategy methods.

impl<SK, Cod, Cmp, D, CS> Builder<SK, Cod, NeedsFlushStrategy, Cmp, D, CS> {
    /// Set a spill threshold in bytes using a custom item sizing function.
    ///
    /// Reported sizes accumulate with saturation at `usize::MAX`. After each
    /// insertion, a total greater than or equal to `budget` triggers a spill.
    /// A successful spill resets the total; if that spill fails, the total and
    /// buffered items remain, including the item just inserted.
    #[must_use]
    pub fn memory_budget<T: 'static>(
        self,
        budget: usize,
        item_size: impl Fn(&T) -> usize + Send + Sync + 'static,
    ) -> Builder<SK, Cod, HasFlushStrategy<T>, Cmp, D, CS> {
        Builder {
            sort_key: self.sort_key,
            codec: self.codec,
            flush: HasFlushStrategy(FlushStrategy::Bytes { budget }, Some(Box::new(item_size))),
            compare: self.compare,
            dedup: self.dedup,
            chunk_sort: self.chunk_sort,
            config: self.config,
        }
    }

    /// Set a spill threshold in bytes for types implementing [`GetSize`].
    ///
    /// Uses the same saturating, post-insertion threshold as
    /// [`Self::memory_budget`].
    #[must_use]
    pub fn measured_budget<T: GetSize + 'static>(
        self,
        budget: usize,
    ) -> Builder<SK, Cod, HasFlushStrategy<T>, Cmp, D, CS> {
        Builder {
            sort_key: self.sort_key,
            codec: self.codec,
            flush: HasFlushStrategy(
                FlushStrategy::Bytes { budget },
                Some(Box::new(GetSize::get_size)),
            ),
            compare: self.compare,
            dedup: self.dedup,
            chunk_sort: self.chunk_sort,
            config: self.config,
        }
    }

    /// Byte-based budget using `size_of` (fixed-size types only).
    ///
    /// The unkeyed path accounts for occupied inline storage, requested backing
    /// replacement overlap, and the configured write buffer during spilling.
    /// The keyed path retains its item-size-only byte threshold.
    /// Neither path accounts for arbitrary sorting scratch or codec allocations.
    #[must_use]
    pub fn fixed_size_budget<T: 'static>(
        self,
        budget: usize,
    ) -> Builder<SK, Cod, HasFlushStrategy<T>, Cmp, D, CS> {
        Builder {
            sort_key: self.sort_key,
            codec: self.codec,
            flush: HasFlushStrategy(FlushStrategy::FixedSize { budget }, None),
            compare: self.compare,
            dedup: self.dedup,
            chunk_sort: self.chunk_sort,
            config: self.config,
        }
    }

    /// Count-based buffer limit.
    #[must_use]
    pub fn max_buffer_items<T>(
        self,
        max_items: usize,
    ) -> Builder<SK, Cod, HasFlushStrategy<T>, Cmp, D, CS> {
        Builder {
            sort_key: self.sort_key,
            codec: self.codec,
            flush: HasFlushStrategy(FlushStrategy::Items { max_items }, None),
            compare: self.compare,
            dedup: self.dedup,
            chunk_sort: self.chunk_sort,
            config: self.config,
        }
    }
}

// build() for unkeyed merge path.
impl<T, SK, Cod, Cmp, D, CS> Builder<HasSortKey<SK>, HasCodec<Cod>, HasFlushStrategy<T>, Cmp, D, CS>
where
    SK: SortKey<T> + Copy,
    Cod: Codec + Copy,
    Cmp: for<'a> Compare<SK::Key<'a>> + Copy,
    CS: ChunkSorter<T, KeyCompare<SK, Cmp>>,
{
    /// Build the [`Sorter`] (unkeyed merge path).
    #[must_use]
    pub fn build(self) -> Sorter<T, SK, Cod, Cmp, D, CS, Unkeyed> {
        Sorter {
            session: Session::new(
                OwnedBuffer::new(self.flush.1),
                RunAccumulator::new(
                    self.sort_key.0,
                    self.codec.0,
                    self.compare,
                    self.chunk_sort,
                    self.config.merge,
                ),
            ),
            dedup: self.dedup,
            flush: self.flush.0,
            _marker: std::marker::PhantomData,
        }
    }
}

// build() for keyed path.
impl<T, SK, Cod, Cmp, D, CS>
    Builder<HasSortKey<SK>, HasKeyedCodec<Cod>, HasFlushStrategy<T>, Cmp, D, CS>
where
    SK: SortKey<T> + Copy,
    Cod: KeyedCodec + Copy,
    Cmp: for<'a> Compare<SK::Key<'a>> + Compare<Cod::Key> + Copy,
    CS: ChunkSorter<T, KeyCompare<SK, Cmp>>,
{
    /// Build the [`Sorter`] (keyed merge path).
    #[must_use]
    pub fn build(self) -> Sorter<T, SK, Cod, Cmp, D, CS, Keyed> {
        let HasFlushStrategy(flush, item_size) = self.flush;
        let (flush, item_size) = match flush {
            FlushStrategy::FixedSize { budget } => {
                let item_size: ItemSize<T> = Box::new(|_| std::mem::size_of::<T>());
                (FlushStrategy::Bytes { budget }, Some(item_size))
            }
            strategy => (strategy, item_size),
        };

        Sorter {
            session: Session::new(
                OwnedBuffer::new(item_size),
                RunAccumulator::new(
                    self.sort_key.0,
                    self.codec.0,
                    self.compare,
                    self.chunk_sort,
                    self.config.merge,
                ),
            ),
            dedup: self.dedup,
            flush,
            _marker: std::marker::PhantomData,
        }
    }
}

impl<O, Cod, D, CS> Builder<HasOrder<O>, HasCodec<Cod>, ItemLimit, (), D, CS> {
    /// Build an item-limited sorter using the complete order.
    #[must_use]
    pub fn build<T>(self) -> Sorter<T, O, Cod, (), D, CS, Unkeyed, ItemLimit>
    where
        Cod: Codec + EncodeRun<T> + EncodeRun<OrdinaryRecord<Cod>>,
        O: Compare<T> + Compare<OrdinaryRecord<Cod>>,
        CS: ChunkSorter<T, O>,
    {
        let accumulator = UnkeyedAccumulator {
            order: self.sort_key.0,
            codec: self.codec.0,
            chunk_sort: self.chunk_sort,
            merge_config: self.config.merge,
            runs: Vec::new(),
            accounting: (),
        };
        Sorter {
            session: Session::new(OwnedBuffer::new(None), accumulator),
            dedup: self.dedup,
            flush: self.flush.max_items,
            _marker: std::marker::PhantomData,
        }
    }
    /// Build an unkeyed item-limited sorter and clear the selected storage.
    #[doc(hidden)]
    #[must_use]
    pub fn build_in<'arena, B>(
        self,
        storage: &'arena mut B,
    ) -> WindowUnkeyed<B, &'arena mut B, O, Cod, D, CS>
    where
        B: Buffer,
        for<'items> &'items mut B: ChunkBuffer,
        Cod: Codec
            + EncodeRun<OrdinaryRecord<Cod>>
            + for<'items> EncodeRun<<&'items mut B as ChunkBuffer>::Item>,
        O: Compare<OrdinaryRecord<Cod>> + for<'items> Compare<<&'items mut B as ChunkBuffer>::Item>,
        for<'items> CS: ChunkSorter<<&'items mut B as ChunkBuffer>::Item, O>,
    {
        let holder = WindowBuffer::borrowed(storage);
        self.build_with(holder)
    }

    /// Build an unkeyed item-limited sorter and clear the supplied storage.
    #[doc(hidden)]
    #[must_use]
    pub fn build_with<B, H: BorrowMut<B>>(
        self,
        mut holder: WindowBuffer<B, H>,
    ) -> WindowUnkeyed<B, H, O, Cod, D, CS>
    where
        B: Buffer,
        for<'items> &'items mut B: ChunkBuffer,
        Cod: Codec,
    {
        ChunkBuffer::clear(holder.storage_mut());
        let accumulator = UnkeyedAccumulator {
            order: self.sort_key.0,
            codec: self.codec.0,
            chunk_sort: self.chunk_sort,
            merge_config: self.config.merge,
            runs: Vec::new(),
            accounting: (),
        };
        Sorter {
            session: Session::new(holder, accumulator),
            dedup: self.dedup,
            flush: self.flush.max_items,
            _marker: std::marker::PhantomData,
        }
    }
}

impl<O, Cod, D, CS> Builder<HasOrder<O>, HasCodec<Cod>, ByteLimit, (), D, CS> {
    /// Bound an initial storage reservation by the final configured budget.
    #[doc(hidden)]
    #[must_use]
    pub const fn byte_budget(&self) -> usize {
        self.flush.max_bytes()
    }

    /// Build an owned sorter under a measured byte budget.
    #[must_use]
    pub fn build<T>(self) -> Sorter<T, O, Cod, (), D, CS, Unkeyed, ByteLimit>
    where
        T: GetSize,
        Cod: Codec + EncodeRun<T> + EncodeRun<OrdinaryRecord<Cod>>,
        O: Compare<T> + Compare<OrdinaryRecord<Cod>>,
        CS: ChunkSorter<T, O> + EstimateSortMemory<T>,
    {
        let accumulator = UnkeyedAccumulator {
            order: self.sort_key.0,
            codec: self.codec.0,
            chunk_sort: self.chunk_sort,
            merge_config: self.config.merge,
            runs: Vec::new(),
            accounting: (),
        };
        Sorter {
            session: Session::new(OwnedBuffer::new(None), accumulator),
            dedup: self.dedup,
            flush: self.flush.bytes,
            _marker: std::marker::PhantomData,
        }
    }
    /// Build a measured unkeyed sorter and clear the selected storage.
    #[doc(hidden)]
    #[must_use]
    pub fn build_measured_in<'arena, B>(
        self,
        storage: &'arena mut B,
    ) -> MeasuredUnkeyed<B, &'arena mut B, O, Cod, D, CS>
    where
        B: Buffer + EstimateBufferMemory,
        for<'items> &'items mut B: ChunkBuffer,
        Cod: Codec
            + EncodeRun<OrdinaryRecord<Cod>>
            + for<'items> EncodeRun<<&'items mut B as ChunkBuffer>::Item>,
        O: Compare<OrdinaryRecord<Cod>> + for<'items> Compare<<&'items mut B as ChunkBuffer>::Item>,
        for<'items> CS: ChunkSorter<<&'items mut B as ChunkBuffer>::Item, O>
            + EstimateSortMemory<<&'items mut B as ChunkBuffer>::Item>,
    {
        let holder = WindowBuffer::borrowed(storage);
        self.build_measured_with(holder)
    }

    /// Build a measured unkeyed sorter and clear the supplied storage.
    #[doc(hidden)]
    #[must_use]
    pub fn build_measured_with<B, H: BorrowMut<B>>(
        self,
        mut holder: WindowBuffer<B, H>,
    ) -> MeasuredUnkeyed<B, H, O, Cod, D, CS>
    where
        B: Buffer + EstimateBufferMemory,
        for<'items> &'items mut B: ChunkBuffer,
        Cod: Codec,
    {
        ChunkBuffer::clear(holder.storage_mut());
        let accumulator = UnkeyedAccumulator {
            order: self.sort_key.0,
            codec: self.codec.0,
            chunk_sort: self.chunk_sort,
            merge_config: self.config.merge,
            runs: Vec::new(),
            accounting: (),
        };
        Sorter {
            session: Session::new(holder, accumulator),
            dedup: self.dedup,
            flush: self.flush.bytes,
            _marker: std::marker::PhantomData,
        }
    }
}

impl<O, Cod, D, CS> Builder<HasOrder<O>, HasCodec<Cod>, ByteLimit<FromInputs>, (), D, CS> {
    /// Build a sorter using input summaries.
    pub fn build<T>(self) -> Sorter<T, O, Cod, (), D, CS, Unkeyed, ByteLimit<FromInputs>>
    where
        T: GetSize,
        Cod: Codec + EncodeRun<T> + EncodeRun<OrdinaryRecord<Cod>>,
        O: Compare<T> + Compare<OrdinaryRecord<Cod>>,
        CS: ChunkSorter<T, O>
            + SummarizeSortInput<T>
            + EstimateSortMemory<T, <CS as SortMemorySummary>::Summary>,
        for<'a> &'a <CS as SortMemorySummary>::Summary: std::ops::Add<
                &'a <CS as SortMemorySummary>::Summary,
                Output = <CS as SortMemorySummary>::Summary,
            >,
    {
        let accumulator = UnkeyedAccumulator {
            order: self.sort_key.0,
            codec: self.codec.0,
            chunk_sort: self.chunk_sort,
            merge_config: self.config.merge,
            runs: Vec::new(),
            accounting: None,
        };
        Sorter {
            session: Session::new(OwnedBuffer::new(None), accumulator),
            dedup: self.dedup,
            flush: self.flush.bytes,
            _marker: std::marker::PhantomData,
        }
    }
}

impl<O, Cod, D, CS> Builder<HasOrder<O>, HasKeyedCodec<Cod>, ItemLimit, (), D, CS> {
    /// Build an item-limited sorter using the complete order.
    #[must_use]
    pub fn build<T>(self) -> Sorter<T, O, Cod, (), D, CS, Keyed, ItemLimit>
    where
        O: DeriveKey<T, StoredKey = Cod::Key>
            + Compare<T>
            + Compare<<<Cod as KeyedCodec>::KeyedCursor<BufReader<File>> as CodecCursor>::Record>,
        Cod: KeyedCodec
            + EncodeKeyedRun<T>
            + EncodeKeyedRun<
                <<Cod as KeyedCodec>::KeyedCursor<BufReader<File>> as CodecCursor>::Record,
            >,
        for<'a> CS: ChunkSorter<crate::key::Keyed<usize, Cod::Key>, KeyedEntryCompare<'a, T, O>>,
    {
        let accumulator = OrderedAccumulator {
            order: self.sort_key.0,
            codec: self.codec.0,
            chunk_sort: self.chunk_sort,
            merge_config: self.config.merge,
            runs: Vec::new(),
            pending: Vec::new(),
            accounting: (),
        };
        Sorter {
            session: Session::new(OwnedBuffer::new(None), accumulator),
            dedup: self.dedup,
            flush: self.flush.max_items,
            _marker: std::marker::PhantomData,
        }
    }
    /// Build a keyed item-limited sorter over cleared borrowed storage.
    #[doc(hidden)]
    #[must_use]
    pub fn build_keyed_in<'arena, B>(
        self,
        storage: &'arena mut B,
    ) -> WindowKeyed<B, &'arena mut B, O, Cod, D, CS>
    where
        B: Buffer,
        for<'items> &'items mut B: ChunkBuffer,
        Cod: KeyedCodec
            + EncodeKeyedRun<KeyedRecord<Cod>>
            + for<'items> EncodeKeyedRun<<&'items mut B as ChunkBuffer>::Item>,
        O: Compare<KeyedRecord<Cod>>
            + for<'items> DeriveKey<<&'items mut B as ChunkBuffer>::Item, StoredKey = Cod::Key>
            + for<'items> Compare<<&'items mut B as ChunkBuffer>::Item>,
        for<'items, 'order> CS: ChunkSorter<
                crate::key::Keyed<usize, Cod::Key>,
                KeyedEntryCompare<'order, <&'items mut B as ChunkBuffer>::Item, O>,
            >,
    {
        let holder = WindowBuffer::borrowed(storage);
        self.build_keyed_with(holder)
    }

    /// Build a keyed item-limited sorter and clear the supplied storage.
    #[doc(hidden)]
    #[must_use]
    pub fn build_keyed_with<B, H: BorrowMut<B>>(
        self,
        mut holder: WindowBuffer<B, H>,
    ) -> WindowKeyed<B, H, O, Cod, D, CS>
    where
        B: Buffer,
        for<'items> &'items mut B: ChunkBuffer,
        Cod: KeyedCodec,
    {
        ChunkBuffer::clear(holder.storage_mut());
        let accumulator = OrderedAccumulator {
            order: self.sort_key.0,
            codec: self.codec.0,
            chunk_sort: self.chunk_sort,
            merge_config: self.config.merge,
            runs: Vec::new(),
            pending: Vec::new(),
            accounting: (),
        };
        Sorter {
            session: Session::new(holder, accumulator),
            dedup: self.dedup,
            flush: self.flush.max_items,
            _marker: std::marker::PhantomData,
        }
    }
}

impl<O, Cod, D, CS> Builder<HasOrder<O>, HasKeyedCodec<Cod>, ByteLimit, (), D, CS> {
    /// Build a measured keyed sorter in caller-provided storage.
    #[doc(hidden)]
    pub fn build_keyed_measured_in<'arena, B>(
        self,
        storage: &'arena mut B,
    ) -> MeasuredKeyed<B, &'arena mut B, O, Cod, D, CS>
    where
        B: Buffer + EstimateBufferMemory,
        for<'items> &'items mut B: ChunkBuffer,
        Cod: KeyedCodec
            + EncodeKeyedRun<KeyedRecord<Cod>>
            + for<'items> EncodeKeyedRun<<&'items mut B as ChunkBuffer>::Item>,
        O: Compare<KeyedRecord<Cod>>
            + for<'items> DeriveKey<<&'items mut B as ChunkBuffer>::Item, StoredKey = Cod::Key>
            + for<'items> Compare<<&'items mut B as ChunkBuffer>::Item>,
        CS: EstimateSortMemory<crate::key::Keyed<usize, Cod::Key>>
            + for<'items, 'order> ChunkSorter<
                crate::key::Keyed<usize, Cod::Key>,
                KeyedEntryCompare<'order, <&'items mut B as ChunkBuffer>::Item, O>,
            >,
    {
        let holder = WindowBuffer::borrowed(storage);
        self.build_keyed_measured_with(holder)
    }

    /// Build a measured keyed sorter and clear the supplied storage.
    #[doc(hidden)]
    #[must_use]
    pub fn build_keyed_measured_with<B, H: BorrowMut<B>>(
        self,
        mut holder: WindowBuffer<B, H>,
    ) -> MeasuredKeyed<B, H, O, Cod, D, CS>
    where
        B: Buffer + EstimateBufferMemory,
        for<'items> &'items mut B: ChunkBuffer,
        Cod: KeyedCodec,
    {
        ChunkBuffer::clear(holder.storage_mut());
        let accumulator = OrderedAccumulator {
            order: self.sort_key.0,
            codec: self.codec.0,
            chunk_sort: self.chunk_sort,
            merge_config: self.config.merge,
            runs: Vec::new(),
            pending: Vec::new(),
            accounting: ByteAccounting::empty(),
        };
        Sorter {
            session: Session::new(holder, accumulator),
            dedup: self.dedup,
            flush: self.flush.bytes,
            _marker: std::marker::PhantomData,
        }
    }

    /// Build a byte-limited sorter using the complete order.
    #[must_use]
    pub fn build<T>(self) -> Sorter<T, O, Cod, (), D, CS, Keyed, ByteLimit>
    where
        T: GetSize,
        Cod: KeyedCodec + EncodeKeyedRun<T> + EncodeKeyedRun<KeyedRecord<Cod>>,
        O: DeriveKey<T, StoredKey = Cod::Key>
            + EstimateKeyMemory<T>
            + Compare<T>
            + Compare<KeyedRecord<Cod>>,
        CS: EstimateSortMemory<crate::key::Keyed<usize, Cod::Key>>
            + for<'a> ChunkSorter<crate::key::Keyed<usize, Cod::Key>, KeyedEntryCompare<'a, T, O>>,
    {
        let accumulator = OrderedAccumulator {
            order: self.sort_key.0,
            codec: self.codec.0,
            chunk_sort: self.chunk_sort,
            merge_config: self.config.merge,
            runs: Vec::new(),
            pending: Vec::new(),
            accounting: ByteAccounting::empty(),
        };
        Sorter {
            session: Session::new(OwnedBuffer::new(None), accumulator),
            dedup: self.dedup,
            flush: self.flush.bytes,
            _marker: std::marker::PhantomData,
        }
    }
}

impl<O, Cod, D, CS> Builder<HasOrder<O>, HasKeyedCodec<Cod>, ByteLimit<FromInputs>, (), D, CS> {
    /// Build a byte-limited keyed sorter using input summaries.
    #[must_use]
    pub fn build<T>(self) -> Sorter<T, O, Cod, (), D, CS, Keyed, ByteLimit<FromInputs>>
    where
        T: GetSize,
        Cod: KeyedCodec + EncodeKeyedRun<T> + EncodeKeyedRun<KeyedRecord<Cod>>,
        O: DeriveKey<T, StoredKey = Cod::Key>
            + EstimateKeyMemory<T>
            + Compare<T>
            + Compare<KeyedRecord<Cod>>,
        CS: SummarizeSortInput<T>
            + EstimateSortMemory<crate::key::Keyed<usize, Cod::Key>, CS::Summary>
            + for<'a> ChunkSorter<crate::key::Keyed<usize, Cod::Key>, KeyedEntryCompare<'a, T, O>>,
        for<'a> &'a CS::Summary: std::ops::Add<&'a CS::Summary, Output = CS::Summary>,
    {
        let accumulator = OrderedAccumulator {
            order: self.sort_key.0,
            codec: self.codec.0,
            chunk_sort: self.chunk_sort,
            merge_config: self.config.merge,
            runs: Vec::new(),
            pending: Vec::new(),
            accounting: None,
        };
        Sorter {
            session: Session::new(OwnedBuffer::new(None), accumulator),
            dedup: self.dedup,
            flush: self.flush.bytes,
            _marker: std::marker::PhantomData,
        }
    }
}
