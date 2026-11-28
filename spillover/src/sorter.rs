//! The external sorter — the main entry point for sorting
//! larger-than-memory datasets.
//!
//! [`Sorter`] ties together all the trait axes ([`SortKey`],
//! [`Compare`], [`Codec`], [`AdjacentDeduplicator`], [`ChunkSorter`]) and the
//! merge engine into a single, configurable pipeline. Construct
//! one via the type-state [`Builder`], push items into it, and
//! call [`finish`](Sorter::finish) to get a finalized sorted output
//! handle.
//!
//! [`SortKey`]: crate::key::SortKey
//! [`Compare`]: crate::compare::Compare
//! [`Codec`]: crate::codec::Codec
//! [`AdjacentDeduplicator`]: crate::dedup::AdjacentDeduplicator
//! [`ChunkSorter`]: crate::chunk::ChunkSorter

use std::{alloc::Layout, collections::TryReserveError, fs::File, io::BufReader};

#[cfg(test)]
use std::io::{BufWriter, Read, Write};

pub mod in_memory;

use get_size2::GetSize;
#[cfg(test)]
use proptest::{prelude::*, test_runner::FileFailurePersistence};

#[cfg(test)]
use crate::{
    chunk::SortMemory,
    codec::{CodecWriter, KeyedCodecCursor, KeyedCodecWriter, TakeOwned},
    compare::Reverse,
    dedup::AdjacentDedup,
    key::Owned,
};

use crate::{
    SortedItemsError,
    chunk::{ChunkSorter, EstimateSortMemory, Sequential, SortMemorySummary, SummarizeSortInput},
    codec::{Codec, CodecCursor, EncodeKeyedRun, EncodeRun, KeyedCodec},
    compare::{Compare, Natural},
    dedup::{Deduplicated, NoDedup},
    key::{DeriveKey, EstimateKeyMemory, KeyCompare, KeyMemory, KeyedEntryCompare, SortKey},
    merge::{KeyedRunMerge, MergeConfig, MergeError, RunMerge, RunMerger, RunWriter, SortedRun},
};

use binding::FlushStrategy;

/// Configuration for the [`Sorter`].
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct SorterConfig {
    /// Configuration for the merge engine.
    pub merge: MergeConfig,
}

// ── Type-state markers for the builder ───────────────────────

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

/// Marker: unkeyed merge path — temporary runs store records without record keys.
pub struct Unkeyed;
/// Marker: keyed merge path — codec implements [`KeyedCodec`],
/// enabling key-first comparisons during merge with fallback
/// full-record comparison when keys tie.
pub struct Keyed;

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
    /// configured here. They receive [`Sorted`] output, not the underlying merge
    /// source; a custom borrowed adapter exposes its own [`VisitSortedItems`]
    /// implementation rather than automatically inheriting [`Sorted::items`].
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
    /// Byte-based budget with a custom sizing function.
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

    /// Byte-based budget for types implementing [`GetSize`].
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
            legacy => (legacy, item_size),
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
    ) -> BorrowedUnkeyed<'arena, B, O, Cod, D, CS>
    where
        B: Buffer,
        for<'items> &'items mut B: ChunkBuffer,
        Cod: Codec
            + EncodeRun<OrdinaryRecord<Cod>>
            + for<'items> EncodeRun<<&'items mut B as ChunkBuffer>::Item>,
        O: Compare<OrdinaryRecord<Cod>> + for<'items> Compare<<&'items mut B as ChunkBuffer>::Item>,
        for<'items> CS: ChunkSorter<<&'items mut B as ChunkBuffer>::Item, O>,
    {
        ChunkBuffer::clear(&mut *storage);
        let holder = ArenaBuffer { storage };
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
    ) -> MeasuredUnkeyed<'arena, B, O, Cod, D, CS>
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
        ChunkBuffer::clear(&mut *storage);
        let holder = ArenaBuffer { storage };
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
    ) -> BorrowedKeyed<'arena, B, O, Cod, D, CS>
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
        ChunkBuffer::clear(&mut *storage);
        let holder = ArenaBuffer { storage };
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
    ) -> Sorter<(), O, Cod, (), D, CS, Keyed, MeasuredArena<'arena, B>>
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
        ChunkBuffer::clear(&mut *storage);
        let holder = ArenaBuffer { storage };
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

type OrdinaryRecord<C> = <<C as Codec>::Cursor<BufReader<File>> as CodecCursor>::Record;
type KeyedRecord<C> = <<C as KeyedCodec>::KeyedCursor<BufReader<File>> as CodecCursor>::Record;

/// A disk-spilling external sorter.
///
/// Push items via [`push`](Self::push), then call
/// [`finish`](Self::finish) to spill residual items, perform required intermediate
/// merges, and return lazy sorted output with optional adjacent deduplication.
///
/// Buffered inputs and decoded records may have different representations.
/// The key extractor or complete order must support both representations.
/// Owned iteration additionally requires the cursor's
/// [`TakeOwned`](crate::codec::TakeOwned) capability.
///
/// - `T`: the item type being sorted
/// - `SK`: a [`SortKey`] extractor or complete record order;
///   keyed complete orders also supply stored-key comparison and derivation
/// - `Cod`: [`Codec`] — reads temporary runs; [`EncodeRun`] and
///   [`EncodeKeyedRun`] supply writing
/// - `Cmp`: [`Compare`] on the key-extractor path, supporting extracted
///   keys and, for keyed merging, stored keys; unused for complete orders
/// - `D`: adjacent post-merge deduplication
/// - `CS`: [`ChunkSorter`] — in-memory sort algorithm and
///   threading model
/// - `M`: merge strategy marker ([`Unkeyed`] or [`Keyed`])
pub struct Sorter<T, SK, Cod, Cmp, D, CS, M = Unkeyed, L = ()>
where
    L: binding::Binding<T, SK, Cod, Cmp, CS, M>,
{
    session: <L as binding::Binding<T, SK, Cod, Cmp, CS, M>>::Session,
    dedup: Option<D>,
    flush: <L as binding::Binding<T, SK, Cod, Cmp, CS, M>>::Policy,
    _marker: std::marker::PhantomData<M>,
}

type SorterSession<T, SK, Cod, Cmp, CS, M> =
    Session<OwnedBuffer<T>, RunAccumulator<SK, Cod, Cmp, CS, M>>;

type BorrowedUnkeyed<'arena, B, O, C, D, CS> =
    Sorter<(), O, C, (), D, CS, Unkeyed, ArenaBuffer<'arena, B>>;

type MeasuredUnkeyed<'arena, B, O, C, D, CS> =
    Sorter<(), O, C, (), D, CS, Unkeyed, MeasuredArena<'arena, B>>;

#[doc(hidden)]
pub struct MeasuredArena<'arena, B>(std::marker::PhantomData<&'arena mut B>);

type BorrowedKeyed<'arena, B, O, C, D, CS> =
    Sorter<(), O, C, (), D, CS, Keyed, ArenaBuffer<'arena, B>>;

/// An exclusive loan of reusable storage, held by a sorter.
#[doc(hidden)]
pub struct ArenaBuffer<'arena, B> {
    storage: &'arena mut B,
}

mod binding {
    use super::{KeyedCodec, MaybeItemSize, MergeConfig, SortedRun};

    /// Flush policy used by the key-extractor builder.
    pub enum FlushStrategy {
        /// Flush according to estimated bytes.
        Bytes {
            /// Maximum estimated bytes.
            budget: usize,
        },
        /// Flush according to fixed-size storage.
        FixedSize {
            /// Maximum modeled bytes.
            budget: usize,
        },
        /// Flush according to item count.
        Items {
            /// Maximum buffered items.
            max_items: usize,
        },
    }

    pub struct OwnedBuffer<T> {
        pub(super) items: Vec<T>,
        pub(super) active_bytes: usize,
        pub(super) item_size: MaybeItemSize<T>,
    }

    pub struct Session<B, A> {
        pub(super) buffer: B,
        pub(super) accumulator: A,
    }

    pub struct RunAccumulator<SK, Cod, Cmp, CS, M> {
        pub(super) sort_key: SK,
        pub(super) codec: Cod,
        pub(super) compare: Cmp,
        pub(super) chunk_sort: CS,
        pub(super) merge_config: MergeConfig,
        pub(super) runs: Vec<SortedRun>,
        pub(super) _marker: std::marker::PhantomData<fn() -> M>,
    }

    pub struct OrderedAccumulator<O, C: KeyedCodec, CS, A = ()> {
        pub(super) order: O,
        pub(super) codec: C,
        pub(super) chunk_sort: CS,
        pub(super) merge_config: MergeConfig,
        pub(super) runs: Vec<SortedRun>,
        pub(super) pending: Vec<crate::key::Keyed<usize, C::Key>>,
        pub(super) accounting: A,
    }

    pub struct UnkeyedAccumulator<O, C, CS, A = ()> {
        pub(super) order: O,
        pub(super) codec: C,
        pub(super) chunk_sort: CS,
        pub(super) merge_config: MergeConfig,
        pub(super) runs: Vec<SortedRun>,
        pub(super) accounting: A,
    }

    #[derive(Clone)]
    pub struct ByteAccounting {
        pub(super) payload_heap: Option<usize>,
        pub(super) retained_keys: Option<usize>,
        pub(super) missing_keys: Option<usize>,
        pub(super) derivation_scratch: usize,
    }

    pub struct ChunkMemorySummary<S> {
        pub(super) key: Option<super::KeyMemory>,
        pub(super) prepared_heap: Option<usize>,
        pub(super) missing_scratch: usize,
        pub(super) algorithm: S,
    }

    pub trait Binding<T, SK, Cod, Cmp, CS, M> {
        type Session;
        /// Policy representation associated with the builder path.
        type Policy;
    }

    impl<T, SK, Cod, Cmp, CS, M> Binding<T, SK, Cod, Cmp, CS, M> for () {
        type Session = super::SorterSession<T, SK, Cod, Cmp, CS, M>;
        type Policy = FlushStrategy;
    }

    impl<T, O, Cod: crate::codec::KeyedCodec, CS> Binding<T, O, Cod, (), CS, super::Keyed>
        for super::ItemLimit
    {
        type Session = Session<OwnedBuffer<T>, OrderedAccumulator<O, Cod, CS>>;
        type Policy = usize;
    }
    impl<T, O, Cod, CS> Binding<T, O, Cod, (), CS, super::Unkeyed> for super::ItemLimit {
        type Session = Session<OwnedBuffer<T>, UnkeyedAccumulator<O, Cod, CS>>;
        type Policy = usize;
    }
    impl<T, O, Cod, CS> Binding<T, O, Cod, (), CS, super::Unkeyed> for super::ByteLimit {
        type Session = Session<OwnedBuffer<T>, UnkeyedAccumulator<O, Cod, CS>>;
        type Policy = usize;
    }
    impl<T, O, Cod, CS: super::SortMemorySummary> Binding<T, O, Cod, (), CS, super::Unkeyed>
        for super::ByteLimit<super::FromInputs>
    {
        type Session = Session<OwnedBuffer<T>, UnkeyedAccumulator<O, Cod, CS, Option<CS::Summary>>>;
        type Policy = usize;
    }
    impl<B, O, C, CS> Binding<(), O, C, (), CS, super::Unkeyed> for super::ArenaBuffer<'_, B> {
        type Session = Session<Self, UnkeyedAccumulator<O, C, CS>>;
        type Policy = usize;
    }
    impl<'a, B, O, C, CS> Binding<(), O, C, (), CS, super::Unkeyed> for super::MeasuredArena<'a, B> {
        type Session = Session<super::ArenaBuffer<'a, B>, UnkeyedAccumulator<O, C, CS>>;
        type Policy = usize;
    }
    impl<B, O, C: crate::codec::KeyedCodec, CS> Binding<(), O, C, (), CS, super::Keyed>
        for super::ArenaBuffer<'_, B>
    {
        type Session = Session<Self, OrderedAccumulator<O, C, CS>>;
        type Policy = usize;
    }
    impl<'a, B, O, C: crate::codec::KeyedCodec, CS> Binding<(), O, C, (), CS, super::Keyed>
        for super::MeasuredArena<'a, B>
    {
        type Session =
            Session<super::ArenaBuffer<'a, B>, OrderedAccumulator<O, C, CS, ByteAccounting>>;
        type Policy = usize;
    }
    impl<T, O, Cod: crate::codec::KeyedCodec, CS> Binding<T, O, Cod, (), CS, super::Keyed>
        for super::ByteLimit
    {
        type Session = Session<OwnedBuffer<T>, OrderedAccumulator<O, Cod, CS, ByteAccounting>>;
        type Policy = usize;
    }
    impl<T, O, Cod: crate::codec::KeyedCodec, CS: super::SortMemorySummary>
        Binding<T, O, Cod, (), CS, super::Keyed> for super::ByteLimit<super::FromInputs>
    {
        type Session = Session<
            OwnedBuffer<T>,
            OrderedAccumulator<O, Cod, CS, Option<ChunkMemorySummary<CS::Summary>>>,
        >;
        type Policy = usize;
    }
}

use binding::{
    ByteAccounting, ChunkMemorySummary, OrderedAccumulator, OwnedBuffer, RunAccumulator, Session,
    UnkeyedAccumulator,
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

trait MeasureMemory<Input: ?Sized> {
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

struct MeasuredInput<T> {
    input: T,
    heap: usize,
}

enum Evidence<'a, S> {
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

struct MemoryQuery<'a, T, A: MeasureMemory<T>> {
    accumulator: &'a A,
    evidence: Evidence<'a, A::Summary>,
    storage: BufferMemory,
    summary_heap: usize,
}

impl<T, A: ContextualMemory<T>> MemoryQuery<'_, T, A> {
    fn peak_bytes(&self) -> usize {
        let report = self.evidence.report(&self.storage, self.summary_heap);
        self.accumulator
            .evaluate_peak(&report, self.evidence.summary())
    }
}

// Contextual sessions maintain active_bytes as measured heap, unlike legacy
// sessions where it can contain opaque item-size callback totals.
struct OwnedHeapReport<'a, T> {
    buffer: &'a OwnedBuffer<T>,
}

impl<T> EstimateBufferMemory for OwnedHeapReport<'_, T> {
    fn memory(&self) -> BufferMemory {
        self.buffer.storage_memory(0, 0)
    }
}

trait ContextualMemory<T>: MeasureMemory<T> {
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
    fn heap_report(&self) -> OwnedHeapReport<'_, T>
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

    fn push_contextual(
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

type ItemSize<T> = Box<dyn Fn(&T) -> usize + Send + Sync>;
type MaybeItemSize<T> = Option<ItemSize<T>>;

/// Storage-only insertion and spill bounds for a logical window.
#[doc(hidden)]
pub struct BufferMemory {
    item_count: usize,
    insertion_peak_bytes: usize,
    spill_peak_bytes: usize,
}
impl BufferMemory {
    #[doc(hidden)]
    #[must_use]
    pub const fn new(
        item_count: usize,
        insertion_peak_bytes: usize,
        spill_peak_bytes: usize,
    ) -> Self {
        Self {
            item_count,
            insertion_peak_bytes,
            spill_peak_bytes,
        }
    }
    #[doc(hidden)]
    #[must_use]
    pub const fn item_count(&self) -> usize {
        self.item_count
    }
}
#[doc(hidden)]
pub trait EstimateBufferMemory {
    fn memory(&self) -> BufferMemory;
}

/// Failure to prepare storage for an input.
#[derive(Debug)]
pub enum BufferError {
    /// The requested item count or allocation layout cannot be represented.
    CapacityOverflow,
    /// The allocator could not reserve the requested capacity.
    Reserve(TryReserveError),
}

impl std::fmt::Display for BufferError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::CapacityOverflow => formatter.write_str("buffer capacity overflow"),
            Self::Reserve(error) => write!(formatter, "buffer reservation failed: {error}"),
        }
    }
}

impl std::error::Error for BufferError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::CapacityOverflow => None,
            Self::Reserve(error) => Some(error),
        }
    }
}

/// An input could not be admitted or a run could not be completed.
/// Retrying after a run completion error is not guaranteed to succeed.
#[derive(Debug)]
pub enum PushError<S, R> {
    /// Storage preparation failed before logical insertion.
    Storage(S),
    /// Completing a run failed, either before or after insertion.
    Run(R),
}

impl<S, R> From<S> for PushError<S, R> {
    fn from(error: S) -> Self {
        Self::Storage(error)
    }
}

impl<S: std::fmt::Display, R: std::fmt::Display> std::fmt::Display for PushError<S, R> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Storage(error) => write!(formatter, "input admission failed: {error}"),
            Self::Run(error) => write!(formatter, "run completion failed: {error}"),
        }
    }
}

impl<S: std::error::Error + 'static, R: std::error::Error + 'static> std::error::Error
    for PushError<S, R>
{
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Storage(error) => Some(error),
            Self::Run(error) => Some(error),
        }
    }
}

/// Admit an input after allowing the caller to inspect a projected window.
///
/// Implementations capture input fields needed for admission once, then invoke
/// `before` exactly once before reserving or inserting. A measured projection
/// uses [`BufferMemory`], saturating impossible forecasts to maximum values;
/// unmeasured implementations may use `()`. The callback may clear the buffer
/// to complete a run, so checked preparation must use the resulting storage.
///
/// On callback or preparation failure no logical input is inserted, although
/// successful earlier reservations may leave increased capacity. The callback's
/// output is returned only after admission succeeds.
///
/// An unmeasured adapter cannot satisfy a measured admission requirement:
///
/// ```compile_fail
/// use spillover::sorter::{BufferMemory, StageInput};
/// fn measured<B: StageInput<u8, Projection = BufferMemory>>(_: &B) {}
/// let values: Vec<u8> = Vec::new();
/// measured(&values);
/// ```
pub trait StageInput<I> {
    /// Failure from checked preparation or reservation.
    type Error;
    /// Projected storage cost, or `()` for an unmeasured input.
    type Projection;

    /// Invoke `before` with the projection and then admit the captured input.
    ///
    /// # Errors
    /// Returns a callback error or a converted storage preparation error.
    fn insert<E, F, Output>(&mut self, input: I, before: F) -> Result<Output, E>
    where
        E: From<Self::Error>,
        F: FnOnce(&mut Self, Self::Projection) -> Result<Output, E>;
}

impl<T> StageInput<T> for Vec<T> {
    type Error = BufferError;
    type Projection = ();

    fn insert<E, F, Output>(&mut self, input: T, before: F) -> Result<Output, E>
    where
        E: From<Self::Error>,
        F: FnOnce(&mut Self, ()) -> Result<Output, E>,
    {
        let output = before(self, ())?;
        self.try_reserve(1).map_err(BufferError::Reserve)?;
        self.push(input);
        Ok(output)
    }
}
/// Shared observation of a buffer's logical contents.
///
/// The count includes items with no payload bytes and must agree with the number
/// of items exposed for the next commit. Observation must be cheap: use existing
/// metadata rather than scanning records or constructing views.
///
/// This capability does not imply insertion, traversal, memory usage, allocation
/// behavior, or lifecycle ownership.
pub trait Buffer {
    /// Return the number of logical items currently buffered.
    fn len(&self) -> usize;

    /// Return whether the logical item count is zero.
    ///
    /// Overrides must remain equivalent to `self.len() == 0`.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl<T> Buffer for Vec<T> {
    fn len(&self) -> usize {
        Self::len(self)
    }
}

impl<T> Buffer for [T] {
    fn len(&self) -> usize {
        <[T]>::len(self)
    }
}

impl<T, const N: usize> Buffer for [T; N] {
    fn len(&self) -> usize {
        N
    }
}

fn growth_target<T>(items: &Vec<T>, required: usize) -> Option<usize> {
    let layout = Layout::array::<T>(required).ok()?;
    let capacity = items.capacity();
    if layout.size() == 0 || required <= capacity {
        return Some(required);
    }
    let doubled = capacity.checked_mul(2).unwrap_or(required);
    let requested = doubled.max(required);
    if Layout::array::<T>(requested).is_ok() {
        Some(requested)
    } else {
        Some(required)
    }
}

#[cfg(test)]
std::thread_local! {
    static FAIL_OWNED_ADMISSION: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static FAIL_KEY_RESERVATION: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn reserve_pending<T>(pending: &mut Vec<T>, required: usize) -> Result<(), BufferError> {
    #[cfg(test)]
    let required = if FAIL_KEY_RESERVATION.with(|failure| failure.replace(false)) {
        usize::MAX
    } else {
        required
    };
    let requested = growth_target(pending, required).ok_or(BufferError::CapacityOverflow)?;
    if requested > pending.capacity() {
        let additional = requested
            .checked_sub(pending.len())
            .ok_or(BufferError::CapacityOverflow)?;
        pending
            .try_reserve_exact(additional)
            .map_err(BufferError::Reserve)?;
    }
    Ok(())
}

impl<T> OwnedBuffer<T> {
    fn new(item_size: MaybeItemSize<T>) -> Self {
        Self {
            items: Vec::new(),
            active_bytes: 0,
            item_size,
        }
    }

    fn growth_target(&self, required: usize) -> Option<usize> {
        growth_target(&self.items, required)
    }

    fn storage_memory(&self, additional_items: usize, additional_heap: usize) -> BufferMemory {
        let item_count = self.items.len().checked_add(additional_items);
        let occupied_bytes = item_count.and_then(|count| {
            let layout = Layout::array::<T>(count).ok()?;
            Some(layout.size())
        });
        let insertion_peak_bytes = item_count.and_then(|required| {
            let requested_capacity = self.growth_target(required)?;
            let current_capacity = self.items.capacity();
            if requested_capacity <= current_capacity {
                return occupied_bytes;
            }

            let old_layout = Layout::array::<T>(current_capacity).ok()?;
            let requested_layout = Layout::array::<T>(requested_capacity).ok()?;
            let old_bytes = old_layout.size();
            let requested_bytes = requested_layout.size();
            old_bytes.checked_add(requested_bytes)
        });

        let payload = self.active_bytes.saturating_add(additional_heap);
        let insertion_peak_bytes = insertion_peak_bytes
            .unwrap_or(usize::MAX)
            .saturating_add(payload);
        let spill_peak_bytes = occupied_bytes.unwrap_or(usize::MAX).saturating_add(payload);
        BufferMemory::new(
            item_count.unwrap_or(usize::MAX),
            insertion_peak_bytes,
            spill_peak_bytes,
        )
    }

    fn insert_with_heap<E, F, Output>(
        &mut self,
        input: T,
        heap: usize,
        before: F,
    ) -> Result<Output, E>
    where
        E: From<BufferError>,
        F: FnOnce(&mut Self, BufferMemory) -> Result<Output, E>,
    {
        let projection = self.storage_memory(1, heap);
        let output = before(self, projection)?;
        #[cfg(test)]
        if FAIL_OWNED_ADMISSION.with(|fail| fail.replace(false)) {
            return Err(BufferError::CapacityOverflow.into());
        }
        let required = self
            .items
            .len()
            .checked_add(1)
            .ok_or(BufferError::CapacityOverflow)?;
        let target = self
            .growth_target(required)
            .ok_or(BufferError::CapacityOverflow)?;
        if target > self.items.capacity() {
            let additional = target
                .checked_sub(self.items.len())
                .ok_or(BufferError::CapacityOverflow)?;
            self.items
                .try_reserve_exact(additional)
                .map_err(BufferError::Reserve)?;
        }
        self.items.push(input);
        self.active_bytes = self.active_bytes.saturating_add(heap);
        Ok(output)
    }
}

impl<T> Buffer for OwnedBuffer<T> {
    fn len(&self) -> usize {
        self.items.len()
    }
}

impl<T> StageInput<T> for OwnedBuffer<T> {
    type Error = BufferError;
    type Projection = BufferMemory;

    fn insert<E, F, Output>(&mut self, input: T, before: F) -> Result<Output, E>
    where
        E: From<Self::Error>,
        F: FnOnce(&mut Self, BufferMemory) -> Result<Output, E>,
    {
        let heap = self.item_size.as_ref().map_or(0, |size| size(&input));
        self.insert_with_heap(input, heap, before)
    }
}

impl<T> StageInput<MeasuredInput<T>> for OwnedBuffer<T> {
    type Error = BufferError;
    type Projection = BufferMemory;

    fn insert<E, F, Output>(&mut self, input: MeasuredInput<T>, before: F) -> Result<Output, E>
    where
        E: From<Self::Error>,
        F: FnOnce(&mut Self, BufferMemory) -> Result<Output, E>,
    {
        self.insert_with_heap(input.input, input.heap, before)
    }
}

trait StorageOwner {
    type Storage;

    fn storage(&self) -> &Self::Storage;
    fn storage_mut(&mut self) -> &mut Self::Storage;
}

impl<T> StorageOwner for OwnedBuffer<T> {
    type Storage = Self;

    fn storage(&self) -> &Self::Storage {
        self
    }

    fn storage_mut(&mut self) -> &mut Self::Storage {
        self
    }
}

impl<B> StorageOwner for ArenaBuffer<'_, B> {
    type Storage = B;

    fn storage(&self) -> &Self::Storage {
        self.storage
    }

    fn storage_mut(&mut self) -> &mut Self::Storage {
        self.storage
    }
}

/// Scoped representation of the current chunk, implemented for a short mutable borrow.
#[doc(hidden)]
pub trait ChunkBuffer {
    /// Item seen by the chunk sorter and initial writer.
    type Item;
    /// Mutable contiguous view of the current items.
    type Items: AsMut<[Self::Item]>;

    /// Expose exactly the current logical items without clearing storage.
    fn items(self) -> Self::Items;
    /// Clear logical items while allowing reusable backing storage to remain.
    fn clear(self);
}

impl<'items, T> ChunkBuffer for &'items mut OwnedBuffer<T> {
    type Item = T;
    type Items = &'items mut [T];

    fn items(self) -> Self::Items {
        &mut self.items
    }

    fn clear(self) {
        self.items.clear();
        self.active_bytes = 0;
    }
}

impl FlushStrategy {
    fn fixed_size_peak(memory: &BufferMemory, write_buffer_bytes: usize) -> usize {
        let spill_peak_bytes = if memory.item_count == 0 {
            0
        } else {
            memory.spill_peak_bytes.saturating_add(write_buffer_bytes)
        };
        memory.insertion_peak_bytes.max(spill_peak_bytes)
    }

    fn should_flush_after_push<T>(
        &self,
        buffer: &OwnedBuffer<T>,
        write_buffer_bytes: usize,
    ) -> bool {
        match self {
            Self::Bytes { budget } => buffer.active_bytes >= *budget,
            Self::FixedSize { budget } => {
                let memory = buffer.storage_memory(0, 0);
                let current_peak = Self::fixed_size_peak(&memory, write_buffer_bytes);
                current_peak >= *budget
            }
            Self::Items { max_items } => buffer.len() >= *max_items,
        }
    }
}

impl<B, A> Session<B, A> {
    const fn new(buffer: B, accumulator: A) -> Self {
        Self {
            buffer,
            accumulator,
        }
    }

    fn buffer(&self) -> &B::Storage
    where
        B: StorageOwner,
    {
        self.buffer.storage()
    }
}

impl<T, A> Session<OwnedBuffer<T>, A> {
    fn push_item(
        &mut self,
        item: T,
        max_items: usize,
    ) -> Result<(), PushError<BufferError, A::Error>>
    where
        A: AccumulateItems<T>,
    {
        self.buffer.insert(
            item,
            |_, _| -> Result<(), PushError<BufferError, A::Error>> { Ok(()) },
        )?;
        if self.buffer.len() >= max_items {
            self.commit().map_err(PushError::Run)?;
        }
        Ok(())
    }
}

impl<B, O, C, D, CS> BorrowedUnkeyed<'_, B, O, C, D, CS>
where
    B: Buffer,
    for<'items> &'items mut B: ChunkBuffer,
    C: Codec
        + EncodeRun<OrdinaryRecord<C>>
        + for<'items> EncodeRun<<&'items mut B as ChunkBuffer>::Item>,
    O: Compare<OrdinaryRecord<C>> + for<'items> Compare<<&'items mut B as ChunkBuffer>::Item>,
    for<'items> CS: ChunkSorter<<&'items mut B as ChunkBuffer>::Item, O>,
{
    /// Insert an input and spill when the borrowed storage reaches its item limit.
    ///
    /// # Errors
    /// Returns a storage preparation or run completion error. A failed preflush
    /// does not insert the input; a failed postflush leaves it in storage.
    /// Earlier successful runs and reservations are not rolled back.
    pub fn push<I>(&mut self, input: I) -> Result<(), PushError<B::Error, MergeError<C::Error>>>
    where
        B: StageInput<I>,
    {
        self.session.push_borrowed_item(input, self.flush)
    }

    /// Commit any residual items and return output that does not borrow storage.
    ///
    /// # Errors
    /// Returns an error if spilling or initializing the merge fails.
    pub fn finish(self) -> Result<UnkeyedOutput<C, O, D>, MergeError<C::Error>> {
        let merged = self.session.finish()?;
        Ok(Sorted::new(Deduplicated::new(merged, self.dedup)))
    }
}

fn measured_peak<'items, B, O, C, CS>(
    _storage: &'items B,
    accumulator: &UnkeyedAccumulator<O, C, CS>,
    report: &BufferMemory,
) -> usize
where
    &'items mut B: ChunkBuffer,
    CS: EstimateSortMemory<<&'items mut B as ChunkBuffer>::Item>,
{
    let sort = accumulator.chunk_sort.sort_memory(report.item_count, &());
    unkeyed_peak(report, &sort, accumulator.merge_config.write_buffer_bytes)
}

fn unkeyed_peak(
    report: &BufferMemory,
    sort: &crate::chunk::SortMemory,
    write_buffer_bytes: usize,
) -> usize {
    let retained = sort.retained_bytes();
    let insertion = report.insertion_peak_bytes.saturating_add(retained);
    if report.item_count == 0 {
        return insertion;
    }
    let spill = report.spill_peak_bytes.saturating_add(retained);
    let sorting = spill.saturating_add(sort.scratch_bytes());
    let writing = spill.saturating_add(write_buffer_bytes);
    insertion.max(sorting).max(writing)
}

impl<B, O, C, D, CS> MeasuredUnkeyed<'_, B, O, C, D, CS>
where
    B: Buffer + EstimateBufferMemory,
    for<'items> &'items mut B: ChunkBuffer,
    C: Codec
        + EncodeRun<OrdinaryRecord<C>>
        + for<'items> EncodeRun<<&'items mut B as ChunkBuffer>::Item>,
    O: Compare<OrdinaryRecord<C>> + for<'items> Compare<<&'items mut B as ChunkBuffer>::Item>,
    for<'items> CS: ChunkSorter<<&'items mut B as ChunkBuffer>::Item, O>
        + EstimateSortMemory<<&'items mut B as ChunkBuffer>::Item>,
{
    /// Insert an input and spill when its measured window reaches the budget.
    ///
    /// # Errors
    /// Returns a storage preparation or run completion error. Failed preflush
    /// or preparation does not insert the input; a failed postflush leaves it
    /// in storage. Earlier completed runs and reservations are not rolled back.
    pub fn push<I>(&mut self, input: I) -> Result<(), PushError<B::Error, MergeError<C::Error>>>
    where
        B: StageInput<I, Projection = BufferMemory>,
    {
        let budget = self.flush;
        let storage = &mut *self.session.buffer.storage;
        let accumulator = &mut self.session.accumulator;
        storage.insert(
            input,
            |storage, report| -> Result<(), PushError<B::Error, MergeError<C::Error>>> {
                let peak = measured_peak(storage, accumulator, &report);
                if !storage.is_empty() && peak >= budget {
                    commit_parts(storage, accumulator).map_err(PushError::Run)?;
                }
                Ok(())
            },
        )?;
        let report = self.session.buffer().memory();
        if measured_peak(self.session.buffer(), &self.session.accumulator, &report) >= budget {
            self.session.commit().map_err(PushError::Run)?;
        }
        Ok(())
    }

    /// Commit any residual items and return output that does not borrow storage.
    ///
    /// # Errors
    /// Returns an error if spilling or initializing the merge fails.
    pub fn finish(self) -> Result<UnkeyedOutput<C, O, D>, MergeError<C::Error>> {
        let merged = self.session.finish()?;
        Ok(Sorted::new(Deduplicated::new(merged, self.dedup)))
    }
}

impl<B, O, C, D, CS> BorrowedKeyed<'_, B, O, C, D, CS>
where
    B: Buffer,
    for<'items> &'items mut B: ChunkBuffer,
    C: KeyedCodec
        + EncodeKeyedRun<KeyedRecord<C>>
        + for<'items> EncodeKeyedRun<<&'items mut B as ChunkBuffer>::Item>,
    O: Compare<KeyedRecord<C>>
        + for<'items> DeriveKey<<&'items mut B as ChunkBuffer>::Item, StoredKey = C::Key>
        + for<'items> Compare<<&'items mut B as ChunkBuffer>::Item>,
    for<'items, 'order> CS: ChunkSorter<
            crate::key::Keyed<usize, C::Key>,
            KeyedEntryCompare<'order, <&'items mut B as ChunkBuffer>::Item, O>,
        >,
{
    /// Insert an input into borrowed storage.
    ///
    /// # Errors
    /// Returns a storage preparation or run completion error. A failed preflush
    /// does not insert the input; a failed postflush leaves it in storage.
    /// Earlier successful runs and reservations are not rolled back.
    pub fn push<I>(&mut self, input: I) -> Result<(), PushError<B::Error, MergeError<C::Error>>>
    where
        B: StageInput<I>,
    {
        self.session.push_borrowed_item(input, self.flush)
    }

    /// Finish and return output independent of the storage loan.
    ///
    /// # Errors
    /// Returns a spill or merge error.
    pub fn finish(self) -> Result<OrderedOutput<C, O, D>, MergeError<C::Error>> {
        let merged = self.session.finish()?;
        Ok(Sorted::new(Deduplicated::new(merged, self.dedup)))
    }
}

impl<B, O, C, D, CS> Sorter<(), O, C, (), D, CS, Keyed, MeasuredArena<'_, B>>
where
    B: Buffer + EstimateBufferMemory,
    for<'items> &'items mut B: ChunkBuffer,
    C: KeyedCodec
        + EncodeKeyedRun<KeyedRecord<C>>
        + for<'items> EncodeKeyedRun<<&'items mut B as ChunkBuffer>::Item>,
    O: Compare<KeyedRecord<C>>
        + for<'items> DeriveKey<<&'items mut B as ChunkBuffer>::Item, StoredKey = C::Key>
        + for<'items> Compare<<&'items mut B as ChunkBuffer>::Item>,
    CS: EstimateSortMemory<crate::key::Keyed<usize, C::Key>>
        + for<'items, 'order> ChunkSorter<
            crate::key::Keyed<usize, C::Key>,
            KeyedEntryCompare<'order, <&'items mut B as ChunkBuffer>::Item, O>,
        >,
{
    /// Admit a borrowed input under the measured byte budget.
    ///
    /// # Errors
    /// Returns a storage preparation or run completion error. A failed
    /// preflush or preparation does not insert the input; a failed postflush
    /// leaves it in storage. Completed runs and reservations are not rolled back.
    #[doc(hidden)]
    pub fn push<'input, I: ?Sized>(
        &mut self,
        input: &'input I,
    ) -> Result<(), PushError<B::Error, MergeError<C::Error>>>
    where
        B: StageInput<&'input I, Projection = BufferMemory>,
        O: EstimateKeyMemory<I>,
    {
        self.session.push_keyed_measured(input, self.flush)
    }

    #[doc(hidden)]
    pub fn finish(self) -> Result<OrderedOutput<C, O, D>, MergeError<C::Error>> {
        let merged = self.session.finish()?;
        Ok(Sorted::new(Deduplicated::new(merged, self.dedup)))
    }
}

impl<B, A> Session<ArenaBuffer<'_, B>, A>
where
    B: Buffer,
    for<'items> &'items mut B: ChunkBuffer,
{
    fn push_borrowed_item<I, E>(
        &mut self,
        input: I,
        max_items: usize,
    ) -> Result<(), PushError<B::Error, E>>
    where
        B: StageInput<I>,
        for<'items> A: AccumulateItems<<&'items mut B as ChunkBuffer>::Item, Error = E>,
    {
        let storage = &mut *self.buffer.storage;
        let accumulator = &mut self.accumulator;
        storage.insert(input, |storage, _| -> Result<(), PushError<B::Error, E>> {
            let current = storage.len();
            if current != 0 && current >= max_items {
                commit_parts(storage, accumulator).map_err(PushError::Run)?;
            }
            Ok(())
        })?;
        if self.buffer().len() >= max_items {
            self.commit().map_err(PushError::Run)?;
        }
        Ok(())
    }
}

trait AccumulateItems<I> {
    type Error;
    type Final;

    fn accumulate(&mut self, items: &mut [I]) -> Result<(), Self::Error>;
    fn finish(self) -> Result<Self::Final, Self::Error>;
}

impl<B, A> Session<B, A> {
    fn commit<E>(&mut self) -> Result<(), E>
    where
        B: StorageOwner,
        B::Storage: Buffer,
        for<'items> &'items mut B::Storage: ChunkBuffer,
        for<'items> A: AccumulateItems<<&'items mut B::Storage as ChunkBuffer>::Item, Error = E>,
    {
        let storage = self.buffer.storage_mut();
        commit_parts(storage, &mut self.accumulator)
    }

    fn finish<E, F>(mut self) -> Result<F, E>
    where
        B: StorageOwner,
        B::Storage: Buffer,
        for<'items> &'items mut B::Storage: ChunkBuffer,
        for<'items> A:
            AccumulateItems<<&'items mut B::Storage as ChunkBuffer>::Item, Error = E, Final = F>,
    {
        self.commit()?;
        let finish_accumulator =
            <A as AccumulateItems<<&mut B::Storage as ChunkBuffer>::Item>>::finish;
        finish_accumulator(self.accumulator)
    }
}

fn commit_parts<B, A, E>(storage: &mut B, accumulator: &mut A) -> Result<(), E>
where
    B: Buffer,
    for<'items> &'items mut B: ChunkBuffer,
    for<'items> A: AccumulateItems<<&'items mut B as ChunkBuffer>::Item, Error = E>,
{
    if storage.is_empty() {
        return Ok(());
    }

    {
        let mut items = ChunkBuffer::items(&mut *storage);
        accumulator.accumulate(items.as_mut())?;
    }

    ChunkBuffer::clear(storage);
    Ok(())
}

impl<T, SK, Cod, Cmp, CS, M> Session<OwnedBuffer<T>, RunAccumulator<SK, Cod, Cmp, CS, M>> {
    fn push<E>(&mut self, item: T, policy: &FlushStrategy) -> Result<(), PushError<BufferError, E>>
    where
        RunAccumulator<SK, Cod, Cmp, CS, M>: AccumulateItems<T, Error = E>,
    {
        let write_buffer_bytes = self.accumulator.merge_config.write_buffer_bytes;
        let accumulator = &mut self.accumulator;
        self.buffer.insert(
            item,
            |storage, projection| -> Result<(), PushError<BufferError, E>> {
                let preflush = match policy {
                    FlushStrategy::FixedSize { budget } => {
                        FlushStrategy::fixed_size_peak(&projection, write_buffer_bytes) >= *budget
                    }
                    _ => false,
                };
                if !storage.is_empty() && preflush {
                    commit_parts(storage, accumulator).map_err(PushError::Run)?;
                }
                Ok(())
            },
        )?;

        if policy.should_flush_after_push(&self.buffer, write_buffer_bytes) {
            self.commit().map_err(PushError::Run)?;
        }

        Ok(())
    }
}

impl<SK, Cod, Cmp, CS, M> RunAccumulator<SK, Cod, Cmp, CS, M> {
    fn new(sort_key: SK, codec: Cod, compare: Cmp, chunk_sort: CS, config: MergeConfig) -> Self {
        Self {
            sort_key,
            codec,
            compare,
            chunk_sort,
            merge_config: config,
            runs: Vec::new(),
            _marker: std::marker::PhantomData,
        }
    }
}

impl<T, O, C, CS, A: Default> AccumulateItems<T> for UnkeyedAccumulator<O, C, CS, A>
where
    C: Codec + EncodeRun<T> + EncodeRun<OrdinaryRecord<C>>,
    O: Compare<T> + Compare<OrdinaryRecord<C>>,
    CS: ChunkSorter<T, O>,
{
    type Error = MergeError<C::Error>;
    type Final = RunMerge<C, O>;

    fn accumulate(&mut self, items: &mut [T]) -> Result<(), Self::Error> {
        self.chunk_sort.sort(items, &self.order);
        let writer = RunWriter::new_unkeyed(self.codec, &self.merge_config);
        let run = writer.write_sorted(items)?;
        self.runs.push(run);
        self.accounting = A::default();
        Ok(())
    }

    fn finish(self) -> Result<Self::Final, Self::Error> {
        let merger = RunMerger::new(self.codec, self.order, self.merge_config);
        merger.merge(self.runs)
    }
}

impl<T, SK, Cod, Cmp, CS> AccumulateItems<T> for RunAccumulator<SK, Cod, Cmp, CS, Unkeyed>
where
    T: 'static,
    SK: SortKey<T> + Copy + Send + Sync + 'static,
    Cod: Codec
        + EncodeRun<T>
        + EncodeRun<<<Cod as Codec>::Cursor<BufReader<File>> as CodecCursor>::Record>
        + Copy
        + 'static,
    Cmp: for<'a> Compare<SK::Key<'a>> + Copy + Send + Sync + 'static,
    KeyCompare<SK, Cmp>: Compare<<<Cod as Codec>::Cursor<BufReader<File>> as CodecCursor>::Record>,
    CS: ChunkSorter<T, KeyCompare<SK, Cmp>>,
{
    type Error = MergeError<Cod::Error>;
    type Final = RunMerge<Cod, KeyCompare<SK, Cmp>>;

    fn accumulate(&mut self, items: &mut [T]) -> Result<(), MergeError<Cod::Error>> {
        let item_cmp = KeyCompare::new(self.sort_key, self.compare);
        self.chunk_sort.sort(items, &item_cmp);

        let run_writer = RunWriter::new_unkeyed(self.codec, &self.merge_config);
        let run = run_writer.write_sorted(items)?;
        self.runs.push(run);

        Ok(())
    }

    fn finish(self) -> Result<Self::Final, MergeError<Cod::Error>> {
        let item_cmp = KeyCompare::new(self.sort_key, self.compare);
        let run_merger = RunMerger::new(self.codec, item_cmp, self.merge_config);

        run_merger.merge(self.runs)
    }
}

impl<T, SK, Cod, Cmp, CS> AccumulateItems<T> for RunAccumulator<SK, Cod, Cmp, CS, Keyed>
where
    T: 'static,
    SK: SortKey<T> + Copy + Send + Sync + 'static,
    Cod: KeyedCodec
        + EncodeKeyedRun<T>
        + crate::codec::DeriveKey<T>
        + EncodeKeyedRun<<<Cod as KeyedCodec>::KeyedCursor<BufReader<File>> as CodecCursor>::Record>
        + Copy
        + 'static,
    Cmp: for<'a> Compare<SK::Key<'a>> + Compare<Cod::Key> + Copy + Send + Sync + 'static,
    KeyCompare<SK, Cmp>:
        Compare<<<Cod as KeyedCodec>::KeyedCursor<BufReader<File>> as CodecCursor>::Record>,
    CS: ChunkSorter<T, KeyCompare<SK, Cmp>>,
{
    type Error = MergeError<Cod::Error>;
    type Final = KeyedRunMerge<Cod, Cmp, KeyCompare<SK, Cmp>>;

    fn accumulate(&mut self, items: &mut [T]) -> Result<(), MergeError<Cod::Error>> {
        let item_cmp = KeyCompare::new(self.sort_key, self.compare);
        self.chunk_sort.sort(items, &item_cmp);

        let run_writer = RunWriter::new_keyed(self.codec, &self.merge_config);
        let records = items.iter();
        let run = run_writer.write_sorted(records, |item| *item)?;
        self.runs.push(run);

        Ok(())
    }

    fn finish(self) -> Result<Self::Final, MergeError<Cod::Error>> {
        let item_cmp = KeyCompare::new(self.sort_key, self.compare);
        let run_merger = RunMerger::new(self.codec, item_cmp, self.merge_config);

        run_merger.merge_keyed(self.runs, self.compare)
    }
}

trait Accounting {
    fn prepared(&mut self);
    fn retire(&mut self);
}

impl Accounting for () {
    fn prepared(&mut self) {}
    fn retire(&mut self) {}
}

impl ByteAccounting {
    const fn empty() -> Self {
        Self {
            payload_heap: Some(0),
            retained_keys: Some(0),
            missing_keys: Some(0),
            derivation_scratch: 0,
        }
    }

    fn include(&mut self, heap: usize, key: &KeyMemory) {
        self.payload_heap = self.payload_heap.and_then(|n| n.checked_add(heap));
        self.include_key(key);
    }

    fn include_key(&mut self, key: &KeyMemory) {
        self.missing_keys = self
            .missing_keys
            .and_then(|n| n.checked_add(key.retained_heap_bytes()));
        self.derivation_scratch = self.derivation_scratch.max(key.derivation_scratch_bytes());
    }
}

impl Accounting for ByteAccounting {
    fn prepared(&mut self) {
        self.retained_keys = self
            .retained_keys
            .and_then(|n| n.checked_add(self.missing_keys?));
        self.missing_keys = Some(0);
        self.derivation_scratch = 0;
    }

    fn retire(&mut self) {
        *self = Self::empty();
    }
}

impl<T, O, C, CS, A: Accounting> AccumulateItems<T> for OrderedAccumulator<O, C, CS, A>
where
    C: KeyedCodec
        + EncodeKeyedRun<T>
        + EncodeKeyedRun<<<C as KeyedCodec>::KeyedCursor<BufReader<File>> as CodecCursor>::Record>,
    O: DeriveKey<T, StoredKey = C::Key>
        + Compare<T>
        + Compare<<<C as KeyedCodec>::KeyedCursor<BufReader<File>> as CodecCursor>::Record>,
    for<'a> CS: ChunkSorter<crate::key::Keyed<usize, C::Key>, KeyedEntryCompare<'a, T, O>>,
{
    type Error = MergeError<C::Error>;
    type Final = KeyedRunMerge<C, O, (), Keyed>;

    fn accumulate(&mut self, items: &mut [T]) -> Result<(), Self::Error> {
        reserve_pending(&mut self.pending, items.len())?;
        // If a failed commit is retried, cached keys assume the storage presents
        // the same records at the same slots; arbitrary adapters need not do so.
        let comparison = KeyedEntryCompare::new(items, &self.order);
        comparison.prepare_missing_keys(&mut self.pending);
        self.accounting.prepared();
        self.chunk_sort.sort(&mut self.pending, &comparison);
        let writer = RunWriter::new_keyed(self.codec, &self.merge_config);
        let records = comparison.ordered_records(&self.pending);
        let run = writer.write_supplied(records)?;
        self.runs.push(run);
        self.pending.clear();
        self.accounting.retire();
        Ok(())
    }

    fn finish(self) -> Result<Self::Final, Self::Error> {
        let merger = RunMerger::new(self.codec, self.order, self.merge_config);
        merger.merge_under_order(self.runs)
    }
}

/// Finalized sorted output.
///
/// `Sorted` owns the state needed to produce sorted items. Iteration yields
/// the source's item representation: disk-backed sources may materialize owned
/// records, while in-memory sources move their stored values, which can
/// themselves borrow storage. Independent owned records must be constructed
/// explicitly when the item is a borrowed view.
///
/// ```ignore
/// let items: Vec<_> = sorter.finish()?.collect::<Result<Vec<_>, _>>()?;
/// ```
pub struct Sorted<I> {
    source: I,
}

/// Adapter for visiting sorted output items without using the
/// [`Iterator`] namespace on [`Sorted`].
///
/// Constructed by [`Sorted::items`]. Like standard iterator adapter structs,
/// this type is public and nameable but has private fields.
pub struct SortedItems<S> {
    source: S,
}

/// A sorted source that can be consumed through borrowed record visits.
pub trait VisitSortedItems {
    /// The record representation passed to the item sink.
    type Record: ?Sized;

    /// The source error type.
    type Error;

    /// Visit each item in source order.
    ///
    /// # Errors
    ///
    /// Returns [`SortedItemsError::Source`] if producing a record fails, or
    /// [`SortedItemsError::Sink`] if the callback fails.
    fn visit_items<F, FE>(self, f: F) -> Result<(), SortedItemsError<Self::Error, FE>>
    where
        F: FnMut(&Self::Record) -> Result<(), FE>;
}

impl<I> Sorted<I> {
    const fn new(source: I) -> Self {
        Self { source }
    }

    /// Consume this output handle into an adapter for callback-scoped
    /// visits to its fixed record representation.
    pub fn items(self) -> SortedItems<I> {
        SortedItems {
            source: self.source,
        }
    }
}

impl<S> SortedItems<S>
where
    S: VisitSortedItems,
{
    /// Visit every sorted item in order.
    ///
    /// This method lives under the [`Sorted::items`] namespace so it does not
    /// conflict with [`Iterator`] traversal on [`Sorted`].
    ///
    /// # Errors
    ///
    /// Returns [`SortedItemsError::Source`] if the sorted source fails, or
    /// [`SortedItemsError::Sink`] if the callback fails.
    pub fn try_for_each<F, FE>(self, f: F) -> Result<(), SortedItemsError<S::Error, FE>>
    where
        F: FnMut(&S::Record) -> Result<(), FE>,
    {
        self.source.visit_items(f)
    }
}

impl<I> Iterator for Sorted<I>
where
    I: Iterator,
{
    type Item = I::Item;

    fn next(&mut self) -> Option<Self::Item> {
        self.source.next()
    }
}

impl<I> VisitSortedItems for Sorted<I>
where
    I: VisitSortedItems,
{
    type Record = I::Record;
    type Error = I::Error;

    fn visit_items<F, FE>(self, f: F) -> Result<(), SortedItemsError<Self::Error, FE>>
    where
        F: FnMut(&Self::Record) -> Result<(), FE>,
    {
        self.source.visit_items(f)
    }
}

// ── Ordinary record path: push + flush + finish ───────────

impl<T, SK, Cod, Cmp, D, CS> Sorter<T, SK, Cod, Cmp, D, CS, Unkeyed>
where
    T: 'static,
    SK: SortKey<T> + Copy + Send + Sync + 'static,
    Cod: Codec
        + EncodeRun<T>
        + EncodeRun<<<Cod as Codec>::Cursor<BufReader<File>> as CodecCursor>::Record>
        + Copy
        + 'static,
    Cmp: for<'a> Compare<SK::Key<'a>> + Copy + Send + Sync + 'static,
    KeyCompare<SK, Cmp>: Compare<<<Cod as Codec>::Cursor<BufReader<File>> as CodecCursor>::Record>,
    CS: ChunkSorter<T, KeyCompare<SK, Cmp>>,
{
    /// Add an item to the sorter.
    ///
    /// # Errors
    ///
    /// Returns a storage or run error. Failed preflush or reservation does not
    /// insert the input; failed postflush retains it. No earlier work is rolled back.
    pub fn push(&mut self, item: T) -> Result<(), PushError<BufferError, MergeError<Cod::Error>>> {
        self.session.push(item, &self.flush)
    }

    /// Spill remaining items, perform required intermediate merges,
    /// and return lazy sorted output with optional adjacent deduplication.
    ///
    /// # Errors
    ///
    /// Spill and intermediate-merge failures are returned here;
    /// final-merge failures occur during consumption.
    ///
    #[allow(clippy::type_complexity)]
    pub fn finish(
        self,
    ) -> Result<Sorted<Deduplicated<RunMerge<Cod, KeyCompare<SK, Cmp>>, D>>, MergeError<Cod::Error>>
    {
        let dedup = self.dedup;
        let merged = self.session.finish()?;

        Ok(Sorted::new(Deduplicated::new(merged, dedup)))
    }
}

// ── Keyed path: push + flush + finish ────────────────────

impl<T, SK, Cod, Cmp, D, CS> Sorter<T, SK, Cod, Cmp, D, CS, Keyed>
where
    T: 'static,
    SK: SortKey<T> + Copy + Send + Sync + 'static,
    Cod: KeyedCodec
        + EncodeKeyedRun<T>
        + crate::codec::DeriveKey<T>
        + EncodeKeyedRun<<<Cod as KeyedCodec>::KeyedCursor<BufReader<File>> as CodecCursor>::Record>
        + Copy
        + 'static,
    Cmp: for<'a> Compare<SK::Key<'a>> + Compare<Cod::Key> + Copy + Send + Sync + 'static,
    KeyCompare<SK, Cmp>:
        Compare<<<Cod as KeyedCodec>::KeyedCursor<BufReader<File>> as CodecCursor>::Record>,
    CS: ChunkSorter<T, KeyCompare<SK, Cmp>>,
{
    /// Add an item to the sorter.
    ///
    /// # Errors
    ///
    /// Returns a storage or run error. Failed preflush or reservation does not
    /// insert the input; failed postflush retains it. No earlier work is rolled back.
    pub fn push(&mut self, item: T) -> Result<(), PushError<BufferError, MergeError<Cod::Error>>> {
        self.session.push(item, &self.flush)
    }

    /// Spill remaining items, perform required intermediate merges,
    /// and return lazy sorted output with optional adjacent deduplication.
    ///
    /// # Errors
    ///
    /// Spill and intermediate-merge failures are returned here;
    /// final-merge failures occur during consumption.
    ///
    #[allow(clippy::type_complexity)]
    pub fn finish(
        self,
    ) -> Result<
        Sorted<Deduplicated<KeyedRunMerge<Cod, Cmp, KeyCompare<SK, Cmp>>, D>>,
        MergeError<Cod::Error>,
    > {
        let dedup = self.dedup;
        let merged = self.session.finish()?;

        Ok(Sorted::new(Deduplicated::new(merged, dedup)))
    }
}

impl<B, O, C, CS> Session<ArenaBuffer<'_, B>, OrderedAccumulator<O, C, CS, ByteAccounting>>
where
    B: Buffer + EstimateBufferMemory,
    for<'items> &'items mut B: ChunkBuffer,
    C: KeyedCodec
        + EncodeKeyedRun<KeyedRecord<C>>
        + for<'items> EncodeKeyedRun<<&'items mut B as ChunkBuffer>::Item>,
    O: Compare<KeyedRecord<C>>
        + for<'items> DeriveKey<<&'items mut B as ChunkBuffer>::Item, StoredKey = C::Key>
        + for<'items> Compare<<&'items mut B as ChunkBuffer>::Item>,
    CS: EstimateSortMemory<crate::key::Keyed<usize, C::Key>>
        + for<'items, 'order> ChunkSorter<
            crate::key::Keyed<usize, C::Key>,
            KeyedEntryCompare<'order, <&'items mut B as ChunkBuffer>::Item, O>,
        >,
{
    fn push_keyed_measured<'input, I: ?Sized>(
        &mut self,
        input: &'input I,
        budget: usize,
    ) -> Result<(), PushError<B::Error, MergeError<C::Error>>>
    where
        B: StageInput<&'input I, Projection = BufferMemory>,
        O: EstimateKeyMemory<I>,
    {
        let key = self.accumulator.order.estimate_key_memory(input);
        let mut projected = self.accumulator.accounting.clone();
        projected.include_key(&key);
        let storage = &mut *self.buffer.storage;
        let accumulator = &mut self.accumulator;
        storage.insert(
            input,
            |storage, report| -> Result<(), PushError<B::Error, MergeError<C::Error>>> {
                let peak = accumulator
                    .keyed_peak(&report, &projected)
                    .unwrap_or(usize::MAX);
                if !storage.is_empty() && peak >= budget {
                    commit_parts(storage, accumulator).map_err(PushError::Run)?;
                }
                Ok(())
            },
        )?;
        self.accumulator.accounting.include_key(&key);
        let report = self.buffer().memory();
        let peak = self
            .accumulator
            .keyed_peak(&report, &self.accumulator.accounting)
            .unwrap_or(usize::MAX);
        if peak >= budget {
            self.commit().map_err(PushError::Run)?;
        }
        Ok(())
    }
}

impl<T, O, C, CS> Session<OwnedBuffer<T>, OrderedAccumulator<O, C, CS, ByteAccounting>>
where
    T: GetSize,
    C: KeyedCodec + EncodeKeyedRun<T> + EncodeKeyedRun<KeyedRecord<C>>,
    O: DeriveKey<T, StoredKey = C::Key>
        + EstimateKeyMemory<T>
        + Compare<T>
        + Compare<KeyedRecord<C>>,
    CS: EstimateSortMemory<crate::key::Keyed<usize, C::Key>>
        + for<'a> ChunkSorter<crate::key::Keyed<usize, C::Key>, KeyedEntryCompare<'a, T, O>>,
{
    fn peak(&self, additional: usize, accounting: &ByteAccounting) -> Option<usize> {
        let count = self.buffer.items.len().checked_add(additional)?;
        let occupied = Layout::array::<T>(count).ok()?.size();
        let requested = self.buffer.growth_target(count)?;
        let insertion_storage = if requested > self.buffer.items.capacity() {
            let old = Layout::array::<T>(self.buffer.items.capacity())
                .ok()?
                .size();
            let new = Layout::array::<T>(requested).ok()?.size();
            old.checked_add(new)?
        } else {
            occupied
        };
        let payload = accounting.payload_heap?;
        let insertion_peak_bytes = insertion_storage.checked_add(payload)?;
        let spill_peak_bytes = occupied.checked_add(payload)?;
        let memory = BufferMemory::new(count, insertion_peak_bytes, spill_peak_bytes);
        self.accumulator.keyed_peak(&memory, accounting)
    }
}

struct KeyPhaseMemory {
    retained: Option<usize>,
    missing: Option<usize>,
    scratch: usize,
}

impl<O, C: KeyedCodec, CS> OrderedAccumulator<O, C, CS, ByteAccounting>
where
    CS: EstimateSortMemory<crate::key::Keyed<usize, C::Key>>,
{
    fn keyed_peak(&self, memory: &BufferMemory, accounting: &ByteAccounting) -> Option<usize> {
        let keys = KeyPhaseMemory {
            retained: accounting.retained_keys,
            missing: accounting.missing_keys,
            scratch: accounting.derivation_scratch,
        };
        self.keyed_peak_with_sort(memory, &keys, || {
            self.chunk_sort.sort_memory(memory.item_count, &())
        })
    }
}

impl<O, C: KeyedCodec, CS, A> OrderedAccumulator<O, C, CS, A> {
    fn keyed_peak_with_sort(
        &self,
        memory: &BufferMemory,
        keys: &KeyPhaseMemory,
        sort_memory: impl FnOnce() -> crate::chunk::SortMemory,
    ) -> Option<usize> {
        let count = memory.item_count;
        let entries = &self.pending;
        let existing_entries = Layout::array::<crate::key::Keyed<usize, C::Key>>(entries.len())
            .ok()?
            .size();
        let retained_keys = keys.retained?;
        let sort_memory = sort_memory();
        let workspace = sort_memory.retained_bytes();
        let insertion = memory
            .insertion_peak_bytes
            .checked_add(existing_entries)?
            .checked_add(retained_keys)?
            .checked_add(workspace)?;
        if count == 0 {
            return Some(insertion);
        }
        let completed_entries = Layout::array::<crate::key::Keyed<usize, C::Key>>(count)
            .ok()?
            .size();
        let entry_request = growth_target(entries, count)?;
        let entry_preparation = if entry_request > entries.capacity() {
            let old = Layout::array::<crate::key::Keyed<usize, C::Key>>(entries.capacity())
                .ok()?
                .size();
            let new = Layout::array::<crate::key::Keyed<usize, C::Key>>(entry_request)
                .ok()?
                .size();
            old.checked_add(new)?
        } else {
            completed_entries
        };
        let base = memory.spill_peak_bytes.checked_add(workspace)?;
        let existing_key_heap = retained_keys;
        let all_key_heap = retained_keys.checked_add(keys.missing?)?;
        let reserve = base
            .checked_add(entry_preparation)?
            .checked_add(existing_key_heap)?;
        let completed = base
            .checked_add(completed_entries)?
            .checked_add(all_key_heap)?;
        let derive = completed.checked_add(keys.scratch)?;
        let sorting = completed.checked_add(sort_memory.scratch_bytes())?;
        let writing = completed.checked_add(self.merge_config.write_buffer_bytes)?;
        Some(insertion.max(reserve).max(derive).max(sorting).max(writing))
    }
}

impl<T, O, C, CS> Session<OwnedBuffer<T>, OrderedAccumulator<O, C, CS, ByteAccounting>>
where
    T: GetSize,
    C: KeyedCodec + EncodeKeyedRun<T> + EncodeKeyedRun<KeyedRecord<C>>,
    O: DeriveKey<T, StoredKey = C::Key>
        + EstimateKeyMemory<T>
        + Compare<T>
        + Compare<KeyedRecord<C>>,
    CS: EstimateSortMemory<crate::key::Keyed<usize, C::Key>>
        + for<'a> ChunkSorter<crate::key::Keyed<usize, C::Key>, KeyedEntryCompare<'a, T, O>>,
{
    fn push_measured(
        &mut self,
        item: T,
        budget: usize,
    ) -> Result<(), PushError<BufferError, MergeError<C::Error>>> {
        let heap = item.get_heap_size();
        let key = self.accumulator.order.estimate_key_memory(&item);
        let mut projected = self.accumulator.accounting.clone();
        projected.include(heap, &key);
        let peak = self.peak(1, &projected).unwrap_or(usize::MAX);
        let accumulator = &mut self.accumulator;
        self.buffer.insert(
            item,
            |storage, _| -> Result<(), PushError<BufferError, MergeError<C::Error>>> {
                if !storage.is_empty() && peak >= budget {
                    commit_parts(storage, accumulator).map_err(PushError::Run)?;
                }
                Ok(())
            },
        )?;
        self.accumulator.accounting.include(heap, &key);
        let peak = self
            .peak(0, &self.accumulator.accounting)
            .unwrap_or(usize::MAX);
        if peak >= budget {
            self.commit().map_err(PushError::Run)?;
        }
        Ok(())
    }
}

type UnkeyedOutput<C, O, D> = Sorted<Deduplicated<RunMerge<C, O>, D>>;
type OrderedOutput<C, O, D> = Sorted<Deduplicated<KeyedRunMerge<C, O, (), Keyed>, D>>;

impl<T, O, C, D, CS> Sorter<T, O, C, (), D, CS, Unkeyed, ItemLimit>
where
    C: Codec + EncodeRun<T> + EncodeRun<OrdinaryRecord<C>>,
    O: Compare<T> + Compare<OrdinaryRecord<C>>,
    CS: ChunkSorter<T, O>,
{
    /// Add an item, spilling when the configured count is reached.
    ///
    /// # Errors
    /// Returns a storage or run error. Failed reservation does not insert the
    /// input; failed postflush retains it. No earlier work is rolled back.
    pub fn push(&mut self, item: T) -> Result<(), PushError<BufferError, MergeError<C::Error>>> {
        self.session.push_item(item, self.flush)
    }

    /// Finish the remaining run and return the merged output.
    ///
    /// # Errors
    /// Returns an error if spilling or merging fails.
    pub fn finish(self) -> Result<UnkeyedOutput<C, O, D>, MergeError<C::Error>> {
        let dedup = self.dedup;
        let merged = self.session.finish()?;
        Ok(Sorted::new(Deduplicated::new(merged, dedup)))
    }
}

impl<T, O, C, CS> Session<OwnedBuffer<T>, UnkeyedAccumulator<O, C, CS>>
where
    T: GetSize,
    C: Codec + EncodeRun<T> + EncodeRun<OrdinaryRecord<C>>,
    O: Compare<T> + Compare<OrdinaryRecord<C>>,
    CS: ChunkSorter<T, O> + EstimateSortMemory<T>,
{
    fn owned_peak(&self, additional_items: usize, additional_heap: usize) -> usize {
        let report = self
            .buffer
            .storage_memory(additional_items, additional_heap);
        let sort = self
            .accumulator
            .chunk_sort
            .sort_memory(report.item_count, &());
        unkeyed_peak(
            &report,
            &sort,
            self.accumulator.merge_config.write_buffer_bytes,
        )
    }

    fn push_measured(
        &mut self,
        item: T,
        budget: usize,
    ) -> Result<(), PushError<BufferError, MergeError<C::Error>>> {
        let heap = item.get_heap_size();
        let peak = self.owned_peak(1, heap);
        let accumulator = &mut self.accumulator;
        let measured = MeasuredInput { input: item, heap };
        self.buffer.insert(
            measured,
            |storage, _| -> Result<(), PushError<BufferError, MergeError<C::Error>>> {
                if !storage.is_empty() && peak >= budget {
                    commit_parts(storage, accumulator).map_err(PushError::Run)?;
                }
                Ok(())
            },
        )?;
        if self.owned_peak(0, 0) >= budget {
            self.commit().map_err(PushError::Run)?;
        }
        Ok(())
    }
}

impl<T, O, C, D, CS> Sorter<T, O, C, (), D, CS, Unkeyed, ByteLimit>
where
    T: GetSize,
    C: Codec + EncodeRun<T> + EncodeRun<OrdinaryRecord<C>>,
    O: Compare<T> + Compare<OrdinaryRecord<C>>,
    CS: ChunkSorter<T, O> + EstimateSortMemory<T>,
{
    /// Add an item under the modeled byte budget.
    ///
    /// # Errors
    /// Returns a storage or run error. Failed preflush or reservation does not
    /// insert the input; failed postflush retains it. No earlier work is rolled back.
    pub fn push(&mut self, item: T) -> Result<(), PushError<BufferError, MergeError<C::Error>>> {
        self.session.push_measured(item, self.flush)
    }

    /// Finish the remaining run and return the merged output.
    ///
    /// # Errors
    /// Returns an error if spilling or merging fails.
    pub fn finish(self) -> Result<UnkeyedOutput<C, O, D>, MergeError<C::Error>> {
        let merged = self.session.finish()?;
        Ok(Sorted::new(Deduplicated::new(merged, self.dedup)))
    }
}

impl<T, O, C, D, CS> Sorter<T, O, C, (), D, CS, Keyed, ItemLimit>
where
    C: KeyedCodec
        + EncodeKeyedRun<T>
        + EncodeKeyedRun<<<C as KeyedCodec>::KeyedCursor<BufReader<File>> as CodecCursor>::Record>,
    O: DeriveKey<T, StoredKey = C::Key>
        + Compare<T>
        + Compare<<<C as KeyedCodec>::KeyedCursor<BufReader<File>> as CodecCursor>::Record>,
    for<'a> CS: ChunkSorter<crate::key::Keyed<usize, C::Key>, KeyedEntryCompare<'a, T, O>>,
{
    /// Add an item, spilling when the configured count is reached.
    ///
    /// # Errors
    /// Returns a storage or run error. Failed reservation does not insert the
    /// input; failed postflush retains it. No earlier work is rolled back.
    pub fn push(&mut self, item: T) -> Result<(), PushError<BufferError, MergeError<C::Error>>> {
        self.session.push_item(item, self.flush)
    }

    /// Finish the remaining run and return the merged output.
    ///
    /// # Errors
    /// Returns an error if spilling or merging fails.
    pub fn finish(self) -> Result<OrderedOutput<C, O, D>, MergeError<C::Error>> {
        let dedup = self.dedup;
        let merged = self.session.finish()?;
        Ok(Sorted::new(Deduplicated::new(merged, dedup)))
    }
}

impl<T, O, C, D, CS> Sorter<T, O, C, (), D, CS, Keyed, ByteLimit>
where
    T: GetSize,
    C: KeyedCodec + EncodeKeyedRun<T> + EncodeKeyedRun<KeyedRecord<C>>,
    O: DeriveKey<T, StoredKey = C::Key>
        + EstimateKeyMemory<T>
        + Compare<T>
        + Compare<KeyedRecord<C>>,
    CS: EstimateSortMemory<crate::key::Keyed<usize, C::Key>>
        + for<'a> ChunkSorter<crate::key::Keyed<usize, C::Key>, KeyedEntryCompare<'a, T, O>>,
{
    /// Add an item under the modeled byte budget.
    ///
    /// # Errors
    /// Returns a storage or run error. Failed preflush or reservation does not
    /// insert the input; failed postflush retains it. No earlier work is rolled back.
    pub fn push(&mut self, item: T) -> Result<(), PushError<BufferError, MergeError<C::Error>>> {
        self.session.push_measured(item, self.flush)
    }

    /// Finish remaining runs and return the merged output.
    ///
    /// # Errors
    /// Returns an error if spilling or merging fails.
    pub fn finish(self) -> Result<OrderedOutput<C, O, D>, MergeError<C::Error>> {
        let dedup = self.dedup;
        let merged = self.session.finish()?;
        Ok(Sorted::new(Deduplicated::new(merged, dedup)))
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

#[cfg(test)]
mod tests {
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
            ArenaBuffer {
                storage: &mut storage,
            },
            AdmissionRuns::default(),
        );
        let result = session.push_borrowed_item(&2, 1);
        assert!(matches!(result, Err(PushError::Storage("storage"))));
        assert_eq!(session.accumulator.runs, [vec![1]]);
        assert!(session.buffer().is_empty());

        session.buffer.storage.values.push(3);
        session.accumulator.fail = true;
        let result = session.push_borrowed_item(&4, 1);
        assert!(matches!(result, Err(PushError::Run("run"))));
        assert_eq!(session.buffer().values, [3]);
        assert_eq!(session.accumulator.runs, [vec![1]]);

        session.buffer.storage.values.clear();
        session.buffer.storage.failure = None;
        let result = session.push_borrowed_item(&5, 1);
        assert!(matches!(result, Err(PushError::Run("run"))));
        assert_eq!(session.buffer().values, [5]);

        session.accumulator.fail = false;
        session.push_borrowed_item(6, 2).expect("owned input");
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
        let mut session = Session::new(
            ArenaBuffer {
                storage: &mut storage,
            },
            accumulator,
        );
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
        let result: Result<&str, BufferError> =
            StageInput::insert(&mut values, 2, |_, ()| Ok("done"));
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

    impl<C: Compare<crate::key::Keyed<usize, u8>> + ?Sized>
        ChunkSorter<crate::key::Keyed<usize, u8>, C> for GrowingSummarySort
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
        let first_result: Result<usize, BufferError> =
            session.buffer.insert(first_input, |_, _| Ok(1));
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
        let result: Result<usize, BufferError> =
            session.buffer.insert(incoming, |_, projection| {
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
}
