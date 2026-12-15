//! In-memory sorting without codecs, temporary files, or a memory budget.
//!
//! All records, arena views, algorithm scratch, and dedup history must fit in
//! memory. Built-in algorithms do not promise stable ordering of equal items.
//! Records retain their original
//! fields: no codec transforms, normalizes, or omits them.
//!
//! Sort a collection in place, or build a sorter to accept records incrementally:
//!
//! ```
//! use spillover_bio::{InMemoryBuilder as Builder, SeqRecord};
//! let mut reads = vec![SeqRecord::new("b", "C", "!"), SeqRecord::new("a", "A", "!")];
//! Builder::new().sort_by_name().sort_slice(&mut reads);
//! assert_eq!(reads[0].name(), b"a");
//! let mut sorter = Builder::new().sort_by_name().build_from(reads);
//! sorter.push(SeqRecord::new("c", "G", "!")).unwrap();
//! let output: Vec<_> = sorter.finish().collect::<Result<_, _>>().unwrap();
//! assert_eq!(output.len(), 3);
//! ```
//!
//! Deduplication applies to adjacent records, so the chosen order must make
//! matches consecutive. `sort_vec` compacts in place; slices cannot shrink:
//!
//! ```compile_fail
//! use spillover_bio::{InMemoryBuilder as Builder, SeqRecord};
//! let mut reads: Vec<SeqRecord> = Vec::new();
//! Builder::new().sort_by_name().dedup_by_name().sort_slice(&mut reads);
//! ```
//!
//! Arena ingestion copies input bytes into reusable storage. Output iteration
//! moves views, not independently owned records. Constructing owned records
//! from those views copies their fields while arena storage is still live.
//! Both iteration and `items().try_for_each` share deduplication history.
//! Memory output has an `Infallible` source error; a failing visitor is reported
//! separately as a sink error.
//!
//! ```
//! use std::convert::Infallible;
//! use spillover_bio::{InMemoryBuilder as Builder, SeqRecord, SeqRecordArena};
//! let mut arena = SeqRecordArena::new();
//! let mut sorter = Builder::new().sort_by_name().arena(&mut arena).build();
//! sorter.push(&SeqRecord::new("a", "A", "!")).unwrap();
//! let mut owned = Vec::new();
//! sorter.finish().items().try_for_each(|view| {
//!     owned.push(SeqRecord::from_slices(view.name(), view.sequence(), view.quality()));
//!     Ok::<(), Infallible>(())
//! }).expect("visitor succeeds");
//! assert_eq!(owned[0].name(), b"a");
//! ```
//!
//! Arena output yields views into the arena. Dropping output does not release
//! borrows held by views that escaped it:
//!
//! ```compile_fail
//! use spillover_bio::{InMemoryBuilder as Builder, SeqRecord, SeqRecordArena};
//! let mut arena = SeqRecordArena::new();
//! let mut sorter = Builder::new().sort_by_name().arena(&mut arena).build();
//! sorter.push(&SeqRecord::new("a", "A", "!")).unwrap();
//! let mut output = sorter.finish();
//! let view = output.next().unwrap().unwrap();
//! drop(output);
//! let next = Builder::new().sort_by_name().arena(&mut arena).build();
//! assert_eq!(view.sequence(), b"A");
//! ```
//!
//! A view copied out of borrowed visitation also keeps the arena borrowed:
//!
//! ```compile_fail
//! use std::convert::Infallible;
//! use spillover_bio::{InMemoryBuilder as Builder, SeqRecord, SeqRecordArena};
//! let mut arena = SeqRecordArena::new();
//! let mut sorter = Builder::new().sort_by_name().arena(&mut arena).build();
//! sorter.push(&SeqRecord::new("a", "A", "!")).unwrap();
//! let mut escaped = None;
//! sorter.finish().items().try_for_each(|view| {
//!     escaped = Some(*view);
//!     Ok::<(), Infallible>(())
//! }).unwrap();
//! let next = Builder::new().sort_by_name().arena(&mut arena).build();
//! assert_eq!(escaped.unwrap().sequence(), b"A");
//! ```
//!
//! ```compile_fail
//! use spillover_bio::{InMemoryBuilder as Builder, SeqRecordArena};
//! let mut arena = SeqRecordArena::new();
//! let output = Builder::new().sort_by_name().arena(&mut arena).build().finish();
//! let next = Builder::new().sort_by_name().arena(&mut arena).build();
//! assert_eq!(output.count(), 0);
//! ```
//!
//! Pairs cannot use arena storage or the built-in single-record deduplicators:
//!
//! ```compile_fail
//! use spillover_bio::{InMemoryBuilder as Builder, SeqRecordArena};
//! let mut arena = SeqRecordArena::new();
//! let sorter = Builder::new().sort_by_illumina_pairs().arena(&mut arena).build();
//! ```
//! ```compile_fail
//! use spillover_bio::{InMemoryBuilder as Builder, ReadPair, SeqRecord};
//! let records: Vec<ReadPair<SeqRecord>> = Vec::new();
//! let sorter = Builder::new().sort_by_illumina_pairs().dedup_by_sequence().build_from(records);
//! ```
//! Disk settings are not available:
//! ```compile_fail
//! use spillover_bio::{DryIceCodec, InMemoryBuilder as Builder, SeqRecord};
//! let records: Vec<SeqRecord> = Vec::new();
//! let sorter = Builder::new().sort_by_name().codec(DryIceCodec::new()).build_from(records);
//! ```
//! ```compile_fail
//! use spillover_bio::{InMemoryBuilder as Builder, SeqRecord};
//! let records: Vec<SeqRecord> = Vec::new();
//! let sorter = Builder::new().sort_by_name().measured_budget(1024).build_from(records);
//! ```
//! ```compile_fail
//! use spillover::MergeConfig;
//! use spillover_bio::{InMemoryBuilder as Builder, SeqRecord};
//! let records: Vec<SeqRecord> = Vec::new();
//! let sorter = Builder::new().sort_by_name().merge_config(MergeConfig::default()).build_from(records);
//! ```

use super::builder::{ArenaStorage, OwnedStorage};
use crate::sort::{
    FieldDedup, ILLUMINA_ORDER, ILLUMINA_PAIR_ORDER, LENGTH_ORDER, LONG_READ_ORDER, LengthOrder,
    NAME_ORDER, NameOrder, PAIR_NAME_ORDER, PAIR_SEQUENCE_EXACT_ORDER, PAIRED_END_ORDER,
    PairNameOrder, PairSequenceExactOrder, PairSequenceOrder, RecordDedup, SequenceOrder,
    ThenQuality, UnkeyedSequenceOrder,
};
use crate::{
    radix::RadixThenRefine,
    record::{SeqRecordArena, SeqRecordView, Window},
};
use spillover::{
    chunk::{ChunkSorter, Sequential},
    compare::Compare,
    dedup::{AdjacentDeduplicator, NoDedup},
    sorter::in_memory as core,
};

/// Configure a memory-only sorter or sort an existing collection.
pub struct Builder<O = (), D = NoDedup, CS = Sequential, S = OwnedStorage> {
    core: core::Builder<O, D, CS>,
    storage: S,
}

impl Builder {
    /// Start a new memory-only configuration.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            core: core::Builder::new(),
            storage: OwnedStorage,
        }
    }
}

impl Default for Builder {
    fn default() -> Self {
        Self::new()
    }
}

impl<D, CS, S> Builder<(), D, CS, S> {
    /// Select an order for the input collection.
    #[must_use]
    pub fn sort_by<O>(self, order: O) -> Builder<O, D, CS, S> {
        Builder {
            core: self.core.sort_by(order),
            storage: self.storage,
        }
    }

    /// Sort single reads by 38-byte packed key, then full sequence bytes.
    #[must_use]
    pub fn sort_by_sequence(self) -> Builder<SequenceOrder<38>, D, RadixThenRefine<38>, S> {
        let selected = self.sort_by(ILLUMINA_ORDER);
        selected.chunk_sort(RadixThenRefine)
    }

    /// Sort single reads by 38-byte packed key, then full sequence bytes.
    /// Compare quality bytes only when the full sequences tie.
    #[must_use]
    pub fn sort_by_sequence_and_quality(
        self,
    ) -> Builder<ThenQuality<SequenceOrder<38>>, D, RadixThenRefine<38>, S> {
        let selected = self.sort_by(ILLUMINA_ORDER.then_by_quality());
        selected.chunk_sort(RadixThenRefine)
    }

    /// Alias for [`Self::sort_by_sequence`].
    #[must_use]
    pub fn sort_by_illumina(self) -> Builder<SequenceOrder<38>, D, RadixThenRefine<38>, S> {
        self.sort_by_sequence()
    }

    /// Alias for [`Self::sort_by_sequence_and_quality`].
    /// Compare quality bytes only when the full sequences tie.
    #[must_use]
    pub fn sort_by_illumina_and_quality(
        self,
    ) -> Builder<ThenQuality<SequenceOrder<38>>, D, RadixThenRefine<38>, S> {
        self.sort_by_sequence_and_quality()
    }

    /// Sort single reads by 64-byte packed key, then full sequence bytes.
    #[must_use]
    pub fn sort_by_paired_end(self) -> Builder<SequenceOrder<64>, D, RadixThenRefine<64>, S> {
        let selected = self.sort_by(PAIRED_END_ORDER);
        selected.chunk_sort(RadixThenRefine)
    }

    /// Sort single reads by 64-byte packed key, then full sequence bytes.
    /// Compare quality bytes only when the full sequences tie.
    #[must_use]
    pub fn sort_by_paired_end_and_quality(
        self,
    ) -> Builder<ThenQuality<SequenceOrder<64>>, D, RadixThenRefine<64>, S> {
        let selected = self.sort_by(PAIRED_END_ORDER.then_by_quality());
        selected.chunk_sort(RadixThenRefine)
    }

    /// Sort single reads by 128-byte packed key, then full sequence bytes.
    #[must_use]
    pub fn sort_by_long_read(self) -> Builder<SequenceOrder<128>, D, RadixThenRefine<128>, S> {
        let selected = self.sort_by(LONG_READ_ORDER);
        selected.chunk_sort(RadixThenRefine)
    }

    /// Sort single reads by 128-byte packed key, then full sequence bytes.
    /// Compare quality bytes only when the full sequences tie.
    #[must_use]
    pub fn sort_by_long_read_and_quality(
        self,
    ) -> Builder<ThenQuality<SequenceOrder<128>>, D, RadixThenRefine<128>, S> {
        let selected = self.sort_by(LONG_READ_ORDER.then_by_quality());
        selected.chunk_sort(RadixThenRefine)
    }

    /// Sort by exact sequence bytes using sequential chunks.
    #[must_use]
    pub fn sort_by_exact_sequence(self) -> Builder<UnkeyedSequenceOrder, D, Sequential, S> {
        let selected = self.sort_by(UnkeyedSequenceOrder);
        selected.chunk_sort(Sequential)
    }

    /// Sort by exact sequence bytes using sequential chunks.
    /// Compare quality bytes only when the full sequences tie.
    #[must_use]
    pub fn sort_by_exact_sequence_and_quality(
        self,
    ) -> Builder<ThenQuality<UnkeyedSequenceOrder>, D, Sequential, S> {
        let selected = self.sort_by(UnkeyedSequenceOrder.then_by_quality());
        selected.chunk_sort(Sequential)
    }

    /// Sort by name.
    #[must_use]
    pub fn sort_by_name(self) -> Builder<NameOrder, D, CS, S> {
        self.sort_by(NAME_ORDER)
    }

    /// Sort by sequence length.
    #[must_use]
    pub fn sort_by_length(self) -> Builder<LengthOrder, D, CS, S> {
        self.sort_by(LENGTH_ORDER)
    }

    /// Sort whole pairs with the packed Illumina order.
    #[must_use]
    pub fn sort_by_illumina_pairs(self) -> Builder<PairSequenceOrder<38>, D, Sequential, S> {
        let builder = self.sort_by(ILLUMINA_PAIR_ORDER);
        builder.sort_with_sequential()
    }

    /// Sort whole pairs by their two complete sequences.
    #[must_use]
    pub fn sort_by_pair_sequence_exact(self) -> Builder<PairSequenceExactOrder, D, Sequential, S> {
        let builder = self.sort_by(PAIR_SEQUENCE_EXACT_ORDER);
        builder.sort_with_sequential()
    }

    /// Sort whole pairs by their names.
    #[must_use]
    pub fn sort_by_pair_name(self) -> Builder<PairNameOrder, D, CS, S> {
        self.sort_by(PAIR_NAME_ORDER)
    }
}

impl<O, D, CS, S> Builder<O, D, CS, S> {
    /// Select a compatible sorting algorithm.
    #[must_use]
    pub fn chunk_sort<Next>(self, algorithm: Next) -> Builder<O, D, Next, S> {
        Builder {
            core: self.core.chunk_sort(algorithm),
            storage: self.storage,
        }
    }

    /// Use sequential comparison sorting.
    #[must_use]
    pub fn sort_with_sequential(self) -> Builder<O, D, Sequential, S> {
        self.chunk_sort(Sequential)
    }

    /// Use parallel comparison sorting.
    #[cfg(feature = "rayon")]
    #[must_use]
    pub fn sort_with_parallel(self) -> Builder<O, D, spillover::chunk::Parallel, S> {
        self.chunk_sort(spillover::chunk::Parallel)
    }

    /// Select an adjacent deduplication algorithm.
    #[must_use]
    pub fn dedup<Next>(self, algorithm: Next) -> Builder<O, Next, CS, S> {
        Builder {
            core: self.core.dedup(algorithm),
            storage: self.storage,
        }
    }

    /// Deduplicate adjacent single reads by name.
    #[must_use]
    pub fn dedup_by_name(self) -> Builder<O, FieldDedup, CS, S> {
        self.dedup(FieldDedup::by_name())
    }

    /// Deduplicate adjacent single reads by sequence.
    #[must_use]
    pub fn dedup_by_sequence(self) -> Builder<O, FieldDedup, CS, S> {
        self.dedup(FieldDedup::by_sequence())
    }

    /// Deduplicate adjacent single reads by sequence and quality.
    #[must_use]
    pub fn dedup_by_sequence_and_quality(self) -> Builder<O, RecordDedup, CS, S> {
        self.dedup(RecordDedup::by_sequence_and_quality())
    }
}

impl<O, D, CS> Builder<O, D, CS> {
    /// Sort and deduplicate a vector in place, retaining its allocation.
    pub fn sort_vec<R>(self, records: &mut Vec<R>)
    where
        O: Compare<R>,
        CS: ChunkSorter<R, O>,
        D: AdjacentDeduplicator<R>,
    {
        self.core.sort_vec(records);
    }

    /// Transfer a vector and its allocation into a sorter that accepts more items.
    #[must_use]
    pub fn build_from<R>(self, records: Vec<R>) -> core::Sorter<Vec<R>, O, D, CS>
    where
        O: Compare<R>,
        CS: ChunkSorter<R, O>,
        D: AdjacentDeduplicator<R>,
    {
        self.core.build_from(records)
    }
}

impl<O, CS> Builder<O, NoDedup, CS> {
    /// Sort a slice in place without deduplication.
    pub fn sort_slice<R>(&self, records: &mut [R])
    where
        O: Compare<R>,
        CS: ChunkSorter<R, O>,
    {
        self.core.sort_slice(records);
    }
}

impl<O, D, CS> Builder<O, D, CS> {
    /// Build an empty sorter whose input is inferred from subsequent use.
    #[must_use]
    pub fn build<R>(self) -> core::Sorter<Vec<R>, O, D, CS>
    where
        O: Compare<R>,
        D: AdjacentDeduplicator<R>,
        CS: ChunkSorter<R, O>,
    {
        self.core.build()
    }
}

impl<O, D, CS> Builder<O, D, CS> {
    /// Select caller-owned arena storage, clearing it when the sorter is built.
    #[must_use]
    pub fn arena(self, arena: &mut SeqRecordArena) -> Builder<O, D, CS, ArenaStorage<'_>> {
        let storage = ArenaStorage(arena);
        Builder {
            core: self.core,
            storage,
        }
    }
}

impl<'a, O, D, CS> Builder<O, D, CS, ArenaStorage<'a>>
where
    O: Compare<SeqRecordView<'a>>,
    CS: ChunkSorter<SeqRecordView<'a>, O>,
    D: AdjacentDeduplicator<SeqRecordView<'a>>,
{
    /// Build an in-memory sorter using the selected arena.
    #[must_use]
    pub fn build(self) -> core::Sorter<&'a mut Window, O, D, CS> {
        let window = Window::borrow(self.storage.0);
        self.core.build_in(window)
    }
}
