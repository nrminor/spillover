//! Opt-in experimental builders for external and in-memory sorting.
//!
//! The stable builders remain the default and retain their 1.x API. This experiment
//! tests a simpler construction model: Core owns the configured codec, the codec
//! cursor determines owned input, and keyed codecs are assembled automatically.
//! Evaluate generic extension inference, error messages, teachability, and the
//! implementation cost of constructors. The experimental API may change during
//! 1.x; it could become a Bio 2 candidate or be retired without affecting stable
//! builders.
//!
//! Enable `experimental-builder` in Cargo:
//!
//! ```toml
//! spillover-bio = { version = "1", features = ["experimental-builder"] }
//! ```
//!
//! Import
//! `spillover_bio::experimental::Builder` or
//! `spillover_bio::experimental::in_memory::Builder`.

use std::{fs::File, io::BufReader, marker::PhantomData};

use crate::{
    codec::{DryIceCodec, KeyedDryIceCodec, OrphanPairCodec, PairCodec},
    radix::RadixThenRefine,
    record::{SeqRecordArena, SeqRecordView},
    sort::{
        ILLUMINA_ORDER, ILLUMINA_PAIR_ORDER, LENGTH_ORDER, LONG_READ_ORDER, LengthOrder,
        NAME_ORDER, NameOrder, OrphanPairLengthsOrder, OrphanPairNameOrder, OrphanPairQualityOrder,
        OrphanPairSequenceExactOrder, OrphanPairSequenceOrder, PAIR_NAME_ORDER,
        PAIR_SEQUENCE_EXACT_ORDER, PAIRED_END_ORDER, PairLengthsOrder, PairNameOrder,
        PairQualityOrder, PairSequenceExactOrder, PairSequenceOrder, RecordDedup, SequenceOrder,
        UnkeyedLengthOrder, UnkeyedNameOrder, UnkeyedSequenceOrder,
    },
};
use dryice::{NameCodec, QualityCodec, RawAsciiCodec, RawQualityCodec, SequenceCodec};
use get_size2::GetSize;
use spillover::{
    chunk::{ChunkSorter, EstimateSortMemory, Sequential},
    codec::{Codec, CodecCursor, EncodeKeyedRun, EncodeRun, KeyedCodec, TakeOwned},
    compare::{Compare, Reverse},
    dedup::{AdjacentDeduplicator, NoDedup},
    key::{DeriveKey, EstimateKeyMemory, Keyed as KeyedEntry, KeyedEntryCompare, KeyedOrder},
    merge::MergeConfig,
    sorter::{
        ArenaBuffer, Builder as CoreBuilder, ByteLimit, HasCodec, HasOrder, ItemLimit,
        Keyed as CoreKeyed, MeasuredArena, NeedsCodec, NeedsOrder, Sorter, Unkeyed,
    },
};

/// Configure an experimental in-memory sorter.
pub mod in_memory;

/// Declares that an order supports the configured ordinary run codec.
///
/// The same grant applies to its keyed encoding. The implementer is responsible
/// for ordering coherence across encoding, decoding, and merging.
pub trait CompatibleWith<C> {}

impl<O: CompatibleWith<C>, C> CompatibleWith<C> for Reverse<O> {}

macro_rules! single_codec_choices {
    ($($order:ty),+ $(,)?) => {$(
        impl<S, Q, N> CompatibleWith<DryIceCodec<S, Q, N>> for $order
        where
            S: SequenceCodec + Copy + 'static,
            Q: QualityCodec + Copy + 'static,
            N: NameCodec + Copy + 'static,
        {}
    )+};
}

single_codec_choices!(NameOrder, LengthOrder, UnkeyedNameOrder, UnkeyedLengthOrder);

impl<const WIDTH: usize, S, Q, N> CompatibleWith<DryIceCodec<S, Q, N>> for SequenceOrder<WIDTH>
where
    S: SequenceCodec + Copy + 'static,
    Q: QualityCodec + Copy + 'static,
    N: NameCodec + Copy + 'static,
{
}

impl<N: NameCodec + Copy + 'static> CompatibleWith<DryIceCodec<RawAsciiCodec, RawQualityCodec, N>>
    for UnkeyedSequenceOrder
{
}

macro_rules! raw_pair_orders {
    ($codec:ident; $($order:ty),+ $(,)?) => {$(
        impl CompatibleWith<$codec<DryIceCodec>> for $order {}
    )+};
}

raw_pair_orders!(PairCodec;
    PairSequenceExactOrder, PairNameOrder, PairQualityOrder, PairLengthsOrder
);
raw_pair_orders!(OrphanPairCodec;
    OrphanPairSequenceExactOrder, OrphanPairNameOrder, OrphanPairQualityOrder, OrphanPairLengthsOrder
);

impl<const N: usize> CompatibleWith<PairCodec<DryIceCodec>> for PairSequenceOrder<N> {}
impl<const N: usize> CompatibleWith<OrphanPairCodec<DryIceCodec>> for OrphanPairSequenceOrder<N> {}
type Initial = CoreBuilder<NeedsOrder, NeedsCodec, ByteLimit, (), NoDedup, Sequential>;
type Cursor<C> = <C as Codec>::Cursor<BufReader<File>>;
type Decoded<C> = <Cursor<C> as CodecCursor>::Record;
type Owned<C> = <Cursor<C> as TakeOwned>::Owned;
type KeyedCursor<C> = <C as KeyedCodec>::KeyedCursor<BufReader<File>>;
type KeyedDecoded<C> = <KeyedCursor<C> as CodecCursor>::Record;
type KeyedOwned<C> = <KeyedCursor<C> as TakeOwned>::Owned;

/// Use owned input records.
pub struct OwnedStorage;
/// Use caller-owned single-read arena storage.
pub struct ArenaStorage<'a>(&'a mut SeqRecordArena);
/// Configure an external sorter over sequencing records.
///
/// Select an order with [`Self::sort_by`] for stored-key merging, or
/// [`Self::sort_by_unkeyed`] for record comparisons. These generic selectors
/// default to a raw single-record codec. Pair helpers choose pair framing;
/// custom pair orders require an explicit [`PairCodec`] or [`OrphanPairCodec`].
/// [`Self::codec`] replaces the configured codec regardless of call order.
///
/// ```
/// use spillover_bio::{experimental::Builder, SeqRecord};
/// let mut sorter = Builder::new().sort_by_illumina().max_buffer_items(1).build();
/// sorter.push(SeqRecord::new("a", "AC", "!!"))?;
/// let records = sorter.finish()?.collect::<Result<Vec<_>, _>>()?;
/// assert_eq!(records.len(), 1);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
/// Pair sorting does not support the single-record deduplicator:
///
/// ```compile_fail
/// use spillover_bio::experimental::Builder;
/// let _ = Builder::new().sort_by_pair_name().dedup_by_name().build();
/// ```
/// The rejection holds regardless of setter order or keyed mode:
///
/// ```compile_fail
/// use spillover_bio::{experimental::Builder, DryIceCodec};
/// let codec = DryIceCodec::new().pairs();
/// let _ = Builder::new().codec(codec).dedup_by_name().sort_by_pair_name().build();
/// ```
/// ```compile_fail
/// use spillover_bio::{experimental::Builder, DryIceCodec, sort::ILLUMINA_PAIR_ORDER};
/// let codec = DryIceCodec::new().pairs();
/// let _ = Builder::new().dedup_by_sequence().sort_by(ILLUMINA_PAIR_ORDER).codec(codec).build();
/// ```
/// ```compile_fail
/// use spillover_bio::{experimental::Builder, DryIceCodec, sort::ILLUMINA_PAIR_ORDER};
/// let codec = DryIceCodec::new().pairs();
/// let _ = Builder::new().sort_by(ILLUMINA_PAIR_ORDER).codec(codec).dedup_by_sequence_and_quality().build();
/// ```
///
/// Pair sorting does not support single-record arena storage:
///
/// ```compile_fail
/// use spillover_bio::{experimental::Builder, SeqRecordArena};
/// let mut arena = SeqRecordArena::new();
/// let _ = Builder::new().sort_by_illumina_pairs().arena(&mut arena).build();
/// ```
/// Ordinary pair sorting cannot use single-read arena storage either:
///
/// ```compile_fail
/// use spillover_bio::{experimental::Builder, SeqRecordArena};
/// let mut arena = SeqRecordArena::new();
/// let _ = Builder::new().sort_by_pair_name().arena(&mut arena).build();
/// ```
///
/// The same restrictions apply to optional-mate input:
///
/// ```compile_fail
/// use spillover_bio::{experimental::Builder, DryIceCodec, sort::ORPHAN_PAIR_NAME_ORDER};
/// let codec = DryIceCodec::new().orphan_pairs();
/// let _ = Builder::new().codec(codec).sort_by_unkeyed(ORPHAN_PAIR_NAME_ORDER).dedup_by_name().build();
/// ```
/// ```compile_fail
/// use spillover_bio::{experimental::Builder, DryIceCodec, SeqRecordArena, sort::ILLUMINA_ORPHAN_PAIR_ORDER};
/// let mut arena = SeqRecordArena::new();
/// let codec = DryIceCodec::new().orphan_pairs();
/// let _ = Builder::new().sort_by(ILLUMINA_ORPHAN_PAIR_ORDER).codec(codec).arena(&mut arena).build();
/// ```
/// A pair sorter cannot accept an individual read:
///
/// ```compile_fail
/// use spillover_bio::{experimental::Builder, SeqRecord};
/// let mut sorter = Builder::new().sort_by_pair_name().build();
/// sorter.push(SeqRecord::new("r1", "A", "!")).unwrap();
/// ```
/// Built-in pair orders only grant raw encodings:
///
/// ```compile_fail
/// use spillover_bio::{experimental::Builder, DryIceCodec};
/// let codec = DryIceCodec::new().binned_quality().pairs();
/// let _ = Builder::new().sort_by_pair_sequence_exact().codec(codec).build();
/// ```
/// Generic order selection defaults to single-read framing; a custom pair
/// order must be configured with a pair codec:
///
/// ```compile_fail
/// use spillover_bio::{experimental::Builder, sort::ILLUMINA_PAIR_ORDER};
/// let _ = Builder::new().sort_by(ILLUMINA_PAIR_ORDER).build();
/// ```
pub struct Builder<B = Initial, S = OwnedStorage, M = ()> {
    core: B,
    storage: S,
    mode: PhantomData<M>,
}

type Facade<O, C, L, D, CS, S, M> = Builder<CoreBuilder<O, C, L, (), D, CS>, S, M>;
type Selected<O, C, L, D, CS, S, M> = Facade<HasOrder<O>, HasCodec<C>, L, D, CS, S, M>;
type KeyedSorter<T, O, C, D, CS, L> = Sorter<T, O, C, (), D, CS, CoreKeyed, L>;
type OwnedKeyedSorter<O, C, D, CS, L> = KeyedSorter<KeyedOwned<C>, O, C, D, CS, L>;
type KeyedArenaSorter<'a, O, C, D, CS> =
    KeyedSorter<(), O, C, D, CS, ArenaBuffer<'a, SeqRecordArena>>;
type KeyedMeasuredArenaSorter<'a, O, C, D, CS> =
    KeyedSorter<(), O, C, D, CS, MeasuredArena<'a, SeqRecordArena>>;
impl Builder {
    /// Start with a 1 GiB modeled budget and sequential chunks.
    #[must_use]
    pub fn new() -> Self {
        let limit = ByteLimit::new(1024 * 1024 * 1024);
        let core = CoreBuilder::for_order().byte_limit(limit);
        Self {
            core,
            storage: OwnedStorage,
            mode: PhantomData,
        }
    }
}
impl<B, M> Builder<B, OwnedStorage, M> {
    /// Select caller-owned single-read arena storage.
    pub fn arena(self, arena: &mut SeqRecordArena) -> Builder<B, ArenaStorage<'_>, M> {
        Builder {
            core: self.core,
            storage: ArenaStorage(arena),
            mode: PhantomData,
        }
    }
}
impl<O, C, L, D, CS, S, M> Facade<O, C, L, D, CS, S, M> {
    /// Replace the complete ordinary codec used to configure temporary runs.
    pub fn codec<N>(self, codec: N) -> Facade<O, HasCodec<N>, L, D, CS, S, M> {
        Builder {
            core: self.core.codec(codec),
            storage: self.storage,
            mode: PhantomData,
        }
    }
    /// Replace the byte budget with a maximum buffered item count.
    pub fn max_buffer_items(self, max_items: usize) -> Facade<O, C, ItemLimit, D, CS, S, M> {
        Builder {
            core: self.core.item_limit(ItemLimit::new(max_items)),
            storage: self.storage,
            mode: PhantomData,
        }
    }
}
impl<L, D, CS, S, M> Facade<NeedsOrder, NeedsCodec, L, D, CS, S, M> {
    /// Select a keyed order; absent an explicit codec, use raw single-record encoding.
    pub fn sort_by<O: KeyedOrder>(
        self,
        order: O,
    ) -> Selected<O, DryIceCodec, L, D, CS, S, CoreKeyed> {
        let codec = DryIceCodec::new();
        let configured = self.core.codec(codec);
        let core = configured.select_order(order);
        Builder {
            core,
            storage: self.storage,
            mode: PhantomData,
        }
    }
    /// Select an ordinary order; absent an explicit codec, use raw single-record encoding.
    pub fn sort_by_unkeyed<O>(self, order: O) -> Selected<O, DryIceCodec, L, D, CS, S, Unkeyed> {
        let codec = DryIceCodec::new();
        let configured = self.core.codec(codec);
        let core = configured.select_order(order);
        Builder {
            core,
            storage: self.storage,
            mode: PhantomData,
        }
    }
}
impl<C, L, D, CS, S, M> Facade<NeedsOrder, HasCodec<C>, L, D, CS, S, M> {
    /// Select a keyed order; absent an explicit codec, use raw single-record encoding.
    pub fn sort_by<O: KeyedOrder>(self, order: O) -> Selected<O, C, L, D, CS, S, CoreKeyed> {
        Builder {
            core: self.core.select_order(order),
            storage: self.storage,
            mode: PhantomData,
        }
    }
    /// Select an ordinary order; absent an explicit codec, use raw single-record encoding.
    pub fn sort_by_unkeyed<O>(self, order: O) -> Selected<O, C, L, D, CS, S, Unkeyed> {
        Builder {
            core: self.core.select_order(order),
            storage: self.storage,
            mode: PhantomData,
        }
    }
}
impl<O, C, D, CS> Selected<O, C, ItemLimit, D, CS, OwnedStorage, Unkeyed>
where
    C: Codec + EncodeRun<Owned<C>> + EncodeRun<Decoded<C>>,
    Cursor<C>: TakeOwned,
    O: CompatibleWith<C> + Compare<Owned<C>> + Compare<Decoded<C>>,
    D: AdjacentDeduplicator<Owned<C>>,
    CS: ChunkSorter<Owned<C>, O>,
{
    /// Build the configured sorter.
    pub fn build(self) -> Sorter<Owned<C>, O, C, (), D, CS, Unkeyed, ItemLimit> {
        self.core.build()
    }
}
type SingleKeyedCodec<O, S, Q, N> = KeyedDryIceCodec<<O as KeyedOrder>::StoredKey, S, Q, N>;
impl<O, S, Q, N, D, CS> Selected<O, DryIceCodec<S, Q, N>, ItemLimit, D, CS, OwnedStorage, CoreKeyed>
where
    O: KeyedOrder
        + CompatibleWith<DryIceCodec<S, Q, N>>
        + DeriveKey<KeyedOwned<SingleKeyedCodec<O, S, Q, N>>>
        + Compare<KeyedOwned<SingleKeyedCodec<O, S, Q, N>>>
        + Compare<KeyedDecoded<SingleKeyedCodec<O, S, Q, N>>>,
    O::StoredKey: dryice::RecordKey,
    SingleKeyedCodec<O, S, Q, N>: KeyedCodec<Key = O::StoredKey>
        + EncodeKeyedRun<KeyedOwned<SingleKeyedCodec<O, S, Q, N>>>
        + EncodeKeyedRun<KeyedDecoded<SingleKeyedCodec<O, S, Q, N>>>,
    KeyedCursor<SingleKeyedCodec<O, S, Q, N>>: TakeOwned,
    D: AdjacentDeduplicator<KeyedOwned<SingleKeyedCodec<O, S, Q, N>>>,
    for<'a> CS: ChunkSorter<
            KeyedEntry<usize, O::StoredKey>,
            KeyedEntryCompare<'a, KeyedOwned<SingleKeyedCodec<O, S, Q, N>>, O>,
        >,
{
    /// Build the configured sorter.
    pub fn build(self) -> OwnedKeyedSorter<O, SingleKeyedCodec<O, S, Q, N>, D, CS, ItemLimit> {
        let configured = self.core.map_keyed_codec(DryIceCodec::with_record_key);
        configured.build()
    }
}

type PairKeyedCodec<O, S, Q, N> = PairCodec<SingleKeyedCodec<O, S, Q, N>>;
impl<O, S, Q, N, D, CS>
    Selected<O, PairCodec<DryIceCodec<S, Q, N>>, ItemLimit, D, CS, OwnedStorage, CoreKeyed>
where
    O: KeyedOrder
        + CompatibleWith<PairCodec<DryIceCodec<S, Q, N>>>
        + DeriveKey<KeyedOwned<PairKeyedCodec<O, S, Q, N>>>
        + Compare<KeyedOwned<PairKeyedCodec<O, S, Q, N>>>
        + Compare<KeyedDecoded<PairKeyedCodec<O, S, Q, N>>>,
    O::StoredKey: dryice::RecordKey,
    PairKeyedCodec<O, S, Q, N>: KeyedCodec<Key = O::StoredKey>
        + EncodeKeyedRun<KeyedOwned<PairKeyedCodec<O, S, Q, N>>>
        + EncodeKeyedRun<KeyedDecoded<PairKeyedCodec<O, S, Q, N>>>,
    KeyedCursor<PairKeyedCodec<O, S, Q, N>>: TakeOwned,
    D: AdjacentDeduplicator<KeyedOwned<PairKeyedCodec<O, S, Q, N>>>,
    for<'a> CS: ChunkSorter<
            KeyedEntry<usize, O::StoredKey>,
            KeyedEntryCompare<'a, KeyedOwned<PairKeyedCodec<O, S, Q, N>>, O>,
        >,
{
    /// Build the configured sorter.
    pub fn build(self) -> OwnedKeyedSorter<O, PairKeyedCodec<O, S, Q, N>, D, CS, ItemLimit> {
        let configured = self.core.map_keyed_codec(PairCodec::with_record_key);
        configured.build()
    }
}

type OrphanKeyedCodec<O> = OrphanPairCodec<KeyedDryIceCodec<<O as KeyedOrder>::StoredKey>>;
impl<O, D, CS> Selected<O, OrphanPairCodec<DryIceCodec>, ItemLimit, D, CS, OwnedStorage, CoreKeyed>
where
    O: KeyedOrder
        + CompatibleWith<OrphanPairCodec<DryIceCodec>>
        + DeriveKey<KeyedOwned<OrphanKeyedCodec<O>>>
        + Compare<KeyedOwned<OrphanKeyedCodec<O>>>
        + Compare<KeyedDecoded<OrphanKeyedCodec<O>>>,
    O::StoredKey: dryice::RecordKey,
    OrphanKeyedCodec<O>: KeyedCodec<Key = O::StoredKey>
        + EncodeKeyedRun<KeyedOwned<OrphanKeyedCodec<O>>>
        + EncodeKeyedRun<KeyedDecoded<OrphanKeyedCodec<O>>>,
    KeyedCursor<OrphanKeyedCodec<O>>: TakeOwned,
    D: AdjacentDeduplicator<KeyedOwned<OrphanKeyedCodec<O>>>,
    for<'a> CS: ChunkSorter<
            KeyedEntry<usize, O::StoredKey>,
            KeyedEntryCompare<'a, KeyedOwned<OrphanKeyedCodec<O>>, O>,
        >,
{
    /// Build the configured sorter.
    pub fn build(self) -> OwnedKeyedSorter<O, OrphanKeyedCodec<O>, D, CS, ItemLimit> {
        let configured = self.core.map_keyed_codec(OrphanPairCodec::with_record_key);
        configured.build()
    }
}

impl<O, C, D, CS> Selected<O, C, ByteLimit, D, CS, OwnedStorage, Unkeyed>
where
    C: Codec + EncodeRun<Owned<C>> + EncodeRun<Decoded<C>>,
    Cursor<C>: TakeOwned,
    Owned<C>: GetSize,
    O: CompatibleWith<C> + Compare<Owned<C>> + Compare<Decoded<C>>,
    D: AdjacentDeduplicator<Owned<C>>,
    CS: ChunkSorter<Owned<C>, O> + EstimateSortMemory<Owned<C>>,
{
    /// Build the configured sorter.
    pub fn build(self) -> Sorter<Owned<C>, O, C, (), D, CS, Unkeyed, ByteLimit> {
        self.core.build()
    }
}

impl<O, S, Q, N, D, CS> Selected<O, DryIceCodec<S, Q, N>, ByteLimit, D, CS, OwnedStorage, CoreKeyed>
where
    O: KeyedOrder
        + EstimateKeyMemory<KeyedOwned<SingleKeyedCodec<O, S, Q, N>>>
        + CompatibleWith<DryIceCodec<S, Q, N>>
        + DeriveKey<KeyedOwned<SingleKeyedCodec<O, S, Q, N>>>
        + Compare<KeyedOwned<SingleKeyedCodec<O, S, Q, N>>>
        + Compare<KeyedDecoded<SingleKeyedCodec<O, S, Q, N>>>,
    O::StoredKey: dryice::RecordKey,
    SingleKeyedCodec<O, S, Q, N>: KeyedCodec<Key = O::StoredKey>
        + EncodeKeyedRun<KeyedOwned<SingleKeyedCodec<O, S, Q, N>>>
        + EncodeKeyedRun<KeyedDecoded<SingleKeyedCodec<O, S, Q, N>>>,
    KeyedCursor<SingleKeyedCodec<O, S, Q, N>>: TakeOwned,
    KeyedOwned<SingleKeyedCodec<O, S, Q, N>>: GetSize,
    D: AdjacentDeduplicator<KeyedOwned<SingleKeyedCodec<O, S, Q, N>>>,
    for<'a> CS: ChunkSorter<
            KeyedEntry<usize, O::StoredKey>,
            KeyedEntryCompare<'a, KeyedOwned<SingleKeyedCodec<O, S, Q, N>>, O>,
        > + EstimateSortMemory<KeyedEntry<usize, O::StoredKey>>,
{
    /// Build the configured sorter.
    pub fn build(self) -> OwnedKeyedSorter<O, SingleKeyedCodec<O, S, Q, N>, D, CS, ByteLimit> {
        let configured = self.core.map_keyed_codec(DryIceCodec::with_record_key);
        configured.build()
    }
}

impl<O, S, Q, N, D, CS>
    Selected<O, PairCodec<DryIceCodec<S, Q, N>>, ByteLimit, D, CS, OwnedStorage, CoreKeyed>
where
    O: KeyedOrder
        + EstimateKeyMemory<KeyedOwned<PairKeyedCodec<O, S, Q, N>>>
        + CompatibleWith<PairCodec<DryIceCodec<S, Q, N>>>
        + DeriveKey<KeyedOwned<PairKeyedCodec<O, S, Q, N>>>
        + Compare<KeyedOwned<PairKeyedCodec<O, S, Q, N>>>
        + Compare<KeyedDecoded<PairKeyedCodec<O, S, Q, N>>>,
    O::StoredKey: dryice::RecordKey,
    PairKeyedCodec<O, S, Q, N>: KeyedCodec<Key = O::StoredKey>
        + EncodeKeyedRun<KeyedOwned<PairKeyedCodec<O, S, Q, N>>>
        + EncodeKeyedRun<KeyedDecoded<PairKeyedCodec<O, S, Q, N>>>,
    KeyedCursor<PairKeyedCodec<O, S, Q, N>>: TakeOwned,
    KeyedOwned<PairKeyedCodec<O, S, Q, N>>: GetSize,
    D: AdjacentDeduplicator<KeyedOwned<PairKeyedCodec<O, S, Q, N>>>,
    for<'a> CS: ChunkSorter<
            KeyedEntry<usize, O::StoredKey>,
            KeyedEntryCompare<'a, KeyedOwned<PairKeyedCodec<O, S, Q, N>>, O>,
        > + EstimateSortMemory<KeyedEntry<usize, O::StoredKey>>,
{
    /// Build the configured sorter.
    pub fn build(self) -> OwnedKeyedSorter<O, PairKeyedCodec<O, S, Q, N>, D, CS, ByteLimit> {
        let configured = self.core.map_keyed_codec(PairCodec::with_record_key);
        configured.build()
    }
}

impl<O, D, CS> Selected<O, OrphanPairCodec<DryIceCodec>, ByteLimit, D, CS, OwnedStorage, CoreKeyed>
where
    O: KeyedOrder
        + EstimateKeyMemory<KeyedOwned<OrphanKeyedCodec<O>>>
        + CompatibleWith<OrphanPairCodec<DryIceCodec>>
        + DeriveKey<KeyedOwned<OrphanKeyedCodec<O>>>
        + Compare<KeyedOwned<OrphanKeyedCodec<O>>>
        + Compare<KeyedDecoded<OrphanKeyedCodec<O>>>,
    O::StoredKey: dryice::RecordKey,
    OrphanKeyedCodec<O>: KeyedCodec<Key = O::StoredKey>
        + EncodeKeyedRun<KeyedOwned<OrphanKeyedCodec<O>>>
        + EncodeKeyedRun<KeyedDecoded<OrphanKeyedCodec<O>>>,
    KeyedCursor<OrphanKeyedCodec<O>>: TakeOwned,
    KeyedOwned<OrphanKeyedCodec<O>>: GetSize,
    D: AdjacentDeduplicator<KeyedOwned<OrphanKeyedCodec<O>>>,
    for<'a> CS: ChunkSorter<
            KeyedEntry<usize, O::StoredKey>,
            KeyedEntryCompare<'a, KeyedOwned<OrphanKeyedCodec<O>>, O>,
        > + EstimateSortMemory<KeyedEntry<usize, O::StoredKey>>,
{
    /// Build the configured sorter.
    pub fn build(self) -> OwnedKeyedSorter<O, OrphanKeyedCodec<O>, D, CS, ByteLimit> {
        let configured = self.core.map_keyed_codec(OrphanPairCodec::with_record_key);
        configured.build()
    }
}

impl<'a, O, C, D, CS> Selected<O, C, ItemLimit, D, CS, ArenaStorage<'a>, Unkeyed>
where
    C: Codec + EncodeRun<Decoded<C>> + for<'v> EncodeRun<SeqRecordView<'v>>,
    O: CompatibleWith<C> + Compare<Decoded<C>> + for<'v> Compare<SeqRecordView<'v>>,
    for<'v> CS: ChunkSorter<SeqRecordView<'v>, O>,
{
    /// Build in caller-owned single-read storage; no owned conversion required.
    #[must_use]
    /// Build the configured sorter.
    pub fn build(self) -> Sorter<(), O, C, (), D, CS, Unkeyed, ArenaBuffer<'a, SeqRecordArena>> {
        let build: fn(_, &'a mut SeqRecordArena) -> _ = CoreBuilder::build_in;
        build(self.core, self.storage.0)
    }
}

impl<'a, O, C, D, CS> Selected<O, C, ByteLimit, D, CS, ArenaStorage<'a>, Unkeyed>
where
    C: Codec + EncodeRun<Decoded<C>> + for<'v> EncodeRun<SeqRecordView<'v>>,
    O: CompatibleWith<C> + Compare<Decoded<C>> + for<'v> Compare<SeqRecordView<'v>>,
    for<'v> CS: ChunkSorter<SeqRecordView<'v>, O> + EstimateSortMemory<SeqRecordView<'v>>,
{
    /// Build in caller-owned single-read storage; no owned conversion required.
    #[must_use]
    /// Build the configured sorter.
    pub fn build(self) -> Sorter<(), O, C, (), D, CS, Unkeyed, MeasuredArena<'a, SeqRecordArena>> {
        let build: fn(_, &'a mut SeqRecordArena) -> _ = CoreBuilder::build_measured_in;
        build(self.core, self.storage.0)
    }
}

impl<'a, O, S, Q, N, D, CS>
    Selected<O, DryIceCodec<S, Q, N>, ItemLimit, D, CS, ArenaStorage<'a>, CoreKeyed>
where
    O::StoredKey: dryice::RecordKey,
    SingleKeyedCodec<O, S, Q, N>: KeyedCodec<Key = O::StoredKey>
        + EncodeKeyedRun<KeyedDecoded<SingleKeyedCodec<O, S, Q, N>>>
        + for<'v> EncodeKeyedRun<SeqRecordView<'v>>,
    O: KeyedOrder
        + CompatibleWith<DryIceCodec<S, Q, N>>
        + Compare<KeyedDecoded<SingleKeyedCodec<O, S, Q, N>>>
        + for<'v> Compare<SeqRecordView<'v>>
        + for<'v> DeriveKey<SeqRecordView<'v>>,
    for<'v, 'o> CS:
        ChunkSorter<KeyedEntry<usize, O::StoredKey>, KeyedEntryCompare<'o, SeqRecordView<'v>, O>>,
{
    /// Build in caller-owned single-read storage; no owned conversion required.
    #[must_use]
    /// Build the configured sorter.
    pub fn build(self) -> KeyedArenaSorter<'a, O, SingleKeyedCodec<O, S, Q, N>, D, CS> {
        let build: fn(_, &'a mut SeqRecordArena) -> _ = CoreBuilder::build_keyed_in;
        let configured = self.core.map_keyed_codec(DryIceCodec::with_record_key);
        build(configured, self.storage.0)
    }
}

impl<'a, O, S, Q, N, D, CS>
    Selected<O, DryIceCodec<S, Q, N>, ByteLimit, D, CS, ArenaStorage<'a>, CoreKeyed>
where
    O::StoredKey: dryice::RecordKey,
    SingleKeyedCodec<O, S, Q, N>: KeyedCodec<Key = O::StoredKey>
        + EncodeKeyedRun<KeyedDecoded<SingleKeyedCodec<O, S, Q, N>>>
        + for<'v> EncodeKeyedRun<SeqRecordView<'v>>,
    O: KeyedOrder
        + CompatibleWith<DryIceCodec<S, Q, N>>
        + Compare<KeyedDecoded<SingleKeyedCodec<O, S, Q, N>>>
        + for<'v> Compare<SeqRecordView<'v>>
        + for<'v> DeriveKey<SeqRecordView<'v>>,
    for<'v, 'o> CS: ChunkSorter<KeyedEntry<usize, O::StoredKey>, KeyedEntryCompare<'o, SeqRecordView<'v>, O>>
        + EstimateSortMemory<KeyedEntry<usize, O::StoredKey>>,
{
    /// Build in caller-owned single-read storage; no owned conversion required.
    #[must_use]
    /// Build the configured sorter.
    pub fn build(self) -> KeyedMeasuredArenaSorter<'a, O, SingleKeyedCodec<O, S, Q, N>, D, CS> {
        let build: fn(_, &'a mut SeqRecordArena) -> _ = CoreBuilder::build_keyed_measured_in;
        let configured = self.core.map_keyed_codec(DryIceCodec::with_record_key);
        build(configured, self.storage.0)
    }
}

impl<L, D, CS, S, M> Facade<NeedsOrder, NeedsCodec, L, D, CS, S, M> {
    /// Sort single reads using 38-byte packed keys and radix chunks.
    pub fn sort_by_illumina(
        self,
    ) -> Selected<SequenceOrder<38>, DryIceCodec, L, D, RadixThenRefine<38>, S, CoreKeyed> {
        let codec = DryIceCodec::new();
        let configured = self.core.codec(codec);
        let core = configured.select_order(ILLUMINA_ORDER);
        let core = core.chunk_sort(RadixThenRefine);
        Builder {
            core,
            storage: self.storage,
            mode: PhantomData,
        }
    }
    /// Sort single reads using 64-byte packed keys and radix chunks.
    pub fn sort_by_paired_end(
        self,
    ) -> Selected<SequenceOrder<64>, DryIceCodec, L, D, RadixThenRefine<64>, S, CoreKeyed> {
        let codec = DryIceCodec::new();
        let configured = self.core.codec(codec);
        let core = configured.select_order(PAIRED_END_ORDER);
        let core = core.chunk_sort(RadixThenRefine);
        Builder {
            core,
            storage: self.storage,
            mode: PhantomData,
        }
    }
    /// Sort single reads using 128-byte packed keys and radix chunks.
    pub fn sort_by_long_read(
        self,
    ) -> Selected<SequenceOrder<128>, DryIceCodec, L, D, RadixThenRefine<128>, S, CoreKeyed> {
        let codec = DryIceCodec::new();
        let configured = self.core.codec(codec);
        let core = configured.select_order(LONG_READ_ORDER);
        let core = core.chunk_sort(RadixThenRefine);
        Builder {
            core,
            storage: self.storage,
            mode: PhantomData,
        }
    }
    /// Sort exact sequence and quality bytes using sequential chunks.
    pub fn sort_by_sequence_exact(
        self,
    ) -> Selected<UnkeyedSequenceOrder, DryIceCodec, L, D, Sequential, S, Unkeyed> {
        let codec = DryIceCodec::new();
        let configured = self.core.codec(codec);
        let core = configured.select_order(UnkeyedSequenceOrder);
        let core = core.chunk_sort(Sequential);
        Builder {
            core,
            storage: self.storage,
            mode: PhantomData,
        }
    }
    /// Sort single reads by name, retaining the selected chunk algorithm.
    pub fn sort_by_name(self) -> Selected<NameOrder, DryIceCodec, L, D, CS, S, CoreKeyed> {
        let codec = DryIceCodec::new();
        let configured = self.core.codec(codec);
        let core = configured.select_order(NAME_ORDER);
        Builder {
            core,
            storage: self.storage,
            mode: PhantomData,
        }
    }
    /// Sort single reads by length, retaining the selected chunk algorithm.
    pub fn sort_by_length(self) -> Selected<LengthOrder, DryIceCodec, L, D, CS, S, CoreKeyed> {
        let codec = DryIceCodec::new();
        let configured = self.core.codec(codec);
        let core = configured.select_order(LENGTH_ORDER);
        Builder {
            core,
            storage: self.storage,
            mode: PhantomData,
        }
    }
    /// Sort pairs using 38-byte packed keys and sequential chunks.
    pub fn sort_by_illumina_pairs(
        self,
    ) -> Selected<PairSequenceOrder<38>, PairCodec<DryIceCodec>, L, D, Sequential, S, CoreKeyed>
    {
        let record_codec = DryIceCodec::new();
        let codec = PairCodec::new(record_codec);
        let configured = self.core.codec(codec);
        let core = configured.select_order(ILLUMINA_PAIR_ORDER);
        let core = core.chunk_sort(Sequential);
        Builder {
            core,
            storage: self.storage,
            mode: PhantomData,
        }
    }
    /// Sort pairs by exact fields using sequential chunks.
    pub fn sort_by_pair_sequence_exact(
        self,
    ) -> Selected<PairSequenceExactOrder, PairCodec<DryIceCodec>, L, D, Sequential, S, Unkeyed>
    {
        let record_codec = DryIceCodec::new();
        let codec = PairCodec::new(record_codec);
        let configured = self.core.codec(codec);
        let core = configured.select_order(PAIR_SEQUENCE_EXACT_ORDER);
        let core = core.chunk_sort(Sequential);
        Builder {
            core,
            storage: self.storage,
            mode: PhantomData,
        }
    }
    /// Sort pairs by name, retaining the selected chunk algorithm.
    pub fn sort_by_pair_name(
        self,
    ) -> Selected<PairNameOrder, PairCodec<DryIceCodec>, L, D, CS, S, Unkeyed> {
        let record_codec = DryIceCodec::new();
        let codec = PairCodec::new(record_codec);
        let configured = self.core.codec(codec);
        let core = configured.select_order(PAIR_NAME_ORDER);
        Builder {
            core,
            storage: self.storage,
            mode: PhantomData,
        }
    }
}

impl<C, L, D, CS, S, M> Facade<NeedsOrder, HasCodec<C>, L, D, CS, S, M> {
    /// Sort single reads using 38-byte packed keys and radix chunks.
    pub fn sort_by_illumina(
        self,
    ) -> Selected<SequenceOrder<38>, C, L, D, RadixThenRefine<38>, S, CoreKeyed> {
        Builder {
            core: self
                .core
                .select_order(ILLUMINA_ORDER)
                .chunk_sort(RadixThenRefine),
            storage: self.storage,
            mode: PhantomData,
        }
    }
    /// Sort single reads using 64-byte packed keys and radix chunks.
    pub fn sort_by_paired_end(
        self,
    ) -> Selected<SequenceOrder<64>, C, L, D, RadixThenRefine<64>, S, CoreKeyed> {
        Builder {
            core: self
                .core
                .select_order(PAIRED_END_ORDER)
                .chunk_sort(RadixThenRefine),
            storage: self.storage,
            mode: PhantomData,
        }
    }
    /// Sort single reads using 128-byte packed keys and radix chunks.
    pub fn sort_by_long_read(
        self,
    ) -> Selected<SequenceOrder<128>, C, L, D, RadixThenRefine<128>, S, CoreKeyed> {
        Builder {
            core: self
                .core
                .select_order(LONG_READ_ORDER)
                .chunk_sort(RadixThenRefine),
            storage: self.storage,
            mode: PhantomData,
        }
    }
    /// Sort exact sequence and quality bytes using sequential chunks.
    pub fn sort_by_sequence_exact(
        self,
    ) -> Selected<UnkeyedSequenceOrder, C, L, D, Sequential, S, Unkeyed> {
        Builder {
            core: self
                .core
                .select_order(UnkeyedSequenceOrder)
                .chunk_sort(Sequential),
            storage: self.storage,
            mode: PhantomData,
        }
    }
    /// Sort single reads by name, retaining the selected chunk algorithm.
    pub fn sort_by_name(self) -> Selected<NameOrder, C, L, D, CS, S, CoreKeyed> {
        Builder {
            core: self.core.select_order(NAME_ORDER),
            storage: self.storage,
            mode: PhantomData,
        }
    }
    /// Sort single reads by length, retaining the selected chunk algorithm.
    pub fn sort_by_length(self) -> Selected<LengthOrder, C, L, D, CS, S, CoreKeyed> {
        Builder {
            core: self.core.select_order(LENGTH_ORDER),
            storage: self.storage,
            mode: PhantomData,
        }
    }
    /// Sort pairs using 38-byte packed keys and sequential chunks.
    pub fn sort_by_illumina_pairs(
        self,
    ) -> Selected<PairSequenceOrder<38>, C, L, D, Sequential, S, CoreKeyed> {
        Builder {
            core: self
                .core
                .select_order(ILLUMINA_PAIR_ORDER)
                .chunk_sort(Sequential),
            storage: self.storage,
            mode: PhantomData,
        }
    }
    /// Sort pairs by exact fields using sequential chunks.
    pub fn sort_by_pair_sequence_exact(
        self,
    ) -> Selected<PairSequenceExactOrder, C, L, D, Sequential, S, Unkeyed> {
        Builder {
            core: self
                .core
                .select_order(PAIR_SEQUENCE_EXACT_ORDER)
                .chunk_sort(Sequential),
            storage: self.storage,
            mode: PhantomData,
        }
    }
    /// Sort pairs by name, retaining the selected chunk algorithm.
    pub fn sort_by_pair_name(self) -> Selected<PairNameOrder, C, L, D, CS, S, Unkeyed> {
        Builder {
            core: self.core.select_order(PAIR_NAME_ORDER),
            storage: self.storage,
            mode: PhantomData,
        }
    }
}

impl<O, C, L, D, CS, S, M> Facade<O, C, L, D, CS, S, M> {
    /// Select a compatible chunk sorting algorithm.
    pub fn chunk_sort<Next>(self, algorithm: Next) -> Facade<O, C, L, D, Next, S, M> {
        Builder {
            core: self.core.chunk_sort(algorithm),
            storage: self.storage,
            mode: PhantomData,
        }
    }
    /// Configure merge fan-in.
    #[must_use]
    pub fn merge_config(self, config: MergeConfig) -> Self {
        Self {
            core: self.core.merge_config(config),
            storage: self.storage,
            mode: PhantomData,
        }
    }
    /// Set a modeled byte budget.
    /// An algorithm without memory estimation cannot use a final byte budget:
    ///
    /// ```compile_fail
    /// use spillover::{chunk::ChunkSorter, compare::Compare};
    /// use spillover_bio::experimental::Builder;
    /// struct CountOnly;
    /// impl<T, O: Compare<T>> ChunkSorter<T, O> for CountOnly {
    ///     fn sort(&self, records: &mut [T], order: &O) {
    ///         records.sort_unstable_by(|left, right| order.compare(left, right));
    ///     }
    /// }
    /// let _ = Builder::new().sort_by_name().chunk_sort(CountOnly)
    ///     .max_buffer_items(1).measured_budget(1024).build();
    /// ```
    #[must_use]
    pub fn measured_budget(self, bytes: usize) -> Facade<O, C, ByteLimit, D, CS, S, M> {
        Builder {
            core: self.core.byte_limit(ByteLimit::new(bytes)),
            storage: self.storage,
            mode: PhantomData,
        }
    }
    /// Use sequential comparison sorting.
    #[must_use]
    pub fn sort_with_sequential(self) -> Facade<O, C, L, D, Sequential, S, M> {
        self.chunk_sort(Sequential)
    }
    /// Use parallel comparison sorting.
    #[cfg(feature = "rayon")]
    #[must_use]
    pub fn sort_with_parallel(self) -> Facade<O, C, L, D, spillover::chunk::Parallel, S, M> {
        self.chunk_sort(spillover::chunk::Parallel)
    }
    /// Deduplicate adjacent single records by name.
    pub fn dedup_by_name(self) -> Facade<O, C, L, RecordDedup, CS, S, M> {
        Builder {
            core: self.core.dedup(RecordDedup::by_name()),
            storage: self.storage,
            mode: PhantomData,
        }
    }
    /// Deduplicate adjacent single reads by sequence.
    pub fn dedup_by_sequence(self) -> Facade<O, C, L, RecordDedup, CS, S, M> {
        Builder {
            core: self.core.dedup(RecordDedup::by_sequence()),
            storage: self.storage,
            mode: PhantomData,
        }
    }
    /// Deduplicate adjacent single reads by sequence and quality.
    pub fn dedup_by_sequence_and_quality(self) -> Facade<O, C, L, RecordDedup, CS, S, M> {
        Builder {
            core: self.core.dedup(RecordDedup::by_sequence_and_quality()),
            storage: self.storage,
            mode: PhantomData,
        }
    }
}
impl Default for Builder {
    fn default() -> Self {
        Self::new()
    }
}
