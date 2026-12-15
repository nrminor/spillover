use std::{borrow::BorrowMut, fs::File, io::BufReader, marker::PhantomData};

use crate::{
    codec::{DryIceCodec, KeyedDryIceCodec, OrphanPairCodec, PairCodec},
    radix::RadixThenRefine,
    record::{
        HasQuality, NoQuality, ReadPair, SeqRecord, SeqRecordArena, SeqRecordView, Unchecked,
        Window, checked,
    },
    sort::{
        FieldDedup, ILLUMINA_ORDER, ILLUMINA_PAIR_ORDER, LENGTH_ORDER, LONG_READ_ORDER,
        LengthOrder, NAME_ORDER, NameOrder, OrphanPairLengthsOrder, OrphanPairNameOrder,
        OrphanPairQualityOrder, OrphanPairSequenceExactOrder, OrphanPairSequenceOrder,
        PAIR_NAME_ORDER, PAIR_SEQUENCE_EXACT_ORDER, PAIRED_END_ORDER, PairLengthsOrder,
        PairNameOrder, PairQualityOrder, PairSequenceExactOrder, PairSequenceOrder, RecordDedup,
        SequenceOrder, ThenName, ThenQuality, UnkeyedLengthOrder, UnkeyedNameOrder,
        UnkeyedSequenceOrder,
    },
};
use dryice::{DryIceError, NameCodec, QualityCodec, RawAsciiCodec, SequenceCodec};
use get_size2::GetSize;
use spillover::{
    Sorted,
    chunk::{ChunkSorter, EstimateSortMemory, Sequential},
    codec::{Codec, CodecCursor, EncodeKeyedRun, EncodeRun, KeyedCodec, TakeOwned},
    compare::{Compare, Reverse},
    dedup::{AdjacentDeduplicator, Deduplicated, NoDedup},
    key::{DeriveKey, EstimateKeyMemory, Keyed as KeyedEntry, KeyedEntryCompare, KeyedOrder},
    merge::{KeyedRunMerge, MergeConfig, MergeError, RunMerge},
    sorter::{
        BufferError, Builder as CoreBuilder, ByteLimit, ChunkBuffer, HasCodec, HasOrder, ItemLimit,
        Keyed as CoreKeyed, MeasuredBuffer, NeedsCodec, NeedsOrder, PushError, Sorter, Unkeyed,
        WindowBuffer,
    },
};
/// Declares that an order supports the configured ordinary run codec.
///
/// The same grant applies to its keyed encoding. This does not verify that a
/// field transformation preserves ordering. Choose codecs that leave sorted
/// runs sorted after decoding and rewriting. For example, binning qualities
/// can reverse a lexicographic quality tiebreak between two equal sequences.
///
/// A custom unkeyed order needs only Core's comparison and a grant for
/// each complete codec it supports. In-memory sorting needs no grant.
///
/// ```
/// use std::cmp::Ordering;
/// use spillover::compare::Compare;
/// use spillover_bio::{Builder, DryIceCodec, SeqRecordParts, codec::FastaCodec, sort::CompatibleWith};
///
/// struct ByHeader;
/// impl<R: SeqRecordParts + ?Sized> Compare<R> for ByHeader {
///     fn compare(&self, left: &R, right: &R) -> Ordering {
///         left.name().cmp(right.name())
///     }
/// }
/// impl CompatibleWith<FastaCodec> for ByHeader {}
///
/// let codec = DryIceCodec::new().fasta();
/// let sorter = Builder::new().codec(codec).sort_by_unkeyed(ByHeader).build();
/// ```
pub trait CompatibleWith<C> {}

impl<O: CompatibleWith<C>, C> CompatibleWith<C> for Reverse<O> {}
impl<O: CompatibleWith<C>, C> CompatibleWith<C> for ThenQuality<O> {}
impl<O: CompatibleWith<C>, C> CompatibleWith<C> for ThenName<O> {}

macro_rules! single_codec_choices {
    ($($order:ty),+ $(,)?) => {$(
        impl<S, Q, N, T> CompatibleWith<DryIceCodec<S, Q, N, T>> for $order
        where
            S: SequenceCodec,
            Q: QualityCodec,
            N: NameCodec,
        {}
    )+};
}

single_codec_choices!(NameOrder, LengthOrder, UnkeyedNameOrder, UnkeyedLengthOrder);

impl<const WIDTH: usize, S, Q, N, T> CompatibleWith<DryIceCodec<S, Q, N, T>>
    for SequenceOrder<WIDTH>
where
    S: SequenceCodec,
    Q: QualityCodec,
    N: NameCodec,
{
}

impl<Q: QualityCodec, N: NameCodec, T> CompatibleWith<DryIceCodec<RawAsciiCodec, Q, N, T>>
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
pub struct ArenaStorage<'a, T = Unchecked>(
    pub(super) &'a mut SeqRecordArena,
    pub(super) PhantomData<T>,
);
/// Configure an external sorter over sequencing records.
///
/// Select an order with [`Self::sort_by`] for stored-key merging, or
/// [`Self::sort_by_unkeyed`] for record comparisons. These generic selectors
/// default to a raw single-record codec. Pair helpers choose pair framing;
/// custom pair orders require an explicit [`PairCodec`] or [`OrphanPairCodec`].
/// [`Self::codec`] replaces the configured codec regardless of call order.
///
/// ```
/// use spillover_bio::{Builder, SeqRecord};
/// let mut sorter = Builder::new().sort_by_illumina().max_buffer_items(1).build();
/// sorter.push(SeqRecord::new("a", "AC", "!!"))?;
/// let records = sorter.finish()?.collect::<Result<Vec<_>, _>>()?;
/// assert_eq!(records.len(), 1);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// FASTA has no quality field. This also rules out quality-aware comparison
/// and deduplication when the codec is replaced **after** selecting them.
///
/// ```compile_fail,E0599
/// use spillover_bio::{Builder, DryIceCodec};
/// let fasta = DryIceCodec::new().fasta();
/// let _ = Builder::new().sort_by_sequence_and_quality().codec(fasta).build();
/// ```
///
/// ```compile_fail,E0599
/// use spillover_bio::{Builder, DryIceCodec};
/// let fasta = DryIceCodec::new().fasta();
/// let _ = Builder::new().sort_by_sequence().dedup_by_sequence_and_quality().codec(fasta).build();
/// ```
///
/// Bio 1's `sort_by_sequence_exact` included a quality tiebreak. Choose
/// [`Self::sort_by_exact_sequence_and_quality`] to preserve it, or
/// [`Self::sort_by_exact_sequence`] to compare just the sequences.
///
/// ```compile_fail,E0599
/// use spillover_bio::Builder;
/// let _ = Builder::new().sort_by_sequence_exact();
/// ```
///
/// Pair sorting does not support the single-record deduplicator:
///
/// ```compile_fail
/// use spillover_bio::Builder;
/// let _ = Builder::new().sort_by_pair_name().dedup_by_name().build();
/// ```
/// The rejection holds regardless of setter order or keyed mode:
///
/// ```compile_fail
/// use spillover_bio::{Builder, DryIceCodec};
/// let codec = DryIceCodec::new().pairs();
/// let _ = Builder::new().codec(codec).dedup_by_name().sort_by_pair_name().build();
/// ```
/// ```compile_fail
/// use spillover_bio::{Builder, DryIceCodec, sort::ILLUMINA_PAIR_ORDER};
/// let codec = DryIceCodec::new().pairs();
/// let _ = Builder::new().dedup_by_sequence().sort_by(ILLUMINA_PAIR_ORDER).codec(codec).build();
/// ```
/// ```compile_fail
/// use spillover_bio::{Builder, DryIceCodec, sort::ILLUMINA_PAIR_ORDER};
/// let codec = DryIceCodec::new().pairs();
/// let _ = Builder::new().sort_by(ILLUMINA_PAIR_ORDER).codec(codec).dedup_by_sequence_and_quality().build();
/// ```
///
/// Arena-backed sorters also reject single-record deduplication for pairs:
///
/// ```compile_fail
/// use spillover_bio::{Builder, SeqRecordArena};
/// let mut arena = SeqRecordArena::new();
/// let _ = Builder::new().sort_by_illumina_pairs().arena(&mut arena).dedup_by_name().build();
/// ```
///
/// ```compile_fail
/// use spillover_bio::Builder;
/// let _ = Builder::new().sort_by_pair_name().owned_arena().dedup_by_sequence().build();
/// ```
///
/// The same restrictions apply to optional-mate input:
///
/// ```compile_fail
/// use spillover_bio::{Builder, DryIceCodec, sort::ORPHAN_PAIR_NAME_ORDER};
/// let codec = DryIceCodec::new().orphan_pairs();
/// let _ = Builder::new().codec(codec).sort_by_unkeyed(ORPHAN_PAIR_NAME_ORDER).dedup_by_name().build();
/// ```
/// ```compile_fail
/// use spillover_bio::{Builder, DryIceCodec, SeqRecordArena, sort::ILLUMINA_ORPHAN_PAIR_ORDER};
/// let mut arena = SeqRecordArena::new();
/// let codec = DryIceCodec::new().orphan_pairs();
/// let _ = Builder::new().sort_by(ILLUMINA_ORPHAN_PAIR_ORDER).codec(codec).arena(&mut arena).dedup_by_name().build();
/// ```
/// A pair sorter cannot accept an individual read:
///
/// ```compile_fail
/// use spillover_bio::{Builder, SeqRecord};
/// let mut sorter = Builder::new().sort_by_pair_name().build();
/// sorter.push(SeqRecord::new("r1", "A", "!")).unwrap();
/// ```
/// Built-in pair orders only grant raw encodings:
///
/// ```compile_fail
/// use spillover_bio::{Builder, DryIceCodec};
/// let codec = DryIceCodec::new().binned_quality().pairs();
/// let _ = Builder::new().sort_by_pair_sequence_exact().codec(codec).build();
/// ```
/// Generic order selection defaults to single-read framing; a custom pair
/// order must be configured with a pair codec:
///
/// ```compile_fail
/// use spillover_bio::{Builder, sort::ILLUMINA_PAIR_ORDER};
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
type UnkeyedArena<O, C, D, CS, L> = Sorter<(), O, C, (), D, CS, Unkeyed, L>;
type KeyedArena<O, C, D, CS, L> = KeyedSorter<(), O, C, D, CS, L>;

/// Bind the arena to the codec only after the final codec selection.
pub struct Arena<A>(A);

/// Select ownership independently of the codec's state and frame.
pub trait Storage<T, P> {
    type Holder: BorrowMut<Window<T, P>>;

    fn window(self) -> WindowBuffer<Window<T, P>, Self::Holder>;
}

impl<'a, T: 'a, P: 'a> Storage<T, P> for Arena<&'a mut SeqRecordArena> {
    type Holder = &'a mut Window<T, P>;

    fn window(self) -> WindowBuffer<Window<T, P>, Self::Holder> {
        let window = Window::borrow(self.0);
        WindowBuffer::borrowed(window)
    }
}

impl<T, P> Storage<T, P> for Arena<()> {
    type Holder = Window<T, P>;

    fn window(self) -> WindowBuffer<Window<T, P>, Self::Holder> {
        let window = Window::owned();
        WindowBuffer::owned(window)
    }
}

type View<'a, S, P> = <&'a mut Window<S, P> as ChunkBuffer>::Item;
type Holder<A, T, P> = <Arena<A> as Storage<T, P>>::Holder;
type Buffer<A, T, P> = WindowBuffer<Window<T, P>, Holder<A, T, P>>;
type Measured<A, T, P> = MeasuredBuffer<Window<T, P>, Holder<A, T, P>>;
type ItemWindow<A, T, P, O, C, D, CS, M> =
    <Buffer<A, T, P> as Admission<D>>::Output<Sorter<(), O, C, (), D, CS, M, Buffer<A, T, P>>>;
type MeasuredWindow<A, T, P, O, C, D, CS, M> =
    <Buffer<A, T, P> as Admission<D>>::Output<Sorter<(), O, C, (), D, CS, M, Measured<A, T, P>>>;

/// Name a byte-budgeted sorter built with [`Builder::sort_by`] and
/// [`Builder::owned_arena`] when storing it in a struct.
///
/// Use the ordinary codec passed to the builder, not its keyed run format.
/// The defaults match `sort_by` without a custom codec, deduplicator or
/// chunk algorithm. Named shortcuts may select another chunk algorithm.
///
/// ```
/// use spillover_bio::{Builder, DryIceCodec, codec::OrphanPairCodec, sort::{
///     ILLUMINA_ORPHAN_PAIR_ORDER, KeyedArenaSorter, OrphanPairSequenceOrder,
/// }};
///
/// struct Worker {
///     sorter: KeyedArenaSorter<OrphanPairSequenceOrder<38>, OrphanPairCodec<DryIceCodec>>,
/// }
///
/// let codec = DryIceCodec::new().orphan_pairs();
/// let sorter = Builder::new().sort_by(ILLUMINA_ORPHAN_PAIR_ORDER)
///     .codec(codec).owned_arena().build();
/// let worker = Worker { sorter };
/// ```
pub type KeyedArenaSorter<O, C = DryIceCodec, D = NoDedup, CS = Sequential> = MeasuredWindow<
    (),
    <C as ArenaState<D>>::State,
    <C as ArenaState<D>>::Framing,
    O,
    Run<O, C>,
    D,
    CS,
    CoreKeyed,
>;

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
    /// Reuse caller-owned storage across sorters. Each push copies the
    /// borrowed fields of one read, complete pair, or optional-mate pair.
    /// The selected codec determines which of these inputs to supply.
    pub fn arena(self, arena: &mut SeqRecordArena) -> Builder<B, Arena<&mut SeqRecordArena>, M> {
        Builder {
            core: self.core,
            storage: Arena(arena),
            mode: PhantomData,
        }
    }

    /// Give the sorter its own reusable arena instead of borrowing one.
    ///
    /// Like [`Self::arena`], this accepts borrowed inputs and retains capacity
    /// across spills. The sorter does not borrow the input or the arena, so
    /// it can move into a worker when its configuration is `Send + 'static`.
    ///
    /// ```
    /// use spillover_bio::{Builder, DryIceCodec, ReadPair, SeqRecordView, sort::ILLUMINA_ORPHAN_PAIR_ORDER};
    /// let order = ILLUMINA_ORPHAN_PAIR_ORDER.then_by_quality().then_by_name();
    /// let codec = DryIceCodec::new().orphan_pairs();
    /// let mut sorter = Builder::new().sort_by(order).codec(codec).owned_arena().build();
    /// let first = SeqRecordView::new(b"read/1", b"AC", b"!!");
    /// let unit = ReadPair::from_optional_mates(Some(first), None).unwrap();
    /// sorter.push(&unit)?;
    /// let records = sorter.finish()?.collect::<Result<Vec<_>, _>>()?;
    /// assert_eq!(records.len(), 1);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn owned_arena(self) -> Builder<B, Arena<()>, M> {
        Builder {
            core: self.core,
            storage: Arena(()),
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
        self.codec(codec).sort_by(order)
    }
    /// Select an ordinary order; absent an explicit codec, use raw single-record encoding.
    pub fn sort_by_unkeyed<O>(self, order: O) -> Selected<O, DryIceCodec, L, D, CS, S, Unkeyed> {
        let codec = DryIceCodec::new();
        self.codec(codec).sort_by_unkeyed(order)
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

/// Assembly for the three supported shapes, internal to this module.
pub trait AttachKey<K> {
    type Keyed;
    fn attach(self) -> Self::Keyed;
}

impl<K: dryice::RecordKey, S, Q, N, T> AttachKey<K> for DryIceCodec<S, Q, N, T> {
    type Keyed = KeyedDryIceCodec<K, S, Q, N, T>;
    fn attach(self) -> Self::Keyed {
        self.with_record_key()
    }
}

impl<K: dryice::RecordKey, S, Q, N> AttachKey<K> for PairCodec<DryIceCodec<S, Q, N>> {
    type Keyed = PairCodec<KeyedDryIceCodec<K, S, Q, N>>;
    fn attach(self) -> Self::Keyed {
        self.with_record_key()
    }
}

impl<K: dryice::RecordKey> AttachKey<K> for OrphanPairCodec<DryIceCodec> {
    type Keyed = OrphanPairCodec<KeyedDryIceCodec<K>>;
    fn attach(self) -> Self::Keyed {
        self.with_record_key()
    }
}

type Run<O, C> = <C as AttachKey<<O as KeyedOrder>::StoredKey>>::Keyed;

impl<O, C, D, CS> Selected<O, C, ItemLimit, D, CS, OwnedStorage, CoreKeyed>
where
    C: AttachKey<O::StoredKey>,
    O: KeyedOrder
        + CompatibleWith<C>
        + DeriveKey<KeyedOwned<Run<O, C>>>
        + Compare<KeyedOwned<Run<O, C>>>
        + Compare<KeyedDecoded<Run<O, C>>>,
    O::StoredKey: dryice::RecordKey,
    Run<O, C>: KeyedCodec<Key = O::StoredKey>
        + EncodeKeyedRun<KeyedOwned<Run<O, C>>>
        + EncodeKeyedRun<KeyedDecoded<Run<O, C>>>,
    KeyedCursor<Run<O, C>>: TakeOwned,
    D: AdjacentDeduplicator<KeyedOwned<Run<O, C>>>,
    for<'a> CS: ChunkSorter<
            KeyedEntry<usize, O::StoredKey>,
            KeyedEntryCompare<'a, KeyedOwned<Run<O, C>>, O>,
        >,
{
    /// Build the configured sorter.
    pub fn build(self) -> OwnedKeyedSorter<O, Run<O, C>, D, CS, ItemLimit> {
        let configured = self.core.map_keyed_codec(AttachKey::attach);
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

impl<O, C, D, CS> Selected<O, C, ByteLimit, D, CS, OwnedStorage, CoreKeyed>
where
    C: AttachKey<O::StoredKey>,
    O: KeyedOrder
        + EstimateKeyMemory<KeyedOwned<Run<O, C>>>
        + CompatibleWith<C>
        + DeriveKey<KeyedOwned<Run<O, C>>>
        + Compare<KeyedOwned<Run<O, C>>>
        + Compare<KeyedDecoded<Run<O, C>>>,
    O::StoredKey: dryice::RecordKey,
    Run<O, C>: KeyedCodec<Key = O::StoredKey>
        + EncodeKeyedRun<KeyedOwned<Run<O, C>>>
        + EncodeKeyedRun<KeyedDecoded<Run<O, C>>>,
    KeyedCursor<Run<O, C>>: TakeOwned,
    KeyedOwned<Run<O, C>>: GetSize,
    D: AdjacentDeduplicator<KeyedOwned<Run<O, C>>>,
    for<'a> CS: ChunkSorter<
            KeyedEntry<usize, O::StoredKey>,
            KeyedEntryCompare<'a, KeyedOwned<Run<O, C>>, O>,
        > + EstimateSortMemory<KeyedEntry<usize, O::StoredKey>>,
{
    /// Build the configured sorter.
    pub fn build(self) -> OwnedKeyedSorter<O, Run<O, C>, D, CS, ByteLimit> {
        let configured = self.core.map_keyed_codec(AttachKey::attach);
        configured.build()
    }
}

/// Select a view without requiring owned output from a custom unkeyed codec.
pub trait ArenaState<D> {
    type Framing;
    type State;
}

impl<D, C: for<'v> EncodeRun<SeqRecordView<'v>>> ArenaState<D> for C {
    type Framing = ();
    type State = Unchecked;
}

impl<S, Q, N, D> ArenaState<D> for DryIceCodec<S, Q, N, HasQuality> {
    type Framing = ();
    type State = HasQuality;
}

impl<S, Q, N, D> ArenaState<D> for DryIceCodec<S, Q, N, NoQuality> {
    type Framing = ();
    type State = NoQuality;
}

impl<S, Q, N, D> ArenaState<D> for PairCodec<DryIceCodec<S, Q, N>>
where
    D: AdjacentDeduplicator<ReadPair<SeqRecord>>,
{
    type State = Unchecked;
    type Framing = ReadPair<()>;
}

impl<D> ArenaState<D> for OrphanPairCodec<DryIceCodec>
where
    D: AdjacentDeduplicator<ReadPair<SeqRecord, Option<SeqRecord>>>,
{
    type State = Unchecked;
    type Framing = ReadPair<(), Option<()>>;
}

/// Add admission only to a checked window. The Core constructor clears the storage.
pub trait Admission<D>: Sized {
    type Output<B>;
    fn configure<C, B>(self, core: C, build: fn(C, Self) -> B) -> Self::Output<B>;
}
impl<D, P, H> Admission<D> for WindowBuffer<Window<Unchecked, P>, H> {
    type Output<B> = B;
    fn configure<C, B>(self, core: C, build: fn(C, Self) -> B) -> B {
        build(core, self)
    }
}
impl<T: checked::State, D: AdjacentDeduplicator<SeqRecord<T>>, H> Admission<D>
    for WindowBuffer<Window<T>, H>
{
    type Output<B> = Checked<B>;
    fn configure<C, B>(self, core: C, build: fn(C, Self) -> B) -> Checked<B> {
        let sorter = build(core, self);
        Checked(sorter)
    }
}

impl<A, O, C, D, CS, T: 'static, P: 'static> Selected<O, C, ItemLimit, D, CS, Arena<A>, Unkeyed>
where
    C: Codec
        + ArenaState<D, State = T, Framing = P>
        + EncodeRun<Decoded<C>>
        + for<'v> EncodeRun<View<'v, T, P>>,
    O: CompatibleWith<C> + Compare<Decoded<C>> + for<'v> Compare<View<'v, T, P>>,
    for<'v> CS: ChunkSorter<View<'v, T, P>, O>,
    for<'v> &'v mut Window<T, P>: ChunkBuffer,
    Arena<A>: Storage<T, P>,
    Buffer<A, T, P>: Admission<D>,
{
    /// Build with arena storage using the final codec’s record shape.
    #[must_use]
    pub fn build(self) -> ItemWindow<A, T, P, O, C, D, CS, Unkeyed> {
        let window: Buffer<A, T, P> = self.storage.window();
        window.configure(self.core, CoreBuilder::build_with)
    }
}

impl<A, O, C, D, CS, T: 'static, P: 'static> Selected<O, C, ByteLimit, D, CS, Arena<A>, Unkeyed>
where
    C: Codec
        + ArenaState<D, State = T, Framing = P>
        + EncodeRun<Decoded<C>>
        + for<'v> EncodeRun<View<'v, T, P>>,
    O: CompatibleWith<C> + Compare<Decoded<C>> + for<'v> Compare<View<'v, T, P>>,
    for<'v> CS: ChunkSorter<View<'v, T, P>, O> + EstimateSortMemory<View<'v, T, P>>,
    for<'v> &'v mut Window<T, P>: ChunkBuffer,
    Arena<A>: Storage<T, P>,
    Buffer<A, T, P>: Admission<D>,
{
    /// Build with arena storage using the final codec’s record shape.
    #[must_use]
    pub fn build(self) -> MeasuredWindow<A, T, P, O, C, D, CS, Unkeyed> {
        let window: Buffer<A, T, P> = self.storage.window();
        window.configure(self.core, CoreBuilder::build_measured_with)
    }
}

impl<A, O, C, D, CS, T: 'static, P: 'static> Selected<O, C, ItemLimit, D, CS, Arena<A>, CoreKeyed>
where
    C: AttachKey<O::StoredKey> + ArenaState<D, State = T, Framing = P>,
    O::StoredKey: dryice::RecordKey,
    Run<O, C>: KeyedCodec<Key = O::StoredKey>
        + EncodeKeyedRun<KeyedDecoded<Run<O, C>>>
        + for<'v> EncodeKeyedRun<View<'v, T, P>>,
    O: KeyedOrder
        + CompatibleWith<C>
        + Compare<KeyedDecoded<Run<O, C>>>
        + for<'v> Compare<View<'v, T, P>>
        + for<'v> DeriveKey<View<'v, T, P>>,
    for<'v, 'o> CS:
        ChunkSorter<KeyedEntry<usize, O::StoredKey>, KeyedEntryCompare<'o, View<'v, T, P>, O>>,
    for<'v> &'v mut Window<T, P>: ChunkBuffer,
    Arena<A>: Storage<T, P>,
    Buffer<A, T, P>: Admission<D>,
{
    /// Build with arena storage using the final codec’s record shape.
    #[must_use]
    pub fn build(self) -> ItemWindow<A, T, P, O, Run<O, C>, D, CS, CoreKeyed> {
        let core = self.core.map_keyed_codec(AttachKey::attach);
        let window: Buffer<A, T, P> = self.storage.window();
        window.configure(core, CoreBuilder::build_keyed_with)
    }
}

impl<A, O, C, D, CS, T: 'static, P: 'static> Selected<O, C, ByteLimit, D, CS, Arena<A>, CoreKeyed>
where
    C: AttachKey<O::StoredKey> + ArenaState<D, State = T, Framing = P>,
    O::StoredKey: dryice::RecordKey,
    Run<O, C>: KeyedCodec<Key = O::StoredKey>
        + EncodeKeyedRun<KeyedDecoded<Run<O, C>>>
        + for<'v> EncodeKeyedRun<View<'v, T, P>>,
    O: KeyedOrder
        + CompatibleWith<C>
        + Compare<KeyedDecoded<Run<O, C>>>
        + for<'v> Compare<View<'v, T, P>>
        + for<'v> DeriveKey<View<'v, T, P>>,
    for<'v, 'o> CS: ChunkSorter<KeyedEntry<usize, O::StoredKey>, KeyedEntryCompare<'o, View<'v, T, P>, O>>
        + EstimateSortMemory<KeyedEntry<usize, O::StoredKey>>,
    for<'v> &'v mut Window<T, P>: ChunkBuffer,
    Arena<A>: Storage<T, P>,
    Buffer<A, T, P>: Admission<D>,
{
    /// Build with arena storage using the final codec’s record shape.
    #[must_use]
    pub fn build(self) -> MeasuredWindow<A, T, P, O, Run<O, C>, D, CS, CoreKeyed> {
        let core = self.core.map_keyed_codec(AttachKey::attach);
        let window: Buffer<A, T, P> = self.storage.window();
        window.configure(core, CoreBuilder::build_keyed_measured_with)
    }
}

impl<L, D, CS, S, M> Facade<NeedsOrder, NeedsCodec, L, D, CS, S, M> {
    /// Sort single reads by 38-byte packed key, then full sequence bytes.
    pub fn sort_by_sequence(
        self,
    ) -> Selected<SequenceOrder<38>, DryIceCodec, L, D, RadixThenRefine<38>, S, CoreKeyed> {
        let codec = DryIceCodec::new();
        self.codec(codec).sort_by_sequence()
    }

    /// Sort single reads by 38-byte packed key, then full sequence bytes.
    /// Compare quality bytes only when the full sequences tie.
    pub fn sort_by_sequence_and_quality(
        self,
    ) -> Selected<
        ThenQuality<SequenceOrder<38>>,
        DryIceCodec,
        L,
        D,
        RadixThenRefine<38>,
        S,
        CoreKeyed,
    > {
        let codec = DryIceCodec::new();
        self.codec(codec).sort_by_sequence_and_quality()
    }

    /// Alias for [`Self::sort_by_sequence`].
    pub fn sort_by_illumina(
        self,
    ) -> Selected<SequenceOrder<38>, DryIceCodec, L, D, RadixThenRefine<38>, S, CoreKeyed> {
        self.sort_by_sequence()
    }

    /// Alias for [`Self::sort_by_sequence_and_quality`].
    /// Compare quality bytes only when the full sequences tie.
    pub fn sort_by_illumina_and_quality(
        self,
    ) -> Selected<
        ThenQuality<SequenceOrder<38>>,
        DryIceCodec,
        L,
        D,
        RadixThenRefine<38>,
        S,
        CoreKeyed,
    > {
        self.sort_by_sequence_and_quality()
    }

    /// Sort single reads by 64-byte packed key, then full sequence bytes.
    pub fn sort_by_paired_end(
        self,
    ) -> Selected<SequenceOrder<64>, DryIceCodec, L, D, RadixThenRefine<64>, S, CoreKeyed> {
        let codec = DryIceCodec::new();
        self.codec(codec).sort_by_paired_end()
    }

    /// Sort single reads by 64-byte packed key, then full sequence bytes.
    /// Compare quality bytes only when the full sequences tie.
    pub fn sort_by_paired_end_and_quality(
        self,
    ) -> Selected<
        ThenQuality<SequenceOrder<64>>,
        DryIceCodec,
        L,
        D,
        RadixThenRefine<64>,
        S,
        CoreKeyed,
    > {
        let codec = DryIceCodec::new();
        self.codec(codec).sort_by_paired_end_and_quality()
    }

    /// Sort single reads by 128-byte packed key, then full sequence bytes.
    pub fn sort_by_long_read(
        self,
    ) -> Selected<SequenceOrder<128>, DryIceCodec, L, D, RadixThenRefine<128>, S, CoreKeyed> {
        let codec = DryIceCodec::new();
        self.codec(codec).sort_by_long_read()
    }

    /// Sort single reads by 128-byte packed key, then full sequence bytes.
    /// Compare quality bytes only when the full sequences tie.
    pub fn sort_by_long_read_and_quality(
        self,
    ) -> Selected<
        ThenQuality<SequenceOrder<128>>,
        DryIceCodec,
        L,
        D,
        RadixThenRefine<128>,
        S,
        CoreKeyed,
    > {
        let codec = DryIceCodec::new();
        self.codec(codec).sort_by_long_read_and_quality()
    }

    /// Sort by exact sequence bytes using sequential chunks.
    pub fn sort_by_exact_sequence(
        self,
    ) -> Selected<UnkeyedSequenceOrder, DryIceCodec, L, D, Sequential, S, Unkeyed> {
        let codec = DryIceCodec::new();
        self.codec(codec).sort_by_exact_sequence()
    }

    /// Sort by exact sequence bytes using sequential chunks.
    /// Compare quality bytes only when the full sequences tie.
    pub fn sort_by_exact_sequence_and_quality(
        self,
    ) -> Selected<ThenQuality<UnkeyedSequenceOrder>, DryIceCodec, L, D, Sequential, S, Unkeyed>
    {
        let codec = DryIceCodec::new();
        self.codec(codec).sort_by_exact_sequence_and_quality()
    }

    /// Sort single reads by name, retaining the selected chunk algorithm.
    pub fn sort_by_name(self) -> Selected<NameOrder, DryIceCodec, L, D, CS, S, CoreKeyed> {
        let codec = DryIceCodec::new();
        self.codec(codec).sort_by_name()
    }
    /// Sort single reads by length, retaining the selected chunk algorithm.
    pub fn sort_by_length(self) -> Selected<LengthOrder, DryIceCodec, L, D, CS, S, CoreKeyed> {
        let codec = DryIceCodec::new();
        self.codec(codec).sort_by_length()
    }
    /// Sort pairs using 38-byte packed keys and sequential chunks.
    pub fn sort_by_illumina_pairs(
        self,
    ) -> Selected<PairSequenceOrder<38>, PairCodec<DryIceCodec>, L, D, Sequential, S, CoreKeyed>
    {
        let codec = DryIceCodec::new().pairs();
        self.codec(codec).sort_by_illumina_pairs()
    }
    /// Sort pairs by exact fields using sequential chunks.
    pub fn sort_by_pair_sequence_exact(
        self,
    ) -> Selected<PairSequenceExactOrder, PairCodec<DryIceCodec>, L, D, Sequential, S, Unkeyed>
    {
        let codec = DryIceCodec::new().pairs();
        self.codec(codec).sort_by_pair_sequence_exact()
    }
    /// Sort pairs by name, retaining the selected chunk algorithm.
    pub fn sort_by_pair_name(
        self,
    ) -> Selected<PairNameOrder, PairCodec<DryIceCodec>, L, D, CS, S, Unkeyed> {
        let codec = DryIceCodec::new().pairs();
        self.codec(codec).sort_by_pair_name()
    }
}

impl<C, L, D, CS, S, M> Facade<NeedsOrder, HasCodec<C>, L, D, CS, S, M> {
    /// Sort single reads by 38-byte packed key, then full sequence bytes.
    pub fn sort_by_sequence(
        self,
    ) -> Selected<SequenceOrder<38>, C, L, D, RadixThenRefine<38>, S, CoreKeyed> {
        let selected = self.sort_by(ILLUMINA_ORDER);
        selected.chunk_sort(RadixThenRefine)
    }

    /// Sort single reads by 38-byte packed key, then full sequence bytes.
    /// Compare quality bytes only when the full sequences tie.
    pub fn sort_by_sequence_and_quality(
        self,
    ) -> Selected<ThenQuality<SequenceOrder<38>>, C, L, D, RadixThenRefine<38>, S, CoreKeyed> {
        let selected = self.sort_by(ILLUMINA_ORDER.then_by_quality());
        selected.chunk_sort(RadixThenRefine)
    }

    /// Alias for [`Self::sort_by_sequence`].
    pub fn sort_by_illumina(
        self,
    ) -> Selected<SequenceOrder<38>, C, L, D, RadixThenRefine<38>, S, CoreKeyed> {
        self.sort_by_sequence()
    }

    /// Alias for [`Self::sort_by_sequence_and_quality`].
    /// Compare quality bytes only when the full sequences tie.
    pub fn sort_by_illumina_and_quality(
        self,
    ) -> Selected<ThenQuality<SequenceOrder<38>>, C, L, D, RadixThenRefine<38>, S, CoreKeyed> {
        self.sort_by_sequence_and_quality()
    }

    /// Sort single reads by 64-byte packed key, then full sequence bytes.
    pub fn sort_by_paired_end(
        self,
    ) -> Selected<SequenceOrder<64>, C, L, D, RadixThenRefine<64>, S, CoreKeyed> {
        let selected = self.sort_by(PAIRED_END_ORDER);
        selected.chunk_sort(RadixThenRefine)
    }

    /// Sort single reads by 64-byte packed key, then full sequence bytes.
    /// Compare quality bytes only when the full sequences tie.
    pub fn sort_by_paired_end_and_quality(
        self,
    ) -> Selected<ThenQuality<SequenceOrder<64>>, C, L, D, RadixThenRefine<64>, S, CoreKeyed> {
        let selected = self.sort_by(PAIRED_END_ORDER.then_by_quality());
        selected.chunk_sort(RadixThenRefine)
    }

    /// Sort single reads by 128-byte packed key, then full sequence bytes.
    pub fn sort_by_long_read(
        self,
    ) -> Selected<SequenceOrder<128>, C, L, D, RadixThenRefine<128>, S, CoreKeyed> {
        let selected = self.sort_by(LONG_READ_ORDER);
        selected.chunk_sort(RadixThenRefine)
    }

    /// Sort single reads by 128-byte packed key, then full sequence bytes.
    /// Compare quality bytes only when the full sequences tie.
    pub fn sort_by_long_read_and_quality(
        self,
    ) -> Selected<ThenQuality<SequenceOrder<128>>, C, L, D, RadixThenRefine<128>, S, CoreKeyed>
    {
        let selected = self.sort_by(LONG_READ_ORDER.then_by_quality());
        selected.chunk_sort(RadixThenRefine)
    }

    /// Sort by exact sequence bytes using sequential chunks.
    pub fn sort_by_exact_sequence(
        self,
    ) -> Selected<UnkeyedSequenceOrder, C, L, D, Sequential, S, Unkeyed> {
        let selected = self.sort_by_unkeyed(UnkeyedSequenceOrder);
        selected.chunk_sort(Sequential)
    }

    /// Sort by exact sequence bytes using sequential chunks.
    /// Compare quality bytes only when the full sequences tie.
    pub fn sort_by_exact_sequence_and_quality(
        self,
    ) -> Selected<ThenQuality<UnkeyedSequenceOrder>, C, L, D, Sequential, S, Unkeyed> {
        let selected = self.sort_by_unkeyed(UnkeyedSequenceOrder.then_by_quality());
        selected.chunk_sort(Sequential)
    }

    /// Sort single reads by name, retaining the selected chunk algorithm.
    pub fn sort_by_name(self) -> Selected<NameOrder, C, L, D, CS, S, CoreKeyed> {
        self.sort_by(NAME_ORDER)
    }
    /// Sort single reads by length, retaining the selected chunk algorithm.
    pub fn sort_by_length(self) -> Selected<LengthOrder, C, L, D, CS, S, CoreKeyed> {
        self.sort_by(LENGTH_ORDER)
    }
    /// Sort pairs using 38-byte packed keys and sequential chunks.
    pub fn sort_by_illumina_pairs(
        self,
    ) -> Selected<PairSequenceOrder<38>, C, L, D, Sequential, S, CoreKeyed> {
        self.sort_by(ILLUMINA_PAIR_ORDER).chunk_sort(Sequential)
    }
    /// Sort pairs by exact fields using sequential chunks.
    pub fn sort_by_pair_sequence_exact(
        self,
    ) -> Selected<PairSequenceExactOrder, C, L, D, Sequential, S, Unkeyed> {
        self.sort_by_unkeyed(PAIR_SEQUENCE_EXACT_ORDER)
            .chunk_sort(Sequential)
    }
    /// Sort pairs by name, retaining the selected chunk algorithm.
    pub fn sort_by_pair_name(self) -> Selected<PairNameOrder, C, L, D, CS, S, Unkeyed> {
        self.sort_by_unkeyed(PAIR_NAME_ORDER)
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
    /// use spillover_bio::Builder;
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
    /// Select an adjacent deduplication algorithm for the output records.
    #[must_use]
    pub fn dedup<Next>(self, algorithm: Next) -> Facade<O, C, L, Next, CS, S, M> {
        Builder {
            core: self.core.dedup(algorithm),
            storage: self.storage,
            mode: PhantomData,
        }
    }
    /// Deduplicate adjacent single records by name.
    pub fn dedup_by_name(self) -> Facade<O, C, L, FieldDedup, CS, S, M> {
        self.dedup(FieldDedup::by_name())
    }
    /// Deduplicate adjacent single reads by sequence.
    pub fn dedup_by_sequence(self) -> Facade<O, C, L, FieldDedup, CS, S, M> {
        self.dedup(FieldDedup::by_sequence())
    }
    /// Deduplicate adjacent single reads by sequence and quality.
    pub fn dedup_by_sequence_and_quality(self) -> Facade<O, C, L, RecordDedup, CS, S, M> {
        self.dedup(RecordDedup::by_sequence_and_quality())
    }
}
impl Default for Builder {
    fn default() -> Self {
        Self::new()
    }
}

type CheckedOutput<M, D> = Sorted<Deduplicated<M, D>>;
type SpillFailure = PushError<BufferError, MergeError<DryIceError>>;

/// A checked admission boundary around a configured Core sorter.
///
/// ```
/// use spillover_bio::{AdmitRecord, Builder, DryIceCodec, SeqRecordArena, SeqRecordView, ValidationError};
///
/// struct Row<'a> { header: &'a [u8], bases: &'a [u8] }
///
/// impl AdmitRecord for Row<'_> {
///     type Error = ValidationError;
///     fn admission_fields(&self) -> SeqRecordView<'_> {
///         SeqRecordView::from_sequence(self.header, self.bases)
///     }
/// }
///
/// let mut arena = SeqRecordArena::new();
/// let codec = DryIceCodec::new().fasta();
/// let mut sorter = Builder::new()
///     .sort_by_length()
///     .codec(codec)
///     .arena(&mut arena)
///     .measured_budget(8 << 20)
///     .build();
///
/// let row = Row { header: b"protein description", bases: b"mKw*" };
/// sorter.push(&row)?;
/// let checked = SeqRecordView::from_sequence(b"short", b"Ac").try_into_fasta()?;
/// sorter.push_checked(checked)?;
/// let mut output = sorter.finish()?;
/// let first = output.next().ok_or("missing row")??;
/// assert_eq!(first.name(), b"short");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct Checked<T>(pub(super) T);

/// Admission can fail on input-specific checks, storage, or spill.
#[derive(Debug)]
pub enum AdmissionError<E, C = SpillFailure> {
    /// The application rejected the captured fields.
    Validation(E),
    /// The sorter failed to stage or spill the accepted record.
    Core(C),
}
impl<E: std::fmt::Display, C: std::fmt::Display> std::fmt::Display for AdmissionError<E, C> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Validation(error) => write!(formatter, "record rejected: {error}"),
            Self::Core(error) => std::fmt::Display::fmt(error, formatter),
        }
    }
}
impl<E: std::error::Error + 'static, C: std::error::Error + 'static> std::error::Error
    for AdmissionError<E, C>
{
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Validation(error) => Some(error),
            Self::Core(error) => Some(error),
        }
    }
}

macro_rules! checked_methods {
    ($merge:ty) => {
        /// Capture and admit one input before estimating or staging.
        ///
        /// # Errors
        /// Validation, storage and preflush errors leave the new row unstaged.
        /// A postflush error leaves it staged; do not push it again.
        pub fn push<R: checked::AdmitAs<T> + ?Sized>(
            &mut self,
            input: &R,
        ) -> Result<(), AdmissionError<R::Error>> {
            let snapshot = input.admit().map_err(AdmissionError::Validation)?;
            self.push_checked(snapshot).map_err(AdmissionError::Core)
        }

        /// Stage an already admitted record in the matching state.
        ///
        /// # Errors
        /// Storage and preflush errors leave the row unstaged. A postflush
        /// error leaves it staged; do not push it again.
        pub fn push_checked(&mut self, snapshot: SeqRecordView<'_, T>) -> Result<(), SpillFailure> {
            self.0.push(&snapshot)
        }

        /// Stream the merged output with both borrowed and owned traversal.
        ///
        /// # Errors
        /// Returns any failure to finish spilling or merge runs.
        pub fn finish(self) -> Result<CheckedOutput<$merge, D>, MergeError<DryIceError>> {
            self.0.finish()
        }
    };
}

impl<O, C, D, CS, T: checked::State, H: BorrowMut<Window<T>>>
    Checked<UnkeyedArena<O, C, D, CS, WindowBuffer<Window<T>, H>>>
where
    C: Codec<Error = DryIceError> + EncodeRun<Decoded<C>> + for<'v> EncodeRun<SeqRecordView<'v, T>>,
    O: Compare<Decoded<C>> + for<'v> Compare<SeqRecordView<'v, T>>,
    for<'v> CS: ChunkSorter<SeqRecordView<'v, T>, O>,
{
    checked_methods!(RunMerge<C, O>);
}

impl<O, C, D, CS, T: checked::State, H: BorrowMut<Window<T>>>
    Checked<KeyedArena<O, C, D, CS, WindowBuffer<Window<T>, H>>>
where
    C: KeyedCodec<Key = O::StoredKey, Error = DryIceError>
        + EncodeKeyedRun<KeyedDecoded<C>>
        + for<'v> EncodeKeyedRun<SeqRecordView<'v, T>>,
    O: KeyedOrder
        + Compare<KeyedDecoded<C>>
        + for<'v> Compare<SeqRecordView<'v, T>>
        + for<'v> DeriveKey<SeqRecordView<'v, T>>,
    for<'v, 'o> CS: ChunkSorter<KeyedEntry<usize, O::StoredKey>, KeyedEntryCompare<'o, SeqRecordView<'v, T>, O>>,
{
    checked_methods!(KeyedRunMerge<C, O, (), CoreKeyed>);
}

impl<O, C, D, CS, T: checked::State, H: BorrowMut<Window<T>>>
    Checked<UnkeyedArena<O, C, D, CS, MeasuredBuffer<Window<T>, H>>>
where
    C: Codec<Error = DryIceError> + EncodeRun<Decoded<C>> + for<'v> EncodeRun<SeqRecordView<'v, T>>,
    O: Compare<Decoded<C>> + for<'v> Compare<SeqRecordView<'v, T>>,
    for<'v> CS: ChunkSorter<SeqRecordView<'v, T>, O> + EstimateSortMemory<SeqRecordView<'v, T>>,
{
    checked_methods!(RunMerge<C, O>);
}

impl<O, C, D, CS, T: checked::State, H: BorrowMut<Window<T>>>
    Checked<KeyedArena<O, C, D, CS, MeasuredBuffer<Window<T>, H>>>
where
    C: KeyedCodec<Key = O::StoredKey, Error = DryIceError>
        + EncodeKeyedRun<KeyedDecoded<C>>
        + for<'v> EncodeKeyedRun<SeqRecordView<'v, T>>,
    O: KeyedOrder
        + Compare<KeyedDecoded<C>>
        + for<'v> Compare<SeqRecordView<'v, T>>
        + for<'v> DeriveKey<SeqRecordView<'v, T>>
        + for<'v> EstimateKeyMemory<SeqRecordView<'v, T>>,
    for<'v, 'o> CS: ChunkSorter<KeyedEntry<usize, O::StoredKey>, KeyedEntryCompare<'o, SeqRecordView<'v, T>, O>>
        + EstimateSortMemory<KeyedEntry<usize, O::StoredKey>>,
{
    checked_methods!(KeyedRunMerge<C, O, (), CoreKeyed>);
}
