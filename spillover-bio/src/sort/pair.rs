//! Orders for whole read pairs.

use std::cmp::Ordering;

use spillover::{
    compare::Compare,
    key::{DeriveKey, EstimateKeyMemory, KeyMemory, KeyedOrder},
};

use crate::{
    key::PackedSequenceKey,
    record::{ReadPair, SeqRecordParts},
};

/// Compare both sequences, both qualities, then both full names.
#[derive(Debug, Clone, Copy, Default)]
pub struct PairSequenceExactOrder;

/// Compare a packed R1 sequence key, then the complete exact pair order.
///
/// Packing folds case, maps ambiguous bases, pads and truncates; consequently
/// this order is not necessarily the same as raw-byte sequence ordering.
#[derive(Debug, Clone, Copy, Default)]
pub struct PairSequenceOrder<const N: usize>;

/// Compare R1 and R2 names, without additional tiebreakers.
#[derive(Debug, Clone, Copy, Default)]
pub struct PairNameOrder;

/// Compare R1 and R2 quality bytes, without additional tiebreakers.
#[derive(Debug, Clone, Copy, Default)]
pub struct PairQualityOrder;

/// Compare R1 and R2 sequence lengths, without additional tiebreakers.
#[derive(Debug, Clone, Copy, Default)]
pub struct PairLengthsOrder;

/// An opt-in built-in pair order for pairs and single surviving reads.
///
/// The leading read is compared first within each field; an absent second
/// read sorts before a present one. This is not a global singles-first order.
///
/// Strict sorters reject optional mates.
/// ```compile_fail
/// use spillover_bio::{Builder, ReadPair, SeqRecord};
/// let mut s = Builder::new().sort_by_illumina_pairs().build();
/// s.push(ReadPair::from_optional_mates(Some(SeqRecord::new("r", "A", "!")), None).unwrap()).unwrap();
/// ```
/// The tolerant shape requires a nonoptional leading read.
/// ```compile_fail
/// use spillover_bio::{Builder, ReadPair, SeqRecord, sort::ILLUMINA_PAIR_ORDER};
/// let mut s = Builder::new().sort_by(ILLUMINA_PAIR_ORDER.allow_orphans()).build();
/// s.push(ReadPair::from_mates(None::<SeqRecord>, None)).unwrap();
/// ```
/// Pair units cannot use the single-read arena.
/// ```compile_fail
/// use spillover_bio::{InMemoryBuilder, SeqRecordArena, sort::ILLUMINA_PAIR_ORDER};
/// let mut a = SeqRecordArena::new();
/// let _s = InMemoryBuilder::new().sort_by(ILLUMINA_PAIR_ORDER.allow_orphans()).arena(&mut a).build();
/// ```
/// Pair units cannot use single-read deduplication.
/// ```compile_fail
/// use spillover_bio::{Builder, sort::ILLUMINA_PAIR_ORDER};
/// let _s = Builder::new().sort_by(ILLUMINA_PAIR_ORDER.allow_orphans()).dedup_by_sequence().build();
/// ```
/// Keyed tolerant sorting accepts raw codecs only.
/// ```compile_fail
/// use spillover_bio::{Builder, DryIceCodec, sort::ILLUMINA_PAIR_ORDER};
/// let _s = Builder::new().sort_by(ILLUMINA_PAIR_ORDER.allow_orphans()).codec(DryIceCodec::new().two_bit_exact()).build();
/// ```
/// Unkeyed tolerant sorting accepts raw codecs only.
/// ```compile_fail
/// use spillover_bio::{Builder, DryIceCodec, sort::PAIR_NAME_ORDER};
/// let _s = Builder::new().sort_by_unkeyed(PAIR_NAME_ORDER.allow_orphans()).codec(DryIceCodec::new().two_bit_exact()).build();
/// ```
#[derive(Debug, Clone, Copy)]
pub struct OrphanTolerant<O>(O);

macro_rules! allow_orphans {
    ($($order:ty),+ $(,)?) => {$ (
        impl $order {
            /// Accept nonempty pairs with an optional second read.
            #[must_use]
            pub const fn allow_orphans(self) -> OrphanTolerant<Self> {
                OrphanTolerant(self)
            }
        }
    )+};
}

allow_orphans!(
    PairSequenceExactOrder,
    PairNameOrder,
    PairQualityOrder,
    PairLengthsOrder
);

impl<const N: usize> PairSequenceOrder<N> {
    /// Accept nonempty pairs with an optional second read.
    #[must_use]
    pub const fn allow_orphans(self) -> OrphanTolerant<Self> {
        OrphanTolerant(self)
    }
}

/// Pair sequence order with a 38-byte packed R1 key.
pub const ILLUMINA_PAIR_ORDER: PairSequenceOrder<38> = PairSequenceOrder;
/// Pair sequence order with a 64-byte packed R1 key.
pub const ILLUMINA_250_PAIR_ORDER: PairSequenceOrder<64> = PairSequenceOrder;
/// Exact pair sequence order.
pub const PAIR_SEQUENCE_EXACT_ORDER: PairSequenceExactOrder = PairSequenceExactOrder;
/// Pair name order.
pub const PAIR_NAME_ORDER: PairNameOrder = PairNameOrder;
/// Pair quality order.
pub const PAIR_QUALITY_ORDER: PairQualityOrder = PairQualityOrder;
/// Pair length order.
pub const PAIR_LENGTHS_ORDER: PairLengthsOrder = PairLengthsOrder;

impl<R: SeqRecordParts> Compare<ReadPair<R>> for PairSequenceExactOrder {
    fn compare(&self, left: &ReadPair<R>, right: &ReadPair<R>) -> Ordering {
        let left_fields = (
            left.r1().sequence(),
            left.r2().sequence(),
            left.r1().quality(),
            left.r2().quality(),
            left.r1().name(),
            left.r2().name(),
        );
        let right_fields = (
            right.r1().sequence(),
            right.r2().sequence(),
            right.r1().quality(),
            right.r2().quality(),
            right.r1().name(),
            right.r2().name(),
        );
        left_fields.cmp(&right_fields)
    }
}

impl<R: SeqRecordParts> Compare<ReadPair<R>> for PairNameOrder {
    fn compare(&self, left: &ReadPair<R>, right: &ReadPair<R>) -> Ordering {
        let left_names = (left.r1().name(), left.r2().name());
        let right_names = (right.r1().name(), right.r2().name());
        left_names.cmp(&right_names)
    }
}

impl<R: SeqRecordParts> Compare<ReadPair<R>> for PairQualityOrder {
    fn compare(&self, left: &ReadPair<R>, right: &ReadPair<R>) -> Ordering {
        let left_qualities = (left.r1().quality(), left.r2().quality());
        let right_qualities = (right.r1().quality(), right.r2().quality());
        left_qualities.cmp(&right_qualities)
    }
}

impl<R: SeqRecordParts> Compare<ReadPair<R>> for PairLengthsOrder {
    fn compare(&self, left: &ReadPair<R>, right: &ReadPair<R>) -> Ordering {
        let left_first_length = left.r1().sequence().len();
        let left_second_length = left.r2().sequence().len();
        let right_first_length = right.r1().sequence().len();
        let right_second_length = right.r2().sequence().len();
        let left_lengths = (left_first_length, left_second_length);
        let right_lengths = (right_first_length, right_second_length);
        left_lengths.cmp(&right_lengths)
    }
}

impl<const N: usize> KeyedOrder for PairSequenceOrder<N> {
    type StoredKey = PackedSequenceKey<N>;

    fn compare_keys(&self, left: &Self::StoredKey, right: &Self::StoredKey) -> Ordering {
        left.cmp(right)
    }
}

impl<const N: usize, R: SeqRecordParts> DeriveKey<ReadPair<R>> for PairSequenceOrder<N> {
    fn derive_key(&self, pair: &ReadPair<R>) -> Self::StoredKey {
        PackedSequenceKey::from_sequence(pair.r1().sequence())
    }
}

impl<const N: usize, R: SeqRecordParts> Compare<ReadPair<R>> for PairSequenceOrder<N> {
    fn compare(&self, left: &ReadPair<R>, right: &ReadPair<R>) -> Ordering {
        let left_key = self.derive_key(left);
        let right_key = self.derive_key(right);
        let primary = self.compare_keys(&left_key, &right_key);
        primary.then_with(|| PAIR_SEQUENCE_EXACT_ORDER.compare(left, right))
    }
}

impl<const N: usize, R: SeqRecordParts> EstimateKeyMemory<ReadPair<R>> for PairSequenceOrder<N> {
    fn estimate_key_memory(&self, _: &ReadPair<R>) -> KeyMemory {
        KeyMemory::NONE
    }
}

type ExactFields<'a> = (
    &'a [u8],
    Option<&'a [u8]>,
    &'a [u8],
    Option<&'a [u8]>,
    &'a [u8],
    Option<&'a [u8]>,
);

impl OrphanTolerant<PairSequenceExactOrder> {
    fn fields<R: SeqRecordParts>(unit: &ReadPair<R, Option<R>>) -> ExactFields<'_> {
        let first = unit.r1();
        let second = unit.r2().as_ref();
        let first_sequence = first.sequence();
        let second_sequence = second.map(SeqRecordParts::sequence);
        let first_quality = first.quality();
        let second_quality = second.map(SeqRecordParts::quality);
        let first_name = first.name();
        let second_name = second.map(SeqRecordParts::name);
        (
            first_sequence,
            second_sequence,
            first_quality,
            second_quality,
            first_name,
            second_name,
        )
    }
}

impl<R: SeqRecordParts> Compare<ReadPair<R, Option<R>>> for OrphanTolerant<PairSequenceExactOrder> {
    fn compare(&self, left: &ReadPair<R, Option<R>>, right: &ReadPair<R, Option<R>>) -> Ordering {
        let left_fields = Self::fields(left);
        let right_fields = Self::fields(right);
        left_fields.cmp(&right_fields)
    }
}

impl<R: SeqRecordParts> Compare<ReadPair<R, Option<R>>> for OrphanTolerant<PairNameOrder> {
    fn compare(&self, left: &ReadPair<R, Option<R>>, right: &ReadPair<R, Option<R>>) -> Ordering {
        let left_fields = (
            left.r1().name(),
            left.r2().as_ref().map(SeqRecordParts::name),
        );
        let right_fields = (
            right.r1().name(),
            right.r2().as_ref().map(SeqRecordParts::name),
        );
        left_fields.cmp(&right_fields)
    }
}

impl<R: SeqRecordParts> Compare<ReadPair<R, Option<R>>> for OrphanTolerant<PairQualityOrder> {
    fn compare(&self, left: &ReadPair<R, Option<R>>, right: &ReadPair<R, Option<R>>) -> Ordering {
        let left_fields = (
            left.r1().quality(),
            left.r2().as_ref().map(SeqRecordParts::quality),
        );
        let right_fields = (
            right.r1().quality(),
            right.r2().as_ref().map(SeqRecordParts::quality),
        );
        left_fields.cmp(&right_fields)
    }
}

impl<R: SeqRecordParts> Compare<ReadPair<R, Option<R>>> for OrphanTolerant<PairLengthsOrder> {
    fn compare(&self, left: &ReadPair<R, Option<R>>, right: &ReadPair<R, Option<R>>) -> Ordering {
        let left_fields = (
            left.r1().sequence().len(),
            left.r2().as_ref().map(|record| record.sequence().len()),
        );
        let right_fields = (
            right.r1().sequence().len(),
            right.r2().as_ref().map(|record| record.sequence().len()),
        );
        left_fields.cmp(&right_fields)
    }
}

impl<const N: usize> KeyedOrder for OrphanTolerant<PairSequenceOrder<N>> {
    type StoredKey = PackedSequenceKey<N>;

    fn compare_keys(&self, left: &Self::StoredKey, right: &Self::StoredKey) -> Ordering {
        left.cmp(right)
    }
}

impl<const N: usize, R: SeqRecordParts> DeriveKey<ReadPair<R, Option<R>>>
    for OrphanTolerant<PairSequenceOrder<N>>
{
    fn derive_key(&self, unit: &ReadPair<R, Option<R>>) -> Self::StoredKey {
        let sequence = unit.r1().sequence();
        PackedSequenceKey::from_sequence(sequence)
    }
}

impl<const N: usize, R: SeqRecordParts> Compare<ReadPair<R, Option<R>>>
    for OrphanTolerant<PairSequenceOrder<N>>
{
    fn compare(&self, left: &ReadPair<R, Option<R>>, right: &ReadPair<R, Option<R>>) -> Ordering {
        let left_key = self.derive_key(left);
        let right_key = self.derive_key(right);
        let primary = self.compare_keys(&left_key, &right_key);
        let exact = PAIR_SEQUENCE_EXACT_ORDER.allow_orphans();
        primary.then_with(|| exact.compare(left, right))
    }
}

impl<const N: usize, R: SeqRecordParts> EstimateKeyMemory<ReadPair<R, Option<R>>>
    for OrphanTolerant<PairSequenceOrder<N>>
{
    fn estimate_key_memory(&self, _: &ReadPair<R, Option<R>>) -> KeyMemory {
        KeyMemory::NONE
    }
}
