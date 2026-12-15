//! Orders for whole read pairs.

use std::cmp::Ordering;

use spillover::{
    compare::Compare,
    key::{DeriveKey, EstimateKeyMemory, KeyMemory, KeyedOrder},
};

use super::{ThenName, ThenQuality};
use crate::{
    key::PackedSequenceKey,
    record::{QualityPart, ReadPair, SeqRecordParts},
};

/// Compare complete first and second sequences.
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

/// Compare both sequences, allowing a missing mate.
///
/// Missing second-read fields compare before present fields within the existing
/// field-major order. Complete pairs stay intact; a lone R2 is normalized by
/// [`ReadPair::from_optional_mates`] before sorting.
#[derive(Debug, Clone, Copy, Default)]
pub struct OrphanPairSequenceExactOrder;

/// Compare a packed first-read key, then the complete optional-pair exact order.
#[derive(Debug, Clone, Copy, Default)]
pub struct OrphanPairSequenceOrder<const N: usize>;

/// Compare both read names, allowing a missing second read.
#[derive(Debug, Clone, Copy, Default)]
pub struct OrphanPairNameOrder;

/// Compare both quality strings, allowing a missing second read.
#[derive(Debug, Clone, Copy, Default)]
pub struct OrphanPairQualityOrder;

/// Compare both sequence lengths, allowing a missing second read.
#[derive(Debug, Clone, Copy, Default)]
pub struct OrphanPairLengthsOrder;

/// Optional-pair sequence order with a 38-byte first-read key.
pub const ILLUMINA_ORPHAN_PAIR_ORDER: OrphanPairSequenceOrder<38> = OrphanPairSequenceOrder;
/// Optional-pair sequence order with a 64-byte first-read key.
pub const ILLUMINA_250_ORPHAN_PAIR_ORDER: OrphanPairSequenceOrder<64> = OrphanPairSequenceOrder;
/// Exact optional-pair sequence order.
pub const ORPHAN_PAIR_SEQUENCE_EXACT_ORDER: OrphanPairSequenceExactOrder =
    OrphanPairSequenceExactOrder;
/// Optional-pair name order.
pub const ORPHAN_PAIR_NAME_ORDER: OrphanPairNameOrder = OrphanPairNameOrder;
/// Optional-pair quality order.
pub const ORPHAN_PAIR_QUALITY_ORDER: OrphanPairQualityOrder = OrphanPairQualityOrder;
/// Optional-pair length order.
pub const ORPHAN_PAIR_LENGTHS_ORDER: OrphanPairLengthsOrder = OrphanPairLengthsOrder;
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
        let left_fields = (left.r1().sequence(), left.r2().sequence());
        let right_fields = (right.r1().sequence(), right.r2().sequence());
        left_fields.cmp(&right_fields)
    }
}

impl<O: Compare<ReadPair<R>>, R: QualityPart> Compare<ReadPair<R>> for ThenQuality<O> {
    fn compare(&self, left: &ReadPair<R>, right: &ReadPair<R>) -> Ordering {
        self.0
            .compare(left, right)
            .then_with(|| PAIR_QUALITY_ORDER.compare(left, right))
    }
}

impl<O: Compare<ReadPair<R>>, R: SeqRecordParts> Compare<ReadPair<R>> for ThenName<O> {
    fn compare(&self, left: &ReadPair<R>, right: &ReadPair<R>) -> Ordering {
        self.0
            .compare(left, right)
            .then_with(|| PAIR_NAME_ORDER.compare(left, right))
    }
}

impl PairSequenceExactOrder {
    /// Compare both qualities after both sequences tie.
    #[must_use]
    pub const fn then_by_quality(self) -> ThenQuality<Self> {
        ThenQuality(self)
    }
}

impl<const N: usize> PairSequenceOrder<N> {
    /// Compare both qualities after both sequences tie.
    #[must_use]
    pub const fn then_by_quality(self) -> ThenQuality<Self> {
        ThenQuality(self)
    }
}

impl<R: SeqRecordParts> Compare<ReadPair<R>> for PairNameOrder {
    fn compare(&self, left: &ReadPair<R>, right: &ReadPair<R>) -> Ordering {
        let left_names = (left.r1().name(), left.r2().name());
        let right_names = (right.r1().name(), right.r2().name());
        left_names.cmp(&right_names)
    }
}

impl<R: QualityPart> Compare<ReadPair<R>> for PairQualityOrder {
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

impl<R: SeqRecordParts> Compare<ReadPair<R, Option<R>>> for OrphanPairSequenceExactOrder {
    fn compare(&self, left: &ReadPair<R, Option<R>>, right: &ReadPair<R, Option<R>>) -> Ordering {
        let left_fields = (
            left.r1().sequence(),
            left.r2().as_ref().map(SeqRecordParts::sequence),
        );
        let right_fields = (
            right.r1().sequence(),
            right.r2().as_ref().map(SeqRecordParts::sequence),
        );
        left_fields.cmp(&right_fields)
    }
}

impl<O: Compare<ReadPair<R, Option<R>>>, R: QualityPart> Compare<ReadPair<R, Option<R>>>
    for ThenQuality<O>
{
    fn compare(&self, left: &ReadPair<R, Option<R>>, right: &ReadPair<R, Option<R>>) -> Ordering {
        self.0
            .compare(left, right)
            .then_with(|| ORPHAN_PAIR_QUALITY_ORDER.compare(left, right))
    }
}

impl<O: Compare<ReadPair<R, Option<R>>>, R: SeqRecordParts> Compare<ReadPair<R, Option<R>>>
    for ThenName<O>
{
    fn compare(&self, left: &ReadPair<R, Option<R>>, right: &ReadPair<R, Option<R>>) -> Ordering {
        self.0
            .compare(left, right)
            .then_with(|| ORPHAN_PAIR_NAME_ORDER.compare(left, right))
    }
}

impl OrphanPairSequenceExactOrder {
    /// Compare both qualities after both sequences tie.
    #[must_use]
    pub const fn then_by_quality(self) -> ThenQuality<Self> {
        ThenQuality(self)
    }
}

impl<const N: usize> OrphanPairSequenceOrder<N> {
    /// Compare both qualities after both sequences tie.
    #[must_use]
    pub const fn then_by_quality(self) -> ThenQuality<Self> {
        ThenQuality(self)
    }
}

impl<R: SeqRecordParts> Compare<ReadPair<R, Option<R>>> for OrphanPairNameOrder {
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

impl<R: QualityPart> Compare<ReadPair<R, Option<R>>> for OrphanPairQualityOrder {
    fn compare(&self, left: &ReadPair<R, Option<R>>, right: &ReadPair<R, Option<R>>) -> Ordering {
        let left_fields = (
            left.r1().quality(),
            left.r2().as_ref().map(QualityPart::quality),
        );
        let right_fields = (
            right.r1().quality(),
            right.r2().as_ref().map(QualityPart::quality),
        );
        left_fields.cmp(&right_fields)
    }
}

impl<R: SeqRecordParts> Compare<ReadPair<R, Option<R>>> for OrphanPairLengthsOrder {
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

impl<const N: usize> KeyedOrder for OrphanPairSequenceOrder<N> {
    type StoredKey = PackedSequenceKey<N>;

    fn compare_keys(&self, left: &Self::StoredKey, right: &Self::StoredKey) -> Ordering {
        left.cmp(right)
    }
}

impl<const N: usize, R: SeqRecordParts> DeriveKey<ReadPair<R, Option<R>>>
    for OrphanPairSequenceOrder<N>
{
    fn derive_key(&self, unit: &ReadPair<R, Option<R>>) -> Self::StoredKey {
        let sequence = unit.r1().sequence();
        PackedSequenceKey::from_sequence(sequence)
    }
}

impl<const N: usize, R: SeqRecordParts> Compare<ReadPair<R, Option<R>>>
    for OrphanPairSequenceOrder<N>
{
    fn compare(&self, left: &ReadPair<R, Option<R>>, right: &ReadPair<R, Option<R>>) -> Ordering {
        let left_key = self.derive_key(left);
        let right_key = self.derive_key(right);
        let primary = self.compare_keys(&left_key, &right_key);
        let exact = ORPHAN_PAIR_SEQUENCE_EXACT_ORDER;
        primary.then_with(|| exact.compare(left, right))
    }
}

impl<const N: usize, R: SeqRecordParts> EstimateKeyMemory<ReadPair<R, Option<R>>>
    for OrphanPairSequenceOrder<N>
{
    fn estimate_key_memory(&self, _: &ReadPair<R, Option<R>>) -> KeyMemory {
        KeyMemory::NONE
    }
}
