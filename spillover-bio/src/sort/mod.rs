//! Genomics-specific sort keys, sort orders, and the sorter builder.
//!
//! Sort keys extract the value to sort by from record-shaped values.
//! Sort orders implement core comparison and key-derivation traits;
//! Bio selects merge strategies and compatible codecs and algorithms.
//!
//! Accelerated sequence orders compare packed sequence keys first, then
//! raw sequence bytes. Quality tiebreaking is explicit.
//!
//! The [`Builder`] is the main entry point for creating a sorter.

use std::cmp::Ordering;

use spillover::{
    chunk::ChunkSorter,
    compare::Compare,
    key::{DeriveKey, EstimateKeyMemory, KeyMemory, KeyedOrder, SortKey},
};

use crate::{
    key::PackedSequenceKey,
    radix::RadixThenRefine,
    record::{QualityPart, SeqRecordParts},
};

mod builder;
mod dedup;
pub mod in_memory;
mod pair;
mod sink;
#[cfg(test)]
mod tests;

pub use builder::{AdmissionError, Builder, Checked, CompatibleWith, KeyedArenaSorter};
pub use dedup::{FieldDedup, RecordDedup, SortedRecordStream};
pub use pair::{
    ILLUMINA_250_ORPHAN_PAIR_ORDER, ILLUMINA_250_PAIR_ORDER, ILLUMINA_ORPHAN_PAIR_ORDER,
    ILLUMINA_PAIR_ORDER, ORPHAN_PAIR_LENGTHS_ORDER, ORPHAN_PAIR_NAME_ORDER,
    ORPHAN_PAIR_QUALITY_ORDER, ORPHAN_PAIR_SEQUENCE_EXACT_ORDER, OrphanPairLengthsOrder,
    OrphanPairNameOrder, OrphanPairQualityOrder, OrphanPairSequenceExactOrder,
    OrphanPairSequenceOrder, PAIR_LENGTHS_ORDER, PAIR_NAME_ORDER, PAIR_QUALITY_ORDER,
    PAIR_SEQUENCE_EXACT_ORDER, PairLengthsOrder, PairNameOrder, PairQualityOrder,
    PairSequenceExactOrder, PairSequenceOrder,
};
pub use sink::SeqRecordSink;

/// Sort key that extracts sequence and quality as a tuple.
///
/// The tuple `(&[u8], &[u8])` implements [`Ord`] lexicographically,
/// so sequence is compared first and quality serves as the
/// tiebreaker — no custom comparator needed.
#[derive(Debug, Clone, Copy, Default)]
pub struct SequenceQualityKey;

impl<R: QualityPart> SortKey<R> for SequenceQualityKey {
    type Key<'a>
        = (&'a [u8], &'a [u8])
    where
        R: 'a;

    fn key<'a>(&self, item: &'a R) -> (&'a [u8], &'a [u8]) {
        (item.sequence(), item.quality())
    }
}

/// Sort key that extracts the record name/identifier.
#[derive(Debug, Clone, Copy, Default)]
pub struct NameKey;

impl<R: SeqRecordParts> SortKey<R> for NameKey {
    type Key<'a>
        = &'a [u8]
    where
        R: 'a;

    fn key<'a>(&self, item: &'a R) -> &'a [u8] {
        item.name()
    }
}

/// Sort key that extracts the sequence length as a `u64`.
#[derive(Debug, Clone, Copy, Default)]
pub struct LengthKey;

impl<R: SeqRecordParts> SortKey<R> for LengthKey {
    type Key<'a>
        = u64
    where
        R: 'a;

    fn key(&self, item: &R) -> u64 {
        // Supported targets have at most 64-bit pointers.
        #[allow(clippy::as_conversions, clippy::cast_possible_truncation)]
        let length = item.sequence().len() as u64;
        length
    }
}

/// Compare packed sequence prefixes, then complete sequence bytes.
#[derive(Debug, Clone, Copy)]
pub struct SequenceOrder<const N: usize>;

impl<const N: usize, R: SeqRecordParts + ?Sized> Compare<R> for SequenceOrder<N> {
    fn compare(&self, a: &R, b: &R) -> Ordering {
        let left = self.derive_key(a);
        let right = self.derive_key(b);
        self.compare_keys(&left, &right)
            .then_with(|| UnkeyedSequenceOrder.compare(a, b))
    }
}

impl<const N: usize> SequenceOrder<N> {
    /// Compare quality bytes only when the complete sequences match.
    #[must_use]
    pub const fn then_by_quality(self) -> ThenQuality<Self> {
        ThenQuality(self)
    }

    /// Compare complete sequence bytes without a packed prefix.
    #[must_use]
    pub const fn unkeyed(self) -> UnkeyedSequenceOrder {
        UnkeyedSequenceOrder
    }
}

/// Refine a built-in sequence order by quality. Construct via `then_by_quality()`.
#[derive(Debug, Clone, Copy)]
pub struct ThenQuality<O>(O);

impl<const N: usize> ThenQuality<SequenceOrder<N>> {
    /// Remove the packed prefix while retaining the quality tiebreak.
    #[must_use]
    pub const fn unkeyed(self) -> ThenQuality<UnkeyedSequenceOrder> {
        self.0.unkeyed().then_by_quality()
    }
}

impl<O, R: QualityPart + ?Sized> Compare<R> for ThenQuality<O>
where
    O: Compare<R>,
{
    fn compare(&self, a: &R, b: &R) -> Ordering {
        self.0
            .compare(a, b)
            .then_with(|| a.quality().cmp(b.quality()))
    }
}

/// Refine a quality-aware order by full name bytes.
///
/// Construct via [`ThenQuality::then_by_name`]. This leaves the stored key
/// unchanged, so name comparisons only run after all earlier fields tie.
#[derive(Debug, Clone, Copy)]
pub struct ThenName<O>(O);

impl<O> ThenQuality<O> {
    /// Break remaining ties by name, comparing R1 before R2 for pairs.
    ///
    /// To keep the same first representative across spill and merge plans,
    /// use a codec that preserves every compared field, including full names.
    /// The default codec does. Omitting names or transforming compared bytes
    /// can change the order when a run is decoded.
    #[must_use]
    pub const fn then_by_name(self) -> ThenName<Self> {
        ThenName(self)
    }
}

impl<O: Compare<R>, R: SeqRecordParts + ?Sized> Compare<R> for ThenName<O> {
    fn compare(&self, left: &R, right: &R) -> Ordering {
        self.0
            .compare(left, right)
            .then_with(|| left.name().cmp(right.name()))
    }
}

macro_rules! forward_primary_key {
    ($order:ident) => {
        impl<O: KeyedOrder> KeyedOrder for $order<O> {
            type StoredKey = O::StoredKey;

            fn compare_keys(&self, left: &Self::StoredKey, right: &Self::StoredKey) -> Ordering {
                self.0.compare_keys(left, right)
            }
        }

        impl<R: ?Sized, O: DeriveKey<R>> DeriveKey<R> for $order<O> {
            fn derive_key(&self, item: &R) -> Self::StoredKey {
                self.0.derive_key(item)
            }
        }

        impl<R: ?Sized, O: EstimateKeyMemory<R>> EstimateKeyMemory<R> for $order<O> {
            fn estimate_key_memory(&self, item: &R) -> KeyMemory {
                self.0.estimate_key_memory(item)
            }
        }
    };
}

forward_primary_key!(ThenQuality);
forward_primary_key!(ThenName);

/// Sort by record name, using a 16-byte name prefix as the
/// record key.
#[derive(Debug, Clone, Copy)]
pub struct NameOrder;

impl<R: SeqRecordParts + ?Sized> Compare<R> for NameOrder {
    fn compare(&self, a: &R, b: &R) -> std::cmp::Ordering {
        a.name().cmp(b.name())
    }
}

fn derive_name_key<R: SeqRecordParts + ?Sized>(record: &R) -> dryice::Bytes16Key {
    let mut key = [0u8; 16];
    for (destination, source) in key.iter_mut().zip(record.name()) {
        *destination = *source;
    }
    dryice::Bytes16Key(key)
}

impl NameOrder {
    /// Opt out of record key acceleration.
    #[must_use]
    pub const fn unkeyed(self) -> UnkeyedNameOrder {
        UnkeyedNameOrder
    }
}

/// Sort by sequence length, using an 8-byte big-endian u64
/// as the record key.
///
/// Records with the same sequence length compare equal under this order; their
/// relative order is not specified by `LengthOrder`.
#[derive(Debug, Clone, Copy)]
pub struct LengthOrder;

impl<R: SeqRecordParts + ?Sized> Compare<R> for LengthOrder {
    fn compare(&self, a: &R, b: &R) -> std::cmp::Ordering {
        a.sequence().len().cmp(&b.sequence().len())
    }
}

fn derive_length_key<R: SeqRecordParts + ?Sized>(record: &R) -> dryice::Bytes8Key {
    // Supported targets have at most 64-bit pointers.
    #[allow(clippy::as_conversions, clippy::cast_possible_truncation)]
    let length = record.sequence().len() as u64;
    dryice::Bytes8Key(length.to_be_bytes())
}

impl LengthOrder {
    /// Opt out of record key acceleration.
    #[must_use]
    pub const fn unkeyed(self) -> UnkeyedLengthOrder {
        UnkeyedLengthOrder
    }
}

impl<const N: usize> spillover::key::KeyedOrder for SequenceOrder<N> {
    type StoredKey = PackedSequenceKey<N>;
    fn compare_keys(&self, left: &Self::StoredKey, right: &Self::StoredKey) -> std::cmp::Ordering {
        left.cmp(right)
    }
}
impl<const N: usize, R: SeqRecordParts + ?Sized> spillover::key::DeriveKey<R> for SequenceOrder<N> {
    fn derive_key(&self, item: &R) -> Self::StoredKey {
        PackedSequenceKey::from_sequence(item.sequence())
    }
}
impl<const N: usize, R: SeqRecordParts + ?Sized> spillover::key::EstimateKeyMemory<R>
    for SequenceOrder<N>
{
    fn estimate_key_memory(&self, _: &R) -> spillover::key::KeyMemory {
        spillover::key::KeyMemory::NONE
    }
}

impl spillover::key::KeyedOrder for NameOrder {
    type StoredKey = dryice::Bytes16Key;
    fn compare_keys(&self, left: &Self::StoredKey, right: &Self::StoredKey) -> std::cmp::Ordering {
        left.cmp(right)
    }
}
impl<R: SeqRecordParts + ?Sized> spillover::key::DeriveKey<R> for NameOrder {
    fn derive_key(&self, item: &R) -> Self::StoredKey {
        derive_name_key(item)
    }
}
impl<R: SeqRecordParts + ?Sized> spillover::key::EstimateKeyMemory<R> for NameOrder {
    fn estimate_key_memory(&self, _: &R) -> spillover::key::KeyMemory {
        spillover::key::KeyMemory::NONE
    }
}

impl spillover::key::KeyedOrder for LengthOrder {
    type StoredKey = dryice::Bytes8Key;
    fn compare_keys(&self, left: &Self::StoredKey, right: &Self::StoredKey) -> std::cmp::Ordering {
        left.cmp(right)
    }
}
impl<R: SeqRecordParts + ?Sized> spillover::key::DeriveKey<R> for LengthOrder {
    fn derive_key(&self, item: &R) -> Self::StoredKey {
        derive_length_key(item)
    }
}
impl<R: SeqRecordParts + ?Sized> spillover::key::EstimateKeyMemory<R> for LengthOrder {
    fn estimate_key_memory(&self, _: &R) -> spillover::key::KeyMemory {
        spillover::key::KeyMemory::NONE
    }
}

// Radix partitioning requires an ascending packed prefix of the same width.
trait AscendingPacked<const N: usize> {}
impl<const N: usize> AscendingPacked<N> for SequenceOrder<N> {}
impl<const N: usize, O: AscendingPacked<N>> AscendingPacked<N> for ThenQuality<O> {}
impl<const N: usize, O: AscendingPacked<N>> AscendingPacked<N> for ThenName<O> {}

impl<const N: usize, R: SeqRecordParts, O> ChunkSorter<R, O> for RadixThenRefine<N>
where
    O: AscendingPacked<N> + Compare<R>,
{
    fn sort(&self, chunk: &mut [R], cmp: &O) {
        Self::sort_impl(chunk, &|left, right| cmp.compare(left, right));
    }
}

impl<'a, const N: usize, I, O>
    ChunkSorter<
        spillover::key::Keyed<usize, PackedSequenceKey<N>>,
        spillover::key::KeyedEntryCompare<'a, I, O>,
    > for RadixThenRefine<N>
where
    O: AscendingPacked<N> + KeyedOrder<StoredKey = PackedSequenceKey<N>> + Compare<I>,
{
    fn sort(
        &self,
        entries: &mut [spillover::key::Keyed<usize, PackedSequenceKey<N>>],
        cmp: &spillover::key::KeyedEntryCompare<'a, I, O>,
    ) {
        crate::radix::sort_entries(entries, 0, &|entry| entry.stored_key(), &|left, right| {
            cmp.compare(left, right)
        });
    }
}

/// Sort by sequence without record key acceleration.
#[derive(Debug, Clone, Copy)]
pub struct UnkeyedSequenceOrder;

impl UnkeyedSequenceOrder {
    /// Compare quality bytes when the sequences match.
    #[must_use]
    pub const fn then_by_quality(self) -> ThenQuality<Self> {
        ThenQuality(self)
    }
}

impl<R: SeqRecordParts + ?Sized> Compare<R> for UnkeyedSequenceOrder {
    fn compare(&self, a: &R, b: &R) -> Ordering {
        a.sequence().cmp(b.sequence())
    }
}

/// Sort by name without record key acceleration.
#[derive(Debug, Clone, Copy)]
pub struct UnkeyedNameOrder;

impl<R: SeqRecordParts + ?Sized> Compare<R> for UnkeyedNameOrder {
    fn compare(&self, a: &R, b: &R) -> std::cmp::Ordering {
        a.name().cmp(b.name())
    }
}

/// Sort by length without record key acceleration.
#[derive(Debug, Clone, Copy)]
pub struct UnkeyedLengthOrder;

impl<R: SeqRecordParts + ?Sized> Compare<R> for UnkeyedLengthOrder {
    fn compare(&self, a: &R, b: &R) -> std::cmp::Ordering {
        a.sequence().len().cmp(&b.sequence().len())
    }
}

/// Reverse any sort order. Flips the comparison direction
/// but keeps the same key pairing and merge strategy.
///
/// ```ignore
/// .sort_by(Reverse(ILLUMINA_ORDER))   // Z→A
/// .sort_by(Reverse(LengthOrder))     // longest first
/// ```
pub use spillover::compare::Reverse;

/// Sequence sort with 38-byte key (152 bases, covers 150bp Illumina).
pub const ILLUMINA_ORDER: SequenceOrder<38> = SequenceOrder;

/// Sequence sort with 64-byte key (256 bases, covers 250bp paired-end).
pub const PAIRED_END_ORDER: SequenceOrder<64> = SequenceOrder;

/// Sequence sort with 128-byte key (512 bases, prefix for long reads).
pub const LONG_READ_ORDER: SequenceOrder<128> = SequenceOrder;

/// Name sort with 16-byte prefix key.
pub const NAME_ORDER: NameOrder = NameOrder;

/// Length sort with 8-byte big-endian key.
pub const LENGTH_ORDER: LengthOrder = LengthOrder;
