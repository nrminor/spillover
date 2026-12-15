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

use crate::{
    key::PackedSequenceKey,
    radix::RadixThenRefine,
    record::{QualityPart, SeqRecordParts, dryice_view},
};
use dryice::{DryIceWriter, NameCodec, QualityCodec, SequenceCodec};
use spillover::{
    chunk::ChunkSorter,
    compare::Compare,
    dedup::AdjacentDeduplicator,
    key::{DeriveKey, EstimateKeyMemory, KeyMemory, KeyedOrder, SortKey},
};
use std::cmp::Ordering;

mod builder;
pub use builder::{AdmissionError, Builder, Checked, CompatibleWith};
pub mod in_memory;
mod pair;
pub use pair::{
    ILLUMINA_250_ORPHAN_PAIR_ORDER, ILLUMINA_250_PAIR_ORDER, ILLUMINA_ORPHAN_PAIR_ORDER,
    ILLUMINA_PAIR_ORDER, ORPHAN_PAIR_LENGTHS_ORDER, ORPHAN_PAIR_NAME_ORDER,
    ORPHAN_PAIR_QUALITY_ORDER, ORPHAN_PAIR_SEQUENCE_EXACT_ORDER, OrphanPairLengthsOrder,
    OrphanPairNameOrder, OrphanPairQualityOrder, OrphanPairSequenceExactOrder,
    OrphanPairSequenceOrder, PAIR_LENGTHS_ORDER, PAIR_NAME_ORDER, PAIR_QUALITY_ORDER,
    PAIR_SEQUENCE_EXACT_ORDER, PairLengthsOrder, PairNameOrder, PairQualityOrder,
    PairSequenceExactOrder, PairSequenceOrder,
};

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

// ── Keyed sort orders ────────────────────────────────────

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

impl<O: KeyedOrder> KeyedOrder for ThenQuality<O> {
    type StoredKey = O::StoredKey;

    fn compare_keys(&self, left: &Self::StoredKey, right: &Self::StoredKey) -> Ordering {
        self.0.compare_keys(left, right)
    }
}

impl<R: ?Sized, O: DeriveKey<R>> DeriveKey<R> for ThenQuality<O> {
    fn derive_key(&self, item: &R) -> Self::StoredKey {
        self.0.derive_key(item)
    }
}

impl<R: ?Sized, O: EstimateKeyMemory<R>> EstimateKeyMemory<R> for ThenQuality<O> {
    fn estimate_key_memory(&self, item: &R) -> KeyMemory {
        self.0.estimate_key_memory(item)
    }
}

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
impl<const N: usize> AscendingPacked<N> for ThenQuality<SequenceOrder<N>> {}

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

// ── Unkeyed sort orders ──────────────────────────────────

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

// ── Reverse wrapper ──────────────────────────────────────

/// Reverse any sort order. Flips the comparison direction
/// but keeps the same key pairing and merge strategy.
///
/// ```ignore
/// .sort_by(Reverse(ILLUMINA_ORDER))   // Z→A
/// .sort_by(Reverse(LengthOrder))     // longest first
/// ```
pub use spillover::compare::Reverse;

// ── Convenience aliases ──────────────────────────────────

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

// ── Builder ──────────────────────────────────────────────

/// Retain just the previous name or sequence for adjacent deduplication.
///
/// Works for both FASTA and FASTQ. Equal records must be contiguous for
/// deduplication to be global. The retained bytes are outside the spill budget.
#[derive(Debug)]
pub struct FieldDedup {
    field: Field,
    previous: Option<Vec<u8>>,
}

#[derive(Debug)]
enum Field {
    Name,
    Sequence,
}

impl FieldDedup {
    /// Compare complete record names.
    #[must_use]
    pub const fn by_name() -> Self {
        Self {
            field: Field::Name,
            previous: None,
        }
    }

    /// Compare sequence bytes without inspecting qualities.
    #[must_use]
    pub const fn by_sequence() -> Self {
        Self {
            field: Field::Sequence,
            previous: None,
        }
    }

    fn selected<'a, R: SeqRecordParts + ?Sized>(&self, record: &'a R) -> &'a [u8] {
        match self.field {
            Field::Name => record.name(),
            Field::Sequence => record.sequence(),
        }
    }
}

impl<R: SeqRecordParts + ?Sized> AdjacentDeduplicator<R> for FieldDedup {
    type Representative = Vec<u8>;

    fn matches(&self, current: &R) -> bool {
        self.previous.as_deref() == Some(self.selected(current))
    }

    fn capture(&self, record: &R) -> Vec<u8> {
        self.selected(record).to_vec()
    }

    fn replace(&mut self, representative: Vec<u8>) {
        self.previous = Some(representative);
    }

    fn update(&mut self, record: &R) {
        let bytes = self.selected(record);
        let previous = self.previous.get_or_insert_with(Vec::new);
        bytes.clone_into(previous);
    }
}

/// Post-merge adjacent deduplication, applied through Core's [`AdjacentDeduplicator`].
///
/// Each enabled mode keeps the first record in a consecutive group of matches.
/// Global deduplication requires an order that makes all matching records
/// contiguous. Owned iteration and borrowed visits share the same history.
/// This stateful algorithm is not `Copy`. Its retained packed record reuses
/// allocated capacity when later accepted records replace it. The retained
/// output history is outside the modeled initial-spill memory budget.
#[derive(Debug)]
pub struct RecordDedup {
    mode: RecordDedupMode,
    previous: Option<RecordRepresentative>,
}

#[derive(Debug)]
enum RecordDedupMode {
    Name,
    Sequence,
    SequenceAndQuality,
}

impl RecordDedup {
    /// Match record names.
    #[must_use]
    pub const fn by_name() -> Self {
        Self {
            mode: RecordDedupMode::Name,
            previous: None,
        }
    }

    /// Match sequence bytes.
    #[must_use]
    pub const fn by_sequence() -> Self {
        Self {
            mode: RecordDedupMode::Sequence,
            previous: None,
        }
    }

    /// Match sequence and quality bytes.
    #[must_use]
    pub const fn by_sequence_and_quality() -> Self {
        Self {
            mode: RecordDedupMode::SequenceAndQuality,
            previous: None,
        }
    }
}

/// The associated representative of [`RecordDedup`], with private packed fields.
///
/// It implements [`SeqRecordParts`] to expose the captured record's fields.
#[derive(Debug, Default)]
pub struct RecordRepresentative {
    bytes: Vec<u8>,
    name_len: usize,
    sequence_len: usize,
}

impl RecordRepresentative {
    fn copy_from<R: QualityPart + ?Sized>(&mut self, record: &R) {
        let name = record.name();
        let sequence = record.sequence();
        let quality = record.quality();
        #[allow(clippy::expect_used)]
        let total_len = name
            .len()
            .checked_add(sequence.len())
            .and_then(|length| length.checked_add(quality.len()))
            .expect("combined record field lengths must fit in usize");

        let additional = total_len.saturating_sub(self.bytes.len());
        self.bytes.reserve(additional);
        self.bytes.clear();
        self.bytes.extend_from_slice(name);
        self.bytes.extend_from_slice(sequence);
        self.bytes.extend_from_slice(quality);
        self.name_len = name.len();
        self.sequence_len = sequence.len();
    }
}

impl SeqRecordParts for RecordRepresentative {
    fn name(&self) -> &[u8] {
        let (name, _) = self.bytes.split_at(self.name_len);
        name
    }

    fn sequence(&self) -> &[u8] {
        let (_, rest) = self.bytes.split_at(self.name_len);
        let (sequence, _) = rest.split_at(self.sequence_len);
        sequence
    }
}
impl QualityPart for RecordRepresentative {
    fn quality(&self) -> &[u8] {
        let (_, rest) = self.bytes.split_at(self.name_len);
        let (_, quality) = rest.split_at(self.sequence_len);
        quality
    }
}

impl<R: QualityPart + ?Sized> AdjacentDeduplicator<R> for RecordDedup {
    type Representative = RecordRepresentative;

    fn matches(&self, current: &R) -> bool {
        self.previous
            .as_ref()
            .is_some_and(|previous| match self.mode {
                RecordDedupMode::Name => previous.has_same_name_as(current),
                RecordDedupMode::Sequence => previous.has_same_sequence_as(current),
                RecordDedupMode::SequenceAndQuality => {
                    previous.has_same_sequence_and_quality_as(current)
                }
            })
    }

    fn capture(&self, record: &R) -> RecordRepresentative {
        let mut representative = RecordRepresentative::default();
        representative.copy_from(record);
        representative
    }

    fn replace(&mut self, representative: RecordRepresentative) {
        self.previous = Some(representative);
    }

    fn update(&mut self, record: &R) {
        let previous = self
            .previous
            .get_or_insert_with(RecordRepresentative::default);
        previous.copy_from(record);
    }
}

/// Finalized stream of sorted sequence records with explicit deduplication.
///
/// `SortedRecordStream` owns the sorted output source after a sorter has
/// been finished. It implements [`Iterator`] for owned materialization, so
/// ordinary `.collect()` callsites continue to work.
/// Core wraps this adapter in [`spillover::Sorted`]. Its borrowed traversal uses
/// the same deduplication history as owned iteration.
/// Default builder output instead uses [`spillover::dedup::NoDedup`] and preserves all records.
pub type SortedRecordStream<I> = spillover::dedup::Deduplicated<I, RecordDedup>;

/// Destination for sequence records produced by a sorted stream.
///
/// Use Core's `output.items().try_for_each(...)` to deliver borrowed records.
/// For writers with an inherent `write_record` method, such as [`DryIceWriter`],
/// call `SeqRecordSink::write_record(&mut writer, record)` to select this adapter.
pub trait SeqRecordSink {
    /// Error returned when the destination fails to write a record.
    type Error: std::error::Error + Send + Sync + 'static;

    /// Write one sequence record to the destination.
    ///
    /// # Errors
    ///
    /// Returns an error if the destination rejects the record or fails while
    /// writing it.
    fn write_record<R: QualityPart + ?Sized>(&mut self, record: &R) -> Result<(), Self::Error>;
}

impl<W, S, Q, N> SeqRecordSink for DryIceWriter<W, S, Q, N, dryice::NoRecordKey>
where
    W: std::io::Write,
    S: SequenceCodec,
    Q: QualityCodec,
    N: NameCodec,
{
    type Error = dryice::DryIceError;

    fn write_record<R: QualityPart + ?Sized>(&mut self, record: &R) -> Result<(), Self::Error> {
        let view = dryice_view(record)?;
        self.write_record(view)
    }
}

#[cfg(test)]
mod tests {
    use std::cmp::Ordering;

    use spillover::compare::{Compare, Natural};
    use spillover::key::SortKey;

    use super::*;
    use crate::{DryIceCodec, SeqRecord, SeqRecordArena};
    use spillover::{
        chunk::Sequential,
        dedup::NoDedup,
        key::{DeriveKey, KeyedOrder},
        sorter::{
            Builder as CoreBuilder, ByteLimit, HasCodec, HasOrder, Keyed as CoreKeyed,
            Unkeyed as CoreUnkeyed,
        },
    };

    fn make_record(name: &[u8], seq: &[u8], qual: &[u8]) -> SeqRecord {
        SeqRecord::new(name, seq, qual)
    }

    #[test]
    fn representative_capture_reads_each_field_once() {
        struct Counted {
            name: std::cell::Cell<usize>,
            sequence: std::cell::Cell<usize>,
            quality: std::cell::Cell<usize>,
        }

        impl SeqRecordParts for Counted {
            fn name(&self) -> &[u8] {
                self.name.set(self.name.get() + 1);
                b"name"
            }

            fn sequence(&self) -> &[u8] {
                self.sequence.set(self.sequence.get() + 1);
                b"AC"
            }
        }
        impl QualityPart for Counted {
            fn quality(&self) -> &[u8] {
                self.quality.set(self.quality.get() + 1);
                b"!#"
            }
        }

        let record = Counted {
            name: std::cell::Cell::new(0),
            sequence: std::cell::Cell::new(0),
            quality: std::cell::Cell::new(0),
        };
        let name = FieldDedup::by_name().capture(&record);
        assert_eq!(name, b"name");
        assert_eq!(record.name.replace(0), 1);
        assert_eq!(record.sequence.get(), 0);
        assert_eq!(record.quality.get(), 0);
        let sequence = FieldDedup::by_sequence().capture(&record);
        assert_eq!(sequence, b"AC");
        assert_eq!(record.name.get(), 0);
        assert_eq!(record.sequence.replace(0), 1);
        assert_eq!(record.quality.get(), 0);

        let representative = RecordDedup::by_name().capture(&record);
        assert_eq!(record.name.get(), 1);
        assert_eq!(record.sequence.get(), 1);
        assert_eq!(record.quality.get(), 1);
        assert_eq!(representative.name(), b"name");
        assert_eq!(representative.sequence(), b"AC");
        assert_eq!(representative.quality(), b"!#");
    }

    #[test]
    fn field_dedup_reuses_capacity_and_distinguishes_empty_from_absent() {
        let empty = make_record(b"", b"", b"");
        let long = make_record(b"long-name", b"ACGTACGT", b"!!!!!!!!");
        for mut algorithm in [FieldDedup::by_name(), FieldDedup::by_sequence()] {
            assert!(!algorithm.matches(&empty));
            algorithm.update(&long);
            let original = algorithm.previous.as_ref().expect("representative");
            let capacity = original.capacity();
            let pointer = original.as_ptr();
            algorithm.update(&empty);
            assert!(algorithm.matches(&empty));
            assert!(!algorithm.matches(&long));
            let updated = algorithm.previous.as_ref().expect("representative");
            assert_eq!(updated.as_ptr(), pointer);
            assert_eq!(updated.capacity(), capacity);
        }
    }

    #[test]
    fn record_dedup_reuses_representative_capacity_on_update() {
        let first = make_record(b"long-name", b"ACGTACGT", b"!!!!!!!!");
        let second = make_record(b"x", b"C", b"#");
        let mut algorithm = RecordDedup::by_sequence();
        let representative = algorithm.capture(&first);
        <RecordDedup as AdjacentDeduplicator<SeqRecord>>::replace(&mut algorithm, representative);
        let original = algorithm.previous.as_ref().expect("representative");
        let capacity = original.bytes.capacity();
        let pointer = original.bytes.as_ptr();

        algorithm.update(&second);
        let updated = algorithm.previous.as_ref().expect("representative");
        assert_eq!(updated.bytes.capacity(), capacity);
        assert_eq!(updated.bytes.as_ptr(), pointer);
        assert_eq!(updated.name(), b"x");
        assert_eq!(updated.sequence(), b"C");
        assert_eq!(updated.quality(), b"#");
    }

    #[test]
    fn record_dedup_updates_empty_state_in_every_mode() {
        let record = make_record(b"name", b"AC", b"!#");
        for mut algorithm in [
            RecordDedup::by_name(),
            RecordDedup::by_sequence(),
            RecordDedup::by_sequence_and_quality(),
        ] {
            algorithm.update(&record);
            assert!(algorithm.matches(&record));
            let previous = algorithm.previous.as_ref().expect("representative");
            assert_eq!(previous.name(), record.name());
            assert_eq!(previous.sequence(), record.sequence());
            assert_eq!(previous.quality(), record.quality());
        }
    }

    #[test]
    fn record_representative_updates_long_short_long_and_empty_fields() {
        let records = [
            make_record(b"long-name", b"ACGTACGT", b"!!!!!!!!"),
            make_record(b"", b"C", b"#"),
            make_record(b"another-long-name", b"TTTTTTTTTT", b"##########"),
            make_record(b"", b"", b""),
            make_record(b"last", b"G", b"!"),
        ];
        let mut algorithm = RecordDedup::by_sequence();
        for record in &records {
            algorithm.update(record);
            let previous = algorithm.previous.as_ref().expect("representative");
            assert_eq!(previous.name(), record.name());
            assert_eq!(previous.sequence(), record.sequence());
            assert_eq!(previous.quality(), record.quality());
            assert!(algorithm.matches(record));
        }
    }

    // ── Sort key tests ───────────────────────────────────

    #[test]
    fn sequence_quality_key_extracts_tuple() {
        let rec = make_record(b"r1", b"ACGT", b"!!!!");
        let (seq, qual) = SequenceQualityKey.key(&rec);
        assert_eq!(seq, b"ACGT");
        assert_eq!(qual, b"!!!!");
    }

    #[test]
    fn sequence_quality_key_extracts_from_record_views() {
        let rec = make_record(b"r1", b"ACGT", b"!!!!");
        let view = rec.as_view();

        let (seq, qual) = SequenceQualityKey.key(&view);

        assert_eq!(seq, b"ACGT");
        assert_eq!(qual, b"!!!!");
    }

    #[test]
    fn sequence_quality_key_sorts_by_sequence_first() {
        let a = make_record(b"r1", b"AAAA", b"IIII");
        let b = make_record(b"r2", b"CCCC", b"!!!!");

        let cmp = SequenceQualityKey.item_cmp(&Natural);
        assert_eq!(
            cmp(&a, &b),
            Ordering::Less,
            "AAAA < CCCC regardless of quality"
        );
    }

    #[test]
    fn sequence_quality_key_tiebreaks_by_quality() {
        let a = make_record(b"r1", b"ACGT", b"IIII");
        let b = make_record(b"r2", b"ACGT", b"!!!!");

        let cmp = SequenceQualityKey.item_cmp(&Natural);
        assert_eq!(
            cmp(&a, &b),
            Ordering::Greater,
            "same sequence, IIII > !!!! in ASCII"
        );
    }

    #[test]
    fn sequence_quality_key_equal_when_both_match() {
        let a = make_record(b"r1", b"ACGT", b"!!!!");
        let b = make_record(b"r2", b"ACGT", b"!!!!");

        let cmp = SequenceQualityKey.item_cmp(&Natural);
        assert_eq!(
            cmp(&a, &b),
            Ordering::Equal,
            "same sequence and quality should be equal regardless of name"
        );
    }

    #[test]
    fn sequence_quality_key_can_sort_records() {
        let mut records = [
            make_record(b"r1", b"ACGT", b"!!!!"),
            make_record(b"r2", b"ACGT", b"IIII"),
            make_record(b"r3", b"AAAA", b"!!!!"),
        ];

        let cmp = SequenceQualityKey.item_cmp(&Natural);
        records.sort_by(cmp);

        assert_eq!(records[0].sequence(), b"AAAA");
        assert_eq!(records[1].quality(), b"!!!!");
        assert_eq!(records[2].quality(), b"IIII");
    }

    #[test]
    fn name_key_extracts_name() {
        let rec = make_record(b"read_001", b"ACGT", b"!!!!");
        assert_eq!(NameKey.key(&rec), b"read_001");
    }

    #[test]
    fn name_key_extracts_from_record_views() {
        let rec = make_record(b"read_001", b"ACGT", b"!!!!");
        assert_eq!(NameKey.key(&rec.as_view()), b"read_001");
    }

    #[test]
    fn name_key_sorts_lexicographically() {
        let a = make_record(b"aaa", b"ACGT", b"!!!!");
        let b = make_record(b"bbb", b"ACGT", b"!!!!");

        let cmp = NameKey.item_cmp(&Natural);
        assert_eq!(cmp(&a, &b), Ordering::Less);
    }

    #[test]
    fn length_key_extracts_length() {
        let rec = make_record(b"r1", b"ACGTACGT", b"!!!!!!!!");
        assert_eq!(LengthKey.key(&rec), 8);
    }

    #[test]
    fn length_key_extracts_from_record_views() {
        let rec = make_record(b"r1", b"ACGTACGT", b"!!!!!!!!");
        assert_eq!(LengthKey.key(&rec.as_view()), 8);
    }

    #[test]
    fn length_key_empty_sequence() {
        let rec = make_record(b"r1", b"", b"");
        assert_eq!(LengthKey.key(&rec), 0);
    }

    #[test]
    fn length_key_sorts_by_length() {
        let short = make_record(b"r1", b"AC", b"!!");
        let long = make_record(b"r2", b"ACGTACGT", b"!!!!!!!!");

        let cmp = LengthKey.item_cmp(&Natural);
        assert_eq!(cmp(&short, &long), Ordering::Less);
    }

    #[test]
    fn sort_keys_are_copy() {
        fn assert_copy<T: Copy>() {}
        assert_copy::<SequenceQualityKey>();
        assert_copy::<NameKey>();
        assert_copy::<LengthKey>();
    }

    #[test]
    fn builder_accepts_arena_storage_mode() {
        let mut arena: SeqRecordArena = SeqRecordArena::new();

        let _builder = Builder::new().sort_by_illumina().arena(&mut arena);
    }

    // ── Sort order tests ─────────────────────────────────

    #[test]
    fn illumina_order_produces_correct_key() {
        let rec = make_record(b"r1", b"ACGT", b"!!!!");
        let key = ILLUMINA_ORDER.derive_key(&rec);
        let expected = crate::key::PackedSequenceKey::<38>::from_sequence(b"ACGT");
        assert_eq!(key, expected);
    }

    #[test]
    fn sort_by_exact_sequence_selects_unkeyed_sequence_order() {
        fn assert_builder_type<T>(_: &T) {}

        let builder = Builder::new().sort_by_exact_sequence();

        assert_builder_type::<
            Builder<
                CoreBuilder<
                    HasOrder<UnkeyedSequenceOrder>,
                    HasCodec<DryIceCodec>,
                    ByteLimit,
                    (),
                    NoDedup,
                    Sequential,
                >,
                builder::OwnedStorage,
                CoreUnkeyed,
            >,
        >(&builder);
    }

    #[test]
    fn sort_by_exact_sequence_overrides_chunk_sorter_to_sequential() {
        fn assert_builder_type<T>(_: &T) {}

        let builder = Builder::new()
            .chunk_sort(RadixThenRefine::<38>)
            .sort_by_exact_sequence();

        assert_builder_type::<
            Builder<
                CoreBuilder<
                    HasOrder<UnkeyedSequenceOrder>,
                    HasCodec<DryIceCodec>,
                    ByteLimit,
                    (),
                    NoDedup,
                    Sequential,
                >,
                builder::OwnedStorage,
                CoreUnkeyed,
            >,
        >(&builder);
    }

    #[test]
    fn reverse_sequence_order_uses_sequential_by_default() {
        fn assert_builder_type<T>(_: &T) {}

        let builder = Builder::new().sort_by(Reverse(ILLUMINA_ORDER));

        assert_builder_type::<
            Builder<
                CoreBuilder<
                    HasOrder<Reverse<SequenceOrder<38>>>,
                    HasCodec<DryIceCodec>,
                    ByteLimit,
                    (),
                    NoDedup,
                    Sequential,
                >,
                builder::OwnedStorage,
                CoreKeyed,
            >,
        >(&builder);
    }

    #[test]
    fn compatible_chunk_sorters_build() {
        let _illumina = Builder::new()
            .sort_by_illumina()
            .codec(DryIceCodec::new())
            .max_buffer_items(1)
            .build();

        let _exact = Builder::new()
            .sort_by_exact_sequence()
            .codec(DryIceCodec::new())
            .max_buffer_items(1)
            .build();

        let _reverse = Builder::new()
            .sort_by(Reverse(ILLUMINA_ORDER))
            .codec(DryIceCodec::new())
            .max_buffer_items(1)
            .build();
    }

    #[test]
    fn name_order_produces_correct_key() {
        let rec = make_record(b"read_001", b"ACGT", b"!!!!");
        let key = NameOrder.derive_key(&rec);
        let mut expected = [0u8; 16];
        expected[..8].copy_from_slice(b"read_001");
        assert_eq!(key, dryice::Bytes16Key(expected));
    }

    #[test]
    fn name_order_truncates_long_names() {
        let rec = make_record(b"a_very_long_name_that_exceeds_16_bytes", b"ACGT", b"!!!!");
        let key = NameOrder.derive_key(&rec);
        assert_eq!(&key.0, b"a_very_long_name");
    }

    #[test]
    fn length_order_produces_correct_key() {
        let rec = make_record(b"r1", b"ACGTACGT", b"!!!!!!!!");
        let key = LengthOrder.derive_key(&rec);
        assert_eq!(key, dryice::Bytes8Key(8u64.to_be_bytes()));
    }

    #[test]
    fn length_order_big_endian_preserves_ord() {
        let short = make_record(b"r1", b"AC", b"!!");
        let long = make_record(b"r2", b"ACGTACGT", b"!!!!!!!!");
        let key_short = LengthOrder.derive_key(&short);
        let key_long = LengthOrder.derive_key(&long);
        assert!(
            key_short < key_long,
            "big-endian u64 should preserve ordering"
        );
    }

    #[test]
    fn sequence_order_refines_stored_key_ties_with_quality() {
        let order = ILLUMINA_ORDER;

        let a = make_record(b"r1", b"ACGT", b"IIII");
        let b = make_record(b"r2", b"ACGT", b"!!!!");

        let ka = order.derive_key(&a);
        let kb = order.derive_key(&b);

        assert_eq!(order.compare_keys(&ka, &kb), Ordering::Equal);
        assert_eq!(order.compare(&a, &b), Ordering::Equal);
        let refined = order.then_by_quality();
        assert_eq!(
            refined.compare(&a, &b),
            Ordering::Greater,
            "same sequence, IIII > !!!! under the complete order"
        );
    }

    #[test]
    fn reverse_flips_key_ordering() {
        let order = Reverse(ILLUMINA_ORDER);

        let a = make_record(b"r1", b"AAAA", b"!!!!");
        let b = make_record(b"r2", b"TTTT", b"!!!!");

        let ka = order.derive_key(&a);
        let kb = order.derive_key(&b);

        assert_eq!(
            order.compare_keys(&ka, &kb),
            Ordering::Greater,
            "reversed: AAAA key should be greater than TTTT key"
        );
    }

    #[test]
    fn reverse_preserves_record_key() {
        let rec = make_record(b"r1", b"ACGT", b"!!!!");
        let forward_key = ILLUMINA_ORDER.derive_key(&rec);
        let reverse_key = Reverse(ILLUMINA_ORDER).derive_key(&rec);
        assert_eq!(
            forward_key, reverse_key,
            "reverse should not change the record key"
        );
    }

    #[test]
    fn exact_sequence_order_requires_raw_compared_fields() {
        let codec = DryIceCodec::new().omit_names();
        let _forward = Builder::new()
            .sort_by_unkeyed(UnkeyedSequenceOrder)
            .codec(codec)
            .build();
        let _reverse = Builder::new()
            .sort_by_unkeyed(Reverse(UnkeyedSequenceOrder))
            .codec(codec)
            .build();
        let _nested_reverse = Builder::new()
            .sort_by_unkeyed(Reverse(Reverse(UnkeyedSequenceOrder)))
            .codec(codec)
            .build();
    }

    #[test]
    fn accelerated_sequence_order_retains_codec_choices() {
        let codec = DryIceCodec::new()
            .two_bit_lossy_n()
            .binned_quality()
            .omit_names();
        let _forward = Builder::new().sort_by(ILLUMINA_ORDER).codec(codec).build();
        let _reverse = Builder::new()
            .sort_by(Reverse(ILLUMINA_ORDER))
            .codec(codec)
            .build();
    }

    #[test]
    fn all_orders_are_copy() {
        fn assert_copy<T: Copy>() {}
        assert_copy::<SequenceOrder<38>>();
        assert_copy::<SequenceOrder<64>>();
        assert_copy::<SequenceOrder<128>>();
        assert_copy::<NameOrder>();
        assert_copy::<LengthOrder>();
        assert_copy::<UnkeyedSequenceOrder>();
        assert_copy::<UnkeyedNameOrder>();
        assert_copy::<UnkeyedLengthOrder>();
        assert_copy::<Reverse<SequenceOrder<38>>>();
    }

    #[test]
    fn unkeyed_from_keyed() {
        let _: UnkeyedSequenceOrder = ILLUMINA_ORDER.unkeyed();
        let _: UnkeyedNameOrder = NameOrder.unkeyed();
        let _: UnkeyedLengthOrder = LengthOrder.unkeyed();
    }
}
