//! Sequence record type for spillover-bio.
//!
//! [`SeqRecord`] is the item type sorted by spillover-bio. It holds
//! owned name, sequence, and quality bytes in one contiguous backing
//! allocation, and implements [`GetSize`] for accurate memory budget
//! tracking.
//!
//! Prefer passing borrowed records directly to dryice writers through
//! [`SeqRecordLike`]. If an owned dryice record is needed, prefer
//! [`dryice::SeqRecord::from_slices`] for explicit construction that leaves the
//! source available. [`TryFrom<SeqRecord>`] is also provided as a consuming
//! convenience; it copies the fields and rejects unequal sequence and quality
//! lengths. Conversion from a dryice record uses [`From`] and copies its fields.

use std::alloc::Layout;

use dryice::SeqRecordLike;
use get_size2::GetSize;
use spillover::sorter::{
    Buffer, BufferError, BufferMemory, ChunkBuffer, EstimateBufferMemory, StageInput,
};

/// A leading read and its associated mate, kept together.
///
/// Construction does not check biological identity or discover missing mates.
/// With an optional mate, a lone R2 becomes the leading read returned by `r1`.
#[derive(Debug, Clone, PartialEq, Eq, GetSize)]
pub struct ReadPair<R, M = R> {
    r1: R,
    r2: M,
}

impl<R> ReadPair<R> {
    /// Assemble two mates without validation.
    #[must_use]
    pub const fn from_mates(r1: R, r2: R) -> Self {
        Self { r1, r2 }
    }

    /// Validate this pair using application-defined rules.
    ///
    /// # Errors
    ///
    /// Returns the error produced by the supplied validator.
    pub fn validate_with<E>(&self, validate: impl FnOnce(&Self) -> Result<(), E>) -> Result<(), E> {
        validate(self)
    }
}

impl<R> ReadPair<R, Option<R>> {
    /// Assemble already-associated optional mates, returning `None` for no reads.
    ///
    /// A lone R2 becomes the leading read; its fields are not changed.
    /// Parsing and mate association remain the application's responsibility.
    ///
    /// ```
    /// use spillover_bio::{InMemoryBuilder, ReadPair, SeqRecord, sort::ILLUMINA_ORPHAN_PAIR_ORDER};
    /// let first = SeqRecord::new("r1", "AC", "!!");
    /// let unit = ReadPair::from_optional_mates(Some(first), None).unwrap();
    /// let order = ILLUMINA_ORPHAN_PAIR_ORDER;
    /// let mut sorter = InMemoryBuilder::new().sort_by(order).build();
    /// sorter.push(unit).unwrap();
    /// let reads: Vec<_> = sorter.finish().collect::<Result<_, _>>().unwrap();
    /// assert_eq!(reads.len(), 1);
    /// ```
    #[must_use]
    pub fn from_optional_mates(r1: Option<R>, r2: Option<R>) -> Option<Self> {
        match (r1, r2) {
            (Some(first), second) => Some(Self::with_optional_mate(first, second)),
            (None, Some(second)) => Some(Self::with_optional_mate(second, None)),
            (None, None) => None,
        }
    }

    pub(crate) const fn with_optional_mate(first: R, second: Option<R>) -> Self {
        Self {
            r1: first,
            r2: second,
        }
    }
}

impl<R, M> ReadPair<R, M> {
    /// Borrow the leading read.
    #[must_use]
    pub const fn r1(&self) -> &R {
        &self.r1
    }

    /// Borrow the second mate.
    #[must_use]
    pub const fn r2(&self) -> &M {
        &self.r2
    }

    /// Recover the leading read and second slot.
    #[must_use]
    pub fn into_mates(self) -> (R, M) {
        (self.r1, self.r2)
    }
}

/// Read-only access to sequence record fields.
///
/// This trait lets generic code work with both owned records and
/// borrowed record views without caring where the bytes live.
pub trait SeqRecordParts {
    /// The record name/identifier.
    fn name(&self) -> &[u8];

    /// The nucleotide sequence.
    fn sequence(&self) -> &[u8];

    /// The quality scores.
    fn quality(&self) -> &[u8];

    /// The nucleotide sequence length.
    fn sequence_len(&self) -> usize {
        self.sequence().len()
    }

    /// Whether the nucleotide sequence is empty.
    fn is_empty(&self) -> bool {
        self.sequence().is_empty()
    }

    /// Whether this record has the same name as another record-shaped value.
    fn has_same_name_as<R: SeqRecordParts + ?Sized>(&self, other: &R) -> bool {
        self.name() == other.name()
    }

    /// Whether this record has the same nucleotide sequence as another
    /// record-shaped value.
    fn has_same_sequence_as<R: SeqRecordParts + ?Sized>(&self, other: &R) -> bool {
        self.sequence() == other.sequence()
    }

    /// Whether this record has the same nucleotide sequence and quality scores
    /// as another record-shaped value.
    fn has_same_sequence_and_quality_as<R: SeqRecordParts + ?Sized>(&self, other: &R) -> bool {
        self.sequence() == other.sequence() && self.quality() == other.quality()
    }
}

/// A borrowed sequence record view.
///
/// `SeqRecordView` owns no bytes. It is a small value whose fields
/// borrow name, sequence, and quality slices from some other storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SeqRecordView<'a> {
    name: &'a [u8],
    sequence: &'a [u8],
    quality: &'a [u8],
}

impl<'a> SeqRecordView<'a> {
    /// Create a borrowed record view.
    #[must_use]
    pub const fn new(name: &'a [u8], sequence: &'a [u8], quality: &'a [u8]) -> Self {
        Self {
            name,
            sequence,
            quality,
        }
    }

    /// The record name/identifier.
    #[must_use]
    pub const fn name(&self) -> &'a [u8] {
        self.name
    }

    /// The nucleotide sequence.
    #[must_use]
    pub const fn sequence(&self) -> &'a [u8] {
        self.sequence
    }

    /// The quality scores.
    #[must_use]
    pub const fn quality(&self) -> &'a [u8] {
        self.quality
    }
}

/// An owned sequence record with name, sequence, and quality data.
///
/// This is the primary item type for spillover-bio's sorter. It
/// mirrors `dryice::SeqRecord` but is owned by this crate to
/// decouple the public API from dryice's semver.
#[derive(Debug, Clone, PartialEq, Eq, GetSize)]
pub struct SeqRecord {
    bytes: Box<[u8]>,
    name_len: usize,
    sequence_len: usize,
}

/// Reusable byte storage for arena-backed sequence record buffering.
///
/// `SeqRecordArena` is storage, not a record type. It lets arena-backed sorter
/// internals copy incoming record-shaped values into one reusable byte buffer for
/// the current spill window, then use record metadata to borrow
/// [`SeqRecordView`] values while flushing that window.
#[derive(Debug, Default)]
pub struct SeqRecordArena {
    bytes: Vec<u8>,
    records: Vec<ArenaRecord>,
}

#[derive(Debug, Clone, Copy)]
struct ArenaRecord {
    start: usize,
    name_len: usize,
    sequence_len: usize,
    quality_len: usize,
}

#[cfg(test)]
std::thread_local! {
    static FAIL_METADATA_RESERVATION: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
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

impl SeqRecord {
    /// Create a new record by copying field bytes into one
    /// contiguous backing allocation.
    #[must_use]
    pub fn new(
        name: impl AsRef<[u8]>,
        sequence: impl AsRef<[u8]>,
        quality: impl AsRef<[u8]>,
    ) -> Self {
        Self::from_slices(name.as_ref(), sequence.as_ref(), quality.as_ref())
    }

    /// Create a new record by copying borrowed field slices into one
    /// contiguous backing allocation.
    ///
    /// # Panics
    ///
    /// Panics if the combined field lengths exceed `usize::MAX` or the
    /// resulting allocation cannot be made.
    #[must_use]
    pub fn from_slices(name: &[u8], sequence: &[u8], quality: &[u8]) -> Self {
        let name_len = name.len();
        let sequence_len = sequence.len();

        // Three independently borrowed slices can have a combined length that
        // does not fit in one allocation.
        #[allow(clippy::expect_used)]
        let total_len = checked_payload_len(0, name_len, sequence_len, quality.len())
            .expect("combined record field lengths must fit in usize");
        let mut bytes = Vec::with_capacity(total_len);
        bytes.extend_from_slice(name);
        bytes.extend_from_slice(sequence);
        bytes.extend_from_slice(quality);

        Self {
            bytes: bytes.into_boxed_slice(),
            name_len,
            sequence_len,
        }
    }

    /// The record name/identifier.
    #[must_use]
    pub fn name(&self) -> &[u8] {
        // Successful construction appends each complete field in this order.
        let (name, _) = self.bytes.split_at(self.name_len);
        name
    }

    /// The nucleotide sequence.
    #[must_use]
    pub fn sequence(&self) -> &[u8] {
        let (_, rest) = self.bytes.split_at(self.name_len);
        let (sequence, _) = rest.split_at(self.sequence_len);
        sequence
    }

    /// The quality scores.
    #[must_use]
    pub fn quality(&self) -> &[u8] {
        let (_, rest) = self.bytes.split_at(self.name_len);
        let (_, quality) = rest.split_at(self.sequence_len);
        quality
    }

    /// Borrow this record as a [`SeqRecordView`].
    #[must_use]
    pub fn as_view(&self) -> SeqRecordView<'_> {
        SeqRecordView::new(self.name(), self.sequence(), self.quality())
    }
}

impl SeqRecordArena {
    /// Create an empty arena.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Create an empty arena with space for at least `bytes` record bytes.
    #[must_use]
    pub fn with_capacity(bytes: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(bytes),
            records: Vec::new(),
        }
    }

    /// Number of record bytes currently stored in the arena.
    #[must_use]
    pub const fn byte_len(&self) -> usize {
        self.bytes.len()
    }

    /// Current byte capacity retained by the arena.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.bytes.capacity()
    }

    /// Whether the arena currently stores no record bytes.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    fn admit_captured(
        &mut self,
        name: &[u8],
        sequence: &[u8],
        quality: &[u8],
    ) -> Result<(), BufferError> {
        let start = self.bytes.len();
        let payload_len = checked_payload_len(start, name.len(), sequence.len(), quality.len())?;
        let item_count = self
            .records
            .len()
            .checked_add(1)
            .ok_or(BufferError::CapacityOverflow)?;
        let payload_target =
            growth_target(&self.bytes, payload_len).ok_or(BufferError::CapacityOverflow)?;
        let metadata_target =
            growth_target(&self.records, item_count).ok_or(BufferError::CapacityOverflow)?;
        if payload_target > self.bytes.capacity() {
            let additional = payload_target
                .checked_sub(start)
                .ok_or(BufferError::CapacityOverflow)?;
            self.bytes
                .try_reserve_exact(additional)
                .map_err(BufferError::Reserve)?;
        }
        if metadata_target > self.records.capacity() {
            let additional = metadata_target
                .checked_sub(self.records.len())
                .ok_or(BufferError::CapacityOverflow)?;
            #[cfg(test)]
            if FAIL_METADATA_RESERVATION.with(|fail| fail.replace(false)) {
                return Err(BufferError::CapacityOverflow);
            }
            self.records
                .try_reserve_exact(additional)
                .map_err(BufferError::Reserve)?;
        }
        self.bytes.extend_from_slice(name);
        self.bytes.extend_from_slice(sequence);
        self.bytes.extend_from_slice(quality);
        self.records.push(ArenaRecord {
            start,
            name_len: name.len(),
            sequence_len: sequence.len(),
            quality_len: quality.len(),
        });
        Ok(())
    }

    pub(crate) fn views(&self) -> Vec<SeqRecordView<'_>> {
        let mut views = Vec::with_capacity(self.records.len());
        views.extend(self.records.iter().map(|record| {
            // Admission checks the complete length before appending these fields.
            let (_, rest) = self.bytes.split_at(record.start);
            let (name, rest) = rest.split_at(record.name_len);
            let (sequence, rest) = rest.split_at(record.sequence_len);
            let (quality, _) = rest.split_at(record.quality_len);
            SeqRecordView::new(name, sequence, quality)
        }));
        views
    }

    fn memory_for_lengths(&self, payload_bytes: Option<usize>, item_count: usize) -> BufferMemory {
        let costs = (|| {
            let payload_bytes = payload_bytes?;
            let payload_target = growth_target(&self.bytes, payload_bytes)?;
            let metadata_target = growth_target(&self.records, item_count)?;
            let metadata_item_bytes = std::mem::size_of::<ArenaRecord>();
            let metadata_before = self.records.len().checked_mul(metadata_item_bytes)?;
            let metadata_after = item_count.checked_mul(metadata_item_bytes)?;
            let payload_storage = if payload_target > self.bytes.capacity() {
                self.bytes.capacity().checked_add(payload_target)?
            } else {
                payload_bytes
            };
            let payload_phase = payload_storage.checked_add(metadata_before)?;
            let metadata_storage = if metadata_target > self.records.capacity() {
                let overlapping_slots = self.records.capacity().checked_add(metadata_target)?;
                overlapping_slots.checked_mul(metadata_item_bytes)?
            } else {
                metadata_after
            };
            let payload_during_metadata = if payload_target > self.bytes.capacity() {
                payload_target
            } else {
                payload_bytes
            };
            let metadata_phase = payload_during_metadata.checked_add(metadata_storage)?;
            let insertion_peak_bytes = payload_phase.max(metadata_phase);
            let view_bytes = Layout::array::<SeqRecordView<'_>>(item_count).ok()?.size();
            let spill_peak_bytes = payload_bytes
                .checked_add(metadata_after)?
                .checked_add(view_bytes)?;
            Some((insertion_peak_bytes, spill_peak_bytes))
        })();
        match costs {
            Some((insertion, spill)) => BufferMemory::new(item_count, insertion, spill),
            None => BufferMemory::new(item_count, usize::MAX, usize::MAX),
        }
    }

    pub(crate) fn clear(&mut self) {
        self.bytes.clear();
        self.records.clear();
    }
}

fn checked_payload_len(
    start: usize,
    name: usize,
    sequence: usize,
    quality: usize,
) -> Result<usize, BufferError> {
    start
        .checked_add(name)
        .and_then(|length| length.checked_add(sequence))
        .and_then(|length| length.checked_add(quality))
        .ok_or(BufferError::CapacityOverflow)
}

impl<R: SeqRecordParts + ?Sized> StageInput<&R> for SeqRecordArena {
    type Error = BufferError;
    type Projection = BufferMemory;

    fn insert<E, F, Output>(&mut self, record: &R, before: F) -> Result<Output, E>
    where
        E: From<Self::Error>,
        F: FnOnce(&mut Self, BufferMemory) -> Result<Output, E>,
    {
        let name = record.name();
        let sequence = record.sequence();
        let quality = record.quality();
        let payload =
            checked_payload_len(self.bytes.len(), name.len(), sequence.len(), quality.len()).ok();
        let count = self.records.len().saturating_add(1);
        let projection = self.memory_for_lengths(payload, count);
        let output = before(self, projection)?;
        self.admit_captured(name, sequence, quality)?;
        Ok(output)
    }
}

impl Buffer for SeqRecordArena {
    fn len(&self) -> usize {
        self.records.len()
    }
}

impl EstimateBufferMemory for SeqRecordArena {
    fn memory(&self) -> BufferMemory {
        self.memory_for_lengths(Some(self.bytes.len()), self.records.len())
    }
}

impl<'items> ChunkBuffer for &'items mut SeqRecordArena {
    type Item = SeqRecordView<'items>;
    type Items = Vec<Self::Item>;

    fn items(self) -> Self::Items {
        self.views()
    }

    fn clear(self) {
        SeqRecordArena::clear(self);
    }
}

impl SeqRecordParts for SeqRecord {
    fn name(&self) -> &[u8] {
        self.name()
    }

    fn sequence(&self) -> &[u8] {
        self.sequence()
    }

    fn quality(&self) -> &[u8] {
        self.quality()
    }
}

impl SeqRecordParts for SeqRecordView<'_> {
    fn name(&self) -> &[u8] {
        self.name()
    }

    fn sequence(&self) -> &[u8] {
        self.sequence()
    }

    fn quality(&self) -> &[u8] {
        self.quality()
    }
}

impl From<SeqRecordView<'_>> for SeqRecord {
    fn from(record: SeqRecordView<'_>) -> Self {
        Self::from_slices(record.name(), record.sequence(), record.quality())
    }
}

impl SeqRecordLike for SeqRecord {
    fn name(&self) -> &[u8] {
        self.name()
    }

    fn sequence(&self) -> &[u8] {
        self.sequence()
    }

    fn quality(&self) -> &[u8] {
        self.quality()
    }
}

impl SeqRecordLike for SeqRecordView<'_> {
    fn name(&self) -> &[u8] {
        self.name()
    }

    fn sequence(&self) -> &[u8] {
        self.sequence()
    }

    fn quality(&self) -> &[u8] {
        self.quality()
    }
}

impl From<dryice::SeqRecord> for SeqRecord {
    fn from(rec: dryice::SeqRecord) -> Self {
        Self::from_slices(rec.name(), rec.sequence(), rec.quality())
    }
}

pub(crate) fn dryice_view<R: SeqRecordParts + ?Sized>(
    record: &R,
) -> Result<dryice::SeqRecordView<'_>, dryice::DryIceError> {
    let name = record.name();
    let sequence = record.sequence();
    let quality = record.quality();
    let sequence_len = sequence.len();
    let quality_len = quality.len();
    if sequence_len != quality_len {
        return Err(dryice::DryIceError::MismatchedSequenceAndQualityLengths {
            sequence_len,
            quality_len,
        });
    }
    Ok(dryice::SeqRecordView::from_slices(name, sequence, quality))
}

impl TryFrom<SeqRecord> for dryice::SeqRecord {
    type Error = dryice::DryIceError;

    /// Copy the fields into an owned dryice record, consuming the source even
    /// when conversion fails.
    ///
    /// # Errors
    ///
    /// Returns [`dryice::DryIceError::MismatchedSequenceAndQualityLengths`] when
    /// sequence and quality lengths differ.
    fn try_from(record: SeqRecord) -> Result<Self, Self::Error> {
        let view = dryice_view(&record)?;
        Self::from_slices(view.name(), view.sequence(), view.quality())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct CountedRecord {
        calls: std::cell::Cell<usize>,
    }

    impl SeqRecordParts for CountedRecord {
        fn name(&self) -> &[u8] {
            self.calls.set(self.calls.get().saturating_add(1));
            b"n"
        }

        fn sequence(&self) -> &[u8] {
            self.calls.set(self.calls.get().saturating_add(1));
            b"AC"
        }

        fn quality(&self) -> &[u8] {
            self.calls.set(self.calls.get().saturating_add(1));
            b"!!"
        }
    }

    #[test]
    fn stage_arena_captures_once_before_clear_and_returns_output() {
        let mut arena = SeqRecordArena::new();
        let result: Result<(), BufferError> =
            arena.insert(&SeqRecordView::new(b"old", b"a", b"!"), |_, _| Ok(()));
        result.expect("admit old record");
        let input = CountedRecord {
            calls: std::cell::Cell::new(0),
        };
        let result: Result<usize, BufferError> = arena.insert(&input, |storage, projection| {
            assert_eq!(projection.item_count(), 2);
            storage.clear();
            Ok(42)
        });
        assert_eq!(result.expect("admission succeeds"), 42);
        assert_eq!(input.calls.get(), 3);
        assert_eq!(arena.len(), 1);
        let views = arena.views();
        assert_eq!(views[0].name(), b"n");
        assert_eq!(views[0].sequence(), b"AC");
    }

    #[test]
    fn stage_arena_failure_boundaries_and_empty_payload() {
        let mut arena = SeqRecordArena::new();
        let empty = SeqRecordView::new(b"", b"", b"");
        let failed: Result<(), BufferError> =
            arena.insert(&empty, |_, _| Err(BufferError::CapacityOverflow));
        assert!(failed.is_err());
        assert_eq!(arena.bytes.capacity(), 0);
        assert_eq!(arena.records.capacity(), 0);
        FAIL_METADATA_RESERVATION.with(|fail| fail.set(true));
        let input = SeqRecordView::new(b"abc", b"", b"");
        let failed: Result<(), BufferError> = arena.insert(&input, |_, _| Ok(()));
        assert!(failed.is_err());
        assert!(arena.bytes.capacity() >= 3);
        assert_eq!(arena.byte_len(), 0);
        assert_eq!(arena.len(), 0);
        let inserted: Result<(), BufferError> = arena.insert(&empty, |_, _| Ok(()));
        inserted.expect("empty record is admitted");
        assert_eq!(arena.len(), 1);
        assert_eq!(arena.byte_len(), 0);
        FAIL_METADATA_RESERVATION.with(|fail| fail.set(true));
        let input = SeqRecordView::new(b"more bytes", b"", b"");
        let failed: Result<(), BufferError> = arena.insert(&input, |_, _| Ok(()));
        assert!(failed.is_err());
        assert_eq!(arena.len(), 1);
        assert_eq!(arena.byte_len(), 0);
        assert_eq!(arena.views()[0], empty);
        assert!(checked_payload_len(usize::MAX, 1, 0, 0).is_err());
    }

    #[test]
    fn record_accessors() {
        let rec = SeqRecord::new(b"read1", b"ACGTACGT", b"!!!!!!!!");
        assert_eq!(rec.name(), b"read1");
        assert_eq!(rec.sequence(), b"ACGTACGT");
        assert_eq!(rec.quality(), b"!!!!!!!!");
    }

    #[test]
    fn round_trip_to_dryice() {
        let rec = SeqRecord::new(b"read1", b"ACGT", b"!!!!");
        let dryice_rec: dryice::SeqRecord = rec
            .clone()
            .try_into()
            .expect("matching sequence and quality lengths");
        let back: SeqRecord = dryice_rec.into();
        assert_eq!(rec, back);
    }

    #[test]
    fn conversion_to_dryice_rejects_mismatched_lengths() {
        for (sequence, quality) in [
            (b"AC".as_slice(), b"!".as_slice()),
            (b"A".as_slice(), b"!!".as_slice()),
            (b"AC".as_slice(), b"".as_slice()),
        ] {
            let record = SeqRecord::new(b"read", sequence, quality);
            let result = dryice::SeqRecord::try_from(record);
            match result {
                Err(dryice::DryIceError::MismatchedSequenceAndQualityLengths {
                    sequence_len,
                    quality_len,
                }) => {
                    assert_eq!(sequence_len, sequence.len());
                    assert_eq!(quality_len, quality.len());
                }
                other => panic!("expected mismatched lengths, got {other:?}"),
            }
        }
    }

    #[test]
    fn empty_record_round_trips_through_dryice() {
        let record = SeqRecord::new(b"", b"", b"");
        let converted = dryice::SeqRecord::try_from(record.clone())
            .expect("empty sequence and quality have matching lengths");
        let recovered = SeqRecord::from(converted);
        assert_eq!(recovered, record);
    }

    #[test]
    fn implements_seq_record_like() {
        let rec = SeqRecord::new(b"r1", b"ACGT", b"!!!!");
        // SeqRecordLike is used by dryice writers.
        let like: &dyn SeqRecordLike = &rec;
        assert_eq!(like.sequence(), b"ACGT");
    }

    #[test]
    fn record_view_borrows_fields() {
        let view = SeqRecordView::new(b"r1", b"ACGT", b"!!!!");

        assert_eq!(view.name(), b"r1");
        assert_eq!(view.sequence(), b"ACGT");
        assert_eq!(view.quality(), b"!!!!");
    }

    #[test]
    fn seq_record_as_view_borrows_owned_record() {
        let rec = SeqRecord::new(b"r1", b"ACGT", b"!!!!");
        let view = rec.as_view();

        assert_eq!(view.name(), rec.name());
        assert_eq!(view.sequence(), rec.sequence());
        assert_eq!(view.quality(), rec.quality());
    }

    #[test]
    fn record_view_converts_to_owned_compact_record() {
        let view = SeqRecordView::new(b"r1", b"ACGT", b"!!!!");
        let rec = SeqRecord::from(view);

        assert_eq!(rec.name(), b"r1");
        assert_eq!(rec.sequence(), b"ACGT");
        assert_eq!(rec.quality(), b"!!!!");
    }

    #[test]
    fn arena_stores_records_and_returns_views() {
        let mut arena = SeqRecordArena::new();

        let first: Result<(), BufferError> =
            arena.insert(&SeqRecordView::new(b"r1", b"ACGT", b"!!!!"), |_, _| Ok(()));
        first.expect("admit first");
        let second: Result<(), BufferError> =
            arena.insert(&SeqRecordView::new(b"r2", b"TGCA", b"####"), |_, _| Ok(()));
        second.expect("admit second");

        assert_eq!(arena.len(), 2);
        assert_eq!(arena.byte_len(), 20);

        let views = arena.views();
        let first_view = &views[0];
        assert_eq!(first_view.name(), b"r1");
        assert_eq!(first_view.sequence(), b"ACGT");
        assert_eq!(first_view.quality(), b"!!!!");

        let second_view = &views[1];
        assert_eq!(second_view.name(), b"r2");
        assert_eq!(second_view.sequence(), b"TGCA");
        assert_eq!(second_view.quality(), b"####");
    }

    #[test]
    fn arena_copies_input_bytes() {
        let mut arena = SeqRecordArena::new();
        let mut sequence = b"ACGT".to_vec();

        let result: Result<(), BufferError> = arena.insert(
            &SeqRecordView::new(b"r1", &sequence, b"!!!!"),
            |_, _| Ok(()),
        );
        result.expect("admit record");
        sequence.copy_from_slice(b"TGCA");

        let views = arena.views();
        assert_eq!(views[0].sequence(), b"ACGT");
    }

    #[test]
    fn arena_clear_reuses_capacity() {
        let mut arena = SeqRecordArena::with_capacity(128);
        let initial_capacity = arena.capacity();

        let result: Result<(), BufferError> =
            arena.insert(&SeqRecordView::new(b"r1", b"ACGT", b"!!!!"), |_, _| Ok(()));
        result.expect("admit record");
        arena.clear();

        assert!(arena.is_empty());
        assert_eq!(arena.len(), 0);
        assert_eq!(arena.capacity(), initial_capacity);
    }

    #[test]
    fn parts_trait_works_for_owned_and_view_records() {
        fn sequence_len<R: SeqRecordParts>(record: &R) -> usize {
            record.sequence_len()
        }

        let rec = SeqRecord::new(b"r1", b"ACGT", b"!!!!");
        let view = rec.as_view();

        assert_eq!(sequence_len(&rec), 4);
        assert_eq!(sequence_len(&view), 4);
        assert!(!SeqRecordParts::is_empty(&view));
    }

    #[test]
    fn parts_trait_compares_record_fields() {
        let record = SeqRecord::new(b"r1", b"ACGT", b"!!!!");
        let same_sequence = SeqRecordView::new(b"r2", b"ACGT", b"####");
        let same_name = SeqRecordView::new(b"r1", b"TGCA", b"!!!!");
        let same_sequence_quality = SeqRecordView::new(b"r3", b"ACGT", b"!!!!");

        assert!(record.has_same_sequence_as(&same_sequence));
        assert!(!record.has_same_name_as(&same_sequence));
        assert!(record.has_same_name_as(&same_name));
        assert!(record.has_same_sequence_and_quality_as(&same_sequence_quality));
        assert!(!record.has_same_sequence_and_quality_as(&same_sequence));
    }

    #[test]
    fn record_view_implements_seq_record_like() {
        let view = SeqRecordView::new(b"r1", b"ACGT", b"!!!!");
        let like: &dyn SeqRecordLike = &view;

        assert_eq!(like.name(), b"r1");
        assert_eq!(like.sequence(), b"ACGT");
        assert_eq!(like.quality(), b"!!!!");
    }

    #[test]
    fn get_size_accounts_for_heap() {
        let rec = SeqRecord::new(b"read1", b"ACGTACGT", b"!!!!!!!!");
        let size = rec.get_size();
        assert!(
            size > std::mem::size_of::<SeqRecord>(),
            "GetSize should account for heap allocations, got {size}"
        );
    }
}
