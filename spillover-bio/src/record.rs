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

use std::{alloc::Layout, marker::PhantomData};

use dryice::SeqRecordLike;
use get_size2::GetSize;
use ref_cast::{RefCastCustom, ref_cast_custom};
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
/// A sequence-only type need not implement [`QualityPart`].
///
/// ```
/// use spillover_bio::{InMemoryBuilder, SeqRecordParts};
///
/// struct Entry(&'static [u8], &'static [u8]);
/// impl SeqRecordParts for Entry {
///     fn name(&self) -> &[u8] { self.0 }
///     fn sequence(&self) -> &[u8] { self.1 }
/// }
/// let mut rows = [Entry(b"long", b"MK*"), Entry(b"short", b"M")];
/// InMemoryBuilder::new().sort_by_length().sort_slice(&mut rows);
/// assert_eq!(rows[0].name(), b"short");
/// ```
///
/// ```compile_fail,E0599
/// use spillover_bio::{QualityPart, SeqRecordParts};
/// fn score(record: &impl SeqRecordParts) -> &[u8] {
///     record.quality()
/// }
/// ```
///
/// This trait lets generic code work with both owned records and
/// borrowed record views without caring where the bytes live.
pub trait SeqRecordParts {
    /// The record name/identifier.
    fn name(&self) -> &[u8];

    /// The nucleotide sequence.
    fn sequence(&self) -> &[u8];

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
}

/// Read-only access to the quality field of a sequence record.
pub trait QualityPart: SeqRecordParts {
    /// The quality scores.
    fn quality(&self) -> &[u8];

    /// Whether this record has the same nucleotide sequence and quality scores
    /// as another record-shaped value.
    fn has_same_sequence_and_quality_as<R: QualityPart + ?Sized>(&self, other: &R) -> bool {
        self.sequence() == other.sequence() && self.quality() == other.quality()
    }
}

/// A record whose fields have not been validated.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, GetSize)]
pub struct Unchecked;

/// A record admitted without quality scores.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, GetSize)]
pub struct NoQuality;

/// A record admitted with a quality field. The default admission policy
/// requires one score per sequence byte; a custom hook can replace that policy.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, GetSize)]
pub struct HasQuality;

/// A structural error during record admission.
#[derive(Debug, PartialEq, Eq)]
pub enum ValidationError {
    /// The sequence is empty.
    Empty,
    /// A FASTA record supplied quality scores.
    UnexpectedQuality,
    /// FASTQ sequence and quality lengths differ.
    Length,
}

impl std::fmt::Display for ValidationError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let message = match self {
            Self::Empty => "sequence must not be empty",
            Self::UnexpectedQuality => "FASTA input must not contain quality scores",
            Self::Length => "sequence and quality lengths must match",
        };
        formatter.write_str(message)
    }
}

impl std::error::Error for ValidationError {}

/// Capture borrowed fields once and choose how to validate them.
///
/// Overriding either hook replaces the default checks for that format. Call
/// [`SeqRecord::validate_fasta`] or [`SeqRecord::validate_fastq`] from the hook
/// to retain them. External sorting still checks the run format independently.
pub trait AdmitRecord {
    /// The application's admission error, including structural failures.
    type Error: From<ValidationError>;

    /// Capture the fields to be validated and admitted.
    fn admission_fields(&self) -> SeqRecordView<'_>;

    /// Validate the captured FASTA fields. An override replaces the default
    /// structural checks.
    ///
    /// # Errors
    ///
    /// Returns an error if validation rejects the fields.
    fn validate_fasta(&self, fields: SeqRecordView<'_>) -> Result<(), Self::Error> {
        SeqRecord::validate_fasta(fields).map_err(Self::Error::from)
    }

    /// Validate the captured FASTQ fields.
    ///
    /// # Errors
    ///
    /// Returns an error if validation rejects the fields.
    fn validate_fastq(&self, fields: SeqRecordView<'_>) -> Result<(), Self::Error> {
        SeqRecord::validate_fastq(fields).map_err(Self::Error::from)
    }
}

/// A borrowed view of a sequence record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SeqRecordView<'a, S = Unchecked> {
    name: &'a [u8],
    sequence: &'a [u8],
    quality: &'a [u8],
    state: PhantomData<S>,
}

impl<'a> SeqRecordView<'a> {
    /// Create an unchecked borrowed record view.
    #[must_use]
    pub const fn new(name: &'a [u8], sequence: &'a [u8], quality: &'a [u8]) -> Self {
        Self {
            name,
            sequence,
            quality,
            state: PhantomData,
        }
    }

    /// Borrow an unchecked sequence and its full header.
    #[must_use]
    pub const fn from_sequence(name: &'a [u8], sequence: &'a [u8]) -> Self {
        Self::new(name, sequence, &[])
    }

    /// Capture the input once; its hook replaces the default FASTQ checks.
    ///
    /// # Errors
    /// Returns the input's validation error.
    pub fn admit_fastq<R: AdmitRecord + ?Sized>(
        input: &'a R,
    ) -> Result<SeqRecordView<'a, HasQuality>, R::Error> {
        let fields = input.admission_fields();
        input.validate_fastq(fields)?;
        Ok(fields.with_state())
    }

    /// Capture and validate the input's borrowed fields for FASTA admission.
    ///
    /// # Errors
    ///
    /// Returns an error from the input validator. After successful validation,
    /// only the captured name and sequence are retained.
    pub fn admit_fasta<R: AdmitRecord + ?Sized>(
        input: &'a R,
    ) -> Result<SeqRecordView<'a, NoQuality>, R::Error> {
        let fields = input.admission_fields();
        input.validate_fasta(fields)?;
        Ok(SeqRecordView {
            name: fields.name,
            sequence: fields.sequence,
            quality: &[],
            state: PhantomData,
        })
    }

    /// Check this view for FASTA without copying.
    ///
    /// # Errors
    ///
    /// Rejects empty sequences and nonempty quality fields.
    pub fn try_into_fasta(self) -> Result<SeqRecordView<'a, NoQuality>, ValidationError> {
        SeqRecord::validate_fasta(self)?;
        Ok(self.with_state())
    }

    /// Check this view for FASTQ without copying.
    ///
    /// # Errors
    ///
    /// Rejects empty sequences and unequal sequence and quality lengths.
    pub fn try_into_fastq(self) -> Result<SeqRecordView<'a, HasQuality>, ValidationError> {
        SeqRecord::validate_fastq(self)?;
        Ok(self.with_state())
    }
}

pub(crate) mod checked {
    use super::{AdmitRecord, HasQuality, NoQuality, SeqRecordView};

    pub trait State: Copy + 'static {}
    impl State for NoQuality {}
    impl State for HasQuality {}

    pub trait AdmitAs<T>: AdmitRecord {
        fn admit(&self) -> Result<SeqRecordView<'_, T>, Self::Error>;
    }

    impl<R: AdmitRecord + ?Sized> AdmitAs<NoQuality> for R {
        fn admit(&self) -> Result<SeqRecordView<'_, NoQuality>, Self::Error> {
            SeqRecordView::admit_fasta(self)
        }
    }

    impl<R: AdmitRecord + ?Sized> AdmitAs<HasQuality> for R {
        fn admit(&self) -> Result<SeqRecordView<'_, HasQuality>, Self::Error> {
            SeqRecordView::admit_fastq(self)
        }
    }
}

impl<'a, S> SeqRecordView<'a, S> {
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

    /// Discard the validation state without copying.
    #[must_use]
    pub const fn into_unchecked(self) -> SeqRecordView<'a> {
        self.with_state()
    }

    const fn with_state<T>(self) -> SeqRecordView<'a, T> {
        SeqRecordView {
            name: self.name,
            sequence: self.sequence,
            quality: self.quality,
            state: PhantomData,
        }
    }
}

/// An owned sequence record with all fields in one allocation.
///
/// This is the primary item type for spillover-bio's sorter. It is owned
/// by this crate to decouple the public API from dryice's semver.
#[derive(Debug, Clone, PartialEq, Eq, GetSize)]
pub struct SeqRecord<S = Unchecked> {
    bytes: Box<[u8]>,
    name_len: usize,
    sequence_len: usize,
    state: PhantomData<S>,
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

/// Storage viewed through the state of one active sort.
#[doc(hidden)]
#[derive(RefCastCustom)]
#[repr(transparent)]
pub struct Window<S = Unchecked> {
    storage: SeqRecordArena,
    state: PhantomData<S>,
}

impl<S> Window<S> {
    // Pass the borrow directly to a Core builder, which clears it before use.
    #[ref_cast_custom]
    pub(crate) fn borrow(storage: &mut SeqRecordArena) -> &mut Self;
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
        Self::copy_fields(name, sequence, quality)
    }

    /// Validate the captured fields for FASTA.
    ///
    /// # Errors
    ///
    /// Rejects empty sequences and nonempty quality fields.
    pub const fn validate_fasta(fields: SeqRecordView<'_>) -> Result<(), ValidationError> {
        if fields.sequence.is_empty() {
            return Err(ValidationError::Empty);
        }
        if !fields.quality.is_empty() {
            return Err(ValidationError::UnexpectedQuality);
        }
        Ok(())
    }

    /// Validate the captured fields for FASTQ.
    ///
    /// # Errors
    ///
    /// Rejects empty sequences and unequal sequence and quality lengths.
    pub const fn validate_fastq(fields: SeqRecordView<'_>) -> Result<(), ValidationError> {
        if fields.sequence.is_empty() {
            return Err(ValidationError::Empty);
        }
        if fields.sequence.len() != fields.quality.len() {
            return Err(ValidationError::Length);
        }
        Ok(())
    }

    /// Check this record for FASTA without copying.
    ///
    /// # Errors
    ///
    /// Rejects empty sequences and nonempty quality fields.
    pub fn try_into_fasta(self) -> Result<SeqRecord<NoQuality>, ValidationError> {
        Self::validate_fasta(self.as_view())?;
        Ok(self.with_state())
    }

    /// Check this record for FASTQ without copying.
    ///
    /// # Errors
    ///
    /// Rejects empty sequences and unequal sequence and quality lengths.
    pub fn try_into_fastq(self) -> Result<SeqRecord<HasQuality>, ValidationError> {
        Self::validate_fastq(self.as_view())?;
        Ok(self.with_state())
    }

    pub(crate) fn from_fastq_fields(
        name: &[u8],
        sequence: &[u8],
        quality: &[u8],
    ) -> SeqRecord<HasQuality> {
        SeqRecord::copy_fields(name, sequence, quality)
    }

    pub(crate) fn from_fasta_fields(name: &[u8], sequence: &[u8]) -> SeqRecord<NoQuality> {
        SeqRecord::copy_fields(name, sequence, &[])
    }
}

impl<S> SeqRecord<S> {
    fn copy_fields(name: &[u8], sequence: &[u8], quality: &[u8]) -> Self {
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
            state: PhantomData,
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

    /// Borrow this record as a [`SeqRecordView`] with the same validation state.
    #[must_use]
    pub fn as_view(&self) -> SeqRecordView<'_, S> {
        let (name, rest) = self.bytes.split_at(self.name_len);
        let (sequence, quality) = rest.split_at(self.sequence_len);
        SeqRecordView {
            name,
            sequence,
            quality,
            state: PhantomData,
        }
    }

    /// Discard the validation state without copying.
    #[must_use]
    pub fn into_unchecked(self) -> SeqRecord {
        self.with_state()
    }

    fn with_state<T>(self) -> SeqRecord<T> {
        SeqRecord {
            bytes: self.bytes,
            name_len: self.name_len,
            sequence_len: self.sequence_len,
            state: PhantomData,
        }
    }
}

impl SeqRecordArena {
    /// Create an empty arena.
    #[must_use]
    pub fn new() -> Self {
        Self::with_capacity(0)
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

    /// Whether there are no buffered records, including zero-byte records.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        Buffer::is_empty(self)
    }
}

impl Buffer for SeqRecordArena {
    fn len(&self) -> usize {
        self.records.len()
    }
}

impl<S> Window<S> {
    fn stage_captured<E, F, Output>(
        &mut self,
        name: &[u8],
        sequence: &[u8],
        quality: &[u8],
        before: F,
    ) -> Result<Output, E>
    where
        E: From<BufferError>,
        F: FnOnce(&mut Self, BufferMemory) -> Result<Output, E>,
    {
        let payload = checked_payload_len(
            self.storage.bytes.len(),
            name.len(),
            sequence.len(),
            quality.len(),
        )
        .ok();
        let count = self.storage.records.len().saturating_add(1);
        let projection = self.memory_for_lengths(payload, count);
        let output = before(self, projection)?;
        self.admit_captured(name, sequence, quality)?;
        Ok(output)
    }

    fn admit_captured(
        &mut self,
        name: &[u8],
        sequence: &[u8],
        quality: &[u8],
    ) -> Result<(), BufferError> {
        let start = self.storage.bytes.len();
        let payload_len = checked_payload_len(start, name.len(), sequence.len(), quality.len())?;
        let item_count = self
            .storage
            .records
            .len()
            .checked_add(1)
            .ok_or(BufferError::CapacityOverflow)?;
        let payload_target =
            growth_target(&self.storage.bytes, payload_len).ok_or(BufferError::CapacityOverflow)?;
        let metadata_target = growth_target(&self.storage.records, item_count)
            .ok_or(BufferError::CapacityOverflow)?;
        if payload_target > self.storage.bytes.capacity() {
            let additional = payload_target
                .checked_sub(start)
                .ok_or(BufferError::CapacityOverflow)?;
            self.storage
                .bytes
                .try_reserve_exact(additional)
                .map_err(BufferError::Reserve)?;
        }
        if metadata_target > self.storage.records.capacity() {
            let additional = metadata_target
                .checked_sub(self.storage.records.len())
                .ok_or(BufferError::CapacityOverflow)?;
            #[cfg(test)]
            if FAIL_METADATA_RESERVATION.with(|fail| fail.replace(false)) {
                return Err(BufferError::CapacityOverflow);
            }
            self.storage
                .records
                .try_reserve_exact(additional)
                .map_err(BufferError::Reserve)?;
        }
        self.storage.bytes.extend_from_slice(name);
        self.storage.bytes.extend_from_slice(sequence);
        self.storage.bytes.extend_from_slice(quality);
        self.storage.records.push(ArenaRecord {
            start,
            name_len: name.len(),
            sequence_len: sequence.len(),
            quality_len: quality.len(),
        });
        Ok(())
    }

    pub(crate) fn views(&self) -> Vec<SeqRecordView<'_, S>> {
        let mut views = Vec::with_capacity(self.storage.records.len());
        views.extend(self.storage.records.iter().map(|record| {
            // Admission checks the complete length before appending these fields.
            let (_, rest) = self.storage.bytes.split_at(record.start);
            let (name, rest) = rest.split_at(record.name_len);
            let (sequence, rest) = rest.split_at(record.sequence_len);
            let (quality, _) = rest.split_at(record.quality_len);
            SeqRecordView {
                name,
                sequence,
                quality,
                state: PhantomData,
            }
        }));
        views
    }

    fn memory_for_lengths(&self, payload_bytes: Option<usize>, item_count: usize) -> BufferMemory {
        let costs = (|| {
            let payload_bytes = payload_bytes?;
            let payload_target = growth_target(&self.storage.bytes, payload_bytes)?;
            let metadata_target = growth_target(&self.storage.records, item_count)?;
            let metadata_item_bytes = std::mem::size_of::<ArenaRecord>();
            let metadata_before = self
                .storage
                .records
                .len()
                .checked_mul(metadata_item_bytes)?;
            let metadata_after = item_count.checked_mul(metadata_item_bytes)?;
            let payload_storage = if payload_target > self.storage.bytes.capacity() {
                self.storage.bytes.capacity().checked_add(payload_target)?
            } else {
                payload_bytes
            };
            let payload_phase = payload_storage.checked_add(metadata_before)?;
            let metadata_storage = if metadata_target > self.storage.records.capacity() {
                let overlapping_slots = self
                    .storage
                    .records
                    .capacity()
                    .checked_add(metadata_target)?;
                overlapping_slots.checked_mul(metadata_item_bytes)?
            } else {
                metadata_after
            };
            let payload_during_metadata = if payload_target > self.storage.bytes.capacity() {
                payload_target
            } else {
                payload_bytes
            };
            let metadata_phase = payload_during_metadata.checked_add(metadata_storage)?;
            let insertion_peak_bytes = payload_phase.max(metadata_phase);
            let view_bytes = Layout::array::<SeqRecordView<'_, S>>(item_count)
                .ok()?
                .size();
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

impl<R: QualityPart + ?Sized> StageInput<&R> for Window {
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
        self.stage_captured(name, sequence, quality, before)
    }
}

impl<T: checked::State> StageInput<&SeqRecordView<'_, T>> for Window<T> {
    type Error = BufferError;
    type Projection = BufferMemory;

    fn insert<E, F, Output>(
        &mut self,
        record: &SeqRecordView<'_, T>,
        before: F,
    ) -> Result<Output, E>
    where
        E: From<Self::Error>,
        F: FnOnce(&mut Self, BufferMemory) -> Result<Output, E>,
    {
        self.stage_captured(record.name, record.sequence, record.quality, before)
    }
}
impl<S> Buffer for Window<S> {
    fn len(&self) -> usize {
        self.storage.len()
    }
}

impl<S> EstimateBufferMemory for Window<S> {
    fn memory(&self) -> BufferMemory {
        self.memory_for_lengths(Some(self.storage.bytes.len()), self.storage.records.len())
    }
}

impl<'items, S: 'items> ChunkBuffer for &'items mut Window<S> {
    type Item = SeqRecordView<'items, S>;
    type Items = Vec<Self::Item>;

    fn items(self) -> Self::Items {
        self.views()
    }

    fn clear(self) {
        self.storage.bytes.clear();
        self.storage.records.clear();
    }
}

impl<S> SeqRecordParts for SeqRecord<S> {
    fn name(&self) -> &[u8] {
        self.name()
    }

    fn sequence(&self) -> &[u8] {
        self.sequence()
    }
}

impl<S> SeqRecordParts for SeqRecordView<'_, S> {
    fn name(&self) -> &[u8] {
        self.name()
    }

    fn sequence(&self) -> &[u8] {
        self.sequence()
    }
}

impl SeqRecord {
    /// The quality scores.
    #[must_use]
    pub fn quality(&self) -> &[u8] {
        self.as_view().quality
    }
}

impl SeqRecord<HasQuality> {
    /// The admitted quality scores.
    #[must_use]
    pub fn quality(&self) -> &[u8] {
        self.as_view().quality
    }
}

impl<'a> SeqRecordView<'a> {
    /// The quality scores.
    #[must_use]
    pub const fn quality(&self) -> &'a [u8] {
        self.quality
    }
}

impl<'a> SeqRecordView<'a, HasQuality> {
    /// The admitted quality scores.
    #[must_use]
    pub const fn quality(&self) -> &'a [u8] {
        self.quality
    }
}

impl QualityPart for SeqRecord {
    fn quality(&self) -> &[u8] {
        self.quality()
    }
}

impl QualityPart for SeqRecord<HasQuality> {
    fn quality(&self) -> &[u8] {
        self.quality()
    }
}

impl QualityPart for SeqRecordView<'_> {
    fn quality(&self) -> &[u8] {
        self.quality()
    }
}

impl QualityPart for SeqRecordView<'_, HasQuality> {
    fn quality(&self) -> &[u8] {
        self.quality()
    }
}

impl AdmitRecord for SeqRecord {
    type Error = ValidationError;

    fn admission_fields(&self) -> SeqRecordView<'_> {
        self.as_view()
    }
}

impl AdmitRecord for SeqRecordView<'_> {
    type Error = ValidationError;

    fn admission_fields(&self) -> SeqRecordView<'_> {
        *self
    }
}

impl<S> From<SeqRecordView<'_, S>> for SeqRecord<S> {
    fn from(record: SeqRecordView<'_, S>) -> Self {
        Self::copy_fields(record.name, record.sequence, record.quality)
    }
}

impl<S> SeqRecordLike for SeqRecord<S>
where
    Self: QualityPart,
{
    fn name(&self) -> &[u8] {
        self.name()
    }

    fn sequence(&self) -> &[u8] {
        self.sequence()
    }

    fn quality(&self) -> &[u8] {
        QualityPart::quality(self)
    }
}

impl<S> SeqRecordLike for SeqRecordView<'_, S>
where
    Self: QualityPart,
{
    fn name(&self) -> &[u8] {
        self.name()
    }

    fn sequence(&self) -> &[u8] {
        self.sequence()
    }

    fn quality(&self) -> &[u8] {
        QualityPart::quality(self)
    }
}
impl From<dryice::SeqRecord> for SeqRecord {
    fn from(rec: dryice::SeqRecord) -> Self {
        Self::from_slices(rec.name(), rec.sequence(), rec.quality())
    }
}

pub(crate) fn dryice_view<R: QualityPart + ?Sized>(
    record: &R,
) -> Result<dryice::SeqRecordView<'_>, dryice::DryIceError> {
    let name = record.name();
    let sequence = record.sequence();
    let quality = record.quality();
    check_lengths(sequence, quality)?;
    Ok(dryice::SeqRecordView::from_slices(name, sequence, quality))
}

pub(crate) const fn check_lengths(
    sequence: &[u8],
    quality: &[u8],
) -> Result<(), dryice::DryIceError> {
    let sequence_len = sequence.len();
    let quality_len = quality.len();
    if sequence_len != quality_len {
        return Err(dryice::DryIceError::MismatchedSequenceAndQualityLengths {
            sequence_len,
            quality_len,
        });
    }
    Ok(())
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
    use crate::{InMemoryBuilder, sort::AdmissionError};

    #[test]
    fn memory_validation_precedes_reservation_and_storage_failure_is_recoverable() {
        let mut arena = SeqRecordArena::new();
        let mut sorter = InMemoryBuilder::new()
            .sort_by_name()
            .arena(&mut arena)
            .fasta()
            .build();

        FAIL_METADATA_RESERVATION.set(true);
        let empty = SeqRecordView::from_sequence(b"bad", b"");
        let rejection = sorter.push(&empty);
        assert!(matches!(
            rejection,
            Err(AdmissionError::Validation(ValidationError::Empty))
        ));

        let valid = SeqRecordView::from_sequence(b"ok", b"M");
        let failure = sorter.push(&valid);
        assert!(matches!(
            failure,
            Err(AdmissionError::Core(BufferError::CapacityOverflow))
        ));
        sorter.push(&valid).expect("retry");
        let mut output = sorter.finish();
        assert_eq!(output.next().expect("record").expect("view").name(), b"ok");
        assert!(output.next().is_none());
    }

    #[test]
    fn typed_window_reuses_both_allocations_and_resets_metadata() {
        let mut arena = SeqRecordArena::with_capacity(64);
        let window: &mut Window = Window::borrow(&mut arena);
        let empty = SeqRecordView::new(b"", b"", b"");
        let result: Result<(), BufferError> = window.insert(&empty, |_, _| Ok(()));
        result.expect("one metadata slot, no bytes");
        assert_eq!(window.len(), 1);
        let metadata = arena.records.as_ptr();
        let bytes = arena.bytes.as_ptr();
        let checked = SeqRecordView::from_sequence(b"r", b"mK")
            .try_into_fasta()
            .expect("valid");
        let window: &mut Window<NoQuality> = Window::borrow(&mut arena);
        ChunkBuffer::clear(&mut *window);
        assert_eq!(window.len(), 0);
        let result: Result<(), BufferError> = window.insert(&checked, |_, _| Ok(()));
        result.expect("stage checked");
        assert_eq!(window.items(), [checked]);
        assert_eq!(arena.records.as_ptr(), metadata);
        assert_eq!(arena.bytes.as_ptr(), bytes);
    }

    #[test]
    fn fasta_admission_captures_once_and_preserves_borrowed_fields() {
        let input = FastaInput {
            fields: SeqRecordView::new(b"r1", b"ACGT", b""),
            captures: std::cell::Cell::new(0),
            deny: false,
        };

        let checked = SeqRecordView::admit_fasta(&input).expect("valid FASTA");
        assert_eq!(input.captures.get(), 1);
        assert!(std::ptr::eq(checked.name(), input.fields.name()));
        assert!(std::ptr::eq(checked.sequence(), input.fields.sequence()));
        assert!(checked.into_unchecked().quality().is_empty());
    }

    #[test]
    fn fasta_admission_uses_custom_validation_in_place_of_defaults() {
        let mut input = FastaInput {
            fields: SeqRecordView::new(b"r1", b"", b"!!!!"),
            captures: std::cell::Cell::new(0),
            deny: true,
        };
        assert_eq!(SeqRecordView::admit_fasta(&input), Err(FastaError::Denied));
        assert_eq!(input.captures.get(), 1);

        input.deny = false;
        let checked = SeqRecordView::admit_fasta(&input).expect("custom validator accepts");
        assert_eq!(input.captures.get(), 2);
        assert_eq!(checked.sequence(), b"");
        assert_eq!(checked.into_unchecked().quality(), b"");

        let mut storage = SeqRecordArena::new();
        let arena: &mut Window<NoQuality> = Window::borrow(&mut storage);
        let result: Result<(), BufferError> = arena.insert(&checked, |_, _| Ok(()));
        result.expect("stage accepted record");
        assert_eq!(arena.storage.byte_len(), checked.name().len());
        assert_eq!(arena.views(), [checked]);
    }

    #[test]
    fn default_fasta_admission_rejects_empty_sequences_and_supplied_quality() {
        let with_quality = SeqRecordView::new(b"r1", b"ACGT", b"!!!!");
        assert_eq!(
            SeqRecordView::admit_fasta(&with_quality),
            Err(ValidationError::UnexpectedQuality)
        );
        let empty_sequence = SeqRecordView::new(b"r1", b"", b"");
        assert_eq!(
            SeqRecordView::admit_fasta(&empty_sequence),
            Err(ValidationError::Empty)
        );
    }

    #[derive(Debug, PartialEq, Eq)]
    enum FastaError {
        Invalid(ValidationError),
        Denied,
    }

    impl From<ValidationError> for FastaError {
        fn from(error: ValidationError) -> Self {
            Self::Invalid(error)
        }
    }

    struct FastaInput {
        fields: SeqRecordView<'static>,
        captures: std::cell::Cell<usize>,
        deny: bool,
    }

    impl AdmitRecord for FastaInput {
        type Error = FastaError;

        fn admission_fields(&self) -> SeqRecordView<'_> {
            self.captures.set(self.captures.get().saturating_add(1));
            self.fields
        }

        fn validate_fasta(&self, _: SeqRecordView<'_>) -> Result<(), Self::Error> {
            if self.deny {
                return Err(FastaError::Denied);
            }
            Ok(())
        }
    }

    #[test]
    fn owned_and_borrowed_state_changes_reuse_storage() {
        let unchecked = SeqRecord::new(b"r1", b"ACGT", b"!!!!");
        let name = unchecked.name().as_ptr();
        let sequence = unchecked.sequence().as_ptr();
        let quality = unchecked.quality().as_ptr();
        let fastq = unchecked.try_into_fastq().expect("valid FASTQ");
        assert_eq!(fastq.name().as_ptr(), name);
        assert_eq!(fastq.sequence().as_ptr(), sequence);
        assert_eq!(fastq.quality().as_ptr(), quality);

        let unchecked = fastq.into_unchecked();
        assert_eq!(unchecked.quality().as_ptr(), quality);
        let fastq_view = unchecked.as_view().try_into_fastq().expect("valid FASTQ");
        assert_eq!(fastq_view.quality().as_ptr(), quality);
        assert_eq!(fastq_view.into_unchecked().quality().as_ptr(), quality);

        let absent_quality = SeqRecord::new(b"r1", b"ACGT", b"");
        let sequence = absent_quality.sequence().as_ptr();
        let checked_sequence = absent_quality.try_into_fasta().expect("valid FASTA");
        assert_eq!(checked_sequence.sequence().as_ptr(), sequence);
        assert_eq!(
            checked_sequence.into_unchecked().sequence().as_ptr(),
            sequence
        );

        assert_eq!(
            SeqRecordView::new(b"r1", b"AC", b"!").try_into_fastq(),
            Err(ValidationError::Length)
        );
    }

    #[test]
    fn fasta_arena_stages_checked_views_and_accounts_for_their_storage() {
        let mut storage = SeqRecordArena::default();
        let arena: &mut Window<NoQuality> = Window::borrow(&mut storage);
        let checked = SeqRecordView::new(b"r1", b"ACGT", b"")
            .try_into_fasta()
            .expect("valid FASTA");
        let result: Result<(), BufferError> = arena.insert(&checked, |_, projection| {
            assert_eq!(projection.item_count(), 1);
            Ok(())
        });
        result.expect("stage checked FASTA");

        assert_eq!(arena.storage.byte_len(), 6);
        let views: Vec<SeqRecordView<'_, NoQuality>> = arena.items();
        assert_eq!(views, [checked]);
        let copied = SeqRecord::from_fasta_fields(checked.name(), checked.sequence());
        assert_eq!(copied.as_view(), checked);
        assert_eq!(copied.bytes.as_ref(), b"r1ACGT");
    }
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
    }

    impl QualityPart for CountedRecord {
        fn quality(&self) -> &[u8] {
            self.calls.set(self.calls.get().saturating_add(1));
            b"!!"
        }
    }

    #[test]
    fn stage_arena_captures_once_before_clear_and_returns_output() {
        let mut storage = SeqRecordArena::new();
        let arena: &mut Window = Window::borrow(&mut storage);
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
        let mut storage = SeqRecordArena::new();
        let arena: &mut Window = Window::borrow(&mut storage);
        let empty = SeqRecordView::new(b"", b"", b"");
        let failed: Result<(), BufferError> =
            arena.insert(&empty, |_, _| Err(BufferError::CapacityOverflow));
        assert!(failed.is_err());
        assert_eq!(arena.storage.bytes.capacity(), 0);
        assert_eq!(arena.storage.records.capacity(), 0);

        FAIL_METADATA_RESERVATION.with(|fail| fail.set(true));
        let input = SeqRecordView::new(b"abc", b"", b"");
        let failed: Result<(), BufferError> = arena.insert(&input, |_, _| Ok(()));
        assert!(failed.is_err());
        assert!(arena.storage.bytes.capacity() >= 3);
        assert_eq!(arena.storage.byte_len(), 0);
        assert_eq!(arena.len(), 0);

        let inserted: Result<(), BufferError> = arena.insert(&empty, |_, _| Ok(()));
        inserted.expect("empty record is admitted");
        assert_eq!(arena.len(), 1);
        assert_eq!(arena.storage.byte_len(), 0);

        FAIL_METADATA_RESERVATION.with(|fail| fail.set(true));
        let input = SeqRecordView::new(b"more bytes", b"", b"");
        let failed: Result<(), BufferError> = arena.insert(&input, |_, _| Ok(()));
        assert!(failed.is_err());
        assert_eq!(arena.len(), 1);
        assert_eq!(arena.storage.byte_len(), 0);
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
        let mut storage = SeqRecordArena::new();
        let arena: &mut Window = Window::borrow(&mut storage);

        let first: Result<(), BufferError> =
            arena.insert(&SeqRecordView::new(b"r1", b"ACGT", b"!!!!"), |_, _| Ok(()));
        first.expect("admit first");
        let second: Result<(), BufferError> =
            arena.insert(&SeqRecordView::new(b"r2", b"TGCA", b"####"), |_, _| Ok(()));
        second.expect("admit second");

        assert_eq!(arena.len(), 2);
        assert_eq!(arena.storage.byte_len(), 20);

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
        let mut storage = SeqRecordArena::new();
        let arena: &mut Window = Window::borrow(&mut storage);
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
        let mut storage = SeqRecordArena::with_capacity(128);
        let arena: &mut Window = Window::borrow(&mut storage);
        let initial_capacity = arena.storage.capacity();

        let result: Result<(), BufferError> =
            arena.insert(&SeqRecordView::new(b"r1", b"ACGT", b"!!!!"), |_, _| Ok(()));
        result.expect("admit record");
        arena.clear();

        assert!(arena.storage.is_empty());
        assert_eq!(arena.len(), 0);
        assert_eq!(arena.storage.capacity(), initial_capacity);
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
