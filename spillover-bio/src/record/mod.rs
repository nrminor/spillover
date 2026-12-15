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

use std::marker::PhantomData;

use dryice::SeqRecordLike;
use get_size2::GetSize;
use spillover::sorter::BufferError;

pub(crate) use arena::{Storage, Window};

mod arena;
#[cfg(test)]
mod tests;

pub use arena::SeqRecordArena;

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
/// This crate owns the type to decouple the public API from dryice's semver.
/// Records taken from a pair cursor can retain capacity from a larger read.
/// [`GetSize`] includes this spare capacity.
#[derive(Debug, Clone, PartialEq, Eq, GetSize)]
pub struct SeqRecord<S = Unchecked> {
    bytes: Vec<u8>,
    name_len: usize,
    sequence_len: usize,
    state: PhantomData<S>,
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

    pub(crate) fn refill(previous: Option<Self>, read: &(impl QualityPart + ?Sized)) -> Self {
        let storage = previous.map_or_else(Vec::new, |record| record.bytes);
        Self::copy_into(storage, read.name(), read.sequence(), read.quality())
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
        Self::copy_into(Vec::new(), name, sequence, quality)
    }

    fn copy_into(mut bytes: Vec<u8>, name: &[u8], sequence: &[u8], quality: &[u8]) -> Self {
        let name_len = name.len();
        let sequence_len = sequence.len();

        // Three independently borrowed slices can have a combined length that
        // does not fit in one allocation.
        #[allow(clippy::expect_used)]
        let total_len = checked_payload_len(0, name_len, sequence_len, quality.len())
            .expect("combined record field lengths must fit in usize");
        // A small change in header length shouldn't double every open run's buffers.
        bytes.clear();
        bytes.reserve_exact(total_len);
        bytes.extend_from_slice(name);
        bytes.extend_from_slice(sequence);
        bytes.extend_from_slice(quality);

        Self {
            bytes,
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
