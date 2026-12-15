use spillover::sorter::{ChunkBuffer, StageInput};

use super::*;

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
    assert_eq!(arena.items(), [checked]);
    assert_eq!(storage.byte_len(), checked.name().len());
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
