use spillover::dedup::AdjacentDeduplicator;

use crate::record::{QualityPart, SeqRecordParts};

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
///
/// Where Bio 1 exposed `RecordRepresentative` by name, use
/// `<RecordDedup as AdjacentDeduplicator<R>>::Representative` for record type `R`.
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SeqRecord;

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
        let empty = SeqRecord::new(b"", b"", b"");
        let long = SeqRecord::new(b"long-name", b"ACGTACGT", b"!!!!!!!!");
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
        let first = SeqRecord::new(b"long-name", b"ACGTACGT", b"!!!!!!!!");
        let second = SeqRecord::new(b"x", b"C", b"#");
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
        let record = SeqRecord::new(b"name", b"AC", b"!#");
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
            SeqRecord::new(b"long-name", b"ACGTACGT", b"!!!!!!!!"),
            SeqRecord::new(b"", b"C", b"#"),
            SeqRecord::new(b"another-long-name", b"TTTTTTTTTT", b"##########"),
            SeqRecord::new(b"", b"", b""),
            SeqRecord::new(b"last", b"G", b"!"),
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
}
