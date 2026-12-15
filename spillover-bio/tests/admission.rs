//! End-to-end admission, spill and extension checks.

use dryice::DryIceError;
use spillover::{
    FanIn, MergeConfig, MergeError,
    compare::Compare,
    sorter::{Buffer, PushError},
};
use spillover_bio::{
    AdmitRecord, Builder, DryIceCodec, HasQuality, InMemoryBuilder, NoQuality, QualityPart,
    ReadPair, SeqRecord, SeqRecordArena, SeqRecordParts, SeqRecordView, ValidationError,
    codec::FastaCodec,
    radix::RadixThenRefine,
    sort::{
        AdmissionError, CompatibleWith, ILLUMINA_ORDER, LENGTH_ORDER, LONG_READ_ORDER, NAME_ORDER,
        PAIRED_END_ORDER, Reverse,
    },
};
use std::{cell::Cell, cmp::Ordering};

#[test]
fn unsorted_reads_preserve_field_boundaries_and_insertion_order() {
    let mut arena = SeqRecordArena::new();
    let empty = SeqRecordView::new(b"", b"", b"");
    let fastq = SeqRecordView::new(b"z description", b"AC", b"#!");
    let protein = SeqRecordView::from_sequence(b"a", b"mKw*");
    let rows = [empty, fastq, empty, protein, empty];
    for row in rows {
        arena.push(&row).expect("append read");
    }

    assert_eq!(arena.reads().len(), rows.len());
    assert!(arena.reads().eq(rows));
    let suffix = arena.reads().skip(2);
    assert!(suffix.eq([empty, protein, empty]));
    for (index, row) in rows.into_iter().enumerate().rev() {
        assert_eq!(arena.get_read(index), Some(row));
    }
    assert_eq!(arena.get_read(rows.len()), None);
    assert_eq!(arena.get_read(usize::MAX), None);

    let capacity = arena.capacity();
    arena.clear();
    assert!(arena.is_empty());
    assert_eq!(arena.byte_len(), 0);
    assert_eq!(arena.get_read(0), None);

    let mut sequence = *b"AC";
    let input = SeqRecordView::new(fastq.name(), &sequence, fastq.quality());
    arena.push(&input).expect("reuse arena");
    sequence.fill(b'T');
    assert_eq!(arena.get_read(0), Some(fastq));
    assert_eq!(arena.capacity(), capacity);
}

#[test]
fn retained_pair_counts_once_but_exposes_both_reads() {
    let mut arena = SeqRecordArena::new();
    let first = SeqRecordView::new(b"z", b"A", b"!");
    let mate = SeqRecordView::new(b"a", b"GC", b"##");
    let pair = ReadPair::from_mates(first, mate);
    let builder = Builder::new().sort_by_pair_name();
    let mut sorter = builder.arena(&mut arena).build();
    sorter.push(&pair).expect("stage pair");
    drop(sorter);

    assert_eq!(arena.len(), 1);
    assert_eq!(arena.reads().len(), 2);
    assert_eq!(arena.get_read(1), Some(mate));
    arena.push(&first).expect("append singleton");
    assert_eq!(arena.len(), 2);
    assert!(arena.reads().eq([first, mate, first]));

    let builder = Builder::new().sort_by_pair_name();
    let mut next = builder.arena(&mut arena).build();
    next.push(&pair).expect("new sorter clears previous batch");
    let mut output = next.finish().expect("finish pair");
    let decoded = output.next().expect("one pair").expect("decode pair");
    assert_eq!(decoded.r1().as_view(), first);
    assert_eq!(decoded.r2().as_view(), mate);
    assert!(output.next().is_none());
    assert!(arena.is_empty());
}

struct Row<'a> {
    header: &'a [u8],
    bases: &'a [u8],
    captures: &'a Cell<usize>,
    checks: &'a Cell<usize>,
}

impl AdmitRecord for Row<'_> {
    type Error = ValidationError;
    fn admission_fields(&self) -> SeqRecordView<'_> {
        self.captures.set(self.captures.get().saturating_add(1));
        SeqRecordView::from_sequence(self.header, self.bases)
    }
    fn validate_fasta(&self, fields: SeqRecordView<'_>) -> Result<(), Self::Error> {
        self.checks.set(self.checks.get().saturating_add(1));
        SeqRecord::validate_fasta(fields)
    }
}

macro_rules! checked_fasta {
    ($test:ident, $order:ident, $limit:ident) => {
        #[test]
        fn $test() {
            let mut arena = SeqRecordArena::new();
            let mut merge = MergeConfig::default();
            merge.max_fan_in = FanIn::new(2).expect("invalid fan-in");
            let codec = DryIceCodec::new().fasta().with_block_records(1);
            #[cfg(feature = "zstd")]
            let codec = codec.compressed();
            let mut sorter = Builder::new()
                .$order(LENGTH_ORDER)
                .codec(codec)
                .arena(&mut arena)
                .$limit(1)
                .merge_config(merge)
                .build();

            let captures = Cell::new(0);
            let checks = Cell::new(0);
            let row = |header, bases| Row {
                header,
                bases,
                captures: &captures,
                checks: &checks,
            };
            let rejection = sorter.push(&row(b"bad", b""));
            assert!(matches!(
                rejection,
                Err(AdmissionError::Validation(ValidationError::Empty))
            ));
            sorter
                .push(&row(b"long\xff desc", b"aCgTn"))
                .expect("stage record");
            sorter.push(&row(b"protein", b"MW*")).expect("stage record");
            let middle = SeqRecordView::new(b"checked", b"xY", &[])
                .try_into_fasta()
                .expect("valid FASTA");
            sorter.push_checked(middle).expect("stage record");
            sorter.push(&row(b"short", b"R")).expect("stage record");
            sorter.push(&row(b"more", b"XYZ*")).expect("stage record");
            let mut stream = sorter.finish().expect("finish");
            assert!(arena.is_empty());
            for (header, seq) in [
                (b"short".as_slice(), b"R".as_slice()),
                (b"checked", b"xY"),
                (b"protein", b"MW*"),
                (b"more", b"XYZ*"),
                (b"long\xff desc", b"aCgTn"),
            ] {
                let record: SeqRecord<NoQuality> =
                    stream.next().expect("missing row").expect("decode");
                assert_eq!((record.name(), record.sequence()), (header, seq));
            }
            assert!(stream.next().is_none());
            assert_eq!((captures.get(), checks.get()), (5, 5));
        }
    };
}

checked_fasta!(checked_fasta_keyed_items, sort_by, max_buffer_items);
checked_fasta!(checked_fasta_keyed_bytes, sort_by, measured_budget);
checked_fasta!(
    checked_fasta_unkeyed_items,
    sort_by_unkeyed,
    max_buffer_items
);
checked_fasta!(
    checked_fasta_unkeyed_bytes,
    sort_by_unkeyed,
    measured_budget
);

struct BySequence;
impl<R: SeqRecordParts + ?Sized> Compare<R> for BySequence {
    fn compare(&self, left: &R, right: &R) -> Ordering {
        left.sequence().cmp(right.sequence())
    }
}

impl CompatibleWith<FastaCodec> for BySequence {}

#[test]
fn generic_order_works_in_memory_and_on_disk() {
    let a = SeqRecord::new(b"a", b"a", b"")
        .try_into_fasta()
        .expect("valid FASTA");
    let z = SeqRecord::new(b"z", b"z", b"")
        .try_into_fasta()
        .expect("valid FASTA");
    let mut reads = vec![z, a];
    InMemoryBuilder::new()
        .sort_by(BySequence)
        .sort_slice(&mut reads);
    assert_eq!(reads.first().expect("missing").name(), b"a");
    let codec = DryIceCodec::new().fasta();
    let mut sorter = Builder::new()
        .codec(codec)
        .sort_by_unkeyed(BySequence)
        .max_buffer_items(1)
        .build();
    for record in reads.into_iter().rev() {
        sorter.push_checked(record.as_view()).expect("stage record");
    }
    let mut output = sorter.finish().expect("finish");
    for name in [b"a", b"z"] {
        let record = output.next().expect("missing").expect("decode");
        assert_eq!(record.name(), name);
    }
    assert!(output.next().is_none());
}

struct BadHook;
impl AdmitRecord for BadHook {
    type Error = ValidationError;
    fn admission_fields(&self) -> SeqRecordView<'_> {
        SeqRecordView::new(b"name", &[], &[])
    }
    fn validate_fasta(&self, _: SeqRecordView<'_>) -> Result<(), Self::Error> {
        Ok(())
    }
}

#[test]
fn checked_readback_rejects_faulty_safe_hook() {
    let mut arena = SeqRecordArena::new();
    let codec = DryIceCodec::new().fasta();
    let mut sorter = Builder::new()
        .codec(codec)
        .sort_by_name()
        .arena(&mut arena)
        .build();
    sorter.push(&BadHook).expect("stage record");
    let error = match sorter.finish() {
        Err(error) => error,
        Ok(mut stream) => stream
            .next()
            .expect("silently lost malformed record")
            .expect_err("malformed record returned"),
    };
    assert!(matches!(
        error,
        MergeError::Codec(DryIceError::MissingRequiredField { field: "sequence" })
    ));
}

#[test]
fn quality_admission_is_separate_from_unchecked_conversion() {
    let empty = SeqRecord::new(b"read", b"", b"");
    assert_eq!(
        SeqRecordView::admit_fastq(&empty),
        Err(ValidationError::Empty)
    );
    let native = dryice::SeqRecord::try_from(empty);
    assert!(native.is_ok());

    let raw = SeqRecord::new(b"read", b"Ac", b"!!");
    let checked = SeqRecordView::admit_fastq(&raw).expect("valid");
    assert_eq!(checked.quality(), b"!!");
    assert_eq!(checked.sequence().as_ptr(), raw.sequence().as_ptr());
}

#[test]
fn dropped_unchecked_and_checked_sorts_cannot_relabel_leftovers() {
    let mut arena = SeqRecordArena::with_capacity(4096);
    let capacity = arena.capacity();
    let raw = SeqRecordView::new(b"old", b"AA", b"!!");
    let unchecked = Builder::new().sort_by_name();
    let mut first = unchecked.arena(&mut arena).build();
    first.push(&raw).expect("stage unchecked");
    drop(first);
    assert_eq!(arena.byte_len(), 7);

    let codec = DryIceCodec::new().fasta();
    let mut second = Builder::new()
        .arena(&mut arena)
        .sort_by_name()
        .codec(codec)
        .build();
    let row = SeqRecordView::from_sequence(b"fresh", b"xY");
    second.push(&row).expect("stage checked");
    let mut output = second.finish().expect("finish");
    let record: SeqRecord<NoQuality> = output.next().expect("fresh row").expect("decode");
    assert_eq!(record.name(), b"fresh");
    assert!(output.next().is_none());

    let mut third = Builder::new()
        .codec(codec)
        .arena(&mut arena)
        .sort_by_length()
        .build();
    third.push(&row).expect("stage checked");
    drop(third);
    assert_eq!(arena.byte_len(), 7);

    let mut memory = InMemoryBuilder::new()
        .sort_by_name()
        .arena(&mut arena)
        .build();
    memory.push(&raw).expect("stage raw in memory");
    let mut views = memory.finish();
    let view = views.next().expect("raw view").expect("infallible");
    assert_eq!(view.quality(), b"!!");
    assert!(views.next().is_none());
    drop(views);
    assert_eq!(arena.capacity(), capacity);
}

#[test]
fn failed_spill_does_not_seed_a_checked_sort() {
    let mut arena = SeqRecordArena::default();
    let unchecked = Builder::new().sort_by_name();
    let mut first = unchecked.arena(&mut arena).build();
    let invalid = SeqRecordView::new(b"old", b"AA", b"!");
    first.push(&invalid).expect("unchecked staging");
    assert!(matches!(
        first.finish(),
        Err(MergeError::Codec(
            DryIceError::MismatchedSequenceAndQualityLengths { .. }
        ))
    ));
    assert_eq!(arena.byte_len(), 6);

    let codec = DryIceCodec::new().fasta();
    let next = Builder::new()
        .codec(codec)
        .arena(&mut arena)
        .sort_by_name()
        .build();
    assert_eq!(next.finish().expect("finish empty").count(), 0);
    assert!(arena.is_empty());
}

#[test]
fn only_building_resets_a_zero_byte_record() {
    let mut arena = SeqRecordArena::with_capacity(128);
    let capacity = arena.capacity();
    let mut memory = InMemoryBuilder::new()
        .sort_by_name()
        .arena(&mut arena)
        .build();
    let empty = SeqRecordView::new(b"", b"", b"");
    memory.push(&empty).expect("stage zero-byte row");
    assert_eq!(memory.finish().count(), 1);

    let codec = DryIceCodec::new().fasta();
    let builder = Builder::new().sort_by_name();
    let configured = builder.arena(&mut arena).codec(codec);
    drop(configured);
    assert_eq!(arena.byte_len(), 0);
    assert_eq!(arena.len(), 1);
    assert!(!arena.is_empty());
    assert!(!Buffer::is_empty(&arena));

    let next = Builder::new()
        .sort_by_name()
        .codec(codec)
        .arena(&mut arena)
        .build();
    assert_eq!(next.finish().expect("empty checked sort").count(), 0);
    assert!(arena.is_empty());
    assert_eq!(arena.capacity(), capacity);
}

struct Read<'a> {
    fields: SeqRecordView<'a>,
    captures: Cell<usize>,
    checks: Cell<usize>,
}

impl AdmitRecord for Read<'_> {
    type Error = ValidationError;

    fn admission_fields(&self) -> SeqRecordView<'_> {
        self.captures.set(self.captures.get().saturating_add(1));
        self.fields
    }

    fn validate_fastq(&self, _: SeqRecordView<'_>) -> Result<(), Self::Error> {
        self.checks.set(self.checks.get().saturating_add(1));
        Ok(())
    }
}

macro_rules! checked_fastq {
    ($test:ident, $order:ident, $limit:ident) => {
        #[test]
        fn $test() {
            let mut arena = SeqRecordArena::new();
            let mut merge = MergeConfig::default();
            merge.max_fan_in = FanIn::new(2).expect("fan-in");
            let codec = DryIceCodec::new().checked_fastq().with_block_records(1);
            #[cfg(feature = "zstd")]
            let codec = codec.compressed();
            let mut sorter = Builder::new()
                .arena(&mut arena)
                .$order(LENGTH_ORDER)
                .codec(codec)
                .merge_config(merge)
                .$limit(1)
                .build();

            let empty = SeqRecordView::new(b"empty", b"", b"");
            let short = SeqRecordView::new(b"missing", b"AA", b"!");
            assert!(matches!(
                sorter.push(&empty),
                Err(AdmissionError::Validation(ValidationError::Empty))
            ));
            assert!(matches!(
                sorter.push(&short),
                Err(AdmissionError::Validation(ValidationError::Length))
            ));

            let read = Read {
                fields: SeqRecordView::new(b"id\xff desc", b"x", b"!"),
                captures: Cell::new(0),
                checks: Cell::new(0),
            };
            sorter.push(&read).expect("first raw record");
            let other = SeqRecordView::new(b"second", b"Ac", b"!I");
            let checked = other.try_into_fastq().expect("valid");
            sorter.push_checked(checked).expect("checked input");
            for (seq, quality) in [
                (b"ACT".as_slice(), b"123".as_slice()),
                (b"AGcT", b"1234"),
                (b"acGTA", b"12345"),
            ] {
                let row = SeqRecordView::new(b"read", seq, quality);
                sorter.push(&row).expect("unchecked input");
            }

            let mut output = sorter.finish().expect("merge");
            assert!(arena.is_empty());
            let first: SeqRecord<HasQuality> = output.next().expect("first").expect("decode");
            assert_eq!(first.name(), b"id\xff desc");
            assert_eq!(first.sequence(), b"x");
            assert_eq!(first.quality(), b"!");
            let mut remaining = Vec::new();
            output
                .items()
                .try_for_each(|record| {
                    remaining.push((record.sequence().to_vec(), record.quality().to_vec()));
                    Ok::<(), std::convert::Infallible>(())
                })
                .expect("borrowed traversal");
            assert_eq!(remaining.len(), 4);
            assert_eq!(remaining.first(), Some(&(b"Ac".to_vec(), b"!I".to_vec())));
            assert_eq!(
                remaining.last(),
                Some(&(b"acGTA".to_vec(), b"12345".to_vec()))
            );
            assert_eq!((read.captures.get(), read.checks.get()), (1, 1));

            let mut next = Builder::new()
                .sort_by_name()
                .arena(&mut arena)
                .codec(codec)
                .build();
            next.push_checked(first.as_view())
                .expect("preserved evidence");
            assert_eq!(next.finish().expect("second sort").count(), 1);
        }
    };
}

checked_fastq!(checked_fastq_keyed_items, sort_by, max_buffer_items);
checked_fastq!(checked_fastq_keyed_bytes, sort_by, measured_budget);
checked_fastq!(
    checked_fastq_unkeyed_items,
    sort_by_unkeyed,
    max_buffer_items
);
checked_fastq!(
    checked_fastq_unkeyed_bytes,
    sort_by_unkeyed,
    measured_budget
);

#[test]
fn checked_fastq_readback_is_structural_and_unchecked_behavior_survives() {
    let mut arena = SeqRecordArena::new();
    let codec = DryIceCodec::new();
    let empty = Read {
        fields: SeqRecordView::new(b"name", b"", b""),
        captures: Cell::new(0),
        checks: Cell::new(0),
    };
    let mut checked = Builder::new()
        .codec(codec.checked_fastq())
        .sort_by_length()
        .arena(&mut arena)
        .build();
    checked.push(&empty).expect("custom hook replaces defaults");
    let err = match checked.finish() {
        Err(error) => error,
        Ok(mut output) => output
            .next()
            .expect("record present")
            .expect_err("invalid checked read"),
    };
    assert!(matches!(
        err,
        MergeError::Codec(DryIceError::MissingRequiredField { field: "sequence" })
    ));
    assert_eq!((empty.captures.get(), empty.checks.get()), (1, 1));

    let mut ordinary = Builder::new()
        .codec(codec)
        .sort_by_length()
        .arena(&mut arena)
        .build();
    ordinary
        .push(&empty.fields)
        .expect("matching empty lengths");
    let mut output = ordinary.finish().expect("unchecked sort");
    let unchecked: SeqRecord = output.next().expect("record").expect("decode");
    assert_eq!(unchecked.as_view(), empty.fields);
}

#[test]
fn bad_hook_cannot_bypass_fastq_write_integrity() {
    let mut arena = SeqRecordArena::new();
    let codec = DryIceCodec::new().checked_fastq();
    let mut sorter = Builder::new()
        .sort_by_name()
        .arena(&mut arena)
        .codec(codec)
        .build();
    let bad = Read {
        fields: SeqRecordView::new(b"read", b"AA", b"!"),
        captures: Cell::new(0),
        checks: Cell::new(0),
    };
    sorter.push(&bad).expect("replacement hook admits");
    assert!(matches!(
        sorter.finish(),
        Err(MergeError::Codec(
            DryIceError::MismatchedSequenceAndQualityLengths { .. }
        ))
    ));
    assert_eq!((bad.captures.get(), bad.checks.get()), (1, 1));
}

#[test]
fn owned_checked_records_retain_their_state_between_sorts() {
    let codec = DryIceCodec::new().checked_fastq();
    let mut by_length = Builder::new()
        .sort_by_length()
        .max_buffer_items(1)
        .codec(codec)
        .build();
    for (name, seq, quality) in [("a", "Ac", "!!"), ("b", "x", "I")] {
        let raw = SeqRecord::new(name, seq, quality);
        let admitted = raw.try_into_fastq().expect("valid owned input");
        by_length
            .push_checked(admitted.as_view())
            .expect("stage checked input");
    }
    let mut by_name = Builder::new()
        .codec(codec)
        .sort_by_unkeyed(spillover_bio::sort::NAME_ORDER)
        .max_buffer_items(1)
        .build();

    let mut lengths = Vec::new();
    for item in by_length.finish().expect("length order") {
        let record: SeqRecord<HasQuality> = item.expect("checked output");
        lengths.push(record.sequence().len());
        by_name
            .push_checked(record.as_view())
            .expect("reuse owned record");
    }
    assert_eq!(lengths, [1, 2]);

    let mut names = by_name.finish().expect("name order");
    let first: SeqRecord<HasQuality> = names.next().expect("first").expect("decode");
    let second: SeqRecord<HasQuality> = names.next().expect("second").expect("decode");
    assert_eq!(
        (first.name(), first.quality()),
        (b"a".as_slice(), b"!!".as_slice())
    );
    assert_eq!(
        (second.name(), second.quality()),
        (b"b".as_slice(), b"I".as_slice())
    );
    assert!(names.next().is_none());
}

#[test]
fn checked_spill_errors_preserve_core_recovery_across_limits() {
    let mut arena = SeqRecordArena::new();
    let codec = DryIceCodec::new().checked_fastq();

    macro_rules! exercise {
        ($order:ident, $limit:ident) => {{
            let mut sorter = Builder::new()
                .codec(codec)
                .$order(LENGTH_ORDER)
                .$limit(1)
                .arena(&mut arena)
                .build();
            let bad = Read {
                fields: SeqRecordView::new(b"bad", b"AA", b"!"),
                captures: Cell::new(0),
                checks: Cell::new(0),
            };
            let error = sorter.push(&bad).expect_err("failed postflush");
            let AdmissionError::Core(PushError::Run(MergeError::Codec(error))) = error else {
                panic!("expected a Core codec error");
            };
            assert!(matches!(
                error,
                DryIceError::MismatchedSequenceAndQualityLengths { .. }
            ));
            assert_eq!((bad.captures.get(), bad.checks.get()), (1, 1));
            drop(sorter);
            assert_eq!(arena.len(), 1);
            let next = Builder::new()
                .arena(&mut arena)
                .$order(LENGTH_ORDER)
                .$limit(1)
                .codec(codec)
                .build();
            assert_eq!(next.finish().expect("reuse").count(), 0);
        }};
    }
    exercise!(sort_by, max_buffer_items);
    exercise!(sort_by, measured_budget);
    exercise!(sort_by_unkeyed, max_buffer_items);
    exercise!(sort_by_unkeyed, measured_budget);
}

macro_rules! check_mode {
    ($arena:ident, $order:ident, $limit:ident, $codec:ident, $convert:ident, $fasta:literal,
        $dedup:ident, $expected:expr) => {{
        let mut merge = MergeConfig::default();
        merge.max_fan_in = FanIn::new(2).expect("fan-in");
        let codec = DryIceCodec::new().$codec().with_block_records(1);
        #[cfg(feature = "zstd")]
        let codec = codec.compressed();
        #[cfg(all(not(feature = "zstd"), feature = "lz4"))]
        let codec = codec.compression(spillover_bio::codec::Compression::Lz4);
        #[cfg(all(not(feature = "zstd"), not(feature = "lz4"), feature = "snappy"))]
        let codec = codec.compression(spillover_bio::codec::Compression::Snappy);
        let builder = Builder::new()
            .$dedup()
            .codec(codec)
            .$order(NAME_ORDER)
            .merge_config(merge)
            .$limit(1);
        let mut sorter = builder.arena(&mut $arena).build();
        let rows = dedup_inputs($fasta);
        for row in &rows {
            if row.name() == b"b" {
                let checked = row.as_view().$convert().expect("checked");
                sorter.push_checked(checked).expect("stage");
            } else {
                sorter.push(row).expect("raw");
            }
        }
        let mut output = sorter.finish().expect("merge");
        let first = output.next().expect("first").expect("decode");
        assert_eq!(first.name(), b"a");
        let mut names = Vec::new();
        output
            .items()
            .try_for_each(|record| {
                names.extend_from_slice(record.name());
                Ok::<(), std::convert::Infallible>(())
            })
            .expect("borrowed");
        assert_eq!(names, $expected);

        let mut default = Builder::new()
            .$order(NAME_ORDER)
            .codec(codec)
            .$limit(1)
            .$dedup()
            .build();
        for raw in rows {
            let row = raw.$convert().expect("admit");
            default.push_checked(row.as_view()).expect("stage checked");
        }
        let mut output = default.finish().expect("merge");
        let first = output.next().expect("first").expect("decode");
        assert_eq!(first.name(), b"a");
        let mut names = Vec::new();
        for record in output {
            names.extend_from_slice(record.expect("owned record").name());
        }
        assert_eq!(names, $expected);
    }};
}

macro_rules! checked_dedup {
    ($test:ident, $order:ident, $limit:ident) => {
        #[test]
        fn $test() {
            let mut arena = SeqRecordArena::new();
            check_mode!(
                arena,
                $order,
                $limit,
                fasta,
                try_into_fasta,
                true,
                dedup_by_name,
                b"bcdef"
            );
            check_mode!(
                arena,
                $order,
                $limit,
                fasta,
                try_into_fasta,
                true,
                dedup_by_sequence,
                b"cde"
            );
            check_mode!(
                arena,
                $order,
                $limit,
                checked_fastq,
                try_into_fastq,
                false,
                dedup_by_name,
                b"bcdef"
            );
            check_mode!(
                arena,
                $order,
                $limit,
                checked_fastq,
                try_into_fastq,
                false,
                dedup_by_sequence,
                b"cde"
            );
            check_mode!(
                arena,
                $order,
                $limit,
                checked_fastq,
                try_into_fastq,
                false,
                dedup_by_sequence_and_quality,
                b"bcde"
            );
        }
    };
}

fn dedup_inputs(fasta: bool) -> [SeqRecord; 7] {
    let rows = [
        (b"f", b"aC", b"!!"),
        (b"c", b"xy", b"!!"),
        (b"a", b"Ac", b"!!"),
        (b"d", b"Ac", b"!!"),
        (b"b", b"Ac", b"##"),
        (b"a", b"Ac", b"!!"),
        (b"e", b"aC", b"!!"),
    ];
    rows.map(|(name, seq, quality)| {
        let bytes: &[u8] = if fasta { &[] } else { quality };
        SeqRecord::new(name, seq, bytes)
    })
}

checked_dedup!(checked_dedup_keyed_items, sort_by, max_buffer_items);
checked_dedup!(checked_dedup_keyed_bytes, sort_by, measured_budget);
checked_dedup!(
    checked_dedup_unkeyed_items,
    sort_by_unkeyed,
    max_buffer_items
);
checked_dedup!(
    checked_dedup_unkeyed_bytes,
    sort_by_unkeyed,
    measured_budget
);

#[test]
fn fasta_dedup_orders_whole_headers_or_sequences_in_memory() {
    let raw = [
        (b"id\xff aa", b"Ac"),
        (b"id\xff ab", b"Ac"),
        (b"id\xff aa", b"aC"),
    ];
    let mut rows = raw
        .map(|(name, sequence)| {
            SeqRecordView::from_sequence(name, sequence)
                .try_into_fasta()
                .expect("FASTA")
        })
        .to_vec();

    let mut by_name = rows.clone();
    InMemoryBuilder::new()
        .dedup_by_name()
        .sort_by_name()
        .sort_vec(&mut by_name);
    assert_eq!(by_name.len(), 2);

    InMemoryBuilder::new()
        .sort_by(BySequence)
        .dedup_by_sequence()
        .sort_vec(&mut rows);
    assert_eq!(rows.len(), 2);
    assert_eq!(rows.first().expect("first").sequence(), b"Ac");
    assert_eq!(rows.last().expect("last").sequence(), b"aC");
}

#[test]
fn packed_and_exact_fasta_are_distinct_and_group_complete_sequences() {
    let mut arena = SeqRecordArena::new();
    let codec = DryIceCodec::new().fasta();
    let mut packed = Builder::new()
        .sort_by_illumina()
        .codec(codec)
        .arena(&mut arena)
        .max_buffer_items(96)
        .dedup_by_sequence()
        .build();
    let mut exact = Builder::new()
        .sort_by_exact_sequence()
        .codec(codec)
        .max_buffer_items(96)
        .dedup_by_sequence()
        .build();
    let mut memory = Vec::new();
    for seq in [b"N", b"C", b"a", b"A"].into_iter().cycle().take(288) {
        let view = SeqRecordView::from_sequence(b"name", seq);
        packed.push(&view).expect("stage");
        let row = SeqRecord::new(b"name", seq, b"")
            .try_into_fasta()
            .expect("valid");
        exact.push_checked(row.as_view()).expect("admit");
        memory.push(row);
    }
    InMemoryBuilder::new()
        .sort_by_illumina()
        .dedup_by_sequence()
        .sort_vec(&mut memory);
    let from_runs = packed
        .finish()
        .expect("merge")
        .collect::<Result<Vec<_>, _>>()
        .expect("read");
    assert_eq!(memory, from_runs);
    let bytes: Vec<_> = memory
        .iter()
        .flat_map(SeqRecord::sequence)
        .copied()
        .collect();
    assert_eq!(bytes, b"ANaC");
    let mut bases = Vec::new();
    exact
        .finish()
        .expect("merge")
        .items()
        .try_for_each(|item| {
            bases.extend_from_slice(item.sequence());
            Ok::<(), std::convert::Infallible>(())
        })
        .expect("visit");
    assert_eq!(bases, b"ACNa");
}

#[test]
fn sequence_orders_do_not_read_unselected_fields() {
    struct Bases(&'static [u8]);
    impl SeqRecordParts for Bases {
        fn name(&self) -> &[u8] {
            panic!("unexpected header comparison")
        }
        fn sequence(&self) -> &[u8] {
            self.0
        }
    }
    impl QualityPart for Bases {
        fn quality(&self) -> &[u8] {
            panic!("unexpected quality comparison")
        }
    }
    let same = Bases(b"AC");
    let different = Bases(b"Ag");
    let order = ILLUMINA_ORDER;
    assert_eq!(order.compare(&same, &same), Ordering::Equal);
    assert_eq!(PAIRED_END_ORDER.compare(&same, &same), Ordering::Equal);
    assert_eq!(LONG_READ_ORDER.compare(&same, &same), Ordering::Equal);
    assert_eq!(order.unkeyed().compare(&same, &same), Ordering::Equal);
    let refined = order.then_by_quality();
    assert_eq!(refined.compare(&same, &different), Ordering::Less);
    assert_eq!(refined.unkeyed().compare(&same, &different), Ordering::Less);
    let a = SeqRecordView::new(b"z", b"x", b"!");
    let b = SeqRecordView::new(b"a", b"x", b"I");
    assert_eq!(order.compare(&a, &b), Ordering::Equal);
    assert_eq!(refined.compare(&a, &b), Ordering::Less);
    assert_eq!(refined.unkeyed().compare(&a, &b), Ordering::Less);
    assert_eq!(
        order.unkeyed().then_by_quality().compare(&a, &b),
        Ordering::Less
    );
    assert_eq!(Reverse(refined).compare(&a, &b), Ordering::Greater);
}

#[test]
fn packed_width_determines_where_raw_bytes_take_over() {
    // A packed 'a' precedes 'C', but in raw byte order 'C' precedes 'a'.
    for (prefix, middle) in [(152, Ordering::Less), (256, Ordering::Greater)] {
        let shared = "A".repeat(prefix);
        let left = SeqRecord::new("left", format!("{shared}a"), "");
        let right = SeqRecord::new("right", format!("{shared}C"), "");
        assert_eq!(ILLUMINA_ORDER.compare(&left, &right), Ordering::Greater);
        assert_eq!(PAIRED_END_ORDER.compare(&left, &right), middle);
        assert_eq!(LONG_READ_ORDER.compare(&left, &right), Ordering::Less);
    }
}

#[test]
fn fasta_encodings_survive_intermediate_merges_without_quality() {
    let mut merge = MergeConfig::default();
    merge.max_fan_in = FanIn::new(2).expect("fan-in");
    let mut arena = SeqRecordArena::new();
    let fasta = DryIceCodec::new().fasta().with_block_records(2);

    macro_rules! check {
        ($codec:expr, $header:expr) => {{
            let codec = $codec;
            let mut keyed = Builder::new()
                .codec(codec)
                .sort_by_illumina()
                .arena(&mut arena)
                .max_buffer_items(1)
                .merge_config(merge.clone())
                .build();

            let mut ordinary = Builder::new()
                .sort_by_unkeyed(LENGTH_ORDER.unkeyed())
                .codec(codec)
                .max_buffer_items(1)
                .merge_config(merge.clone())
                .build();

            for len in (1..=9).rev() {
                let sequence = vec![b'A'; len];
                let view = SeqRecordView::from_sequence(b"read desc", &sequence);
                keyed.push(&view).expect("admit");

                let checked = view.try_into_fasta().expect("valid");
                ordinary.push_checked(checked).expect("push");
            }

            let mut output = ordinary.finish().expect("unkeyed merge");
            let mut lengths = Vec::new();
            keyed
                .finish()
                .expect("keyed merge")
                .items()
                .try_for_each(|item| {
                    let row: SeqRecord<NoQuality> =
                        output.next().expect("expected row").expect("decode");
                    let len = item.sequence().len();
                    assert_eq!(item.name(), $header);
                    assert_eq!(item.sequence(), vec![b'A'; len]);
                    assert_eq!(row.name(), item.name());
                    assert_eq!(row.sequence(), item.sequence());
                    lengths.push(len);
                    Ok::<(), std::convert::Infallible>(())
                })
                .expect("visit");
            assert!(output.next().is_none());
            assert_eq!(lengths, [1, 2, 3, 4, 5, 6, 7, 8, 9]);
        }};
    }

    macro_rules! names {
        ($codec:expr) => {
            check!($codec, b"read desc");
            check!($codec.split_names(), b"read desc");
            check!($codec.omit_names(), b"");
        };
    }

    names!(fasta);
    names!(fasta.two_bit_exact());
    names!(fasta.two_bit_lossy_n());
}

#[test]
fn memory_fasta_admission_validates_once_then_reuses_the_arena_for_fastq() {
    let mut arena = SeqRecordArena::new();
    let captures = Cell::new(0);
    let checks = Cell::new(0);
    let row = Row {
        header: b"mixed case protein",
        bases: b"mK*",
        captures: &captures,
        checks: &checks,
    };

    let mut proteins = InMemoryBuilder::new()
        .sort_by_exact_sequence()
        .arena(&mut arena)
        .fasta()
        .dedup_by_sequence()
        .build();

    let invalid = SeqRecordView::new(b"q", b"A", b"!");
    let rejection = proteins.push(&invalid);
    assert!(matches!(
        rejection,
        Err(AdmissionError::Validation(
            ValidationError::UnexpectedQuality
        ))
    ));

    proteins.push(&row).expect("admit raw");
    let checked = SeqRecordView::admit_fasta(&row).expect("check once");
    proteins.push_checked(checked).expect("do not replay");
    assert_eq!((captures.get(), checks.get()), (2, 2));

    let mut output = proteins.finish();
    let view: SeqRecordView<'_, NoQuality> = output.next().expect("first").expect("read");
    assert_eq!(view.name(), b"mixed case protein");
    assert_eq!(view.sequence(), b"mK*");
    assert!(output.next().is_none());

    let mut reads = InMemoryBuilder::new()
        .arena(&mut arena)
        .checked_fastq()
        .sort_by(ILLUMINA_ORDER.then_by_quality())
        .chunk_sort(RadixThenRefine)
        .dedup_by_sequence_and_quality()
        .build();

    let bad = SeqRecordView::new(b"short", b"AC", b"!");
    let rejection = reads.push(&bad);
    assert!(matches!(
        rejection,
        Err(AdmissionError::Validation(ValidationError::Length))
    ));

    let good = invalid.try_into_fastq().expect("valid FASTQ");
    reads.push_checked(good).expect("already checked");
    for quality in [b"I", b"!", b"#"].into_iter().cycle().take(192) {
        let raw = SeqRecordView::new(b"fastq", b"A", quality);
        reads.push(&raw).expect("stage FASTQ");
    }

    let mut output = reads.finish();
    let first: SeqRecordView<'_, HasQuality> = output.next().expect("first").expect("read");
    assert_eq!(first.quality(), b"!");
    let mut scores = Vec::new();
    output
        .items()
        .try_for_each(|record| {
            scores.extend_from_slice(record.quality());
            Ok::<(), std::convert::Infallible>(())
        })
        .expect("visit remaining");
    assert_eq!(scores, b"#I");
}

#[test]
fn checked_memory_views_can_feed_spill_runs_before_reusing_the_source_arena() {
    let mut source = SeqRecordArena::new();
    let mut batch = InMemoryBuilder::new()
        .arena(&mut source)
        .fasta()
        .sort_by_name()
        .build();
    for (header, bases) in [(b"a", b"mK*"), (b"b", b"AcT"), (b"c", b"XYZ")] {
        let row = SeqRecordView::from_sequence(header, bases);
        batch.push(&row).expect("admit");
    }

    let codec = DryIceCodec::new().fasta();
    #[cfg(feature = "zstd")]
    let codec = codec.compressed();
    let mut sorter = Builder::new()
        .codec(codec)
        .sort_by_exact_sequence()
        .max_buffer_items(2)
        .build();
    for row in batch.finish() {
        let view = row.expect("memory output");
        sorter.push_checked(view).expect("copy checked view");
    }

    // Replace the source bytes while the last spill window is still live.
    let mut next = InMemoryBuilder::new()
        .arena(&mut source)
        .sort_by_name()
        .build();
    next.push(&SeqRecord::new("replacement", "A", "!"))
        .expect("reuse");
    let mut output = sorter.finish().expect("merge");
    for sequence in [b"AcT", b"XYZ", b"mK*"] {
        let row: SeqRecord<NoQuality> = output.next().expect("record").expect("decode");
        assert_eq!(row.sequence(), sequence);
    }
    assert!(output.next().is_none());
}

#[test]
fn memory_checked_hook_replaces_defaults_without_a_transport_check() {
    let mut arena = SeqRecordArena::new();
    let mut sorter = InMemoryBuilder::new()
        .sort_by_name()
        .arena(&mut arena)
        .fasta()
        .build();
    sorter
        .push(&BadHook)
        .expect("override permits empty sequence");
    let mut output = sorter.finish();
    let empty = output.next().expect("admitted").expect("view");
    assert!(empty.sequence().is_empty());
    assert!(output.next().is_none());
}
