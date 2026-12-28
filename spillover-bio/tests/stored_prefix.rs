//! A shorter stored key must not shorten the complete sequence comparison.

use std::error::Error;

use spillover::{FanIn, chunk::Sequential, compare::Compare, key::DeriveKey, merge::MergeConfig};
use spillover_bio::{
    Builder, DryIceCodec, InMemoryBuilder, ReadPair, SeqRecord, SeqRecordView,
    radix::RadixThenRefine,
    sort::{
        ILLUMINA_ORDER, ILLUMINA_ORPHAN_PAIR_ORDER, ILLUMINA_PAIR_ORDER, OrphanPairSequenceOrder,
        PairSequenceOrder, Reverse, SequenceOrder, StoredPrefix,
    },
};

type TestResult = Result<(), Box<dyn Error>>;

fn read(name: &str, sequence: &str, quality: u8) -> SeqRecord {
    let scores = vec![quality; sequence.len()];
    SeqRecord::new(name, sequence, scores)
}

#[test]
fn packed_order_can_disagree_with_raw_bytes_after_the_prefix() {
    let compact: StoredPrefix<SequenceOrder<38>, 8> = ILLUMINA_ORDER.stored_prefix();
    for offset in [31, 32, 33, 151, 152] {
        let shared = "A".repeat(offset);
        let ambiguous = read("z", &format!("{shared}N"), b'F');
        let cytosine = read("a", &format!("{shared}C"), b'!');
        let left = compact.derive_key(&ambiguous);
        let right = compact.derive_key(&cytosine);
        assert_eq!(left == right, offset >= 32);
        // N packs as A, but sorts after C once exact bytes decide.
        let order = compact.compare(&ambiguous, &cytosine);
        assert_eq!(order.is_lt(), offset < 152);
        assert_eq!(order.is_gt(), offset >= 152);
    }
}

// Keep the concrete builder and codec types inferred at each call site.
macro_rules! check_paths {
    ($input:ident, $expected:ident, $order:expr, $codec:expr, $algorithm:expr) => {{
        let order = $order;
        let mut memory = $input.clone();
        InMemoryBuilder::new()
            .sort_by(order)
            .chunk_sort($algorithm)
            .sort_slice(&mut memory);
        assert_eq!(memory, $expected);

        let mut config = MergeConfig::default();
        config.max_fan_in = FanIn::new(2).ok_or("invalid fan-in")?;
        let mut sorter = Builder::new()
            .sort_by(order)
            .codec($codec)
            .chunk_sort($algorithm)
            .max_buffer_items(80)
            .merge_config(config)
            .build();
        for item in &$input {
            sorter.push(item)?;
        }
        let output = sorter.finish()?.collect::<Result<Vec<_>, _>>()?;
        assert_eq!(output, $expected);
    }};
}

macro_rules! check_directions {
    ($input:ident, $full:expr, $compact:expr, $codec:expr, $algorithm:expr) => {{
        let original = $full.then_by_quality().then_by_name();
        let compact = $compact.then_by_quality().then_by_name();
        let mut expected = $input.clone();
        expected.sort_by(|left, right| original.compare(left, right));
        check_paths!($input, expected, compact, $codec, $algorithm);
        expected.reverse();
        check_paths!($input, expected, Reverse(compact), $codec, Sequential);
    }};
}

#[test]
fn single_read_radix_uses_stored_width_and_refines_ties() -> TestResult {
    // Each complete run exceeds the radix insertion threshold.
    let shared = "A".repeat(32);
    let mut reads = Vec::new();
    for id in 0..80 {
        let name = id.to_string();
        for suffix in ["C", "N", "a", "T"] {
            let sequence = format!("{shared}{suffix}");
            reads.push(read(&name, &sequence, b'!'));
        }
        reads.push(read(&name, "G", b'F'));
    }
    let prefix: StoredPrefix<SequenceOrder<38>, 8> = ILLUMINA_ORDER.stored_prefix();
    let radix: RadixThenRefine<8> = RadixThenRefine;
    check_directions!(reads, ILLUMINA_ORDER, prefix, DryIceCodec::new(), radix);
    Ok(())
}

#[test]
fn pair_prefixes_preserve_mate_presence_quality_and_name_across_runs() -> TestResult {
    let shared = "A".repeat(32);
    let mut optional = Vec::new();
    let mut required = Vec::new();
    for id in 0..16 {
        let name = id.to_string();
        for sequence in [
            format!("{shared}C"),
            format!("{shared}N"),
            format!("{shared}a"),
            "G".to_owned(),
        ] {
            for score in [b'F', b'!'] {
                let first = read(&name, &sequence, score);
                for mate in [None, Some(""), Some("C"), Some("N")] {
                    let second = mate.map(|bases| read(&name, bases, score));
                    if let Some(record) = &second {
                        required.push(ReadPair::from_mates(first.clone(), record.clone()));
                    }
                    let pair = ReadPair::from_optional_mates(Some(first.clone()), second);
                    optional.push(pair.ok_or("missing first mate")?);
                }
            }
        }
    }
    let codec = DryIceCodec::new();
    let paired: StoredPrefix<PairSequenceOrder<38>, 8> = ILLUMINA_PAIR_ORDER.stored_prefix();
    check_directions!(
        required,
        ILLUMINA_PAIR_ORDER,
        paired,
        codec.pairs(),
        Sequential
    );
    let mixed: StoredPrefix<OrphanPairSequenceOrder<38>, 8> =
        ILLUMINA_ORPHAN_PAIR_ORDER.stored_prefix();
    check_directions!(
        optional,
        ILLUMINA_ORPHAN_PAIR_ORDER,
        mixed,
        codec.orphan_pairs(),
        Sequential
    );
    Ok(())
}

#[test]
fn fasta_prefix_with_a_byte_budget_needs_no_quality() -> TestResult {
    let prefix: StoredPrefix<SequenceOrder<38>, 1> = ILLUMINA_ORDER.stored_prefix();
    let codec = DryIceCodec::new().fasta();
    let mut sorter = Builder::new()
        .sort_by(prefix)
        .codec(codec)
        .measured_budget(1)
        .build();
    for sequence in [b"AAAAC", b"AAAAN"] {
        let input = SeqRecordView::from_sequence(b"read", sequence);
        sorter.push(&input)?;
    }
    let records = sorter.finish()?.collect::<Result<Vec<_>, _>>()?;
    let sequences: Vec<_> = records.iter().map(SeqRecord::sequence).collect();
    if sequences != [b"AAAAN", b"AAAAC"] {
        return Err("FASTA prefix tie did not use the full packed order".into());
    }
    Ok(())
}

#[test]
fn zero_bytes_make_every_stored_key_tie() {
    let prefix: StoredPrefix<SequenceOrder<38>, 0> = ILLUMINA_ORDER.stored_prefix();
    let left = read("c", "C", b'!');
    let right = read("t", "T", b'!');
    assert_eq!(prefix.derive_key(&left), prefix.derive_key(&right));
    assert!(prefix.compare(&left, &right).is_lt());
}

#[test]
fn zero_width_refines_across_runs() -> TestResult {
    let mut reads = Vec::new();
    for id in 0..100 {
        let name = id.to_string();
        for base in ["C", "N", "T"] {
            reads.push(read(&name, base, b'!'));
        }
    }
    let prefix: StoredPrefix<SequenceOrder<38>, 0> = ILLUMINA_ORDER.stored_prefix();
    let radix: RadixThenRefine<0> = RadixThenRefine;
    check_directions!(reads, ILLUMINA_ORDER, prefix, DryIceCodec::new(), radix);
    Ok(())
}
