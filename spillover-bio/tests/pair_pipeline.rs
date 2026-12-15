//! Exercise paired-read sorting pipelines and error handling.

use std::{cmp::Ordering, convert::Infallible, error::Error, mem::size_of_val};

use spillover::{
    FanIn,
    compare::Compare,
    merge::{MergeConfig, MergeError},
    sorter::PushError,
};
use spillover_bio::{
    Builder, QualityPart,
    codec::{DryIceCodec, PairCodec},
    record::{ReadPair, SeqRecord, SeqRecordArena, SeqRecordParts, SeqRecordView},
    sort::{
        CompatibleWith, ILLUMINA_250_PAIR_ORDER, ILLUMINA_ORPHAN_PAIR_ORDER, ILLUMINA_PAIR_ORDER,
        PAIR_LENGTHS_ORDER, PAIR_NAME_ORDER, PAIR_QUALITY_ORDER, PAIR_SEQUENCE_EXACT_ORDER,
        Reverse,
    },
};

type TestResult = Result<(), Box<dyn Error>>;

#[test]
fn second_mate_quality_breaks_ties_across_intermediate_runs() -> TestResult {
    let mut config = MergeConfig::default();
    config.max_fan_in = FanIn::new(2).ok_or("invalid fan-in")?;
    let codec = DryIceCodec::new();
    let strict_order = ILLUMINA_PAIR_ORDER.then_by_quality();
    let optional_order = ILLUMINA_ORPHAN_PAIR_ORDER.then_by_quality();

    let mut strict = Builder::new()
        .codec(codec.pairs())
        .sort_by(strict_order)
        .merge_config(config.clone())
        .max_buffer_items(1)
        .build();
    let mut optional = Builder::new()
        .codec(codec.orphan_pairs())
        .sort_by(optional_order)
        .merge_config(config)
        .max_buffer_items(1)
        .build();

    for score in [b"I", b"!", b"#", b"I", b"!"] {
        let first = SeqRecord::new("r1", "C", "!");
        let second = SeqRecord::new("r2", "A", score);
        let pair = ReadPair::from_mates(first.clone(), second.clone());
        strict.push(pair)?;
        let unit = ReadPair::from_optional_mates(Some(first), Some(second)).ok_or("pair")?;
        optional.push(unit)?;
    }

    let mut strict_scores = Vec::new();
    for pair in strict.finish()? {
        strict_scores.extend_from_slice(pair?.r2().quality());
    }
    let mut optional_scores = Vec::new();
    for unit in optional.finish()? {
        let unit = unit?;
        let mate = unit.r2().as_ref().ok_or("lost mate")?;
        optional_scores.extend_from_slice(mate.quality());
    }
    if strict_scores != b"!!#II" || optional_scores != b"!!#II" {
        return Err(format!("unexpected R2 scores: {strict_scores:?}, {optional_scores:?}").into());
    }
    Ok(())
}

type Fields = (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>);

fn fields<R: QualityPart>(pair: &ReadPair<R>) -> Fields {
    (
        pair.r1().name().to_vec(),
        pair.r1().sequence().to_vec(),
        pair.r1().quality().to_vec(),
        pair.r2().name().to_vec(),
        pair.r2().sequence().to_vec(),
        pair.r2().quality().to_vec(),
    )
}

fn input_pairs() -> Vec<ReadPair<SeqRecord>> {
    let prefix = "A".repeat(152);
    let long_first = format!("{prefix}C");
    let long_second = format!("{prefix}G");
    let long_quality = "!".repeat(153);
    let inputs = [
        ("z/1", "AC", "zz", "z/2", "TT", "!!"),
        ("y/1", "AC", "AA", "y/2", "TT", "!!"),
        ("x/1", "AC", "AA", "x/2", "TT", "!!"),
        ("a/1", "AC", "!!", "a/2", "AA", "zz"),
        ("b/1", "AC", "!!", "b/2", "AC", "!!"),
        ("c/1", "ac", "!!", "c/2", "AA", "!!"),
        (
            "d/1",
            long_first.as_str(),
            long_quality.as_str(),
            "d/2",
            "T",
            "!",
        ),
        (
            "e/1",
            long_second.as_str(),
            long_quality.as_str(),
            "e/2",
            "A",
            "!",
        ),
        ("a/1", "AC", "!!", "a/2", "AA", "zz"),
        ("f/1", "N", "!", "f/2", "A", "!"),
    ];
    inputs
        .into_iter()
        .map(|(name1, sequence1, quality1, name2, sequence2, quality2)| {
            let r1 = SeqRecord::new(name1, sequence1, quality1);
            let r2 = SeqRecord::new(name2, sequence2, quality2);
            ReadPair::from_mates(r1, r2)
        })
        .collect()
}

fn verify_output<O: Compare<ReadPair<SeqRecord>>>(
    input: &[ReadPair<SeqRecord>],
    output: &[ReadPair<SeqRecord>],
    order: &O,
) {
    let mut original_fields: Vec<_> = input.iter().map(fields).collect();
    let mut output_fields: Vec<_> = output.iter().map(fields).collect();
    original_fields.sort_unstable();
    output_fields.sort_unstable();
    assert_eq!(original_fields, output_fields);
    for adjacent in output.windows(2) {
        if let [left, right] = adjacent {
            assert_ne!(order.compare(left, right), Ordering::Greater);
        }
    }
}

#[derive(Clone, Copy)]
struct PairTotalLength;

impl<R: SeqRecordParts> Compare<ReadPair<R>> for PairTotalLength {
    fn compare(&self, left: &ReadPair<R>, right: &ReadPair<R>) -> Ordering {
        let (left_low, left_carry) = left
            .r1()
            .sequence()
            .len()
            .overflowing_add(left.r2().sequence().len());
        let (right_low, right_carry) = right
            .r1()
            .sequence()
            .len()
            .overflowing_add(right.r2().sequence().len());
        let left_length = (left_carry, left_low);
        let right_length = (right_carry, right_low);
        left_length.cmp(&right_length)
    }
}

impl CompatibleWith<PairCodec<DryIceCodec>> for PairTotalLength {}

#[test]
fn built_in_orders_survive_multi_pass_merge() -> TestResult {
    let input = input_pairs();
    let mut merge_config = MergeConfig::default();
    merge_config.max_fan_in = FanIn::new(2).expect("fan-in must be at least two");

    let codec = DryIceCodec::new().pairs();

    macro_rules! check_order {
        ($builder:expr, $order:expr) => {{
            let mut sorter = $builder
                .max_buffer_items(1)
                .merge_config(merge_config.clone())
                .build();
            for pair in &input {
                sorter.push(pair.clone())?;
            }
            let output = sorter.finish()?;
            let collected: Result<Vec<_>, _> = output.collect();
            let collected = collected?;
            verify_output(&input, &collected, &$order);
        }};
    }

    check_order!(Builder::new().sort_by_illumina_pairs(), ILLUMINA_PAIR_ORDER);
    check_order!(
        Builder::new().codec(codec).sort_by(ILLUMINA_250_PAIR_ORDER),
        ILLUMINA_250_PAIR_ORDER
    );
    check_order!(
        Builder::new().sort_by_pair_sequence_exact(),
        PAIR_SEQUENCE_EXACT_ORDER
    );
    check_order!(Builder::new().sort_by_pair_name(), PAIR_NAME_ORDER);
    check_order!(
        Builder::new()
            .codec(codec)
            .sort_by_unkeyed(PAIR_QUALITY_ORDER),
        PAIR_QUALITY_ORDER
    );
    check_order!(
        Builder::new()
            .codec(codec)
            .sort_by_unkeyed(PAIR_LENGTHS_ORDER),
        PAIR_LENGTHS_ORDER
    );
    check_order!(
        Builder::new().codec(codec).sort_by_unkeyed(PairTotalLength),
        PairTotalLength
    );
    let quality = ILLUMINA_PAIR_ORDER.then_by_quality();
    check_order!(Builder::new().codec(codec).sort_by(quality), quality);
    let exact = PAIR_SEQUENCE_EXACT_ORDER.then_by_quality();
    check_order!(Builder::new().codec(codec).sort_by_unkeyed(exact), exact);
    let reversed = Reverse(ILLUMINA_PAIR_ORDER);
    check_order!(Builder::new().codec(codec).sort_by(reversed), reversed);
    let reversed_twice = Reverse(Reverse(ILLUMINA_PAIR_ORDER));
    check_order!(
        Builder::new().codec(codec).sort_by(reversed_twice),
        reversed_twice
    );
    Ok(())
}

#[test]
fn odd_physical_blocks_and_mixed_output_keep_whole_pairs() -> TestResult {
    let input = input_pairs();
    let codec = DryIceCodec::new().with_block_records(3).pairs();
    let mut sorter = Builder::new()
        .codec(codec)
        .sort_by_illumina_pairs()
        .max_buffer_items(2)
        .build();
    for pair in &input {
        sorter.push(pair.clone())?;
    }
    let mut output = sorter.finish()?;
    let first = output.next().expect("nonempty output")?;
    let mut collected = vec![first];
    output.items().try_for_each(|pair| {
        collected.push(pair.clone());
        Ok::<(), Infallible>(())
    })?;
    verify_output(&input, &collected, &ILLUMINA_PAIR_ORDER);
    Ok(())
}

#[test]
fn measured_budget_supports_keyed_and_unkeyed_pairs() -> TestResult {
    let input = input_pairs();
    let mut keyed = Builder::new()
        .sort_by_illumina_pairs()
        .measured_budget(2048)
        .build();
    let mut unkeyed = Builder::new()
        .sort_by_pair_sequence_exact()
        .measured_budget(2048)
        .build();
    for pair in &input {
        keyed.push(pair.clone())?;
        unkeyed.push(pair.clone())?;
    }
    let keyed_output = keyed.finish()?;
    let keyed_collected: Result<Vec<_>, _> = keyed_output.collect();
    let keyed_collected = keyed_collected?;
    verify_output(&input, &keyed_collected, &ILLUMINA_PAIR_ORDER);
    let unkeyed_output = unkeyed.finish()?;
    let unkeyed_collected: Result<Vec<_>, _> = unkeyed_output.collect();
    let unkeyed_collected = unkeyed_collected?;
    verify_output(&input, &unkeyed_collected, &PAIR_SEQUENCE_EXACT_ORDER);
    Ok(())
}

fn pair_with_name_lengths(r1_length: usize, r2_length: usize) -> ReadPair<SeqRecord> {
    let r1_name = vec![b'a'; r1_length];
    let r2_name = vec![b'b'; r2_length];
    let r1 = SeqRecord::new(r1_name, b"A", b"!");
    let r2 = SeqRecord::new(r2_name, b"T", b"!");
    ReadPair::from_mates(r1, r2)
}

#[test]
fn measured_pair_admission_counts_both_asymmetric_mate_heaps() {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    assert!(manifest.is_file());
    let mut merge_config = MergeConfig::default();
    merge_config.temp_dir = Some(manifest);
    merge_config.write_buffer_bytes = 0;

    // Names do not enlarge the Illumina key. Each pair fits alone, but two
    // exceed 1 MiB only when BOTH mate payloads are counted. Omitting either
    // mate leaves at most 800 KiB, comfortably below the spill threshold.
    macro_rules! check_admission {
        ($builder:expr) => {{
            for (r1_length, r2_length) in [(200 * 1024, 400 * 1024), (400 * 1024, 200 * 1024)] {
                let mut sorter = $builder
                    .sort_with_sequential()
                    .merge_config(merge_config.clone())
                    .measured_budget(1024 * 1024)
                    .build();
                sorter.push(pair_with_name_lengths(r1_length, r2_length)).expect("admit first pair");
                let result = sorter.push(pair_with_name_lengths(r1_length, r2_length));
                assert!(
                    matches!(result, Err(spillover::sorter::PushError::Run(MergeError::Io(_)))),
                    "two asymmetric pairs must trigger a spill: R1={r1_length}, R2={r2_length}, result={result:?}"
                );
            }
            for (r1_length, r2_length) in [(1, 1), (1, 400 * 1024), (400 * 1024, 1)] {
                let mut control = $builder
                    .sort_with_sequential()
                    .merge_config(merge_config.clone())
                    .measured_budget(1024 * 1024)
                    .build();
                control.push(pair_with_name_lengths(r1_length, r2_length)).expect("admit first control");
                control.push(pair_with_name_lengths(r1_length, r2_length)).expect("admit second control");
            }
        }};
    }

    check_admission!(Builder::new().sort_by_illumina_pairs());
    check_admission!(Builder::new().sort_by_pair_sequence_exact());
}

#[test]
fn measured_pairs_allow_one_oversized_item_and_spill_it() {
    let input = pair_with_name_lengths(1, 2 * 1024 * 1024);
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    assert!(manifest.is_file());
    let mut failing_config = MergeConfig::default();
    failing_config.temp_dir = Some(manifest);
    failing_config.write_buffer_bytes = 0;

    macro_rules! check_oversized {
        ($builder:expr, $order:expr) => {{
            let mut failing = $builder
                .sort_with_sequential()
                .merge_config(failing_config.clone())
                .measured_budget(1024 * 1024)
                .build();
            let result = failing.push(input.clone());
            assert!(
                matches!(
                    result,
                    Err(spillover::sorter::PushError::Run(MergeError::Io(_)))
                ),
                "oversized first pair must attempt a spill, got {result:?}"
            );

            let mut valid_config = MergeConfig::default();
            valid_config.write_buffer_bytes = 0;
            let mut sorter = $builder
                .sort_with_sequential()
                .merge_config(valid_config)
                .measured_budget(1024 * 1024)
                .build();
            sorter.push(input.clone()).expect("admit oversized pair");
            let output = sorter.finish().expect("finish sorter");
            let collected: Result<Vec<_>, _> = output.collect();
            let collected = collected.expect("collect sorted pairs");
            verify_output(std::slice::from_ref(&input), &collected, &$order);
        }};
    }

    check_oversized!(Builder::new().sort_by_illumina_pairs(), ILLUMINA_PAIR_ORDER);
    check_oversized!(
        Builder::new().sort_by_pair_sequence_exact(),
        PAIR_SEQUENCE_EXACT_ORDER
    );
}

struct ExactEncodedLength;

impl<R: SeqRecordParts + ?Sized> Compare<R> for ExactEncodedLength {
    fn compare(&self, left: &R, right: &R) -> Ordering {
        left.sequence().len().cmp(&right.sequence().len())
    }
}

// Deliberately no raw-codec grant: explicit configuration must stand alone.
impl CompatibleWith<DryIceCodec<dryice::TwoBitExactCodec>> for ExactEncodedLength {}

fn build_generic_pair_order<O>(order: O)
where
    O: CompatibleWith<PairCodec<DryIceCodec>> + Compare<ReadPair<SeqRecord>>,
{
    let _sorter = Builder::new()
        .codec(DryIceCodec::new().pairs())
        .sort_by_unkeyed(order)
        .max_buffer_items(2)
        .build();
}

#[test]
fn standalone_build_infers_input_without_push_or_output_annotations() {
    let _single_keyed = Builder::new().sort_by_illumina().build();
    let _single_unkeyed = Builder::new().sort_by_exact_sequence().build();
    let _pair_keyed = Builder::new().sort_by_illumina_pairs().build();
    let _pair_unkeyed = Builder::new().sort_by_pair_sequence_exact().build();
    let order = PairTotalLength;
    let _custom_pair = Builder::new()
        .codec(DryIceCodec::new().pairs())
        .sort_by_unkeyed(order)
        .build();
    let order = Reverse(ILLUMINA_PAIR_ORDER);
    let _reverse_pair = Builder::new()
        .codec(DryIceCodec::new().pairs())
        .sort_by(order)
        .build();
    let order = Reverse(PairTotalLength);
    let _reverse_custom = Builder::new()
        .codec(DryIceCodec::new().pairs())
        .sort_by_unkeyed(order)
        .build();
    let order = Reverse(Reverse(PairTotalLength));
    let _nested_reverse = Builder::new()
        .codec(DryIceCodec::new().pairs())
        .sort_by_unkeyed(order)
        .build();
    let order = ExactEncodedLength;
    let _explicit_only = Builder::new()
        .codec(DryIceCodec::new().two_bit_exact())
        .sort_by_unkeyed(order)
        .build();
    let order = Reverse(ExactEncodedLength);
    let _reverse_explicit_only = Builder::new()
        .codec(DryIceCodec::new().two_bit_exact())
        .sort_by_unkeyed(order)
        .build();
    build_generic_pair_order(PairTotalLength);
    build_generic_pair_order(Reverse(PairTotalLength));
    build_generic_pair_order(Reverse(Reverse(PairTotalLength)));
}

#[test]
fn strict_arenas_accept_borrowed_pairs_without_losing_mate_roles() -> TestResult {
    let mut arena = SeqRecordArena::new();
    let mut borrowed = Builder::new()
        .sort_by_illumina_pairs()
        .arena(&mut arena)
        .max_buffer_items(1)
        .build();
    let mut owned = Builder::new()
        .owned_arena()
        .sort_by_pair_name()
        .measured_budget(1)
        .build();

    for (name, base) in [(b"z", b"A"), (b"a", b"T")] {
        let first = SeqRecordView::new(name, base, b"!");
        let second = SeqRecordView::new(b"mate", b"C", b"#");
        let pair = ReadPair::from_mates(first, second);
        borrowed.push(&pair)?;
        owned.push(&pair)?;
    }
    let sequences = borrowed.finish()?.collect::<Result<Vec<_>, _>>()?;
    let mut names = owned.finish()?.collect::<Result<Vec<_>, _>>()?;
    names.reverse();
    if sequences != names || sequences.len() != 2 {
        return Err("unexpected pair order".into());
    }
    for pair in sequences {
        if pair.r2().name() != b"mate" || pair.r2().quality() != b"#" {
            return Err("pair lost its second read".into());
        }
    }
    Ok(())
}

#[test]
fn measured_pair_arena_charges_payload_metadata_and_one_pair_view() {
    let mut config = MergeConfig::default();
    config.temp_dir = Some(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml"));
    config.write_buffer_bytes = 0;
    let first = SeqRecordView::new(b"r1", b"A", b"!");
    let second = SeqRecordView::new(b"r2", b"GT", b"##");
    let pair = ReadPair::from_mates(first, second);
    let metadata_bytes = 2 * size_of::<[usize; 4]>();
    let view_bytes = size_of_val(&pair);
    let peak = 10 + metadata_bytes + view_bytes;

    for limit in [peak, peak + 1] {
        let mut arena = SeqRecordArena::new();
        let mut sorter = Builder::new()
            .sort_by_pair_name()
            .arena(&mut arena)
            .merge_config(config.clone())
            .measured_budget(limit)
            .build();
        let result = sorter.push(&pair);
        if limit == peak {
            assert!(matches!(result, Err(PushError::Run(MergeError::Io(_)))));
        } else {
            result.expect("one pair fits without spilling");
        }
        drop(sorter);
        assert_eq!(arena.byte_len(), 10);
    }
}
