//! Exercise mixed singleton and pair sorting through Bio builders.

use std::{
    cmp::Ordering,
    convert::Infallible,
    error::Error,
    io::{self, Write},
    path::Path,
};

use spillover::{
    AdjacentDedup, FanIn, SortedItemsError,
    compare::Compare,
    merge::{MergeConfig, MergeError},
    sorter::PushError,
};
use spillover_bio::{
    Builder, QualityPart,
    codec::{DryIceCodec, OrphanPairCodec},
    record::{ReadPair, SeqRecord, SeqRecordArena, SeqRecordParts, SeqRecordView},
    sort::{
        CompatibleWith, ILLUMINA_250_ORPHAN_PAIR_ORDER, ILLUMINA_ORPHAN_PAIR_ORDER,
        KeyedArenaSorter, ORPHAN_PAIR_LENGTHS_ORDER, ORPHAN_PAIR_NAME_ORDER,
        ORPHAN_PAIR_QUALITY_ORDER, ORPHAN_PAIR_SEQUENCE_EXACT_ORDER, OrphanPairSequenceOrder,
        Reverse, ThenName, ThenQuality, in_memory::Builder as MemoryBuilder,
    },
};

#[test]
fn standalone_tolerant_build_infers_input_without_push() {
    let order = ILLUMINA_ORPHAN_PAIR_ORDER;
    let _keyed = Builder::new()
        .sort_by(order)
        .codec(DryIceCodec::new().orphan_pairs())
        .build();
    let order = ORPHAN_PAIR_SEQUENCE_EXACT_ORDER;
    let _unkeyed = Builder::new()
        .codec(DryIceCodec::new().orphan_pairs())
        .sort_by_unkeyed(order)
        .build();
    let order = ILLUMINA_ORPHAN_PAIR_ORDER;
    let _limited = Builder::new()
        .codec(DryIceCodec::new().orphan_pairs())
        .sort_by(order)
        .max_buffer_items(1)
        .build();
    let order = Reverse(Reverse(ILLUMINA_ORPHAN_PAIR_ORDER));
    let _reverse = Builder::new()
        .codec(DryIceCodec::new().orphan_pairs())
        .sort_by(order)
        .build();
}

type Unit = ReadPair<SeqRecord, Option<SeqRecord>>;
type TestResult = Result<(), Box<dyn Error>>;
type Fields = (Vec<u8>, Vec<u8>, Vec<u8>);
type Snapshot = (Fields, Option<Fields>);

#[derive(Clone, Copy)]
struct PrimaryName;

impl<R: SeqRecordParts> Compare<ReadPair<R, Option<R>>> for PrimaryName {
    fn compare(&self, left: &ReadPair<R, Option<R>>, right: &ReadPair<R, Option<R>>) -> Ordering {
        let left_name = left.r1().name();
        let right_name = right.r1().name();
        left_name.cmp(right_name)
    }
}

impl CompatibleWith<OrphanPairCodec<DryIceCodec>> for PrimaryName {}

fn generic_extension<O>(order: O)
where
    O: CompatibleWith<OrphanPairCodec<DryIceCodec>>
        + Compare<Unit>
        + for<'view> Compare<ReadPair<SeqRecordView<'view>, Option<SeqRecordView<'view>>>>,
{
    let _limited = Builder::new()
        .codec(DryIceCodec::new().orphan_pairs())
        .sort_by_unkeyed(order)
        .max_buffer_items(2)
        .build();
}

fn generic_default_extension<O>(order: O)
where
    O: CompatibleWith<OrphanPairCodec<DryIceCodec>>
        + Compare<Unit>
        + for<'view> Compare<ReadPair<SeqRecordView<'view>, Option<SeqRecordView<'view>>>>,
{
    let _sorter = Builder::new()
        .codec(DryIceCodec::new().orphan_pairs())
        .sort_by_unkeyed(order)
        .build();
}

#[test]
fn custom_optional_pair_order_builds_through_generic_helper() {
    generic_extension(PrimaryName);
    generic_default_extension(PrimaryName);
    let order = PrimaryName;
    let _default = Builder::new()
        .codec(DryIceCodec::new().orphan_pairs())
        .sort_by_unkeyed(order)
        .build();
    let order = PrimaryName;
    let _limited = Builder::new()
        .codec(DryIceCodec::new().orphan_pairs())
        .sort_by_unkeyed(order)
        .max_buffer_items(2)
        .build();
    let order = Reverse(PrimaryName);
    let _reverse = Builder::new()
        .codec(DryIceCodec::new().orphan_pairs())
        .sort_by_unkeyed(order)
        .build();
    let order = Reverse(Reverse(PrimaryName));
    let _nested = Builder::new()
        .codec(DryIceCodec::new().orphan_pairs())
        .sort_by_unkeyed(order)
        .max_buffer_items(2)
        .build();
    let records: Vec<Unit> = Vec::new();
    let _memory = MemoryBuilder::new()
        .sort_by(PrimaryName)
        .build_from(records);
}

fn read(name: &str, sequence: &str, quality: u8) -> SeqRecord {
    let scores = vec![quality; sequence.len()];
    SeqRecord::new(name, sequence, scores)
}

fn make_unit(
    name: &str,
    sequence: &str,
    quality: u8,
    second: Option<(&str, &str, u8)>,
) -> Option<Unit> {
    let first = read(name, sequence, quality);
    let second = second.map(|(name, sequence, quality)| read(name, sequence, quality));
    ReadPair::from_optional_mates(Some(first), second)
}

fn fixture() -> Option<Vec<Unit>> {
    let prefix = "A".repeat(256);
    let long_c = format!("{prefix}C");
    let long_g = format!("{prefix}G");
    let duplicate = make_unit("dup", "AC", b'!', Some(("mate", "G", b'#')))?;
    Some(vec![
        make_unit("z", "T", b'z', None)?,
        duplicate.clone(),
        make_unit("b", "AC", b'!', None)?,
        make_unit("a", "AC", b'#', Some(("second", "A", b'!')))?,
        make_unit("fold", "a", b'!', None)?,
        make_unit("ambiguous", "N", b'!', Some(("other", "C", b'!')))?,
        make_unit("long-c", &long_c, b'!', None)?,
        make_unit("long-g", &long_g, b'!', Some(("long-mate", "T", b'!')))?,
        duplicate,
        ReadPair::from_optional_mates(None, Some(read("r2-only", "G", b'!')))?,
    ])
}

fn fields<R: QualityPart>(record: &R) -> Fields {
    (
        record.name().to_vec(),
        record.sequence().to_vec(),
        record.quality().to_vec(),
    )
}

fn snapshot<R: QualityPart>(unit: &ReadPair<R, Option<R>>) -> Snapshot {
    (fields(unit.r1()), unit.r2().as_ref().map(fields))
}

#[derive(Clone, Copy)]
enum Projection {
    Packed(usize),
    Exact,
    Name,
    Quality,
    Length,
}

type ReferenceKey = (Vec<u8>, Vec<u8>, Option<Vec<u8>>);

fn reference_key(unit: &Unit, projection: Projection) -> ReferenceKey {
    let first = unit.r1();
    let second = unit.r2().as_ref();
    let second_seq = second.map(|r| r.sequence().to_vec());
    let second_qual = second.map(|r| r.quality().to_vec());
    let second_name = second.map(|r| r.name().to_vec());
    match projection {
        Projection::Packed(width) => {
            let mut packed = vec![0u8; width];
            for (slot, chunk) in packed.iter_mut().zip(first.sequence().chunks(4)) {
                for (base, shift) in chunk.iter().zip([6, 4, 2, 0]) {
                    let bits = match base {
                        b'C' | b'c' => 1,
                        b'G' | b'g' => 2,
                        b'T' | b't' => 3,
                        _ => 0,
                    };
                    *slot |= bits << shift;
                }
            }
            (packed, first.sequence().to_vec(), second_seq)
        }
        Projection::Exact => (Vec::new(), first.sequence().to_vec(), second_seq),
        Projection::Name => (Vec::new(), first.name().to_vec(), second_name),
        Projection::Quality => (Vec::new(), first.quality().to_vec(), second_qual),
        Projection::Length => {
            let leading = first.sequence().len().to_be_bytes().to_vec();
            let mate = second.map(|r| r.sequence().len().to_be_bytes().to_vec());
            (Vec::new(), leading, mate)
        }
    }
}

fn verify(input: &[Unit], output: &[Unit], projection: Projection, reverse: bool) {
    let mut original: Vec<_> = input.iter().map(snapshot).collect();
    let mut actual: Vec<_> = output.iter().map(snapshot).collect();
    original.sort_unstable();
    actual.sort_unstable();
    assert_eq!(actual, original);
    for pair in output.windows(2) {
        if let [left, right] = pair {
            let left_key = reference_key(left, projection);
            let right_key = reference_key(right, projection);
            if reverse {
                assert!(left_key >= right_key);
            } else {
                assert!(left_key <= right_key);
            }
        }
    }
}

macro_rules! check_orphan_merge {
    ($input:expr, $config:expr, $builder:expr, $projection:expr, $reverse:expr) => {{
        let mut sorter = $builder
            .max_buffer_items(1)
            .merge_config($config.clone())
            .build();
        for item in &$input {
            sorter.push(item)?;
        }
        let output: Result<Vec<_>, _> = sorter.finish()?.collect();
        let output = output?;
        verify(&$input, &output, $projection, $reverse);
    }};
}

#[test]
fn mixed_units_survive_fan_in_two_intermediate_merges() -> TestResult {
    let input = fixture().ok_or("fixture")?;
    let mut config = MergeConfig::default();
    config.max_fan_in = FanIn::new(2).ok_or("fan in")?;
    let codec = DryIceCodec::new().with_block_records(1).orphan_pairs();

    check_orphan_merge!(
        input,
        config,
        Builder::new()
            .codec(codec)
            .sort_by(ILLUMINA_ORPHAN_PAIR_ORDER),
        Projection::Packed(38),
        false
    );
    check_orphan_merge!(
        input,
        config,
        Builder::new()
            .codec(codec)
            .sort_by(ILLUMINA_250_ORPHAN_PAIR_ORDER),
        Projection::Packed(64),
        false
    );
    check_orphan_merge!(
        input,
        config,
        Builder::new()
            .codec(codec)
            .sort_by_unkeyed(ORPHAN_PAIR_SEQUENCE_EXACT_ORDER),
        Projection::Exact,
        false
    );
    check_orphan_merge!(
        input,
        config,
        Builder::new()
            .codec(codec)
            .sort_by_unkeyed(ORPHAN_PAIR_NAME_ORDER),
        Projection::Name,
        false
    );
    check_orphan_merge!(
        input,
        config,
        Builder::new()
            .codec(codec)
            .sort_by_unkeyed(ORPHAN_PAIR_QUALITY_ORDER),
        Projection::Quality,
        false
    );
    check_orphan_merge!(
        input,
        config,
        Builder::new()
            .codec(codec)
            .sort_by_unkeyed(ORPHAN_PAIR_LENGTHS_ORDER),
        Projection::Length,
        false
    );
    Ok(())
}

#[test]
fn reversed_mixed_units_survive_fan_in_two_intermediate_merges() -> TestResult {
    let input = fixture().ok_or("fixture")?;
    let mut config = MergeConfig::default();
    config.max_fan_in = FanIn::new(2).ok_or("fan in")?;
    let codec = DryIceCodec::new().with_block_records(1).orphan_pairs();

    check_orphan_merge!(
        input,
        config,
        Builder::new()
            .codec(codec)
            .sort_by(Reverse(ILLUMINA_ORPHAN_PAIR_ORDER)),
        Projection::Packed(38),
        true
    );
    check_orphan_merge!(
        input,
        config,
        Builder::new()
            .codec(codec)
            .sort_by(Reverse(ILLUMINA_250_ORPHAN_PAIR_ORDER)),
        Projection::Packed(64),
        true
    );
    check_orphan_merge!(
        input,
        config,
        Builder::new()
            .codec(codec)
            .sort_by_unkeyed(Reverse(ORPHAN_PAIR_SEQUENCE_EXACT_ORDER)),
        Projection::Exact,
        true
    );
    check_orphan_merge!(
        input,
        config,
        Builder::new()
            .codec(codec)
            .sort_by_unkeyed(Reverse(ORPHAN_PAIR_NAME_ORDER)),
        Projection::Name,
        true
    );
    check_orphan_merge!(
        input,
        config,
        Builder::new()
            .codec(codec)
            .sort_by_unkeyed(Reverse(ORPHAN_PAIR_QUALITY_ORDER)),
        Projection::Quality,
        true
    );
    check_orphan_merge!(
        input,
        config,
        Builder::new()
            .codec(codec)
            .sort_by_unkeyed(Reverse(ORPHAN_PAIR_LENGTHS_ORDER)),
        Projection::Length,
        true
    );
    check_orphan_merge!(
        input,
        config,
        Builder::new()
            .codec(codec)
            .sort_by(Reverse(Reverse(ILLUMINA_ORPHAN_PAIR_ORDER))),
        Projection::Packed(38),
        false
    );
    Ok(())
}

#[test]
fn memory_borrowed_slice_and_external_paths_preserve_mixed_units() -> TestResult {
    let input = fixture().ok_or("fixture")?;
    let order = ORPHAN_PAIR_SEQUENCE_EXACT_ORDER;
    let mut memory = MemoryBuilder::new().sort_by(order).build();
    let mut external = Builder::new()
        .codec(DryIceCodec::new().orphan_pairs())
        .sort_by_unkeyed(order)
        .max_buffer_items(100)
        .build();
    for item in &input {
        memory.push(item.clone())?;
        external.push(item)?;
    }
    let memory_output: Result<Vec<_>, _> = memory.finish().collect();
    let memory_output = memory_output?;
    let external_output: Result<Vec<_>, _> = external.finish()?.collect();
    let external_output = external_output?;
    verify(&input, &memory_output, Projection::Exact, false);
    verify(&input, &external_output, Projection::Exact, false);
    assert_same(&memory_output, &external_output);

    let mut borrowed: Vec<_> = input
        .iter()
        .map(|item| {
            let first = item.r1().as_view();
            let second = item.r2().as_ref().map(SeqRecord::as_view);
            ReadPair::from_optional_mates(Some(first), second)
        })
        .collect::<Option<_>>()
        .ok_or("borrowed fixture")?;
    MemoryBuilder::new()
        .sort_by(order)
        .sort_slice(&mut borrowed);
    let borrowed_fields: Vec<_> = borrowed.iter().map(snapshot).collect();
    let owned_fields: Vec<_> = memory_output.iter().map(snapshot).collect();
    assert_same(&borrowed_fields, &owned_fields);
    Ok(())
}

fn assert_same<T: std::fmt::Debug + PartialEq>(left: &T, right: &T) {
    assert_eq!(left, right);
}

fn assert_empty_optional() {
    assert!(ReadPair::<SeqRecord, Option<SeqRecord>>::from_optional_mates(None, None).is_none());
}

fn check_sink_result<E: std::fmt::Debug>(
    result: &Result<(), SortedItemsError<E, io::Error>>,
    sink: &FailingSink,
    callbacks: usize,
) {
    assert!(
        matches!(result, Err(SortedItemsError::Sink(error)) if error.kind() == io::ErrorKind::BrokenPipe)
    );
    assert_eq!(sink.bytes, b"ase");
    assert_eq!(callbacks, 1);
}

#[test]
fn cardinalities_owned_and_borrowed_outputs_match() -> TestResult {
    let all = fixture().ok_or("fixture")?;
    for input in [
        Vec::new(),
        all.iter()
            .filter(|item| item.r2().is_none())
            .cloned()
            .collect(),
        all.iter()
            .filter(|item| item.r2().is_some())
            .cloned()
            .collect(),
        all.clone(),
    ] {
        let mut memory = MemoryBuilder::new().sort_by(ORPHAN_PAIR_NAME_ORDER).build();
        let order = ORPHAN_PAIR_NAME_ORDER;
        let mut owned = Builder::new()
            .codec(DryIceCodec::new().orphan_pairs())
            .sort_by_unkeyed(order)
            .max_buffer_items(1)
            .build();
        let order = ORPHAN_PAIR_NAME_ORDER;
        let mut borrowed = Builder::new()
            .codec(DryIceCodec::new().orphan_pairs())
            .sort_by_unkeyed(order)
            .max_buffer_items(1)
            .build();
        let order = ORPHAN_PAIR_NAME_ORDER;
        let mut mixed = Builder::new()
            .codec(DryIceCodec::new().orphan_pairs())
            .sort_by_unkeyed(order)
            .max_buffer_items(1)
            .build();
        for item in &input {
            memory.push(item.clone())?;
            owned.push(item)?;
            borrowed.push(item)?;
            mixed.push(item)?;
        }
        let owned_output: Result<Vec<_>, _> = owned.finish()?.collect();
        let owned_output = owned_output?;
        let memory_output: Result<Vec<_>, _> = memory.finish().collect();
        let memory_output = memory_output?;
        let mut borrowed_output = Vec::new();
        borrowed.finish()?.items().try_for_each(|item| {
            borrowed_output.push(item.clone());
            Ok::<(), Infallible>(())
        })?;
        let mut mixed_output = Vec::new();
        let mut stream = mixed.finish()?;
        if let Some(first) = stream.next() {
            mixed_output.push(first?);
        }
        stream.items().try_for_each(|item| {
            mixed_output.push(item.clone());
            Ok::<(), Infallible>(())
        })?;
        verify(&input, &owned_output, Projection::Name, false);
        assert_same(&memory_output, &owned_output);
        assert_same(&borrowed_output, &owned_output);
        assert_same(&mixed_output, &owned_output);
    }
    assert_empty_optional();
    Ok(())
}

#[test]
fn keyed_borrowed_and_mixed_traversal_preserve_units() -> TestResult {
    let input = fixture().ok_or("fixture")?;
    let order = ILLUMINA_ORPHAN_PAIR_ORDER;
    let mut borrowed = Builder::new()
        .codec(DryIceCodec::new().orphan_pairs())
        .sort_by(order)
        .max_buffer_items(1)
        .build();
    let mut mixed = Builder::new()
        .codec(DryIceCodec::new().orphan_pairs())
        .sort_by(order)
        .max_buffer_items(1)
        .build();
    for unit in &input {
        borrowed.push(unit)?;
        mixed.push(unit)?;
    }
    let mut borrowed_output = Vec::new();
    borrowed.finish()?.items().try_for_each(|unit| {
        borrowed_output.push(unit.clone());
        Ok::<(), Infallible>(())
    })?;
    let mut mixed_output = Vec::new();
    let mut stream = mixed.finish()?;
    if let Some(first) = stream.next() {
        mixed_output.push(first?);
    }
    stream.items().try_for_each(|unit| {
        mixed_output.push(unit.clone());
        Ok::<(), Infallible>(())
    })?;
    verify(&input, &borrowed_output, Projection::Packed(38), false);
    assert_same(&borrowed_output, &mixed_output);
    Ok(())
}

struct FailingSink {
    bytes: Vec<u8>,
    limit: usize,
}

impl Write for FailingSink {
    fn write(&mut self, input: &[u8]) -> io::Result<usize> {
        if self.bytes.len() >= self.limit {
            return Err(io::Error::new(io::ErrorKind::BrokenPipe, "closed"));
        }
        let count = input.len().min(self.limit.saturating_sub(self.bytes.len()));
        let prefix = input
            .get(..count)
            .ok_or_else(|| io::Error::other("invalid prefix"))?;
        self.bytes.extend_from_slice(prefix);
        Ok(count)
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn write_unit_names(unit: &Unit, sink: &mut FailingSink, callbacks: &mut usize) -> io::Result<()> {
    *callbacks = callbacks.saturating_add(1);
    sink.write_all(unit.r1().name())?;
    if let Some(second) = unit.r2() {
        sink.write_all(second.name())?;
    }
    Ok(())
}

#[test]
fn borrowed_sink_failure_during_second_mate_stops_callbacks() -> TestResult {
    let pair = make_unit("a", "A", b'!', Some(("second", "C", b'!'))).ok_or("pair")?;
    let next = make_unit("z", "G", b'!', None).ok_or("single")?;
    let order = ORPHAN_PAIR_NAME_ORDER;
    let mut sorter = Builder::new()
        .codec(DryIceCodec::new().orphan_pairs())
        .sort_by_unkeyed(order)
        .max_buffer_items(1)
        .build();
    sorter.push(&pair)?;
    sorter.push(&next)?;
    let mut sink = FailingSink {
        bytes: Vec::new(),
        limit: 3,
    };
    let mut callbacks = 0;
    let result = sorter
        .finish()?
        .items()
        .try_for_each(|item| write_unit_names(item, &mut sink, &mut callbacks));
    check_sink_result(&result, &sink, callbacks);
    Ok(())
}

#[test]
fn keyed_and_memory_sink_failure_during_second_mate_stops_callbacks() -> TestResult {
    let pair = make_unit("a", "A", b'!', Some(("second", "C", b'!'))).ok_or("pair")?;
    let next = make_unit("z", "G", b'!', None).ok_or("single")?;
    let order = ILLUMINA_ORPHAN_PAIR_ORDER;
    let mut keyed = Builder::new()
        .codec(DryIceCodec::new().orphan_pairs())
        .sort_by(order)
        .max_buffer_items(1)
        .build();
    let mut memory = MemoryBuilder::new()
        .sort_by(ILLUMINA_ORPHAN_PAIR_ORDER)
        .build();
    for item in [pair, next] {
        keyed.push(&item)?;
        memory.push(item)?;
    }
    let mut sink = FailingSink {
        bytes: Vec::new(),
        limit: 3,
    };
    let mut callbacks = 0;
    let result = keyed
        .finish()?
        .items()
        .try_for_each(|item| write_unit_names(item, &mut sink, &mut callbacks));
    check_sink_result(&result, &sink, callbacks);
    let mut sink = FailingSink {
        bytes: Vec::new(),
        limit: 3,
    };
    let mut callbacks = 0;
    let result = memory
        .finish()
        .items()
        .try_for_each(|item| write_unit_names(item, &mut sink, &mut callbacks));
    check_sink_result(&result, &sink, callbacks);
    Ok(())
}

fn sized_unit(first: usize, second: Option<usize>) -> Option<Unit> {
    let leading = SeqRecord::new(vec![b'a'; first], b"A", b"!");
    let mate = second.map(|length| SeqRecord::new(vec![b'b'; length], b"T", b"!"));
    ReadPair::from_optional_mates(Some(leading), mate)
}

#[test]
fn optional_payloads_obey_existing_measured_admission_policy() {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    let mut config = MergeConfig::default();
    config.temp_dir = Some(manifest);
    config.write_buffer_bytes = 0;
    // Arena growth overlaps the old payload allocation and the enlarged one.
    // The second push crosses 1 MiB only when both mate payloads are counted.
    macro_rules! check {
        ($builder:expr) => {{
            for (first, second) in [(150 * 1024, 250 * 1024), (250 * 1024, 150 * 1024)] {
                let mut sorter = $builder
                    .sort_with_sequential()
                    .merge_config(config.clone())
                    .measured_budget(1024 * 1024)
                    .build();
                let unit = sized_unit(first, Some(second)).expect("unit");
                sorter.push(&unit).expect("first");
                let result = sorter.push(&unit);
                assert!(matches!(result, Err(PushError::Run(MergeError::Io(_)))));
            }
            for (first, second) in [
                (1, Some(250 * 1024)),
                (250 * 1024, Some(1)),
                (250 * 1024, None),
            ] {
                let mut sorter = $builder
                    .sort_with_sequential()
                    .merge_config(config.clone())
                    .measured_budget(1024 * 1024)
                    .build();
                let unit = sized_unit(first, second).expect("unit");
                sorter.push(&unit).expect("first");
                sorter.push(&unit).expect("second");
            }
        }};
    }
    check!({
        let order = ILLUMINA_ORPHAN_PAIR_ORDER;
        Builder::new()
            .codec(DryIceCodec::new().orphan_pairs())
            .sort_by(order)
    });
    check!({
        let order = ORPHAN_PAIR_SEQUENCE_EXACT_ORDER;
        Builder::new()
            .codec(DryIceCodec::new().orphan_pairs())
            .sort_by_unkeyed(order)
    });
}

#[test]
fn oversized_optional_units_round_trip_under_measured_budget() -> TestResult {
    for item in [
        sized_unit(2 * 1024 * 1024, None).ok_or("single")?,
        sized_unit(1, Some(2 * 1024 * 1024)).ok_or("pair")?,
    ] {
        macro_rules! check {
            ($builder:expr) => {{
                let mut config = MergeConfig::default();
                config.write_buffer_bytes = 0;
                let mut sorter = $builder
                    .sort_with_sequential()
                    .merge_config(config)
                    .measured_budget(1024 * 1024)
                    .build();
                sorter.push(&item)?;
                let output: Result<Vec<_>, _> = sorter.finish()?.collect();
                assert_eq!(output?.as_slice(), std::slice::from_ref(&item));
            }};
        }
        check!({
            let order = ILLUMINA_ORPHAN_PAIR_ORDER;
            Builder::new()
                .codec(DryIceCodec::new().orphan_pairs())
                .sort_by(order)
        });
        check!({
            let order = ORPHAN_PAIR_SEQUENCE_EXACT_ORDER;
            Builder::new()
                .codec(DryIceCodec::new().orphan_pairs())
                .sort_by_unkeyed(order)
        });
    }
    Ok(())
}

#[test]
fn explicit_orphan_quality_survives_spill() -> TestResult {
    let mut config = MergeConfig::default();
    config.max_fan_in = FanIn::new(2).ok_or("fan in")?;
    let codec = DryIceCodec::new().orphan_pairs();
    let order = ILLUMINA_ORPHAN_PAIR_ORDER.then_by_quality();
    let mut sorter = Builder::new()
        .codec(codec)
        .sort_by(order)
        .merge_config(config)
        .max_buffer_items(1)
        .build();
    for q in [b"I", b"!", b"#", b"I", b"!"] {
        let first = SeqRecord::new(q, b"A", q);
        let unit = ReadPair::from_optional_mates(Some(first), None).ok_or("singleton")?;
        sorter.push(&unit)?;
    }
    let mut scores = Vec::new();
    for item in sorter.finish()? {
        let unit = item?;
        if unit.r2().is_some() {
            return Err("unexpected mate".into());
        }
        scores.extend_from_slice(unit.r1().quality());
    }
    if scores != b"!!#II" {
        return Err("incorrect orphan quality order".into());
    }
    Ok(())
}

fn same_sequences(left: &Unit, right: &Unit) -> bool {
    ORPHAN_PAIR_SEQUENCE_EXACT_ORDER.eq(left, right)
}

#[test]
fn name_ties_choose_the_same_representatives_across_merge_plans() -> TestResult {
    let singleton = make_unit("a", "A", b'!', None).ok_or("singleton")?;
    let pair = make_unit("b", "A", b'!', Some(("c", "G", b'!'))).ok_or("pair")?;
    let input = [
        make_unit("b", "A", b'!', Some(("z", "G", b'!'))).ok_or("later R2 name")?,
        make_unit("z", "A", b'!', None).ok_or("later singleton name")?,
        make_unit("a", "A", b'!', Some(("a", "G", b'#'))).ok_or("later R2 quality")?,
        make_unit("z", "A", b'!', Some(("a", "G", b'!'))).ok_or("later R1 name")?,
        singleton.clone(),
        pair.clone(),
    ];
    let order = ILLUMINA_ORPHAN_PAIR_ORDER.then_by_quality().then_by_name();
    let mut memory = MemoryBuilder::new().sort_by(order).build();
    for unit in &input {
        memory.push(unit.clone())?;
    }
    let expected = memory.finish().collect::<Result<Vec<_>, _>>()?;

    for (limit, fan_in) in [(1, 2), (2, 3), (input.len() + 1, 8)] {
        let mut config = MergeConfig::default();
        config.max_fan_in = FanIn::new(fan_in).ok_or("fan in")?;
        let codec = DryIceCodec::new().orphan_pairs();
        let builder = || {
            Builder::new()
                .sort_by(order)
                .codec(codec)
                .merge_config(config.clone())
                .max_buffer_items(limit)
        };
        let mut all = builder().build();
        let dedup = AdjacentDedup::new(same_sequences);
        let mut unique = builder().dedup(dedup).build();
        for unit in &input {
            all.push(unit)?;
            unique.push(unit)?;
        }
        let sorted = all.finish()?.collect::<Result<Vec<_>, _>>()?;
        let kept = unique.finish()?.collect::<Result<Vec<_>, _>>()?;
        if sorted != expected {
            return Err(format!("spill order changed at limit {limit}, fan-in {fan_in}").into());
        }
        if kept != [singleton.clone(), pair.clone()] {
            return Err(format!("wrong representatives: {kept:?}").into());
        }
    }
    Ok(())
}

type WorkerOrder = ThenName<ThenQuality<OrphanPairSequenceOrder<38>>>;
type WorkerDedup = AdjacentDedup<fn(&Unit, &Unit) -> bool, Unit>;

struct Worker {
    sorter: KeyedArenaSorter<WorkerOrder, OrphanPairCodec<DryIceCodec>, WorkerDedup>,
}

#[test]
fn default_arena_moves_between_workers_without_borrowing_its_input() {
    let order = ILLUMINA_ORPHAN_PAIR_ORDER.then_by_quality().then_by_name();
    let codec = DryIceCodec::new().orphan_pairs();
    let dedup: WorkerDedup = AdjacentDedup::new(same_sequences);
    let mut sorter = Builder::new()
        .sort_by(order)
        .codec(codec)
        .dedup(dedup)
        .measured_budget(1)
        .build();

    for suffix in [b'z', b'b', b'a'] {
        let name = [b'/', suffix];
        let first = SeqRecordView::new(b"first", b"AC", b"!!");
        let second = SeqRecordView::new(&name, b"G", b"#");
        let unit = ReadPair::from_optional_mates(Some(first), Some(second)).expect("pair");
        sorter.push(&unit).expect("spill pair");
    }

    let worker = Worker { sorter };
    let handle = std::thread::spawn(move || {
        let Worker { mut sorter } = worker;
        let read = SeqRecordView::new(b"single", b"AC", b"!!");
        let unit = ReadPair::from_optional_mates(None, Some(read)).expect("singleton");
        sorter.push(&unit).expect("spill singleton");
        let output = sorter.finish().expect("merge runs");
        let mut names = Vec::new();
        output
            .items()
            .try_for_each(|unit| {
                let read = unit.r2().as_ref().unwrap_or_else(|| unit.r1());
                names.push(read.name().to_vec());
                Ok::<_, Infallible>(())
            })
            .expect("visit representatives");
        names
    });
    let names = handle.join().expect("worker completed");
    assert_eq!(names, [b"single".as_slice(), b"/a"]);
}

#[test]
fn borrowed_pair_arena_preserves_framing_across_runs_and_reuse() -> TestResult {
    let mut arena = SeqRecordArena::new();
    let order = ILLUMINA_ORPHAN_PAIR_ORDER.then_by_quality().then_by_name();
    let codec = DryIceCodec::new().orphan_pairs();
    let input = fixture().ok_or("missing pair")?;
    let mut expected = input.clone();
    expected.sort_unstable_by(|left, right| order.compare(left, right));

    let mut sorter = Builder::new()
        .sort_by(order)
        .codec(codec)
        .arena(&mut arena)
        .build();
    for unit in &input {
        let first = unit.r1().as_view();
        let second = unit.r2().as_ref().map(SeqRecord::as_view);
        let pair = ReadPair::from_optional_mates(Some(first), second).ok_or("missing read")?;
        sorter.push(&pair)?;
    }
    let output = sorter.finish()?;
    let capacity = arena.capacity();

    let mut names = Builder::new()
        .arena(&mut arena)
        .sort_by_unkeyed(ORPHAN_PAIR_NAME_ORDER)
        .codec(codec)
        .max_buffer_items(1)
        .build();
    for unit in &input {
        names.push(unit)?;
    }
    let by_name = names.finish()?.collect::<Result<Vec<_>, _>>()?;
    verify(&input, &by_name, Projection::Name, false);

    let single_reads = Builder::new().sort_by_illumina();
    let mut single = single_reads.arena(&mut arena).build();
    let first = SeqRecordView::new(b"single", b"T", b"!");
    single.push(&first)?;
    let records = single.finish()?.collect::<Result<Vec<_>, _>>()?;
    if records.len() != 1 || arena.capacity() != capacity || !arena.is_empty() {
        return Err("unexpected state after switching to single reads".into());
    }
    let actual = output.collect::<Result<Vec<_>, _>>()?;
    if actual != expected {
        return Err("reusing the arena changed the first result".into());
    }
    Ok(())
}
