//! Exercise mixed singleton and pair sorting through Bio builders.

use std::{
    cmp::Ordering,
    convert::Infallible,
    error::Error,
    io::{self, Write},
    path::Path,
};

use spillover::{
    FanIn, SortedItemsError,
    compare::Compare,
    merge::{MergeConfig, MergeError},
    sorter::PushError,
};
use spillover_bio::{
    codec::DryIceCodec,
    record::{ReadPair, SeqRecord, SeqRecordParts},
    sort::{
        Builder, CompatibleWith, ILLUMINA_250_PAIR_ORDER, ILLUMINA_PAIR_ORDER, PAIR_LENGTHS_ORDER,
        PAIR_NAME_ORDER, PAIR_QUALITY_ORDER, PAIR_SEQUENCE_EXACT_ORDER, Reverse,
        in_memory::{Builder as MemoryBuilder, InMemory},
    },
};

#[test]
fn standalone_tolerant_build_infers_input_without_push() {
    let _keyed = Builder::new()
        .sort_by(ILLUMINA_PAIR_ORDER.allow_orphans())
        .build();
    let _unkeyed = Builder::new()
        .sort_by_unkeyed(PAIR_SEQUENCE_EXACT_ORDER.allow_orphans())
        .build();
    let _limited = Builder::new()
        .sort_by(ILLUMINA_PAIR_ORDER.allow_orphans())
        .max_buffer_items(1)
        .build();
    let _reverse = Builder::new()
        .sort_by(Reverse(Reverse(ILLUMINA_PAIR_ORDER.allow_orphans())))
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

impl CompatibleWith<DryIceCodec> for PrimaryName {
    type Input = Unit;
}

impl CompatibleWith<InMemory> for PrimaryName {
    type Input = Unit;
}

fn generic_extension<O>(order: O)
where
    O: CompatibleWith<DryIceCodec, Input = Unit> + Compare<Unit>,
{
    let _limited = Builder::new()
        .sort_by_unkeyed(order)
        .max_buffer_items(2)
        .build();
}

fn generic_default_extension<O>(order: O)
where
    O: CompatibleWith<DryIceCodec, Input = Unit> + Compare<Unit>,
{
    let _sorter = Builder::new().sort_by_unkeyed(order).build();
}

#[test]
fn custom_optional_pair_order_builds_through_generic_helper() {
    generic_extension(PrimaryName);
    generic_default_extension(PrimaryName);
    let _default = Builder::new().sort_by_unkeyed(PrimaryName).build();
    let _limited = Builder::new()
        .sort_by_unkeyed(PrimaryName)
        .max_buffer_items(2)
        .build();
    let _reverse = Builder::new().sort_by_unkeyed(Reverse(PrimaryName)).build();
    let _nested = Builder::new()
        .sort_by_unkeyed(Reverse(Reverse(PrimaryName)))
        .max_buffer_items(2)
        .build();
    let _memory = MemoryBuilder::new().sort_by(PrimaryName).build();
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

fn fields<R: SeqRecordParts>(record: &R) -> Fields {
    (
        record.name().to_vec(),
        record.sequence().to_vec(),
        record.quality().to_vec(),
    )
}

fn snapshot<R: SeqRecordParts>(unit: &ReadPair<R, Option<R>>) -> Snapshot {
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

type ReferenceKey = (
    Vec<u8>,
    Vec<u8>,
    Option<Vec<u8>>,
    Vec<u8>,
    Option<Vec<u8>>,
    Vec<u8>,
    Option<Vec<u8>>,
);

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
            (
                packed,
                first.sequence().to_vec(),
                second_seq,
                first.quality().to_vec(),
                second_qual,
                first.name().to_vec(),
                second_name,
            )
        }
        Projection::Exact => (
            Vec::new(),
            first.sequence().to_vec(),
            second_seq,
            first.quality().to_vec(),
            second_qual,
            first.name().to_vec(),
            second_name,
        ),
        Projection::Name => (
            Vec::new(),
            first.name().to_vec(),
            second_name,
            Vec::new(),
            None,
            Vec::new(),
            None,
        ),
        Projection::Quality => (
            Vec::new(),
            first.quality().to_vec(),
            second_qual,
            Vec::new(),
            None,
            Vec::new(),
            None,
        ),
        Projection::Length => {
            let leading = first.sequence().len().to_be_bytes().to_vec();
            let mate = second.map(|r| r.sequence().len().to_be_bytes().to_vec());
            (
                Vec::new(),
                leading,
                mate,
                Vec::new(),
                None,
                Vec::new(),
                None,
            )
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

#[test]
fn mixed_units_survive_fan_in_two_intermediate_merges() -> TestResult {
    let input = fixture().ok_or("fixture")?;
    let mut config = MergeConfig::default();
    config.max_fan_in = FanIn::new(2).ok_or("fan in")?;
    let codec = DryIceCodec::new().with_block_records(1);
    macro_rules! check {
        ($builder:expr, $projection:expr, $reverse:expr) => {{
            let mut sorter = $builder
                .codec(codec)
                .max_buffer_items(1)
                .merge_config(config.clone())
                .build();
            for item in &input {
                sorter.push(item.clone())?;
            }
            let output: Result<Vec<_>, _> = sorter.finish()?.collect();
            let output = output?;
            verify(&input, &output, $projection, $reverse);
        }};
    }
    check!(
        Builder::new().sort_by(ILLUMINA_PAIR_ORDER.allow_orphans()),
        Projection::Packed(38),
        false
    );
    check!(
        Builder::new().sort_by(ILLUMINA_250_PAIR_ORDER.allow_orphans()),
        Projection::Packed(64),
        false
    );
    check!(
        Builder::new().sort_by_unkeyed(PAIR_SEQUENCE_EXACT_ORDER.allow_orphans()),
        Projection::Exact,
        false
    );
    check!(
        Builder::new().sort_by_unkeyed(PAIR_NAME_ORDER.allow_orphans()),
        Projection::Name,
        false
    );
    check!(
        Builder::new().sort_by_unkeyed(PAIR_QUALITY_ORDER.allow_orphans()),
        Projection::Quality,
        false
    );
    check!(
        Builder::new().sort_by_unkeyed(PAIR_LENGTHS_ORDER.allow_orphans()),
        Projection::Length,
        false
    );
    check!(
        Builder::new().sort_by(Reverse(ILLUMINA_PAIR_ORDER.allow_orphans())),
        Projection::Packed(38),
        true
    );
    check!(
        Builder::new().sort_by(Reverse(ILLUMINA_250_PAIR_ORDER.allow_orphans())),
        Projection::Packed(64),
        true
    );
    check!(
        Builder::new().sort_by_unkeyed(Reverse(PAIR_SEQUENCE_EXACT_ORDER.allow_orphans())),
        Projection::Exact,
        true
    );
    check!(
        Builder::new().sort_by_unkeyed(Reverse(PAIR_NAME_ORDER.allow_orphans())),
        Projection::Name,
        true
    );
    check!(
        Builder::new().sort_by_unkeyed(Reverse(PAIR_QUALITY_ORDER.allow_orphans())),
        Projection::Quality,
        true
    );
    check!(
        Builder::new().sort_by_unkeyed(Reverse(PAIR_LENGTHS_ORDER.allow_orphans())),
        Projection::Length,
        true
    );
    check!(
        Builder::new().sort_by(Reverse(Reverse(ILLUMINA_PAIR_ORDER.allow_orphans()))),
        Projection::Packed(38),
        false
    );
    Ok(())
}

#[test]
fn memory_borrowed_slice_and_external_paths_preserve_mixed_units() -> TestResult {
    let input = fixture().ok_or("fixture")?;
    let order = PAIR_SEQUENCE_EXACT_ORDER.allow_orphans();
    let mut memory = MemoryBuilder::new().sort_by(order).build();
    let mut external = Builder::new()
        .sort_by_unkeyed(order)
        .max_buffer_items(100)
        .build();
    for item in &input {
        memory.push(item.clone())?;
        external.push(item.clone())?;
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
        let mut memory = MemoryBuilder::new()
            .sort_by(PAIR_NAME_ORDER.allow_orphans())
            .build();
        let mut owned = Builder::new()
            .sort_by_unkeyed(PAIR_NAME_ORDER.allow_orphans())
            .max_buffer_items(1)
            .build();
        let mut borrowed = Builder::new()
            .sort_by_unkeyed(PAIR_NAME_ORDER.allow_orphans())
            .max_buffer_items(1)
            .build();
        let mut mixed = Builder::new()
            .sort_by_unkeyed(PAIR_NAME_ORDER.allow_orphans())
            .max_buffer_items(1)
            .build();
        for item in &input {
            memory.push(item.clone())?;
            owned.push(item.clone())?;
            borrowed.push(item.clone())?;
            mixed.push(item.clone())?;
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
    let order = ILLUMINA_PAIR_ORDER.allow_orphans();
    let mut borrowed = Builder::new().sort_by(order).max_buffer_items(1).build();
    let mut mixed = Builder::new().sort_by(order).max_buffer_items(1).build();
    for unit in &input {
        borrowed.push(unit.clone())?;
        mixed.push(unit.clone())?;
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
    let mut sorter = Builder::new()
        .sort_by_unkeyed(PAIR_NAME_ORDER.allow_orphans())
        .max_buffer_items(1)
        .build();
    sorter.push(pair)?;
    sorter.push(next)?;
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
    let mut keyed = Builder::new()
        .sort_by(ILLUMINA_PAIR_ORDER.allow_orphans())
        .max_buffer_items(1)
        .build();
    let mut memory = MemoryBuilder::new()
        .sort_by(ILLUMINA_PAIR_ORDER.allow_orphans())
        .build();
    for item in [pair, next] {
        keyed.push(item.clone())?;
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
    macro_rules! check {
        ($builder:expr) => {{
            for (first, second) in [(200 * 1024, 400 * 1024), (400 * 1024, 200 * 1024)] {
                let mut sorter = $builder
                    .sort_with_sequential()
                    .merge_config(config.clone())
                    .measured_budget(1024 * 1024)
                    .build();
                sorter
                    .push(sized_unit(first, Some(second)).expect("unit"))
                    .expect("first");
                let result = sorter.push(sized_unit(first, Some(second)).expect("unit"));
                assert!(matches!(result, Err(PushError::Run(MergeError::Io(_)))));
            }
            for (first, second) in [
                (1, Some(400 * 1024)),
                (400 * 1024, Some(1)),
                (400 * 1024, None),
            ] {
                let mut sorter = $builder
                    .sort_with_sequential()
                    .merge_config(config.clone())
                    .measured_budget(1024 * 1024)
                    .build();
                sorter
                    .push(sized_unit(first, second).expect("unit"))
                    .expect("first");
                sorter
                    .push(sized_unit(first, second).expect("unit"))
                    .expect("second");
            }
        }};
    }
    check!(Builder::new().sort_by(ILLUMINA_PAIR_ORDER.allow_orphans()));
    check!(Builder::new().sort_by_unkeyed(PAIR_SEQUENCE_EXACT_ORDER.allow_orphans()));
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
                sorter.push(item.clone())?;
                let output: Result<Vec<_>, _> = sorter.finish()?.collect();
                assert_eq!(output?, vec![item.clone()]);
            }};
        }
        check!(Builder::new().sort_by(ILLUMINA_PAIR_ORDER.allow_orphans()));
        check!(Builder::new().sort_by_unkeyed(PAIR_SEQUENCE_EXACT_ORDER.allow_orphans()));
    }
    Ok(())
}
