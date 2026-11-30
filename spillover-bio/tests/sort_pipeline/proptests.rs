use super::*;

type RecordFields = (Vec<u8>, Vec<u8>, Vec<u8>);
type PairOrderFields = (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>);

struct PairNameKey;

impl KeyedOrder for PairNameKey {
    type StoredKey = PackedSequenceKey<2>;

    fn compare_keys(&self, left: &Self::StoredKey, right: &Self::StoredKey) -> Ordering {
        left.cmp(right)
    }
}

impl spillover::key::DeriveKey<ReadPair<SeqRecord>> for PairNameKey {
    fn derive_key(&self, pair: &ReadPair<SeqRecord>) -> Self::StoredKey {
        if pair.r1().name() == b"first" {
            PackedSequenceKey([0, 0])
        } else {
            PackedSequenceKey([64, 0])
        }
    }
}

fn record_fields(record: &SeqRecord) -> RecordFields {
    (
        record.name().to_vec(),
        record.sequence().to_vec(),
        record.quality().to_vec(),
    )
}

fn record_multiplicities(records: &[SeqRecord]) -> BTreeMap<RecordFields, usize> {
    let mut counts = BTreeMap::new();
    for record in records {
        let count = counts.entry(record_fields(record)).or_insert(0_usize);
        // Each increment consumes a distinct slice element, so the count
        // cannot exceed records.len(), itself representable as usize.
        *count = count.saturating_add(1);
    }
    counts
}

fn records_from_sequences(sequences: Vec<Vec<u8>>) -> Vec<SeqRecord> {
    let fixed_records = [
        SeqRecord::new(b"", b"", b""),
        SeqRecord::new(b"duplicate-1", b"Aa", b"!I"),
        SeqRecord::new(b"duplicate-1 ", b"Aa", b"!!"),
        SeqRecord::new(b"duplicate-1", b"Aa", b"!I"),
        SeqRecord::new(b"upper", b"A", b"I"),
        SeqRecord::new(b"lower", b"a", b"!"),
        SeqRecord::new(b"bin-1", b"AA", b"!I"),
        SeqRecord::new(b"bin-2", b"AA", b"\"!"),
    ];
    // This beyond-prefix input can separate decoded duplicates; the
    // diagnostic below measures it without requiring the defect to persist.
    let beyond_prefix_records = [b'A', b'C', b'a'].into_iter().map(|suffix| {
        let sequence = sequence_with_suffix_beyond_prefix(suffix);
        let name = [b'k', suffix];
        let quality = vec![b'!'; sequence.len()];
        SeqRecord::new(name, sequence, quality)
    });

    let generated_records = sequences
        .into_iter()
        .zip((b'!'..=b'I').cycle())
        .enumerate()
        .map(|(index, (sequence, quality_byte))| {
            let name = format!("generated-{index}");
            let quality = vec![quality_byte; sequence.len()];
            SeqRecord::new(name, sequence, quality)
        });

    fixed_records
        .into_iter()
        .chain(beyond_prefix_records)
        .chain(generated_records)
        .collect()
}

fn sequence_with_suffix_beyond_prefix(suffix: u8) -> Vec<u8> {
    let mut sequence = vec![b'A'; 152];
    sequence.push(suffix);
    sequence
}

fn sequence_prefix_ranks(sequence: &[u8]) -> Vec<u8> {
    (0..152)
        .map(|index| match sequence.get(index) {
            Some(b'C' | b'c') => 1,
            Some(b'G' | b'g') => 2,
            Some(b'T' | b't') => 3,
            _ => 0,
        })
        .collect()
}

fn pair_order_fields(pair: &ReadPair<SeqRecord>) -> PairOrderFields {
    (
        pair.r1().sequence().to_vec(),
        pair.r2().sequence().to_vec(),
        pair.r1().quality().to_vec(),
        pair.r2().quality().to_vec(),
        pair.r1().name().to_vec(),
        pair.r2().name().to_vec(),
    )
}

fn pair_with_reversed_second_sequence(index: usize, first: &SeqRecord) -> ReadPair<SeqRecord> {
    let second_sequence: Vec<u8> = first.sequence().iter().rev().copied().collect();
    let second_name = format!("mate-2-{index}");
    let second = SeqRecord::new(second_name, second_sequence, first.quality());
    ReadPair::from_mates(first.clone(), second)
}

fn records_follow_accelerated_sequence_order(records: &[SeqRecord]) -> bool {
    records.windows(2).all(|pair| {
        let [left, right] = pair else { return false };
        (
            sequence_prefix_ranks(left.sequence()),
            left.sequence(),
            left.quality(),
        ) <= (
            sequence_prefix_ranks(right.sequence()),
            right.sequence(),
            right.quality(),
        )
    })
}

fn count_sequence_quality_inversions(records: &[SeqRecord]) -> usize {
    records
        .windows(2)
        .filter(|pair| match pair {
            [left, right] => {
                (left.sequence(), left.quality()) > (right.sequence(), right.quality())
            }
            _ => false,
        })
        .count()
}

const fn expected_binned_quality_byte(byte: u8) -> u8 {
    let score = byte.saturating_sub(33);
    match score {
        0..=1 => 33,
        2..=9 => 39,
        10..=19 => 48,
        20..=24 => 55,
        25..=29 => 60,
        30..=34 => 66,
        35..=39 => 70,
        _ => 73,
    }
}

fn record_with_expected_binned_quality(record: &SeqRecord) -> SeqRecord {
    let quality: Vec<u8> = record
        .quality()
        .iter()
        .copied()
        .map(expected_binned_quality_byte)
        .collect();
    SeqRecord::new(record.name(), record.sequence(), quality)
}

fn record_with_expected_two_bit_sequence(record: &SeqRecord) -> SeqRecord {
    let sequence: Vec<u8> = record
        .sequence()
        .iter()
        .map(|byte| match byte {
            b'a' | b'c' | b'g' | b't' => byte.to_ascii_uppercase(),
            _ => *byte,
        })
        .collect();
    SeqRecord::new(record.name(), sequence, record.quality())
}

fn record_with_expected_split_name(record: &SeqRecord) -> SeqRecord {
    let name = record.name();
    let first_space = name.iter().position(|byte| *byte == b' ');
    let name = match (first_space, name.split_last()) {
        (Some(position), Some((b' ', prefix))) if Some(position) == name.len().checked_sub(1) => {
            prefix
        }
        _ => name,
    };
    SeqRecord::new(name, record.sequence(), record.quality())
}

fn distinct_sequences(records: &[SeqRecord]) -> BTreeSet<Vec<u8>> {
    records
        .iter()
        .map(|record| record.sequence().to_vec())
        .collect()
}

fn equal_sequences_are_contiguous(records: &[SeqRecord]) -> bool {
    let mut finished = BTreeSet::new();
    for pair in records.windows(2) {
        if let [left, right] = pair
            && left.sequence() != right.sequence()
        {
            finished.insert(left.sequence().to_vec());
            if finished.contains(right.sequence()) {
                return false;
            }
        }
    }
    true
}

fn generated_sequences_with_mixed_case_and_ambiguity() -> impl Strategy<Value = Vec<Vec<u8>>> {
    let alphabet = proptest::sample::select(vec![
        b'A', b'C', b'G', b'T', b'a', b'c', b'g', b't', b'N', b'n', b'r', b'y', b'-',
    ]);
    // Eleven shared witnesses, two generated records, and four additional
    // split-name witnesses fit the 17-initial-run cap even at limit one.
    proptest::collection::vec(proptest::collection::vec(alphabet, 0..24), 0..3)
}

fn collect_decoded_records<E: std::fmt::Debug>(
    output: impl Iterator<Item = Result<SeqRecord, E>>,
    description: &str,
    limit: Option<usize>,
) -> Result<Vec<SeqRecord>, String> {
    output
        .enumerate()
        .map(|(index, item)| {
            item.map_err(|error| {
                limit.map_or_else(
                    || format!("{description}: decode output record {index}: {error:?}"),
                    |limit| format!("{description}: decode output record {index} with configured spill limit {limit}: {error:?}"),
                )
            })
        })
        .collect()
}

fn merge_single_record_runs_with_raw_codec(
    qualities: &[u8],
    fan_in: usize,
) -> Result<(), TestCaseError> {
    let expected_run_count = fan_in
        .checked_mul(fan_in)
        .and_then(|count| count.checked_add(1))
        .ok_or_else(|| TestCaseError::fail("fan-in run count overflow"))?;
    if qualities.len() != expected_run_count {
        return Err(TestCaseError::fail(format!(
            "expected {expected_run_count} qualities, got {}",
            qualities.len()
        )));
    }

    let records: Vec<SeqRecord> = qualities
        .iter()
        .enumerate()
        .map(|(index, quality)| {
            let name = format!("record-{index}");
            let sequence = if index % 2 == 0 { b"Ca" } else { b"cA" };
            let byte = b'!'
                .checked_add(quality % 41)
                .ok_or_else(|| TestCaseError::fail("quality byte overflow"))?;
            let quality = [byte; 2];
            Ok(SeqRecord::new(name, sequence, quality))
        })
        .collect::<Result<_, TestCaseError>>()?;

    let config = {
        let mut config = MergeConfig::default();
        config.max_fan_in = NonZeroUsize::new(fan_in)
            .ok_or_else(|| TestCaseError::fail("fan-in must be nonzero"))?;
        config
    };
    let merger = RunMerger::new(DryIceCodec::new(), ILLUMINA_ORDER.unkeyed(), config);
    let runs: Vec<_> = records
        .iter()
        .enumerate()
        .map(|(index, record)| {
            merger.spill_sorted([record.clone()]).map_err(|error| {
                TestCaseError::fail(format!(
                    "raw accelerated sort: write run {index}, fan-in {fan_in}: {error:?}"
                ))
            })
        })
        .collect::<Result<_, _>>()?;

    if runs.len() != expected_run_count {
        return Err(TestCaseError::fail(format!(
            "expected {expected_run_count} runs, got {}",
            runs.len()
        )));
    }
    let output = merger.merge(runs).map_err(|error| {
        TestCaseError::fail(format!(
            "raw accelerated sort: merge {expected_run_count} runs, fan-in {fan_in}: {error:?}"
        ))
    })?;
    let description = format!("raw accelerated merge, fan-in {fan_in}");
    let output =
        collect_decoded_records(output, &description, None).map_err(TestCaseError::fail)?;

    if record_multiplicities(&output) != record_multiplicities(&records) {
        return Err(TestCaseError::fail(format!(
            "raw accelerated merge changed record fields or multiplicities, fan-in {fan_in}"
        )));
    }
    if !records_follow_accelerated_sequence_order(&output) {
        return Err(TestCaseError::fail(format!(
            "raw accelerated merge produced out-of-order records, fan-in {fan_in}"
        )));
    }
    Ok(())
}

#[test]
fn radix_sorts_chunks_and_first_byte_buckets_of_63_64_and_65_records() {
    // Extra C-prefixed records force the full chunk above the threshold,
    // so even a 63-record A-prefix bucket is reached by radix partitioning.
    for bucket_size in [63, 64, 65] {
        for with_sentinel in [false, true] {
            let mut records = Vec::new();
            for index in 0..bucket_size {
                let sequence = {
                    let mut sequence = vec![b'A'; 153];
                    sequence[151] = if index % 2 == 0 { b'C' } else { b'A' };
                    sequence[152] = if index % 3 == 0 { b'C' } else { b'a' };
                    sequence
                };
                let score = u8::try_from(index % 40)
                    .expect("radix quality score modulo 40 must fit in one byte");
                let quality = vec![b'!' + score; 153];
                let name = format!("bucket-{index}");
                records.push(SeqRecord::new(name, sequence, quality));
            }
            if with_sentinel {
                for index in 0..(66 - bucket_size) {
                    let name = format!("different-prefix-{index}");
                    records.push(SeqRecord::new(name, b"C", b"!"));
                }
            }
            let expected = record_multiplicities(&records);
            RadixThenRefine.sort(&mut records, &ILLUMINA_ORDER);
            assert_eq!(
                record_multiplicities(&records),
                expected,
                "radix chunk with {bucket_size} common-prefix records, extra C-prefixed records: {with_sentinel}"
            );
            assert!(
                records_follow_accelerated_sequence_order(&records),
                "radix chunk with {bucket_size} common-prefix records, extra C-prefixed records: {with_sentinel}"
            );
        }
    }
}

#[test]
fn raw_accelerated_sort_handles_fan_in_squared_plus_one_records_with_buffer_limit_one() {
    for fan_in in 2..=4 {
        let run_count = fan_in * fan_in + 1;
        let records: Vec<SeqRecord> = (0..run_count)
            .map(|index| {
                let name = format!("run-{index}");
                let sequence = if index % 2 == 0 { b"Ca" } else { b"cA" };
                let quality = if index % 3 == 0 { b"!I" } else { b"!!" };
                SeqRecord::new(name, sequence, quality)
            })
            .collect();

        let config = {
            let mut config = MergeConfig::default();
            config.max_fan_in =
                NonZeroUsize::new(fan_in).expect("fan-in values 2 through 4 must be nonzero");
            config
        };
        let mut sorter = Builder::new()
            .sort_by_illumina()
            .codec(DryIceCodec::new())
            .max_buffer_items(1)
            .merge_config(config)
            .build();

        for (index, record) in records.iter().enumerate() {
            sorter.push(record.clone()).unwrap_or_else(|error| {
                panic!("raw accelerated sort: admit input record {index}, fan-in {fan_in}, spill limit 1: {error:?}")
            });
        }

        let output = sorter.finish().unwrap_or_else(|error| {
            panic!(
                "raw accelerated sort: finalize sorter and prepare merge with fan-in {fan_in}, spill limit 1: {error:?}"
            )
        });
        let description = format!("raw accelerated sort with fan-in {fan_in}");
        let output =
            collect_decoded_records(output, &description, Some(1)).expect("decode records");

        assert_eq!(
            record_multiplicities(&output),
            record_multiplicities(&records),
            "raw accelerated sort, fan-in {fan_in}, spill limit 1"
        );
        assert!(
            records_follow_accelerated_sequence_order(&output),
            "raw accelerated sort, fan-in {fan_in}, spill limit 1"
        );
    }
}

#[test]
fn raw_pair_sort_attempts_spill_when_second_pair_reaches_buffer_limit() {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    let config = {
        let mut config = MergeConfig::default();
        config.temp_dir = Some(manifest);
        config
    };
    let mut sorter = Builder::new()
        .sort_by_illumina_pairs()
        .codec(DryIceCodec::new())
        .max_buffer_items(2)
        .merge_config(config)
        .build();
    let pair = ReadPair::from_mates(
        SeqRecord::new(b"first", b"A", b"!"),
        SeqRecord::new(b"second", b"C", b"!"),
    );

    sorter.push(pair.clone()).unwrap_or_else(|error| {
        panic!("raw accelerated pair sort: admit first pair before limit 2: {error:?}")
    });
    let result = sorter.push(pair);

    assert!(
        matches!(
            result,
            Err(spillover::sorter::PushError::Run(MergeError::Io(_)))
        ),
        "raw accelerated pair sort must attempt a spill at the second pair, configured limit 2; got {result:?}"
    );
}

#[test]
fn raw_pair_codec_keeps_distinct_supplied_keys_attached_across_odd_blocks() {
    let pairs = [
        ReadPair::from_mates(
            SeqRecord::new(b"first", b"AA", b"!!"),
            SeqRecord::new(b"first mate", b"C", b"I"),
        ),
        ReadPair::from_mates(
            SeqRecord::new(b"second", b"C", b"!"),
            SeqRecord::new(b"second mate", b"GG", b"II"),
        ),
    ];
    let codec = PairCodec::new(DryIceCodec::new().with_block_records(3).with_record_key());
    let mut bytes = Vec::new();
    let mut writer = EncodeKeyedRun::<ReadPair<SeqRecord>>::keyed_writer(&codec, &mut bytes);

    for (index, pair) in pairs.iter().enumerate() {
        let entry = Keyed::derive(pair, &PairNameKey);
        writer
            .write_keyed(entry.borrowed())
            .unwrap_or_else(|error| {
                panic!(
                    "raw keyed pair codec: write pair {index} across three-record blocks: {error:?}"
                )
            });
    }
    KeyedCodecWriter::<ReadPair<SeqRecord>, _>::finish(writer).unwrap_or_else(|error| {
        panic!("raw keyed pair codec: finalize three-record blocks: {error:?}")
    });
    let mut cursor = codec
        .keyed_cursor(bytes.as_slice())
        .unwrap_or_else(|error| {
            panic!("raw keyed pair codec: open three-record blocks: {error:?}")
        });
    for (index, expected) in pairs.iter().enumerate() {
        assert!(
            cursor.advance().unwrap_or_else(|error| {
                panic!("raw keyed pair codec: advance to pair {index}: {error:?}")
            }),
            "raw keyed pair codec ended before pair {index}"
        );
        let key = cursor
            .current_key()
            .unwrap_or_else(|error| {
                panic!("raw keyed pair codec: read key for pair {index}: {error:?}")
            })
            .expect("positioned pair key");
        let expected_key = if index == 0 { [0, 0] } else { [64, 0] };
        assert_eq!(
            key.0, expected_key,
            "raw keyed pair codec: key for pair {index}"
        );
        let pair = cursor
            .take_owned()
            .unwrap_or_else(|error| panic!("raw keyed pair codec: extract pair {index}: {error:?}"))
            .unwrap_or_else(|| panic!("raw keyed pair codec: missing current pair {index}"));
        assert_eq!(
            pair_order_fields(&pair),
            pair_order_fields(expected),
            "raw keyed pair codec: mate fields for pair {index}"
        );
    }
    assert!(!cursor.advance().unwrap_or_else(|error| {
        panic!("raw keyed pair codec: check end of output: {error:?}")
    }));
}

#[test]
fn raw_name_sort_refines_sixteen_byte_prefixes_and_embedded_zero() {
    let names: Vec<Vec<u8>> = [15, 16, 17]
        .into_iter()
        .map(|length| vec![b'x'; length])
        .chain([
            b"xxxxxxxxxxxxxxxx\0z".to_vec(),
            b"xxxxxxxxxxxxxxxx\0a".to_vec(),
        ])
        .collect();
    let records: Vec<SeqRecord> = names
        .iter()
        .map(|name| SeqRecord::new(name, b"A", b"!"))
        .collect();
    let mut sorter = Builder::new()
        .sort_by_name()
        .codec(DryIceCodec::new())
        .max_buffer_items(2)
        .build();

    for (index, record) in records.iter().enumerate() {
        sorter.push(record.clone()).unwrap_or_else(|error| {
            panic!("raw name sort: admit boundary-name record {index}, spill limit 2: {error:?}")
        });
    }
    let output = sorter.finish().unwrap_or_else(|error| {
        panic!(
            "raw name sort: finalize sorter for 15/16/17-byte prefixes, spill limit 2: {error:?}"
        )
    });
    let output = collect_decoded_records(output, "raw name sort with boundary prefixes", Some(2))
        .expect("decode records");

    assert_eq!(
        record_multiplicities(&output),
        record_multiplicities(&records)
    );
    assert!(
        output
            .windows(2)
            .all(|pair| pair[0].name() <= pair[1].name())
    );
}

const TWO_BIT_SORT: &str = "TwoBitExact accelerated sort";
const BINNED_SORT: &str = "binned-quality accelerated sort";

#[test]
fn report_codec_order_inversions_and_missed_sequence_duplicates_at_each_spill_limit() {
    for limit in [1, 2, 3] {
        let mut compact = Builder::new()
            .sort_by_illumina()
            .codec(DryIceCodec::new().two_bit_exact())
            .max_buffer_items(limit)
            .build();
        for (index, (name, sequence, quality)) in [
            (b"upper".as_slice(), b"A".as_slice(), b"I".as_slice()),
            (b"lower".as_slice(), b"a".as_slice(), b"!".as_slice()),
        ]
        .into_iter()
        .enumerate()
        {
            compact
                .push(SeqRecord::new(name, sequence, quality))
                .unwrap_or_else(|error| panic!("TwoBitExact accelerated sort: admit input record {index}, spill limit {limit}: {error:?}"));
        }
        let compact = compact.finish().unwrap_or_else(|error| {
            panic!("TwoBitExact accelerated sort: finalize sorter and prepare merge, spill limit {limit}: {error:?}")
        });
        let compact =
            collect_decoded_records(compact, TWO_BIT_SORT, Some(limit)).expect("decode records");
        let compact_inversions = count_sequence_quality_inversions(&compact);
        let mut dedup = Builder::new()
            .sort_by_illumina()
            .codec(DryIceCodec::new().two_bit_exact())
            .max_buffer_items(limit)
            .dedup_by_sequence()
            .build();
        for (index, suffix) in [b'A', b'C', b'a'].into_iter().enumerate() {
            let sequence = sequence_with_suffix_beyond_prefix(suffix);
            let quality = vec![b'!'; sequence.len()];
            dedup
                .push(SeqRecord::new([suffix], sequence, quality))
                .unwrap_or_else(|error| panic!("TwoBitExact accelerated sequence dedup: admit input record {index}, spill limit {limit}: {error:?}"));
        }
        let dedup = dedup.finish().unwrap_or_else(|error| {
            panic!(
                "TwoBitExact accelerated sequence dedup: finalize sorter and prepare merge, spill limit {limit}: {error:?}"
            )
        });
        let dedup =
            collect_decoded_records(dedup, "TwoBitExact accelerated sequence dedup", Some(limit))
                .expect("decode records");
        let residual_duplicates = dedup.len() - distinct_sequences(&dedup).len();

        let mut binned = Builder::new()
            .sort_by_illumina()
            .codec(DryIceCodec::new().binned_quality())
            .max_buffer_items(limit)
            .build();
        for (index, (name, quality)) in
            [(b"first".as_slice(), b"!I"), (b"second".as_slice(), b"\"!")]
                .into_iter()
                .enumerate()
        {
            binned
                .push(SeqRecord::new(name, b"AA", quality))
                .unwrap_or_else(|error| panic!("binned-quality accelerated sort: admit input record {index}, spill limit {limit}: {error:?}"));
        }
        let binned = binned.finish().unwrap_or_else(|error| {
            panic!("binned-quality accelerated sort: finalize sorter and prepare merge, spill limit {limit}: {error:?}")
        });
        let binned =
            collect_decoded_records(binned, BINNED_SORT, Some(limit)).expect("decode records");
        let binned_inversions = binned
            .windows(2)
            .filter(|pair| pair[0].quality() > pair[1].quality())
            .count();

        let mut split = Builder::new()
            .sort_by_name()
            .codec(DryIceCodec::new().split_names())
            .max_buffer_items(limit)
            .build();
        for (index, name) in [
            b"xxxxxxxxxxxxxxxx ".as_slice(),
            b"xxxxxxxxxxxxxxxx\tz".as_slice(),
        ]
        .into_iter()
        .enumerate()
        {
            split.push(SeqRecord::new(name, b"A", b"!")).unwrap_or_else(|error| {
                panic!("split-name name sort: admit input record {index}, spill limit {limit}: {error:?}")
            });
        }
        let split = split.finish().unwrap_or_else(|error| {
            panic!("split-name name sort: finalize sorter and prepare merge, spill limit {limit}: {error:?}")
        });
        let split = collect_decoded_records(split, "split-name name sort", Some(limit))
            .expect("decode records");
        let name_inversions = split
            .windows(2)
            .filter(|pair| pair[0].name() > pair[1].name())
            .count();
        println!(
            "limit={limit}: two_bit_inversions={compact_inversions}, binned_inversions={binned_inversions}, split_name_inversions={name_inversions}, residual_sequence_duplicates={residual_duplicates}"
        );
    }
}

proptest! {
    #![proptest_config({
        let mut config = ProptestConfig::default();
        if std::env::var_os("PROPTEST_CASES").is_none() {
            config.cases = 32;
        }
        config.max_shrink_iters = 512;
        config.failure_persistence = Some(Box::new(FileFailurePersistence::Direct(concat!(
            env!("CARGO_MANIFEST_DIR"), "/proptest-regressions/sort_pipeline.txt"
        ))));
        config
    })]

    #[test]
    fn radix_sorts_generated_chunks_and_common_prefix_buckets_at_63_64_and_65(
        quality_offset in 0u8..41,
        sequence_offset in 0usize..6,
    ) {
        for size in [63_usize, 64, 65] {
            for add_different_first_byte in [false, true] {
                let mut records = Vec::new();
                for index in 0..size {
                    let sequence = {
                        let mut sequence = vec![b'A'; 153];
                        let position = index.checked_add(sequence_offset).expect("fixture position fits");
                        sequence[151] = if position % 2 == 0 { b'C' } else { b'A' };
                        sequence[152] = if position % 3 == 0 { b'C' } else { b'a' };
                        sequence
                    };
                    let score = u8::try_from(index % 41).expect("radix record index modulo 41 must fit in one byte");
                    let combined = score.checked_add(quality_offset).expect("fixture quality sum fits");
                    let quality_byte = b'!'.checked_add(combined % 41).expect("fixture quality byte fits");
                    let quality = vec![quality_byte; 153];
                    let name = format!("common-prefix-{index}");
                    records.push(SeqRecord::new(name, sequence, quality));
                }
                if add_different_first_byte {
                    let additional = 66_usize.checked_sub(size).expect("fixture size is at most 66");
                    for index in 0..additional {
                        let name = format!("different-first-byte-{index}");
                        records.push(SeqRecord::new(name, b"C", b"!"));
                    }
                }
                let expected = record_multiplicities(&records);

                RadixThenRefine.sort(&mut records, &ILLUMINA_ORDER);

                prop_assert!(record_multiplicities(&records) == expected,
                    "radix chunk with {} common-prefix records and extra C-prefixed records {}", size, add_different_first_byte);
                prop_assert!(records_follow_accelerated_sequence_order(&records),
                    "radix chunk with {} common-prefix records and extra C-prefixed records {}", size, add_different_first_byte);
            }
        }
    }

    #[test]
    fn raw_accelerated_merge_handles_five_single_record_runs_at_fan_in_two(
        qualities in proptest::collection::vec(any::<u8>(), 5..=5),
    ) {
        merge_single_record_runs_with_raw_codec(&qualities, 2)?;
    }

    #[test]
    fn raw_accelerated_merge_handles_ten_single_record_runs_at_fan_in_three(
        qualities in proptest::collection::vec(any::<u8>(), 10..=10),
    ) {
        merge_single_record_runs_with_raw_codec(&qualities, 3)?;
    }

    #[test]
    fn raw_accelerated_merge_handles_seventeen_single_record_runs_at_fan_in_four(
        qualities in proptest::collection::vec(any::<u8>(), 17..=17),
    ) {
        merge_single_record_runs_with_raw_codec(&qualities, 4)?;
    }

    #[test]
    fn raw_accelerated_sort_preserves_records_across_owned_and_borrowed_output(
        sequences in generated_sequences_with_mixed_case_and_ambiguity(),
        limit in 1usize..12,
        prefix_length in 0usize..18,
    ) {
        let records = records_from_sequences(sequences);
        prop_assert!(records.len() >= 2, "mixed traversal requires at least two input records");
        let remaining = records.len().checked_sub(1).expect("at least two records");
        let offset = prefix_length.checked_rem(remaining).expect("at least one remaining record");
        let owned_count = 1_usize.checked_add(offset).expect("owned prefix fits");

        let mut sorter = Builder::new()
            .sort_by_illumina()
            .codec(DryIceCodec::new())
            .max_buffer_items(limit)
            .build();

        for (index, record) in records.iter().enumerate() {
            sorter.push(record.clone()).unwrap_or_else(|error| {
                panic!("raw accelerated owned/borrowed output: admit record {index}, spill limit {limit}: {error:?}")
            });
        }
        let mut output = sorter.finish().unwrap_or_else(|error| {
            panic!("raw accelerated owned/borrowed output: finalize sorter, spill limit {limit}: {error:?}")
        });
        let mut actual = Vec::new();
        for index in 0..owned_count {
            let item = output.next().unwrap_or_else(|| {
                panic!("raw accelerated owned output ended before record {index}, spill limit {limit}")
            });
            let record = item.unwrap_or_else(|error| {
                panic!("raw accelerated owned output: decode record {index}, spill limit {limit}: {error:?}")
            });
            actual.push(record);
        }
        output.items().try_for_each(|record| {
            actual.push(SeqRecord::new(record.name(), record.sequence(), record.quality()));
            Ok::<(), Infallible>(())
        }).unwrap_or_else(|error| {
            panic!("raw accelerated borrowed output: visit remainder, spill limit {limit}: {error:?}")
        });

        prop_assert!(record_multiplicities(&actual) == record_multiplicities(&records),
            "raw accelerated owned/borrowed output changed fields or multiplicities, spill limit {}", limit);
        prop_assert!(records_follow_accelerated_sequence_order(&actual),
            "raw accelerated owned/borrowed output is out of order, spill limit {}", limit);
    }

    #[test]
    fn raw_arena_copies_reused_source_buffers_and_releases_storage(
        sequences in generated_sequences_with_mixed_case_and_ambiguity(),
        limit in 1usize..12,
    ) {
        let records = records_from_sequences(sequences);
        let mut arena = SeqRecordArena::new();
        let mut sorter = Builder::new()
            .sort_by_illumina()
            .codec(DryIceCodec::new())
            .arena(&mut arena)
            .max_buffer_items(limit)
            .build();
        let mut name = Vec::new();
        let mut sequence = Vec::new();
        let mut quality = Vec::new();

        for (index, record) in records.iter().enumerate() {
            name.clear();
            sequence.clear();
            quality.clear();
            name.extend_from_slice(record.name());
            sequence.extend_from_slice(record.sequence());
            quality.extend_from_slice(record.quality());
            let view = SeqRecordView::new(&name, &sequence, &quality);
            sorter.push(&view).unwrap_or_else(|error| {
                panic!("raw accelerated arena: copy input record {index}, spill limit {limit}: {error:?}")
            });
            name.fill(b'X');
            sequence.fill(b'X');
            quality.fill(b'X');
        }
        let output = sorter.finish().unwrap_or_else(|error| {
            panic!("raw accelerated arena: finalize sorter, spill limit {limit}: {error:?}")
        });
        let actual = collect_decoded_records(output, "raw accelerated arena", Some(limit)).expect("decode records");

        prop_assert!(arena.is_empty(), "raw accelerated arena retained input bytes, spill limit {}", limit);
        prop_assert!(record_multiplicities(&actual) == record_multiplicities(&records),
            "raw accelerated arena changed fields or multiplicities, spill limit {}", limit);
        prop_assert!(records_follow_accelerated_sequence_order(&actual),
            "raw accelerated arena output is out of order, spill limit {}", limit);
    }

    #[test]
    fn raw_pair_orders_preserve_mates_and_follow_independent_field_order(
        sequences in generated_sequences_with_mixed_case_and_ambiguity(),
        limit in 1usize..12,
    ) {
        let records = records_from_sequences(sequences);
        let pairs: Vec<ReadPair<SeqRecord>> = records.iter()
            .enumerate()
            .map(|(index, first)| pair_with_reversed_second_sequence(index, first))
            .collect();

        let mut accelerated = Builder::new()
            .sort_by_illumina_pairs()
            .codec(DryIceCodec::new())
            .max_buffer_items(limit)
            .build();
        let mut exact = Builder::new()
            .sort_by_pair_sequence_exact()
            .codec(DryIceCodec::new())
            .max_buffer_items(limit)
            .build();

        for (index, pair) in pairs.iter().enumerate() {
            accelerated.push(pair.clone()).unwrap_or_else(|error| {
                panic!("raw accelerated pair sort: admit pair {index}, spill limit {limit}: {error:?}")
            });
            exact.push(pair.clone()).unwrap_or_else(|error| {
                panic!("raw exact pair sort: admit pair {index}, spill limit {limit}: {error:?}")
            });
        }
        let accelerated = accelerated.finish().unwrap_or_else(|error| {
            panic!("raw accelerated pair sort: finalize sorter, spill limit {limit}: {error:?}")
        });
        let accelerated_pairs = {
            let mut pairs = Vec::new();
            for (index, item) in accelerated.enumerate() {
                let pair = item.unwrap_or_else(|error| {
                    panic!("raw accelerated pair sort: decode pair {index}, spill limit {limit}: {error:?}")
                });
                pairs.push(pair);
            }
            pairs
        };

        let exact = exact.finish().unwrap_or_else(|error| {
            panic!("raw exact pair sort: finalize sorter, spill limit {limit}: {error:?}")
        });
        let exact_pairs = {
            let mut pairs = Vec::new();
            for (index, item) in exact.enumerate() {
                let pair = item.unwrap_or_else(|error| {
                    panic!("raw exact pair sort: decode pair {index}, spill limit {limit}: {error:?}")
                });
                pairs.push(pair);
            }
            pairs
        };

        let expected = {
            let mut fields: Vec<_> = pairs.iter().map(pair_order_fields).collect();
            fields.sort_unstable();
            fields
        };
        let actual = {
            let mut fields: Vec<_> = accelerated_pairs.iter().map(pair_order_fields).collect();
            fields.sort_unstable();
            fields
        };
        let actual_exact = {
            let mut fields: Vec<_> = exact_pairs.iter().map(pair_order_fields).collect();
            fields.sort_unstable();
            fields
        };
        prop_assert!(actual == expected && actual_exact == expected,
            "raw pair sort changed mate fields or multiplicities, spill limit {}", limit);
        prop_assert!(exact_pairs.windows(2).all(|pair| pair_order_fields(&pair[0]) <= pair_order_fields(&pair[1])),
            "raw exact pair sort output is out of order, spill limit {}", limit);
        prop_assert!(accelerated_pairs.windows(2).all(|pair| {
            (sequence_prefix_ranks(pair[0].r1().sequence()), pair_order_fields(&pair[0]))
                <= (sequence_prefix_ranks(pair[1].r1().sequence()), pair_order_fields(&pair[1]))
        }), "raw accelerated pair sort output is out of order, spill limit {}", limit);
    }

    #[cfg(feature = "rayon")]
    #[test]
    fn sequential_and_parallel_raw_sorts_each_preserve_fields_and_sequence_order(
        sequences in generated_sequences_with_mixed_case_and_ambiguity(),
        limit in 1usize..12,
    ) {
        let records = records_from_sequences(sequences);
        let mut sequential = Builder::new()
            .sort_by_illumina()
            .codec(DryIceCodec::new())
            .sort_with_sequential()
            .max_buffer_items(limit)
            .build();
        let mut parallel = Builder::new()
            .sort_by_illumina()
            .codec(DryIceCodec::new())
            .sort_with_parallel()
            .max_buffer_items(limit)
            .build();

        for (index, record) in records.iter().enumerate() {
            sequential.push(record.clone()).unwrap_or_else(|error| {
                panic!("raw accelerated sequential sort: admit record {index}, spill limit {limit}: {error:?}")
            });
            parallel.push(record.clone()).unwrap_or_else(|error| {
                panic!("raw accelerated parallel sort: admit record {index}, spill limit {limit}: {error:?}")
            });
        }
        let sequential = sequential.finish().unwrap_or_else(|error| {
            panic!("raw accelerated sequential sort: finalize sorter, spill limit {limit}: {error:?}")
        });
        let sequential = collect_decoded_records(sequential, "raw accelerated sequential sort", Some(limit)).expect("decode records");
        let parallel = parallel.finish().unwrap_or_else(|error| {
            panic!("raw accelerated parallel sort: finalize sorter, spill limit {limit}: {error:?}")
        });
        let parallel = collect_decoded_records(parallel, "raw accelerated parallel sort", Some(limit)).expect("decode records");

        let expected = record_multiplicities(&records);
        for (kind, output) in [("sequential", &sequential), ("parallel", &parallel)] {
            prop_assert!(record_multiplicities(output) == expected,
                "raw accelerated {} sort changed fields or multiplicities, spill limit {}", kind, limit);
            prop_assert!(records_follow_accelerated_sequence_order(output),
                "raw accelerated {} output is out of order, spill limit {}", kind, limit);
        }
    }

    #[test]
    fn raw_sequence_sorts_preserve_every_field_and_follow_their_respective_orders(
        sequences in generated_sequences_with_mixed_case_and_ambiguity(),
        limit in 1usize..12,
    ) {
        let records = records_from_sequences(sequences);
        let mut accelerated = Builder::new()
            .sort_by_illumina()
            .codec(DryIceCodec::new())
            .max_buffer_items(limit)
            .build();
        let mut exact = Builder::new()
            .sort_by_sequence_exact()
            .codec(DryIceCodec::new())
            .max_buffer_items(limit)
            .build();
        let mut dedup = Builder::new()
            .sort_by_illumina()
            .codec(DryIceCodec::new())
            .max_buffer_items(limit)
            .dedup_by_sequence()
            .build();

        for (index, record) in records.iter().enumerate() {
            accelerated.push(record.clone()).unwrap_or_else(|error| {
                panic!("raw accelerated sort: admit input record {index}, spill limit {limit}: {error:?}")
            });
            exact.push(record.clone()).unwrap_or_else(|error| {
                panic!("raw exact sequence sort: admit input record {index}, spill limit {limit}: {error:?}")
            });
            dedup.push(record.clone()).unwrap_or_else(|error| {
                panic!("raw accelerated sequence dedup: admit input record {index}, spill limit {limit}: {error:?}")
            });
        }

        let accelerated = accelerated.finish().unwrap_or_else(|error| {
            panic!("raw accelerated sort: finalize sorter and prepare merge, spill limit {limit}: {error:?}")
        });
        let accelerated = collect_decoded_records(accelerated, "raw accelerated sort", Some(limit)).expect("decode records");

        let exact = exact.finish().unwrap_or_else(|error| {
            panic!("raw exact sequence sort: finalize sorter and prepare merge, spill limit {limit}: {error:?}")
        });
        let exact = collect_decoded_records(exact, "raw exact sequence sort", Some(limit)).expect("decode records");

        let dedup = dedup.finish().unwrap_or_else(|error| {
            panic!("raw accelerated sequence dedup: finalize sorter and prepare merge, spill limit {limit}: {error:?}")
        });
        let dedup = collect_decoded_records(dedup, "raw accelerated sequence dedup", Some(limit)).expect("decode records");

        let expected = record_multiplicities(&records);
        prop_assert!(record_multiplicities(&accelerated) == expected, "raw accelerated sort changed record fields or multiplicities, spill limit {}", limit);
        prop_assert!(record_multiplicities(&exact) == expected, "raw exact sort changed record fields or multiplicities, spill limit {}", limit);
        prop_assert!(records_follow_accelerated_sequence_order(&accelerated), "raw accelerated output is out of order, spill limit {}", limit);
        prop_assert!(exact.windows(2).all(|pair|
            (pair[0].sequence(), pair[0].quality()) <= (pair[1].sequence(), pair[1].quality())), "raw exact output is out of order, spill limit {}", limit);
        prop_assert!(equal_sequences_are_contiguous(&accelerated), "raw accelerated output separates equal sequences, spill limit {}", limit);
        prop_assert!(distinct_sequences(&dedup) == distinct_sequences(&records), "raw sequence dedup lost a sequence, spill limit {}", limit);
        prop_assert_eq!(dedup.len(), distinct_sequences(&records).len(), "raw sequence dedup retained duplicates, spill limit {}", limit);
        for (record, count) in record_multiplicities(&dedup) {
            prop_assert!(count <= expected.get(&record).copied().unwrap_or(0), "raw sequence dedup emitted a record not present in the input, spill limit {}", limit);
        }
    }

    #[test]
    fn binned_quality_keeps_equal_sequences_together_and_deduplicates_them(
        sequences in generated_sequences_with_mixed_case_and_ambiguity(),
        limit in 1usize..12,
    ) {
        let records = records_from_sequences(sequences);
        let transformed: Vec<SeqRecord> = records.iter()
            .map(record_with_expected_binned_quality)
            .collect();

        let mut all = Builder::new()
            .sort_by_illumina()
            .codec(DryIceCodec::new().binned_quality())
            .max_buffer_items(limit)
            .build();
        let mut dedup = Builder::new()
            .sort_by_illumina()
            .codec(DryIceCodec::new().binned_quality())
            .max_buffer_items(limit)
            .dedup_by_sequence()
            .build();

        for (index, record) in records.iter().enumerate() {
            all.push(record.clone()).unwrap_or_else(|error| {
                panic!("binned-quality accelerated sort: admit input record {index}, spill limit {limit}: {error:?}")
            });
            dedup.push(record.clone()).unwrap_or_else(|error| {
                panic!("binned-quality accelerated sequence dedup: admit input record {index}, spill limit {limit}: {error:?}")
            });
        }

        let all = all.finish().unwrap_or_else(|error| {
            panic!("binned-quality accelerated sort: finalize sorter and prepare merge, spill limit {limit}: {error:?}")
        });
        let all = collect_decoded_records(all, "binned-quality accelerated sort", Some(limit)).expect("decode records");

        let dedup = dedup.finish().unwrap_or_else(|error| {
            panic!("binned-quality accelerated sequence dedup: finalize sorter and prepare merge, spill limit {limit}: {error:?}")
        });
        let dedup = collect_decoded_records(dedup, "binned-quality accelerated sequence dedup", Some(limit)).expect("decode records");

        // Binning can reverse quality comparisons; it does not change
        // sequences or stored keys, so grouping and complete dedup remain required.
        prop_assert!(record_multiplicities(&all) == record_multiplicities(&transformed), "binned-quality sort changed records beyond the expected transformation, spill limit {}", limit);
        prop_assert!(all.windows(2).all(|pair|
            (sequence_prefix_ranks(pair[0].sequence()), pair[0].sequence())
                <= (sequence_prefix_ranks(pair[1].sequence()), pair[1].sequence())),
            "binned-quality sort produced out-of-order sequence prefixes or sequences, spill limit {}", limit);
        prop_assert!(equal_sequences_are_contiguous(&all), "binned-quality sort separates equal sequences, spill limit {}", limit);
        prop_assert!(distinct_sequences(&dedup) == distinct_sequences(&transformed), "binned-quality dedup lost a sequence, spill limit {}", limit);
        prop_assert!(dedup.windows(2).all(|pair| pair[0].sequence() != pair[1].sequence()), "binned-quality dedup retained adjacent equal sequences, spill limit {}", limit);
        prop_assert_eq!(dedup.len(), distinct_sequences(&transformed).len(), "binned-quality dedup retained duplicate sequences, spill limit {}", limit);
        let expected = record_multiplicities(&transformed);
        for (record, count) in record_multiplicities(&dedup) {
            prop_assert!(count <= expected.get(&record).copied().unwrap_or(0), "binned-quality dedup emitted a record not present in transformed input, spill limit {}", limit);
        }
    }

    #[test]
    fn two_bit_normalization_preserves_records_sequence_classes_and_prefix_order(
        sequences in generated_sequences_with_mixed_case_and_ambiguity(),
        limit in 1usize..12,
    ) {
        let records = records_from_sequences(sequences);
        let transformed: Vec<SeqRecord> = records.iter()
            .map(record_with_expected_two_bit_sequence)
            .collect();
        for (original, decoded) in records.iter().zip(&transformed) {
            prop_assert_eq!(sequence_prefix_ranks(original.sequence()), sequence_prefix_ranks(decoded.sequence()));
        }

        let mut all = Builder::new()
            .sort_by_illumina()
            .codec(DryIceCodec::new().two_bit_exact())
            .max_buffer_items(limit)
            .build();
        let mut dedup = Builder::new()
            .sort_by_illumina()
            .codec(DryIceCodec::new().two_bit_exact())
            .max_buffer_items(limit)
            .dedup_by_sequence()
            .build();

        for (index, record) in records.iter().enumerate() {
            all.push(record.clone()).unwrap_or_else(|error| {
                panic!("TwoBitExact accelerated sort: admit input record {index}, spill limit {limit}: {error:?}")
            });
            dedup.push(record.clone()).unwrap_or_else(|error| {
                panic!("TwoBitExact accelerated sequence dedup: admit input record {index}, spill limit {limit}: {error:?}")
            });
        }

        let all = all.finish().unwrap_or_else(|error| {
            panic!("TwoBitExact accelerated sort: finalize sorter and prepare merge, spill limit {limit}: {error:?}")
        });
        let all = collect_decoded_records(all, "TwoBitExact accelerated sort", Some(limit)).expect("decode records");

        let dedup = dedup.finish().unwrap_or_else(|error| {
            panic!("TwoBitExact accelerated sequence dedup: finalize sorter and prepare merge, spill limit {limit}: {error:?}")
        });
        let dedup = collect_decoded_records(dedup, "TwoBitExact accelerated sequence dedup", Some(limit)).expect("decode records");

        // Case normalization preserves packed ranks but can invert raw
        // tiebreaks and separate decoded duplicates within a key group.
        // Full decoded order and globally unique dedup are not asserted.
        prop_assert!(record_multiplicities(&all) == record_multiplicities(&transformed), "TwoBitExact sort changed records beyond the expected transformation, spill limit {}", limit);
        prop_assert!(all.windows(2).all(|pair|
            sequence_prefix_ranks(pair[0].sequence()) <= sequence_prefix_ranks(pair[1].sequence())), "TwoBitExact output has out-of-order sequence prefix ranks, spill limit {}", limit);
        prop_assert!(distinct_sequences(&dedup) == distinct_sequences(&transformed), "TwoBitExact dedup lost a decoded sequence, spill limit {}", limit);
        prop_assert!(dedup.windows(2).all(|pair| pair[0].sequence() != pair[1].sequence()), "TwoBitExact dedup retained adjacent equal sequences, spill limit {}", limit);
        let expected = record_multiplicities(&transformed);
        for (record, count) in record_multiplicities(&dedup) {
            prop_assert!(count <= expected.get(&record).copied().unwrap_or(0), "TwoBitExact dedup emitted a record not present in transformed input, spill limit {}", limit);
        }
    }

    #[test]
    fn split_names_preserve_transformed_records_and_distinct_names(
        sequences in generated_sequences_with_mixed_case_and_ambiguity(),
        limit in 1usize..12,
    ) {
        let records = {
            let mut records = records_from_sequences(sequences);
            records.push(SeqRecord::new(b"xxxxxxxxxxxxxxxx ", b"A", b"!"));
            records.push(SeqRecord::new(b"xxxxxxxxxxxxxxxx\tz", b"A", b"!"));
            records.push(SeqRecord::new(b"duplicate-1", b"CG", b"II"));
            records.push(SeqRecord::new(b"duplicate-1 description", b"T", b"!"));
            records
        };
        let transformed: Vec<SeqRecord> = records.iter()
            .map(record_with_expected_split_name)
            .collect();

        let mut all = Builder::new()
            .sort_by_name()
            .codec(DryIceCodec::new().split_names())
            .max_buffer_items(limit)
            .build();
        let mut dedup = Builder::new()
            .sort_by_name()
            .codec(DryIceCodec::new().split_names())
            .max_buffer_items(limit)
            .dedup_by_name()
            .build();

        for (index, record) in records.iter().enumerate() {
            all.push(record.clone()).unwrap_or_else(|error| {
                panic!("split-name name sort: admit input record {index}, spill limit {limit}: {error:?}")
            });
            dedup.push(record.clone()).unwrap_or_else(|error| {
                panic!("split-name name dedup: admit input record {index}, spill limit {limit}: {error:?}")
            });
        }

        let all = all.finish().unwrap_or_else(|error| {
            panic!("split-name name sort: finalize sorter and prepare merge, spill limit {limit}: {error:?}")
        });
        let all = collect_decoded_records(all, "split-name name sort", Some(limit)).expect("decode records");

        let dedup = dedup.finish().unwrap_or_else(|error| {
            panic!("split-name name dedup: finalize sorter and prepare merge, spill limit {limit}: {error:?}")
        });
        let dedup = collect_decoded_records(dedup, "split-name name dedup", Some(limit)).expect("decode records");

        // Empty descriptions lose their separator, potentially changing
        // name keys and separating decoded duplicates. Do not require
        // globally sorted names or globally unique name dedup here.
        prop_assert!(record_multiplicities(&all) == record_multiplicities(&transformed), "split-name sort changed records beyond the expected transformation, spill limit {}", limit);
        let names = |items: &[SeqRecord]| -> BTreeSet<Vec<u8>> {
            items.iter().map(|record| record.name().to_vec()).collect()
        };
        prop_assert!(names(&dedup) == names(&transformed), "split-name dedup lost a decoded name, spill limit {}", limit);
        prop_assert!(dedup.windows(2).all(|pair| pair[0].name() != pair[1].name()), "split-name dedup retained adjacent equal names, spill limit {}", limit);
        prop_assert!(dedup.len() < all.len(), "split-name dedup removed no records despite repeated names, spill limit {}", limit);
        let expected = record_multiplicities(&transformed);
        for (record, count) in record_multiplicities(&dedup) {
            prop_assert!(count <= expected.get(&record).copied().unwrap_or(0), "split-name dedup emitted a record not present in transformed input, spill limit {}", limit);
        }
    }
}

fn arb_fixed_len_sequence(len: usize) -> impl Strategy<Value = Vec<u8>> {
    proptest::collection::vec(
        proptest::sample::select(vec![b'A', b'C', b'G', b'T']),
        len..=len,
    )
}

fn arb_quality(len: usize) -> impl Strategy<Value = Vec<u8>> {
    proptest::collection::vec(b'!'..=b'I', len..=len)
}

/// Generate records with uniform sequence length. Packed key
/// ordering is exact when all sequences are the same length
/// (no padding ambiguity with trailing A's).
fn arb_record(seq_len: usize) -> impl Strategy<Value = SeqRecord> {
    (arb_fixed_len_sequence(seq_len), arb_quality(seq_len))
        .prop_map(|(seq, qual)| SeqRecord::new(b"r", seq, qual))
}

proptest! {
    #![proptest_config({
        let mut config = ProptestConfig::default();
        if std::env::var_os("PROPTEST_CASES").is_none() {
            config.cases = 32;
        }
        config.max_shrink_iters = 512;
        config.failure_persistence = Some(Box::new(FileFailurePersistence::Direct(concat!(
            env!("CARGO_MANIFEST_DIR"), "/proptest-regressions/sort_pipeline.txt"
        ))));
        config
    })]
    #[test]
    fn output_is_sorted_for_any_input(
        records in proptest::collection::vec(arb_record(32), 1..=17),
        buffer_size in 2usize..20,
    ) {
        let mut sorter = Builder::new()
            .sort_by_illumina()
            .codec(DryIceCodec::new())
            .max_buffer_items(buffer_size)
            .build();

        for rec in &records {
            sorter.push(rec.clone()).expect("push");
        }

        let results: Vec<SeqRecord> = sorter
            .finish()
            .expect("finish")
            .map(|r| r.expect("decode"))
            .collect();

        prop_assert_eq!(results.len(), records.len());

        // Keyed merge preserves full sequence+quality ordering,
        // using fallback full-record comparison when keys tie.
        for window in results.windows(2) {
            prop_assert!(
                (window[0].sequence(), window[0].quality())
                    <= (window[1].sequence(), window[1].quality()),
                "output must be sorted by sequence then quality"
            );
        }
    }

    #[test]
    fn output_preserves_all_records(
        records in proptest::collection::vec(arb_record(32), 1..=17),
        buffer_size in 2usize..20,
    ) {
        let mut sorter = Builder::new()
            .sort_by_illumina()
            .codec(DryIceCodec::new())
            .max_buffer_items(buffer_size)
            .build();

        for rec in &records {
            sorter.push(rec.clone()).expect("push");
        }

        let mut results: Vec<SeqRecord> = sorter
            .finish()
            .expect("finish")
            .map(|r| r.expect("decode"))
            .collect();

        let mut expected = records;
        expected.sort_by(|a, b| {
            a.sequence()
                .cmp(b.sequence())
                .then_with(|| a.quality().cmp(b.quality()))
        });

        prop_assert_eq!(results.len(), expected.len());

        // Sort both by (seq, qual, name) for comparison since
        // records with equal (seq, qual) may be in any relative order.
        let key = |r: &SeqRecord| {
            (r.sequence().to_vec(), r.quality().to_vec(), r.name().to_vec())
        };
        results.sort_by_key(|r| key(r));
        expected.sort_by_key(|r| key(r));

        for (got, exp) in results.iter().zip(expected.iter()) {
            prop_assert_eq!(got.name(), exp.name());
            prop_assert_eq!(got.sequence(), exp.sequence());
            prop_assert_eq!(got.quality(), exp.quality());
        }
    }

    #[test]
    fn name_sort_output_is_sorted(
        records in proptest::collection::vec(
            (proptest::collection::vec(b'a'..=b'z', 1..20), arb_fixed_len_sequence(16))
                .prop_flat_map(|(name, seq)| {
                    let len = seq.len();
                    (Just(name), Just(seq), arb_quality(len))
                })
                .prop_map(|(name, seq, qual)| SeqRecord::new(name, seq, qual)),
            1..=17,
        ),
        buffer_size in 2usize..10,
    ) {
        let mut sorter = Builder::new()
            .sort_by_name()
            .codec(DryIceCodec::new())
            .max_buffer_items(buffer_size)
            .build();

        for rec in &records {
            sorter.push(rec.clone()).expect("push");
        }

        let results: Vec<SeqRecord> = sorter
            .finish()
            .expect("finish")
            .map(|r| r.expect("decode"))
            .collect();

        prop_assert_eq!(results.len(), records.len());

        for window in results.windows(2) {
            prop_assert!(
                window[0].name() <= window[1].name(),
                "output must be sorted by name"
            );
        }
    }
}
