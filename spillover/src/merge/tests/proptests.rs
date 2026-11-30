use super::*;

// The high bytes identify a record; only the low byte participates in ordering.
#[derive(Clone, Copy)]
struct RoundedScoreCodec;

#[derive(Clone, Copy)]
struct ScoreOnly;

impl Compare<u64> for ScoreOnly {
    fn compare(&self, left: &u64, right: &u64) -> Ordering {
        (left & 255).cmp(&(right & 255))
    }
}

impl Codec for RoundedScoreCodec {
    type Error = std::io::Error;
    type Cursor<R: Read> = U64KeyedReader<R>;

    fn cursor<R: Read>(&self, source: R) -> Result<Self::Cursor<R>, Self::Error> {
        U64KeyedCodec.cursor(source)
    }
}

struct RoundedScoreReader<R: Read>(U64OnlyKeyedReader<R>);

impl<R: Read> CodecCursor for RoundedScoreReader<R> {
    type Error = std::io::Error;
    type Record = u64;

    fn advance(&mut self) -> Result<bool, Self::Error> {
        let advanced = self.0.advance()?;
        if let Some(record) = &mut self.0.current {
            *record &= !3;
        }
        Ok(advanced)
    }

    fn with_current<T>(&mut self, f: impl FnOnce(&u64) -> T) -> Result<Option<T>, Self::Error> {
        self.0.with_current(f)
    }
}

impl<R: Read> TakeOwned for RoundedScoreReader<R> {
    type Owned = u64;

    fn take_owned(&mut self) -> Result<Option<u64>, Self::Error> {
        self.0.take_owned()
    }
}

impl<R: Read> KeyedCodecCursor<u8> for RoundedScoreReader<R> {
    fn current_key(&self) -> Result<Option<u8>, Self::Error> {
        self.0.current_key()
    }
}

impl KeyedCodec for RoundedScoreCodec {
    type Key = u8;
    type KeyedCursor<R: Read> = RoundedScoreReader<R>;

    fn keyed_cursor<R: Read>(&self, source: R) -> Result<Self::KeyedCursor<R>, Self::Error> {
        let reader = U64KeyedCodec.keyed_cursor(source)?;
        Ok(RoundedScoreReader(reader))
    }
}

impl EncodeKeyedRun<u64> for RoundedScoreCodec {
    type KeyedWriter<W: Write> = U64OnlyKeyedWriter<W>;

    fn keyed_writer<W: Write>(&self, dest: W) -> Self::KeyedWriter<W> {
        U64OnlyKeyedWriter {
            inner: BufWriter::new(dest),
        }
    }
}

impl DeriveKey<u64> for RoundedScoreCodec {
    fn derive_key(&self, item: &u64) -> u8 {
        u8::try_from(item & 255).expect("masked score fits in u8")
    }
}

fn inspect_scored_run(run: &SortedRun, context: &str) -> Vec<(u64, u8)> {
    let file = run
        .reopen()
        .unwrap_or_else(|error| panic!("{context}: open sorted run file: {error}"));
    let mut cursor = RoundedScoreCodec
        .keyed_cursor(file)
        .unwrap_or_else(|error| panic!("{context}: create keyed run cursor: {error}"));
    let mut entries = Vec::new();

    loop {
        let index = entries.len();
        let advanced = cursor
            .advance()
            .unwrap_or_else(|error| panic!("{context}: advance to record {index}: {error}"));
        if !advanced {
            break;
        }

        let key = cursor
            .current_key()
            .unwrap_or_else(|error| {
                panic!("{context}: read stored key for record {index}: {error}")
            })
            .expect("positioned key");
        let record = cursor
            .with_current(|record| *record)
            .unwrap_or_else(|error| panic!("{context}: read record data at index {index}: {error}"))
            .expect("positioned record");
        entries.push((record, key));
    }

    entries
}

fn independently_rounded_record(record: u64) -> u64 {
    let identity = record >> 8;
    let original_score = record & 255;
    let rounded_score = original_score & !3;

    (identity << 8) | rounded_score
}

fn assert_final_scored_records(original: &[u64], actual: &[u64], fan_in: usize, count: usize) {
    let original_scores: Vec<u8> = {
        let mut scores = original
            .iter()
            .map(|record| u8::try_from(record & 255).expect("masked score fits in u8"))
            .collect::<Vec<_>>();
        scores.sort_unstable();
        scores
    };

    let actual_scores: Vec<u8> = actual
        .iter()
        .enumerate()
        .map(|(index, record)| {
            let identity = usize::try_from(record >> 8).expect("identity fits in usize");
            let original_record = original.get(identity).unwrap_or_else(|| {
                panic!("read final record {index}: unknown identity {identity}: fan-in={fan_in}, initial runs={count}")
            });
            u8::try_from(original_record & 255).expect("masked score fits in u8")
        })
        .collect();

    assert_eq!(
        actual_scores, original_scores,
        "final original-key order: fan-in={fan_in}, initial runs={count}"
    );
    let expected: Vec<u64> = {
        let mut records = original
            .iter()
            .copied()
            .map(independently_rounded_record)
            .collect::<Vec<_>>();
        records.sort_unstable();
        records
    };
    let actual_sorted = {
        let mut records = actual.to_vec();
        records.sort_unstable();
        records
    };

    assert_eq!(
        actual_sorted, expected,
        "final transformed record multiset: fan-in={fan_in}, initial runs={count}"
    );
}

fn scored_input_runs(scores: Vec<Vec<u8>>) -> Vec<Vec<u64>> {
    let mut next_identity = 0_u64;
    let mut runs = Vec::new();

    for mut batch in scores {
        // Every run contains the same non-multiple of four.
        batch.push(1);
        batch.sort_unstable();

        let first_identity = next_identity;
        let batch_len = u64::try_from(batch.len()).expect("batch length fits in u64");
        next_identity = next_identity
            .checked_add(batch_len)
            .expect("identity fits in u64");
        let records = batch
            .into_iter()
            .enumerate()
            .map(|(index, score)| {
                let offset = u64::try_from(index).expect("index fits in u64");
                let identity = first_identity
                    .checked_add(offset)
                    .expect("identity fits in u64");
                (identity << 8) | u64::from(score)
            })
            .collect();
        runs.push(records);
    }

    runs
}

fn assert_intermediate_scored_run(
    original: &[u64],
    expected: Vec<(u64, u8)>,
    actual: Vec<(u64, u8)>,
    label: &str,
) {
    for (record_index, &(record, key)) in actual.iter().enumerate() {
        let identity = usize::try_from(record >> 8).expect("identity fits in usize");
        let original_record = original.get(identity).unwrap_or_else(|| {
            panic!("{label}: unknown identity at record {record_index}: {identity}")
        });
        let original_score = original_record & 255;
        assert_eq!(
            u64::from(key),
            original_score,
            "{label}: original key at record {record_index}, identity={identity}"
        );
    }

    let keys_are_ordered = actual.windows(2).all(|pair| pair[0].1 <= pair[1].1);
    assert!(
        keys_are_ordered,
        "{label}: intermediate records are not in stored key order"
    );

    let expected = {
        let mut entries = expected;
        entries.sort_unstable();
        entries
    };
    let actual = {
        let mut entries = actual;
        entries.sort_unstable();
        entries
    };
    assert_eq!(actual, expected, "{label}: record and key multiset");
}

fn assert_original_keys_through_two_passes(fan_in: usize, scores: Vec<Vec<u8>>) {
    let count = fan_in
        .checked_mul(fan_in)
        .and_then(|n| n.checked_add(1))
        .expect("run count fits");
    let config = merge_config(fan_in, count);
    let merger = RunMerger::new(RoundedScoreCodec, ScoreOnly, config.clone());
    let batches = scored_input_runs(scores);
    let original: Vec<u64> = batches.iter().flatten().copied().collect();
    let runs: Vec<SortedRun> = batches
        .into_iter()
        .enumerate()
        .map(|(run_index, records)| {
            merger.spill_sorted_with_keys(records).unwrap_or_else(|error| {
                panic!("spill input run {run_index}: fan-in={fan_in}, initial runs={count}: {error:?}")
            })
        })
        .collect();

    assert_eq!(
        runs.len(),
        count,
        "initial run count: fan-in={fan_in}, initial runs={count}"
    );
    let context = KeyedContext {
        codec: RoundedScoreCodec,
        config,
        primary: Natural,
        secondary: ScoreOnly,
        mode: std::marker::PhantomData::<fn() -> ()>,
    };

    let mut writes = 0;
    let validated_fan_in = FanIn::new(fan_in).expect("fan-in must be at least two");
    let reduced = reduce_runs(runs, validated_fan_in, |group| {
        // f²+1 inputs produce f+1 writes in pass one, then two in pass two.
        let first_pass_writes = fan_in.checked_add(1).expect("pass count fits");
        let pass = if writes < first_pass_writes { 1 } else { 2 };
        let run_index = if pass == 1 {
            writes
        } else {
            writes.checked_sub(first_pass_writes).expect("second pass follows first")
        };
        let label = format!(
            "intermediate pass {pass}, run {run_index}: fan-in={fan_in}, initial runs={count}"
        );

        let source = if pass == 1 { "initial" } else { "previous intermediate" };
        let expected: Vec<_> = group
            .iter()
            .enumerate()
            .flat_map(|(input_index, run)| {
                let input_label = format!("{label}: read {source} input file {input_index}");
                inspect_scored_run(run, &input_label)
            })
            .collect();

        let run = context
            .spill_group(group)
            .unwrap_or_else(|error| panic!("{label}: write intermediate sorted run: {error:?}"));

        let output_label = format!("{label}: read newly written intermediate file");
        let actual = inspect_scored_run(&run, &output_label);
        assert_intermediate_scored_run(&original, expected, actual, &label);

        writes = writes.checked_add(1).expect("write count fits");
        Ok(run)
    })
    .unwrap_or_else(|error: MergeError<std::io::Error>| {
        panic!("merge input sorted runs into intermediate runs: fan-in={fan_in}, initial runs={count}: {error:?}")
    });

    assert_eq!(
        writes,
        fan_in.checked_add(3).expect("write count fits"),
        "two intermediate passes: fan-in={fan_in}, initial runs={count}"
    );
    assert_eq!(
        reduced.len(),
        2,
        "runs after two intermediate passes: fan-in={fan_in}, initial runs={count}"
    );
    let output = merger
        .merge_keyed(reduced, Natural)
        .unwrap_or_else(|error| {
            panic!("start final merge: fan-in={fan_in}, initial runs={count}: {error:?}")
        });
    let actual: Vec<u64> = output
        .enumerate()
        .map(|(index, result)| {
            result.unwrap_or_else(|error| {
                panic!(
                    "read final record {index}: fan-in={fan_in}, initial runs={count}: {error:?}"
                )
            })
        })
        .collect();

    assert_final_scored_records(&original, &actual, fan_in, count);
}

#[test]
fn original_keys_survive_two_passes_for_fan_in_two_three_and_four() {
    for fan_in in 2_usize..=4 {
        let count = fan_in
            .checked_mul(fan_in)
            .and_then(|n| n.checked_add(1))
            .expect("run count fits");
        let scores = vec![vec![0, 3, 4, 7]; count];
        assert_original_keys_through_two_passes(fan_in, scores);
    }
}

#[derive(Clone, Copy, Debug)]
enum InitialRunCount {
    OneBelowFanIn,
    EqualToFanIn,
    OneAboveFanIn,
    EqualToFanInSquared,
    OneAboveFanInSquared,
}

fn initial_run_count(fan_in: usize, scenario: InitialRunCount) -> usize {
    match scenario {
        InitialRunCount::OneBelowFanIn => fan_in.checked_sub(1).expect("fan-in is positive"),
        InitialRunCount::EqualToFanIn => fan_in,
        InitialRunCount::OneAboveFanIn => fan_in.checked_add(1).expect("run count fits"),
        InitialRunCount::EqualToFanInSquared => fan_in.checked_mul(fan_in).expect("run count fits"),
        InitialRunCount::OneAboveFanInSquared => fan_in
            .checked_mul(fan_in)
            .and_then(|n| n.checked_add(1))
            .expect("run count fits"),
    }
}

fn sorted_input_runs(scenario: InitialRunCount) -> impl Strategy<Value = (usize, Vec<Vec<u64>>)> {
    (2usize..=4).prop_flat_map(move |fan_in| {
        let count = initial_run_count(fan_in, scenario);
        let value = prop_oneof![8 => 0u64..8, 1 => Just(u64::MAX), 1 => 0u64..=u64::MAX];

        let batch = proptest::collection::vec(value, 1..=16).prop_map(|mut values| {
            values.sort_unstable();
            values
        });

        proptest::collection::vec(batch, count).prop_map(move |batches| (fan_in, batches))
    })
}

fn merge_config(fan_in: usize, initial_count: usize) -> MergeConfig {
    let max_fan_in = FanIn::new(fan_in).unwrap_or_else(|| {
        panic!(
            "configure merge: fan-in {fan_in} must be at least two; initial runs={initial_count}"
        )
    });
    MergeConfig {
        max_fan_in,
        ..MergeConfig::default()
    }
}

fn spill_runs(
    merger: &RunMerger<U64Codec, Natural>,
    batches: &[Vec<u64>],
    fan_in: usize,
) -> Vec<SortedRun> {
    let initial_count = batches.len();
    batches
        .iter()
        .enumerate()
        .map(|(run_index, batch)| {
            merger
                .spill_sorted(batch.iter().copied())
                .unwrap_or_else(|error| {
                    panic!("spill input run {run_index}: fan-in={fan_in}, initial runs={initial_count}: {error:?}")
                })
        })
        .collect()
}

fn collect_merged_values(
    merger: RunMerger<U64Codec, Natural>,
    runs: Vec<SortedRun>,
    fan_in: usize,
    initial_count: usize,
) -> Vec<u64> {
    let output = merger
        .merge(runs)
        .unwrap_or_else(|error| {
            panic!("failed to start merging sorted runs: fan-in={fan_in}, initial runs={initial_count}: {error:?}")
        });

    output
        .enumerate()
        .map(|(record_index, result)| {
            result.unwrap_or_else(|error| {
                panic!("read merged output record {record_index}: fan-in={fan_in}, initial runs={initial_count}: {error:?}")
            })
        })
        .collect()
}

fn assert_merge_preserves_sorted_input_values(
    fan_in: usize,
    batches: &[Vec<u64>],
) -> Result<(), TestCaseError> {
    let initial_count = batches.len();
    let expected: Vec<u64> = {
        let mut values = batches.iter().flatten().copied().collect::<Vec<_>>();
        values.sort_unstable();
        values
    };

    let config = merge_config(fan_in, initial_count);
    let merger = RunMerger::new(U64Codec, Natural, config);
    let runs = spill_runs(&merger, batches, fan_in);

    prop_assert_eq!(
        runs.len(),
        initial_count,
        "spilled run count: fan-in={}, initial runs={}",
        fan_in,
        initial_count
    );
    let actual = collect_merged_values(merger, runs, fan_in, initial_count);

    prop_assert_eq!(
        actual,
        expected,
        "merged values differ from sorted input values: fan-in={}, initial runs={}",
        fan_in,
        initial_count
    );

    Ok(())
}

#[test]
fn merge_preserves_all_values_including_when_input_runs_are_empty() {
    let scenarios = [
        InitialRunCount::OneBelowFanIn,
        InitialRunCount::EqualToFanIn,
        InitialRunCount::OneAboveFanIn,
        InitialRunCount::EqualToFanInSquared,
        InitialRunCount::OneAboveFanInSquared,
    ];

    for fan_in in 2..=4 {
        for scenario in scenarios {
            let count = initial_run_count(fan_in, scenario);
            let batches = vec![vec![0, 1, 1, u64::MAX]; count];
            assert_merge_preserves_sorted_input_values(fan_in, &batches)
                .unwrap_or_else(|error| panic!("check initial run count scenario {scenario:?}: fan-in={fan_in}, initial runs={count}: {error}"));
        }

        for batches in [
            vec![],
            vec![vec![], vec![]],
            vec![vec![], vec![0, 1], vec![]],
        ] {
            let count = batches.len();
            assert_merge_preserves_sorted_input_values(fan_in, &batches).unwrap_or_else(|error| {
                panic!("check empty input runs: fan-in={fan_in}, initial runs={count}: {error}")
            });
        }

        let count = initial_run_count(fan_in, InitialRunCount::OneAboveFanInSquared);
        let mut mixed = vec![vec![]; count];
        mixed[fan_in] = vec![0, 1, 1, u64::MAX];
        let count = mixed.len();
        assert_merge_preserves_sorted_input_values(fan_in, &mixed)
            .unwrap_or_else(|error| panic!("check mixed empty runs through intermediate merges: fan-in={fan_in}, initial runs={count}: {error}"));
    }
}

#[test]
fn intermediate_merge_passes_respect_fan_in_and_expected_run_counts() {
    let scenarios = [
        InitialRunCount::OneBelowFanIn,
        InitialRunCount::EqualToFanIn,
        InitialRunCount::OneAboveFanIn,
        InitialRunCount::EqualToFanInSquared,
        InitialRunCount::OneAboveFanInSquared,
    ];

    for fan_in in 2..=4 {
        for scenario in scenarios {
            let count = initial_run_count(fan_in, scenario);
            let batches = vec![vec![1]; count];
            let config = merge_config(fan_in, count);
            let merger = RunMerger::new(U64Codec, Natural, config);
            let runs = spill_runs(&merger, &batches, fan_in);

            let mut group_sizes = Vec::new();
            let validated_fan_in = FanIn::new(fan_in).expect("fan-in must be at least two");
            let reduced = reduce_runs(runs, validated_fan_in, |group| {
                group_sizes.push(group.len());
                merger.spill_group(group)
            })
            .unwrap_or_else(|error| panic!("failed to write intermediate sorted run: fan-in={fan_in}, initial runs={count}, input run counts for each intermediate merge={group_sizes:?}: {error:?}"));

            let (expected_groups, expected_count) = match scenario {
                InitialRunCount::OneBelowFanIn | InitialRunCount::EqualToFanIn => (vec![], count),
                InitialRunCount::OneAboveFanIn => (vec![fan_in, 1], 2),
                InitialRunCount::EqualToFanInSquared => (vec![fan_in; fan_in], fan_in),
                InitialRunCount::OneAboveFanInSquared => {
                    let mut groups = vec![fan_in; fan_in];
                    groups.extend([1, fan_in, 1]);
                    (groups, 2)
                }
            };

            assert_eq!(
                group_sizes, expected_groups,
                "input run counts for each intermediate merge: fan-in={fan_in}, initial runs={count}, scenario={scenario:?}"
            );
            assert_eq!(
                reduced.len(),
                expected_count,
                "runs after intermediate merges: fan-in={fan_in}, initial runs={count}, scenario={scenario:?}"
            );
            if fan_in == 2 && count == 5 {
                assert_eq!(
                    group_sizes,
                    [2, 2, 1, 2, 1],
                    "two intermediate merge passes: fan-in={fan_in}, initial runs={count}"
                );
            }

            let output = collect_merged_values(merger, reduced, fan_in, count);
            assert_eq!(
                output,
                vec![1; count],
                "intermediate and final merges preserve values: fan-in={fan_in}, initial runs={count}"
            );
        }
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
            env!("CARGO_MANIFEST_DIR"), "/proptest-regressions/merge.txt"
        ))));
        config
    })]

    #[test]
    fn keyed_cursor_faults_stop_output_and_retire_readers(ordinal in 1usize..=12) {
        let directory = tempfile::tempdir().expect("create isolated directory for keyed fault");
        let state = FaultState {
            operation: FaultOperation::Key,
            ordinal,
            calls: Cell::new(0),
            live: Cell::new(0),
            peak: Cell::new(0),
        };
        let config = MergeConfig {
            max_fan_in: FanIn::new(3).expect("fan-in must be at least two"),
            temp_dir: Some(directory.path().to_path_buf()),
            ..MergeConfig::default()
        };
        let merger = RunMerger::new(FaultCodec(&state), Natural, config);
        let mut runs = Vec::new();
        for run in 0..3_u64 {
            let values = [run, run.checked_add(3).expect("value fits"), run.checked_add(6).expect("value fits"), run.checked_add(9).expect("value fits")];
            let spilled = merger.spill_sorted_with_keys(values).unwrap_or_else(|error| {
                panic!("spill keyed initial run {run}: key ordinal={ordinal}: {error:?}")
            });
            runs.push(spilled);
        }

        let mut output = merger.merge_keyed(runs, Natural).unwrap_or_else(|error| {
            panic!("prepare final keyed merge: key ordinal={ordinal}: {error:?}")
        });
        let mut delivered = Vec::new();
        let mut fault_reached = false;
        for _ in 0..=12 {
            match output.next() {
                Some(Ok(value)) => delivered.push(value),
                Some(Err(MergeError::Codec(error))) => {
                    assert_eq!(error.to_string(), "selected cursor fault", "key access ordinal={ordinal}");
                    fault_reached = true;
                    break;
                }
                other => panic!("expected final key fault: ordinal={ordinal}, delivered={delivered:?}, result={other:?}"),
            }
        }

        prop_assert!(fault_reached, "key fault not reached within 12 records: ordinal={}, delivered={:?}", ordinal, delivered);
        // Three initial keys seed the nonempty runs; subsequent keys
        // are fetched only after the preceding winner was delivered.
        let count = ordinal.saturating_sub(3);
        let count = u64::try_from(count).expect("count fits in u64");
        let expected: Vec<u64> = (0..count).collect();
        prop_assert_eq!(&delivered, &expected, "final keyed prefix: key ordinal={}", ordinal);
        prop_assert!(output.next().is_none(), "terminal keyed output: key ordinal={}", ordinal);
        drop(output);
        prop_assert_eq!(state.calls.get(), ordinal, "key fault reached: ordinal={}", ordinal);
        prop_assert_eq!(state.live.get(), 0, "keyed readers retired: ordinal={}", ordinal);
        let remaining = std::fs::read_dir(directory.path()).expect("inspect keyed fault directory").count();
        prop_assert_eq!(remaining, 0, "keyed run files retired: ordinal={}", ordinal);
    }

    #[test]
    fn visitor_failure_stops_callbacks_and_retires_readers(ordinal in 1usize..=12) {
        let directory = tempfile::tempdir().expect("create isolated directory for visitor fault");
        let state = FaultState {
            operation: FaultOperation::Advance,
            ordinal: 256,
            calls: Cell::new(0),
            live: Cell::new(0),
            peak: Cell::new(0),
        };
        let config = MergeConfig {
            max_fan_in: FanIn::new(3).expect("fan-in must be at least two"),
            temp_dir: Some(directory.path().to_path_buf()),
            ..MergeConfig::default()
        };
        let merger = RunMerger::new(FaultCodec(&state), Natural, config);
        let mut runs = Vec::new();
        for run in 0..3_u64 {
            let values = [run, run.checked_add(3).expect("value fits"), run.checked_add(6).expect("value fits"), run.checked_add(9).expect("value fits")];
            let spilled = merger.spill_sorted(values).unwrap_or_else(|error| {
                panic!("spill visitor input run {run}: callback ordinal={ordinal}: {error:?}")
            });
            runs.push(spilled);
        }

        let output = merger.merge(runs).expect("prepare visitor final merge");
        let mut visited = Vec::new();
        let mut advances_at_error = None;
        let result = output.visit_items(|value| {
            visited.push(*value);
            if visited.len() == ordinal {
                advances_at_error = Some(state.calls.get());
                Err("visitor stopped")
            } else {
                Ok(())
            }
        });

        prop_assert!(matches!(result, Err(SortedItemsError::Sink("visitor stopped"))), "visitor error: ordinal={}, result={:?}", ordinal, result);
        prop_assert_eq!(advances_at_error, Some(state.calls.get()), "no cursor advance after visitor error: ordinal={}", ordinal);
        let ordinal_u64 = u64::try_from(ordinal).expect("ordinal fits in u64");
        let expected: Vec<u64> = (0..ordinal_u64).collect();
        prop_assert_eq!(visited, expected, "callbacks including failing visit: ordinal={}", ordinal);
        prop_assert_eq!(state.live.get(), 0, "readers retired after visitor error: ordinal={}", ordinal);
        let remaining = std::fs::read_dir(directory.path()).expect("inspect visitor fault directory").count();
        prop_assert_eq!(remaining, 0, "run files retired after visitor error: ordinal={}", ordinal);
    }

    #[test]
    fn initial_and_intermediate_writer_faults_release_runs_and_readers(
        operation in prop_oneof![Just(FaultOperation::Write), Just(FaultOperation::Finish)],
        ordinal in 1usize..=4,
    ) {
        let directory = tempfile::tempdir().expect("create isolated directory for writer fault");
        let state = FaultState {
            operation,
            ordinal,
            calls: Cell::new(0),
            live: Cell::new(0),
            peak: Cell::new(0),
        };
        let config = MergeConfig {
            max_fan_in: FanIn::new(2).expect("fan-in must be at least two"),
            temp_dir: Some(directory.path().to_path_buf()),
            ..MergeConfig::default()
        };
        let merger = RunMerger::new(FaultCodec(&state), Natural, config);
        let mut runs = Vec::new();
        let mut failure = None;
        for index in 0..3_u64 {
            match merger.spill_sorted([index]) {
                Ok(run) => runs.push(run),
                Err(error) => {
                    failure = Some(error);
                    break;
                }
            }
        }
        if failure.is_none() {
            match merger.merge(runs) {
                Err(error) => failure = Some(error),
                Ok(_) => panic!("expected intermediate writer fault: operation={operation:?}, ordinal={ordinal}"),
            }
        } else {
            drop(runs);
        }

        match failure {
            Some(MergeError::Codec(error)) => assert_eq!(
                error.to_string(), "selected cursor fault",
                "writer fault provenance: operation={operation:?}, ordinal={ordinal}"
            ),
            other => panic!("expected codec writer fault: operation={operation:?}, ordinal={ordinal}, result={other:?}"),
        }
        prop_assert_eq!(state.calls.get(), ordinal, "writer fault reached: operation={:?}, ordinal={}", operation, ordinal);
        prop_assert_eq!(state.live.get(), 0, "readers retired after writer fault: operation={:?}, ordinal={}", operation, ordinal);
        let remaining = std::fs::read_dir(directory.path()).expect("inspect writer fault directory").count();
        prop_assert_eq!(remaining, 0, "run files retired after writer fault: operation={:?}, ordinal={}", operation, ordinal);
    }

    #[test]
    fn cursor_faults_stop_owned_output_and_release_readers(
        (operation, ordinal) in prop_oneof![
            (Just(FaultOperation::Open), 1usize..=3),
            (Just(FaultOperation::Advance), 1usize..=12),
            (Just(FaultOperation::Current), 1usize..=4),
            (Just(FaultOperation::Take), 1usize..=12),
        ],
    ) {
        let directory = tempfile::tempdir().expect("create isolated directory for final merge");
        let state = FaultState {
            operation,
            ordinal,
            calls: Cell::new(0),
            live: Cell::new(0),
            peak: Cell::new(0),
        };
        let config = MergeConfig {
            max_fan_in: FanIn::new(3).expect("fan-in must be at least two"),
            temp_dir: Some(directory.path().to_path_buf()),
            ..MergeConfig::default()
        };
        let merger = RunMerger::new(FaultCodec(&state), Natural, config);
        let mut runs = Vec::new();
        for run in 0..3_u64 {
            let values = [run, run.checked_add(3).expect("value fits"), run.checked_add(6).expect("value fits"), run.checked_add(9).expect("value fits")];
            let spilled = merger.spill_sorted(values).unwrap_or_else(|error| {
                panic!("spill initial run {run}: operation={operation:?}, ordinal={ordinal}: {error:?}")
            });
            runs.push(spilled);
        }

        let mut output = merger.merge(runs).unwrap_or_else(|error| {
            panic!("prepare final merge: operation={operation:?}, ordinal={ordinal}: {error:?}")
        });
        let mut delivered = Vec::new();
        let mut fault_reached = false;
        for _ in 0..=12 {
            match output.next() {
                Some(Ok(value)) => delivered.push(value),
                Some(Err(MergeError::Codec(error))) => {
                    assert_eq!(error.to_string(), "selected cursor fault", "final merge operation={operation:?}, ordinal={ordinal}");
                    fault_reached = true;
                    break;
                }
                other => panic!("expected selected final merge fault: operation={operation:?}, ordinal={ordinal}, delivered={delivered:?}, result={other:?}"),
            }
        }

        prop_assert!(fault_reached, "fault not reached within 12 records: operation={:?}, ordinal={}, delivered={:?}", operation, ordinal, delivered);
        // Opening and seeding precede delivery. A successful take
        // delivers one winner; each later advance refills that winner.
        let count = match operation {
            FaultOperation::Open => 0,
            FaultOperation::Take => ordinal.checked_sub(1).expect("ordinal is positive"),
            FaultOperation::Advance => ordinal.saturating_sub(3),
            FaultOperation::Current => delivered.len(),
            _ => return Err(proptest::test_runner::TestCaseError::fail("only generated cursor operations are selected")),
        };
        let count = u64::try_from(count).expect("count fits in u64");
        let expected: Vec<u64> = (0..count).collect();
        prop_assert_eq!(&delivered, &expected, "lawful final prefix: operation={:?}, ordinal={}", operation, ordinal);
        prop_assert!(output.next().is_none(), "terminal owned output: operation={operation:?}, ordinal={ordinal}");
        drop(output);
        prop_assert_eq!(state.calls.get(), ordinal, "fault reached: operation={:?}, ordinal={}", operation, ordinal);
        prop_assert_eq!(state.live.get(), 0, "readers retired after final merge fault: operation={:?}, ordinal={}", operation, ordinal);
        prop_assert!(state.peak.get() <= 3, "reader fan-in: operation={operation:?}, ordinal={ordinal}");
        let remaining = std::fs::read_dir(directory.path()).expect("inspect final merge directory").count();
        prop_assert_eq!(remaining, 0, "run files retired after final merge fault: operation={:?}, ordinal={}", operation, ordinal);
    }

    #[test]
    fn readers_and_run_files_retire_after_completion_or_early_drop(
        fan_in in 2usize..=4,
        early_drop in any::<bool>(),
    ) {
        let count = fan_in.checked_mul(fan_in).and_then(|n| n.checked_add(1)).expect("run count fits");
        let directory = tempfile::tempdir().expect("create isolated directory for multipass merge");
        let state = FaultState {
            operation: FaultOperation::Open,
            ordinal: 256,
            calls: Cell::new(0),
            live: Cell::new(0),
            peak: Cell::new(0),
        };
        let config = MergeConfig {
            max_fan_in: FanIn::new(fan_in).expect("generated fan-in must be at least two"),
            temp_dir: Some(directory.path().to_path_buf()),
            ..MergeConfig::default()
        };
        let merger = RunMerger::new(FaultCodec(&state), Natural, config);
        let mut runs = Vec::new();
        for index in 0..count {
            let value = u64::try_from(index).expect("index fits in u64");
            let run = merger.spill_sorted([value]).unwrap_or_else(|error| {
                panic!("spill initial run {index}: fan-in={fan_in}, initial runs={count}: {error:?}")
            });
            runs.push(run);
        }

        let mut output = merger.merge(runs).unwrap_or_else(|error| {
            panic!("intermediate merge: fan-in={fan_in}, initial runs={count}: {error:?}")
        });
        let mut delivered = Vec::new();
        let limit = if early_drop { 1 } else { count };
        for index in 0..limit {
            let value = output.next().unwrap_or_else(|| {
                panic!("missing final record {index}: fan-in={fan_in}, initial runs={count}")
            }).unwrap_or_else(|error| {
                panic!("deliver final record {index}: fan-in={fan_in}, initial runs={count}: {error:?}")
            });
            delivered.push(value);
        }
        if !early_drop {
            prop_assert!(output.next().is_none(), "final merge exhausted: fan-in={}, initial runs={}", fan_in, count);
        }
        drop(output);

        let limit = u64::try_from(limit).expect("limit fits in u64");
        let expected: Vec<u64> = (0..limit).collect();
        prop_assert_eq!(delivered, expected, "final prefix: fan-in={}, initial runs={}, early drop={}", fan_in, count, early_drop);
        prop_assert_eq!(state.live.get(), 0, "readers retired: fan-in={}, initial runs={}, early drop={}", fan_in, count, early_drop);
        prop_assert!(state.peak.get() <= fan_in, "reader fan-in: fan-in={}, initial runs={}, peak={}", fan_in, count, state.peak.get());
        let remaining = std::fs::read_dir(directory.path()).expect("inspect multipass merge directory").count();
        prop_assert_eq!(remaining, 0, "run files retired: fan-in={}, initial runs={}, early drop={}", fan_in, count, early_drop);
    }

    #[test]
    fn original_keys_stay_with_records_through_two_intermediate_passes(
        (fan_in, scores) in (2usize..=4).prop_flat_map(|fan_in| {
            let run_count = fan_in.checked_mul(fan_in).and_then(|n| n.checked_add(1)).expect("run count fits");
            let run = proptest::collection::vec(0u8..64, 0..4);
            proptest::collection::vec(run, run_count)
                .prop_map(move |scores| (fan_in, scores))
        })
    ) {
        assert_original_keys_through_two_passes(fan_in, scores);
    }

    #[test]
    fn merge_preserves_values_with_one_fewer_run_than_fan_in((fan_in, batches) in sorted_input_runs(InitialRunCount::OneBelowFanIn)) {
        assert_merge_preserves_sorted_input_values(fan_in, &batches)?;
    }

    #[test]
    fn merge_preserves_values_with_runs_equal_to_fan_in((fan_in, batches) in sorted_input_runs(InitialRunCount::EqualToFanIn)) {
        assert_merge_preserves_sorted_input_values(fan_in, &batches)?;
    }

    #[test]
    fn merge_preserves_values_with_one_more_run_than_fan_in((fan_in, batches) in sorted_input_runs(InitialRunCount::OneAboveFanIn)) {
        assert_merge_preserves_sorted_input_values(fan_in, &batches)?;
    }

    #[test]
    fn merge_preserves_values_with_runs_equal_to_fan_in_squared((fan_in, batches) in sorted_input_runs(InitialRunCount::EqualToFanInSquared)) {
        assert_merge_preserves_sorted_input_values(fan_in, &batches)?;
    }

    #[test]
    fn merge_preserves_values_with_one_more_run_than_fan_in_squared((fan_in, batches) in sorted_input_runs(InitialRunCount::OneAboveFanInSquared)) {
        assert_merge_preserves_sorted_input_values(fan_in, &batches)?;
    }
}
