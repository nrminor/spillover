use super::*;

struct DownstreamNameOrder {
    descending: Box<bool>,
}

impl<R: SeqRecordParts> Compare<R> for DownstreamNameOrder {
    fn compare(&self, left: &R, right: &R) -> Ordering {
        let ordering = left.name().cmp(right.name());
        if *self.descending {
            ordering.reverse()
        } else {
            ordering
        }
    }
}

impl CompatibleWith<DryIceCodec> for DownstreamNameOrder {}

#[test]
fn downstream_non_copy_order_and_chunk_sorter_work_with_owned_and_arena_storage() {
    // Count-only builds must not require memory accounting from ComparisonSort,
    // even when replacing an explicitly configured measured limit.
    let order = DownstreamNameOrder {
        descending: Box::new(true),
    };
    let mut sorter = Builder::new()
        .codec(DryIceCodec::new())
        .sort_by_unkeyed(order)
        .chunk_sort(ComparisonSort)
        .measured_budget(1)
        .max_buffer_items(2)
        .build();
    for name in [b"b", b"a", b"c", b"d", b"e"] {
        sorter.push(make_record(name, b"A", b"!")).expect("push");
    }
    let mut sink = VecSink::default();
    sorter
        .finish()
        .expect("finish")
        .items()
        .try_for_each(|record| sink.write_record(record))
        .expect("borrowed owned-buffer output");
    let names: Vec<&[u8]> = sink.records.iter().map(SeqRecord::name).collect();
    assert_eq!(names, [b"e", b"d", b"c", b"b", b"a"]);

    let mut arena = SeqRecordArena::new();
    let order = DownstreamNameOrder {
        descending: Box::new(false),
    };
    let mut sorter = Builder::new()
        .codec(DryIceCodec::new())
        .sort_by_unkeyed(order)
        .chunk_sort(ComparisonSort)
        .measured_budget(1)
        .max_buffer_items(2)
        .arena(&mut arena)
        .build();
    for name in [b"b", b"a", b"c", b"d", b"e"] {
        let record = SeqRecordView::new(name, b"A", b"!");
        sorter.push(&record).expect("push borrowed view");
    }
    let mut sink = VecSink::default();
    sorter
        .finish()
        .expect("finish")
        .items()
        .try_for_each(|record| sink.write_record(record))
        .expect("borrowed arena-buffer output");
    assert!(arena.is_empty(), "finish must release arena records");
    let names: Vec<&[u8]> = sink.records.iter().map(SeqRecord::name).collect();
    assert_eq!(names, [b"a", b"b", b"c", b"d", b"e"]);
}

#[test]
fn downstream_chunk_sorter_obeys_keyed_full_record_tiebreaks_across_spills() {
    let mut sorter = Builder::new()
        .sort_by(ILLUMINA_ORDER.then_by_quality())
        .codec(DryIceCodec::new())
        .chunk_sort(ComparisonSort)
        .measured_budget(1)
        .max_buffer_items(2)
        .build();
    for record in [
        make_record(b"c", b"C", b"!"),
        make_record(b"n", b"N", b"!"),
        make_record(b"a-high", b"A", b"#"),
        make_record(b"a-low", b"A", b"!"),
    ] {
        sorter.push(record).expect("push");
    }
    let records: Vec<SeqRecord> = sorter
        .finish()
        .expect("finish")
        .map(|record| record.expect("decode"))
        .collect();
    assert_eq!(
        records,
        [
            make_record(b"a-low", b"A", b"!"),
            make_record(b"a-high", b"A", b"#"),
            make_record(b"n", b"N", b"!"),
            make_record(b"c", b"C", b"!"),
        ]
    );
}

#[test]
fn owned_unkeyed_budget_includes_spill_writer() {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    assert!(manifest.is_file());
    let writer_bytes = 1009_usize;
    let record_size = std::mem::size_of::<SeqRecord>();
    assert!(record_size > 0);
    let two_records = record_size.checked_mul(2).expect("record sizes should fit");
    assert!(two_records < writer_bytes + 1);
    let budget = writer_bytes
        .checked_add(512)
        .and_then(|bytes| bytes.checked_add(record_size))
        .and_then(|bytes| bytes.checked_add(1))
        .expect("budget should fit");
    let mut merge_config = MergeConfig::default();
    merge_config.temp_dir = Some(manifest);
    merge_config.write_buffer_bytes = writer_bytes;
    let order = ILLUMINA_ORDER.unkeyed();
    let mut sorter = Builder::new()
        .codec(DryIceCodec::new())
        .sort_by_unkeyed(order)
        .chunk_sort(Sequential)
        .merge_config(merge_config)
        .measured_budget(budget)
        .build();

    let sequence = [b'A'; 127];
    let quality = [b'!'; 127];
    let first = SeqRecord::new(b"r1", sequence.as_slice(), quality.as_slice());
    let second = SeqRecord::new(b"r2", sequence.as_slice(), quality.as_slice());
    sorter.push(first).expect("first push should succeed");
    let result = sorter.push(second);
    assert!(
        matches!(
            result,
            Err(spillover::sorter::PushError::Run(MergeError::Io(_)))
        ),
        "second push should attempt a spill, got {result:?}"
    );
}

#[test]
fn last_limit_call_controls_spill_mode_and_value() {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    assert!(manifest.is_file());
    let mut merge_config = MergeConfig::default();
    merge_config.temp_dir = Some(manifest);
    merge_config.write_buffer_bytes = 0;

    let mut arena = SeqRecordArena::new();
    let mut sorter = Builder::new()
        .sort_by_illumina()
        .codec(DryIceCodec::new())
        .merge_config(merge_config.clone())
        .max_buffer_items(1)
        .measured_budget(1)
        .max_buffer_items(2)
        .arena(&mut arena)
        .build();
    let record = SeqRecordView::new(b"r", b"A", b"!");
    sorter.push(&record).expect("final count limit admits one");
    let result = sorter.push(&record);
    assert!(
        matches!(
            result,
            Err(spillover::sorter::PushError::Run(MergeError::Io(_)))
        ),
        "final count limit must spill at two records, got {result:?}"
    );
    drop(sorter);

    let mut sorter = Builder::new()
        .sort_by_illumina()
        .codec(DryIceCodec::new())
        .merge_config(merge_config)
        .measured_budget(usize::MAX)
        .max_buffer_items(100)
        .measured_budget(1)
        .arena(&mut arena)
        .build();
    let result = sorter.push(&record);
    assert!(
        matches!(
            result,
            Err(spillover::sorter::PushError::Run(MergeError::Io(_)))
        ),
        "final byte limit must spill the oversized singleton, got {result:?}"
    );
}

#[test]
fn unsorted_records_come_out_sorted_by_sequence() {
    let mut sorter = Builder::new()
        .sort_by_illumina()
        .codec(DryIceCodec::new())
        .max_buffer_items(100)
        .build();

    let records = vec![
        make_record(b"r3", b"TTTTTTTT", b"!!!!!!!!"),
        make_record(b"r1", b"AAAAAAAA", b"!!!!!!!!"),
        make_record(b"r2", b"CCCCCCCC", b"!!!!!!!!"),
    ];

    for rec in records {
        sorter.push(rec).expect("push should succeed");
    }

    let results: Vec<SeqRecord> = sorter
        .finish()
        .expect("finish should succeed")
        .map(|r| r.expect("each record should decode"))
        .collect();

    assert_eq!(results.len(), 3);
    assert_eq!(results[0].sequence(), b"AAAAAAAA");
    assert_eq!(results[1].sequence(), b"CCCCCCCC");
    assert_eq!(results[2].sequence(), b"TTTTTTTT");
}

#[test]
fn owned_keyed_sorter_accepts_explicitly_owned_record_views() {
    let mut sorter = Builder::new()
        .sort_by_illumina()
        .codec(DryIceCodec::new())
        .max_buffer_items(2)
        .build();

    let records = [
        make_record(b"r3", b"TTTTTTTT", b"!!!!!!!!"),
        make_record(b"r1", b"AAAAAAAA", b"!!!!!!!!"),
        make_record(b"r2", b"CCCCCCCC", b"!!!!!!!!"),
    ];

    for rec in &records {
        let view = rec.as_view();
        let owned_record = view.into();
        sorter.push(owned_record).expect("push should succeed");
    }

    let results: Vec<SeqRecord> = sorter
        .finish()
        .expect("finish should succeed")
        .map(|r| r.expect("each record should decode"))
        .collect();

    assert_eq!(results.len(), 3);
    assert_eq!(results[0].sequence(), b"AAAAAAAA");
    assert_eq!(results[1].sequence(), b"CCCCCCCC");
    assert_eq!(results[2].sequence(), b"TTTTTTTT");
}

#[test]
fn owned_unkeyed_sorter_accepts_explicitly_owned_record_views() {
    let order = ILLUMINA_ORDER.unkeyed();
    let mut sorter = Builder::new()
        .codec(DryIceCodec::new())
        .sort_by_unkeyed(order)
        .max_buffer_items(2)
        .build();

    let records = [
        make_record(b"r3", b"TTTTTTTT", b"!!!!!!!!"),
        make_record(b"r1", b"AAAAAAAA", b"!!!!!!!!"),
        make_record(b"r2", b"CCCCCCCC", b"!!!!!!!!"),
    ];

    for rec in &records {
        let view = rec.as_view();
        let owned_record = view.into();
        sorter.push(owned_record).expect("push should succeed");
    }

    let results: Vec<SeqRecord> = sorter
        .finish()
        .expect("finish should succeed")
        .map(|r| r.expect("each record should decode"))
        .collect();

    assert_eq!(results.len(), 3);
    assert_eq!(results[0].sequence(), b"AAAAAAAA");
    assert_eq!(results[1].sequence(), b"CCCCCCCC");
    assert_eq!(results[2].sequence(), b"TTTTTTTT");
}

#[test]
fn sort_with_disk_spilling() {
    // Buffer holds 3 records, input has 10 → multiple flushes to disk.
    let mut sorter = Builder::new()
        .sort_by_illumina()
        .codec(DryIceCodec::new())
        .max_buffer_items(3)
        .build();

    let bases = [b'A', b'C', b'G', b'T'];
    for i in (0..10).rev() {
        let seq: Vec<u8> = std::iter::repeat_n(bases[i % 4], 8).collect();
        let qual = vec![b'!'; 8];
        sorter
            .push(make_record(format!("r{i}").as_bytes(), &seq, &qual))
            .expect("push should succeed");
    }

    let results: Vec<SeqRecord> = sorter
        .finish()
        .expect("finish should succeed")
        .map(|r| r.expect("each record should decode"))
        .collect();

    assert_eq!(results.len(), 10);
    // Verify sorted order
    for window in results.windows(2) {
        assert!(
            window[0].sequence() <= window[1].sequence(),
            "output should be sorted: {:?} should come before {:?}",
            std::str::from_utf8(window[0].sequence()),
            std::str::from_utf8(window[1].sequence()),
        );
    }
}

#[test]
fn owned_keyed_spills_follow_complete_sequence_order() {
    let order = ILLUMINA_ORDER;
    let mut sorter = Builder::new()
        .codec(DryIceCodec::new())
        .sort_by(order)
        .chunk_sort(Sequential)
        .max_buffer_items(2)
        .build();

    // C and N must share the first initial run.
    let records = [
        SeqRecord::new(b"c", b"C", b"I"),
        SeqRecord::new(b"n", b"N", b"I"),
        SeqRecord::new(b"a", b"A", b"I"),
    ];
    for record in records {
        sorter.push(record).expect("push should succeed");
    }

    let output = sorter.finish().expect("finish should succeed");
    let sequences: Vec<Vec<u8>> = output
        .map(|result| {
            let record = result.expect("record should decode");
            record.sequence().to_vec()
        })
        .collect();

    assert_eq!(sequences, [b"A", b"N", b"C"]);
}

#[test]
fn owned_keyed_default_radix_spills_follow_complete_sequence_order_below_fallback() {
    let mut sorter = Builder::new()
        .sort_by_illumina()
        .codec(DryIceCodec::new())
        .max_buffer_items(2)
        .build();

    let records = [
        SeqRecord::new(b"c", b"C", b"I"),
        SeqRecord::new(b"n", b"N", b"I"),
        SeqRecord::new(b"a", b"A", b"I"),
    ];
    for record in records {
        sorter.push(record).expect("push should succeed");
    }

    let mut output = sorter.finish().expect("finish should succeed");
    for (name, sequence, quality) in [(b"a", b"A", b"I"), (b"n", b"N", b"I"), (b"c", b"C", b"I")] {
        let record = output.next().expect("record should exist").expect("decode");
        assert_eq!(record.name(), name);
        assert_eq!(record.sequence(), sequence);
        assert_eq!(record.quality(), quality);
    }
    assert!(output.next().is_none());
}

#[test]
fn quality_tiebreaker_orders_identical_sequences() {
    let mut sorter = Builder::new()
        .sort_by(ILLUMINA_ORDER.then_by_quality())
        .chunk_sort(RadixThenRefine)
        .codec(DryIceCodec::new())
        .max_buffer_items(100)
        .build();

    sorter
        .push(make_record(b"r1", b"ACGTACGT", b"!!!!!!!!"))
        .expect("push");
    sorter
        .push(make_record(b"r2", b"ACGTACGT", b"IIIIIIII"))
        .expect("push");
    sorter
        .push(make_record(b"r3", b"ACGTACGT", b"########"))
        .expect("push");

    let results: Vec<SeqRecord> = sorter
        .finish()
        .expect("finish")
        .map(|r| r.expect("decode"))
        .collect();

    assert_eq!(results.len(), 3);
    // All same sequence, ordered by quality: ! < # < I in ASCII
    assert_eq!(results[0].quality(), b"!!!!!!!!");
    assert_eq!(results[1].quality(), b"########");
    assert_eq!(results[2].quality(), b"IIIIIIII");
}

#[test]
fn keyed_merge_preserves_quality_tiebreak_across_run_boundaries() {
    // Buffer holds 2 records, so this input spills into multiple runs.
    // All sequences are identical; merge must use full-record fallback
    // when packed keys tie to preserve quality ordering.
    let mut sorter = Builder::new()
        .sort_by(ILLUMINA_ORDER.then_by_quality())
        .chunk_sort(RadixThenRefine)
        .codec(DryIceCodec::new())
        .max_buffer_items(2)
        .build();

    sorter
        .push(make_record(b"r1", b"ACGTACGT", b"IIIIIIII"))
        .expect("push");
    sorter
        .push(make_record(b"r2", b"ACGTACGT", b"!!!!!!!!"))
        .expect("push");
    sorter
        .push(make_record(b"r3", b"ACGTACGT", b"########"))
        .expect("push");
    sorter
        .push(make_record(b"r4", b"ACGTACGT", b"JJJJJJJJ"))
        .expect("push");

    let results: Vec<SeqRecord> = sorter
        .finish()
        .expect("finish")
        .map(|r| r.expect("decode"))
        .collect();

    assert_eq!(results.len(), 4);
    assert_eq!(results[0].quality(), b"!!!!!!!!");
    assert_eq!(results[1].quality(), b"########");
    assert_eq!(results[2].quality(), b"IIIIIIII");
    assert_eq!(results[3].quality(), b"JJJJJJJJ");
}

#[test]
fn sort_by_name_orders_lexicographically() {
    let mut input = vec![
        make_record(b"charlie", b"ACGT", b"!!!!"),
        make_record(b"alice", b"TGCA", b"!!!!"),
        make_record(b"bob", b"GGGG", b"!!!!"),
        make_record(b"read_010", b"AAAA", b"!!!!"),
        make_record(b"read_002", b"CCCC", b"!!!!"),
        make_record(b"read_001", b"TTTT", b"!!!!"),
    ];

    let mut sorter = Builder::new()
        .sort_by_name()
        .codec(DryIceCodec::new())
        .max_buffer_items(2)
        .build();

    for rec in &input {
        sorter.push(rec.clone()).expect("push");
    }

    let results: Vec<SeqRecord> = sorter
        .finish()
        .expect("finish")
        .map(|r| r.expect("decode"))
        .collect();

    input.sort_by(|a, b| NAME_ORDER.compare(a, b));

    assert_eq!(results.len(), input.len());
    for (i, (got, expected)) in results.iter().zip(input.iter()).enumerate() {
        assert_eq!(got.name(), expected.name(), "name mismatch at position {i}");
    }
}

#[test]
fn reverse_sequence_order_produces_descending_output() {
    let mut input = vec![
        make_record(b"r1", b"AAAAAAAA", b"!!!!!!!!"),
        make_record(b"r2", b"TTTTTTTT", b"!!!!!!!!"),
        make_record(b"r3", b"CCCCCCCC", b"!!!!!!!!"),
        make_record(b"r4", b"ACGTACGT", b"IIIIIIII"),
        make_record(b"r5", b"ACGTACGT", b"########"),
    ];

    let order = Reverse(ILLUMINA_ORDER);
    let mut sorter = Builder::new()
        .codec(DryIceCodec::new())
        .sort_by(order)
        .max_buffer_items(2)
        .build();

    for rec in &input {
        sorter.push(rec.clone()).expect("push");
    }

    let results: Vec<SeqRecord> = sorter
        .finish()
        .expect("finish")
        .map(|r| r.expect("decode"))
        .collect();

    input.sort_by(|a, b| Reverse(ILLUMINA_ORDER).compare(a, b));

    assert_eq!(results.len(), input.len());
    for (i, (got, expected)) in results.iter().zip(input.iter()).enumerate() {
        assert_eq!(
            got.sequence(),
            expected.sequence(),
            "sequence mismatch at position {i}"
        );
        assert_eq!(
            got.quality(),
            expected.quality(),
            "quality mismatch at position {i}"
        );
    }
}

#[test]
fn sort_by_length_orders_shortest_first() {
    let input = vec![
        make_record(b"len12_a", b"ACGTACGTACGT", b"!!!!!!!!!!!!"),
        make_record(b"len4_a", b"ACGT", b"!!!!"),
        make_record(b"len8", b"ACGTACGT", b"!!!!!!!!"),
        make_record(b"len1", b"A", b"!"),
        make_record(b"len4_b", b"TGCA", b"!!!!"),
        make_record(b"len12_b", b"TGCATGCATGCA", b"!!!!!!!!!!!!"),
    ];

    let order = LENGTH_ORDER;
    let mut sorter = Builder::new()
        .codec(DryIceCodec::new())
        .sort_by(order)
        .max_buffer_items(2)
        .build();

    for rec in &input {
        sorter.push(rec.clone()).expect("push");
    }

    let results: Vec<SeqRecord> = sorter
        .finish()
        .expect("finish")
        .map(|r| r.expect("decode"))
        .collect();

    let result_lengths: Vec<_> = results.iter().map(|r| r.sequence().len()).collect();
    let mut expected_lengths: Vec<_> = input.iter().map(|r| r.sequence().len()).collect();
    expected_lengths.sort_unstable();

    assert_eq!(result_lengths, expected_lengths);
}

#[test]
fn dedup_removes_duplicate_sequences() {
    let mut sorter = Builder::new()
        .sort_by_illumina()
        .codec(DryIceCodec::new())
        .dedup_by_sequence()
        .max_buffer_items(100)
        .build();

    sorter
        .push(make_record(b"r1", b"ACGTACGT", b"!!!!!!!!"))
        .expect("push");
    sorter
        .push(make_record(b"r2", b"ACGTACGT", b"IIIIIIII"))
        .expect("push");
    sorter
        .push(make_record(b"r3", b"TTTTTTTT", b"!!!!!!!!"))
        .expect("push");
    sorter
        .push(make_record(b"r4", b"TTTTTTTT", b"########"))
        .expect("push");
    sorter
        .push(make_record(b"r5", b"AAAAAAAA", b"!!!!!!!!"))
        .expect("push");

    let results: Vec<SeqRecord> = sorter
        .finish()
        .expect("finish")
        .map(|r| r.expect("decode"))
        .collect();

    assert_eq!(
        results.len(),
        3,
        "duplicates should be collapsed to one per unique sequence"
    );
    assert_eq!(results[0].sequence(), b"AAAAAAAA");
    assert_eq!(results[1].sequence(), b"ACGTACGT");
    assert_eq!(results[2].sequence(), b"TTTTTTTT");
}

#[test]
fn empty_input_produces_empty_output() {
    let sorter = Builder::new()
        .sort_by_illumina()
        .codec(DryIceCodec::new())
        .max_buffer_items(100)
        .build();

    let output = sorter.finish().expect("finish");
    let mut results = Vec::new();
    for record in output {
        results.push(record.expect("decode"));
    }

    assert!(results.is_empty());
}

#[test]
fn large_dataset_matches_reference_sort() {
    let bases = [b'A', b'C', b'G', b'T'];
    let mut input: Vec<SeqRecord> = (0..500)
        .map(|i| {
            let seq: Vec<u8> = (0..16).map(|j| bases[(i * 7 + j * 13) % 4]).collect();
            let qual: Vec<u8> = (0..16)
                .map(|j| b'!' + u8::try_from((i + j) % 40).expect("fits"))
                .collect();
            make_record(format!("r{i:04}").as_bytes(), &seq, &qual)
        })
        .collect();

    let mut sorter = Builder::new()
        .sort_by(ILLUMINA_ORDER.then_by_quality())
        .chunk_sort(RadixThenRefine)
        .codec(DryIceCodec::new())
        .max_buffer_items(50)
        .build();

    for rec in &input {
        sorter.push(rec.clone()).expect("push");
    }

    let results: Vec<SeqRecord> = sorter
        .finish()
        .expect("finish")
        .map(|r| r.expect("decode"))
        .collect();

    input.sort_by(|a, b| ILLUMINA_ORDER.then_by_quality().compare(a, b));

    assert_eq!(results.len(), input.len());
    for (i, (got, expected)) in results.iter().zip(input.iter()).enumerate() {
        assert_eq!(
            got.sequence(),
            expected.sequence(),
            "sequence mismatch at position {i}"
        );
        assert_eq!(
            got.quality(),
            expected.quality(),
            "quality mismatch at position {i}"
        );
    }
}

#[test]
fn spilling_with_many_flushes_preserves_all_records() {
    // Buffer holds 2 records, input has 20 → 10 flushes.
    let mut sorter = Builder::new()
        .sort_by_illumina()
        .codec(DryIceCodec::new())
        .max_buffer_items(2)
        .build();

    let bases = [b'A', b'C', b'G', b'T'];
    for i in 0..20 {
        let seq: Vec<u8> = (0..8).map(|j| bases[(i * 3 + j * 7) % 4]).collect();
        let qual = vec![b'!'; 8];
        sorter
            .push(make_record(format!("r{i:02}").as_bytes(), &seq, &qual))
            .expect("push");
    }

    let results: Vec<SeqRecord> = sorter
        .finish()
        .expect("finish")
        .map(|r| r.expect("decode"))
        .collect();

    assert_eq!(
        results.len(),
        20,
        "all records should survive multiple flushes and merge"
    );

    for window in results.windows(2) {
        assert!(
            (window[0].sequence(), window[0].quality())
                <= (window[1].sequence(), window[1].quality()),
            "output should be sorted"
        );
    }
}

#[test]
fn compact_codecs_round_trip_correctly() {
    let mut sorter = Builder::new()
        .codec(
            DryIceCodec::new()
                .two_bit_exact()
                .binned_quality()
                .split_names(),
        )
        .sort_by_illumina()
        .max_buffer_items(100)
        .build();

    let records = vec![
        make_record(
            b"instrument:run:flowcell 1:N:0:ATCACG",
            b"TTTTTTTTTTTTTTTT",
            b"IIIIIIIIIIIIIIII",
        ),
        make_record(
            b"instrument:run:flowcell 2:N:0:ATCACG",
            b"AAAAAAAAAAAAAAAA",
            b"!!!!!!!!!!!!!!!!",
        ),
        make_record(
            b"instrument:run:flowcell 3:N:0:ATCACG",
            b"CCCCCCCCCCCCCCCC",
            b"################",
        ),
    ];

    for rec in records {
        sorter.push(rec).expect("push");
    }

    let results: Vec<SeqRecord> = sorter
        .finish()
        .expect("finish")
        .map(|r| r.expect("decode"))
        .collect();

    assert_eq!(results.len(), 3);
    assert_eq!(results[0].sequence(), b"AAAAAAAAAAAAAAAA");
    assert_eq!(results[1].sequence(), b"CCCCCCCCCCCCCCCC");
    assert_eq!(results[2].sequence(), b"TTTTTTTTTTTTTTTT");
}

#[test]
fn realistic_150bp_reads_sort_correctly() {
    let bases = [b'A', b'C', b'G', b'T'];
    let mut input: Vec<SeqRecord> = (0..100)
        .map(|i| {
            let seq: Vec<u8> = (0..150)
                .map(|j| bases[(i * 7 + j * 13 + j / 10) % 4])
                .collect();
            let qual: Vec<u8> = (0..150)
                .map(|j| b'!' + u8::try_from((i + j * 3) % 40).expect("fits"))
                .collect();
            make_record(format!("read_{i:04}").as_bytes(), &seq, &qual)
        })
        .collect();

    let mut sorter = Builder::new()
        .sort_by(ILLUMINA_ORDER.then_by_quality())
        .chunk_sort(RadixThenRefine)
        .codec(DryIceCodec::new())
        .max_buffer_items(20)
        .build();

    for rec in &input {
        sorter.push(rec.clone()).expect("push");
    }

    let results: Vec<SeqRecord> = sorter
        .finish()
        .expect("finish")
        .map(|r| r.expect("decode"))
        .collect();

    input.sort_by(|a, b| {
        a.sequence()
            .cmp(b.sequence())
            .then_with(|| a.quality().cmp(b.quality()))
    });

    assert_eq!(results.len(), input.len());
    for (i, (got, expected)) in results.iter().zip(input.iter()).enumerate() {
        assert_eq!(
            got.sequence(),
            expected.sequence(),
            "sequence mismatch at position {i}"
        );
        assert_eq!(
            got.quality(),
            expected.quality(),
            "quality mismatch at position {i}"
        );
    }
}

#[test]
fn radix_sort_through_pipeline() {
    let bases = [b'A', b'C', b'G', b'T'];
    let mut input: Vec<SeqRecord> = (0..200)
        .map(|i| {
            let seq: Vec<u8> = (0..16).map(|j| bases[(i * 7 + j * 13) % 4]).collect();
            let qual: Vec<u8> = (0..16)
                .map(|j| b'!' + u8::try_from((i + j) % 40).expect("fits"))
                .collect();
            make_record(format!("r{i:03}").as_bytes(), &seq, &qual)
        })
        .collect();

    let order = SequenceOrder::<4>;
    let mut sorter = Builder::new()
        .codec(DryIceCodec::new())
        .sort_by(order)
        .chunk_sort(RadixThenRefine::<4>)
        .max_buffer_items(50)
        .build();

    for rec in &input {
        sorter.push(rec.clone()).expect("push");
    }

    let results: Vec<SeqRecord> = sorter
        .finish()
        .expect("finish")
        .map(|r| r.expect("decode"))
        .collect();

    input.sort_by(|a, b| SequenceOrder::<4>.compare(a, b));

    assert_eq!(results.len(), input.len());
    for (i, (got, expected)) in results.iter().zip(input.iter()).enumerate() {
        assert_eq!(
            got.sequence(),
            expected.sequence(),
            "sequence mismatch at position {i} with radix sort"
        );
    }
}

#[test]
fn sequences_with_ambiguous_bases_sort_correctly() {
    let mut input = vec![
        make_record(b"n", b"NNNNNNNN", b"IIIIIIII"),
        make_record(b"a", b"AAAAAAAA", b"!!!!!!!!"),
        make_record(b"t", b"TTTTTTTT", b"!!!!!!!!"),
        make_record(b"c", b"CCCCCCCC", b"########"),
    ];

    let mut sorter = Builder::new()
        .sort_by_illumina()
        .codec(DryIceCodec::new())
        .max_buffer_items(2)
        .build();

    for rec in &input {
        sorter.push(rec.clone()).expect("push");
    }

    let results: Vec<SeqRecord> = sorter
        .finish()
        .expect("finish")
        .map(|r| r.expect("decode"))
        .collect();

    input.sort_by(|a, b| ILLUMINA_ORDER.compare(a, b));

    assert_eq!(results.len(), input.len());
    for (i, (got, expected)) in results.iter().zip(input.iter()).enumerate() {
        assert_eq!(
            got.sequence(),
            expected.sequence(),
            "sequence mismatch at position {i}"
        );
        assert_eq!(
            got.quality(),
            expected.quality(),
            "quality mismatch at position {i}"
        );
    }
}

#[test]
fn single_record_round_trips() {
    let mut sorter = Builder::new()
        .sort_by_illumina()
        .codec(DryIceCodec::new())
        .max_buffer_items(100)
        .build();

    sorter
        .push(make_record(b"only_record", b"ACGTACGT", b"IIIIIIII"))
        .expect("push");

    let results: Vec<SeqRecord> = sorter
        .finish()
        .expect("finish")
        .map(|r| r.expect("decode"))
        .collect();

    assert_eq!(results.len(), 1);
    assert_eq!(results[0].name(), b"only_record");
    assert_eq!(results[0].sequence(), b"ACGTACGT");
    assert_eq!(results[0].quality(), b"IIIIIIII");
}

#[test]
fn all_identical_records_sort_and_preserve_count() {
    let mut sorter = Builder::new()
        .sort_by_illumina()
        .codec(DryIceCodec::new())
        .max_buffer_items(3)
        .build();

    for i in 0..10 {
        sorter
            .push(make_record(
                format!("r{i}").as_bytes(),
                b"ACGTACGT",
                b"!!!!!!!!",
            ))
            .expect("push");
    }

    let output = sorter.finish().expect("finish");
    let mut results = Vec::new();
    for record in output {
        results.push(record.expect("decode"));
    }

    assert_eq!(
        results.len(),
        10,
        "identical records should all be preserved without dedup"
    );
}

#[test]
fn dedup_with_spilling_removes_cross_chunk_duplicates() {
    // Buffer holds 3 records. Duplicates span chunk boundaries.
    let mut sorter = Builder::new()
        .sort_by_illumina()
        .codec(DryIceCodec::new())
        .dedup_by_sequence()
        .measured_budget(1)
        .max_buffer_items(3)
        .build();

    // Push records with duplicates that will end up in different chunks
    for seq in [
        b"AAAAAAAA",
        b"AAAAAAAA",
        b"CCCCCCCC",
        b"CCCCCCCC",
        b"CCCCCCCC",
        b"GGGGGGGG",
        b"TTTTTTTT",
        b"TTTTTTTT",
    ] {
        sorter
            .push(make_record(b"r", seq.as_slice(), &[b'!'; 8]))
            .expect("push");
    }

    let results: Vec<SeqRecord> = sorter
        .finish()
        .expect("finish")
        .map(|r| r.expect("decode"))
        .collect();

    assert_eq!(
        results.len(),
        4,
        "dedup should collapse duplicates even across chunk boundaries"
    );
    assert_eq!(results[0].sequence(), b"AAAAAAAA");
    assert_eq!(results[1].sequence(), b"CCCCCCCC");
    assert_eq!(results[2].sequence(), b"GGGGGGGG");
    assert_eq!(results[3].sequence(), b"TTTTTTTT");
}

#[test]
fn unkeyed_sort_preserves_exact_sequence_and_quality_ordering() {
    // The unkeyed path uses full (sequence, quality) comparison
    // during merge, so sequence+quality ordering is exact across
    // run boundaries.
    let order = ILLUMINA_ORDER.then_by_quality().unkeyed();
    let mut sorter = Builder::new()
        .codec(DryIceCodec::new())
        .sort_by_unkeyed(order)
        .max_buffer_items(3)
        .build();

    sorter
        .push(make_record(b"r1", b"ACGTACGT", b"!!!!!!!!"))
        .expect("push");
    sorter
        .push(make_record(b"r2", b"ACGTACGT", b"IIIIIIII"))
        .expect("push");
    sorter
        .push(make_record(b"r3", b"ACGTACGT", b"########"))
        .expect("push");
    sorter
        .push(make_record(b"r4", b"AAAAAAAA", b"!!!!!!!!"))
        .expect("push");
    sorter
        .push(make_record(b"r5", b"TTTTTTTT", b"!!!!!!!!"))
        .expect("push");

    let results: Vec<SeqRecord> = sorter
        .finish()
        .expect("finish")
        .map(|r| r.expect("decode"))
        .collect();

    assert_eq!(results.len(), 5);
    assert_eq!(results[0].sequence(), b"AAAAAAAA");
    // ACGT group: quality ordering preserved across runs
    assert_eq!(results[1].sequence(), b"ACGTACGT");
    assert_eq!(results[1].quality(), b"!!!!!!!!");
    assert_eq!(results[2].sequence(), b"ACGTACGT");
    assert_eq!(results[2].quality(), b"########");
    assert_eq!(results[3].sequence(), b"ACGTACGT");
    assert_eq!(results[3].quality(), b"IIIIIIII");
    assert_eq!(results[4].sequence(), b"TTTTTTTT");
}

#[test]
fn exact_sequence_sort_uses_raw_sequence_order() {
    let mut sorter = Builder::new()
        .sort_by_exact_sequence()
        .codec(DryIceCodec::new())
        .max_buffer_items(100)
        .build();

    sorter.push(make_record(b"n", b"N", b"!")).expect("push");
    sorter.push(make_record(b"c", b"C", b"!")).expect("push");

    let results: Vec<SeqRecord> = sorter
        .finish()
        .expect("finish")
        .map(|r| r.expect("decode"))
        .collect();

    assert_eq!(results[0].sequence(), b"C");
    assert_eq!(results[1].sequence(), b"N");
}

#[test]
fn exact_sequence_sort_matches_reference_across_runs() {
    let mut input = vec![
        make_record(b"n", b"N", b"!"),
        make_record(b"c", b"C", b"!"),
        make_record(b"a_long", b"AAAA", b"####"),
        make_record(b"a_short", b"A", b"I"),
        make_record(b"same_hi", b"ACGT", b"IIII"),
        make_record(b"same_lo", b"ACGT", b"!!!!"),
    ];

    let mut sorter = Builder::new()
        .sort_by_unkeyed(ILLUMINA_ORDER.then_by_quality().unkeyed())
        .codec(DryIceCodec::new())
        .max_buffer_items(2)
        .build();

    for rec in &input {
        sorter.push(rec.clone()).expect("push");
    }

    let results: Vec<SeqRecord> = sorter
        .finish()
        .expect("finish")
        .map(|r| r.expect("decode"))
        .collect();

    input.sort_by(|a, b| {
        a.sequence()
            .cmp(b.sequence())
            .then_with(|| a.quality().cmp(b.quality()))
    });

    assert_eq!(results.len(), input.len());
    for (i, (got, expected)) in results.iter().zip(input.iter()).enumerate() {
        assert_eq!(
            got.sequence(),
            expected.sequence(),
            "sequence mismatch at position {i}"
        );
        assert_eq!(
            got.quality(),
            expected.quality(),
            "quality mismatch at position {i}"
        );
    }
}

#[test]
fn unkeyed_sort_with_variable_length_sequences() {
    // The unkeyed path doesn't have the packed key padding
    // ambiguity, so variable-length sequences sort correctly.
    let order = ILLUMINA_ORDER.unkeyed();
    let mut sorter = Builder::new()
        .codec(DryIceCodec::new())
        .sort_by_unkeyed(order)
        .max_buffer_items(3)
        .build();

    sorter.push(make_record(b"r1", b"TA", b"!!")).expect("push");
    sorter.push(make_record(b"r2", b"T", b"!")).expect("push");
    sorter
        .push(make_record(b"r3", b"TAA", b"!!!"))
        .expect("push");
    sorter.push(make_record(b"r4", b"A", b"!")).expect("push");
    sorter
        .push(make_record(b"r5", b"AAAA", b"!!!!"))
        .expect("push");

    let results: Vec<SeqRecord> = sorter
        .finish()
        .expect("finish")
        .map(|r| r.expect("decode"))
        .collect();

    assert_eq!(results.len(), 5);
    // Lexicographic: A < AAAA < T < TA < TAA
    assert_eq!(results[0].sequence(), b"A");
    assert_eq!(results[1].sequence(), b"AAAA");
    assert_eq!(results[2].sequence(), b"T");
    assert_eq!(results[3].sequence(), b"TA");
    assert_eq!(results[4].sequence(), b"TAA");
}

#[test]
fn sorter_is_send() {
    fn assert_send<T: Send>(_: &T) {}

    let sorter = Builder::new()
        .sort_by_illumina()
        .codec(DryIceCodec::new())
        .max_buffer_items(100)
        .build();

    assert_send(&sorter);
}

// ── Explicit codec with default budget ──────────────────────────────

#[test]
fn explicit_keyed_codec_sorts_with_default_budget() {
    let mut sorter = Builder::new()
        .sort_by_illumina()
        .codec(DryIceCodec::new())
        .build();

    let records = vec![
        make_record(b"r3", b"TTTTTTTT", b"!!!!!!!!"),
        make_record(b"r1", b"AAAAAAAA", b"!!!!!!!!"),
        make_record(b"r2", b"CCCCCCCC", b"!!!!!!!!"),
    ];

    for rec in records {
        sorter.push(rec).expect("push should succeed");
    }

    let results: Vec<SeqRecord> = sorter
        .finish()
        .expect("finish should succeed")
        .map(|r| r.expect("each record should decode"))
        .collect();

    assert_eq!(results.len(), 3);
    assert_eq!(results[0].sequence(), b"AAAAAAAA");
    assert_eq!(results[1].sequence(), b"CCCCCCCC");
    assert_eq!(results[2].sequence(), b"TTTTTTTT");
}

#[test]
fn minimal_builder_with_explicit_codec_and_default_budget() {
    let mut sorter = Builder::new()
        .codec(DryIceCodec::new().two_bit_exact())
        .sort_by_illumina()
        .build();

    sorter
        .push(make_record(b"r1", b"CCCCCCCC", b"!!!!!!!!"))
        .expect("push");
    sorter
        .push(make_record(b"r2", b"AAAAAAAA", b"!!!!!!!!"))
        .expect("push");

    let results: Vec<SeqRecord> = sorter
        .finish()
        .expect("finish")
        .map(|r| r.expect("decode"))
        .collect();

    assert_eq!(results[0].sequence(), b"AAAAAAAA");
    assert_eq!(results[1].sequence(), b"CCCCCCCC");
}

#[test]
fn minimal_builder_with_dedup_convenience() {
    let mut sorter = Builder::new()
        .sort_by_illumina()
        .codec(DryIceCodec::new())
        .dedup_by_sequence()
        .max_buffer_items(100)
        .build();

    sorter
        .push(make_record(b"r1", b"AAAAAAAA", b"IIIIIIII"))
        .expect("push");
    sorter
        .push(make_record(b"r2", b"AAAAAAAA", b"!!!!!!!!"))
        .expect("push");
    sorter
        .push(make_record(b"r3", b"CCCCCCCC", b"!!!!!!!!"))
        .expect("push");

    let results: Vec<SeqRecord> = sorter
        .finish()
        .expect("finish")
        .map(|r| r.expect("decode"))
        .collect();

    assert_eq!(results.len(), 2, "duplicate sequence should be removed");
    assert_eq!(results[0].sequence(), b"AAAAAAAA");
    assert_eq!(results[1].sequence(), b"CCCCCCCC");
}

#[test]
fn sort_with_sequential_override() {
    let mut sorter = Builder::new()
        .sort_by_illumina()
        .codec(DryIceCodec::new())
        .sort_with_sequential()
        .max_buffer_items(100)
        .build();

    sorter
        .push(make_record(b"r1", b"TTTTTTTT", b"!!!!!!!!"))
        .expect("push");
    sorter
        .push(make_record(b"r2", b"AAAAAAAA", b"!!!!!!!!"))
        .expect("push");

    let results: Vec<SeqRecord> = sorter
        .finish()
        .expect("finish")
        .map(|r| r.expect("decode"))
        .collect();

    assert_eq!(results[0].sequence(), b"AAAAAAAA");
    assert_eq!(results[1].sequence(), b"TTTTTTTT");
}
