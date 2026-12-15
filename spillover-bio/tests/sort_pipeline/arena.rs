use super::*;

#[test]
fn arena_keyed_sorter_sorts_borrowed_record_views() {
    let mut arena = SeqRecordArena::new();
    let mut sorter = Builder::new()
        .sort_by_illumina()
        .codec(DryIceCodec::new())
        .chunk_sort(ComparisonSort)
        .measured_budget(1)
        .max_buffer_items(2)
        .arena(&mut arena)
        .build();

    let records = [
        make_record(b"r3", b"TTTTTTTT", b"!!!!!!!!"),
        make_record(b"r1", b"AAAAAAAA", b"!!!!!!!!"),
        make_record(b"r2", b"CCCCCCCC", b"!!!!!!!!"),
    ];

    for rec in &records {
        sorter.push(&rec.as_view()).expect("push should succeed");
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
fn arena_keyed_radix_chunk_preserves_record_identity() {
    let mut arena = SeqRecordArena::new();
    let mut sorter = Builder::new()
        .sort_by(ILLUMINA_ORDER.then_by_quality())
        .chunk_sort(RadixThenRefine)
        .codec(DryIceCodec::new())
        .max_buffer_items(65)
        .arena(&mut arena)
        .build();

    for quality in (b'!'..=b'1').rev() {
        for sequence in [b"TTTT", b"GGGG", b"CCCC", b"AAAA"] {
            let name = [sequence[0], quality];
            let qualities = [quality; 4];
            let record = SeqRecordView::new(&name, sequence, &qualities);
            sorter.push(&record).expect("push should succeed");
        }
    }

    let mut output = sorter.finish().expect("finish should succeed");
    for sequence in [b"AAAA", b"CCCC", b"GGGG", b"TTTT"] {
        for quality in b'!'..=b'1' {
            let expected_name = [sequence[0], quality];
            let expected_quality = [quality; 4];
            let record = output
                .next()
                .expect("record should exist")
                .expect("record should decode");
            assert_eq!(record.name(), expected_name);
            assert_eq!(record.sequence(), sequence);
            assert_eq!(record.quality(), expected_quality);
        }
    }
    assert!(output.next().is_none(), "output should be exhausted");
}

#[test]
fn arena_keyed_quality_radix_spills_follow_complete_sequence_order_above_fallback() {
    let mut arena = SeqRecordArena::new();
    let mut sorter = Builder::new()
        .sort_by(ILLUMINA_ORDER.then_by_quality())
        .chunk_sort(RadixThenRefine)
        .codec(DryIceCodec::new())
        .max_buffer_items(65)
        .arena(&mut arena)
        .build();

    for (name, sequence) in [(b"c", b"C"), (b"n", b"N")] {
        let record = SeqRecordView::new(name, sequence, b"I");
        sorter.push(&record).expect("push should succeed");
    }
    for quality in (b'!'..=b'_').rev() {
        let name = [b'A', quality];
        let qualities = [quality];
        let record = SeqRecordView::new(&name, b"A", &qualities);
        sorter.push(&record).expect("push should succeed");
    }
    let name = [b'A', b'`'];
    let qualities = [b'`'];
    let record = SeqRecordView::new(&name, b"A", &qualities);
    sorter.push(&record).expect("push should succeed");

    let mut output = sorter.finish().expect("finish should succeed");
    for quality in b'!'..=b'`' {
        let record = output.next().expect("record should exist").expect("decode");
        assert_eq!(record.name(), [b'A', quality]);
        assert_eq!(record.sequence(), b"A");
        assert_eq!(record.quality(), [quality]);
    }
    for (name, sequence) in [(b"n", b"N"), (b"c", b"C")] {
        let record = output.next().expect("record should exist").expect("decode");
        assert_eq!(record.name(), name);
        assert_eq!(record.sequence(), sequence);
        assert_eq!(record.quality(), b"I");
    }
    assert!(output.next().is_none(), "output should be exhausted");
}

#[test]
fn arena_unkeyed_sort_preserves_all_empty_record() {
    let mut arena = SeqRecordArena::new();
    let order = ILLUMINA_ORDER.unkeyed();
    let mut sorter = Builder::new()
        .codec(DryIceCodec::new())
        .sort_by_unkeyed(order)
        .max_buffer_items(1)
        .arena(&mut arena)
        .build();

    let record = SeqRecordView::new(b"", b"", b"");
    sorter.push(&record).expect("push should succeed");

    let results: Vec<SeqRecord> = sorter
        .finish()
        .expect("finish should succeed")
        .map(|record| record.expect("each record should decode"))
        .collect();

    assert_eq!(results.len(), 1);
    assert_eq!(results[0].name(), b"");
    assert_eq!(results[0].sequence(), b"");
    assert_eq!(results[0].quality(), b"");
}

#[test]
fn arena_unkeyed_sorter_sorts_borrowed_record_views() {
    let mut arena = SeqRecordArena::new();
    let order = ILLUMINA_ORDER.unkeyed();
    let mut sorter = Builder::new()
        .codec(DryIceCodec::new())
        .sort_by_unkeyed(order)
        .max_buffer_items(2)
        .arena(&mut arena)
        .build();

    let records = [
        make_record(b"r3", b"TTTTTTTT", b"!!!!!!!!"),
        make_record(b"r1", b"AAAAAAAA", b"!!!!!!!!"),
        make_record(b"r2", b"CCCCCCCC", b"!!!!!!!!"),
    ];

    for rec in &records {
        sorter.push(&rec.as_view()).expect("push should succeed");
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
fn arena_keyed_measured_ignores_retained_payload_after_clear() {
    let mut arena = SeqRecordArena::with_capacity(8192);
    let capacity = arena.capacity();
    assert!(capacity >= 8192);

    let mut merge_config = MergeConfig::default();
    merge_config.write_buffer_bytes = 0;
    let mut sorter = Builder::new()
        .sort_by_illumina()
        .codec(DryIceCodec::new())
        .sort_with_sequential()
        .merge_config(merge_config)
        .measured_budget(1)
        .arena(&mut arena)
        .build();
    let seed = SeqRecordView::new(b"seed", b"A", b"!");
    sorter.push(&seed).expect("seed push should succeed");
    drop(sorter);

    assert_eq!(arena.byte_len(), 0);
    assert_eq!(arena.capacity(), capacity);

    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    assert!(manifest.is_file());
    let mut merge_config = MergeConfig::default();
    merge_config.temp_dir = Some(manifest);
    merge_config.write_buffer_bytes = 0;
    let mut sorter = Builder::new()
        .sort_by_illumina()
        .codec(DryIceCodec::new())
        .sort_with_sequential()
        .merge_config(merge_config)
        .measured_budget(capacity / 2)
        .arena(&mut arena)
        .build();
    let record = SeqRecordView::new(b"s", b"A", b"!");
    sorter.push(&record).expect("tiny push should succeed");
    drop(sorter);

    assert_eq!(arena.byte_len(), 3);
}

#[test]
fn arena_keyed_measured_admits_oversized_before_failed_commit() {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    assert!(manifest.is_file());
    let mut merge_config = MergeConfig::default();
    merge_config.temp_dir = Some(manifest);
    merge_config.write_buffer_bytes = 0;

    let mut arena = SeqRecordArena::new();
    let mut sorter = Builder::new()
        .sort_by_illumina()
        .codec(DryIceCodec::new())
        .sort_with_sequential()
        .merge_config(merge_config)
        .measured_budget(1)
        .arena(&mut arena)
        .build();

    let record = SeqRecordView::new(b"oversized", b"ACGT", b"!!!!");
    let result = sorter.push(&record);
    assert!(
        matches!(
            result,
            Err(spillover::sorter::PushError::Run(MergeError::Io(_)))
        ),
        "push should fail during commit, got {result:?}"
    );

    drop(sorter);
    assert_eq!(arena.byte_len(), 17);
}

#[test]
fn arena_keyed_measured_preflushes_before_payload_replacement() {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    assert!(manifest.is_file());
    let mut merge_config = MergeConfig::default();
    merge_config.temp_dir = Some(manifest);
    merge_config.write_buffer_bytes = 64;

    let mut arena = SeqRecordArena::with_capacity(4096);
    let capacity = arena.capacity();
    assert!(capacity >= 4096);
    let budget = capacity.checked_mul(2).expect("budget should fit");
    let name_length = capacity.checked_add(1).expect("name length should fit");
    let name = vec![b'n'; name_length];

    let mut sorter = Builder::new()
        .sort_by_illumina()
        .codec(DryIceCodec::new())
        .chunk_sort(Sequential)
        .merge_config(merge_config)
        .measured_budget(budget)
        .arena(&mut arena)
        .build();

    let first = SeqRecordView::new(b"a", b"AC", b"!!");
    sorter.push(&first).expect("first push should succeed");

    let second = SeqRecordView::new(&name, b"A", b"!");
    let second_result = sorter.push(&second);
    assert!(
        matches!(
            second_result,
            Err(spillover::sorter::PushError::Run(MergeError::Io(_)))
        ),
        "second push should fail during preflush, got {second_result:?}"
    );

    drop(sorter);
    assert_eq!(arena.byte_len(), 5);
}

#[test]
fn arena_unkeyed_measured_preflushes_before_payload_replacement() {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    assert!(manifest.is_file());
    let mut merge_config = MergeConfig::default();
    merge_config.temp_dir = Some(manifest);
    merge_config.write_buffer_bytes = 64;

    let mut arena = SeqRecordArena::with_capacity(4096);
    let capacity = arena.capacity();
    assert!(capacity >= 4096);
    let budget = capacity.checked_mul(2).expect("budget should fit");
    let name_length = capacity.checked_add(1).expect("name length should fit");
    let name = vec![b'n'; name_length];

    let order = ILLUMINA_ORDER.unkeyed();
    let mut sorter = Builder::new()
        .codec(DryIceCodec::new())
        .sort_by_unkeyed(order)
        .chunk_sort(Sequential)
        .merge_config(merge_config)
        .measured_budget(budget)
        .arena(&mut arena)
        .build();

    let first = SeqRecordView::new(b"a", b"AC", b"!!");
    sorter.push(&first).expect("first push should succeed");

    let second = SeqRecordView::new(&name, b"A", b"!");
    let second_result = sorter.push(&second);
    assert!(
        matches!(
            second_result,
            Err(spillover::sorter::PushError::Run(MergeError::Io(_)))
        ),
        "second push should fail during preflush, got {second_result:?}"
    );

    drop(sorter);
    assert_eq!(arena.byte_len(), 5);
}

#[test]
fn arena_unkeyed_item_retry_does_not_admit_on_failed_spill() {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    assert!(manifest.is_file());
    let mut merge_config = MergeConfig::default();
    merge_config.temp_dir = Some(manifest);
    let mut arena = SeqRecordArena::new();
    let order = ILLUMINA_ORDER.unkeyed();
    let mut sorter = Builder::new()
        .codec(DryIceCodec::new())
        .sort_by_unkeyed(order)
        .merge_config(merge_config)
        .max_buffer_items(1)
        .arena(&mut arena)
        .build();

    let first = SeqRecordView::new(b"a", b"AC", b"!!");
    let first_result = sorter.push(&first);
    assert!(matches!(
        first_result,
        Err(spillover::sorter::PushError::Run(MergeError::Io(_)))
    ));

    let second = SeqRecordView::new(b"second", b"G", b"#");
    let second_result = sorter.push(&second);
    assert!(matches!(
        second_result,
        Err(spillover::sorter::PushError::Run(MergeError::Io(_)))
    ));

    drop(sorter);
    assert_eq!(arena.byte_len(), 5);
}

#[test]
fn terminal_build_clears_preexisting_arena_records() {
    let mut arena = SeqRecordArena::new();
    let order = ILLUMINA_ORDER.unkeyed();
    let codec = DryIceCodec::new();
    let mut seeding_sorter = Builder::new()
        .codec(codec)
        .sort_by_unkeyed(order)
        .max_buffer_items(2)
        .arena(&mut arena)
        .build();

    let old_record = SeqRecordView::new(b"old", b"A", b"I");
    seeding_sorter
        .push(&old_record)
        .expect("seed should succeed");
    drop(seeding_sorter);
    assert_eq!(arena.byte_len(), 5, "fixture must retain the old record");

    let fresh_sorter = Builder::new()
        .codec(codec)
        .sort_by_unkeyed(order)
        .max_buffer_items(2)
        .arena(&mut arena)
        .build();
    drop(fresh_sorter);

    assert_eq!(arena.byte_len(), 0);
}

#[test]
fn arena_sorter_clears_arena_after_finish() {
    let mut arena = SeqRecordArena::new();
    {
        let mut sorter = Builder::new()
            .sort_by_illumina()
            .codec(DryIceCodec::new())
            .max_buffer_items(10)
            .arena(&mut arena)
            .build();

        sorter
            .push(&SeqRecordView::new(b"r1", b"AAAAAAAA", b"!!!!!!!!"))
            .expect("push should succeed");

        let output = sorter.finish().expect("finish should succeed");
        let mut results = Vec::new();
        for record in output {
            results.push(record.expect("each record should decode"));
        }

        assert_eq!(results.len(), 1);
    }

    assert!(arena.is_empty());
}
