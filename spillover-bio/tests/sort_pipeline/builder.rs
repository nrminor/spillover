use super::*;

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
