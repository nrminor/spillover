use dryice::{DryIceError, DryIceWriter};

use super::*;

#[test]
fn sorted_record_stream_writes_to_custom_sink() {
    let mut sorter = Builder::new()
        .sort_by_illumina()
        .codec(DryIceCodec::new())
        .max_buffer_items(2)
        .build();

    sorter
        .push(make_record(b"r3", b"TTTTTTTT", b"!!!!!!!!"))
        .expect("push");
    sorter
        .push(make_record(b"r1", b"AAAAAAAA", b"!!!!!!!!"))
        .expect("push");
    sorter
        .push(make_record(b"r2", b"CCCCCCCC", b"!!!!!!!!"))
        .expect("push");

    let mut sink = VecSink::default();
    sorter
        .finish()
        .expect("finish should succeed")
        .items()
        .try_for_each(|record| sink.write_record(record))
        .expect("borrowed traversal should succeed");

    assert_eq!(sink.records.len(), 3);
    assert_eq!(sink.records[0].sequence(), b"AAAAAAAA");
    assert_eq!(sink.records[1].sequence(), b"CCCCCCCC");
    assert_eq!(sink.records[2].sequence(), b"TTTTTTTT");
}

#[test]
fn mixed_output_preserves_name_history() {
    let mut sorter = Builder::new()
        .sort_by_name()
        .codec(DryIceCodec::new())
        .dedup_by_name()
        .max_buffer_items(1)
        .build();

    let records = [
        make_record(b"a", b"AAAA", b"!!!!"),
        make_record(b"a", b"AAAA", b"!!!!"),
        make_record(b"b", b"CCCC", b"####"),
    ];
    for record in records {
        sorter.push(record).expect("push should succeed");
    }

    let mut stream = sorter.finish().expect("finish should succeed");
    let first = stream
        .next()
        .expect("first record should exist")
        .expect("first record should decode");
    assert_eq!(first.name(), b"a");
    assert_eq!(first.sequence(), b"AAAA");
    assert_eq!(first.quality(), b"!!!!");

    let mut sink = VecSink::default();
    stream
        .items()
        .try_for_each(|record| sink.write_record(record))
        .expect("borrowed traversal should succeed");

    assert_eq!(sink.records.len(), 1);
    assert_eq!(sink.records[0].name(), b"b");
    assert_eq!(sink.records[0].sequence(), b"CCCC");
    assert_eq!(sink.records[0].quality(), b"####");
}

#[test]
fn mixed_output_preserves_adjacent_sequence_history_without_global_dedup() {
    let mut sorter = Builder::new()
        .sort_by_name()
        .codec(DryIceCodec::new())
        .dedup_by_sequence()
        .max_buffer_items(1)
        .build();
    for record in [
        make_record(b"d", b"A", b"$"),
        make_record(b"c", b"C", b"#"),
        make_record(b"b", b"A", b"!"),
        make_record(b"a", b"A", b"!"),
    ] {
        sorter.push(record).expect("push");
    }

    let mut output = sorter.finish().expect("finish");
    let first = output.next().expect("first record").expect("decode");
    assert_eq!(first.name(), b"a");
    assert_eq!(first.sequence(), b"A");
    assert_eq!(first.quality(), b"!");

    let mut sink = VecSink::default();
    output
        .items()
        .try_for_each(|record| sink.write_record(record))
        .expect("borrowed traversal");

    // Dedup compares adjacent records: the A after C must survive.
    assert_eq!(
        sink.records,
        [make_record(b"c", b"C", b"#"), make_record(b"d", b"A", b"$")]
    );
}

struct BioEvents(std::vec::IntoIter<Result<SeqRecord, &'static str>>);

#[test]
fn bio_dedup_modes_share_history_between_owned_and_borrowed_traversal() {
    let first = make_record(b"a", b"AA", b"!!");
    let cases = [
        (
            RecordDedup::by_name(),
            vec![
                first.clone(),
                make_record(b"a", b"CC", b"##"),
                make_record(b"b", b"AA", b"!!"),
            ],
            vec![make_record(b"b", b"AA", b"!!")],
        ),
        (
            RecordDedup::by_sequence(),
            vec![
                first.clone(),
                make_record(b"b", b"AA", b"##"),
                make_record(b"c", b"CC", b"!!"),
            ],
            vec![make_record(b"c", b"CC", b"!!")],
        ),
        (
            RecordDedup::by_sequence_and_quality(),
            vec![
                first.clone(),
                make_record(b"b", b"AA", b"!!"),
                make_record(b"c", b"AA", b"##"),
                make_record(b"d", b"AA", b"##"),
                make_record(b"e", b"CC", b"##"),
            ],
            vec![
                make_record(b"c", b"AA", b"##"),
                make_record(b"e", b"CC", b"##"),
            ],
        ),
    ];

    for (algorithm, records, expected) in cases {
        let mut events = Vec::new();
        for record in records {
            events.push(Ok(record));
        }
        let source = BioEvents(events.into_iter());
        let mut output = Deduplicated::new(source, Some(algorithm));
        assert_eq!(output.next().expect("first").expect("record"), first);
        let mut observed = Vec::new();
        output
            .visit_items(|record| -> Result<(), Infallible> {
                observed.push(record.clone());
                Ok(())
            })
            .expect("borrowed traversal");
        assert_eq!(observed, expected);
    }
}

#[test]
fn bio_default_output_uses_no_dedup_and_preserves_duplicates_across_traversals() {
    let mut sorter = Builder::new()
        .sort_by_name()
        .codec(DryIceCodec::new())
        .max_buffer_items(1)
        .build();
    let records = [
        make_record(b"a", b"A", b"!"),
        make_record(b"a", b"A", b"!"),
        make_record(b"b", b"A", b"#"),
        make_record(b"c", b"C", b"!"),
    ];
    for record in &records {
        sorter.push(record.clone()).expect("push");
    }

    let mut output: spillover::Sorted<Deduplicated<_, NoDedup>> = sorter.finish().expect("finish");
    let first = output.next().expect("first record").expect("decode");
    assert_eq!(first, records[0]);

    let mut sink = VecSink::default();
    output
        .items()
        .try_for_each(|record| sink.write_record(record))
        .expect("borrowed traversal");
    assert_eq!(sink.records, records[1..]);
}

#[test]
fn bio_builder_each_dedup_mode_across_spills() {
    let records = [
        make_record(b"a", b"A", b"!"),
        make_record(b"a", b"A", b"!"),
        make_record(b"b", b"A", b"#"),
        make_record(b"c", b"C", b"!"),
    ];

    for mode in 0..3 {
        let builder = Builder::new()
            .sort_by_name()
            .codec(DryIceCodec::new())
            .max_buffer_items(1);
        let algorithm = match mode {
            0 => RecordDedup::by_name(),
            1 => RecordDedup::by_sequence(),
            _ => RecordDedup::by_sequence_and_quality(),
        };
        let mut sorter = builder.dedup(algorithm).build();
        for record in &records {
            sorter.push(record.clone()).expect("push");
        }
        let output: Vec<_> = sorter
            .finish()
            .expect("finish")
            .collect::<Result<_, _>>()
            .expect("decode");
        let expected = match mode {
            1 => vec![records[0].clone(), records[3].clone()],
            _ => vec![records[0].clone(), records[2].clone(), records[3].clone()],
        };
        assert_eq!(output, expected, "mode {mode}");
    }
}

macro_rules! check_bio_dedup_output {
    ($sorter:expr, $record:ident => $input:expr) => {{
        let mut sorter = $sorter;
        let records = [
            make_record(b"a", b"A", b"!"),
            make_record(b"a", b"A", b"!"),
            make_record(b"a", b"A", b"#"),
            make_record(b"c", b"C", b"!"),
        ];
        for $record in &records {
            let input = $input;
            sorter.push(input).expect("push");
        }

        let mut output: spillover::Sorted<Deduplicated<_, RecordDedup>> =
            sorter.finish().expect("finish");
        let first = output.next().expect("first record").expect("decode");
        assert_eq!(first, records[0]);
        let mut sink = VecSink::default();
        output
            .items()
            .try_for_each(|record| sink.write_record(record))
            .expect("borrowed traversal");
        assert_eq!(sink.records, records[2..]);
    }};
}

#[test]
fn dedup_survives_owned_configuration_in_all_build_modes() {
    let codec = DryIceCodec::new();
    let sorter = Builder::new()
        .codec(codec)
        .dedup_by_sequence_and_quality()
        .sort_by_illumina()
        .max_buffer_items(1)
        .build();
    check_bio_dedup_output!(sorter, record => record.clone());

    let sorter = Builder::new()
        .codec(codec)
        .dedup_by_sequence_and_quality()
        .sort_by_illumina()
        .measured_budget(1)
        .sort_with_sequential()
        .build();
    check_bio_dedup_output!(sorter, record => record.clone());

    let codec = DryIceCodec::new();
    let sorter = Builder::new()
        .codec(codec)
        .dedup_by_sequence_and_quality()
        .sort_by_unkeyed(ILLUMINA_ORDER.then_by_quality().unkeyed())
        .max_buffer_items(1)
        .build();
    check_bio_dedup_output!(sorter, record => record.clone());

    let sorter = Builder::new()
        .codec(codec)
        .dedup_by_sequence_and_quality()
        .sort_by_unkeyed(ILLUMINA_ORDER.then_by_quality().unkeyed())
        .measured_budget(1)
        .build();
    check_bio_dedup_output!(sorter, record => record.clone());
}

#[test]
fn dedup_survives_arena_configuration_in_all_build_modes() {
    let mut arena = SeqRecordArena::new();
    let codec = DryIceCodec::new();
    let sorter = Builder::new()
        .dedup_by_sequence_and_quality()
        .sort_by_illumina()
        .codec(codec)
        .max_buffer_items(1)
        .arena(&mut arena)
        .build();
    check_bio_dedup_output!(sorter, record => &record.as_view());

    let sorter = Builder::new()
        .codec(codec)
        .dedup_by_sequence_and_quality()
        .sort_by_illumina()
        .measured_budget(1)
        .sort_with_sequential()
        .arena(&mut arena)
        .build();
    check_bio_dedup_output!(sorter, record => &record.as_view());

    let codec = DryIceCodec::new();
    let sorter = Builder::new()
        .dedup_by_sequence_and_quality()
        .sort_by_unkeyed(ILLUMINA_ORDER.then_by_quality().unkeyed())
        .codec(codec)
        .max_buffer_items(1)
        .arena(&mut arena)
        .build();
    check_bio_dedup_output!(sorter, record => &record.as_view());

    let sorter = Builder::new()
        .codec(codec)
        .sort_by_unkeyed(ILLUMINA_ORDER.then_by_quality().unkeyed())
        .dedup_by_sequence_and_quality()
        .measured_budget(1)
        .arena(&mut arena)
        .build();
    check_bio_dedup_output!(sorter, record => &record.as_view());
}

#[test]
fn repeated_dedup_selection_uses_the_last_mode() {
    let codec = DryIceCodec::new();
    let sorter = Builder::new()
        .codec(codec)
        .dedup_by_sequence()
        .sort_by_illumina()
        .dedup_by_name()
        .max_buffer_items(1)
        .dedup_by_sequence_and_quality()
        .build();
    check_bio_dedup_output!(sorter, record => record.clone());
}
impl Iterator for BioEvents {
    type Item = Result<SeqRecord, &'static str>;

    fn next(&mut self) -> Option<Self::Item> {
        self.0.next()
    }
}

impl VisitSortedItems for BioEvents {
    type Record = SeqRecord;
    type Error = &'static str;

    fn visit_items<F, FE>(self, mut callback: F) -> Result<(), SortedItemsError<Self::Error, FE>>
    where
        F: FnMut(&Self::Record) -> Result<(), FE>,
    {
        for event in self {
            let record = event.map_err(SortedItemsError::Source)?;
            callback(&record).map_err(SortedItemsError::Sink)?;
        }
        Ok(())
    }
}

#[test]
fn bio_dedup_source_error_fuses_owned_and_borrowed_delivery() {
    let events = vec![
        Ok(make_record(b"a", b"A", b"!")),
        Err("source failed"),
        Ok(make_record(b"c", b"C", b"!")),
    ];
    let source = BioEvents(events.into_iter());
    let mut output = Deduplicated::new(source, Some(RecordDedup::by_sequence()));
    assert_eq!(
        output.next().expect("first event").expect("record"),
        make_record(b"a", b"A", b"!")
    );
    assert!(matches!(output.next(), Some(Err("source failed"))));
    assert!(output.next().is_none(), "source errors must fuse iteration");

    let mut visited = 0;
    output
        .visit_items(|_| -> Result<(), Infallible> {
            visited += 1;
            Ok(())
        })
        .expect("fused borrowed traversal");
    assert_eq!(visited, 0, "borrowed traversal must not resume the source");
}

#[test]
fn disabled_bio_dedup_forwards_events_after_source_error() {
    let events = vec![
        Ok(make_record(b"a", b"A", b"!")),
        Err("source failed"),
        Ok(make_record(b"c", b"C", b"!")),
    ];
    let source = BioEvents(events.into_iter());
    let mut output = Deduplicated::new(source, None::<RecordDedup>);
    assert_eq!(output.next().expect("first").expect("record").name(), b"a");
    assert!(matches!(output.next(), Some(Err("source failed"))));
    assert_eq!(output.next().expect("third").expect("record").name(), b"c");
}

#[test]
fn bio_dedup_borrowed_delivery_preserves_source_and_sink_errors() {
    let events = vec![
        Ok(make_record(b"a", b"A", b"!")),
        Err("source failed"),
        Ok(make_record(b"c", b"C", b"!")),
    ];
    let source = BioEvents(events.into_iter());
    let output = Deduplicated::new(source, Some(RecordDedup::by_sequence()));
    let mut visited = Vec::new();
    let result = output.visit_items(|record| -> Result<(), Infallible> {
        visited.push(record.sequence().to_vec());
        Ok(())
    });
    assert_eq!(visited, [b"A"]);
    assert!(matches!(
        result,
        Err(SortedItemsError::Source("source failed"))
    ));

    let events = vec![
        Ok(make_record(b"a", b"A", b"!")),
        Ok(make_record(b"c", b"C", b"!")),
    ];
    let source = BioEvents(events.into_iter());
    let output = Deduplicated::new(source, Some(RecordDedup::by_sequence()));
    let mut visited = 0;
    let result = output.visit_items(|_| {
        visited += 1;
        Err::<(), _>(Stop(42))
    });
    assert_eq!(visited, 1, "sink failure must stop delivery immediately");
    assert!(matches!(result, Err(SortedItemsError::Sink(Stop(42)))));
}

#[test]
fn sorted_record_stream_applies_dedup_when_writing_to_sink() {
    let mut sorter = Builder::new()
        .sort_by_illumina()
        .codec(DryIceCodec::new())
        .dedup_by_sequence()
        .max_buffer_items(2)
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

    let mut sink = VecSink::default();
    sorter
        .finish()
        .expect("finish should succeed")
        .items()
        .try_for_each(|record| sink.write_record(record))
        .expect("borrowed traversal should succeed");

    assert_eq!(sink.records.len(), 2);
    assert_eq!(sink.records[0].sequence(), b"AAAAAAAA");
    assert_eq!(sink.records[1].sequence(), b"CCCCCCCC");
}

#[test]
fn sorted_record_stream_wraps_sink_errors() {
    let mut sorter = Builder::new()
        .sort_by_illumina()
        .codec(DryIceCodec::new())
        .max_buffer_items(2)
        .build();

    sorter
        .push(make_record(b"r1", b"AAAAAAAA", b"!!!!!!!!"))
        .expect("push");

    let mut sink = FailingSink;
    let err = sorter
        .finish()
        .expect("finish should succeed")
        .items()
        .try_for_each(|record| sink.write_record(record))
        .expect_err("sink error should be wrapped");

    assert!(
        matches!(err, SortedItemsError::Sink(error) if error.kind() == io::ErrorKind::BrokenPipe)
    );
}

#[test]
fn sorted_record_stream_writes_to_dryice_writer() {
    let mut sorter = Builder::new()
        .sort_by_illumina()
        .codec(DryIceCodec::new())
        .max_buffer_items(2)
        .build();

    sorter
        .push(make_record(b"r3", b"TTTTTTTT", b"!!!!!!!!"))
        .expect("push");
    sorter
        .push(make_record(b"r1", b"AAAAAAAA", b"!!!!!!!!"))
        .expect("push");
    sorter
        .push(make_record(b"r2", b"CCCCCCCC", b"!!!!!!!!"))
        .expect("push");

    let mut output = Vec::new();
    let mut writer = dryice::DryIceWriter::builder()
        .inner(&mut output)
        .build()
        .expect("build the native output writer");
    sorter
        .finish()
        .expect("finish should succeed")
        .items()
        .try_for_each(|record| SeqRecordSink::write_record(&mut writer, record))
        .expect("borrowed traversal should succeed");
    writer.finish().expect("writer should finish");

    let mut reader = dryice::DryIceReader::new(output.as_slice()).expect("reader should open");
    let mut sequences = Vec::new();
    while reader.next_record().expect("reader should advance") {
        sequences.push(reader.sequence().to_vec());
    }

    assert_eq!(sequences, [b"AAAAAAAA", b"CCCCCCCC", b"TTTTTTTT"]);
}

#[test]
fn native_output_sink_rejects_mismatched_lengths() {
    let record = SeqRecord::new(b"read", b"AC", b"!");
    let mut writer = DryIceWriter::builder()
        .inner(Vec::new())
        .build()
        .expect("valid writer configuration");
    let result = SeqRecordSink::write_record(&mut writer, &record);
    assert!(matches!(
        result,
        Err(DryIceError::MismatchedSequenceAndQualityLengths {
            sequence_len: 2,
            quality_len: 1,
        })
    ));
    let empty = SeqRecord::new(b"", b"", b"");
    SeqRecordSink::write_record(&mut writer, &empty).expect("accept matching empty fields");
    let bytes = writer.finish().expect("finish after rejection");
    let codec = DryIceCodec::new();
    let mut cursor = codec
        .cursor(bytes.as_slice())
        .expect("open recovered output");
    assert!(cursor.advance().expect("accepted empty record"));
    assert_eq!(cursor.take_owned().expect("materialize"), Some(empty));
    assert!(!cursor.advance().expect("EOF after empty record"));
}
