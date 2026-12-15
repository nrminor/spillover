use std::io::Cursor;

use dryice::{DryIceError, DryIceWriter, NameCodec, SequenceCodec};
use spillover::codec::{
    Codec, CodecCursor, CodecWriter, EncodeKeyedRun, EncodeRun, KeyedCodec, KeyedCodecCursor,
    KeyedCodecWriter, TakeOwned,
};

use super::*;
use crate::{
    key::PackedSequenceKey,
    record::{QualityPart, SeqRecord, SeqRecordParts, SeqRecordView},
};

struct TestRecord<T: ?Sized>(T);

impl<T: AsRef<[u8]> + ?Sized> SeqRecordParts for TestRecord<T> {
    fn name(&self) -> &[u8] {
        b"read"
    }

    fn sequence(&self) -> &[u8] {
        self.0.as_ref()
    }
}

impl<T: AsRef<[u8]> + ?Sized> QualityPart for TestRecord<T> {
    fn quality(&self) -> &[u8] {
        b"!"
    }
}

#[test]
fn two_bit_fasta_reads_the_original_length_without_quality() {
    let fasta = DryIceCodec::new().fasta();
    let exact = fasta.two_bit_exact();
    let lossy = fasta.two_bit_lossy_n();
    let pattern = b"ACGT".iter().copied().cycle();
    for length in 1..=161 {
        let bases: Vec<_> = pattern.clone().take(length).collect();
        let original = SeqRecord::from_fasta_fields(b"r", &bases);
        let view = original.as_view();

        let bytes = encode_record(&exact, &view).expect("write exact");
        let row: SeqRecord<NoQuality> = decode_only_record(&exact, &bytes, "exact");
        assert_eq!(row, original);

        let bytes = encode_record(&lossy, &view).expect("write lossy");
        let row: SeqRecord<NoQuality> = decode_only_record(&lossy, &bytes, "lossy");
        assert_eq!(row, original);
    }
}

#[test]
fn fasta_run_preserves_fields_through_borrowed_rewrite() {
    let original = SeqRecord::from_fasta_fields(b"read description", b"aCRN");
    let codec = DryIceCodec::new().fasta();
    let run = encode_record(&codec, &original.as_view()).expect("write FASTA view");
    let mut cursor = codec.cursor(run.as_slice()).expect("open FASTA run");
    assert!(cursor.advance().expect("advance"));
    let rewritten = cursor
        .with_current(|record| encode_record(&codec, record))
        .expect("access")
        .expect("positioned FASTA record")
        .expect("rewrite borrowed FASTA record");
    let decoded = decode_only_record(&codec, &rewritten, "FASTA borrowed rewrite");
    assert_eq!(original, decoded);
}

#[test]
fn invalid_fasta_record_is_not_exposed_after_failed_advance() {
    let mut writer = DryIceWriter::builder()
        .inner(Vec::new())
        .omit_quality()
        .bytes8_key()
        .build()
        .expect("build native keyed writer");
    let key = dryice::Bytes8Key([0; 8]);
    writer.write_key_only(&key).expect("encode an empty record");
    let run = writer.finish().expect("finish native run");

    let codec = DryIceCodec::new()
        .fasta()
        .with_record_key::<dryice::Bytes8Key>();
    let mut cursor = codec.keyed_cursor(run.as_slice()).expect("open FASTA run");
    assert!(matches!(
        cursor.advance(),
        Err(DryIceError::MissingRequiredField { field: "sequence" })
    ));
    assert_eq!(cursor.with_current(|_| ()).expect("access"), None);
    assert_eq!(cursor.current_key().expect("key"), None);
    assert_eq!(cursor.take_owned().expect("take"), None);
}

#[test]
fn checked_fastq_reads_ordinary_bytes_but_never_positions_on_an_empty_sequence() {
    let ordinary = DryIceCodec::new();
    let checked = ordinary.checked_fastq();
    let raw = SeqRecordView::new(b"read detail", b"mKw", b"!II");
    let admitted = raw.try_into_fastq().expect("valid");
    let bytes = encode_record(&ordinary, &raw).expect("ordinary encoding");
    let checked_bytes = encode_record(&checked, &admitted).expect("checked encoding");
    assert_eq!(bytes, checked_bytes);
    let output: SeqRecord<HasQuality> = decode_only_record(&checked, &bytes, "checked FASTQ");
    assert_eq!(output.as_view(), admitted);

    let empty = SeqRecordView::new(b"empty", b"", b"");
    let bytes = encode_record(&ordinary, &empty).expect("matching lengths");
    let mut cursor = checked.cursor(bytes.as_slice()).expect("open cursor");
    assert!(matches!(
        cursor.advance(),
        Err(DryIceError::MissingRequiredField { field: "sequence" })
    ));
    assert_eq!(cursor.with_current(|_| ()).expect("access"), None);
    assert_eq!(cursor.take_owned().expect("take"), None);
}

fn test_records() -> Vec<SeqRecord> {
    vec![
        SeqRecord::new(b"r1", b"ACGT", b"!!!!"),
        SeqRecord::new(b"r2", b"TGCA", b"####"),
        SeqRecord::new(b"r3", b"AAAA", b"IIII"),
    ]
}

fn encode_record<C, R: ?Sized>(codec: &C, record: &R) -> Result<Vec<u8>, C::Error>
where
    C: Codec + EncodeRun<R>,
{
    let bytes = {
        let mut bytes = Vec::new();
        let mut writer = codec.writer(&mut bytes);
        writer.write(record).and_then(|()| writer.finish())?;
        bytes
    };
    Ok(bytes)
}

fn decode_only_record<C, T>(codec: &C, bytes: &[u8], context: &str) -> T
where
    C: Codec,
    C::Error: std::fmt::Debug,
    for<'a> C::Cursor<&'a [u8]>: TakeOwned<Owned = T>,
{
    let mut cursor = codec
        .cursor(bytes)
        .unwrap_or_else(|error| panic!("{context}: open the encoded run: {error:?}"));
    let positioned = cursor
        .advance()
        .unwrap_or_else(|error| panic!("{context}: decode the first record: {error:?}"));
    assert!(positioned, "{context}: expected one record, found none");

    let output = cursor
        .take_owned()
        .unwrap_or_else(|error| panic!("{context}: take the decoded record: {error:?}"))
        .unwrap_or_else(|| panic!("{context}: positioned cursor returned no record"));
    let has_another = cursor
        .advance()
        .unwrap_or_else(|error| panic!("{context}: check for extra records: {error:?}"));
    assert!(!has_another, "{context}: expected only one record");
    output
}

fn assert_rewrites<S, Q, N>(
    codec: DryIceCodec<S, Q, N>,
    expected_name: &[u8],
    expected_sequence: &[u8],
    expected_quality: &[u8],
) where
    S: SequenceCodec,
    Q: QualityCodec<Retention = WithQuality>,
    N: NameCodec,
{
    let input = SeqRecord::new(b"read description", b"aCRN", b"!#5I");
    let expected = SeqRecord::new(expected_name, expected_sequence, expected_quality);
    let configuration = std::any::type_name::<DryIceCodec<S, Q, N>>();
    let first_run = encode_record(&codec, &input)
        .unwrap_or_else(|error| panic!("{configuration}: encode the original record: {error}"));

    let rewritten_run = {
        let mut cursor = codec.cursor(first_run.as_slice()).unwrap_or_else(|error| {
            panic!("{configuration}: open the first run for borrowed rewriting: {error}")
        });
        let positioned = cursor.advance().unwrap_or_else(|error| {
            panic!("{configuration}: decode the first record before rewriting: {error}")
        });
        assert!(positioned, "{configuration}: first run contains no record");

        let bytes = cursor
            .with_current(|record| {
                assert_eq!(
                    SeqRecord::from_slices(record.name(), record.sequence(), record.quality()),
                    expected,
                    "{configuration}: first round must match declared transformation"
                );
                encode_record(&codec, record)
            })
            .and_then(Option::transpose)
            .unwrap_or_else(|error| panic!("{configuration}: rewrite the borrowed record: {error}"))
            .unwrap_or_else(|| panic!("{configuration}: no borrowed record to rewrite"));

        let has_another = cursor.advance().unwrap_or_else(|error| {
            panic!("{configuration}: check the first run for extra records: {error}")
        });
        assert!(
            !has_another,
            "{configuration}: first run has an extra record"
        );
        bytes
    };

    let context = format!("{configuration}: borrowed rewrite");
    let second = decode_only_record(&codec, &rewritten_run, &context);
    assert_eq!(
        second, expected,
        "{configuration}: borrowed rewriting must preserve transformed fields"
    );
}

#[test]
fn builtin_run_codecs_survive_rewriting() {
    macro_rules! check_sequence {
        ($codec:expr, $sequence:expr) => {
            assert_rewrites($codec, b"read description", $sequence, b"!#5I");
            assert_rewrites(
                $codec.binned_quality(),
                b"read description",
                $sequence,
                b"!'7I",
            );
            assert_rewrites(
                $codec.split_names(),
                b"read description",
                $sequence,
                b"!#5I",
            );
            assert_rewrites(
                $codec.binned_quality().split_names(),
                b"read description",
                $sequence,
                b"!'7I",
            );
            assert_rewrites($codec.omit_names(), b"", $sequence, b"!#5I");
            assert_rewrites(
                $codec.binned_quality().omit_names(),
                b"",
                $sequence,
                b"!'7I",
            );
        };
    }
    check_sequence!(DryIceCodec::new(), b"aCRN");
    check_sequence!(DryIceCodec::new().two_bit_exact(), b"ACRN");
    check_sequence!(DryIceCodec::new().two_bit_lossy_n(), b"ACNN");
}

#[test]
fn split_name_separator_transform_is_stable() {
    let codec = DryIceCodec::new().split_names();
    let cases: &[(&[u8], &[u8])] = &[
        (b"read", b"read"),
        (b"read ", b"read"),
        (b"read  ", b"read  "),
        (b"read description", b"read description"),
        (b" ", b""),
    ];
    for (input_name, expected_name) in cases {
        let input = SeqRecord::new(input_name, b"AC", b"!!");
        let expected = SeqRecord::new(expected_name, b"AC", b"!!");
        let round_trip = |record: &SeqRecord, round| {
            let context = format!("split name {input_name:?}, {round}");
            let run = encode_record(&codec, record)
                .unwrap_or_else(|error| panic!("{context}: encode the record: {error}"));
            decode_only_record(&codec, &run, &context)
        };

        let first = round_trip(&input, "original write");
        assert_eq!(
            first, expected,
            "split name {input_name:?} after the first read"
        );
        let second = round_trip(&first, "rewrite");
        assert_eq!(
            second, expected,
            "split name {input_name:?} after rewriting"
        );
    }
}

#[test]
fn reader_position_controls_access_and_owned_materialization() {
    let codec = DryIceCodec::new();
    let mut bytes = Vec::new();
    let mut writer = <DryIceCodec as EncodeRun<SeqRecord>>::writer(&codec, &mut bytes);
    let record = SeqRecord::new(b"r", b"AC", b"!!");
    writer.write(&record).expect("write");
    writer.finish().expect("finish");
    let mut cursor = codec.cursor(bytes.as_slice()).expect("open");
    let called = std::cell::Cell::new(false);
    assert_eq!(
        cursor.with_current(|_| called.set(true)).expect("access"),
        None
    );
    assert_eq!(cursor.take_owned().expect("take"), None);
    assert!(!called.get());
    assert!(cursor.advance().expect("advance"));
    let first_pointer = cursor
        .with_current(|r| r.sequence().as_ptr())
        .expect("access")
        .expect("current");
    let second_pointer = cursor
        .with_current(|r| r.sequence().as_ptr())
        .expect("access")
        .expect("current");
    assert_eq!(first_pointer, second_pointer);
    assert_eq!(cursor.take_owned().expect("take"), Some(record));
    assert!(!cursor.advance().expect("EOF"));
    assert_eq!(
        cursor.with_current(|_| called.set(true)).expect("access"),
        None
    );
    assert_eq!(cursor.take_owned().expect("take"), None);
    assert!(!called.get());
}

#[test]
fn unkeyed_writer_accepts_unsized_records() {
    let record = TestRecord([b'A']);
    let record: &TestRecord<[u8]> = &record;
    let codec = DryIceCodec::new();
    let mut bytes = Vec::new();
    let mut writer = <_ as EncodeRun<TestRecord<[u8]>>>::writer(&codec, &mut bytes);
    writer.write(record).expect("write");
    CodecWriter::<TestRecord<[u8]>>::finish(writer).expect("finish");

    let mut cursor = codec.cursor(bytes.as_slice()).expect("open");
    assert!(cursor.advance().expect("advance"));
    let visited = cursor
        .with_current(|decoded| {
            assert_eq!(decoded.name(), b"read");
            assert_eq!(decoded.sequence(), b"A");
            assert_eq!(decoded.quality(), b"!");
        })
        .expect("access");
    assert_eq!(visited, Some(()));
    assert_eq!(
        cursor.take_owned().expect("take"),
        Some(SeqRecord::new(b"read", b"A", b"!"))
    );
    assert!(!cursor.advance().expect("EOF"));
}

#[test]
fn keyed_writer_accepts_unsized_records_through_both_cursors() {
    let record = TestRecord([b'A']);
    let record: &TestRecord<[u8]> = &record;
    let codec = DryIceCodec::new().with_illumina_key();
    let entry = spillover::key::Keyed::derive(record, &crate::sort::ILLUMINA_ORDER);
    let mut bytes = Vec::new();
    let mut writer = <_ as EncodeKeyedRun<TestRecord<[u8]>>>::keyed_writer(&codec, &mut bytes);
    writer.write_keyed(entry.borrowed()).expect("write");
    KeyedCodecWriter::<TestRecord<[u8]>, _>::finish(writer).expect("finish");

    let mut keyed_cursor = codec.keyed_cursor(bytes.as_slice()).expect("open keyed");
    let mut ordinary_cursor = codec.cursor(bytes.as_slice()).expect("open ordinary");
    for cursor in [&mut keyed_cursor, &mut ordinary_cursor] {
        assert!(cursor.advance().expect("advance"));
        assert_eq!(
            cursor.current_key().expect("key").as_ref(),
            Some(entry.stored_key())
        );
        let visited = cursor
            .with_current(|decoded| {
                assert_eq!(decoded.name(), b"read");
                assert_eq!(decoded.sequence(), b"A");
                assert_eq!(decoded.quality(), b"!");
            })
            .expect("access");
        assert_eq!(visited, Some(()));
        assert_eq!(
            cursor.take_owned().expect("take"),
            Some(SeqRecord::new(b"read", b"A", b"!"))
        );
        assert!(!cursor.advance().expect("EOF"));
    }
}

#[test]
fn unkeyed_path_round_trips_records() {
    let codec = DryIceCodec::new();
    let records = test_records();

    let mut buf = Vec::new();
    let mut writer = <DryIceCodec as EncodeRun<SeqRecord>>::writer(&codec, &mut buf);
    for rec in &records {
        writer.write(rec).expect("write should succeed");
    }
    writer.finish().expect("finish should succeed");

    let source = Cursor::new(&buf);
    let mut reader = codec.cursor(source).expect("cursor should open");
    let mut recovered = Vec::new();
    while reader.advance().expect("advance should succeed") {
        reader
            .with_current(|record| {
                let view = SeqRecordView::new(record.name(), record.sequence(), record.quality());
                assert_eq!(
                    view,
                    records[recovered.len()].as_view(),
                    "current view should borrow the positioned record"
                );
            })
            .expect("with_current should succeed")
            .expect("current record should be available");
        let record = reader
            .take_owned()
            .expect("take_owned should succeed")
            .expect("current record should be available");
        recovered.push(record);
    }

    assert_eq!(recovered, records);
}

#[test]
fn unkeyed_path_writes_record_views() {
    let codec = DryIceCodec::new();
    let records = test_records();

    let mut buf = Vec::new();
    let mut writer = <DryIceCodec as EncodeRun<SeqRecordView<'_>>>::writer(&codec, &mut buf);
    for rec in &records {
        writer.write(&rec.as_view()).expect("write should succeed");
    }
    writer.finish().expect("finish should succeed");

    let source = Cursor::new(&buf);
    let mut reader = codec.cursor(source).expect("cursor should open");
    let mut recovered = Vec::new();
    while reader.advance().expect("advance should succeed") {
        let record = reader
            .take_owned()
            .expect("take_owned should succeed")
            .expect("current record should be available");
        recovered.push(record);
    }

    assert_eq!(recovered, records);
}

#[test]
fn keyed_path_round_trips_records_and_keys() {
    let codec: KeyedDryIceCodec<PackedSequenceKey<2>> = DryIceCodec::new().with_record_key();
    let records = test_records();
    let keys: Vec<_> = records
        .iter()
        .map(|r| PackedSequenceKey::<2>::from_sequence(r.sequence()))
        .collect();

    let mut buf = Vec::new();
    let mut writer =
        <KeyedDryIceCodec<PackedSequenceKey<2>> as EncodeKeyedRun<SeqRecord>>::keyed_writer(
            &codec, &mut buf,
        );
    for rec in &records {
        let entry = spillover::key::Keyed::derive(rec, &crate::sort::SequenceOrder::<2>);
        writer
            .write_keyed(entry.borrowed())
            .expect("write_keyed should succeed");
    }
    writer.finish().expect("finish should succeed");

    let source = Cursor::new(&buf);
    let mut reader = codec.keyed_cursor(source).expect("cursor should open");
    let mut recovered_keys = Vec::new();
    let mut recovered_records = Vec::new();
    while reader.advance().expect("advance should succeed") {
        recovered_keys.push(
            reader
                .current_key()
                .expect("current_key should succeed")
                .expect("key exists"),
        );
        let record = reader
            .take_owned()
            .expect("take_owned should succeed")
            .expect("current record should be available");
        recovered_records.push(record);
    }

    assert_eq!(recovered_records, records);
    assert_eq!(recovered_keys, keys);
}

#[test]
fn keyed_path_writes_record_views() {
    let codec: KeyedDryIceCodec<PackedSequenceKey<2>> = DryIceCodec::new().with_record_key();
    let records = test_records();

    let mut buf = Vec::new();
    let mut writer = <KeyedDryIceCodec<PackedSequenceKey<2>> as EncodeKeyedRun<
        SeqRecordView<'_>,
    >>::keyed_writer(&codec, &mut buf);
    for rec in &records {
        let view = rec.as_view();
        let entry = spillover::key::Keyed::derive(&view, &crate::sort::SequenceOrder::<2>);
        writer
            .write_keyed(entry.borrowed())
            .expect("write_keyed should succeed");
    }
    writer.finish().expect("finish should succeed");

    let source = Cursor::new(&buf);
    let mut reader = codec.keyed_cursor(source).expect("cursor should open");
    let mut recovered_records = Vec::new();
    while reader.advance().expect("advance should succeed") {
        let record = reader
            .take_owned()
            .expect("take_owned should succeed")
            .expect("current record should be available");
        recovered_records.push(record);
    }

    assert_eq!(recovered_records, records);
}

#[test]
fn order_derives_keys_from_record_views() {
    let record = SeqRecord::new(b"r1", b"ACGT", b"!!!!");

    let owned = spillover::key::Keyed::derive(&record, &crate::sort::SequenceOrder::<2>);
    let view = record.as_view();
    let borrowed = spillover::key::Keyed::derive(&view, &crate::sort::SequenceOrder::<2>);

    assert_eq!(
        *owned.stored_key(),
        PackedSequenceKey::<2>::from_sequence(b"ACGT")
    );
    assert_eq!(borrowed.stored_key(), owned.stored_key());
}

#[test]
fn empty_file_reads_nothing() {
    let codec = DryIceCodec::new();

    let mut buf = Vec::new();
    let writer = <DryIceCodec as EncodeRun<SeqRecord>>::writer(&codec, &mut buf);
    writer.finish().expect("finish empty should succeed");

    let source = Cursor::new(&buf);
    let mut reader = codec.cursor(source).expect("cursor should open");
    assert!(
        !reader.advance().expect("advance should succeed"),
        "empty file should yield no records"
    );
}

#[test]
fn codec_is_copy() {
    fn assert_copy<T: Copy>() {}
    assert_copy::<DryIceCodec>();
}

#[test]
fn keyed_codec_is_copy() {
    fn assert_copy<T: Copy>() {}
    assert_copy::<KeyedDryIceCodec<PackedSequenceKey<2>>>();
}

#[test]
fn codec_builder_turbofish_free() {
    let _codec = DryIceCodec::new()
        .two_bit_exact()
        .binned_quality()
        .split_names()
        .with_block_records(2048);
}

#[test]
fn keyed_codec_turbofish_free() {
    let _codec = DryIceCodec::new()
        .two_bit_exact()
        .binned_quality()
        .split_names()
        .with_illumina_key();
}

#[test]
fn keyed_codec_with_compact_codecs() {
    let codec = DryIceCodec::new()
        .two_bit_exact()
        .binned_quality()
        .split_names()
        .with_illumina_key();

    let records = test_records();
    let mut buf = Vec::new();
    let mut writer = <KeyedDryIceCodec<PackedSequenceKey<38>, _, _, _> as EncodeKeyedRun<
        SeqRecord,
    >>::keyed_writer(&codec, &mut buf);
    for rec in &records {
        let entry = spillover::key::Keyed::derive(rec, &crate::sort::ILLUMINA_ORDER);
        writer
            .write_keyed(entry.borrowed())
            .expect("write_keyed should succeed");
    }
    writer.finish().expect("finish should succeed");

    let source = Cursor::new(&buf);
    let mut reader = codec.keyed_cursor(source).expect("cursor should open");
    let mut count = 0;
    while reader.advance().expect("advance") {
        let _key = reader.current_key().expect("current_key");
        let _record = reader
            .take_owned()
            .expect("take_owned should succeed")
            .expect("current record should be available");
        count += 1;
    }
    assert_eq!(count, records.len());
}

#[test]
fn settings_survive_field_and_key_transitions() {
    let codec = DryIceCodec::new()
        .compression(Compression::Lz4)
        .with_block_bytes(1024)
        .with_max_block_bytes(8192);
    let expected = codec.settings;
    let codec = codec.two_bit_exact().binned_quality().split_names();
    assert_eq!(codec.settings, expected);
    let keyed = codec.with_illumina_key();
    assert_eq!(keyed.settings, expected);
    assert_eq!(
        DryIceCodec::new()
            .compression(Compression::Lz4)
            .with_block_bytes(1024)
            .with_max_block_bytes(8192)
            .fasta()
            .settings,
        expected
    );
    assert_eq!(
        codec.with_block_records(3).settings.block_size,
        BlockSizePolicy::TargetRecords(3)
    );
}

#[test]
fn configured_reader_ceiling_is_enforced() {
    let codec = DryIceCodec::new();
    let mut bytes = Vec::new();
    let mut writer = <_ as EncodeRun<SeqRecord>>::writer(&codec, &mut bytes);
    writer
        .write(&SeqRecord::new(b"r", b"AC", b"!!"))
        .expect("migration fixture must succeed");
    writer.finish().expect("migration fixture must succeed");
    let mut reader = codec
        .with_max_block_bytes(1)
        .cursor(bytes.as_slice())
        .expect("migration fixture must succeed");
    assert!(matches!(
        reader.advance(),
        Err(DryIceError::BlockLimitExceeded { .. })
    ));
}
