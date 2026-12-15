//! Compatibility at Bio's `DryIce` conversion, writer, and output boundaries.

use std::{
    cell::Cell,
    io::{self, Write},
};

use dryice::{
    DryIceError, DryIceWriter, OmittedQualityCodec, OmittedSequenceCodec, QualityCodec,
    RawAsciiCodec, RawNameCodec, RawQualityCodec, WithQuality,
};
use spillover::{
    FanIn, MergeConfig,
    codec::{
        Codec, CodecCursor, CodecWriter, EncodeKeyedRun, EncodeRun, KeyedCodecCursor,
        KeyedCodecWriter, TakeOwned,
    },
    key::Keyed,
};
use spillover_bio::{
    Builder, DryIceCodec, HasQuality, QualityPart, SeqRecord, SeqRecordArena, SeqRecordParts,
    SeqRecordSink, Unchecked,
    radix::RadixThenRefine,
    sort::{ILLUMINA_ORDER, LONG_READ_ORDER, Reverse},
};

#[test]
fn run_writers_preserve_mismatched_length_rejection() {
    for (sequence, quality) in [
        (b"AC".as_slice(), b"!".as_slice()),
        (b"A".as_slice(), b"!!".as_slice()),
        (b"AC".as_slice(), b"".as_slice()),
    ] {
        let record = SeqRecord::new(b"read", sequence, quality);
        let codec = DryIceCodec::new();
        let mut bytes = Vec::new();
        let mut writer = <_ as EncodeRun<SeqRecord>>::writer(&codec, &mut bytes);
        let result = writer.write(&record);
        assert!(matches!(
            result,
            Err(DryIceError::MismatchedSequenceAndQualityLengths {
                sequence_len,
                quality_len,
            }) if sequence_len == sequence.len() && quality_len == quality.len()
        ));

        let valid = SeqRecord::new(b"valid", b"AC", b"!!");
        writer
            .write(&valid)
            .expect("a rejected record leaves the writer usable");
        <_ as CodecWriter<SeqRecord>>::finish(writer).expect("finish after rejection");
        let mut cursor = codec.cursor(bytes.as_slice()).expect("open recovered run");
        assert!(cursor.advance().expect("accepted record"));
        assert_eq!(
            cursor.take_owned().expect("materialize"),
            Some(valid.clone())
        );
        assert!(!cursor.advance().expect("EOF after accepted record"));

        let keyed_codec = codec.with_illumina_key();
        let mut keyed_bytes = Vec::new();
        let mut writer =
            <_ as EncodeKeyedRun<SeqRecord>>::keyed_writer(&keyed_codec, &mut keyed_bytes);
        let entry = Keyed::derive(&record, &ILLUMINA_ORDER);
        let result = writer.write_keyed(entry.borrowed());
        assert!(matches!(
            result,
            Err(DryIceError::MismatchedSequenceAndQualityLengths {
                sequence_len,
                quality_len,
            }) if sequence_len == sequence.len() && quality_len == quality.len()
        ));
        let entry = Keyed::derive(&valid, &ILLUMINA_ORDER);
        writer
            .write_keyed(entry.borrowed())
            .expect("a rejected record leaves the keyed writer usable");
        <_ as KeyedCodecWriter<SeqRecord, _>>::finish(writer).expect("finish after rejection");
        let mut cursor = keyed_codec
            .cursor(keyed_bytes.as_slice())
            .expect("open recovered keyed run");
        assert!(cursor.advance().expect("accepted keyed record"));
        assert_eq!(
            cursor.current_key().expect("stored key").as_ref(),
            Some(entry.stored_key())
        );
        assert_eq!(cursor.take_owned().expect("materialize"), Some(valid));
        assert!(!cursor.advance().expect("EOF after accepted keyed record"));
    }
}

#[test]
fn malformed_native_run_cannot_expose_a_row_that_bio_cannot_rewrite() {
    let mut writer = DryIceWriter::builder()
        .inner(Vec::new())
        .build()
        .expect("valid configuration");
    let malformed = dryice::SeqRecordView::from_slices(b"read", b"AC", b"!");
    writer
        .write_record(malformed)
        .expect("native unchecked write");
    let bytes = writer.finish().expect("finish native run");
    let codec = DryIceCodec::new();
    let mut cursor = codec.cursor(bytes.as_slice()).expect("open native run");
    assert!(matches!(
        cursor.advance(),
        Err(DryIceError::MismatchedSequenceAndQualityLengths {
            sequence_len: 2,
            quality_len: 1,
        })
    ));
    assert_eq!(cursor.with_current(|_| ()).expect("access"), None);
    assert_eq!(cursor.take_owned().expect("materialize"), None);
}

#[test]
fn native_output_sink_preserves_mismatched_length_rejection() {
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
    SeqRecordSink::write_record(&mut writer, &empty).expect("matching empty fields remain valid");
    let bytes = writer.finish().expect("finish after rejection");
    let codec = DryIceCodec::new();
    let mut cursor = codec
        .cursor(bytes.as_slice())
        .expect("open recovered output");
    assert!(cursor.advance().expect("accepted empty record"));
    assert_eq!(cursor.take_owned().expect("materialize"), Some(empty));
    assert!(!cursor.advance().expect("EOF after empty record"));
}

struct RejectingQuality;

impl QualityCodec for RejectingQuality {
    type Retention = WithQuality;
    const TYPE_TAG: [u8; 16] = *b"test:qual:reject";
    const LOSSY: bool = false;
    const IS_IDENTITY: bool = true;

    fn encode_into(value: &[u8], output: &mut Vec<u8>) -> Result<(), DryIceError> {
        output.extend_from_slice(value);
        if value == b"??" {
            return Err(DryIceError::InvalidQualityInput {
                message: "sentinel rejected after append",
            });
        }
        Ok(())
    }

    fn decode_into(value: &[u8], length: usize, output: &mut Vec<u8>) -> Result<(), DryIceError> {
        RawQualityCodec::decode_into(value, length, output)
    }
}

#[test]
fn codec_rejection_rolls_back_partially_encoded_record() {
    let codec: DryIceCodec<RawAsciiCodec, RejectingQuality> = DryIceCodec::new().quality_codec();
    let codec = codec.with_block_records(3);
    let first = SeqRecord::new(b"first", b"AC", b"!!");
    let rejected = SeqRecord::new(b"rejected", b"GG", b"??");
    let last = SeqRecord::new(b"last", b"T", b"I");
    let mut bytes = Vec::new();
    let mut writer = <_ as EncodeRun<SeqRecord>>::writer(&codec, &mut bytes);
    writer.write(&first).expect("buffer first record");
    assert!(matches!(
        writer.write(&rejected),
        Err(DryIceError::InvalidQualityInput {
            message: "sentinel rejected after append",
        })
    ));
    writer
        .write(&last)
        .expect("writer remains usable after codec rejection");
    <_ as CodecWriter<SeqRecord>>::finish(writer).expect("finish recovered block");

    let mut cursor = codec
        .cursor(bytes.as_slice())
        .expect("open recovered block");
    for expected in [first, last] {
        assert!(cursor.advance().expect("accepted record"));
        assert_eq!(cursor.take_owned().expect("materialize"), Some(expected));
    }
    assert!(!cursor.advance().expect("EOF after accepted records"));
}

fn encode_records(codec: DryIceCodec, records: &[SeqRecord]) -> Result<Vec<u8>, DryIceError> {
    let mut bytes = Vec::new();
    let mut writer = <_ as EncodeRun<SeqRecord>>::writer(&codec, &mut bytes);
    for record in records {
        writer.write(record)?;
    }
    <_ as CodecWriter<SeqRecord>>::finish(writer)?;
    Ok(bytes)
}

#[test]
fn zero_block_target_still_writes_one_record_blocks() {
    let records = [
        SeqRecord::new(b"", b"", b""),
        SeqRecord::new(b"read", b"aCgT", b"!#5I"),
    ];
    let zero = DryIceCodec::new().with_block_records(0);
    let one = DryIceCodec::new().with_block_records(1);
    let bytes = encode_records(zero, &records).expect("zero target remains supported");
    let expected = encode_records(one, &records).expect("one-record blocks");
    assert_eq!(bytes, expected);
    let mut cursor = zero.cursor(bytes.as_slice()).expect("open the run");
    for record in records {
        assert!(cursor.advance().expect("advance"));
        assert_eq!(cursor.take_owned().expect("materialize"), Some(record));
    }
    assert!(!cursor.advance().expect("EOF"));
    encode_records(zero, &[]).expect("zero target also permits an empty run");
}

#[test]
fn keyed_zero_block_target_still_writes_one_record_blocks() {
    let record = SeqRecord::new(b"read", b"AC", b"!!");
    let entry = Keyed::derive(&record, &ILLUMINA_ORDER);
    let mut outputs = Vec::new();
    for target in [0, 1] {
        let codec = DryIceCodec::new()
            .with_illumina_key()
            .with_block_records(target);
        let mut bytes = Vec::new();
        let mut writer = <_ as EncodeKeyedRun<SeqRecord>>::keyed_writer(&codec, &mut bytes);
        writer
            .write_keyed(entry.borrowed())
            .expect("write keyed record");
        <_ as KeyedCodecWriter<SeqRecord, _>>::finish(writer).expect("finish keyed run");
        outputs.push(bytes);
    }
    assert_eq!(outputs[0], outputs[1]);
}

#[derive(Default)]
struct CountedFields {
    calls: [Cell<usize>; 3],
}

impl SeqRecordParts for CountedFields {
    fn name(&self) -> &[u8] {
        let count = self.calls[0].get().saturating_add(1);
        self.calls[0].set(count);
        b"full header"
    }

    fn sequence(&self) -> &[u8] {
        let count = self.calls[1].get().saturating_add(1);
        self.calls[1].set(count);
        b"aC"
    }
}

impl QualityPart for CountedFields {
    fn quality(&self) -> &[u8] {
        let count = self.calls[2].get().saturating_add(1);
        self.calls[2].set(count);
        b"!I"
    }
}

#[test]
fn run_writer_captures_and_writes_each_field_once() {
    let record = CountedFields::default();
    let codec = DryIceCodec::new();
    let mut bytes = Vec::new();
    let mut writer = <_ as EncodeRun<CountedFields>>::writer(&codec, &mut bytes);
    writer.write(&record).expect("write captured fields");
    <_ as CodecWriter<CountedFields>>::finish(writer).expect("finish captured fields");
    assert_eq!(record.calls.map(|count| count.get()), [1, 1, 1]);
    let mut cursor = codec.cursor(bytes.as_slice()).expect("open run");
    assert!(cursor.advance().expect("advance"));
    let output = cursor.take_owned().expect("materialize");
    let expected = SeqRecord::new(b"full header", b"aC", b"!I");
    assert_eq!(output, Some(expected));
    assert!(!cursor.advance().expect("EOF"));
}

#[test]
fn omitted_sequence_rejects_nonempty_input_at_write() {
    let codec: DryIceCodec<OmittedSequenceCodec> = DryIceCodec::new().sequence_codec();
    let mut writer = <_ as EncodeRun<SeqRecord>>::writer(&codec, Vec::new());
    let record = SeqRecord::new(b"read", b"A", b"!");

    let result = writer.write(&record);
    assert!(matches!(
        result,
        Err(DryIceError::InvalidSequenceInput { .. })
    ));
}

struct InvalidQuality;

impl QualityCodec for InvalidQuality {
    type Retention = WithQuality;
    const TYPE_TAG: [u8; 16] = OmittedQualityCodec::TYPE_TAG;
    const LOSSY: bool = false;
    const IS_IDENTITY: bool = true;

    fn encode_into(value: &[u8], output: &mut Vec<u8>) -> Result<(), DryIceError> {
        RawQualityCodec::encode_into(value, output)
    }

    fn decode_into(value: &[u8], length: usize, output: &mut Vec<u8>) -> Result<(), DryIceError> {
        RawQualityCodec::decode_into(value, length, output)
    }
}

#[test]
fn construction_failure_reaches_write_and_empty_finish() {
    let codec: DryIceCodec<RawAsciiCodec, InvalidQuality> = DryIceCodec::new().quality_codec();
    let writer = <_ as EncodeRun<SeqRecord>>::writer(&codec, Vec::new());
    let result = <_ as CodecWriter<SeqRecord>>::finish(writer);
    assert!(matches!(
        result,
        Err(DryIceError::InvalidWriterConfiguration(_))
    ));

    let record = SeqRecord::new(b"read", b"AC", b"!!");
    let mut writer = <_ as EncodeRun<SeqRecord>>::writer(&codec, Vec::new());
    assert!(matches!(
        writer.write(&record),
        Err(DryIceError::InvalidWriterConfiguration(_))
    ));
    assert!(matches!(
        writer.write(&record),
        Err(DryIceError::OperationFailed)
    ));
    assert!(matches!(
        <_ as CodecWriter<SeqRecord>>::finish(writer),
        Err(DryIceError::OperationFailed)
    ));

    let keyed = codec.with_illumina_key();
    let writer = <_ as EncodeKeyedRun<SeqRecord>>::keyed_writer(&keyed, Vec::new());
    let result = <_ as KeyedCodecWriter<SeqRecord, _>>::finish(writer);
    assert!(matches!(
        result,
        Err(DryIceError::InvalidWriterConfiguration(_))
    ));
    let mut writer = <_ as EncodeKeyedRun<SeqRecord>>::keyed_writer(&keyed, Vec::new());
    let entry = Keyed::derive(&record, &ILLUMINA_ORDER);
    assert!(matches!(
        writer.write_keyed(entry.borrowed()),
        Err(DryIceError::InvalidWriterConfiguration(_))
    ));
    assert!(matches!(
        <_ as KeyedCodecWriter<SeqRecord, _>>::finish(writer),
        Err(DryIceError::OperationFailed)
    ));
}

struct Unwritable;

impl Write for Unwritable {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> {
        Err(io::Error::other("output unavailable"))
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn io_failure_cannot_be_finished_as_success() {
    let codec = DryIceCodec::new();
    let writer = <_ as EncodeRun<SeqRecord>>::writer(&codec, Unwritable);
    assert!(matches!(
        <_ as CodecWriter<SeqRecord>>::finish(writer),
        Err(DryIceError::Io(_))
    ));

    let mut writer = <_ as EncodeRun<SeqRecord>>::writer(&codec, Unwritable);
    let record = SeqRecord::new(b"read", b"AC", b"!!");
    assert!(matches!(writer.write(&record), Err(DryIceError::Io(_))));
    assert!(matches!(
        writer.write(&record),
        Err(DryIceError::OperationFailed)
    ));
    assert!(matches!(
        <_ as CodecWriter<SeqRecord>>::finish(writer),
        Err(DryIceError::OperationFailed)
    ));
}

struct Reversible;

impl QualityCodec for Reversible {
    type Retention = WithQuality;
    const TYPE_TAG: [u8; 16] = *b"test:xor:qual:01";
    const LOSSY: bool = false;

    fn encode_into(value: &[u8], output: &mut Vec<u8>) -> Result<(), DryIceError> {
        output.extend(value.iter().map(|byte| byte ^ 0x7f));
        Ok(())
    }

    fn decode_into(value: &[u8], _: usize, output: &mut Vec<u8>) -> Result<(), DryIceError> {
        output.extend(value.iter().map(|byte| byte ^ 0x7f));
        Ok(())
    }
}

type Retained<T> = DryIceCodec<RawAsciiCodec, Reversible, RawNameCodec, T>;

#[test]
fn reversible_quality_order_survives_owned_and_arena_merges() {
    let checked: Retained<HasQuality> = DryIceCodec::new().checked_fastq().quality_codec();
    let raw: Retained<Unchecked> = DryIceCodec::new().quality_codec();
    let mut arena = SeqRecordArena::new();
    let mut config = MergeConfig::default();
    config.max_fan_in = FanIn::new(2).expect("fan in");
    let order = ILLUMINA_ORDER.then_by_quality();
    let descending = Reverse(order.unkeyed());

    for limit in [1, 96, 512] {
        let mut packed = Builder::new()
            .codec(checked)
            .sort_by(order)
            .chunk_sort(RadixThenRefine)
            .merge_config(config.clone())
            .max_buffer_items(limit)
            .arena(&mut arena)
            .build();
        let mut exact = Builder::new()
            .codec(raw)
            .sort_by_unkeyed(descending)
            .merge_config(config.clone())
            .max_buffer_items(limit)
            .build();

        let mut expected = Vec::new();
        for score in [b'I', b'!', b'J', b'#'].into_iter().cycle().take(288) {
            let row = SeqRecord::new(b"row", b"A", [score]);
            packed.push(&row).expect("admit");
            exact.push(row).expect("push");
            expected.push(score);
        }
        expected.sort_unstable();

        let mut scores = Vec::new();
        packed
            .finish()
            .expect("merge")
            .items()
            .try_for_each(|row| {
                scores.extend_from_slice(row.quality());
                Ok::<(), std::convert::Infallible>(())
            })
            .expect("visit");
        assert_eq!(scores, expected);

        expected.reverse();
        let decoded = exact
            .finish()
            .expect("merge")
            .collect::<Result<Vec<_>, _>>()
            .expect("read");
        let reverse: Vec<_> = decoded
            .iter()
            .flat_map(QualityPart::quality)
            .copied()
            .collect();
        assert_eq!(reverse, expected);
    }
}

#[test]
fn reversible_quality_is_width_independent() {
    let codec: Retained<HasQuality> = DryIceCodec::new().checked_fastq().quality_codec();
    let mut arena = SeqRecordArena::new();
    let order = LONG_READ_ORDER.then_by_quality();
    let _packed = Builder::new()
        .sort_by(order)
        .chunk_sort(RadixThenRefine)
        .codec(codec)
        .measured_budget(1 << 20)
        .build();
    let _exact = Builder::new()
        .sort_by_unkeyed(order.unkeyed())
        .arena(&mut arena)
        .codec(codec)
        .measured_budget(1 << 20)
        .build();
}
