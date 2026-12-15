use std::{io::Write, marker::PhantomData};

use dryice::{
    BlockSizePolicy, DryIceError, DryIceWriter, NameCodec, QualityCodec, RecordKey, SequenceCodec,
};
use spillover::codec::{CodecWriter, EncodeKeyedRun, EncodeRun, KeyedCodecWriter};

use super::{
    DryIceCodec, KeyedDryIceCodec,
    retention::{Input, RunState},
};
use crate::record::Unchecked;

/// Dryice writer implementing Core's ordinary or keyed writing capability.
///
/// Construction errors are reported by the first write or by finishing an
/// empty run. Input lengths are checked before native writing; rejection leaves
/// the native writer untouched. Once called, the native writer controls recovery
/// from I/O and encoding failures.
pub struct WriterAdapter<W, S: SequenceCodec, Q: QualityCodec, N: NameCodec, K, T = Unchecked>(
    Result<DryIceWriter<W, S, Q, N, K>, DryIceError>,
    PhantomData<fn() -> T>,
);

impl<W: Write, S: SequenceCodec, Q: QualityCodec, N: NameCodec, K, T>
    WriterAdapter<W, S, Q, N, K, T>
{
    fn write_with(
        &mut self,
        write: impl FnOnce(&mut DryIceWriter<W, S, Q, N, K>) -> Result<(), DryIceError>,
    ) -> Result<(), DryIceError> {
        match &mut self.0 {
            Ok(writer) => write(writer),
            Err(error) => Err(std::mem::replace(error, DryIceError::OperationFailed)),
        }
    }

    pub(super) fn finish(self) -> Result<(), DryIceError> {
        self.0?.finish().map(|_| ())
    }
}

impl<
    W: Write,
    S: SequenceCodec,
    Q: QualityCodec<Retention = T::Retention>,
    N: NameCodec,
    K: RecordKey,
    T: RunState,
> WriterAdapter<W, S, Q, N, K, T>
{
    pub(super) fn write_record_with_key<R>(&mut self, item: &R, key: &K) -> Result<(), DryIceError>
    where
        R: ?Sized + Input<T>,
    {
        self.write_with(|writer| {
            let view = item.run_view()?;
            writer.write_record_with_key(view, key)
        })
    }
}

impl<
    W: Write,
    S: SequenceCodec,
    Q: QualityCodec<Retention = T::Retention>,
    N: NameCodec,
    R,
    T: RunState,
> CodecWriter<R> for WriterAdapter<W, S, Q, N, dryice::NoRecordKey, T>
where
    R: ?Sized + Input<T>,
{
    type Error = DryIceError;

    fn write(&mut self, item: &R) -> Result<(), DryIceError> {
        self.write_with(|writer| {
            let view = item.run_view()?;
            writer.write_record(view)
        })
    }

    fn finish(self) -> Result<(), DryIceError> {
        Self::finish(self)
    }
}

impl<
    W: Write,
    S: SequenceCodec,
    Q: QualityCodec<Retention = T::Retention>,
    N: NameCodec,
    K: RecordKey,
    R,
    T: RunState,
> KeyedCodecWriter<R, K> for WriterAdapter<W, S, Q, N, K, T>
where
    R: ?Sized + Input<T>,
{
    type Error = DryIceError;

    fn write_keyed(&mut self, record: spillover::key::Keyed<&R, &K>) -> Result<(), DryIceError> {
        let item = *record.item();
        let key = *record.stored_key();
        self.write_record_with_key(item, key)
    }

    fn finish(self) -> Result<(), DryIceError> {
        Self::finish(self)
    }
}

impl<R, S: SequenceCodec, Q: QualityCodec<Retention = T::Retention>, N: NameCodec, T: RunState>
    EncodeRun<R> for DryIceCodec<S, Q, N, T>
where
    R: ?Sized + Input<T>,
{
    type Writer<W: Write> = WriterAdapter<W, S, Q, N, dryice::NoRecordKey, T>;

    fn writer<W: Write>(&self, dest: W) -> Self::Writer<W> {
        let builder = DryIceWriter::builder()
            .inner(dest)
            .sequence_codec::<S>()
            .quality_codec::<Q>()
            .name_codec::<N>();
        let builder = builder
            .compression(self.settings.compression)
            .max_block_bytes(self.settings.max_block_bytes);
        let configured = match self.settings.block_size {
            BlockSizePolicy::TargetRecords(records) => builder.target_block_records(records),
            BlockSizePolicy::TargetBytes(bytes) => builder.target_block_bytes(bytes),
        };
        WriterAdapter(configured.build(), PhantomData)
    }
}

impl<
    R,
    K: RecordKey + Clone,
    S: SequenceCodec,
    Q: QualityCodec<Retention = T::Retention>,
    N: NameCodec,
    T: RunState,
> EncodeKeyedRun<R> for KeyedDryIceCodec<K, S, Q, N, T>
where
    R: ?Sized + Input<T>,
{
    type KeyedWriter<W: Write> = WriterAdapter<W, S, Q, N, K, T>;

    fn keyed_writer<W: Write>(&self, dest: W) -> Self::KeyedWriter<W> {
        let builder = DryIceWriter::builder()
            .inner(dest)
            .sequence_codec::<S>()
            .quality_codec::<Q>()
            .name_codec::<N>()
            .record_key::<K>();
        let builder = builder
            .compression(self.settings.compression)
            .max_block_bytes(self.settings.max_block_bytes);
        let configured = match self.settings.block_size {
            BlockSizePolicy::TargetRecords(records) => builder.target_block_records(records),
            BlockSizePolicy::TargetBytes(bytes) => builder.target_block_bytes(bytes),
        };
        WriterAdapter(configured.build(), PhantomData)
    }
}

#[cfg(all(test, feature = "zstd"))]
mod tests {
    use super::*;
    use crate::{SeqRecord, codec::Compression};

    #[test]
    fn runtime_settings_reach_both_native_writers() {
        let raw = DryIceCodec::new();
        assert_eq!(raw.settings.compression, Compression::None);
        let codec = raw
            .compressed()
            .with_block_bytes(128)
            .with_max_block_bytes(4096);
        let writer = <_ as EncodeRun<SeqRecord>>::writer(&codec, Vec::new());
        let options = writer.0.as_ref().expect("valid config").options();
        assert_eq!(options.compression, Compression::Zstd);
        assert_eq!(options.layout.block_size, BlockSizePolicy::TargetBytes(128));
        assert_eq!(options.max_block_bytes, 4096);
        let mut compressed_header = Vec::new();
        let keyed = codec.with_illumina_key();
        let writer = <_ as EncodeKeyedRun<SeqRecord>>::keyed_writer(&keyed, &mut compressed_header);
        writer.finish().expect("compressed keyed header");
        let mut raw_header = Vec::new();
        let keyed = raw.with_illumina_key();
        let writer = <_ as EncodeKeyedRun<SeqRecord>>::keyed_writer(&keyed, &mut raw_header);
        writer.finish().expect("raw keyed header");
        assert_ne!(compressed_header, raw_header);
    }
}
