use std::io::Read;

use dryice::{
    DryIceError, DryIceReader, NameCodec, QualityCodec, RecordKey, SequenceCodec, WithQuality,
    WithoutQuality,
};
use spillover::codec::{Codec, CodecCursor, KeyedCodec, KeyedCodecCursor, TakeOwned};

use super::{
    DryIceCodec, KeyedDryIceCodec,
    retention::{Input, Materialize, RunState},
};
use crate::record::{
    HasQuality, NoQuality, QualityPart, SeqRecord, SeqRecordParts, Unchecked, dryice_view,
};

// Advancing the physical reader invalidates its view, even between mates.
// Refill the slot left by the last borrowed visit, unless it was moved out.
pub(super) fn read_mate<C>(
    cursor: &mut C,
    previous: Option<SeqRecord>,
) -> Result<Option<SeqRecord>, DryIceError>
where
    C: CodecCursor<Error = DryIceError>,
    C::Record: QualityPart,
{
    cursor.with_current(|read| SeqRecord::refill(previous, read))
}

/// Read-only access to the current record in native dryice decoding storage.
///
/// Cursors lend this facade through [`CodecCursor::with_current`]. It exposes
/// record data through [`SeqRecordParts`], without exposing cursor control.
/// The native reader is retained here once per cursor, not copied per record.
pub struct DecodedRecord<R, S: SequenceCodec, Q: QualityCodec, N: NameCodec, K> {
    reader: DryIceReader<R, S, Q, N, K>,
}

impl<R: Read, S: SequenceCodec, Q: QualityCodec, N: NameCodec, K> SeqRecordParts
    for DecodedRecord<R, S, Q, N, K>
{
    fn name(&self) -> &[u8] {
        self.reader.name()
    }

    fn sequence(&self) -> &[u8] {
        self.reader.sequence()
    }
}

impl<R: Read, S: SequenceCodec, Q: QualityCodec<Retention = WithQuality>, N: NameCodec, K>
    QualityPart for DecodedRecord<R, S, Q, N, K>
{
    fn quality(&self) -> &[u8] {
        self.reader.quality()
    }
}

impl<R: Read, S: SequenceCodec, Q: QualityCodec<Retention = WithQuality>, N: NameCodec, K>
    Input<HasQuality> for DecodedRecord<R, S, Q, N, K>
{
    fn run_view(&self) -> Result<dryice::SeqRecordView<'_, WithQuality>, DryIceError> {
        dryice_view(self)
    }
}

impl<R: Read, S: SequenceCodec, Q: QualityCodec<Retention = WithoutQuality>, N: NameCodec, K>
    Input<NoQuality> for DecodedRecord<R, S, Q, N, K>
{
    fn run_view(&self) -> Result<dryice::SeqRecordView<'_, WithoutQuality>, DryIceError> {
        Ok(self.reader.view())
    }
}

impl<R: Read, S: SequenceCodec, Q: QualityCodec<Retention = WithoutQuality>, N: NameCodec, K>
    Materialize<NoQuality> for DecodedRecord<R, S, Q, N, K>
{
    fn materialize(&self) -> SeqRecord<NoQuality> {
        SeqRecord::from_fasta_fields(self.name(), self.sequence())
    }
}

/// Dryice cursor with borrowed record access and optional owned output.
pub struct ReaderAdapter<R, S: SequenceCodec, Q: QualityCodec, N: NameCodec, K, T = Unchecked> {
    record: DecodedRecord<R, S, Q, N, K>,
    positioned: bool,
    state: T,
}

impl<R: Read, S: SequenceCodec, Q: QualityCodec, N: NameCodec, K, T: Default>
    ReaderAdapter<R, S, Q, N, K, T>
{
    fn open(
        source: R,
        open_reader: impl FnOnce(R) -> Result<DryIceReader<R, S, Q, N, K>, DryIceError>,
    ) -> Result<Self, DryIceError> {
        let reader = open_reader(source)?;
        let record = DecodedRecord { reader };
        Ok(Self {
            record,
            positioned: false,
            state: Default::default(),
        })
    }
}

impl<
    R: Read,
    S: SequenceCodec,
    Q: QualityCodec<Retention = T::Retention>,
    N: NameCodec,
    K,
    T: RunState,
> CodecCursor for ReaderAdapter<R, S, Q, N, K, T>
{
    type Record = DecodedRecord<R, S, Q, N, K>;
    type Error = DryIceError;

    fn advance(&mut self) -> Result<bool, DryIceError> {
        self.positioned = false;
        if !self.record.reader.next_record()? {
            return Ok(false);
        }
        self.state.check_read(self.record.reader.view())?;
        self.positioned = true;
        Ok(true)
    }

    fn with_current<Output>(
        &mut self,
        visit: impl FnOnce(&Self::Record) -> Output,
    ) -> Result<Option<Output>, DryIceError> {
        Ok(self.positioned.then(|| visit(&self.record)))
    }
}

impl<
    R: Read,
    S: SequenceCodec,
    Q: QualityCodec<Retention = T::Retention>,
    N: NameCodec,
    K,
    T: RunState,
> TakeOwned for ReaderAdapter<R, S, Q, N, K, T>
where
    DecodedRecord<R, S, Q, N, K>: Materialize<T>,
{
    type Owned = SeqRecord<T>;

    fn take_owned(&mut self) -> Result<Option<Self::Owned>, DryIceError> {
        self.with_current(Materialize::materialize)
    }
}

impl<
    R: Read,
    S: SequenceCodec,
    Q: QualityCodec<Retention = T::Retention>,
    N: NameCodec,
    K: RecordKey + Clone,
    T: RunState,
> KeyedCodecCursor<K> for ReaderAdapter<R, S, Q, N, K, T>
{
    fn current_key(&self) -> Result<Option<K>, DryIceError> {
        if self.positioned {
            self.record.reader.record_key().map(Some)
        } else {
            Ok(None)
        }
    }
}

impl<S: SequenceCodec, Q: QualityCodec<Retention = T::Retention>, N: NameCodec, T: RunState> Codec
    for DryIceCodec<S, Q, N, T>
{
    type Error = DryIceError;
    type Cursor<R: Read> = ReaderAdapter<R, S, Q, N, dryice::NoRecordKey, T>;

    fn cursor<R: Read>(&self, source: R) -> Result<Self::Cursor<R>, Self::Error> {
        ReaderAdapter::open(source, |source| {
            DryIceReader::builder()
                .inner(source)
                .sequence_codec::<S>()
                .quality_codec::<Q>()
                .name_codec::<N>()
                .max_block_bytes(self.settings.max_block_bytes)
                .build()
        })
    }
}

impl<
    K: RecordKey + Clone,
    S: SequenceCodec,
    Q: QualityCodec<Retention = T::Retention>,
    N: NameCodec,
    T: RunState,
> Codec for KeyedDryIceCodec<K, S, Q, N, T>
{
    type Error = DryIceError;
    type Cursor<R: Read> = ReaderAdapter<R, S, Q, N, K, T>;

    fn cursor<R: Read>(&self, source: R) -> Result<Self::Cursor<R>, Self::Error> {
        ReaderAdapter::open(source, |source| {
            DryIceReader::builder()
                .inner(source)
                .sequence_codec::<S>()
                .quality_codec::<Q>()
                .name_codec::<N>()
                .record_key::<K>()
                .max_block_bytes(self.settings.max_block_bytes)
                .build()
        })
    }
}

impl<
    K: RecordKey + Clone,
    S: SequenceCodec,
    Q: QualityCodec<Retention = T::Retention>,
    N: NameCodec,
    T: RunState,
> KeyedCodec for KeyedDryIceCodec<K, S, Q, N, T>
{
    type Key = K;
    type KeyedCursor<R: Read> = ReaderAdapter<R, S, Q, N, K, T>;

    fn keyed_cursor<R: Read>(&self, source: R) -> Result<Self::KeyedCursor<R>, Self::Error> {
        self.cursor(source)
    }
}
