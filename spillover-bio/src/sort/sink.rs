use dryice::{DryIceWriter, NameCodec, QualityCodec, SequenceCodec};

use crate::record::{QualityPart, dryice_view};

/// Destination for sequence records produced by a sorted stream.
///
/// Use Core's `output.items().try_for_each(...)` to deliver borrowed records.
/// For writers with an inherent `write_record` method, such as [`DryIceWriter`],
/// call `SeqRecordSink::write_record(&mut writer, record)` to select this adapter.
pub trait SeqRecordSink {
    /// Error returned when the destination fails to write a record.
    type Error: std::error::Error + Send + Sync + 'static;

    /// Write one sequence record to the destination.
    ///
    /// # Errors
    ///
    /// Returns an error if the destination rejects the record or fails while
    /// writing it.
    fn write_record<R: QualityPart + ?Sized>(&mut self, record: &R) -> Result<(), Self::Error>;
}

impl<W, S, Q, N> SeqRecordSink for DryIceWriter<W, S, Q, N, dryice::NoRecordKey>
where
    W: std::io::Write,
    S: SequenceCodec,
    Q: QualityCodec,
    N: NameCodec,
{
    type Error = dryice::DryIceError;

    fn write_record<R: QualityPart + ?Sized>(&mut self, record: &R) -> Result<(), Self::Error> {
        let view = dryice_view(record)?;
        self.write_record(view)
    }
}
