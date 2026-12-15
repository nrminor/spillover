use dryice::{DryIceError, QualityPresence, WithQuality, WithoutQuality};

use crate::record::{
    HasQuality, NoQuality, QualityPart, SeqRecord, SeqRecordView, Unchecked, check_lengths,
    dryice_view,
};

/// Tie the record to its transport requirements.
pub(super) trait RunState: Default {
    type Retention: QualityPresence;

    fn check_read(
        &self,
        view: dryice::SeqRecordView<'_, Self::Retention>,
    ) -> Result<(), DryIceError> {
        view.ensure_validated()?;
        Ok(())
    }
}

impl RunState for Unchecked {
    type Retention = WithQuality;

    // Empty fields are legal here, but a decoded row must be rewritable.
    fn check_read(&self, view: dryice::SeqRecordView<'_>) -> Result<(), DryIceError> {
        check_lengths(view.sequence(), view.quality())
    }
}

impl RunState for HasQuality {
    type Retention = WithQuality;
}

impl RunState for NoQuality {
    type Retention = WithoutQuality;
}

/// Borrow the fields that this run can encode.
pub(super) trait Input<T: RunState> {
    fn run_view(&self) -> Result<dryice::SeqRecordView<'_, T::Retention>, DryIceError>;
}

impl<R: QualityPart + ?Sized> Input<Unchecked> for R {
    fn run_view(&self) -> Result<dryice::SeqRecordView<'_, WithQuality>, DryIceError> {
        dryice_view(self)
    }
}

impl Input<HasQuality> for SeqRecord<HasQuality> {
    fn run_view(&self) -> Result<dryice::SeqRecordView<'_, WithQuality>, DryIceError> {
        dryice_view(self)
    }
}

impl Input<HasQuality> for SeqRecordView<'_, HasQuality> {
    fn run_view(&self) -> Result<dryice::SeqRecordView<'_, WithQuality>, DryIceError> {
        dryice_view(self)
    }
}

impl Input<NoQuality> for SeqRecord<NoQuality> {
    fn run_view(&self) -> Result<dryice::SeqRecordView<'_, WithoutQuality>, DryIceError> {
        Ok(dryice::SeqRecordView::from_sequence(
            self.name(),
            self.sequence(),
        ))
    }
}

impl Input<NoQuality> for SeqRecordView<'_, NoQuality> {
    fn run_view(&self) -> Result<dryice::SeqRecordView<'_, WithoutQuality>, DryIceError> {
        Ok(dryice::SeqRecordView::from_sequence(
            self.name(),
            self.sequence(),
        ))
    }
}

/// Materialize a positioned record in its configured output state.
pub(super) trait Materialize<T> {
    fn materialize(&self) -> SeqRecord<T>;
}

impl<R: QualityPart> Materialize<Unchecked> for R {
    fn materialize(&self) -> SeqRecord {
        SeqRecord::from_slices(self.name(), self.sequence(), self.quality())
    }
}

impl<R: QualityPart> Materialize<HasQuality> for R {
    fn materialize(&self) -> SeqRecord<HasQuality> {
        SeqRecord::from_fastq_fields(self.name(), self.sequence(), self.quality())
    }
}
