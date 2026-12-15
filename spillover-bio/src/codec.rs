//! Dryice-backed codecs for spillover's sort engine.
//!
//! Two codec types are provided, corresponding to spillover's
//! two merge paths:
//!
//! - [`DryIceCodec`] implements [`Codec`] for the unkeyed merge path
//!   (no record keys, full record deserialization during merge).
//! - [`KeyedDryIceCodec`] implements both [`Codec`] and
//!   [`KeyedCodec`] for the keyed merge path (precomputed keys
//!   stored alongside records, key-first merge comparison with
//!   full-record fallback when keys tie).
//!
//! These base codecs are `Copy` configuration markers. Pair sorting wraps
//! them with pair framing: the adapters encode and decode both mates together.
//! Stateful writers and cursors are created by the merge engine as needed.
//!
//! Codec extensions use `DryIce` 0.5 types. Custom quality codecs declare
//! `type Retention = dryice::WithQuality` when retaining qualities. Decoded records
//! always expose [`SeqRecordParts`]; only retaining codecs expose [`QualityPart`].
//! Quality-bearing runs require equal sequence and quality lengths on both
//! write and read. Unchecked records may have two empty fields. For
//! records without quality scores, use [`DryIceCodec::fasta`].
//!
//! An encoded record must survive repeated spill and merge passes without
//! further changes to decoded fields or supplied keys. Choose codecs that
//! preserve comparisons for the selected order, including quality tiebreaks.

use std::{
    io::{Read, Write},
    marker::PhantomData,
};

pub use dryice::Compression;
use dryice::{
    BlockSizePolicy, DryIceError, DryIceReader, DryIceWriter, NameCodec, OmittedQualityCodec,
    QualityCodec, RawAsciiCodec, RawNameCodec, RawQualityCodec, RecordKey, SequenceCodec,
    WithQuality,
};
use spillover::codec::{
    Codec, CodecCursor, CodecWriter, EncodeKeyedRun, EncodeRun, KeyedCodec, KeyedCodecCursor,
    KeyedCodecWriter, TakeOwned,
};

use self::retention::{Materialize, RunState};
use crate::record::{HasQuality, NoQuality, QualityPart, SeqRecord, SeqRecordParts, Unchecked};

mod orphan;
mod pair;
pub use orphan::{OrphanPairCodec, OrphanPairCodecError};
pub use pair::{
    KeyedPairCursor, KeyedPairWriter, PairCodec, PairCodecError, PairCursor, PairWriter,
};

/// Compile-time marker for dryice codec type parameters.
/// Uses the fn pointer pattern so the params don't impose
/// Copy/Send/etc bounds on the containing struct.
type CodecMarker<S, Q, N, T> = PhantomData<fn() -> (S, Q, N, T)>;

/// Same as [`CodecMarker`], with an additional stored key type.
type KeyedCodecMarker<S, Q, N, K, T> = PhantomData<fn() -> (S, Q, N, K, T)>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Settings {
    block_size: BlockSizePolicy,
    compression: Compression,
    max_block_bytes: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            block_size: BlockSizePolicy::TargetRecords(4096),
            compression: Compression::None,
            max_block_bytes: 1 << 30,
        }
    }
}

// ── Base path codec ──────────────────────────────────────────

/// Dryice codec for the unkeyed merge path (no record keys).
///
/// Configure with builder-style methods to select dryice's
/// sequence, quality, and name codecs. Defaults to raw
/// (uncompressed) codecs.
///
/// ```
/// use spillover_bio::DryIceCodec;
///
/// let codec = DryIceCodec::new().fasta().with_block_records(1024);
/// ```
///
/// A FASTA codec cannot encode a quality-bearing input record.
///
/// ```compile_fail
/// use spillover::codec::EncodeRun;
/// use spillover_bio::{DryIceCodec, SeqRecord};
///
/// fn requires_run_encoder<C: EncodeRun<SeqRecord>>(_: &C) {}
/// let codec = DryIceCodec::new().fasta();
/// requires_run_encoder(&codec);
/// ```
pub struct DryIceCodec<S = RawAsciiCodec, Q = RawQualityCodec, N = RawNameCodec, T = Unchecked> {
    settings: Settings,
    _codecs: CodecMarker<S, Q, N, T>,
}

/// Raw names, sequences and qualities, with the selected record state.
pub type FastqCodec<T = Unchecked> = DryIceCodec<RawAsciiCodec, RawQualityCodec, RawNameCodec, T>;

/// Exact, quality-free run configuration for order compatibility declarations.
pub type FastaCodec = DryIceCodec<RawAsciiCodec, OmittedQualityCodec, RawNameCodec, NoQuality>;

// Manual Clone/Copy: the PhantomData<fn() -> (S, Q, N, T)> is always
// Copy regardless of whether S, Q, N are Copy, but the derive
// macro doesn't know that and adds unnecessary bounds.
impl<S, Q, N, T> Clone for DryIceCodec<S, Q, N, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<S, Q, N, T> Copy for DryIceCodec<S, Q, N, T> {}

impl DryIceCodec {
    /// Create a codec with default dryice settings (raw codecs,
    /// 4096 records per block).
    #[must_use]
    pub fn new() -> Self {
        Self {
            settings: Settings::default(),
            _codecs: PhantomData,
        }
    }

    /// Select exact FASTA transport (raw names and sequences, no quality field).
    #[must_use]
    pub fn fasta(self) -> FastaCodec {
        DryIceCodec {
            settings: self.settings,
            _codecs: PhantomData,
        }
    }
}

impl Default for DryIceCodec {
    fn default() -> Self {
        Self::new()
    }
}

impl<S, Q: QualityCodec<Retention = WithQuality>, N> DryIceCodec<S, Q, N> {
    /// Require FASTQ admission and structural readback without changing the encoding.
    #[must_use]
    pub const fn checked_fastq(self) -> DryIceCodec<S, Q, N, HasQuality> {
        DryIceCodec {
            settings: self.settings,
            _codecs: PhantomData,
        }
    }
}

impl<S, Q, N, T> DryIceCodec<S, Q, N, T> {
    /// Select run compression. Without the corresponding Cargo feature,
    /// writing fails with [`DryIceError::UnsupportedCompression`].
    #[must_use]
    pub const fn compression(mut self, compression: Compression) -> Self {
        self.settings.compression = compression;
        self
    }

    /// Compress runs with Zstandard (feature `compression` or `zstd`).
    /// Enabling the feature alone leaves runs uncompressed.
    #[cfg(feature = "zstd")]
    #[must_use]
    pub const fn compressed(self) -> Self {
        self.compression(Compression::Zstd)
    }

    /// Set the soft logical block-byte target, replacing the record target.
    #[must_use]
    pub const fn with_block_bytes(mut self, bytes: usize) -> Self {
        self.settings.block_size = BlockSizePolicy::TargetBytes(bytes);
        self
    }

    /// Limit each stored and logical block payload on both writing and reading.
    /// This is not a total sorter memory budget.
    #[must_use]
    pub const fn with_max_block_bytes(mut self, bytes: usize) -> Self {
        self.settings.max_block_bytes = bytes;
        self
    }

    /// Set the target number of records per dryice block.
    /// A zero target writes one record per block.
    #[must_use]
    pub const fn with_block_records(mut self, n: usize) -> Self {
        self.settings.block_size = BlockSizePolicy::TargetRecords(if n == 0 { 1 } else { n });
        self
    }

    /// Change the sequence codec.
    #[must_use]
    pub fn sequence_codec<S2>(self) -> DryIceCodec<S2, Q, N, T> {
        DryIceCodec {
            settings: self.settings,
            _codecs: PhantomData,
        }
    }

    /// Change the quality encoding without changing which fields are retained.
    /// Use `fasta` to select records without qualities.
    #[must_use]
    pub fn quality_codec<Q2>(self) -> DryIceCodec<S, Q2, N, T>
    where
        Q: QualityCodec,
        Q2: QualityCodec<Retention = Q::Retention>,
    {
        DryIceCodec {
            settings: self.settings,
            _codecs: PhantomData,
        }
    }

    /// Change the name codec.
    #[must_use]
    pub fn name_codec<N2>(self) -> DryIceCodec<S, Q, N2, T> {
        DryIceCodec {
            settings: self.settings,
            _codecs: PhantomData,
        }
    }

    /// Use two-bit sequence encoding. Lowercase canonical bases become uppercase.
    #[must_use]
    pub fn two_bit_exact(self) -> DryIceCodec<dryice::TwoBitExactCodec, Q, N, T> {
        self.sequence_codec()
    }

    /// Use 2-bit lossy-N sequence encoding (ambiguous bases → N).
    #[must_use]
    pub fn two_bit_lossy_n(self) -> DryIceCodec<dryice::TwoBitLossyNCodec, Q, N, T> {
        self.sequence_codec()
    }

    /// Use Illumina-style 8-level quality binning (lossy).
    #[must_use]
    pub fn binned_quality(self) -> DryIceCodec<S, dryice::BinnedQualityCodec, N, T>
    where
        Q: QualityCodec<Retention = WithQuality>,
    {
        self.quality_codec()
    }

    /// Use split name encoding (id + description stored separately).
    ///
    /// A first separator at the end of a name is removed on decoding. A
    /// separator followed by a nonempty description is retained.
    #[must_use]
    pub fn split_names(self) -> DryIceCodec<S, Q, dryice::SplitNameCodec, T> {
        self.name_codec()
    }

    /// Omit names entirely.
    #[must_use]
    pub fn omit_names(self) -> DryIceCodec<S, Q, dryice::OmittedNameCodec, T> {
        self.name_codec()
    }

    /// Transition to a keyed codec with the selected stored key type.
    #[must_use]
    pub fn with_record_key<K: RecordKey>(self) -> KeyedDryIceCodec<K, S, Q, N, T> {
        KeyedDryIceCodec {
            settings: self.settings,
            _codecs: PhantomData,
        }
    }

    /// Transition to a keyed codec with a 38-byte packed sequence
    /// key covering 152 bases (full Illumina 150bp reads).
    #[must_use]
    pub fn with_illumina_key(
        self,
    ) -> KeyedDryIceCodec<crate::key::PackedSequenceKey<38>, S, Q, N, T> {
        self.with_record_key()
    }

    /// Transition to a keyed codec with a 64-byte packed sequence
    /// key covering 256 bases (full 250bp paired-end reads).
    #[must_use]
    pub fn with_paired_end_key(
        self,
    ) -> KeyedDryIceCodec<crate::key::PackedSequenceKey<64>, S, Q, N, T> {
        self.with_record_key()
    }

    /// Transition to a keyed codec with a 128-byte packed sequence
    /// key covering 512 bases (prefix for long reads).
    #[must_use]
    pub fn with_long_read_key(
        self,
    ) -> KeyedDryIceCodec<crate::key::PackedSequenceKey<128>, S, Q, N, T> {
        self.with_record_key()
    }
}

// ── Keyed path codec ─────────────────────────────────────────

/// Dryice codec for the keyed merge path (with record keys).
///
/// Created from [`DryIceCodec::with_record_key`]. It transports supplied
/// keys of type `K` without deriving them.
pub struct KeyedDryIceCodec<
    K,
    S = RawAsciiCodec,
    Q = RawQualityCodec,
    N = RawNameCodec,
    T = Unchecked,
> {
    settings: Settings,
    _codecs: KeyedCodecMarker<S, Q, N, K, T>,
}

impl<K, S, Q, N, T> Clone for KeyedDryIceCodec<K, S, Q, N, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<K, S, Q, N, T> Copy for KeyedDryIceCodec<K, S, Q, N, T> {}

impl<K, S, Q, N, T> KeyedDryIceCodec<K, S, Q, N, T> {
    /// Set the target number of records per dryice block.
    /// A zero target writes one record per block.
    #[must_use]
    pub const fn with_block_records(mut self, n: usize) -> Self {
        self.settings.block_size = BlockSizePolicy::TargetRecords(if n == 0 { 1 } else { n });
        self
    }
}

// ── Writer adapters ──────────────────────────────────────────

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

    fn finish(self) -> Result<(), DryIceError> {
        self.0?.finish().map(|_| ())
    }
}

mod retention {
    use std::io::Read;

    use dryice::{DryIceError, QualityPresence, WithQuality, WithoutQuality};

    use super::{DecodedRecord, NameCodec, QualityCodec, SequenceCodec};
    use crate::record::{
        HasQuality, NoQuality, QualityPart, SeqRecord, SeqRecordParts, SeqRecordView, Unchecked,
        check_lengths, dryice_view,
    };

    /// Tie the record to its transport requirements.
    pub trait RunState: Default {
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
    pub trait Input<T: RunState> {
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

    impl<R: Read, S: SequenceCodec, Q: QualityCodec<Retention = WithQuality>, N: NameCodec, K>
        Input<HasQuality> for DecodedRecord<R, S, Q, N, K>
    {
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

    impl<R: Read, S: SequenceCodec, Q: QualityCodec<Retention = WithoutQuality>, N: NameCodec, K>
        Input<NoQuality> for DecodedRecord<R, S, Q, N, K>
    {
        fn run_view(&self) -> Result<dryice::SeqRecordView<'_, WithoutQuality>, DryIceError> {
            Ok(self.reader.view())
        }
    }

    /// Materialize a positioned record in its configured output state.
    pub trait Materialize<T> {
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

    impl<R: Read, S: SequenceCodec, Q: QualityCodec<Retention = WithoutQuality>, N: NameCodec, K>
        Materialize<NoQuality> for DecodedRecord<R, S, Q, N, K>
    {
        fn materialize(&self) -> SeqRecord<NoQuality> {
            SeqRecord::from_fasta_fields(self.name(), self.sequence())
        }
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
    fn write_record_with_key<R>(&mut self, item: &R, key: &K) -> Result<(), DryIceError>
    where
        R: ?Sized + retention::Input<T>,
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
    R: ?Sized + retention::Input<T>,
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
    R: ?Sized + retention::Input<T>,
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

// ── Reader adapters ──────────────────────────────────────────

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

/// Dryice cursor with borrowed record access and optional owned output.
pub struct ReaderAdapter<R, S: SequenceCodec, Q: QualityCodec, N: NameCodec, K, T = Unchecked> {
    record: DecodedRecord<R, S, Q, N, K>,
    positioned: bool,
    state: T,
}

impl<R: Read, S: SequenceCodec, Q: QualityCodec, N: NameCodec, K, T: RunState>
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
    DecodedRecord<R, S, Q, N, K>: retention::Materialize<T>,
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

// ── Codec impls ──────────────────────────────────────────────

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

impl<R, S: SequenceCodec, Q: QualityCodec<Retention = T::Retention>, N: NameCodec, T: RunState>
    EncodeRun<R> for DryIceCodec<S, Q, N, T>
where
    R: ?Sized + retention::Input<T>,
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

impl<
    R,
    K: RecordKey + Clone,
    S: SequenceCodec,
    Q: QualityCodec<Retention = T::Retention>,
    N: NameCodec,
    T: RunState,
> EncodeKeyedRun<R> for KeyedDryIceCodec<K, S, Q, N, T>
where
    R: ?Sized + retention::Input<T>,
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

impl<S, Q, N> DryIceCodec<S, Q, N> {
    /// Select strict-pair framing for this encoding.
    #[must_use]
    pub const fn pairs(self) -> PairCodec<Self> {
        PairCodec::new(self)
    }
}

impl<S, Q, N, T> DryIceCodec<S, Q, N, T> {
    /// Select the stored-key type from an order.
    #[must_use]
    pub fn with_key_for<O>(self, _: &O) -> KeyedDryIceCodec<O::StoredKey, S, Q, N, T>
    where
        O: spillover::key::KeyedOrder,
        O::StoredKey: RecordKey,
    {
        self.with_record_key()
    }
}

impl DryIceCodec {
    /// Select raw orphan-pair framing.
    #[must_use]
    pub const fn orphan_pairs(self) -> OrphanPairCodec<Self> {
        OrphanPairCodec::new(self)
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use crate::{key::PackedSequenceKey, record::SeqRecordView};

    use super::*;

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
                .unwrap_or_else(|error| {
                    panic!("{configuration}: rewrite the borrowed record: {error}")
                })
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
                    let view =
                        SeqRecordView::new(record.name(), record.sequence(), record.quality());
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

    #[cfg(feature = "zstd")]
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
}
