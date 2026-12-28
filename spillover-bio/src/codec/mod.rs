//! Dryice-backed codecs for spillover's sort engine.
//!
//! Two codec types are provided, corresponding to spillover's
//! two merge paths:
//!
//! - [`DryIceCodec`] implements [`Codec`](spillover::codec::Codec) for the unkeyed merge path
//!   (no record keys, full record deserialization during merge).
//! - [`KeyedDryIceCodec`] implements both [`Codec`](spillover::codec::Codec) and
//!   [`KeyedCodec`](spillover::codec::KeyedCodec) for the keyed merge path (precomputed keys
//!   stored alongside records, key-first merge comparison with
//!   full-record fallback when keys tie).
//!
//! These base codecs are `Copy` configuration markers. Pair sorting wraps
//! them with pair framing: the adapters encode and decode both mates together.
//! Stateful writers and cursors are created by the merge engine as needed.
//!
//! If your code named a Bio 1 cursor or writer directly, use the codec's
//! associated type instead. For example, `<DryIceCodec as spillover::codec::Codec>::Cursor<R>`
//! names the default reader. This also works for pair codecs without naming
//! their framing adapters.
//!
//! Bio 3 uses `dryice-bio` 0.6. Align direct dependencies when naming codec,
//! key, record or error types: types from 0.5 and 0.6 are distinct even when
//! the file format is compatible. For compression, use [`Compression`].
//!
//! Custom quality codecs declare
//! `type Retention = dryice::WithQuality` when retaining qualities. Decoded records
//! always expose [`SeqRecordParts`](crate::record::SeqRecordParts); only
//! retaining codecs expose [`QualityPart`](crate::record::QualityPart).
//! Quality-bearing runs require equal sequence and quality lengths on both
//! write and read. Unchecked records may have two empty fields. For
//! records without quality scores, use [`DryIceCodec::fasta`].
//!
//! An encoded record must survive repeated spill and merge passes without
//! further changes to decoded fields or supplied keys. Choose codecs that
//! preserve comparisons for the selected order, including quality tiebreaks.

use std::marker::PhantomData;

use dryice::{
    BlockSizePolicy, OmittedQualityCodec, QualityCodec, RawAsciiCodec, RawNameCodec,
    RawQualityCodec, RecordKey, WithQuality,
};

use crate::record::{HasQuality, NoQuality, Unchecked};

mod orphan;
mod pair;
mod reader;
mod retention;
#[cfg(test)]
mod tests;
mod writer;

pub use dryice::Compression;
pub use orphan::{OrphanPairCodec, OrphanPairCodecError};
pub use pair::{PairCodec, PairCodecError};
pub use reader::DecodedRecord;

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
    /// writing fails with [`DryIceError::UnsupportedCompression`](dryice::DryIceError::UnsupportedCompression).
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
