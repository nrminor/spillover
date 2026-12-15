//! Tagged framing for nonempty pairs and single reads.

use std::{
    io::{Read, Write},
    marker::PhantomData,
};

use dryice::{DryIceError, RawAsciiCodec, RawNameCodec, RawQualityCodec, RecordKey};
use sha2_const::Sha256;
use spillover::{
    codec::{
        Codec, CodecCursor, CodecWriter, EncodeKeyedRun, EncodeRun, KeyedCodec, KeyedCodecCursor,
        KeyedCodecWriter, TakeOwned,
    },
    key::Keyed,
};

use super::{
    DryIceCodec, KeyedDryIceCodec,
    reader::{ReaderAdapter, read_mate},
    writer::WriterAdapter,
};
use crate::record::{QualityPart, ReadPair, SeqRecord};

/// Frames nonempty pairs and single reads over raw `DryIce` temporary runs.
///
/// Only raw sequence, quality, and name codecs are supported. Each biological
/// read carries a frame byte. A keyed writer clones the supplied key once per
/// unit; custom key clones may allocate. Borrowed traversal reuses two buffers
/// per open run, retaining the second across singletons. Each retains capacity
/// for its largest read outside the active-window budget. Owned traversal
/// takes the buffers of present reads, including any spare capacity.
/// Keyed physical type tags identify the framing version and logical key schema.
///
/// Framing detects invalid transitions and mismatched pair keys, not arbitrary
/// corruption, deleted units, valid-shaped substitutions, or biological identity.
///
/// Nonraw configurations cannot encode units:
/// ```compile_fail
/// use spillover::codec::EncodeRun;
/// use spillover_bio::{codec::{DryIceCodec, OrphanPairCodec}, ReadPair, SeqRecord};
/// let codec = OrphanPairCodec::new(DryIceCodec::new().two_bit_exact());
/// let _writer = EncodeRun::<ReadPair<SeqRecord, Option<SeqRecord>>>::writer(&codec, Vec::new());
/// ```
///
/// Key widths must leave room for the frame byte (at most 65534 bytes):
/// ```compile_fail
/// use dryice::{DryIceError, RecordKey};
/// use spillover::codec::{EncodeKeyedRun, KeyedCodecWriter};
/// use spillover_bio::{codec::{DryIceCodec, OrphanPairCodec}, ReadPair, SeqRecord};
/// #[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
/// struct TooWide;
/// impl RecordKey for TooWide {
///     const WIDTH: u16 = 65535;
///     const TYPE_TAG: [u8; 16] = [0; 16];
///     fn encode_into(&self, _: &mut [u8]) {}
///     fn decode_from(_: &[u8]) -> Result<Self, DryIceError> { Ok(Self) }
/// }
/// let codec = OrphanPairCodec::new(DryIceCodec::new().with_record_key::<TooWide>());
/// let writer = EncodeKeyedRun::<ReadPair<SeqRecord, Option<SeqRecord>>>::keyed_writer(&codec, Vec::new());
/// KeyedCodecWriter::<ReadPair<SeqRecord, Option<SeqRecord>>, TooWide>::finish(writer).unwrap();
/// ```
#[derive(Clone, Copy)]
pub struct OrphanPairCodec<C>(C);

impl<C> OrphanPairCodec<C> {
    /// Wrap a configured raw ordinary or keyed `DryIce` codec.
    #[must_use]
    pub const fn new(codec: C) -> Self {
        Self(codec)
    }
}

/// An underlying `DryIce` failure or invalid unit framing.
#[derive(Debug)]
#[non_exhaustive]
pub enum OrphanPairCodecError {
    /// An underlying `DryIce` operation failed.
    DryIce(DryIceError),
    /// A frame appeared in an invalid position.
    UnexpectedFrame,
    /// A declared pair ended before its second read.
    TruncatedUnit,
    /// A pair's stored logical keys differ.
    MismatchedKeys,
    /// The underlying cursor has no current record or key.
    MissingCurrent,
}

impl std::fmt::Display for OrphanPairCodecError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DryIce(error) => write!(f, "DryIce: {error}"),
            Self::UnexpectedFrame => f.write_str("unexpected orphan frame"),
            Self::TruncatedUnit => f.write_str("truncated paired unit"),
            Self::MismatchedKeys => f.write_str("mate keys differ"),
            Self::MissingCurrent => f.write_str("cursor has no current record or key"),
        }
    }
}

impl std::error::Error for OrphanPairCodecError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::DryIce(error) => Some(error),
            _ => None,
        }
    }
}

impl From<DryIceError> for OrphanPairCodecError {
    fn from(error: DryIceError) -> Self {
        Self::DryIce(error)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum FrameTag {
    Single,
    PairFirst,
    PairSecond,
}

impl FrameTag {
    const fn byte(self) -> u8 {
        match self {
            Self::Single => 0,
            Self::PairFirst => 1,
            Self::PairSecond => 2,
        }
    }
}

impl RecordKey for FrameTag {
    const WIDTH: u16 = 1;
    const TYPE_TAG: [u8; 16] = *b"spill:frames:v01";

    fn encode_into(&self, output: &mut [u8]) {
        output.copy_from_slice(&[self.byte()]);
    }

    fn decode_from(bytes: &[u8]) -> Result<Self, DryIceError> {
        match bytes {
            [0] => Ok(Self::Single),
            [1] => Ok(Self::PairFirst),
            [2] => Ok(Self::PairSecond),
            _ => Err(DryIceError::InvalidRecordKeyEncoding {
                message: "invalid orphan frame tag",
            }),
        }
    }
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct FrameKey<K> {
    frame: FrameTag,
    logical_key: K,
}

impl<K: RecordKey> FrameKey<K> {
    const fn wire_tag() -> [u8; 16] {
        let width = K::WIDTH.to_le_bytes();
        let digest = Sha256::new()
            .update(b"spillover-bio/orphan-key/v1\0")
            .update(&K::TYPE_TAG)
            .update(&width)
            .finalize();
        let [
            first,
            second,
            third,
            fourth,
            fifth,
            sixth,
            seventh,
            eighth,
            ninth,
            tenth,
            eleventh,
            twelfth,
            thirteenth,
            fourteenth,
            fifteenth,
            sixteenth,
            ..,
        ] = digest;
        [
            first, second, third, fourth, fifth, sixth, seventh, eighth, ninth, tenth, eleventh,
            twelfth, thirteenth, fourteenth, fifteenth, sixteenth,
        ]
    }
}

impl<K: RecordKey> RecordKey for FrameKey<K> {
    const WIDTH: u16 = match K::WIDTH.checked_add(1) {
        Some(width) => width,
        None => panic!("framed key exceeds DryIce's key-width limit"),
    };
    const TYPE_TAG: [u8; 16] = Self::wire_tag();

    fn encode_into(&self, output: &mut [u8]) {
        assert_eq!(output.len(), usize::from(Self::WIDTH));
        let (frame_bytes, key_bytes) = output.split_at_mut(1);
        self.frame.encode_into(frame_bytes);
        self.logical_key.encode_into(key_bytes);
    }

    fn decode_from(bytes: &[u8]) -> Result<Self, DryIceError> {
        if bytes.len() != usize::from(Self::WIDTH) {
            return Err(DryIceError::InvalidRecordKeyEncoding {
                message: "framed key length mismatch",
            });
        }
        let (frame_bytes, key_bytes) = bytes.split_at(1);
        let frame = FrameTag::decode_from(frame_bytes)?;
        let logical_key = K::decode_from(key_bytes)?;
        Ok(Self { frame, logical_key })
    }
}

type Unit = ReadPair<SeqRecord, Option<SeqRecord>>;

struct Position<K> {
    current: Option<(Unit, K)>,
    // A singleton has no visible R2, but the next pair can reuse its storage.
    spare_mate: Option<SeqRecord>,
    ended: bool,
}

impl<K: PartialEq> Position<K> {
    const fn new() -> Self {
        Self {
            current: None,
            spare_mate: None,
            ended: false,
        }
    }

    fn advance<C, F>(
        &mut self,
        inner: &mut C,
        unpack: impl Fn(F) -> (FrameTag, K),
    ) -> Result<bool, OrphanPairCodecError>
    where
        C: KeyedCodecCursor<F, Error = DryIceError>,
        C::Record: QualityPart,
    {
        if self.ended {
            return Ok(false);
        }
        // Clear the key before reading and expose nothing on a partial frame.
        self.ended = true;
        let previous = self.current.take().map(|(unit, _)| unit.into_mates());
        let (r1, mate) = previous.unzip();
        let r2 = mate.flatten().or_else(|| self.spare_mate.take());
        if !inner.advance()? {
            return Ok(false);
        }

        let physical = inner
            .current_key()?
            .ok_or(OrphanPairCodecError::MissingCurrent)?;
        let (tag, key) = unpack(physical);
        if tag == FrameTag::PairSecond {
            return Err(OrphanPairCodecError::UnexpectedFrame);
        }
        let first = read_mate(inner, r1)?.ok_or(OrphanPairCodecError::MissingCurrent)?;
        let second = if tag == FrameTag::PairFirst {
            if !inner.advance()? {
                return Err(OrphanPairCodecError::TruncatedUnit);
            }
            let physical = inner
                .current_key()?
                .ok_or(OrphanPairCodecError::MissingCurrent)?;
            let (tag, second_key) = unpack(physical);
            if tag != FrameTag::PairSecond {
                return Err(OrphanPairCodecError::UnexpectedFrame);
            }
            if second_key != key {
                return Err(OrphanPairCodecError::MismatchedKeys);
            }
            let mate = read_mate(inner, r2)?.ok_or(OrphanPairCodecError::MissingCurrent)?;
            Some(mate)
        } else {
            self.spare_mate = r2;
            None
        };

        let unit = ReadPair::with_optional_mate(first, second);
        self.current = Some((unit, key));
        self.ended = false;
        Ok(true)
    }

    fn visit<T>(&self, visit: impl FnOnce(&Unit) -> T) -> Option<T> {
        self.current.as_ref().map(|(unit, _)| visit(unit))
    }

    fn key(&self) -> Option<&K> {
        self.current.as_ref().map(|(_, key)| key)
    }

    fn take(&mut self) -> Option<Unit> {
        self.current.take().map(|(unit, _)| unit)
    }
}

impl OrphanPairCodec<DryIceCodec> {
    pub(crate) fn with_record_key<K: RecordKey>(self) -> OrphanPairCodec<KeyedDryIceCodec<K>> {
        let keyed_codec = self.0.with_record_key();
        OrphanPairCodec::new(keyed_codec)
    }

    fn physical_codec(self) -> KeyedDryIceCodec<FrameTag> {
        self.0.with_record_key()
    }
}

impl<K: RecordKey> OrphanPairCodec<KeyedDryIceCodec<K>> {
    fn physical_codec(self) -> KeyedDryIceCodec<FrameKey<K>> {
        KeyedDryIceCodec {
            settings: self.0.settings,
            _codecs: PhantomData,
        }
    }
}

/// Cursor for ordinary tagged units.
#[doc(hidden)]
pub struct OrphanCursor<R> {
    inner: ReaderAdapter<R, RawAsciiCodec, RawQualityCodec, RawNameCodec, FrameTag>,
    position: Position<()>,
}

impl<R: Read> CodecCursor for OrphanCursor<R> {
    type Record = Unit;
    type Error = OrphanPairCodecError;

    fn advance(&mut self) -> Result<bool, Self::Error> {
        self.position.advance(&mut self.inner, |tag| (tag, ()))
    }

    fn with_current<T>(
        &mut self,
        visit: impl FnOnce(&Self::Record) -> T,
    ) -> Result<Option<T>, Self::Error> {
        Ok(self.position.visit(visit))
    }
}

impl<R: Read> TakeOwned for OrphanCursor<R> {
    type Owned = Unit;

    fn take_owned(&mut self) -> Result<Option<Self::Owned>, Self::Error> {
        Ok(self.position.take())
    }
}

/// Cursor for tagged units with retained logical keys.
#[doc(hidden)]
pub struct OrphanKeyedCursor<R, K> {
    inner: ReaderAdapter<R, RawAsciiCodec, RawQualityCodec, RawNameCodec, FrameKey<K>>,
    position: Position<K>,
}

impl<R: Read, K: RecordKey + Clone> CodecCursor for OrphanKeyedCursor<R, K> {
    type Record = Unit;
    type Error = OrphanPairCodecError;

    fn advance(&mut self) -> Result<bool, Self::Error> {
        self.position
            .advance(&mut self.inner, |key| (key.frame, key.logical_key))
    }

    fn with_current<T>(
        &mut self,
        visit: impl FnOnce(&Self::Record) -> T,
    ) -> Result<Option<T>, Self::Error> {
        Ok(self.position.visit(visit))
    }
}

impl<R: Read, K: RecordKey + Clone> TakeOwned for OrphanKeyedCursor<R, K> {
    type Owned = Unit;

    fn take_owned(&mut self) -> Result<Option<Self::Owned>, Self::Error> {
        Ok(self.position.take())
    }
}

impl<R: Read, K: RecordKey + Clone> KeyedCodecCursor<K> for OrphanKeyedCursor<R, K> {
    fn current_key(&self) -> Result<Option<K>, Self::Error> {
        Ok(self.position.key().cloned())
    }
}

impl Codec for OrphanPairCodec<DryIceCodec> {
    type Error = OrphanPairCodecError;
    type Cursor<R: Read> = OrphanCursor<R>;

    fn cursor<R: Read>(&self, source: R) -> Result<Self::Cursor<R>, Self::Error> {
        let codec = self.physical_codec();
        let inner = codec.cursor(source)?;
        Ok(OrphanCursor {
            inner,
            position: Position::new(),
        })
    }
}

impl<K: RecordKey + Clone> Codec for OrphanPairCodec<KeyedDryIceCodec<K>> {
    type Error = OrphanPairCodecError;
    type Cursor<R: Read> = OrphanKeyedCursor<R, K>;

    fn cursor<R: Read>(&self, source: R) -> Result<Self::Cursor<R>, Self::Error> {
        let codec = self.physical_codec();
        let inner = codec.cursor(source)?;
        Ok(OrphanKeyedCursor {
            inner,
            position: Position::new(),
        })
    }
}

impl<K: RecordKey + Clone> KeyedCodec for OrphanPairCodec<KeyedDryIceCodec<K>> {
    type Key = K;
    type KeyedCursor<R: Read> = OrphanKeyedCursor<R, K>;

    fn keyed_cursor<R: Read>(&self, source: R) -> Result<Self::KeyedCursor<R>, Self::Error> {
        self.cursor(source)
    }
}

/// Writer for ordinary tagged units.
#[doc(hidden)]
pub struct OrphanWriter<W> {
    inner: WriterAdapter<W, RawAsciiCodec, RawQualityCodec, RawNameCodec, FrameTag>,
}

impl<W: Write, R: QualityPart> CodecWriter<ReadPair<R, Option<R>>> for OrphanWriter<W> {
    type Error = OrphanPairCodecError;

    fn write(&mut self, unit: &ReadPair<R, Option<R>>) -> Result<(), Self::Error> {
        let second = unit.r2().as_ref();
        let first_tag = if second.is_some() {
            FrameTag::PairFirst
        } else {
            FrameTag::Single
        };
        self.inner.write_record_with_key(unit.r1(), &first_tag)?;
        if let Some(second) = second {
            self.inner
                .write_record_with_key(second, &FrameTag::PairSecond)?;
        }
        Ok(())
    }

    fn finish(self) -> Result<(), Self::Error> {
        self.inner.finish()?;
        Ok(())
    }
}

impl<R: QualityPart> EncodeRun<ReadPair<R, Option<R>>> for OrphanPairCodec<DryIceCodec> {
    type Writer<W: Write> = OrphanWriter<W>;

    fn writer<W: Write>(&self, dest: W) -> Self::Writer<W> {
        let codec = self.physical_codec();
        let inner = <KeyedDryIceCodec<FrameTag> as EncodeKeyedRun<R>>::keyed_writer(&codec, dest);
        OrphanWriter { inner }
    }
}

/// Writer for tagged units with supplied logical keys.
#[doc(hidden)]
pub struct OrphanKeyedWriter<W, K> {
    inner: WriterAdapter<W, RawAsciiCodec, RawQualityCodec, RawNameCodec, FrameKey<K>>,
}

impl<W: Write, R: QualityPart, K: RecordKey + Clone> KeyedCodecWriter<ReadPair<R, Option<R>>, K>
    for OrphanKeyedWriter<W, K>
{
    type Error = OrphanPairCodecError;

    fn write_keyed(
        &mut self,
        entry: Keyed<&ReadPair<R, Option<R>>, &K>,
    ) -> Result<(), Self::Error> {
        let unit = *entry.item();
        let supplied_key = *entry.stored_key();
        let second = unit.r2().as_ref();
        let frame = if second.is_some() {
            FrameTag::PairFirst
        } else {
            FrameTag::Single
        };
        let logical_key = supplied_key.clone();
        let first_key = FrameKey { frame, logical_key };
        self.inner.write_record_with_key(unit.r1(), &first_key)?;
        if let Some(second) = second {
            let second_key = FrameKey {
                frame: FrameTag::PairSecond,
                ..first_key
            };
            self.inner.write_record_with_key(second, &second_key)?;
        }
        Ok(())
    }

    fn finish(self) -> Result<(), Self::Error> {
        self.inner.finish()?;
        Ok(())
    }
}

impl<R: QualityPart, K: RecordKey + Clone> EncodeKeyedRun<ReadPair<R, Option<R>>>
    for OrphanPairCodec<KeyedDryIceCodec<K>>
{
    type KeyedWriter<W: Write> = OrphanKeyedWriter<W, K>;

    fn keyed_writer<W: Write>(&self, dest: W) -> Self::KeyedWriter<W> {
        let codec = self.physical_codec();
        let inner =
            <KeyedDryIceCodec<FrameKey<K>> as EncodeKeyedRun<R>>::keyed_writer(&codec, dest);
        OrphanKeyedWriter { inner }
    }
}

impl OrphanPairCodec<super::DryIceCodec> {
    /// Preserve orphan framing while selecting the order's stored-key type.
    #[must_use]
    pub fn with_key_for<O>(self, _: &O) -> OrphanPairCodec<super::KeyedDryIceCodec<O::StoredKey>>
    where
        O: spillover::key::KeyedOrder,
        O::StoredKey: dryice::RecordKey,
    {
        self.with_record_key()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::key::PackedSequenceKey;

    #[derive(Clone, Eq, PartialEq, Ord, PartialOrd)]
    struct Width<const N: u16>;

    impl<const N: u16> RecordKey for Width<N> {
        const WIDTH: u16 = N;
        const TYPE_TAG: [u8; 16] = *b"spill:seq2b:0038";
        fn encode_into(&self, _: &mut [u8]) {}
        fn decode_from(_: &[u8]) -> Result<Self, DryIceError> {
            Ok(Self)
        }
    }

    #[test]
    fn derived_type_tag_matches_fixed_golden_vectors() {
        assert_eq!(
            FrameKey::<PackedSequenceKey<38>>::TYPE_TAG,
            [
                0x80, 0xda, 0x31, 0x05, 0x8e, 0x7d, 0xed, 0x78, 0x53, 0x6c, 0xd0, 0xd2, 0x09, 0x80,
                0xcf, 0x77
            ]
        );
        assert_eq!(
            FrameKey::<PackedSequenceKey<64>>::TYPE_TAG,
            [
                0x61, 0x57, 0x01, 0x8a, 0x0a, 0x6c, 0x86, 0xb3, 0x19, 0x17, 0x67, 0x9f, 0xbc, 0x6d,
                0x54, 0x97
            ]
        );
        assert_eq!(
            FrameKey::<PackedSequenceKey<0>>::TYPE_TAG,
            [
                0x9d, 0xd8, 0xb3, 0x81, 0x71, 0xbd, 0x74, 0xa5, 0x03, 0x09, 0x1c, 0xed, 0xdf, 0xaa,
                0x16, 0x93
            ]
        );
        assert_eq!(
            FrameKey::<Width<39>>::TYPE_TAG,
            [
                0x2f, 0x96, 0xd5, 0x47, 0x4d, 0xab, 0x07, 0x8c, 0x17, 0xcd, 0x92, 0xb4, 0x5d, 0xf6,
                0x87, 0xbc
            ]
        );
        assert_eq!(FrameKey::<Width<0>>::WIDTH, 1);
        assert_eq!(FrameKey::<Width<65534>>::WIDTH, 65535);
    }

    #[test]
    fn framed_key_width_boundaries_round_trip() {
        fn round_trip<const N: u16>() -> Result<bool, OrphanPairCodecError> {
            struct Order<const N: u16>;
            impl<const N: u16> spillover::key::KeyedOrder for Order<N> {
                type StoredKey = Width<N>;
                fn compare_keys(&self, _: &Width<N>, _: &Width<N>) -> std::cmp::Ordering {
                    std::cmp::Ordering::Equal
                }
            }
            impl<const N: u16> spillover::key::DeriveKey<Unit> for Order<N> {
                fn derive_key(&self, _: &Unit) -> Width<N> {
                    Width
                }
            }
            let codec = OrphanPairCodec::new(
                DryIceCodec::new()
                    .with_block_records(1)
                    .with_record_key::<Width<N>>(),
            );
            let item = ReadPair::with_optional_mate(SeqRecord::new("read", "A", "!"), None);
            let entry = Keyed::derive(&item, &Order);
            let mut bytes = Vec::new();
            let mut writer = EncodeKeyedRun::<Unit>::keyed_writer(&codec, &mut bytes);
            writer.write_keyed(entry.borrowed())?;
            KeyedCodecWriter::<Unit, Width<N>>::finish(writer)?;
            let mut cursor = codec.keyed_cursor(bytes.as_slice())?;
            let advanced = cursor.advance()?;
            let has_key = cursor.current_key()?.is_some();
            let decoded = cursor.take_owned()?;
            let ended = !cursor.advance()?;
            Ok(advanced && has_key && decoded == Some(item) && ended)
        }
        assert!(round_trip::<0>().expect("zero width"));
        assert!(round_trip::<65534>().expect("maximum width"));
    }
}
