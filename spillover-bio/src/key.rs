//! Packed sequence keys for dryice record key storage.
//!
//! [`PackedSequenceKey`] is a const-generic fixed-width key that
//! stores 2-bit-packed nucleotide sequence data. It implements
//! dryice's [`RecordKey`] trait, so it can be stored alongside
//! records in dryice files and compared during the merge phase
//! without deserializing full records.
//!
//! Two-bit packing stores four bases per byte in A < C < G < T order.
//! Case folding, ambiguous-base mapping, truncation, and padding can make
//! packed-key order differ from raw-byte order.
//!
//! Type aliases are provided for common read lengths:
//! - [`IlluminaKey`]: 38 bytes = 152 bases (covers 150bp reads)
//! - [`PairedEndKey`]: 64 bytes = 256 bases (covers 250bp reads)
//! - [`LongReadPrefixKey`]: 128 bytes = 512 bases (prefix for long reads)

use dryice::{DryIceError, RecordKey};

const fn decimal_digit(n: usize) -> u8 {
    match n % 10 {
        0 => b'0',
        1 => b'1',
        2 => b'2',
        3 => b'3',
        4 => b'4',
        5 => b'5',
        6 => b'6',
        7 => b'7',
        8 => b'8',
        _ => b'9',
    }
}

/// Build a stable 16-byte type tag encoding the key width.
///
/// The tag format is `spill:seq2b:NNNN` where NNNN is the
/// zero-padded decimal width in bytes. Key widths above 9999
/// are not supported (and would be pathological).
const fn make_tag(n: usize) -> [u8; 16] {
    [
        b's',
        b'p',
        b'i',
        b'l',
        b'l',
        b':',
        b's',
        b'e',
        b'q',
        b'2',
        b'b',
        b':',
        decimal_digit(n / 1000),
        decimal_digit(n / 100),
        decimal_digit(n / 10),
        decimal_digit(n),
    ]
}

/// A fixed-width 2-bit-packed sequence key for merge acceleration.
///
/// Stores the first `N` bytes of 2-bit-packed sequence data,
/// covering `N * 4` bases. Implements [`Ord`] via lexicographic
/// byte comparison, which preserves the nucleotide ordering
/// (A=00 < C=01 < G=10 < T=11).
///
/// For reads shorter than `N * 4` bases, the remaining bytes
/// are zero-padded. Because A encodes as `0b00` (the same as
/// padding), sequences that differ only by trailing A's versus
/// truncation will receive identical packed keys. Packed keys alone do not
/// define exact raw-byte order. [`SequenceOrder`](crate::sort::SequenceOrder)
/// refines equal keys by full sequence bytes; use
/// [`Builder::sort_by_exact_sequence`](crate::sort::Builder::sort_by_exact_sequence)
/// for exact raw-byte ordering.
///
/// Supported widths are 0 through 9999 bytes. Operations and associated
/// constants validate this bound at compile time when instantiated. The public
/// tuple field permits constructing a value with another width directly, and a
/// type alias alone does not instantiate these checks.
///
/// ```compile_fail
/// use dryice::RecordKey;
/// use spillover_bio::key::PackedSequenceKey;
/// const INVALID: u16 = <PackedSequenceKey<10000> as RecordKey>::WIDTH;
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PackedSequenceKey<const N: usize>(pub [u8; N]);

const BASE_BITS: [u8; 256] = {
    let mut table = [0; 256];
    let mut remaining: &mut [u8] = &mut table;
    let mut base = 0_u8;
    while let Some((bits, rest)) = remaining.split_first_mut() {
        *bits = match base {
            b'C' | b'c' => 1,
            b'G' | b'g' => 2,
            b'T' | b't' => 3,
            _ => 0,
        };
        base = base.wrapping_add(1);
        remaining = rest;
    }
    table
};

impl<const N: usize> PackedSequenceKey<N> {
    const VALID_WIDTH: () = assert!(N <= 9999, "packed sequence key width exceeds 9999");

    /// The number of nucleotide bases this key can represent.
    pub const BASES: usize = {
        let () = Self::VALID_WIDTH;
        N * 4
    };

    /// Pack the first [`BASES`](Self::BASES) bases of a sequence
    /// into a key. Bases beyond the key's capacity are truncated.
    /// Sequences shorter than the capacity are zero-padded.
    ///
    /// Ambiguous bases (anything other than A, C, G, T) are
    /// mapped to A (0b00) in the packed representation. The full
    /// sequence with ambiguities preserved is stored in the
    /// record payload for tiebreaking.
    #[must_use]
    pub fn from_sequence(sequence: &[u8]) -> Self {
        let () = Self::VALID_WIDTH;
        let mut key = [0u8; N];
        let bits = |base: u8| {
            BASE_BITS
                .get(usize::from(base))
                .copied()
                .unwrap_or_default()
        };
        for (byte, bases) in key.iter_mut().zip(sequence.chunks(4)) {
            if let &[a, b, c, d] = bases {
                *byte = (bits(a) << 6) | (bits(b) << 4) | (bits(c) << 2) | bits(d);
            } else {
                for (&base, shift) in bases.iter().zip([6, 4, 2]) {
                    *byte |= bits(base) << shift;
                }
            }
        }

        Self(key)
    }
}

impl<const N: usize> RecordKey for PackedSequenceKey<N> {
    const WIDTH: u16 = {
        let () = Self::VALID_WIDTH;
        // The validated maximum of 9999 fits in u16.
        #[allow(clippy::as_conversions, clippy::cast_possible_truncation)]
        let width = N as u16;
        width
    };
    const TYPE_TAG: [u8; 16] = {
        let () = Self::VALID_WIDTH;
        make_tag(N)
    };

    fn encode_into(&self, out: &mut [u8]) {
        let () = Self::VALID_WIDTH;
        debug_assert_eq!(out.len(), N);
        out.copy_from_slice(&self.0);
    }

    fn decode_from(bytes: &[u8]) -> Result<Self, DryIceError> {
        let () = Self::VALID_WIDTH;
        let arr: [u8; N] = bytes
            .try_into()
            .map_err(|_| DryIceError::InvalidRecordKeyEncoding {
                message: "packed sequence key length mismatch",
            })?;
        Ok(Self(arr))
    }
}

/// 38-byte key covering 152 bases — full Illumina 150bp reads.
pub type IlluminaKey = PackedSequenceKey<38>;

/// 64-byte key covering 256 bases — full 250bp paired-end reads.
pub type PairedEndKey = PackedSequenceKey<64>;

/// 128-byte key covering 512 bases — prefix for long reads.
pub type LongReadPrefixKey = PackedSequenceKey<128>;

#[cfg(test)]
mod tests {
    use super::*;

    fn check_scalar<const N: usize>(sequence: &[u8], actual: PackedSequenceKey<N>) {
        let mut expected = [0_u8; N];
        for (byte, bases) in expected.iter_mut().zip(sequence.chunks(4)) {
            for (&base, shift) in bases.iter().zip([6, 4, 2, 0]) {
                let bits = match base {
                    b'C' | b'c' => 1,
                    b'G' | b'g' => 2,
                    b'T' | b't' => 3,
                    _ => 0,
                };
                *byte |= bits << shift;
            }
        }
        assert_eq!(actual.0, expected);
    }

    #[test]
    fn packing_matches_scalar_for_every_byte_and_tail() {
        for value in 0..=u8::MAX {
            for offset in 0..4 {
                let mut sequence = vec![b'T'; offset];
                sequence.push(value);
                for _ in 0..=9 {
                    let packed: PackedSequenceKey<2> = PackedSequenceKey::from_sequence(&sequence);
                    check_scalar(&sequence, packed);
                    sequence.push(b'G');
                }
            }
        }
        check_scalar(b"", IlluminaKey::from_sequence(b""));
        let zero: PackedSequenceKey<0> = PackedSequenceKey::from_sequence(b"T");
        check_scalar(b"T", zero);
        let long = vec![b'C'; 39_997];
        let maximum: PackedSequenceKey<9999> = PackedSequenceKey::from_sequence(&long);
        check_scalar(&long, maximum);
    }

    #[test]
    fn supported_width_boundaries() {
        assert_eq!(PackedSequenceKey::<0>::BASES, 0);
        assert_eq!(PackedSequenceKey::<9999>::BASES, 39996);
        assert_eq!(PackedSequenceKey::<0>::WIDTH, 0);
        assert_eq!(PackedSequenceKey::<9999>::WIDTH, 9999);
        assert_eq!(&PackedSequenceKey::<0>::TYPE_TAG, b"spill:seq2b:0000");
        assert_eq!(&PackedSequenceKey::<9999>::TYPE_TAG, b"spill:seq2b:9999");
        let empty = PackedSequenceKey::<0>::from_sequence(b"ACGT");
        let maximum = PackedSequenceKey::<9999>::from_sequence(b"");
        assert_eq!(empty.0.len(), 0);
        assert_eq!(maximum.0.len(), 9999);
    }

    #[test]
    fn pack_simple_sequence() {
        let key = PackedSequenceKey::<2>::from_sequence(b"ACGTACGT");
        // A=00, C=01, G=10, T=11 → byte 0: 00_01_10_11 = 0x1B
        // A=00, C=01, G=10, T=11 → byte 1: 00_01_10_11 = 0x1B
        assert_eq!(key.0, [0x1B, 0x1B]);
    }

    #[test]
    fn pack_preserves_lexicographic_order() {
        let key_a = PackedSequenceKey::<2>::from_sequence(b"AAAAAAAA");
        let key_c = PackedSequenceKey::<2>::from_sequence(b"CCCCCCCC");
        let key_g = PackedSequenceKey::<2>::from_sequence(b"GGGGGGGG");
        let key_t = PackedSequenceKey::<2>::from_sequence(b"TTTTTTTT");

        assert!(key_a < key_c);
        assert!(key_c < key_g);
        assert!(key_g < key_t);
    }

    #[test]
    fn pack_short_sequence_zero_pads() {
        let key = PackedSequenceKey::<4>::from_sequence(b"AC");
        // A=00 at bits 7:6, C=01 at bits 5:4 → 0b00_01_00_00 = 0x10
        // remaining 3 bytes = 0
        assert_eq!(key.0[0], 0x10);
        assert_eq!(key.0[1], 0);
        assert_eq!(key.0[2], 0);
        assert_eq!(key.0[3], 0);
    }

    #[test]
    fn short_sequence_sorts_before_longer_with_same_prefix() {
        let short = PackedSequenceKey::<4>::from_sequence(b"AC");
        let long = PackedSequenceKey::<4>::from_sequence(b"ACGTACGTACGTACGT");
        assert!(
            short < long,
            "zero-padded short sequence should sort before longer one"
        );
    }

    #[test]
    fn pack_handles_lowercase() {
        let upper = PackedSequenceKey::<2>::from_sequence(b"ACGTACGT");
        let lower = PackedSequenceKey::<2>::from_sequence(b"acgtacgt");
        assert_eq!(upper, lower, "case should not affect packing");
    }

    #[test]
    fn pack_maps_ambiguous_to_a() {
        let with_n = PackedSequenceKey::<1>::from_sequence(b"NCGT");
        let with_a = PackedSequenceKey::<1>::from_sequence(b"ACGT");
        assert_eq!(
            with_n, with_a,
            "ambiguous bases should map to A in the packed key"
        );
    }

    #[test]
    fn record_key_round_trips() {
        let key = PackedSequenceKey::<8>::from_sequence(b"ACGTACGTACGTACGTACGTACGTACGTACGT");
        let mut buf = vec![0u8; 8];
        key.encode_into(&mut buf);
        let decoded = PackedSequenceKey::<8>::decode_from(&buf).expect("decode should succeed");
        assert_eq!(key, decoded);
    }

    #[test]
    fn type_tag_encodes_width() {
        assert_eq!(&PackedSequenceKey::<38>::TYPE_TAG, b"spill:seq2b:0038");
        assert_eq!(&PackedSequenceKey::<64>::TYPE_TAG, b"spill:seq2b:0064");
        assert_eq!(&PackedSequenceKey::<128>::TYPE_TAG, b"spill:seq2b:0128");
    }

    #[test]
    fn illumina_key_covers_150bp() {
        assert_eq!(IlluminaKey::BASES, 152, "38 bytes × 4 = 152 bases");
    }

    #[test]
    fn paired_end_key_covers_256bp() {
        assert_eq!(PairedEndKey::BASES, 256);
    }

    #[test]
    fn long_read_prefix_key_covers_512bp() {
        assert_eq!(LongReadPrefixKey::BASES, 512);
    }
}
