//! Runtime compression remains orthogonal to field codecs and merge order.

use std::error::Error;

use dryice::DryIceError;
use spillover::{
    codec::{CodecWriter, EncodeRun},
    merge::{FanIn, MergeConfig},
};
use spillover_bio::{
    Builder, DryIceCodec, ReadPair, SeqRecord,
    codec::Compression,
    sort::{ILLUMINA_ORPHAN_PAIR_ORDER, NAME_ORDER},
};

type TestResult = Result<(), Box<dyn Error>>;

fn multipass(compression: Compression) -> TestResult {
    let codec = DryIceCodec::new()
        .compression(compression)
        .with_block_bytes(128)
        .with_max_block_bytes(4096);
    let mut merge = MergeConfig::default();
    merge.max_fan_in = FanIn::new(2).ok_or("fan-in must be >=2")?;
    let builder = || {
        Builder::new()
            .max_buffer_items(1)
            .merge_config(merge.clone())
    };

    let mut keyed = builder().sort_by_illumina().codec(codec).build();
    let mut ordinary = builder().sort_by_unkeyed(NAME_ORDER).codec(codec).build();
    let mut paired = builder()
        .sort_by_illumina_pairs()
        .codec(codec.pairs())
        .build();
    let mut mixed = builder()
        .sort_by(ILLUMINA_ORPHAN_PAIR_ORDER)
        .codec(codec.orphan_pairs())
        .build();

    let inputs = [
        (b"i", b"TT"),
        (b"h", b"TG"),
        (b"g", b"TC"),
        (b"f", b"TA"),
        (b"e", b"GT"),
        (b"d", b"GG"),
        (b"c", b"GC"),
        (b"b", b"GA"),
        (b"a", b"AA"),
    ];
    let mut expected = Vec::new();
    for (name, sequence) in inputs {
        let record = SeqRecord::new(name, sequence, b"!!");
        expected.push(record.clone());
        let pair = ReadPair::from_mates(record.clone(), record.clone());
        let mate = (name != b"e").then(|| record.clone());
        let unit =
            ReadPair::from_optional_mates(Some(record.clone()), mate).ok_or("missing primary")?;
        mixed.push(unit)?;
        paired.push(pair)?;
        keyed.push(record.clone())?;
        ordinary.push(record)?;
    }

    expected.sort_by(|left, right| left.sequence().cmp(right.sequence()));
    let mut units = mixed.finish()?;
    for record in &expected {
        let unit = units.next().ok_or("missing primary")??;
        let mate = (record.name() != b"e").then_some(record);
        if unit.r1() != record || unit.r2().as_ref() != mate {
            return Err("optional-mate mismatch".into());
        }
    }
    if units.next().is_some() {
        return Err("unexpected unit".into());
    }

    let paired: Vec<_> = paired.finish()?.collect::<Result<_, _>>()?;
    let expected_pairs: Vec<_> = expected
        .iter()
        .map(|record| ReadPair::from_mates(record.clone(), record.clone()))
        .collect();
    if paired != expected_pairs {
        return Err(format!("{compression:?}: paired output mismatch: {paired:?}").into());
    }

    let keyed: Vec<_> = keyed.finish()?.collect::<Result<_, _>>()?;
    let ordinary: Vec<_> = ordinary.finish()?.collect::<Result<_, _>>()?;
    if keyed != expected {
        return Err(format!("{compression:?}: keyed output mismatch: {keyed:?}").into());
    }
    let names: Vec<_> = ordinary
        .iter()
        .flat_map(|record| record.name().iter().copied())
        .collect();
    if names != b"abcdefghi" {
        return Err(format!("{compression:?}: ordinary output mismatch: {names:?}").into());
    }
    Ok(())
}

#[test]
fn uncompressed_multipass() -> TestResult {
    multipass(Compression::None)
}

#[cfg(feature = "zstd")]
#[test]
fn zstd_multipass() -> TestResult {
    multipass(Compression::Zstd)
}

#[cfg(feature = "lz4")]
#[test]
fn lz4_multipass() -> TestResult {
    multipass(Compression::Lz4)
}

#[cfg(feature = "snappy")]
#[test]
fn snappy_multipass() -> TestResult {
    multipass(Compression::Snappy)
}

#[test]
fn unavailable_backends_fail_without_fallback() {
    let backends = [
        (Compression::Zstd, cfg!(feature = "zstd")),
        (Compression::Lz4, cfg!(feature = "lz4")),
        (Compression::Snappy, cfg!(feature = "snappy")),
    ];
    for (compression, enabled) in backends {
        if enabled {
            continue;
        }
        let codec = DryIceCodec::new().compression(compression);
        let writer = <_ as EncodeRun<SeqRecord>>::writer(&codec, Vec::new());
        assert!(matches!(
            <_ as CodecWriter<SeqRecord>>::finish(writer),
            Err(DryIceError::UnsupportedCompression { .. })
        ));
    }
}
