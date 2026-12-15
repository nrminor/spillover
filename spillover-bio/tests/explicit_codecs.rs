//! Construction follows the selected run format rather than an order's input default.

use std::{
    cmp::Ordering,
    fs::File,
    io::{BufReader, Read},
};

use dryice::{
    Bytes8Key, DryIceError, NameCodec, OmittedQualityCodec, QualityCodec, RawAsciiCodec,
    RawNameCodec, RawQualityCodec, SequenceCodec, TwoBitExactCodec, WithQuality,
};
use spillover::{
    FanIn, MergeConfig,
    compare::Compare,
    key::{DeriveKey, EstimateKeyMemory, KeyMemory, KeyedOrder},
};
use spillover_bio::{
    Builder, DryIceCodec, HasQuality, NoQuality, QualityPart, ReadPair, SeqRecord, SeqRecordArena,
    SeqRecordParts, SeqRecordView, Unchecked,
    codec::{DecodedRecord, FastaCodec, FastqCodec, PairCodec},
    radix::RadixThenRefine,
    sort::{
        CompatibleWith, ILLUMINA_ORDER, ILLUMINA_ORPHAN_PAIR_ORDER, ILLUMINA_PAIR_ORDER,
        LENGTH_ORDER, LONG_READ_ORDER, NAME_ORDER, ORPHAN_PAIR_NAME_ORDER, PAIR_NAME_ORDER,
        Reverse,
    },
};

#[test]
fn explicit_run_formats_infer_owned_input_without_push_or_output_context() {
    macro_rules! check {
        ($codec:expr, $ordinary:expr, $keyed:expr) => {{
            let codec = $codec;
            let _bytes = Builder::new()
                .sort_by_unkeyed($ordinary)
                .codec(codec)
                .build();
            let _items = Builder::new()
                .codec(codec)
                .sort_by_unkeyed($ordinary)
                .max_buffer_items(1)
                .build();
            let order = $keyed;

            let _bytes = Builder::new().sort_by(order).codec(codec).build();
            let _items = Builder::new()
                .codec(codec)
                .sort_by(order)
                .max_buffer_items(1)
                .build();
        }};
    }
    check!(DryIceCodec::new(), NAME_ORDER, ILLUMINA_ORDER);
    check!(
        DryIceCodec::new().pairs(),
        PAIR_NAME_ORDER,
        ILLUMINA_PAIR_ORDER
    );
    check!(
        DryIceCodec::new().orphan_pairs(),
        ORPHAN_PAIR_NAME_ORDER,
        ILLUMINA_ORPHAN_PAIR_ORDER
    );
}

/// This extension grants only a nonraw pair format, never a raw codec.
struct FirstLength;

impl<R: SeqRecordParts> Compare<ReadPair<R>> for FirstLength {
    fn compare(&self, left: &ReadPair<R>, right: &ReadPair<R>) -> Ordering {
        LENGTH_ORDER.compare(left.r1(), right.r1())
    }
}

impl KeyedOrder for FirstLength {
    type StoredKey = Bytes8Key;

    fn compare_keys(&self, left: &Bytes8Key, right: &Bytes8Key) -> Ordering {
        left.cmp(right)
    }
}

impl<R: SeqRecordParts> DeriveKey<ReadPair<R>> for FirstLength {
    fn derive_key(&self, pair: &ReadPair<R>) -> Bytes8Key {
        LENGTH_ORDER.derive_key(pair.r1())
    }
}

type CompactPairs = PairCodec<DryIceCodec<TwoBitExactCodec>>;
impl CompatibleWith<CompactPairs> for FirstLength {}

fn build_keyed_extension<O>(order: O)
where
    O: CompatibleWith<CompactPairs>
        + Compare<ReadPair<SeqRecord>>
        + DeriveKey<ReadPair<SeqRecord>, StoredKey = Bytes8Key>,
{
    let codec = DryIceCodec::new().two_bit_exact().pairs();
    let _sorter = Builder::new()
        .sort_by(order)
        .codec(codec)
        .max_buffer_items(1)
        .build();
}

#[test]
fn nonraw_grants_work_keyed_directly_generically_and_in_reverse() {
    build_keyed_extension(FirstLength);
    build_keyed_extension(Reverse(Reverse(FirstLength)));
    let order = Reverse(FirstLength);
    let codec = DryIceCodec::new().two_bit_exact().pairs();
    let mut sorter = Builder::new()
        .sort_by(order)
        .codec(codec)
        .max_buffer_items(1)
        .build();

    for sequence in ["A", "AAA", "AA"] {
        let quality = "!".repeat(sequence.len());
        let first = SeqRecord::new("first", sequence, quality);
        let second = SeqRecord::new("second", "T", "!");
        let pair = ReadPair::from_mates(first, second);
        sorter.push(pair).expect("admit pair");
    }

    let pairs: Vec<_> = sorter
        .finish()
        .expect("finish")
        .collect::<Result<_, _>>()
        .expect("decode");
    let lengths: Vec<_> = pairs
        .iter()
        .map(|pair| pair.r1().sequence().len())
        .collect();
    assert_eq!(lengths, [3, 2, 1]);
}

/// Deliberately has no `Compare<SeqRecord>` or `DeriveKey<SeqRecord>`.
#[derive(Clone, Copy)]
struct BorrowedLength;

impl<T> Compare<SeqRecordView<'_, T>> for BorrowedLength {
    fn compare(&self, left: &SeqRecordView<'_, T>, right: &SeqRecordView<'_, T>) -> Ordering {
        LENGTH_ORDER.compare(left, right)
    }
}

impl<R: Read, S: SequenceCodec, Q: QualityCodec, N: NameCodec, K>
    Compare<DecodedRecord<R, S, Q, N, K>> for BorrowedLength
{
    fn compare(
        &self,
        left: &DecodedRecord<R, S, Q, N, K>,
        right: &DecodedRecord<R, S, Q, N, K>,
    ) -> Ordering {
        LENGTH_ORDER.compare(left, right)
    }
}

impl KeyedOrder for BorrowedLength {
    type StoredKey = Bytes8Key;

    fn compare_keys(&self, left: &Bytes8Key, right: &Bytes8Key) -> Ordering {
        left.cmp(right)
    }
}

impl<T> DeriveKey<SeqRecordView<'_, T>> for BorrowedLength {
    fn derive_key(&self, view: &SeqRecordView<'_, T>) -> Bytes8Key {
        LENGTH_ORDER.derive_key(view)
    }
}

impl<T> CompatibleWith<FastqCodec<T>> for BorrowedLength {}

impl<T> EstimateKeyMemory<SeqRecordView<'_, T>> for BorrowedLength {
    fn estimate_key_memory(&self, view: &SeqRecordView<'_, T>) -> KeyMemory {
        assert!(
            !view.sequence().is_empty(),
            "empty input reached estimation"
        );
        KeyMemory::NONE
    }
}

impl CompatibleWith<FastaCodec> for BorrowedLength {}

type DecodedFasta =
    DecodedRecord<BufReader<File>, RawAsciiCodec, OmittedQualityCodec, RawNameCodec, Bytes8Key>;

fn sort_checked_lengths<O>(
    order: O,
    arena: &mut SeqRecordArena,
) -> Result<Vec<SeqRecord<NoQuality>>, Box<dyn std::error::Error>>
where
    O: CompatibleWith<FastaCodec>
        + Compare<DecodedFasta>
        + for<'v> Compare<SeqRecordView<'v, NoQuality>>
        + for<'v> DeriveKey<SeqRecordView<'v, NoQuality>, StoredKey = Bytes8Key>
        + for<'v> EstimateKeyMemory<SeqRecordView<'v, NoQuality>>,
{
    let codec = DryIceCodec::new().fasta();
    let mut sorter = Builder::new()
        .arena(arena)
        .sort_by(order)
        .codec(codec)
        .measured_budget(1)
        .build();
    for sequence in [b"mKw".as_slice(), b"x"] {
        let input = SeqRecordView::from_sequence(b"protein", sequence);
        sorter.push(&input)?;
    }
    let output = sorter.finish()?;
    let records = output.collect::<Result<_, _>>()?;
    Ok(records)
}

#[test]
fn checked_arena_extension_needs_no_owned_comparison_or_key() {
    let mut arena = SeqRecordArena::new();
    let records = sort_checked_lengths(BorrowedLength, &mut arena).expect("sort checked records");
    let sequences: Vec<_> = records.iter().map(SeqRecord::sequence).collect();
    assert_eq!(sequences, [b"x".as_slice(), b"mKw"]);
}

type DecodedFastq =
    DecodedRecord<BufReader<File>, RawAsciiCodec, RawQualityCodec, RawNameCodec, Bytes8Key>;

fn sort_checked_reads<O>(
    order: O,
    arena: &mut SeqRecordArena,
) -> Result<SeqRecord<HasQuality>, Box<dyn std::error::Error>>
where
    O: CompatibleWith<FastqCodec<HasQuality>>
        + Compare<DecodedFastq>
        + for<'v> Compare<SeqRecordView<'v, HasQuality>>
        + for<'v> DeriveKey<SeqRecordView<'v, HasQuality>, StoredKey = Bytes8Key>
        + for<'v> EstimateKeyMemory<SeqRecordView<'v, HasQuality>>,
{
    let codec = DryIceCodec::new().checked_fastq();
    let mut sorter = Builder::new()
        .sort_by(order)
        .arena(arena)
        .codec(codec)
        .build();
    let empty = SeqRecordView::new(b"empty", b"", b"");
    if sorter.push(&empty).is_ok() {
        return Err("accepted empty read".into());
    }
    sorter.push(&SeqRecordView::new(b"long", b"Ac", b"!!"))?;
    sorter.push(&SeqRecordView::new(b"short", b"T", b"I"))?;
    let mut output = sorter.finish()?;
    let first = output.next().ok_or("missing first")??;
    Ok(first)
}

#[test]
fn checked_fastq_accepts_the_family_grant() {
    let mut arena = SeqRecordArena::default();
    let first = sort_checked_reads(BorrowedLength, &mut arena).expect("sort");
    assert_eq!(first.quality(), b"I");
    let last = sort_checked_reads(Reverse(BorrowedLength), &mut arena).expect("reverse");
    assert_eq!(last.quality(), b"!!");
}

#[test]
fn all_arena_bridges_accept_orders_without_owned_input_capabilities() {
    let mut arena = SeqRecordArena::new();
    macro_rules! check {
        ($builder:expr) => {{
            let mut sorter = $builder.arena(&mut arena).build();
            for sequence in ["AAA", "A", "AA"] {
                let quality = "!".repeat(sequence.len());
                let view = SeqRecordView::new(b"read", sequence.as_bytes(), quality.as_bytes());
                sorter.push(&view).expect("admit view");
            }
            let output: Vec<_> = sorter
                .finish()
                .expect("finish")
                .collect::<Result<_, _>>()
                .expect("decode");
            let lengths: Vec<_> = output
                .iter()
                .map(|record| record.sequence().len())
                .collect();
            assert_eq!(lengths, [1, 2, 3]);
        }};
    }
    let order = BorrowedLength;
    let codec = DryIceCodec::new();
    check!(
        Builder::new()
            .sort_by_unkeyed(order)
            .codec(codec)
            .max_buffer_items(1)
    );
    check!(
        Builder::new()
            .sort_by_unkeyed(order)
            .codec(codec)
            .measured_budget(1)
    );

    check!(
        Builder::new()
            .sort_by(order)
            .codec(codec)
            .max_buffer_items(1)
    );
    check!(
        Builder::new()
            .sort_by(order)
            .codec(codec)
            .measured_budget(1)
    );
}

mod facade {
    //! Regression coverage for Bio facade defaults, codec compatibility, and storage.

    use dryice::{Bytes8Key, TwoBitExactCodec};
    use dryice::{NameCodec, QualityCodec, SequenceCodec};
    use spillover::{
        compare::Compare,
        key::{DeriveKey, KeyedOrder},
    };
    use spillover_bio::codec::PairCodec;
    use spillover_bio::{
        Builder, DryIceCodec, InMemoryBuilder, ReadPair, SeqRecord, SeqRecordArena, SeqRecordParts,
        sort::{
            CompatibleWith, ILLUMINA_ORDER, ILLUMINA_ORPHAN_PAIR_ORDER, LENGTH_ORDER, NAME_ORDER,
            ORPHAN_PAIR_NAME_ORDER, Reverse,
        },
    };
    use spillover_bio::{SeqRecordView, codec::DecodedRecord};
    use std::{cmp::Ordering, io::Read};

    struct FirstLength;
    impl<R: SeqRecordParts> Compare<ReadPair<R>> for FirstLength {
        fn compare(&self, a: &ReadPair<R>, b: &ReadPair<R>) -> Ordering {
            LENGTH_ORDER.compare(a.r1(), b.r1())
        }
    }
    impl KeyedOrder for FirstLength {
        type StoredKey = Bytes8Key;
        fn compare_keys(&self, a: &Bytes8Key, b: &Bytes8Key) -> Ordering {
            a.cmp(b)
        }
    }
    impl<R: SeqRecordParts> DeriveKey<ReadPair<R>> for FirstLength {
        fn derive_key(&self, p: &ReadPair<R>) -> Bytes8Key {
            LENGTH_ORDER.derive_key(p.r1())
        }
    }
    impl CompatibleWith<PairCodec<DryIceCodec<TwoBitExactCodec>>> for FirstLength {}
    fn generic<O>(order: O)
    where
        O: CompatibleWith<PairCodec<DryIceCodec<TwoBitExactCodec>>>
            + Compare<ReadPair<SeqRecord>>
            + DeriveKey<ReadPair<SeqRecord>, StoredKey = Bytes8Key>,
    {
        let codec = DryIceCodec::new().two_bit_exact().pairs();
        let _sorter = Builder::new()
            .codec(codec)
            .sort_by(order)
            .max_buffer_items(1)
            .build();
    }
    #[test]
    fn concrete_builds_and_sort() {
        let _ordinary = Builder::new().sort_by_unkeyed(NAME_ORDER).build();
        let _keyed = Builder::new().sort_by(ILLUMINA_ORDER).build();
        let _pair = Builder::new().sort_by_illumina_pairs().build();
        let _pair2 = Builder::new()
            .codec(DryIceCodec::new().pairs())
            .sort_by_illumina_pairs()
            .max_buffer_items(1)
            .build();
        let _pair3 = Builder::new()
            .sort_by_illumina_pairs()
            .codec(DryIceCodec::new().pairs())
            .max_buffer_items(1)
            .build();
        let _orphan = Builder::new()
            .codec(DryIceCodec::new().orphan_pairs())
            .sort_by_unkeyed(ORPHAN_PAIR_NAME_ORDER)
            .build();
        let _orphan_keyed = Builder::new()
            .sort_by(ILLUMINA_ORPHAN_PAIR_ORDER)
            .codec(DryIceCodec::new().orphan_pairs())
            .max_buffer_items(1)
            .build();
        let mut arena = SeqRecordArena::new();
        let _arena = Builder::new()
            .sort_by(ILLUMINA_ORDER)
            .arena(&mut arena)
            .build();
        generic(FirstLength);
        generic(Reverse(FirstLength));
        let codec = DryIceCodec::new().two_bit_exact().pairs();
        let mut sorter = Builder::new()
            .sort_by(Reverse(FirstLength))
            .codec(codec)
            .max_buffer_items(1)
            .build();
        for seq in ["A", "AAA", "AA"] {
            let first = SeqRecord::new("a", seq, "!".repeat(seq.len()));
            let second = SeqRecord::new("b", "T", "!");
            sorter.push(ReadPair::from_mates(first, second)).unwrap();
        }
        let pairs: Vec<_> = sorter.finish().unwrap().collect::<Result<_, _>>().unwrap();
        assert_eq!(
            pairs
                .iter()
                .map(|p| p.r1().sequence().len())
                .collect::<Vec<_>>(),
            [3, 2, 1]
        );
    }

    #[derive(Clone, Copy)]
    struct BorrowedLength;

    impl Compare<SeqRecordView<'_>> for BorrowedLength {
        fn compare(&self, left: &SeqRecordView<'_>, right: &SeqRecordView<'_>) -> Ordering {
            LENGTH_ORDER.compare(left, right)
        }
    }

    impl<R: Read, S: SequenceCodec, Q: QualityCodec, N: NameCodec, K>
        Compare<DecodedRecord<R, S, Q, N, K>> for BorrowedLength
    {
        fn compare(
            &self,
            left: &DecodedRecord<R, S, Q, N, K>,
            right: &DecodedRecord<R, S, Q, N, K>,
        ) -> Ordering {
            LENGTH_ORDER.compare(left, right)
        }
    }

    impl KeyedOrder for BorrowedLength {
        type StoredKey = Bytes8Key;

        fn compare_keys(&self, left: &Bytes8Key, right: &Bytes8Key) -> Ordering {
            left.cmp(right)
        }
    }

    impl DeriveKey<SeqRecordView<'_>> for BorrowedLength {
        fn derive_key(&self, view: &SeqRecordView<'_>) -> Bytes8Key {
            LENGTH_ORDER.derive_key(view)
        }
    }

    impl CompatibleWith<DryIceCodec> for BorrowedLength {}

    #[test]
    fn borrowed_only_arena_bridges() {
        macro_rules! run {
            ($builder:expr) => {{
                let mut arena = SeqRecordArena::new();
                let mut sorter = $builder.arena(&mut arena).build();
                for seq in ["AAA", "A", "AA"] {
                    let quality = "!".repeat(seq.len());
                    let view = SeqRecordView::new(b"r", seq.as_bytes(), quality.as_bytes());
                    sorter.push(&view).unwrap();
                }
                let records: Vec<_> = sorter.finish().unwrap().collect::<Result<_, _>>().unwrap();
                assert_eq!(
                    records
                        .iter()
                        .map(|r| r.sequence().len())
                        .collect::<Vec<_>>(),
                    [1, 2, 3]
                );
            }};
        }
        run!(Builder::new().sort_by_unkeyed(BorrowedLength));
        run!(
            Builder::new()
                .sort_by_unkeyed(BorrowedLength)
                .max_buffer_items(1)
        );
        run!(Builder::new().sort_by(BorrowedLength));
        run!(Builder::new().sort_by(BorrowedLength).max_buffer_items(1));
    }
    impl spillover::key::EstimateKeyMemory<SeqRecordView<'_>> for BorrowedLength {
        fn estimate_key_memory(&self, _: &SeqRecordView<'_>) -> spillover::key::KeyMemory {
            spillover::key::KeyMemory::NONE
        }
    }
    #[test]
    fn orphan_outputs() {
        macro_rules! check {
            ($sorter:expr) => {{
                let mut sorter = $sorter;
                for (name, seq) in [("c", "TT"), ("a", "AA"), ("b", "CC")] {
                    let first = SeqRecord::new(name, seq, "!!");
                    let pair = ReadPair::from_optional_mates(Some(first), None).unwrap();
                    sorter.push(pair).unwrap();
                }
                let out: Vec<_> = sorter.finish().unwrap().collect::<Result<_, _>>().unwrap();
                assert_eq!(
                    out.iter().map(|p| p.r1().name()).collect::<Vec<_>>(),
                    [b"a".as_slice(), b"b".as_slice(), b"c".as_slice()]
                );
            }};
        }
        check!(
            Builder::new()
                .sort_by_unkeyed(ORPHAN_PAIR_NAME_ORDER)
                .codec(DryIceCodec::new().orphan_pairs())
                .max_buffer_items(1)
                .build()
        );
        check!(
            Builder::new()
                .sort_by(ILLUMINA_ORPHAN_PAIR_ORDER)
                .codec(DryIceCodec::new().orphan_pairs())
                .max_buffer_items(1)
                .build()
        );
    }

    type GenericCodec<O> = spillover_bio::codec::KeyedDryIceCodec<<O as KeyedOrder>::StoredKey>;
    type GenericDecoded<O> = DecodedRecord<
        std::io::BufReader<std::fs::File>,
        dryice::RawAsciiCodec,
        dryice::RawQualityCodec,
        dryice::RawNameCodec,
        <O as KeyedOrder>::StoredKey,
    >;
    fn arbitrary_key_sorter<O>(
        order: O,
    ) -> spillover::sorter::Sorter<
        SeqRecord,
        O,
        GenericCodec<O>,
        (),
        spillover::dedup::NoDedup,
        spillover::chunk::Sequential,
        spillover::sorter::Keyed,
        spillover::sorter::ItemLimit,
    >
    where
        O: KeyedOrder
            + CompatibleWith<DryIceCodec>
            + DeriveKey<SeqRecord>
            + Compare<SeqRecord>
            + Compare<GenericDecoded<O>>,
        O::StoredKey: dryice::RecordKey + Clone,
    {
        Builder::new().sort_by(order).max_buffer_items(1).build()
    }

    struct ExactEncodedLength;
    impl<R: SeqRecordParts + ?Sized> Compare<R> for ExactEncodedLength {
        fn compare(&self, a: &R, b: &R) -> Ordering {
            LENGTH_ORDER.compare(a, b)
        }
    }
    impl KeyedOrder for ExactEncodedLength {
        type StoredKey = Bytes8Key;
        fn compare_keys(&self, a: &Bytes8Key, b: &Bytes8Key) -> Ordering {
            a.cmp(b)
        }
    }
    impl<R: SeqRecordParts + ?Sized> DeriveKey<R> for ExactEncodedLength {
        fn derive_key(&self, item: &R) -> Bytes8Key {
            LENGTH_ORDER.derive_key(item)
        }
    }
    impl CompatibleWith<DryIceCodec<TwoBitExactCodec>> for ExactEncodedLength {}

    #[test]
    fn arbitrary_key_and_nonraw_single_order() {
        let _eight = arbitrary_key_sorter(LENGTH_ORDER);
        let _sixteen = arbitrary_key_sorter(NAME_ORDER);
        let _packed = arbitrary_key_sorter(ILLUMINA_ORDER);
        macro_rules! run {
            ($sorter:expr) => {{
                let mut sorter = $sorter;
                for sequence in ["AAA", "A", "AA"] {
                    sorter
                        .push(SeqRecord::new("r", sequence, "!".repeat(sequence.len())))
                        .unwrap();
                }
                let out: Vec<_> = sorter.finish().unwrap().collect::<Result<_, _>>().unwrap();
                assert_eq!(
                    out.iter().map(|r| r.sequence().len()).collect::<Vec<_>>(),
                    [1, 2, 3]
                );
            }};
        }
        run!(
            Builder::new()
                .codec(DryIceCodec::new().two_bit_exact())
                .sort_by_unkeyed(ExactEncodedLength)
                .max_buffer_items(1)
                .build()
        );
        run!(
            Builder::new()
                .sort_by(ExactEncodedLength)
                .codec(DryIceCodec::new().two_bit_exact())
                .max_buffer_items(1)
                .build()
        );
    }

    type SequentialBuilder<O, C, L, D, S, M> =
        Builder<spillover::sorter::Builder<O, C, L, (), D, spillover::chunk::Sequential>, S, M>;

    const fn sequential<O, C, L, D, S, M>(_: &SequentialBuilder<O, C, L, D, S, M>) {}

    #[test]
    fn named_helpers_preserve_algorithm_selection_and_codec_defaults() {
        fn contains<T>(value: &T, expected: &str) {
            let name = std::any::type_name_of_val(value);
            assert!(name.contains(expected), "{name} lacks {expected}");
        }
        let illumina = Builder::new().sort_by_illumina();
        contains(&illumina, "RadixThenRefine<38>");
        let _ = illumina.build();
        let paired = Builder::new().sort_by_paired_end();
        contains(&paired, "RadixThenRefine<64>");
        let _ = paired.build();
        let long = Builder::new().sort_by_long_read();
        contains(&long, "RadixThenRefine<128>");
        let _ = long.build();
        let exact = Builder::new().sort_by_exact_sequence();
        sequential(&exact);
        let _ = exact.build();
        let _ = Builder::new().sort_by_name().build();
        let _ = Builder::new().sort_by_length().build();
        let pairs = Builder::new().sort_by_illumina_pairs();
        sequential(&pairs);
        let _ = pairs.build();
        let exact_override = Builder::new()
            .chunk_sort(spillover_bio::radix::RadixThenRefine::<38>)
            .sort_by_exact_sequence();
        sequential(&exact_override);
        let pair_override = Builder::new()
            .chunk_sort(spillover_bio::radix::RadixThenRefine::<38>)
            .sort_by_illumina_pairs();
        sequential(&pair_override);
        let _ = Builder::new()
            .codec(DryIceCodec::new().two_bit_exact())
            .sort_by_illumina()
            .build();
        let _ = Builder::new()
            .sort_by_illumina()
            .codec(DryIceCodec::new().two_bit_exact())
            .build();
        let _ = Builder::new().sort_by_pair_sequence_exact().build();
        let _ = Builder::new().sort_by_pair_name().build();
        let _ = Builder::new()
            .codec(DryIceCodec::new().with_block_records(2).pairs())
            .sort_by_pair_name()
            .build();
        let _ = Builder::new()
            .sort_by_pair_name()
            .codec(DryIceCodec::new().with_block_records(3).pairs())
            .build();
        let _ = Builder::new()
            .codec(DryIceCodec::new().with_block_records(2).pairs())
            .sort_by_illumina_pairs()
            .build();
        let _ = Builder::new()
            .sort_by_illumina_pairs()
            .codec(DryIceCodec::new().with_block_records(3).pairs())
            .build();
        let name = Builder::new()
            .chunk_sort(spillover_bio::radix::RadixThenRefine::<38>)
            .sort_by_name();
        contains(&name, "RadixThenRefine<38>");
        let length = Builder::new()
            .chunk_sort(spillover_bio::radix::RadixThenRefine::<38>)
            .sort_by_length();
        contains(&length, "RadixThenRefine<38>");
        let pairname = Builder::new()
            .chunk_sort(spillover_bio::radix::RadixThenRefine::<38>)
            .sort_by_pair_name();
        contains(&pairname, "RadixThenRefine<38>");
    }

    #[test]
    fn record_dedup_is_reachable() {
        macro_rules! run {
            ($builder:expr) => {{
                let mut sorter = $builder.max_buffer_items(1).build();
                for name in ["b", "a", "a"] {
                    sorter.push(SeqRecord::new(name, "A", "!")).unwrap();
                }
                let out: Vec<_> = sorter.finish().unwrap().collect::<Result<_, _>>().unwrap();
                assert_eq!(
                    out.iter().map(|r| r.name()).collect::<Vec<_>>(),
                    [b"a".as_slice(), b"b".as_slice()]
                );
            }};
        }
        run!(Builder::new().sort_by_name().dedup_by_name());
        run!(Builder::new().sort_by_unkeyed(NAME_ORDER).dedup_by_name());
        let mut arena = SeqRecordArena::new();
        let mut sorter = Builder::new()
            .sort_by_name()
            .dedup_by_name()
            .max_buffer_items(1)
            .arena(&mut arena)
            .build();
        for name in [b"a".as_slice(), b"a".as_slice()] {
            let view = SeqRecordView::new(name, b"A", b"!");
            sorter.push(&view).unwrap();
        }
        let out: Vec<_> = sorter.finish().unwrap().collect::<Result<_, _>>().unwrap();
        assert_eq!(out.len(), 1);
        let _ = Builder::new()
            .sort_by_unkeyed(spillover_bio::sort::UnkeyedSequenceOrder.then_by_quality())
            .dedup_by_sequence_and_quality()
            .build();
    }

    #[test]
    fn mixed_orphan_units_preserve_mates_across_spills() {
        fn rec(name: &str, seq: &str) -> SeqRecord {
            SeqRecord::new(name, seq, "!".repeat(seq.len()))
        }
        fn units() -> Vec<ReadPair<SeqRecord, Option<SeqRecord>>> {
            let complete =
                ReadPair::from_optional_mates(Some(rec("a", "AA")), Some(rec("mate", "G")));
            let first_only = ReadPair::from_optional_mates(Some(rec("b", "CC")), None);
            let second_only = ReadPair::from_optional_mates(None, Some(rec("c", "TT")));
            let empty: Option<ReadPair<SeqRecord, Option<SeqRecord>>> =
                ReadPair::from_optional_mates(None, None);
            assert!(empty.is_none());
            [second_only, empty, complete, first_only]
                .into_iter()
                .flatten()
                .collect()
        }
        macro_rules! sorted {
            ($sorter:expr) => {{
                let mut sorter = $sorter;
                for unit in units() {
                    sorter.push(unit).unwrap();
                }
                let records: Vec<_> = sorter.finish().unwrap().collect::<Result<_, _>>().unwrap();
                records
                    .iter()
                    .map(|p| {
                        (
                            p.r1().name().to_vec(),
                            p.r1().sequence().to_vec(),
                            p.r2().as_ref().map(|r| r.name().to_vec()),
                        )
                    })
                    .collect::<Vec<_>>()
            }};
        }
        let ordinary = sorted!(
            Builder::new()
                .sort_by_unkeyed(ORPHAN_PAIR_NAME_ORDER)
                .codec(DryIceCodec::new().orphan_pairs())
                .max_buffer_items(1)
                .build()
        );
        let keyed = sorted!(
            Builder::new()
                .sort_by(ILLUMINA_ORPHAN_PAIR_ORDER)
                .codec(DryIceCodec::new().orphan_pairs())
                .max_buffer_items(1)
                .build()
        );
        let expected = vec![
            (b"a".to_vec(), b"AA".to_vec(), Some(b"mate".to_vec())),
            (b"b".to_vec(), b"CC".to_vec(), None),
            (b"c".to_vec(), b"TT".to_vec(), None),
        ];
        assert_eq!(ordinary, expected);
        assert_eq!(keyed, expected);
    }

    #[test]
    fn memory_only_existing_builder_infers_input_and_needs_no_codec_grant() {
        let mut owned = InMemoryBuilder::new().sort_by(ExactEncodedLength).build();
        owned.push(SeqRecord::new("x", "AA", "!!")).unwrap();
        owned.push(SeqRecord::new("y", "A", "!")).unwrap();
        let output: Vec<_> = owned.finish().collect::<Result<_, _>>().unwrap();
        assert_eq!(output[0].sequence(), b"A");
        let mut arena = SeqRecordArena::new();
        let mut borrowed = InMemoryBuilder::new()
            .sort_by(BorrowedLength)
            .arena(&mut arena)
            .build();
        let view = SeqRecordView::new(b"r", b"AC", b"!!");
        borrowed.push(&view).unwrap();
        let result: Vec<_> = borrowed.finish().collect::<Result<_, _>>().unwrap();
        assert_eq!(result[0].sequence(), b"AC");
    }
}

#[derive(Clone, Copy)]
struct SingleLength;

impl<T> CompatibleWith<FastqCodec<T>> for SingleLength {}

impl<R: SeqRecordParts> Compare<R> for SingleLength {
    fn compare(&self, left: &R, right: &R) -> Ordering {
        LENGTH_ORDER.compare(left, right)
    }
}

impl KeyedOrder for SingleLength {
    type StoredKey = Bytes8Key;

    fn compare_keys(&self, left: &Bytes8Key, right: &Bytes8Key) -> Ordering {
        left.cmp(right)
    }
}

impl<R: SeqRecordParts> DeriveKey<R> for SingleLength {
    fn derive_key(&self, input: &R) -> Bytes8Key {
        LENGTH_ORDER.derive_key(input)
    }
}

impl<R: SeqRecordParts> EstimateKeyMemory<R> for SingleLength {
    fn estimate_key_memory(&self, _: &R) -> KeyMemory {
        KeyMemory::NONE
    }
}

#[test]
fn one_grant_for_owned_limits_order_directions_and_measured_arena() {
    let codec = DryIceCodec::new().checked_fastq();
    let long = SeqRecord::new("long", "AC", "II");
    let short = SeqRecord::new("short", "T", "!");
    let mut ordinary = Builder::new().sort_by(SingleLength).build();
    ordinary.push(long.clone()).expect("ordinary input");
    let first: SeqRecord = ordinary
        .finish()
        .expect("merge")
        .next()
        .expect("first")
        .expect("decode");
    assert_eq!(first, long);
    let long = long.try_into_fastq().expect("long");
    let short = short.try_into_fastq().expect("short");

    macro_rules! verify {
        ($builder:expr, $expected:expr) => {{
            let mut sorter = $builder.build();
            sorter.push(long.clone()).expect("long");
            sorter.push(short.clone()).expect("short");
            let mut records = sorter.finish().expect("finish sort");
            let result: SeqRecord<HasQuality> = records.next().expect("first").expect("decode");
            assert_eq!(result, $expected);
            assert!(matches!(records.next(), Some(Ok(_))));
            assert!(records.next().is_none());
        }};
    }
    let keyed = Builder::new().sort_by(SingleLength).codec(codec);
    verify!(keyed.measured_budget(1), short);
    let reversed = Builder::new().codec(codec).sort_by(Reverse(SingleLength));
    verify!(reversed.max_buffer_items(1), long);
    let unkeyed = Builder::new().codec(codec).sort_by_unkeyed(SingleLength);
    verify!(unkeyed.max_buffer_items(1), short);
    let reversed = Builder::new()
        .sort_by_unkeyed(Reverse(SingleLength))
        .codec(codec);
    verify!(reversed.measured_budget(1), long);

    let mut arena = SeqRecordArena::new();
    let row = sort_checked_reads(Reverse(SingleLength), &mut arena).expect("checked window");
    assert_eq!(row.name(), b"long");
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
