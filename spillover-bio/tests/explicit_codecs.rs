//! Construction follows the selected run format rather than an order's input default.

use spillover_bio::experimental::{Builder, CompatibleWith};
use std::{cmp::Ordering, io::Read};

use dryice::{Bytes8Key, NameCodec, QualityCodec, SequenceCodec, TwoBitExactCodec};
use spillover::{
    compare::Compare,
    key::{DeriveKey, EstimateKeyMemory, KeyMemory, KeyedOrder},
};
use spillover_bio::{
    DryIceCodec, ReadPair, SeqRecord, SeqRecordArena, SeqRecordParts, SeqRecordView,
    codec::{DecodedRecord, PairCodec},
    sort::{
        ILLUMINA_ORDER, ILLUMINA_ORPHAN_PAIR_ORDER, ILLUMINA_PAIR_ORDER, LENGTH_ORDER, NAME_ORDER,
        ORPHAN_PAIR_NAME_ORDER, PAIR_NAME_ORDER, Reverse,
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

impl Compare<SeqRecordView<'_>> for BorrowedLength {
    fn compare(&self, left: &SeqRecordView<'_>, right: &SeqRecordView<'_>) -> Ordering {
        LENGTH_ORDER.compare(left, right)
    }
}

impl<R: Read, S: SequenceCodec, Q: QualityCodec, N: NameCodec, K>
    Compare<DecodedRecord<R, S, Q, N, K>> for BorrowedLength
where
    DecodedRecord<R, S, Q, N, K>: spillover_bio::SeqRecordParts,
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

impl EstimateKeyMemory<SeqRecordView<'_>> for BorrowedLength {
    fn estimate_key_memory(&self, _: &SeqRecordView<'_>) -> KeyMemory {
        KeyMemory::NONE
    }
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
    use spillover_bio::experimental::{
        Builder, CompatibleWith, in_memory::Builder as InMemoryBuilder,
    };
    use spillover_bio::{
        DryIceCodec, ReadPair, SeqRecord, SeqRecordArena, SeqRecordParts,
        sort::{
            ILLUMINA_ORDER, ILLUMINA_ORPHAN_PAIR_ORDER, LENGTH_ORDER, NAME_ORDER,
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
    where
        DecodedRecord<R, S, Q, N, K>: spillover_bio::SeqRecordParts,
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
        let exact = Builder::new().sort_by_sequence_exact();
        sequential(&exact);
        let _ = exact.build();
        let _ = Builder::new().sort_by_name().build();
        let _ = Builder::new().sort_by_length().build();
        let pairs = Builder::new().sort_by_illumina_pairs();
        sequential(&pairs);
        let _ = pairs.build();
        let exact_override = Builder::new()
            .chunk_sort(spillover_bio::radix::RadixThenRefine::<38>)
            .sort_by_sequence_exact();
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
            .sort_by_sequence_exact()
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
