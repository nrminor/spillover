use std::cmp::Ordering;

use spillover::{
    chunk::Sequential,
    compare::{Compare, Natural},
    dedup::NoDedup,
    key::{DeriveKey, KeyedOrder, SortKey},
    sorter::{
        Builder as CoreBuilder, ByteLimit, HasCodec, HasOrder, Keyed as CoreKeyed,
        Unkeyed as CoreUnkeyed,
    },
};

use super::*;
use crate::{DryIceCodec, SeqRecord, SeqRecordArena};

fn make_record(name: &[u8], seq: &[u8], qual: &[u8]) -> SeqRecord {
    SeqRecord::new(name, seq, qual)
}

#[test]
fn sequence_quality_key_extracts_tuple() {
    let rec = make_record(b"r1", b"ACGT", b"!!!!");
    let (seq, qual) = SequenceQualityKey.key(&rec);
    assert_eq!(seq, b"ACGT");
    assert_eq!(qual, b"!!!!");
}

#[test]
fn sequence_quality_key_extracts_from_record_views() {
    let rec = make_record(b"r1", b"ACGT", b"!!!!");
    let view = rec.as_view();

    let (seq, qual) = SequenceQualityKey.key(&view);

    assert_eq!(seq, b"ACGT");
    assert_eq!(qual, b"!!!!");
}

#[test]
fn sequence_quality_key_sorts_by_sequence_first() {
    let a = make_record(b"r1", b"AAAA", b"IIII");
    let b = make_record(b"r2", b"CCCC", b"!!!!");

    let cmp = SequenceQualityKey.item_cmp(&Natural);
    assert_eq!(
        cmp(&a, &b),
        Ordering::Less,
        "AAAA < CCCC regardless of quality"
    );
}

#[test]
fn sequence_quality_key_tiebreaks_by_quality() {
    let a = make_record(b"r1", b"ACGT", b"IIII");
    let b = make_record(b"r2", b"ACGT", b"!!!!");

    let cmp = SequenceQualityKey.item_cmp(&Natural);
    assert_eq!(
        cmp(&a, &b),
        Ordering::Greater,
        "same sequence, IIII > !!!! in ASCII"
    );
}

#[test]
fn sequence_quality_key_equal_when_both_match() {
    let a = make_record(b"r1", b"ACGT", b"!!!!");
    let b = make_record(b"r2", b"ACGT", b"!!!!");

    let cmp = SequenceQualityKey.item_cmp(&Natural);
    assert_eq!(
        cmp(&a, &b),
        Ordering::Equal,
        "same sequence and quality should be equal regardless of name"
    );
}

#[test]
fn sequence_quality_key_can_sort_records() {
    let mut records = [
        make_record(b"r1", b"ACGT", b"!!!!"),
        make_record(b"r2", b"ACGT", b"IIII"),
        make_record(b"r3", b"AAAA", b"!!!!"),
    ];

    let cmp = SequenceQualityKey.item_cmp(&Natural);
    records.sort_by(cmp);

    assert_eq!(records[0].sequence(), b"AAAA");
    assert_eq!(records[1].quality(), b"!!!!");
    assert_eq!(records[2].quality(), b"IIII");
}

#[test]
fn name_key_extracts_name() {
    let rec = make_record(b"read_001", b"ACGT", b"!!!!");
    assert_eq!(NameKey.key(&rec), b"read_001");
}

#[test]
fn name_key_extracts_from_record_views() {
    let rec = make_record(b"read_001", b"ACGT", b"!!!!");
    assert_eq!(NameKey.key(&rec.as_view()), b"read_001");
}

#[test]
fn name_key_sorts_lexicographically() {
    let a = make_record(b"aaa", b"ACGT", b"!!!!");
    let b = make_record(b"bbb", b"ACGT", b"!!!!");

    let cmp = NameKey.item_cmp(&Natural);
    assert_eq!(cmp(&a, &b), Ordering::Less);
}

#[test]
fn length_key_extracts_length() {
    let rec = make_record(b"r1", b"ACGTACGT", b"!!!!!!!!");
    assert_eq!(LengthKey.key(&rec), 8);
}

#[test]
fn length_key_extracts_from_record_views() {
    let rec = make_record(b"r1", b"ACGTACGT", b"!!!!!!!!");
    assert_eq!(LengthKey.key(&rec.as_view()), 8);
}

#[test]
fn length_key_empty_sequence() {
    let rec = make_record(b"r1", b"", b"");
    assert_eq!(LengthKey.key(&rec), 0);
}

#[test]
fn length_key_sorts_by_length() {
    let short = make_record(b"r1", b"AC", b"!!");
    let long = make_record(b"r2", b"ACGTACGT", b"!!!!!!!!");

    let cmp = LengthKey.item_cmp(&Natural);
    assert_eq!(cmp(&short, &long), Ordering::Less);
}

#[test]
fn sort_keys_are_copy() {
    fn assert_copy<T: Copy>() {}
    assert_copy::<SequenceQualityKey>();
    assert_copy::<NameKey>();
    assert_copy::<LengthKey>();
}

#[test]
fn builder_accepts_arena_storage_mode() {
    let mut arena: SeqRecordArena = SeqRecordArena::new();

    let _builder = Builder::new().sort_by_illumina().arena(&mut arena);
}

#[test]
fn illumina_order_produces_correct_key() {
    let rec = make_record(b"r1", b"ACGT", b"!!!!");
    let key = ILLUMINA_ORDER.derive_key(&rec);
    let expected = crate::key::PackedSequenceKey::<38>::from_sequence(b"ACGT");
    assert_eq!(key, expected);
}

#[test]
fn sort_by_exact_sequence_selects_unkeyed_sequence_order() {
    fn assert_builder_type<T>(_: &T) {}

    let builder = Builder::new().sort_by_exact_sequence();

    assert_builder_type::<
        Builder<
            CoreBuilder<
                HasOrder<UnkeyedSequenceOrder>,
                HasCodec<DryIceCodec>,
                ByteLimit,
                (),
                NoDedup,
                Sequential,
            >,
            builder::OwnedStorage,
            CoreUnkeyed,
        >,
    >(&builder);
}

#[test]
fn sort_by_exact_sequence_overrides_chunk_sorter_to_sequential() {
    fn assert_builder_type<T>(_: &T) {}

    let builder = Builder::new()
        .chunk_sort(RadixThenRefine::<38>)
        .sort_by_exact_sequence();

    assert_builder_type::<
        Builder<
            CoreBuilder<
                HasOrder<UnkeyedSequenceOrder>,
                HasCodec<DryIceCodec>,
                ByteLimit,
                (),
                NoDedup,
                Sequential,
            >,
            builder::OwnedStorage,
            CoreUnkeyed,
        >,
    >(&builder);
}

#[test]
fn reverse_sequence_order_uses_sequential_by_default() {
    fn assert_builder_type<T>(_: &T) {}

    let builder = Builder::new().sort_by(Reverse(ILLUMINA_ORDER));

    assert_builder_type::<
        Builder<
            CoreBuilder<
                HasOrder<Reverse<SequenceOrder<38>>>,
                HasCodec<DryIceCodec>,
                ByteLimit,
                (),
                NoDedup,
                Sequential,
            >,
            builder::OwnedStorage,
            CoreKeyed,
        >,
    >(&builder);
}

#[test]
fn compatible_chunk_sorters_build() {
    let _illumina = Builder::new()
        .sort_by_illumina()
        .codec(DryIceCodec::new())
        .max_buffer_items(1)
        .build();

    let _exact = Builder::new()
        .sort_by_exact_sequence()
        .codec(DryIceCodec::new())
        .max_buffer_items(1)
        .build();

    let _reverse = Builder::new()
        .sort_by(Reverse(ILLUMINA_ORDER))
        .codec(DryIceCodec::new())
        .max_buffer_items(1)
        .build();
}

#[test]
fn name_order_produces_correct_key() {
    let rec = make_record(b"read_001", b"ACGT", b"!!!!");
    let key = NameOrder.derive_key(&rec);
    let mut expected = [0u8; 16];
    expected[..8].copy_from_slice(b"read_001");
    assert_eq!(key, dryice::Bytes16Key(expected));
}

#[test]
fn name_order_truncates_long_names() {
    let rec = make_record(b"a_very_long_name_that_exceeds_16_bytes", b"ACGT", b"!!!!");
    let key = NameOrder.derive_key(&rec);
    assert_eq!(&key.0, b"a_very_long_name");
}

#[test]
fn length_order_produces_correct_key() {
    let rec = make_record(b"r1", b"ACGTACGT", b"!!!!!!!!");
    let key = LengthOrder.derive_key(&rec);
    assert_eq!(key, dryice::Bytes8Key(8u64.to_be_bytes()));
}

#[test]
fn length_order_big_endian_preserves_ord() {
    let short = make_record(b"r1", b"AC", b"!!");
    let long = make_record(b"r2", b"ACGTACGT", b"!!!!!!!!");
    let key_short = LengthOrder.derive_key(&short);
    let key_long = LengthOrder.derive_key(&long);
    assert!(
        key_short < key_long,
        "big-endian u64 should preserve ordering"
    );
}

#[test]
fn sequence_order_refines_stored_key_ties_with_quality() {
    let order = ILLUMINA_ORDER;

    let a = make_record(b"r1", b"ACGT", b"IIII");
    let b = make_record(b"r2", b"ACGT", b"!!!!");

    let ka = order.derive_key(&a);
    let kb = order.derive_key(&b);

    assert_eq!(order.compare_keys(&ka, &kb), Ordering::Equal);
    assert_eq!(order.compare(&a, &b), Ordering::Equal);
    let refined = order.then_by_quality();
    assert_eq!(
        refined.compare(&a, &b),
        Ordering::Greater,
        "same sequence, IIII > !!!! under the complete order"
    );

    let c = make_record(b"r3", b"ACGT", b"IIII");
    let complete = refined.then_by_name();
    assert_eq!(refined.compare(&a, &c), Ordering::Equal);
    assert_eq!(complete.compare(&a, &c), Ordering::Less);
    assert_eq!(complete.compare(&a, &b), Ordering::Greater);
    assert_eq!(complete.derive_key(&c), ka);
}

#[test]
fn reverse_flips_key_ordering() {
    let order = Reverse(ILLUMINA_ORDER);

    let a = make_record(b"r1", b"AAAA", b"!!!!");
    let b = make_record(b"r2", b"TTTT", b"!!!!");

    let ka = order.derive_key(&a);
    let kb = order.derive_key(&b);

    assert_eq!(
        order.compare_keys(&ka, &kb),
        Ordering::Greater,
        "reversed: AAAA key should be greater than TTTT key"
    );
}

#[test]
fn reverse_preserves_record_key() {
    let rec = make_record(b"r1", b"ACGT", b"!!!!");
    let forward_key = ILLUMINA_ORDER.derive_key(&rec);
    let reverse_key = Reverse(ILLUMINA_ORDER).derive_key(&rec);
    assert_eq!(
        forward_key, reverse_key,
        "reverse should not change the record key"
    );
}

#[test]
fn exact_sequence_order_requires_raw_compared_fields() {
    let codec = DryIceCodec::new().omit_names();
    let _forward = Builder::new()
        .sort_by_unkeyed(UnkeyedSequenceOrder)
        .codec(codec)
        .build();
    let _reverse = Builder::new()
        .sort_by_unkeyed(Reverse(UnkeyedSequenceOrder))
        .codec(codec)
        .build();
    let _nested_reverse = Builder::new()
        .sort_by_unkeyed(Reverse(Reverse(UnkeyedSequenceOrder)))
        .codec(codec)
        .build();
}

#[test]
fn accelerated_sequence_order_retains_codec_choices() {
    let codec = DryIceCodec::new()
        .two_bit_lossy_n()
        .binned_quality()
        .omit_names();
    let _forward = Builder::new().sort_by(ILLUMINA_ORDER).codec(codec).build();
    let _reverse = Builder::new()
        .sort_by(Reverse(ILLUMINA_ORDER))
        .codec(codec)
        .build();
}

#[test]
fn all_orders_are_copy() {
    fn assert_copy<T: Copy>() {}
    assert_copy::<SequenceOrder<38>>();
    assert_copy::<SequenceOrder<64>>();
    assert_copy::<SequenceOrder<128>>();
    assert_copy::<NameOrder>();
    assert_copy::<LengthOrder>();
    assert_copy::<UnkeyedSequenceOrder>();
    assert_copy::<UnkeyedNameOrder>();
    assert_copy::<UnkeyedLengthOrder>();
    assert_copy::<Reverse<SequenceOrder<38>>>();
}

#[test]
fn unkeyed_from_keyed() {
    let _: UnkeyedSequenceOrder = ILLUMINA_ORDER.unkeyed();
    let _: UnkeyedNameOrder = NameOrder.unkeyed();
    let _: UnkeyedLengthOrder = LengthOrder.unkeyed();
}
