//! Check paired-read ordering and record behavior.

use spillover_bio::sort::{
    ILLUMINA_ORPHAN_PAIR_ORDER, ORPHAN_PAIR_LENGTHS_ORDER, ORPHAN_PAIR_NAME_ORDER,
    ORPHAN_PAIR_QUALITY_ORDER, ORPHAN_PAIR_SEQUENCE_EXACT_ORDER, OrphanPairSequenceOrder,
};
use std::{cmp::Ordering, mem::size_of};

use get_size2::GetSize;
use proptest::prelude::*;
use spillover::{
    compare::{Compare, Reverse},
    key::{DeriveKey, EstimateKeyMemory, KeyedOrder},
};
use spillover_bio::{
    key::PackedSequenceKey,
    record::{ReadPair, SeqRecord, SeqRecordView},
    sort::{
        ILLUMINA_250_PAIR_ORDER, ILLUMINA_PAIR_ORDER, PAIR_LENGTHS_ORDER, PAIR_NAME_ORDER,
        PAIR_QUALITY_ORDER, PAIR_SEQUENCE_EXACT_ORDER, PairSequenceOrder,
    },
};

fn pair(fields: [&[u8]; 6]) -> ReadPair<SeqRecord> {
    let [seq1, seq2, qual1, qual2, name1, name2] = fields;
    let r1 = SeqRecord::new(name1, seq1, qual1);
    let r2 = SeqRecord::new(name2, seq2, qual2);
    ReadPair::from_mates(r1, r2)
}

fn optional_views(
    fields: [&[u8]; 6],
) -> Option<ReadPair<SeqRecordView<'_>, Option<SeqRecordView<'_>>>> {
    let [
        sequence,
        mate_sequence,
        quality,
        mate_quality,
        name,
        mate_name,
    ] = fields;
    let first = SeqRecordView::new(name, sequence, quality);
    let second = SeqRecordView::new(mate_name, mate_sequence, mate_quality);
    ReadPair::from_optional_mates(Some(first), Some(second))
}

#[test]
fn tolerant_exact_order_uses_field_major_priority() {
    let baseline = [b"M".as_slice(); 6];
    let left = optional_views(baseline).expect("leading read");
    let order = ORPHAN_PAIR_SEQUENCE_EXACT_ORDER;
    for position in 0..6 {
        let mut fields = baseline;
        fields[position] = b"N";
        for later in &mut fields[position + 1..] {
            *later = b"A";
        }
        let right = optional_views(fields).expect("leading read");
        let sequence = if position < 2 {
            Ordering::Less
        } else {
            Ordering::Equal
        };
        let quality = if position < 4 {
            Ordering::Less
        } else {
            Ordering::Equal
        };
        let refined = order.then_by_quality();
        assert_eq!(order.compare(&left, &right), sequence);
        assert_eq!(order.compare(&right, &left), sequence.reverse());
        assert_eq!(refined.compare(&left, &right), quality);
        assert_eq!(refined.compare(&right, &left), quality.reverse());
        let complete = refined.then_by_name();
        assert_eq!(complete.compare(&left, &right), Ordering::Less);
        assert_eq!(complete.compare(&right, &left), Ordering::Greater);
    }

    let first_late = SeqRecordView::new(b"z", b"A", b"z");
    let first_early = SeqRecordView::new(b"a", b"A", b"a");
    let empty = SeqRecordView::new(b"", b"", b"");
    let absent = ReadPair::from_optional_mates(Some(first_late), None).expect("single");
    let present = ReadPair::from_optional_mates(Some(first_early), Some(empty)).expect("pair");
    assert_eq!(order.compare(&absent, &present), Ordering::Less);
    let greater_first = SeqRecordView::new(b"a", b"C", b"a");
    let greater = ReadPair::from_optional_mates(Some(greater_first), None).expect("single");
    assert_eq!(order.compare(&greater, &present), Ordering::Greater);
}

#[test]
fn tolerant_matewise_orders_project_only_their_selected_fields() {
    let baseline =
        optional_views([b"AA", b"CCC", b"bb", b"ddd", b"b", b"d"]).expect("leading read");
    let other_names =
        optional_views([b"TT", b"GGG", b"zz", b"aaa", b"c", b"a"]).expect("leading read");
    let other_qualities =
        optional_views([b"TT", b"GGG", b"cc", b"aaa", b"z", b"a"]).expect("leading read");
    let other_lengths =
        optional_views([b"TTT", b"G", b"aaa", b"z", b"z", b"a"]).expect("leading read");
    assert_eq!(
        ORPHAN_PAIR_NAME_ORDER.compare(&baseline, &other_names),
        Ordering::Less
    );
    assert_eq!(
        ORPHAN_PAIR_QUALITY_ORDER.compare(&baseline, &other_qualities),
        Ordering::Less
    );
    assert_eq!(
        ORPHAN_PAIR_LENGTHS_ORDER.compare(&baseline, &other_lengths),
        Ordering::Less
    );
    let second_names =
        optional_views([b"TT", b"GGG", b"zz", b"aaa", b"b", b"e"]).expect("leading read");
    let second_qualities =
        optional_views([b"TT", b"GGG", b"bb", b"eee", b"z", b"a"]).expect("leading read");
    let second_lengths =
        optional_views([b"TT", b"GGGG", b"zz", b"aaaa", b"z", b"a"]).expect("leading read");
    assert_eq!(
        ORPHAN_PAIR_NAME_ORDER.compare(&baseline, &second_names),
        Ordering::Less
    );
    assert_eq!(
        ORPHAN_PAIR_QUALITY_ORDER.compare(&baseline, &second_qualities),
        Ordering::Less
    );
    assert_eq!(
        ORPHAN_PAIR_LENGTHS_ORDER.compare(&baseline, &second_lengths),
        Ordering::Less
    );
    let same_names =
        optional_views([b"TT", b"GG", b"zz", b"aa", b"b", b"d"]).expect("leading read");
    let same_qualities =
        optional_views([b"TT", b"GGG", b"bb", b"ddd", b"z", b"a"]).expect("leading read");
    let same_lengths =
        optional_views([b"TT", b"GGG", b"zz", b"aaa", b"z", b"a"]).expect("leading read");
    assert_eq!(
        ORPHAN_PAIR_NAME_ORDER.compare(&baseline, &same_names),
        Ordering::Equal
    );
    assert_eq!(
        ORPHAN_PAIR_QUALITY_ORDER.compare(&baseline, &same_qualities),
        Ordering::Equal
    );
    assert_eq!(
        ORPHAN_PAIR_LENGTHS_ORDER.compare(&baseline, &same_lengths),
        Ordering::Equal
    );
}

#[test]
fn optional_assembly_returns_none_when_no_read_exists() {
    let absent: Option<SeqRecord> = None;
    assert_eq!(ReadPair::from_optional_mates(absent.clone(), absent), None);
    let first = SeqRecord::new("first", "A", "!");
    let second = SeqRecord::new("second", "C", "#");
    let strict = ReadPair::from_mates(first.clone(), second.clone());
    assert_eq!(strict.into_mates(), (first.clone(), second.clone()));
    let both = ReadPair::from_optional_mates(Some(first.clone()), Some(second.clone()))
        .expect("both reads form a unit");
    assert_eq!(both.into_mates(), (first.clone(), Some(second.clone())));
    let first_only =
        ReadPair::from_optional_mates(Some(first.clone()), None).expect("first read forms a unit");
    assert_eq!(first_only.into_mates(), (first, None));
    let second_only = ReadPair::from_optional_mates(None, Some(second.clone()))
        .expect("second read forms a unit");
    assert_eq!(second_only.into_mates(), (second, None));
}

#[test]
fn strict_constructor_keeps_cross_argument_inference() {
    let pair = ReadPair::from_mates("first".into(), String::from("second"));
    assert_eq!(
        pair.into_mates(),
        (String::from("first"), String::from("second"))
    );
}

#[test]
fn tolerant_sequence_order_refines_collisions_and_interleaves_units() {
    let make = |first: &str, second: Option<&str>| {
        let first = SeqRecord::new(first, first, "!".repeat(first.len()));
        let second = second.map(|value| SeqRecord::new(value, value, "!".repeat(value.len())));
        ReadPair::from_optional_mates(Some(first), second).expect("leading read")
    };
    let single_a = make("A", None);
    let cytosine_pair = make("A", Some("C"));
    let guanine_pair = make("A", Some("G"));
    let single_c = make("C", None);
    let exact = ORPHAN_PAIR_SEQUENCE_EXACT_ORDER;
    assert_eq!(exact.compare(&single_a, &cytosine_pair), Ordering::Less);
    assert_eq!(exact.compare(&cytosine_pair, &guanine_pair), Ordering::Less);
    assert_eq!(exact.compare(&guanine_pair, &single_c), Ordering::Less);
    let packed = OrphanPairSequenceOrder::<1>;
    let lower = make("a", None);
    let ambiguous = make("N", None);
    for other in [&lower, &ambiguous] {
        assert_eq!(packed.derive_key(&single_a), packed.derive_key(other));
        assert_eq!(
            packed.compare(&single_a, other),
            exact.compare(&single_a, other)
        );
    }
}

#[test]
fn tolerant_packed_key_uses_leading_sequence_and_refines_collisions() {
    let make = |sequence: &str, mate: Option<&str>| {
        let first = SeqRecord::new("first", sequence, "!".repeat(sequence.len()));
        let second = mate.map(|value| SeqRecord::new("second", value, "#".repeat(value.len())));
        ReadPair::from_optional_mates(Some(first), second).expect("leading read")
    };
    let order = OrphanPairSequenceOrder::<1>;
    let reverse = Reverse(order);
    let single = make("C", None);
    let pair = make("C", Some("TTTT"));
    let other_mate = make("C", Some("AAAA"));
    let expected = PackedSequenceKey::<1>::from_sequence(single.r1().sequence());
    assert_eq!(expected, PackedSequenceKey([0x40]));
    assert_eq!(order.derive_key(&single), expected);
    assert_eq!(order.derive_key(&pair), expected);
    assert_eq!(order.derive_key(&other_mate), expected);

    let ambiguous = make("N", None);
    let guanine = make("G", None);
    let ambiguous_key = order.derive_key(&ambiguous);
    let guanine_key = order.derive_key(&guanine);
    assert_eq!(ambiguous_key, PackedSequenceKey([0x00]));
    assert_eq!(guanine_key, PackedSequenceKey([0x80]));
    assert_eq!(
        ambiguous.r1().sequence().cmp(guanine.r1().sequence()),
        Ordering::Greater
    );
    assert_eq!(order.compare(&ambiguous, &guanine), Ordering::Less);
    assert_eq!(
        order.compare_keys(&ambiguous_key, &guanine_key),
        Ordering::Less
    );
    assert_eq!(
        reverse.compare_keys(&ambiguous_key, &guanine_key),
        Ordering::Greater
    );
    assert_eq!(reverse.compare(&ambiguous, &guanine), Ordering::Greater);

    for (short, long) in [("A", "AA"), ("AAAAC", "AAAAG")] {
        let left = make(short, None);
        let right = make(long, None);
        let left_key = order.derive_key(&left);
        let right_key = order.derive_key(&right);
        assert_eq!(left_key, PackedSequenceKey([0x00]));
        assert_eq!(left_key, right_key);
        assert_eq!(order.compare(&left, &right), Ordering::Less);
    }
}

#[test]
fn optional_pair_size_counts_only_present_heap_payloads() {
    let first = SeqRecord::new("first", "AC", "!!");
    let second = SeqRecord::new("second", "GTA", "###");
    let first_heap = first.get_size() - size_of::<SeqRecord>();
    let second_heap = second.get_size() - size_of::<SeqRecord>();
    let single = ReadPair::from_optional_mates(Some(first.clone()), None).expect("single");
    let both = ReadPair::from_optional_mates(Some(first), Some(second)).expect("pair");
    let inline = size_of::<ReadPair<SeqRecord, Option<SeqRecord>>>();
    assert_eq!(single.get_size(), inline + first_heap);
    assert_eq!(both.get_size(), inline + first_heap + second_heap);
}

#[test]
fn absent_second_is_distinct_from_present_empty_second() {
    let first = SeqRecordView::new(b"n", b"A", b"!");
    let empty = SeqRecordView::new(b"", b"", b"");
    let single = ReadPair::from_optional_mates(Some(first), None).expect("single");
    let pair = ReadPair::from_optional_mates(Some(first), Some(empty)).expect("pair");
    assert_eq!(
        ORPHAN_PAIR_SEQUENCE_EXACT_ORDER.compare(&single, &pair),
        Ordering::Less
    );
    assert_eq!(
        ORPHAN_PAIR_NAME_ORDER.compare(&single, &pair),
        Ordering::Less
    );
    assert_eq!(
        ORPHAN_PAIR_QUALITY_ORDER.compare(&single, &pair),
        Ordering::Less
    );
    assert_eq!(
        ORPHAN_PAIR_LENGTHS_ORDER.compare(&single, &pair),
        Ordering::Less
    );
    assert_eq!(
        ILLUMINA_ORPHAN_PAIR_ORDER.compare(&single, &pair),
        Ordering::Less
    );
}

#[test]
fn tolerant_pair_orders_preserve_complete_pair_order() {
    let left = pair([b"A", b"C", b"!", b"#", b"a", b"b"]);
    let right = pair([b"A", b"G", b"!", b"#", b"a", b"b"]);
    let (a, b) = left.clone().into_mates();
    let (c, d) = right.clone().into_mates();
    let left_optional = ReadPair::from_optional_mates(Some(a), Some(b)).expect("pair");
    let right_optional = ReadPair::from_optional_mates(Some(c), Some(d)).expect("pair");
    macro_rules! check {
        ($order:expr, $orphan:expr) => {
            assert_eq!(
                $order.compare(&left, &right),
                $orphan.compare(&left_optional, &right_optional)
            );
        };
    }
    check!(PAIR_SEQUENCE_EXACT_ORDER, ORPHAN_PAIR_SEQUENCE_EXACT_ORDER);
    check!(PAIR_NAME_ORDER, ORPHAN_PAIR_NAME_ORDER);
    check!(PAIR_QUALITY_ORDER, ORPHAN_PAIR_QUALITY_ORDER);
    check!(PAIR_LENGTHS_ORDER, ORPHAN_PAIR_LENGTHS_ORDER);
    check!(ILLUMINA_PAIR_ORDER, ILLUMINA_ORPHAN_PAIR_ORDER);
}

#[test]
fn exact_order_compares_every_field_in_selected_priority() {
    let baseline = [b"M".as_slice(); 6];
    let left = pair(baseline);
    for position in 0..6 {
        let mut fields = baseline;
        fields[position] = b"N";
        for later in &mut fields[position + 1..] {
            *later = b"A";
        }
        let right = pair(fields);
        let sequence = if position < 2 {
            Ordering::Less
        } else {
            Ordering::Equal
        };
        let quality = if position < 4 {
            Ordering::Less
        } else {
            Ordering::Equal
        };
        let refined = PAIR_SEQUENCE_EXACT_ORDER.then_by_quality();
        assert_eq!(PAIR_SEQUENCE_EXACT_ORDER.compare(&left, &right), sequence);
        assert_eq!(
            PAIR_SEQUENCE_EXACT_ORDER.compare(&right, &left),
            sequence.reverse()
        );
        assert_eq!(refined.compare(&left, &right), quality);
        assert_eq!(refined.compare(&right, &left), quality.reverse());
        let complete = refined.then_by_name();
        assert_eq!(complete.compare(&left, &right), Ordering::Less);
        assert_eq!(complete.compare(&right, &left), Ordering::Greater);
    }
    assert_eq!(
        PAIR_SEQUENCE_EXACT_ORDER.compare(&left, &left),
        Ordering::Equal
    );
}

#[test]
fn packed_order_refines_collisions_and_uses_r1_key() {
    let order = PairSequenceOrder::<1>;
    for (first, second) in [
        (b"A".as_slice(), b"a".as_slice()),
        (b"A".as_slice(), b"N".as_slice()),
        (b"A".as_slice(), b"AA".as_slice()),
        (b"AAAAA".as_slice(), b"AAAAC".as_slice()),
    ] {
        let left = pair([first, b"T", b"z", b"!", b"a", b"a"]);
        let right = pair([second, b"A", b"!", b"!", b"a", b"a"]);
        assert_eq!(order.derive_key(&left), order.derive_key(&right));
        assert_eq!(
            order.compare(&left, &right),
            PAIR_SEQUENCE_EXACT_ORDER.compare(&left, &right)
        );
    }
    let left = pair([b"A", b"T", b"z", b"!", b"a", b"a"]);
    let right = pair([b"C", b"A", b"!", b"!", b"a", b"a"]);
    assert_eq!(order.compare(&left, &right), Ordering::Less);
    let _estimate = order.estimate_key_memory(&left);
    let _ = ILLUMINA_PAIR_ORDER.derive_key(&left);
    let _ = ILLUMINA_250_PAIR_ORDER.derive_key(&left);
}

#[test]
fn matewise_orders_ignore_unrelated_fields() {
    let left = pair([b"A", b"AA", b"a", b"z", b"a", b"z"]);
    let right = pair([b"AA", b"A", b"b", b"a", b"b", b"a"]);
    assert_eq!(PAIR_NAME_ORDER.compare(&left, &right), Ordering::Less);
    assert_eq!(PAIR_QUALITY_ORDER.compare(&left, &right), Ordering::Less);
    assert_eq!(PAIR_LENGTHS_ORDER.compare(&left, &right), Ordering::Less);

    let same_names = pair([b"T", b"TT", b"x", b"y", b"a", b"z"]);
    let same_qualities = pair([b"T", b"TT", b"a", b"z", b"x", b"y"]);
    let same_lengths = pair([b"T", b"TT", b"x", b"y", b"x", b"y"]);
    assert_eq!(PAIR_NAME_ORDER.compare(&left, &same_names), Ordering::Equal);
    assert_eq!(
        PAIR_QUALITY_ORDER.compare(&left, &same_qualities),
        Ordering::Equal
    );
    assert_eq!(
        PAIR_LENGTHS_ORDER.compare(&left, &same_lengths),
        Ordering::Equal
    );

    let second_greater = pair([b"A", b"AAA", b"a", b"zz", b"a", b"zz"]);
    assert_eq!(
        PAIR_NAME_ORDER.compare(&left, &second_greater),
        Ordering::Less
    );
    assert_eq!(
        PAIR_QUALITY_ORDER.compare(&left, &second_greater),
        Ordering::Less
    );
    assert_eq!(
        PAIR_LENGTHS_ORDER.compare(&left, &second_greater),
        Ordering::Less
    );
}

#[test]
fn borrowed_views_and_reverse_preserve_mate_roles() {
    let first = SeqRecordView::new(b"first", b"A", b"z");
    let second = SeqRecordView::new(b"second", b"C", b"a");
    let left = ReadPair::from_mates(first, second);
    let right = ReadPair::from_mates(second, first);
    assert_eq!(
        PAIR_SEQUENCE_EXACT_ORDER.compare(&left, &right),
        Ordering::Less
    );
    assert_eq!(ILLUMINA_PAIR_ORDER.compare(&left, &right), Ordering::Less);
    assert_eq!(PAIR_NAME_ORDER.compare(&left, &right), Ordering::Less);
    assert_eq!(PAIR_QUALITY_ORDER.compare(&left, &right), Ordering::Greater);
    assert_eq!(PAIR_LENGTHS_ORDER.compare(&left, &right), Ordering::Equal);
    let reversed = Reverse(PAIR_SEQUENCE_EXACT_ORDER);
    assert_eq!(reversed.compare(&left, &right), Ordering::Greater);
    assert_eq!(left.r1().name(), b"first");
    assert_eq!(left.r2().name(), b"second");
}

#[test]
fn validation_borrows_pair_and_preserves_owned_error_and_mates() {
    let left = SeqRecord::new(b"first", b"A", b"!");
    let right = SeqRecord::new(b"second", b"C", b"#");
    let pair = ReadPair::from_mates(left.clone(), right.clone());
    let reason = String::from("application rejection");
    let result = pair.validate_with(|candidate| {
        assert_eq!(candidate.r1(), &left);
        Err::<(), _>(reason)
    });
    assert_eq!(
        result.expect_err("application validation rejects"),
        "application rejection"
    );
    assert_eq!(pair.into_mates(), (left, right));
}

#[test]
fn pair_size_counts_inline_mates_and_both_payloads() {
    let first = SeqRecord::new(b"first", b"AC", b"!!");
    let second = SeqRecord::new(b"second", b"GTA", b"###");
    let expected = first.get_size() + second.get_size();
    let pair = ReadPair::from_mates(first, second);
    assert_eq!(size_of::<ReadPair<SeqRecord>>(), 2 * size_of::<SeqRecord>());
    assert_eq!(pair.get_size(), expected);
    assert!(pair.get_size() > size_of::<ReadPair<SeqRecord>>());
}

#[test]
fn validation_accepts_a_stateful_borrowed_callback() {
    let pair = ReadPair::from_mates(1, 2);
    let mut calls = 0;
    let mut validate = |candidate: &ReadPair<i32>| {
        calls += 1;
        assert_eq!((*candidate.r1(), *candidate.r2()), (1, 2));
        Ok::<(), ()>(())
    };
    pair.validate_with(&mut validate).expect("first validation");
    pair.validate_with(&mut validate)
        .expect("second validation");
    assert_eq!(calls, 2);
    assert_eq!(pair.into_mates(), (1, 2));
}

fn check_order_laws<O: Compare<ReadPair<SeqRecord>>>(
    order: &O,
    records: &[ReadPair<SeqRecord>; 3],
) {
    for left in records {
        assert_eq!(order.compare(left, left), Ordering::Equal);
        for right in records {
            let forward = order.compare(left, right);
            let backward = order.compare(right, left);
            assert_eq!(forward, backward.reverse());
            for third in records {
                if forward.is_le() && order.compare(right, third).is_le() {
                    assert!(order.compare(left, third).is_le());
                }
            }
        }
    }
}

fn check_key_refinement<const N: usize>(
    order: PairSequenceOrder<N>,
    records: &[ReadPair<SeqRecord>; 3],
) {
    for left in records {
        for right in records {
            let left_key = order.derive_key(left);
            let right_key = order.derive_key(right);
            let primary = order.compare_keys(&left_key, &right_key);
            let expected = if primary.is_eq() {
                PAIR_SEQUENCE_EXACT_ORDER.compare(left, right)
            } else {
                primary
            };
            assert_eq!(order.compare(left, right), expected);
        }
    }
}

fn optional_order_laws<O: Compare<ReadPair<SeqRecord, Option<SeqRecord>>>>(
    order: &O,
    records: &[ReadPair<SeqRecord, Option<SeqRecord>>; 3],
) {
    for left in records {
        assert_eq!(order.compare(left, left), Ordering::Equal);
        for right in records {
            let forward = order.compare(left, right);
            assert_eq!(forward, order.compare(right, left).reverse());
            for third in records {
                if forward.is_le() && order.compare(right, third).is_le() {
                    assert!(order.compare(left, third).is_le());
                }
            }
        }
    }
}

proptest! {
    #[test]
    fn tolerant_orders_obey_comparison_and_key_refinement_laws(
        generated in prop::array::uniform3((prop::array::uniform4("[ACGTNacgtn]{1,30}"), any::<bool>()))
    ) {
        let records = generated.map(|(fields, has_second)| {
            let [seq1, seq2, name1, name2] = fields;
            let first_quality = "!".repeat(seq1.len());
            let second_quality = "#".repeat(seq2.len());
            let first = SeqRecord::new(name1, seq1, first_quality);
            let second = has_second.then(|| SeqRecord::new(name2, seq2, second_quality));
            ReadPair::from_optional_mates(Some(first), second).expect("leading read")
        });
        let exact = ORPHAN_PAIR_SEQUENCE_EXACT_ORDER;
        let packed = ILLUMINA_ORPHAN_PAIR_ORDER;
        optional_order_laws(&exact, &records);
        optional_order_laws(&ORPHAN_PAIR_NAME_ORDER, &records);
        optional_order_laws(&ORPHAN_PAIR_QUALITY_ORDER, &records);
        optional_order_laws(&ORPHAN_PAIR_LENGTHS_ORDER, &records);
        optional_order_laws(&packed, &records);
        optional_order_laws(&Reverse(packed), &records);
        for left in &records {
            for right in &records {
                let left_key = packed.derive_key(left);
                let right_key = packed.derive_key(right);
                let primary = packed.compare_keys(&left_key, &right_key);
                let expected = primary.then_with(|| exact.compare(left, right));
                prop_assert_eq!(packed.compare(left, right), expected);
            }
        }
    }

    #[test]
    fn pair_orders_obey_comparator_and_key_laws(
        generated in prop::array::uniform3(prop::array::uniform6("[ACGTNacgtn]{0,170}"))
    ) {
        let records = generated.map(|fields| {
            let borrowed = fields.each_ref().map(String::as_bytes);
            pair(borrowed)
        });
        check_order_laws(&PAIR_SEQUENCE_EXACT_ORDER, &records);
        check_order_laws(&PAIR_NAME_ORDER, &records);
        check_order_laws(&PAIR_QUALITY_ORDER, &records);
        check_order_laws(&PAIR_LENGTHS_ORDER, &records);
        check_order_laws(&ILLUMINA_PAIR_ORDER, &records);
        check_order_laws(&ILLUMINA_250_PAIR_ORDER, &records);
        check_order_laws(&Reverse(ILLUMINA_PAIR_ORDER), &records);
        check_key_refinement(ILLUMINA_PAIR_ORDER, &records);
        check_key_refinement(ILLUMINA_250_PAIR_ORDER, &records);
    }
}
