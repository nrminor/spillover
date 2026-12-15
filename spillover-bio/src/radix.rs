//! In-place MSD radix sort for genomic sequence records.
//!
//! [`RadixThenRefine`] implements spillover's [`ChunkSorter`](spillover::chunk::ChunkSorter)
//! trait using an in-place most-significant-digit radix sort on
//! packed sequence key bytes, followed by a comparison-based
//! refinement pass for tiebreaking within equal-key groups.
//!
//! Radix partitioning swaps prepared key/index entries in place.
//! Sorting record-shaped slices allocates temporary entries before
//! permuting the records.

use std::cmp::Ordering;

use spillover::chunk::{EstimateSortMemory, SortMemory};

use crate::{key::PackedSequenceKey, record::SeqRecordParts};

/// In-place MSD radix sort on packed sequence keys, with
/// comparison-based refinement for tiebreaking.
///
/// The const parameter `N` is the packed key width in bytes.
/// Records are sorted by 2-bit-packed sequence bytes first
/// (O(n×N) radix passes), then equal-key groups are refined
/// with the full comparator (including any explicit tiebreak) via
/// comparison sort.
///
/// This is not a general-purpose comparator sort. It imposes
/// ascending [`PackedSequenceKey`]
/// bucket order, using the supplied comparator for small buckets
/// and equal-key refinement.
/// Use it only when ascending `PackedSequenceKey<N>` is the primary
/// ordering component of the comparator, such as with
/// [`SequenceOrder<N>`](crate::sort::SequenceOrder). It is not
/// compatible with exact raw sequence ordering, reverse sequence
/// ordering, name or length ordering, or arbitrary custom
/// comparators.
///
/// ```compile_fail
/// use spillover_bio::{InMemoryBuilder, SeqRecord, radix::RadixThenRefine};
/// use spillover_bio::sort::{ILLUMINA_ORDER, Reverse};
/// let mut rows: Vec<SeqRecord> = Vec::new();
/// let algorithm: RadixThenRefine<38> = RadixThenRefine;
/// InMemoryBuilder::new().sort_by(Reverse(ILLUMINA_ORDER))
///     .chunk_sort(algorithm).sort_vec(&mut rows);
/// ```
///
/// For small groups (at or below the insertion threshold), the radix
/// sort falls through to comparison sort directly, avoiding
/// the overhead of counting and partitioning for tiny slices.
#[derive(Debug, Clone, Copy)]
pub struct RadixThenRefine<const N: usize>;

/// Groups at or below this size are sorted by comparison instead
/// of continuing the radix recursion. Tuned for the cost of
/// a 256-bucket counting pass vs. a short comparison sort.
const INSERTION_THRESHOLD: usize = 64;
const BUCKETS: usize = 256;
#[cfg(test)]
std::thread_local! {
    static PARTITIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}
type BucketTable = [usize; BUCKETS];

struct TemporaryEntry<const N: usize> {
    source: usize,
    key: PackedSequenceKey<N>,
}

impl<const N: usize> EstimateSortMemory<spillover::key::Keyed<usize, PackedSequenceKey<N>>>
    for RadixThenRefine<N>
{
    fn sort_memory(&self, count: usize, (): &()) -> SortMemory {
        SortMemory::temporary(Self::partition_workspace(count).unwrap_or(usize::MAX))
    }
}

impl<const N: usize, R: SeqRecordParts> EstimateSortMemory<R> for RadixThenRefine<N> {
    fn sort_memory(&self, count: usize, (): &()) -> SortMemory {
        let bytes = std::alloc::Layout::array::<TemporaryEntry<N>>(count)
            .ok()
            .and_then(|layout| layout.size().checked_add(Self::partition_workspace(count)?))
            .unwrap_or(usize::MAX);
        SortMemory::temporary(bytes)
    }
}

#[allow(
    clippy::indexing_slicing,
    reason = "byte_pos is below N; byte buckets index 256-element tables; bucket counts partition entries into disjoint in-bounds intervals, and an out-of-place item has an available destination"
)]
pub(crate) fn sort_entries<const N: usize, E>(
    entries: &mut [E],
    byte_pos: usize,
    key: &impl Fn(&E) -> &PackedSequenceKey<N>,
    compare: &impl Fn(&E, &E) -> Ordering,
) {
    if entries.len() <= INSERTION_THRESHOLD || byte_pos >= N {
        entries.sort_unstable_by(compare);
        return;
    }

    #[cfg(test)]
    if byte_pos == 0 {
        PARTITIONS.set(PARTITIONS.get().saturating_add(1));
    }
    // Every entry contributes to exactly one bucket, so each count and the
    // sum of all counts are bounded by entries.len().
    let mut counts: BucketTable = [0; BUCKETS];
    for entry in entries.iter() {
        let bucket = usize::from(key(entry).0[byte_pos]);
        counts[bucket] = counts[bucket].saturating_add(1);
    }

    let mut offsets: BucketTable = [0; BUCKETS];
    let mut running: usize = 0;
    for (offset, count) in offsets.iter_mut().zip(&counts) {
        *offset = running;
        running = running.saturating_add(*count);
    }

    let mut cursors = offsets;
    for (bucket, (&offset, &count)) in offsets.iter().zip(&counts).enumerate() {
        let bucket_end = offset.saturating_add(count);
        while cursors[bucket] < bucket_end {
            let position = cursors[bucket];
            let item_bucket = usize::from(key(&entries[position]).0[byte_pos]);
            if item_bucket == bucket {
                // This cursor advances within its bucket, whose end is at most
                // entries.len(); saturation therefore cannot occur.
                cursors[bucket] = cursors[bucket].saturating_add(1);
            } else {
                let target = cursors[item_bucket];
                entries.swap(position, target);
                // The out-of-place item guarantees an unfilled destination
                // in this bucket, so this increment is also at most entries.len().
                cursors[item_bucket] = cursors[item_bucket].saturating_add(1);
            }
        }
    }

    let mut start: usize = 0;
    for &count in &counts {
        let end = start.saturating_add(count);
        if count > 1 {
            let bucket = &mut entries[start..end];
            // The early return establishes byte_pos < N, so the next byte
            // is at most N and saturation cannot occur.
            sort_entries(bucket, byte_pos.saturating_add(1), key, compare);
        }
        start = end;
    }
}

#[allow(
    clippy::indexing_slicing,
    reason = "enumerated source slots form a permutation; following its cycles replaces links with in-range fixed points"
)]
fn apply_permutation<const N: usize, R>(records: &mut [R], entries: &mut [TemporaryEntry<N>]) {
    for start in 0..entries.len() {
        let mut destination = start;
        loop {
            let source = entries[destination].source;
            entries[destination].source = destination;
            if source == start {
                break;
            }
            records.swap(destination, source);
            destination = source;
        }
    }
}

impl<const N: usize> RadixThenRefine<N> {
    #[allow(
        clippy::indexing_slicing,
        reason = "sources are enumerated from chunk and only reordered while the chunk remains unchanged during comparisons"
    )]
    pub(crate) fn sort_impl<R: SeqRecordParts>(chunk: &mut [R], cmp: &impl Fn(&R, &R) -> Ordering) {
        let mut entries: Vec<TemporaryEntry<N>> = chunk
            .iter()
            .enumerate()
            .map(|(source, record)| {
                let key = PackedSequenceKey::from_sequence(record.sequence());
                TemporaryEntry { source, key }
            })
            .collect();

        let compare = |left: &TemporaryEntry<N>, right: &TemporaryEntry<N>| {
            cmp(&chunk[left.source], &chunk[right.source])
        };
        sort_entries(&mut entries, 0, &|entry| &entry.key, &compare);
        apply_permutation(chunk, &mut entries);
    }

    pub(crate) fn partition_workspace(count: usize) -> Option<usize> {
        if count <= INSERTION_THRESHOLD {
            return Some(0);
        }
        let tables = N.checked_mul(3)?;
        let layout = std::alloc::Layout::array::<BucketTable>(tables).ok()?;
        Some(layout.size())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::record::SeqRecord;
    use crate::sort::{ILLUMINA_ORDER, SequenceOrder};
    use crate::{Builder, DryIceCodec, InMemoryBuilder, SeqRecordArena};
    use spillover::chunk::ChunkSorter;
    use spillover::compare::Compare;

    #[test]
    fn count_actual_radix_partitions() {
        let order = ILLUMINA_ORDER.then_by_quality();
        let mut arena = SeqRecordArena::new();
        let codec = DryIceCodec::new().checked_fastq();
        let mut checked = Builder::new()
            .codec(codec)
            .sort_by(order)
            .chunk_sort(RadixThenRefine)
            .arena(&mut arena)
            .max_buffer_items(96)
            .build();
        let sequential = Builder::new().sort_by(order);
        let mut default = sequential.max_buffer_items(96).build();
        let mut named = Builder::new()
            .sort_by_illumina()
            .max_buffer_items(96)
            .build();
        let mut rows = Vec::new();

        for n in (0..288).rev() {
            let seq = if n % 3 == 0 { b"AA" } else { b"AC" };
            let quality = [u8::try_from(n % 77 + 33).expect("score"), b'#'];
            rows.push(SeqRecord::new(b"name", seq, quality));
        }
        PARTITIONS.set(0);
        for row in &rows {
            default.push(row.clone()).expect("generic");
        }
        let output = default.finish().expect("default merge");
        assert_eq!(PARTITIONS.get(), 0);
        let expected = output.collect::<Result<Vec<_>, _>>().expect("results");

        for row in &rows {
            named.push(row.clone()).expect("named");
        }
        let _runs = named.finish().expect("named merge");
        assert_eq!(PARTITIONS.replace(0), 3);

        for row in &rows {
            checked.push(row).expect("checked");
        }
        let output = checked.finish().expect("checked merge");
        assert_eq!(PARTITIONS.replace(0), 3);
        let actual = output
            .collect::<Result<Vec<_>, _>>()
            .expect("checked results");
        assert_eq!(actual.len(), rows.len());
        for (row, reference) in actual.iter().zip(&expected) {
            assert_eq!(row.sequence(), reference.sequence());
            assert_eq!(row.quality(), reference.quality());
        }
        InMemoryBuilder::new()
            .sort_by(order)
            .chunk_sort(RadixThenRefine)
            .sort_vec(&mut rows);
        assert_eq!(PARTITIONS.replace(0), 1);
        assert_eq!(rows, expected);
    }

    #[test]
    fn named_sequence_orders_preserve_fields_and_chunk_algorithm() {
        let mut rows = Vec::new();
        for n in (0..192).rev() {
            let bases = if n % 2 == 0 { b"AC" } else { b"AA" };
            let score = u8::try_from(n % 70 + 33).expect("score");
            rows.push(SeqRecord::new(b"row", bases, [score, b'!']));
        }
        let mut expected = rows.clone();
        expected.sort_unstable_by(seq_qual_cmp);

        macro_rules! check {
            ($method:ident, $partitions:expr, $quality:expr) => {{
                PARTITIONS.set(0);
                let builder = Builder::new().$method();
                let mut sorter = builder.max_buffer_items(96).build();
                for row in &rows {
                    sorter.push(row.clone()).expect("stage row");
                }
                let output = sorter.finish().expect("merge");
                assert_eq!(PARTITIONS.replace(0), 2 * $partitions);
                let disk = output.collect::<Result<Vec<_>, _>>().expect("read");

                let mut memory = rows.clone();
                InMemoryBuilder::new().$method().sort_vec(&mut memory);
                assert_eq!(PARTITIONS.replace(0), $partitions);
                for mut result in [disk, memory] {
                    if !$quality {
                        assert!(result.is_sorted_by(|a, b| a.sequence() <= b.sequence()));
                        result.sort_unstable_by(seq_qual_cmp);
                    }
                    assert_eq!(result, expected);
                }
            }};
        }

        check!(sort_by_sequence, 1, false);
        check!(sort_by_illumina, 1, false);
        check!(sort_by_paired_end, 1, false);
        check!(sort_by_long_read, 1, false);
        check!(sort_by_sequence_and_quality, 1, true);
        check!(sort_by_illumina_and_quality, 1, true);
        check!(sort_by_paired_end_and_quality, 1, true);
        check!(sort_by_long_read_and_quality, 1, true);
        check!(sort_by_exact_sequence, 0, false);
        check!(sort_by_exact_sequence_and_quality, 0, true);
    }

    fn make_record(name: &[u8], seq: &[u8], qual: &[u8]) -> SeqRecord {
        SeqRecord::new(name, seq, qual)
    }

    fn seq_qual_cmp(a: &SeqRecord, b: &SeqRecord) -> Ordering {
        a.sequence()
            .cmp(b.sequence())
            .then_with(|| a.quality().cmp(b.quality()))
    }

    #[test]
    fn radix_buckets_preserve_permutation_at_thresholds() {
        for count in [0, 1, 63, 64, 65, 256] {
            for single_bucket in [false, true] {
                let keys: Vec<u8> = (0..=u8::MAX).rev().take(count).collect();
                let mut records: Vec<_> = keys
                    .iter()
                    .enumerate()
                    .map(|(source, &byte)| (if single_bucket { 7 } else { byte }, source))
                    .collect();
                let mut expected = records.clone();
                expected.sort_unstable();
                let mut entries: Vec<_> = records
                    .iter()
                    .enumerate()
                    .map(|(source, &(byte, _))| TemporaryEntry {
                        source,
                        key: PackedSequenceKey([byte]),
                    })
                    .collect();
                let compare = |left: &TemporaryEntry<1>, right: &TemporaryEntry<1>| {
                    left.key
                        .cmp(&right.key)
                        .then(left.source.cmp(&right.source))
                };
                sort_entries(&mut entries, 0, &|entry| &entry.key, &compare);
                apply_permutation(&mut records, &mut entries);
                assert_eq!(
                    records, expected,
                    "count={count}, single_bucket={single_bucket}"
                );
                assert!(
                    entries
                        .iter()
                        .enumerate()
                        .all(|(i, entry)| entry.source == i)
                );
            }
        }
    }

    #[test]
    fn permutation_follows_cycles_and_fixed_points() {
        let mut records = vec![0, 1, 2, 3, 4, 5];
        // A three-cycle, a two-cycle, and a fixed point, all obtained by
        // reordering entries initially constructed from source enumeration.
        let mut entries: Vec<_> = records
            .iter()
            .enumerate()
            .map(|(source, _)| TemporaryEntry {
                source,
                key: PackedSequenceKey::<0>([]),
            })
            .collect();
        entries.swap(0, 1);
        entries.swap(1, 2);
        entries.swap(3, 4);
        apply_permutation(&mut records, &mut entries);
        assert_eq!(records, [1, 2, 0, 4, 3, 5]);
        assert!(
            entries
                .iter()
                .enumerate()
                .all(|(i, entry)| entry.source == i)
        );
    }

    #[test]
    fn sorts_by_sequence() {
        let mut records = vec![
            make_record(b"r3", b"TTTTTTTT", b"!!!!!!!!"),
            make_record(b"r1", b"AAAAAAAA", b"!!!!!!!!"),
            make_record(b"r2", b"CCCCCCCC", b"!!!!!!!!"),
        ];

        RadixThenRefine::<2>::sort_impl(&mut records, &seq_qual_cmp);

        assert_eq!(records[0].sequence(), b"AAAAAAAA");
        assert_eq!(records[1].sequence(), b"CCCCCCCC");
        assert_eq!(records[2].sequence(), b"TTTTTTTT");
    }

    #[test]
    fn sorts_record_views() {
        let records = [
            make_record(b"r3", b"TTTTTTTT", b"!!!!!!!!"),
            make_record(b"r1", b"AAAAAAAA", b"!!!!!!!!"),
            make_record(b"r2", b"CCCCCCCC", b"!!!!!!!!"),
        ];
        let mut views: Vec<_> = records.iter().map(SeqRecord::as_view).collect();

        let order: SequenceOrder<2> = SequenceOrder;
        RadixThenRefine.sort(&mut views, &order);

        assert_eq!(views[0].sequence(), b"AAAAAAAA");
        assert_eq!(views[1].sequence(), b"CCCCCCCC");
        assert_eq!(views[2].sequence(), b"TTTTTTTT");
    }

    #[test]
    fn handles_quality_tiebreaker() {
        let mut records = vec![
            make_record(b"r1", b"ACGTACGT", b"!!!!!!!!"),
            make_record(b"r2", b"ACGTACGT", b"IIIIIIII"),
            make_record(b"r3", b"AAAAAAAA", b"!!!!!!!!"),
        ];

        RadixThenRefine::<2>::sort_impl(&mut records, &seq_qual_cmp);

        assert_eq!(records[0].sequence(), b"AAAAAAAA");
        assert_eq!(records[1].quality(), b"!!!!!!!!");
        assert_eq!(records[2].quality(), b"IIIIIIII");
    }

    #[test]
    fn empty_slice() {
        let mut records: Vec<SeqRecord> = vec![];
        RadixThenRefine::<2>::sort_impl(&mut records, &seq_qual_cmp);
        assert!(records.is_empty());
    }

    #[test]
    fn single_record() {
        let mut records = vec![make_record(b"r1", b"ACGT", b"!!!!")];
        RadixThenRefine::<2>::sort_impl(&mut records, &seq_qual_cmp);
        assert_eq!(records[0].sequence(), b"ACGT");
    }

    #[test]
    fn already_sorted() {
        let mut records = vec![
            make_record(b"r1", b"AAAAAAAA", b"!!!!!!!!"),
            make_record(b"r2", b"CCCCCCCC", b"!!!!!!!!"),
            make_record(b"r3", b"TTTTTTTT", b"!!!!!!!!"),
        ];

        RadixThenRefine::<2>::sort_impl(&mut records, &seq_qual_cmp);

        assert_eq!(records[0].sequence(), b"AAAAAAAA");
        assert_eq!(records[1].sequence(), b"CCCCCCCC");
        assert_eq!(records[2].sequence(), b"TTTTTTTT");
    }

    #[test]
    fn all_identical_sequences() {
        let mut records = vec![
            make_record(b"r1", b"ACGTACGT", b"IIIIIIII"),
            make_record(b"r2", b"ACGTACGT", b"!!!!!!!!"),
            make_record(b"r3", b"ACGTACGT", b"########"),
        ];

        RadixThenRefine::<2>::sort_impl(&mut records, &seq_qual_cmp);

        // Quality tiebreaker: ! < # < I in ASCII
        assert_eq!(records[0].quality(), b"!!!!!!!!");
        assert_eq!(records[1].quality(), b"########");
        assert_eq!(records[2].quality(), b"IIIIIIII");
    }

    #[test]
    fn matches_comparison_sort() {
        // Generate diverse records and verify radix sort matches
        // standard comparison sort.
        let bases = [b'A', b'C', b'G', b'T'];
        let mut records: Vec<SeqRecord> = (0..200)
            .map(|i| {
                let seq: Vec<u8> = (0..16).map(|j| bases[(i * 7 + j * 13) % 4]).collect();
                let qual = vec![b'!' + u8::try_from(i % 40).expect("fits"); 16];
                make_record(format!("r{i}").as_bytes(), &seq, &qual)
            })
            .collect();

        let mut expected = records.clone();
        expected.sort_by(seq_qual_cmp);

        RadixThenRefine::<4>::sort_impl(&mut records, &seq_qual_cmp);

        for (i, (got, exp)) in records.iter().zip(expected.iter()).enumerate() {
            assert_eq!(
                got.sequence(),
                exp.sequence(),
                "sequence mismatch at position {i}"
            );
            assert_eq!(
                got.quality(),
                exp.quality(),
                "quality mismatch at position {i}"
            );
        }
    }

    #[test]
    fn matches_sequence_order_above_threshold() {
        let bases = [b'A', b'C', b'G', b'T', b'N', b'a', b'c', b'x'];
        let mut records: Vec<SeqRecord> = (0..200)
            .map(|i| {
                let seq: Vec<u8> = (0..12)
                    .map(|j| bases[(i * 11 + j * 5 + i / 3) % bases.len()])
                    .collect();
                let qual = vec![b'!' + u8::try_from(i % 40).expect("fits"); 12];
                make_record(format!("r{i:03}").as_bytes(), &seq, &qual)
            })
            .collect();

        let mut expected = records.clone();
        let order = SequenceOrder::<3>.then_by_quality();
        let cmp = |a: &SeqRecord, b: &SeqRecord| order.compare(a, b);

        // Use more than INSERTION_THRESHOLD records so this exercises radix
        // buckets rather than only the comparison-sort fallback.
        expected.sort_unstable_by(cmp);
        RadixThenRefine::<3>.sort(&mut records, &order);

        for (i, (got, exp)) in records.iter().zip(expected.iter()).enumerate() {
            assert_eq!(
                got.sequence(),
                exp.sequence(),
                "sequence mismatch at position {i}"
            );
            assert_eq!(
                got.quality(),
                exp.quality(),
                "quality mismatch at position {i}"
            );
        }
    }

    #[test]
    fn large_dataset_matches_comparison_sort() {
        let bases = [b'A', b'C', b'G', b'T'];
        let mut records: Vec<SeqRecord> = (0..1000)
            .map(|i| {
                let seq: Vec<u8> = (0..32)
                    .map(|j| bases[(i * 3 + j * 17 + i / 4) % 4])
                    .collect();
                let qual = vec![b'!' + u8::try_from(i % 40).expect("fits"); 32];
                make_record(format!("r{i}").as_bytes(), &seq, &qual)
            })
            .collect();

        let mut expected = records.clone();
        expected.sort_by(seq_qual_cmp);

        RadixThenRefine::<8>::sort_impl(&mut records, &seq_qual_cmp);

        for (i, (got, exp)) in records.iter().zip(expected.iter()).enumerate() {
            assert_eq!(
                got.sequence(),
                exp.sequence(),
                "sequence mismatch at position {i}"
            );
            assert_eq!(
                got.quality(),
                exp.quality(),
                "quality mismatch at position {i}"
            );
        }
    }
}
