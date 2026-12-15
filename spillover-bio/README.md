# spillover-bio

`spillover-bio` is a genomics-focused sorting crate built on top of
[`spillover`](https://crates.io/crates/spillover).

It provides a ready-to-use disk-spilling sort pipeline for FASTQ and FASTA
records, with practical defaults for:

- sorting by name, length, or sequence, with optional quality tiebreaking for equal sequences
- keeping paired reads together, including support for reads without a mate
- accelerating large merges with packed sequence keys
- storing temporary runs in [DryIce](https://github.com/nrminor/dryice), with optional compression
- removing adjacent duplicates by name, sequence, or sequence and quality
- reusing storage across batches with `SeqRecordArena`

Use `Builder` for datasets that may exceed memory and `InMemoryBuilder` for
batches that fit. Both accept the same built-in sort orders. Your application
reads the input files and decides how to write the sorted records.

## Sorting reads

```rust
use spillover_bio::{Builder, SeqRecordView};

let mut sorter = Builder::new().sort_by_illumina().build();
let first = SeqRecordView::new(b"read-1", b"TT", b"II");
let second = SeqRecordView::new(b"read-2", b"AC", b"!!");
sorter.push(&first)?;
sorter.push(&second)?;

let mut sorted = sorter.finish()?;
let first = sorted.next().ok_or("missing read")??;
assert_eq!(first.name(), b"read-2");
```

`push` copies the fields into reusable storage before returning, so a parser
can immediately refill its input buffer. No intermediate `SeqRecord` is
needed. If you already have one, pass `&record` instead of moving it as in
Bio 1. Use `.arena(&mut arena)` to reuse storage across sorters.

The external sorter defaults to a 1 GiB spill budget. This controls when
the sorter writes temporary runs, not total process memory. You can also
limit the number of buffered records with `.max_buffer_items(...)`.
Consume the sorted records by value as above, or borrow them with
`sorted.items().try_for_each(...)`.

### Ordering and deduplication

`sort_by_sequence()` and `sort_by_illumina()` use the same packed DNA order.
`sort_by_paired_end()` and `sort_by_long_read()` use longer prefixes for
individual reads. Packed orders compare the prefix first, then the full
sequence. For raw byte order, including mixed case or protein sequences,
use `sort_by_exact_sequence()`.

Sequence orders ignore qualities unless you ask for them. For example,
`sort_by_illumina_and_quality()` breaks ties by comparing quality bytes.
When upgrading from Bio 1, use the `_and_quality` variants to retain that
behavior. The old `sort_by_sequence_exact()` is now
`sort_by_exact_sequence_and_quality()`.

Duplicates are kept by default. To remove them, choose a sort order that
groups matching records together. For instance, `.sort_by_name().dedup_by_name()`
keeps one record per name. Sorting is unstable, so ties need not preserve
input order.

### FASTA and checked FASTQ

FASTA sorting preserves complete headers and sequence bytes by default,
including case, ambiguity codes, and protein sequences. It never invents
quality scores.

```rust
use spillover_bio::{Builder, DryIceCodec, SeqRecordView};

let codec = DryIceCodec::new().fasta();
let mut sorter = Builder::new()
    .codec(codec)
    .sort_by_exact_sequence()
    .build();

let row = SeqRecordView::from_sequence(b"protein description", b"mKw*");
sorter.push(&row)?;
let mut output = sorter.finish()?;
let first = output.next().ok_or("missing row")??;
assert_eq!(first.name(), b"protein description");
assert_eq!(first.sequence(), b"mKw*");
```

Use `.fasta()` for sequences without qualities or `.checked_fastq()` for
reads with qualities. Both reject empty sequences by default. FASTQ
sequences and qualities must have matching lengths. `DryIceCodec::new()`
uses unchecked FASTQ input, which also permits matching empty fields.
If a record already carries the matching validation state, use
`sorter.push_checked(record.as_view())` to reuse it without validating again.

For an in-memory batch, select `.arena(&mut arena).fasta()` or
`.arena(&mut arena).checked_fastq()` on `InMemoryBuilder` instead.

## Unsorted batches

Use `SeqRecordArena` directly when you need to retain a batch in input order
without sorting. `push` copies the fields without validation. `reads()` borrows
them without allocating a list of views, and `get_read(i)` does a constant-time
lookup. `clear()` retains the storage for the next batch.

```rust
use spillover_bio::{SeqRecordArena, SeqRecordView};

let mut arena = SeqRecordArena::new();
let read = SeqRecordView::new(b"r1", b"AC", b"!!");
arena.push(&read)?;
assert_eq!(arena.get_read(0), Some(read));
assert!(arena.reads().eq([read]));
arena.clear();
```

**Use `arena.reads().len()` to count physical reads.** The `Buffer` trait's
`arena.len()` counts logical sort items. If a dropped sorter leaves a complete
pair and a singleton buffered, that's two items but three reads. Index 1
is the pair's second mate, not the singleton. Building a new sorter with
`.arena(&mut arena)` clears the previous contents.

## Paired reads

Whole read pairs use the same builder and sorting lifecycle:

```rust
use spillover_bio::{Builder, ReadPair, SeqRecordView};

let mut sorter = Builder::new().sort_by_illumina_pairs().build();
let r1 = SeqRecordView::new(b"read/1", b"AC", b"!!");
let r2 = SeqRecordView::new(b"read/2", b"GT", b"##");
let pair = ReadPair::from_mates(r1, r2);
sorter.push(&pair)?;
let output = sorter.finish()?;
for result in output {
    let (r1, r2) = result?.into_mates();
    assert_eq!(r1.name(), b"read/1");
    assert_eq!(r2.name(), b"read/2");
}
```

Your application assembles mates and chooses how to handle orphans.
`from_mates` does not validate pair identity. Use `pair.validate_with(...)`
if you need to check that the names match.

Select an optional-pair order to sort complete pairs and single reads together:

```rust
use spillover_bio::{Builder, DryIceCodec, ReadPair, SeqRecordView, sort::ILLUMINA_ORPHAN_PAIR_ORDER};

let order = ILLUMINA_ORPHAN_PAIR_ORDER;
let codec = DryIceCodec::new().orphan_pairs();
let mut sorter = Builder::new().sort_by(order).codec(codec).build();
let first = SeqRecordView::new(b"read/1", b"AC", b"!!");
let unit = ReadPair::from_optional_mates(Some(first), None);
if let Some(unit) = unit {
    sorter.push(&unit)?;
}
let output = sorter.finish()?;
for result in output {
    let (read, optional_mate) = result?.into_mates();
    assert_eq!(read.name(), b"read/1");
    assert!(optional_mate.is_none());
}
```

Complete pairs stay together; a lone R2 becomes the leading read.
Orphan-tolerant disk sorting supports raw codecs only.

`sort_by_illumina_pairs()` keeps both mates together and compares their
sequences in mate order. Use `sort_by_pair_sequence_exact()` for raw byte
order or `sort_by_pair_name()` for both names. Neither sequence order uses
names or qualities to break ties. To compare both qualities explicitly,
use `ILLUMINA_PAIR_ORDER.then_by_quality()` with `DryIceCodec::new().pairs()`.

To keep Bio 1.1’s orphan-pair ordering, use
`ILLUMINA_ORPHAN_PAIR_ORDER.then_by_quality().then_by_name()`. After the
packed R1 prefix, this compares both sequences, then both qualities, then
both full names. The final comparison matters when deduplication keeps
the first pair in each sequence group. Use the default lossless codec for
this ordering: changing or dropping compared bytes can change which pair
survives a merge.

## Optional compression

Temporary runs are uncompressed by default. Enable the `compression` feature
and use `DryIceCodec::new().compressed()` for Zstandard. You can also enable
`zstd`, `lz4`, or `snappy` independently and select the backend with
`.compression(...)`.

## Custom records and orders

Implement `SeqRecordParts` for a record with a name and sequence, and
`QualityPart` if it has quality scores. `AdmitRecord` lets you customize
input validation. Custom orders use `spillover`'s comparison and key traits.
For disk sorting, implement `CompatibleWith<C>` for each supported run
codec. Orders compare views in the spill window and decoded records during
merging. Implement comparison and key derivation generically over record
parts to cover both. In-memory sorting needs no codec.

## Examples

See the [runnable examples](./examples/README.md) for [arena-backed input](./examples/07_arena_backed_ingest.rs),
[paired reads](./examples/08_sort_read_pairs.rs), and [in-memory sorting](./examples/09_in_memory_sorting.rs).

```bash
mise exec -- cargo run -p spillover-bio --example 01_illumina_quickstart
```

For more information, see the [project overview](https://github.com/nrminor/spillover/blob/main/README.md)
and [API documentation](https://docs.rs/spillover-bio).
