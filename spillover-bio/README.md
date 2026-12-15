# spillover-bio

`spillover-bio` sorts sequence records using [spillover](https://crates.io/crates/spillover).
Use `Builder` to spill sorted runs to disk and `InMemoryBuilder` for batches
that fit in memory. Applications parse input files and format output.

## Checked records

For FASTA, select `.fasta()` on the run codec. The default encoding preserves
the entire header and sequence, including case, ambiguity codes and protein
sequences, and omits the quality field.

```rust
use spillover_bio::{Builder, DryIceCodec, SeqRecordArena, SeqRecordView};

let mut arena = SeqRecordArena::new();
let codec = DryIceCodec::new().fasta();
let mut sorter = Builder::new()
    .codec(codec)
    .sort_by_exact_sequence()
    .arena(&mut arena)
    .max_buffer_items(1)
    .build();

let row = SeqRecordView::from_sequence(b"protein description", b"mKw*");
sorter.push(&row)?;
let mut output = sorter.finish()?;
let first = output.next().ok_or("missing row")??;
assert_eq!(first.name(), b"protein description");
assert_eq!(first.sequence(), b"mKw*");
```

`DryIceCodec::new()` keeps unchecked FASTQ input. `.checked_fastq()` requires
admission. Default checks reject empty sequences, quality data on FASTA and
unequal sequence/quality lengths on FASTQ. Even unchecked FASTQ runs require
matching lengths; two empty fields are valid. Checks do not enforce a DNA
alphabet or a quality scale.

On checked arenas, `push(&input)` captures the fields once through `AdmitRecord`.
An overridden hook replaces its default checks completely. `push_checked(view)`
accepts an already admitted view in the matching state. The arena copies the
bytes and reuses its allocations; external `finish()` releases the arena before
output is consumed. Without an arena, check owned records with `try_into_fasta()`
or `try_into_fastq()` before pushing them by value.

To check inputs without a codec, use
`InMemoryBuilder::new().sort_by_sequence().arena(&mut arena).fasta().build()`
or select `.checked_fastq()` instead. A bare arena remains unchecked. In-memory
`finish()` is infallible and yields borrowed views. The arena cannot be reused
until those views are no longer live. Custom admission is final here: there
is no transport check. Collection sorting infers the record type directly.

## Ordering and migration from Bio 1

| Sequence only | Sequence, then quality bytes | Chunk order |
|---|---|---|
| `sort_by_sequence()` | `sort_by_sequence_and_quality()` | 38-byte packed, radix |
| `sort_by_illumina()` | `sort_by_illumina_and_quality()` | Same 38-byte preset |
| `sort_by_paired_end()` | `sort_by_paired_end_and_quality()` | 64-byte packed, radix |
| `sort_by_long_read()` | `sort_by_long_read_and_quality()` | 128-byte packed, radix |
| `sort_by_exact_sequence()` | `sort_by_exact_sequence_and_quality()` | Raw bytes, sequential |

Packed orders compare a two-bit prefix first, then the complete sequence bytes.
The prefix folds case and maps non-ACGT bases to A, so the result can differ
from raw byte order. The record payload is unchanged by the comparison.
Use the right column of methods to retain the old quality tiebreak, including
`sort_by_exact_sequence_and_quality()` in place of `sort_by_sequence_exact()`.
Generic `.sort_by(ILLUMINA_ORDER.then_by_quality())` keeps the selected chunk
algorithm; add `.chunk_sort(RadixThenRefine)` to request radix explicitly.

Sorts are not stable. Deduplication is opt-in and adjacent: choose an order
that groups every field in the deduplication key. `.dedup_by_name()` and
`.dedup_by_sequence()` use `FieldDedup`. `.dedup_by_sequence_and_quality()`
requires quality. With sequence-only order the representative of a repeated
sequence is unspecified. Ascending sequence-and-quality order keeps the
lexicographically smallest quality bytes when deduplicating by sequence.
For runtime selection across all three FASTQ modes, choose a `RecordDedup`
value first and pass it to `.dedup(algorithm)`.

## Pairs

Whole read pairs use the same builder and sorting lifecycle:

```rust
use spillover_bio::{Builder, ReadPair, SeqRecord};
let mut sorter = Builder::new()
    .sort_by_illumina_pairs()
    .max_buffer_items(1)
    .build();
let r1 = SeqRecord::new(b"read/1", b"AC", b"!!");
let r2 = SeqRecord::new(b"read/2", b"GT", b"##");
let pair = ReadPair::from_mates(r1, r2);
sorter.push(pair)?;
let output = sorter.finish()?;
for result in output {
    let (r1, r2) = result?.into_mates();
    // Deliver both mates, retaining their R1/R2 roles.
}
```

Applications assemble mates and choose how to handle orphans; `from_mates` does
not validate identity. Optional `pair.validate_with(callback)` borrows the pair
and preserves the application's error type. Sorting and decoding never invoke it.
Do not use `zip` to silently truncate unequal input streams.

Select an optional-pair order to sort complete pairs and single reads together:

```rust
use spillover_bio::{Builder, DryIceCodec, ReadPair, SeqRecord, sort::ILLUMINA_ORPHAN_PAIR_ORDER};

let order = ILLUMINA_ORPHAN_PAIR_ORDER;
let codec = DryIceCodec::new().orphan_pairs();
let mut sorter = Builder::new().sort_by(order).codec(codec).build();
let first = SeqRecord::new("read/1", "AC", "!!");
let unit = ReadPair::from_optional_mates(Some(first), None);
if let Some(unit) = unit {
    sorter.push(unit)?;
}
let output = sorter.finish()?;
for result in output {
    let (read, optional_mate) = result?.into_mates();
}
```

Complete pairs stay together; a lone R2 becomes the leading read.
Orphan-tolerant disk sorting supports raw codecs only.

`sort_by_pair_sequence_exact()` compares the two sequences in mate order.
`sort_by_illumina_pairs()` compares the 38-byte R1 prefix first. Neither uses
names or qualities as implicit tiebreaks. Use `ILLUMINA_PAIR_ORDER.then_by_quality()`
to refine equal sequence pairs by both qualities. Generic strict-pair orders
(including `ILLUMINA_250_PAIR_ORDER`) require `.codec(DryIceCodec::new().pairs())`.
`sort_by_pair_name()` compares both names; `PAIR_QUALITY_ORDER` and
`PAIR_LENGTHS_ORDER` work with `sort_by_unkeyed(...)`.
Reversal changes ordering,
never mate roles. Equal pairs have no stable-input-order guarantee.

Built-in pair orders support raw component encodings and preserve duplicates.
The packed pair helper uses sequential chunk sorting by default. Single-record dedup selectors and arena storage are
rejected for pair input. Existing `sort_by_paired_end()` still sorts individual
reads with a wider key; it does not assemble or sort pairs.

Item limits count pairs; dryice block sizes count physical reads. Temporary runs
store R1 then R2, repeating the supplied key on both mates for keyed runs. Pairs
may cross block boundaries. Decoders reject missing mates and disagreeing keys,
but do not establish biological pairing. Each open merge cursor eagerly retains
both owned mates plus block buffers; the measured active-window budget is not a
process-RSS limit.

## Extensions

The `experimental-builder` feature and namespace have been removed. Use the
root builders. `SeqRecordParts` supplies `name()` and `sequence()`; implement
`QualityPart` separately for `quality()`. `SeqRecordSink` writes quality-bearing
records. For FASTA, visit the common fields directly. External output supports
owned iteration and `output.items().try_for_each(...)` borrowed traversal with
shared adjacent deduplication history.

A custom external order implements Core's comparison and, for accelerated
merging, its key traits. Grant `CompatibleWith<C>` for each complete base
codec the order supports. There is no associated `Input`: owned input follows
the codec cursor. Memory sorting needs no codec grant. For example:

```rust
use std::cmp::Ordering;
use spillover::compare::Compare;
use spillover_bio::{SeqRecordParts, codec::FastaCodec, sort::CompatibleWith};

struct ByHeader;

impl<R: SeqRecordParts + ?Sized> Compare<R> for ByHeader {
    fn compare(&self, left: &R, right: &R) -> Ordering {
        left.name().cmp(right.name())
    }
}

impl CompatibleWith<FastaCodec> for ByHeader {}
```

A grant does not prove ordering coherence. Choose field encodings that preserve
the selected comparison, supplied keys and decoded bytes across repeated
rewrites. A custom DryIce quality codec declares its `Retention`; replacing a
quality codec cannot change whether the field is present.

The default budget is 1 GiB of modeled initial-spill memory, with sequential
chunks unless a named helper selects another algorithm. Even below the spill
threshold, external `finish()` serializes residual input. `with_block_bytes`
sets a soft block target; `with_max_block_bytes` limits individual block
payloads on read and write, not the process's total memory.

## Optional run compression

Runs are uncompressed unless explicitly configured. Enable `compression`
(an alias for `zstd`) and call `DryIceCodec::new().compressed()` to select
Zstandard. For other backends enable `lz4` or `snappy` independently and
pass `codec::Compression::Lz4` or `codec::Compression::Snappy` to
`.compression(...)`. A missing backend produces an error rather than
silently switching algorithms. Compression does not change the record
format, sort order or field encoding choices.

## Examples

See [`examples/07_arena_backed_ingest.rs`](./examples/07_arena_backed_ingest.rs)
for a small arena-backed example.
See [`examples/08_sort_read_pairs.rs`](./examples/08_sort_read_pairs.rs) for a runnable
pair-sorting example that forces spilling:

```bash
mise exec -- cargo run -p spillover-bio --example 08_sort_read_pairs
```

For project-level context, architecture, and runnable examples, see the main repository README:

- <https://github.com/nrminor/spillover/blob/main/README.md>

For API documentation:

- <https://docs.rs/spillover-bio>
