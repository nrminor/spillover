# spillover-bio

`spillover-bio` is a genomics-focused sorting crate built on top of [ `spillover` ](https://crates.io/crates/spillover).

It provides a ready-to-use disk-spilling sort pipeline for FASTQ/FASTA-style sequence records, with practical defaults for:

- sequence-aware sort orders (including quality tie-breaking)
- dryice-backed temporary storage codecs
- keyed merge acceleration for large spill-heavy workloads
- optional adjacent deduplication strategies
- optional arena-backed ingest for allocation-conscious callers

Use root `Builder` for disk-spilling sorting and `InMemoryBuilder` for an
entirely in-memory batch. Specialist order and codec protocols live in modules.

Builders return Core sorters configured with Bio's orders, codec compatibility, and
deduplication. Single-read owned ingress accepts `SeqRecord`; convert borrowed views with
`.into()` when using that path. For more allocation-sensitive ingestion paths,
`SeqRecordArena` offers an alternate way to copy records into the sorter: the
sorter copies each pushed record into arena storage and reuses that allocation
across spill windows. This is not zero-copy from parser input, but it can
amortize allocation cost after startup when records are read through reusable
buffers.

Finished output supports owned iteration or borrowed
`output.items().try_for_each(...)` traversal. Both share adjacent deduplication
history. Custom orders implement Core's comparison/key traits and grant
`CompatibleWith<C>` for each supported base codec, including an associated
owned input type. Empty memory-only sorters use a separate `InMemory` grant.
Custom chunk sorters implement Core's algorithm traits directly.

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
let mut sorter = Builder::new().sort_by(order).codec(DryIceCodec::new()).build();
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

`sort_by_pair_sequence_exact()` compares `(seq1, seq2, qual1, qual2, name1, name2)`.
`sort_by_illumina_pairs()` compares a 38-byte R1 packed key first, then that full
tuple. The 64-byte variant is `sort_by(ILLUMINA_250_PAIR_ORDER)`.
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

Custom orders grant each base codec they support:

```rust
impl CompatibleWith<DryIceCodec> for MyOrder {
    type Input = SeqRecord;
}
impl CompatibleWith<DryIceCodec> for MyPairOrder {
    type Input = ReadPair<SeqRecord>;
}
```

A grant does not prove ordering coherence: extensions must establish it through
encoding and repeated merges. The stable order grant determines owned input.
Use `.arena(&mut arena).build()` for single-read arena ingress; memory-only
collections use `InMemoryBuilder::new().sort_by(order).build_from(records)`.

The default budget is 1 GiB of modeled initial-spill memory, with sequential
chunk sorting and no deduplication. Named helpers select their established
algorithms; the default codec is raw DryIce. Even below the spill threshold, external `finish()` serializes residual
input. Choose `InMemoryBuilder` for codec-free sorting.

An opt-in `experimental-builder` feature explores a simpler builder where the
codec cursor determines owned input and keyed codecs are assembled internally. It
exposes `experimental::Builder`, `experimental::CompatibleWith`, and
`experimental::in_memory::Builder`, without changing the stable builders.
This experimental API can change during 1.x and may become a Bio 2 candidate
or be retired. Enable it with:

```toml
spillover-bio = { version = "1", features = ["experimental-builder"] }
```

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
