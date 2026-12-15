//! End-to-end integration tests for the spillover-bio sort pipeline.

use std::{
    cell::Cell,
    cmp::Ordering,
    collections::{BTreeMap, BTreeSet},
    convert::Infallible,
    io::{self, Read, Write},
    ops::Add,
};

use proptest::{prelude::*, test_runner::FileFailurePersistence};
use spillover::{
    FanIn, SortedItemsError,
    chunk::{
        ChunkSorter, EstimateSortMemory, Sequential, SortMemory, SortMemorySummary,
        SummarizeSortInput,
    },
    codec::{
        Codec, CodecCursor, CodecWriter, DecodeRun, DeriveKey, EncodeKeyedRun, EncodeRun,
        KeyedCodec, KeyedCodecCursor, KeyedCodecWriter, TakeOwned,
    },
    compare::{Compare, Natural},
    dedup::{Deduplicated, NoDedup},
    key::{Keyed, KeyedOrder, Owned, SortKey},
    merge::{MergeConfig, MergeError, RunMerger},
    sorter::{ByteLimit, VisitSortedItems},
};
use spillover_bio::{
    Builder, QualityPart,
    codec::{DryIceCodec, PairCodec},
    key::PackedSequenceKey,
    radix::RadixThenRefine,
    record::{ReadPair, SeqRecord, SeqRecordArena, SeqRecordParts, SeqRecordView},
    sort::{
        CompatibleWith, ILLUMINA_ORDER, LENGTH_ORDER, NAME_ORDER, RecordDedup, Reverse,
        SeqRecordSink, SequenceOrder,
    },
};
use thiserror::Error;

#[path = "sort_pipeline/arena.rs"]
mod arena;
#[path = "sort_pipeline/builder.rs"]
mod builder;
#[path = "sort_pipeline/core_protocol.rs"]
mod core_protocol;
#[path = "sort_pipeline/output.rs"]
mod output;
#[path = "sort_pipeline/proptests.rs"]
mod proptests;
#[path = "sort_pipeline/sorting.rs"]
mod sorting;

struct ComparisonSort;

impl<T, Cmp: Compare<T> + ?Sized> ChunkSorter<T, Cmp> for ComparisonSort {
    fn sort(&self, items: &mut [T], cmp: &Cmp) {
        items.sort_unstable_by(|left, right| cmp.compare(left, right));
    }
}

fn make_record(name: &[u8], seq: &[u8], qual: &[u8]) -> SeqRecord {
    SeqRecord::new(name, seq, qual)
}

#[derive(Default)]
struct VecSink {
    records: Vec<SeqRecord>,
}

impl SeqRecordSink for VecSink {
    type Error = std::convert::Infallible;

    fn write_record<R: QualityPart + ?Sized>(&mut self, record: &R) -> Result<(), Self::Error> {
        self.records.push(SeqRecord::from_slices(
            record.name(),
            record.sequence(),
            record.quality(),
        ));

        Ok(())
    }
}

struct Stop(u8);

struct FailingSink;

impl SeqRecordSink for FailingSink {
    type Error = std::io::Error;

    fn write_record<R: QualityPart + ?Sized>(&mut self, _record: &R) -> Result<(), Self::Error> {
        Err(std::io::Error::new(
            std::io::ErrorKind::BrokenPipe,
            "destination closed",
        ))
    }
}
