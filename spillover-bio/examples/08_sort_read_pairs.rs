//! Sort whole read pairs with a small spill limit.
//!
//! Run with `cargo run -p spillover-bio --example 08_sort_read_pairs`.

use spillover_bio::sort::ILLUMINA_ORPHAN_PAIR_ORDER;
use std::{cmp::Ordering, error::Error};

use spillover::compare::Compare;
use spillover_bio::{
    Builder, DryIceCodec, InMemoryBuilder, ReadPair, SeqRecord, SeqRecordParts,
    sort::{CompatibleWith, in_memory::InMemory},
};

struct LeadingName;

impl<R: SeqRecordParts> Compare<ReadPair<R, Option<R>>> for LeadingName {
    fn compare(&self, left: &ReadPair<R, Option<R>>, right: &ReadPair<R, Option<R>>) -> Ordering {
        let left_name = left.r1().name();
        let right_name = right.r1().name();
        left_name.cmp(right_name)
    }
}

impl CompatibleWith<DryIceCodec> for LeadingName {
    type Input = ReadPair<SeqRecord, Option<SeqRecord>>;
}

impl CompatibleWith<InMemory> for LeadingName {
    type Input = ReadPair<SeqRecord, Option<SeqRecord>>;
}

fn main() -> Result<(), Box<dyn Error>> {
    let inputs = [
        (("read-b/1", "TT", "!!"), ("read-b/2", "AC", "##")),
        (("read-a/1", "AA", "!!"), ("read-a/2", "GT", "##")),
    ];
    let mut sorter = Builder::new()
        .sort_by_illumina_pairs()
        .max_buffer_items(1)
        .build();
    for ((name1, sequence1, quality1), (name2, sequence2, quality2)) in inputs {
        let r1 = SeqRecord::new(name1, sequence1, quality1);
        let r2 = SeqRecord::new(name2, sequence2, quality2);
        let pair = ReadPair::from_mates(r1, r2);
        sorter.push(pair)?;
    }
    let output = sorter.finish()?;
    for result in output {
        let pair = result?;
        let (r1, r2) = pair.into_mates();
        println!(
            "{}\t{}",
            String::from_utf8_lossy(r1.name()),
            String::from_utf8_lossy(r2.name())
        );
    }

    // Mate association is already settled by the application; a lone R2 is
    // normalized into the leading slot. No reads means no unit to push.
    let associated = [
        (
            Some(SeqRecord::new("b/1", "C", "!")),
            Some(SeqRecord::new("b/2", "T", "#")),
        ),
        (None, Some(SeqRecord::new("a/2", "A", "!"))),
        (None, None),
    ];
    let order = ILLUMINA_ORPHAN_PAIR_ORDER;
    let mut mixed = Builder::new()
        .codec(DryIceCodec::new())
        .sort_by(order)
        .max_buffer_items(1)
        .build();
    let mut custom = InMemoryBuilder::new().sort_by(LeadingName).build();
    let order = LeadingName;
    let mut custom_disk = Builder::new()
        .codec(DryIceCodec::new())
        .sort_by_unkeyed(order)
        .max_buffer_items(1)
        .build();
    for (r1, r2) in associated {
        if let Some(unit) = ReadPair::from_optional_mates(r1, r2) {
            mixed.push(unit.clone())?;
            custom.push(unit.clone())?;
            custom_disk.push(unit)?;
        }
    }
    for result in mixed.finish()? {
        let unit = result?;
        println!("leading: {}", String::from_utf8_lossy(unit.r1().name()));
    }
    let memory: Result<Vec<_>, _> = custom.finish().collect();
    let disk: Result<Vec<_>, _> = custom_disk.finish()?.collect();
    if memory? != disk? {
        return Err("custom order outputs differ".into());
    }
    Ok(())
}
