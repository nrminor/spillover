//! Sort whole read pairs with a small spill limit.
//!
//! Run with `cargo run -p spillover-bio --example 08_sort_read_pairs`.

use std::{cmp::Ordering, error::Error};

use spillover::compare::Compare;
use spillover_bio::{
    Builder, DryIceCodec, InMemoryBuilder, ReadPair, SeqRecord, SeqRecordParts, SeqRecordView,
    codec::OrphanPairCodec,
    sort::{CompatibleWith, ILLUMINA_ORPHAN_PAIR_ORDER},
};

struct LeadingName;

impl<R: SeqRecordParts> Compare<ReadPair<R, Option<R>>> for LeadingName {
    fn compare(&self, left: &ReadPair<R, Option<R>>, right: &ReadPair<R, Option<R>>) -> Ordering {
        let left_name = left.r1().name();
        let right_name = right.r1().name();
        left_name.cmp(right_name)
    }
}

impl CompatibleWith<OrphanPairCodec<DryIceCodec>> for LeadingName {}

fn main() -> Result<(), Box<dyn Error>> {
    let inputs = [
        (
            SeqRecordView::new(b"read-b/1", b"TT", b"!!"),
            SeqRecordView::new(b"read-b/2", b"AC", b"##"),
        ),
        (
            SeqRecordView::new(b"read-a/1", b"AA", b"!!"),
            SeqRecordView::new(b"read-a/2", b"GT", b"##"),
        ),
    ];
    let mut sorter = Builder::new()
        .sort_by_illumina_pairs()
        .max_buffer_items(1)
        .build();
    for (r1, r2) in inputs {
        let pair = ReadPair::from_mates(r1, r2);
        sorter.push(&pair)?;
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
            Some(SeqRecordView::new(b"b/1", b"C", b"!")),
            Some(SeqRecordView::new(b"b/2", b"T", b"#")),
        ),
        (None, Some(SeqRecordView::new(b"a/2", b"A", b"!"))),
        (None, None),
    ];
    let order = ILLUMINA_ORPHAN_PAIR_ORDER;
    let mut mixed = Builder::new()
        .codec(DryIceCodec::new().orphan_pairs())
        .sort_by(order)
        .max_buffer_items(1)
        .build();
    let mut custom = InMemoryBuilder::new().sort_by(LeadingName).build();
    let order = LeadingName;
    let mut custom_disk = Builder::new()
        .codec(DryIceCodec::new().orphan_pairs())
        .sort_by_unkeyed(order)
        .max_buffer_items(1)
        .build();
    for (r1, r2) in associated {
        if let Some(unit) = ReadPair::from_optional_mates(r1, r2) {
            mixed.push(&unit)?;
            custom_disk.push(&unit)?;
            custom.push(unit)?;
        }
    }
    for result in mixed.finish()? {
        let unit = result?;
        println!("leading: {}", String::from_utf8_lossy(unit.r1().name()));
    }
    let memory = custom.finish().collect::<Result<Vec<_>, _>>()?;
    let disk = custom_disk.finish()?.collect::<Result<Vec<_>, _>>()?;
    let memory_mates = memory.into_iter().map(ReadPair::into_mates);
    let disk_mates = disk.iter().map(|pair| {
        let r1 = pair.r1().as_view();
        let r2 = pair.r2().as_ref().map(SeqRecord::as_view);
        (r1, r2)
    });
    if !memory_mates.eq(disk_mates) {
        return Err("custom order outputs differ".into());
    }
    Ok(())
}
