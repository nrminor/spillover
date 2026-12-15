//! Deduplicate sequencing records by sequence.

use spillover_bio::{Builder, SeqRecord, SeqRecordView};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut sorter = Builder::new()
        .sort_by_illumina()
        .dedup_by_sequence()
        .max_buffer_items(3)
        .build();

    for record in [
        SeqRecordView::new(b"a1", b"AAAAAAAA", b"!!!!!!!!"),
        SeqRecordView::new(b"a2", b"AAAAAAAA", b"IIIIIIII"),
        SeqRecordView::new(b"c1", b"CCCCCCCC", b"########"),
        SeqRecordView::new(b"c2", b"CCCCCCCC", b"IIIIIIII"),
        SeqRecordView::new(b"t1", b"TTTTTTTT", b"!!!!!!!!"),
    ] {
        sorter.push(&record)?;
    }

    let deduped: Vec<SeqRecord> = sorter.finish()?.collect::<Result<Vec<_>, _>>()?;
    println!("deduped record count: {}", deduped.len());
    for r in deduped {
        println!(
            "{}\t{}",
            String::from_utf8_lossy(r.name()),
            String::from_utf8_lossy(r.sequence())
        );
    }

    Ok(())
}
