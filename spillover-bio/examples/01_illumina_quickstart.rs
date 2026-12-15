//! Sort sequencing records in Illumina order.

use spillover_bio::{Builder, SeqRecordView};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut sorter = Builder::new()
        .sort_by_illumina()
        .max_buffer_items(2)
        .build();

    for record in [
        SeqRecordView::new(b"r1", b"TTTTTTTT", b"IIIIIIII"),
        SeqRecordView::new(b"r2", b"AAAAAAAA", b"!!!!!!!!"),
        SeqRecordView::new(b"r3", b"CCCCCCCC", b"########"),
        SeqRecordView::new(b"r4", b"AAAAAAAA", b"IIIIIIII"),
    ] {
        sorter.push(&record)?;
    }

    for record in sorter.finish()? {
        let record = record?;
        println!(
            "{}\t{}\t{}",
            String::from_utf8_lossy(record.name()),
            String::from_utf8_lossy(record.sequence()),
            String::from_utf8_lossy(record.quality())
        );
    }

    Ok(())
}
