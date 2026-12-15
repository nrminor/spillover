//! Demonstrate quality tie-breaking across spilled runs.

use spillover_bio::{Builder, SeqRecord, SeqRecordView};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut sorter = Builder::new()
        .sort_by_illumina_and_quality()
        .max_buffer_items(2)
        .build();

    for record in [
        SeqRecordView::new(b"r1", b"ACGTACGT", b"IIIIIIII"),
        SeqRecordView::new(b"r2", b"ACGTACGT", b"!!!!!!!!"),
        SeqRecordView::new(b"r3", b"ACGTACGT", b"########"),
        SeqRecordView::new(b"r4", b"ACGTACGT", b"JJJJJJJJ"),
    ] {
        sorter.push(&record)?;
    }

    let output: Vec<SeqRecord> = sorter.finish()?.collect::<Result<Vec<_>, _>>()?;
    let names = output.iter().map(SeqRecord::name);
    if !names.eq([b"r2", b"r3", b"r1", b"r4"]) {
        return Err("expected equal sequences in ascending quality order".into());
    }
    for record in output {
        println!(
            "{}\t{}",
            String::from_utf8_lossy(record.name()),
            String::from_utf8_lossy(record.quality())
        );
    }

    Ok(())
}
