//! Configure codec compaction for sequencing records.

use spillover_bio::{Builder, DryIceCodec, SeqRecord, SeqRecordView};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let compact_codec = DryIceCodec::new()
        .two_bit_exact()
        .binned_quality()
        .split_names();

    let mut sorter = Builder::new()
        .sort_by_illumina()
        .codec(compact_codec)
        .max_buffer_items(2)
        .build();

    for record in [
        SeqRecordView::new(
            b"instrument:run:flowcell 3:N:0:ATCACG",
            b"TTTTTTTTTTTTTTTT",
            b"IIIIIIIIIIIIIIII",
        ),
        SeqRecordView::new(
            b"instrument:run:flowcell 1:N:0:ATCACG",
            b"AAAAAAAAAAAAAAAA",
            b"!!!!!!!!!!!!!!!!",
        ),
        SeqRecordView::new(
            b"instrument:run:flowcell 2:N:0:ATCACG",
            b"CCCCCCCCCCCCCCCC",
            b"################",
        ),
    ] {
        sorter.push(&record)?;
    }

    let output: Vec<SeqRecord> = sorter.finish()?.collect::<Result<Vec<_>, _>>()?;
    for record in output {
        println!(
            "{}\t{}",
            String::from_utf8_lossy(record.name()),
            String::from_utf8_lossy(record.sequence())
        );
    }

    Ok(())
}
