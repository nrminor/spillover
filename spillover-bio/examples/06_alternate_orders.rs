//! Sort sequencing records using alternate orderings.

use spillover_bio::{
    Builder, SeqRecordView,
    sort::{ILLUMINA_ORDER, Reverse},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let input = [
        SeqRecordView::new(b"charlie", b"AC", b"!!"),
        SeqRecordView::new(b"alice", b"TTTT", b"IIII"),
        SeqRecordView::new(b"bob", b"G", b"#"),
    ];

    let mut by_name = Builder::new().sort_by_name().max_buffer_items(2).build();
    for rec in &input {
        by_name.push(rec)?;
    }
    let by_name = by_name.finish()?.collect::<Result<Vec<_>, _>>()?;
    println!("by name:");
    for r in &by_name {
        println!("  {}", String::from_utf8_lossy(r.name()));
    }

    let mut by_length = Builder::new().sort_by_length().max_buffer_items(2).build();
    for rec in &input {
        by_length.push(rec)?;
    }
    let by_length = by_length.finish()?.collect::<Result<Vec<_>, _>>()?;
    println!("by length:");
    for r in &by_length {
        println!(
            "  {} (len {})",
            String::from_utf8_lossy(r.sequence()),
            r.sequence().len()
        );
    }

    let mut reverse_sequence = Builder::new()
        .sort_by(Reverse(ILLUMINA_ORDER))
        .max_buffer_items(2)
        .build();
    for rec in &input {
        reverse_sequence.push(rec)?;
    }
    let reverse_sequence = reverse_sequence.finish()?.collect::<Result<Vec<_>, _>>()?;
    println!("reverse sequence:");
    for r in &reverse_sequence {
        println!("  {}", String::from_utf8_lossy(r.sequence()));
    }

    Ok(())
}
