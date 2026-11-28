//! Persist sort keys in a codec for merging spilled runs.

use std::{
    cmp::Ordering,
    io::{BufReader, BufWriter, Read, Write},
};

use spillover::{
    Builder,
    codec::{
        Codec, CodecCursor, EncodeKeyedRun, KeyedCodec, KeyedCodecCursor, KeyedCodecWriter,
        TakeOwned,
    },
    compare::Compare,
    key::{DeriveKey, KeyedOrder},
};

#[derive(Clone, Copy)]
struct DecadeKeyedCodec;

struct Writer<W: Write> {
    inner: BufWriter<W>,
}

impl<W: Write> KeyedCodecWriter<u64, u64> for Writer<W> {
    type Error = std::io::Error;

    fn write_keyed(&mut self, entry: spillover::key::Keyed<&u64, &u64>) -> Result<(), Self::Error> {
        let item = *entry.item();
        let key = *entry.stored_key();
        self.inner.write_all(&key.to_le_bytes())?;
        self.inner.write_all(&item.to_le_bytes())
    }

    fn finish(mut self) -> Result<(), Self::Error> {
        self.inner.flush()
    }
}

struct Reader<R: Read> {
    inner: BufReader<R>,
    current_key: Option<u64>,
    current: Option<u64>,
}

impl<R: Read> CodecCursor for Reader<R> {
    type Error = std::io::Error;
    type Record = u64;

    fn advance(&mut self) -> Result<bool, Self::Error> {
        let mut key = [0_u8; 8];
        match self.inner.read(&mut key[..1]) {
            Ok(0) => {
                self.current_key = None;
                self.current = None;
                Ok(false)
            }
            Ok(_) => {
                self.inner.read_exact(&mut key[1..])?;
                let mut bytes = [0_u8; 8];
                self.inner.read_exact(&mut bytes)?;
                self.current_key = Some(u64::from_le_bytes(key));
                self.current = Some(u64::from_le_bytes(bytes));
                Ok(true)
            }
            Err(e) => Err(e),
        }
    }

    fn with_current<T>(
        &mut self,
        f: impl FnOnce(&Self::Record) -> T,
    ) -> Result<Option<T>, Self::Error> {
        Ok(self.current.as_ref().map(f))
    }
}

impl<R: Read> TakeOwned for Reader<R> {
    type Owned = u64;

    fn take_owned(&mut self) -> Result<Option<Self::Owned>, Self::Error> {
        Ok(self.current.take())
    }
}

impl<R: Read> KeyedCodecCursor<u64> for Reader<R> {
    fn current_key(&self) -> Result<Option<u64>, Self::Error> {
        Ok(self.current_key)
    }
}

impl Codec for DecadeKeyedCodec {
    type Error = std::io::Error;
    type Cursor<R: Read> = Reader<R>;

    fn cursor<R: Read>(&self, source: R) -> Result<Self::Cursor<R>, Self::Error> {
        Ok(Reader {
            inner: BufReader::new(source),
            current_key: None,
            current: None,
        })
    }
}

impl KeyedCodec for DecadeKeyedCodec {
    type Key = u64;
    type KeyedCursor<R: Read> = Reader<R>;

    fn keyed_cursor<R: Read>(&self, source: R) -> Result<Self::KeyedCursor<R>, Self::Error> {
        self.cursor(source)
    }
}

impl EncodeKeyedRun<u64> for DecadeKeyedCodec {
    type KeyedWriter<W: Write> = Writer<W>;

    fn keyed_writer<W: Write>(&self, dest: W) -> Self::KeyedWriter<W> {
        Writer {
            inner: BufWriter::new(dest),
        }
    }
}

// Decade keys accelerate selection; full numeric order resolves their ties.
#[derive(Clone, Copy)]
struct DecadeOrder;

impl Compare<u64> for DecadeOrder {
    fn compare(&self, left: &u64, right: &u64) -> Ordering {
        left.cmp(right)
    }
}

impl KeyedOrder for DecadeOrder {
    type StoredKey = u64;

    fn compare_keys(&self, left: &Self::StoredKey, right: &Self::StoredKey) -> Ordering {
        left.cmp(right)
    }
}

impl DeriveKey<u64> for DecadeOrder {
    fn derive_key(&self, item: &u64) -> Self::StoredKey {
        *item / 10
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut sorter = Builder::new()
        .order(DecadeOrder)
        .keyed_codec(DecadeKeyedCodec)
        .max_buffer_items(2)
        .build();

    for value in [19_u64, 11, 25, 12, 18, 26] {
        sorter.push(value)?;
    }

    let output_stream = sorter.finish()?;
    let collected: Result<Vec<u64>, _> = output_stream.collect();
    let output = collected?;
    if output != [11, 12, 18, 19, 25, 26] {
        return Err(format!("unexpected keyed merge output: {output:?}").into());
    }
    println!("keyed merge output: {output:?}");

    Ok(())
}
