//! K-way merge of sorted runs from temporary files on disk.
//!
//! This module provides the infrastructure for writing pre-sorted
//! items to temporary files and merging them back into a single
//! sorted stream via a min-heap. When the number of runs exceeds
//! a configurable fan-in limit, intermediate merge passes spill
//! to temporary files automatically.
//!
//! The merge engine supports two paths:
//! - record path: heap holds source indices; cursors retain current records
//! - keyed path: heap holds compact keys and falls back to
//!   full-record comparison when keys tie
//!
//! Both paths share fan-in recursion and intermediate spilling.

use std::{
    cmp::Ordering,
    convert::Infallible,
    io::{BufReader, BufWriter},
    num::NonZeroUsize,
    path::PathBuf,
};

#[cfg(test)]
use std::{
    cell::Cell,
    io::{Read, Write},
};

#[cfg(test)]
use proptest::{prelude::*, test_runner::FileFailurePersistence};

#[cfg(test)]
use crate::{codec::DeriveKey, compare::Natural};

use crate::{
    SortedItemsError,
    codec::{
        Codec, CodecCursor, CodecWriter, EncodeKeyedRun, EncodeRun, KeyedCodec, KeyedCodecCursor,
        KeyedCodecWriter, TakeOwned,
    },
    compare::Compare,
    sorter::{BufferError, VisitSortedItems},
};

/// Errors that can occur during merge operations.
#[derive(Debug)]
pub enum MergeError<CE> {
    /// An I/O error occurred reading or writing a temporary file.
    Io(std::io::Error),

    /// A temporary file ended with a partial record.
    TruncatedEntry,

    /// A selected cursor did not provide its current record.
    MissingCurrent,

    /// A codec operation failed.
    Codec(CE),

    /// Buffer capacity calculation or reservation failed during run preparation.
    Buffer(BufferError),
}

impl<CE: std::fmt::Display> std::fmt::Display for MergeError<CE> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "merge I/O error: {e}"),
            Self::TruncatedEntry => write!(f, "sorted run ended with a partial record"),
            Self::MissingCurrent => write!(f, "selected cursor has no current record"),
            Self::Codec(e) => write!(f, "failed to decode entry from sorted run: {e}"),
            Self::Buffer(e) => write!(f, "run buffer error: {e}"),
        }
    }
}

impl<CE: std::error::Error + 'static> std::error::Error for MergeError<CE> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            Self::TruncatedEntry | Self::MissingCurrent => None,
            Self::Codec(e) => Some(e),
            Self::Buffer(e) => Some(e),
        }
    }
}

impl<CE> From<std::io::Error> for MergeError<CE> {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

impl<CE> From<BufferError> for MergeError<CE> {
    fn from(err: BufferError) -> Self {
        Self::Buffer(err)
    }
}

/// Shorthand for results carrying a [`MergeError`].
pub type MergeResult<T, CE> = Result<T, MergeError<CE>>;

/// Configuration for the merge engine.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct MergeConfig {
    /// Maximum number of sorted runs to merge in a single pass.
    pub max_fan_in: NonZeroUsize,

    /// Size of the outer read buffer (in bytes) for each temporary run being
    /// merged.
    ///
    /// This configures core-owned transport buffering for temporary run files.
    /// Codecs may still maintain additional format-specific buffers internally.
    pub read_buffer_bytes: usize,

    /// Size of the outer write buffer (in bytes) when spilling temporary runs.
    ///
    /// This configures core-owned transport buffering for temporary run files.
    /// Codecs may still maintain additional format-specific buffers internally.
    pub write_buffer_bytes: usize,

    /// Directory for temporary files. `None` uses the OS default.
    pub temp_dir: Option<PathBuf>,
}

type RunReader = BufReader<std::fs::File>;
pub(crate) type RunWriterStream = BufWriter<std::fs::File>;

fn write_and_flush_run<W: std::io::Write, E>(
    destination: W,
    capacity: usize,
    encode: impl FnOnce(&mut BufWriter<W>) -> MergeResult<(), E>,
) -> MergeResult<(), E> {
    let mut transport = BufWriter::with_capacity(capacity, destination);
    encode(&mut transport)
        .and_then(|()| std::io::Write::flush(&mut transport).map_err(MergeError::Io))
}

impl MergeConfig {
    fn run_reader<CE>(&self, run: &SortedRun) -> MergeResult<RunReader, CE> {
        let file = run.reopen().map_err(MergeError::Io)?;
        Ok(BufReader::with_capacity(self.read_buffer_bytes, file))
    }
}

impl Default for MergeConfig {
    fn default() -> Self {
        Self {
            max_fan_in: NonZeroUsize::MIN.saturating_add(127),
            read_buffer_bytes: 64 * 1024,
            write_buffer_bytes: 64 * 1024,
            temp_dir: None,
        }
    }
}

/// A sorted run that has been written to a temporary file on disk.
///
/// The file handle is closed after writing; the path is retained
/// for reopening during the merge. The temp file is automatically
/// deleted when the `SortedRun` is dropped.
#[derive(Debug)]
pub struct SortedRun {
    pub(crate) path: tempfile::TempPath,
}

impl SortedRun {
    /// Reopen the temp file for reading.
    fn reopen(&self) -> std::io::Result<std::fs::File> {
        std::fs::File::open(&self.path)
    }
}

// ── RunMerger ────────────────────────────────────────────

/// Orchestrates the creation and merging of sorted runs on disk.
pub struct RunMerger<C: Codec, Cmp> {
    codec: C,
    cmp: Cmp,
    config: MergeConfig,
}

/// Writes sorted entries into temporary run files.
pub(crate) struct RunWriter<'config, C, M> {
    codec: C,
    config: &'config MergeConfig,
    _mode: std::marker::PhantomData<fn() -> M>,
}

pub(crate) struct Unkeyed;

pub(crate) struct Keyed;

impl<'config, C> RunWriter<'config, C, Unkeyed> {
    pub(crate) fn new_unkeyed(codec: C, config: &'config MergeConfig) -> Self {
        Self {
            codec,
            config,
            _mode: std::marker::PhantomData,
        }
    }
}

impl<'config, C> RunWriter<'config, C, Keyed> {
    pub(crate) fn new_keyed(codec: C, config: &'config MergeConfig) -> Self {
        Self {
            codec,
            config,
            _mode: std::marker::PhantomData,
        }
    }
}

impl<C, M> RunWriter<'_, C, M> {
    fn create_temp_file<CE>(&self) -> MergeResult<tempfile::NamedTempFile, CE> {
        let file = match self.config.temp_dir {
            Some(ref dir) => tempfile::NamedTempFile::new_in(dir)?,
            None => tempfile::NamedTempFile::new()?,
        };
        Ok(file)
    }
}

impl<C> RunWriter<'_, C, Unkeyed>
where
    C: Codec,
{
    pub(crate) fn write_sorted<T>(&self, items: &[T]) -> MergeResult<SortedRun, C::Error>
    where
        C: EncodeRun<T>,
    {
        let named = self.create_temp_file()?;
        let file = named.reopen().map_err(MergeError::Io)?;
        write_and_flush_run(file, self.config.write_buffer_bytes, |transport| {
            let mut writer = self.codec.writer(transport);
            items
                .iter()
                .try_for_each(|item| writer.write(item))
                .and_then(|()| writer.finish())
                .map_err(MergeError::Codec)
        })?;

        Ok(SortedRun {
            path: named.into_temp_path(),
        })
    }
}

impl<C> RunWriter<'_, C, Keyed>
where
    C: KeyedCodec,
{
    pub(crate) fn write_sorted<Yield, Record>(
        &self,
        items: impl IntoIterator<Item = Yield>,
        project_record: impl Fn(&Yield) -> &Record,
    ) -> MergeResult<SortedRun, C::Error>
    where
        C: EncodeKeyedRun<Record> + crate::codec::DeriveKey<Record>,
    {
        self.write_with(|writer: &mut C::KeyedWriter<&mut RunWriterStream>| {
            for item in items {
                let record = project_record(&item);
                let key = self.codec.derive_key(record);
                writer
                    .write_keyed(crate::key::Keyed::trusted(record, &key))
                    .map_err(MergeError::Codec)?;
            }
            Ok(())
        })
    }

    pub(crate) fn write_supplied<'item, Record: ?Sized + 'item>(
        &self,
        items: impl IntoIterator<Item = crate::key::Keyed<&'item Record, &'item C::Key>>,
    ) -> MergeResult<SortedRun, C::Error>
    where
        C: EncodeKeyedRun<Record>,
        C::Key: 'item,
    {
        self.write_with(|writer: &mut C::KeyedWriter<&mut RunWriterStream>| {
            for record in items {
                writer.write_keyed(record).map_err(MergeError::Codec)?;
            }
            Ok(())
        })
    }

    fn write_with<Record: ?Sized>(
        &self,
        write: impl FnOnce(&mut C::KeyedWriter<&mut RunWriterStream>) -> MergeResult<(), C::Error>,
    ) -> MergeResult<SortedRun, C::Error>
    where
        C: EncodeKeyedRun<Record>,
    {
        let named = self.create_temp_file()?;
        let file = named.reopen().map_err(MergeError::Io)?;
        write_and_flush_run(file, self.config.write_buffer_bytes, |transport| {
            let mut writer = self.codec.keyed_writer(transport);
            write(&mut writer)?;
            writer.finish().map_err(MergeError::Codec)
        })?;

        Ok(SortedRun {
            path: named.into_temp_path(),
        })
    }
}

impl<C: Codec, Cmp> RunMerger<C, Cmp> {
    /// Create a new merger.
    #[must_use]
    pub const fn new(codec: C, cmp: Cmp, config: MergeConfig) -> Self {
        Self { codec, cmp, config }
    }

    fn create_temp_file(&self) -> MergeResult<tempfile::NamedTempFile, C::Error> {
        let file = match self.config.temp_dir {
            Some(ref dir) => tempfile::NamedTempFile::new_in(dir)?,
            None => tempfile::NamedTempFile::new()?,
        };
        Ok(file)
    }

    /// Write a pre-sorted iterator of items to a temporary file.
    ///
    /// The write-side item type may differ from the cursor's borrowed record.
    /// The caller is responsible for providing items in sorted order.
    ///
    /// # Errors
    ///
    /// Returns an error if writing fails.
    pub fn spill_sorted<I>(
        &self,
        items: impl IntoIterator<Item = I>,
    ) -> Result<SortedRun, MergeError<C::Error>>
    where
        C: EncodeRun<I>,
    {
        let named = self.create_temp_file()?;
        let file = named.reopen().map_err(MergeError::Io)?;
        write_and_flush_run(file, self.config.write_buffer_bytes, |transport| {
            let mut writer = self.codec.writer(transport);
            items
                .into_iter()
                .try_for_each(|item| writer.write(&item))
                .and_then(|()| writer.finish())
                .map_err(MergeError::Codec)
        })?;

        Ok(SortedRun {
            path: named.into_temp_path(),
        })
    }

    /// Consume this merger to merge runs by their borrowed current records.
    ///
    /// When there are more runs than [`MergeConfig::max_fan_in`],
    /// intermediate merge passes spill to temp files automatically.
    ///
    /// # Errors
    ///
    /// Returns an error if reading or merging fails.
    pub fn merge(self, runs: Vec<SortedRun>) -> MergeResult<RunMerge<C, Cmp>, C::Error>
    where
        C: EncodeRun<<<C as Codec>::Cursor<RunReader> as CodecCursor>::Record>,
        Cmp: Compare<<C::Cursor<RunReader> as CodecCursor>::Record>,
    {
        let fan_in = self.config.max_fan_in.get();
        let final_runs = reduce_runs(runs, fan_in, |group| self.spill_group(group))?;
        let execution = Execution::new(self, final_runs);
        Ok(RunMerge { execution })
    }

    fn spill_group(&self, runs: Vec<SortedRun>) -> MergeResult<SortedRun, C::Error>
    where
        C: EncodeRun<<<C as Codec>::Cursor<RunReader> as CodecCursor>::Record>,
        Cmp: Compare<<C::Cursor<RunReader> as CodecCursor>::Record>,
    {
        let named = self.create_temp_file()?;
        let file = named.reopen().map_err(MergeError::Io)?;
        write_and_flush_run(file, self.config.write_buffer_bytes, |transport| {
            let mut writer = self.codec.writer(transport);
            let execution = Execution::new(self, runs);
            execution
                .visit_items(|record| writer.write(record))
                .map_err(intermediate_error)?;
            writer.finish().map_err(MergeError::Codec)
        })?;
        Ok(SortedRun {
            path: named.into_temp_path(),
        })
    }
}

// Keyed merge — only available when the codec supports keys.
impl<C: KeyedCodec, Cmp> RunMerger<C, Cmp> {
    /// Write a pre-sorted iterator of items and stored keys to a temporary file.
    ///
    /// The write-side item type may differ from the cursor's record. Keys are
    /// derived from each write-side item and stored alongside the record so the
    /// resulting run can be consumed by [`merge_keyed`](Self::merge_keyed).
    /// The caller is responsible for providing items in sorted order.
    ///
    /// # Errors
    ///
    /// Returns an error if key derivation, encoding, or writing fails.
    pub fn spill_sorted_with_keys<I>(
        &self,
        items: impl IntoIterator<Item = I>,
    ) -> MergeResult<SortedRun, C::Error>
    where
        C: EncodeKeyedRun<I> + crate::codec::DeriveKey<I>,
    {
        let run_writer = RunWriter::new_keyed(self.codec, &self.config);
        run_writer.write_sorted(items, |item| item)
    }

    /// Consume this merger to merge runs by stored key, comparing borrowed
    /// records when keys tie.
    ///
    /// When there are more runs than [`MergeConfig::max_fan_in`],
    /// intermediate merge passes spill to temp files automatically.
    /// Intermediate files preserve each winning entry's original stored key.
    ///
    /// # Errors
    ///
    /// Returns an error if reading or merging fails.
    pub fn merge_keyed<KeyCmp: Compare<C::Key>>(
        self,
        runs: Vec<SortedRun>,
        key_cmp: KeyCmp,
    ) -> MergeResult<KeyedRunMerge<C, KeyCmp, Cmp>, C::Error>
    where
        C: EncodeKeyedRun<<<C as KeyedCodec>::KeyedCursor<RunReader> as CodecCursor>::Record>,
        Cmp: Compare<<C::KeyedCursor<RunReader> as CodecCursor>::Record>,
    {
        let fan_in = self.config.max_fan_in.get();
        let context = KeyedContext {
            codec: self.codec,
            config: self.config,
            primary: key_cmp,
            secondary: self.cmp,
            mode: std::marker::PhantomData,
        };
        let final_runs = reduce_runs(runs, fan_in, |group| context.spill_group(group))?;
        let execution = Execution::new(context, final_runs);
        Ok(KeyedRunMerge { execution })
    }
    pub(crate) fn merge_under_order(
        self,
        runs: Vec<SortedRun>,
    ) -> MergeResult<KeyedRunMerge<C, Cmp, (), crate::sorter::Keyed>, C::Error>
    where
        C: EncodeKeyedRun<<<C as KeyedCodec>::KeyedCursor<RunReader> as CodecCursor>::Record>,
        Cmp: crate::key::KeyedOrder<StoredKey = C::Key>
            + Compare<<C::KeyedCursor<RunReader> as CodecCursor>::Record>,
    {
        let fan_in = self.config.max_fan_in.get();
        let context = KeyedContext {
            codec: self.codec,
            config: self.config,
            primary: self.cmp,
            secondary: (),
            mode: std::marker::PhantomData,
        };
        let final_runs = reduce_runs(runs, fan_in, |group| context.spill_group(group))?;
        let execution = Execution::new(context, final_runs);
        Ok(KeyedRunMerge { execution })
    }
}

fn reduce_runs<CE>(
    mut runs: Vec<SortedRun>,
    fan_in: usize,
    mut spill_group: impl FnMut(Vec<SortedRun>) -> MergeResult<SortedRun, CE>,
) -> MergeResult<Vec<SortedRun>, CE> {
    while runs.len() > fan_in {
        let mut intermediate = Vec::new();
        while !runs.is_empty() {
            let chunk_end = runs.len().min(fan_in);
            let group = runs.drain(..chunk_end).collect();
            let run = spill_group(group)?;
            intermediate.push(run);
        }
        runs = intermediate;
    }
    Ok(runs)
}

fn intermediate_error<CE>(error: SortedItemsError<MergeError<CE>, CE>) -> MergeError<CE> {
    match error {
        SortedItemsError::Source(error) => error,
        SortedItemsError::Sink(error) => MergeError::Codec(error),
    }
}

// These are the only mode-specific operations. Selection, progress, and delivery
// are shared. A borrowed context lets intermediate passes use the final owner's
// configuration without copying its comparators.
trait MergeContext {
    type Error: std::error::Error + Send + Sync + 'static;
    type Cursor: CodecCursor<Error = Self::Error>;
    type Key;

    fn config(&self) -> &MergeConfig;
    fn open(&self, reader: RunReader) -> Result<Self::Cursor, Self::Error>;
    fn current_key(&self, cursor: &Self::Cursor) -> MergeResult<Self::Key, Self::Error>;
    fn compare(
        &self,
        readers: &mut [Self::Cursor],
        left: &HeapEntry<Self::Key>,
        right: &HeapEntry<Self::Key>,
    ) -> MergeResult<Ordering, Self::Error>;
}

impl<M: MergeContext> MergeContext for &M {
    type Error = M::Error;
    type Cursor = M::Cursor;
    type Key = M::Key;

    fn config(&self) -> &MergeConfig {
        M::config(self)
    }

    fn open(&self, reader: RunReader) -> Result<Self::Cursor, Self::Error> {
        M::open(self, reader)
    }

    fn current_key(&self, cursor: &Self::Cursor) -> MergeResult<Self::Key, Self::Error> {
        M::current_key(self, cursor)
    }

    fn compare(
        &self,
        readers: &mut [Self::Cursor],
        left: &HeapEntry<Self::Key>,
        right: &HeapEntry<Self::Key>,
    ) -> MergeResult<Ordering, Self::Error> {
        M::compare(self, readers, left, right)
    }
}

impl<C, Cmp> MergeContext for RunMerger<C, Cmp>
where
    C: Codec,
    Cmp: Compare<<C::Cursor<RunReader> as CodecCursor>::Record>,
{
    type Error = C::Error;
    type Cursor = C::Cursor<RunReader>;
    type Key = ();

    fn config(&self) -> &MergeConfig {
        &self.config
    }

    fn open(&self, reader: RunReader) -> Result<Self::Cursor, Self::Error> {
        self.codec.cursor(reader)
    }

    fn current_key(&self, _cursor: &Self::Cursor) -> MergeResult<(), Self::Error> {
        Ok(())
    }

    fn compare(
        &self,
        readers: &mut [Self::Cursor],
        left: &HeapEntry<()>,
        right: &HeapEntry<()>,
    ) -> MergeResult<Ordering, Self::Error> {
        let ordering = compare_records(readers, left.source, right.source, &self.cmp)?;
        Ok(ordering.then_with(|| left.source.cmp(&right.source)))
    }
}

struct KeyedContext<C: KeyedCodec, Primary, Secondary, M = ()> {
    codec: C,
    config: MergeConfig,
    primary: Primary,
    secondary: Secondary,
    mode: std::marker::PhantomData<fn() -> M>,
}

impl<C, KeyCmp, ItemCmp> MergeContext for KeyedContext<C, KeyCmp, ItemCmp>
where
    C: KeyedCodec,
    KeyCmp: Compare<C::Key>,
    ItemCmp: Compare<<C::KeyedCursor<RunReader> as CodecCursor>::Record>,
{
    type Error = C::Error;
    type Cursor = C::KeyedCursor<RunReader>;
    type Key = C::Key;

    fn config(&self) -> &MergeConfig {
        &self.config
    }

    fn open(&self, reader: RunReader) -> Result<Self::Cursor, Self::Error> {
        self.codec.keyed_cursor(reader)
    }

    fn current_key(&self, cursor: &Self::Cursor) -> MergeResult<Self::Key, Self::Error> {
        cursor
            .current_key()
            .map_err(MergeError::Codec)?
            .ok_or(MergeError::MissingCurrent)
    }

    fn compare(
        &self,
        readers: &mut [Self::Cursor],
        left: &HeapEntry<Self::Key>,
        right: &HeapEntry<Self::Key>,
    ) -> MergeResult<Ordering, Self::Error> {
        let key_ordering = self.primary.compare(&left.key, &right.key);
        compare_keyed_records(readers, left, right, key_ordering, &self.secondary)
    }
}

impl<C, O> MergeContext for KeyedContext<C, O, (), crate::sorter::Keyed>
where
    C: KeyedCodec,
    O: crate::key::KeyedOrder<StoredKey = C::Key>
        + Compare<<C::KeyedCursor<RunReader> as CodecCursor>::Record>,
{
    type Error = C::Error;
    type Cursor = C::KeyedCursor<RunReader>;
    type Key = C::Key;

    fn config(&self) -> &MergeConfig {
        &self.config
    }

    fn open(&self, reader: RunReader) -> Result<Self::Cursor, Self::Error> {
        self.codec.keyed_cursor(reader)
    }

    fn current_key(&self, cursor: &Self::Cursor) -> MergeResult<Self::Key, Self::Error> {
        cursor
            .current_key()
            .map_err(MergeError::Codec)?
            .ok_or(MergeError::MissingCurrent)
    }

    fn compare(
        &self,
        readers: &mut [Self::Cursor],
        left: &HeapEntry<Self::Key>,
        right: &HeapEntry<Self::Key>,
    ) -> MergeResult<Ordering, Self::Error> {
        let order = &self.primary;
        let key_ordering = order.compare_keys(&left.key, &right.key);
        compare_keyed_records(readers, left, right, key_ordering, order)
    }
}

fn compare_keyed_records<R, K, Cmp>(
    readers: &mut [R],
    left: &HeapEntry<K>,
    right: &HeapEntry<K>,
    key_ordering: Ordering,
    item_cmp: &Cmp,
) -> MergeResult<Ordering, R::Error>
where
    R: CodecCursor,
    Cmp: Compare<R::Record>,
{
    if !key_ordering.is_eq() {
        return Ok(key_ordering);
    }
    let ordering = compare_records(readers, left.source, right.source, item_cmp)?;
    Ok(ordering.then_with(|| left.source.cmp(&right.source)))
}

impl<C, KeyCmp, ItemCmp, M> KeyedContext<C, KeyCmp, ItemCmp, M>
where
    C: KeyedCodec
        + EncodeKeyedRun<<<C as KeyedCodec>::KeyedCursor<RunReader> as CodecCursor>::Record>,
    Self: MergeContext<Error = C::Error, Cursor = C::KeyedCursor<RunReader>, Key = C::Key>,
{
    fn spill_group(&self, runs: Vec<SortedRun>) -> MergeResult<SortedRun, C::Error> {
        let named = match &self.config.temp_dir {
            Some(dir) => tempfile::NamedTempFile::new_in(dir)?,
            None => tempfile::NamedTempFile::new()?,
        };
        let file = named.reopen().map_err(MergeError::Io)?;
        write_and_flush_run(file, self.config.write_buffer_bytes, |transport| {
            let mut writer = self.codec.keyed_writer(transport);
            let mut execution = Execution::new(self, runs);
            loop {
                let delivered = execution
                    .next_with(|state, winner| {
                        state.with_record(winner, |record| {
                            let entry = crate::key::Keyed::trusted(record, &winner.key);
                            writer.write_keyed(entry)
                        })
                    })
                    .map_err(intermediate_error)?;
                if delivered.is_none() {
                    break;
                }
            }
            writer.finish().map_err(MergeError::Codec)
        })?;
        Ok(SortedRun {
            path: named.into_temp_path(),
        })
    }
}

// Both indices identify positioned cursors. Disjoint mutable loans allow
// record access to perform lazy decoding independently.
fn compare_records<R, Cmp>(
    readers: &mut [R],
    left: usize,
    right: usize,
    cmp: &Cmp,
) -> MergeResult<Ordering, R::Error>
where
    R: CodecCursor,
    Cmp: Compare<R::Record>,
{
    if left == right {
        return Ok(Ordering::Equal);
    }
    let [left_reader, right_reader] = readers
        .get_disjoint_mut([left, right])
        .map_err(|_| MergeError::MissingCurrent)?;
    let right_result = left_reader
        .with_current(|left_record| {
            right_reader.with_current(|right_record| cmp.compare(left_record, right_record))
        })
        .map_err(MergeError::Codec)?
        .ok_or(MergeError::MissingCurrent)?;
    right_result
        .map_err(MergeError::Codec)?
        .ok_or(MergeError::MissingCurrent)
}

struct HeapEntry<K> {
    source: usize,
    key: K,
}

struct Selection<R, K> {
    readers: Vec<R>,
    heap: Vec<HeapEntry<K>>,
}

impl<R: CodecCursor, K> Selection<R, K> {
    fn open<M>(context: &M, runs: Vec<SortedRun>) -> MergeResult<Self, R::Error>
    where
        M: MergeContext<Cursor = R, Key = K, Error = R::Error>,
    {
        let mut readers = Vec::with_capacity(runs.len());
        let heap = Vec::with_capacity(runs.len());
        for run in runs {
            let transport = context.config().run_reader(&run)?;
            let cursor = context.open(transport).map_err(MergeError::Codec)?;
            readers.push(cursor);
        }
        let mut state = Self { readers, heap };
        for source in 0..state.readers.len() {
            state.refill(source, context)?;
        }
        Ok(state)
    }

    fn refill<M>(&mut self, source: usize, context: &M) -> MergeResult<(), R::Error>
    where
        M: MergeContext<Cursor = R, Key = K, Error = R::Error>,
    {
        let cursor = self
            .readers
            .get_mut(source)
            .ok_or(MergeError::MissingCurrent)?;
        let positioned = cursor.advance().map_err(MergeError::Codec)?;
        if positioned {
            let key = context.current_key(cursor)?;
            let entry = HeapEntry { source, key };
            heap_push_by(&mut self.heap, entry, |left, right| {
                context.compare(&mut self.readers, left, right)
            })?;
        }
        Ok(())
    }

    fn take_winner<M>(&mut self, context: &M) -> MergeResult<Option<HeapEntry<K>>, R::Error>
    where
        M: MergeContext<Cursor = R, Key = K, Error = R::Error>,
    {
        heap_pop_by(&mut self.heap, |left, right| {
            context.compare(&mut self.readers, left, right)
        })
    }

    fn with_record<Output, FE>(
        &mut self,
        winner: &HeapEntry<K>,
        visit: impl FnOnce(&R::Record) -> Result<Output, FE>,
    ) -> Result<Output, SortedItemsError<MergeError<R::Error>, FE>> {
        let reader = self
            .readers
            .get_mut(winner.source)
            .ok_or(SortedItemsError::Source(MergeError::MissingCurrent))?;
        let visited = reader
            .with_current(visit)
            .map_err(MergeError::Codec)
            .map_err(SortedItemsError::Source)?
            .ok_or(SortedItemsError::Source(MergeError::MissingCurrent))?;
        visited.map_err(SortedItemsError::Sink)
    }
}

// The caller supplies a min-heap and a consistent ordering for its live entries.
// Failed comparisons may leave the heap unordered; the execution then drops it.
fn heap_push_by<T, CE>(
    heap: &mut Vec<T>,
    entry: T,
    mut compare: impl FnMut(&T, &T) -> MergeResult<Ordering, CE>,
) -> MergeResult<(), CE> {
    let mut child = heap.len();
    heap.push(entry);
    while let Some(previous) = child.checked_sub(1) {
        let parent = previous / 2;
        let child_entry = heap.get(child).ok_or(MergeError::MissingCurrent)?;
        let parent_entry = heap.get(parent).ok_or(MergeError::MissingCurrent)?;
        let ordering = compare(child_entry, parent_entry)?;
        if !ordering.is_lt() {
            break;
        }
        // Both indices were validated above and are distinct.
        heap.swap(child, parent);
        child = parent;
    }
    Ok(())
}

fn heap_pop_by<T, CE>(
    heap: &mut Vec<T>,
    mut compare: impl FnMut(&T, &T) -> MergeResult<Ordering, CE>,
) -> MergeResult<Option<T>, CE> {
    if heap.is_empty() {
        return Ok(None);
    }
    let winner = heap.swap_remove(0);
    let mut parent = 0;
    // Indices below len / 2 are exactly the nodes with children. Thus
    // 2 * parent + 1 is below len and representable, including for ZSTs.
    while parent < heap.len() / 2 {
        let mut child = (parent << 1) | 1;
        let left_entry = heap.get(child).ok_or(MergeError::MissingCurrent)?;
        // A missing right child is normal for the last parent in an even
        // length heap. Checked addition also covers the usize boundary.
        let right_entry = child
            .checked_add(1)
            .and_then(|right| heap.get(right).map(|entry| (right, entry)));
        if let Some((right, right_entry)) = right_entry {
            let ordering = compare(right_entry, left_entry)?;
            if ordering.is_lt() {
                child = right;
            }
        }
        let child_entry = heap.get(child).ok_or(MergeError::MissingCurrent)?;
        let parent_entry = heap.get(parent).ok_or(MergeError::MissingCurrent)?;
        let ordering = compare(child_entry, parent_entry)?;
        if !ordering.is_lt() {
            break;
        }
        // Both indices were validated above and are distinct.
        heap.swap(parent, child);
        parent = child;
    }
    Ok(Some(winner))
}

enum MergePhase<S> {
    Pending(Vec<SortedRun>),
    Active(S),
    NeedsRefill { state: S, source: usize },
    Exhausted,
    Failed,
}

struct Execution<M, R, K> {
    context: M,
    phase: MergePhase<Selection<R, K>>,
}

impl<M: MergeContext> Execution<M, M::Cursor, M::Key> {
    const fn new(context: M, runs: Vec<SortedRun>) -> Self {
        Self {
            context,
            phase: MergePhase::Pending(runs),
        }
    }

    // Delivery may access only the removed winner. It never advances a cursor
    // or changes selection. All fallible work runs with Failed already installed.
    fn next_with<Output, FE>(
        &mut self,
        deliver: impl FnOnce(
            &mut Selection<M::Cursor, M::Key>,
            &HeapEntry<M::Key>,
        ) -> Result<Output, SortedItemsError<MergeError<M::Error>, FE>>,
    ) -> Result<Option<Output>, SortedItemsError<MergeError<M::Error>, FE>> {
        loop {
            let phase = std::mem::replace(&mut self.phase, MergePhase::Failed);
            match phase {
                MergePhase::Pending(runs) => {
                    let state =
                        Selection::open(&self.context, runs).map_err(SortedItemsError::Source)?;
                    self.phase = MergePhase::Active(state);
                }
                MergePhase::NeedsRefill { mut state, source } => {
                    state
                        .refill(source, &self.context)
                        .map_err(SortedItemsError::Source)?;
                    self.phase = MergePhase::Active(state);
                }
                MergePhase::Active(mut state) => {
                    let selected = state
                        .take_winner(&self.context)
                        .map_err(SortedItemsError::Source)?;
                    let Some(winner) = selected else {
                        self.phase = MergePhase::Exhausted;
                        return Ok(None);
                    };
                    let source = winner.source;
                    let output = deliver(&mut state, &winner)?;
                    self.phase = MergePhase::NeedsRefill { state, source };
                    return Ok(Some(output));
                }
                MergePhase::Exhausted => {
                    self.phase = MergePhase::Exhausted;
                    return Ok(None);
                }
                MergePhase::Failed => return Ok(None),
            }
        }
    }

    fn next_owned(&mut self) -> Option<MergeResult<<M::Cursor as TakeOwned>::Owned, M::Error>>
    where
        M::Cursor: TakeOwned,
    {
        let delivered: Result<_, SortedItemsError<_, Infallible>> =
            self.next_with(|state, winner| {
                let reader = state
                    .readers
                    .get_mut(winner.source)
                    .ok_or(SortedItemsError::Source(MergeError::MissingCurrent))?;
                let extracted = reader
                    .take_owned()
                    .map_err(MergeError::Codec)
                    .map_err(SortedItemsError::Source)?;
                let record = extracted
                    .ok_or(MergeError::MissingCurrent)
                    .map_err(SortedItemsError::Source)?;
                Ok(record)
            });
        match delivered {
            Ok(Some(record)) => Some(Ok(record)),
            Ok(None) => None,
            Err(SortedItemsError::Source(error)) => Some(Err(error)),
            Err(SortedItemsError::Sink(impossible)) => match impossible {},
        }
    }

    fn visit_items<F, FE>(
        mut self,
        mut visit: F,
    ) -> Result<(), SortedItemsError<MergeError<M::Error>, FE>>
    where
        F: FnMut(&<M::Cursor as CodecCursor>::Record) -> Result<(), FE>,
    {
        loop {
            let delivered =
                self.next_with(|state, winner| state.with_record(winner, &mut visit))?;
            if delivered.is_none() {
                return Ok(());
            }
        }
    }
}

/// Lazy merge over sorted runs spilled to disk.
///
/// The final runs open on first consumption. Borrowed traversal visits cursor
/// records; owned iteration is available only when the cursor implements
/// [`TakeOwned`]. The merger owns its codec, comparator, and configuration.
pub struct RunMerge<C: Codec, Cmp> {
    execution: Execution<RunMerger<C, Cmp>, C::Cursor<RunReader>, ()>,
}

impl<C, Cmp> Iterator for RunMerge<C, Cmp>
where
    C: Codec,
    C::Cursor<RunReader>: TakeOwned,
    Cmp: Compare<<C::Cursor<RunReader> as CodecCursor>::Record>,
{
    type Item = MergeResult<<C::Cursor<RunReader> as TakeOwned>::Owned, C::Error>;

    fn next(&mut self) -> Option<Self::Item> {
        self.execution.next_owned()
    }
}

impl<C, Cmp> VisitSortedItems for RunMerge<C, Cmp>
where
    C: Codec,
    Cmp: Compare<<C::Cursor<RunReader> as CodecCursor>::Record>,
{
    type Record = <C::Cursor<RunReader> as CodecCursor>::Record;
    type Error = MergeError<C::Error>;

    fn visit_items<F, FE>(self, visit: F) -> Result<(), SortedItemsError<Self::Error, FE>>
    where
        F: FnMut(&Self::Record) -> Result<(), FE>,
    {
        self.execution.visit_items(visit)
    }
}

type KeyedExecution<C, K, I, M> = Execution<
    KeyedContext<C, K, I, M>,
    <C as KeyedCodec>::KeyedCursor<RunReader>,
    <C as KeyedCodec>::Key,
>;

/// Lazy keyed merge over sorted runs spilled to disk.
///
/// Stored keys determine order, with borrowed record comparison on ties.
/// Traversal borrows the winning record; owned iteration additionally requires
/// the keyed cursor's [`TakeOwned`] capability.
pub struct KeyedRunMerge<C: KeyedCodec, KeyCmp, ItemCmp, M = ()> {
    execution: KeyedExecution<C, KeyCmp, ItemCmp, M>,
}

impl<C, KeyCmp, ItemCmp, M> Iterator for KeyedRunMerge<C, KeyCmp, ItemCmp, M>
where
    C: KeyedCodec,
    C::KeyedCursor<RunReader>: TakeOwned,
    KeyedContext<C, KeyCmp, ItemCmp, M>:
        MergeContext<Error = C::Error, Cursor = C::KeyedCursor<RunReader>, Key = C::Key>,
{
    type Item = MergeResult<<C::KeyedCursor<RunReader> as TakeOwned>::Owned, C::Error>;

    fn next(&mut self) -> Option<Self::Item> {
        self.execution.next_owned()
    }
}

impl<C, KeyCmp, ItemCmp, M> VisitSortedItems for KeyedRunMerge<C, KeyCmp, ItemCmp, M>
where
    C: KeyedCodec,
    KeyedContext<C, KeyCmp, ItemCmp, M>:
        MergeContext<Error = C::Error, Cursor = C::KeyedCursor<RunReader>, Key = C::Key>,
{
    type Record = <C::KeyedCursor<RunReader> as CodecCursor>::Record;
    type Error = MergeError<C::Error>;

    fn visit_items<F, FE>(self, visit: F) -> Result<(), SortedItemsError<Self::Error, FE>>
    where
        F: FnMut(&Self::Record) -> Result<(), FE>,
    {
        self.execution.visit_items(visit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy)]
    enum TransportFailure {
        None,
        WriteAfter(usize),
        Flush,
    }

    struct DirectWriter<W: Write>(W);

    impl<W: Write> CodecWriter<u64> for DirectWriter<W> {
        type Error = std::io::Error;

        fn write(&mut self, item: &u64) -> Result<(), Self::Error> {
            self.0.write_all(&item.to_le_bytes())
        }

        fn finish(self) -> Result<(), Self::Error> {
            Ok(())
        }
    }

    fn encode_test_run(destination: &mut impl Write) -> MergeResult<(), std::io::Error> {
        let mut writer = DirectWriter(destination);
        writer
            .write(&7)
            .and_then(|()| writer.finish())
            .map_err(MergeError::Codec)
    }

    struct ShortDestination {
        bytes: Vec<u8>,
        failure: TransportFailure,
    }

    impl Write for ShortDestination {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            if matches!(self.failure, TransportFailure::WriteAfter(limit) if self.bytes.len() >= limit)
            {
                return Err(std::io::Error::other("outer write failed"));
            }
            let accepted = bytes.len().min(3);
            self.bytes.extend_from_slice(&bytes[..accepted]);
            Ok(accepted)
        }

        fn flush(&mut self) -> std::io::Result<()> {
            if matches!(self.failure, TransportFailure::Flush) {
                return Err(std::io::Error::other("outer flush failed"));
            }
            Ok(())
        }
    }

    #[test]
    fn transport_completes_short_writes_and_classifies_outer_failures() {
        for failure in [
            TransportFailure::None,
            TransportFailure::WriteAfter(3),
            TransportFailure::Flush,
        ] {
            let (result, bytes) = {
                let mut destination = ShortDestination {
                    bytes: Vec::new(),
                    failure,
                };
                let result = write_and_flush_run(&mut destination, 64, encode_test_run);
                (result, destination.bytes)
            };

            match failure {
                TransportFailure::None => {
                    result.expect("complete all short transport writes");
                    assert_eq!(bytes, 7_u64.to_le_bytes(), "preserve every encoded byte");
                }
                TransportFailure::WriteAfter(_) | TransportFailure::Flush => {
                    let expected = if matches!(failure, TransportFailure::WriteAfter(_)) {
                        "outer write failed"
                    } else {
                        "outer flush failed"
                    };
                    assert!(
                        matches!(result, Err(MergeError::Io(error)) if error.to_string() == expected),
                        "outer transport failure must retain its I/O classification"
                    );
                }
            }
        }
    }

    #[test]
    fn transport_failure_during_encoding_remains_a_codec_error() {
        let mut destination = ShortDestination {
            bytes: Vec::new(),
            failure: TransportFailure::WriteAfter(0),
        };
        let result = write_and_flush_run(&mut destination, 0, encode_test_run);
        assert!(
            matches!(result, Err(MergeError::Codec(error)) if error.to_string() == "outer write failed"),
            "transport failure encountered by codec must remain a codec error"
        );
    }

    #[test]
    fn temporary_file_creation_and_lazy_reopen_errors_are_io() {
        let directory = tempfile::tempdir().expect("create directory for temporary file failures");
        let missing = directory.path().join("missing");
        let config = MergeConfig {
            temp_dir: Some(missing),
            ..MergeConfig::default()
        };
        let merger = RunMerger::new(U64Codec, Natural, config);
        assert!(
            matches!(merger.spill_sorted([7_u64]), Err(MergeError::Io(error)) if error.kind() == std::io::ErrorKind::NotFound),
            "missing temporary directory must fail during creation"
        );

        let config = MergeConfig {
            temp_dir: Some(directory.path().to_path_buf()),
            ..MergeConfig::default()
        };
        let merger = RunMerger::new(U64Codec, Natural, config);
        let run = merger
            .spill_sorted([7_u64])
            .expect("create run for reopen failure");
        std::fs::remove_file(&run.path).expect("remove run before lazy reopen");
        let mut output = merger.merge(vec![run]).expect("construct lazy merge");
        assert!(
            matches!(output.next(), Some(Err(MergeError::Io(error))) if error.kind() == std::io::ErrorKind::NotFound),
            "missing run must fail on lazy reopen"
        );
        assert!(
            output.next().is_none(),
            "reopen failure must terminate the merge"
        );
        let entries = std::fs::read_dir(directory.path()).expect("inspect temporary directory");
        assert_eq!(entries.count(), 0, "run path must be cleaned up");
    }

    #[test]
    fn buffer_error_preserves_display_and_source() {
        let error: MergeError<std::io::Error> = BufferError::CapacityOverflow.into();
        assert_eq!(
            error.to_string(),
            "run buffer error: buffer capacity overflow"
        );
        let source = std::error::Error::source(&error).expect("buffer source");
        assert_eq!(source.to_string(), "buffer capacity overflow");
        assert!(matches!(
            error,
            MergeError::Buffer(BufferError::CapacityOverflow)
        ));
    }

    #[test]
    fn heap_orders_entries_with_odd_and_even_lengths() {
        let mut heap = Vec::new();
        for value in [4, 1, 3, 1, 2, 5] {
            heap_push_by(&mut heap, value, |left, right| {
                Ok::<_, MergeError<std::io::Error>>(left.cmp(right))
            })
            .expect("push");
        }
        let mut actual = Vec::new();
        while let Some(value) = heap_pop_by(&mut heap, |left, right| {
            Ok::<_, MergeError<std::io::Error>>(left.cmp(right))
        })
        .expect("pop")
        {
            actual.push(value);
        }
        assert_eq!(actual, [1, 1, 2, 3, 4, 5]);
    }

    #[test]
    fn heap_preserves_comparison_error() {
        let mut heap = vec![1];
        let result = heap_push_by(&mut heap, 2, |_, _| {
            Err(MergeError::Codec(std::io::Error::other("comparison fault")))
        });
        assert!(matches!(
            result,
            Err(MergeError::Codec(error)) if error.to_string() == "comparison fault"
        ));
        let mut heap = vec![1, 2, 3];
        let result = heap_pop_by(&mut heap, |_, _| {
            Err(MergeError::Codec(std::io::Error::other(
                "pop comparison fault",
            )))
        });
        assert!(matches!(
            result,
            Err(MergeError::Codec(error)) if error.to_string() == "pop comparison fault"
        ));
    }

    #[derive(Clone, Copy)]
    struct U64Codec;

    #[derive(Clone, Copy)]
    struct U64KeyedCodec;

    #[derive(Clone, Copy)]
    struct U64View(u64);

    struct U64Writer<W: Write> {
        inner: BufWriter<W>,
    }

    impl<W: Write> CodecWriter<u64> for U64Writer<W> {
        type Error = std::io::Error;

        fn write(&mut self, item: &u64) -> Result<(), Self::Error> {
            self.inner.write_all(&item.to_le_bytes())
        }

        fn finish(mut self) -> Result<(), Self::Error> {
            self.inner.flush()
        }
    }

    impl<W: Write> CodecWriter<U64View> for U64Writer<W> {
        type Error = std::io::Error;

        fn write(&mut self, item: &U64View) -> Result<(), Self::Error> {
            self.inner.write_all(&item.0.to_le_bytes())
        }

        fn finish(mut self) -> Result<(), Self::Error> {
            self.inner.flush()
        }
    }

    struct U64Reader<R: Read> {
        inner: R,
        current: Option<u64>,
    }

    impl<R: Read> CodecCursor for U64Reader<R> {
        type Error = std::io::Error;
        type Record = u64;

        fn advance(&mut self) -> Result<bool, Self::Error> {
            let mut buf = [0u8; 8];
            match self.inner.read(&mut buf[..1]) {
                Ok(0) => {
                    self.current = None;
                    Ok(false)
                }
                Ok(_) => {
                    self.inner.read_exact(&mut buf[1..])?;
                    self.current = Some(u64::from_le_bytes(buf));
                    Ok(true)
                }
                Err(e) => Err(e),
            }
        }

        fn with_current<F>(
            &mut self,
            f: impl FnOnce(&Self::Record) -> F,
        ) -> Result<Option<F>, Self::Error> {
            Ok(self.current.as_ref().map(f))
        }
    }

    impl<R: Read> TakeOwned for U64Reader<R> {
        type Owned = u64;

        fn take_owned(&mut self) -> Result<Option<Self::Owned>, Self::Error> {
            Ok(self.current.take())
        }
    }

    impl Codec for U64Codec {
        type Error = std::io::Error;
        type Cursor<R: Read> = U64Reader<R>;

        fn cursor<R: Read>(&self, source: R) -> Result<U64Reader<R>, Self::Error> {
            Ok(U64Reader {
                inner: source,
                current: None,
            })
        }
    }

    impl EncodeRun<u64> for U64Codec {
        type Writer<W: Write> = U64Writer<W>;

        fn writer<W: Write>(&self, dest: W) -> U64Writer<W> {
            U64Writer {
                inner: BufWriter::new(dest),
            }
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum FaultOperation {
        Write,
        Finish,
        Open,
        Advance,
        Current,
        Take,
        Key,
    }

    struct FaultState {
        operation: FaultOperation,
        ordinal: usize,
        calls: Cell<usize>,
        live: Cell<usize>,
        peak: Cell<usize>,
    }

    impl FaultState {
        fn check(&self, operation: FaultOperation) -> std::io::Result<()> {
            if operation == self.operation {
                let calls = self
                    .calls
                    .get()
                    .checked_add(1)
                    .expect("fault call count fits");
                self.calls.set(calls);
                if calls == self.ordinal {
                    return Err(std::io::Error::other("selected cursor fault"));
                }
            }
            Ok(())
        }
    }

    #[derive(Clone, Copy)]
    struct FaultCodec<'a>(&'a FaultState);

    struct FaultReader<'a, R: Read> {
        inner: U64Reader<R>,
        state: &'a FaultState,
    }

    impl<R: Read> Drop for FaultReader<'_, R> {
        fn drop(&mut self) {
            let live = self
                .state
                .live
                .get()
                .checked_sub(1)
                .expect("live reader exists");
            self.state.live.set(live);
        }
    }

    impl<R: Read> CodecCursor for FaultReader<'_, R> {
        type Error = std::io::Error;
        type Record = u64;

        fn advance(&mut self) -> Result<bool, Self::Error> {
            self.state.check(FaultOperation::Advance)?;
            self.inner.advance()
        }

        fn with_current<T>(&mut self, f: impl FnOnce(&u64) -> T) -> Result<Option<T>, Self::Error> {
            self.state.check(FaultOperation::Current)?;
            self.inner.with_current(f)
        }
    }

    impl<R: Read> TakeOwned for FaultReader<'_, R> {
        type Owned = u64;

        fn take_owned(&mut self) -> Result<Option<u64>, Self::Error> {
            self.state.check(FaultOperation::Take)?;
            self.inner.take_owned()
        }
    }

    impl<'a> Codec for FaultCodec<'a> {
        type Error = std::io::Error;
        type Cursor<R: Read> = FaultReader<'a, R>;

        fn cursor<R: Read>(&self, source: R) -> Result<Self::Cursor<R>, Self::Error> {
            self.0.check(FaultOperation::Open)?;
            let live = self
                .0
                .live
                .get()
                .checked_add(1)
                .expect("live reader count fits");
            self.0.live.set(live);
            self.0.peak.set(self.0.peak.get().max(live));
            Ok(FaultReader {
                inner: U64Reader {
                    inner: source,
                    current: None,
                },
                state: self.0,
            })
        }
    }

    impl<'a> EncodeRun<u64> for FaultCodec<'a> {
        type Writer<W: Write> = FaultWriter<'a, W>;

        fn writer<W: Write>(&self, dest: W) -> Self::Writer<W> {
            FaultWriter {
                inner: U64Writer {
                    inner: BufWriter::new(dest),
                },
                state: self.0,
            }
        }
    }

    struct FaultWriter<'a, W: Write> {
        inner: U64Writer<W>,
        state: &'a FaultState,
    }

    impl<W: Write> CodecWriter<u64> for FaultWriter<'_, W> {
        type Error = std::io::Error;

        fn write(&mut self, item: &u64) -> Result<(), Self::Error> {
            self.state.check(FaultOperation::Write)?;
            self.inner.write(item)
        }

        fn finish(self) -> Result<(), Self::Error> {
            self.state.check(FaultOperation::Finish)?;
            <U64Writer<W> as CodecWriter<u64>>::finish(self.inner)
        }
    }

    struct FaultKeyedReader<'a, R: Read> {
        inner: U64OnlyKeyedReader<R>,
        state: &'a FaultState,
    }

    impl<R: Read> Drop for FaultKeyedReader<'_, R> {
        fn drop(&mut self) {
            let live = self
                .state
                .live
                .get()
                .checked_sub(1)
                .expect("live reader exists");
            self.state.live.set(live);
        }
    }

    impl<R: Read> CodecCursor for FaultKeyedReader<'_, R> {
        type Error = std::io::Error;
        type Record = u64;

        fn advance(&mut self) -> Result<bool, Self::Error> {
            self.inner.advance()
        }

        fn with_current<T>(&mut self, f: impl FnOnce(&u64) -> T) -> Result<Option<T>, Self::Error> {
            self.inner.with_current(f)
        }
    }

    impl<R: Read> TakeOwned for FaultKeyedReader<'_, R> {
        type Owned = u64;

        fn take_owned(&mut self) -> Result<Option<u64>, Self::Error> {
            self.inner.take_owned()
        }
    }

    impl<R: Read> KeyedCodecCursor<u8> for FaultKeyedReader<'_, R> {
        fn current_key(&self) -> Result<Option<u8>, Self::Error> {
            self.state.check(FaultOperation::Key)?;
            self.inner.current_key()
        }
    }

    impl<'a> KeyedCodec for FaultCodec<'a> {
        type Key = u8;
        type KeyedCursor<R: Read> = FaultKeyedReader<'a, R>;

        fn keyed_cursor<R: Read>(&self, source: R) -> Result<Self::KeyedCursor<R>, Self::Error> {
            let live = self
                .0
                .live
                .get()
                .checked_add(1)
                .expect("live reader count fits");
            self.0.live.set(live);
            self.0.peak.set(self.0.peak.get().max(live));
            Ok(FaultKeyedReader {
                inner: U64OnlyKeyedReader {
                    inner: source,
                    current_key: None,
                    current: None,
                },
                state: self.0,
            })
        }
    }

    impl EncodeKeyedRun<u64> for FaultCodec<'_> {
        type KeyedWriter<W: Write> = U64OnlyKeyedWriter<W>;

        fn keyed_writer<W: Write>(&self, dest: W) -> Self::KeyedWriter<W> {
            U64OnlyKeyedWriter {
                inner: BufWriter::new(dest),
            }
        }
    }

    impl DeriveKey<u64> for FaultCodec<'_> {
        fn derive_key(&self, item: &u64) -> u8 {
            U64KeyedCodec.derive_key(item)
        }
    }

    impl EncodeRun<U64View> for U64Codec {
        type Writer<W: Write> = U64Writer<W>;

        fn writer<W: Write>(&self, dest: W) -> U64Writer<W> {
            U64Writer {
                inner: BufWriter::new(dest),
            }
        }
    }

    struct U64KeyedReader<R: Read> {
        inner: R,
        current: Option<u64>,
    }

    impl<R: Read> CodecCursor for U64KeyedReader<R> {
        type Error = std::io::Error;
        type Record = u64;

        fn advance(&mut self) -> Result<bool, Self::Error> {
            let mut buf = [0u8; 8];
            match self.inner.read(&mut buf[..1]) {
                Ok(0) => {
                    self.current = None;
                    Ok(false)
                }
                Ok(_) => {
                    self.inner.read_exact(&mut buf[1..])?;
                    self.current = Some(u64::from_le_bytes(buf));
                    Ok(true)
                }
                Err(e) => Err(e),
            }
        }

        fn with_current<F>(
            &mut self,
            f: impl FnOnce(&Self::Record) -> F,
        ) -> Result<Option<F>, Self::Error> {
            Ok(self.current.as_ref().map(f))
        }
    }

    impl<R: Read> TakeOwned for U64KeyedReader<R> {
        type Owned = u64;

        fn take_owned(&mut self) -> Result<Option<Self::Owned>, Self::Error> {
            Ok(self.current.take())
        }
    }

    impl Codec for U64KeyedCodec {
        type Error = std::io::Error;
        type Cursor<R: Read> = U64KeyedReader<R>;

        fn cursor<R: Read>(&self, source: R) -> Result<U64KeyedReader<R>, Self::Error> {
            Ok(U64KeyedReader {
                inner: source,
                current: None,
            })
        }
    }

    struct U64OnlyKeyedWriter<W: Write> {
        inner: BufWriter<W>,
    }

    impl<W: Write> KeyedCodecWriter<u64, u8> for U64OnlyKeyedWriter<W> {
        type Error = std::io::Error;

        fn write_keyed(&mut self, entry: crate::key::Keyed<&u64, &u8>) -> Result<(), Self::Error> {
            let item = *entry.item();
            let key = *entry.stored_key();
            self.inner.write_all(&[*key])?;
            self.inner.write_all(&item.to_le_bytes())
        }

        fn finish(mut self) -> Result<(), Self::Error> {
            self.inner.flush()
        }
    }

    impl<W: Write> KeyedCodecWriter<U64View, u8> for U64OnlyKeyedWriter<W> {
        type Error = std::io::Error;

        fn write_keyed(
            &mut self,
            entry: crate::key::Keyed<&U64View, &u8>,
        ) -> Result<(), Self::Error> {
            let item = *entry.item();
            let key = *entry.stored_key();
            self.inner.write_all(&[*key])?;
            self.inner.write_all(&item.0.to_le_bytes())
        }

        fn finish(mut self) -> Result<(), Self::Error> {
            self.inner.flush()
        }
    }

    struct U64OnlyKeyedReader<R: Read> {
        inner: R,
        current_key: Option<u8>,
        current: Option<u64>,
    }

    impl<R: Read> CodecCursor for U64OnlyKeyedReader<R> {
        type Error = std::io::Error;
        type Record = u64;

        fn advance(&mut self) -> Result<bool, Self::Error> {
            let mut key = [0u8; 1];
            match self.inner.read(&mut key) {
                Ok(0) => {
                    self.current_key = None;
                    self.current = None;
                    Ok(false)
                }
                Ok(_) => {
                    let mut item = [0u8; 8];
                    self.inner.read_exact(&mut item)?;
                    self.current_key = Some(key[0]);
                    self.current = Some(u64::from_le_bytes(item));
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

    impl<R: Read> TakeOwned for U64OnlyKeyedReader<R> {
        type Owned = u64;

        fn take_owned(&mut self) -> Result<Option<Self::Owned>, Self::Error> {
            Ok(self.current.take())
        }
    }

    impl<R: Read> KeyedCodecCursor<u8> for U64OnlyKeyedReader<R> {
        fn current_key(&self) -> Result<Option<u8>, Self::Error> {
            Ok(self.current_key)
        }
    }

    impl KeyedCodec for U64KeyedCodec {
        type Key = u8;
        type KeyedCursor<R: Read> = U64OnlyKeyedReader<R>;

        fn keyed_cursor<R: Read>(&self, source: R) -> Result<Self::KeyedCursor<R>, Self::Error> {
            Ok(U64OnlyKeyedReader {
                inner: source,
                current_key: None,
                current: None,
            })
        }
    }

    impl EncodeKeyedRun<u64> for U64KeyedCodec {
        type KeyedWriter<W: Write> = U64OnlyKeyedWriter<W>;

        fn keyed_writer<W: Write>(&self, dest: W) -> Self::KeyedWriter<W> {
            U64OnlyKeyedWriter {
                inner: BufWriter::new(dest),
            }
        }
    }

    impl EncodeKeyedRun<U64View> for U64KeyedCodec {
        type KeyedWriter<W: Write> = U64OnlyKeyedWriter<W>;

        fn keyed_writer<W: Write>(&self, dest: W) -> Self::KeyedWriter<W> {
            U64OnlyKeyedWriter {
                inner: BufWriter::new(dest),
            }
        }
    }

    impl DeriveKey<u64> for U64KeyedCodec {
        fn derive_key(&self, item: &u64) -> u8 {
            // coarse key: values in the same decade tie
            u8::try_from(*item / 10).expect("test values should fit in u8")
        }
    }

    impl DeriveKey<U64View> for U64KeyedCodec {
        fn derive_key(&self, item: &U64View) -> u8 {
            u8::try_from(item.0 / 10).expect("test values should fit in u8")
        }
    }

    fn default_merger() -> RunMerger<U64Codec, Natural> {
        RunMerger::new(U64Codec, Natural, MergeConfig::default())
    }

    #[test]
    fn missing_selected_record_is_source_not_sink() {
        let reader = U64Reader {
            inner: std::io::empty(),
            current: None,
        };
        let mut selection = Selection {
            readers: vec![reader],
            heap: Vec::<HeapEntry<()>>::new(),
        };
        let winner = HeapEntry { source: 0, key: () };
        let result =
            selection.with_record(&winner, |_| -> Result<(), &'static str> { Err("sink") });
        assert!(matches!(
            result,
            Err(SortedItemsError::Source(MergeError::MissingCurrent))
        ));
        selection.readers[0].current = Some(1);
        let result =
            selection.with_record(&winner, |_| -> Result<(), &'static str> { Err("sink") });
        assert!(matches!(result, Err(SortedItemsError::Sink("sink"))));
    }

    #[test]
    fn missing_compared_record_and_key_are_not_codec_errors() {
        let mut readers = vec![
            U64Reader {
                inner: std::io::empty(),
                current: Some(1),
            },
            U64Reader {
                inner: std::io::empty(),
                current: None,
            },
        ];
        assert!(matches!(
            compare_records(&mut readers, 0, 1, &Natural),
            Err(MergeError::MissingCurrent)
        ));
        let context = KeyedContext {
            codec: U64KeyedCodec,
            config: MergeConfig::default(),
            primary: Natural,
            secondary: Natural,
            mode: std::marker::PhantomData,
        };
        let reader = U64OnlyKeyedReader {
            inner: std::io::BufReader::new(tempfile::tempfile().expect("open")),
            current_key: None,
            current: None,
        };
        assert!(matches!(
            context.current_key(&reader),
            Err(MergeError::MissingCurrent)
        ));
    }

    #[test]
    fn spill_and_merge_single_run() {
        let merger = default_merger();
        let run = merger
            .spill_sorted(vec![1u64, 3, 5, 7, 9])
            .expect("spilling should succeed");

        let results: Vec<u64> = merger
            .merge(vec![run])
            .expect("merging should succeed")
            .map(|r| r.expect("reading should succeed"))
            .collect();

        assert_eq!(results, vec![1, 3, 5, 7, 9]);
    }

    #[test]
    fn spill_sorted_accepts_write_side_items_that_differ_from_read_items() {
        let merger = default_merger();
        let run = merger
            .spill_sorted([U64View(1), U64View(3), U64View(5)])
            .expect("spilling views should succeed");

        let results: Vec<u64> = merger
            .merge(vec![run])
            .expect("merging should succeed")
            .map(|r| r.expect("reading should succeed"))
            .collect();

        assert_eq!(results, vec![1, 3, 5]);
    }

    #[test]
    fn merge_two_interleaved_runs() {
        let merger = default_merger();
        let run_a = merger.spill_sorted(vec![1u64, 3, 5]).expect("spill A");
        let run_b = merger.spill_sorted(vec![2u64, 4, 6]).expect("spill B");

        let results: Vec<u64> = merger
            .merge(vec![run_a, run_b])
            .expect("merge")
            .map(|r| r.expect("read"))
            .collect();

        assert_eq!(results, vec![1, 2, 3, 4, 5, 6]);
    }

    #[test]
    fn merge_preserves_duplicates_across_runs() {
        let merger = default_merger();
        let run_a = merger.spill_sorted(vec![1u64, 3, 5]).expect("spill");
        let run_b = merger.spill_sorted(vec![1u64, 3, 7]).expect("spill");

        let results: Vec<u64> = merger
            .merge(vec![run_a, run_b])
            .expect("merge")
            .map(|r| r.expect("read"))
            .collect();

        assert_eq!(results, vec![1, 1, 3, 3, 5, 7]);
    }

    #[test]
    fn merge_empty_run_list() {
        let merger = default_merger();
        let mut results = merger.merge(vec![]).expect("merge zero runs");

        assert!(results.next().is_none());
    }

    #[test]
    fn merge_single_empty_run() {
        let merger = default_merger();
        let run = merger
            .spill_sorted(std::iter::empty::<u64>())
            .expect("spill empty");

        let mut results = merger.merge(vec![run]).expect("merge");

        assert!(results.next().is_none());
    }

    #[test]
    fn merge_three_runs() {
        let merger = default_merger();
        let a = merger.spill_sorted(vec![1u64, 4, 7]).expect("spill");
        let b = merger.spill_sorted(vec![2u64, 5, 8]).expect("spill");
        let c = merger.spill_sorted(vec![3u64, 6, 9]).expect("spill");

        let results: Vec<u64> = merger
            .merge(vec![a, b, c])
            .expect("merge")
            .map(|r| r.expect("read"))
            .collect();

        assert_eq!(results, vec![1, 2, 3, 4, 5, 6, 7, 8, 9]);
    }

    #[test]
    fn merge_different_sized_runs() {
        let merger = default_merger();
        let a = merger.spill_sorted(vec![1u64]).expect("spill");
        let b = merger.spill_sorted(vec![2u64, 3, 4, 5, 6]).expect("spill");
        let c = merger.spill_sorted(vec![7u64, 8]).expect("spill");

        let results: Vec<u64> = merger
            .merge(vec![a, b, c])
            .expect("merge")
            .map(|r| r.expect("read"))
            .collect();

        assert_eq!(results, vec![1, 2, 3, 4, 5, 6, 7, 8]);
    }

    #[test]
    fn bounded_fan_in_triggers_intermediate_spill() {
        let config = MergeConfig {
            max_fan_in: NonZeroUsize::new(2).expect("2 is not zero"),
            ..MergeConfig::default()
        };
        let merger = RunMerger::new(U64Codec, Natural, config);

        let a = merger.spill_sorted(vec![1u64, 4]).expect("spill");
        let b = merger.spill_sorted(vec![2u64, 5]).expect("spill");
        let c = merger.spill_sorted(vec![3u64, 6]).expect("spill");

        let results: Vec<u64> = merger
            .merge(vec![a, b, c])
            .expect("merge with fan-in=2")
            .map(|r| r.expect("read"))
            .collect();

        assert_eq!(results, vec![1, 2, 3, 4, 5, 6]);
    }

    #[test]
    fn merge_many_runs_with_small_fan_in() {
        let config = MergeConfig {
            max_fan_in: NonZeroUsize::new(3).expect("3 is not zero"),
            ..MergeConfig::default()
        };
        let merger = RunMerger::new(U64Codec, Natural, config);

        let runs: Vec<SortedRun> = (0..10)
            .map(|i: u64| {
                let start = i.checked_mul(3).expect("test value fits");
                let second = start.checked_add(1).expect("test value fits");
                let third = start.checked_add(2).expect("test value fits");
                merger
                    .spill_sorted(vec![start, second, third])
                    .expect("spill")
            })
            .collect();

        let results: Vec<u64> = merger
            .merge(runs)
            .expect("merge 10 runs")
            .map(|r| r.expect("read"))
            .collect();

        let expected: Vec<u64> = (0..30).collect();
        assert_eq!(results, expected);
    }

    #[test]
    fn merge_config_default_has_sensible_values() {
        let config = MergeConfig::default();
        assert_eq!(config.max_fan_in.get(), 128);
        assert_eq!(config.read_buffer_bytes, 64 * 1024);
        assert_eq!(config.write_buffer_bytes, 64 * 1024);
        assert!(config.temp_dir.is_none());
    }

    #[test]
    fn custom_temp_dir_works() {
        let temp_dir = tempfile::tempdir().expect("create temp dir");
        let config = MergeConfig {
            temp_dir: Some(temp_dir.path().to_path_buf()),
            ..MergeConfig::default()
        };
        let merger = RunMerger::new(U64Codec, Natural, config);

        let run = merger.spill_sorted(vec![1u64, 2, 3]).expect("spill");
        let results: Vec<u64> = merger
            .merge(vec![run])
            .expect("merge")
            .map(|r| r.expect("read"))
            .collect();

        assert_eq!(results, vec![1, 2, 3]);
    }

    #[test]
    fn keyed_merge_falls_back_to_full_record_order_when_keys_tie() {
        let merger = RunMerger::new(U64KeyedCodec, Natural, MergeConfig::default());

        // Keys are item/10, so 11/12/18/19 all tie on key=1 across runs.
        // Correct output requires fallback comparison on the full record.
        let run_a = merger
            .spill_sorted_with_keys(vec![11u64, 19, 25])
            .expect("spill A");
        let run_b = merger
            .spill_sorted_with_keys(vec![12u64, 18, 26])
            .expect("spill B");

        let results: Vec<u64> = merger
            .merge_keyed(vec![run_a, run_b], Natural)
            .expect("keyed merge")
            .map(|r| r.expect("read"))
            .collect();

        assert_eq!(results, vec![11, 12, 18, 19, 25, 26]);
    }

    #[test]
    fn spill_sorted_with_keys_accepts_write_side_items_that_differ_from_read_items() {
        let merger = RunMerger::new(U64KeyedCodec, Natural, MergeConfig::default());
        let run = merger
            .spill_sorted_with_keys([U64View(11), U64View(19), U64View(25)])
            .expect("spilling keyed views should succeed");

        let results: Vec<u64> = merger
            .merge_keyed(vec![run], Natural)
            .expect("keyed merge should succeed")
            .map(|r| r.expect("reading should succeed"))
            .collect();

        assert_eq!(results, vec![11, 19, 25]);
    }

    #[test]
    fn nonexistent_temp_dir_returns_io_error() {
        let config = MergeConfig {
            temp_dir: Some(PathBuf::from("/nonexistent/path/should/not/exist")),
            ..MergeConfig::default()
        };
        let merger = RunMerger::new(U64Codec, Natural, config);

        let result = merger.spill_sorted(vec![1u64, 2, 3]);
        assert!(
            matches!(result, Err(MergeError::Io(_))),
            "nonexistent temp dir should produce Io error, got: {result:?}"
        );
    }

    #[test]
    fn intermediate_refill_fault_retires_all_runs_and_readers() {
        let directory =
            tempfile::tempdir().expect("create directory for intermediate refill fault");
        let state = FaultState {
            operation: FaultOperation::Advance,
            ordinal: 3,
            calls: Cell::new(0),
            live: Cell::new(0),
            peak: Cell::new(0),
        };
        let config = MergeConfig {
            max_fan_in: NonZeroUsize::new(2).expect("fan-in two is nonzero"),
            temp_dir: Some(directory.path().to_path_buf()),
            ..MergeConfig::default()
        };
        let merger = RunMerger::new(FaultCodec(&state), Natural, config);
        let mut runs = Vec::new();
        for value in [0_u64, 1, 2] {
            let run = merger
                .spill_sorted([value])
                .expect("spill input for intermediate refill fault");
            runs.push(run);
        }

        let result = merger.merge(runs);

        match result {
            Err(MergeError::Codec(error)) => {
                assert_eq!(
                    error.to_string(),
                    "selected cursor fault",
                    "intermediate refill error"
                );
            }
            Err(error) => panic!("unexpected intermediate refill error: {error:?}"),
            Ok(_) => panic!("intermediate refill should fail at advance ordinal 3"),
        }
        assert_eq!(state.calls.get(), 3, "intermediate refill fault reached");
        assert_eq!(state.live.get(), 0, "intermediate readers retired");
        assert!(state.peak.get() <= 2, "intermediate reader fan-in");
        let remaining = std::fs::read_dir(directory.path())
            .expect("inspect intermediate refill directory")
            .count();
        assert_eq!(remaining, 0, "intermediate and input run files retired");
    }

    mod proptests {
        use super::*;

        // The high bytes identify a record; only the low byte participates in ordering.
        #[derive(Clone, Copy)]
        struct RoundedScoreCodec;

        #[derive(Clone, Copy)]
        struct ScoreOnly;

        impl Compare<u64> for ScoreOnly {
            fn compare(&self, left: &u64, right: &u64) -> Ordering {
                (left & 255).cmp(&(right & 255))
            }
        }

        impl Codec for RoundedScoreCodec {
            type Error = std::io::Error;
            type Cursor<R: Read> = U64KeyedReader<R>;

            fn cursor<R: Read>(&self, source: R) -> Result<Self::Cursor<R>, Self::Error> {
                U64KeyedCodec.cursor(source)
            }
        }

        struct RoundedScoreReader<R: Read>(U64OnlyKeyedReader<R>);

        impl<R: Read> CodecCursor for RoundedScoreReader<R> {
            type Error = std::io::Error;
            type Record = u64;

            fn advance(&mut self) -> Result<bool, Self::Error> {
                let advanced = self.0.advance()?;
                if let Some(record) = &mut self.0.current {
                    *record &= !3;
                }
                Ok(advanced)
            }

            fn with_current<T>(
                &mut self,
                f: impl FnOnce(&u64) -> T,
            ) -> Result<Option<T>, Self::Error> {
                self.0.with_current(f)
            }
        }

        impl<R: Read> TakeOwned for RoundedScoreReader<R> {
            type Owned = u64;

            fn take_owned(&mut self) -> Result<Option<u64>, Self::Error> {
                self.0.take_owned()
            }
        }

        impl<R: Read> KeyedCodecCursor<u8> for RoundedScoreReader<R> {
            fn current_key(&self) -> Result<Option<u8>, Self::Error> {
                self.0.current_key()
            }
        }

        impl KeyedCodec for RoundedScoreCodec {
            type Key = u8;
            type KeyedCursor<R: Read> = RoundedScoreReader<R>;

            fn keyed_cursor<R: Read>(
                &self,
                source: R,
            ) -> Result<Self::KeyedCursor<R>, Self::Error> {
                let reader = U64KeyedCodec.keyed_cursor(source)?;
                Ok(RoundedScoreReader(reader))
            }
        }

        impl EncodeKeyedRun<u64> for RoundedScoreCodec {
            type KeyedWriter<W: Write> = U64OnlyKeyedWriter<W>;

            fn keyed_writer<W: Write>(&self, dest: W) -> Self::KeyedWriter<W> {
                U64OnlyKeyedWriter {
                    inner: BufWriter::new(dest),
                }
            }
        }

        impl DeriveKey<u64> for RoundedScoreCodec {
            fn derive_key(&self, item: &u64) -> u8 {
                u8::try_from(item & 255).expect("masked score fits in u8")
            }
        }

        fn inspect_scored_run(run: &SortedRun, context: &str) -> Vec<(u64, u8)> {
            let file = run
                .reopen()
                .unwrap_or_else(|error| panic!("{context}: open sorted run file: {error}"));
            let mut cursor = RoundedScoreCodec
                .keyed_cursor(file)
                .unwrap_or_else(|error| panic!("{context}: create keyed run cursor: {error}"));
            let mut entries = Vec::new();

            loop {
                let index = entries.len();
                let advanced = cursor.advance().unwrap_or_else(|error| {
                    panic!("{context}: advance to record {index}: {error}")
                });
                if !advanced {
                    break;
                }

                let key = cursor
                    .current_key()
                    .unwrap_or_else(|error| {
                        panic!("{context}: read stored key for record {index}: {error}")
                    })
                    .expect("positioned key");
                let record = cursor
                    .with_current(|record| *record)
                    .unwrap_or_else(|error| {
                        panic!("{context}: read record data at index {index}: {error}")
                    })
                    .expect("positioned record");
                entries.push((record, key));
            }

            entries
        }

        fn independently_rounded_record(record: u64) -> u64 {
            let identity = record >> 8;
            let original_score = record & 255;
            let rounded_score = original_score & !3;

            (identity << 8) | rounded_score
        }

        fn assert_final_scored_records(
            original: &[u64],
            actual: &[u64],
            fan_in: usize,
            count: usize,
        ) {
            let original_scores: Vec<u8> = {
                let mut scores = original
                    .iter()
                    .map(|record| u8::try_from(record & 255).expect("masked score fits in u8"))
                    .collect::<Vec<_>>();
                scores.sort_unstable();
                scores
            };

            let actual_scores: Vec<u8> = actual
                .iter()
                .enumerate()
                .map(|(index, record)| {
                    let identity = usize::try_from(record >> 8).expect("identity fits in usize");
                    let original_record = original.get(identity).unwrap_or_else(|| {
                        panic!("read final record {index}: unknown identity {identity}: fan-in={fan_in}, initial runs={count}")
                    });
                    u8::try_from(original_record & 255).expect("masked score fits in u8")
                })
                .collect();

            assert_eq!(
                actual_scores, original_scores,
                "final original-key order: fan-in={fan_in}, initial runs={count}"
            );
            let expected: Vec<u64> = {
                let mut records = original
                    .iter()
                    .copied()
                    .map(independently_rounded_record)
                    .collect::<Vec<_>>();
                records.sort_unstable();
                records
            };
            let actual_sorted = {
                let mut records = actual.to_vec();
                records.sort_unstable();
                records
            };

            assert_eq!(
                actual_sorted, expected,
                "final transformed record multiset: fan-in={fan_in}, initial runs={count}"
            );
        }

        fn scored_input_runs(scores: Vec<Vec<u8>>) -> Vec<Vec<u64>> {
            let mut next_identity = 0_u64;
            let mut runs = Vec::new();

            for mut batch in scores {
                // Every run contains the same non-multiple of four.
                batch.push(1);
                batch.sort_unstable();

                let first_identity = next_identity;
                let batch_len = u64::try_from(batch.len()).expect("batch length fits in u64");
                next_identity = next_identity
                    .checked_add(batch_len)
                    .expect("identity fits in u64");
                let records = batch
                    .into_iter()
                    .enumerate()
                    .map(|(index, score)| {
                        let offset = u64::try_from(index).expect("index fits in u64");
                        let identity = first_identity
                            .checked_add(offset)
                            .expect("identity fits in u64");
                        (identity << 8) | u64::from(score)
                    })
                    .collect();
                runs.push(records);
            }

            runs
        }

        fn assert_intermediate_scored_run(
            original: &[u64],
            expected: Vec<(u64, u8)>,
            actual: Vec<(u64, u8)>,
            label: &str,
        ) {
            for (record_index, &(record, key)) in actual.iter().enumerate() {
                let identity = usize::try_from(record >> 8).expect("identity fits in usize");
                let original_record = original.get(identity).unwrap_or_else(|| {
                    panic!("{label}: unknown identity at record {record_index}: {identity}")
                });
                let original_score = original_record & 255;
                assert_eq!(
                    u64::from(key),
                    original_score,
                    "{label}: original key at record {record_index}, identity={identity}"
                );
            }

            let keys_are_ordered = actual.windows(2).all(|pair| pair[0].1 <= pair[1].1);
            assert!(
                keys_are_ordered,
                "{label}: intermediate records are not in stored key order"
            );

            let expected = {
                let mut entries = expected;
                entries.sort_unstable();
                entries
            };
            let actual = {
                let mut entries = actual;
                entries.sort_unstable();
                entries
            };
            assert_eq!(actual, expected, "{label}: record and key multiset");
        }

        fn assert_original_keys_through_two_passes(fan_in: usize, scores: Vec<Vec<u8>>) {
            let count = fan_in
                .checked_mul(fan_in)
                .and_then(|n| n.checked_add(1))
                .expect("run count fits");
            let config = merge_config(fan_in, count);
            let merger = RunMerger::new(RoundedScoreCodec, ScoreOnly, config.clone());
            let batches = scored_input_runs(scores);
            let original: Vec<u64> = batches.iter().flatten().copied().collect();
            let runs: Vec<SortedRun> = batches
                .into_iter()
                .enumerate()
                .map(|(run_index, records)| {
                    merger.spill_sorted_with_keys(records).unwrap_or_else(|error| {
                        panic!("spill input run {run_index}: fan-in={fan_in}, initial runs={count}: {error:?}")
                    })
                })
                .collect();

            assert_eq!(
                runs.len(),
                count,
                "initial run count: fan-in={fan_in}, initial runs={count}"
            );
            let context = KeyedContext {
                codec: RoundedScoreCodec,
                config,
                primary: Natural,
                secondary: ScoreOnly,
                mode: std::marker::PhantomData::<fn() -> ()>,
            };

            let mut writes = 0;
            let reduced = reduce_runs(runs, fan_in, |group| {
                // f²+1 inputs produce f+1 writes in pass one, then two in pass two.
                let first_pass_writes = fan_in.checked_add(1).expect("pass count fits");
                let pass = if writes < first_pass_writes { 1 } else { 2 };
                let run_index = if pass == 1 {
                    writes
                } else {
                    writes.checked_sub(first_pass_writes).expect("second pass follows first")
                };
                let label = format!(
                    "intermediate pass {pass}, run {run_index}: fan-in={fan_in}, initial runs={count}"
                );

                let source = if pass == 1 { "initial" } else { "previous intermediate" };
                let expected: Vec<_> = group
                    .iter()
                    .enumerate()
                    .flat_map(|(input_index, run)| {
                        let input_label = format!("{label}: read {source} input file {input_index}");
                        inspect_scored_run(run, &input_label)
                    })
                    .collect();

                let run = context
                    .spill_group(group)
                    .unwrap_or_else(|error| panic!("{label}: write intermediate sorted run: {error:?}"));

                let output_label = format!("{label}: read newly written intermediate file");
                let actual = inspect_scored_run(&run, &output_label);
                assert_intermediate_scored_run(&original, expected, actual, &label);

                writes = writes.checked_add(1).expect("write count fits");
                Ok(run)
            })
            .unwrap_or_else(|error: MergeError<std::io::Error>| {
                panic!("merge input sorted runs into intermediate runs: fan-in={fan_in}, initial runs={count}: {error:?}")
            });

            assert_eq!(
                writes,
                fan_in.checked_add(3).expect("write count fits"),
                "two intermediate passes: fan-in={fan_in}, initial runs={count}"
            );
            assert_eq!(
                reduced.len(),
                2,
                "runs after two intermediate passes: fan-in={fan_in}, initial runs={count}"
            );
            let output = merger
                .merge_keyed(reduced, Natural)
                .unwrap_or_else(|error| {
                    panic!("start final merge: fan-in={fan_in}, initial runs={count}: {error:?}")
                });
            let actual: Vec<u64> = output
                .enumerate()
                .map(|(index, result)| {
                    result.unwrap_or_else(|error| {
                        panic!("read final record {index}: fan-in={fan_in}, initial runs={count}: {error:?}")
                    })
                })
                .collect();

            assert_final_scored_records(&original, &actual, fan_in, count);
        }

        #[test]
        fn original_keys_survive_two_passes_for_fan_in_two_three_and_four() {
            for fan_in in 2_usize..=4 {
                let count = fan_in
                    .checked_mul(fan_in)
                    .and_then(|n| n.checked_add(1))
                    .expect("run count fits");
                let scores = vec![vec![0, 3, 4, 7]; count];
                assert_original_keys_through_two_passes(fan_in, scores);
            }
        }

        #[derive(Clone, Copy, Debug)]
        enum InitialRunCount {
            OneBelowFanIn,
            EqualToFanIn,
            OneAboveFanIn,
            EqualToFanInSquared,
            OneAboveFanInSquared,
        }

        fn initial_run_count(fan_in: usize, scenario: InitialRunCount) -> usize {
            match scenario {
                InitialRunCount::OneBelowFanIn => {
                    fan_in.checked_sub(1).expect("fan-in is positive")
                }
                InitialRunCount::EqualToFanIn => fan_in,
                InitialRunCount::OneAboveFanIn => fan_in.checked_add(1).expect("run count fits"),
                InitialRunCount::EqualToFanInSquared => {
                    fan_in.checked_mul(fan_in).expect("run count fits")
                }
                InitialRunCount::OneAboveFanInSquared => fan_in
                    .checked_mul(fan_in)
                    .and_then(|n| n.checked_add(1))
                    .expect("run count fits"),
            }
        }

        fn sorted_input_runs(
            scenario: InitialRunCount,
        ) -> impl Strategy<Value = (usize, Vec<Vec<u64>>)> {
            (2usize..=4).prop_flat_map(move |fan_in| {
                let count = initial_run_count(fan_in, scenario);
                let value = prop_oneof![8 => 0u64..8, 1 => Just(u64::MAX), 1 => 0u64..=u64::MAX];

                let batch = proptest::collection::vec(value, 1..=16).prop_map(|mut values| {
                    values.sort_unstable();
                    values
                });

                proptest::collection::vec(batch, count).prop_map(move |batches| (fan_in, batches))
            })
        }

        fn merge_config(fan_in: usize, initial_count: usize) -> MergeConfig {
            let max_fan_in = NonZeroUsize::new(fan_in).unwrap_or_else(|| {
                panic!(
                    "configure merge: fan-in {fan_in} must be nonzero; initial runs={initial_count}"
                )
            });
            MergeConfig {
                max_fan_in,
                ..MergeConfig::default()
            }
        }

        fn spill_runs(
            merger: &RunMerger<U64Codec, Natural>,
            batches: &[Vec<u64>],
            fan_in: usize,
        ) -> Vec<SortedRun> {
            let initial_count = batches.len();
            batches
                .iter()
                .enumerate()
                .map(|(run_index, batch)| {
                    merger
                        .spill_sorted(batch.iter().copied())
                        .unwrap_or_else(|error| {
                            panic!("spill input run {run_index}: fan-in={fan_in}, initial runs={initial_count}: {error:?}")
                        })
                })
                .collect()
        }

        fn collect_merged_values(
            merger: RunMerger<U64Codec, Natural>,
            runs: Vec<SortedRun>,
            fan_in: usize,
            initial_count: usize,
        ) -> Vec<u64> {
            let output = merger
                .merge(runs)
                .unwrap_or_else(|error| {
                    panic!("failed to start merging sorted runs: fan-in={fan_in}, initial runs={initial_count}: {error:?}")
                });

            output
                .enumerate()
                .map(|(record_index, result)| {
                    result.unwrap_or_else(|error| {
                        panic!("read merged output record {record_index}: fan-in={fan_in}, initial runs={initial_count}: {error:?}")
                    })
                })
                .collect()
        }

        fn assert_merge_preserves_sorted_input_values(
            fan_in: usize,
            batches: &[Vec<u64>],
        ) -> Result<(), TestCaseError> {
            let initial_count = batches.len();
            let expected: Vec<u64> = {
                let mut values = batches.iter().flatten().copied().collect::<Vec<_>>();
                values.sort_unstable();
                values
            };

            let config = merge_config(fan_in, initial_count);
            let merger = RunMerger::new(U64Codec, Natural, config);
            let runs = spill_runs(&merger, batches, fan_in);

            prop_assert_eq!(
                runs.len(),
                initial_count,
                "spilled run count: fan-in={}, initial runs={}",
                fan_in,
                initial_count
            );
            let actual = collect_merged_values(merger, runs, fan_in, initial_count);

            prop_assert_eq!(
                actual,
                expected,
                "merged values differ from sorted input values: fan-in={}, initial runs={}",
                fan_in,
                initial_count
            );

            Ok(())
        }

        #[test]
        fn merge_preserves_all_values_including_when_input_runs_are_empty() {
            let scenarios = [
                InitialRunCount::OneBelowFanIn,
                InitialRunCount::EqualToFanIn,
                InitialRunCount::OneAboveFanIn,
                InitialRunCount::EqualToFanInSquared,
                InitialRunCount::OneAboveFanInSquared,
            ];

            for fan_in in 2..=4 {
                for scenario in scenarios {
                    let count = initial_run_count(fan_in, scenario);
                    let batches = vec![vec![0, 1, 1, u64::MAX]; count];
                    assert_merge_preserves_sorted_input_values(fan_in, &batches)
                        .unwrap_or_else(|error| panic!("check initial run count scenario {scenario:?}: fan-in={fan_in}, initial runs={count}: {error}"));
                }

                for batches in [
                    vec![],
                    vec![vec![], vec![]],
                    vec![vec![], vec![0, 1], vec![]],
                ] {
                    let count = batches.len();
                    assert_merge_preserves_sorted_input_values(fan_in, &batches)
                        .unwrap_or_else(|error| panic!("check empty input runs: fan-in={fan_in}, initial runs={count}: {error}"));
                }

                let count = initial_run_count(fan_in, InitialRunCount::OneAboveFanInSquared);
                let mut mixed = vec![vec![]; count];
                mixed[fan_in] = vec![0, 1, 1, u64::MAX];
                let count = mixed.len();
                assert_merge_preserves_sorted_input_values(fan_in, &mixed)
                    .unwrap_or_else(|error| panic!("check mixed empty runs through intermediate merges: fan-in={fan_in}, initial runs={count}: {error}"));
            }
        }

        #[test]
        fn intermediate_merge_passes_respect_fan_in_and_expected_run_counts() {
            let scenarios = [
                InitialRunCount::OneBelowFanIn,
                InitialRunCount::EqualToFanIn,
                InitialRunCount::OneAboveFanIn,
                InitialRunCount::EqualToFanInSquared,
                InitialRunCount::OneAboveFanInSquared,
            ];

            for fan_in in 2..=4 {
                for scenario in scenarios {
                    let count = initial_run_count(fan_in, scenario);
                    let batches = vec![vec![1]; count];
                    let config = merge_config(fan_in, count);
                    let merger = RunMerger::new(U64Codec, Natural, config);
                    let runs = spill_runs(&merger, &batches, fan_in);

                    let mut group_sizes = Vec::new();
                    let reduced = reduce_runs(runs, fan_in, |group| {
                        group_sizes.push(group.len());
                        merger.spill_group(group)
                    })
                    .unwrap_or_else(|error| panic!("failed to write intermediate sorted run: fan-in={fan_in}, initial runs={count}, input run counts for each intermediate merge={group_sizes:?}: {error:?}"));

                    let (expected_groups, expected_count) = match scenario {
                        InitialRunCount::OneBelowFanIn | InitialRunCount::EqualToFanIn => {
                            (vec![], count)
                        }
                        InitialRunCount::OneAboveFanIn => (vec![fan_in, 1], 2),
                        InitialRunCount::EqualToFanInSquared => (vec![fan_in; fan_in], fan_in),
                        InitialRunCount::OneAboveFanInSquared => {
                            let mut groups = vec![fan_in; fan_in];
                            groups.extend([1, fan_in, 1]);
                            (groups, 2)
                        }
                    };

                    assert_eq!(
                        group_sizes, expected_groups,
                        "input run counts for each intermediate merge: fan-in={fan_in}, initial runs={count}, scenario={scenario:?}"
                    );
                    assert_eq!(
                        reduced.len(),
                        expected_count,
                        "runs after intermediate merges: fan-in={fan_in}, initial runs={count}, scenario={scenario:?}"
                    );
                    if fan_in == 2 && count == 5 {
                        assert_eq!(
                            group_sizes,
                            [2, 2, 1, 2, 1],
                            "two intermediate merge passes: fan-in={fan_in}, initial runs={count}"
                        );
                    }

                    let output = collect_merged_values(merger, reduced, fan_in, count);
                    assert_eq!(
                        output,
                        vec![1; count],
                        "intermediate and final merges preserve values: fan-in={fan_in}, initial runs={count}"
                    );
                }
            }
        }

        proptest! {
            #![proptest_config({
                let mut config = ProptestConfig::default();
                if std::env::var_os("PROPTEST_CASES").is_none() {
                    config.cases = 32;
                }
                config.max_shrink_iters = 512;
                config.failure_persistence = Some(Box::new(FileFailurePersistence::Direct(concat!(
                    env!("CARGO_MANIFEST_DIR"), "/proptest-regressions/merge.txt"
                ))));
                config
            })]

            #[test]
            fn keyed_cursor_faults_stop_output_and_retire_readers(ordinal in 1usize..=12) {
                let directory = tempfile::tempdir().expect("create isolated directory for keyed fault");
                let state = FaultState {
                    operation: FaultOperation::Key,
                    ordinal,
                    calls: Cell::new(0),
                    live: Cell::new(0),
                    peak: Cell::new(0),
                };
                let config = MergeConfig {
                    max_fan_in: NonZeroUsize::new(3).expect("fan-in three is nonzero"),
                    temp_dir: Some(directory.path().to_path_buf()),
                    ..MergeConfig::default()
                };
                let merger = RunMerger::new(FaultCodec(&state), Natural, config);
                let mut runs = Vec::new();
                for run in 0..3_u64 {
                    let values = [run, run.checked_add(3).expect("value fits"), run.checked_add(6).expect("value fits"), run.checked_add(9).expect("value fits")];
                    let spilled = merger.spill_sorted_with_keys(values).unwrap_or_else(|error| {
                        panic!("spill keyed initial run {run}: key ordinal={ordinal}: {error:?}")
                    });
                    runs.push(spilled);
                }

                let mut output = merger.merge_keyed(runs, Natural).unwrap_or_else(|error| {
                    panic!("prepare final keyed merge: key ordinal={ordinal}: {error:?}")
                });
                let mut delivered = Vec::new();
                let mut fault_reached = false;
                for _ in 0..=12 {
                    match output.next() {
                        Some(Ok(value)) => delivered.push(value),
                        Some(Err(MergeError::Codec(error))) => {
                            assert_eq!(error.to_string(), "selected cursor fault", "key access ordinal={ordinal}");
                            fault_reached = true;
                            break;
                        }
                        other => panic!("expected final key fault: ordinal={ordinal}, delivered={delivered:?}, result={other:?}"),
                    }
                }

                prop_assert!(fault_reached, "key fault not reached within 12 records: ordinal={}, delivered={:?}", ordinal, delivered);
                // Three initial keys seed the nonempty runs; subsequent keys
                // are fetched only after the preceding winner was delivered.
                let count = ordinal.saturating_sub(3);
                let count = u64::try_from(count).expect("count fits in u64");
                let expected: Vec<u64> = (0..count).collect();
                prop_assert_eq!(&delivered, &expected, "final keyed prefix: key ordinal={}", ordinal);
                prop_assert!(output.next().is_none(), "terminal keyed output: key ordinal={}", ordinal);
                drop(output);
                prop_assert_eq!(state.calls.get(), ordinal, "key fault reached: ordinal={}", ordinal);
                prop_assert_eq!(state.live.get(), 0, "keyed readers retired: ordinal={}", ordinal);
                let remaining = std::fs::read_dir(directory.path()).expect("inspect keyed fault directory").count();
                prop_assert_eq!(remaining, 0, "keyed run files retired: ordinal={}", ordinal);
            }

            #[test]
            fn visitor_failure_stops_callbacks_and_retires_readers(ordinal in 1usize..=12) {
                let directory = tempfile::tempdir().expect("create isolated directory for visitor fault");
                let state = FaultState {
                    operation: FaultOperation::Advance,
                    ordinal: 256,
                    calls: Cell::new(0),
                    live: Cell::new(0),
                    peak: Cell::new(0),
                };
                let config = MergeConfig {
                    max_fan_in: NonZeroUsize::new(3).expect("fan-in three is nonzero"),
                    temp_dir: Some(directory.path().to_path_buf()),
                    ..MergeConfig::default()
                };
                let merger = RunMerger::new(FaultCodec(&state), Natural, config);
                let mut runs = Vec::new();
                for run in 0..3_u64 {
                    let values = [run, run.checked_add(3).expect("value fits"), run.checked_add(6).expect("value fits"), run.checked_add(9).expect("value fits")];
                    let spilled = merger.spill_sorted(values).unwrap_or_else(|error| {
                        panic!("spill visitor input run {run}: callback ordinal={ordinal}: {error:?}")
                    });
                    runs.push(spilled);
                }

                let output = merger.merge(runs).expect("prepare visitor final merge");
                let mut visited = Vec::new();
                let mut advances_at_error = None;
                let result = output.visit_items(|value| {
                    visited.push(*value);
                    if visited.len() == ordinal {
                        advances_at_error = Some(state.calls.get());
                        Err("visitor stopped")
                    } else {
                        Ok(())
                    }
                });

                prop_assert!(matches!(result, Err(SortedItemsError::Sink("visitor stopped"))), "visitor error: ordinal={}, result={:?}", ordinal, result);
                prop_assert_eq!(advances_at_error, Some(state.calls.get()), "no cursor advance after visitor error: ordinal={}", ordinal);
                let ordinal_u64 = u64::try_from(ordinal).expect("ordinal fits in u64");
                let expected: Vec<u64> = (0..ordinal_u64).collect();
                prop_assert_eq!(visited, expected, "callbacks including failing visit: ordinal={}", ordinal);
                prop_assert_eq!(state.live.get(), 0, "readers retired after visitor error: ordinal={}", ordinal);
                let remaining = std::fs::read_dir(directory.path()).expect("inspect visitor fault directory").count();
                prop_assert_eq!(remaining, 0, "run files retired after visitor error: ordinal={}", ordinal);
            }

            #[test]
            fn initial_and_intermediate_writer_faults_release_runs_and_readers(
                operation in prop_oneof![Just(FaultOperation::Write), Just(FaultOperation::Finish)],
                ordinal in 1usize..=4,
            ) {
                let directory = tempfile::tempdir().expect("create isolated directory for writer fault");
                let state = FaultState {
                    operation,
                    ordinal,
                    calls: Cell::new(0),
                    live: Cell::new(0),
                    peak: Cell::new(0),
                };
                let config = MergeConfig {
                    max_fan_in: NonZeroUsize::new(2).expect("fan-in two is nonzero"),
                    temp_dir: Some(directory.path().to_path_buf()),
                    ..MergeConfig::default()
                };
                let merger = RunMerger::new(FaultCodec(&state), Natural, config);
                let mut runs = Vec::new();
                let mut failure = None;
                for index in 0..3_u64 {
                    match merger.spill_sorted([index]) {
                        Ok(run) => runs.push(run),
                        Err(error) => {
                            failure = Some(error);
                            break;
                        }
                    }
                }
                if failure.is_none() {
                    match merger.merge(runs) {
                        Err(error) => failure = Some(error),
                        Ok(_) => panic!("expected intermediate writer fault: operation={operation:?}, ordinal={ordinal}"),
                    }
                } else {
                    drop(runs);
                }

                match failure {
                    Some(MergeError::Codec(error)) => assert_eq!(
                        error.to_string(), "selected cursor fault",
                        "writer fault provenance: operation={operation:?}, ordinal={ordinal}"
                    ),
                    other => panic!("expected codec writer fault: operation={operation:?}, ordinal={ordinal}, result={other:?}"),
                }
                prop_assert_eq!(state.calls.get(), ordinal, "writer fault reached: operation={:?}, ordinal={}", operation, ordinal);
                prop_assert_eq!(state.live.get(), 0, "readers retired after writer fault: operation={:?}, ordinal={}", operation, ordinal);
                let remaining = std::fs::read_dir(directory.path()).expect("inspect writer fault directory").count();
                prop_assert_eq!(remaining, 0, "run files retired after writer fault: operation={:?}, ordinal={}", operation, ordinal);
            }

            #[test]
            fn cursor_faults_stop_owned_output_and_release_readers(
                (operation, ordinal) in prop_oneof![
                    (Just(FaultOperation::Open), 1usize..=3),
                    (Just(FaultOperation::Advance), 1usize..=12),
                    (Just(FaultOperation::Current), 1usize..=4),
                    (Just(FaultOperation::Take), 1usize..=12),
                ],
            ) {
                let directory = tempfile::tempdir().expect("create isolated directory for final merge");
                let state = FaultState {
                    operation,
                    ordinal,
                    calls: Cell::new(0),
                    live: Cell::new(0),
                    peak: Cell::new(0),
                };
                let config = MergeConfig {
                    max_fan_in: NonZeroUsize::new(3).expect("fan-in three is nonzero"),
                    temp_dir: Some(directory.path().to_path_buf()),
                    ..MergeConfig::default()
                };
                let merger = RunMerger::new(FaultCodec(&state), Natural, config);
                let mut runs = Vec::new();
                for run in 0..3_u64 {
                    let values = [run, run.checked_add(3).expect("value fits"), run.checked_add(6).expect("value fits"), run.checked_add(9).expect("value fits")];
                    let spilled = merger.spill_sorted(values).unwrap_or_else(|error| {
                        panic!("spill initial run {run}: operation={operation:?}, ordinal={ordinal}: {error:?}")
                    });
                    runs.push(spilled);
                }

                let mut output = merger.merge(runs).unwrap_or_else(|error| {
                    panic!("prepare final merge: operation={operation:?}, ordinal={ordinal}: {error:?}")
                });
                let mut delivered = Vec::new();
                let mut fault_reached = false;
                for _ in 0..=12 {
                    match output.next() {
                        Some(Ok(value)) => delivered.push(value),
                        Some(Err(MergeError::Codec(error))) => {
                            assert_eq!(error.to_string(), "selected cursor fault", "final merge operation={operation:?}, ordinal={ordinal}");
                            fault_reached = true;
                            break;
                        }
                        other => panic!("expected selected final merge fault: operation={operation:?}, ordinal={ordinal}, delivered={delivered:?}, result={other:?}"),
                    }
                }

                prop_assert!(fault_reached, "fault not reached within 12 records: operation={:?}, ordinal={}, delivered={:?}", operation, ordinal, delivered);
                // Opening and seeding precede delivery. A successful take
                // delivers one winner; each later advance refills that winner.
                let count = match operation {
                    FaultOperation::Open => 0,
                    FaultOperation::Take => ordinal.checked_sub(1).expect("ordinal is positive"),
                    FaultOperation::Advance => ordinal.saturating_sub(3),
                    FaultOperation::Current => delivered.len(),
                    _ => return Err(proptest::test_runner::TestCaseError::fail("only generated cursor operations are selected")),
                };
                let count = u64::try_from(count).expect("count fits in u64");
                let expected: Vec<u64> = (0..count).collect();
                prop_assert_eq!(&delivered, &expected, "lawful final prefix: operation={:?}, ordinal={}", operation, ordinal);
                prop_assert!(output.next().is_none(), "terminal owned output: operation={operation:?}, ordinal={ordinal}");
                drop(output);
                prop_assert_eq!(state.calls.get(), ordinal, "fault reached: operation={:?}, ordinal={}", operation, ordinal);
                prop_assert_eq!(state.live.get(), 0, "readers retired after final merge fault: operation={:?}, ordinal={}", operation, ordinal);
                prop_assert!(state.peak.get() <= 3, "reader fan-in: operation={operation:?}, ordinal={ordinal}");
                let remaining = std::fs::read_dir(directory.path()).expect("inspect final merge directory").count();
                prop_assert_eq!(remaining, 0, "run files retired after final merge fault: operation={:?}, ordinal={}", operation, ordinal);
            }

            #[test]
            fn readers_and_run_files_retire_after_completion_or_early_drop(
                fan_in in 2usize..=4,
                early_drop in any::<bool>(),
            ) {
                let count = fan_in.checked_mul(fan_in).and_then(|n| n.checked_add(1)).expect("run count fits");
                let directory = tempfile::tempdir().expect("create isolated directory for multipass merge");
                let state = FaultState {
                    operation: FaultOperation::Open,
                    ordinal: 256,
                    calls: Cell::new(0),
                    live: Cell::new(0),
                    peak: Cell::new(0),
                };
                let config = MergeConfig {
                    max_fan_in: NonZeroUsize::new(fan_in).expect("generated fan-in is nonzero"),
                    temp_dir: Some(directory.path().to_path_buf()),
                    ..MergeConfig::default()
                };
                let merger = RunMerger::new(FaultCodec(&state), Natural, config);
                let mut runs = Vec::new();
                for index in 0..count {
                    let value = u64::try_from(index).expect("index fits in u64");
                    let run = merger.spill_sorted([value]).unwrap_or_else(|error| {
                        panic!("spill initial run {index}: fan-in={fan_in}, initial runs={count}: {error:?}")
                    });
                    runs.push(run);
                }

                let mut output = merger.merge(runs).unwrap_or_else(|error| {
                    panic!("intermediate merge: fan-in={fan_in}, initial runs={count}: {error:?}")
                });
                let mut delivered = Vec::new();
                let limit = if early_drop { 1 } else { count };
                for index in 0..limit {
                    let value = output.next().unwrap_or_else(|| {
                        panic!("missing final record {index}: fan-in={fan_in}, initial runs={count}")
                    }).unwrap_or_else(|error| {
                        panic!("deliver final record {index}: fan-in={fan_in}, initial runs={count}: {error:?}")
                    });
                    delivered.push(value);
                }
                if !early_drop {
                    prop_assert!(output.next().is_none(), "final merge exhausted: fan-in={}, initial runs={}", fan_in, count);
                }
                drop(output);

                let limit = u64::try_from(limit).expect("limit fits in u64");
                let expected: Vec<u64> = (0..limit).collect();
                prop_assert_eq!(delivered, expected, "final prefix: fan-in={}, initial runs={}, early drop={}", fan_in, count, early_drop);
                prop_assert_eq!(state.live.get(), 0, "readers retired: fan-in={}, initial runs={}, early drop={}", fan_in, count, early_drop);
                prop_assert!(state.peak.get() <= fan_in, "reader fan-in: fan-in={}, initial runs={}, peak={}", fan_in, count, state.peak.get());
                let remaining = std::fs::read_dir(directory.path()).expect("inspect multipass merge directory").count();
                prop_assert_eq!(remaining, 0, "run files retired: fan-in={}, initial runs={}, early drop={}", fan_in, count, early_drop);
            }

            #[test]
            fn original_keys_stay_with_records_through_two_intermediate_passes(
                (fan_in, scores) in (2usize..=4).prop_flat_map(|fan_in| {
                    let run_count = fan_in.checked_mul(fan_in).and_then(|n| n.checked_add(1)).expect("run count fits");
                    let run = proptest::collection::vec(0u8..64, 0..4);
                    proptest::collection::vec(run, run_count)
                        .prop_map(move |scores| (fan_in, scores))
                })
            ) {
                assert_original_keys_through_two_passes(fan_in, scores);
            }

            #[test]
            fn merge_preserves_values_with_one_fewer_run_than_fan_in((fan_in, batches) in sorted_input_runs(InitialRunCount::OneBelowFanIn)) {
                assert_merge_preserves_sorted_input_values(fan_in, &batches)?;
            }

            #[test]
            fn merge_preserves_values_with_runs_equal_to_fan_in((fan_in, batches) in sorted_input_runs(InitialRunCount::EqualToFanIn)) {
                assert_merge_preserves_sorted_input_values(fan_in, &batches)?;
            }

            #[test]
            fn merge_preserves_values_with_one_more_run_than_fan_in((fan_in, batches) in sorted_input_runs(InitialRunCount::OneAboveFanIn)) {
                assert_merge_preserves_sorted_input_values(fan_in, &batches)?;
            }

            #[test]
            fn merge_preserves_values_with_runs_equal_to_fan_in_squared((fan_in, batches) in sorted_input_runs(InitialRunCount::EqualToFanInSquared)) {
                assert_merge_preserves_sorted_input_values(fan_in, &batches)?;
            }

            #[test]
            fn merge_preserves_values_with_one_more_run_than_fan_in_squared((fan_in, batches) in sorted_input_runs(InitialRunCount::OneAboveFanInSquared)) {
                assert_merge_preserves_sorted_input_values(fan_in, &batches)?;
            }
        }
    }
}
