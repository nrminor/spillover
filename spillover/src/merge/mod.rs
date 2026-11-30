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
    path::PathBuf,
};

use crate::{
    SortedItemsError,
    codec::{
        Codec, CodecCursor, CodecWriter, EncodeKeyedRun, EncodeRun, KeyedCodec, KeyedCodecCursor,
        KeyedCodecWriter, TakeOwned,
    },
    compare::Compare,
    error::BufferError,
    merge_mode,
    sorted::VisitSortedItems,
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

/// Maximum number of runs merged in one pass, always at least two.
///
/// A value below two cannot reduce the number of runs.
///
/// ```
/// use spillover::FanIn;
///
/// const FAN_IN: FanIn = match FanIn::new(4) {
///     Some(value) => value,
///     None => panic!("fan-in must be at least two"),
/// };
/// assert_eq!(FAN_IN.get(), 4);
/// ```
///
/// ```compile_fail,E0080
/// use spillover::FanIn;
///
/// const INVALID: FanIn = match FanIn::new(1) {
///     Some(value) => value,
///     None => panic!("fan-in must be at least two"),
/// };
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FanIn(usize);

impl FanIn {
    /// Validate a maximum number of runs per merge pass.
    #[must_use]
    pub const fn new(value: usize) -> Option<Self> {
        if value >= 2 { Some(Self(value)) } else { None }
    }

    /// Return the validated maximum number of runs.
    #[must_use]
    pub const fn get(self) -> usize {
        self.0
    }
}

/// Configuration for the merge engine.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct MergeConfig {
    /// Maximum number of sorted runs to merge in a single pass.
    pub max_fan_in: FanIn,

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

impl Default for MergeConfig {
    fn default() -> Self {
        Self {
            max_fan_in: FanIn(128),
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

    fn reopen_buffered(&self, capacity: usize) -> std::io::Result<RunReader> {
        let file = self.reopen()?;
        Ok(BufReader::with_capacity(capacity, file))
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
        let fan_in = self.config.max_fan_in;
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
        let fan_in = self.config.max_fan_in;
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
    ) -> MergeResult<KeyedRunMerge<C, Cmp, (), merge_mode::Keyed>, C::Error>
    where
        C: EncodeKeyedRun<<<C as KeyedCodec>::KeyedCursor<RunReader> as CodecCursor>::Record>,
        Cmp: crate::key::KeyedOrder<StoredKey = C::Key>
            + Compare<<C::KeyedCursor<RunReader> as CodecCursor>::Record>,
    {
        let fan_in = self.config.max_fan_in;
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
    fan_in: FanIn,
    mut spill_group: impl FnMut(Vec<SortedRun>) -> MergeResult<SortedRun, CE>,
) -> MergeResult<Vec<SortedRun>, CE> {
    let fan_in = fan_in.get();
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

impl<C, O> MergeContext for KeyedContext<C, O, (), merge_mode::Keyed>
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
            let capacity = context.config().read_buffer_bytes;
            let transport = run.reopen_buffered(capacity).map_err(MergeError::Io)?;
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

    fn take_owned(&mut self, winner: &HeapEntry<K>) -> MergeResult<R::Owned, R::Error>
    where
        R: TakeOwned,
    {
        let reader = self
            .readers
            .get_mut(winner.source)
            .ok_or(MergeError::MissingCurrent)?;
        let extracted = reader.take_owned().map_err(MergeError::Codec)?;
        extracted.ok_or(MergeError::MissingCurrent)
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
            self.next_with(|selection, winner| {
                selection
                    .take_owned(winner)
                    .map_err(SortedItemsError::Source)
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
mod tests;
