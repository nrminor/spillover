//! The external sorter — the main entry point for sorting
//! larger-than-memory datasets.
//!
//! [`Sorter`] ties together all the trait axes ([`SortKey`],
//! [`Compare`], [`Codec`], [`AdjacentDeduplicator`], [`ChunkSorter`]) and the
//! merge engine into a single, configurable pipeline. Construct
//! one via the type-state [`Builder`], push items into it, and
//! call [`finish`](Sorter::finish) to get a finalized sorted output
//! handle.
//!
//! The doc-hidden window types and builder methods are integration hooks
//! for companion crates, not a supported application API. The companion
//! builder checks that the codec, order and chunk sorter accept the window's
//! borrowed items before passing storage to Core.
//!
//! [`SortKey`]: crate::key::SortKey
//! [`Compare`]: crate::compare::Compare
//! [`Codec`]: crate::codec::Codec
//! [`AdjacentDeduplicator`]: crate::dedup::AdjacentDeduplicator
//! [`ChunkSorter`]: crate::chunk::ChunkSorter

use std::{alloc::Layout, borrow::BorrowMut, fs::File, io::BufReader, marker::PhantomData};

mod builder;
mod from_inputs;
pub mod in_memory;
#[cfg(test)]
mod tests;

pub use crate::{
    error::BufferError,
    merge_mode::{Keyed, Unkeyed},
    sorted::{Sorted, SortedItems, VisitSortedItems},
};
pub use builder::{
    Builder, ByteLimit, CountBased, FromInputs, HasCodec, HasFlushStrategy, HasKeyedCodec,
    HasOrder, HasSortKey, ItemLimit, NeedsCodec, NeedsFlushStrategy, NeedsLimit, NeedsOrder,
    NeedsSortKey,
};

use crate::{
    chunk::{ChunkSorter, EstimateSortMemory, SortMemorySummary},
    codec::{Codec, CodecCursor, EncodeKeyedRun, EncodeRun, KeyedCodec},
    compare::Compare,
    dedup::Deduplicated,
    key::{DeriveKey, EstimateKeyMemory, KeyCompare, KeyMemory, KeyedEntryCompare, SortKey},
    merge::{KeyedRunMerge, MergeConfig, MergeError, RunMerge, RunMerger, RunWriter, SortedRun},
};
use get_size2::GetSize;

use binding::FlushStrategy;

/// Configuration for the [`Sorter`].
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct SorterConfig {
    /// Configuration for the merge engine.
    pub merge: MergeConfig,
}

type OrdinaryRecord<C> = <<C as Codec>::Cursor<BufReader<File>> as CodecCursor>::Record;
type KeyedRecord<C> = <<C as KeyedCodec>::KeyedCursor<BufReader<File>> as CodecCursor>::Record;

/// A disk-spilling external sorter.
///
/// Push items via [`push`](Self::push), then call
/// [`finish`](Self::finish) to spill residual items, perform required intermediate
/// merges, and return lazy sorted output with optional adjacent deduplication.
///
/// Buffered inputs and decoded records may have different representations.
/// The key extractor or complete order must support both representations.
/// Owned iteration additionally requires the cursor's
/// [`TakeOwned`](crate::codec::TakeOwned) capability.
///
/// - `T`: the item type being sorted
/// - `SK`: a [`SortKey`] extractor or complete record order;
///   keyed complete orders also supply stored-key comparison and derivation
/// - `Cod`: [`Codec`] — reads temporary runs; [`EncodeRun`] and
///   [`EncodeKeyedRun`] supply writing
/// - `Cmp`: [`Compare`] on the key-extractor path, supporting extracted
///   keys and, for keyed merging, stored keys; unused for complete orders
/// - `D`: adjacent post-merge deduplication
/// - `CS`: [`ChunkSorter`] — in-memory sort algorithm and
///   threading model
/// - `M`: merge strategy marker ([`Unkeyed`] or [`Keyed`])
pub struct Sorter<T, SK, Cod, Cmp, D, CS, M = Unkeyed, L = ()>
where
    binding::SelectSession: binding::Binding<T, SK, Cod, Cmp, CS, M, L>,
{
    session: <binding::SelectSession as binding::Binding<T, SK, Cod, Cmp, CS, M, L>>::Session,
    dedup: Option<D>,
    flush: <binding::SelectSession as binding::Binding<T, SK, Cod, Cmp, CS, M, L>>::Policy,
    _marker: std::marker::PhantomData<M>,
}

type SorterSession<T, SK, Cod, Cmp, CS, M> =
    Session<OwnedBuffer<T>, RunAccumulator<SK, Cod, Cmp, CS, M>>;

type WindowUnkeyed<B, H, O, C, D, CS> = Sorter<(), O, C, (), D, CS, Unkeyed, WindowBuffer<B, H>>;

type MeasuredUnkeyed<B, H, O, C, D, CS> =
    Sorter<(), O, C, (), D, CS, Unkeyed, MeasuredBuffer<B, H>>;

type WindowKeyed<B, H, O, C, D, CS> = Sorter<(), O, C, (), D, CS, Keyed, WindowBuffer<B, H>>;

type MeasuredKeyed<B, H, O, C, D, CS> = Sorter<(), O, C, (), D, CS, Keyed, MeasuredBuffer<B, H>>;

/// An exclusive loan of reusable storage, held by a sorter.
#[doc(hidden)]
pub type ArenaBuffer<'arena, B> = WindowBuffer<B, &'arena mut B>;

/// The measured policy for a sorter with borrowed storage.
#[doc(hidden)]
pub type MeasuredArena<'arena, B> = MeasuredBuffer<B, &'arena mut B>;

/// The measured policy for a sorter with a window buffer.
#[doc(hidden)]
pub struct MeasuredBuffer<B, H>(PhantomData<WindowBuffer<B, H>>);

/// Holds caller-provided window storage by value or by exclusive loan.
#[doc(hidden)]
pub struct WindowBuffer<B, H> {
    storage: H,
    _buffer: PhantomData<fn() -> B>,
}

impl<Storage> WindowBuffer<Storage, Storage> {
    /// Move storage into the sorter.
    #[must_use]
    pub const fn owned(storage: Storage) -> Self {
        Self {
            storage,
            _buffer: PhantomData,
        }
    }
}

impl<'arena, B> WindowBuffer<B, &'arena mut B> {
    /// Lend storage to the sorter.
    pub const fn borrowed(storage: &'arena mut B) -> Self {
        Self {
            storage,
            _buffer: PhantomData,
        }
    }
}

mod binding {
    use super::{KeyedCodec, MaybeItemSize, MergeConfig, SortedRun};

    /// Flush policy used by the key-extractor builder.
    pub enum FlushStrategy {
        /// Flush according to estimated bytes.
        Bytes {
            /// Maximum estimated bytes.
            budget: usize,
        },
        /// Flush according to fixed-size storage.
        FixedSize {
            /// Maximum modeled bytes.
            budget: usize,
        },
        /// Flush according to item count.
        Items {
            /// Maximum buffered items.
            max_items: usize,
        },
    }

    pub struct OwnedBuffer<T> {
        pub(super) items: Vec<T>,
        pub(super) active_bytes: usize,
        pub(super) item_size: MaybeItemSize<T>,
    }

    pub struct Session<B, A> {
        pub(super) buffer: B,
        pub(super) accumulator: A,
    }

    pub struct RunAccumulator<SK, Cod, Cmp, CS, M> {
        pub(super) sort_key: SK,
        pub(super) codec: Cod,
        pub(super) compare: Cmp,
        pub(super) chunk_sort: CS,
        pub(super) merge_config: MergeConfig,
        pub(super) runs: Vec<SortedRun>,
        pub(super) _marker: std::marker::PhantomData<fn() -> M>,
    }

    pub struct OrderedAccumulator<O, C: KeyedCodec, CS, A = ()> {
        pub(super) order: O,
        pub(super) codec: C,
        pub(super) chunk_sort: CS,
        pub(super) merge_config: MergeConfig,
        pub(super) runs: Vec<SortedRun>,
        pub(super) pending: Vec<crate::key::Keyed<usize, C::Key>>,
        pub(super) accounting: A,
    }

    pub struct UnkeyedAccumulator<O, C, CS, A = ()> {
        pub(super) order: O,
        pub(super) codec: C,
        pub(super) chunk_sort: CS,
        pub(super) merge_config: MergeConfig,
        pub(super) runs: Vec<SortedRun>,
        pub(super) accounting: A,
    }

    #[derive(Clone)]
    pub struct ByteAccounting {
        pub(super) payload_heap: Option<usize>,
        pub(super) retained_keys: Option<usize>,
        pub(super) missing_keys: Option<usize>,
        pub(super) derivation_scratch: usize,
    }

    pub struct ChunkMemorySummary<S> {
        pub(super) key: Option<super::KeyMemory>,
        pub(super) prepared_heap: Option<usize>,
        pub(super) missing_scratch: usize,
        pub(super) algorithm: S,
    }

    pub struct SelectSession;

    pub trait Binding<T, SK, Cod, Cmp, CS, M, L> {
        type Session;
        /// Policy representation associated with the builder path.
        type Policy;
    }
}

use binding::{
    Binding, ByteAccounting, ChunkMemorySummary, OrderedAccumulator, OwnedBuffer, RunAccumulator,
    SelectSession, Session, UnkeyedAccumulator,
};

struct MeasuredInput<T> {
    input: T,
    heap: usize,
}

impl<T, SK, Cod, Cmp, CS, M> Binding<T, SK, Cod, Cmp, CS, M, ()> for SelectSession {
    type Session = SorterSession<T, SK, Cod, Cmp, CS, M>;
    type Policy = FlushStrategy;
}

impl<T, O, Cod: crate::codec::KeyedCodec, CS> Binding<T, O, Cod, (), CS, Keyed, ItemLimit>
    for SelectSession
{
    type Session = Session<OwnedBuffer<T>, OrderedAccumulator<O, Cod, CS>>;
    type Policy = usize;
}
impl<T, O, Cod, CS> Binding<T, O, Cod, (), CS, Unkeyed, ItemLimit> for SelectSession {
    type Session = Session<OwnedBuffer<T>, UnkeyedAccumulator<O, Cod, CS>>;
    type Policy = usize;
}
impl<T, O, Cod, CS> Binding<T, O, Cod, (), CS, Unkeyed, ByteLimit> for SelectSession {
    type Session = Session<OwnedBuffer<T>, UnkeyedAccumulator<O, Cod, CS>>;
    type Policy = usize;
}
impl<T, O, Cod, CS: SortMemorySummary> Binding<T, O, Cod, (), CS, Unkeyed, ByteLimit<FromInputs>>
    for SelectSession
{
    type Session = Session<OwnedBuffer<T>, UnkeyedAccumulator<O, Cod, CS, Option<CS::Summary>>>;
    type Policy = usize;
}
impl<B, H, O, C, CS> Binding<(), O, C, (), CS, Unkeyed, WindowBuffer<B, H>> for SelectSession {
    type Session = Session<WindowBuffer<B, H>, UnkeyedAccumulator<O, C, CS>>;
    type Policy = usize;
}
impl<B, H, O, C, CS> Binding<(), O, C, (), CS, Unkeyed, MeasuredBuffer<B, H>> for SelectSession {
    type Session = Session<WindowBuffer<B, H>, UnkeyedAccumulator<O, C, CS>>;
    type Policy = usize;
}
impl<B, H, O, C: crate::codec::KeyedCodec, CS> Binding<(), O, C, (), CS, Keyed, WindowBuffer<B, H>>
    for SelectSession
{
    type Session = Session<WindowBuffer<B, H>, OrderedAccumulator<O, C, CS>>;
    type Policy = usize;
}
impl<B, H, O, C: crate::codec::KeyedCodec, CS>
    Binding<(), O, C, (), CS, Keyed, MeasuredBuffer<B, H>> for SelectSession
{
    type Session = Session<WindowBuffer<B, H>, OrderedAccumulator<O, C, CS, ByteAccounting>>;
    type Policy = usize;
}
impl<T, O, Cod: crate::codec::KeyedCodec, CS> Binding<T, O, Cod, (), CS, Keyed, ByteLimit>
    for SelectSession
{
    type Session = Session<OwnedBuffer<T>, OrderedAccumulator<O, Cod, CS, ByteAccounting>>;
    type Policy = usize;
}
impl<T, O, Cod: crate::codec::KeyedCodec, CS: SortMemorySummary>
    Binding<T, O, Cod, (), CS, Keyed, ByteLimit<FromInputs>> for SelectSession
{
    type Session = Session<
        OwnedBuffer<T>,
        OrderedAccumulator<O, Cod, CS, Option<ChunkMemorySummary<CS::Summary>>>,
    >;
    type Policy = usize;
}

type ItemSize<T> = Box<dyn Fn(&T) -> usize + Send + Sync>;
type MaybeItemSize<T> = Option<ItemSize<T>>;

/// Storage-only insertion and spill bounds for a logical window.
#[doc(hidden)]
pub struct BufferMemory {
    item_count: usize,
    insertion_peak_bytes: usize,
    spill_peak_bytes: usize,
}
impl BufferMemory {
    #[doc(hidden)]
    #[must_use]
    pub const fn new(
        item_count: usize,
        insertion_peak_bytes: usize,
        spill_peak_bytes: usize,
    ) -> Self {
        Self {
            item_count,
            insertion_peak_bytes,
            spill_peak_bytes,
        }
    }
    #[doc(hidden)]
    #[must_use]
    pub const fn item_count(&self) -> usize {
        self.item_count
    }
}
#[doc(hidden)]
pub trait EstimateBufferMemory {
    fn memory(&self) -> BufferMemory;
}

/// An input could not be admitted or a run could not be completed.
/// Retrying after a run completion error is not guaranteed to succeed.
#[derive(Debug)]
pub enum PushError<S, R> {
    /// Storage preparation failed before logical insertion.
    Storage(S),
    /// Completing a run failed, either before or after insertion.
    Run(R),
}

impl<S, R> From<S> for PushError<S, R> {
    fn from(error: S) -> Self {
        Self::Storage(error)
    }
}

impl<S: std::fmt::Display, R: std::fmt::Display> std::fmt::Display for PushError<S, R> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Storage(error) => write!(formatter, "input admission failed: {error}"),
            Self::Run(error) => write!(formatter, "run completion failed: {error}"),
        }
    }
}

impl<S: std::error::Error + 'static, R: std::error::Error + 'static> std::error::Error
    for PushError<S, R>
{
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Storage(error) => Some(error),
            Self::Run(error) => Some(error),
        }
    }
}

/// Admit an input after allowing the caller to inspect a projected window.
///
/// Implementations capture input fields needed for admission once, then invoke
/// `before` exactly once before reserving or inserting. A measured projection
/// uses [`BufferMemory`], saturating impossible forecasts to maximum values;
/// unmeasured implementations may use `()`. The callback may clear the buffer
/// to complete a run, so checked preparation must use the resulting storage.
///
/// On callback or preparation failure no logical input is inserted, although
/// successful earlier reservations may leave increased capacity. The callback's
/// output is returned only after admission succeeds.
///
/// An unmeasured adapter cannot satisfy a measured admission requirement:
///
/// ```compile_fail
/// use spillover::sorter::{BufferMemory, StageInput};
/// fn measured<B: StageInput<u8, Projection = BufferMemory>>(_: &B) {}
/// let values: Vec<u8> = Vec::new();
/// measured(&values);
/// ```
pub trait StageInput<I> {
    /// Failure from checked preparation or reservation.
    type Error;
    /// Projected storage cost, or `()` for an unmeasured input.
    type Projection;

    /// Invoke `before` with the projection and then admit the captured input.
    ///
    /// # Errors
    /// Returns a callback error or a converted storage preparation error.
    fn insert<E, F, Output>(&mut self, input: I, before: F) -> Result<Output, E>
    where
        E: From<Self::Error>,
        F: FnOnce(&mut Self, Self::Projection) -> Result<Output, E>;
}

impl<T> StageInput<T> for Vec<T> {
    type Error = BufferError;
    type Projection = ();

    fn insert<E, F, Output>(&mut self, input: T, before: F) -> Result<Output, E>
    where
        E: From<Self::Error>,
        F: FnOnce(&mut Self, ()) -> Result<Output, E>,
    {
        let output = before(self, ())?;
        self.try_reserve(1).map_err(BufferError::Reserve)?;
        self.push(input);
        Ok(output)
    }
}
/// Shared observation of a buffer's logical contents.
///
/// The count includes items with no payload bytes and must agree with the number
/// of items exposed for the next commit. Observation must be cheap: use existing
/// metadata rather than scanning records or constructing views.
///
/// This capability does not imply insertion, traversal, memory usage, allocation
/// behavior, or lifecycle ownership.
pub trait Buffer {
    /// Return the number of logical items currently buffered.
    fn len(&self) -> usize;

    /// Return whether the logical item count is zero.
    ///
    /// Overrides must remain equivalent to `self.len() == 0`.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl<T> Buffer for Vec<T> {
    fn len(&self) -> usize {
        Self::len(self)
    }
}

impl<T> Buffer for [T] {
    fn len(&self) -> usize {
        <[T]>::len(self)
    }
}

impl<T, const N: usize> Buffer for [T; N] {
    fn len(&self) -> usize {
        N
    }
}

fn growth_target<T>(items: &Vec<T>, required: usize) -> Option<usize> {
    let layout = Layout::array::<T>(required).ok()?;
    let capacity = items.capacity();
    if layout.size() == 0 || required <= capacity {
        return Some(required);
    }
    let doubled = capacity.checked_mul(2).unwrap_or(required);
    let requested = doubled.max(required);
    if Layout::array::<T>(requested).is_ok() {
        Some(requested)
    } else {
        Some(required)
    }
}

#[cfg(test)]
std::thread_local! {
    static FAIL_OWNED_ADMISSION: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static FAIL_KEY_RESERVATION: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn reserve_pending<T>(pending: &mut Vec<T>, required: usize) -> Result<(), BufferError> {
    #[cfg(test)]
    let required = if FAIL_KEY_RESERVATION.with(|failure| failure.replace(false)) {
        usize::MAX
    } else {
        required
    };
    let requested = growth_target(pending, required).ok_or(BufferError::CapacityOverflow)?;
    if requested > pending.capacity() {
        let additional = requested
            .checked_sub(pending.len())
            .ok_or(BufferError::CapacityOverflow)?;
        pending
            .try_reserve_exact(additional)
            .map_err(BufferError::Reserve)?;
    }
    Ok(())
}

impl<T> OwnedBuffer<T> {
    fn new(item_size: MaybeItemSize<T>) -> Self {
        Self {
            items: Vec::new(),
            active_bytes: 0,
            item_size,
        }
    }

    fn growth_target(&self, required: usize) -> Option<usize> {
        growth_target(&self.items, required)
    }

    fn storage_memory(&self, additional_items: usize, additional_heap: usize) -> BufferMemory {
        let item_count = self.items.len().checked_add(additional_items);
        let occupied_bytes = item_count.and_then(|count| {
            let layout = Layout::array::<T>(count).ok()?;
            Some(layout.size())
        });
        let insertion_peak_bytes = item_count.and_then(|required| {
            let requested_capacity = self.growth_target(required)?;
            let current_capacity = self.items.capacity();
            if requested_capacity <= current_capacity {
                return occupied_bytes;
            }

            let old_layout = Layout::array::<T>(current_capacity).ok()?;
            let requested_layout = Layout::array::<T>(requested_capacity).ok()?;
            let old_bytes = old_layout.size();
            let requested_bytes = requested_layout.size();
            old_bytes.checked_add(requested_bytes)
        });

        let payload = self.active_bytes.saturating_add(additional_heap);
        let insertion_peak_bytes = insertion_peak_bytes
            .unwrap_or(usize::MAX)
            .saturating_add(payload);
        let spill_peak_bytes = occupied_bytes.unwrap_or(usize::MAX).saturating_add(payload);
        BufferMemory::new(
            item_count.unwrap_or(usize::MAX),
            insertion_peak_bytes,
            spill_peak_bytes,
        )
    }

    fn insert_with_heap<E, F, Output>(
        &mut self,
        input: T,
        heap: usize,
        before: F,
    ) -> Result<Output, E>
    where
        E: From<BufferError>,
        F: FnOnce(&mut Self, BufferMemory) -> Result<Output, E>,
    {
        let projection = self.storage_memory(1, heap);
        let output = before(self, projection)?;
        #[cfg(test)]
        if FAIL_OWNED_ADMISSION.with(|fail| fail.replace(false)) {
            return Err(BufferError::CapacityOverflow.into());
        }
        let required = self
            .items
            .len()
            .checked_add(1)
            .ok_or(BufferError::CapacityOverflow)?;
        let target = self
            .growth_target(required)
            .ok_or(BufferError::CapacityOverflow)?;
        if target > self.items.capacity() {
            let additional = target
                .checked_sub(self.items.len())
                .ok_or(BufferError::CapacityOverflow)?;
            self.items
                .try_reserve_exact(additional)
                .map_err(BufferError::Reserve)?;
        }
        self.items.push(input);
        self.active_bytes = self.active_bytes.saturating_add(heap);
        Ok(output)
    }
}

impl<T> Buffer for OwnedBuffer<T> {
    fn len(&self) -> usize {
        self.items.len()
    }
}

impl<T> StageInput<T> for OwnedBuffer<T> {
    type Error = BufferError;
    type Projection = BufferMemory;

    fn insert<E, F, Output>(&mut self, input: T, before: F) -> Result<Output, E>
    where
        E: From<Self::Error>,
        F: FnOnce(&mut Self, BufferMemory) -> Result<Output, E>,
    {
        let heap = self.item_size.as_ref().map_or(0, |size| size(&input));
        self.insert_with_heap(input, heap, before)
    }
}

impl<T> StageInput<MeasuredInput<T>> for OwnedBuffer<T> {
    type Error = BufferError;
    type Projection = BufferMemory;

    fn insert<E, F, Output>(&mut self, input: MeasuredInput<T>, before: F) -> Result<Output, E>
    where
        E: From<Self::Error>,
        F: FnOnce(&mut Self, BufferMemory) -> Result<Output, E>,
    {
        self.insert_with_heap(input.input, input.heap, before)
    }
}

trait StorageOwner {
    type Storage;

    fn storage(&self) -> &Self::Storage;
    fn storage_mut(&mut self) -> &mut Self::Storage;
}

impl<T> StorageOwner for OwnedBuffer<T> {
    type Storage = Self;

    fn storage(&self) -> &Self::Storage {
        self
    }

    fn storage_mut(&mut self) -> &mut Self::Storage {
        self
    }
}

impl<B, H: BorrowMut<B>> StorageOwner for WindowBuffer<B, H> {
    type Storage = B;

    fn storage(&self) -> &Self::Storage {
        self.storage.borrow()
    }

    fn storage_mut(&mut self) -> &mut Self::Storage {
        self.storage.borrow_mut()
    }
}

/// Scoped representation of the current chunk, implemented for a short mutable borrow.
#[doc(hidden)]
pub trait ChunkBuffer {
    /// Item seen by the chunk sorter and initial writer.
    type Item;
    /// Mutable contiguous view of the current items.
    type Items: AsMut<[Self::Item]>;

    /// Expose exactly the current logical items without clearing storage.
    fn items(self) -> Self::Items;
    /// Clear logical items while allowing reusable backing storage to remain.
    fn clear(self);
}

impl<'items, T> ChunkBuffer for &'items mut OwnedBuffer<T> {
    type Item = T;
    type Items = &'items mut [T];

    fn items(self) -> Self::Items {
        &mut self.items
    }

    fn clear(self) {
        self.items.clear();
        self.active_bytes = 0;
    }
}

impl FlushStrategy {
    fn fixed_size_peak(memory: &BufferMemory, write_buffer_bytes: usize) -> usize {
        let spill_peak_bytes = if memory.item_count == 0 {
            0
        } else {
            memory.spill_peak_bytes.saturating_add(write_buffer_bytes)
        };
        memory.insertion_peak_bytes.max(spill_peak_bytes)
    }

    fn should_flush_after_push<T>(
        &self,
        buffer: &OwnedBuffer<T>,
        write_buffer_bytes: usize,
    ) -> bool {
        match self {
            Self::Bytes { budget } => buffer.active_bytes >= *budget,
            Self::FixedSize { budget } => {
                let memory = buffer.storage_memory(0, 0);
                let current_peak = Self::fixed_size_peak(&memory, write_buffer_bytes);
                current_peak >= *budget
            }
            Self::Items { max_items } => buffer.len() >= *max_items,
        }
    }
}

impl<B, A> Session<B, A> {
    const fn new(buffer: B, accumulator: A) -> Self {
        Self {
            buffer,
            accumulator,
        }
    }

    fn buffer(&self) -> &B::Storage
    where
        B: StorageOwner,
    {
        self.buffer.storage()
    }
}

impl<T, A> Session<OwnedBuffer<T>, A> {
    fn push_item(
        &mut self,
        item: T,
        max_items: usize,
    ) -> Result<(), PushError<BufferError, A::Error>>
    where
        A: AccumulateItems<T>,
    {
        self.buffer.insert(
            item,
            |_, _| -> Result<(), PushError<BufferError, A::Error>> { Ok(()) },
        )?;
        if self.buffer.len() >= max_items {
            self.commit().map_err(PushError::Run)?;
        }
        Ok(())
    }
}

impl<B, H: BorrowMut<B>, O, C, D, CS> WindowUnkeyed<B, H, O, C, D, CS>
where
    B: Buffer,
    for<'items> &'items mut B: ChunkBuffer,
    C: Codec
        + EncodeRun<OrdinaryRecord<C>>
        + for<'items> EncodeRun<<&'items mut B as ChunkBuffer>::Item>,
    O: Compare<OrdinaryRecord<C>> + for<'items> Compare<<&'items mut B as ChunkBuffer>::Item>,
    for<'items> CS: ChunkSorter<<&'items mut B as ChunkBuffer>::Item, O>,
{
    /// Insert an input and spill when the storage reaches its item limit.
    ///
    /// # Errors
    /// Returns a storage preparation or run completion error. A failed preflush
    /// does not insert the input; a failed postflush leaves it in storage.
    /// Earlier successful runs and reservations are not rolled back.
    pub fn push<I>(&mut self, input: I) -> Result<(), PushError<B::Error, MergeError<C::Error>>>
    where
        B: StageInput<I>,
    {
        self.session.push_window_item(input, self.flush)
    }

    /// Commit any residual items and return output that does not borrow storage.
    ///
    /// # Errors
    /// Returns an error if spilling or initializing the merge fails.
    pub fn finish(self) -> Result<UnkeyedOutput<C, O, D>, MergeError<C::Error>> {
        let merged = self.session.finish()?;
        Ok(Sorted::new(Deduplicated::new(merged, self.dedup)))
    }
}

fn measured_peak<'items, B, O, C, CS>(
    _storage: &'items B,
    accumulator: &UnkeyedAccumulator<O, C, CS>,
    report: &BufferMemory,
) -> usize
where
    &'items mut B: ChunkBuffer,
    CS: EstimateSortMemory<<&'items mut B as ChunkBuffer>::Item>,
{
    let sort = accumulator.chunk_sort.sort_memory(report.item_count, &());
    unkeyed_peak(report, &sort, accumulator.merge_config.write_buffer_bytes)
}

fn unkeyed_peak(
    report: &BufferMemory,
    sort: &crate::chunk::SortMemory,
    write_buffer_bytes: usize,
) -> usize {
    let retained = sort.retained_bytes();
    let insertion = report.insertion_peak_bytes.saturating_add(retained);
    if report.item_count == 0 {
        return insertion;
    }
    let spill = report.spill_peak_bytes.saturating_add(retained);
    let sorting = spill.saturating_add(sort.scratch_bytes());
    let writing = spill.saturating_add(write_buffer_bytes);
    insertion.max(sorting).max(writing)
}

impl<B, H: BorrowMut<B>, O, C, D, CS> MeasuredUnkeyed<B, H, O, C, D, CS>
where
    B: Buffer + EstimateBufferMemory,
    for<'items> &'items mut B: ChunkBuffer,
    C: Codec
        + EncodeRun<OrdinaryRecord<C>>
        + for<'items> EncodeRun<<&'items mut B as ChunkBuffer>::Item>,
    O: Compare<OrdinaryRecord<C>> + for<'items> Compare<<&'items mut B as ChunkBuffer>::Item>,
    for<'items> CS: ChunkSorter<<&'items mut B as ChunkBuffer>::Item, O>
        + EstimateSortMemory<<&'items mut B as ChunkBuffer>::Item>,
{
    /// Insert an input and spill when its measured window reaches the budget.
    ///
    /// # Errors
    /// Returns a storage preparation or run completion error. Failed preflush
    /// or preparation does not insert the input; a failed postflush leaves it
    /// in storage. Earlier completed runs and reservations are not rolled back.
    pub fn push<I>(&mut self, input: I) -> Result<(), PushError<B::Error, MergeError<C::Error>>>
    where
        B: StageInput<I, Projection = BufferMemory>,
    {
        let budget = self.flush;
        let storage = self.session.buffer.storage_mut();
        let accumulator = &mut self.session.accumulator;
        storage.insert(
            input,
            |storage, report| -> Result<(), PushError<B::Error, MergeError<C::Error>>> {
                let peak = measured_peak(storage, accumulator, &report);
                if !storage.is_empty() && peak >= budget {
                    commit_parts(storage, accumulator).map_err(PushError::Run)?;
                }
                Ok(())
            },
        )?;
        let report = self.session.buffer().memory();
        if measured_peak(self.session.buffer(), &self.session.accumulator, &report) >= budget {
            self.session.commit().map_err(PushError::Run)?;
        }
        Ok(())
    }

    /// Commit any residual items and return output that does not borrow storage.
    ///
    /// # Errors
    /// Returns an error if spilling or initializing the merge fails.
    pub fn finish(self) -> Result<UnkeyedOutput<C, O, D>, MergeError<C::Error>> {
        let merged = self.session.finish()?;
        Ok(Sorted::new(Deduplicated::new(merged, self.dedup)))
    }
}

impl<B, H: BorrowMut<B>, O, C, D, CS> WindowKeyed<B, H, O, C, D, CS>
where
    B: Buffer,
    for<'items> &'items mut B: ChunkBuffer,
    C: KeyedCodec
        + EncodeKeyedRun<KeyedRecord<C>>
        + for<'items> EncodeKeyedRun<<&'items mut B as ChunkBuffer>::Item>,
    O: Compare<KeyedRecord<C>>
        + for<'items> DeriveKey<<&'items mut B as ChunkBuffer>::Item, StoredKey = C::Key>
        + for<'items> Compare<<&'items mut B as ChunkBuffer>::Item>,
    for<'items, 'order> CS: ChunkSorter<
            crate::key::Keyed<usize, C::Key>,
            KeyedEntryCompare<'order, <&'items mut B as ChunkBuffer>::Item, O>,
        >,
{
    /// Insert an input into window storage.
    ///
    /// # Errors
    /// Returns a storage preparation or run completion error. A failed preflush
    /// does not insert the input; a failed postflush leaves it in storage.
    /// Earlier successful runs and reservations are not rolled back.
    pub fn push<I>(&mut self, input: I) -> Result<(), PushError<B::Error, MergeError<C::Error>>>
    where
        B: StageInput<I>,
    {
        self.session.push_window_item(input, self.flush)
    }

    /// Finish and return output independent of the storage.
    ///
    /// # Errors
    /// Returns a spill or merge error.
    pub fn finish(self) -> Result<OrderedOutput<C, O, D>, MergeError<C::Error>> {
        let merged = self.session.finish()?;
        Ok(Sorted::new(Deduplicated::new(merged, self.dedup)))
    }
}

impl<B, H: BorrowMut<B>, O, C, D, CS> MeasuredKeyed<B, H, O, C, D, CS>
where
    B: Buffer + EstimateBufferMemory,
    for<'items> &'items mut B: ChunkBuffer,
    C: KeyedCodec
        + EncodeKeyedRun<KeyedRecord<C>>
        + for<'items> EncodeKeyedRun<<&'items mut B as ChunkBuffer>::Item>,
    O: Compare<KeyedRecord<C>>
        + for<'items> DeriveKey<<&'items mut B as ChunkBuffer>::Item, StoredKey = C::Key>
        + for<'items> Compare<<&'items mut B as ChunkBuffer>::Item>,
    CS: EstimateSortMemory<crate::key::Keyed<usize, C::Key>>
        + for<'items, 'order> ChunkSorter<
            crate::key::Keyed<usize, C::Key>,
            KeyedEntryCompare<'order, <&'items mut B as ChunkBuffer>::Item, O>,
        >,
{
    /// Admit a borrowed input under the measured byte budget.
    ///
    /// # Errors
    /// Returns a storage preparation or run completion error. A failed
    /// preflush or preparation does not insert the input; a failed postflush
    /// leaves it in storage. Completed runs and reservations are not rolled back.
    #[doc(hidden)]
    pub fn push<'input, I: ?Sized>(
        &mut self,
        input: &'input I,
    ) -> Result<(), PushError<B::Error, MergeError<C::Error>>>
    where
        B: StageInput<&'input I, Projection = BufferMemory>,
        O: EstimateKeyMemory<I>,
    {
        self.session.push_keyed_measured(input, self.flush)
    }

    #[doc(hidden)]
    pub fn finish(self) -> Result<OrderedOutput<C, O, D>, MergeError<C::Error>> {
        let merged = self.session.finish()?;
        Ok(Sorted::new(Deduplicated::new(merged, self.dedup)))
    }
}

impl<B, H: BorrowMut<B>, A> Session<WindowBuffer<B, H>, A>
where
    B: Buffer,
    for<'items> &'items mut B: ChunkBuffer,
{
    fn push_window_item<I, E>(
        &mut self,
        input: I,
        max_items: usize,
    ) -> Result<(), PushError<B::Error, E>>
    where
        B: StageInput<I>,
        for<'items> A: AccumulateItems<<&'items mut B as ChunkBuffer>::Item, Error = E>,
    {
        let storage = self.buffer.storage_mut();
        let accumulator = &mut self.accumulator;
        storage.insert(input, |storage, _| -> Result<(), PushError<B::Error, E>> {
            let current = storage.len();
            if current != 0 && current >= max_items {
                commit_parts(storage, accumulator).map_err(PushError::Run)?;
            }
            Ok(())
        })?;
        if self.buffer().len() >= max_items {
            self.commit().map_err(PushError::Run)?;
        }
        Ok(())
    }
}

trait AccumulateItems<I> {
    type Error;
    type Final;

    fn accumulate(&mut self, items: &mut [I]) -> Result<(), Self::Error>;
    fn finish(self) -> Result<Self::Final, Self::Error>;
}

impl<B, A> Session<B, A> {
    fn commit<E>(&mut self) -> Result<(), E>
    where
        B: StorageOwner,
        B::Storage: Buffer,
        for<'items> &'items mut B::Storage: ChunkBuffer,
        for<'items> A: AccumulateItems<<&'items mut B::Storage as ChunkBuffer>::Item, Error = E>,
    {
        let storage = self.buffer.storage_mut();
        commit_parts(storage, &mut self.accumulator)
    }

    fn finish<E, F>(mut self) -> Result<F, E>
    where
        B: StorageOwner,
        B::Storage: Buffer,
        for<'items> &'items mut B::Storage: ChunkBuffer,
        for<'items> A:
            AccumulateItems<<&'items mut B::Storage as ChunkBuffer>::Item, Error = E, Final = F>,
    {
        self.commit()?;
        let finish_accumulator =
            <A as AccumulateItems<<&mut B::Storage as ChunkBuffer>::Item>>::finish;
        finish_accumulator(self.accumulator)
    }
}

fn commit_parts<B, A, E>(storage: &mut B, accumulator: &mut A) -> Result<(), E>
where
    B: Buffer,
    for<'items> &'items mut B: ChunkBuffer,
    for<'items> A: AccumulateItems<<&'items mut B as ChunkBuffer>::Item, Error = E>,
{
    if storage.is_empty() {
        return Ok(());
    }

    {
        let mut items = ChunkBuffer::items(&mut *storage);
        accumulator.accumulate(items.as_mut())?;
    }

    ChunkBuffer::clear(storage);
    Ok(())
}

impl<T, SK, Cod, Cmp, CS, M> Session<OwnedBuffer<T>, RunAccumulator<SK, Cod, Cmp, CS, M>> {
    fn push<E>(&mut self, item: T, policy: &FlushStrategy) -> Result<(), PushError<BufferError, E>>
    where
        RunAccumulator<SK, Cod, Cmp, CS, M>: AccumulateItems<T, Error = E>,
    {
        let write_buffer_bytes = self.accumulator.merge_config.write_buffer_bytes;
        let accumulator = &mut self.accumulator;
        self.buffer.insert(
            item,
            |storage, projection| -> Result<(), PushError<BufferError, E>> {
                let preflush = match policy {
                    FlushStrategy::FixedSize { budget } => {
                        FlushStrategy::fixed_size_peak(&projection, write_buffer_bytes) >= *budget
                    }
                    _ => false,
                };
                if !storage.is_empty() && preflush {
                    commit_parts(storage, accumulator).map_err(PushError::Run)?;
                }
                Ok(())
            },
        )?;

        if policy.should_flush_after_push(&self.buffer, write_buffer_bytes) {
            self.commit().map_err(PushError::Run)?;
        }

        Ok(())
    }
}

impl<SK, Cod, Cmp, CS, M> RunAccumulator<SK, Cod, Cmp, CS, M> {
    fn new(sort_key: SK, codec: Cod, compare: Cmp, chunk_sort: CS, config: MergeConfig) -> Self {
        Self {
            sort_key,
            codec,
            compare,
            chunk_sort,
            merge_config: config,
            runs: Vec::new(),
            _marker: std::marker::PhantomData,
        }
    }
}

impl<T, O, C, CS, A: Default> AccumulateItems<T> for UnkeyedAccumulator<O, C, CS, A>
where
    C: Codec + EncodeRun<T> + EncodeRun<OrdinaryRecord<C>>,
    O: Compare<T> + Compare<OrdinaryRecord<C>>,
    CS: ChunkSorter<T, O>,
{
    type Error = MergeError<C::Error>;
    type Final = RunMerge<C, O>;

    fn accumulate(&mut self, items: &mut [T]) -> Result<(), Self::Error> {
        self.chunk_sort.sort(items, &self.order);
        let writer = RunWriter::new_unkeyed(self.codec, &self.merge_config);
        let run = writer.write_sorted(items)?;
        self.runs.push(run);
        self.accounting = A::default();
        Ok(())
    }

    fn finish(self) -> Result<Self::Final, Self::Error> {
        let merger = RunMerger::new(self.codec, self.order, self.merge_config);
        merger.merge(self.runs)
    }
}

impl<T, SK, Cod, Cmp, CS> AccumulateItems<T> for RunAccumulator<SK, Cod, Cmp, CS, Unkeyed>
where
    T: 'static,
    SK: SortKey<T> + Copy + Send + Sync + 'static,
    Cod: Codec
        + EncodeRun<T>
        + EncodeRun<<<Cod as Codec>::Cursor<BufReader<File>> as CodecCursor>::Record>
        + Copy
        + 'static,
    Cmp: for<'a> Compare<SK::Key<'a>> + Copy + Send + Sync + 'static,
    KeyCompare<SK, Cmp>: Compare<<<Cod as Codec>::Cursor<BufReader<File>> as CodecCursor>::Record>,
    CS: ChunkSorter<T, KeyCompare<SK, Cmp>>,
{
    type Error = MergeError<Cod::Error>;
    type Final = RunMerge<Cod, KeyCompare<SK, Cmp>>;

    fn accumulate(&mut self, items: &mut [T]) -> Result<(), MergeError<Cod::Error>> {
        let item_cmp = KeyCompare::new(self.sort_key, self.compare);
        self.chunk_sort.sort(items, &item_cmp);

        let run_writer = RunWriter::new_unkeyed(self.codec, &self.merge_config);
        let run = run_writer.write_sorted(items)?;
        self.runs.push(run);

        Ok(())
    }

    fn finish(self) -> Result<Self::Final, MergeError<Cod::Error>> {
        let item_cmp = KeyCompare::new(self.sort_key, self.compare);
        let run_merger = RunMerger::new(self.codec, item_cmp, self.merge_config);

        run_merger.merge(self.runs)
    }
}

impl<T, SK, Cod, Cmp, CS> AccumulateItems<T> for RunAccumulator<SK, Cod, Cmp, CS, Keyed>
where
    T: 'static,
    SK: SortKey<T> + Copy + Send + Sync + 'static,
    Cod: KeyedCodec
        + EncodeKeyedRun<T>
        + crate::codec::DeriveKey<T>
        + EncodeKeyedRun<<<Cod as KeyedCodec>::KeyedCursor<BufReader<File>> as CodecCursor>::Record>
        + Copy
        + 'static,
    Cmp: for<'a> Compare<SK::Key<'a>> + Compare<Cod::Key> + Copy + Send + Sync + 'static,
    KeyCompare<SK, Cmp>:
        Compare<<<Cod as KeyedCodec>::KeyedCursor<BufReader<File>> as CodecCursor>::Record>,
    CS: ChunkSorter<T, KeyCompare<SK, Cmp>>,
{
    type Error = MergeError<Cod::Error>;
    type Final = KeyedRunMerge<Cod, Cmp, KeyCompare<SK, Cmp>>;

    fn accumulate(&mut self, items: &mut [T]) -> Result<(), MergeError<Cod::Error>> {
        let item_cmp = KeyCompare::new(self.sort_key, self.compare);
        self.chunk_sort.sort(items, &item_cmp);

        let run_writer = RunWriter::new_keyed(self.codec, &self.merge_config);
        let records = items.iter();
        let run = run_writer.write_sorted(records, |item| *item)?;
        self.runs.push(run);

        Ok(())
    }

    fn finish(self) -> Result<Self::Final, MergeError<Cod::Error>> {
        let item_cmp = KeyCompare::new(self.sort_key, self.compare);
        let run_merger = RunMerger::new(self.codec, item_cmp, self.merge_config);

        run_merger.merge_keyed(self.runs, self.compare)
    }
}

trait Accounting {
    fn prepared(&mut self);
    fn retire(&mut self);
}

impl Accounting for () {
    fn prepared(&mut self) {}
    fn retire(&mut self) {}
}

impl ByteAccounting {
    const fn empty() -> Self {
        Self {
            payload_heap: Some(0),
            retained_keys: Some(0),
            missing_keys: Some(0),
            derivation_scratch: 0,
        }
    }

    fn include(&mut self, heap: usize, key: &KeyMemory) {
        self.payload_heap = self.payload_heap.and_then(|n| n.checked_add(heap));
        self.include_key(key);
    }

    fn include_key(&mut self, key: &KeyMemory) {
        self.missing_keys = self
            .missing_keys
            .and_then(|n| n.checked_add(key.retained_heap_bytes()));
        self.derivation_scratch = self.derivation_scratch.max(key.derivation_scratch_bytes());
    }
}

impl Accounting for ByteAccounting {
    fn prepared(&mut self) {
        self.retained_keys = self
            .retained_keys
            .and_then(|n| n.checked_add(self.missing_keys?));
        self.missing_keys = Some(0);
        self.derivation_scratch = 0;
    }

    fn retire(&mut self) {
        *self = Self::empty();
    }
}

impl<T, O, C, CS, A: Accounting> AccumulateItems<T> for OrderedAccumulator<O, C, CS, A>
where
    C: KeyedCodec
        + EncodeKeyedRun<T>
        + EncodeKeyedRun<<<C as KeyedCodec>::KeyedCursor<BufReader<File>> as CodecCursor>::Record>,
    O: DeriveKey<T, StoredKey = C::Key>
        + Compare<T>
        + Compare<<<C as KeyedCodec>::KeyedCursor<BufReader<File>> as CodecCursor>::Record>,
    for<'a> CS: ChunkSorter<crate::key::Keyed<usize, C::Key>, KeyedEntryCompare<'a, T, O>>,
{
    type Error = MergeError<C::Error>;
    type Final = KeyedRunMerge<C, O, (), Keyed>;

    fn accumulate(&mut self, items: &mut [T]) -> Result<(), Self::Error> {
        reserve_pending(&mut self.pending, items.len())?;
        // If a failed commit is retried, cached keys assume the storage presents
        // the same records at the same slots; arbitrary adapters need not do so.
        let comparison = KeyedEntryCompare::new(items, &self.order);
        comparison.prepare_missing_keys(&mut self.pending);
        self.accounting.prepared();
        self.chunk_sort.sort(&mut self.pending, &comparison);
        let writer = RunWriter::new_keyed(self.codec, &self.merge_config);
        let records = comparison.ordered_records(&self.pending);
        let run = writer.write_supplied(records)?;
        self.runs.push(run);
        self.pending.clear();
        self.accounting.retire();
        Ok(())
    }

    fn finish(self) -> Result<Self::Final, Self::Error> {
        let merger = RunMerger::new(self.codec, self.order, self.merge_config);
        merger.merge_under_order(self.runs)
    }
}

impl<T, SK, Cod, Cmp, D, CS> Sorter<T, SK, Cod, Cmp, D, CS, Unkeyed>
where
    T: 'static,
    SK: SortKey<T> + Copy + Send + Sync + 'static,
    Cod: Codec
        + EncodeRun<T>
        + EncodeRun<<<Cod as Codec>::Cursor<BufReader<File>> as CodecCursor>::Record>
        + Copy
        + 'static,
    Cmp: for<'a> Compare<SK::Key<'a>> + Copy + Send + Sync + 'static,
    KeyCompare<SK, Cmp>: Compare<<<Cod as Codec>::Cursor<BufReader<File>> as CodecCursor>::Record>,
    CS: ChunkSorter<T, KeyCompare<SK, Cmp>>,
{
    /// Add an item to the sorter.
    ///
    /// # Errors
    ///
    /// Returns a storage or run error. Failed preflush or reservation does not
    /// insert the input; failed postflush retains it. No earlier work is rolled back.
    pub fn push(&mut self, item: T) -> Result<(), PushError<BufferError, MergeError<Cod::Error>>> {
        self.session.push(item, &self.flush)
    }

    /// Spill remaining items, perform required intermediate merges,
    /// and return lazy sorted output with optional adjacent deduplication.
    ///
    /// # Errors
    ///
    /// Spill and intermediate-merge failures are returned here;
    /// final-merge failures occur during consumption.
    ///
    #[allow(clippy::type_complexity)]
    pub fn finish(
        self,
    ) -> Result<Sorted<Deduplicated<RunMerge<Cod, KeyCompare<SK, Cmp>>, D>>, MergeError<Cod::Error>>
    {
        let dedup = self.dedup;
        let merged = self.session.finish()?;

        Ok(Sorted::new(Deduplicated::new(merged, dedup)))
    }
}

impl<T, SK, Cod, Cmp, D, CS> Sorter<T, SK, Cod, Cmp, D, CS, Keyed>
where
    T: 'static,
    SK: SortKey<T> + Copy + Send + Sync + 'static,
    Cod: KeyedCodec
        + EncodeKeyedRun<T>
        + crate::codec::DeriveKey<T>
        + EncodeKeyedRun<<<Cod as KeyedCodec>::KeyedCursor<BufReader<File>> as CodecCursor>::Record>
        + Copy
        + 'static,
    Cmp: for<'a> Compare<SK::Key<'a>> + Compare<Cod::Key> + Copy + Send + Sync + 'static,
    KeyCompare<SK, Cmp>:
        Compare<<<Cod as KeyedCodec>::KeyedCursor<BufReader<File>> as CodecCursor>::Record>,
    CS: ChunkSorter<T, KeyCompare<SK, Cmp>>,
{
    /// Add an item to the sorter.
    ///
    /// # Errors
    ///
    /// Returns a storage or run error. Failed preflush or reservation does not
    /// insert the input; failed postflush retains it. No earlier work is rolled back.
    pub fn push(&mut self, item: T) -> Result<(), PushError<BufferError, MergeError<Cod::Error>>> {
        self.session.push(item, &self.flush)
    }

    /// Spill remaining items, perform required intermediate merges,
    /// and return lazy sorted output with optional adjacent deduplication.
    ///
    /// # Errors
    ///
    /// Spill and intermediate-merge failures are returned here;
    /// final-merge failures occur during consumption.
    ///
    #[allow(clippy::type_complexity)]
    pub fn finish(
        self,
    ) -> Result<
        Sorted<Deduplicated<KeyedRunMerge<Cod, Cmp, KeyCompare<SK, Cmp>>, D>>,
        MergeError<Cod::Error>,
    > {
        let dedup = self.dedup;
        let merged = self.session.finish()?;

        Ok(Sorted::new(Deduplicated::new(merged, dedup)))
    }
}

impl<B, H: BorrowMut<B>, O, C, CS>
    Session<WindowBuffer<B, H>, OrderedAccumulator<O, C, CS, ByteAccounting>>
where
    B: Buffer + EstimateBufferMemory,
    for<'items> &'items mut B: ChunkBuffer,
    C: KeyedCodec
        + EncodeKeyedRun<KeyedRecord<C>>
        + for<'items> EncodeKeyedRun<<&'items mut B as ChunkBuffer>::Item>,
    O: Compare<KeyedRecord<C>>
        + for<'items> DeriveKey<<&'items mut B as ChunkBuffer>::Item, StoredKey = C::Key>
        + for<'items> Compare<<&'items mut B as ChunkBuffer>::Item>,
    CS: EstimateSortMemory<crate::key::Keyed<usize, C::Key>>
        + for<'items, 'order> ChunkSorter<
            crate::key::Keyed<usize, C::Key>,
            KeyedEntryCompare<'order, <&'items mut B as ChunkBuffer>::Item, O>,
        >,
{
    fn push_keyed_measured<'input, I: ?Sized>(
        &mut self,
        input: &'input I,
        budget: usize,
    ) -> Result<(), PushError<B::Error, MergeError<C::Error>>>
    where
        B: StageInput<&'input I, Projection = BufferMemory>,
        O: EstimateKeyMemory<I>,
    {
        let key = self.accumulator.order.estimate_key_memory(input);
        let mut projected = self.accumulator.accounting.clone();
        projected.include_key(&key);
        let storage = self.buffer.storage_mut();
        let accumulator = &mut self.accumulator;
        storage.insert(
            input,
            |storage, report| -> Result<(), PushError<B::Error, MergeError<C::Error>>> {
                let peak = accumulator
                    .keyed_peak(&report, &projected)
                    .unwrap_or(usize::MAX);
                if !storage.is_empty() && peak >= budget {
                    commit_parts(storage, accumulator).map_err(PushError::Run)?;
                }
                Ok(())
            },
        )?;
        self.accumulator.accounting.include_key(&key);
        let report = self.buffer().memory();
        let peak = self
            .accumulator
            .keyed_peak(&report, &self.accumulator.accounting)
            .unwrap_or(usize::MAX);
        if peak >= budget {
            self.commit().map_err(PushError::Run)?;
        }
        Ok(())
    }
}

impl<T, O, C, CS> Session<OwnedBuffer<T>, OrderedAccumulator<O, C, CS, ByteAccounting>>
where
    T: GetSize,
    C: KeyedCodec + EncodeKeyedRun<T> + EncodeKeyedRun<KeyedRecord<C>>,
    O: DeriveKey<T, StoredKey = C::Key>
        + EstimateKeyMemory<T>
        + Compare<T>
        + Compare<KeyedRecord<C>>,
    CS: EstimateSortMemory<crate::key::Keyed<usize, C::Key>>
        + for<'a> ChunkSorter<crate::key::Keyed<usize, C::Key>, KeyedEntryCompare<'a, T, O>>,
{
    fn peak(&self, additional: usize, accounting: &ByteAccounting) -> Option<usize> {
        let count = self.buffer.items.len().checked_add(additional)?;
        let occupied = Layout::array::<T>(count).ok()?.size();
        let requested = self.buffer.growth_target(count)?;
        let insertion_storage = if requested > self.buffer.items.capacity() {
            let old = Layout::array::<T>(self.buffer.items.capacity())
                .ok()?
                .size();
            let new = Layout::array::<T>(requested).ok()?.size();
            old.checked_add(new)?
        } else {
            occupied
        };
        let payload = accounting.payload_heap?;
        let insertion_peak_bytes = insertion_storage.checked_add(payload)?;
        let spill_peak_bytes = occupied.checked_add(payload)?;
        let memory = BufferMemory::new(count, insertion_peak_bytes, spill_peak_bytes);
        self.accumulator.keyed_peak(&memory, accounting)
    }
}

struct KeyPhaseMemory {
    retained: Option<usize>,
    missing: Option<usize>,
    scratch: usize,
}

impl<O, C: KeyedCodec, CS> OrderedAccumulator<O, C, CS, ByteAccounting>
where
    CS: EstimateSortMemory<crate::key::Keyed<usize, C::Key>>,
{
    fn keyed_peak(&self, memory: &BufferMemory, accounting: &ByteAccounting) -> Option<usize> {
        let keys = KeyPhaseMemory {
            retained: accounting.retained_keys,
            missing: accounting.missing_keys,
            scratch: accounting.derivation_scratch,
        };
        self.keyed_peak_with_sort(memory, &keys, || {
            self.chunk_sort.sort_memory(memory.item_count, &())
        })
    }
}

impl<O, C: KeyedCodec, CS, A> OrderedAccumulator<O, C, CS, A> {
    fn keyed_peak_with_sort(
        &self,
        memory: &BufferMemory,
        keys: &KeyPhaseMemory,
        sort_memory: impl FnOnce() -> crate::chunk::SortMemory,
    ) -> Option<usize> {
        let count = memory.item_count;
        let entries = &self.pending;
        let existing_entries = Layout::array::<crate::key::Keyed<usize, C::Key>>(entries.len())
            .ok()?
            .size();
        let retained_keys = keys.retained?;
        let sort_memory = sort_memory();
        let workspace = sort_memory.retained_bytes();
        let insertion = memory
            .insertion_peak_bytes
            .checked_add(existing_entries)?
            .checked_add(retained_keys)?
            .checked_add(workspace)?;
        if count == 0 {
            return Some(insertion);
        }
        let completed_entries = Layout::array::<crate::key::Keyed<usize, C::Key>>(count)
            .ok()?
            .size();
        let entry_request = growth_target(entries, count)?;
        let entry_preparation = if entry_request > entries.capacity() {
            let old = Layout::array::<crate::key::Keyed<usize, C::Key>>(entries.capacity())
                .ok()?
                .size();
            let new = Layout::array::<crate::key::Keyed<usize, C::Key>>(entry_request)
                .ok()?
                .size();
            old.checked_add(new)?
        } else {
            completed_entries
        };
        let base = memory.spill_peak_bytes.checked_add(workspace)?;
        let existing_key_heap = retained_keys;
        let all_key_heap = retained_keys.checked_add(keys.missing?)?;
        let reserve = base
            .checked_add(entry_preparation)?
            .checked_add(existing_key_heap)?;
        let completed = base
            .checked_add(completed_entries)?
            .checked_add(all_key_heap)?;
        let derive = completed.checked_add(keys.scratch)?;
        let sorting = completed.checked_add(sort_memory.scratch_bytes())?;
        let writing = completed.checked_add(self.merge_config.write_buffer_bytes)?;
        Some(insertion.max(reserve).max(derive).max(sorting).max(writing))
    }
}

impl<T, O, C, CS> Session<OwnedBuffer<T>, OrderedAccumulator<O, C, CS, ByteAccounting>>
where
    T: GetSize,
    C: KeyedCodec + EncodeKeyedRun<T> + EncodeKeyedRun<KeyedRecord<C>>,
    O: DeriveKey<T, StoredKey = C::Key>
        + EstimateKeyMemory<T>
        + Compare<T>
        + Compare<KeyedRecord<C>>,
    CS: EstimateSortMemory<crate::key::Keyed<usize, C::Key>>
        + for<'a> ChunkSorter<crate::key::Keyed<usize, C::Key>, KeyedEntryCompare<'a, T, O>>,
{
    fn push_measured(
        &mut self,
        item: T,
        budget: usize,
    ) -> Result<(), PushError<BufferError, MergeError<C::Error>>> {
        let heap = item.get_heap_size();
        let key = self.accumulator.order.estimate_key_memory(&item);
        let mut projected = self.accumulator.accounting.clone();
        projected.include(heap, &key);
        let peak = self.peak(1, &projected).unwrap_or(usize::MAX);
        let accumulator = &mut self.accumulator;
        self.buffer.insert(
            item,
            |storage, _| -> Result<(), PushError<BufferError, MergeError<C::Error>>> {
                if !storage.is_empty() && peak >= budget {
                    commit_parts(storage, accumulator).map_err(PushError::Run)?;
                }
                Ok(())
            },
        )?;
        self.accumulator.accounting.include(heap, &key);
        let peak = self
            .peak(0, &self.accumulator.accounting)
            .unwrap_or(usize::MAX);
        if peak >= budget {
            self.commit().map_err(PushError::Run)?;
        }
        Ok(())
    }
}

type UnkeyedOutput<C, O, D> = Sorted<Deduplicated<RunMerge<C, O>, D>>;
type OrderedOutput<C, O, D> = Sorted<Deduplicated<KeyedRunMerge<C, O, (), Keyed>, D>>;

impl<T, O, C, D, CS> Sorter<T, O, C, (), D, CS, Unkeyed, ItemLimit>
where
    C: Codec + EncodeRun<T> + EncodeRun<OrdinaryRecord<C>>,
    O: Compare<T> + Compare<OrdinaryRecord<C>>,
    CS: ChunkSorter<T, O>,
{
    /// Add an item, spilling when the configured count is reached.
    ///
    /// # Errors
    /// Returns a storage or run error. Failed reservation does not insert the
    /// input; failed postflush retains it. No earlier work is rolled back.
    pub fn push(&mut self, item: T) -> Result<(), PushError<BufferError, MergeError<C::Error>>> {
        self.session.push_item(item, self.flush)
    }

    /// Finish the remaining run and return the merged output.
    ///
    /// # Errors
    /// Returns an error if spilling or merging fails.
    pub fn finish(self) -> Result<UnkeyedOutput<C, O, D>, MergeError<C::Error>> {
        let dedup = self.dedup;
        let merged = self.session.finish()?;
        Ok(Sorted::new(Deduplicated::new(merged, dedup)))
    }
}

impl<T, O, C, CS> Session<OwnedBuffer<T>, UnkeyedAccumulator<O, C, CS>>
where
    T: GetSize,
    C: Codec + EncodeRun<T> + EncodeRun<OrdinaryRecord<C>>,
    O: Compare<T> + Compare<OrdinaryRecord<C>>,
    CS: ChunkSorter<T, O> + EstimateSortMemory<T>,
{
    fn owned_peak(&self, additional_items: usize, additional_heap: usize) -> usize {
        let report = self
            .buffer
            .storage_memory(additional_items, additional_heap);
        let sort = self
            .accumulator
            .chunk_sort
            .sort_memory(report.item_count, &());
        unkeyed_peak(
            &report,
            &sort,
            self.accumulator.merge_config.write_buffer_bytes,
        )
    }

    fn push_measured(
        &mut self,
        item: T,
        budget: usize,
    ) -> Result<(), PushError<BufferError, MergeError<C::Error>>> {
        let heap = item.get_heap_size();
        let peak = self.owned_peak(1, heap);
        let accumulator = &mut self.accumulator;
        let measured = MeasuredInput { input: item, heap };
        self.buffer.insert(
            measured,
            |storage, _| -> Result<(), PushError<BufferError, MergeError<C::Error>>> {
                if !storage.is_empty() && peak >= budget {
                    commit_parts(storage, accumulator).map_err(PushError::Run)?;
                }
                Ok(())
            },
        )?;
        if self.owned_peak(0, 0) >= budget {
            self.commit().map_err(PushError::Run)?;
        }
        Ok(())
    }
}

impl<T, O, C, D, CS> Sorter<T, O, C, (), D, CS, Unkeyed, ByteLimit>
where
    T: GetSize,
    C: Codec + EncodeRun<T> + EncodeRun<OrdinaryRecord<C>>,
    O: Compare<T> + Compare<OrdinaryRecord<C>>,
    CS: ChunkSorter<T, O> + EstimateSortMemory<T>,
{
    /// Add an item under the modeled byte budget.
    ///
    /// # Errors
    /// Returns a storage or run error. Failed preflush or reservation does not
    /// insert the input; failed postflush retains it. No earlier work is rolled back.
    pub fn push(&mut self, item: T) -> Result<(), PushError<BufferError, MergeError<C::Error>>> {
        self.session.push_measured(item, self.flush)
    }

    /// Finish the remaining run and return the merged output.
    ///
    /// # Errors
    /// Returns an error if spilling or merging fails.
    pub fn finish(self) -> Result<UnkeyedOutput<C, O, D>, MergeError<C::Error>> {
        let merged = self.session.finish()?;
        Ok(Sorted::new(Deduplicated::new(merged, self.dedup)))
    }
}

impl<T, O, C, D, CS> Sorter<T, O, C, (), D, CS, Keyed, ItemLimit>
where
    C: KeyedCodec
        + EncodeKeyedRun<T>
        + EncodeKeyedRun<<<C as KeyedCodec>::KeyedCursor<BufReader<File>> as CodecCursor>::Record>,
    O: DeriveKey<T, StoredKey = C::Key>
        + Compare<T>
        + Compare<<<C as KeyedCodec>::KeyedCursor<BufReader<File>> as CodecCursor>::Record>,
    for<'a> CS: ChunkSorter<crate::key::Keyed<usize, C::Key>, KeyedEntryCompare<'a, T, O>>,
{
    /// Add an item, spilling when the configured count is reached.
    ///
    /// # Errors
    /// Returns a storage or run error. Failed reservation does not insert the
    /// input; failed postflush retains it. No earlier work is rolled back.
    pub fn push(&mut self, item: T) -> Result<(), PushError<BufferError, MergeError<C::Error>>> {
        self.session.push_item(item, self.flush)
    }

    /// Finish the remaining run and return the merged output.
    ///
    /// # Errors
    /// Returns an error if spilling or merging fails.
    pub fn finish(self) -> Result<OrderedOutput<C, O, D>, MergeError<C::Error>> {
        let dedup = self.dedup;
        let merged = self.session.finish()?;
        Ok(Sorted::new(Deduplicated::new(merged, dedup)))
    }
}

impl<T, O, C, D, CS> Sorter<T, O, C, (), D, CS, Keyed, ByteLimit>
where
    T: GetSize,
    C: KeyedCodec + EncodeKeyedRun<T> + EncodeKeyedRun<KeyedRecord<C>>,
    O: DeriveKey<T, StoredKey = C::Key>
        + EstimateKeyMemory<T>
        + Compare<T>
        + Compare<KeyedRecord<C>>,
    CS: EstimateSortMemory<crate::key::Keyed<usize, C::Key>>
        + for<'a> ChunkSorter<crate::key::Keyed<usize, C::Key>, KeyedEntryCompare<'a, T, O>>,
{
    /// Add an item under the modeled byte budget.
    ///
    /// # Errors
    /// Returns a storage or run error. Failed preflush or reservation does not
    /// insert the input; failed postflush retains it. No earlier work is rolled back.
    pub fn push(&mut self, item: T) -> Result<(), PushError<BufferError, MergeError<C::Error>>> {
        self.session.push_measured(item, self.flush)
    }

    /// Finish remaining runs and return the merged output.
    ///
    /// # Errors
    /// Returns an error if spilling or merging fails.
    pub fn finish(self) -> Result<OrderedOutput<C, O, D>, MergeError<C::Error>> {
        let dedup = self.dedup;
        let merged = self.session.finish()?;
        Ok(Sorted::new(Deduplicated::new(merged, dedup)))
    }
}
