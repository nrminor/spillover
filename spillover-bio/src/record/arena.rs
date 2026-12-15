use std::{alloc::Layout, borrow::BorrowMut, marker::PhantomData};

use ref_cast::{RefCastCustom, ref_cast_custom};
use spillover::sorter::{
    Buffer, BufferError, BufferMemory, ChunkBuffer, EstimateBufferMemory, StageInput, WindowBuffer,
};

use super::{QualityPart, ReadPair, SeqRecordView, Unchecked, checked, checked_payload_len};

/// Reusable byte storage for arena-backed sequence record buffering.
///
/// Each read contributes its field bytes and one metadata entry. An external
/// sorter stages a pair as one item, reserving space for both reads before
/// appending either. An absent mate takes no space. The arena retains its
/// allocations across spills and can be reused for another record shape.
#[derive(Debug, Default)]
pub struct SeqRecordArena {
    bytes: Vec<u8>,
    records: Vec<ArenaRecord>,
    units: usize,
}

/// Storage viewed through the state of one active sort.
#[derive(RefCastCustom)]
#[repr(transparent)]
pub struct Window<S = Unchecked, P = ()> {
    storage: SeqRecordArena,
    state: PhantomData<(S, P)>,
}

/// Select ownership independently of the codec's state and frame.
pub trait Storage<T, P> {
    type Holder: BorrowMut<Window<T, P>>;

    fn window(self, budget: usize) -> WindowBuffer<Window<T, P>, Self::Holder>;
}

impl<'a, T: 'a, P: 'a> Storage<T, P> for &'a mut SeqRecordArena {
    type Holder = &'a mut Window<T, P>;

    fn window(self, _: usize) -> WindowBuffer<Window<T, P>, Self::Holder> {
        let window = Window::borrow(self);
        WindowBuffer::borrowed(window)
    }
}

impl<T, P> Storage<T, P> for () {
    type Holder = Window<T, P>;

    fn window(self, budget: usize) -> WindowBuffer<Window<T, P>, Self::Holder> {
        let window = Window::owned(budget);
        WindowBuffer::owned(window)
    }
}

impl<S, P> Window<S, P> {
    fn owned(budget: usize) -> Self {
        // Start with a small window even for a large spill budget. Reserve
        // up to one eighth for metadata; both vectors grow independently.
        const BYTES_PER_SLOT: usize = 8 * size_of::<ArenaRecord>();
        let initial = budget.min(8 * 1024);
        let slots = initial / BYTES_PER_SLOT;
        let metadata = slots.saturating_mul(size_of::<ArenaRecord>());
        let payload = initial.saturating_sub(metadata);
        let storage = SeqRecordArena {
            bytes: Vec::with_capacity(payload),
            records: Vec::with_capacity(slots),
            units: 0,
        };
        Self {
            storage,
            state: PhantomData,
        }
    }

    // Pass the borrow directly to a Core builder, which clears it before use.
    #[ref_cast_custom]
    pub(crate) fn borrow(storage: &mut SeqRecordArena) -> &mut Self;
}

#[derive(Debug, Clone, Copy)]
struct ArenaRecord {
    // Only the leading read in a frame can have a mate; its metadata follows
    // immediately. A present mate may have no payload bytes.
    has_mate: bool,
    name_len: usize,
    sequence_len: usize,
    quality_len: usize,
}

#[cfg(test)]
std::thread_local! {
    static FAIL_METADATA_RESERVATION: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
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

impl SeqRecordArena {
    /// Create an empty arena.
    #[must_use]
    pub fn new() -> Self {
        Self::with_capacity(0)
    }

    /// Create an empty arena with space for at least `bytes` record bytes.
    #[must_use]
    pub fn with_capacity(bytes: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(bytes),
            records: Vec::new(),
            units: 0,
        }
    }

    /// Number of record bytes currently stored in the arena.
    #[must_use]
    pub const fn byte_len(&self) -> usize {
        self.bytes.len()
    }

    /// Current byte capacity retained by the arena.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.bytes.capacity()
    }

    /// Whether there are no buffered records, including zero-byte records.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        Buffer::is_empty(self)
    }
}

impl Buffer for SeqRecordArena {
    fn len(&self) -> usize {
        self.units
    }
}

struct Captured<'a> {
    first: SeqRecordView<'a>,
    second: Option<SeqRecordView<'a>>,
}

fn capture<R: QualityPart + ?Sized>(read: &R) -> SeqRecordView<'_> {
    SeqRecordView::new(read.name(), read.sequence(), read.quality())
}

impl Captured<'_> {
    fn lengths(&self, storage: &SeqRecordArena) -> Result<(usize, usize), BufferError> {
        let mut bytes = storage.bytes.len();
        for read in std::iter::once(&self.first).chain(self.second.iter()) {
            bytes = checked_payload_len(
                bytes,
                read.name.len(),
                read.sequence.len(),
                read.quality.len(),
            )?;
        }
        let reads = if self.second.is_some() { 2 } else { 1 };
        let count = storage
            .records
            .len()
            .checked_add(reads)
            .ok_or(BufferError::CapacityOverflow)?;
        Ok((bytes, count))
    }
}

impl SeqRecordArena {
    fn append(&mut self, read: SeqRecordView<'_>, has_mate: bool) {
        self.bytes.extend_from_slice(read.name);
        self.bytes.extend_from_slice(read.sequence);
        self.bytes.extend_from_slice(read.quality);
        self.records.push(ArenaRecord {
            has_mate,
            name_len: read.name.len(),
            sequence_len: read.sequence.len(),
            quality_len: read.quality.len(),
        });
    }
}

impl ArenaRecord {
    const fn take<'a, S>(&self, bytes: &mut &'a [u8]) -> SeqRecordView<'a, S> {
        let (name, rest) = bytes.split_at(self.name_len);
        let (sequence, rest) = rest.split_at(self.sequence_len);
        let (quality, rest) = rest.split_at(self.quality_len);
        *bytes = rest;
        SeqRecordView {
            name,
            sequence,
            quality,
            state: PhantomData,
        }
    }
}

impl<S, P> Window<S, P> {
    fn views<'a, T>(
        &'a self,
        assemble: impl Fn(SeqRecordView<'a, S>, Option<SeqRecordView<'a, S>>) -> Option<T>,
    ) -> Vec<T> {
        let mut views = Vec::with_capacity(self.len());
        let mut bytes = self.storage.bytes.as_slice();
        let mut records = self.storage.records.iter();
        while let Some(record) = records.next() {
            // Admission commits metadata and bytes together, so the window
            // contains only complete frames of the selected shape.
            let first = record.take(&mut bytes);
            let second = if record.has_mate {
                let Some(mate) = records.next() else {
                    break;
                };
                Some(mate.take(&mut bytes))
            } else {
                None
            };
            let Some(item) = assemble(first, second) else {
                break;
            };
            views.push(item);
        }
        assert_eq!(views.len(), self.len(), "incomplete arena frame");
        debug_assert!(bytes.is_empty());
        views
    }

    fn reset(&mut self) {
        self.storage.bytes.clear();
        self.storage.records.clear();
        self.storage.units = 0;
    }
}

impl<S: 'static, P: 'static> Window<S, P>
where
    for<'a> &'a mut Self: ChunkBuffer,
{
    fn stage_captured<E, F, Output>(&mut self, unit: &Captured<'_>, before: F) -> Result<Output, E>
    where
        E: From<BufferError>,
        F: FnOnce(&mut Self, BufferMemory) -> Result<Output, E>,
    {
        let next_count = self.len().saturating_add(1);
        let lengths = unit.lengths(&self.storage).ok();
        let projection = self.memory_for_lengths(lengths, next_count);
        let output = before(self, projection)?;
        self.admit_captured(unit)?;
        Ok(output)
    }

    fn admit_captured(&mut self, unit: &Captured<'_>) -> Result<(), BufferError> {
        // The callback may have spilled and cleared the previous window.
        let (payload_len, record_count) = unit.lengths(&self.storage)?;
        let units = self
            .len()
            .checked_add(1)
            .ok_or(BufferError::CapacityOverflow)?;
        Layout::array::<<&mut Self as ChunkBuffer>::Item>(units)
            .map_err(|_| BufferError::CapacityOverflow)?;
        let payload_target =
            growth_target(&self.storage.bytes, payload_len).ok_or(BufferError::CapacityOverflow)?;
        let metadata_target = growth_target(&self.storage.records, record_count)
            .ok_or(BufferError::CapacityOverflow)?;
        if payload_target > self.storage.bytes.capacity() {
            let additional = payload_target
                .checked_sub(self.storage.bytes.len())
                .ok_or(BufferError::CapacityOverflow)?;
            self.storage
                .bytes
                .try_reserve_exact(additional)
                .map_err(BufferError::Reserve)?;
        }
        if metadata_target > self.storage.records.capacity() {
            let additional = metadata_target
                .checked_sub(self.storage.records.len())
                .ok_or(BufferError::CapacityOverflow)?;
            #[cfg(test)]
            if FAIL_METADATA_RESERVATION.with(|fail| fail.replace(false)) {
                return Err(BufferError::CapacityOverflow);
            }
            self.storage
                .records
                .try_reserve_exact(additional)
                .map_err(BufferError::Reserve)?;
        }
        // Both allocations can now hold the entire frame.
        self.storage.append(unit.first, unit.second.is_some());
        if let Some(second) = unit.second {
            self.storage.append(second, false);
        }
        self.storage.units = units;
        Ok(())
    }

    fn memory_for_lengths(&self, lengths: Option<(usize, usize)>, units: usize) -> BufferMemory {
        let costs = (|| {
            let (payload_bytes, record_count) = lengths?;
            let payload_target = growth_target(&self.storage.bytes, payload_bytes)?;
            let metadata_target = growth_target(&self.storage.records, record_count)?;
            let metadata_item_bytes = std::mem::size_of::<ArenaRecord>();
            let metadata_before = self
                .storage
                .records
                .len()
                .checked_mul(metadata_item_bytes)?;
            let metadata_after = record_count.checked_mul(metadata_item_bytes)?;
            let payload_storage = if payload_target > self.storage.bytes.capacity() {
                self.storage.bytes.capacity().checked_add(payload_target)?
            } else {
                payload_bytes
            };
            let payload_phase = payload_storage.checked_add(metadata_before)?;
            let metadata_storage = if metadata_target > self.storage.records.capacity() {
                let overlapping_slots = self
                    .storage
                    .records
                    .capacity()
                    .checked_add(metadata_target)?;
                overlapping_slots.checked_mul(metadata_item_bytes)?
            } else {
                metadata_after
            };
            let payload_during_metadata = if payload_target > self.storage.bytes.capacity() {
                payload_target
            } else {
                payload_bytes
            };
            let metadata_phase = payload_during_metadata.checked_add(metadata_storage)?;
            let insertion_peak_bytes = payload_phase.max(metadata_phase);
            let views = Layout::array::<<&mut Self as ChunkBuffer>::Item>(units).ok()?;
            let view_bytes = views.size();
            let spill_peak_bytes = payload_bytes
                .checked_add(metadata_after)?
                .checked_add(view_bytes)?;
            Some((insertion_peak_bytes, spill_peak_bytes))
        })();
        match costs {
            Some((insertion, spill)) => BufferMemory::new(units, insertion, spill),
            None => BufferMemory::new(units, usize::MAX, usize::MAX),
        }
    }
}

impl<R: QualityPart + ?Sized> StageInput<&R> for Window {
    type Error = BufferError;
    type Projection = BufferMemory;

    fn insert<E, F, Output>(&mut self, record: &R, before: F) -> Result<Output, E>
    where
        E: From<Self::Error>,
        F: FnOnce(&mut Self, BufferMemory) -> Result<Output, E>,
    {
        let first = capture(record);
        self.stage_captured(
            &Captured {
                first,
                second: None,
            },
            before,
        )
    }
}

impl<T: checked::State> StageInput<&SeqRecordView<'_, T>> for Window<T> {
    type Error = BufferError;
    type Projection = BufferMemory;

    fn insert<E, F, Output>(
        &mut self,
        record: &SeqRecordView<'_, T>,
        before: F,
    ) -> Result<Output, E>
    where
        E: From<Self::Error>,
        F: FnOnce(&mut Self, BufferMemory) -> Result<Output, E>,
    {
        let first = (*record).into_unchecked();
        self.stage_captured(
            &Captured {
                first,
                second: None,
            },
            before,
        )
    }
}

impl<R: QualityPart> StageInput<&ReadPair<R>> for Window<Unchecked, ReadPair<()>> {
    type Error = BufferError;
    type Projection = BufferMemory;

    fn insert<E, F, Output>(&mut self, pair: &ReadPair<R>, before: F) -> Result<Output, E>
    where
        E: From<Self::Error>,
        F: FnOnce(&mut Self, BufferMemory) -> Result<Output, E>,
    {
        let first = capture(pair.r1());
        let second = Some(capture(pair.r2()));
        self.stage_captured(&Captured { first, second }, before)
    }
}

impl<R: QualityPart> StageInput<&ReadPair<R, Option<R>>>
    for Window<Unchecked, ReadPair<(), Option<()>>>
{
    type Error = BufferError;
    type Projection = BufferMemory;

    fn insert<E, F, Output>(
        &mut self,
        pair: &ReadPair<R, Option<R>>,
        before: F,
    ) -> Result<Output, E>
    where
        E: From<Self::Error>,
        F: FnOnce(&mut Self, BufferMemory) -> Result<Output, E>,
    {
        let first = capture(pair.r1());
        let second = pair.r2().as_ref().map(capture);
        self.stage_captured(&Captured { first, second }, before)
    }
}

impl<S, P> Buffer for Window<S, P> {
    fn len(&self) -> usize {
        self.storage.len()
    }
}

impl<S: 'static, P: 'static> EstimateBufferMemory for Window<S, P>
where
    for<'a> &'a mut Self: ChunkBuffer,
{
    fn memory(&self) -> BufferMemory {
        self.memory_for_lengths(
            Some((self.storage.bytes.len(), self.storage.records.len())),
            self.len(),
        )
    }
}

impl<'a, S: 'a> ChunkBuffer for &'a mut Window<S> {
    type Item = SeqRecordView<'a, S>;
    type Items = Vec<Self::Item>;

    fn items(self) -> Self::Items {
        self.views(|first, _| Some(first))
    }

    fn clear(self) {
        self.reset();
    }
}

impl<'a> ChunkBuffer for &'a mut Window<Unchecked, ReadPair<()>> {
    type Item = ReadPair<SeqRecordView<'a>>;
    type Items = Vec<Self::Item>;

    fn items(self) -> Self::Items {
        self.views(|first, second| {
            let pair = ReadPair::from_mates(first, second?);
            Some(pair)
        })
    }

    fn clear(self) {
        self.reset();
    }
}

impl<'a> ChunkBuffer for &'a mut Window<Unchecked, ReadPair<(), Option<()>>> {
    type Item = ReadPair<SeqRecordView<'a>, Option<SeqRecordView<'a>>>;
    type Items = Vec<Self::Item>;

    fn items(self) -> Self::Items {
        self.views(|first, second| {
            let pair = ReadPair::with_optional_mate(first, second);
            Some(pair)
        })
    }

    fn clear(self) {
        self.reset();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        InMemoryBuilder, NoQuality, SeqRecord, SeqRecordParts, ValidationError,
        sort::AdmissionError,
    };

    #[test]
    fn memory_validation_precedes_reservation_and_storage_failure_is_recoverable() {
        let mut arena = SeqRecordArena::new();
        let mut sorter = InMemoryBuilder::new()
            .sort_by_name()
            .arena(&mut arena)
            .fasta()
            .build();

        FAIL_METADATA_RESERVATION.set(true);
        let empty = SeqRecordView::from_sequence(b"bad", b"");
        let rejection = sorter.push(&empty);
        assert!(matches!(
            rejection,
            Err(AdmissionError::Validation(ValidationError::Empty))
        ));

        let valid = SeqRecordView::from_sequence(b"ok", b"M");
        let failure = sorter.push(&valid);
        assert!(matches!(
            failure,
            Err(AdmissionError::Core(BufferError::CapacityOverflow))
        ));
        sorter.push(&valid).expect("retry");
        let mut output = sorter.finish();
        let view = output.next().expect("record").expect("view");
        assert_eq!(view.name(), b"ok");
        assert!(output.next().is_none());
    }

    #[test]
    fn typed_window_reuses_both_allocations_and_resets_metadata() {
        let mut arena = SeqRecordArena::with_capacity(64);
        let window: &mut Window = Window::borrow(&mut arena);
        let empty = SeqRecordView::new(b"", b"", b"");
        let result: Result<(), BufferError> = window.insert(&empty, |_, _| Ok(()));
        result.expect("one metadata slot, no bytes");
        assert_eq!(window.len(), 1);
        let metadata = arena.records.as_ptr();
        let bytes = arena.bytes.as_ptr();
        let checked = SeqRecordView::from_sequence(b"r", b"mK")
            .try_into_fasta()
            .expect("valid");
        let window: &mut Window<NoQuality> = Window::borrow(&mut arena);
        ChunkBuffer::clear(&mut *window);
        assert_eq!(window.len(), 0);
        let result: Result<(), BufferError> = window.insert(&checked, |_, _| Ok(()));
        result.expect("stage checked");
        assert_eq!(window.items(), [checked]);
        assert_eq!(arena.records.as_ptr(), metadata);
        assert_eq!(arena.bytes.as_ptr(), bytes);
    }

    #[test]
    fn fasta_arena_stages_checked_views_and_accounts_for_their_storage() {
        let mut storage = SeqRecordArena::default();
        let arena: &mut Window<NoQuality> = Window::borrow(&mut storage);
        let checked = SeqRecordView::new(b"r1", b"ACGT", b"")
            .try_into_fasta()
            .expect("valid FASTA");
        let result: Result<(), BufferError> = arena.insert(&checked, |_, projection| {
            assert_eq!(projection.item_count(), 1);
            Ok(())
        });
        result.expect("stage checked FASTA");

        assert_eq!(arena.storage.byte_len(), 6);
        let views: Vec<SeqRecordView<'_, NoQuality>> = arena.items();
        assert_eq!(views, [checked]);
        let copied = SeqRecord::from_fasta_fields(checked.name(), checked.sequence());
        assert_eq!(copied.as_view(), checked);
        assert_eq!(copied.bytes.as_slice(), b"r1ACGT");
    }
    struct CountedRecord {
        calls: std::cell::Cell<usize>,
    }

    impl SeqRecordParts for CountedRecord {
        fn name(&self) -> &[u8] {
            self.calls.set(self.calls.get().saturating_add(1));
            b"n"
        }

        fn sequence(&self) -> &[u8] {
            self.calls.set(self.calls.get().saturating_add(1));
            b"AC"
        }
    }

    impl QualityPart for CountedRecord {
        fn quality(&self) -> &[u8] {
            self.calls.set(self.calls.get().saturating_add(1));
            b"!!"
        }
    }

    #[test]
    fn stage_arena_captures_once_before_clear_and_returns_output() {
        let mut storage = SeqRecordArena::new();
        let arena: &mut Window = Window::borrow(&mut storage);
        let result: Result<(), BufferError> =
            arena.insert(&SeqRecordView::new(b"old", b"a", b"!"), |_, _| Ok(()));
        result.expect("admit old record");
        let input = CountedRecord {
            calls: std::cell::Cell::new(0),
        };
        let result: Result<usize, BufferError> = arena.insert(&input, |storage, projection| {
            assert_eq!(projection.item_count(), 2);
            storage.clear();
            Ok(42)
        });
        assert_eq!(result.expect("admission succeeds"), 42);
        assert_eq!(input.calls.get(), 3);
        assert_eq!(arena.len(), 1);
        let views = arena.items();
        assert_eq!(views[0].name(), b"n");
        assert_eq!(views[0].sequence(), b"AC");
    }

    #[test]
    fn stage_arena_failure_boundaries_and_empty_payload() {
        let mut storage = SeqRecordArena::new();
        let arena: &mut Window = Window::borrow(&mut storage);
        let empty = SeqRecordView::new(b"", b"", b"");
        let failed: Result<(), BufferError> =
            arena.insert(&empty, |_, _| Err(BufferError::CapacityOverflow));
        assert!(failed.is_err());
        assert_eq!(arena.storage.bytes.capacity(), 0);
        assert_eq!(arena.storage.records.capacity(), 0);

        FAIL_METADATA_RESERVATION.with(|fail| fail.set(true));
        let input = SeqRecordView::new(b"abc", b"", b"");
        let failed: Result<(), BufferError> = arena.insert(&input, |_, _| Ok(()));
        assert!(failed.is_err());
        assert!(arena.storage.bytes.capacity() >= 3);
        assert_eq!(arena.storage.byte_len(), 0);
        assert_eq!(arena.len(), 0);

        let inserted: Result<(), BufferError> = arena.insert(&empty, |_, _| Ok(()));
        inserted.expect("empty record is admitted");
        assert_eq!(arena.len(), 1);
        assert_eq!(arena.storage.byte_len(), 0);

        FAIL_METADATA_RESERVATION.with(|fail| fail.set(true));
        let input = SeqRecordView::new(b"more bytes", b"", b"");
        let failed: Result<(), BufferError> = arena.insert(&input, |_, _| Ok(()));
        assert!(failed.is_err());
        assert_eq!(arena.len(), 1);
        assert_eq!(arena.storage.byte_len(), 0);
        assert_eq!(arena.items()[0], empty);
        assert!(checked_payload_len(usize::MAX, 1, 0, 0).is_err());
    }

    #[test]
    fn arena_stores_records_and_returns_views() {
        let mut storage = SeqRecordArena::new();
        let arena: &mut Window = Window::borrow(&mut storage);

        let first: Result<(), BufferError> =
            arena.insert(&SeqRecordView::new(b"r1", b"ACGT", b"!!!!"), |_, _| Ok(()));
        first.expect("admit first");
        let second: Result<(), BufferError> =
            arena.insert(&SeqRecordView::new(b"r2", b"TGCA", b"####"), |_, _| Ok(()));
        second.expect("admit second");

        assert_eq!(arena.len(), 2);
        assert_eq!(arena.storage.byte_len(), 20);

        let views = arena.items();
        let first_view = &views[0];
        assert_eq!(first_view.name(), b"r1");
        assert_eq!(first_view.sequence(), b"ACGT");
        assert_eq!(first_view.quality(), b"!!!!");

        let second_view = &views[1];
        assert_eq!(second_view.name(), b"r2");
        assert_eq!(second_view.sequence(), b"TGCA");
        assert_eq!(second_view.quality(), b"####");
    }

    #[test]
    fn arena_copies_input_bytes() {
        let mut storage = SeqRecordArena::new();
        let arena: &mut Window = Window::borrow(&mut storage);
        let mut sequence = b"ACGT".to_vec();

        let result: Result<(), BufferError> = arena.insert(
            &SeqRecordView::new(b"r1", &sequence, b"!!!!"),
            |_, _| Ok(()),
        );
        result.expect("admit record");
        sequence.copy_from_slice(b"TGCA");

        let views = arena.items();
        assert_eq!(views[0].sequence(), b"ACGT");
    }

    #[test]
    fn arena_clear_reuses_capacity() {
        let mut storage = SeqRecordArena::with_capacity(128);
        let arena: &mut Window = Window::borrow(&mut storage);
        let initial_capacity = arena.storage.capacity();

        let result: Result<(), BufferError> =
            arena.insert(&SeqRecordView::new(b"r1", b"ACGT", b"!!!!"), |_, _| Ok(()));
        result.expect("admit record");
        arena.clear();

        assert!(arena.storage.is_empty());
        assert_eq!(arena.len(), 0);
        assert_eq!(arena.storage.capacity(), initial_capacity);
    }

    #[test]
    fn initial_window_reservation_is_bounded_and_reusable() {
        for budget in [0, 1, 512, 8192, usize::MAX] {
            let mut window: Window = Window::owned(budget);
            let metadata = window.storage.records.capacity() * size_of::<ArenaRecord>();
            let payload = window.storage.capacity();
            assert_eq!(payload + metadata, budget.min(8192));
            if budget >= 512 {
                let read = SeqRecordView::new(b"first", b"AC", b"!!");
                let result: Result<(), BufferError> = window.insert(&read, |_, _| Ok(()));
                result.expect("first record fits");
                assert_eq!(window.storage.capacity(), payload);
                assert_eq!(
                    window.storage.records.capacity() * size_of::<ArenaRecord>(),
                    metadata
                );
            }
        }
    }

    #[test]
    fn optional_pair_admission_is_atomic_and_preserves_empty_mates() {
        type OptionalPair = ReadPair<(), Option<()>>;
        let mut window: Window<Unchecked, OptionalPair> = Window::owned(0);
        let first = SeqRecordView::new(b"r1", b"AC", b"!!");
        let empty = SeqRecordView::new(b"", b"", b"");
        let orphan = ReadPair::with_optional_mate(empty, None);
        let pair = ReadPair::with_optional_mate(first, Some(empty));
        let admitted: Result<(), BufferError> = window.insert(&orphan, |_, _| Ok(()));
        admitted.expect("admit orphan");

        FAIL_METADATA_RESERVATION.set(true);
        let failure: Result<(), BufferError> = window.insert(&pair, |_, projection| {
            assert_eq!(projection.item_count(), 2);
            Ok(())
        });
        assert!(matches!(failure, Err(BufferError::CapacityOverflow)));
        assert_eq!(window.len(), 1);
        assert_eq!(window.storage.records.len(), 1);
        assert!(window.storage.bytes.capacity() >= 6);
        assert_eq!(window.storage.byte_len(), 0);
        assert_eq!(window.items(), std::slice::from_ref(&orphan));

        let admitted: Result<(), BufferError> = window.insert(&pair, |_, _| Ok(()));
        admitted.expect("retry pair");
        assert_eq!(window.len(), 2);
        assert_eq!(window.storage.records.len(), 3);
        let views = window.items();
        assert_eq!(views.len(), 2);
        assert_eq!(views.first(), Some(&orphan));
        assert_eq!(views.last(), Some(&pair));

        let metadata = window.storage.records.as_ptr();
        let bytes = window.storage.bytes.as_ptr();
        let admitted: Result<(), BufferError> = window.insert(&pair, |window, projection| {
            assert_eq!(projection.item_count(), 3);
            window.clear();
            Ok(())
        });
        admitted.expect("admit pair after clear");
        assert_eq!(window.len(), 1);
        assert_eq!(window.storage.records.as_ptr(), metadata);
        assert_eq!(window.storage.bytes.as_ptr(), bytes);
        assert_eq!(window.items(), [pair]);
    }

    #[test]
    fn required_pair_counts_one_item_and_captures_each_mate_once() {
        let mut arena = SeqRecordArena::new();
        let window: &mut Window<Unchecked, ReadPair<()>> = Window::borrow(&mut arena);
        let first = CountedRecord {
            calls: std::cell::Cell::new(0),
        };
        let second = CountedRecord {
            calls: std::cell::Cell::new(0),
        };
        let pair = ReadPair::from_mates(first, second);
        let admitted: Result<(), BufferError> = window.insert(&pair, |_, projection| {
            assert_eq!(projection.item_count(), 1);
            Ok(())
        });
        admitted.expect("admit required pair");

        assert_eq!(pair.r1().calls.get(), 3);
        assert_eq!(pair.r2().calls.get(), 3);
        assert_eq!(window.len(), 1);
        assert_eq!(window.storage.records.len(), 2);
        assert_eq!(window.storage.byte_len(), 10);
        let read = SeqRecordView::new(b"n", b"AC", b"!!");
        assert_eq!(window.items(), [ReadPair::from_mates(read, read)]);
    }
}
