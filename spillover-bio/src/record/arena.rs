use std::{alloc::Layout, marker::PhantomData};

use ref_cast::{RefCastCustom, ref_cast_custom};
use spillover::sorter::{
    Buffer, BufferError, BufferMemory, ChunkBuffer, EstimateBufferMemory, StageInput,
};

use super::{QualityPart, SeqRecordView, Unchecked, checked, checked_payload_len};

/// Reusable byte storage for arena-backed sequence record buffering.
///
/// `SeqRecordArena` is storage, not a record type. It lets arena-backed sorter
/// internals copy incoming record-shaped values into one reusable byte buffer for
/// the current spill window, then use record metadata to borrow
/// [`SeqRecordView`] values while flushing that window.
#[derive(Debug, Default)]
pub struct SeqRecordArena {
    bytes: Vec<u8>,
    records: Vec<ArenaRecord>,
}

/// Storage viewed through the state of one active sort.
#[derive(RefCastCustom)]
#[repr(transparent)]
pub struct Window<S = Unchecked> {
    storage: SeqRecordArena,
    state: PhantomData<S>,
}

impl<S> Window<S> {
    // Pass the borrow directly to a Core builder, which clears it before use.
    #[ref_cast_custom]
    pub(crate) fn borrow(storage: &mut SeqRecordArena) -> &mut Self;
}

#[derive(Debug, Clone, Copy)]
struct ArenaRecord {
    start: usize,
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
        self.records.len()
    }
}

impl<S> Window<S> {
    fn stage_captured<E, F, Output>(
        &mut self,
        name: &[u8],
        sequence: &[u8],
        quality: &[u8],
        before: F,
    ) -> Result<Output, E>
    where
        E: From<BufferError>,
        F: FnOnce(&mut Self, BufferMemory) -> Result<Output, E>,
    {
        let payload = checked_payload_len(
            self.storage.bytes.len(),
            name.len(),
            sequence.len(),
            quality.len(),
        )
        .ok();
        let count = self.storage.records.len().saturating_add(1);
        let projection = self.memory_for_lengths(payload, count);
        let output = before(self, projection)?;
        self.admit_captured(name, sequence, quality)?;
        Ok(output)
    }

    fn admit_captured(
        &mut self,
        name: &[u8],
        sequence: &[u8],
        quality: &[u8],
    ) -> Result<(), BufferError> {
        let start = self.storage.bytes.len();
        let payload_len = checked_payload_len(start, name.len(), sequence.len(), quality.len())?;
        let item_count = self
            .storage
            .records
            .len()
            .checked_add(1)
            .ok_or(BufferError::CapacityOverflow)?;
        let payload_target =
            growth_target(&self.storage.bytes, payload_len).ok_or(BufferError::CapacityOverflow)?;
        let metadata_target = growth_target(&self.storage.records, item_count)
            .ok_or(BufferError::CapacityOverflow)?;
        if payload_target > self.storage.bytes.capacity() {
            let additional = payload_target
                .checked_sub(start)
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
        self.storage.bytes.extend_from_slice(name);
        self.storage.bytes.extend_from_slice(sequence);
        self.storage.bytes.extend_from_slice(quality);
        self.storage.records.push(ArenaRecord {
            start,
            name_len: name.len(),
            sequence_len: sequence.len(),
            quality_len: quality.len(),
        });
        Ok(())
    }

    fn views(&self) -> Vec<SeqRecordView<'_, S>> {
        let mut views = Vec::with_capacity(self.storage.records.len());
        views.extend(self.storage.records.iter().map(|record| {
            // Admission checks the complete length before appending these fields.
            let (_, rest) = self.storage.bytes.split_at(record.start);
            let (name, rest) = rest.split_at(record.name_len);
            let (sequence, rest) = rest.split_at(record.sequence_len);
            let (quality, _) = rest.split_at(record.quality_len);
            SeqRecordView {
                name,
                sequence,
                quality,
                state: PhantomData,
            }
        }));
        views
    }

    fn memory_for_lengths(&self, payload_bytes: Option<usize>, item_count: usize) -> BufferMemory {
        let costs = (|| {
            let payload_bytes = payload_bytes?;
            let payload_target = growth_target(&self.storage.bytes, payload_bytes)?;
            let metadata_target = growth_target(&self.storage.records, item_count)?;
            let metadata_item_bytes = std::mem::size_of::<ArenaRecord>();
            let metadata_before = self
                .storage
                .records
                .len()
                .checked_mul(metadata_item_bytes)?;
            let metadata_after = item_count.checked_mul(metadata_item_bytes)?;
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
            let view_bytes = Layout::array::<SeqRecordView<'_, S>>(item_count)
                .ok()?
                .size();
            let spill_peak_bytes = payload_bytes
                .checked_add(metadata_after)?
                .checked_add(view_bytes)?;
            Some((insertion_peak_bytes, spill_peak_bytes))
        })();
        match costs {
            Some((insertion, spill)) => BufferMemory::new(item_count, insertion, spill),
            None => BufferMemory::new(item_count, usize::MAX, usize::MAX),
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
        let name = record.name();
        let sequence = record.sequence();
        let quality = record.quality();
        self.stage_captured(name, sequence, quality, before)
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
        self.stage_captured(record.name, record.sequence, record.quality, before)
    }
}
impl<S> Buffer for Window<S> {
    fn len(&self) -> usize {
        self.storage.len()
    }
}

impl<S> EstimateBufferMemory for Window<S> {
    fn memory(&self) -> BufferMemory {
        self.memory_for_lengths(Some(self.storage.bytes.len()), self.storage.records.len())
    }
}

impl<'items, S: 'items> ChunkBuffer for &'items mut Window<S> {
    type Item = SeqRecordView<'items, S>;
    type Items = Vec<Self::Item>;

    fn items(self) -> Self::Items {
        self.views()
    }

    fn clear(self) {
        self.storage.bytes.clear();
        self.storage.records.clear();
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
        assert_eq!(copied.bytes.as_ref(), b"r1ACGT");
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
        let views = arena.views();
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
        assert_eq!(arena.views()[0], empty);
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

        let views = arena.views();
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

        let views = arena.views();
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
}
