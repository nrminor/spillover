//! Owned and borrowed traversal of a sorted output.

use crate::SortedItemsError;

/// Finalized sorted output.
///
/// `Sorted` owns the state needed to produce sorted items. Iteration yields
/// the source's item representation: disk-backed sources may materialize owned
/// records, while in-memory sources move their stored values, which can
/// themselves borrow storage. Independent owned records must be constructed
/// explicitly when the item is a borrowed view.
///
/// ```ignore
/// let items: Vec<_> = sorter.finish()?.collect::<Result<Vec<_>, _>>()?;
/// ```
pub struct Sorted<I> {
    source: I,
}

/// Adapter for visiting sorted output items without using the
/// [`Iterator`] namespace on [`Sorted`].
///
/// Constructed by [`Sorted::items`]. Like standard iterator adapter structs,
/// this type is public and nameable but has private fields.
pub struct SortedItems<S> {
    source: S,
}

/// A sorted source that can be consumed through borrowed record visits.
pub trait VisitSortedItems {
    /// The record representation passed to the item sink.
    type Record: ?Sized;

    /// The source error type.
    type Error;

    /// Visit each item in source order.
    ///
    /// # Errors
    ///
    /// Returns [`SortedItemsError::Source`] if producing a record fails, or
    /// [`SortedItemsError::Sink`] if the callback fails.
    fn visit_items<F, FE>(self, f: F) -> Result<(), SortedItemsError<Self::Error, FE>>
    where
        F: FnMut(&Self::Record) -> Result<(), FE>;
}

impl<I> Sorted<I> {
    pub(crate) const fn new(source: I) -> Self {
        Self { source }
    }

    /// Consume this output handle into an adapter for callback-scoped
    /// visits to its fixed record representation.
    pub fn items(self) -> SortedItems<I> {
        SortedItems {
            source: self.source,
        }
    }
}

impl<S> SortedItems<S>
where
    S: VisitSortedItems,
{
    /// Visit every sorted item in order.
    ///
    /// This method lives under the [`Sorted::items`] namespace so it does not
    /// conflict with [`Iterator`] traversal on [`Sorted`].
    ///
    /// # Errors
    ///
    /// Returns [`SortedItemsError::Source`] if the sorted source fails, or
    /// [`SortedItemsError::Sink`] if the callback fails.
    pub fn try_for_each<F, FE>(self, f: F) -> Result<(), SortedItemsError<S::Error, FE>>
    where
        F: FnMut(&S::Record) -> Result<(), FE>,
    {
        self.source.visit_items(f)
    }
}

impl<I> Iterator for Sorted<I>
where
    I: Iterator,
{
    type Item = I::Item;

    fn next(&mut self) -> Option<Self::Item> {
        self.source.next()
    }
}

impl<I> VisitSortedItems for Sorted<I>
where
    I: VisitSortedItems,
{
    type Record = I::Record;
    type Error = I::Error;

    fn visit_items<F, FE>(self, f: F) -> Result<(), SortedItemsError<Self::Error, FE>>
    where
        F: FnMut(&Self::Record) -> Result<(), FE>,
    {
        self.source.visit_items(f)
    }
}
