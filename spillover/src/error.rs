//! Error types for the spillover crate.
//!
//! Sorter and merge operations return [`MergeError`](crate::merge::MergeError),
//! preserving codec errors in its `Codec` variant. Borrowed traversal
//! distinguishes source and sink failures with [`SortedItemsError`].

use std::collections::TryReserveError;

/// Failure to prepare storage for an input.
#[derive(Debug)]
pub enum BufferError {
    /// The requested item count or allocation layout cannot be represented.
    CapacityOverflow,
    /// The allocator could not reserve the requested capacity.
    Reserve(TryReserveError),
}

impl std::fmt::Display for BufferError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::CapacityOverflow => formatter.write_str("buffer capacity overflow"),
            Self::Reserve(error) => write!(formatter, "buffer reservation failed: {error}"),
        }
    }
}

impl std::error::Error for BufferError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::CapacityOverflow => None,
            Self::Reserve(error) => Some(error),
        }
    }
}

/// Error returned while visiting finalized sorted output through
/// [`SortedItems`](crate::SortedItems).
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SortedItemsError<E, F> {
    /// The sorted output source failed to produce the next item.
    #[error("sorted output source failed: {0}")]
    Source(E),

    /// The item sink rejected or failed to process an item.
    #[error("sorted item sink failed: {0}")]
    Sink(F),
}
