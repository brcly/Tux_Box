//! Guest buffer operands of direct copies in a batch.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum CopyStorage {
    Committed,
    Sparse,
    Untracked,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct BufferCopies {
    reads: bool,
    writes: bool,
    pub(crate) untracked: bool,
}

impl BufferCopies {
    pub(super) fn record<T>(
        &mut self,
        source: Option<&T>,
        destination: Option<&T>,
        storage: impl Fn(&T) -> CopyStorage,
    ) {
        let source = source.map(&storage).unwrap_or(CopyStorage::Committed);
        let destination = destination.map(storage).unwrap_or(CopyStorage::Committed);
        self.reads |= source != CopyStorage::Committed;
        self.writes |= destination != CopyStorage::Committed;
        self.untracked |= source == CopyStorage::Untracked || destination == CopyStorage::Untracked;
    }

    pub(super) fn extend(&mut self, other: Self) {
        self.reads |= other.reads;
        self.writes |= other.writes;
        self.untracked |= other.untracked;
    }

    /// An image is gathered before the native lists and scattered afterwards.
    /// Either ordering of a write and an aliased buffer access can see stale data.
    pub(crate) fn conflicts(self, reads_image: impl FnOnce() -> bool, writes_image: impl FnOnce() -> bool) -> bool {
        (self.reads || self.writes) && writes_image() || self.writes && reads_image()
    }
}

#[cfg(test)]
#[path = "../tests/commands/copy_access.rs"]
mod tests;
