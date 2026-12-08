//! Queued page remaps that are not yet published.
use std::collections::{BTreeMap, HashMap};
use std::ops::Range;
use std::sync::{Arc, Mutex};

/// Per (reservation, VA): how many remaps there are outstanding and the most
/// recently issued submission. Different queues may reach those submissions
/// in either order.
///
/// The pages these remaps change are also kept behind a lock of their own,
/// for a batch asking whether its images' pages are about to change. The
/// state that owns this is locked while a new texture's page buffer is made
/// and its tiles are bound: ~1.8 ms a texture in ProjectScarlett's world,
/// where the submitting thread spent ~44% of its time waiting there for an
/// answer about hundreds of images in every batch.
#[derive(Default)]
pub(super) struct Pending {
    keys: HashMap<(u64, u64), (usize, u64)>,
    pages: Arc<Mutex<BTreeMap<u64, usize>>>,
}

impl Pending {
    /// One more remap of `key` is queued, by `submission`.
    pub(super) fn issue(&mut self, key: (u64, u64), submission: u64) {
        let record = self.keys.entry(key).or_insert_with(|| {
            *lock(&self.pages).entry(key.1).or_default() += 1;
            (0, 0)
        });
        record.0 += 1;
        record.1 = submission;
    }

    pub(super) fn get_mut(&mut self, key: &(u64, u64)) -> Option<&mut (usize, u64)> {
        self.keys.get_mut(key)
    }

    pub(super) fn remove(&mut self, key: &(u64, u64)) {
        if self.keys.remove(key).is_none() {
            return;
        }
        let mut pages = lock(&self.pages);
        if let Some(count) = pages.get_mut(&key.1) {
            *count -= 1;
            if *count == 0 {
                pages.remove(&key.1);
            }
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    pub(super) fn keys(&self) -> impl Iterator<Item = &(u64, u64)> {
        self.keys.keys()
    }

    /// The pages, for another thread to ask about without the owner's lock.
    pub(super) fn pages(&self) -> PendingPages {
        PendingPages(self.pages.clone())
    }
}

/// The pages of queued remaps not yet published, by VA, with how many
/// reservations queue a remap there.
#[derive(Clone)]
pub(super) struct PendingPages(Arc<Mutex<BTreeMap<u64, usize>>>);

impl PendingPages {
    pub(super) fn any(&self) -> bool {
        !lock(&self.0).is_empty()
    }

    /// Whether a page in `pages` is about to change.
    pub(super) fn touches(&self, pages: Range<u64>) -> bool {
        lock(&self.0).range(pages).next().is_some()
    }
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}
