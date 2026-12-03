//! One lock per large stage, so streams sharing their largest stage compile it once.

use super::shader_cache;

const HEAVY_STAGE_BYTES: usize = 128 * 1024;

struct HeavyStageLocks {
    map: std::sync::Mutex<std::collections::HashMap<String, std::sync::Weak<std::sync::Mutex<()>>>>,
    prune_at: usize,
}

impl HeavyStageLocks {
    fn new(prune_at: usize) -> Self {
        Self { map: std::sync::Mutex::new(std::collections::HashMap::new()), prune_at }
    }

    fn lock_for_digest(&self, digest: String) -> std::sync::Arc<std::sync::Mutex<()>> {
        use std::sync::{Arc, Mutex, Weak};
        let mut map = self.map.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = map.get(&digest).and_then(Weak::upgrade) {
            return existing;
        }
        if map.len() >= self.prune_at {
            map.retain(|_, entry| entry.strong_count() > 0);
        }
        let lock = Arc::new(Mutex::new(()));
        map.insert(digest, Arc::downgrade(&lock));
        lock
    }
}

pub(super) fn largest_heavy_stage_lock(stages: &[Vec<u8>]) -> Option<std::sync::Arc<std::sync::Mutex<()>>> {
    static LOCKS: std::sync::LazyLock<HeavyStageLocks> = std::sync::LazyLock::new(|| HeavyStageLocks::new(1024));
    let largest = stages.iter().filter(|code| code.len() >= HEAVY_STAGE_BYTES).max_by_key(|code| code.len())?;
    let digest = shader_cache::sha256(largest)?;
    Some(LOCKS.lock_for_digest(digest))
}

#[cfg(test)]
#[path = "../../tests/device/stream_locks.rs"]
mod stage_lock_tests;
