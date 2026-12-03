//! Parallel resolve and digest pass for large placed-texture refresh batches.
use super::{Texture, guest_read, upload};
use crate::submit_profile::Tally;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use windows::core::{Error, Result};

const STEAL_CHUNK: usize = 4;

struct WorkerResult {
    tally: Tally,
    changes: Vec<upload::Change>,
    error: Option<Error>,
}

struct ActiveJob {
    items_ptr: usize,
    len: usize,
    profile_on: bool,
    remaining: usize,
    results: Vec<WorkerResult>,
}

#[derive(Default)]
struct DispatchState {
    generation: u64,
    active: Option<ActiveJob>,
}

pub(super) struct CheckPool {
    workers: AtomicUsize,
    next: AtomicUsize,
    busy: Mutex<()>,
    state: Mutex<DispatchState>,
    wake: Condvar,
    done: Condvar,
}

static POOL: OnceLock<&'static CheckPool> = OnceLock::new();

impl CheckPool {
    fn global() -> &'static Self {
        POOL.get_or_init(|| {
            let target = std::thread::available_parallelism().map_or(4, |n| (n.get() / 2).clamp(2, 12));
            let pool: &'static CheckPool = Box::leak(Box::new(Self {
                workers: AtomicUsize::new(1),
                next: AtomicUsize::new(0),
                busy: Mutex::new(()),
                state: Mutex::new(DispatchState::default()),
                wake: Condvar::new(),
                done: Condvar::new(),
            }));
            for _ in 1..target {
                if std::thread::Builder::new()
                    .name("TuxBox placement check".into())
                    .spawn(move || pool.worker_loop())
                    .is_ok()
                {
                    pool.workers.fetch_add(1, Ordering::Release);
                }
            }
            pool
        })
    }

    fn worker_loop(&self) {
        let mut seen_gen = 0u64;
        let mut spares = upload::ByteSpares::default();
        loop {
            let (items_ptr, len, profile_on) = {
                let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                while state.generation == seen_gen {
                    state = self.wake.wait(state).unwrap_or_else(|e| e.into_inner());
                }
                seen_gen = state.generation;
                let job = state.active.as_ref().expect("active job for generation");
                (job.items_ptr, job.len, job.profile_on)
            };
            // SAFETY: `check_chunk` keeps `prepared` alive until `remaining == 0`.
            let items = unsafe { core::slice::from_raw_parts(items_ptr as *const guest_read::PreparedInPlace, len) };
            let result = self.run_worker(items, profile_on, &mut spares);
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let job = state.active.as_mut().expect("active job until remaining hits zero");
            job.results.push(result);
            job.remaining -= 1;
            if job.remaining == 0 {
                self.done.notify_all();
            }
        }
    }

    fn run_worker(
        &self,
        items: &[guest_read::PreparedInPlace],
        profile_on: bool,
        spares: &mut upload::ByteSpares,
    ) -> WorkerResult {
        let mut tally = if profile_on { Tally::on() } else { Tally::default() };
        let mut changes = Vec::new();
        let mut error = None;
        loop {
            let start = self.next.fetch_add(STEAL_CHUNK, Ordering::Relaxed);
            if start >= items.len() {
                break;
            }
            let end = (start + STEAL_CHUNK).min(items.len());
            for item in &items[start..end] {
                if let Err(err) = item.check_in_place(&mut changes, spares, &mut tally) {
                    error = Some(err);
                    return WorkerResult { tally, changes, error };
                }
            }
        }
        WorkerResult { tally, changes, error }
    }
}

/// Checks `textures` with sequential XMem resolve/rearm on the calling thread
/// and lock-free parallel in-place digesting across `CheckPool`.
pub(super) fn check_chunk(
    textures: &[Arc<Texture>],
    gpu: u64,
    tally: &mut Tally,
    scratch: &mut guest_read::Scratch,
    spares: &mut upload::ByteSpares,
) -> Result<Vec<upload::Change>> {
    if textures.is_empty() {
        return Ok(Vec::new());
    }
    let mut changes = Vec::new();
    let mut prepared = Vec::with_capacity(textures.len());
    for texture in textures {
        if let Some(item) = texture.prepare_parallel(&mut changes, scratch, spares, gpu, tally)? {
            prepared.push(item);
        }
    }
    if !prepared.is_empty() {
        if prepared.len() < 8 {
            for item in &prepared {
                item.check_in_place(&mut changes, spares, tally)?;
            }
        } else {
            let pool = CheckPool::global();
            let _busy = pool.busy.lock().unwrap_or_else(|e| e.into_inner());
            let workers = pool.workers.load(Ordering::Acquire);
            pool.next.store(0, Ordering::Release);
            {
                let mut state = pool.state.lock().unwrap_or_else(|e| e.into_inner());
                state.generation += 1;
                state.active = Some(ActiveJob {
                    items_ptr: prepared.as_ptr().addr(),
                    len: prepared.len(),
                    profile_on: tally.is_on(),
                    remaining: workers,
                    results: Vec::with_capacity(workers),
                });
            }
            pool.wake.notify_all();
            let own = pool.run_worker(&prepared, tally.is_on(), spares);
            let mut job = {
                let mut state = pool.state.lock().unwrap_or_else(|e| e.into_inner());
                let active = state.active.as_mut().expect("active job present");
                active.results.push(own);
                active.remaining -= 1;
                while state.active.as_ref().expect("active job present").remaining > 0 {
                    state = pool.done.wait(state).unwrap_or_else(|e| e.into_inner());
                }
                state.active.take().expect("active job taken once complete")
            };
            let worker_tallies: Vec<Tally> = job.results.iter_mut().map(|r| core::mem::take(&mut r.tally)).collect();
            tally.merge_parallel(&worker_tallies);
            for result in &mut job.results {
                if let Some(err) = result.error.take() {
                    return Err(err);
                }
            }
            let total: usize = job.results.iter().map(|r| r.changes.len()).sum();
            changes.reserve(total);
            for mut result in job.results {
                changes.append(&mut result.changes);
            }
        }
        for item in &prepared {
            item.finish_fallback(&mut changes, scratch, spares, gpu, tally)?;
        }
        // Release XMem holds sequentially on the calling thread before returning.
        drop(prepared);
    }
    Ok(changes)
}

#[cfg(test)]
#[path = "../../tests/device/placement/check_pool.rs"]
mod tests;
