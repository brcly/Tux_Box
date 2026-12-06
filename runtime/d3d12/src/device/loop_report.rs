//! How far translated compute loops run (`TUXBOX_LOOP_REPORT=1`; see
//! `tuxbox_dxbc::loop_report`).
//!
//! With the report on, a reflected compute root whose program loops takes one
//! more root UAV at `u1, space32766`. Its translation counts each loop's
//! rounds into a region after the command list's heap write bitmap
//! (`commands::heap_writes`), which is read back with the bitmap after the
//! batch. The counts gather here, and every few seconds the log names the
//! loops that ran long in that interval, so a loop that grows over a session
//! shows as it grows.
use super::compute_table::{Program, native_dword_cost};
use std::collections::BTreeMap;
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};
use tuxbox_dxbc::loop_report::{BUCKETS, REGISTER, SPACE, Site};
use windows::Win32::Graphics::Direct3D12::*;

/// Bucket from which a loop counts as running long: 256 rounds.
const LONG: usize = 8;
/// Loops a log line names, longest first.
const SHOWN: usize = 24;
const INTERVAL: Duration = Duration::from_secs(5);

pub(crate) fn enabled() -> bool {
    static ENABLED: LazyLock<bool> =
        LazyLock::new(|| std::env::var("TUXBOX_LOOP_REPORT").ok().as_deref().map(str::trim) == Some("1"));
    *ENABLED
}

/// Bytes the report adds after the bitmap in each list's buffer.
pub(crate) fn region() -> u64 {
    if enabled() { tuxbox_dxbc::loop_report::BYTES } else { 0 }
}

/// Whether `program` should report its loops.
pub(super) fn wanted(program: &Program<'_>) -> bool {
    enabled() && matches!(program, Program::Compute(shader) if tuxbox_dxbc::loop_report::has_loop(shader))
}

/// Append the report's root UAV when `wanted` and two DWORDs remain; its slot.
pub(super) fn append(parameters: &mut Vec<D3D12_ROOT_PARAMETER1>, wanted: bool) -> Option<u32> {
    if !wanted || native_dword_cost(parameters).saturating_add(2) > 64 {
        return None;
    }
    let slot = u32::try_from(parameters.len()).expect("a few root parameters");
    parameters.push(D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                ShaderRegister: REGISTER,
                RegisterSpace: SPACE,
                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
            },
        },
    });
    Some(slot)
}

/// Counts gathered since the last log line.
#[derive(Default)]
pub(super) struct Tally {
    sites: BTreeMap<Site, [u64; BUCKETS]>,
    lost: u64,
}

impl Tally {
    /// Add one readback of the report region.
    pub(super) fn add(&mut self, words: &[u32]) {
        let (sites, lost) = tuxbox_dxbc::loop_report::decode(words);
        self.lost += u64::from(lost);
        for (site, buckets) in sites {
            let total = self.sites.entry(site).or_default();
            for (sum, count) in total.iter_mut().zip(buckets) {
                *sum += u64::from(count);
            }
        }
    }

    /// One line per loop that reached [`LONG`] rounds, longest first: its
    /// program and site, its entries, and from 2^8 on the entries that
    /// reached each power of two. `None` when no loop ran long.
    pub(super) fn lines(&self) -> Option<Vec<String>> {
        let longest = |buckets: &[u64; BUCKETS]| buckets.iter().rposition(|&count| count != 0).unwrap_or(0);
        let mut long: Vec<_> = self.sites.iter().filter(|(_, buckets)| longest(buckets) >= LONG).collect();
        if long.is_empty() && self.lost == 0 {
            return None;
        }
        long.sort_by_key(|(site, buckets)| {
            (std::cmp::Reverse(longest(buckets)), std::cmp::Reverse(buckets[LONG]), **site)
        });
        let mut lines: Vec<String> = long
            .iter()
            .take(SHOWN)
            .map(|(site, buckets)| {
                let reached: Vec<String> =
                    (LONG..BUCKETS).filter(|&k| buckets[k] != 0).map(|k| format!("2^{k}:{}", buckets[k])).collect();
                format!("{:05x} site {}: {} entries, {}", site.program, site.site, buckets[0], reached.join(" "))
            })
            .collect();
        if long.len() > SHOWN {
            lines.push(format!("{} more long loops", long.len() - SHOWN));
        }
        if self.lost != 0 {
            lines.push(format!("{} reports found the table full", self.lost));
        }
        Some(lines)
    }
}

struct Log {
    tally: Tally,
    since: Instant,
    start: Instant,
}

/// Add a readback of the report region, and log the interval's long loops
/// when it is over.
pub(super) fn note(words: &[u32]) {
    static LOG: LazyLock<Mutex<Log>> = LazyLock::new(|| {
        let now = Instant::now();
        Mutex::new(Log { tally: Tally::default(), since: now, start: now })
    });
    let mut log = LOG.lock().unwrap_or_else(|e| e.into_inner());
    log.tally.add(words);
    if log.since.elapsed() < INTERVAL {
        return;
    }
    let at = log.start.elapsed().as_secs();
    if let Some(lines) = log.tally.lines() {
        for line in lines {
            crate::diagnostics::log(&format!("loop report +{at}s: {line}"));
        }
    }
    log.tally = Tally::default();
    log.since = Instant::now();
}

#[cfg(test)]
#[path = "../tests/device/loop_report.rs"]
mod tests;
