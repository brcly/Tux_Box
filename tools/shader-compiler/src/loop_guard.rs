//! Back-edge hang guards for translated guest loops.
//!
//! A guest loop whose trip count comes from memory never ends when that memory
//! is wrong (a stale BVH node reads as zeros, a count is garbage), and the
//! device then hangs mid-list with no fault. Every back edge therefore carries
//! a budget. Both graphics and compute stages default to 65,536 rounds
//! (matching the existing per-loop cap) and expose separate stage overrides
//! so graphics can be lowered independently once measured.
//!
//! In the skip-flag form, two invocation-wide budgets are shared across loops
//! so nested loops cannot multiply the cap:
//! - `tb_guard`, per lane, for loops without group barriers. A lane that runs
//!   out leaves on its own; nothing inside the loop waits for it.
//! - `tb_sync_guard` for loops whose body runs a group barrier or a
//!   barrier-backed vote. D3D requires every invocation of the group to run
//!   such a loop the same number of times, so every invocation sees the same
//!   sequence of increments: the budget, and the exit, are group-uniform, and
//!   no invocation is left waiting at a barrier after its partners have left.
//!   Loops without barriers never touch it, so their lane-varying trip counts
//!   cannot skew it.
//!
//! In the structured CFG form, each loop entry resets its own `tb_gN` counter
//! (`loop_guard::cap`), and parented nested loops share one function-wide
//! `tb_nested_guard` capped at `dispatch_cap` (`16 * cap`, or off when
//! `TUXBOX_LOOP_GUARD=0`) so nested structured loops cannot multiply to `cap^2`
//! while single-loop programs pay no extra counter.
//!
//! Environment, read at translation time:
//! - `TUXBOX_LOOP_GUARD=0` restores the previous output: no guard in the
//!   wave-cull, light-grid, probe-trace and packed copy loops, 65,536 on every
//!   other back edge, 1,000,000 dispatcher passes, unbounded probe traversal.
//! - `TUXBOX_LOOP_CAP_GRAPHICS` / `TUXBOX_LOOP_CAP_COMPUTE` replace the
//!   65,536 defaults (a positive integer).
use crate::Stage;

const GRAPHICS_DEFAULT: u32 = 65536;
const COMPUTE_DEFAULT: u32 = 65536;
const LEGACY_CAP: u32 = 65536;
const LEGACY_DISPATCH: u32 = 1_000_000;
/// Block passes allowed per guarded round in the block dispatcher, where one
/// guest loop iteration spans several blocks. 16 x 65,536 keeps the compute
/// dispatcher at its previous ~1M passes.
const PASSES_PER_ROUND: u32 = 16;

/// How a back edge is bounded.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum BackEdge {
    /// No group barrier in the body: the per-lane shared budget.
    Lane,
    /// The body synchronizes the group: the group-uniform shared budget.
    Group,
    /// A packed-root strided copy (a per-lane `v_cmpx` copy whose length is
    /// data). It may legitimately outrun the shared budget, so it gets its own
    /// counter at the dispatcher cap.
    Copy,
    /// A loop whose own guest bound is verified (e.g. packed-root poll loops
    /// or bounded wave reductions); a translator cap would truncate it.
    Bounded,
}

/// Whether guards are on (`TUXBOX_LOOP_GUARD` is not `0`).
pub(crate) fn enabled() -> bool {
    enabled_from(std::env::var("TUXBOX_LOOP_GUARD").ok().as_deref())
}

pub(crate) fn enabled_from(value: Option<&str>) -> bool {
    value.map(str::trim) != Some("0")
}

fn is_graphics(stage: Stage) -> bool {
    !matches!(stage, Stage::Compute | Stage::Unknown(_))
}

/// Rounds one budget allows in `stage`.
pub(crate) fn cap(stage: Stage) -> u32 {
    if !enabled() {
        return LEGACY_CAP;
    }
    let name = if is_graphics(stage) { "TUXBOX_LOOP_CAP_GRAPHICS" } else { "TUXBOX_LOOP_CAP_COMPUTE" };
    cap_from(stage, std::env::var(name).ok().as_deref())
}

pub(crate) fn cap_from(stage: Stage, value: Option<&str>) -> u32 {
    let default = if is_graphics(stage) { GRAPHICS_DEFAULT } else { COMPUTE_DEFAULT };
    value.and_then(|v| v.trim().parse::<u32>().ok()).filter(|&v| v > 0).unwrap_or(default)
}

/// Passes the block dispatcher allows in `stage`.
pub(crate) fn dispatch_cap(stage: Stage) -> u32 {
    if !enabled() {
        return LEGACY_DISPATCH;
    }
    cap(stage).saturating_mul(PASSES_PER_ROUND)
}

/// Whether a loop body (emitted HLSL) synchronizes the group: a group barrier,
/// a helper built on one, or a wave intrinsic that wave64-on-wave32 emulation
/// turns into a barrier exchange.
pub(crate) fn group_sync(body: &str, wave64_emulated: bool) -> bool {
    const SYNC: [&str; 4] = ["MemoryBarrierWithGroupSync", "tb_page_", "tb_group_any(", "tb_reduction_read("];
    SYNC.iter().any(|s| body.contains(s)) || (wave64_emulated && (body.contains("Wave") || body.contains("Quad")))
}

/// Classify a skip-flag back edge.
pub(crate) fn classify(body: &str, wave64_emulated: bool, copy: bool, bounded: bool) -> BackEdge {
    if bounded {
        BackEdge::Bounded
    } else if copy {
        BackEdge::Copy
    } else if group_sync(body, wave64_emulated) {
        BackEdge::Group
    } else {
        BackEdge::Lane
    }
}

/// The `&& ...` term appended to a `do { } while (cond ...)` back edge at
/// instruction `i`. `legacy_skip` says whether the previous translator left
/// this back edge unguarded.
pub(crate) fn condition(stage: Stage, kind: BackEdge, i: usize, legacy_skip: bool) -> String {
    if !enabled() {
        return if legacy_skip { String::new() } else { format!(" && ++tb_guard < {LEGACY_CAP}u") };
    }
    match kind {
        BackEdge::Lane => format!(" && ++tb_guard < {}u", cap(stage)),
        BackEdge::Group => format!(" && ++tb_sync_guard < {}u", cap(stage)),
        BackEdge::Copy => format!(" && ++tb_copy_guard{i} < {}u", dispatch_cap(stage)),
        BackEdge::Bounded => String::new(),
    }
}

/// Text that bounds an inline `RayQuery::Proceed()` loop in a fixed HLSL
/// template, which tests `#ifdef TB_LOOP_CAP`. Empty when guards are off.
pub(crate) fn define(stage: Stage) -> String {
    if enabled() { format!("#define TB_LOOP_CAP {}u\n", cap(stage)) } else { String::new() }
}
