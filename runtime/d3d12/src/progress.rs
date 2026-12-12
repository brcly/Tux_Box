//! Counts of shader translation and pipeline building, shown by the on-screen
//! progress panel.
//!
//! A shader is a program, counted once however many requests it takes: one for
//! each root signature it is bound with, each linked consumer and each host
//! variant. It is compiled when any of them is, and unsupported only when none
//! are. A pipeline is counted once per creation call from the title; that call
//! includes any translation wait and the driver's own compile.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{LazyLock, Mutex};
use std::time::Instant;

static START: LazyLock<Instant> = LazyLock::new(Instant::now);
static SHADERS: LazyLock<Mutex<Shaders>> = LazyLock::new(Default::default);
static IN_FLIGHT: AtomicU32 = AtomicU32::new(0);
static BUILDING: AtomicU32 = AtomicU32::new(0);
static BUILT: AtomicU32 = AtomicU32::new(0);
static FAILED: AtomicU32 = AtomicU32::new(0);
static STAND_INS: AtomicU32 = AtomicU32::new(0);
/// Milliseconds after `START` of the last change, plus one (zero means none yet).
static LAST_CHANGE: AtomicU64 = AtomicU64::new(0);

/// What happened to one shader request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Shader {
    /// Translated while the title waited.
    Translated,
    /// Served from an earlier translation.
    Cached,
    Unsupported,
    TimedOut,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ShaderCounts {
    pub translated: u32,
    pub cached: u32,
    pub unsupported: u32,
    pub timed_out: u32,
}

impl ShaderCounts {
    /// Programs the title received in compiled form.
    pub(crate) fn compiled(&self) -> u32 {
        self.translated + self.cached
    }

    fn slot(&mut self, shader: Shader) -> &mut u32 {
        match shader {
            Shader::Translated => &mut self.translated,
            Shader::Cached => &mut self.cached,
            Shader::Unsupported => &mut self.unsupported,
            Shader::TimedOut => &mut self.timed_out,
        }
    }
}

impl Shader {
    /// Which result stands when a program's requests differ.
    fn rank(self) -> u8 {
        match self {
            Self::TimedOut => 0,
            Self::Unsupported => 1,
            Self::Translated | Self::Cached => 2,
        }
    }
}

/// The programs seen so far.
#[derive(Default)]
struct Shaders {
    /// The program each source file holds, both as hex digests. The same
    /// program arrives in many files, which differ in their appended roots.
    sources: HashMap<String, String>,
    seen: HashMap<String, Shader>,
    counts: ShaderCounts,
}

impl Shaders {
    /// Count the result of one request. A request key begins with the digest
    /// of its source file. Returns whether anything changed.
    fn record(&mut self, key: &str, shader: Shader) -> bool {
        let source = key.get(..64).unwrap_or(key);
        let program = self.sources.get(source).map_or(source, String::as_str);
        match self.seen.get_mut(program) {
            None => {
                self.seen.insert(program.to_owned(), shader);
            }
            Some(held) if shader.rank() > held.rank() => {
                *self.counts.slot(*held) -= 1;
                *held = shader;
            }
            Some(_) => return false,
        }
        *self.counts.slot(shader) += 1;
        true
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Snapshot {
    /// Translations the title is waiting on.
    pub in_flight: u32,
    pub shaders: ShaderCounts,
    /// Programs in the title's shader pack, or zero when the launcher gave none.
    pub total: u32,
    /// Pipeline creation calls running now.
    pub building: u32,
    pub built: u32,
    pub failed: u32,
    /// Empty pipelines handed out for shaders that could not be translated.
    pub stand_ins: u32,
    /// Compute pipeline compiles the driver is running, including those that
    /// carry on after the title was given a stand-in (`background`).
    pub compiling: u32,
    /// Compiles waiting for a large-compile slot (`compile_gate`).
    pub queued: u32,
    /// The longest-running compile: its program's hash prefix and seconds.
    pub longest: Option<(u32, u32)>,
    /// Milliseconds since anything last changed, or `None` before any activity.
    pub idle_ms: Option<u64>,
}

impl Snapshot {
    pub(crate) fn working(&self) -> bool {
        self.in_flight > 0 || self.building > 0 || self.compiling > 0 || self.queued > 0
    }
}

fn now_ms() -> u64 {
    u64::try_from(START.elapsed().as_millis()).unwrap_or(u64::MAX)
}

fn touch() {
    LAST_CHANGE.store(now_ms() + 1, Relaxed);
}

pub(crate) fn record(key: &str, shader: Shader) {
    let changed = SHADERS.lock().unwrap_or_else(|e| e.into_inner()).record(key, shader);
    if changed {
        touch();
    }
}

/// Whether the program in source file `source` is known.
pub(crate) fn identified(source: &str) -> bool {
    SHADERS.lock().unwrap_or_else(|e| e.into_inner()).sources.contains_key(source)
}

/// Note that source file `source` holds `program`.
pub(crate) fn identify(source: &str, program: String) {
    SHADERS.lock().unwrap_or_else(|e| e.into_inner()).sources.insert(source.to_owned(), program);
}

/// `TUXBOX_SHADER_PROGRAMS`: how many programs the title's shader pack holds.
fn total() -> u32 {
    static TOTAL: LazyLock<u32> =
        LazyLock::new(|| parse_total(std::env::var("TUXBOX_SHADER_PROGRAMS").ok().as_deref()));
    *TOTAL
}

fn parse_total(value: Option<&str>) -> u32 {
    value.and_then(|text| text.trim().parse().ok()).unwrap_or(0)
}

/// One translation the title is waiting on. Dropping it ends the wait.
pub(crate) struct Waiting(());

pub(crate) fn waiting() -> Waiting {
    IN_FLIGHT.fetch_add(1, Relaxed);
    touch();
    Waiting(())
}

impl Drop for Waiting {
    fn drop(&mut self) {
        IN_FLIGHT.fetch_sub(1, Relaxed);
        touch();
    }
}

/// One pipeline creation call. Dropping it without `finish` counts nothing.
pub(crate) struct Building(Option<bool>);

pub(crate) fn building() -> Building {
    BUILDING.fetch_add(1, Relaxed);
    touch();
    Building(None)
}

impl Building {
    pub(crate) fn finish(mut self, succeeded: bool) {
        self.0 = Some(succeeded);
    }
}

impl Drop for Building {
    fn drop(&mut self) {
        BUILDING.fetch_sub(1, Relaxed);
        match self.0 {
            Some(true) => BUILT.fetch_add(1, Relaxed),
            Some(false) => FAILED.fetch_add(1, Relaxed),
            None => 0,
        };
        touch();
    }
}

pub(crate) fn stand_in() {
    STAND_INS.fetch_add(1, Relaxed);
    touch();
}

/// One compute pipeline compile, from the request until the driver is done.
struct Job {
    id: u64,
    program: Option<u32>,
    queued: bool,
    since: Instant,
}

static JOBS: Mutex<Vec<Job>> = Mutex::new(Vec::new());

fn jobs() -> std::sync::MutexGuard<'static, Vec<Job>> {
    JOBS.lock().unwrap_or_else(|e| e.into_inner())
}

/// A compute pipeline compile shown on the panels until it is dropped. The
/// title may already be drawing with a stand-in while it runs, so a run that
/// still has these has not seen the pipelines it will end up with.
pub(crate) struct Background(u64);

/// Count a compile of the pipeline `label` names ("CS 158f5f4c ...").
pub(crate) fn background(label: &str) -> Background {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let id = NEXT.fetch_add(1, Relaxed);
    jobs().push(Job { id, program: program_hash(label), queued: false, since: Instant::now() });
    touch();
    Background(id)
}

impl Background {
    fn set(&self, queued: bool) {
        if let Some(job) = jobs().iter_mut().find(|job| job.id == self.0) {
            job.queued = queued;
            job.since = Instant::now();
        }
        touch();
    }

    /// Waiting for a large-compile slot.
    pub(crate) fn queued(&self) {
        self.set(true);
    }

    /// In the driver from now on.
    pub(crate) fn compiling(&self) {
        self.set(false);
    }
}

impl Drop for Background {
    fn drop(&mut self) {
        jobs().retain(|job| job.id != self.0);
        touch();
    }
}

/// The program hash prefix in a pipeline label: "CS 158f5f4c request=..." gives 0x158f5f4c.
pub(crate) fn program_hash(label: &str) -> Option<u32> {
    let word = label.split_whitespace().nth(1)?;
    (word.len() == 8).then(|| u32::from_str_radix(word, 16).ok()).flatten()
}

pub(crate) fn snapshot() -> Snapshot {
    let last = LAST_CHANGE.load(Relaxed);
    let (compiling, queued, longest) = {
        let jobs = jobs();
        let compiling = jobs.iter().filter(|job| !job.queued);
        let longest = compiling
            .clone()
            .min_by_key(|job| job.since)
            .map(|job| (job.program.unwrap_or(0), u32::try_from(job.since.elapsed().as_secs()).unwrap_or(u32::MAX)));
        (
            u32::try_from(compiling.count()).unwrap_or(u32::MAX),
            u32::try_from(jobs.iter().filter(|job| job.queued).count()).unwrap_or(u32::MAX),
            longest,
        )
    };
    Snapshot {
        in_flight: IN_FLIGHT.load(Relaxed),
        shaders: SHADERS.lock().unwrap_or_else(|e| e.into_inner()).counts,
        total: total(),
        building: BUILDING.load(Relaxed),
        built: BUILT.load(Relaxed),
        failed: FAILED.load(Relaxed),
        stand_ins: STAND_INS.load(Relaxed),
        compiling,
        queued,
        longest,
        idle_ms: (last != 0).then(|| now_ms().saturating_sub(last - 1)),
    }
}

/// How long nothing may change before a busy stretch of translating and
/// compiling counts as over. Compiles during loading come seconds apart.
pub(crate) const SETTLE_MS: u64 = 5_000;
static SETTLED: AtomicBool = AtomicBool::new(true);
static BUSY_SINCE: AtomicU64 = AtomicU64::new(0);

/// Whether the settled state changes: `Some(false)` when work starts after a
/// settled stretch, `Some(true)` once busy work has been quiet for `SETTLE_MS`.
fn activity_change(settled: bool, snapshot: &Snapshot) -> Option<bool> {
    if settled {
        snapshot.working().then_some(false)
    } else {
        (!snapshot.working() && snapshot.idle_ms.is_some_and(|ms| ms >= SETTLE_MS)).then_some(true)
    }
}

fn activity_line(settled: bool, snapshot: &Snapshot, busy_ms: u64) -> String {
    if !settled {
        return "pipeline compiles busy".to_owned();
    }
    format!(
        "pipeline compiles settled after {:.1} s busy: built {}, failed {}, stand-ins {}",
        busy_ms as f64 / 1000.0,
        snapshot.built,
        snapshot.failed,
        snapshot.stand_ins
    )
}

/// Log when translating and compiling start and when they settle, so a run
/// can wait for loading's compiles before driving the title. Call once a frame.
pub(crate) fn note_activity() {
    let snapshot = snapshot();
    let settled = SETTLED.load(Relaxed);
    let Some(now) = activity_change(settled, &snapshot) else { return };
    SETTLED.store(now, Relaxed);
    let busy_ms = if now {
        now_ms().saturating_sub(BUSY_SINCE.load(Relaxed))
    } else {
        BUSY_SINCE.store(now_ms(), Relaxed);
        0
    };
    crate::diagnostics::log(&activity_line(now, &snapshot, busy_ms));
}

/// `TUXBOX_PROGRESS_OVERLAY`: unset or `auto` shows the panel while shaders are
/// being translated or pipelines built and briefly afterwards, `always` keeps
/// it on, `0` or `off` hides it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Auto,
    Always,
    Off,
}

impl Mode {
    pub(crate) fn parse(value: Option<&str>) -> Self {
        match value.map(str::trim) {
            Some("0" | "off" | "false" | "no") => Self::Off,
            Some("always" | "on" | "1") => Self::Always,
            _ => Self::Auto,
        }
    }

    pub(crate) fn from_env() -> Self {
        Self::parse(std::env::var("TUXBOX_PROGRESS_OVERLAY").ok().as_deref())
    }
}

/// How long the panel stays up after the last change.
pub(crate) const LINGER_MS: u64 = 4000;

pub(crate) fn visible(mode: Mode, snapshot: &Snapshot) -> bool {
    match mode {
        Mode::Off => false,
        Mode::Always => true,
        Mode::Auto => snapshot.working() || snapshot.idle_ms.is_some_and(|idle| idle < LINGER_MS),
    }
}

/// Digits in groups of three: 12345 becomes "12,345".
pub(crate) fn grouped(n: u32) -> String {
    let digits = n.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (index, digit) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index).is_multiple_of(3) {
            out.push(',');
        }
        out.push(digit);
    }
    out
}

/// The panel's lines of text in English.
#[cfg(test)]
pub(crate) fn lines(snapshot: &Snapshot) -> [String; 5] {
    lines_for(snapshot, crate::present::overlay::Locale::En)
}

/// The panel's lines of text in `locale`.
pub(crate) fn lines_for(snapshot: &Snapshot, locale: crate::present::overlay::Locale) -> [String; 5] {
    let l = locale.labels();
    let mut state = Vec::new();
    if snapshot.in_flight > 0 {
        state.push(format!("{} {}", l.translating, grouped(snapshot.in_flight)));
    }
    if snapshot.building > 0 {
        state.push(format!("{} {}", l.building, grouped(snapshot.building)));
    }
    if state.is_empty() {
        state.push(l.idle.to_string());
    }
    let shaders = snapshot.shaders;
    let mut problems = format!("{} {}", grouped(shaders.unsupported), l.unsupported);
    if shaders.timed_out > 0 {
        problems.push_str(&format!("  |  {} {}", grouped(shaders.timed_out), l.timed_out));
    }
    let compiled = shaders.compiled();
    let shader_line = match snapshot.total {
        0 => {
            format!("{} {}  ({} {})", grouped(compiled), l.shaders_compiled, grouped(shaders.translated), l.new_suffix,)
        }
        total => format!(
            "{} / {} shaders ({} {})",
            grouped(compiled),
            grouped(total),
            grouped(shaders.translated),
            l.new_suffix,
        ),
    };
    [
        format!("TuxBox  |  {}", state.join(", ")),
        shader_line,
        problems,
        format!(
            "{} {} | {} {} | {} {}",
            l.pipelines,
            grouped(snapshot.built),
            l.failed,
            grouped(snapshot.failed),
            l.empty,
            grouped(snapshot.stand_ins),
        ),
        compiles_for(snapshot, locale).unwrap_or_else(|| l.no_compiles_pending.to_string()),
    ]
}

/// "compiling 1 + 24 queued | CS 158f5f4c 45s", or `None` with nothing pending.
pub(crate) fn compiles_for(snapshot: &Snapshot, locale: crate::present::overlay::Locale) -> Option<String> {
    if snapshot.compiling == 0 && snapshot.queued == 0 {
        return None;
    }
    let l = locale.labels();
    let mut text = format!("{} {}", l.compiling, grouped(snapshot.compiling));
    if snapshot.queued > 0 {
        text.push_str(&format!(" + {} {}", grouped(snapshot.queued), l.queued));
    }
    if let Some((program, seconds)) = snapshot.longest {
        match program {
            0 => text.push_str(&format!(" | {} {seconds}s", l.longest)),
            program => text.push_str(&format!(" | CS {program:08x} {seconds}s")),
        }
    }
    Some(text)
}

#[cfg(test)]
#[path = "tests/progress.rs"]
mod tests;
