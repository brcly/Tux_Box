//! Submit unprofiled console shaders to the running launcher's compiler.
use super::{Stage, read_portable_file, source_digest};
use crate::progress::{self, Shader};
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, OnceLock, RwLock};

mod request_locks;
use request_locks::RequestLocks;
use std::time::{Duration, Instant};

fn session() -> Option<&'static PathBuf> {
    static SESSION: OnceLock<Option<PathBuf>> = OnceLock::new();
    SESSION
        .get_or_init(|| {
            let name = std::env::var("TUXBOX_SHADER_SESSION").ok()?;
            if !name.starts_with("run-") || !name.bytes().all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_'))
            {
                return None;
            }
            Some(std::env::temp_dir().join("tuxbox_shader_cache").join(name))
        })
        .as_ref()
}

/// The names in a directory, listed once and then extended by this process.
///
/// Wine matches names without regard to case. Opening an absent one therefore
/// reads the whole directory to look for another spelling of it, and the cache
/// holds tens of thousands of files. A name the host added after the listing
/// only costs a request, which the host answers from its cache.
struct Names(OnceLock<Mutex<HashSet<String>>>);

impl Names {
    const fn new() -> Self {
        Self(OnceLock::new())
    }

    fn of(&self, directory: &Path) -> MutexGuard<'_, HashSet<String>> {
        self.0
            .get_or_init(|| {
                let entries = fs::read_dir(directory).into_iter().flatten().flatten();
                let names = entries.filter_map(|entry| entry.file_name().into_string().ok());
                Mutex::new(names.collect())
            })
            .lock()
            .unwrap_or_else(|error| error.into_inner())
    }
}

/// Files of the compiler's cache.
static CACHED: Names = Names::new();
/// Replies published in this session.
static REPLIES: Names = Names::new();

fn read_digest(path: &Path) -> Option<[u8; 64]> {
    let mut file = fs::File::open(path).ok()?;
    if file.metadata().ok()?.len() != 64 {
        return None;
    }
    let mut digest = [0; 64];
    file.read_exact(&mut digest).ok()?;
    Some(digest)
}

fn compiler_cache(session: &Path) -> Option<&'static PathBuf> {
    // The worker can publish the fingerprint after the first pipeline arrives.
    // Remember a successful binding for this process and retry an early miss.
    static CACHE: OnceLock<PathBuf> = OnceLock::new();
    if let Some(cache) = CACHE.get() {
        Some(cache)
    } else {
        let id = read_digest(&session.join("compiler-id"))?;
        if !id.iter().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(c)) {
            return None;
        }
        let directory = session.parent()?.join("runtime").join(str::from_utf8(&id).ok()?);
        Some(CACHE.get_or_init(|| directory))
    }
}

fn cached_translation(cache: &Path, key: &str, stage: Stage) -> Option<Vec<u8>> {
    if !CACHED.of(cache).contains(&format!("{key}.sha256")) {
        return None;
    }
    let file = cache.join(format!("{key}.cso"));
    let expected = read_digest(&file.with_extension("sha256"))?;
    let bytes = read_portable_file(&file, stage)?;
    // Host writers replace both files atomically, but can publish between
    // these two reads. Validate exactly what the pipeline will consume.
    (source_digest(&bytes)?.as_bytes() == expected).then_some(bytes)
}

/// The translator's recorded reason for refusing `key`, when it refused it.
pub(super) fn refusal_reason(key: &str) -> Option<String> {
    let cache = compiler_cache(session()?)?;
    if !CACHED.of(cache).contains(&format!("{key}.unsupported")) {
        return None;
    }
    fs::read_to_string(cache.join(format!("{key}.reason"))).ok()
}

const MAX_RUNTIME_SHADERS: usize = 16_384;
const MAX_RUNTIME_BYTES: usize = 512 * 1024 * 1024;
const MAX_RUNTIME_ENTRY_BYTES: usize = 16 * 1024 * 1024;
const MAX_REFUSALS: usize = 32_768;

enum RuntimeHit {
    Translation(Arc<Vec<u8>>),
    Refused,
}

struct RuntimeCache {
    translations: HashMap<Stage, HashMap<Arc<str>, Arc<Vec<u8>>>>,
    insertion_order: VecDeque<(Stage, Arc<str>)>,
    total_bytes: usize,
    refusals: HashSet<Arc<str>>,
    refusal_order: VecDeque<Arc<str>>,
    max_shaders: usize,
    max_bytes: usize,
    max_entry_bytes: usize,
    max_refusals: usize,
}

impl Default for RuntimeCache {
    fn default() -> Self {
        Self::with_limits(MAX_RUNTIME_SHADERS, MAX_RUNTIME_BYTES, MAX_RUNTIME_ENTRY_BYTES, MAX_REFUSALS)
    }
}

impl RuntimeCache {
    fn with_limits(max_shaders: usize, max_bytes: usize, max_entry_bytes: usize, max_refusals: usize) -> Self {
        Self {
            translations: HashMap::new(),
            insertion_order: VecDeque::new(),
            total_bytes: 0,
            refusals: HashSet::new(),
            refusal_order: VecDeque::new(),
            max_shaders,
            max_bytes,
            max_entry_bytes,
            max_refusals,
        }
    }

    fn lookup(&self, stage: Stage, key: &str) -> Option<RuntimeHit> {
        if let Some(bytes) = self.translations.get(&stage).and_then(|entries| entries.get(key)) {
            return Some(RuntimeHit::Translation(Arc::clone(bytes)));
        }
        self.refusals.contains(key).then_some(RuntimeHit::Refused)
    }

    fn remember_translation(&mut self, stage: Stage, key: &str, bytes: Vec<u8>) {
        let capacity = bytes.capacity();
        if capacity > self.max_entry_bytes || self.max_shaders == 0 || capacity > self.max_bytes {
            return;
        }
        if self.translations.get(&stage).is_some_and(|entries| entries.contains_key(key)) {
            return;
        }
        while self.insertion_order.len() >= self.max_shaders || self.total_bytes + capacity > self.max_bytes {
            let Some((old_stage, oldest)) = self.insertion_order.pop_front() else {
                break;
            };
            if let Some(removed) = self.translations.get_mut(&old_stage).and_then(|entries| entries.remove(&oldest)) {
                self.total_bytes -= removed.capacity();
            }
        }
        self.total_bytes += capacity;
        let key: Arc<str> = Arc::from(key);
        self.insertion_order.push_back((stage, Arc::clone(&key)));
        self.translations.entry(stage).or_default().insert(key, Arc::new(bytes));
    }

    fn remember_refusal(&mut self, key: &str) {
        if self.max_refusals == 0 || self.refusals.contains(key) {
            return;
        }
        if self.refusals.len() >= self.max_refusals
            && let Some(oldest) = self.refusal_order.pop_front()
        {
            self.refusals.remove(&oldest);
        }
        let key = Arc::<str>::from(key);
        self.refusal_order.push_back(Arc::clone(&key));
        self.refusals.insert(key);
    }
}

fn runtime_cache() -> &'static RwLock<RuntimeCache> {
    static CACHE: OnceLock<RwLock<RuntimeCache>> = OnceLock::new();
    CACHE.get_or_init(|| RwLock::new(RuntimeCache::default()))
}

fn runtime_lookup(stage: Stage, key: &str) -> Option<RuntimeHit> {
    runtime_cache().read().unwrap_or_else(|e| e.into_inner()).lookup(stage, key)
}

fn remember_translation(stage: Stage, key: &str, bytes: Vec<u8>) {
    runtime_cache().write().unwrap_or_else(|e| e.into_inner()).remember_translation(stage, key, bytes);
}

fn remember_refusal(key: &str) {
    runtime_cache().write().unwrap_or_else(|e| e.into_inner()).remember_refusal(key);
}

fn publish_translation(pending: &Path, result: &Path, bytes: &[u8]) -> bool {
    if fs::write(pending, bytes).and_then(|()| fs::rename(pending, result)).is_ok() {
        return true;
    }
    let _ = fs::remove_file(pending);
    false
}

fn cached_refusal(cache: &Path, key: &str) -> bool {
    if !CACHED.of(cache).contains(&format!("{key}.unsupported")) {
        return false;
    }
    let Ok(file) = fs::File::open(cache.join(format!("{key}.unsupported"))) else {
        return false;
    };
    // Source, linked pixel order, and stencil variants all use different full keys.
    let mut marker = Vec::with_capacity(key.len());
    if file.take(key.len() as u64 + 1).read_to_end(&mut marker).is_err() || marker != key.as_bytes() {
        return false;
    }
    static HITS: AtomicUsize = AtomicUsize::new(0);
    let hits = HITS.fetch_add(1, Ordering::Relaxed) + 1;
    if hits.is_power_of_two() {
        crate::diagnostics::log_once(&std::sync::Once::new(), || {
            format!("shader cache skipped {hits} requests with known unsupported translations")
        });
    }
    true
}

pub(super) fn on_demand(shader: &[u8], source: &str, stage: Stage) -> Option<Vec<u8>> {
    keyed(shader, source, "dxbc", stage)
}

/// The translation of `shader` under `key`, asked for as a request of kind `extension`.
pub(super) fn keyed(shader: &[u8], key: &str, extension: &str, stage: Stage) -> Option<Vec<u8>> {
    request(key, stage, extension, |pending, requests| {
        fs::write(pending, shader)?;
        fs::rename(pending, requests.join(format!("{key}.{extension}")))
    })
}

pub(crate) fn stencil(shader: &[u8], source: &str, slot: u32) -> Option<Vec<u8>> {
    let key = format!("{source}_rt{slot}");
    request(&key, Stage::Pixel, "stencil", |pending, requests| {
        fs::write(pending, shader)?;
        fs::rename(pending, requests.join(format!("{key}.stencil")))
    })
}

pub(super) fn linked(
    producer: (&str, &[u8]),
    pixel: (&str, &[u8]),
    pixel_dxil: &[u8],
    stage: Stage,
) -> Option<Vec<u8>> {
    let order = super::source_digest(pixel_dxil)?;
    let key = format!("{}_{}_{order}", producer.0, pixel.0);
    request(&key, stage, "link", |pending, requests| {
        fs::create_dir(pending)?;
        let publish = || {
            fs::write(pending.join("producer.dxbc"), producer.1)?;
            fs::write(pending.join("pixel.dxbc"), pixel.1)?;
            fs::write(pending.join("pixel.cso"), pixel_dxil)?;
            fs::rename(pending, requests.join(format!("{key}.link")))
        };
        let result = publish();
        if result.is_err() {
            let _ = fs::remove_dir_all(pending);
        }
        result
    })
}

fn request(
    key: &str,
    stage: Stage,
    extension: &str,
    submit: impl FnOnce(&Path, &Path) -> io::Result<()>,
) -> Option<Vec<u8>> {
    match runtime_lookup(stage, key) {
        Some(RuntimeHit::Translation(bytes)) => {
            progress::record(key, Shader::Cached);
            return Some((*bytes).clone());
        }
        Some(RuntimeHit::Refused) => {
            progress::record(key, Shader::Unsupported);
            return None;
        }
        None => {}
    }
    let dir = session()?;
    let name = format!("{key}.cso");
    let result = dir.join(&name);
    let reply = || {
        let known = REPLIES.of(dir).contains(&name);
        if known { read_portable_file(&result, stage) } else { None }
    };
    if let Some(bytes) = reply() {
        remember_translation(stage, key, bytes.clone());
        progress::record(key, Shader::Cached);
        return Some(bytes);
    }
    // The title thread waits here for the translation (and for any request
    // ahead of it on the same digest).
    let _pause = crate::title_watchdog::pause();
    // Serialize the exact digest, not a hash bucket. Unrelated programs
    // must not wait behind a slow translation (or its 90-second timeout).
    static LOCKS: LazyLock<RequestLocks> = LazyLock::new(RequestLocks::default);
    let lock = LOCKS.for_key(key);
    let _guard = lock.lock().unwrap_or_else(|error| error.into_inner());
    match runtime_lookup(stage, key) {
        Some(RuntimeHit::Translation(bytes)) => {
            progress::record(key, Shader::Cached);
            return Some((*bytes).clone());
        }
        Some(RuntimeHit::Refused) => {
            progress::record(key, Shader::Unsupported);
            return None;
        }
        None => {}
    }
    if let Some(bytes) = reply() {
        remember_translation(stage, key, bytes.clone());
        progress::record(key, Shader::Cached);
        return Some(bytes);
    }
    let failed = dir.join(format!("{key}.failed"));
    let pending = dir.join(format!("{key}.{}.tmp", std::process::id()));
    if let Some(cache) = compiler_cache(dir) {
        if let Some(bytes) = cached_translation(cache, key, stage) {
            if publish_translation(&pending, &result, &bytes) {
                REPLIES.of(dir).insert(name);
            }
            remember_translation(stage, key, bytes.clone());
            progress::record(key, Shader::Cached);
            return Some(bytes);
        }
        if cached_refusal(cache, key) {
            remember_refusal(key);
            progress::record(key, Shader::Unsupported);
            return None;
        }
    }
    let requests = dir.join("requests");
    let published = requests.join(format!("{key}.{extension}"));
    // A timed-out caller does not own the source anymore. Rejoin the
    // outstanding request rather than replace it while the host is reading
    // or about to remove it. The host publishes failure before removing the
    // source; only a new publication may clear that old failure.
    if !published.exists() {
        // A successful worker may have completed between the first read
        // and the existence check. Avoid compiling that request twice.
        if let Some(bytes) = read_portable_file(&result, stage) {
            REPLIES.of(dir).insert(name);
            remember_translation(stage, key, bytes.clone());
            progress::record(key, Shader::Translated);
            return Some(bytes);
        }
        let _ = fs::remove_file(&failed);
        if let Err(err) = submit(&pending, &requests)
            && err.kind() != io::ErrorKind::AlreadyExists
        {
            return None;
        }
    }
    // The title is now waiting on the host worker; the progress panel counts it.
    let _waiting = progress::waiting();
    let mut checked = Instant::now();
    let reply = await_reply(Duration::from_secs(90), std::thread::sleep, || {
        if !reply_is_due(&published, checked.elapsed()) {
            return None;
        }
        checked = Instant::now();
        if let Some(bytes) = read_portable_file(&result, stage) {
            return Some(Some(bytes));
        }
        failed.exists().then_some(None)
    });
    match reply {
        Some(Some(bytes)) => {
            REPLIES.of(dir).insert(name);
            remember_translation(stage, key, bytes.clone());
            progress::record(key, Shader::Translated);
            Some(bytes)
        }
        Some(None) => {
            // The host records a refusal in its cache before it reports the failure.
            if let Some(cache) = compiler_cache(dir) {
                CACHED.of(cache).insert(format!("{key}.unsupported"));
            }
            remember_refusal(key);
            progress::record(key, Shader::Unsupported);
            None
        }
        None => {
            progress::record(key, Shader::TimedOut);
            None
        }
    }
}

/// The longest pause between two looks for the host's reply.
const SLOWEST_LOOK: Duration = Duration::from_millis(25);
/// How often the reply is looked for while the request is still outstanding.
const UNPROMPTED_LOOK: Duration = Duration::from_millis(250);

/// Whether to look for the reply now.
///
/// The host publishes the reply, or the failure, before it removes the request.
/// Asking for the request is cheap: it exists, in a directory that holds only
/// the outstanding ones. Asking for an absent reply is not, because Wine then
/// reads the whole session directory for another spelling of the name: about
/// 4 ms at 12,000 replies and 13 ms at 40,000. The reply is still looked for now
/// and then, in case a request is not removed.
fn reply_is_due(request: &Path, since_last: Duration) -> bool {
    since_last >= UNPROMPTED_LOOK || !request.exists()
}

/// The pause before the next look, having waited this long: an eighth of the
/// wait, so a reply is seen soon after it is ready whether that takes 2 ms or
/// 2 s, between 1 ms and `SLOWEST_LOOK`.
fn pause_after(waited: Duration) -> Duration {
    (waited / 8).clamp(Duration::from_millis(1), SLOWEST_LOOK)
}

/// Look for the host's reply until it arrives or `limit` passes.
///
/// The host answers a shader it has compiled before in a few milliseconds, and
/// a title that creates its shaders one at a time waits for each answer.
fn await_reply<T>(limit: Duration, mut pause: impl FnMut(Duration), mut look: impl FnMut() -> Option<T>) -> Option<T> {
    let start = Instant::now();
    loop {
        if let Some(reply) = look() {
            return Some(reply);
        }
        let waited = start.elapsed();
        if waited >= limit {
            return None;
        }
        pause(pause_after(waited));
    }
}

#[cfg(test)]
#[path = "../../tests/device/shader_cache/compile.rs"]
mod tests;
