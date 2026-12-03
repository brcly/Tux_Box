"""Give programs that were compiled without optimisation a longer compile.

A program whose optimised compile passes its limit (`COMPUTE_TIMEOUT` for cs_6_6,
15 s for the other profiles) is compiled at -O0, and a marker sends it there
every time after. The limit is wall time, so a busy machine marks programs that
need only seconds. Their -O0 DXIL is up to twice the size and then costs
vkd3d-proton and the driver far more at every cold launch. Every profile is
revisited: in one ProjectScarlett store 201 mesh, 200 pixel, 12 vertex and 4
compute programs were marked.

After preparation, which no game waits for, each marked program gets the same
optimised compile with a longer limit. The result replaces the -O0 output in the
runtime cache and the DXIL store and the marker. Until then nothing changes: a
compile that fails or is interrupted leaves the output in use as it was.
"""
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic

from .dxil_store import IDENTITY_FILE, DxilStore
from .prep_progress import report_progress
from .runtime_shaders import STAGE_IDS, ShaderRefused, cache_snapshot, compile_lock, compile_request
from .shader_prep import ToolFailure

TARGET = "cs_6_6"
# Requests whose output a compile replaces: single programs, compute
# translations for a host profile and linked vertex-pixel pairs.
SOURCES = (".dxbc", ".wave32", ".f64", ".wave32f64", ".link")


def stage_of(target):
    """The DXIL stage id a target's output carries."""
    return STAGE_IDS[target.split("_", 1)[0]]


def marked_targets(store):
    """The profiles with slow or optimised markers in `store`, compute's first.

    A request whose optimised compile timed out without the lifetime markers has
    a second marker (`<target>.unmarked`); it names the same compile.
    """
    found = set()
    for kind in ("slow", "optimised"):
        for path in store.root.glob(f"*.{kind}"):
            target = path.name.removesuffix(f".{kind}").rsplit(".", 1)[-1]
            if target.split("_", 1)[0] in STAGE_IDS and target.split("_", 1)[0] != "lib":
                found.add(target)
    return sorted(found, key=lambda target: (target != TARGET, target))
# Seconds for one program, and for starting new ones.
PROGRAM_SECONDS = 600
TOTAL_SECONDS = 1800
# One ProjectScarlett program took 3.4 GB; the others stayed below 1.3 GB.
BYTES_PER_COMPILE = 4 << 30


def seconds_setting(env, name, default, report):
    """A whole number of seconds from the environment; 0 turns the step off."""
    value = env.get(name)
    if value is None:
        return default
    if value.isascii() and value.isdigit():
        return int(value)
    report(f"Invalid {name}={value!r}; using {default}")
    return default


def available_memory():
    try:
        match = re.search(r"^MemAvailable:\s+(\d+) kB", Path("/proc/meminfo").read_text(), re.MULTILINE)
    except OSError:
        return None
    return int(match[1]) * 1024 if match else None


def compile_jobs(jobs, memory):
    """Compiles at once: preparation's jobs, as far as free memory allows."""
    return 1 if memory is None else max(1, min(jobs, memory // BYTES_PER_COMPILE))


def current_digest(cache, key, target=TARGET):
    data = cache_snapshot(cache / f"{key}.cso", cache / f"{key}.sha256", {stage_of(target)})
    return None if data is None else hashlib.sha256(data).hexdigest()


def mark_shared_outputs(sources, cache, store, shared, target=TARGET):
    """Mark requests that reused a marked program's output for the same HLSL."""
    for source in sources:
        if source.suffix in SOURCES and not store.is_slow(source.stem, target):
            try:
                checksum = (cache / f"{source.stem}.sha256").read_text()
            except (OSError, ValueError):
                continue
            if checksum in shared:
                store.mark_slow(source.stem, target)


def pending_requests(sources, cache, store, limit, targets=(TARGET,)):
    """The marked (request, target) pairs to compile again, the largest output first.

    A request whose last attempt had at least `limit` seconds waits for a longer
    one. One this cache has no output of that target for, or already has a long
    compile's, is left alone.
    """
    def look(target):
        marked = store.slow_requests(target)
        for source in sources:
            key = source.stem
            if key not in marked or source.suffix not in SOURCES:
                continue
            tried = store.slow_limit(key, target)
            present = current_digest(cache, key, target)
            if present is not None and (tried is None or tried < limit) \
                    and present not in store.optimised(key, target):
                yield (cache / f"{key}.cso").stat().st_size, source, present, target

    found = []
    for target in targets:
        here = list(look(target))
        if here:
            mark_shared_outputs(sources, cache, store, {present for _, _, present, _ in here}, target)
            here = list(look(target))
        found += here
    found.sort(key=lambda item: (-item[0], item[1].name, item[3]))
    return [(source, target) for _, source, _, target in found]


def finished_compile(work, private, seeded, key, target=TARGET):
    """(DXIL, content key) of the compile that just ended."""
    data = cache_snapshot(work / f"{key}.cso", work / f"{key}.sha256", {stage_of(target)})
    if data is None:
        raise ValueError("the compile left no verified output")
    found = {path.stem: path for path in private.root.glob("*.cso")}
    # A new entry, or the seeded one the translation matched.
    content = next((name for name in found if name not in seeded), None) or next(
        (name for name, path in found.items() if path.read_bytes() == data), None)
    if content is None:
        raise ValueError("the compile left no stored output")
    return data, content


def publish(work, cache, store, key, data, content, target=TARGET):
    """Put a finished compile in place of the output in use."""
    with compile_lock(store.root, content):
        store.save(content, data)
    with compile_lock(cache, key):
        # A reader between the two sees a mismatch and waits for this lock.
        os.replace(work / f"{key}.cso", cache / f"{key}.cso")
        os.replace(work / f"{key}.sha256", cache / f"{key}.sha256")
    store.mark_optimised(key, target, hashlib.sha256(data).hexdigest(), content)


def optimise(source, tools, cache, store, limit, persistent=None, target=TARGET):
    """"optimised", "slow" when it ran out of time, or "failed"."""
    key = source.stem
    with TemporaryDirectory(dir=cache) as temp:
        # A cache and store of its own: no marker or earlier output to reuse, and
        # no lock held for minutes that another launcher could wait on.
        work = Path(temp) / "runtime" / "cache"
        work.mkdir(parents=True)
        shutil.copyfile(cache / IDENTITY_FILE, work / IDENTITY_FILE)
        private = DxilStore.for_cache(work)
        # Another translator build's cache may have had this program's long compile.
        for checksum, content in store.optimised(key, target).items():
            staged = private.root / f"{content}.cso"
            if store.fetch(content, staged, accept=lambda data: hashlib.sha256(data).hexdigest() == checksum):
                staged.with_suffix(".sha256").write_text(checksum)
        seeded = {path.stem for path in private.root.glob("*.cso")}
        try:
            options = {"persistent": persistent} if persistent is not None else {}
            compile_request(source, key, tools, work, None, optimise_for=limit, expected_target=target, **options)
            publish(work, cache, store, key, *finished_compile(work, private, seeded, key, target), target)
        except subprocess.TimeoutExpired as expired:
            # Translation and validation have short limits of their own.
            if expired.timeout != limit:
                return "failed"
            store.mark_slow(key, target, limit)
            return "slow"
        except (ToolFailure, ShaderRefused) as error:
            # The same tools refuse it again, unless one was killed.
            if getattr(error, "returncode", 1) > 0:
                store.mark_slow(key, target, limit)
            return "failed"
        except (OSError, ValueError, subprocess.SubprocessError):
            return "failed"
    return "optimised"


@contextmanager
def only_launcher(store):
    """Whether no other launcher is optimising this store's programs."""
    import fcntl

    with (store.root / "optimise.lock").open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True


def optimise_slow_shaders(sources, tools, cache, env, jobs, progress=None, *, persistent=None):
    """Compile marked programs again. Returns {outcome: count}."""
    def report(message):
        report_progress(None, message)

    limit = seconds_setting(env, "TUXBOX_OPTIMISE_SECONDS", PROGRAM_SECONDS, report)
    total = seconds_setting(env, "TUXBOX_OPTIMISE_TOTAL_SECONDS", TOTAL_SECONDS, report)
    store = DxilStore.for_cache(cache) if cache is not None and limit and total else None
    targets = marked_targets(store) if store is not None else []
    if not targets:
        return Counter()
    with only_launcher(store) as alone:
        if not alone:
            report("Another launcher is optimising slow compute shaders.")
            return Counter()
        waiting = pending_requests(sources, cache, store, limit, targets)
        if not waiting:
            return Counter()
        return optimise_all(waiting, tools, cache, store, limit, total,
                            compile_jobs(jobs, available_memory()), progress, persistent)


def optimise_all(waiting, tools, cache, store, limit, total, workers, progress, persistent):
    outcomes = Counter()
    started = monotonic()

    def tick():
        done = outcomes.total()
        spent = monotonic() - started
        left = spent / done * (len(waiting) - done) if done else total
        left = max(0, min(left, total - spent))
        report_progress(progress, f"Optimising slow shaders · {done}/{len(waiting)} · "
                        f"{'about' if done else 'at most'} {max(1, round(left / 60))} min left", done, len(waiting))

    tick()
    remaining = iter(waiting)
    running = set()

    def refill():
        while len(running) < workers and monotonic() - started < total:
            source = next(remaining, None)
            if source is None:
                return
            source, target = source
            running.add(pool.submit(optimise, source, tools, cache, store, limit, persistent, target))

    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        refill()
        while running:
            finished, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in finished:
                running.remove(future)
                outcomes[future.result()] += 1
            tick()
            refill()
    finally:
        pool.shutdown(cancel_futures=True)
    later = len(waiting) - outcomes.total()
    report_progress(progress, f"Slow shaders: {outcomes['optimised']} optimised, {outcomes['slow']} still too "
                    f"slow for {limit}s, {outcomes['failed']} failed, {later} left for the next preparation.", 1, 1)
    return outcomes
