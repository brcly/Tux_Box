"""Compile ProjectScarlett's recorded shader requests before launching the title."""
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import os
from itertools import islice
import json
from pathlib import Path
import re
import stat
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic

from . import dxil_store, persistent_dxc
from .inspect import digest
from .prep_progress import ProgramPhase, desktop_progress, report_progress
from .runtime_shaders import (
    MAX_SHADER_BYTES, REQUEST_PATTERNS, UNRESOLVED_INPUTS, UNSUPPLIED_LAUNCH, ShaderRefused, compile_request,
    snapshot_compiler_cache,
)
from .shader_prep import GUEST_TEMP, SOURCE_CACHE
from .shader_diagnostics import normalize_refusal
from .shader_pack import count_programs, program_digest, seed_requests
from .slow_shaders import optimise_slow_shaders
from .scarlett_report import aggregate, refusal_bucket, failure_bucket, expected_at_preparation


def scarlett_requests(executable, cache):
    if executable.name.casefold() != "game_scarlett_master.exe" or not executable.with_name("shaders.rpf").is_file():
        return None
    return cache / "projectscarlett" / digest(executable) / "requests"


PREP_JOBS_LIMIT = 32
# Largest translated compute programs (several MB HLSL at -O0) peak near 1.1 GB
# RSS in DXC; reserve 1.5 GiB per worker when sizing the default pool.
PREP_JOB_MEMORY = 3 << 29
PREP_MANIFEST = ".prep-verified.json"
# What the last complete preparation of a prefix was built for.
PREP_STAMP = ".prep-stamp.json"


def _preparation_inputs(executable, host):
    """The translator, provider and Proton build a preparation's output belongs to.

    A new translator emits new programs and a new provider can ask for others,
    and either leaves the driver to compile them during play, where a cold run
    has run out of memory. A new Proton does the same: vkd3d-proton keeps no
    pipeline cache written by another of its builds. New requests the title
    records are not counted: the runtime translates them, and replaying every
    record again would cost every launch minutes.
    """
    from . import shader_prep

    return {"translator": digest(shader_prep.shader_compiler()),
            "provider": digest(executable.with_name("d3d12_xs.dll")),
            "backend": host.version}


def _stamp_path(host):
    return Path(host.env["WINEPREFIX"]) / SOURCE_CACHE.parent / PREP_STAMP


def driver_cache_bytes(host):
    """How much the graphics driver and vkd3d-proton keep in the prefix's cache."""
    total = 0
    for root, _, files in os.walk(Path(host.env["WINEPREFIX"]) / "shadercache"):
        for name in files:
            try:
                total += os.stat(os.path.join(root, name)).st_size
            except OSError:
                pass
    return total


def needs_preparation(executable, host):
    """Whether a launch should prepare first.

    It should when the prefix was never prepared, was prepared for another
    translator, provider or Proton build, or its driver cache has since lost
    most of what it held (cleared, or dropped by the driver), which takes the
    replayed pipelines with it.
    """
    try:
        saved = json.loads(_stamp_path(host).read_text())
        inputs = _preparation_inputs(executable, host)
        if any(saved.get(key) != value for key, value in inputs.items()):
            return True
        return driver_cache_bytes(host) < saved.get("driver_cache_bytes", 0) // 2
    except (OSError, ValueError, KeyError, AttributeError):
        return True


def record_preparation(executable, host):
    """Remember what this complete preparation was built for, and what it left in the cache."""
    path = _stamp_path(host)
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = {**_preparation_inputs(executable, host), "driver_cache_bytes": driver_cache_bytes(host)}
    path.write_text(json.dumps(stamp, sort_keys=True))


# A replay that spent this long in the driver compiled something.
REPLAY_COMPILE_MS = 60_000
REPLAY_CACHE_GROWTH = 1 << 20


def replay_reached_cache(receipt, before, after):
    """Whether a replay's compiles landed in the prefix's cache.

    A replay that spent minutes in the driver while the prefix's cache stayed the
    same size compiled into a cache the launch doesn't read: today's replays
    went to the driver's default folder that way. A warm replay compiles
    little and adds nothing, which is fine.
    """
    match = re.search(r"\bdriver_ms=(\d+)", receipt or "")
    return not match or int(match[1]) < REPLAY_COMPILE_MS or after - before >= REPLAY_CACHE_GROWTH


def _available_memory():
    try:
        with open("/proc/meminfo", encoding="ascii") as meminfo:
            for line in meminfo:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def prep_jobs(env, report=report_progress):
    """Compiler jobs for launch-time preparation.

    Preparation runs before the game starts, so it can use more of the CPU
    than live compilation (TUXBOX_RUNTIME_SHADER_JOBS). Default to one job
    per available core, at most 32 and at most one per 1.5 GiB of free memory;
    TUXBOX_SHADER_PREP_JOBS chooses 1 to 32.
    """
    try:
        cpus = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cpus = os.cpu_count() or 1
    default = min(PREP_JOBS_LIMIT, cpus)
    memory = _available_memory()
    if memory is not None:
        default = min(default, memory // PREP_JOB_MEMORY)
    default = max(1, default)
    value = env.get("TUXBOX_SHADER_PREP_JOBS")
    if value is None:
        return default
    try:
        jobs = int(value)
        if not 1 <= jobs <= PREP_JOBS_LIMIT:
            raise ValueError
    except ValueError:
        report(None, f"Invalid TUXBOX_SHADER_PREP_JOBS={value!r}; using {default}")
        return default
    return jobs


def seed_from_pack(executable, archive, env):
    """Add every shader in shaders.rpf to the request archive, so preparation
    covers the whole pack and not only the scenes earlier runs reached.
    TUXBOX_SCARLETT_SEED_PACK=0 leaves the archive as the game recorded it."""
    if env.get("TUXBOX_SCARLETT_SEED_PACK") == "0":
        return
    report_progress(None, "Reading ProjectScarlett's shader pack")
    started = monotonic()
    try:
        found, added = seed_requests(executable.with_name("shaders.rpf"), archive,
                                     lambda message: report_progress(None, message))
    except OSError as exc:
        report_progress(None, f"Could not read ProjectScarlett's shader pack: {exc}")
        return
    report_progress(None, f"Shader pack: {found} shaders found, {added} added to preparation "
                    f"in {monotonic() - started:.1f}s.")


def shader_total(executable, remembered, env):
    """Count the programs in shaders.rpf and tell the title's progress panel."""
    pack = executable.with_name("shaders.rpf")
    try:
        total = count_programs(pack, remembered)
    except OSError as exc:
        report_progress(None, f"Could not count the programs in ProjectScarlett's shader pack: {exc}")
        return 0
    if total:
        env["TUXBOX_SHADER_PROGRAMS"] = str(total)
    return total


def announce_programs(executable, host):
    """Give a ProjectScarlett launch, which skips preparation, the shader total."""
    prefix = host.env.get("WINEPREFIX")
    archive = prefix and scarlett_requests(executable, Path(prefix) / SOURCE_CACHE.parent)
    if archive:
        shader_total(executable, archive.parent / "pack-programs.json", host.env)


def request_program(source):
    """The program a request translates; for a linked pair, its producer."""
    path = source / "producer.dxbc" if source.suffix == ".link" else source
    try:
        with path.open("rb") as stream:
            program = program_digest(stream.read(MAX_SHADER_BYTES))
    except OSError:
        program = None
    return program or source.stem[:64]


def bounded_results(executor, compile_one, sources, jobs):
    """Keep at most twice the worker count in flight, including queued jobs."""
    if jobs < 1:
        raise ValueError("at least one preparation worker required")
    remaining = iter(sources)
    pending = {executor.submit(compile_one, source) for source in islice(remaining, jobs * 2)}
    while pending:
        done, pending = wait(pending, return_when=FIRST_COMPLETED)
        # Drop the completed futures as they are consumed; never enqueue an
        # entire title's request archive. Refill only as capacity is freed.
        while done:
            result = done.pop().result()
            for source in islice(remaining, 1):
                pending.add(executor.submit(compile_one, source))
            yield result


def _stat_stamp(info):
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def _path_stamp(path):
    try:
        return _stat_stamp(path.stat())
    except OSError:
        return None


def _load_prep_manifest(cache):
    path = Path(cache) / PREP_MANIFEST
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("v") == 1 and isinstance(data.get("entries"), dict):
            return data["entries"]
    except (OSError, ValueError, UnicodeError):
        pass
    return {}


def _save_prep_manifest(cache, entries):
    cache = Path(cache)
    path = cache / PREP_MANIFEST
    tmp = cache / f".prep-verified.{os.getpid()}.tmp"
    try:
        tmp.write_text(json.dumps({"v": 1, "entries": entries}, separators=(",", ":")), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        tmp.unlink(missing_ok=True)


def _scan_requests(archive):
    requests = []
    stamps = {}
    with os.scandir(archive) as entries:
        for entry in entries:
            stem, suffix = os.path.splitext(entry.name)
            if suffix not in REQUEST_PATTERNS or not re.fullmatch(REQUEST_PATTERNS[suffix], stem):
                continue
            try:
                info = entry.stat()
                is_reg = stat.S_ISREG(info.st_mode)
                size = info.st_size if is_reg else 0
                if is_reg and suffix != ".link":
                    stamps[entry.name] = _stat_stamp(info)
            except OSError:
                size = 0
            # Prepare largest requests first so slow compiles start immediately.
            requests.append((-size, entry.name))
    return [archive / name for _, name in sorted(requests)], stamps


def _fast_verify(sources, req_stamps, cache, manifest, phase, totals, request_counts, refusal_counts, reasons):
    """Skip re-hashing unchanged requests whose output/refusal stamps still match."""
    try:
        with os.scandir(cache) as cache_scan:
            cache_entries = {entry.name: entry for entry in cache_scan}
    except OSError:
        cache_entries = {}
    remaining = []
    fast_verified = 0
    for source in sources:
        name = source.name
        req_stamp = req_stamps.get(name)
        rec = manifest.get(name) if req_stamp is not None else None
        matched = False
        if isinstance(rec, list) and len(rec) >= 5 and rec[0] == req_stamp:
            stem = source.stem
            kind = rec[1]
            if kind == "c" and len(rec) == 5 and isinstance(rec[4], str):
                cso_e = cache_entries.get(stem + ".cso")
                sha_e = cache_entries.get(stem + ".sha256")
                if cso_e is not None and sha_e is not None:
                    try:
                        if _stat_stamp(cso_e.stat()) == rec[2] and _stat_stamp(sha_e.stat()) == rec[3]:
                            phase.count(rec[4], "cached")
                            totals["cached"] += 1
                            request_counts[source.suffix] += 1
                            fast_verified += 1
                            matched = True
                    except OSError:
                        pass
            elif kind == "u" and len(rec) == 7 and isinstance(rec[6], str):
                unsup_e = cache_entries.get(stem + ".unsupported")
                reason_e = cache_entries.get(stem + ".reason")
                if unsup_e is not None:
                    try:
                        unsup_st = _stat_stamp(unsup_e.stat())
                        reason_st = _stat_stamp(reason_e.stat()) if reason_e is not None else None
                        if unsup_st == rec[2] and reason_st == rec[3]:
                            phase.count(rec[6], "unsupported")
                            totals["unsupported"] += 1
                            request_counts[source.suffix] += 1
                            refusal_counts[rec[4]] += 1
                            if rec[5] is not None:
                                reasons[rec[5]] += 1
                            fast_verified += 1
                            matched = True
                    except OSError:
                        pass
        if not matched:
            remaining.append(source)
    return remaining, fast_verified


def prepare_scarlett(executable, host):
    if (host.env.get("TUXBOX_RUNTIME_SHADERS") == "0"
            or not executable.with_name("d3d12_xs.dll").is_file()):
        return False
    cache_root = Path(host.env["WINEPREFIX"]) / SOURCE_CACHE.parent
    archive = scarlett_requests(executable, cache_root)
    if archive is None:
        return False
    total = shader_total(executable, archive.parent / "pack-programs.json", host.env)
    seed_from_pack(executable, archive, host.env)
    sources, req_stamps = _scan_requests(archive) if archive.is_dir() else ([], {})
    if not sources:
        report_progress(None, "ProjectScarlett shader preparation will start after the game records its first shader requests.")
        return True

    started = monotonic()
    reused_before = dxil_store.reused["dxil"]
    totals = Counter()
    reasons = Counter()
    refusal_counts, failure_counts, request_counts = Counter(), Counter(), Counter()
    # Use the runtime toolchain and cache so the guest can load both translations
    # and deterministic refusals directly, including requests with a pipeline root.
    env = {"TUXBOX_SHADER_PREP_UI": "1", **host.env}
    jobs = prep_jobs(host.env)
    # The live session picks the same helper, so it finds the cache filled here.
    helper = persistent_dxc.session_helper(host.env, lambda message: report_progress(None, message))
    with desktop_progress("ProjectScarlett", env) as progress, TemporaryDirectory(prefix="tuxbox-prep-") as tmp, \
            persistent_dxc.staged(helper, tmp, jobs, lambda message: report_progress(None, message)) as persistent:
        report_progress(progress, "Preparing ProjectScarlett shaders")
        pinned = {"dxc_helper": persistent.helper} if persistent is not None else {}
        tools, cache = snapshot_compiler_cache(Path(tmp) / "xshader", cache_root, **pinned)
        options = {"persistent": persistent} if persistent is not None else {}
        phase = ProgramPhase(progress, "ProjectScarlett", len(sources), total)

        use_manifest = cache is not None and host.env.get("TUXBOX_SHADER_PREP_VERIFY") != "1"
        manifest = _load_prep_manifest(cache) if use_manifest else {}
        manifest_dirty = False
        remaining = sources
        fast_verified = 0
        if use_manifest and manifest:
            remaining, fast_verified = _fast_verify(
                sources, req_stamps, cache, manifest, phase,
                totals, request_counts, refusal_counts, reasons,
            )
            if fast_verified:
                phase.update(fast_verified, totals["compiled"],
                             unsupported=totals["unsupported"], failed=totals["failed"])

        def compile_one(source):
            program = request_program(source)
            return (source, program, *translate(source))

        def translate(source):
            try:
                compiled = compile_request(source, source.stem, tools, cache, None, **options)
                return ("compiled" if compiled else "cached"), None, None, source.suffix, None
            except ShaderRefused as exc:
                return "unsupported", None, refusal_bucket(exc), source.suffix, normalize_refusal(str(exc)) if exc.reason_known else None
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                return "failed", f"{source.name}: {exc}", failure_bucket(exc), source.suffix, None

        if remaining:
            workers = ThreadPoolExecutor(max_workers=jobs)
            try:
                for completed, result in enumerate(bounded_results(workers, compile_one, remaining, jobs), fast_verified + 1):
                    source, program, category, error, bucket, suffix, reason = result
                    phase.count(program, category)
                    totals[category] += 1
                    request_counts[suffix] += 1
                    if category == "unsupported":
                        refusal_counts[bucket] += 1
                    elif category == "failed":
                        failure_counts[bucket] += 1
                    if reason is not None:
                        reasons[reason] += 1
                    if use_manifest and source.name in req_stamps:
                        req_stamp = req_stamps[source.name]
                        stem = source.stem
                        if category in ("cached", "compiled"):
                            cso_st = _path_stamp(cache / (stem + ".cso"))
                            sha_st = _path_stamp(cache / (stem + ".sha256"))
                            if cso_st is not None and sha_st is not None:
                                manifest[source.name] = [req_stamp, "c", cso_st, sha_st, program]
                                manifest_dirty = True
                        elif category == "unsupported":
                            unsup_st = _path_stamp(cache / (stem + ".unsupported"))
                            reason_st = _path_stamp(cache / (stem + ".reason"))
                            if unsup_st is not None:
                                manifest[source.name] = [req_stamp, "u", unsup_st, reason_st, bucket, reason, program]
                                manifest_dirty = True
                    if error and totals["failed"] <= 3:
                        report_progress(progress, f"ProjectScarlett shader preparation: {error}", completed, len(sources))
                    phase.update(completed, totals["compiled"],
                                 unsupported=totals["unsupported"], failed=totals["failed"])
            finally:
                workers.shutdown(cancel_futures=True)

        if use_manifest and manifest_dirty:
            _save_prep_manifest(cache, manifest)

        elapsed = monotonic() - started
        unsupported = totals["unsupported"]
        report_progress(None, f"ProjectScarlett: {phase.summary()}")
        report_progress(progress, f"ProjectScarlett shader preparation took {elapsed:.1f}s. Requests: "
                        f"{totals['compiled']} compiled, {totals['cached']} cached, "
                        f"{totals['unsupported']} unsupported, {totals['failed']} failed.", 1, 1)
        if UNSUPPLIED_LAUNCH:
            report_progress(None, f"ProjectScarlett: {len(UNSUPPLIED_LAUNCH)} programs translated now read a launch "
                            "register nothing supplies (see each translation's header).")
        reused = dxil_store.reused["dxil"] - reused_before
        if reused:
            report_progress(None, f"ProjectScarlett DXIL reused for {reused} of the compiled shaders "
                            "(unchanged since an earlier translator).")
        unresolved = len(UNRESOLVED_INPUTS)
        if unresolved:
            report_progress(None, f"ProjectScarlett: {unresolved} programs translated now read an input they never receive.")
        receipt = aggregate(totals, refusal_counts, failure_counts, request_counts)
        report_progress(None, "ProjectScarlett preparation aggregate: " +
                        json.dumps(receipt, sort_keys=True, separators=(",", ":")))
        optimise_slow_shaders(sources, tools, cache, host.env, jobs, progress, persistent=persistent)
        # Pipelines the last runs recorded are built now. Without a folder of its
        # own the provider writes them to the guest's temp directory, so that is
        # where preparation looks unless TUXBOX_PIPELINE_RECIPES says otherwise.
        recorded = host.env.get("TUXBOX_PIPELINE_RECIPES")
        complete = True
        if not recorded:
            prefix = host.env.get("WINEPREFIX")
            if prefix:
                recorded = str(Path(prefix) / GUEST_TEMP / "tuxbox_pipeline_recipes")
        if recorded and Path(recorded).is_dir():
            from .pipeline_prep import warm_recorded_pipelines
            cached = driver_cache_bytes(host)
            warmed = warm_recorded_pipelines(host, Path(recorded), progress, executable)
            if warmed and not replay_reached_cache(warmed, cached, driver_cache_bytes(host)):
                report_progress(None, "ProjectScarlett pipelines were compiled, but the prefix's driver cache did "
                                "not grow: the compiles went to a cache this launch doesn't read.")
                complete = False
            elif warmed:
                report_progress(None, f"ProjectScarlett pipelines: {warmed}")
            else:
                # Not stamped, so the next launch tries the replay again.
                complete = False
    if unsupported:
        unknown = refusal_counts['cached_reason_unavailable']
        expected = {bucket: count for bucket, count in refusal_counts.items()
                    if expected_at_preparation(bucket)}
        actionable_total = totals['unsupported'] - unknown - sum(expected.values())
        actionable_reasons = {reason: count for reason, count in reasons.items()
                              if not expected_at_preparation(refusal_bucket(ShaderRefused(reason, cached=False)))}
        expected_total = sum(expected.values())
        header = f"ProjectScarlett shader refusals: {actionable_total} actionable"
        if expected_total:
            header += (f", {expected_total} expected at pipeline creation ("
                       + ", ".join(f"{bucket}={count}" for bucket, count in sorted(expected.items()))
                       + ")")
        header += ", "
        report_progress(None, header + f"{unknown} cached before reasons were kept.")
        for reason, count in sorted(actionable_reasons.items(), key=lambda item: (-item[1], item[0]))[:10]:
            report_progress(None, f"  {count} x {reason}")
    if complete:
        try:
            record_preparation(executable, host)
        except (OSError, ValueError) as exc:
            report_progress(None, f"ProjectScarlett preparation stamp not saved: {exc}")
    return True
