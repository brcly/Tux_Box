"""Warm Frosty's profiled compute pipelines through the title's D3D12 provider."""
import copy
import hashlib
import json
import os
import re
import shutil
import struct
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from .inspect import digest
from .prep_progress import report_progress
from .shader_prep import ROOT, SOURCE_CACHE


HELPER = ROOT / "tools/pipeline-prep"
# What the build reads to decide the helper is current, and where it leaves it.
HELPER_SOURCES = (ROOT / "Cargo.toml", ROOT / "Cargo.lock", ROOT / ".cargo/config.toml")
HELPER_BUILD = ROOT / "build/pipeline-prep"


def helper_digest():
    """A digest of everything the pipeline helper is built from."""
    inputs = [*HELPER_SOURCES, HELPER / "Cargo.toml", *sorted((HELPER / "src").rglob("*.rs"))]
    return hashlib.sha256("".join(digest(path) for path in inputs).encode("ascii")).hexdigest()
COMPUTE_PIPELINES = {("global", 379), ("global", 2227), ("global", 3333), ("global", 2696), ("global", 856),
                     ("material", 37635), ("material", 15458)}
# These pipeline keys occur in the title's v1.0 cache on the TuxBox provider.
CHASE_COMPUTE_PIPELINES = {("global", index) for index in (1825, 2653, 2696, 3385, 3444, 3725)}


def winpath(path):
    return "Z:" + str(path.resolve()).replace("/", "\\")


def device_key(env):
    # vkd3d checks adapter, driver and shader interface compatibility before reuse.
    # Without a device fingerprint, ask vkd3d to check again at the next launch.
    try:
        result = subprocess.run(["vulkaninfo", "--summary"], env=env, capture_output=True,
                                text=True, errors="replace", timeout=6, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    fields = ("driverVersion", "driverInfo", "deviceUUID", "driverUUID")
    values = [line.strip() for line in result.stdout.splitlines() if line.strip().startswith(fields)]
    return values if any(line.startswith("deviceUUID") for line in values) else None


def archives(executable, env):
    directory = env.get("VKD3D_SHADER_CACHE_PATH")
    if directory:
        # Linux Proton also accepts Unix absolute paths. Other spellings still
        # work in the helper; we simply cannot verify them for an early skip.
        if not Path(directory).is_absolute():
            return []
        base = Path(directory) / f"vkd3d-proton.{executable.name}.cache"
    else:
        base = executable.parent / "vkd3d-proton.cache"
    return [base, base.with_suffix(".cache.write")]


def driver_cache_directories(env):
    # On drivers that store only shader identifiers in vkd3d's archive, clearing
    # the separate driver cache should also trigger preparation on the next boot.
    base = Path(env.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    nvidia = Path(env.get("__GL_SHADER_DISK_CACHE_PATH") or base / "nvidia")
    mesa = Path(env.get("MESA_SHADER_CACHE_DIR") or base)
    result = {}
    for path in (nvidia / "GLCache", mesa / "mesa_shader_cache", mesa / "mesa_shader_cache_db"):
        try:
            stat = path.stat()
        except FileNotFoundError:
            continue
        result[str(path)] = [stat.st_dev, stat.st_ino]
    return result


def archive_files(paths):
    entries = []
    for path in paths:
        try:
            with path.open("rb") as stream:
                stat = os.fstat(stream.fileno())
                header = stream.read(48)
        except FileNotFoundError:
            continue
        if len(header) == 48 and header.startswith(b"VKS") and stat.st_size > 48:
            entries.append([stat.st_dev, stat.st_ino, header.hex(), stat.st_size])
    return entries


def still_cached(current, recorded):
    return any(now[:3] == old[:3] and now[3] >= old[3]
               for now in current for old in recorded
               if isinstance(old, list) and len(old) == 4 and isinstance(old[3], int))


def helper_binary(work, filename, source_id):
    """The pipeline helper under the name vkd3d keys a cache directory by.

    The build produces one binary; a title needs it under its own executable's
    name, so it is copied rather than linked here. Linking would put cargo and
    the Windows linker on a player's machine for preparation to work.
    """
    built = HELPER_BUILD / "pipeline-prep.exe"
    recorded = HELPER_BUILD / "source"
    try:
        current = recorded.read_text(encoding="ascii").strip() == helper_digest()
    except OSError:
        current = False
    if not built.is_file() or not current:
        raise ValueError("the pipeline helper is not built for these sources: run python build.py all")
    # The separate helper directory keeps the retail image untouched.
    output = work / source_id / filename
    if not output.is_file():
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=work) as temp:
            staging = Path(temp) / filename
            shutil.copyfile(built, staging)
            os.replace(staging, output)
    return output


def prepare_pipelines(executable, host, plan, cache, progress=None, *, standalone=False):
    import fcntl

    if host.env.get("VKD3D_SHADER_CACHE_PATH") == "0":
        return
    indices = CHASE_COMPUTE_PIPELINES if standalone else COMPUTE_PIPELINES
    records = [r for r in plan["shaders"] if (r["archive"], r["entry"]) in indices]
    if len(records) != len(indices):
        raise ValueError("Missing Frosty chase pipeline profile")
    key = "dxbc_sha256" if standalone else "cache_key"
    shaders = {r["entry"]: cache / (r[key] + ".cso") for r in records}
    work = cache.parent / "tuxbox-pipelines"
    work.mkdir(parents=True, exist_ok=True)
    with (work / "prepare.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = work / "pipelines.json"
        try:
            saved = json.loads(state.read_text())
        except (OSError, ValueError, UnicodeError):
            saved = {}
        env = host.env.copy()
        # vulkaninfo and the helper below open the driver cache the title uses.
        from .host import keep_nvidia_shader_cache
        keep_nvidia_shader_cache(env)
        if standalone or env.get("TUXBOX_REFERENCE_CBV") == "1":
            from .console_cbv import configure_console_cbv
            configure_console_cbv(host.backend, env, executable, lambda message: print(message, file=sys.stderr))
        gpu = device_key(env)
        inputs = [ROOT / "Cargo.toml", ROOT / "Cargo.lock", ROOT / ".cargo/config.toml",
                  HELPER / "Cargo.toml", *sorted((HELPER / "src").rglob("*.rs"))]
        source = hashlib.sha256("".join(digest(path) for path in inputs).encode("ascii")).hexdigest()
        paths = archives(executable, env)
        settings = {k: v for k, v in env.items() if k.startswith(("VK_", "VKD3D_", "DXVK_", "__GL_", "MESA_", "DRI_"))
                    or k in ("XDG_CACHE_HOME", "PROTONPATH", "STEAM_COMPAT_SHADER_PATH")}
        provider = digest(executable.with_name(plan["provider"])) if standalone else plan["provider_sha256"]
        identity = dict(driver=gpu, proton=host.version, provider=provider,
                        executable=plan["executable_sha256"], helper=source, settings=settings,
                        dxil=[digest(path) for path in shaders.values()])
        if (gpu and isinstance(saved, dict) and identity == saved.get("identity")
                and driver_cache_directories(env) == saved.get("driver_cache_dirs")
                and isinstance(saved.get("archives"), list)
                and still_cached(archive_files(paths), saved["archives"])):
            report_progress(progress, f"Frosty compute pipelines ready: {len(records)} cached.",
                            len(records), len(records))
            return
        message = f"Preparing {len(records)} Frosty compute pipelines on this GPU…"
        report_progress(progress, message, 0, len(records))
        helper = helper_binary(work, executable.name, source)
        with TemporaryDirectory(dir=work) as temp:
            stage = Path(temp)
            report = stage / "compiled.txt"
            args = [winpath(executable.parent), winpath(report)]
            if standalone:
                args.append("--tuxbox")
            args.extend(winpath(path) for path in shaders.values())
            # Keep the actual title's Proton log for the actual title.
            env.pop("PROTON_LOG", None)
            env["WINEDEBUG"] = "-all"
            process = subprocess.run([*host.command, str(helper), *args], cwd=executable.parent, env=env)
            if process.returncode:
                detail = report.read_text(errors="replace").strip() if report.exists() else "no GPU result"
                raise ValueError(f"Pipeline preparation exited with {process.returncode}: {detail}")
            by_key = {key: float(ms) for key, ms in (row.split() for row in report.read_text().splitlines())}
            if set(by_key) != {path.stem for path in shaders.values()}:
                raise ValueError("GPU preparation did not finish all profiled Frosty pipelines")
            timings = {entry: by_key[path.stem] for entry, path in shaders.items()}
            files = archive_files(paths)
            # The write archive may be renamed to the main archive at next startup.
            # Prefer its identity when this run appended new pipelines there.
            result = dict(identity=identity, archives=files[-1:], pipeline_ms=timings,
                          driver_cache_dirs=driver_cache_directories(env))
            pending = stage / "finished.json"
            pending.write_text(json.dumps(result, indent=2) + "\n")
            os.replace(pending, state)
        report_progress(progress, f"Frosty compute pipelines ready: {len(records)} created.",
                        len(records), len(records))


def cache_root(prefix):
    """The runtime cache this launch is writing, or None.

    The DXIL store hangs off the fingerprint directory of the translator in use,
    not off the cache root: `DxilStore.for_cache` reads `dxil-identity` there and
    shares one store between every translator that compiled with the same tools.
    """
    if not prefix:
        return None
    from .runtime_shaders import runtime_caches

    runtime = Path(prefix) / SOURCE_CACHE.parent / "runtime"
    if not runtime.is_dir():
        return None
    folders = runtime_caches(runtime)
    return folders[0] if folders else None


def warm_recorded_pipelines(host, directory, progress=None, executable=None):
    """Create the pipelines a run recorded, so the driver compiles them now.

    A record keeps the title's bytecode and the root signature the title supplied,
    so it outlives a translator rebuild; `_current_translations` turns those into
    the DXIL this translator emits, which is what the pipeline cache is keyed by.
    The replay guest now rebuilds compute and graphics pipelines alike.
    `executable` is the title about to run: vkd3d-proton names its pipeline
    cache after the executable, so the replay runs as a copy under that name and
    the entries it creates are the ones this launch will read. Returns the replay
    guest's receipt, or None when there is nothing to do.
    """
    from .host import configure_nvidia_shader_cache, configure_pipeline_cache

    replay = ROOT / "build/d3d12-smoke/d3d12-pso-replay.exe"
    if not replay.is_file():
        return None
    env = dict(host.env)
    prefix = env.get("WINEPREFIX")
    if prefix:
        configure_pipeline_cache(env, Path(prefix))
        # The driver's own compiles go where the launch will look for them. Left
        # to itself, NVIDIA's driver wrote them to its default folder, which the
        # launch never reads and which it drops past a small size.
        configure_nvidia_shader_cache(env)
    if executable is not None:
        # The launch adds these before it starts the title (`host.py`). They decide
        # how vkd3d-proton binds constant buffers and, through the layer, which
        # descriptor model it uses, so every pipeline's SPIR-V. Without them the
        # replay filled cache entries the title never read, and its large compute
        # pipelines compiled again in the game, past the stand-in deadline.
        from .console_cbv import configure_console_cbv
        configure_console_cbv(getattr(host, "backend", None), env, Path(executable), lambda message: None)
    # Staged beside the records rather than in the system temporary directory: a
    # prefix's records run to hundreds of megabytes, and /tmp can be a tmpfs with
    # a fraction of the room.
    with TemporaryDirectory(prefix=".pso-records-", dir=Path(directory).parent) as scratch:
        from .scarlett_prep import prep_jobs

        staged, rebuilt, reused, kept, dropped = _current_translations(
            Path(directory), Path(scratch), cache_root(prefix), prep_jobs(env, report_progress))
        if rebuilt or reused or kept or dropped:
            report_progress(progress, "Pipeline records: "
                            f"{rebuilt} built for this translator, {reused} reused from the shader cache, "
                            f"{kept} replayed as recorded (this build's translation), "
                            f"{dropped} dropped.", 1, 1)
        env["TUXBOX_PIPELINE_RECIPES"] = str(staged)
        own = copy.copy(host)
        own.env = env
        # vkd3d-proton appends the executable's name to its cache path, so a
        # helper called d3d12-pso-replay.exe fills a cache file no launch reads.
        # The copy costs nothing and takes the name of the title about to run.
        guest = replay
        if executable is not None:
            guest = Path(scratch) / Path(executable).name
            shutil.copyfile(replay, guest)
        report = Path(directory).parent / "pso-replay.json"
        said = Path(scratch) / "replay.log"
        # A file, not a pipe: the wineserver a guest starts keeps a pipe open, so
        # reading one would wait for output that has already been written.
        try:
            # A replay after a translator change runs to tens of thousands of
            # records, and one hour cut it off part way; a record that hangs the
            # driver is what this guards against, so the limit is generous.
            limit = int(env.get("TUXBOX_REPLAY_TIMEOUT", "") or 4 * 3600)
            # The guest writes how many records it has replayed, so the window
            # shows the replay moving through its records instead of standing still.
            counts = Path(scratch) / "replay-progress.txt"
            env["TUXBOX_REPLAY_PROGRESS"] = str(counts)
            result = _run_reporting(lambda: own.run(guest, ["--report", str(report)], timeout=limit, output=said),
                                    counts, progress)
        except (OSError, subprocess.SubprocessError) as exc:
            report_progress(progress, f"Pipeline warming failed: {exc}", 1, 1)
            return None
    lines = [line.strip() for line in (result.stdout or "").decode("utf-8", "replace").splitlines() if line.strip()]
    # Wine prints its own banner among the guest's lines, in either order, so the
    # receipt is the line that names the guest rather than the last one written.
    said = next((line for line in reversed(lines) if line.startswith("d3d12-pso-replay")), "")
    if result.returncode:
        report_progress(progress, f"Pipeline warming failed ({result.returncode}): "
                        f"{said or (lines[-1] if lines else '')}", 1, 1)
        return None
    if not said:
        # The guest writes the same receipt to its report, and Proton's wrapper
        # does not always pass the child's stdout through to us.
        try:
            said = next((line.strip() for line in report.read_text().splitlines()
                         if line.startswith("d3d12-pso-replay")), "")
        except OSError:
            said = ""
    return said


PROGRESS_SECONDS = 1


def _run_reporting(run, counts, progress):
    """Call `run` while showing the replay's progress, and return its result."""
    import threading

    outcome = {}

    def target():
        try:
            outcome["result"] = run()
        except BaseException as exc:  # handed to the caller below
            outcome["error"] = exc

    worker = threading.Thread(target=target, name="pipeline-replay", daemon=True)
    worker.start()
    shown = None
    while True:
        finished = not worker.is_alive()
        try:
            done, total, failed = (int(word) for word in counts.read_text().split()[:3])
        except (OSError, ValueError):
            done = None
        if done is not None and (done, total) != shown:
            shown = (done, total)
            report_progress(progress, f"Building recorded pipelines: {done:,} of {total:,} ({failed:,} could not "
                            "be built)", done, total)
        if finished:
            break
        worker.join(PROGRESS_SECONDS)
    if "error" in outcome:
        raise outcome["error"]
    return outcome["result"]


def _recipe_fields(record):
    """The recipe as a mapping of field name to the rest of its line."""
    fields = {}
    for line in (record / "recipe.txt").read_text(encoding="ascii").splitlines():
        name, _, rest = line.partition(" ")
        fields.setdefault(name, []).append(rest.strip())
    return fields


def _recipe_key(record):
    """The shader-cache key the provider compiled `record` with, if it wrote one.

    A host that runs the program differently asks for it under a suffixed key,
    such as `<hash>_w32` from a 32-lane card (`runtime_shaders.HOST_REQUESTS`).
    """
    from .runtime_shaders import HOST_REQUESTS

    suffixes = "|".join(re.escape(suffix) for suffix, _ in HOST_REQUESTS.values())
    for line in (record / "recipe.txt").read_text(encoding="ascii").splitlines():
        name, _, value = line.partition(" ")
        if name == "key" and re.fullmatch(rf"[a-f0-9]{{64}}(?:{suffixes})?", value.strip()):
            return value.strip()
    return None


def _host_flags(key):
    """The translator flags of the host that asked for `key`, as a launch passes them."""
    from .runtime_shaders import HOST_REQUESTS

    # The longest suffix first: `_w32_f64` also ends in `_f64`.
    for suffix, flags in sorted(HOST_REQUESTS.values(), key=lambda entry: -len(entry[0])):
        if key and key.endswith(suffix):
            return list(flags)
    return []


def _replayable(record):
    """Whether anything can be replayed from this record.

    A compute record needs the title's bytecode, which preparation translates.
    A graphics record needs the recorder to have replaced its stream's addresses,
    and either the title's bytecode or the translation written beside it. Decided
    before copying: a prefix can hold thousands of records nothing can use, and
    copying each one first is what filled the disk.
    """
    if (record / "guest.bin").is_file():
        return True
    fields = _recipe_fields(record)
    if fields.get("replayable") != ["1"]:
        return False
    if fields.get("title") == ["1"]:
        return True
    return bool(fields.get("translated"))


def _stage_roots(record, staged):
    """Copy the root signatures a record names beside the staged copy.

    A graphics record can name its root as `../roots/<digest>.bin`, relative to
    the folder the provider wrote. The replay reads it from the staged folder, so
    the roots it names have to travel with the records.
    """
    for line in (record / "recipe.txt").read_text(encoding="ascii").splitlines():
        name, _, rest = line.partition(" ")
        if name != "root":
            continue
        source = (record / rest.split()[0]).resolve()
        # A root inside the record (`root.bin`) is copied with it; one named
        # `../roots/<digest>.bin` is shared and has to be brought along.
        if not source.is_file() or source.parent == record.resolve():
            continue
        target = staged / "roots" / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.is_file():
            shutil.copyfile(source, target)


def _recorded_translation(record, target):
    """Put the translation the record was written with back in place.

    A graphics record keeps its stage files as the title's bytecode and the
    translator's output beside them. Preparation overwrites the stage files when
    it can rebuild them; when it cannot, the recorded output is what the build
    that wrote the record compiled, which is what a launch of that build uses.
    """
    fields = _recipe_fields(record)
    recorded = fields.get("translated", [])
    if not recorded:
        return False
    for declaration in recorded:
        stage, file = declaration.split()[:2]
        source = record / file
        if not source.is_file():
            return False
    for declaration in recorded:
        stage, file = declaration.split()[:2]
        shutil.copyfile(record / file, target / f"{stage.lower()}.bin")
    return True


# Size and alignment of each pipeline-state subobject's payload on x64
# (D3D12_PIPELINE_STATE_SUBOBJECT_TYPE 0 to 29; 23 is unused).
_SUBOBJECTS = {
    0: (8, 8), 1: (16, 8), 2: (16, 8), 3: (16, 8), 4: (16, 8), 5: (16, 8), 6: (16, 8),
    7: (40, 8), 8: (328, 4), 9: (4, 4), 10: (44, 4), 11: (52, 4), 12: (16, 8), 13: (4, 4),
    14: (4, 4), 15: (36, 4), 16: (4, 4), 17: (8, 4), 18: (4, 4), 19: (16, 8), 20: (4, 4),
    21: (56, 4), 22: (24, 8), 24: (16, 8), 25: (16, 8), 26: (60, 4), 27: (44, 4), 28: (44, 4),
    29: (16, 8),
}
# Subobjects holding a D3D12_SHADER_BYTECODE: VS, PS, DS, HS, GS, CS, AS and MS.
_SHADER_STAGES = {1, 2, 3, 4, 5, 6, 24, 25}


def _unpatched_stage(record):
    """Whether a graphics record's stream names shader code the replay would not replace.

    The replay writes a fresh address into each stage its recipe lists. A stage
    the recipe leaves out keeps the address it had in the process that recorded
    it: the provider appends a geometry stage to screen-rectangle streams, and
    records written before it recorded that stage hold the old address. vkd3d-
    proton reads through it and crashed the replay on the first such record.
    """
    try:
        data = (record / "stream.bin").read_bytes()
    except OSError:
        return False
    patched = set()
    for declaration in _recipe_fields(record).get("stage", []):
        words = declaration.split()
        if len(words) >= 2 and words[1].isdigit():
            patched.add(int(words[1]))
    at = 0
    while at + 4 <= len(data):
        kind = struct.unpack_from("<I", data, at)[0]
        if kind not in _SUBOBJECTS:
            # A stream this walk cannot follow is left to the replay as before.
            return False
        size, align = _SUBOBJECTS[kind]
        payload = at + (4 if align == 4 else 8)
        if kind in _SHADER_STAGES and payload + 16 <= len(data):
            address, length = struct.unpack_from("<QQ", data, payload)
            if address and length and payload not in patched:
                return True
        at = (payload + size + 7) & ~7
    return False


def _recorded_console_code(record):
    """Whether a graphics record was written by a launch whose translation failed.

    That launch passed the title's console code to the driver, and the record
    kept it as its translation. Such a record fills no cache entry a launch looks
    up, and replaying it, even with its stages translated again, crashed
    vkd3d-proton and took every record after it down with the replay.
    """
    from .runtime_shaders import container_stage, portable_stage

    for declaration in _recipe_fields(record).get("translated", []):
        source = record / declaration.split()[1]
        if source.is_file():
            code = source.read_bytes()
            if container_stage(code, portable=False) is not None and portable_stage(code) is None:
                return True
    return False


def _rebuild_graphics(record, target, work, index, xshader, dxc, dxv, store=None):
    """Translate each stage of a graphics record again, with this translator.

    The record keeps the title's bytecode and the root the pipeline used, which
    is what a launch translates against. Where the runtime grafted something a
    command-line translation cannot reproduce (a stencil variant, the screen
    rectangle's generated geometry, a linked pixel program), the rebuilt bytes
    differ from the launch's, and the replay then fills a cache entry nothing
    asks for. A stage that cannot be translated at all leaves the record unable
    to fill any entry, so it is dropped instead: returning False does that.
    A stage whose HLSL the store already holds DXIL for skips DXC, as a launch
    does; "reused" is returned when every stage did.
    """
    from . import runtime_shaders

    fields = _recipe_fields(record)
    rooted = set(fields.get("rooted", [""])[0].split())
    root = record / "root.bin"
    compiled = False
    for declaration in fields.get("stage", []):
        parts = declaration.split()
        name, file = parts[0], parts[2]
        source = record / file
        hlsl, profile = work / f"{index}-{name.lower()}.hlsl", work / f"{index}-{name.lower()}.profile"
        command = [str(xshader), str(source)]
        if root.is_file() and name in rooted:
            command += ["--root", str(root)]
        if name == "MS" and fields.get("linked") == ["MS PS"]:
            # The recorder emits the pixel stage first. Link against the
            # bytecode just built for that consumer and its own embedded root.
            command += ["--link-pixel", str(record / "ps.bin"), "--pixel-order", str(target / "ps.bin")]
        done = subprocess.run([*command, "--hlsl-out", str(hlsl), "--profile-out", str(profile)],
                              capture_output=True, timeout=300)
        if done.returncode or not profile.is_file():
            return False
        target_profile = profile.read_text().strip()
        stage = target_profile.split("_", 1)[0]
        if stage not in runtime_shaders.STAGE_IDS:
            return False
        output = work / f"{index}-{name.lower()}.cso"
        output.unlink(missing_ok=True)
        stage_id = runtime_shaders.STAGE_IDS[stage]
        content = store.key_file(hlsl, target_profile) if store else None
        data = (store.fetch(content, output, accept=lambda blob: runtime_shaders.portable_stage(blob) == stage_id)
                if store else None)
        if data is None:
            try:
                data = runtime_shaders.compile_dxil(dxc, dxv, target_profile, hlsl, output, None, None, stage_id)
            except (OSError, ValueError, subprocess.SubprocessError):
                output.unlink(missing_ok=True)
                return False
            if store:
                store.save(content, data)
            compiled = True
        (target / file).write_bytes(data)
    return True if compiled else "reused"


def _current_translations(directory, work, cache=None, jobs=1):
    """Copy the records into `work`, replacing each compute shader with the DXIL
    this translation produces.

    A record keeps the title's bytecode and its root, so what it needs is the
    program the runtime would compile for that pair today. `compile_dxil` is the
    runtime's own entry point, so the flags, the slow markers keyed by `key` and
    the -O0 fallback are the ones a launch would take; that is what makes the
    replay build the same pipeline the launch looks up, rather than a similar
    one under a different cache key.

    Each record is a folder of its own, so the translations run together, as
    many at a time as `jobs` allows. The replay itself stays serial: it is one
    device, and the driver serialises the compiles anyway. Returns the staged
    folder, and how many shaders were rebuilt, reused from the cache, and dropped
    because no translation of them could be built. Only what the rebuild produced
    is replayed: a shader an older translator wrote fills no entry a launch asks
    for, and asking vkd3d-proton to translate it can take the device down.
    """
    from concurrent.futures import ThreadPoolExecutor
    from . import runtime_shaders
    from .shader_prep import compiler_tools

    from functools import lru_cache

    # Looked up at the first record that needs translating: a folder of records
    # that are all dropped needs no translator.
    tools = lru_cache(maxsize=1)(compiler_tools)
    store = runtime_shaders.DxilStore.for_cache(cache) if cache else None
    staged = work / "records"
    staged.mkdir(parents=True, exist_ok=True)

    def one(index, record):
        """Rebuild one record in place; return which of the three outcomes it was."""
        if not _replayable(record):
            return "dropped"
        target = staged / record.name
        shutil.copytree(record, target, dirs_exist_ok=True)
        _stage_roots(record, staged)
        guest, root = record / "guest.bin", record / "root.bin"
        if not guest.is_file():
            # A graphics stream holds addresses that the recorder replaced, and
            # a record written before it did keeps whatever the process that
            # wrote it had there. Replaying one asks the device to follow a
            # pointer into another process's memory, so only a marked record is
            # staged at all.
            if _recipe_fields(record).get("replayable") != ["1"]:
                shutil.rmtree(target, ignore_errors=True)
                return "dropped"
            # A graphics record keeps the title's bytecode per stage once the
            # provider wrote one; older records hold only what the translator
            # emitted, which nothing can rebuild.
            if (_recipe_fields(record).get("title") != ["1"] or _recorded_console_code(record)
                    or _unpatched_stage(record)):
                shutil.rmtree(target, ignore_errors=True)
                return "dropped"
            if built := _rebuild_graphics(record, target, work, index, *tools(), store):
                return "reused" if built == "reused" else "rebuilt"
            # The runtime grafts more into a raster stage than a command line can
            # (a stencil variant, a linked pixel program, the screen rectangle's
            # geometry). This build recorded what it produced, so replay that: it
            # fills the cache a launch of the same build looks up.
            if _recorded_translation(record, target):
                return "kept"
            return "dropped"
        # Scratch files of its own, so records built together cannot collide.
        hlsl, profile = work / f"{index}.hlsl", work / f"{index}.profile"
        xshader, dxc, dxv = tools()
        # Translated for the host that asked, or the program and its pipeline
        # differ from the ones the launch looks up.
        command = [str(xshader), str(guest), *_host_flags(_recipe_key(record))]
        if root.is_file():
            command += ["--root", str(root)]
        done = subprocess.run([*command, "--hlsl-out", str(hlsl), "--profile-out", str(profile)],
                              capture_output=True, timeout=300)
        if done.returncode or not profile.is_file():
            return "dropped"
        target_profile = profile.read_text().strip()
        # A compute record must translate to a compute profile; anything else is
        # not the program this record was written for.
        if not re.fullmatch(r"cs_6_[0-9]", target_profile):
            return "dropped"
        # Build beside the record, so a refusal leaves the DXIL it was written
        # with in place rather than deleting it.
        output = work / f"{index}.cso"
        output.unlink(missing_ok=True)
        accepted = lambda blob: runtime_shaders.portable_stage(blob) == runtime_shaders.STAGE_IDS["cs"]
        content = store.key_file(hlsl, target_profile) if store else None
        data = store.fetch(content, output, accept=accepted) if store else None
        if data is not None:
            (target / "cs.bin").write_bytes(data)
            return "reused"
        try:
            data = runtime_shaders.compile_dxil(dxc, dxv, target_profile, hlsl, output, store,
                                                _recipe_key(record), runtime_shaders.STAGE_IDS["cs"])
        except (OSError, ValueError, subprocess.SubprocessError):
            output.unlink(missing_ok=True)
            return "dropped"
        (target / "cs.bin").write_bytes(data)
        if store:
            store.save(content, data)
        return "rebuilt"

    records = [(index, record) for index, record in enumerate(sorted(directory.iterdir()))
               if (record / "recipe.txt").is_file()]
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        outcomes = list(pool.map(lambda pair: one(*pair), records))
    # Whatever could not be rebuilt is not replayed: its shader is either absent
    # or was written by an older translator, and neither can fill a cache entry
    # this launch looks up.
    for (_, record), outcome in zip(records, outcomes):
        if outcome == "dropped":
            shutil.rmtree(staged / record.name, ignore_errors=True)
    return (staged, outcomes.count("rebuilt"), outcomes.count("reused"), outcomes.count("kept"),
            outcomes.count("dropped"))
