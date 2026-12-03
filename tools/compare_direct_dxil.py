#!/usr/bin/env python3
"""Run recorded compute shaders through both shader paths on a GPU and compare their outputs.

The HLSL path compiles the translator's HLSL with DXC, as the runtime does. The
direct path is the translator's own DXIL (`xshader --dxil-out`), given the root
signature DXC embedded for the HLSL, so both programs bind the same generated
resources (`tools/execute_recorded_shaders.py`). Equal outputs mean the direct
lowering computed what the HLSL computes for those inputs.

    python tools/compare_direct_dxil.py --adapter nvidia --requests list.txt --out build/direct-compare

`--requests` names one recorded request per line (the file names in the
harness's request folder); without it, the requests the direct path lowers are
found, one request per distinct direct program, and a sample of them is run.
With `--changed-only`, a direct program that already matched on this adapter
(`--verified`) is not run again. Each run uses its own copy of the
translator, so a build can't change it mid-run.

The direct side needs only the root signature from DXC; the HLSL side's
compiled programs are kept by the digest of what DXC compiled
(`--cso-cache`), so a later run compiles only HLSL that changed. The run
folder holds digests and outcomes; the cache holds compiled programs, and
stays in the build folder.

The direct side carries its DXIL's digest as its translation, so the harness
files a direct program that wrote what the HLSL wrote as `equivalent`, one
that wrote something else as `changed`, and keeps `unstable` for a baseline
that disagreed with itself.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from project_tuxbox import shader_execute as execute  # noqa: E402
from project_tuxbox import shader_survey as survey  # noqa: E402
from tools import execute_recorded_shaders as executed  # noqa: E402

XSHADER = ROOT / "build/shader-compiler/x86_64-unknown-linux-gnu/release/xshader"
# Set by `main`: whether the "after" side is the direct DXIL, and the cache folder.
DIRECT_SIDE = True
CSO_CACHE = None


def parts(container):
    """The (name, data) parts of a DXBC container."""
    if container[:4] != b"DXBC":
        raise ValueError("not a DXBC container")
    count = struct.unpack_from("<I", container, 28)[0]
    found = []
    for k in range(count):
        at = struct.unpack_from("<I", container, 32 + 4 * k)[0]
        size = struct.unpack_from("<I", container, at + 4)[0]
        found.append((container[at:at + 4], container[at + 8:at + 8 + size]))
    return found


def assemble(found):
    """A DXBC container of `found` parts, its digest left for the validator."""
    header = 32 + 4 * len(found)
    offsets, at = [], header
    for _, data in found:
        offsets.append(at)
        at += 8 + len(data)
    out = bytearray(b"DXBC" + bytes(16) + struct.pack("<HHII", 1, 0, at, len(found)))
    for offset in offsets:
        out += struct.pack("<I", offset)
    for name, data in found:
        out += name + struct.pack("<I", len(data)) + data
    return bytes(out)


def direct_dxil(source, host, work):
    """The direct path's container for `source`, or why there is none."""
    cooked, flags = survey.emitter_flags(source, host)
    out = work / "direct.dxil"
    run = subprocess.run([XSHADER, cooked, *flags, "--hlsl-out", work / "unused.hlsl", "--dxil-out", out],
                         capture_output=True, timeout=120)
    if out.is_file() and out.stat().st_size:
        return out.read_bytes(), None
    reasons = [line for line in run.stderr.decode("utf-8", "replace").splitlines() if line.startswith("direct:")]
    return None, (reasons or ["no direct output"])[0]


def compiled(dxc, profile, rooted, cso):
    """`executed.compile_dxil`, through the cache when there is one."""
    if CSO_CACHE is None:
        executed.compile_dxil(dxc, profile, rooted, cso)
        return
    key = hashlib.sha256(f"{Path(dxc).resolve()}\0{profile}\0".encode() + rooted.read_bytes()).hexdigest()
    kept = CSO_CACHE / f"{key}.cso"
    if kept.is_file():
        shutil.copyfile(kept, cso)
        return
    executed.compile_dxil(dxc, profile, rooted, cso)
    partial = CSO_CACHE / f"{key}.{os.getpid()}.{id(cso)}.part"
    shutil.copyfile(cso, partial)
    partial.replace(kept)


def root_part(dxc, rooted, work):
    """The RTS0 part DXC makes from the program's `TB_EXECUTE_ROOT` alone."""
    out = work / "root.rts0"
    run = subprocess.run([dxc, "-T", "rootsig_1_1", "-E", "TB_EXECUTE_ROOT", "-Fo", out, rooted],
                         capture_output=True, timeout=60)
    if run.returncode or not out.is_file():
        raise RuntimeError("DXC: the root signature did not compile")
    return [part for part in parts(out.read_bytes()) if part[0] == b"RTS0"]


def prepare(xshader, dxc, source, host, name, out, max_hlsl):
    """`executed.prepare`, with the direct DXIL on the "after" side (names ending in `a`)."""
    direct_side = DIRECT_SIDE and name.endswith("a")
    with TemporaryDirectory(prefix="tuxbox-direct-") as tmp:
        work = Path(tmp)
        try:
            run, hlsl, profile, _ = survey.translate(xshader, source, host, work, 120)
        except subprocess.TimeoutExpired:
            return {"status": "failed", "reason": "translation timed out"}
        if run.returncode == executed.XSHADER_UNSUPPORTED_HLSL:
            return {"status": "refused", "reason": "translator refused"}
        if run.returncode or not hlsl.is_file():
            return {"status": "failed", "reason": f"translator exited {run.returncode}"}
        data = hlsl.read_bytes()
        outcome = {"hlsl": hashlib.sha256(data).hexdigest()}
        if len(data) > max_hlsl:
            return {**outcome, "status": "skipped", "reason": f"translation over {max_hlsl >> 10} KiB"}
        text = data.decode("utf-8", "replace")
        try:
            declared = execute.bindings(text)
        except execute.Unsupported as error:
            return {**outcome, "status": "skipped", "reason": str(error)}
        rooted = work / "rooted.hlsl"
        rooted.write_text(execute.with_root_signature(text, declared))
        cso = out / f"{name}.cso"
        try:
            if direct_side:
                direct, reason = direct_dxil(source, host, work)
                if direct is None:
                    return {"status": "refused", "reason": reason}
                root = root_part(dxc, rooted, work)
                spliced = work / "spliced.dxil"
                spliced.write_bytes(assemble(parts(direct) + root))
                check = subprocess.run([Path(dxc).with_name("dxv"), spliced, "-o", cso], capture_output=True, timeout=60)
                if check.returncode or not cso.is_file():
                    text = check.stdout.decode("utf-8", "replace") + check.stderr.decode("utf-8", "replace")
                    error = next((line for line in text.splitlines() if "error" in line), "DXV rejected the program")
                    cso.unlink(missing_ok=True)
                    return {"status": "failed", "reason": "direct: " + error.strip()[:160]}
                # The direct program is a translation of its own (see the module doc).
                outcome["hlsl"] = hashlib.sha256(direct).hexdigest()
            else:
                compiled(dxc, profile.read_text().strip(), rooted, cso)
        except (RuntimeError, subprocess.TimeoutExpired) as error:
            return {**outcome, "status": "failed", "reason": str(error)[:160]}
    for file, content in execute.case_files(name, source.name, declared, minwave=execute.wave_size(text)).items():
        (out / file).write_bytes(content)
    return {**outcome, "status": "prepared", "bindings": declared}


def reordered(run, case):
    """Whether case `case`'s direct outputs differ from the HLSL's only in the
    order of whole structured elements: an append through an atomic counter
    takes slots in the order waves reach it, which neither program fixes."""
    found = sorted(run.glob(f"runs/*/{case}a.bind"))
    if not found:
        return False
    folder = found[-1].parent
    binds = found[-1].read_text().splitlines()
    differing = 0
    for direct in folder.glob(f"{case}a.u*.bin"):
        hlsl = direct.with_name(f"{case}b" + direct.name[len(case) + 1:])
        a, b = direct.read_bytes(), hlsl.read_bytes() if hlsl.is_file() else b""
        if a == b:
            continue
        differing += 1
        index = int(direct.name.split(".")[1][1:])
        fields = binds[index].split() if index < len(binds) else []
        stride = int(fields[-1]) if fields and fields[0] == "uav_struct" and fields[-1].isdigit() else 0
        if stride < 8 or len(a) != len(b) or len(a) % stride:
            return False
        if sorted(a[k:k + stride] for k in range(0, len(a), stride)) != sorted(b[k:k + stride] for k in range(0, len(b), stride)):
            return False
    return differing > 0


ULP_TOLERANCE = 8


def approximate(run, case):
    """Whether case `case`'s direct outputs differ from the HLSL's only by a few
    units in the last place of normal floats: fast-math lets a driver fuse a
    multiply and an add, and whether it does depends on the shape of the IR.
    An integer, a denormal pattern or a larger difference is a mismatch."""
    found = sorted(run.glob(f"runs/*/{case}a.bind"))
    if not found:
        return False
    folder = found[-1].parent
    differing = 0
    for direct in folder.glob(f"{case}a.u*.bin"):
        hlsl = direct.with_name(f"{case}b" + direct.name[len(case) + 1:])
        a, b = direct.read_bytes(), hlsl.read_bytes() if hlsl.is_file() else b""
        if a == b:
            continue
        if len(a) != len(b) or len(a) % 4:
            return False
        for x, y in zip(struct.iter_unpack("<I", a), struct.iter_unpack("<I", b)):
            x, y = x[0], y[0]
            if x == y:
                continue
            exponents = ((x >> 23) & 0xff, (y >> 23) & 0xff)
            if (x ^ y) >> 31 or 0 in exponents or 0xff in exponents or abs(x - y) > ULP_TOLERANCE:
                return False
            differing += 1
    return differing > 0


def budget_dependent(names, config, host, out, jobs):
    """The requests whose HLSL output changes when every loop gets four times
    the hang budget: their loops ran away on these inputs, where the two paths
    bound a loop differently (`loop_guard`), so their outputs say nothing of
    the translation. A loop that ends by itself is not affected."""
    global DIRECT_SIDE
    larger = 4 * 65536
    wrapper = out / "xshader-larger-budget"
    wrapper.write_text(f'#!/bin/sh\nTUXBOX_LOOP_CAP_COMPUTE={larger} TUXBOX_LOOP_CAP_GRAPHICS={larger} exec "{XSHADER}" "$@"\n')
    wrapper.chmod(0o755)
    saved, DIRECT_SIDE = DIRECT_SIDE, False
    try:
        report = executed.execute_stage({"before": XSHADER, "after": wrapper}, config["requests"], config["dxc"], host,
                                        out / "budget", jobs=jobs, only=sorted(names), max_hlsl=16 << 20)
    finally:
        DIRECT_SIDE = saved
    return {name for kind in ("changed", "lost", "gained") for name in report["names"].get(kind, [])}


def lowered(requests, host, jobs, allowed=None):
    """{request: direct DXIL digest} for the requests the direct path lowers on `host`
    (of those named in `allowed`, when given)."""
    def one(source):
        with TemporaryDirectory(prefix="tuxbox-direct-") as tmp:
            direct = direct_dxil(source, host, Path(tmp))[0]
            return source.name, direct and hashlib.sha256(direct).hexdigest()
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(survey.jobs_for(jobs)) as pool:
        sources = [source for source in executed.compute_requests(requests) if allowed is None or source.name in allowed]
        return {name: digest for name, digest in pool.map(one, sources) if digest}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "build/shader-harness.json")
    parser.add_argument("--adapter", required=True, help="an adapter name from the config")
    parser.add_argument("--requests", type=Path, help="request names to run, one per line")
    parser.add_argument("--sample", type=int, default=100)
    parser.add_argument("--programs", type=Path,
                        help="request names or paths, one per line, to choose from (one request per program)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hlsl-only", action="store_true",
                        help="run the HLSL program on both sides: checks the runner, not the direct path")
    parser.add_argument("--verified", type=Path, default=ROOT / "build/direct-compare/verified.json",
                        help="direct DXIL digests that matched, per adapter")
    parser.add_argument("--changed-only", action="store_true",
                        help="skip direct programs that already matched on this adapter")
    parser.add_argument("--cso-cache", type=Path, default=ROOT / "build/direct-compare/cso-cache",
                        help="compiled HLSL programs kept by digest; 'none' to compile every time")
    args = parser.parse_args(argv)
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    # A copy of the translator for this run: a build during the run can't change it.
    global XSHADER
    snapshot = args.out / "xshader"
    shutil.copy2(XSHADER, snapshot)
    XSHADER = snapshot
    config = json.loads(args.config.read_text())
    adapter = next(a for a in config["adapters"] if a["name"] == args.adapter)
    os.environ.update(adapter.get("env", {}))
    # Heap indices go to one region per view type, which the runner fills
    # (`TUXBOX_HEAP_TEST`); both shader paths map them the same way.
    os.environ["TUXBOX_HEAP_TEST"] = "1"
    host = {"proton": Path(config["proton"]).expanduser().resolve(),
            "prefix": Path(adapter["prefix"]).expanduser().resolve(),
            "compiler_dir": Path(config["windows_dxc"]).resolve()}
    global DIRECT_SIDE, CSO_CACHE
    DIRECT_SIDE = not args.hlsl_only
    if str(args.cso_cache) != "none":
        CSO_CACHE = args.cso_cache.resolve()
        CSO_CACHE.mkdir(parents=True, exist_ok=True)
    executed.prepare = prepare
    # A program that doesn't finish in 20 s on these small inputs has hung;
    # it isn't retried.
    executed.CASE_LIMIT = 20
    executed.RETRY_HANGS = False
    verified = json.loads(args.verified.read_text()) if args.verified.is_file() else {}
    known = verified.setdefault(args.adapter, {})
    digests = {}
    if args.requests:
        only = [line.strip() for line in args.requests.read_text().splitlines() if line.strip()]
    else:
        width = executed.probe_waves(args.out / "probe", host)[1]
        allowed = None
        if args.programs:
            allowed = {Path(line.strip()).name for line in args.programs.read_text().splitlines() if line.strip()}
        digests = lowered(config["requests"], "wave64" if width >= 64 else "wave32", args.jobs, allowed)
        # One request per direct program; a program verified through any request is done.
        done = set(known.values()) if args.changed_only else set()
        first = {}
        for name, digest in sorted(digests.items()):
            if digest not in done:
                first.setdefault(digest, name)
        names = sorted(first.values())
        only = sorted(random.Random(args.seed).sample(names, min(args.sample, len(names))))
        print(f"{len(digests)} lowered, {len(set(digests.values()))} programs, {len(only)} to run", flush=True)
    if not only:
        print(json.dumps({"adapter": args.adapter, "sample": 0}))
        return 0
    # Which case is which request, readable while the run goes on.
    (args.out / "cases.txt").write_text("".join(f"c{number:05d} {name}\n" for number, name in enumerate(sorted(only))))
    builds = {"before": XSHADER, "after": XSHADER}
    report = executed.execute_stage(builds, config["requests"], config["dxc"], host, args.out / "run",
                                    jobs=args.jobs, only=only, max_hlsl=16 << 20)
    report.pop("digests", None)
    # Changed outputs that only reorder appended elements are filed apart.
    case = {name: f"c{number:05d}" for number, name in enumerate(sorted(only))}
    moved = [name for name in report["names"].get("changed", []) if reordered(args.out / "run", case[name])]
    if moved:
        report["names"]["changed"] = [name for name in report["names"]["changed"] if name not in moved]
        report["names"]["reordered"] = moved
        report["kinds"]["changed"] -= len(moved)
        report["kinds"]["reordered"] = len(moved)
    # Changed outputs within a few float ULP are filed apart.
    close = [name for name in report["names"].get("changed", []) if approximate(args.out / "run", case[name])]
    if close:
        report["names"]["changed"] = [name for name in report["names"]["changed"] if name not in close]
        report["names"]["approximate"] = close
        report["kinds"]["changed"] -= len(close)
        report["kinds"]["approximate"] = len(close)
    # Changed outputs that depend on the hang budget come from runaway loops.
    changed = report["names"].get("changed", [])
    if changed and DIRECT_SIDE:
        runaway = sorted(budget_dependent(changed, config, host, args.out, args.jobs) & set(changed))
        if runaway:
            report["names"]["changed"] = [name for name in changed if name not in runaway]
            report["names"]["runaway"] = runaway
            report["kinds"]["changed"] -= len(runaway)
            report["kinds"]["runaway"] = len(runaway)
    (args.out / "report.json").write_text(json.dumps(report, indent=1, default=str))
    # A direct program that wrote what the HLSL wrote is verified for its DXIL.
    for name in (report["names"].get("equivalent", []) + report["names"].get("reordered", [])
                 + report["names"].get("approximate", [])):
        if name in digests:
            known[name] = digests[name]
    for name in report["names"].get("changed", []):
        known.pop(name, None)
    args.verified.parent.mkdir(parents=True, exist_ok=True)
    args.verified.write_text(json.dumps(verified, indent=1, sort_keys=True))
    print(json.dumps({key: report[key] for key in ("adapter", "host", "sample", "ran", "kinds", "wrote_nothing")}))
    for kind in ("changed", "approximate", "runaway", "reordered", "unstable", "lost", "gained"):
        for name in report["names"].get(kind, []):
            print(f"{kind}: {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
