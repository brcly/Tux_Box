"""Run every check a change needs before it can be merged.

The first group is what CI runs, except Miri and the documentation build
(CONTRIBUTING, "Code checks"). The second builds every provider and guest and
runs Lanes and the other guest fixtures on the GPU, which CI cannot do, so each
contributor runs it and reports the result.
"""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]


def source_state(run=subprocess.run):
    """The commit the checks ran on, and whether the tree had changes it doesn't contain."""
    def git(*args):
        result = run(["git", *args], cwd=ROOT, capture_output=True, text=True)
        return result.stdout if result.returncode == 0 else None
    commit, status = git("rev-parse", "HEAD"), git("status", "--porcelain", "--untracked-files=no")
    if commit is None or status is None:
        return {"commit": None, "dirty": None}
    return {"commit": commit.strip(), "dirty": bool(status.strip())}


def evidence_line(state, adapter, results):
    """One line for a pull request: what was tested, where, and the outcome."""
    commit = (state.get("commit") or "an unknown commit")[:12]
    tree = {False: ", no uncommitted changes", True: " with uncommitted changes"}.get(state.get("dirty"), "")
    where = f"GPU {adapter}" if adapter else "no GPU checks"
    passed = sum(result == "passed" for _, result, _ in results)
    not_run = sum(result.startswith(("not run", "skipped")) for _, result, _ in results)
    failed = len(results) - passed - not_run
    return f"Evidence: TuxBox check of {commit}{tree}, {where}: {passed} passed, {failed} failed, {not_run} not run"


def host_target():
    info = subprocess.check_output(["rustc", "-vV"], text=True)
    return next(line.removeprefix("host: ") for line in info.splitlines() if line.startswith("host: "))


SYNTHETIC_DXC = "Synthetic shaders through the runtime's DXC flags"

# The GPU checks CONTRIBUTING's "Test what your change touches" table asks for
# each kind of change; `check --changed` follows it, and runs everything for a
# change it doesn't cover.
SHADER_LANES = ("lanes-shader-cache", "lanes-raster-tables", "lanes-compute-root", "lanes-compute-root-recovery",
                "lanes-bindless-compute")
LAUNCHER_SHADERS = ("project_tuxbox/runtime_shaders.py", "project_tuxbox/shader_prep.py",
                    "project_tuxbox/dxil_store.py", "project_tuxbox/persistent_dxc.py")


def gpu_plan(paths):
    """(verify suites, translator GPU checks, D3D12 regression controls) for the changed `paths`,
    or None when one of them needs the full check."""
    from .verify import SUITES
    sys.path.insert(0, str(ROOT))
    from tools.check_translator_gpu import CHECKS

    lanes = {suite for suite in SUITES if suite.startswith("lanes")}
    d3d12 = {suite for suite in SUITES if suite.startswith("d3d12")} | lanes | {"guest-frame", "present"}
    translator_tools = {f"tools/{check.tool}.py" for check in CHECKS.values()}
    suites, translator, regressions = set(), False, False
    for path in paths:
        provider = path.split("/")[1] if path.startswith("runtime/") and path.count("/") > 1 else None
        if path.startswith(("docs/", "evidence/", "licenses/")) or ("/" not in path and path.endswith(".md")):
            continue
        if path.startswith("tests/"):
            continue  # the code checks run them
        if path.startswith("tools/shader-compiler/") or path in translator_tools:
            translator = True
            suites |= set(SHADER_LANES) if path.startswith("tools/shader-compiler/") else set()
        elif path in LAUNCHER_SHADERS:
            suites |= set(SHADER_LANES)
        elif provider == "d3d12":
            suites |= d3d12
            regressions = True
        elif provider == "dxbc":
            translator, regressions = True, True
            suites |= d3d12 | set(SHADER_LANES)
        elif provider == "xmem":
            suites |= {"xmem", "lanes-selftest"}
            regressions = True
        elif provider == "xg" or (provider or "").startswith("xg-"):
            suites |= {"xg", "xg-provider", "d3d12-placement"}
        elif provider in SUITES:
            suites.add(provider)
        elif path.startswith("examples/lanes/"):
            suites |= lanes
        else:
            return None
    return sorted(suites), translator, regressions


def changed_paths(base, run=subprocess.run):
    """Files changed since `base`'s merge base with HEAD, committed or not, and new untracked files."""
    def git(*args):
        return run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split("\n")
    merge_base = git("merge-base", "HEAD", base)[0].strip()
    names = git("diff", "--name-only", merge_base) + git("ls-files", "--others", "--exclude-standard")
    return sorted({name.strip() for name in names if name.strip()})


def code_steps(python, target):
    cargo = ["cargo", "test", "--locked", "--target", target]
    return [
        # The Python tests that run translated shaders need this binary.
        ("Build the shader compiler", ["cargo", "build", "--release", "--locked", "--target", target,
                                       "--manifest-path", "tools/shader-compiler/Cargo.toml",
                                       "--target-dir", "build/shader-compiler"]),
        ("Python tests", [python, "-m", "unittest", "discover", "-s", "tests", "-q"]),
        # Lanes' console programs through the runtime's own DXC flags, on the fast path.
        (SYNTHETIC_DXC, [python, "tools/check_runtime_dxc.py"]),
        ("Shader compiler tests", [*cargo, "--manifest-path", "tools/shader-compiler/Cargo.toml"]),
        ("DXBC tests", [*cargo, "-p", "tuxbox-dxbc", "--features", "native-bindings"]),
        ("XG layout tests", [*cargo, "-p", "tuxbox-xg-layout"]),
        ("XG entry point tests", [*cargo, "-p", "tuxbox-xg"]),
        ("BVH layout tests", [*cargo, "-p", "tuxbox-bvh-layout"]),
        ("Storage codec tests", [*cargo, "-p", "tuxbox-xcrdapi-codec"]),
        ("ACP HAL tests", [*cargo, "-p", "tuxbox-acphal"]),
        # Most providers only build for Windows; typecheck every crate and its tests.
        ("Windows typecheck", ["cargo", "check", "--locked", "--target", "x86_64-pc-windows-msvc",
                               "--workspace", "--tests"]),
        # Clippy's default groups, less the allowances in Cargo.toml's [workspace.lints].
        ("Clippy", ["cargo", "clippy", "--locked", "--target", "x86_64-pc-windows-msvc", "--workspace",
                    "--all-targets", "--", "-D", "warnings"]),
        ("Formatting", ["cargo", "fmt", "--all", "--check"]),
    ]


def gpu_steps(python, output, host_options):
    # No `--only`: every suite, Lanes included.
    return [("Build", [python, "build.py"]),
            ("Lanes and fixtures on the GPU",
             [python, "tuxbox.py", "verify", "--output", str(output), *host_options])]


def native_test_environment(target, dxc):
    """What the Python tests need to translate and run shaders, when present."""
    env = os.environ.copy()
    xshader = ROOT / "build/shader-compiler" / target / "release" / ("xshader.exe" if os.name == "nt" else "xshader")
    if xshader.is_file():
        env.setdefault("TUXBOX_XSHADER", str(xshader))
    if dxc:
        env.setdefault("DXC", str(dxc))
    return env


def find_native_dxc():
    from build import find_dxc

    try:
        return find_dxc(None)
    except ValueError:
        return None


def isolated_inputs(results, options, windows_dxc):
    """What the isolated Linux GPU checks need, or why they cannot run.

    They need a Proton installation and prefix to copy, and the Microsoft DXC
    libraries for Windows. The adapter is the one asked for, or the one the
    guest checks ran on.
    """
    given = {name: options[options.index(name) + 1] for name in ("--proton", "--prefix", "--adapter")
             if name in options}
    if "--proton" not in given or "--prefix" not in given or windows_dxc is None:
        return None, "pass --proton, --prefix and --windows-dxc"
    adapter = given.get("--adapter")
    if adapter is None and results.is_file():
        found = re.search(r"pci=([0-9a-fA-F]{4}:[0-9a-fA-F]{4})", results.read_text(encoding="utf-8"))
        adapter = found and found.group(1)
    if adapter is None:
        return None, "no adapter known; pass --adapter"
    return {"proton": given["--proton"], "prefix": given["--prefix"], "compiler-dir": str(windows_dxc),
            "adapter": adapter}, None


def regression_step(python, results, options, windows_dxc):
    """The command for the isolated D3D12 controls, or why they cannot run."""
    inputs, reason = isolated_inputs(results, options, windows_dxc)
    if not inputs:
        return None, reason
    work, output = results.parent / "regression-work", results.parent / "regressions.json"
    # The runner refuses to write over an earlier run.
    shutil.rmtree(work, ignore_errors=True)
    output.unlink(missing_ok=True)
    from tools.check_d3d12_regressions import CASES, MEASURED

    command = [python, "tools/check_d3d12_regressions.py",
               "--build-dir", "build/d3d12-smoke", "--xmem", "build/xmem-smoke/xmem.dll",
               "--work", str(work), "--output", str(output)]
    for name, value in inputs.items():
        command += [f"--{name}", value]
    for case in CASES:
        if case not in MEASURED:
            command += ["--case", case]
    return command, None


def translator_step(python, results, options, windows_dxc, dxc):
    """The command for the translator's GPU checks, or why they cannot run."""
    inputs, reason = isolated_inputs(results, options, windows_dxc)
    if not inputs:
        return None, reason
    if not dxc:
        return None, "no native DXC found"
    if not shutil.which("llvm-mc"):
        return None, "install llvm-mc from LLVM"
    work = results.parent / "translator-work"
    shutil.rmtree(work, ignore_errors=True)
    command = [python, "tools/check_translator_gpu.py", "--provider", "build/d3d12-smoke/d3d12_xs.dll",
               "--dxc", str(dxc), "--work", str(work)]
    for name, value in inputs.items():
        command += [f"--{name}", value]
    return command, None


def benchmark_readings(path):
    """The `name: value` timings of the Lanes benchmark recorded in a results file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    for row in data.get("checks", ()):
        if row.get("gate") == "lanes-benchmark" and row.get("passed"):
            return {name: float(value) for name, value in re.findall(r"(\w+_us)=([0-9.]+)", row["receipt"])}
    return {}


def compare_benchmarks(baseline, current):
    """Lines showing each timing against the baseline. Lower is better."""
    old, new = benchmark_readings(baseline), benchmark_readings(current)
    shared = [name for name in new if old.get(name)]
    if not shared:
        return ["No benchmark readings to compare."]
    return [f"  {name:20s} {old[name]:9.1f} -> {new[name]:9.1f} us  {new[name] / old[name] - 1:+.0%}"
            for name in shared]


def run_checks(*, gpu=True, host_options=(), baseline=None, windows_dxc=None, run=subprocess.run,
               report=print, changed=None):
    """Run the steps in order and return a process exit code.

    Every step runs even after a failure, except that the GPU check is skipped
    when a build it depends on failed.
    """
    output = ROOT / "build/check/results.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    target = host_target()
    steps = code_steps(sys.executable, target)
    plan = None
    if gpu and changed:
        paths = changed_paths(changed)
        plan = gpu_plan(paths)
        report(f"Changed since {changed}: {', '.join(paths) or 'nothing'}")
        if plan is None:
            report("Some of these need the full check; running everything.")
        elif not any(plan):
            report("These changes need no GPU checks (CONTRIBUTING, \"Test what your change touches\").")
        else:
            report(f"GPU checks for them: suites {', '.join(plan[0]) or 'none'}; translator checks "
                   f"{'yes' if plan[1] else 'no'}; D3D12 regression controls {'yes' if plan[2] else 'no'}.")
    if gpu and (plan is None or any(plan)):
        options = list(host_options)
        if windows_dxc is not None:
            options += ["--windows-dxc", str(windows_dxc)]
        if plan is not None:
            options += [word for suite in plan[0] for word in ("--only", suite)]
        steps += gpu_steps(sys.executable, output, options) if plan is None or plan[0] else [
            ("Build", [sys.executable, "build.py"])]
    results = []
    build_failed = False
    for name, command in steps:
        if name.endswith("on the GPU") and build_failed:
            results.append((name, "skipped: a build failed", 0.0))
            continue
        native = name in ("Python tests", SYNTHETIC_DXC)
        if name == SYNTHETIC_DXC and not find_native_dxc():
            results.append((name, "not run: no Linux DXC", 0.0))
            continue
        report(f"== {name}")
        started = monotonic()
        env = native_test_environment(target, find_native_dxc()) if native else os.environ.copy()
        passed = run(command, cwd=ROOT, env=env).returncode == 0
        build_failed |= name == "Build" and not passed
        results.append((name, "passed" if passed else "FAILED", monotonic() - started))
    skipped = []
    if gpu and (plan is None or any(plan)):
        for name in ("D3D12 regression controls", "Shader translator on the GPU"):
            if plan is not None and not plan[2 if name.startswith("D3D12") else 1]:
                continue
            if build_failed:
                command, reason = None, "a build failed"
            elif name.startswith("D3D12"):
                command, reason = regression_step(sys.executable, output, list(host_options), windows_dxc)
            else:
                command, reason = translator_step(sys.executable, output, list(host_options), windows_dxc,
                                                  find_native_dxc())
            if command:
                report(f"== {name}")
                started = monotonic()
                passed = run(command, cwd=ROOT, env=os.environ.copy()).returncode == 0
                results.append((name, "passed" if passed else "FAILED", monotonic() - started))
            else:
                results.append((name, f"not run: {reason}", 0.0))
                skipped.append(f"{name}: {reason}")
    report("\nSummary")
    for name, result, seconds in results:
        report(f"  {result:8s} {name} ({seconds:.0f}s)")
    failed = any(result != "passed" and not result.startswith("not run") for _, result, _ in results)
    if gpu and baseline and output.is_file():
        report(f"\nBenchmark against {baseline}")
        for line in compare_benchmarks(baseline, output):
            report(line)
    if not gpu:
        report("\nThe GPU checks were not run. A change that affects the GPU also needs the relevant ones before merging.")
    elif not failed:
        report(f"\nAll checks that ran passed. Attach the GPU results to the pull request: {output}"
               if skipped else f"\nAll checks passed. Attach the GPU results to the pull request: {output}")
        if skipped:
            for line in skipped:
                report(f"Did not run: {line}. On Linux a change needs these too.")
    options = list(host_options)
    adapter = options[options.index("--adapter") + 1] if gpu and "--adapter" in options[:-1] else (
        "default adapter" if gpu else None)
    report("")
    report(evidence_line(source_state(), adapter, results))
    return 1 if failed else 0
