#!/usr/bin/env python3
"""Run a synthetic compute DS_SWIZZLE_B32 loop that steps over its exchange on a GPU.

A 32-lane group counts down from 4. On odd counts a VCC branch steps over the
exchange; VCC is EXEC and a mask a scalar test selected, so it is the same bit
in every active lane and the branch is a whole-wave vote. The exchange writes
back to its own source, so the result shows how many times it ran: twice, at
the counts 4 and 2. Inactive lanes keep their seed; an active lane whose
partner is inactive reads zero. Every output word is compared with a CPU model.
No game data is required.

Usage (same arguments as tools/check_compute_swizzle.py):
    python tools/check_compute_swizzle_loop_step.py \
        --emitter build/shader-compiler/x86_64-unknown-linux-gnu/release/examples/compute_swizzle_loop_step \
        --provider ... --proton ... --prefix ... --compiler-dir ... \
        --adapter <name> --work <dir> --output <report>
"""
import argparse
import json
import random
import struct
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from build import find_dxc
from frosty_gpu_guest import run_gpu_guest
from project_tuxbox.inspect import digest

LANES = 32
VIEW = 96  # first word of the guest's UAV view
UNTOUCHED = 0x5a5a0000

# QDMode, each lane reads the next lane of its quad: two passes rotate by two
# lanes, four by none, so the result tells how many times the exchange ran.
OFFSET = 0x8039


def partner(offset, lane):
    if offset & 0x8000:
        return (lane & ~3) | ((offset >> (2 * (lane & 3))) & 3)
    return (lane & ~31) | (((lane & (offset & 31)) | ((offset >> 5) & 31)) ^ ((offset >> 10) & 31))


def instrument(hlsl):
    replacements = {
        "    v0 = gtid.x; v1 = gtid.y; v2 = gtid.z;": (
            "    uint input = output[gtid.x];\n"
            "    exec_lo = input >> 31;\n"
            "    v0 = gtid.x; v1 = input & 0x7fffffffu; v2 = gtid.z;"
        ),
        "    // 0x002c s_endpgm": f"    output[{LANES}u + gtid.x] = v1;\n    // 0x002c s_endpgm",
    }
    for original, replacement in replacements.items():
        if hlsl.count(original) != 1:
            raise ValueError(f"unexpected fixture: {original}")
        hlsl = hlsl.replace(original, replacement)
    return "RWBuffer<uint> output : register(u0);\n" + hlsl


def masks():
    rng = random.Random(0x5357495a)
    full = (1 << LANES) - 1
    yield "full", full
    yield "odd", full & 0xaaaaaaaa
    yield "lane_zero", 1
    yield "empty", 0
    for i in range(4):
        yield f"random{i}", rng.getrandbits(LANES)


def passes(offset, active, values, counts):
    current = list(values)
    for count in counts:
        # An odd count sets VCC in every active lane; with no active lane it is
        # zero and the exchange runs, writing nothing.
        if count & 1 and any(active):
            continue
        current = [
            (current[partner(offset, lane)] if active[partner(offset, lane)] else 0) if active[lane] else current[lane]
            for lane in range(LANES)
        ]
    return current


def seed_and_expected(offset, mask, values):
    seed = [0x76540000 + i for i in range(384)]
    active = [(mask >> lane) & 1 for lane in range(LANES)]
    seed[VIEW:VIEW + LANES] = [v | (a << 31) for v, a in zip(values, active)]
    expected = seed.copy()
    current = passes(offset, active, values, (4, 3, 2, 1))
    if mask == (1 << LANES) - 1:
        # The check could not tell a loop that never steps over the exchange.
        assert current != passes(offset, active, values, (4, 2, 4, 2)), "insensitive model"
    for lane in range(LANES):
        expected[VIEW + LANES + lane] = current[lane]
    return struct.pack("<384I", *seed), struct.pack("<384I", *expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("emitter", "provider", "proton", "prefix", "compiler-dir", "work", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--adapter", required=True)
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    dxc = Path(find_dxc(None)).resolve()
    rng = random.Random(0x51554144)
    with TemporaryDirectory(dir=work) as tmp:
        trial = Path(tmp)
        expected = {}
        shaders = {}
        emitted = subprocess.check_output([args.emitter.resolve(), f"{OFFSET:04x}"], text=True, timeout=30)
        source = trial / "swizzle_loop_step.hlsl"
        source.write_text(instrument(emitted))
        blob = trial / "swizzle_loop_step.cso"
        subprocess.run([dxc, "-T", "cs_6_6", "-E", "main", "-Fo", blob, source], check=True, timeout=30)
        subprocess.run([dxc.with_name("dxv"), blob], check=True, timeout=30)
        shaders[f"{OFFSET:#06x}"] = dict(hlsl_sha256=digest(source), dxil_sha256=digest(blob))
        for case, mask in masks():
            name = f"swizzle_loop_step_{case}"
            values = [rng.getrandbits(31) for _ in range(LANES)]
            seed, expected[name] = seed_and_expected(OFFSET, mask, values)
            (trial / f"{name}.seed").write_bytes(seed)
            (trial / f"{name}.cso").hardlink_to(blob)
        (trial / "cases.txt").write_text("".join(f"{name} 0 uint 1\n" for name in expected))
        exe, status, fields = run_gpu_guest(
            ROOT / "tools/reference/independent-shaders/compute.cpp", "compute-swizzle-loop-step.exe",
            trial, work, args.proton.resolve(), args.prefix, args.provider, args.compiler_dir,
        )
        rows = []
        for name, reference in expected.items():
            path = trial / f"{name}.bin"
            actual = path.read_bytes() if path.is_file() else b""
            rows.append(dict(case=name, matched=actual == reference,
                             readback_sha256=digest(path) if path.is_file() else None))
        passed = status == 0 and fields.get("adapter") == args.adapter and all(row["matched"] for row in rows)
        report = dict(
            passed=passed,
            scope="Synthetic loop around a compute ds_swizzle_b32 that steps over it with a whole-wave VCC branch",
            offset=f"{OFFSET:#06x}",
            adapter=fields.get("adapter"), proton=(args.proton / "version").read_text().strip(),
            guest_exit=status, cases=len(rows), compared_words=len(rows) * 384,
            result_words=len(rows) * LANES, input_words=len(rows) * LANES,
            emitter_sha256=digest(args.emitter), shaders=shaders,
            dxc_sha256=digest(dxc), guest_sha256=digest(exe),
            d3d12_dlls={name: digest(trial / name) for name in ("d3d12.dll", "d3d12core.dll")},
            rows=rows,
        )
        if fields.get("error"):
            report["error"] = fields["error"]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    if not passed:
        raise SystemExit(f"GPU readback failed: {args.output}")
    print(f"PASS: {report['cases']} cases, {report['compared_words']} words, adapter {report['adapter']}")


if __name__ == "__main__":
    main()
