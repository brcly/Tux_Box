#!/usr/bin/env python3
"""Compare the direct RDNA2-to-DXIL lowering with native RDNA2 execution.

Runs synthetic kernels on the native card at all 1024 MODE[9:0] settings.
The probe emits DXIL for each combination of bits observed to change the
native result, using the same register inputs and workgroup geometry.
Fixed results must match exactly. Approximate f32 and f64 instructions
use the bounds in the native reference checks.

    python tools/native_rdna2/check_direct.py --adapter amd --work build/native-direct --output build/native-direct.json

Needs ROCm for the native half and Proton with the harness config
(build/shader-harness.json) for the D3D12 half.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import re
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(HERE))
import direct_wide  # noqa: E402
import check_translated  # noqa: E402
import check_half  # noqa: E402
import check_approx  # noqa: E402
import check_compare  # noqa: E402
import check_float_forms  # noqa: E402
from check_float import OPS, mode_bits, override  # noqa: E402
from check_model import build  # noqa: E402
from check_packed_integer_gpu import assemble, digest  # noqa: E402
from frosty_gpu_guest import run_gpu_guest  # noqa: E402
from rdna2_float import APPROX32, approx, within  # noqa: E402
from vulkan_float import input_sets  # noqa: E402

# The placeholders the inputs replace, and the record: three sources, one result.
SOURCES = [(4, 0x13572468), (5, 0x24681357), (6, 0x35792468)]
RESULT = 7
VIEW_WORDS, START, BUFFER_WORDS = 1024, 96, 1216  # the guest's raw-wide view
GUARD = 0xdead0000
LOWER = ROOT / "build/shader-compiler/x86_64-unknown-linux-gnu/release/examples/direct_registers"


# The MODE write each native kernel starts with, which the program makes its own.
SET = "s_setreg_b32 hwreg(HW_REG_MODE, 0, 10), %[m]\n s_nop 7\n"
# Registers for a kernel's operands, by the C expression bound to them.
ROLES = {"r": "v7", "x.f": "v4", "x.c": "v5", "s2": "v6", "k": "s0", "address": "v5"}


def kernels(source):
    """{name: (start, asm, operands)} of each kernel in a native kernel file: the
    destination's starting value, its inline assembly and its operand
    expressions, %0 first, read from the preprocessed source."""
    text = source.read_text().replace("#include <hip/hip_runtime.h>", "#define __global__")
    pre = subprocess.run(["clang", "-E", "-P", "-x", "c++", "-"], input=text, capture_output=True, text=True,
                         check=True).stdout
    found = {}
    for m in re.finditer(r'void k_(\w+)\(.*?In x = in\[i\];\s*(?:uint32_t|uint64_t) ([^;]*);(.*?)out\[i\] = r;', pre, re.S):
        name, declared, body = m.groups()
        start = re.search(r"\br = ([^,]+)", declared)
        start = start.group(1) if start else "0"
        asm = re.search(r'asm volatile\(((?:\s*"(?:[^"\\]|\\.)*")+)\s*:(.*)\)\s*;', body, re.S)
        strings = "".join(re.findall(r'"((?:[^"\\]|\\.)*)"', asm.group(1))).replace("\\n", "\n")
        operands = re.findall(r'(?:\[(\w+)\])?\s*"[^"]*"\(([^)]*)\)', asm.group(2))
        found[name] = (start.strip(), strings, operands)
    return found


def arithmetic_edges():
    """Probe both sides of cancellation, halfway results and the normal/subnormal boundary."""
    rows = []
    for sign in (0, 0x80000000):
        for base in (0x00800000, 0x3f800000, 0x7f000000):
            for x in range(base - 4, base + 5):
                for y in range(0x3f800000 - 4, 0x3f800000 + 5):
                    rows.append((x ^ sign, y, x ^ sign ^ 0x80000000))
        # The exact product is min_normal minus k*k / 2**23 subnormal
        # units. Cross both the quarter-ULP and half-ULP boundaries.
        for k in (1, 1024, 1447, 1448, 1449, 2047, 2048, 2049):
            x = (0x00800000 + k) ^ sign
            y = 0x3f800000 - 2 * k
            for c in (0, 0x80000000, 0x00800000 ^ sign ^ 0x80000000):
                rows.append((x, y, c))
        # Binary64 can round an inexact sum to a binary32 midpoint. Test both
        # signs of a tiny addend and a product just below half a binary32 ULP.
        for exponent in (32, 96, 127, 192, 224):
            for addend in (0x00800000, 0x80800000):
                rows.append((sign ^ ((exponent << 23) + 1), 0x3fc00000, addend))
            rows.append((sign ^ (((exponent - 24) << 23) + 1), 0x3f7ffffe, sign ^ ((exponent << 23) + 1)))
        for delta in (1, 2, 22, 23, 24, 25, 26, 31, 63, 126):
            small = (127 - delta) << 23
            for offset in (-1, 0, 1):
                rows.append((0x3f800001 ^ sign, small + offset, 0xbf800000 ^ sign))
    return rows + rows[:(-len(rows)) % 64]


def program(start, asm, operands, mode, entry_mode=False):
    """The kernel's instruction text under `mode`, its operands in the record's registers."""
    lines = [f"v_mov_b32 v{reg}, 0x{value:x}" for reg, value in SOURCES]
    lines.append("v_mov_b32 v7, v6" if start in ("s2", "(uint32_t)x.b") else f"v_mov_b32 v7, {int(start, 0)}")
    write = f"s_setreg_imm32_b32 hwreg(HW_REG_MODE, 0, 10), 0x{mode:x}\n s_nop 7\n"
    if SET not in asm:
        raise ValueError("a kernel without its MODE write")
    text = asm.replace(SET, "" if entry_mode else write)
    for n, (named, expr) in enumerate(operands):
        reg = ROLES.get(expr.strip())
        if named:
            if f"%[{named}]" in text and not reg:
                raise ValueError(f"unmapped kernel operand {expr}")
            if reg:
                text = text.replace(f"%[{named}]", reg)
        if reg:
            text = re.sub(rf"%{n}(?!\d)", reg, text)
    if "%" in text:
        raise ValueError(f"an operand without a register: {text}")
    lines += [line.strip() for line in text.split("\n") if line.strip()]
    return lines + ["s_endpgm"]


def lower(words, out, dxv, sources, outputs, f64_host, threads, lowerer):
    """The direct DXIL of `words`, validated and signed, or why it was refused."""
    raw = out.with_suffix(".dxil")
    flags = ["--f64-host"] if f64_host else []
    if threads != 1:
        flags.extend(["--threads", str(threads)])
    run = subprocess.run([lowerer, *flags, "--source-isa", "gfx10.3", "--stride", str(len(sources) + len(outputs)), "--inputs", ",".join(f"{r}:{v:x}" for r, v in sources),
                          "--outputs", ",".join(map(str, outputs)), "--out", raw, *(f"{w:08x}" for w in words)],
                         capture_output=True, text=True, timeout=60)
    if run.returncode == 65:
        return run.stderr.strip() or "refused"
    run.check_returncode()
    check = subprocess.run([dxv, raw, "-o", out], capture_output=True, text=True, timeout=60)
    if check.returncode or not out.is_file():
        return "DXV: " + ((check.stdout + check.stderr).strip() or "missing signed output").splitlines()[0][:200]
    return None


def native_results(host, code, work, op, lanes, env, wide):
    """Keep the complete oracle on disk and compare hashes to find effective MODEs."""
    records, result = work / f"{op}.in", work / f"{op}.bin"
    if wide:
        records.write_bytes(b"".join(struct.pack("<6I", *lane) for lane in lanes))
    else:
        records.write_bytes(b"".join(struct.pack("<QQII", 0, s2, s1, s0) for s0, s1, s2 in lanes))

    def dispatch(path, modes, flags=()):
        run = subprocess.run([host, code, records, path, op, *flags, *map(str, modes)],
                             env=env, check=True, capture_output=True, text=True)
        if path.stat().st_size != len(modes) * size:
            raise ValueError(f"short native readback for {op}")
        return run.stdout.strip()

    size = len(lanes) * 8
    device = dispatch(result, range(1024))
    hashes = []
    full = hashlib.sha256()
    with result.open("r+b") as f:
        for mode in range(1024):
            raw = f.read(size)
            # A partially unwritten readback would look like a MODE-dependent change.
            # Repeat with a different fill to distinguish a real result of 0xcd... .
            if b"\xcd" * 8 in raw:
                retry = work / f"{op}-retry-{mode:03x}.bin"
                dispatch(retry, [mode], ["--alternate-fill"])
                again = retry.read_bytes()
                for i in range(0, size, 8):
                    old, new = raw[i:i + 8], again[i:i + 8]
                    if old != new and (old != b"\xcd" * 8 or new == b"\xa5" * 8):
                        raise ValueError(f"unstable native readback for {op} MODE {mode:#x}, lane {i // 8}")
                raw = again
                f.seek(-size, 1)
                f.write(raw)
            hashes.append(hashlib.sha256(raw).digest())
            full.update(raw)
    influence, modes = mode_bits(hashes)
    return records, result, full.hexdigest(), influence, modes, device


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rocm", type=Path, default=Path("/opt/rocm"))
    ap.add_argument("--family", choices=["float", "compare", "float_forms", "approx", "half", "integer", "group", *direct_wide.FAMILIES], default="float",
                    help="name of the native HIP kernel family")
    ap.add_argument("--f64-host", action="store_true", help="enable the host-double lowering")
    ap.add_argument("--modes", help="exact target MODE values (hex, comma-separated); the default covers bits that "
                                    "change the native result")
    ap.add_argument("--entry-mode", action="store_true",
                    help="check the float shader entry defaults against native MODE 0xc0, without emitting a MODE write")
    ap.add_argument("--config", type=Path, default=ROOT / "build/shader-harness.json")
    ap.add_argument("--adapter", required=True, help="an adapter name from the config")
    ap.add_argument("--only", nargs="*", help="instructions to check")
    ap.add_argument("--lowerer", type=Path, default=LOWER, help="direct_registers executable")
    ap.add_argument("--llvm-mc", default="llvm-mc")
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    if a.entry_mode and (a.family not in ("float", "float_forms") or a.modes):
        ap.error("--entry-mode is for float and float_forms and selects its own MODE")
    requested_modes = None
    if a.modes is not None:
        try:
            requested_modes = sorted({int(value, 16) for value in a.modes.split(",")})
        except ValueError:
            ap.error("--modes expects comma-separated hexadecimal values")
        if not all(0 <= mode < 1024 for mode in requested_modes):
            ap.error("--modes accepts only MODE[9:0]")
    if a.output.exists():
        ap.error("choose a fresh receipt")
    a.work.mkdir(parents=True, exist_ok=False)
    config = json.loads(a.config.read_text())
    adapter = next(x for x in config["adapters"] if x["name"] == a.adapter)
    # The adapter's device filters, as the compare harness sets them.
    os.environ.update(adapter.get("env", {}))
    dxv = Path(config["dxc"]).with_name("dxv")
    env, targets = override(os.environ)
    wide = a.family in direct_wide.FAMILIES
    threads = 64 if a.family == "group" else 1
    sources = direct_wide.SOURCES if wide else SOURCES
    kernels_file = HERE / ("kernels.hip" if a.family == "f64_modes" else f"{a.family}.hip")
    code, host = build(a.rocm, a.work, kernels_file)
    texts = {} if a.family == "sad" else kernels(kernels_file)
    if a.family in ("integer", "group"):
        rng = random.Random(0x52444e32)
        edges = [0, 1, 15, 16, 31, 32, 63, 0x7fff8000, 0x8000ffff, 0x7fffffff, 0x80000000, 0xffffffff]
        def word():
            return rng.choice(edges) if rng.randrange(2) else rng.getrandbits(32)
        rows = [(word(), word(), word()) for _ in range(4096)]
        ops = {op: op for op in texts}
        sets = {op: rows for op in ops}
        if a.family == "group":
            sets = {op: [(0 if op == "exec_branch" and (i // 32 % 3 == 0 or i % 2) else a0,
                          4 * (i % 64) if op.startswith("lds_") else 4 * ((i ^ 7) % 32), a2)
                         for i, (a0, _, a2) in enumerate(rows)] for op in ops}
            wave_values = ((0, 0x80000000, 1, 0x80000001), (0x3f800000, 0x33800000, 0xbf800000),
                           (0x3f800000, 0x7f800123, 0x7fc00001), (0xff800456, 0x7fc00789),
                           (0x7f7fffff, 0xff7fffff, 0x7f7fffff))
            for op in ("reduce_add_f32", "reduce_min_f32", "reduce_max_f32"):
                sets[op] = [(rng.choice(wave_values[i // 32 % len(wave_values)]), 0, 0) for i in range(4096)]
            # All lanes see the MODE selected by lane zero. Cycle through the
            # f32 rounding, denormal and IEEE controls across waves in one CSO.
            modes = [r | d << 4 | ieee << 9 for ieee in range(2) for d in range(4) for r in range(4)]
            arithmetic = sets["dynamic_fma_f32"]
            sets["dynamic_fma_f32"] = [(x, modes[i // 32 % len(modes)], y) for i, (x, y, _) in enumerate(arithmetic)]
            # Seven independent bits per wave: f16 rounding, input and
            # output denormals, DX10_CLAMP, IEEE and FP16_OVFL.
            half_modes = [(w & 3) << 2 | (w & 60) << 4 | (w & 64) << 17 for w in range(128)]
            dynamic_halves = [(x, half_modes[i // 32], y) for i, (x, y, _) in enumerate(rows)]
            sets["dynamic_mixhi"] = sets["dynamic_packed"] = dynamic_halves
    elif wide:
        ops, sets = direct_wide.inputs(a.family)
    elif a.family == "approx":
        ops = {op: op for op in check_approx.OPS}
        sets = {op: check_approx.lanes_of(op) for op in check_approx.OPS}
    elif a.family == "half":
        rng = random.Random(check_half.SEED ^ 0x4e415456)
        rows = [check_half.inputs(rng, i) for i in range(4096)]
        ops = {op: op for op in check_half.OPS}
        sets = {op: [(s0, k if op == "v_ldexp_f16" else s1, old) for s0, s1, k, old in rows] for op in ops}
    elif a.family == "compare":
        sets, ops = check_compare.lane_sets(), check_compare.OPS
    elif a.family == "float_forms":
        sets = check_float_forms.form_inputs()[0]
        ops = {label: check_float_forms.kind(label) for label in check_float_forms.FORMS}
    else:
        sets, ops = input_sets(), {**OPS, "v_cvt_f32_u32": "f32"}
        # Values just to either side of f16 midpoints, signed cancellation,
        # overflow and the smallest normal. A binary32 intermediate can erase
        # the contribution of the product before the conversion to binary16.
        half_edges = [(a ^ sign, b, c ^ sign)
                      for sign in (0, 0x80000000)
                      for a in (1, 0x00800000, 0x30800000, 0x3f800001)
                      for b in (0x3f800000, 0xbf800000)
                      for c in (0x3f801000, 0x387fe000, 0x387ff000, 0x477ff000)]
        sets["half_fma_edges"] = sets["f32"] + half_edges
        ops.update(dict.fromkeys(("mixlo_keep", "mixhi_keep", "mixlo_selected", "mixhi_selected", "mixlo_ovfl"), "half_fma_edges"))
        ops.update(dict.fromkeys(("packed_fma", "packed_selected", "packed_ovfl"), "f16"))
        sets["arithmetic"] = sets["f32"] + arithmetic_edges()
        ops.update(dict.fromkeys(("legacy_fmac_e64", "legacy_fmac_clamp", "legacy_fma_div2"), "arithmetic"))
        for name in ("fma_legacy", "fmac_legacy", "add", "sub", "subrev", "mul", "mul_legacy", "fma", "fmac", "fmamk", "fmaak"):
            ops[f"v_{name}_f32"] = "arithmetic"
    if not ops:
        raise ValueError(f"no kernel definitions in {kernels_file}")
    if a.only and set(a.only) - ops.keys():
        ap.error(f"unknown instructions: {sorted(set(a.only) - ops.keys())}")
    lower_sha = digest(a.lowerer)
    plan, cases, refused, measured = {}, [], {}, {}
    with TemporaryDirectory(dir=a.work) as td:
        trial = Path(td)
        guest = ROOT / "tools/reference/independent-shaders/compute.cpp"
        (trial / "guest.cpp").write_text(guest.read_text())
        (trial / "context.h").write_text((guest.parent / "context.h").read_text().replace(
            '"../compute_buffers.h"', '"' + str(ROOT / "tools/reference/compute_buffers.h") + '"'))
        for op, kind in ops.items():
            if a.only and op not in a.only:
                continue
            lanes = sets[kind]
            records, result, result_sha, influence, modes, device = native_results(host, code, a.work, op, lanes, env, wide)
            measured[op] = {"native_mode_mask": f"{influence:03x}", "native_inputs_sha256": digest(records),
                            "native_results_sha256": result_sha}
            if a.entry_mode:
                modes = [0xc0 & influence]
            elif requested_modes is not None:
                modes = requested_modes
            print(f"{op}: native, MODE bits {influence:#05x}, {len(modes)} modes", flush=True)
            for mode in modes:
                name = f"{op}_m{mode:03x}"
                cso = trial / f"{name}.cso"
                if wide:
                    modeset = f"s_setreg_imm32_b32 hwreg(HW_REG_MODE, 0, 10), 0x{mode:x}"
                    lines, outputs = direct_wide.program(op, a.family, modeset, texts.get(op))
                else:
                    lines, outputs = program(*texts[op], mode, a.entry_mode), [RESULT]
                stride = len(sources) + len(outputs)
                records_per_chunk = VIEW_WORDS // (stride * threads) * threads
                words32 = assemble(lines, a.llvm_mc, "-mcpu=gfx1030",
                                   "-mattr=+wavefrontsize32,-wavefrontsize64")
                reason = lower(words32, cso, dxv, sources, outputs, a.f64_host, threads, a.lowerer)
                if reason:
                    refused.setdefault(op, {}).setdefault(reason, []).append(f"{mode:03x}")
                    continue
                with result.open("rb") as results:
                    results.seek(mode * len(lanes) * 8)
                    expected = struct.unpack(f"<{len(lanes)}Q", results.read(len(lanes) * 8))
                for chunk in range(0, len(lanes), records_per_chunk):
                    label = f"{name}_{chunk // records_per_chunk:02}"
                    (trial / f"{label}.cso").hardlink_to(cso)
                    part = lanes[chunk:chunk + records_per_chunk]
                    seed = [GUARD + i for i in range(BUFFER_WORDS)]
                    for r, lane in enumerate(part):
                        base = START + stride * r
                        seed[base:base + len(lane)] = lane
                        # An unwritten destination must differ from the oracle.
                        for j in range(len(outputs)):
                            seed[base + len(lane) + j] = ~(expected[chunk + r] >> (32 * j)) & 0xffffffff
                    (trial / f"{label}.seed").write_bytes(struct.pack(f"<{BUFFER_WORDS}I", *seed))
                    plan[label] = (op, mode, stride, part, expected[chunk:chunk + records_per_chunk])
                    if len(part) % threads:
                        raise ValueError("partial workgroup in probe")
                    cases.append(f"{label} 0 raw-wide {len(part) // threads}\n")
        (trial / "cases.txt").write_text("".join(cases))
        guest_sha256 = None
        if cases:
            prefix = Path(adapter["prefix"]).expanduser()
            exe, status, fields = run_gpu_guest(trial / "guest.cpp", "direct.exe", trial, a.work, Path(config["proton"]),
                                                prefix, None, Path(config["windows_dxc"]),
                                                timeout=3600)
            if status or fields.get("adapter") != adapter["id"]:
                raise RuntimeError(f"guest failed: {status} {fields}")
            guest_sha256 = digest(exe)
        tally = {}
        for label, (op, mode, stride, part, expected) in plan.items():
            t = tally.setdefault(op, {"compared": 0, "mismatches": 0, "within_bound": 0, "modes": set(), "by_mode": {},
                                      "examples": []})
            t["modes"].add(mode)
            path = trial / f"{label}.bin"
            got = list(struct.unpack(f"<{BUFFER_WORDS}I", path.read_bytes())) if path.is_file() else []
            if len(got) != BUFFER_WORDS:
                raise RuntimeError(f"no readback for {label}")
            # The guest initializes every non-output word, including both view guards.
            seed = struct.unpack(f"<{BUFFER_WORDS}I", (trial / f"{label}.seed").read_bytes())
            end = START + stride * len(part)
            if tuple(got[:START]) != seed[:START] or tuple(got[end:]) != seed[end:]:
                raise RuntimeError(f"write outside the probe records for {label}")
            for r, (lane, want) in enumerate(zip(part, expected)):
                base = START + stride * r
                if tuple(got[base:base + len(lane)]) != tuple(lane):
                    raise RuntimeError(f"probe inputs overwritten for {label}, lane {r}")
                offset = START + stride * r + len(lane)
                have = got[offset]
                if stride - len(lane) == 2:
                    have |= got[offset + 1] << 32
                t["compared"] += 1
                # An approximate instruction's word, where the card's is not fixed, need
                # only lie within the card's measured bound of the exact result.
                if have != want and op in APPROX32 and approx(op, *lane, mode) is None \
                        and within(op, lane[0], have, mode):
                    t["within_bound"] += 1
                    continue
                if have != want and op in check_translated.APPROXIMATE and check_translated.within_bound(have, want):
                    t["within_bound"] += 1
                    continue
                if have != want:
                    t["mismatches"] += 1
                    t["by_mode"][f"{mode:03x}"] = t["by_mode"].get(f"{mode:03x}", 0) + 1
                    # A few examples under each MODE value.
                    if t["by_mode"][f"{mode:03x}"] <= 4:
                        t["examples"].append({"mode": f"{mode:03x}", "sources": " ".join(f"{x:08x}" for x in lane),
                                              "native": f"{want:08x}", "direct": f"{have:08x}"})
    report = [{"instruction": op, "modes": len(t.pop("modes")), **t} for op, t in tally.items()]
    for op, reasons in refused.items():
        report.append({"instruction": op, "refused": "; ".join(reasons), "refused_modes": reasons})
    if digest(a.lowerer) != lower_sha:
        raise RuntimeError("lowerer changed during the comparison")
    receipt = {"scope": "Direct DXIL compared with native RDNA2 results over the selected effective MODEs",
               "source_isa": "gfx10.3", "native_device": device, "native": measured, "threads_per_group": threads,
               "family": a.family, "requested_modes": a.modes, "entry_mode": a.entry_mode, "f64_host": a.f64_host,
               "adapter": adapter["id"], "gfx_target_versions": targets,
               "hsa_override_gfx_version": env.get("HSA_OVERRIDE_GFX_VERSION"),
               "lowering_sha256": lower_sha, "kernel_sha256": digest(kernels_file), "guest_sha256": guest_sha256, "results": report}
    a.output.write_text(json.dumps(receipt, indent=1) + "\n")
    bad = 0
    for row in report:
        if "refused" in row:
            print(f"{row['instruction']}: refused: {row['refused']}")
        else:
            bad += row["mismatches"]
            print(f"{row['instruction']}: {row['modes']} modes, {row['compared']} words, {row['mismatches']} differ"
                  + (f", {row['within_bound']} within the card's bound" if row["within_bound"] else ""))
    return 1 if bad or refused else 0


if __name__ == "__main__":
    sys.exit(main())
