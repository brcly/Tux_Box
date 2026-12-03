#!/usr/bin/env python3
"""Run the float arithmetic family natively under every MODE value.

Builds float.hip and host.c, runs each instruction on an RDNA2 GPU under all
1024 MODE[9:0] values over the inputs of the Vulkan receipt
(vulkan_float.py), derives which MODE bits change any result, and compares
rdna2_float.rdna2() on every combination of those bits. The receipt keeps a
hash of the results under each combination and the words under MODE 0xc0,
the translator's starting value. Needs ROCm (hipcc and the HSA runtime).
"""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from check_model import build  # noqa: E402
from rdna2_float import rdna2  # noqa: E402
from vulkan_float import LANES_PER_LINE, SEED, input_sets  # noqa: E402

# instruction: the Vulkan receipt's input set its sources come from
OPS = {**dict.fromkeys(["v_add_f32", "v_sub_f32", "v_mul_f32", "v_min_f32", "v_max_f32", "v_fmac_f32",
                        "v_fma_f32", "v_rndne_f32", "v_trunc_f32", "v_floor_f32", "v_ceil_f32", "v_cvt_f32_i32",
                        "v_cvt_i32_f32", "v_cvt_u32_f32"], "f32"),
       "v_fma_mix_f32": "mix", "v_fma_mixlo_f16": "f32", "v_pk_fmac_f16": "f16",
       **dict.fromkeys(["v_mul_legacy_f32", "v_fmac_legacy_f32", "v_fma_legacy_f32"], "f32")}
REFUSED = ["v_mac_f32", "v_mad_f32", "v_madak_f32", "v_madmk_f32", "v_mac_legacy_f32", "v_mad_legacy_f32"]
ALL_MODES = range(1024)
START = 0xc0


def override(env):
    """The HSA environment for this machine. host.c and the code object are
    gfx1030; other RDNA2 parts (gfx1031 to gfx1036) run it when HSA is told
    to report gfx1030, which is the same instruction set."""
    versions = []
    for node in Path("/sys/class/kfd/kfd/topology/nodes").glob("*/properties"):
        fields = dict(line.split() for line in node.read_text().splitlines() if len(line.split()) == 2)
        versions.append(int(fields.get("gfx_target_version", 0)))
    if 100300 not in versions and any(100301 <= v <= 100306 for v in versions):
        return {**env, "HSA_OVERRIDE_GFX_VERSION": "10.3.0"}, [v for v in versions if v]
    return env, [v for v in versions if v]


def words(raw, n):
    """The low words of n 64-bit results."""
    return list(struct.unpack(f"<{2 * n}I", raw))[::2]


def native(host, code, work, op, lanes, env, modes=ALL_MODES):
    """Run one kernel over `lanes` under each of `modes`, by default every MODE
    value: the device name, the input records, the raw results and those of
    each mode, in order. The kernels read S0 from f, S1 from c and S2 from the
    low word of b."""
    records = work / f"{op}.in"
    records.write_bytes(b"".join(struct.pack("<QQII", 0, s2, s1, s0) for s0, s1, s2 in lanes))
    results = work / f"{op}.bin"
    run = subprocess.run([host, code, records, results, op] + [str(m) for m in modes],
                         check=True, capture_output=True, text=True, env=env)
    raw, n = results.read_bytes(), len(lanes)
    return run.stdout.strip(), records.read_bytes(), raw, [raw[8 * n * k:8 * n * (k + 1)] for k in range(len(modes))]


def mode_bits(per_mode):
    """The MODE bits that change any result, as a mask, and every combination of them."""
    bits = [b for b in range(10) if any(per_mode[m] != per_mode[m | 1 << b] for m in ALL_MODES if not m >> b & 1)]
    modes = [sum(c) for r in range(len(bits) + 1) for c in itertools.combinations([1 << b for b in bits], r)]
    return sum(1 << b for b in bits), sorted(modes)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rocm", type=Path, default=Path("/opt/rocm"))
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    if a.output.exists():
        ap.error("choose a fresh receipt")
    a.work.mkdir(parents=True, exist_ok=False)
    env, targets = override(os.environ)
    code, host = build(a.rocm, a.work, HERE / "float.hip")
    sets = input_sets()
    report, total = [], 0
    for op, kind in OPS.items():
        lanes, n = sets[kind], len(sets[kind])
        device, records, raw, per_mode = native(host, code, a.work, op, lanes, env)
        influence, modes = mode_bits(per_mode)
        mismatches, examples, hashes = 0, [], {}
        for mode in modes:
            observed = words(per_mode[mode], n)
            hashes[f"{mode:03x}"] = hashlib.sha256(struct.pack(f"<{n}I", *observed)).hexdigest()
            for lane, hw in zip(lanes, observed):
                want = rdna2(op, *lane, mode)
                if hw != want:
                    mismatches += 1
                    if len(examples) < 8:
                        examples.append({"mode": f"{mode:03x}", "sources": " ".join(f"{x:08x}" for x in lane),
                                         "native": f"{hw:08x}", "model": f"{want:08x}"})
        total += len(modes) * n
        start = words(per_mode[START], n)
        report.append({"instruction": op, "inputs": kind, "mode_bits_that_change_results": f"{influence:#05x}",
                       "modes_compared": len(modes), "comparisons": len(modes) * n, "mismatches": mismatches,
                       "examples": examples, "inputs_sha256": hashlib.sha256(records).hexdigest(),
                       "native_results_sha256": hashlib.sha256(raw).hexdigest(),
                       # Results under each combination of the bits that matter, the others clear.
                       "results_sha256_by_mode": hashes,
                       "mode_0c0": [" ".join(f"{w:08x}" for w in start[i:i + LANES_PER_LINE])
                                    for i in range(0, n, LANES_PER_LINE)]})
        print(f"{op}: MODE bits {influence:#05x}, {len(modes)} modes, {mismatches} mismatches", flush=True)
    receipt = {"scope": "Native RDNA2 execution of the float arithmetic family under all 1024 MODE[9:0] values, "
                        "over the Vulkan receipt's inputs, compared with rdna2_float.rdna2()",
               "device": device, "gfx_target_versions": targets,
               "hsa_override_gfx_version": env.get("HSA_OVERRIDE_GFX_VERSION"), "seed": SEED,
               "kernels_sha256": hashlib.sha256((HERE / "float.hip").read_bytes()).hexdigest(),
               "refused_by_the_gfx1030_assembler": REFUSED,
               "native_runs": sum(len(sets[k]) for k in OPS.values()) * len(ALL_MODES), "model_comparisons": total,
               "mismatches": sum(r["mismatches"] for r in report), "instructions": report}
    with a.output.open("x") as f:
        json.dump(receipt, f, indent=1)
        f.write("\n")
    print(f"{'PASS' if not receipt['mismatches'] else 'FAIL'} {total} model comparisons, {receipt['mismatches']} mismatches")
    raise SystemExit(1 if receipt["mismatches"] else 0)


if __name__ == "__main__":
    main()
