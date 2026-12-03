#!/usr/bin/env python3
"""Run the f32 compares natively under every MODE value.

Builds compare.hip and host.c, runs each v_cmp_*_f32 and v_cmpx_*_f32 on an
RDNA2 GPU under all 1024 MODE[9:0] values, derives which MODE bits change any
result, and compares rdna2_float.compare() on every combination of those
bits. The ordered and unordered conditions read the f32 inputs of the Vulkan
receipt (vulkan_float.py); v_cmp_class_f32 reads CLASS_LANES, every edge value
against every class bit. The receipt keeps a hash of the results under each
combination and the results under MODE 0xc0, the translator's starting value.
Needs ROCm (hipcc and the HSA runtime).
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from check_float import START, mode_bits, native, override, words  # noqa: E402
from check_model import build  # noqa: E402
from rdna2_float import CONDITIONS, COMPARE_RULES, compare  # noqa: E402
from vulkan_float import EDGE_F32, SEED, input_sets  # noqa: E402

# instruction: the input set its sources come from
OPS = {**{f"v_cmp_{c}_f32": "f32" for c in CONDITIONS}, "v_cmp_class_f32": "class",
       **{f"v_cmpx_{c}_f32": "f32" for c in CONDITIONS}, "v_cmpx_class_f32": "class"}
LANES_PER_LINE = 32


def class_lanes():
    """S0 every edge value, S1 each class bit alone and all ten; then seeded random masks to a multiple of 64."""
    lanes = [(x, mask, 0) for x in EDGE_F32 for mask in [1 << k for k in range(10)] + [0x3ff]]
    rng = random.Random(SEED ^ 0x636c6173)
    sources = [lane[0] for lane in input_sets()["f32"]]
    while len(lanes) % 64:
        lanes.append((rng.choice(sources), rng.getrandbits(32), 0))
    return lanes


def lane_sets():
    return {"f32": input_sets()["f32"], "class": class_lanes()}


def bits_line(results):
    """Results of 0 and 1 as a string of digits, lane order."""
    return "".join(str(r) for r in results)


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
    code, host = build(a.rocm, a.work, HERE / "compare.hip")
    sets = lane_sets()
    report, total = [], 0
    for op, kind in OPS.items():
        lanes, n = sets[kind], len(sets[kind])
        device, records, raw, per_mode = native(host, code, a.work, op, lanes, env)
        influence, modes = mode_bits(per_mode)
        mismatches, examples, hashes = 0, [], {}
        for mode in modes:
            observed = words(per_mode[mode], n)
            hashes[f"{mode:03x}"] = hashlib.sha256(bits_line(observed).encode()).hexdigest()
            for lane, hw in zip(lanes, observed):
                want = compare(op, lane[0], lane[1], mode)
                if hw != want:
                    mismatches += 1
                    if len(examples) < 8:
                        examples.append({"mode": f"{mode:03x}", "sources": f"{lane[0]:08x} {lane[1]:08x}",
                                         "native": hw, "model": want})
        total += len(modes) * n
        start = words(per_mode[START], n)
        report.append({"instruction": op, "inputs": kind, "mode_bits_that_change_results": f"{influence:#05x}",
                       "modes_compared": len(modes), "comparisons": len(modes) * n, "mismatches": mismatches,
                       "examples": examples, "inputs_sha256": hashlib.sha256(records).hexdigest(),
                       "native_results_sha256": hashlib.sha256(raw).hexdigest(),
                       # Results under each combination of the bits that matter, the others clear.
                       "results_sha256_by_mode": hashes,
                       "mode_0c0": [bits_line(start[i:i + LANES_PER_LINE]) for i in range(0, n, LANES_PER_LINE)]})
        print(f"{op}: MODE bits {influence:#05x}, {len(modes)} modes, {mismatches} mismatches", flush=True)
    receipt = {"scope": "Native RDNA2 execution of the f32 compares under all 1024 MODE[9:0] values, over the "
                        "Vulkan receipt's f32 inputs and the class lanes, compared with rdna2_float.compare()",
               "device": device, "gfx_target_versions": targets,
               "hsa_override_gfx_version": env.get("HSA_OVERRIDE_GFX_VERSION"), "seed": SEED,
               "kernels_sha256": hashlib.sha256((HERE / "compare.hip").read_bytes()).hexdigest(),
               "model_rules": sorted(COMPARE_RULES),
               "native_runs": sum(len(sets[k]) for k in OPS.values()) * 1024, "model_comparisons": total,
               "mismatches": sum(r["mismatches"] for r in report), "instructions": report}
    with a.output.open("x") as f:
        json.dump(receipt, f, indent=1)
        f.write("\n")
    print(f"{'PASS' if not receipt['mismatches'] else 'FAIL'} {total} model comparisons, {receipt['mismatches']} mismatches")
    raise SystemExit(1 if receipt["mismatches"] else 0)


if __name__ == "__main__":
    main()
