#!/usr/bin/env python3
"""Run VOP3 CLAMP, OMOD and source modifiers natively under every MODE value.

Builds float_forms.hip and host.c, runs each form on an RDNA2 GPU under all
1024 MODE[9:0] values, derives which MODE bits change any result, and
compares rdna2_float.form() on every combination of those bits. The inputs
are those of check_float.py plus lanes aimed at the modifiers: NaN results
from each route, zeros of both signs, results OMOD overflows or makes
denormal, and values on both sides of 0 and 1.

The receipt is compact. For each form it keeps the MODE bits that matter, a
hash of the aimed lanes' results under every combination of them, a hash of
all results under MODE[7:0] = 0xc0 with each value of bits 8 and 9 (DX10
clamp and IEEE), and a few cases under those four values, so
tests/test_native_rdna2_float_forms.py can check the model without a GPU.
Needs ROCm (hipcc and the HSA runtime).
"""
import argparse
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import struct
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from check_float import START, mode_bits, native, override, words  # noqa: E402
from check_model import build  # noqa: E402
from rdna2_float import form, rdna2  # noqa: E402
from vulkan_float import SEED, input_sets  # noqa: E402

RESULT = ["clamp", "mul2", "mul4", "div2", "clamp_mul2", "clamp_mul4", "clamp_div2"]
# The label is the kernel's name: the instruction, then its modifiers (see rdna2_float.modifiers).
FORMS = [f"{op}_{mods}" for op in ("v_add_f32", "v_sub_f32", "v_mul_f32", "v_mul_legacy_f32", "v_fmac_f32",
                                    "v_fma_f32") for mods in RESULT]
FORMS += ["v_min_f32_clamp", "v_max_f32_clamp", "v_min_f32_mul2", "v_max_f32_div2",
          "v_fract_f32", "v_fract_f32_mul2", "v_fract_f32_div2",
          "v_cvt_f32_ubyte0_mul2", "v_cvt_f32_ubyte2_div2", "v_cvt_f32_ubyte3_clamp",
          *(f"v_mul_legacy_f32_{mods}" for mods in ("neg1", "neg2", "neg3", "abs1", "abs3", "neg2_clamp", "abs1_clamp")),
          "v_fmac_f32_neg1_clamp", "v_fmac_f32_abs2_clamp",
          "v_fma_mix_f32_clamp", "v_fma_mixlo_f16_clamp", "v_fma_mixhi_f16_clamp"]
# The encodings llvm-mc gives for gfx1030, with v1, v2 and v3 as sources: VOP3 CLAMP is
# bit 15 of the first word and OMOD bits 28:27 of the second (1 mul:2, 2 mul:4, 3 div:2);
# VOP3P CLAMP is bit 15 of the first word.
ENCODINGS = {
    "v_add_f32_e64 v0, v1, v2 clamp": "d5038000 02020501",
    "v_add_f32_e64 v0, v1, v2 mul:2": "d5030000 0a020501",
    "v_add_f32_e64 v0, v1, v2 mul:4": "d5030000 12020501",
    "v_add_f32_e64 v0, v1, v2 div:2": "d5030000 1a020501",
    "v_fmac_f32_e64 v0, |v1|, -v2 clamp mul:4": "d52b8100 52020501",
    "v_mul_legacy_f32_e64 v0, -v1, |v2| clamp": "d5078200 22020501",
    "v_fma_f32 v0, v1, v2, v3 clamp": "d54b8000 040e0501",
    "v_fma_mix_f32 v0, v1, v2, v3 op_sel_hi:[1,0,0] clamp": "cc208000 0c0e0501",
    "v_fma_mixlo_f16 v0, v1, v2, v3 clamp": "cc218000 040e0501",
    "v_fma_mixhi_f16 v0, v1, v2, v3 clamp": "cc228000 040e0501",
}
# Spellings the gfx1030 assembler refuses: OMOD before CLAMP, and OMOD on a VOP3P form.
REFUSED = ["v_add_f32_e64 v0, v1, v2 mul:2 clamp", "v_fma_mix_f32 v0, v1, v2, v3 op_sel_hi:[1,0,0] mul:2"]
ALL_MODES = range(1024)
# MODE[7:0] = 0xc0 with each value of DX10 clamp (bit 8) and IEEE (bit 9).
CONSOLE = [START | high for high in (0, 0x100, 0x200, 0x300)]
NEG_ZERO, ONE, INF, NINF, QNAN, SNAN = 0x80000000, 0x3f800000, 0x7f800000, 0xff800000, 0x7fc00000, 0x7f800001
# Results each modifier can change: zeros, denormals and the smallest normals, values on both
# sides of 0, 1/2 and 1 and of the OMOD overflow, the largest values, infinities and NaNs.
TARGETS = [0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x00200000, 0x00400000, 0x80400000, 0x00400001,
           0x007fffff, 0x00800000, 0x80800000, 0x00800001, 0x00800003, 0x00c00000, 0x00fffffe, 0x00ffffff,
           0x80ffffff, 0x01000000, 0x01000001, 0x3e800000, 0x3f000000, 0xbf000000, 0x3f000001, 0x3f400000,
           0x3f7fffff, 0xbf7fffff, 0x3f800000, 0xbf800000, 0x3f800001, 0x40000000, 0x40000001, 0x7e7fffff,
           0x7e800000, 0x7effffff, 0x7f000000, 0x7f7fffff, 0xff7fffff, 0x7f800000, 0xff800000, 0x7fc00000,
           0xffc12345, 0x7f800001, 0xffa00000, 0xb3000000, 0x33800000]
# The routes to a NaN result and to zeros, as (S0, S1, S2).
ROUTES = [(0, INF, ONE), (NEG_ZERO, INF, NEG_ZERO), (INF, 0, QNAN), (INF, NEG_ZERO, ONE),
          (INF, NINF, 0), (INF, INF, NINF), (NINF, NINF, INF), (0, QNAN, ONE), (0, SNAN, 0),
          (SNAN, 0, ONE), (NEG_ZERO, 0xffa00000, NEG_ZERO), (QNAN, ONE, SNAN), (ONE, ONE, SNAN),
          (0x3f000000, 0xbf800000, 0x3f000000), (0xbf800000, ONE, ONE), (0xc0000000, 0, NEG_ZERO),
          (0x7f7fffff, 0x40000000, 0xff7fffff), (0x7f7fffff, 0x40000000, 0), (0x00800000, 0x3f000000, 0),
          (0x80800000, 0x3f000000, NEG_ZERO), (0x00800000, 0x3f7fffff, 0), (0x00c00000, 0x3f000000, 0),
          (0x00800000, 0x3e800000, 0), (0x00400000, 0x40000000, 0), (0x3f800001, 0x3f800001, 0xbf800002)]
HALVES = [0x3c00, 0xbc00, 0x0000, 0x8000, 0x4000, 0x3800, 0x7e00, 0x7d00, 0xfc00]
# The receipt's cases: these values as the result before the modifiers, then three invalid operations.
# 0xb3000000 is just below zero, where a fraction rounds to 1.0.
CASE_VALUES = [QNAN, SNAN, NEG_ZERO, 0, 0x80800000, 0x00800000, 0x00400000, 0xb3000000, 0xbf000000, 0x3f400000,
               0x40000000, 0x3f800001, 0x7f000000, 0x7f7fffff, INF]
INVALID = [(0, INF, ONE), (INF, NINF, 0), (INF, INF, NINF)]
# For the mix form: 0 * inf, -inf * 0, and an f16 NaN source.
INVALID_MIX = [(0x0000, INF, NEG_ZERO), (0xfc00, 0, NEG_ZERO), (0x7d00, ONE, NEG_ZERO)]


def form_inputs():
    """The input sets, check_float.py's with lanes aimed at the modifiers after them,
    and where the aimed lanes start."""
    sets = input_sets()
    aimed = [lane for v in TARGETS for lane in ((v, NEG_ZERO, NEG_ZERO), (v, ONE, NEG_ZERO), (v, v, 0))] + ROUTES
    # Pad to whole waves with each target against others.
    k = 0
    while len(aimed) % 64:
        aimed.append((TARGETS[k % len(TARGETS)], TARGETS[(k + 1) % len(TARGETS)], TARGETS[(3 * k) % len(TARGETS)]))
        k += 1
    aimed_mix = [(h, v, NEG_ZERO) for h in HALVES for v in TARGETS]
    k = 0
    while len(aimed_mix) % 64:
        aimed_mix.append((HALVES[k % len(HALVES)], TARGETS[(5 * k) % len(TARGETS)], TARGETS[k % len(TARGETS)]))
        k += 1
    return ({"f32": sets["f32"] + aimed, "mix": sets["mix"] + aimed_mix},
            {"f32": len(sets["f32"]), "mix": len(sets["mix"])})


def kind(label):
    return "mix" if label.startswith("v_fma_mix_f32") else "f32"


# The receipt's case lanes: sources whose result, before the modifiers, is each of CASE_VALUES
# (an add of -0, a product with 1, the minimum of a value and itself, or a mix product of the
# f16 1.0), then three routes to a NaN.
CASES = {"sum": [(v, NEG_ZERO, NEG_ZERO) for v in CASE_VALUES] + INVALID,
         "product": [(v, ONE, NEG_ZERO) for v in CASE_VALUES] + INVALID,
         "extreme": [(v, v, 0) for v in CASE_VALUES] + INVALID,
         "mix": [(0x3c00, v, NEG_ZERO) for v in CASE_VALUES] + INVALID_MIX}


def case_kind(label):
    if kind(label) == "mix":
        return "mix"
    return "sum" if label.startswith(("v_add", "v_sub")) else "extreme" if label.startswith(("v_min", "v_max")) \
        else "product"


def digest(values):
    return hashlib.sha256(struct.pack(f"<{len(values)}I", *values)).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rocm", type=Path, default=Path("/opt/rocm"))
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--only", action="append", help="run only forms whose label contains this text (repeatable)")
    a = ap.parse_args()
    if a.output.exists():
        ap.error("choose a fresh receipt")
    forms = [f for f in FORMS if not a.only or any(text in f for text in a.only)]
    if not forms:
        ap.error("no form matches --only")
    a.work.mkdir(parents=True, exist_ok=False)
    env, targets = override(os.environ)
    code, host = build(a.rocm, a.work, HERE / "float_forms.hip")
    sets, first_aimed = form_inputs()
    report, total = [], 0
    # Forms that differ only in their result modifiers share the unmodified result.
    base = lru_cache(maxsize=1 << 20)(rdna2)
    for label in forms:
        lanes, n = sets[kind(label)], len(sets[kind(label)])
        first = first_aimed[kind(label)]
        device, records, raw, per_mode = native(host, code, a.work, label, lanes, env)
        influence, modes = mode_bits(per_mode)
        mismatches, examples, aimed = 0, [], []
        for mode in modes:
            observed = words(per_mode[mode], n)
            aimed += observed[first:]
            for lane, hw in zip(lanes, observed):
                want = form(label, *lane, mode, base=base)
                if hw != want:
                    mismatches += 1
                    if len(examples) < 8:
                        examples.append({"mode": f"{mode:03x}", "sources": " ".join(f"{x:08x}" for x in lane),
                                         "native": f"{hw:08x}", "model": f"{want:08x}"})
        total += len(modes) * n
        console = {mode: words(per_mode[mode], n) for mode in CONSOLE}
        index = {lane: i for i, lane in reversed(list(enumerate(lanes)))}
        shown = CASES[case_kind(label)]
        report.append({"form": label, "inputs": kind(label), "mode_bits_that_change_results": f"{influence:#05x}",
                       "modes_compared": len(modes), "comparisons": len(modes) * n, "mismatches": mismatches,
                       "examples": examples, "inputs_sha256": hashlib.sha256(records).hexdigest(),
                       "native_results_sha256": hashlib.sha256(raw).hexdigest(),
                       # The aimed lanes' results under each combination of the bits that matter, in order.
                       "aimed_results_sha256": digest(aimed),
                       "results_sha256": {f"{mode:03x}": digest(console[mode]) for mode in CONSOLE},
                       # The results of the lanes of `case_sources` under those four values.
                       "cases": {"sources": case_kind(label),
                                 **{f"{mode:03x}": " ".join(f"{console[mode][index[lane]]:08x}" for lane in shown)
                                    for mode in CONSOLE}}})
        print(f"{label}: MODE bits {influence:#05x}, {len(modes)} modes, {mismatches} mismatches", flush=True)
    receipt = {"scope": "Native RDNA2 execution of VOP3 CLAMP, OMOD and source modifiers on float instructions "
                        "under all 1024 MODE[9:0] values, compared with rdna2_float.form()",
               "device": device, "gfx_target_versions": targets,
               "hsa_override_gfx_version": env.get("HSA_OVERRIDE_GFX_VERSION"), "seed": SEED,
               "kernels_sha256": hashlib.sha256((HERE / "float_forms.hip").read_bytes()).hexdigest(),
               "encodings": ENCODINGS, "refused_by_the_gfx1030_assembler": REFUSED,
               "case_sources": {name: [" ".join(f"{x:08x}" for x in lane) for lane in lanes]
                                for name, lanes in CASES.items()},
               "native_runs": sum(len(sets[kind(f)]) for f in forms) * len(ALL_MODES), "model_comparisons": total,
               "mismatches": sum(r["mismatches"] for r in report), "forms": report}
    with a.output.open("x") as f:
        json.dump(receipt, f, indent=1)
        f.write("\n")
    print(f"{'PASS' if not receipt['mismatches'] else 'FAIL'} {total} model comparisons, {receipt['mismatches']} mismatches")
    raise SystemExit(1 if receipt["mismatches"] else 0)


if __name__ == "__main__":
    main()
