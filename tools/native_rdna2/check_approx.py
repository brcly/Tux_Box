#!/usr/bin/env python3
"""Run the approximate float instructions natively under every MODE value.

Builds approx.hip and host.c and runs v_rcp_f32, v_rcp_iflag_f32, v_rsq_f32,
v_sqrt_f32, v_log_f32, v_exp_f32, v_sin_f32, v_cos_f32, v_ldexp_f32 and the
f16 forms of the first seven on an RDNA2 GPU under all 1,024 MODE[9:0]
values, with check_float.py's runner. The f32 forms get the fixed inputs of
approx_inputs.py, v_ldexp_f32 those against every exponent that matters, and
the f16 forms every one of the 65,536 halves. It derives which MODE bits
change any result, then compares rdna2_float.approx() on every combination of
them: where the model gives a word it must be the card's, and where it gives
None (an f32 approximation) the word must be within rdna2_float.within()'s
bound. Then it runs the dense sweeps of approx_inputs.SWEEPS under the same
combinations and measures their error against the exact result.

The receipt keeps, for each instruction, the MODE bits that matter, a hash of
the results under each combination, the error statistics, the results of a
special-case table under each combination, and the raw words of a fixed
subset of the inputs under MODE 0xc0, so tests/test_native_rdna2_approx.py
can check the model without a GPU. Needs ROCm (hipcc and the HSA runtime).
"""
import argparse
from array import array
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import approx_inputs as inputs  # noqa: E402
from check_float import START, mode_bits, native, override  # noqa: E402
from check_model import build  # noqa: E402
import ieee_float as ieee  # noqa: E402
from rdna2_float import APPROX16, APPROX32, approx, exact, within  # noqa: E402

OPS = list(APPROX32) + ["v_ldexp_f32"] + list(APPROX16)
REFUSED = ["v_rcp_legacy_f32", "v_rsq_legacy_f32", "v_log_legacy_f32", "v_exp_legacy_f32", "v_rcp_clamp_f32",
           "v_rsq_clamp_f32"]
ALL_MODES = range(1024)
# The f16 kernels start their destination as S2; its high half shows what they keep.
HALF_DESTINATION = 0x5a5a5a5a
# The groups of approx_inputs.groups() whose words the receipt keeps under MODE 0xc0.
SHOWN = ("edges", "powers", "negative_powers", "near_one", "turns", "large_turns")
SPECIAL = [0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x007fffff, 0x807fffff, 0x00800000, 0x80800000,
           0x3f800000, 0xbf800000, 0x40000000, 0x40400000, 0x40800000, 0x3e800000, 0xbe800000, 0x3f000000,
           0xbf000000, 0x3e000000, 0x3ec00000, 0x40100000, 0x7e800000, 0x7e7fffff, 0x7f000000, 0x7f7fffff,
           0xff7fffff, 0x7f800000, 0xff800000, 0x7fc00000, 0xffc00000, 0x7f800001, 0xff800001, 0x7fa00000,
           0x7fc12345, 0x42fe0000, 0x42ff0000, 0x43000000, 0xc2fc0000, 0xc2fe0000, 0xc3150000, 0xc3160000,
           0x4b000000, 0x4b800000, 0x4b800001, 0xcb800001, 0x4c000000, 0x34000000, 0x33800000]
SPECIAL16 = [0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x0400, 0x8400, 0x3c00, 0xbc00, 0x4000, 0x4200, 0x3400,
             0xb400, 0x3800, 0xb800, 0x3000, 0x7bff, 0xfbff, 0x7c00, 0xfc00, 0x7e00, 0xfe00, 0x7c01, 0xfc01,
             0x7d00, 0x4c00, 0x4bff, 0xcc00, 0xce00, 0xce40, 0x6400, 0x6401]
SPECIAL_EXPONENTS = [(0x3f800000, 0), (0x3f800000, 127), (0x3f800000, 128), (0x3f800000, -126 & 0xffffffff),
                     (0x3f800000, -127 & 0xffffffff), (0x3f800000, -149 & 0xffffffff),
                     (0x3f800000, -150 & 0xffffffff), (0x3fffffff, -127 & 0xffffffff), (0x00000001, 149),
                     (0x00400000, 1), (0x7f7fffff, 1), (0x7f7fffff, 0x80000000), (0x00800000, 0x7fffffff),
                     (0x7fc00000, 1), (0x7f800001, 1), (0x7f800000, -1000 & 0xffffffff), (0x80000000, 5)]
SWEEP_CHUNK = 1 << 20


def digest(words):
    return hashlib.sha256(struct.pack(f"<{len(words)}I", *words)).hexdigest()


def low_words(raw):
    return array("I", raw)[::2]


def lanes_of(op):
    if op == "v_ldexp_f32":
        return [(a, b, 0) for a, b in inputs.exponents()]
    if op in APPROX16:
        return [(h, 0, HALF_DESTINATION) for h in inputs.halves()]
    return [(w, 0, 0) for w in inputs.edges()]


def special_lanes(op):
    if op == "v_ldexp_f32":
        return [(a, b, 0) for a, b in SPECIAL_EXPONENTS]
    if op in APPROX16:
        return [(h, 0, HALF_DESTINATION) for h in SPECIAL16]
    return [(w, 0, 0) for w in SPECIAL]


def run_modes(host, code, work, op, lanes, env, modes, step=256):
    """Run under `modes` in groups of `step`: the device, the records, a hash of all raw
    results in order, and the low words under each mode."""
    whole, per_mode = hashlib.sha256(), []
    for k in range(0, len(modes), step):
        device, records, raw, chunk = native(host, code, work, op, lanes, env, modes[k:k + step])
        whole.update(raw)
        per_mode += [low_words(r) for r in chunk]
    return device, records, whole.hexdigest(), per_mode


def double(op, x):
    """The exact result of an f32 instruction to double precision: within 2^-29 of an f32 ulp."""
    if op in ("v_rcp_f32", "v_rcp_iflag_f32"):
        return 1 / x
    if op == "v_rsq_f32":
        return 1 / math.sqrt(x)
    if op == "v_sqrt_f32":
        return math.sqrt(x)
    if op == "v_log_f32":
        return math.log2(x)
    if op == "v_exp_f32":
        return 2.0 ** x
    # sin is odd and cos even, so the fraction of |x| is exact.
    sign = -1.0 if x < 0 and op == "v_sin_f32" else 1.0
    t = abs(x) - math.floor(abs(x))
    if op == "v_cos_f32":
        t = (t + 0.25) % 1.0
    if t >= 0.5:
        t, sign = t - 0.5, -sign
    if t > 0.25:
        t = 0.5 - t
    return sign * (math.sin(2 * math.pi * t) if t <= 0.125 else math.cos(2 * math.pi * (0.25 - t)))


class Errors:
    """The error of f32 results against the exact result: in units in the last place of
    the exact value (2^(e - 23) for an exact value in [2^e, 2^(e+1))), against the correctly
    rounded word, and absolutely."""

    def __init__(self):
        self.count, self.total, self.worst, self.worst_input = 0, 0.0, 0.0, None
        self.low, self.high, self.absolute, self.trig = 0.0, 0.0, 0.0, False
        self.offsets = Counter()

    def add(self, op, sources, results):
        self.trig = op in ("v_sin_f32", "v_cos_f32")
        xs = struct.unpack(f"<{len(sources)}f", struct.pack(f"<{len(sources)}I", *sources))
        values = [double(op, x) for x in xs]
        rounded = array("I", array("f", values).tobytes())
        got = struct.unpack(f"<{len(results)}f", struct.pack(f"<{len(results)}I", *results))
        for word, x, value, near, hw, result in zip(sources, xs, values, rounded, got, results):
            if value == 0:
                continue
            ulp = math.ldexp(1.0, math.frexp(abs(value))[1] - 24)
            scaled = abs(value) / ulp
            if abs(scaled - math.floor(scaled) - 0.5) < 2.0 ** -20:
                # Close to a midpoint: decide the correctly rounded word exactly.
                magnitude = abs(exact(op, ieee.decode(word)[1] * (-1 if word >> 31 else 1)))
                near = ieee.encode(value < 0, magnitude)
            error = (hw - value) / ulp
            self.count += 1
            self.total += abs(error)
            self.low, self.high = min(self.low, error), max(self.high, error)
            self.absolute = max(self.absolute, abs(hw - value))
            if abs(error) > self.worst:
                self.worst, self.worst_input = abs(error), word
            self.offsets[(result & 0x7fffffff) - (near & 0x7fffffff)] += 1

    def report(self):
        if not self.count:
            return None
        return {"lanes": self.count, "correctly_rounded": self.offsets[0],
                "words_from_correctly_rounded": {str(k): v for k, v in sorted(self.offsets.items())},
                "max_ulps": round(self.worst, 6), "most_below_ulps": round(self.low, 6),
                "most_above_ulps": round(self.high, 6), "mean_abs_ulps": round(self.total / self.count, 6),
                # Sine and cosine are bound absolutely; their ulps near a zero crossing are large.
                "max_absolute_error_log2": round(math.log2(self.absolute), 4) if self.trig and self.absolute else None,
                "worst_input": f"{self.worst_input:08x}"}


def sweep(host, code, work, op, env, modes):
    """Every word of the op's sweep under `modes`: hashes by mode, and errors under MODE 0xc0."""
    words = inputs.sweep(op)
    hashes = {mode: hashlib.sha256() for mode in modes}
    errors = Errors()
    outside = 0
    for k in range(0, len(words), SWEEP_CHUNK):
        part = words[k:k + SWEEP_CHUNK]
        _, _, _, per_mode = native(host, code, work, f"{op}", [(w, 0, 0) for w in part], env, modes)
        for mode, raw in zip(modes, per_mode):
            hashes[mode].update(low_words(raw).tobytes())
        results = low_words(per_mode[modes.index(START)])
        errors.add(op, part, results)
        for w, r in zip(part, results):
            x = struct.unpack("<f", struct.pack("<I", w))[0]
            value = double(op, x)
            # Only an exact result can have a word of the model's; the rest are held to the bound.
            want = approx(op, w, 0, 0, START) if struct.unpack("<f", struct.pack("<f", value))[0] == value else None
            outside += r != want if want is not None else not within_fast(op, w, r)
    return {"ranges": [f"{first:08x}+{count:#x}" for first, count in inputs.SWEEPS[op]], "lanes": len(words),
            "results_sha256_by_mode": {f"{m:03x}": h.hexdigest() for m, h in hashes.items()},
            "outside_model": outside, "errors": errors.report()}


def within_fast(op, word, result):
    """within() for a normal source with a normal result, by double arithmetic where the
    answer is clear and exactly where it is close."""
    x = struct.unpack("<f", struct.pack("<I", word))[0]
    got = struct.unpack("<f", struct.pack("<I", result))[0]
    value = double(op, x)
    if op in ("v_sin_f32", "v_cos_f32"):
        margin = abs(got - value) / 2.0 ** -22 - 1
    else:
        ulp = math.ldexp(1.0, math.frexp(abs(value))[1] - 24)
        margin = abs(got - value) / ulp - 1
    if margin < -2.0 ** -20:
        return got == 0 or (got < 0) == (value < 0)
    if margin > 2.0 ** -20:
        return False
    return within(op, word, result, START)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rocm", type=Path, default=Path("/opt/rocm"))
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--only", action="append", help="run only instructions whose name contains this text")
    ap.add_argument("--no-sweeps", action="store_true", help="skip the dense sweeps")
    a = ap.parse_args()
    if a.output.exists():
        ap.error("choose a fresh receipt")
    ops = [op for op in OPS if not a.only or any(text in op for text in a.only)]
    if not ops:
        ap.error("no instruction matches --only")
    a.work.mkdir(parents=True, exist_ok=False)
    env, targets = override(os.environ)
    code, host = build(a.rocm, a.work, HERE / "approx.hip")
    groups = inputs.groups()
    shown = {w for g in SHOWN for w in groups[g]}
    report, total = [], 0
    for op in ops:
        lanes = lanes_of(op)
        device, records, whole, per_mode = run_modes(host, code, a.work, op, lanes, env, list(ALL_MODES))
        influence, modes = mode_bits([digest(w) for w in per_mode])
        # Each combination of the bits that matter with the others clear, and MODE 0xc0.
        modes = sorted({*modes, START})
        mismatches, outside, examples, hashes = 0, 0, [], {}
        errors = Errors()
        for mode in modes:
            observed = per_mode[mode]
            hashes[f"{mode:03x}"] = hashlib.sha256(observed.tobytes()).hexdigest()
            approximated = []
            for lane, hw in zip(lanes, observed):
                want = approx(op, *lane, mode)
                bad = hw != want if want is not None else not within(op, lane[0], hw, mode)
                if want is None and mode == START:
                    approximated.append((lane[0], hw))
                if bad:
                    mismatches += want is not None
                    outside += want is None
                    if len(examples) < 8:
                        examples.append({"mode": f"{mode:03x}", "sources": " ".join(f"{x:08x}" for x in lane[:2]),
                                         "native": f"{hw:08x}", "model": "bound" if want is None else f"{want:08x}"})
            if approximated:
                errors.add(op, [w for w, _ in approximated], [r for _, r in approximated])
        total += len(modes) * len(lanes)
        index = {lane: i for i, lane in reversed(list(enumerate(lanes)))}
        table = special_lanes(op)
        entry = {"instruction": op, "inputs": len(lanes), "mode_bits_that_change_results": f"{influence:#05x}",
                 "modes_compared": len(modes), "comparisons": len(modes) * len(lanes), "mismatches": mismatches,
                 "outside_bound": outside, "examples": examples,
                 "inputs_sha256": hashlib.sha256(records).hexdigest(), "native_results_sha256": whole,
                 # Results under each combination of the bits that matter, the others clear.
                 "results_sha256_by_mode": hashes,
                 "errors": errors.report(),
                 "special": {f"{mode:03x}": " ".join(f"{per_mode[mode][index[lane]]:08x}" for lane in table)
                             for mode in modes}}
        if op in APPROX32:
            words = [w for w in inputs.edges() if w in shown]
            entry["mode_0c0"] = " ".join(f"{per_mode[START][index[(w, 0, 0)]]:08x}" for w in words)
        if op in inputs.SWEEPS and not a.no_sweeps:
            entry["sweep"] = sweep(host, code, a.work, op, env, modes)
        report.append(entry)
        print(f"{op}: MODE bits {influence:#05x}, {len(modes)} modes, {mismatches} mismatches, {outside} outside "
              f"the bound" + (f", sweep {entry['sweep']['outside_model']} outside" if "sweep" in entry else ""),
              flush=True)
    failures = sum(r["mismatches"] + r["outside_bound"] + r.get("sweep", {}).get("outside_model", 0) for r in report)
    receipt = {"scope": "Native RDNA2 execution of the approximate float instructions under all 1024 MODE[9:0] "
                        "values, compared with rdna2_float.approx() and the bound of rdna2_float.within()",
               "device": device, "gfx_target_versions": targets,
               "hsa_override_gfx_version": env.get("HSA_OVERRIDE_GFX_VERSION"), "seed": inputs.SEED,
               "kernels_sha256": hashlib.sha256((HERE / "approx.hip").read_bytes()).hexdigest(),
               "refused_by_the_gfx1030_assembler": REFUSED,
               "shown_groups": list(SHOWN),
               "special_sources": [f"{w:08x}" for w in SPECIAL],
               "special_sources_f16": [f"{w:04x}" for w in SPECIAL16],
               "special_sources_ldexp": [f"{a:08x} {b:08x}" for a, b in SPECIAL_EXPONENTS],
               "native_runs": sum(len(lanes_of(op)) for op in ops) * len(ALL_MODES), "model_comparisons": total,
               "failures": failures, "instructions": report}
    with a.output.open("x") as f:
        json.dump(receipt, f, indent=1)
        f.write("\n")
    print(f"{'PASS' if not failures else 'FAIL'} {total} model comparisons, {failures} failures")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
