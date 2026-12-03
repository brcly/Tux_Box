#!/usr/bin/env python3
"""Record the f32 compares on a card through its Vulkan driver.

The route of vulkan_float.py, for the instructions of check_compare.py: each
entry of TABLE is a GLSL compute body the driver's compiler should turn into
the compare, then a select of 1 or 0. `record` builds it under each SPIR-V
float mode and runs it over the f32 inputs of vulkan_float.py;
v_cmp_class_f32 gets the mask its GLSL implies (CLASS_MASK). GLSL cannot
name most conditions, so where the compiler emits another instruction (a
swapped condition, say) the receipt says which compares ran and keeps no
results for it; the other entries are still recorded. The receipt keeps
the 0 and 1 results of each run, as digits. `verify` runs it all again and
compares. Needs what vulkan_float.py needs.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from check_compare import LANES_PER_LINE, bits_line, lane_sets  # noqa: E402
import vulkan_float as vf  # noqa: E402

SELECT = "o[i] = (%s) ? 1u : 0u;"
# instruction: (input set, GLSL condition). a and b are the lane's first two words as f32.
TABLE = {
    "v_cmp_lt_f32": ("f32", "a < b"),
    "v_cmp_le_f32": ("f32", "a <= b"),
    "v_cmp_gt_f32": ("f32", "a > b"),
    "v_cmp_ge_f32": ("f32", "a >= b"),
    "v_cmp_eq_f32": ("f32", "a == b"),
    "v_cmp_neq_f32": ("f32", "a != b"),
    "v_cmp_lg_f32": ("f32", "a < b || a > b"),
    "v_cmp_nlt_f32": ("f32", "!(a < b)"),
    "v_cmp_nle_f32": ("f32", "!(a <= b)"),
    "v_cmp_ngt_f32": ("f32", "!(a > b)"),
    "v_cmp_nge_f32": ("f32", "!(a >= b)"),
    "v_cmp_nlg_f32": ("f32", "!(a < b || a > b)"),
    "v_cmp_o_f32": ("f32", "!isnan(a) && !isnan(b)"),
    "v_cmp_u_f32": ("f32", "isnan(a) || isnan(b)"),
    # isinf(a) is v_cmp_class_f32 with the mask of -inf and +inf (CLASS_MASK).
    "v_cmp_class_f32": ("f32", "isinf(a)"),
}
# v_cmp_class_f32's mask for each class body, as compare() takes it in S1.
CLASS_MASK = {"isinf(a)": 0x204}


def measure(card, only):
    sets, report = lane_sets(), {}
    for name, (kind, condition) in TABLE.items():
        if only and name not in only:
            continue
        lanes, modes, seen, body = sets[kind], {}, {}, SELECT % condition
        for mode, decorations in vf.MODES.items():
            output, lines = card.run(card.build(f"{name}-{mode}", body, decorations), lanes, 1)
            emitted = [vf.stripped(line.split()[0]) for line in lines]
            if name not in emitted:
                # Recorded as what ran instead; no words.
                modes[mode] = {"not_emitted": True, "compares": sorted({m for m in emitted if m.startswith("v_cmp")})}
                continue
            entry = {"disassembly": [line for line in lines if vf.stripped(line.split()[0]) == name],
                     "float_instructions": vf.float_alu(emitted)}
            key = tuple(output)
            if key in seen:
                entry["same_outputs_as"] = seen[key]
            else:
                seen[key] = mode
                entry["outputs"] = [bits_line(output[i:i + LANES_PER_LINE])
                                    for i in range(0, len(output), LANES_PER_LINE)]
            modes[mode] = entry
        report[name] = {"inputs": kind, "glsl": body, "modes": modes}
        print(f"{name}: " + ", ".join(f"{m} " + ("not emitted" if e.get("not_emitted") else
                                                 "= " + e["same_outputs_as"] if "same_outputs_as" in e else "recorded")
                                      for m, e in modes.items()), flush=True)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("record", "verify"))
    ap.add_argument("--evidence", type=Path, default=HERE.parents[1] / "evidence/native-rdna2-vulkan-compare.json")
    ap.add_argument("--device", type=int, help="Vulkan device index (default: the first RDNA 2 card)")
    ap.add_argument("--only", action="append", help="record or verify only this instruction (repeatable); "
                    "record replaces its entry in the receipt")
    ap.add_argument("--not-rdna2", action="store_true", help="record on another card, marked as not RDNA 2")
    ap.add_argument("--replace", action="store_true", help="overwrite an existing receipt")
    a = ap.parse_args()
    if a.action == "verify" and not a.evidence.exists():
        ap.error(f"no receipt at {a.evidence}")
    reason = vf.missing()
    if reason:
        print(f"SKIP: {reason}")
        return 0
    with TemporaryDirectory() as td:
        try:
            card = vf.Card(Path(td), a.device)
            facts = vf.provenance(card, a.not_rdna2)
        except (LookupError, subprocess.CalledProcessError) as error:
            detail = getattr(error, "stderr", "") or ""
            print(f"SKIP: {error} {detail.strip()[-300:]}".rstrip())
            return 0
        report = measure(card, a.only)
    if a.action == "record":
        if a.evidence.exists() and not (a.replace or a.only):
            ap.error(f"{a.evidence} exists; pass --replace")
        if a.only:
            report = {**json.loads(a.evidence.read_text())["instructions"], **report}
        receipt = {"scope": "The f32 compares as the Vulkan driver's compiler emits them, run natively over "
                            "vulkan_float.py's f32 inputs under each SPIR-V float mode; 1 where the condition held",
                   "tool": "tools/native_rdna2/vulkan_compare.py", "seed": vf.SEED, "device": facts,
                   "sources_sha256": hashlib.sha256((HERE / "vulkan.c").read_bytes() + vf.SHADER.encode()).hexdigest(),
                   "modes": {m: [f"{mode} {width}" for mode, width in d] for m, d in vf.MODES.items()},
                   "class_masks": {k: f"{v:#05x}" for k, v in CLASS_MASK.items()},
                   "instructions": report}
        a.evidence.write_text(json.dumps(receipt, indent=1) + "\n")
        emitted = sum(not e.get("not_emitted") for r in report.values() for e in r["modes"].values())
        print(f"recorded {len(report)} instructions, {emitted} runs that held the instruction, to {a.evidence}")
        return 0
    saved = json.loads(a.evidence.read_text())
    differ = [f"{k}: {saved['device'].get(k)} then, {facts[k]} now" for k in ("device_id", "driver_info")
              if saved["device"].get(k) != facts[k]]
    for name, entry in report.items():
        then = saved["instructions"][name]
        differ += [f"{name} {mode}: outputs or emitted instructions differ" for mode, now in entry["modes"].items()
                   if now != then["modes"][mode]]
    for line in differ:
        print("DIFFERENT " + line)
    print(f"{'FAIL' if differ else 'PASS'} {len(report)} instructions under {len(vf.MODES)} modes")
    return int(bool(differ))


if __name__ == "__main__":
    raise SystemExit(main())
