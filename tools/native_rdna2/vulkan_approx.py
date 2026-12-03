#!/usr/bin/env python3
"""Record the approximate float instructions on a card through its Vulkan driver.

The route of vulkan_float.py, for the instructions of check_approx.py: each
entry of TABLE is a GLSL compute body the driver's compiler turns into the
instruction, sometimes with others around it. `record` builds it under each
SPIR-V float mode and runs it over check_approx.py's inputs: the fixed f32
words of approx_inputs.py, v_ldexp_f32's exponents and all 65,536 halves. It
refuses when the disassembly lacks the instruction, and keeps the
instructions between the shader's load and its store, so the receipt says
what ran: the compiler multiplies an angle by 1/(2 pi) before a sine or
cosine, which take turns, and under DenormPreserve scales a denormal source
around v_rcp_f32, v_rsq_f32, v_sqrt_f32 and v_log_f32. The f16 lanes carry
check_approx.py's destination word, so every hash can be set against the
hashes of evidence/native-rdna2-approx.json. Then it runs the dense sweeps of
approx_inputs.SWEEPS under the default mode.

The receipt keeps a hash of each run's output words, the words of the f32
forms under the default mode, and where another mode's differ. `--words`
saves every run's raw words, to compare two cards. `verify` runs it all
again and compares. Needs what vulkan_float.py needs.
"""
import argparse
from array import array
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import approx_inputs as inputs  # noqa: E402
from check_approx import lanes_of  # noqa: E402
import vulkan_float as vf  # noqa: E402

HALF = "o[i] = packFloat2x16(f16vec2(%s, h2.y));"
# instruction: GLSL body. a and b are the lane's first two words as f32; h0 and
# h2 are its first and third as f16vec2.
TABLE = {
    "v_rcp_f32": "o[i] = floatBitsToUint(1.0 / a);",
    "v_rsq_f32": "o[i] = floatBitsToUint(inversesqrt(a));",
    "v_sqrt_f32": "o[i] = floatBitsToUint(sqrt(a));",
    "v_log_f32": "o[i] = floatBitsToUint(log2(a));",
    "v_exp_f32": "o[i] = floatBitsToUint(exp2(a));",
    "v_sin_f32": "o[i] = floatBitsToUint(sin(a));",
    "v_cos_f32": "o[i] = floatBitsToUint(cos(a));",
    "v_ldexp_f32": "o[i] = floatBitsToUint(ldexp(a, floatBitsToInt(b)));",
    "v_rcp_f16": HALF % "1.0hf / h0.x",
    "v_rsq_f16": HALF % "inversesqrt(h0.x)",
    "v_sqrt_f16": HALF % "sqrt(h0.x)",
    "v_log_f16": HALF % "log2(h0.x)",
    "v_exp_f16": HALF % "exp2(h0.x)",
    "v_sin_f16": HALF % "sin(h0.x)",
    "v_cos_f16": HALF % "cos(h0.x)",
}
# The instructions whose default-mode words the receipt keeps.
KEPT = [name for name in TABLE if name.endswith("_f32") and name != "v_ldexp_f32"]
SWEEP_CHUNK = 1 << 20


def records(lanes):
    flat = array("I", [w for lane in lanes for w in lane])
    return flat.tobytes()


def sequence(lines):
    """The instructions between the shader's last load and its store, without waits and address arithmetic."""
    first = max(i for i, line in enumerate(lines) if line.startswith("buffer_load"))
    last = next(i for i, line in enumerate(lines) if line.startswith("buffer_store"))
    return [line for line in lines[first + 1:last] if not line.startswith(("s_", "v_lshl"))]


def run(card, name, spv, lanes):
    raw, lines = card.run_raw(spv, records(lanes), len(lanes), 1)
    if name not in [vf.stripped(line.split()[0]) for line in lines]:
        emitted = vf.float_alu([vf.stripped(line.split()[0]) for line in lines])
        raise RuntimeError(f"{name}: not in the disassembly; the compiler emitted "
                           f"{', '.join(emitted) or 'no float instruction'} instead")
    return array("I", raw), sequence(lines)


def measure(card, only, sweeps, words_dir):
    report = {}
    for name, body in TABLE.items():
        if only and name not in only:
            continue
        lanes, modes, seen = lanes_of(name), {}, {}
        for mode, decorations in vf.MODES.items():
            output, ran = run(card, name, card.build(f"{name}-{mode}", body, decorations), lanes)
            entry = {"sequence": ran, "outputs_sha256": hashlib.sha256(output.tobytes()).hexdigest()}
            key = output.tobytes()
            if key in seen:
                entry["same_outputs_as"] = seen[key]
            else:
                seen[key] = mode
                if words_dir:
                    (words_dir / f"{name}-{mode}.bin").write_bytes(key)
                if name in KEPT and mode == "default":
                    entry["outputs"] = vf.lines_of(output, 1)
                elif name in KEPT:
                    entry["differs_from_default"] = {f"{lanes[i][0]:08x}": f"{w:08x}" for i, (w, d) in
                                                     enumerate(zip(output, seen_default)) if w != d}
            if mode == "default":
                seen_default = output
            modes[mode] = entry
        report[name] = {"lanes": len(lanes), "inputs_sha256": hashlib.sha256(records(lanes)).hexdigest(),
                        "glsl": body, "modes": modes}
        if sweeps and name in inputs.SWEEPS:
            report[name]["sweep"] = sweep(card, name, body, words_dir)
        print(f"{name}: " + ", ".join(f"{m} {'= ' + e['same_outputs_as'] if 'same_outputs_as' in e else 'recorded'}"
                                      for m, e in modes.items()) + (", swept" if "sweep" in report[name] else ""),
              flush=True)
    return report


def sweep(card, name, body, words_dir):
    """Every word of the instruction's sweep under the default mode: one hash, in order."""
    spv, whole, ran = card.build(f"{name}-sweep", body, []), hashlib.sha256(), None
    out = (words_dir / f"{name}-sweep.bin").open("wb") if words_dir else None
    count = 0
    for first, total in inputs.SWEEPS[name]:
        for start in range(first, first + total, SWEEP_CHUNK):
            n = min(SWEEP_CHUNK, first + total - start)
            given = array("I", bytes(12 * n))
            given[0::3] = array("I", range(start, start + n))
            raw, lines = card.run_raw(spv, given.tobytes(), n, 1)
            ran = ran or sequence(lines)
            if sequence(lines) != ran:
                raise RuntimeError(f"{name}: the sweep's shader changed between runs")
            whole.update(raw)
            count += n
            if out:
                out.write(raw)
    if out:
        out.close()
    return {"ranges": [f"{first:08x}+{total:#x}" for first, total in inputs.SWEEPS[name]], "lanes": count,
            "sequence": ran, "outputs_sha256": whole.hexdigest()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("record", "verify"))
    ap.add_argument("--evidence", type=Path, default=HERE.parents[1] / "evidence/native-rdna2-vulkan-approx.json")
    ap.add_argument("--device", type=int, help="Vulkan device index (default: the first RDNA 2 card)")
    ap.add_argument("--only", action="append", help="record or verify only this instruction (repeatable); "
                    "record replaces its entry in the receipt")
    ap.add_argument("--no-sweeps", action="store_true", help="skip the dense sweeps")
    ap.add_argument("--words", type=Path, help="also save each run's raw output words in this directory")
    ap.add_argument("--not-rdna2", action="store_true", help="record on another card, marked as not RDNA 2")
    ap.add_argument("--replace", action="store_true", help="overwrite an existing receipt")
    a = ap.parse_args()
    if a.action == "verify" and not a.evidence.exists():
        ap.error(f"no receipt at {a.evidence}")
    reason = vf.missing()
    if reason:
        print(f"SKIP: {reason}")
        return 0
    if a.words:
        a.words.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as td:
        try:
            card = vf.Card(Path(td), a.device)
            facts = vf.provenance(card, a.not_rdna2)
        except (LookupError, subprocess.CalledProcessError) as error:
            detail = getattr(error, "stderr", "") or ""
            print(f"SKIP: {error} {detail.strip()[-300:]}".rstrip())
            return 0
        try:
            report = measure(card, a.only, not a.no_sweeps, a.words)
        except RuntimeError as error:
            print(f"REFUSED: {error}")
            return 1
    if a.action == "record":
        if a.evidence.exists() and not (a.replace or a.only):
            ap.error(f"{a.evidence} exists; pass --replace")
        if a.only:
            report = {**json.loads(a.evidence.read_text())["instructions"], **report}
        receipt = {"scope": "The approximate float instructions as the Vulkan driver's compiler emits them, run "
                            "natively over check_approx.py's inputs under each SPIR-V float mode; hashes of the "
                            "output words, and the words of the f32 forms",
                   "tool": "tools/native_rdna2/vulkan_approx.py", "seed": inputs.SEED, "device": facts,
                   "sources_sha256": hashlib.sha256((HERE / "vulkan.c").read_bytes() + vf.SHADER.encode()).hexdigest(),
                   "modes": {m: [f"{mode} {width}" for mode, width in d] for m, d in vf.MODES.items()},
                   "instructions": report}
        a.evidence.write_text(json.dumps(receipt, indent=1) + "\n")
        print(f"recorded {len(report)} instructions under {len(vf.MODES)} modes to {a.evidence}")
        return 0
    saved = json.loads(a.evidence.read_text())
    differ = [f"{k}: {saved['device'].get(k)} then, {facts[k]} now" for k in ("device_id", "driver_info")
              if saved["device"].get(k) != facts[k]]
    for name, entry in report.items():
        then = saved["instructions"][name]
        differ += [f"{name} {mode}: outputs or emitted instructions differ" for mode, now in entry["modes"].items()
                   if now != then["modes"][mode]]
        if "sweep" in entry and entry["sweep"] != then.get("sweep"):
            differ.append(f"{name} sweep: outputs or emitted instructions differ")
    for line in differ:
        print("DIFFERENT " + line)
    print(f"{'FAIL' if differ else 'PASS'} {len(report)} instructions under {len(vf.MODES)} modes")
    return int(bool(differ))


if __name__ == "__main__":
    raise SystemExit(main())
