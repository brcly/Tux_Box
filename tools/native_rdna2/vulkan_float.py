#!/usr/bin/env python3
"""Record float instructions on an RDNA 2 card through its Vulkan driver.

Each entry of TABLE is a GLSL compute body that the driver's compiler turns
into one RDNA 2 instruction. `record` builds it under each SPIR-V float mode,
runs it with vulkan.c over fixed inputs and writes the card's raw output words
to a receipt, refusing when the compute shader's disassembly lacks the
instruction. `verify` runs it all again and compares bit for bit. It needs
glslc, spirv-dis, spirv-as, a C compiler, the Vulkan headers and a RADV
driver, whose RADV_DEBUG=shaders dump gives the disassembly.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from check_half_exact_gpu import EDGE_F16  # noqa: E402

SEED = 0x414c5531 ^ 0x56554c4b  # the ALU check's seed, mixed so the lanes are this tool's own
LANES_PER_LINE = 8

# PCI device IDs of RDNA 2 (gfx103x) parts: Navi 21-24 and the APUs.
RDNA2_RANGES = [(0x73A0, 0x73FF), (0x7420, 0x743F)]
RDNA2_APUS = {0x163F: "Van Gogh", 0x1435: "Sephiroth", 0x1681: "Rembrandt", 0x164E: "Raphael", 0x1506: "Mendocino"}

# Float modes: SPIR-V execution modes added to the shader, as (mode, bit width).
MODES = {
    "default": [],
    "denorm-preserve": [("DenormPreserve", 32), ("DenormPreserve", 16)],
    "denorm-flush": [("DenormFlushToZero", 32), ("DenormFlushToZero", 16)],
    "rte": [("RoundingModeRTE", 32), ("RoundingModeRTE", 16)],
    "signed-zero-inf-nan": [("SignedZeroInfNanPreserve", 32), ("SignedZeroInfNanPreserve", 16)],
}

# instruction: (input set, output words per lane, GLSL body). a, b and c are
# the lane's three words as f32; h0, h1 and h2 are the same words as f16vec2.
TABLE = {
    "v_fmac_f32": ("f32", 1, "o[i] = floatBitsToUint(fma(a, b, c));"),
    # Keeping the addend live stops the compiler overwriting it, so the VOP3 form is used.
    "v_fma_f32": ("f32", 2, "o[2u * i] = floatBitsToUint(fma(a, b, c)); o[2u * i + 1u] = floatBitsToUint(c);"),
    "v_fma_mix_f32": ("mix", 1, "o[i] = floatBitsToUint(fma(float(h0.x), b, c));"),
    "v_fma_mixlo_f16": ("f32", 1, "o[i] = packFloat2x16(f16vec2(float16_t(fma(a, b, c)), 0.0hf));"),
    "v_pk_fmac_f16": ("f16", 1, "o[i] = packFloat2x16(fma(h0, h1, h2));"),
    "v_mul_f32": ("f32", 1, "o[i] = floatBitsToUint(a * b);"),
    "v_add_f32": ("f32", 1, "o[i] = floatBitsToUint(a + b);"),
    "v_sub_f32": ("f32", 1, "o[i] = floatBitsToUint(a - b);"),
    "v_min_f32": ("f32", 1, "o[i] = floatBitsToUint(min(a, b));"),
    "v_max_f32": ("f32", 1, "o[i] = floatBitsToUint(max(a, b));"),
    "v_rndne_f32": ("f32", 1, "o[i] = floatBitsToUint(roundEven(a));"),
    "v_trunc_f32": ("f32", 1, "o[i] = floatBitsToUint(trunc(a));"),
    "v_floor_f32": ("f32", 1, "o[i] = floatBitsToUint(floor(a));"),
    "v_ceil_f32": ("f32", 1, "o[i] = floatBitsToUint(ceil(a));"),
    "v_cvt_f32_i32": ("f32", 1, "o[i] = floatBitsToUint(float(int(u[3u * i])));"),
    "v_cvt_i32_f32": ("f32", 1, "o[i] = uint(int(a));"),
    "v_cvt_u32_f32": ("f32", 1, "o[i] = uint(a);"),
}

SHADER = """#version 460
#extension GL_EXT_shader_explicit_arithmetic_types : require
layout(local_size_x = 64) in;
layout(binding = 0) readonly buffer I { uint u[]; };
layout(binding = 1) writeonly buffer O { uint o[]; };
void main() {
    uint i = gl_GlobalInvocationID.x;
    float a = uintBitsToFloat(u[3u * i]), b = uintBitsToFloat(u[3u * i + 1u]), c = uintBitsToFloat(u[3u * i + 2u]);
    f16vec2 h0 = unpackFloat2x16(u[3u * i]), h1 = unpackFloat2x16(u[3u * i + 1u]), h2 = unpackFloat2x16(u[3u * i + 2u]);
    %s
}
"""
WAVE = SHADER % "o[i] = gl_SubgroupSize;"
WAVE = WAVE.replace("#extension", "#extension GL_KHR_shader_subgroup_basic : require\n#extension", 1)

# Signed zeros, denormals, normal and integer limits, infinities, quiet and
# signaling NaNs with payloads, halves and ties, values near 1.
EDGE_F32 = [0x00000000, 0x80000000, 0x00000001, 0x807fffff, 0x00400000, 0x00800000, 0x80800000, 0x7f7fffff,
            0xff7fffff, 0x7f800000, 0xff800000, 0x7fc00000, 0xffc12345, 0x7f800001, 0xffa00000, 0x3f800000,
            0xbf800000, 0x3f000000, 0xbfc00000, 0x40200000, 0x3f800001, 0x33800000, 0x4b000000, 0x4b7fffff,
            0x4f000000, 0xcf000001, 0x4f800000, 0x7e800000]
# Products whose fused and separately rounded sums differ, ties of the sum,
# zero signs, invalid operations, and integers that round when converted.
SPECIAL_F32 = [(0x3f800001, 0x3f800001, 0xbf800002), (0x3f800001, 0x3f800001, 0xbf800000),
               (0x7f7fffff, 0x40000000, 0xff7fffff), (0x00000001, 0x3f000000, 0x00000000),
               (0x00800000, 0x3f000000, 0x00000000), (0x00800001, 0x3f000000, 0x80000000),
               (0x7f800000, 0x00000000, 0x3f800000), (0x7f800000, 0x3f800000, 0xff800000),
               (0x3f800000, 0x33800000, 0x3f800000), (0x3f800000, 0x33800001, 0x3f800000),
               (0x3f800000, 0x34000000, 0x3f800000), (0x3f800000, 0xb3800000, 0x3f800000),
               (0x80000000, 0x3f800000, 0x00000000), (0x80000000, 0x3f800000, 0x80000000),
               (0x3f800000, 0xbf800000, 0x3f800000), (0x7fa00000, 0x3f800000, 0x00000000),
               (0xffc00001, 0x7fc00000, 0x00000000), (0x3f800000, 0x7f800001, 0xffc00002),
               (0x01000001, 0x3effffff, 0x00000000), (0x01000003, 0x3f7fffff, 0x00000000),
               (0x7fffffff, 0x4effffff, 0x00000000), (0xffffffff, 0xcf000000, 0x00000000),
               (0x7fffffc0, 0x3f7fffff, 0x007fffff), (0x7fffff40, 0xbf7fffff, 0x807fffff),
               (0x00ffffff, 0x4f7fffff, 0x3f7fffff), (0x7f000000, 0x7f000000, 0xff800000),
               (0x0d800000, 0x32000000, 0x00000000), (0x0d800000, 0x31ffffff, 0x00000000),
               (0x3fc00000, 0x00800000, 0x80800000), (0x4b400001, 0x3f000000, 0x4b400000),
               (0xc0000000, 0x00400001, 0x00000000), (0x3f7fffff, 0x3f800001, 0xbf800000),
               # Just below the smallest normal: exact with an unbounded exponent, or rounding up to it.
               (0x00800000, 0x3f7fffff, 0x00000000), (0x00800001, 0x3f7ffffe, 0x80000000),
               (0x80800000, 0x80800000, 0x80800000), (0x3f800000, 0x80800000, 0x00000001)]


def to_bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def input_sets():
    """Lanes of three words: the edges against each other, then a seeded random block."""
    rng = random.Random(SEED)
    f32 = [(x, y, EDGE_F32[(i + j) % len(EDGE_F32)]) for i, x in enumerate(EDGE_F32)
           for j, y in enumerate(EDGE_F32)] + SPECIAL_F32
    while len(f32) < 1024:
        pick = rng.random()
        if pick < 0.5:  # ordinary magnitudes, as the ALU check draws them
            lane = [to_bits(rng.uniform(-1, 1) * 2.0 ** rng.randint(-30, 30)) for _ in range(3)]
        elif pick < 0.75:  # an addend that cancels most of the product
            x, y = (to_bits(rng.uniform(-2, 2)) for _ in range(2))
            lane = [x, y, to_bits(-struct.unpack("<f", struct.pack("<I", x))[0] *
                                  struct.unpack("<f", struct.pack("<I", y))[0])]
        else:
            lane = [rng.getrandbits(32) for _ in range(3)]
        f32.append(tuple(lane))
    n = len(EDGE_F16)
    pairs = [(x, y) for x in range(n) for y in range(n)]
    f16 = [tuple(EDGE_F16[(x + k * y) % n] | EDGE_F16[(y + k * x + k) % n] << 16 for k in range(3))
           for x, y in pairs]
    mix = [(EDGE_F16[x % n] | EDGE_F16[(x * 7 + 3) % n] << 16, EDGE_F32[y], EDGE_F32[(x + y) % len(EDGE_F32)])
           for x in range(n) for y in range(len(EDGE_F32))]
    def half():
        return rng.choice(EDGE_F16) if rng.random() < 0.3 else rng.getrandbits(16)
    while len(f16) < 768:
        f16.append(tuple(half() | half() << 16 for _ in range(3)))
    while len(mix) < 768:
        mix.append((half() | half() << 16, *rng.choice(f32[len(f32) - 256:])[1:]))
    return {"f32": f32, "f16": f16, "mix": mix}


def with_modes(text, modes):
    """SPIR-V assembly with the execution modes and their capabilities added."""
    lines = text.splitlines()
    entry = next(i for i, line in enumerate(lines) if "OpEntryPoint" in line)
    point = lines[entry].split()[2]
    caps = sorted({mode for mode, _ in modes})
    first = next(i for i, line in enumerate(lines) if "OpCapability" in line)
    lines[first:first] = [f"OpCapability {mode}" for mode in caps]
    entry += len(caps)
    lines[entry + 1:entry + 1] = [f"OpExecutionMode {point} {mode} {width}" for mode, width in modes]
    return "\n".join(lines) + "\n"


def stripped(mnemonic):
    return re.sub(r"_(e32|e64|dpp|sdwa)$", "", mnemonic)


def compute_disassembly(dump):
    """Instruction mnemonics of the compute shader in a RADV_DEBUG=shaders dump."""
    match = re.search(r"Compute Shader\ndisasm:\n(.*?)\n\n", dump + "\n\n", re.S)
    if not match:
        raise RuntimeError("no compute shader disassembly in the driver's dump; is the driver RADV?")
    lines = [" ".join(line.split(";")[0].split()) for line in match.group(1).splitlines() if line.startswith("\t")]
    return [line for line in lines if line]


def is_rdna2(device_id):
    """Decided from the PCI device ID; the driver's name for the chip is only reported."""
    if any(low <= device_id <= high for low, high in RDNA2_RANGES):
        return True, f"PCI device ID {device_id:#06x} is in an RDNA 2 discrete range"
    if device_id in RDNA2_APUS:
        return True, f"PCI device ID {device_id:#06x} is the RDNA 2 {RDNA2_APUS[device_id]} APU"
    return False, f"PCI device ID {device_id:#06x} is not on the RDNA 2 list"


def fields(text):
    return dict(line.split("=", 1) for line in text.splitlines() if "=" in line)


class Card:
    def __init__(self, work, device):
        self.work, self.device = work, device
        self.runner = work / "vulkan"
        subprocess.run(["cc", "-O2", "-Wall", str(HERE / "vulkan.c"), "-lvulkan", "-o", str(self.runner)],
                       check=True, capture_output=True, text=True)
        listed = subprocess.run([str(self.runner), "list"], check=True, capture_output=True, text=True).stdout
        devices = [fields(block) for block in listed.split("\n\n") if block.strip()]
        if device is None:
            device = next((int(d["device"]) for d in devices if is_rdna2(int(d["device_id"], 16))[0]), 0)
        if device >= len(devices):
            raise LookupError(f"no Vulkan device {device}")
        self.device, self.facts = device, devices[device]

    def build(self, name, body, modes):
        source = self.work / f"{name}.comp"
        source.write_text(SHADER % body if body else WAVE)
        spv = source.with_suffix(".spv")
        subprocess.run(["glslc", "-O", "--target-env=vulkan1.2", str(source), "-o", str(spv)],
                       check=True, capture_output=True, text=True)
        text = subprocess.run(["spirv-dis", "--raw-id", str(spv)], check=True, capture_output=True, text=True).stdout
        spv.with_suffix(".spvasm").write_text(with_modes(text, modes))
        subprocess.run(["spirv-as", "--target-env", "vulkan1.2", str(spv.with_suffix(".spvasm")), "-o", str(spv)],
                       check=True, capture_output=True, text=True)
        return spv

    def run(self, spv, lanes, words):
        raw, lines = self.run_raw(spv, b"".join(struct.pack("<3I", *lane) for lane in lanes), len(lanes), words)
        return list(struct.unpack(f"<{len(raw) // 4}I", raw)), lines

    def run_raw(self, spv, records, lanes, words):
        """The output bytes and the disassembly for `lanes` input records of three words."""
        given, taken = self.work / "inputs.bin", self.work / "outputs.bin"
        given.write_bytes(records)
        env = {**os.environ, "RADV_DEBUG": "shaders,nocache", "MESA_SHADER_CACHE_DISABLE": "true"}
        done = subprocess.run([str(self.runner), str(self.device), str(spv), str(given), str(taken),
                               str(lanes * words), str(lanes)],
                              check=True, capture_output=True, text=True, env=env)
        return taken.read_bytes(), compute_disassembly(done.stdout + done.stderr)


def lines_of(words, per_lane):
    step = LANES_PER_LINE * per_lane
    return [" ".join(f"{w:08x}" for w in words[i:i + step]) for i in range(0, len(words), step)]


def float_alu(emitted):
    return sorted({m for m in emitted if m.startswith("v_") and re.search(r"_(f16|f32|f64)$|_f32_|_f16_", m)})


def measure(card, only=None):
    sets, report = input_sets(), {}
    for name, (kind, words, body) in TABLE.items():
        if only and name not in only:
            continue
        modes, seen = {}, {}
        for mode, decorations in MODES.items():
            output, lines = card.run(card.build(f"{name}-{mode}", body, decorations), sets[kind], words)
            emitted = [stripped(line.split()[0]) for line in lines]
            if name not in emitted:
                raise RuntimeError(f"{name} ({mode}): not in the disassembly; the compiler emitted "
                                   f"{', '.join(float_alu(emitted)) or 'no float instruction'} instead")
            # The float instructions in the program, and the target as the driver wrote it.
            entry = {"float_instructions": float_alu(emitted),
                     "disassembly": [line for line in lines if stripped(line.split()[0]) == name]}
            key = tuple(output)
            if key in seen:
                entry["same_outputs_as"] = seen[key]
            else:
                seen[key] = mode
                entry["outputs"] = lines_of(output, words)
            modes[mode] = entry
        report[name] = {"inputs": kind, "words_per_lane": words, "glsl": body, "modes": modes}
        print(f"{name}: " + ", ".join(f"{m} {'= ' + e['same_outputs_as'] if 'same_outputs_as' in e else 'recorded'}"
                                      for m, e in modes.items()), flush=True)
    return sets, report


def provenance(card, allow_other):
    rdna2, reason = is_rdna2(int(card.facts["device_id"], 16))
    if not card.facts["driver_name"].lower().startswith("radv"):
        raise LookupError(f"driver {card.facts['driver_name']} gives no disassembly; RADV is needed")
    if not rdna2 and not allow_other:
        raise LookupError(f"{card.facts['name']}: {reason}. Pass --not-rdna2 to record it anyway")
    wave, _ = card.run(card.build("wave", None, []), [(0, 0, 0)] * 64, 1)
    keep = ("name", "vendor_id", "device_id", "driver_name", "driver_info", "driver_version", "api_version")
    floats = {k: card.facts[k] == "1" for k in card.facts if k.startswith("float")}
    return {"rdna2": rdna2, "rdna2_decided_by": reason, **{k: card.facts[k] for k in keep},
            "subgroup_size_reported": int(card.facts["subgroup_size"]), "wave_size_observed": sorted(set(wave)),
            "float_controls": floats, "glslc": tool_version("glslc"), "spirv_as": tool_version("spirv-as")}


def tool_version(name):
    return subprocess.run([name, "--version"], capture_output=True, text=True).stdout.splitlines()[0].strip()


def missing():
    for tool in ("glslc", "spirv-dis", "spirv-as", "cc"):
        if not shutil.which(tool):
            return f"{tool} is not installed"
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("record", "verify"))
    ap.add_argument("--evidence", type=Path, default=HERE.parents[1] / "evidence/native-rdna2-vulkan-float.json")
    ap.add_argument("--device", type=int, help="Vulkan device index (default: the first RDNA 2 card)")
    ap.add_argument("--only", action="append", help="record or verify only this instruction (repeatable); "
                    "record replaces its entry in the receipt")
    ap.add_argument("--not-rdna2", action="store_true", help="record on another card, marked as not RDNA 2")
    ap.add_argument("--replace", action="store_true", help="overwrite an existing receipt")
    a = ap.parse_args()
    if a.action == "verify" and not a.evidence.exists():
        ap.error(f"no receipt at {a.evidence}")
    reason = missing()
    if reason:
        print(f"SKIP: {reason}")
        return 0
    with TemporaryDirectory() as td:
        try:
            card = Card(Path(td), a.device)
            facts = provenance(card, a.not_rdna2)
        except (LookupError, subprocess.CalledProcessError) as error:
            detail = getattr(error, "stderr", "") or ""
            print(f"SKIP: {error} {detail.strip()[-300:]}".rstrip())
            return 0
        try:
            sets, report = measure(card, a.only)
        except RuntimeError as error:
            print(f"REFUSED: {error}")
            return 1
    if a.action == "record":
        if a.evidence.exists() and not (a.replace or a.only):
            ap.error(f"{a.evidence} exists; pass --replace")
        if a.only:
            report = {**json.loads(a.evidence.read_text())["instructions"], **report}
        used = sorted({entry["inputs"] for entry in report.values()})
        receipt = {"scope": "RDNA 2 float instructions as the Vulkan driver's compiler emits them, run natively "
                            "over fixed inputs under each SPIR-V float mode; raw output words",
                   "tool": "tools/native_rdna2/vulkan_float.py", "seed": SEED, "device": facts,
                   "sources_sha256": hashlib.sha256((HERE / "vulkan.c").read_bytes() + SHADER.encode()).hexdigest(),
                   "modes": {m: [f"{mode} {width}" for mode, width in d] for m, d in MODES.items()},
                   "inputs": {k: [" ".join(f"{w:08x}" for w in lane) for lane in sets[k]] for k in used},
                   "instructions": report}
        a.evidence.write_text(json.dumps(receipt, indent=1) + "\n")
        print(f"recorded {len(report)} instructions under {len(MODES)} modes to {a.evidence}")
        return 0
    saved = json.loads(a.evidence.read_text())
    differ = [f"{k}: {saved['device'].get(k)} then, {facts[k]} now" for k in ("device_id", "driver_info")
              if saved["device"].get(k) != facts[k]]
    for name, entry in report.items():
        for mode, now in entry["modes"].items():
            then = saved["instructions"][name]["modes"][mode]
            if now != then:
                differ.append(f"{name} {mode}: outputs or emitted instructions differ")
    for line in differ:
        print("DIFFERENT " + line)
    print(f"{'FAIL' if differ else 'PASS'} {len(report)} instructions under {len(MODES)} modes")
    return int(bool(differ))


if __name__ == "__main__":
    raise SystemExit(main())
