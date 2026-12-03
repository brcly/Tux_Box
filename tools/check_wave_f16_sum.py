#!/usr/bin/env python3
"""A half-precision DPP wave sum, compared word for word with the translator's rounding."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.frosty_gpu_guest import run_gpu_guest
from project_tuxbox.dxil_store import COMPUTE_FLAGS

WORDS = 384
START = 96


def f16_to_f32(bits):
    return struct.unpack("<e", struct.pack("<H", bits & 0xffff))[0]


def f16_rne(value):
    """`tb_f16_cvt(x, false)`, the rounding each `v_add_f16` step uses."""
    def u32(bits):
        return bits & 0xffffffff

    word = struct.unpack("<I", struct.pack("<f", value))[0]
    sign = (word >> 16) & 0x8000
    magnitude = word & 0x7fffffff
    nearest = 1
    rounded = (magnitude >> 13) - 0x1c000
    remainder = magnitude & 0x1fff
    rounded += nearest & (int(remainder > 0x1000) | (int(remainder == 0x1000) & rounded & 1))
    shift = (126 - (magnitude >> 23)) & 31
    mantissa = (magnitude & 0x7fffff) | 0x800000
    quotient = mantissa >> shift
    lost = mantissa & ((1 << shift) - 1)
    half = 1 << ((shift - 1) & 31)
    quotient += nearest & (int(lost > half) | (int(lost == half) & quotient & 1))
    result = u32(sign | quotient)

    def select(current, replacement, when):
        mask = u32(0 - int(when))
        return u32(current ^ (u32(current ^ replacement) & mask))

    result = select(result, sign, magnitude < 0x33000000)
    result = select(result, sign | (rounded & 0xffff), magnitude >= 0x38800000)
    # `0x7c00u - uint(rtz)` and `0x477ff000u - 0x1000u * uint(rtz)` with rtz false.
    result = select(result, sign | 0x7c00, magnitude >= 0x477ff000)
    result = select(result, sign | 0x7c00, magnitude == 0x7f800000)
    result = select(result, sign | 0x7e00 | ((magnitude >> 13) & 0x3ff), magnitude > 0x7f800000)
    return result & 0xffff


def f16_add(left, right):
    return f16_rne(f16_to_f32(left) + f16_to_f32(right))


def wave_sum(values):
    """The lowered butterfly: four neighbour steps, a row exchange, then the other half."""
    width = len(values)

    def apply(partner):
        return [f16_add(values[partner(lane)], values[lane]) for lane in range(width)]

    values = apply(lambda lane: lane ^ 1)
    values = apply(lambda lane: (lane & ~3) | ((lane ^ 2) & 2))
    values = apply(lambda lane: (lane & ~7) | ((lane ^ 4) & 4))
    values = apply(lambda lane: lane ^ 15)
    exchanged = [values[((lane & ~15) ^ 16)] for lane in range(width)]
    values = [f16_add(exchanged[lane], values[lane]) for lane in range(width)]
    if width == 64:
        upper = values[0x20]
        values = [f16_add(upper, values[lane]) for lane in range(width)]
    return values[0]


def inputs(width):
    rng = random.Random(0x46313600 + width)
    full = (1 << width) - 1
    masks = [full, 1, 1 << (width - 1), full & 0xaaaaaaaaaaaaaaaa]
    if width == 64:
        masks.append(0xffffffff)
    while len(masks) < 8:
        masks.append(rng.getrandbits(width))
    # Finite halves, including ties and values whose sum is not exact in f32's
    # larger precision until it is rounded back.
    pool = [0x0000, 0x8000, 0x3c00, 0x3c01, 0x3400, 0x3800, 0xc000, 0x4200, 0x0001, 0xfbff]
    for index, mask in enumerate(masks):
        values = [pool[(lane + index) % len(pool)] if index < 2 else rng.choice(pool) for lane in range(width)]
        yield index, mask, values


def expected(width, mask, values):
    active = [((mask >> lane) & 1) for lane in range(width)]
    summed = wave_sum([value if bit else 0 for value, bit in zip(values, active)])
    seed = [0x76540000 + lane for lane in range(WORDS)]
    seed[START:START + width] = values
    seed[START + width:START + 2 * width] = active
    want = seed.copy()
    want[START + 2 * width:START + 3 * width] = [summed] * width
    return struct.pack(f"<{WORDS}I", *seed), struct.pack(f"<{WORDS}I", *want)


def instrument(hlsl, width):
    initial = "    v0 = gtid.x; v1 = gtid.y; v2 = gtid.z;"
    ends = re.findall(r"    // 0x[0-9a-f]+ s_endpgm", hlsl)
    if hlsl.count(initial) != 1 or hlsl.count("tb_f16_rne(f16tof32(") < 5 or len(ends) != 1:
        raise ValueError("unexpected half-precision sum")
    hlsl = hlsl.replace(initial, f"    v0 = output[gtid.x]; v1 = gtid.y; v2 = gtid.z;\n"
                         f"    exec_lo = output[{width}u + gtid.x] & 1u;")
    hlsl = hlsl.replace(ends[0], f"    output[{2 * width}u + gtid.x] = s7;\n" + ends[0])
    return "RWBuffer<uint> output : register(u0);\n" + hlsl


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("emitter", "provider", "proton", "prefix", "compiler-dir", "dxc", "dxv", "work", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--width", type=int, choices=(32, 64), required=True)
    args = parser.parse_args(argv)
    if args.work.exists() or args.output.exists():
        parser.error("fresh work/output required")
    args.work.mkdir(parents=True)
    with TemporaryDirectory(dir=args.work) as tmp:
        trial = Path(tmp)
        emitted = subprocess.check_output([args.emitter, str(args.width)], text=True, timeout=15)
        source = trial / "sum.hlsl"
        source.write_text(instrument(emitted, args.width))
        blob = trial / "sum.cso"
        # Both widths carry [WaveSize(N)], which DXC accepts from shader model 6.6.
        subprocess.run([args.dxc, "-T", "cs_6_6", "-E", "main", *COMPUTE_FLAGS,
                        "-Fo", blob, source], check=True, timeout=30)
        subprocess.run([args.dxv, blob], check=True, timeout=30)
        want = {}
        for index, mask, values in inputs(args.width):
            name = f"sum{index:02}"
            seed, want[name] = expected(args.width, mask, values)
            (trial / f"{name}.seed").write_bytes(seed)
            (trial / f"{name}.cso").hardlink_to(blob)
            # [WaveSize(64)] needs a device that can create a 64-lane wave.
            # The compute guest skips the case when the device's maximum is smaller.
            if args.width == 64:
                (trial / f"{name}.minwave").write_text("64\n")
        (trial / "cases.txt").write_text("".join(f"{name} 0 uint 1\n" for name in want))
        exe, status, fields = run_gpu_guest(
            ROOT / "tools/reference/independent-shaders/compute.cpp", "wave-f16-sum.exe", trial, args.work,
            args.proton, args.prefix, args.provider, args.compiler_dir, extra_env={"TUXBOX_NULL_PIPELINES": "0"})
        lanes = int(fields.get("wave_lanes_max") or 0)
        skipped = [name for name in want if fields.get(f"{name}_skipped") == str(args.width)]
        rows = []
        for name, reference in want.items():
            if name in skipped:
                rows.append({"case": name, "matched": True, "skipped": True})
                continue
            data = (trial / f"{name}.bin").read_bytes() if (trial / f"{name}.bin").is_file() else b""
            row = {"case": name, "matched": data == reference}
            if data != reference:
                row.update(expected=reference.hex(), actual=data.hex())
            rows.append(row)
        partial = bool(skipped) and len(skipped) != len(want)
        # A 32-lane device cannot build the WaveSize(64) pipeline. Skipping every
        # case there is the result; a device that reports 64 lanes must match.
        skipped_ok = args.width == 64 and len(skipped) == len(want) and 0 < lanes < 64
        compared = [row for row in rows if not row.get("skipped")]
        report = dict(
            schema=1,
            scope="Native half-precision DPP wave sum; each step rounds the way v_add_f16 does",
            passed=status == 0 and fields.get("adapter") == args.adapter and not partial
            and (skipped_ok or (not skipped and all(row["matched"] for row in compared))),
            adapter=fields.get("adapter"), width=args.width, guest_exit=status,
            cases=len(compared), skipped=len(skipped), wave_lanes_max=lanes,
            compared_words=len(compared) * WORDS, result_words=len(compared) * args.width,
            emitter_sha256=digest(args.emitter), dxc_sha256=digest(args.dxc), dxv_sha256=digest(args.dxv),
            provider_sha256=digest(args.provider), guest_sha256=digest(exe),
            shader_sha256=digest(blob), rows=rows)
        if fields.get("error"):
            report["error"] = fields["error"]
        with args.output.open("x") as stream:
            json.dump(report, stream, indent=2)
            stream.write("\n")
    failed = sum(not row["matched"] for row in rows)
    print(report["passed"], report["cases"], report["compared_words"], "failed", failed,
          "skipped", report["skipped"])
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
