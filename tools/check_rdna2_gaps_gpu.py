#!/usr/bin/env python3
"""LLVM-assembled RDNA 2 ALU, dot, DS/LDS (32/64-bit), FP64 arith, div, and trig_preop checks on GPU."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from check_packed_integer_gpu import assemble, digest, load_input, translate
from frosty_gpu_guest import run_gpu_guest

INIT = (0x13572468, 0x24681357, 0x35792468, 0x468a3579, 0x579b468a)
GROUPS, STRIDE, START = 6, 28, 96


def f32_bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def f32_val(u):
    return struct.unpack("<f", struct.pack("<I", u & 0xffffffff))[0]


def f64_bits(x):
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def f64_val(u):
    return struct.unpack("<d", struct.pack("<Q", u & 0xffffffffffffffff))[0]


def f16_val(u):
    return struct.unpack("<e", struct.pack("<H", u & 0xffff))[0]


def f16_bits(x):
    return struct.unpack("<H", struct.pack("<e", x))[0]


def s16(u):
    u &= 0xffff
    return u - 0x10000 if u >= 0x8000 else u


def s8(u):
    u &= 0xff
    return u - 0x100 if u >= 0x80 else u


def s4(u):
    u &= 0xf
    return u - 0x10 if u >= 0x8 else u


def s32(u):
    u &= 0xffffffff
    return u - 0x100000000 if u >= 0x80000000 else u


def s64(u):
    u &= 0xffffffffffffffff
    return u - (1 << 64) if u >= (1 << 63) else u


def u64(lo, hi):
    return (lo & 0xffffffff) | ((hi & 0xffffffff) << 32)


def split64(v):
    v &= 0xffffffffffffffff
    return [v & 0xffffffff, (v >> 32) & 0xffffffff]


def fp64_fma_ref(a_bits, b_bits, c_bits):
    from fractions import Fraction
    def to_frac(bits):
        s = -1 if (bits >> 63) else 1
        e = (bits >> 52) & 0x7ff
        m = bits & ((1 << 52) - 1)
        if e == 0:
            return Fraction(s * m, 1 << 1074)
        return Fraction(s * ((1 << 52) | m)) * (Fraction(2) ** (e - 1075))
    val = to_frac(a_bits) * to_frac(b_bits) + to_frac(c_bits)
    if val == 0:
        sp = ((a_bits >> 63) ^ (b_bits >> 63)) & 1
        sc = (c_bits >> 63) & 1
        return 0x8000000000000000 if (sp == 1 and sc == 1) else 0
    return f64_bits(float(val))


def ref_trig_preop(s0_bits, s1):
    from decimal import Decimal, getcontext
    getcontext().prec = 500
    def atan_inv(n, terms=400):
        x = Decimal(1) / Decimal(n)
        s = x
        for k in range(1, terms):
            x /= Decimal(n * n)
            t = x / Decimal(2 * k + 1)
            s = s - t if k % 2 else s + t
        return s
    pi = Decimal(16) * atan_inv(5) - Decimal(4) * atan_inv(239)
    scaled = int((Decimal(2) / pi) * Decimal(1 << 1216))
    e0 = (s0_bits >> 52) & 0x7ff
    shift = (s1 & 31) * 53 + max(0, e0 - 1077)
    r = 0
    for j in range(53):
        pos = shift + j
        bit = (scaled >> (1215 - pos)) & 1 if pos < 1216 else 0
        r = (r << 1) | bit
    scale = -53 - shift + (128 if e0 >= 1968 else 0)
    return f64_bits(math.ldexp(float(r), scale))


def instrument(text, n_in, n_out):
    marker = "[numthreads(1, 1, 1)]"
    text = text.replace(marker, "RWStructuredBuffer<uint> output : register(u0);\n" + marker)
    for j in range(n_in):
        text = load_input(text, 4 + j, INIT[j], f"output[{STRIDE}u * gid.x + {j}u]")
    stores = "".join(f"    output[{STRIDE}u * gid.x + {n_in + i}u] = v{10 + i};\n" for i in range(n_out))
    return text.rstrip()[:-1] + stores + "}\n"


def case_alu_ds32_program():
    lines = [f"v_mov_b32 v{4 + j}, {v:#x}" for j, v in enumerate(INIT)]
    lines += [
        "v_mov_b32 v8, 0",
        "v_dot2_f32_f16 v10, v4, v5, v6",
        "v_dot2_i32_i16 v11, v4, v5, v6",
        "v_dot4_u32_u8 v12, v4, v5, v6",
        "v_dot8_i32_i4 v13, v4, v5, v6",
        "v_log_f16_e32 v14, v4",
        "v_mov_b32 v15, 0x1234",
        "v_mad_i64_i32 v[16:17], vcc_lo, v4, v5, v[6:7]",
        "v_cndmask_b32_e64 v15, 0, 1, vcc_lo",
        "v_mov_b32 v18, 0",
        "ds_write_b32 v8, v4",
        "ds_sub_rtn_u32 v19, v8, v5",
        "ds_inc_rtn_u32 v20, v8, v6",
        "ds_cmpst_rtn_b32 v21, v8, v20, v5",
        "ds_wrap_rtn_b32 v22, v8, v4, v6",
        "ds_read_b32 v23, v8",
        "s_endpgm",
    ]
    return lines


def ref_alu_ds32(v):
    v4, v5, v6, v7, _ = v
    d_f16 = f32_bits(f16_val(v4) * f16_val(v5) + f16_val(v4 >> 16) * f16_val(v5 >> 16) + f32_val(v6))
    d_i16 = (s16(v4) * s16(v5) + s16(v4 >> 16) * s16(v5 >> 16) + s32(v6)) & 0xffffffff
    d_u8 = (sum(((v4 >> (8 * i)) & 0xff) * ((v5 >> (8 * i)) & 0xff) for i in range(4)) + v6) & 0xffffffff
    d_i4 = (sum(s4(v4 >> (4 * i)) * s4(v5 >> (4 * i)) for i in range(8)) + s32(v6)) & 0xffffffff
    h_log = f16_bits(math.log2(f16_val(v4))) & 0xffff
    prod = s32(v4) * s32(v5)
    acc = (u64(v6, v7) - (1 << 64)) if (v7 & 0x80000000) else u64(v6, v7)
    mad = prod + acc
    # Unsigned low/high plus signed MSB overflow against (phi ^ hi) & (ch ^ hi).
    phi = ((prod >> 32) & 0xffffffff)
    lo = (prod + v6) & 0xffffffff
    carry = 1 if (prod & 0xffffffff) + v6 >= (1 << 32) else 0
    hi = (phi + v7 + carry) & 0xffffffff
    ov = 1 if (((phi ^ hi) & (v7 ^ hi)) >> 31) else 0
    lds = v4
    r19 = lds; lds = (lds - v5) & 0xffffffff
    r20 = lds; lds = 0 if lds >= v6 else (lds + 1) & 0xffffffff
    r21 = lds; lds = v5 if lds == r20 else lds
    r22 = lds; lds = ((lds - v4) if lds >= v4 else (lds + v6)) & 0xffffffff
    r23 = lds
    return [d_f16, d_i16, d_u8, d_i4, h_log, ov, mad & 0xffffffff, (mad >> 32) & 0xffffffff,
            0, r19, r20, r21, r22, r23]


def case_fp64_program():
    lines = [f"v_mov_b32 v{4 + j}, {v:#x}" for j, v in enumerate(INIT)]
    lines += [
        "v_add_f64 v[10:11], v[4:5], v[6:7]",
        "v_mul_f64 v[12:13], v[4:5], v[6:7]",
        "v_fma_f64 v[14:15], v[4:5], v[6:7], v[10:11]",
        "v_rcp_f64_e32 v[16:17], v[4:5]",
        "v_sqrt_f64_e32 v[18:19], v[4:5]",
        "v_div_scale_f64 v[20:21], vcc_lo, v[4:5], v[6:7], v[4:5]",
        "v_cndmask_b32_e64 v22, 0, 1, vcc_lo",
        "v_mov_b32 v23, 0",
        "v_div_fmas_f64 v[24:25], v[4:5], v[6:7], v[10:11]",
        "v_mov_b32 v29, 0xabcd0000",
        "v_div_fixup_f64 v[26:27], v[10:11], v[6:7], v[4:5]",
        "v_div_fixup_f32 v28, v4, v6, v5",
        "v_div_fixup_f16 v29, v4, v6, v5",
        "v_trig_preop_f64 v[30:31], v[4:5], v8",
        "s_endpgm",
    ]
    return lines


def ref_fp64(v):
    a_b, b_b = u64(v[0], v[1]), u64(v[2], v[3])
    a, b = f64_val(a_b), f64_val(b_b)
    add_b = f64_bits(a + b)
    mul_b = f64_bits(a * b)
    fma_b = fp64_fma_ref(a_b, b_b, add_b)
    rcp_b = f64_bits(1.0 / a)
    sqrt_b = f64_bits(math.sqrt(a))
    # Normal range inputs keep scale unchanged and VCC=0.
    vcc = 0
    fmas_b = fp64_fma_ref(a_b, b_b, add_b)
    sign_d = ((b_b >> 63) ^ (a_b >> 63)) & 1
    fix64_b = (add_b & 0x7fffffffffffffff) | (sign_d << 63)
    sign_f32 = ((v[2] >> 31) ^ (v[1] >> 31)) & 1
    fix32 = (v[0] & 0x7fffffff) | (sign_f32 << 31)
    s0_h, s1_h, s2_h = v[0] & 0xffff, v[2] & 0xffff, v[1] & 0xffff
    sign_f16 = (s1_h ^ s2_h) & 0x8000
    a1_h, a2_h = s1_h & 0x7fff, s2_h & 0x7fff
    if a2_h > 0x7c00:
        r16 = s2_h | 0x200
    elif a1_h > 0x7c00:
        r16 = s1_h | 0x200
    elif (a1_h == 0 and a2_h == 0) or (a1_h == 0x7c00 and a2_h == 0x7c00):
        r16 = 0xfe00
    elif a1_h == 0 or a2_h == 0x7c00:
        r16 = sign_f16 | 0x7c00
    elif a1_h == 0x7c00 or a2_h == 0:
        r16 = sign_f16
    else:
        r16 = sign_f16 | (s0_h & 0x7fff)
    fix16 = 0xabcd0000 | r16
    trig_b = ref_trig_preop(a_b, v[4])
    return (split64(add_b) + split64(mul_b) + split64(fma_b) + split64(rcp_b) +
            split64(sqrt_b) + split64(a_b) + [vcc, 0] + split64(fmas_b) +
            split64(fix64_b) + [fix32, fix16] + split64(trig_b))


def case_lds64_program():
    lines = [f"v_mov_b32 v{4 + j}, {v:#x}" for j, v in enumerate(INIT[:4])]
    lines += [
        "v_mov_b32 v8, 0",
        "ds_write_b64 v8, v[4:5]",
        "ds_add_rtn_u64 v[10:11], v8, v[6:7]",
        "ds_min_rtn_i64 v[12:13], v8, v[4:5]",
        "ds_condxchg32_rtn_b64 v[14:15], v8, v[6:7]",
        "ds_read_b64 v[16:17], v8",
        "s_endpgm",
    ]
    return lines


def ref_lds64(v):
    x0, x1 = u64(v[0], v[1]), u64(v[2], v[3])
    lds = x0
    r10 = lds; lds = (lds + x1) & 0xffffffffffffffff
    r12 = lds; lds = lds if s64(lds) <= s64(x0) else x0
    r14 = lds
    lo = (x1 & 0xffffffff) if (x1 & 0x80000000) else (lds & 0xffffffff)
    hi = ((x1 >> 32) & 0xffffffff) if (x1 & 0x8000000000000000) else ((lds >> 32) & 0xffffffff)
    lds = u64(lo, hi)
    return split64(r10) + split64(r12) + split64(r14) + split64(lds)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for n in ("emitter", "llvm-mc", "dxc", "dxv", "provider", "proton", "prefix", "compiler-dir", "work", "output"):
        ap.add_argument("--" + n, type=Path, required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--dispatches", type=int, default=4)
    a = ap.parse_args()
    if a.output.exists():
        ap.error("choose a fresh receipt")
    a.work.mkdir(parents=True, exist_ok=False)
    rng = random.Random(0x52444e32)
    rows, expected = [], {}
    with TemporaryDirectory(dir=a.work) as td:
        trial = Path(td)
        guest = ROOT / "tools/reference/independent-shaders/compute.cpp"
        (trial / "guest.cpp").write_text(guest.read_text())
        (trial / "context.h").write_text((guest.parent / "context.h").read_text().replace(
            '"../compute_buffers.h"', '"' + str(ROOT / "tools/reference/compute_buffers.h") + '"'))

        specs = [
            ("alu_ds32", case_alu_ds32_program, "cs_6_0", 5, 14, ref_alu_ds32),
            ("fp64_ops", case_fp64_program, "cs_6_0", 5, 22, ref_fp64),
            ("lds64_ops", case_lds64_program, "cs_6_6", 4, 8, ref_lds64),
        ]
        for cname, prog_fn, profile, n_in, n_out, ref_fn in specs:
            words = assemble(prog_fn(), a.llvm_mc)
            got = translate(a.emitter, words)
            got.check_returncode()
            source = instrument(got.stdout, n_in, n_out)
            for k in range(a.dispatches):
                label = f"{cname}_{k:02}"
                shader = trial / (label + ".hlsl")
                shader.write_text(source)
                blob = shader.with_suffix(".cso")
                subprocess.run([a.dxc, "-T", profile, "-E", "main", "-O3", "-Fo", blob, shader],
                               check=True, capture_output=True, timeout=60)
                subprocess.run([a.dxv, blob], check=True, capture_output=True, timeout=15)
                seed = [rng.getrandbits(32) for _ in range(384)]
                want = seed.copy()
                for lane in range(GROUPS):
                    if cname == "alu_ds32":
                        # Choose positive finite f16 values with well-defined log2 for lane v4,
                        # and exact binary fractions so dot2_f16 has identical rounding on all GPUs.
                        h0 = f16_bits(rng.choice([0.5, 1.0, 2.0, 4.0, 8.0, 16.0]))
                        h1 = f16_bits(rng.choice([0.5, 1.5, 2.5, 3.0]))
                        g0 = f16_bits(rng.choice([-15.5, -7.25, -1.75, -0.5, 0.25, 1.5, 3.75, 11.5]))
                        g1 = f16_bits(rng.choice([-12.5, -3.25, -0.75, 0.5, 1.25, 2.5, 4.0, 9.75]))
                        inputs = [h0 | (h1 << 16), g0 | (g1 << 16),
                                  f32_bits(rng.randint(-80, 80) / 8.0), rng.getrandbits(32), rng.getrandbits(32)]
                    elif cname == "fp64_ops":
                        da = f64_bits(rng.uniform(0.25, 100.0))
                        db = f64_bits(rng.choice((-1.0, 1.0)) * rng.uniform(0.25, 50.0))
                        inputs = split64(da) + split64(db) + [lane & 7]
                    else:
                        inputs = [rng.getrandbits(32) for _ in range(4)]
                    offset = START + STRIDE * lane
                    seed[offset:offset + n_in] = inputs[:n_in]
                    want[offset:offset + n_in] = inputs[:n_in]
                    want[offset + n_in:offset + n_in + n_out] = ref_fn(inputs)
                (trial / (label + ".seed")).write_bytes(struct.pack("<384I", *seed))
                expected[label] = struct.pack("<384I", *want)
                rows.append({"case": label, "emitted_sha256": hashlib.sha256(got.stdout.encode()).hexdigest()})

        (trial / "cases.txt").write_text("".join(f"{n} 4 structured {GROUPS}\n" for n in expected))
        exe, status, fields = run_gpu_guest(trial / "guest.cpp", "rdna2gaps.exe", trial, a.work, a.proton,
                                            a.prefix, a.provider, a.compiler_dir)
        if status or fields.get("adapter") != a.adapter:
            raise RuntimeError(f"guest failed: {status} {fields}")
        failures = []
        for row in rows:
            observed = (trial / (row["case"] + ".bin")).read_bytes()
            if observed != expected[row["case"]]:
                got_w = struct.unpack(f"<{len(observed) // 4}I", observed)
                want_w = struct.unpack("<384I", expected[row["case"]])
                failures.append({"case": row["case"], "diffs": [
                    (i, f"{x:08x}", f"{y:08x}") for i, (x, y) in enumerate(zip(got_w, want_w)) if x != y][:12]})
            else:
                row["readback_sha256"] = digest(trial / (row["case"] + ".bin"))
    receipt = {"adapter": fields["adapter"], "cases": len(rows), "mismatches": len(failures), "failures": failures}
    a.output.write_text(json.dumps(receipt, indent=2) + "\n")
    if failures:
        print(f"FAIL {len(failures)} cases; first: {failures[0]}")
        raise SystemExit(1)
    print(f"PASS {len(rows)} RDNA 2 gap check dispatches on GPU; zero mismatches")


if __name__ == "__main__":
    main()
