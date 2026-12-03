#!/usr/bin/env python3
"""Compare translated f64 arithmetic and division steps with native RDNA2 execution.

Runs the kernels of arith64.hip natively on a gfx1030 GPU under all 1024
MODE[9:0] values and records which MODE bits change each result. Then it
translates one LLVM-assembled program per chosen MODE value with every form,
runs it on a D3D12 GPU over the same input records, and compares each result
word with the native one. No reference model is involved: the card is the
reference, so any difference is a translation fault. The card computes
v_rcp_f64, v_rsq_f64 and v_sqrt_f64 only approximately: their words may
differ, but only within the bound of within_bound().
With --f64-host the translation is for a host with IEEE-754 doubles: v_add_f64
is a native double add under each MODE value that rounds f64 to nearest even and
keeps f64 denormals, and the soft helper under the rest.
Needs ROCm for the native half and Proton for the D3D12 half.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import shutil
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(HERE))
from check_f64_modes_gpu import EDGE_F32, EDGE_F64, random_f32, random_f64
from check_model import build
from check_packed_integer_gpu import assemble, digest, load_input, translate
from frosty_gpu_guest import run_gpu_guest

SEED = 0x41524936
ALL_MODES = range(1024)
# MODE values for the translated programs: each f64/f16 and f32 round mode,
# each denormal combination, each round mode with denormals flushed, DX10 clamp and IEEE on and off.
MODES = [0x0c0, 0x000, 0x0f0, 0x040, 0x080, 0x0c4, 0x0c8, 0x0cc, 0x0c1, 0x0c2, 0x0c3, 0x0d0, 0x0e0,
         0x1c0, 0x2c0, 0x3ff, 0x2f5, 0x004, 0x008, 0x00c, 0x001, 0x002, 0x003]
# v4:v5 is a, v6:v7 is b, v8:v9 is s2; the f32 and f16 forms read v4, v6 and v8.
INIT = (0x13572468, 0x24681357, 0x35792468, 0x46813579, 0x57913579, 0x68024680)
# The VOP3P modifier forms of v_dot2_f32_f16: (kernel suffix, modifiers).
DOT2_MODIFIERS = [("os100", "op_sel:[1,0,0]"), ("os010", "op_sel:[0,1,0]"), ("os001", "op_sel:[0,0,1]"), ("osh011", "op_sel_hi:[0,1,1]"), ("osh101", "op_sel_hi:[1,0,1]"), ("osh110", "op_sel_hi:[1,1,0]"), ("nl100", "neg_lo:[1,0,0]"), ("nl010", "neg_lo:[0,1,0]"), ("nl001", "neg_lo:[0,0,1]"), ("nh100", "neg_hi:[1,0,0]"), ("nh010", "neg_hi:[0,1,0]"), ("nh001", "neg_hi:[0,0,1]"), ("clamp", "clamp"), ("all", "op_sel:[1,1,1] op_sel_hi:[0,0,0] neg_lo:[1,1,1] neg_hi:[1,1,1] clamp")]
# (kernel, destination registers in output order)
RESULTS = [("v_add_f64", (10, 11)), ("v_mul_f64", (12, 13)), ("v_fma_f64", (14, 15)),
           ("v_div_scale_f64_num", (16, 17)), ("v_div_scale_f64_num_vcc", (18,)),
           ("v_div_scale_f64_den", (20, 21)), ("v_div_scale_f64_den_vcc", (19,)),
           ("v_div_fmas_f64_vcc0", (22, 23)), ("v_div_fmas_f64_vcc1", (24, 25)),
           ("v_div_fixup_f64", (26, 27)), ("v_rcp_f64", (28, 29)), ("v_rsq_f64", (30, 31)),
           ("v_sqrt_f64", (32, 33)), ("v_trig_preop_f64", (34, 35)),
           ("v_div_scale_f32_num", (36,)), ("v_div_scale_f32_num_vcc", (37,)),
           ("v_div_scale_f32_den", (38,)), ("v_div_scale_f32_den_vcc", (39,)),
           ("v_div_fmas_f32_vcc0", (40,)), ("v_div_fmas_f32_vcc1", (41,)),
           ("v_div_fixup_f32", (42,)), ("v_div_fixup_f16", (43,)), ("v_dot2c_f32_f16", (44,)),
           ("v_dot2_f32_f16", (45,))] + [
    (f"v_dot2_f32_f16_{name}", (46 + k,)) for k, (name, _) in enumerate(DOT2_MODIFIERS)]
# MODE's f64 round and denormal fields, and the value under which a host double add is exact.
F64_ADD_FIELDS, IEEE_F64 = 0x0cc, 0x0c0
# The ISA document bounds these only to a precision, 2^29 units of the result.
APPROXIMATE = {"v_rcp_f64", "v_rsq_f64", "v_sqrt_f64"}
OUTPUTS = sum(len(r) for _, r in RESULTS)
STRIDE = len(INIT) + OUTPUTS
VIEW_WORDS, START, BUFFER_WORDS = 1024, 96, 1216  # the guest's raw-wide view
LANES = VIEW_WORDS // STRIDE

EDGE_F16 = [0, 0x8000, 1, 0x8001, 0x03FF, 0x0400, 0x3C00, 0xBC00, 0x7BFF, 0x7C00, 0xFC00, 0x7E00, 0x7C01,
            0x3800, 0x4000, 0xC000]


def program(mode):
    lines = [f"v_mov_b32_e32 v{4 + j}, 0x{v:x}" for j, v in enumerate(INIT)]
    lines.append(f"s_setreg_imm32_b32 hwreg(HW_REG_MODE, 0, 10), 0x{mode:x}")
    lines += ["v_mov_b32_e32 v43, 0", "v_mov_b32_e32 v44, v8",
              "v_add_f64 v[10:11], v[4:5], v[6:7]",
              "v_mul_f64 v[12:13], v[4:5], v[6:7]",
              "v_fma_f64 v[14:15], v[4:5], v[6:7], v[8:9]",
              "v_div_scale_f64 v[16:17], vcc_lo, v[4:5], v[6:7], v[4:5]",
              "v_cndmask_b32_e64 v18, 0, 1, vcc_lo",
              "v_div_scale_f64 v[20:21], vcc_lo, v[6:7], v[6:7], v[4:5]",
              "v_cndmask_b32_e64 v19, 0, 1, vcc_lo",
              "s_mov_b32 vcc_lo, 0",
              "v_div_fmas_f64 v[22:23], v[4:5], v[6:7], v[8:9]",
              "s_mov_b32 vcc_lo, -1",
              "v_div_fmas_f64 v[24:25], v[4:5], v[6:7], v[8:9]",
              "v_div_fixup_f64 v[26:27], v[4:5], v[6:7], v[8:9]",
              "v_rcp_f64_e32 v[28:29], v[4:5]",
              "v_rsq_f64_e32 v[30:31], v[4:5]",
              "v_sqrt_f64_e32 v[32:33], v[4:5]",
              "v_trig_preop_f64 v[34:35], v[4:5], v8",
              "v_div_scale_f32 v36, vcc_lo, v4, v6, v4",
              "v_cndmask_b32_e64 v37, 0, 1, vcc_lo",
              "v_div_scale_f32 v38, vcc_lo, v6, v6, v4",
              "v_cndmask_b32_e64 v39, 0, 1, vcc_lo",
              "s_mov_b32 vcc_lo, 0",
              "v_div_fmas_f32 v40, v4, v6, v8",
              "s_mov_b32 vcc_lo, -1",
              "v_div_fmas_f32 v41, v4, v6, v8",
              "v_div_fixup_f32 v42, v4, v6, v8",
              "v_div_fixup_f16 v43, v4, v6, v8",
              "v_dot2c_f32_f16_e32 v44, v4, v6",
              "v_dot2_f32_f16 v45, v4, v6, v8",
              "s_endpgm"]
    lines[-1:-1] = [f"v_dot2_f32_f16 v{46 + k}, v4, v6, v8 {mods}" for k, (_, mods) in enumerate(DOT2_MODIFIERS)]
    return lines


def instrument(text):
    marker = "[numthreads(1, 1, 1)]"
    if text.count(marker) != 1 or not text.rstrip().endswith("}"):
        raise ValueError("unexpected compute entry")
    text = text.replace(marker, "RWByteAddressBuffer output : register(u0);\n" + marker)
    for j, v in enumerate(INIT):
        text = load_input(text, 4 + j, v, f"output.Load(4u * ({STRIDE}u * gid.x + {j}u))")
    registers = [reg for _, regs in RESULTS for reg in regs]
    stores = "".join(f"    output.Store(4u * ({STRIDE}u * gid.x + {len(INIT) + i}u), v{reg});\n"
                     for i, reg in enumerate(registers))
    return text.rstrip()[:-1] + stores + "}\n"


def f64_bits(x):
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def inputs(rng, index):
    """One record (a, b, s2): f64 values, underflow and division cases, then f32 and f16 lanes."""
    kind = index % 7
    pick = lambda: rng.choice(EDGE_F64) if rng.random() < 0.3 else random_f64(rng)
    if kind == 0:
        a, b, s2 = pick(), pick(), pick()
    elif kind == 1:
        # Products and sums near the smallest normal, to separate tininess before and after rounding.
        e = rng.randint(-1080, -960)
        e1 = rng.randint(-600, 400)
        ma, mb = rng.getrandbits(52), rng.getrandbits(52)
        a = rng.getrandbits(1) << 63 | (e1 + 1023) << 52 | ma
        b = rng.getrandbits(1) << 63 | max(1, min(2046, e - e1 + 1023)) << 52 | mb
        s2 = rng.choice([0, 1 << 63, 1, 0x000F_FFFF_FFFF_FFFF, 0x0010_0000_0000_0000, 0x8010_0000_0000_0000, pick()])
        if rng.random() < 0.3:
            s2 = f64_bits(-struct.unpack("<d", struct.pack("<Q", a))[0] * struct.unpack("<d", struct.pack("<Q", b))[0]) ^ rng.choice([0, 1, 2])
    elif kind == 2:
        # Quotients that need scaling: exponents far apart or at the ends of the range.
        ea, eb = rng.choice([(rng.randint(1, 60), rng.randint(1900, 2046)), (rng.randint(1900, 2046), rng.randint(1, 60)),
                             (rng.randint(0, 3), rng.randint(0, 3)), (rng.randint(2040, 2046), rng.randint(2040, 2046)),
                             (rng.randint(1, 2046), rng.randint(1, 2046))])
        a = rng.getrandbits(1) << 63 | ea << 52 | rng.getrandbits(52)
        b = rng.getrandbits(1) << 63 | eb << 52 | rng.getrandbits(52)
        s2 = pick()
    elif kind in (5, 6):
        # The division scaling boundaries: exponent differences near 96 (768) either way, S1
        # exponents near 253 (2045), S2 exponents near 24 (53), denormals and zeros.
        bits, top, span, recip, small = (11, 2047, 768, 2045, 53) if kind == 5 else (8, 255, 96, 253, 24)
        width = bits + (52 if kind == 5 else 23)
        mant = lambda: rng.choice([0, 1, (1 << (width - bits - 1)), (1 << (width - bits)) - 1, rng.getrandbits(width - bits)])
        e1 = rng.choice([rng.randint(0, 3), rng.randint(recip - 3, top), rng.randint(1, top - 1)])
        e2 = rng.choice([e1 + span + rng.randint(-2, 2), e1 - span + rng.randint(-2, 2), rng.randint(0, small + 2),
                         rng.randint(0, top)])
        e2 = max(0, min(top, e2))
        num = rng.getrandbits(1) << (width) | e2 << (width - bits) | mant()
        den = rng.getrandbits(1) << (width) | e1 << (width - bits) | mant()
        if kind == 5:
            a, b, s2 = num, den, pick()
        else:
            a, b, s2 = (rng.getrandbits(32) << 32 | num, rng.getrandbits(32) << 32 | den,
                        rng.getrandbits(32) << 32 | random_f32(rng))
    else:
        # f32 and f16 lanes: the low words carry the values, the high words random f64 bits.
        if kind == 3:
            lo = [rng.choice(EDGE_F32) if rng.random() < 0.35 else random_f32(rng) for _ in range(3)]
        else:
            half = lambda: rng.choice(EDGE_F16) if rng.random() < 0.4 else rng.getrandbits(16)
            lo = [half() << 16 | half() for _ in range(3)]
            if rng.random() < 0.25:
                # Dot products whose two products cancel, leaving S2 or nothing.
                x, y = half(), half()
                lo[0], lo[1] = (x ^ 0x8000) << 16 | x, y << 16 | y
        hi = [rng.getrandbits(32) for _ in range(3)]
        a, b, s2 = (h << 32 | l for h, l in zip(hi, lo))
    c = s2 & 0xFFFF_FFFF
    if rng.random() < 0.15:
        c = rng.randint(0, 40)  # small v_trig_preop_f64 segments
    return a, b, c | (s2 >> 32) << 32


# For --edge-pairs: signed zeros, denormals, the smallest normals, units, the largest finite
# values, infinities, quiet and signaling NaNs of each sign with payloads.
ADD_EDGES = [0, 1 << 63, 1, 0x8000_0000_0000_0001, 0x000F_FFFF_FFFF_FFFF, 0x800F_FFFF_FFFF_FFFF,
             0x0010_0000_0000_0000, 0x8010_0000_0000_0000, 0x3FF0_0000_0000_0000, 0xBFF0_0000_0000_0000,
             0x7FEF_FFFF_FFFF_FFFF, 0xFFEF_FFFF_FFFF_FFFF, 0x7FF0_0000_0000_0000, 0xFFF0_0000_0000_0000,
             0x7FF8_0000_0000_0000, 0xFFF8_0000_0000_0000, 0x7FF0_0000_0000_0001, 0x7FF4_0000_0000_0000,
             0xFFF0_0000_0000_0123, 0x7FF8_0000_0001_2345]


def edge_pairs():
    """Every ordered pair of ADD_EDGES as (a, b, 0), padded with (x, x) to a multiple of 64 records."""
    pairs = [(x, y, 0) for x in ADD_EDGES for y in ADD_EDGES]
    return pairs + [(x, x, 0) for x in (ADD_EDGES * 4)[:-len(pairs) % 64]]


def record(a, b, s2):
    return struct.pack("<QQII", a, b, s2 & 0xFFFF_FFFF, s2 >> 32)


def within_bound(seen, need):
    """Whether a translated f64 word lies within the card's bound of the native one: the same
    class (zero, denormal, normal, infinity or NaN) and sign, and a relative difference of at
    most 2^-23, the ISA document's 2^29 units in the last place. Measured, the card stays
    within 2^-24.2 of the correctly rounded result."""
    def split(w):
        e, m = (w >> 52) & 0x7ff, w & ((1 << 52) - 1)
        kind = "nan" if e == 0x7ff and m else "inf" if e == 0x7ff else "zero" if not e and not m else \
            "denormal" if not e else "normal"
        return kind, w >> 63, (m | (1 << 52) if e else m) << max(e - 1, 0)
    (k1, s1, v1), (k2, s2, v2) = split(seen), split(need)
    if k1 != k2 or s1 != s2:
        return False
    return k1 not in ("normal", "denormal") or abs(v1 - v2) << 23 <= v2


def run_native(host, code, records, n, kernel, work, modes):
    results = work / f"{kernel}.bin"
    run = subprocess.run([host, code, records, results, kernel] + [str(m) for m in modes],
                         check=True, capture_output=True, text=True)
    raw = results.read_bytes()
    return run.stdout.strip(), [struct.unpack(f"<{n}Q", raw[8 * n * i:8 * n * (i + 1)]) for i in range(len(modes))], raw


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rocm", type=Path, default=Path("/opt/rocm"))
    for name in ("emitter", "llvm-mc", "dxc", "dxv", "provider", "proton", "prefix", "compiler-dir", "work", "output"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--records", type=int, default=4096, help="native input records, a multiple of 64")
    ap.add_argument("--differing", action="store_true", help="list every differing (MODE, record) in the receipt")
    ap.add_argument("--dispatches", type=int, help=f"D3D12 dispatches per MODE value, {LANES} records each; all records by default")
    ap.add_argument("--f64-host", action="store_true", help="translate for a host with IEEE-754 doubles")
    ap.add_argument("--edge-pairs", action="store_true", help="first add every pair of ADD_EDGES as a record")
    a = ap.parse_args()
    if a.output.exists():
        ap.error("choose a fresh receipt")
    first = edge_pairs() if a.edge_pairs else []
    if a.dispatches is None:
        a.dispatches = (len(first) + a.records) // LANES
    if a.dispatches * LANES > len(first) + a.records:
        ap.error("more D3D12 records than native ones")
    a.work.mkdir(parents=True, exist_ok=False)
    rng = random.Random(SEED)
    rows = first + [inputs(rng, i) for i in range(a.records)]
    n = len(rows)
    records = a.work / "inputs.bin"
    records.write_bytes(b"".join(record(*r) for r in rows))

    # Native: every MODE value, to know which bits matter, and the words to compare.
    code, host = build(a.rocm, a.work, HERE / "arith64.hip")
    native, influence, device = {}, {}, None
    for kernel, _ in RESULTS:
        device, per_mode, raw = run_native(host, code, records, n, kernel, a.work, ALL_MODES)
        native[kernel] = per_mode
        packed = [struct.pack(f"<{n}Q", *m) for m in per_mode]
        bits = [b for b in range(10) if any(packed[m] != packed[m | 1 << b] for m in ALL_MODES if not m >> b & 1)]
        influence[kernel] = {"mode_bits_that_change_results": f"{sum(1 << b for b in bits):#05x}",
                             "native_results_sha256": hashlib.sha256(raw).hexdigest()}
        print(f"native {kernel}: MODE bits {influence[kernel]['mode_bits_that_change_results']}", flush=True)

    # Translated: one program per MODE value, the same records.
    programs, expected, cases, refused = [], {}, [], []
    with TemporaryDirectory(dir=a.work) as td:
        trial = Path(td)
        guest = ROOT / "tools/reference/independent-shaders/compute.cpp"
        (trial / "guest.cpp").write_text(guest.read_text())
        (trial / "context.h").write_text((guest.parent / "context.h").read_text().replace(
            '"../compute_buffers.h"', '"' + str(ROOT / "tools/reference/compute_buffers.h") + '"'))
        for mode in MODES:
            lines = program(mode)
            words = assemble(lines, a.llvm_mc)
            got = (subprocess.run([str(a.emitter), "--f64-host", *(f"{v:08x}" for v in words)], text=True,
                                  capture_output=True, timeout=20) if a.f64_host else translate(a.emitter, words))
            if got.returncode:
                refused.append({"mode": f"{mode:03x}", "refusal": got.stderr.strip()})
                continue
            native_add = "tb_f64_add_native(" in got.stdout
            if native_add != (a.f64_host and mode & F64_ADD_FIELDS == IEEE_F64):
                raise RuntimeError(f"MODE {mode:03x}: native f64 add {'used' if native_add else 'not used'}")
            shader = trial / f"m{mode:03x}.hlsl"
            shader.write_text(instrument(got.stdout))
            blob = shader.with_suffix(".cso")
            subprocess.run([a.dxc, "-T", "cs_6_0", "-E", "main", "-O3", "-Fo", blob, shader],
                           check=True, capture_output=True, timeout=600)
            subprocess.run([a.dxv, blob], check=True, capture_output=True, timeout=60)
            programs.append({"mode": f"{mode:03x}", "native_words": [f"{v:08x}" for v in words],
                             "emitted_sha256": hashlib.sha256(got.stdout.encode()).hexdigest(), "native_f64_add": native_add,
                             "dxil_sha256": digest(blob)})
            for k in range(a.dispatches):
                label = f"arith_m{mode:03x}_{k:03}"
                shutil.copy(blob, trial / f"{label}.cso")
                seed = [rng.getrandbits(32) for _ in range(BUFFER_WORDS)]
                want = seed.copy()
                for lane in range(LANES):
                    index = k * LANES + lane
                    x, y, s2 = rows[index]
                    offset = START + STRIDE * lane
                    seed[offset:offset + len(INIT)] = [x & 0xFFFF_FFFF, x >> 32, y & 0xFFFF_FFFF, y >> 32,
                                                       s2 & 0xFFFF_FFFF, s2 >> 32]
                    want[offset:offset + STRIDE] = seed[offset:offset + len(INIT)] + [
                        w for kernel, regs in RESULTS
                        for w in ([native[kernel][mode][index] & 0xFFFF_FFFF, native[kernel][mode][index] >> 32]
                                  if len(regs) == 2 else [native[kernel][mode][index] & 0xFFFF_FFFF])]
                (trial / f"{label}.seed").write_bytes(struct.pack(f"<{BUFFER_WORDS}I", *seed))
                expected[label] = (mode, k, want)
                cases.append(label)
        (trial / "cases.txt").write_text("".join(f"{c} 0 raw-wide {LANES}\n" for c in cases))
        exe, status, fields = run_gpu_guest(trial / "guest.cpp", "arith64.exe", trial, a.work, a.proton,
                                            a.prefix, a.provider, a.compiler_dir, timeout=1800)
        if status or fields.get("adapter") != a.adapter:
            raise RuntimeError(f"guest failed: {status} {fields}")
        guest_sha256 = digest(exe)
        # Compare per result, so a fault in one form doesn't hide the others.
        tally = {kernel: {"compared": 0, "mismatches": 0, "examples": [], "differing": []} for kernel, _ in RESULTS}
        for kernel in APPROXIMATE:
            tally[kernel]["beyond_bound"] = 0
        guard_faults = 0
        for label in cases:
            mode, k, want = expected[label]
            path = trial / f"{label}.bin"
            got_words = list(struct.unpack(f"<{BUFFER_WORDS}I", path.read_bytes())) if path.is_file() else []
            if len(got_words) != BUFFER_WORDS:
                raise RuntimeError(f"no readback for {label}")
            for lane in range(LANES):
                offset = START + STRIDE * lane
                index = k * LANES + lane
                position = offset + len(INIT)
                for kernel, regs in RESULTS:
                    seen = got_words[position:position + len(regs)]
                    need = want[position:position + len(regs)]
                    position += len(regs)
                    entry = tally[kernel]
                    entry["compared"] += 1
                    if seen != need:
                        entry["mismatches"] += 1
                        entry["differing"].append([f"{mode:03x}", index])
                        beyond = kernel in APPROXIMATE and not within_bound(seen[0] | seen[1] << 32,
                                                                             need[0] | need[1] << 32)
                        entry["beyond_bound"] = entry.get("beyond_bound", 0) + beyond
                        if len(entry["examples"]) < 12 or beyond and entry["beyond_bound"] <= 12:
                            x, y, s2 = rows[index]
                            join = lambda w: "".join(f"{v:08x}" for v in reversed(w))
                            entry["examples"].append({"mode": f"{mode:03x}", "a": f"{x:016x}", "b": f"{y:016x}",
                                                      "s2": f"{s2:016x}", "translated": join(seen), "native": join(need)})
            outside = [i for i in range(BUFFER_WORDS) if not START <= i < START + STRIDE * LANES]
            guard_faults += sum(got_words[i] != want[i] for i in outside)
    failed = [k for k, t in tally.items() if (t["beyond_bound"] if k in APPROXIMATE else t["mismatches"])]
    receipt = {"scope": "Synthetic inputs through native RDNA2 execution under all 1024 MODE values and through translated LLVM-assembled programs on a D3D12 GPU under the listed MODE values; the native words are the reference",
               "device": device, "adapter": fields["adapter"], "proton": (a.proton / "version").read_text().strip(),
               "f64_host": a.f64_host, "edge_pairs": len(first), "seed": SEED, "records": n, "inputs_sha256": hashlib.sha256(records.read_bytes()).hexdigest(),
               "kernels_sha256": hashlib.sha256((HERE / "arith64.hip").read_bytes()).hexdigest(),
               "translated_modes": [p["mode"] for p in programs], "refused_programs": refused,
               "translated_records_per_mode": a.dispatches * LANES, "guard_word_faults": guard_faults,
               "tool_sha256": {n: digest(getattr(a, n)) for n in ("emitter", "dxc", "dxv", "provider")},
               "guest_sha256": guest_sha256, "approximate": sorted(APPROXIMATE),
               "results": {k: {**influence[k], **{f: v for f, v in tally[k].items() if a.differing or f != "differing"}}
                           for k, _ in RESULTS},
               "failed": failed, "programs": programs}
    with a.output.open("x") as f:
        json.dump(receipt, f, indent=2)
        f.write("\n")
    for kernel, t in tally.items():
        note = f" (approximate; {t['beyond_bound']} beyond the bound)" if kernel in APPROXIMATE else ""
        print(f"{kernel}: {t['mismatches']} of {t['compared']} differ{note}")
    ok = not failed and not refused and not guard_faults
    print(f"{'PASS' if ok else 'FAIL'}: {len(failed)} forms differ beyond their bound, {len(refused)} programs refused, {guard_faults} guard faults")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
