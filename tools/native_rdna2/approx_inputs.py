"""Deterministic inputs for check_approx.py: the approximate float instructions.

`edges()` is the fixed f32 set every unary f32 instruction runs under all
1,024 MODE values; its words are kept in the receipt. `exponents()` pairs it
with ldexp's integer exponents. The f16 instructions run all 65,536 halves.
`sweep()` names the dense sweeps, every float in a range, run under the
combinations of the MODE bits that matter; the receipt keeps their hashes and
error statistics.
"""
from pathlib import Path
import random
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vulkan_float import EDGE_F32  # noqa: E402

SEED = 0x41505258
QNAN, SNAN, INF = 0x7fc00000, 0x7f800001, 0x7f800000
NANS = [0x7fc00000, 0xffc00000, 0x7f800001, 0xff800001, 0x7fa00000, 0x7fc12345, 0xffbfffff, 0x7fffffff,
        0x7f812345, 0xffffffff]
DENORMALS = [0x00000001, 0x00000002, 0x00000003, 0x0000ffff, 0x00200000, 0x00400000, 0x00400001, 0x007ffffe,
             0x007fffff]


def bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def neighbors(word):
    """The word and the floats one unit either side of it, of the same sign."""
    return [w for w in (word - 1, word, word + 1) if 0 <= w & 0x7fffffff <= 0x7f800000 and w >> 31 == word >> 31]


def unique(words):
    seen, out = set(), []
    for w in words:
        if w not in seen:
            seen.add(w)
            out.append(w)
    return out


def groups():
    """The fixed f32 inputs by group, in order."""
    g = {}
    g["edges"] = list(EDGE_F32) + NANS + DENORMALS + [w | 0x80000000 for w in DENORMALS] + [0x00800001, 0x80800001]
    # Every power of two from the smallest denormal to 2^127 and its neighbors, then the negatives.
    powers = [bits(2.0 ** e) for e in range(-149, 128)]
    g["powers"] = [w for p in powers for w in neighbors(p)]
    g["negative_powers"] = [p | 0x80000000 for p in powers[::4]] + [bits(-1.0) - 1, bits(-1.0) + 1]
    g["near_one"] = [0x3f800000 + k for k in range(-32, 33)]
    # Exact squares of integers and of short fractions, and their neighbors.
    squares = [bits(float(n * n)) for n in range(1, 4097) if n < 300 or n % 37 == 0]
    squares += [bits(float(n * n) / 4.0 ** j) for n in range(1, 64) for j in (3, 7, 12)]
    g["squares"] = [w for s in squares for w in neighbors(s)]
    # exp: integers and halves where exp2 is exact or ends, the overflow and underflow thresholds.
    exp_points = [bits(float(n)) for n in range(-160, 131)] + [bits(n + 0.5) for n in range(-152, 129)]
    exp_points += [bits(v) for v in (127.99999, 128.0, 128.00002, -125.99999, -126.0, -126.00001, -148.99998,
                                     -149.0, -149.00002, -149.5, -150.0, -150.00002, 1e-7, -1e-7, 1e-30)]
    g["exp"] = unique(w for p in exp_points for w in neighbors(p))
    # sin and cos: every eighth and sixteenth of a turn from -8 to 8 turns and its neighbors, large angles.
    turns = [bits(k / 16) for k in range(-128, 129)]
    g["turns"] = unique(w for t in turns for w in neighbors(t))
    large = [bits(float(v)) for v in (2**22 + 0.25, 2**22 + 0.5, 2**22 + 0.75, 2**23 + 0.5, 2**23 + 1, 2**24 - 1,
                                      2**24, 2**24 + 2, 2**25 + 4, 3 * 2**24, 1e6 + 0.25, 12345.125, 1e7, 1e9,
                                      1e20, 3.4e38, 255.875, 256.0625, 65535.75, 65536.25, 1048575.875)]
    large += [bits(float(k) + f) for k in (1, 3, 7, 100, 1000, 10000, 100000) for f in (0.125, 0.25, 0.375, 0.75)]
    g["large_turns"] = unique(w for x in large for w in neighbors(x) + neighbors(x | 0x80000000))
    rng = random.Random(SEED)
    g["random"] = [rng.getrandbits(32) for _ in range(4096)]
    return g


def edges():
    """The fixed f32 inputs, in order without repeats, padded to whole waves with seeded words."""
    words = unique(w for ws in groups().values() for w in ws)
    rng = random.Random(SEED ^ 1)
    while len(words) % 64:
        words.append(rng.getrandbits(32))
    return words


# ldexp's exponents: every value that can matter, and the integer extremes.
EXPONENTS = list(range(-300, 301, 1)) + [-2**31, -2**31 + 1, -1000, -278, -277, 277, 278, 1000, 2**31 - 1]


def exponents():
    """(S0, S1) lanes for v_ldexp_f32: chosen edge values against every exponent."""
    values = [0, 0x80000000, 0x00000001, 0x807fffff, 0x00400000, 0x00800000, 0x3f800000, 0xbf800001, 0x3fffffff,
              0x7f7fffff, 0xff800000, 0x7f800000, 0x7fc00000, 0x7f800001, 0xffc12345, 0x00ffffff, 0x3f7fffff,
              0x3fc00001, 0x00000003, 0x80000005]
    lanes = [(v, e & 0xffffffff) for v in values for e in EXPONENTS]
    rng = random.Random(SEED ^ 2)
    while len(lanes) % 64:
        lanes.append((rng.getrandbits(32), rng.randint(-160, 160) & 0xffffffff))
    return lanes


def halves():
    return list(range(1 << 16))


# The dense sweeps: (first word, count). Every float in [1, 2) for v_rcp_f32 and
# v_rcp_iflag_f32, every float in [1, 4) for v_rsq_f32 and v_sqrt_f32, and every
# float in [1, 2) for v_log_f32; for v_exp_f32 every float in [0.5, 1) and in
# [-1, -0.5); for v_sin_f32 and v_cos_f32 every float in [0.125, 0.5).
SWEEPS = {
    "v_rcp_f32": [(0x3f800000, 1 << 23)],
    "v_rcp_iflag_f32": [(0x3f800000, 1 << 23)],
    "v_rsq_f32": [(0x3f800000, 1 << 24)],
    "v_sqrt_f32": [(0x3f800000, 1 << 24)],
    "v_log_f32": [(0x3f800000, 1 << 23)],
    "v_exp_f32": [(0x3f000000, 1 << 23), (0xbf000000, 1 << 23)],
    "v_sin_f32": [(0x3e000000, 1 << 24)],
    "v_cos_f32": [(0x3e000000, 1 << 24)],
}


def sweep(op):
    return [w for first, count in SWEEPS.get(op, []) for w in range(first, first + count)]
