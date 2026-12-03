"""What an RDNA2 card computes for the float arithmetic family, under a MODE value.

The exact IEEE-754 model of ieee_float.py, given MODE's rounding directions
and denormal controls, plus the departures from IEEE-754 that native runs
found. Each rule is a finding, and the tests check that the recorded results
need exactly these rules. MODE[9:0], as the instructions here read it:

| Bits | Field |
| --- | --- |
| 1:0 | f32 rounding: nearest even, toward +inf, toward -inf, toward zero |
| 3:2 | f16 rounding |
| 4, 5 | f32 denormal sources kept, f32 denormal results kept; bit 5 also turns OMOD off |
| 6, 7 | f16 denormal sources kept, f16 denormal results kept |
| 8 | DX10 clamp: CLAMP turns a NaN into +0. Nothing else reads it |
| 9 | IEEE: NaN results quieted, min and max of a signaling NaN give it quieted, and OMOD off |

rdna2() is the plain instruction; form() adds the VOP3 modifiers of
check_float_forms.py, with rules of their own in FORM_RULES. approx() and
within() are the approximate instructions of check_approx.py. compare() is
the f32 compares of check_compare.py.
"""
from decimal import Decimal, localcontext
from fractions import Fraction
from functools import lru_cache
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ieee_float as ieee  # noqa: E402
from ieee_float import F16, F32, Env  # noqa: E402

RULES = {
    "flush": "Denormals of a width MODE flushes read as zeros of their sign, and a result that is "
             "tiny after rounding becomes a zero of its sign",
    "nan-kept": "With MODE.IEEE clear, a NaN source comes back as it is, signaling NaNs unquieted, "
                "except through an f16 conversion",
    "invalid-negative": "An invalid operation gives the negative quiet NaN, 0xffc00000 or 0xfe00",
    "invalid-first": "0 * inf in a multiply-add is invalid even when the addend is a NaN",
    "sub-negates": "v_sub_f32 negates its second source and adds, so a NaN there changes sign",
}
LEGACY = {"v_mul_legacy_f32": "v_mul_f32", "v_fmac_legacy_f32": "v_fmac_f32", "v_fma_legacy_f32": "v_fma_f32"}
FUSED = ("v_fmac_f32", "v_fma_f32", "v_fma_mix_f32", "v_fma_mixlo_f16", "v_pk_fmac_f16")
ARITY = {**dict.fromkeys(FUSED, 3),
         **dict.fromkeys(("v_mul_f32", "v_add_f32", "v_sub_f32", "v_min_f32", "v_max_f32"), 2)}


def envs(mode, flush=True):
    """The f32 and f16 environments MODE gives; without `flush`, denormals are kept."""
    keep = (True,) * 4 if not flush else tuple(bool(mode >> bit & 1) for bit in (4, 5, 6, 7))
    return Env(F32, mode & 3, *keep[:2]), Env(F16, mode >> 2 & 3, *keep[2:])


def zero_times_infinity(x, y, fmt, keep_in):
    if not keep_in:
        x, y = ieee.flushed(x, fmt), ieee.flushed(y, fmt)
    sign, infinity, _ = ieee.fields(fmt)
    x, y = x & ~sign, y & ~sign
    return (x == 0 and y == infinity) or (x == infinity and y == 0)


def nan_result(out, sources, fmt, result, keep_in, fused, quieting, rules):
    """The result as the card writes it where the model gives a NaN or the
    operation is invalid. `sources` are in `fmt`, the result in `result`."""
    late = fused and "invalid-first" in rules and zero_times_infinity(*sources[:2], fmt, keep_in)
    if not late and not ieee.is_nan(out, result):
        return out
    nans = [x for x in sources if ieee.is_nan(x, fmt)]
    if nans and not late:
        # A conversion to f16 quiets the NaN, as the model does.
        return nans[0] if "nan-kept" in rules and not quieting and result == fmt else out
    return ieee.default_nan(result) | (ieee.fields(result)[0] if "invalid-negative" in rules else 0)


def extreme(name, a, b, env32, quieting, rules):
    """min and max ignore a NaN, except that with MODE.IEEE set a signaling NaN wins, quieted."""
    if quieting:
        signaling = [x for x in (a, b) if ieee.is_nan(x) and not x & 0x00400000]
        if signaling:
            return ieee.quiet(signaling[0])
    if ieee.is_nan(a) and ieee.is_nan(b) and "nan-kept" in rules:
        return a
    return ieee.model(name, a, b, 0, env32)


def rdna2(name, s0, s1, s2, mode, rules=tuple(RULES)):
    """The result word: sources as float.hip gives them, under MODE `mode`."""
    env32, env16 = envs(mode, "flush" in rules)
    quieting = bool(mode >> 9 & 1)
    if name in ("v_min_f32", "v_max_f32"):
        return extreme(name, s0, s1, env32, quieting, rules)
    if name == "v_sub_f32" and "sub-negates" in rules:
        name, s1 = "v_add_f32", s1 ^ 0x80000000
    if name in LEGACY:
        # The DX9 forms: a zero times anything, infinity and NaN included, is +0.
        # The multiply-adds flush every denormal whatever MODE says.
        if name != "v_mul_legacy_f32" and "flush" in rules:
            env32 = env32._replace(keep_in=False, keep_out=False)
        zero = [x for x in (s0, s1) if (x if env32.keep_in else ieee.flushed(x)) & 0x7fffffff == 0]
        if zero and name == "v_mul_legacy_f32":
            return 0
        if zero:
            s0, s1 = 0, 0x3f800000
        name = LEGACY[name]
    out = ieee.model(name, s0, s1, s2, env32, env16)
    if name.startswith("v_cvt_"):
        return out
    fused = name in FUSED
    if name == "v_pk_fmac_f16":
        low, high = (nan_result(out >> shift & 0xffff, [v >> shift & 0xffff for v in (s0, s1, s2)], F16, F16,
                                env16.keep_in, fused, quieting, rules) for shift in (0, 16))
        return low | high << 16
    # The mix source is an f16 widened to f32, so the f16 flush applies to it first.
    half = s0 & 0xffff if env16.keep_in else ieee.flushed(s0 & 0xffff, F16)
    sources = [ieee.widen(half), s1, s2] if name == "v_fma_mix_f32" else [s0, s1, s2][:ARITY.get(name, 1)]
    result = F16 if name == "v_fma_mixlo_f16" else F32
    return nan_result(out, sources, F32, result, env32.keep_in, fused, quieting, rules)


# ----- VOP3 result and source modifiers (check_float_forms.py) -----

MODIFIERS = {"clamp", "mul2", "mul4", "div2", "neg1", "neg2", "neg3", "abs1", "abs2", "abs3"}
FORM_RULES = {
    "omod-off": "OMOD does nothing when MODE.IEEE or f32 denormal results (MODE bit 5) are set",
    "omod-zero": "OMOD makes a zero or denormal result +0",
    "clamp-nan": "CLAMP turns a NaN into +0 when MODE.DX10_CLAMP is set, and passes it otherwise",
    "clamp-zero": "CLAMP makes -0 +0",
}
ONE32, ONE16 = 0x3f800000, 0x3c00


def modifiers(label):
    """(instruction, abs mask, neg mask, OMOD scale, CLAMP) of a check_float_forms.py label:
    the instruction, then its modifiers joined by underscores."""
    parts = label.split("_")
    mods = []
    while parts[-1] in MODIFIERS:
        mods.insert(0, parts.pop())
    absolute = sum(int(m[3]) for m in mods if m.startswith("abs"))
    negate = sum(int(m[3]) for m in mods if m.startswith("neg"))
    scale = {"mul2": 2, "mul4": 4, "div2": Fraction(1, 2)}
    omod = next((scale[m] for m in mods if m in scale), 1)
    return "_".join(parts), absolute, negate, omod, "clamp" in mods


def fraction(a, mode):
    """v_fract_f32: S0 - floor(S0), rounded as MODE says; a result of 1.0 becomes the float below it.
    NaNs follow the nan-kept and invalid-negative rules."""
    env32 = envs(mode)[0]
    if not env32.keep_in:
        a = ieee.flushed(a)
    if ieee.is_nan(a):
        return ieee.quiet(a) if mode >> 9 & 1 else a
    negative, magnitude = ieee.decode(a)
    if magnitude is None:
        return ieee.default_nan() | 0x80000000
    value = -magnitude if negative else magnitude
    out = ieee.encode(False, value - math.floor(value), env32)
    return 0x3f7fffff if out == ONE32 else out


def scaled(out, omod, mode, rules=tuple(FORM_RULES)):
    """OMOD on an f32 result: the rounded result scaled exactly, then rounded and flushed as MODE says."""
    if omod == 1 or ("omod-off" in rules and mode & 0x220) or ieee.is_nan(out):
        return out
    negative, magnitude = ieee.decode(out)
    if magnitude is None:
        return out
    if magnitude == 0 or ieee.is_denormal(out):
        return 0 if "omod-zero" in rules else out
    return ieee.encode(negative, magnitude * omod, envs(mode)[0])


def clamped(out, mode, fmt=F32, rules=tuple(FORM_RULES)):
    """CLAMP to [0, 1]."""
    if ieee.is_nan(out, fmt):
        return 0 if "clamp-nan" in rules and mode & 0x100 else out
    negative, magnitude = ieee.decode(out, fmt)
    if negative:
        return 0 if magnitude or "clamp-zero" in rules else out
    return (ONE32 if fmt == F32 else ONE16) if magnitude is None or magnitude >= 1 else out


def form(label, s0, s1, s2, mode, rules=tuple(FORM_RULES), base=rdna2):
    """The result word of a check_float_forms.py form: sources as float_forms.hip gives them.
    Source modifiers (abs, then neg) apply before `base`, the unmodified instruction, and
    OMOD then CLAMP to its result. `base` can be a cached rdna2()."""
    name, absolute, negate, omod, clamp = modifiers(label)
    s0, s1 = ((x & 0x7fffffff if absolute >> j & 1 else x) ^ (0x80000000 if negate >> j & 1 else 0)
              for j, x in enumerate((s0, s1)))
    if name in ("v_fma_mixlo_f16", "v_fma_mixhi_f16"):
        # Both halves are computed alike; CLAMP applies to the f16 result.
        out = base("v_fma_mixlo_f16", s0, s1, s2, mode)
        out = clamped(out, mode, F16, rules) if clamp else out
        return out << 16 if name == "v_fma_mixhi_f16" else out
    if name == "v_fract_f32":
        out = fraction(s0, mode)
    elif name.startswith("v_cvt_f32_ubyte"):
        out = ieee.encode(False, Fraction(s0 >> 8 * int(name[-1]) & 0xff))
    else:
        out = base(name, s0, s1, s2, mode)
    out = scaled(out, omod, mode, rules)
    return clamped(out, mode, F32, rules) if clamp else out


# ----- The approximate instructions (check_approx.py) -----
#
# The ISA document gives these only a precision bound. What the card does:
#
# - The f16 forms are correctly rounded to nearest even, whatever MODE's rounding field
#   says, and follow its f16 denormal controls (bits 6 and 7). v_sin_f16 and v_cos_f16
#   round the card's f32 sine instead, so they miss where the exact value lies close to a
#   midpoint (SINE_F16_MISSES).
# - The f32 forms are not correctly rounded and match no simple model. approx() gives the
#   word where the card's is fixed (a NaN, infinity, zero, flushed or invalid source, or an
#   exact result) and None otherwise; within() then holds the word to the measured bound.
#   Except v_sin_f32 they ignore the f32 denormal controls and flush both ways.
# - v_ldexp_f32 is exact: the source scaled, then rounded and flushed as MODE says.

APPROX32 = ("v_rcp_f32", "v_rcp_iflag_f32", "v_rsq_f32", "v_sqrt_f32", "v_log_f32", "v_exp_f32",
            "v_sin_f32", "v_cos_f32")
APPROX16 = ("v_rcp_f16", "v_rsq_f16", "v_sqrt_f16", "v_log_f16", "v_exp_f16", "v_sin_f16", "v_cos_f16")
# f16 angles (and their negatives) where v_sin_f16 or v_cos_f16 gives the f16 one above the
# correctly rounded one in magnitude: what rounding the card's f32 result to f16 gives.
SINE_F16_MISSES = {"v_sin_f16": (0x10d4, 0x1220, 0x12fb, 0x16c3, 0x1880, 0x1986, 0x37f7),
                   "v_cos_f16": (0x33ee, 0x3409)}
# The f32 sine and cosine are bound absolutely: within 2^-22 of the exact value.
TRIG_BOUND = Fraction(1, 1 << 22)
DIGITS = 60


def _decimal(q):
    return Decimal(q.numerator) / Decimal(q.denominator)


def _pi():
    """pi by Machin's formula, to DIGITS + 20 digits."""
    with localcontext() as ctx:
        ctx.prec = DIGITS + 20

        def atan_inverse(n):
            total, power, k = Decimal(0), Decimal(1) / n, 0
            while power > Decimal(10) ** -(DIGITS + 25):
                total += power / (2 * k + 1) * (-1 if k & 1 else 1)
                power /= n * n
                k += 1
            return total
        return 16 * atan_inverse(5) - 4 * atan_inverse(239)


PI = _pi()


def _series(y, first):
    """sin (first = 1) or cos (first = 0) of a Decimal y below 1, as a Fraction."""
    with localcontext() as ctx:
        ctx.prec = DIGITS + 10
        term, total, k = (y if first else Decimal(1)), Decimal(0), first
        while abs(term) > Decimal(10) ** -(DIGITS + 5) * (abs(y) if first else 1):
            total += term
            term = -term * y * y / ((k + 1) * (k + 2))
            k += 2
        return Fraction(total)


def turn_sine(t):
    """sin(2 pi t) of an exact t in [0, 1): exact at zeros and extremes, else to DIGITS digits."""
    if t >= Fraction(1, 2):
        return -turn_sine(t - Fraction(1, 2))
    if t > Fraction(1, 4):
        t = Fraction(1, 2) - t
    if t == 0:
        return Fraction(0)
    if t == Fraction(1, 4):
        return Fraction(1)
    with localcontext() as ctx:
        ctx.prec = DIGITS + 10
        if t > Fraction(1, 8):
            return _series(2 * PI * _decimal(Fraction(1, 4) - t), 0)
        return _series(2 * PI * _decimal(t), 1)


def _root(q):
    """sqrt of a positive Fraction: exact for a square, else within 2^-200 and never a midpoint."""
    n, d = q.numerator, q.denominator
    rn, rd = math.isqrt(n), math.isqrt(d)
    if rn * rn == n and rd * rd == d:
        return Fraction(rn, rd)
    return (math.isqrt((n << 400) // d) + Fraction(1, 2)) / (1 << 200)


def _log2(q):
    n, d = q.numerator, q.denominator
    if n & (n - 1) == 0 and d & (d - 1) == 0:
        return Fraction(n.bit_length() - d.bit_length())
    with localcontext() as ctx:
        ctx.prec = DIGITS
        return Fraction((Decimal(n).ln() - Decimal(d).ln()) / Decimal(2).ln())


def _exp2(q):
    whole = math.floor(q)
    if q == whole:
        return Fraction(2) ** whole
    with localcontext() as ctx:
        ctx.prec = DIGITS
        return Fraction((_decimal(q - whole) * Decimal(2).ln()).exp()) * Fraction(2) ** whole


@lru_cache(maxsize=1 << 18)
def exact(name, value):
    """The exact result, signed, of an approximate instruction for a finite source value in
    its domain (nonzero for rcp, positive for rsq, sqrt and log); angles are in turns."""
    base = name.split("_")[1]
    if base == "rcp":
        return 1 / value
    if base == "sqrt":
        return _root(value)
    if base == "rsq":
        return 1 / _root(value)
    if base == "log":
        return _log2(value)
    if base == "exp":
        return _exp2(value)
    t = value - math.floor(value)
    return turn_sine(t) if base == "sin" else turn_sine((t + Fraction(1, 4)) % 1)


def _special(base, x, fmt):
    """The result word where the source alone fixes it (an infinity, a zero, or outside the
    domain), else None."""
    sign, infinity, _ = ieee.fields(fmt)
    nan, one = ieee.default_nan(fmt) | sign, ieee.encode(False, Fraction(1), Env(fmt))
    negative, magnitude = ieee.decode(x, fmt)
    if magnitude is None:
        return {"rcp": x & sign, "rsq": nan if negative else 0, "sqrt": nan if negative else infinity,
                "log": nan if negative else infinity, "exp": 0 if negative else infinity,
                "sin": nan, "cos": nan}[base]
    if magnitude == 0:
        return {"rcp": x | infinity, "rsq": x | infinity, "sqrt": x, "log": sign | infinity, "exp": one,
                "sin": x, "cos": one}[base]
    if negative and base in ("rsq", "sqrt", "log"):
        return nan
    return None


def approx(name, s0, s1, s2, mode):
    """The result word of an approximate instruction, sources as approx.hip gives them, or
    None where an f32 form's word is fixed only to the bound of within()."""
    quieting = bool(mode >> 9 & 1)
    half = name in APPROX16
    fmt = F16 if half else F32
    x = s0 & 0xffff if half else s0
    if ieee.is_nan(x, fmt):
        out = ieee.quiet(x, fmt) if quieting else x
    elif name == "v_ldexp_f32":
        env32 = envs(mode)[0]
        x = x if env32.keep_in else ieee.flushed(x)
        negative, magnitude = ieee.decode(x)
        if magnitude is None or magnitude == 0:
            return x
        # Past +-400 every source overflows or underflows alike.
        k = max(-400, min(400, s1 - (s1 >> 31 << 32)))
        return ieee.encode(negative, magnitude * Fraction(2) ** k, env32)
    else:
        base = name.split("_")[1]
        keep_in, keep_out = ((mode >> 6 & 1, mode >> 7 & 1) if half else
                             (mode >> 4 & 1, mode >> 5 & 1) if base == "sin" else (0, 0))
        x = x if keep_in else ieee.flushed(x, fmt)
        out = _special(base, x, fmt)
        if out is None:
            out = _rounded(name, base, x, fmt, bool(keep_out))
    return (s2 & 0xffff0000) | out if half and out is not None else out


@lru_cache(maxsize=1 << 17)
def _rounded(name, base, x, fmt, keep_out):
    """The result for a finite nonzero source in the domain, where the card's is fixed.
    MODE reaches it only through `keep_out`, so every other MODE value reuses the answer:
    the cache holds one f16 form's two tables."""
    sign = ieee.fields(fmt)[0]
    negative, magnitude = ieee.decode(x, fmt)
    if base in ("sin", "cos"):
        # sin is odd and cos even, bit for bit; a zero result is +0.
        odd = negative and base == "sin"
        result = exact(name, magnitude)
        if result == 0:
            return 0
        if fmt == F16:
            out = ieee.encode(result < 0, abs(result), Env(F16, keep_out=keep_out))
            if x & 0x7fff in SINE_F16_MISSES[name]:
                out += 1
            return out ^ (sign if odd else 0)
        if abs(result) == 1:
            return ieee.encode(odd != (result < 0), Fraction(1))
        if not keep_out and abs(result) < Fraction(2) ** -126 * (1 - Fraction(1, 1 << 20)):
            return sign if odd else 0
        return None
    if base == "exp" and magnitude >= 160:
        # Far past both thresholds; computing 2^x would only take memory.
        return 0 if negative else ieee.fields(fmt)[1]
    result = exact(name, -magnitude if negative else magnitude)
    if fmt == F16:
        return ieee.encode(result < 0, abs(result), Env(F16, keep_out=keep_out))
    if abs(result) >= Fraction(2) ** 128:
        return 0x7f800000 | (sign if result < 0 else 0)
    if abs(result) < Fraction(2) ** -126:
        return sign if result < 0 else 0
    word = ieee.encode(result < 0, abs(result))
    return word if ieee.decode(word)[1] == abs(result) else None


def within(name, s0, word, mode):
    """Whether `word` is within the measured bound of an f32 approximate instruction's exact
    result, for a source where approx() gives None: one of the two floats either side of it,
    or for sine and cosine within TRIG_BOUND with the sign of the exact value."""
    x = s0 if name == "v_sin_f32" and mode >> 4 & 1 else ieee.flushed(s0)
    negative, magnitude = ieee.decode(x)
    result = exact(name, -magnitude if negative else magnitude)
    got_negative, got = ieee.decode(word)
    if got is None or ieee.is_nan(word):
        return False
    if name in ("v_sin_f32", "v_cos_f32"):
        value = -got if got_negative else got
        return abs(value - result) <= TRIG_BOUND and (got == 0 or got_negative == (result < 0))
    down = ieee.encode(result < 0, abs(result), Env(F32, ieee.TOWARD_ZERO))
    return word in (down, down + 1)


# ----- f32 compares (check_compare.py) -----

# The VOPC conditions in opcode order. The n forms are the negations, so they hold
# where a source is a NaN.
CONDITIONS = ("f", "lt", "eq", "le", "gt", "lg", "ge", "o", "u", "nge", "nlg", "ngt", "nle", "neq", "nlt", "tru")
# Measured on an RX 6700 XT: compares flush denormal sources where MODE bit 4 is clear,
# but v_cmp_class_f32 classes a denormal source as a denormal under every MODE.
COMPARE_RULES = {
    "flush": "A compare reads f32 denormal sources as zeros of their sign where MODE bit 4 is clear",
}
# v_cmp_class_f32's S1 bits: what each class of S0 tests.
CLASSES = ("signaling NaN", "quiet NaN", "-inf", "-normal", "-denormal", "-0", "+0", "+denormal", "+normal", "+inf")


def relation(condition, a, b):
    """Whether `condition` holds for the f32 words a and b, as IEEE-754 compares them."""
    if condition in ("f", "tru"):
        return condition == "tru"
    if ieee.is_nan(a) or ieee.is_nan(b):
        return condition == "u" or condition.startswith("n")
    x, y = ieee.ordered(a)[0], ieee.ordered(b)[0]
    held = {"lt": x < y, "eq": x == y, "le": x <= y, "gt": x > y, "lg": x != y, "ge": x >= y, "o": True,
            "u": False}
    return not held[condition[1:]] if condition.startswith("n") else held[condition]


def fp_class(x):
    """The index in CLASSES of the f32 word x."""
    negative = bool(x >> 31)
    if ieee.is_nan(x):
        return 1 if x & 0x00400000 else 0
    magnitude = x & 0x7fffffff
    if magnitude == 0x7f800000:
        return 2 if negative else 9
    if magnitude >= 0x00800000:
        return 3 if negative else 8
    if magnitude:
        return 4 if negative else 7
    return 5 if negative else 6


def compare(name, s0, s1, mode, rules=tuple(COMPARE_RULES)):
    """1 where the compare `name` (v_cmp_* or v_cmpx_*) holds for S0 and S1 under MODE `mode`, else 0."""
    keep = bool(mode >> 4 & 1)
    condition = name.split("_")[2]
    if condition == "class":
        return s1 >> fp_class(s0) & 1
    if not keep and "flush" in rules:
        s0, s1 = ieee.flushed(s0), ieee.flushed(s1)
    return int(relation(condition, s0, s1))
