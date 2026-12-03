"""VOP3 CLAMP, OMOD and source modifiers run natively under every MODE value, against the model.

evidence/native-rdna2-float-forms.json was written on an RDNA 2 card by
tools/native_rdna2/check_float_forms.py. For each form it holds the MODE bits
that change any result, a hash of the aimed lanes' results under every
combination of them, a hash of all results under MODE 0xc0, 0x1c0, 0x2c0 and
0x3c0 (the console's MODE[7:0] with each value of DX10 clamp and IEEE, which
nobody has measured on the console), and a few cases under those four. No
GPU is needed here.
"""
from collections import Counter
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import struct
import unittest

from tools.check_float_forms_gpu import FORMS as GPU_FORMS, mix_form
from tools.native_rdna2.check_float_forms import CASES, CONSOLE, FORMS, case_kind, form_inputs, kind
from tools.native_rdna2.rdna2_float import FORM_RULES, form, rdna2

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence/native-rdna2-float-forms.json"
SETS, FIRST = form_inputs()
BASE = lru_cache(maxsize=None)(rdna2)

# The MODE bits that change any result. CLAMP adds DX10 clamp (0x100) to the plain instruction's
# bits; OMOD adds f32 denormal results (0x020) and IEEE (0x200), which turn it off, and the
# rounding field (0x003), which decides an overflow.
INFLUENCE = {
    **{f"{op}_{mods}": 0x333 if "clamp" in mods else 0x233
       for op in ("v_add_f32", "v_sub_f32", "v_mul_f32", "v_mul_legacy_f32", "v_fmac_f32", "v_fma_f32")
       for mods in ("clamp", "mul2", "mul4", "div2", "clamp_mul2", "clamp_mul4", "clamp_div2")},
    "v_min_f32_clamp": 0x310, "v_max_f32_clamp": 0x310, "v_min_f32_mul2": 0x233, "v_max_f32_div2": 0x230,
    "v_fract_f32": 0x233, "v_fract_f32_mul2": 0x233, "v_fract_f32_div2": 0x233,
    "v_cvt_f32_ubyte0_mul2": 0x220, "v_cvt_f32_ubyte2_div2": 0x220, "v_cvt_f32_ubyte3_clamp": 0,
    **{f"v_mul_legacy_f32_{mods}": 0x233 for mods in ("neg1", "neg2", "neg3", "abs1", "abs3")},
    "v_mul_legacy_f32_neg2_clamp": 0x333, "v_mul_legacy_f32_abs1_clamp": 0x333,
    "v_fmac_f32_neg1_clamp": 0x333, "v_fmac_f32_abs2_clamp": 0x333,
    "v_fma_mix_f32_clamp": 0x373, "v_fma_mixlo_f16_clamp": 0x19c, "v_fma_mixhi_f16_clamp": 0x19c,
}
# Case results each rule is needed for, over every form and the four console values.
EXPECTED = {"omod-off": 524, "omod-zero": 28, "clamp-nan": 208, "clamp-zero": 212}
# check_float_forms_gpu.py forms and the native forms that run the same instruction and modifiers.
GPU_PAIRS = {
    "v_mul_legacy_f32_e64 v{d}, v4, v5 clamp": "v_mul_legacy_f32_clamp",
    "v_mul_legacy_f32_e64 v{d}, -v4, v5": "v_mul_legacy_f32_neg1",
    "v_mul_legacy_f32_e64 v{d}, v4, -v5": "v_mul_legacy_f32_neg2",
    "v_mul_legacy_f32_e64 v{d}, -v4, -v5": "v_mul_legacy_f32_neg3",
    "v_mul_legacy_f32_e64 v{d}, |v4|, v5": "v_mul_legacy_f32_abs1",
    "v_mul_legacy_f32_e64 v{d}, |v4|, |v5|": "v_mul_legacy_f32_abs3",
    "v_mul_legacy_f32_e64 v{d}, v4, -v5 clamp": "v_mul_legacy_f32_neg2_clamp",
    "v_mul_legacy_f32_e64 v{d}, |v4|, v5 clamp": "v_mul_legacy_f32_abs1_clamp",
    "v_mul_legacy_f32_e64 v{d}, v4, v5 mul:2": "v_mul_legacy_f32_mul2",
    "v_mul_legacy_f32_e64 v{d}, v4, v5 div:2": "v_mul_legacy_f32_div2",
    "v_fmac_f32_e64 v{d}, v4, v5 clamp": "v_fmac_f32_clamp",
    "v_fmac_f32_e64 v{d}, -v4, v5 clamp": "v_fmac_f32_neg1_clamp",
    "v_fmac_f32_e64 v{d}, v4, |v5| clamp": "v_fmac_f32_abs2_clamp",
    "v_fmac_f32_e64 v{d}, v4, v5 mul:2": "v_fmac_f32_mul2",
    "v_fmac_f32_e64 v{d}, v4, v5 div:2": "v_fmac_f32_div2",
    "v_fract_f32 v{d}, s20": "v_fract_f32",
    "v_fract_f32_e64 v{d}, v4 mul:2": "v_fract_f32_mul2",
    "v_fract_f32_e64 v{d}, v4 div:2": "v_fract_f32_div2",
    "v_cvt_f32_ubyte0_e64 v{d}, v4 mul:2": "v_cvt_f32_ubyte0_mul2",
    "v_cvt_f32_ubyte2_e64 v{d}, v4 div:2": "v_cvt_f32_ubyte2_div2",
    "v_cvt_f32_ubyte3_e64 v{d}, v4 clamp": "v_cvt_f32_ubyte3_clamp",
    mix_form(0, 1, clamp=True): "v_fma_mix_f32_clamp",
}
# Which of its candidates check_float_forms_gpu.py's model gives the card's case results, under each
# console value: None is its first expectation, a string the alternative, False none of them.
NAN_CLAMPED = {0x0c0: {None}, 0x1c0: {None, "NaN clamped to 0"}, 0x2c0: {None}, 0x3c0: {None, "NaN clamped to 0"}}
OMOD_OFF = {0x0c0: {None}, 0x1c0: {None}, 0x2c0: {None, False}, 0x3c0: {None, False}}
OMOD_KEPT = {0x0c0: {None}, 0x1c0: {None}, 0x2c0: {None, "OMOD kept -0", False},
             0x3c0: {None, "OMOD kept -0", False}}
FIRST_ONLY = dict.fromkeys(CONSOLE, {None})
GPU_ANSWERS = {label: FIRST_ONLY for label in GPU_PAIRS}
GPU_ANSWERS.update({label: NAN_CLAMPED for label in GPU_PAIRS if label.endswith("clamp")
                    and "ubyte" not in label})
GPU_ANSWERS.update({label: OMOD_OFF for label in GPU_PAIRS if "mul:2" in label or "div:2" in label})
GPU_ANSWERS.update({"v_fmac_f32_e64 v{d}, v4, v5 mul:2": OMOD_KEPT, "v_fmac_f32_e64 v{d}, v4, v5 div:2": OMOD_KEPT})


def digest(words):
    return hashlib.sha256(struct.pack(f"<{len(words)}I", *words)).hexdigest()


class NativeRdna2FloatFormsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.receipt = json.loads(EVIDENCE.read_text(encoding="utf-8"))
        cls.entries = {e["form"]: e for e in cls.receipt["forms"]}
        cls.cases = {name: {mode: [int(w, 16) for w in e["cases"][f"{mode:03x}"].split()] for mode in CONSOLE}
                     for name, e in cls.entries.items()}

    def modes(self, name):
        bits = [1 << b for b in range(10) if int(self.entries[name]["mode_bits_that_change_results"], 16) >> b & 1]
        return sorted({sum(b for j, b in enumerate(bits) if k >> j & 1) for k in range(1 << len(bits))})

    def test_receipt_covers_the_forms(self):
        self.assertEqual(self.receipt["mismatches"], 0)
        self.assertEqual(list(self.entries), FORMS)
        for name in FORMS:
            records = b"".join(struct.pack("<QQII", 0, s2, s1, s0) for s0, s1, s2 in SETS[kind(name)])
            self.assertEqual(self.entries[name]["inputs_sha256"], hashlib.sha256(records).hexdigest(), name)
            self.assertEqual(self.entries[name]["cases"]["sources"], case_kind(name))
        sources = {k: [" ".join(f"{x:08x}" for x in lane) for lane in v] for k, v in CASES.items()}
        self.assertEqual(self.receipt["case_sources"], sources)

    def test_mode_bits_that_matter(self):
        self.assertEqual({n: int(e["mode_bits_that_change_results"], 16) for n, e in self.entries.items()}, INFLUENCE)

    def test_model_reproduces_the_aimed_lanes_under_every_mode(self):
        for name, entry in self.entries.items():
            lanes = SETS[kind(name)][FIRST[kind(name)]:]
            words = [form(name, *lane, mode, base=BASE) for mode in self.modes(name) for lane in lanes]
            self.assertEqual(digest(words), entry["aimed_results_sha256"], name)

    def test_model_reproduces_every_lane_under_the_console_values(self):
        for name, entry in self.entries.items():
            for mode in CONSOLE:
                words = [form(name, *lane, mode, base=BASE) for lane in SETS[kind(name)]]
                self.assertEqual(digest(words), entry["results_sha256"][f"{mode:03x}"], (name, mode))

    def test_each_rule_is_needed(self):
        counts = Counter()
        for name, by_mode in self.cases.items():
            for mode, words in by_mode.items():
                for lane, got in zip(CASES[case_kind(name)], words):
                    self.assertEqual(form(name, *lane, mode, base=BASE), got, (name, mode, lane))
                    counts.update(rule for rule in FORM_RULES
                                  if form(name, *lane, mode, tuple(r for r in FORM_RULES if r != rule), BASE) != got)
        self.assertEqual(dict(counts), EXPECTED)

    def test_rules_by_hand(self):
        c = self.cases
        qnan, snan, neg_zero = 0, 1, 2
        # CLAMP: a NaN gives +0 only with DX10 clamp, whatever IEEE says; -0 and negatives give +0.
        for mode, nan in ((0x0c0, 0x7fc00000), (0x1c0, 0), (0x2c0, 0x7fc00000), (0x3c0, 0)):
            self.assertEqual(c["v_add_f32_clamp"][mode][qnan], nan)
            self.assertEqual(c["v_fma_mix_f32_clamp"][mode][-1] == 0, nan == 0)  # an f16 NaN source
        self.assertEqual(c["v_mul_f32_clamp"][0x0c0][snan], 0x7f800001)  # passed through, not quieted
        self.assertEqual(c["v_mul_f32_clamp"][0x2c0][snan], 0x7fc00001)
        self.assertEqual(c["v_fma_mixlo_f16_clamp"][0x0c0][qnan], 0x7e00)
        self.assertEqual(c["v_fma_mixhi_f16_clamp"][0x1c0][qnan], 0)
        for mode in CONSOLE:
            self.assertEqual(c["v_add_f32_clamp"][mode][neg_zero], 0)
            self.assertEqual(c["v_mul_f32_clamp"][mode][8], 0)  # -0.5
            self.assertEqual(c["v_mul_f32_clamp"][mode][11], 0x3f800000)  # 1 + 2^-23
        # OMOD scales before CLAMP: 0.75 * 2 clamps to 1, and 2 / 2 is 1.
        self.assertEqual(c["v_fma_f32_clamp_mul2"][0x0c0][9], 0x3f800000)
        self.assertEqual(c["v_fma_f32_clamp_div2"][0x0c0][10], 0x3f800000)
        self.assertEqual(c["v_fma_f32_clamp_div2"][0x0c0][11], 0x3f000001)
        # OMOD with IEEE off: exact, -0 becomes +0, MAX * 2 is infinity, MIN_NORMAL / 2 a zero of its sign.
        self.assertEqual(c["v_fma_f32_mul2"][0x0c0][neg_zero], 0)
        self.assertEqual(c["v_fma_f32_mul2"][0x0c0][13], 0x7f800000)
        self.assertEqual(c["v_fma_f32_mul4"][0x0c0][12], 0x7f800000)  # 2^127 * 4
        self.assertEqual(c["v_fma_f32_div2"][0x0c0][4], 0x80000000)
        self.assertEqual(c["v_fma_f32_div2"][0x0c0][5], 0)
        self.assertEqual(c["v_fma_f32_mul2"][0x0c0][9], 0x3fc00000)
        self.assertEqual(c["v_fma_f32_mul2"][0x0c0][snan], 0x7f800001)
        # OMOD with IEEE on does nothing at all: -0 stays -0 and 0.75 stays 0.75.
        for mode in (0x2c0, 0x3c0):
            self.assertEqual(c["v_fma_f32_mul2"][mode][neg_zero], 0x80000000)
            self.assertEqual(c["v_fma_f32_mul2"][mode][9], 0x3f400000)
            self.assertEqual(c["v_cvt_f32_ubyte2_div2"][mode][9], 0x42800000)  # byte 2 of 0x3f400000: 64
        self.assertEqual(c["v_cvt_f32_ubyte2_div2"][0x0c0][9], 0x42000000)
        # The legacy product of a zero is +0 with any source modifier, and the fraction stays below 1.
        for name in ("v_mul_legacy_f32_neg1", "v_mul_legacy_f32_neg3", "v_mul_legacy_f32_abs1"):
            self.assertEqual(c[name][0x0c0][neg_zero], 0)
        self.assertEqual(c["v_fract_f32"][0x0c0][7], 0x3f7fffff)  # fract(-2^-25)
        # Bit 5 turns OMOD off too, and the rounding field decides an overflow.
        self.assertEqual(form("v_add_f32_mul2", 0x3f400000, 0x80000000, 0, 0x0e0), 0x3f400000)
        self.assertEqual(form("v_add_f32_mul2", 0x3f400000, 0x80000000, 0, 0x0d0), 0x3fc00000)
        self.assertEqual(form("v_add_f32_mul2", 0x7f7fffff, 0x80000000, 0, 0x0c3), 0x7f7fffff)

    def test_answers_to_the_float_forms_check(self):
        models = {f[0]: f[3] for f in GPU_FORMS}
        for label, name in GPU_PAIRS.items():
            lanes = CASES[case_kind(name)]
            answers = {mode: {models[label](*lane).reason(got) for lane, got in zip(lanes, self.cases[name][mode])}
                       for mode in CONSOLE}
            self.assertEqual(answers, GPU_ANSWERS[label], label)


if __name__ == "__main__":
    unittest.main()
