"""The float family run natively under every MODE value, against the models and the Vulkan receipt.

evidence/native-rdna2-float.json was written on an RDNA 2 card by
tools/native_rdna2/check_float.py, over the inputs of the Vulkan receipt. It
holds a hash of the results under every combination of the MODE bits that
matter, and the words under MODE 0xc0, the translator's starting value. No
GPU is needed here.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct
import unittest

from tools.native_rdna2 import ieee_float as ieee
from tools.native_rdna2.check_float import OPS, START
from tools.native_rdna2.rdna2_float import RULES, rdna2
from tools.native_rdna2.vulkan_float import input_sets
from tools.check_basic_alu_gpu import PACKED, ROUNDED_TWICE, Native, matches, mix_f32, mix_to_half, results

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence/native-rdna2-float.json"
VULKAN = ROOT / "evidence/native-rdna2-vulkan-float.json"
SETS = input_sets()

# The MODE bits that change any result. 0x003 and 0x00c round f32 and f16,
# 0x010 and 0x020 keep f32 denormal sources and results, 0x040 and 0x080 the
# f16 ones, and 0x200 is IEEE. DX10 clamp (0x100) changes nothing here.
INFLUENCE = {
    **dict.fromkeys(["v_add_f32", "v_sub_f32", "v_mul_f32", "v_fmac_f32", "v_fma_f32", "v_mul_legacy_f32"], 0x233),
    "v_min_f32": 0x210, "v_max_f32": 0x210, "v_floor_f32": 0x210, "v_ceil_f32": 0x210,
    "v_rndne_f32": 0x200, "v_trunc_f32": 0x200, "v_cvt_f32_i32": 0x003, "v_cvt_i32_f32": 0, "v_cvt_u32_f32": 0,
    "v_fma_mix_f32": 0x273, "v_fma_mixlo_f16": 0x09c, "v_pk_fmac_f16": 0x2cc,
    "v_fmac_legacy_f32": 0x203, "v_fma_legacy_f32": 0x203,
}
# The MODE value each Vulkan float mode reproduces, with the bits that don't matter clear.
VULKAN_MODES = {"default": 0xc0, "denorm-preserve": 0xf0, "denorm-flush": 0x00, "rte": 0xc0,
                "signed-zero-inf-nan": 0xc0}
# Results under MODE 0xc0 each rule is needed for, beyond the exact IEEE-754 model.
EXPECTED = {"flush": 592, "invalid-first": 43, "invalid-negative": 131, "nan-kept": 1329, "sub-negates": 97}
# Opcodes the gfx1030 assembler names differently: the console's v_mac_legacy_f32 and
# v_mad_legacy_f32 encodings are gfx1030's v_fmac_legacy_f32 and v_fma_legacy_f32.
ALU_CHECK_NAMES = {"v_fmac_legacy_f32": "v_mac_legacy_f32", "v_fma_legacy_f32": "v_mad_legacy_f32"}


def digest(words):
    return hashlib.sha256(struct.pack(f"<{len(words)}I", *words)).hexdigest()


def repo_model(name, lane):
    """check_basic_alu_gpu.py's expectation of the result word."""
    if name == "v_fma_mix_f32":
        return mix_f32("lff")(*lane)
    if name == "v_fma_mixlo_f16":
        return mix_to_half("fff")(*lane)
    if name == "v_pk_fmac_f16":
        return PACKED["v_pk_fma_f16"][1](*lane)
    return results(ALU_CHECK_NAMES.get(name, name), list(lane))[0]


def responsible(name, lane, got, mode=START):
    if name in ALU_CHECK_NAMES or name == "v_mul_legacy_f32" or ieee.model(name, *lane) == got:
        return ()
    return tuple(rule for rule in RULES if rdna2(name, *lane, mode, tuple(r for r in RULES if r != rule)) != got)


class NativeRdna2FloatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.receipt = json.loads(EVIDENCE.read_text(encoding="utf-8"))
        cls.entries = {e["instruction"]: e for e in cls.receipt["instructions"]}
        cls.start = {name: [int(w, 16) for line in e["mode_0c0"] for w in line.split()]
                     for name, e in cls.entries.items()}

    def test_receipt_covers_the_family_on_the_vulkan_inputs(self):
        self.assertEqual(self.receipt["mismatches"], 0)
        self.assertEqual(list(self.entries), list(OPS))
        for name, kind in OPS.items():
            records = b"".join(struct.pack("<QQII", 0, s2, s1, s0) for s0, s1, s2 in SETS[kind])
            self.assertEqual(self.entries[name]["inputs_sha256"], hashlib.sha256(records).hexdigest(), name)

    def test_mode_bits_that_matter(self):
        self.assertEqual({n: int(e["mode_bits_that_change_results"], 16) for n, e in self.entries.items()}, INFLUENCE)

    def test_model_reproduces_every_mode(self):
        for name, entry in self.entries.items():
            lanes = SETS[OPS[name]]
            for mode, want in entry["results_sha256_by_mode"].items():
                self.assertEqual(digest([rdna2(name, *lane, int(mode, 16)) for lane in lanes]), want, (name, mode))

    def test_vulkan_modes_are_these_mode_values(self):
        vulkan = json.loads(VULKAN.read_text(encoding="utf-8"))["instructions"]
        for name, entry in vulkan.items():
            hashes = self.entries[name]["results_sha256_by_mode"]
            for mode, record in entry["modes"].items():
                words = [int(w, 16) for line in entry["modes"][record.get("same_outputs_as", mode)]["outputs"]
                         for w in line.split()][::entry["words_per_lane"]]
                # Other MODE values can give the same words where these inputs never reach a bit.
                found = [m for m, h in hashes.items() if h == digest(words)]
                self.assertIn(f"{VULKAN_MODES[mode] & INFLUENCE[name]:03x}", found, (name, mode))

    def test_mode_0c0_against_ieee_754(self):
        counts, wrong = Counter(), []
        for name, words in self.start.items():
            self.assertEqual(digest(words), self.entries[name]["results_sha256_by_mode"][f"{START & INFLUENCE[name]:03x}"])
            for lane, got in zip(SETS[OPS[name]], words):
                if rdna2(name, *lane, START) != got:
                    wrong.append((name, lane))
                counts.update(responsible(name, lane, got))
        self.assertEqual(wrong, [])
        self.assertEqual(dict(counts), EXPECTED)

    def test_alu_check_models_under_mode_0c0(self):
        # The ALU check's programs run under MODE 0xc0, and its models expect the card's
        # words exactly, without the tolerances it allows a host.
        rejected, tolerated = Counter(), Counter()
        for name, words in self.start.items():
            for lane, got in zip(SETS[OPS[name]], words):
                want = repo_model(name, lane)
                rejected[name] += not matches(got, want)
                tolerated[name] += bool(isinstance(want, Native) and want.reason(got))
        self.assertEqual(+rejected, Counter())
        self.assertEqual(+tolerated, Counter())

    def test_legacy_multiply_adds_round_once(self):
        # The ALU check expects these encodings to round once, as here, and tolerates
        # RDNA 1's rounding twice, which the console may keep.
        for name in ALU_CHECK_NAMES:
            twice = Counter()
            for lane, got in zip(SETS["f32"], self.start[name]):
                want = repo_model(name, lane)
                self.assertEqual(got, want.bits, (name, lane))
                twice.update(reason for reason, _ in want.tolerances)
            self.assertEqual(twice[ROUNDED_TWICE], 70, name)

    def test_mode_fields_by_hand(self):
        one, tiny, snan = 0x3f800000, 0x00000001, 0x7f800001
        self.assertEqual(rdna2("v_add_f32", one, 0x33800000, 0, 0xc0), one)  # a tie to even
        self.assertEqual(rdna2("v_add_f32", one, 0x33800000, 0, 0xc1), 0x3f800001)  # toward +inf
        self.assertEqual(rdna2("v_add_f32", one, 0x7f7fffff, 0, 0xc3), 0x7f7fffff)  # toward zero: no overflow
        self.assertEqual(rdna2("v_add_f32", one, 0xbf800000, 0, 0xc2), 0x80000000)  # toward -inf: -0
        # Bit 4 keeps denormal sources, bit 5 denormal results.
        self.assertEqual(rdna2("v_add_f32", tiny, 0, 0, 0xc0), 0)
        self.assertEqual(rdna2("v_add_f32", tiny, 0, 0, 0xd0), 0)
        self.assertEqual(rdna2("v_add_f32", tiny, 0, 0, 0xf0), tiny)
        self.assertEqual(rdna2("v_floor_f32", 0x807fffff, 0, 0, 0xd0), 0xbf800000)
        # IEEE quiets NaN results, and lets min and max return a signaling NaN, quieted.
        self.assertEqual(rdna2("v_add_f32", snan, one, 0, 0xc0), snan)
        self.assertEqual(rdna2("v_add_f32", snan, one, 0, 0x2c0), 0x7fc00001)
        self.assertEqual(rdna2("v_min_f32", snan, one, 0, 0xc0), one)
        self.assertEqual(rdna2("v_min_f32", snan, one, 0, 0x2c0), 0x7fc00001)
        self.assertEqual(rdna2("v_min_f32", 0x7fc00000, one, 0, 0x2c0), one)
        self.assertEqual(rdna2("v_mul_f32", 0x7f800000, 0, 0, 0x2c0), 0xffc00000)
        # The DX9 forms: zero times anything is +0, and the multiply-adds flush denormals in any MODE.
        self.assertEqual(rdna2("v_mul_legacy_f32", 0, 0x7f800000, 0, 0xc0), 0)
        self.assertEqual(rdna2("v_fma_legacy_f32", 0x80000000, 0x7fc00000, 0x3f800000, 0xc0), one)
        self.assertEqual(rdna2("v_fma_legacy_f32", one, tiny, 0, 0xf0), 0)
        self.assertEqual(rdna2("v_fma_f32", one, tiny, 0, 0xf0), tiny)


if __name__ == "__main__":
    unittest.main()
