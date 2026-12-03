"""The f32 compares: rdna2_float.compare() against IEEE-754 and the card.

tools/native_rdna2/check_compare.py runs each v_cmp_*_f32 and v_cmpx_*_f32 natively
under every MODE value and writes evidence/native-rdna2-compare.json;
tools/native_rdna2/vulkan_compare.py runs them as RADV emits them and writes
evidence/native-rdna2-vulkan-compare.json. The receipt tests check the model's rules
(COMPARE_RULES) against both. No GPU is needed here.
"""
import hashlib
import json
from pathlib import Path
import re
import unittest

from tools.native_rdna2.check_compare import OPS, bits_line, class_lanes, lane_sets
from tools.native_rdna2.rdna2_float import CLASSES, CONDITIONS, compare, fp_class, relation
from tools.native_rdna2.vulkan_compare import CLASS_MASK, TABLE
from tools.native_rdna2.vulkan_float import EDGE_F32
from tests.test_native_rdna2_vulkan import MODE_OF

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence/native-rdna2-compare.json"
VULKAN = ROOT / "evidence/native-rdna2-vulkan-compare.json"
KEEP, FLUSH = 0xf0, 0xc0
NAN, SNAN, INF, DENORMAL = 0x7fc00000, 0x7f800001, 0x7f800000, 0x00000001


class CompareModelTests(unittest.TestCase):
    def test_ieee_relations(self):
        self.assertTrue(relation("lt", 0xff800000, INF))
        self.assertTrue(relation("eq", 0x80000000, 0x00000000))
        self.assertFalse(relation("lt", 0x80000000, 0x00000000))
        self.assertTrue(relation("lg", 0x3f800000, 0x3f800001))
        self.assertTrue(relation("ge", INF, INF))
        for condition in ("lt", "eq", "le", "gt", "lg", "ge", "o"):
            self.assertFalse(relation(condition, NAN, 0), condition)
            self.assertFalse(relation(condition, 0, SNAN), condition)
        for condition in ("u", "nge", "nlg", "ngt", "nle", "neq", "nlt"):
            self.assertTrue(relation(condition, NAN, NAN), condition)
        self.assertFalse(relation("f", NAN, NAN))
        self.assertTrue(relation("tru", NAN, NAN))

    def test_conditions_are_consistent_on_every_lane(self):
        held = {c: [compare(f"v_cmp_{c}_f32", a, b, mode) for a, b, _ in lane_sets()["f32"] for mode in (KEEP, FLUSH)]
                for c in CONDITIONS}
        for c in ("lt", "eq", "le", "gt", "lg", "ge", "o"):
            self.assertEqual(held["n" + c if c != "o" else "u"], [1 - x for x in held[c]], c)
        self.assertEqual(held["le"], [x | y for x, y in zip(held["lt"], held["eq"])])
        self.assertEqual(held["lg"], [x | y for x, y in zip(held["lt"], held["gt"])])
        self.assertEqual(set(held["f"]), {0})
        self.assertEqual(set(held["tru"]), {1})

    def test_cmpx_is_the_same_compare(self):
        for a, b, _ in lane_sets()["f32"][:256]:
            for c in CONDITIONS:
                self.assertEqual(compare(f"v_cmpx_{c}_f32", a, b, FLUSH), compare(f"v_cmp_{c}_f32", a, b, FLUSH))

    def test_denormal_sources_follow_mode_bit_4(self):
        self.assertEqual(compare("v_cmp_eq_f32", DENORMAL, 0, FLUSH), 1)
        self.assertEqual(compare("v_cmp_eq_f32", DENORMAL, 0, KEEP), 0)
        self.assertEqual(compare("v_cmp_eq_f32", DENORMAL, 0, FLUSH, rules=()), 0)
        self.assertEqual(compare("v_cmp_lt_f32", 0x807fffff, 0x00000000, FLUSH), 0)
        self.assertEqual(compare("v_cmp_lt_f32", 0x807fffff, 0x00000000, KEEP), 1)
        # v_cmp_class_f32 does not flush: a denormal stays +denormal under every MODE.
        self.assertEqual(compare("v_cmp_class_f32", DENORMAL, 1 << 7, FLUSH), 1)
        self.assertEqual(compare("v_cmp_class_f32", DENORMAL, 1 << 6, FLUSH), 0)
        self.assertEqual(compare("v_cmp_class_f32", DENORMAL, 1 << 7, KEEP), 1)

    def test_classes(self):
        want = {0x7f800001: 0, 0x7fc00000: 1, 0xffc12345: 1, 0xff800000: 2, 0xbf800000: 3, 0x807fffff: 4,
                0x80000000: 5, 0x00000000: 6, 0x00400000: 7, 0x7f7fffff: 8, 0x7f800000: 9}
        self.assertEqual({x: fp_class(x) for x in want}, want)
        self.assertEqual(len(CLASSES), 10)
        for x in EDGE_F32:
            self.assertEqual(compare("v_cmp_class_f32", x, 0x3ff, KEEP), 1)
            self.assertEqual(sum(compare("v_cmp_class_f32", x, 1 << k, KEEP) for k in range(10)), 1)

    def test_class_lanes_cover_every_bit_of_every_edge(self):
        lanes = class_lanes()
        self.assertEqual(len(lanes) % 64, 0)
        self.assertTrue({(x, m) for x, m, _ in lanes} >= {(x, 1 << k) for x in EDGE_F32 for k in range(10)})


class CompareToolTests(unittest.TestCase):
    def test_kernels_are_the_instructions(self):
        source = (ROOT / "tools/native_rdna2/compare.hip").read_text(encoding="utf-8")
        self.assertEqual(re.findall(r"^CMPX?\((\w+)\)$", source, re.M), list(OPS))
        self.assertEqual([op for op in OPS if op.startswith("v_cmpx_")],
                         [op.replace("v_cmp_", "v_cmpx_") for op in OPS if op.startswith("v_cmp_")])

    def test_vulkan_table(self):
        self.assertLessEqual(set(TABLE), set(OPS))
        for name, (kind, condition) in TABLE.items():
            self.assertIn(kind, lane_sets())
            if name.endswith("_class_f32"):
                self.assertIn(condition, CLASS_MASK)


def digest(results):
    return hashlib.sha256(bits_line(results).encode()).hexdigest()


@unittest.skipUnless(EVIDENCE.exists(), "no native compare receipt recorded yet")
class CompareReceiptTests(unittest.TestCase):
    def test_model_reproduces_every_mode(self):
        receipt = json.loads(EVIDENCE.read_text(encoding="utf-8"))
        self.assertEqual(receipt["mismatches"], 0)
        sets = lane_sets()
        self.assertEqual([e["instruction"] for e in receipt["instructions"]], list(OPS))
        for entry in receipt["instructions"]:
            name, lanes = entry["instruction"], sets[entry["inputs"]]
            for mode, want in entry["results_sha256_by_mode"].items():
                got = [compare(name, a, b, int(mode, 16)) for a, b, _ in lanes]
                self.assertEqual(digest(got), want, (name, mode))


@unittest.skipUnless(VULKAN.exists(), "no Vulkan compare receipt recorded yet")
class VulkanCompareReceiptTests(unittest.TestCase):
    def test_recorded_runs_match_the_model(self):
        receipt = json.loads(VULKAN.read_text(encoding="utf-8"))
        sets = lane_sets()
        for name, entry in receipt["instructions"].items():
            condition = TABLE[name][1]
            lanes = sets[entry["inputs"]]
            for mode, record in entry["modes"].items():
                if record.get("not_emitted"):
                    continue
                digits = "".join(entry["modes"][record.get("same_outputs_as", mode)]["outputs"])
                want = [compare(name, a, CLASS_MASK[condition] if name.endswith("_class_f32") else b, MODE_OF[mode])
                        for a, b, _ in lanes]
                self.assertEqual(digits, bits_line(want), (name, mode))


if __name__ == "__main__":
    unittest.main()
