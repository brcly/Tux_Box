"""The approximate float instructions run natively under every MODE value, against the model.

evidence/native-rdna2-approx.json was written on an RDNA 2 card by
tools/native_rdna2/check_approx.py. For each instruction it holds the MODE
bits that change any result and a hash of the results under every
combination of them. The f16 forms and v_ldexp_f32 are modeled exactly, so
the model must reproduce every hash. The f32 forms are not: the receipt keeps
their words for a fixed subset of the inputs under MODE 0xc0, which must
match the model where it gives a word and lie within its bound where it
gives None. No GPU is needed here.

Reproducing a whole f16 table takes 65,536 exact results, so the ordinary run
does that under the console's MODE alone and leaves the other MODE values to
the special-case tables, which hold every source MODE treats differently.
`python -m tests.test_native_rdna2_approx --exhaustive` reproduces every table
under every recorded MODE value, as check_approx.py does on the card.
"""
import hashlib
import json
from pathlib import Path
import struct
import sys
import unittest

from tools.check_basic_alu_gpu import FLOATS, HALF, Either, matches
from tools.native_rdna2 import approx_inputs as inputs
from tools.native_rdna2.check_approx import (HALF_DESTINATION, OPS, SHOWN, SPECIAL, SPECIAL16, SPECIAL_EXPONENTS,
                                             lanes_of, special_lanes)
from tools.native_rdna2.rdna2_float import APPROX16, APPROX32, approx, within

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence/native-rdna2-approx.json"
START = 0xc0
# Set by `--exhaustive`: every table under every recorded MODE value.
EXHAUSTIVE = False
# Every this-many-th half is enough to hold the ALU check's f16 models to the card's words.
HALF_STEP = 16

# The f32 forms other than sine ignore every MODE bit but IEEE; sine also reads the f32
# denormal controls. The f16 forms read the f16 denormal controls they can meet.
INFLUENCE = {**dict.fromkeys(("v_rcp_f32", "v_rcp_iflag_f32", "v_rsq_f32", "v_sqrt_f32", "v_log_f32", "v_exp_f32",
                              "v_cos_f32"), 0x200),
             "v_sin_f32": 0x230, "v_ldexp_f32": 0x233,
             "v_rcp_f16": 0x2c0, "v_rsq_f16": 0x240, "v_sqrt_f16": 0x240, "v_log_f16": 0x240,
             "v_exp_f16": 0x280, "v_sin_f16": 0x2c0, "v_cos_f16": 0x200}


def digest(words):
    return hashlib.sha256(struct.pack(f"<{len(words)}I", *words)).hexdigest()


class NativeRdna2ApproxTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.receipt = json.loads(EVIDENCE.read_text(encoding="utf-8"))
        cls.entries = {e["instruction"]: e for e in cls.receipt["instructions"]}

    def test_receipt_covers_the_instructions(self):
        self.assertEqual(self.receipt["failures"], 0)
        self.assertEqual(list(self.entries), OPS)
        for op, entry in self.entries.items():
            records = b"".join(struct.pack("<QQII", 0, s2, s1, s0) for s0, s1, s2 in lanes_of(op))
            self.assertEqual(entry["inputs_sha256"], hashlib.sha256(records).hexdigest(), op)
        self.assertEqual(self.receipt["special_sources"], [f"{w:08x}" for w in SPECIAL])
        self.assertEqual(self.receipt["special_sources_f16"], [f"{w:04x}" for w in SPECIAL16])
        self.assertEqual(self.receipt["special_sources_ldexp"], [f"{a:08x} {b:08x}" for a, b in SPECIAL_EXPONENTS])

    def test_mode_bits_that_matter(self):
        self.assertEqual({op: int(e["mode_bits_that_change_results"], 16) for op, e in self.entries.items()}, INFLUENCE)

    def test_rcp_iflag_is_rcp(self):
        rcp, iflag = self.entries["v_rcp_f32"], self.entries["v_rcp_iflag_f32"]
        self.assertEqual(rcp["results_sha256_by_mode"], iflag["results_sha256_by_mode"])
        self.assertEqual(rcp["sweep"]["results_sha256_by_mode"], iflag["sweep"]["results_sha256_by_mode"])

    def test_model_reproduces_the_exact_forms(self):
        """Every lane of the exactly modeled forms under the console's MODE value, and for
        v_ldexp_f32 also with none, each one and all of the bits it reads set. --exhaustive
        takes every recorded MODE value for every form."""
        for op in ("v_ldexp_f32",) + APPROX16:
            lanes = lanes_of(op)
            hashes = self.entries[op]["results_sha256_by_mode"]
            self.assertIn(f"{START:03x}", hashes, op)
            for mode, want in hashes.items():
                value = int(mode, 16)
                set_bits = bin(value & INFLUENCE[op]).count("1")
                near = op == "v_ldexp_f32" and (set_bits <= 1 or value == INFLUENCE[op])
                if EXHAUSTIVE or value == START or near:
                    self.assertEqual(digest([approx(op, *lane, value) for lane in lanes]), want, (op, mode))

    def test_special_tables_cover_every_recorded_mode(self):
        """The ordinary run leans on the special-case tables for the MODE values it does not
        reproduce whole, so each form must have one for every value it has a hash for."""
        for op, entry in self.entries.items():
            self.assertEqual(set(entry["special"]), set(entry["results_sha256_by_mode"]), op)

    def test_f32_words_match_the_model_or_its_bound(self):
        groups = inputs.groups()
        shown = {w for g in SHOWN for w in groups[g]}
        words = [w for w in inputs.edges() if w in shown]
        for op in APPROX32:
            got = [int(w, 16) for w in self.entries[op]["mode_0c0"].split()]
            self.assertEqual(len(got), len(words))
            for source, word in zip(words, got):
                want = approx(op, source, 0, 0, START)
                if want is None:
                    self.assertTrue(within(op, source, word, START), (op, hex(source), hex(word)))
                else:
                    self.assertEqual(word, want, (op, hex(source)))

    def test_special_cases(self):
        for op, entry in self.entries.items():
            lanes = special_lanes(op)
            for mode, line in entry["special"].items():
                for lane, word in zip(lanes, (int(w, 16) for w in line.split())):
                    want = approx(op, *lane, int(mode, 16))
                    if want is None:
                        self.assertTrue(within(op, lane[0], word, int(mode, 16)), (op, mode, lane))
                    else:
                        self.assertEqual(word, want, (op, mode, [hex(x) for x in lane]))

    def special(self, op, source, mode=START):
        table = SPECIAL16 if op in APPROX16 else SPECIAL
        return int(self.entries[op]["special"][f"{mode:03x}"].split()[table.index(source)], 16)

    def test_special_cases_by_hand(self):
        s = self.special
        nan = 0xffc00000
        # Denormals read as zeros of their sign and tiny results flush, whatever MODE says.
        self.assertEqual(s("v_rcp_f32", 0x007fffff, 0x200), 0x7f800000)
        self.assertEqual(s("v_rcp_f32", 0x7f7fffff), 0)
        self.assertEqual(s("v_sqrt_f32", 0x807fffff), 0x80000000)
        self.assertEqual(s("v_rsq_f32", 0x80000000), 0xff800000)
        self.assertEqual(s("v_log_f32", 0x00000001), 0xff800000)
        self.assertEqual(s("v_log_f32", 0x80000000), 0xff800000)
        for op, source in (("v_rsq_f32", 0xbf800000), ("v_sqrt_f32", 0xff800000), ("v_log_f32", 0xbf800000),
                           ("v_sin_f32", 0x7f800000), ("v_cos_f32", 0xff800000)):
            self.assertEqual(s(op, source), nan, op)
        self.assertEqual(s("v_exp_f32", 0xc2fc0000), 0x00800000)  # 2^-126
        self.assertEqual(s("v_exp_f32", 0xc2fe0000), 0)  # 2^-127, flushed
        self.assertEqual(s("v_exp_f32", 0x43000000), 0x7f800000)
        # A signaling NaN comes back as it is with IEEE clear, quieted with it set.
        self.assertEqual(s("v_rcp_f32", 0x7f800001), 0x7f800001)
        self.assertEqual(s("v_rcp_f32", 0x7f800001, 0x200), 0x7fc00001)
        # Angles are in turns, whole turns drop exactly, and a zero result is +0 except from -0.
        self.assertEqual(s("v_sin_f32", 0x3e800000), 0x3f800000)
        self.assertEqual(s("v_sin_f32", 0x80000000), 0x80000000)
        self.assertEqual(s("v_sin_f32", 0xbf800000), 0)
        self.assertEqual(s("v_sin_f32", 0xbf000000), 0)
        self.assertEqual(s("v_cos_f32", 0x3e800000), 0)
        self.assertEqual(s("v_sin_f32", 0x4b800001), 0)
        self.assertEqual(s("v_sin_f32", 0x3e000000), 0x3f3504f4)  # one unit above sin(pi/4)
        # v_sin_f32 keeps a denormal source and result when MODE says so.
        self.assertEqual(s("v_sin_f32", 0x00000001, 0x030), 0x00000006)
        self.assertEqual(s("v_sin_f32", 0x00000001, 0x010), 0)
        # f16: correctly rounded, the high half kept.
        self.assertEqual(s("v_rcp_f16", 0x0001, 0x0c0), HALF_DESTINATION & 0xffff0000 | 0x7c00)
        self.assertEqual(s("v_rsq_f16", 0x8000), HALF_DESTINATION & 0xffff0000 | 0xfc00)

    def test_alu_check_models(self):
        """What tools/check_basic_alu_gpu.py's models make of the card's words under MODE 0xc0.
        Each model takes a denormal source flushed, as MODE says, or kept (`Either`). The
        flushed side accepts every word the card gives; the kept side rejects only where a
        denormal source or result is read as IEEE-754 would."""
        groups = inputs.groups()
        shown = {w for g in SHOWN for w in groups[g]}
        words = [w for w in inputs.edges() if w in shown]
        rejected = {}
        for op in APPROX32:
            model = FLOATS[op][1]
            got = [int(w, 16) for w in self.entries[op]["mode_0c0"].split()]
            wants = [model(s, 0, 0) for s in words]
            for s, w, want in zip(words, got, wants):
                flushed = want.flushed if isinstance(want, Either) else want
                self.assertTrue(matches(w, flushed), (op, hex(s), hex(w)))
            rejected[op] = [hex(s) for s, w, want in zip(words, got, wants)
                            if not matches(w, want.kept if isinstance(want, Either) else want)]
        for op, sources in rejected.items():
            for source in sources:
                self.assertTrue(0 < int(source, 16) & 0x7fffffff < 0x00800000, (op, source))
        self.assertEqual({op: len(v) for op, v in rejected.items()}, REJECTED)
        # The f16 models accept the halves the card gives (the model's words are the card's,
        # by test_model_reproduces_the_exact_forms): the special sources and every
        # HALF_STEP-th half, or every half with --exhaustive. v_log_f16 has no model.
        halves = list(inputs.halves())
        chosen = halves if EXHAUSTIVE else sorted(set(halves[::HALF_STEP]) | set(SPECIAL16))
        for op in APPROX16:
            if op in HALF:
                model = HALF[op][1]
                bad = [h for h in chosen if not model(h, 0, 0).matches(approx(op, h, 0, 0, START) & 0xffff)]
                self.assertEqual(bad, [], op)


# Card words under MODE 0xc0 the ALU check's models reject, of the receipt's fixed subset: the
# sources are denormals, which the card reads as zeros. rcp's rejections are the denormals with a
# finite reciprocal; rsq, sqrt and log reject every nonzero denormal of either sign there.
REJECTED = {"v_rcp_f32": 10, "v_rcp_iflag_f32": 10, "v_rsq_f32": 81, "v_sqrt_f32": 81, "v_log_f32": 81,
            "v_exp_f32": 0, "v_sin_f32": 0, "v_cos_f32": 0}


if __name__ == "__main__":
    if "--exhaustive" in sys.argv:
        sys.argv.remove("--exhaustive")
        EXHAUSTIVE = True
    unittest.main()
