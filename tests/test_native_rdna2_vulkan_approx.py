"""The approximate float instructions as RADV emits them, against the native words and the model.

evidence/native-rdna2-vulkan-approx.json was written on an RDNA 2 card by
tools/native_rdna2/vulkan_approx.py, over the inputs of
tools/native_rdna2/check_approx.py, whose receipt of the same instructions run
as raw machine code is evidence/native-rdna2-approx.json. Where the driver's
shader runs the instruction alone, its words must hash to the native words of
the MODE value the float mode gives. Where the shader runs more, the test
models the rest: the multiply by 1/(2 pi) before a sine or cosine, and the
scaling of a denormal source under DenormPreserve. No GPU is needed here.
"""
import hashlib
import json
from pathlib import Path
import struct
import unittest

from tools.native_rdna2 import approx_inputs as inputs
from tools.native_rdna2 import ieee_float as ieee
from tools.native_rdna2.check_approx import lanes_of
from tools.native_rdna2.rdna2_float import approx, envs, exact, rdna2, within
from tools.native_rdna2.vulkan_approx import TABLE, records
from tools.native_rdna2.vulkan_float import MODES, stripped
from tests.test_native_rdna2_approx import INFLUENCE
from tests.test_native_rdna2_vulkan import MODE_OF

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence/native-rdna2-vulkan-approx.json"
NATIVE = ROOT / "evidence/native-rdna2-approx.json"

TRIG = ("v_sin_f32", "v_cos_f32", "v_sin_f16", "v_cos_f16")
# 1/(2 pi) as the driver writes it, in f32 and in f16.
TURNS32, TURNS16 = 0x3e22f983, 0x3118
# Under DenormPreserve the driver multiplies a denormal source of these by 2^24 first, and
# the result by the constant here: 2^24, 2^12, 2^-12 and, for the logarithm, -24.
SCALED = {"v_rcp_f32": 0x4b800000, "v_rsq_f32": 0x45800000, "v_sqrt_f32": 0x39800000, "v_log_f32": 0xc1c00000}
UP = 0x4b800000


def digest(words):
    return hashlib.sha256(struct.pack(f"<{len(words)}I", *words)).hexdigest()


def mnemonics(entry):
    return [stripped(line.split()[0]) for line in entry["sequence"]]


def turns(name, word, mode):
    """The angle the sine or cosine instruction receives: the source times 1/(2 pi)."""
    if name.endswith("_f32"):
        return rdna2("v_mul_f32", TURNS32, word, 0, mode)
    if ieee.is_nan(word, ieee.F16):
        return word
    # The product plus -0, which keeps a zero product's sign.
    return ieee.model("v_pk_fmac_f16", word, TURNS16, 0x8000, *envs(mode)) & 0xffff


def candidates(name, word, mode):
    """The words an f32 form may give: the model's, or the two floats around the exact result."""
    want = approx(name, word, 0, 0, mode)
    if want is not None:
        return [want]
    negative, magnitude = ieee.decode(word)
    result = exact(name, -magnitude if negative else magnitude)
    down = ieee.encode(result < 0, abs(result), ieee.Env(ieee.F32, ieee.TOWARD_ZERO))
    return [down, down + 1]


class NativeRdna2VulkanApproxTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.receipt = json.loads(EVIDENCE.read_text(encoding="utf-8"))
        cls.entries = cls.receipt["instructions"]
        cls.native = {e["instruction"]: e for e in json.loads(NATIVE.read_text(encoding="utf-8"))["instructions"]}

    def words(self, name, mode):
        """The recorded words of a kept f32 form under a float mode."""
        modes = self.entries[name]["modes"]
        entry = modes[mode]
        entry = modes[entry.get("same_outputs_as", mode)]
        out = [int(w, 16) for line in modes["default"]["outputs"] for w in line.split()]
        index = {lane[0]: i for i, lane in enumerate(lanes_of(name))}
        for source, word in entry.get("differs_from_default", {}).items():
            out[index[int(source, 16)]] = int(word, 16)
        self.assertEqual(digest(out), entry["outputs_sha256"], (name, mode))
        return out

    def test_receipt_holds_every_instruction_and_mode_from_an_rdna2_card(self):
        self.assertTrue(self.receipt["device"]["rdna2"])
        self.assertEqual(set(self.entries), set(TABLE))
        for name, entry in self.entries.items():
            self.assertEqual(set(entry["modes"]), set(MODES), name)
            self.assertEqual(entry["inputs_sha256"], hashlib.sha256(records(lanes_of(name))).hexdigest(), name)
            for mode in ("rte", "signed-zero-inf-nan"):
                self.assertEqual(entry["modes"][mode].get("same_outputs_as"), "default", (name, mode))

    def test_what_each_shader_ran(self):
        for name, entry in self.entries.items():
            half = name.endswith("_f16")
            alone = [name] + ["v_mov_b32"] * half  # the f16 forms' high half is then set from S2
            if name in TRIG:
                alone.insert(0, "v_mul_f16" if half else "v_mul_f32")
            for mode, record in entry["modes"].items():
                ran = mnemonics(record)
                if name in SCALED and mode == "denorm-preserve":
                    ran = [m for m in ran if m not in ("v_cmp_class_f32", "v_cndmask_b32")]
                    self.assertEqual(ran, ["v_mul_f32", name, "v_mul_f32"], (name, mode))
                else:
                    self.assertEqual(ran, alone, (name, mode))
                if name in TRIG:
                    self.assertIn("0.15915494", record["sequence"][0], (name, mode))
            if "sweep" in entry:
                self.assertEqual(entry["sweep"]["sequence"], entry["modes"]["default"]["sequence"], name)

    def test_an_instruction_run_alone_gives_the_native_words(self):
        """Every word, by hash: the fixed inputs under each float mode, and the dense sweeps."""
        compared = 0
        for name, entry in self.entries.items():
            if name in TRIG:
                continue
            hashes = self.native[name]["results_sha256_by_mode"]
            for mode, record in entry["modes"].items():
                if name in SCALED and mode == "denorm-preserve":
                    continue
                value = MODE_OF[mode]
                key = f"{value:03x}" if f"{value:03x}" in hashes else f"{value & INFLUENCE[name]:03x}"
                self.assertEqual(record["outputs_sha256"], hashes[key], (name, mode))
                compared += 1
            if "sweep" in entry:
                native = self.native[name]["sweep"]
                self.assertEqual((entry["sweep"]["ranges"], entry["sweep"]["lanes"]), (native["ranges"], native["lanes"]))
                self.assertEqual(entry["sweep"]["outputs_sha256"], native["results_sha256_by_mode"]["0c0"], name)
        self.assertEqual(compared, 11 * 5 - 4)

    def test_sine_and_cosine_of_the_rounded_product(self):
        """The shader's v_mul_f32 then v_sin_f32 or v_cos_f32: the model of the product, then
        the instruction's word where it is fixed and its bound elsewhere."""
        for name, mode in (("v_sin_f32", "default"), ("v_sin_f32", "denorm-preserve"), ("v_cos_f32", "default")):
            value = MODE_OF[mode]
            for (source, _, _), word in zip(lanes_of(name), self.words(name, mode)):
                angle = turns(name, source, value)
                want = approx(name, angle, 0, 0, value)
                if want is None:
                    self.assertTrue(within(name, angle, word, value), (name, mode, hex(source), hex(word)))
                else:
                    self.assertEqual(word, want, (name, mode, hex(source)))

    def test_half_sine_and_cosine_of_the_rounded_product(self):
        for name in ("v_sin_f16", "v_cos_f16"):
            for mode, record in self.entries[name]["modes"].items():
                if "same_outputs_as" not in record:
                    value = MODE_OF[mode]
                    got = digest([approx(name, turns(name, s0, value), s1, s2, value) for s0, s1, s2 in lanes_of(name)])
                    self.assertEqual(got, record["outputs_sha256"], (name, mode))

    def test_denormal_sources_under_denorm_preserve(self):
        """The scaled sequence changes results for denormal sources alone, and gives what its
        three instructions give. For the logarithm that is not a logarithm: the driver undoes
        the scaling by multiplying by -24, so log2 of the smallest denormal comes out 3000."""
        value = MODE_OF["denorm-preserve"]
        for name, undo in SCALED.items():
            differs = self.entries[name]["modes"]["denorm-preserve"]["differs_from_default"]
            self.assertTrue(all(ieee.is_denormal(int(source, 16)) for source in differs), name)
            for (source, _, _), word in zip(lanes_of(name), self.words(name, "denorm-preserve")):
                if ieee.is_denormal(source):
                    up = rdna2("v_mul_f32", UP, source, 0, value)
                    allowed = [rdna2("v_mul_f32", undo, w, 0, value) for w in candidates(name, up, value)]
                    self.assertIn(word, allowed, (name, hex(source)))
        log = dict(zip((lane[0] for lane in lanes_of("v_log_f32")), self.words("v_log_f32", "denorm-preserve")))
        self.assertEqual(log[0x00000001], 0x453b8000)  # 3000.0, not -149.0


if __name__ == "__main__":
    unittest.main()
