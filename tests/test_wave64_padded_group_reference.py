import unittest

from tools.check_wave64_padded_group import (COUNTS, FIRST, INPUT_SETS, PARTNER, RECEIVED, SHAPES, inputs, instrument,
                                             model, received, seed, verify)


def console(shape, case, program="widen"):
    """The buffer a console leaves."""
    words = seed(case)
    counts = model(shape, case)
    words[FIRST + COUNTS:FIRST + COUNTS + len(counts)] = counts
    if program in PARTNER:
        words[FIRST + RECEIVED:FIRST + RECEIVED + len(counts)] = received(program, shape, case)
    return words


class Wave64PaddedGroupReferenceTests(unittest.TestCase):
    def test_accepts_the_console_result(self):
        for shape in SHAPES.values():
            for case in range(INPUT_SETS):
                self.assertIsNone(verify(shape, case, console(shape, case)), (shape, case))

    def test_accepts_the_inputs_each_lane_receives(self):
        for program in PARTNER:
            for case in range(INPUT_SETS):
                self.assertIsNone(verify(SHAPES["8x8"], case, console(SHAPES["8x8"], case, program), program))

    def test_a_backward_permute_reads_within_the_lanes_half(self):
        self.assertEqual([PARTNER["bpermute"](lane) for lane in (0, 31, 32, 63)], [31, 0, 63, 32])
        self.assertEqual(received("quad", SHAPES["8x8"], 2)[:4], [inputs(2)[lane] for lane in (1, 0, 3, 2)])
        shape = SHAPES["8x8"]
        # A permute across the whole 64 lanes reads lane 63 - L instead.
        words = console(shape, 2, "bpermute")
        words[FIRST + RECEIVED:FIRST + RECEIVED + 64] = [inputs(2)[63 - lane] for lane in range(64)]
        self.assertIn("thread 0 received", verify(shape, 2, words, "bpermute"))

    def test_counts_only_the_lanes_of_the_group(self):
        small, half, whole = (model(SHAPES[name], 2) for name in ("4x4", "32x1", "8x8"))
        # A group that wants every lane counts only its own threads.
        self.assertEqual((small[0], half[0], whole[0]), (16, 32, 64))
        # Some cases count lanes past 16 or 32 that a smaller group must leave out.
        cases = range(INPUT_SETS)
        self.assertTrue(any(model(SHAPES["4x4"], c)[0] != model(SHAPES["32x1"], c)[0] for c in cases))
        self.assertTrue(any(model(SHAPES["32x1"], c)[0] != model(SHAPES["8x8"], c)[0] for c in cases))

    def test_rejects_a_count_of_each_lane_alone_and_a_stray_word(self):
        shape = SHAPES["32x1"]
        words = console(shape, 4)
        # One lane's own bit, as a translation without the wave's ballot counts.
        words[FIRST + COUNTS:FIRST + COUNTS + 32] = [int(v != 0) for v in seed(4)[FIRST:FIRST + 32]]
        self.assertIn("counted", verify(shape, 4, words))
        words = console(shape, 4)
        words[FIRST + COUNTS + 32] ^= 1
        self.assertIn("changed", verify(shape, 4, words))

    def test_instruments_both_forms(self):
        one = ("[WaveSize(64)]\nvoid main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {\n"
               "    v0 = gtid.x; v1 = gtid.y; v2 = gtid.z;\n    s8 = gid.x; s9 = gid.y; s10 = gid.z;\n}\n")
        text = instrument(one, SHAPES["8x8"])
        self.assertIn("v6 = output[(gtid.x + 8u * gtid.y + 64u * gtid.z)];", text)
        self.assertIn("output[64u + (gtid.x + 8u * gtid.y + 64u * gtid.z)] = v10;", text)
        self.assertNotIn("v11", text)
        self.assertIn("output[128u + (gtid.x + 8u * gtid.y + 64u * gtid.z)] = v11;", instrument(one, SHAPES["8x8"], True))
        paired = ("[WaveSize(32)]\nvoid main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {\n"
                  "    uint tb_pair = WaveGetLaneIndex(), tb_first = (gtid.x / 32u) * 64u;\n"
                  "    s8 = gid.x; s9 = gid.y; s10 = gid.z;\n}\n")
        text = instrument(paired, SHAPES["32x1"])
        self.assertIn("v6__[1] = output[(tb_first + tb_pair + 32u)];", text)
        # Upper lanes past the group store nothing.
        self.assertIn("if ((tb_first + tb_pair + 32u) < 32u) output[64u + (tb_first + tb_pair + 32u)] = v10__[1];", text)
        with self.assertRaises(ValueError):
            instrument("void main() {\n}\n", SHAPES["8x8"])


if __name__ == "__main__":
    unittest.main()
