import random
import unittest

from tools.check_paired_wave64 import M64, START, half_add, half_reduce_program, half_reduce_reference, model


class HalfReductionReferenceTests(unittest.TestCase):
    def test_each_level_rounds_instead_of_summing_in_float32(self):
        self.assertEqual(half_add(0x3c00, 0x1000), 0x3c00)  # halfway at 1.0, ties to even
        self.assertEqual(half_add(0x3c01, 0x1000), 0x3c02)
        self.assertEqual(half_add(0x0001, 0x0001), 0x0002)
        self.assertEqual(half_add(0x7bff, 0x7bff), 0x7c00)
        data = [0x80003c00, 0x80001000, 0x80001000] + [0x80000000]*61
        self.assertEqual(half_reduce_reference(data)[0][0], 0x3c00)

    def test_tree_matches_instruction_model_for_masks_and_finite_values(self):
        rng = random.Random(121)
        values = [0, 0x8000, 1, 0x3ff, 0x400, 0x1000, 0x3c00, 0x3c01, 0x3c02, 0xbc00, 0x2800, 0xa800]
        for mask in (0, M64, 1, 1 << 63, 0xaaaaaaaaaaaaaaaa, 0x5555555555555555):
            data = [rng.choice(values) | ((mask >> lane & 1) << 31) for lane in range(64)]
            self.assertEqual(half_reduce_reference(data), model(START+half_reduce_program(), data, 0))


if __name__ == '__main__':
    unittest.main()
