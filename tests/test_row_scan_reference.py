import random
import unittest

from tools.check_paired_wave64 import M32, M64, START, model, row_scan64_program, row_scan64_reference, selected


class RowScanReferenceTests(unittest.TestCase):
    def test_exclusive_oracle_matches_instruction_model_with_masks_and_overflow(self):
        rng = random.Random(73)
        for mask in [0, M64, 1, 1 << 63, M32, M32 << 32, 0xaaaaaaaaaaaaaaaa, 0x5555555555555555]:
            for values in [[1] * 64, list(range(1, 65)), [0x7fffffff] * 64,
                           [rng.randrange(0x80000000) for _ in range(64)]]:
                data = [value | ((mask >> lane & 1) << 31) for lane, value in enumerate(values)]
                self.assertEqual(row_scan64_reference(data), model(START+row_scan64_program(), data, 0), hex(mask))

    def test_scan_is_exclusive_not_a_whole_wave_sum(self):
        data = [0x80000001] * 64
        rows = row_scan64_reference(data)
        self.assertEqual([row[0] for row in rows], list(range(64)))
        self.assertEqual(rows[0][2:], [32, 63])

    def test_automatic_scan_covers_each_group_and_console_encoding(self):
        cases = [(name, threads) for name, _, threads in selected() if name.startswith('auto_row_scan')]
        self.assertEqual(len(cases), 8)
        for console in ('', '_console'):
            for threads in (64, 128, 256):
                self.assertIn((f'auto_row_scan{console}_x{threads//64}', threads), cases)
        # The scan behind loops that overlap without nesting.
        for threads in (64, 128):
            self.assertIn((f'auto_row_scan_loops_x{threads//64}', threads), cases)


if __name__ == '__main__':
    unittest.main()
