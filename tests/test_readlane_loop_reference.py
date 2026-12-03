import unittest

from tools.check_paired_wave64 import (M32, M64, START, masked_readlane_loop_program, model_group,
                                     readlane_loop_program, readlane_loop_reference)


class ReadlaneLoopReferenceTests(unittest.TestCase):
    def test_lane63_loops_have_independent_wave_trip_counts_and_masks(self):
        masks = [M64, 0, 1, 1 << 63]
        for shared in (False, True):
            for vcc in (False, True):
                data = [((masks[w] >> lane & 1) << 31) | w for w in range(4) for lane in range(64)]
                rows = model_group(START + readlane_loop_program(vcc, shared), data, 0, 256)
                trips = [17, 1 if vcc else 16, 15, 14]
                for wave in range(4):
                    for lane in range(64):
                        active = masks[wave] >> lane & 1
                        total = sum(range(wave+1, wave+1+trips[wave]))
                        wanted10 = (0x12345678 + total) & M32 if active else 0x12345678
                        wanted11 = trips[wave ^ 1] if shared else trips[wave] if active else 0x76543210
                        self.assertEqual(rows[wave][lane], [wanted10, wanted11, wave+trips[wave], trips[wave]],
                                         (shared, vcc, wave, lane))

    def test_divergent_barrier_sites_are_not_silently_serialized(self):
        program = ['v_readlane_b32 s20, v2, 63', 's_cmp_lt_u32 s20, 1',
                   ('branch', 's_cbranch_scc1', 'end'), 's_barrier', ('label', 'end')]
        with self.assertRaisesRegex(ValueError, 'same barrier'):
            model_group(program, [0] * 128, 0, 128)

    def test_closed_form_matches_instruction_model_for_multiple_bounds(self):
        for first in range(8):
            data = [(lane % 2 << 31) | first for lane in range(64)]
            for limit in (1, 7, 17, 65):
                self.assertEqual(readlane_loop_reference(data, limit),
                                 model_group(START+readlane_loop_program(limit=limit), data, 0, 64)[0])

    def test_nested_exec_keeps_inactive_read_sources_and_guest_breaks(self):
        masks = [M64, 0, 1, 1 << 63]
        data = [((masks[w] >> lane & 1) << 31) | ((lane+w) & 7) for w in range(4) for lane in range(64)]
        rows = model_group(START+masked_readlane_loop_program(), data, 0, 256)
        for wave in range(4):
            source = data[wave*64+63] & 7
            trips = 16-source if masks[wave] >> 63 else 19
            read = 16 if masks[wave] >> 63 else 0
            for lane in range(64):
                start = data[wave*64+lane] & 7
                active = masks[wave] >> lane & 1
                count = min(trips, 16-start) if active else 0
                total = sum(range(start+1, start+1+count))
                self.assertEqual(rows[wave][lane], [(0x12345678+total) & M32,
                                                  trips if active else 0x76543210, read, trips])


if __name__ == '__main__':
    unittest.main()
