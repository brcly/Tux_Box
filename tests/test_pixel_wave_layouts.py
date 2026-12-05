import unittest

from tools.survey_pixel_wave_layouts import CLEAR, observed, tile_streams
from tools.check_pixel_wave_replay import WORDS, packets, validate_draw
from tools.check_pixel_range_election import membership_range


class WaveLayoutRecords(unittest.TestCase):
    def test_range_peer_only_changes_its_recorded_wave(self):
        # Pixel 68 is the only input that expands the range below bit eight.
        # Give it the same wave as pixel 0, then move it to pixel 2's wave.
        pixels = [CLEAR] * 256
        pixels[0] = (32, 0, 0, 0)
        pixels[2] = (32, 2, 0, 0)
        for first in (0, 2):
            pixels[68] = (32, first, 12, 0)
            width, count, packet, expected = membership_range(pixels)
            self.assertEqual((width, count), (32, 2))
            self.assertEqual([expected[0][0], expected[32][0]], [7, 8] if first == 0 else [8, 7])
            entries = list(WORDS.iter_unpack(packet))
            self.assertEqual(entries[1], (0, (1 << 31) | 63, 0xffffffff, 0xffffffff))
            self.assertEqual(expected[1], (0, 0, 0, 0))

    def test_capture_missing_one_interior_pixel(self):
        pixels = [(32, 0, 0, 0)] * 256
        pixels[68] = CLEAR
        with self.assertRaisesRegex(ValueError, "68"):
            validate_draw("wave_replay_full_full", pixels)

    def test_diagonal_edge_excludes_pixel_centers_on_the_far_edge(self):
        pixels = [(64, 0, 0, 0) if p % 16 + p // 16 < 15 else CLEAR for p in range(256)]
        validate_draw("wave_replay_edge_full", pixels)
        pixels[15] = (64, 0, 3, 3)
        with self.assertRaisesRegex(ValueError, "15"):
            validate_draw("wave_replay_edge_full", pixels)

    def test_tile_model_rejects_swapped_slots_in_the_same_wave(self):
        morton = (0, 1, 8, 9, 2, 3, 10, 11, 16, 17, 24, 25, 18, 19, 26, 27)
        self.assertEqual(len(tile_streams(64, {morton})), 192)
        swapped = (1, 0, *morton[2:])
        self.assertEqual(tile_streams(64, {swapped}), set())

    def test_two_screen_quads_cannot_claim_the_same_slot(self):
        pixels = [CLEAR] * 256
        pixels[0] = pixels[2] = (32, 0, 0, 3)
        with self.assertRaises(ValueError):
            observed(pixels)

    def test_first_pixel_must_be_the_lowest_covered_lane(self):
        pixels = [CLEAR] * 256
        pixels[0] = (64, 2, 0, 3)
        pixels[2] = (64, 2, 4, 3)
        with self.assertRaises(ValueError):
            observed(pixels)
        with self.assertRaises(ValueError):
            packets(pixels)

    def test_first_lane_can_be_nonzero(self):
        pixels = [CLEAR] * 256
        pixels[1] = (32, 1, 5, 3)
        width, groups, active = observed(pixels)
        self.assertEqual((width, groups, active), (32, {frozenset({0})}, {0}))
