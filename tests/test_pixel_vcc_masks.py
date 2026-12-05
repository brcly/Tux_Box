import unittest

from tools.check_pixel_vcc_masks import check_discard_draw, retire_draw, retired_packets
from tools.check_pixel_wave_replay import CLEAR, WORDS


class RetiredPixelVotes(unittest.TestCase):
    def test_real_discard_votes_include_peer_quads_and_exclude_empty_ones(self):
        launch = [CLEAR] * 256
        for pixel in (0, 1, 16, 17, 4, 5, 20, 21, 8, 9, 24, 25):
            launch[pixel] = (64, 0, 0, 0)
        pixels = [CLEAR] * 256
        for pixel, lane in ((0, 32), (1, 33), (16, 34), (8, 0), (9, 1), (24, 2)):
            # Both surviving quads have three live lanes. An entire middle quad retires.
            positive = int(pixel in (0, 8))
            pixels[pixel] = (7, 7, (64 << 8) | lane, 2 | positive)
        self.assertEqual(check_discard_draw(launch, pixels), (6, 6, 0))
        pixels[0] = (7, 7, (64 << 8) | 32, 0)
        with self.assertRaisesRegex(ValueError, "branch"):
            check_discard_draw(launch, pixels)

    def test_full_quad_has_ambiguous_vote_when_a_peer_can_be_partial(self):
        launch = [CLEAR] * 256
        pixels = [CLEAR] * 256
        for pixel, lane in ((2, 0), (3, 1), (18, 2), (19, 3), (10, 4)):
            launch[pixel] = (32, 0, lane, 0)
            positive = int(pixel in (2, 19, 10))
            pixels[pixel] = (31, 0, (32 << 8) | lane, 2 | positive)
        self.assertEqual(check_discard_draw(launch, pixels), (5, 1, 0))
        pixels[10] = CLEAR
        with self.assertRaisesRegex(ValueError, "survival"):
            check_discard_draw(launch, pixels)
        launch[10] = CLEAR
        for pixel in (2, 3, 18, 19):
            pixels[pixel] = (15, 0, pixels[pixel][2], 0)
        self.assertEqual(check_discard_draw(launch, pixels), (4, 0, 4))

    def test_whole_quad_retirement_and_upper_half_vote(self):
        # One explicitly inactive quad, then a partially live quad in the high wave32 half.
        rows = [(int(lane >= 4 and lane != 32), 0x3f800000, lane, 1) for lane in range(64)]
        _, _, data, expected = retired_packets(64, rows)
        masks = [flag for flag, *_ in WORDS.iter_unpack(data)]
        self.assertEqual(masks[:4], [0] * 4)
        self.assertEqual(masks[32:36], [2, 3, 3, 3])
        self.assertTrue(all(record[-1] == 1 for record in expected if record))

    def test_wholly_retired_quads_do_not_cast_votes(self):
        rows = [(int(lane >= 4), 0xbf800000, lane, 1) for lane in range(32)]
        _, _, _, expected = retired_packets(32, rows)
        self.assertTrue(all(record[-1] == 0 for record in expected if record))

    def test_native_capture_must_match_the_live_mask_and_the_selected_color(self):
        pixels = [CLEAR] * 256
        for lane, pixel in enumerate((0, 1, 16, 17)):
            # A full quad at launch loses its bottom-right lane. The wave now
            # takes the per-lane arm, so the top-left pixel becomes positive.
            live = pixel != 17
            pixels[pixel] = (32, 0, lane, (live << 2) | 2 | int(lane in (0, 3)))
        _, _, _, expected = retire_draw(pixels, recorded=True)
        self.assertEqual(expected[:4], [(0, 1, 1, 1), (1, 1, 0, 1), (16, 1, 0, 1), None])
        pixels[0] = (32, 0, 0, 4)  # A launch-only vote would select the zero sum.
        with self.assertRaisesRegex(ValueError, "branch color"):
            retire_draw(pixels, recorded=True)
