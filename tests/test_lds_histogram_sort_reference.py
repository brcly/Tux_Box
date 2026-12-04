import re
import unittest

from tools.check_lds_histogram_sort import FIRST, HEADER, RECORD, SHAPES, counts, program, record, seed, verify


def sorted_words(count, tile):
    """The seed with each tile's records in key order."""
    words = seed(count)
    start = (FIRST + HEADER) // 4
    for first in range(0, count, tile):
        tile_records = sorted((record(n) for n in range(first, min(first + tile, count))), key=lambda r: r[1] & 0x7f)
        for offset, values in enumerate(tile_records):
            at = start + 3 * (first + offset)
            words[at:at + 3] = values
    return words


class LdsHistogramSortReferenceTests(unittest.TestCase):
    def test_accepts_each_tile_in_key_order(self):
        for threads, batch in SHAPES:
            tile = threads * batch
            for count in counts(tile):
                self.assertIsNone(verify(sorted_words(count, tile), count, tile), (threads, batch, count))

    def test_rejects_unsorted_lost_and_stray_records(self):
        tile, count = 512, 512 + 73
        start = (FIRST + HEADER) // 4
        unsorted = seed(count)
        self.assertIn("not ordered", verify(unsorted, count, tile))
        lost = sorted_words(count, tile)
        lost[start:start + 3] = lost[start + 3:start + 6]
        self.assertIn("lost or duplicated", verify(lost, count, tile))
        # Records sorted across the whole buffer instead of within each tile.
        crossed = sorted_words(count, count)
        self.assertIsNotNone(verify(crossed, count, tile))
        stray = sorted_words(count, tile)
        stray[(FIRST + HEADER + RECORD * count) // 4] ^= 1
        self.assertIn("outside the records", verify(stray, count, tile))
        guard = sorted_words(count, tile)
        guard[0] ^= 1
        self.assertIn("outside the records", verify(guard, count, tile))

    def test_keys_cover_every_bin(self):
        self.assertEqual({record(n)[1] & 0x7f for n in range(128)}, set(range(128)))

    def test_programs_keep_records_scan_and_ranks_apart(self):
        # Records live in v10..v33 and ranks in v40..v47; the scan must not reuse them.
        for threads, batch in SHAPES:
            text = " ".join(item for item in program(threads, batch) if isinstance(item, str))
            single = {int(n) for n in re.findall(r"\bv(\d+)\b", text)}
            keys = {11 + 3 * i for i in range(batch)}
            ranks = set(range(40, 40 + batch))
            self.assertEqual(single & set(range(10, 48)), keys | ranks, (threads, batch))


if __name__ == "__main__":
    unittest.main()
