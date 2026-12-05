import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

from tools.check_pixel_election_bounds import candidate_words, excluded_observer, independent, readback_risk, snapshot_risk, table_risk


class PixelElectionBounds(unittest.TestCase):
    def test_second_word_reuses_total_span(self):
        self.assertEqual(candidate_words((31, 32), (0xffffffff, 0xffffffff)), (1 << 31, 3))
        self.assertEqual(candidate_words((0, 31), (0xffffffff, 0xffffffff)), (0xffffffff, 0))

    def test_grouping_can_be_irrelevant_with_different_endpoints(self):
        self.assertTrue(independent((31, 32), (30, 63), (1 << 31, 3)))
        self.assertFalse(independent((31, 32), (30, 63), (1 << 30, 4)))

    def test_reversed_and_signed_overflow_ranges_are_outside_proof(self):
        for outer in ((9, 8), (0, 0x7fffffff), (0, 0xffffffff), (-1, 12)):
            with self.assertRaises(ValueError):
                independent((8, 8), outer, (0, 0))
        with self.assertRaises(ValueError):
            independent((8, 9), (9, 12), (0, 0))

    def test_independent_table_indices_match_pairwise_check(self):
        headers = [(30, 32), (31, 32), (31, 33)]
        words = [(1 << 31, 1), (1 << 30, 4)]
        self.assertEqual(table_risk(headers, words), (1 << 30, 4))
        outer = (30, 33)
        for values in words:
            risk = table_risk(headers, [values])
            self.assertEqual(not any(risk), all(independent(h, outer, values) for h in headers))
        self.assertEqual(table_risk(headers, words[:1]), (0, 0))

    def test_short_or_missing_tables_cannot_certify_unseen_words(self):
        for headers, rows in (([(31, 32)], [(0,)]), ([], [(0, 0)]), ([(0, 0)], []),
                              ([(0, 0)], [(1, 0), (1,)])):
            with self.assertRaises(ValueError):
                table_risk(headers, rows)

    def test_readback_uses_typed_view_offsets_and_summary_bits(self):
        # A poison prefix and trailing header sit outside the reachable range.
        header = struct.pack("<4I", 0xffffffff, 0xffffffff, 0, 0)
        header += struct.pack("<4I", 30, 32, 0xdead, 0xbeef) * 1022
        header += struct.pack("<4I", 31, 32, 0, 0)
        header += struct.pack("<4I", 31, 33, 0, 0) + bytes([255]) * 16
        words = [0xffffffff, 1, 1 << 31, 4, *([0] * 10)]
        data = b"".join(struct.pack("<2I", value, 0xffffffff) for value in words)
        bounds = (header, "R32G32B32A32_UINT", 1, 1025)
        self.assertFalse(any(readback_risk(bounds, (data, "R32G32_UINT", 1, 13), 0)))
        enabled = data[:8] + struct.pack("<I", 3) + data[12:]
        risk = readback_risk(bounds, (enabled, "R32G32_UINT", 1, 13), 0)
        self.assertEqual(risk, (0, 4, *([0] * 10)))

    def test_manifest_reads_a_second_cell_from_a_shared_resource(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            header = struct.pack("<2I", 31, 32) * 1023 + struct.pack("<2I", 30, 33)
            # Only the second record enables word 1. Word 0 is disabled in both.
            cells = [0] + [0xffffffff] * 12 + [2, 0xffffffff, 4] + [0] * 10
            (root / "data.bin").write_bytes(header + struct.pack("<26I", *cells))
            hdr = dict(resource="data.bin", format="R32G32_UINT", component_mapping="identity",
                       first_element=0, num_elements=1024)
            words = dict(resource="data.bin", format="R32_UINT", component_mapping="identity",
                         first_element=len(header) // 4, num_elements=26)
            manifest = root / "draw.json"
            info = dict(header=hdr, payload=words, max_cell=1)
            manifest.write_text(json.dumps(info))
            self.assertEqual(snapshot_risk(manifest), (0, 4, *([0] * 10)))
            words["component_mapping"] = "yyyy"
            manifest.write_text(json.dumps(info))
            with self.assertRaisesRegex(ValueError, "identity"):
                snapshot_risk(manifest)

    def test_readback_rejects_uncovered_indices_and_unsupported_views(self):
        header = (bytes(1024 * 8), "R32G32_UINT", 0, 1024)
        payload = (bytes(13 * 4), "R32_UINT", 0, 13)
        cases = [
            (header, payload, 1),
            ((bytes(1023 * 8), "R32G32_UINT", 0, 1023), payload, 0),
            ((bytes(1024 * 8), "R32G32_FLOAT", 0, 1024), payload, 0),
            ((bytes(1024 * 4), "R32_UINT", 0, 1024), payload, 0),
            (header, (bytes(13 * 4), "R32_UINT", 1, 13), 0),
            (header, payload, -1),
            ((struct.pack("<2I", 0, 384) * 1024, "R32G32_UINT", 0, 1024), payload, 0),
        ]
        for args in cases:
            with self.subTest(header=args[0][1:], payload=args[1][1:], cell=args[2]):
                with self.assertRaises(ValueError):
                    readback_risk(*args)

    def test_excluded_observer_can_see_a_different_word_with_fixed_endpoints(self):
        for width in (32, 64):
            _, groups, _, expected = excluded_observer(width)
            self.assertEqual(groups, 2)
            self.assertEqual(expected[0], (0, 0, 1, 0))
            self.assertEqual(expected[width], (1, 0, 1, 0))
