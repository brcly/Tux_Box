import unittest

from tools.frosty_gpu_guest import read_receipt


class GuestReceiptTests(unittest.TestCase):
    RECEIPT = "adapter=10de:1e84\nwave_lanes_max=32\n" + "".join(
        f"compare{number:02}w32_case{number}_words=1216\n" for number in range(200))

    def test_complete_receipt(self):
        fields = read_receipt(self.RECEIPT)
        self.assertEqual(fields["adapter"], "10de:1e84")
        self.assertEqual(fields["compare199w32_case199_words"], "1216")
        self.assertEqual(len(fields), 202)

    def test_guest_killed_inside_a_line(self):
        # A killed guest leaves only the C runtime's full 4 KiB buffers on disk.
        fields = read_receipt(self.RECEIPT[:4096])
        self.assertEqual(fields["wave_lanes_max"], "32")
        cut = self.RECEIPT[:4096].rsplit("\n", 1)[1]
        self.assertNotIn("=", cut)
        self.assertNotIn(cut, fields)
        self.assertEqual(len(fields), self.RECEIPT[:4096].count("\n"))

    def test_guest_killed_inside_a_value(self):
        # The fragment must not pass for a shorter value.
        text = self.RECEIPT[:self.RECEIPT.index("1216\n", 100) + 2]
        self.assertTrue(text.endswith("=12"))
        self.assertEqual(len(read_receipt(text)), text.count("\n"))

    def test_windows_line_endings(self):
        self.assertEqual(read_receipt("adapter=1002:13c0\r\nerror=device\r\n"),
                         dict(adapter="1002:13c0", error="device"))


if __name__ == "__main__":
    unittest.main()
