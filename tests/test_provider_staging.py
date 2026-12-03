from pathlib import Path
from tempfile import TemporaryDirectory
import os
import unittest

from project_tuxbox import provider_staging as staging


class ProviderStaging(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        root = Path(self.temp.name)
        self.built, self.game = root / "build", root / "game"
        self.game.mkdir()
        self.exe = self.game / "game.exe"
        self.exe.write_bytes(b"MZ")
        self.messages = []

    def tearDown(self):
        self.temp.cleanup()

    def build(self, name, data):
        folder, _ = staging.PROVIDERS[name]
        path = self.built / folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def stage(self):
        return staging.stage_providers(self.exe, self.messages.append, built=self.built)

    def test_a_stale_staged_provider_is_replaced_with_the_build(self):
        self.build("d3d12_xs.dll", b"new d3d12")
        self.build("xmem.dll", b"new xmem")
        (self.game / "d3d12_xs.dll").write_bytes(b"old d3d12")
        (self.game / "xmem.dll").write_bytes(b"new xmem")
        self.assertEqual(self.stage(), ["d3d12_xs.dll"])
        self.assertEqual((self.game / "d3d12_xs.dll").read_bytes(), b"new d3d12")
        self.assertTrue(any("d3d12_xs.dll" in message for message in self.messages))

    def test_a_provider_the_folder_does_not_have_is_not_added(self):
        self.build("d3d12_xs.dll", b"new d3d12")
        self.build("xapu.dll", b"new xapu")
        (self.game / "d3d12_xs.dll").write_bytes(b"new d3d12")
        self.assertEqual(self.stage(), [])
        self.assertFalse((self.game / "xapu.dll").exists())

    def test_a_folder_without_a_staged_d3d12_provider_is_left_alone(self):
        # An original package ships its own XboxBvhBuilder.dll; only a working
        # copy TuxBox was staged into is updated.
        self.build("XboxBvhBuilder.dll", b"tuxbox builder")
        (self.game / "XboxBvhBuilder.dll").write_bytes(b"title builder")
        self.assertEqual(self.stage(), [])
        self.assertEqual((self.game / "XboxBvhBuilder.dll").read_bytes(), b"title builder")

    def test_a_hard_linked_original_is_not_written_through(self):
        self.build("d3d12_xs.dll", b"new d3d12")
        original = Path(self.temp.name) / "original.dll"
        original.write_bytes(b"old d3d12")
        os.link(original, self.game / "d3d12_xs.dll")
        self.assertEqual(self.stage(), ["d3d12_xs.dll"])
        self.assertEqual(original.read_bytes(), b"old d3d12")
        self.assertEqual((self.game / "d3d12_xs.dll").read_bytes(), b"new d3d12")

    def test_a_staged_name_in_another_case_is_updated_in_place(self):
        self.build("GameInput.dll", b"new input")
        self.build("d3d12_xs.dll", b"d3d12")
        (self.game / "d3d12_xs.dll").write_bytes(b"d3d12")
        (self.game / "gameinput.dll").write_bytes(b"old input")
        self.assertEqual(self.stage(), ["gameinput.dll"])
        self.assertEqual((self.game / "gameinput.dll").read_bytes(), b"new input")
        self.assertEqual(sorted(path.name for path in self.game.iterdir()), ["d3d12_xs.dll", "game.exe", "gameinput.dll"])


if __name__ == "__main__":
    unittest.main()
