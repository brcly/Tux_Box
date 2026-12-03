import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

from project_tuxbox import shader_prep


class TranslatorChoice(unittest.TestCase):
    def setUp(self):
        self.env = mock.patch.dict(os.environ, {}, clear=False)
        self.env.start()
        os.environ.pop("TUXBOX_XSHADER", None)

    def tearDown(self):
        self.env.stop()

    def test_a_built_translator_is_used_without_cargo(self):
        with TemporaryDirectory() as root:
            release = Path(root) / "x86_64-unknown-linux-gnu" / "release"
            release.mkdir(parents=True)
            xshader = release / "xshader"
            xshader.write_bytes(b"translator")
            with mock.patch.object(shader_prep, "_compile_translator",
                                   side_effect=AssertionError("must not compile")):
                self.assertEqual(shader_prep.built_translator(root), xshader)

    def test_a_tree_without_a_translator_asks_for_the_build_script(self):
        with TemporaryDirectory() as root:
            with mock.patch.object(shader_prep, "built_translator", return_value=None), \
                 mock.patch.object(shader_prep, "_compile_translator",
                                   side_effect=AssertionError("must not compile")):
                with self.assertRaisesRegex(ValueError, "run python build.py all"):
                    shader_prep.shader_compiler()

    def test_a_pinned_translator_wins(self):
        with mock.patch.object(shader_prep, "built_translator",
                               side_effect=AssertionError("the pin decides")):
            os.environ["TUXBOX_XSHADER"] = "/bin/sh"
            self.assertEqual(shader_prep.shader_compiler(), Path("/bin/sh"))

    def test_build_compiles_the_sources(self):
        with mock.patch.object(shader_prep, "_compile_translator",
                               return_value=Path("/built/xshader")) as compile:
            os.environ["TUXBOX_XSHADER"] = "/bin/sh"
            self.assertEqual(shader_prep.shader_compiler(build=True), Path("/built/xshader"))
            compile.assert_called_once()

    def test_a_binary_without_sources_to_compare_is_still_used(self):
        with TemporaryDirectory() as root:
            release = Path(root) / "host" / "release"
            release.mkdir(parents=True)
            xshader = release / "xshader"
            xshader.write_bytes(b"translator")
            os.utime(xshader, (0, 0))
            with mock.patch.object(shader_prep, "ROOT", Path("/nonexistent")):
                self.assertEqual(shader_prep.built_translator(root), xshader)


if __name__ == "__main__":
    unittest.main()
