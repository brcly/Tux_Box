import tempfile
import unittest
from pathlib import Path

from project_tuxbox import runtime_shaders


class UnsuppliedLaunch(unittest.TestCase):
    def check(self, text):
        with tempfile.TemporaryDirectory() as tmp:
            hlsl = Path(tmp) / "shader.hlsl"
            hlsl.write_text(text)
            return runtime_shaders.reads_unsupplied_launch(hlsl)

    def test_the_header_line_marks_the_program(self):
        self.assertTrue(self.check("// entry-live registers (read before written): s0 s9\n"
                                   "// unsupplied launch registers: s0 s9\nfloat main() {}\n"))

    def test_a_program_without_the_line_is_not_marked(self):
        self.assertFalse(self.check("// entry-live registers (read before written): v2\nfloat main() {}\n"))
        # The line only counts among the header lines, not in the body.
        self.assertFalse(self.check("// a\n// b\n// c\n// d\n// unsupplied launch registers: s0\n"))

    def test_a_missing_file_is_not_marked(self):
        self.assertFalse(runtime_shaders.reads_unsupplied_launch(Path("/nonexistent/shader.hlsl")))


if __name__ == "__main__":
    unittest.main()
