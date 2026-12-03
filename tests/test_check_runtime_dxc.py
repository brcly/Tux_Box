"""The synthetic DXC check fails on a slower path, not only on a failed compile."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

from project_tuxbox.runtime_shaders import ShaderRefused
import tools.check_runtime_dxc as check


class SyntheticPrograms(unittest.TestCase):
    def test_the_lanes_fixtures_give_console_containers(self):
        programs = check.synthetic_programs()
        self.assertGreaterEqual(len(programs), 20)
        self.assertTrue(all(data[:4] == b"DXBC" for data in programs.values()))
        self.assertIn("shader_fixture.shader", programs)


class Verdict(unittest.TestCase):
    def run_with(self, outcomes):
        """Run the check over fake programs whose compiles end as `outcomes` says."""
        programs = {name: b"DXBC" + name.encode() for name in outcomes}

        def compile_request(source, key, tools, cache, session, route):
            name = next(n for n in outcomes if key == check.key_of(programs[n]))
            outcome = outcomes[name]
            if outcome == "refused":
                raise ShaderRefused("needs a root", cached=False)
            if outcome == "failed":
                raise ValueError("dxc failed (1)")
            route.extend(outcome)
            return True

        lines = []
        with TemporaryDirectory() as work, \
                mock.patch.object(check, "synthetic_programs", return_value=programs), \
                mock.patch.object(check, "compile_request", side_effect=compile_request):
            code = check.run(("xshader", "dxc", "dxv"), Path(work), report=lines.append)
        return code, "\n".join(lines)

    def test_every_program_on_the_fast_path_passes(self):
        code, report = self.run_with({"a": ["fast"], "b": ["fast"], "c": "refused"})
        self.assertEqual(code, 0, report)
        self.assertIn("2 fast, 1 refused, 0 slower, 0 failed", report)

    def test_a_fast_flag_crash_that_still_compiles_fails_the_check(self):
        code, report = self.run_with({"a": ["fast"], "b": ["fast: dxc failed (-11)", "default"]})
        self.assertEqual(code, 1)
        self.assertIn("b: fast: dxc failed (-11) -> default", report)

    def test_a_program_that_no_longer_compiles_fails_the_check(self):
        code, report = self.run_with({"a": "failed"})
        self.assertEqual(code, 1)
        self.assertIn("a: dxc failed (1)", report)


if __name__ == "__main__":
    unittest.main()
