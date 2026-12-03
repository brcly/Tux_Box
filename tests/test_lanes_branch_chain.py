import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples/lanes"))

import branch_chain_fixture  # noqa: E402
from project_tuxbox.verify import LANES_SCENARIOS  # noqa: E402


class BranchChainTests(unittest.TestCase):
    def test_scenario_is_registered_exported_and_gated_alone(self):
        source = (ROOT / "examples/lanes/selftest.cpp").read_text()
        registered = source.split("constexpr Scenario scenarios[] = {", 1)[1].split("};", 1)[0]
        exported = source.split("const wchar_t* const selftest_scenarios[] = {", 1)[1].split("};", 1)[0]
        self.assertIn('L"branch-chain"', registered)
        self.assertIn('L"branch-chain"', exported)
        # Its gate raises the pipeline deadline, so it is not one of the shared ones.
        self.assertNotIn("branch-chain", LANES_SCENARIOS)
        self.assertIn('"lanes-selftest-branch-chain"', (ROOT / "project_tuxbox/verify.py").read_text())

    def test_every_branch_has_its_own_condition(self):
        branches = 300
        lines = [line for line in branch_chain_fixture.source(branches).splitlines() if "[branch] if" in line]
        self.assertEqual(len(lines), branches)
        factors = [re.search(r"key \* ([0-9]+)u", line).group(1) for line in lines]
        self.assertEqual(len(set(factors)), branches)
        self.assertIn(f"branch_chain_branches = {branches};", branch_chain_fixture.header(branches))


if __name__ == "__main__":
    unittest.main()
