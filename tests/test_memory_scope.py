import unittest

from project_tuxbox import memory_scope as scope

GIB = 1 << 30
MEMINFO = "MemTotal:       31457280 kB\nMemFree:  1 kB\nSwapTotal:      31457280 kB\n"


class MemoryScope(unittest.TestCase):
    def command(self, environ=None, meminfo=MEMINFO, have=True, pid=7):
        return scope.scope_command(["python", "tuxbox.py", "run", "game.exe"], environ or {}, meminfo,
                                   available=have, pid=pid, platform="linux")

    def test_limits_follow_the_machine(self):
        command = self.command()
        self.assertEqual(command[:4], ["systemd-run", "--user", "--scope", "--quiet"])
        self.assertIn(f"--property=MemoryMax={21 * GIB}", command)
        self.assertIn(f"--property=MemoryHigh={19 * GIB}", command)
        self.assertIn(f"--property=MemorySwapMax={15 * GIB}", command)
        self.assertIn("--unit=tuxbox-7", command)
        self.assertEqual(command[-4:], ["python", "tuxbox.py", "run", "game.exe"])

    def test_no_scope_inside_one_or_when_turned_off(self):
        self.assertIsNone(self.command({scope.MARKER: "1"}))
        self.assertIsNone(self.command({"TUXBOX_MEMORY_SCOPE": "0"}))

    def test_no_scope_without_systemd_or_on_windows(self):
        self.assertIsNone(self.command(have=False))
        self.assertIsNone(scope.scope_command(["x"], {}, MEMINFO, available=True, pid=1, platform="win32"))

    def test_an_unreadable_machine_gets_no_scope(self):
        self.assertIsNone(self.command(meminfo="nonsense"))

    def test_a_machine_without_swap_gets_no_swap(self):
        command = self.command(meminfo="MemTotal: 16777216 kB\nSwapTotal: 0 kB\n")
        self.assertIn("--property=MemorySwapMax=0", command)


if __name__ == "__main__":
    unittest.main()
