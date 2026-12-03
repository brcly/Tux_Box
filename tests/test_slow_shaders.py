from collections import Counter
import hashlib
import io
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

from project_tuxbox import runtime_shaders, slow_shaders
from project_tuxbox.dxil_store import COMPUTE_FLAGS, IDENTITY_FILE, DxilStore
from project_tuxbox.runtime_shaders import COMPUTE_TIMEOUT, compile_request
from project_tuxbox.shader_prep import ToolFailure
from tests.test_runtime_shader_links import portable_program

IDENTITY = "a" * 64
TARGET = slow_shaders.TARGET


def digest(data):
    return hashlib.sha256(data).hexdigest()


class Tools:
    """Stand-ins for xshader, DXC and DXV. A program's DXIL says how it was compiled."""

    def __init__(self):
        self.seconds, self.calls, self.failure = {}, [], None
        # The profile the translator reports and the stage of the DXIL it gives.
        self.profile, self.stage = "cs_6_6", 5
        self.lock = threading.Lock()

    def run(self, args, *, timeout=None):
        tool = args[0]
        if tool == "xshader":
            outputs = {name: Path(args[args.index(name) + 1]) for name in ("--hlsl-out", "--profile-out")}
            outputs["--hlsl-out"].write_bytes(b"hlsl of " + Path(args[1]).read_bytes()[:9])
            outputs["--profile-out"].write_text(self.profile)
        elif tool == "dxc":
            hlsl = Path(args[-1]).read_bytes()
            name = hlsl[-9:]
            flags = [str(flag) for flag in args[1:-3] if str(flag).startswith("-")]
            with self.lock:
                self.calls.append((name, tuple(flags), timeout))
            if "-O0" not in flags:
                if self.failure:
                    raise self.failure
                if self.seconds.get(name, 1) > timeout:
                    raise subprocess.TimeoutExpired("dxc", timeout)
            form = b"-O0 wide" * 20 if "-O0" in flags else b"-O1"
            Path(args[args.index("-Fo") + 1]).write_bytes(portable_program(self.stage, form + name))


@unittest.skipUnless(sys.platform == "linux", "preparation uses Linux file locks")
class Fixture(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.archive = self.root / "requests"
        self.archive.mkdir()
        self.cache = self.build("one")
        self.store = DxilStore.for_cache(self.cache)
        self.tools = Tools()
        quiet = patch("sys.stderr", new_callable=io.StringIO)
        self.output = quiet.start()
        self.addCleanup(quiet.stop)
        for name, value in (("run_tool", self.tools.run), ("inlining_flags", lambda dxc: ()),
                            ("container_stage", lambda data, portable: self.tools.stage)):
            started = patch.object(runtime_shaders, name, value)
            started.start()
            self.addCleanup(started.stop)

    def build(self, name):
        cache = self.root / "runtime" / name
        cache.mkdir(parents=True)
        (cache / IDENTITY_FILE).write_text(IDENTITY)
        return cache

    def program(self, name, seconds=1):
        data = name.encode().ljust(9, b".")
        self.tools.seconds[data] = seconds
        source = self.archive / f"{digest(data)}.dxbc"
        source.write_bytes(data)
        return source

    def compile(self, source, cache=None, **options):
        return compile_request(source, source.stem, ("xshader", "dxc", "dxv"), cache or self.cache, None, **options)

    def sources(self):
        return sorted(self.archive.iterdir())

    def optimise(self, cache=None, **env):
        return slow_shaders.optimise_slow_shaders(self.sources(), ("xshader", "dxc", "dxv"), cache or self.cache,
                                                  {"TUXBOX_OPTIMISE_SECONDS": "600", **env}, 1)

    def form(self, source, cache=None):
        data = ((cache or self.cache) / f"{source.stem}.cso").read_bytes()
        self.assertEqual(((cache or self.cache) / f"{source.stem}.sha256").read_text(), digest(data))
        return "-O0" if b"-O0" in data else "-O1"


class Optimise(Fixture):
    def test_a_marked_program_gets_the_ordinary_flags_and_a_longer_limit(self):
        slow, quick = self.program("slow", 300), self.program("quick")
        for source in (slow, quick):
            self.compile(source)
        self.assertEqual((self.form(slow), self.form(quick)), ("-O0", "-O1"))
        self.assertTrue(self.store.is_slow(slow.stem, TARGET))
        capped = [call for call in self.tools.calls if call[0].startswith(b"slow") and "-O0" not in call[1]]
        self.tools.calls.clear()
        self.assertEqual(self.optimise(), Counter(optimised=1))
        self.assertEqual(self.form(slow), "-O1")
        # The same command as the attempt that ran out of time, only longer.
        self.assertEqual(self.tools.calls, [(name, flags, 600) for name, flags, _ in capped])
        self.assertEqual(capped[0][2], COMPUTE_TIMEOUT)
        self.assertTrue(set(COMPUTE_FLAGS) <= set(capped[0][1]))
        self.assertFalse(self.store.is_slow(slow.stem, TARGET))
        self.assertFalse(list(self.cache.glob("tmp*")))

    def test_the_result_is_what_an_unhurried_compile_gives(self):
        slow = self.program("slow", 300)
        self.compile(slow)
        self.optimise()
        other = self.root / "elsewhere" / "runtime" / "fresh"
        other.mkdir(parents=True)
        (other / IDENTITY_FILE).write_text(IDENTITY)
        self.tools.seconds.clear()
        self.compile(slow, other)
        for name in (f"{slow.stem}.cso", f"{slow.stem}.sha256"):
            self.assertEqual((self.cache / name).read_bytes(), (other / name).read_bytes())
        stored = {p.name: p.read_bytes() for p in DxilStore.for_cache(other).root.glob("*.cso")}
        self.assertEqual({p.name: p.read_bytes() for p in self.store.root.glob("*.cso")}, stored)

    def test_afterwards_there_is_nothing_to_do(self):
        self.compile(self.program("slow", 300))
        self.optimise()
        self.tools.calls.clear()
        with patch.object(slow_shaders, "optimise_all") as again:
            self.assertEqual(self.optimise(), Counter())
            again.assert_not_called()
        self.assertEqual(self.tools.calls, [])

    def test_a_program_still_too_slow_waits_for_a_longer_limit(self):
        slow = self.program("slow", 900)
        self.compile(slow)
        before = (self.cache / f"{slow.stem}.cso").read_bytes()
        self.assertEqual(self.optimise(), Counter(slow=1))
        self.assertEqual((self.cache / f"{slow.stem}.cso").read_bytes(), before)
        self.assertEqual(self.store.slow_limit(slow.stem, TARGET), 600)
        self.assertEqual(self.optimise(), Counter())
        self.assertEqual(self.optimise(TUXBOX_OPTIMISE_SECONDS="300"), Counter())
        self.assertEqual(self.optimise(TUXBOX_OPTIMISE_SECONDS="1200"), Counter(optimised=1))
        self.assertEqual(self.form(slow), "-O1")

    def test_markers_of_earlier_versions_are_retried(self):
        slow = self.program("slow", 300)
        self.compile(slow)
        marker = self.store.root / f"{slow.stem}.{TARGET}.slow"
        self.assertEqual(marker.read_bytes(), b"")
        self.assertEqual(self.store.slow_limit(slow.stem, TARGET), 0)
        marker.write_bytes(b"not a number")
        self.assertEqual(self.optimise(), Counter(optimised=1))

    def test_a_marked_pixel_program_gets_its_own_flags_and_a_longer_limit(self):
        # Every profile but cs_6_6 has 15 s for its optimised compile, so a busy
        # preparation marks pixel, vertex and mesh programs too.
        self.tools.profile, self.tools.stage = "ps_6_6", 0
        slow = self.program("slow", 30)
        self.compile(slow)
        self.assertEqual(self.form(slow), "-O0")
        self.assertTrue(self.store.is_slow(slow.stem, "ps_6_6"))
        self.tools.calls.clear()
        self.assertEqual(self.optimise(), Counter(optimised=1))
        self.assertEqual(self.form(slow), "-O1")
        self.assertEqual(self.tools.calls, [(b"slow.....", ("-T", "-E", "-disable-lifetime-markers"), 600)])
        self.assertFalse(self.store.is_slow(slow.stem, "ps_6_6"))
        self.assertEqual(self.optimise(), Counter())

    def test_other_targets_and_missing_outputs_are_left_alone(self):
        slow = self.program("slow", 300)
        self.store.mark_slow(slow.stem, TARGET)
        self.store.mark_slow(slow.stem, "ms_6_6")
        self.assertEqual(self.optimise(), Counter())
        self.assertEqual(self.tools.calls, [])

    def test_largest_output_first(self):
        names = [self.program(name, 300) for name in ("a", "b", "c")]
        for source, size in zip(names, (10, 30, 20)):
            data = portable_program(5, b"-O0" * size)
            (self.cache / f"{source.stem}.cso").write_bytes(data)
            (self.cache / f"{source.stem}.sha256").write_text(digest(data))
            self.store.mark_slow(source.stem, TARGET)
        waiting = slow_shaders.pending_requests(self.sources(), self.cache, self.store, 600)
        self.assertEqual(waiting, [(names[i], TARGET) for i in (1, 2, 0)])

    def test_a_damaged_output_is_not_taken_for_current(self):
        slow = self.program("slow", 300)
        self.compile(slow)
        (self.cache / f"{slow.stem}.sha256").write_text("0" * 64)
        self.assertEqual(slow_shaders.pending_requests(self.sources(), self.cache, self.store, 600), [])

    def test_requests_that_shared_the_unoptimised_output_are_included(self):
        slow, shared = self.program("slow", 300), self.program("shared")
        self.compile(slow)
        for suffix in (".cso", ".sha256"):
            (self.cache / (shared.stem + suffix)).write_bytes((self.cache / (slow.stem + suffix)).read_bytes())
        self.assertEqual(self.optimise(), Counter(optimised=2))
        self.assertEqual(self.form(shared), "-O1")

    def test_a_second_build_takes_over_the_first_ones_result(self):
        slow = self.program("slow", 300)
        second = self.build("two")
        self.compile(slow)
        self.compile(slow, second)
        self.assertEqual(self.form(slow, second), "-O0")
        self.optimise()
        self.assertEqual(self.form(slow, second), "-O0")
        self.tools.calls.clear()
        self.assertEqual(self.optimise(second), Counter(optimised=1))
        self.assertEqual(self.form(slow, second), "-O1")
        # Its HLSL is the same, so nothing is compiled.
        self.assertEqual(self.tools.calls, [])
        self.assertEqual(self.optimise(second), Counter())

    def test_a_new_build_of_an_optimised_program_reuses_it(self):
        slow = self.program("slow", 300)
        self.compile(slow)
        self.optimise()
        third = self.build("three")
        self.tools.calls.clear()
        self.compile(slow, third)
        self.assertEqual(self.form(slow, third), "-O1")
        self.assertEqual(self.tools.calls, [])

    def test_during_play_the_limit_and_the_marker_hold(self):
        slow = self.program("slow", 300)
        self.compile(slow)
        for suffix in (".cso", ".sha256"):
            (self.cache / (slow.stem + suffix)).unlink()
        for path in self.store.root.glob("*.cso"):
            path.unlink()
        self.tools.calls.clear()
        self.compile(slow)
        self.assertEqual([("-O0" in flags, limit) for _, flags, limit in self.tools.calls],
                         [(True, runtime_shaders.O0_TIMEOUT)])


class Failures(Fixture):
    def setUp(self):
        super().setUp()
        self.slow = self.program("slow", 300)
        self.compile(self.slow)
        self.before = (self.cache / f"{self.slow.stem}.cso").read_bytes()
        self.stored = {p.name: p.read_bytes() for p in self.store.root.glob("*.cso")}

    def unchanged(self):
        self.assertEqual((self.cache / f"{self.slow.stem}.cso").read_bytes(), self.before)
        self.assertEqual({p.name: p.read_bytes() for p in self.store.root.glob("*.cso")}, self.stored)
        self.assertTrue(self.store.is_slow(self.slow.stem, TARGET))

    def test_a_compiler_error_keeps_the_output_and_is_not_repeated(self):
        self.tools.failure = ToolFailure("dxc", 1, "internal error")
        self.assertEqual(self.optimise(), Counter(failed=1))
        self.unchanged()
        self.assertEqual(self.optimise(), Counter())

    def test_a_killed_compiler_is_tried_again(self):
        self.tools.failure = ToolFailure("dxc", -9, "")
        self.assertEqual(self.optimise(), Counter(failed=1))
        self.unchanged()
        self.tools.failure = None
        self.assertEqual(self.optimise(), Counter(optimised=1))

    def test_rejected_output_is_never_published_and_never_unoptimised(self):
        self.tools.calls.clear()
        run = self.tools.run

        def reject(args, *, timeout=None):
            run(args, timeout=timeout)
            if args[0] == "dxv":
                raise ToolFailure("dxv", 1, "invalid DXIL")

        with patch.object(runtime_shaders, "run_tool", reject):
            self.assertEqual(self.optimise(), Counter(failed=1))
        self.unchanged()
        self.assertTrue(all("-O0" not in flags for _, flags, _ in self.tools.calls))

    def test_a_program_that_now_has_another_profile_is_not_published(self):
        run = self.tools.run

        def other(args, *, timeout=None):
            run(args, timeout=timeout)
            if args[0] == "xshader":
                Path(args[args.index("--profile-out") + 1]).write_text("cs_6_0")

        with patch.object(runtime_shaders, "run_tool", other):
            self.assertEqual(self.optimise(), Counter(failed=1))
        self.unchanged()

    def test_a_validator_timeout_is_not_taken_for_a_slow_program(self):
        run = self.tools.run

        def stall(args, *, timeout=None):
            run(args, timeout=timeout)
            if args[0] == "dxv":
                raise subprocess.TimeoutExpired("dxv", timeout)

        with patch.object(runtime_shaders, "run_tool", stall):
            self.assertEqual(self.optimise(), Counter(failed=1))
        self.unchanged()
        self.assertEqual(self.store.slow_limit(self.slow.stem, TARGET), 0)

    def test_an_interruption_at_any_step_leaves_usable_output_and_resumes(self):
        steps = ("save", "replace", "mark_optimised")
        for step in steps:
            with self.subTest(step=step):
                owner = slow_shaders.os if step == "replace" else DxilStore
                with patch.object(owner, step, side_effect=KeyboardInterrupt), \
                        self.assertRaises(KeyboardInterrupt):
                    self.optimise()
                self.assertIn(self.form(self.slow), ("-O0", "-O1"))
        self.assertEqual(self.optimise(), Counter(optimised=1))
        self.assertEqual(self.form(self.slow), "-O1")

    def test_a_torn_publication_reads_as_a_miss(self):
        real = slow_shaders.os.replace

        def tear(source, dest):
            if Path(dest) == self.cache / f"{self.slow.stem}.sha256":
                raise OSError("disk full")
            real(source, dest)

        with patch.object(slow_shaders.os, "replace", tear):
            self.assertEqual(self.optimise(), Counter(failed=1))
        self.assertIsNone(slow_shaders.current_digest(self.cache, self.slow.stem))
        # The next request takes the stored result.
        self.compile(self.slow)
        self.assertEqual(self.form(self.slow), "-O1")


class Limits(Fixture):
    def test_settings_turn_the_step_off(self):
        slow = self.program("slow", 300)
        self.compile(slow)
        for name in ("TUXBOX_OPTIMISE_SECONDS", "TUXBOX_OPTIMISE_TOTAL_SECONDS"):
            self.assertEqual(self.optimise(**{name: "0"}), Counter())
        self.assertEqual(self.form(slow), "-O0")
        messages = []
        self.assertEqual(slow_shaders.seconds_setting({"X": "-5"}, "X", 7, messages.append), 7)
        self.assertEqual(len(messages), 1)
        self.assertEqual(slow_shaders.optimise_slow_shaders([], None, None, {}, 4), Counter())

    def test_memory_bounds_the_compiles(self):
        for jobs, memory, expected in ((32, None, 1), (32, 1 << 30, 1), (32, 17 << 30, 4), (4, 64 << 30, 4)):
            self.assertEqual(slow_shaders.compile_jobs(jobs, memory), expected)

    def test_no_program_starts_after_the_total(self):
        waiting = [(self.program(name), TARGET) for name in ("a", "b", "c")]
        clock, started = [0.0], []

        def one(source, *args):
            started.append(source)
            clock[0] += 1000
            return "optimised"

        with patch.object(slow_shaders, "optimise", one), patch.object(slow_shaders, "monotonic", lambda: clock[0]):
            outcomes = slow_shaders.optimise_all(waiting, None, self.cache, self.store, 600, 1800, 1, None, None)
        self.assertEqual(started, [source for source, _ in waiting[:2]])
        self.assertEqual(outcomes, Counter(optimised=2))
        self.assertIn("1 left for the next preparation", self.output.getvalue())

    def test_progress_says_how_many_and_how_long(self):
        for name in ("a", "b"):
            self.compile(self.program(name, 300))
        self.optimise()
        self.assertIn("Optimising slow shaders · 0/2 · at most 30 min left", self.output.getvalue())
        self.assertIn("· 1/2 · about 1 min left", self.output.getvalue())
        self.assertIn("2 optimised, 0 still too slow for 600s, 0 failed, 0 left", self.output.getvalue())

    def test_a_second_launcher_leaves_the_work_to_the_first(self):
        slow = self.program("slow", 300)
        self.compile(slow)
        with slow_shaders.only_launcher(self.store) as first:
            self.assertTrue(first)
            self.assertEqual(self.optimise(), Counter())
        self.assertEqual(self.form(slow), "-O0")
        self.assertEqual(self.optimise(), Counter(optimised=1))

    def test_no_lock_is_held_while_compiling(self):
        slow = self.program("slow", 300)
        self.compile(slow)
        run = self.tools.run

        def look(args, *, timeout=None):
            if args[0] == "dxc":
                with runtime_shaders.compile_lock(self.cache, slow.stem, timeout=0):
                    pass
            run(args, timeout=timeout)

        with patch.object(runtime_shaders, "run_tool", look):
            self.assertEqual(self.optimise(), Counter(optimised=1))


if __name__ == "__main__":
    unittest.main()
