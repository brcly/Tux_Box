"""Gates with a shader worker open it when their guest runs, in that guest's prefix."""
from contextlib import contextmanager
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest import mock

from examples.lanes import shader_fixture
from project_tuxbox.shader_prep import SOURCE_CACHE
from project_tuxbox.verify import lanes_bindless_compute, lanes_large_dispatch, lanes_shader_cache


class Sessions:
    """A stand-in worker that reports `compiles` and writes their entries."""

    def __init__(self):
        self.opened, self.compiles = [], []

    @contextmanager
    def __call__(self, cache, env, report):
        self.opened.append((cache, env.get("TUXBOX_LOG")))
        yield
        for key in self.compiles:
            (cache / "runtime/fingerprint").mkdir(parents=True, exist_ok=True)
            (cache / f"runtime/fingerprint/{key}.cso").write_bytes(b"")
            report(f"Compiled Xbox shader {key}")


def queue(gate, env, *extra):
    """The gates `gate` queues, without running any of them."""
    queued = []

    def check(name, binary, arguments, match, **options):
        row = {"gate": name}
        queued.append((row, options))
        return row
    gate(SimpleNamespace(env=env), check, [], "10de:2c02", (), *extra)
    return queued


class ShaderSessions(unittest.TestCase):
    def test_a_queued_gate_opens_its_worker_in_the_prefix_it_runs_in(self):
        original = hashlib.sha256(shader_fixture.group_shader()).hexdigest()
        with TemporaryDirectory() as title, TemporaryDirectory() as copy:
            sessions = Sessions()
            env = {"WINEPREFIX": title}
            with mock.patch("project_tuxbox.runtime_shaders.shader_session", sessions):
                [(_, options)] = queue(lanes_large_dispatch, env)
                self.assertEqual(sessions.opened, [])
                self.assertEqual(env, {"WINEPREFIX": title})

                sources = Path(copy) / SOURCE_CACHE
                sources.mkdir(parents=True)
                stale, kept = sources / f"{original}.cso", sources / "title.cso"
                for path in (stale, kept):
                    path.write_bytes(b"")
                sessions.compiles = ["a" * 64]
                runner = SimpleNamespace(env={"WINEPREFIX": copy, "TUXBOX_LOG": "1"})
                with options["around"](runner):
                    self.assertFalse(stale.exists())
            self.assertEqual(sessions.opened, [(sources.parent, "1")])
            self.assertEqual(sorted(path.name for path in sources.parent.rglob("*") if path.is_file()), ["title.cso"])
            # The receipt reads what that worker compiled.
            self.assertEqual(options["log_check"](""), "the provider made no group base variant")
            self.assertFalse(Path(title, SOURCE_CACHE).exists())

    def test_the_reused_gate_runs_after_the_compiling_one_in_its_prefix(self):
        key = hashlib.sha256(shader_fixture.shader()).hexdigest()
        with TemporaryDirectory() as title, TemporaryDirectory() as copy:
            sessions = Sessions()
            with mock.patch("project_tuxbox.runtime_shaders.shader_session", sessions):
                queued = queue(lanes_shader_cache, {"WINEPREFIX": title}, Path(title))
                names = [row["gate"] for row, _ in queued]
                self.assertEqual(names, ["lanes-shader-cache-prepared", "lanes-shader-cache-compiled",
                                         "lanes-shader-cache-reused"])
                (_, prepared), (compiled_row, compiled), (_, reused) = queued
                self.assertIsNone(prepared["after"])
                self.assertIsNone(compiled["after"])
                self.assertIs(reused["after"], compiled_row)
                self.assertEqual(sessions.opened, [])

                runner = SimpleNamespace(env={"WINEPREFIX": copy})
                entry = Path(copy) / SOURCE_CACHE.parent / f"runtime/fingerprint/{key}.cso"
                sessions.compiles = [key]
                with compiled["around"](runner):
                    pass
                self.assertTrue(entry.exists())  # left for the reused gate
                sessions.compiles = []
                with reused["around"](runner):
                    pass
                self.assertFalse(entry.exists())
            loaded = f"prepared compute shader loaded, source SHA-256 {key}"
            self.assertIsNone(compiled["log_check"](loaded))
            self.assertIsNone(reused["log_check"](loaded))

    def test_each_bindless_trial_reads_its_own_worker(self):
        with TemporaryDirectory() as title, TemporaryDirectory() as copy:
            sessions = Sessions()
            with mock.patch("project_tuxbox.runtime_shaders.shader_session", sessions):
                queued = queue(lanes_bindless_compute, {"WINEPREFIX": title})
                self.assertEqual(len(queued), 30)
                runner = SimpleNamespace(env={"WINEPREFIX": copy})
                # Run them in another order than they were queued in.
                for number, (_, options) in reversed(list(enumerate(queued))):
                    sessions.compiles = [f"{number:064x}"]
                    with options["around"](runner):
                        pass

            def output(number):
                return (f"prepared compute shader loaded, source SHA-256 {number:064x}\n"
                        "bound paged resource descriptor index map\n")
            for number, (row, options) in enumerate(queued):
                with self.subTest(gate=row["gate"]):
                    self.assertIsNone(options["log_check"](output(number)))
                    self.assertIsNotNone(options["log_check"](output((number + 1) % len(queued))))
                    without_map = f"prepared compute shader loaded, source SHA-256 {number:064x}\n"
                    if row["gate"].startswith("lanes-bindless-sampler-only-"):
                        self.assertIsNone(options["log_check"](without_map))
                    else:
                        self.assertIsNotNone(options["log_check"](without_map))


if __name__ == "__main__":
    unittest.main()
