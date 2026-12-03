from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from types import SimpleNamespace
import unittest

from project_tuxbox.prefix_pool import Batch, PrefixPool, moved


class PrefixPools(unittest.TestCase):
    def test_every_value_naming_the_prefix_follows_it(self):
        env = {"WINEPREFIX": "/a/p", "CACHE": "/a/p/shadercache", "OTHER": "/a/q"}
        self.assertEqual(moved(env, "/a/p", "/w/prefix0"),
                         {"WINEPREFIX": "/w/prefix0", "CACHE": "/w/prefix0/shadercache", "OTHER": "/a/q"})

    def test_first_task_uses_the_title_prefix_and_the_rest_use_separate_copies(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "title"
            (source / "shadercache").mkdir(parents=True)
            (source / "user.reg").write_text("registry")
            (root / "work").mkdir()
            host = SimpleNamespace(env={"WINEPREFIX": str(source)})
            together = Barrier(2, timeout=10)

            def task(number):
                def run(own):
                    if number:
                        together.wait()  # two tasks hold prefixes at once
                    prefix = Path(own.env["WINEPREFIX"])
                    return number, prefix.name, (prefix / "user.reg").read_text(), (prefix / "shadercache").exists()
                return host, run

            pool = PrefixPool(root / "work", 2)
            results = pool.run(task(number) for number in range(3))
            self.assertEqual([row[0] for row in results], [0, 1, 2])
            self.assertEqual(results[0][1:], ("title", "registry", True))
            self.assertEqual(sorted(row[1] for row in results[1:]), ["prefix0", "prefix1"])
            self.assertTrue(all(row[2:] == ("registry", False) for row in results[1:]))
            self.assertEqual(host.env, {"WINEPREFIX": str(source)})

    def test_a_task_queued_after_another_runs_after_it_in_its_prefix(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "title"
            source.mkdir()
            (root / "work").mkdir()
            pool = PrefixPool(root / "work", 2)
            pool.run([(SimpleNamespace(env={"WINEPREFIX": str(source)}), lambda own: None)])
            together = Barrier(2, timeout=10)
            ran = []

            def task(name):
                host = SimpleNamespace(env={"WINEPREFIX": str(source), "CACHE": f"{source}/c", "GATE": name})

                def run(own):
                    if name in ("first", "alone"):
                        together.wait()  # the other group runs at the same time
                    ran.append(name)
                    return name, Path(own.env["WINEPREFIX"]).name, own.env["CACHE"], own.env["GATE"]
                return host, run

            batch = Batch()
            batch.add("a", task("first"))
            batch.add("b", task("alone"))
            batch.add("c", task("second"), after="a")
            batch.add("d", task("third"), after="c")
            results = batch.run(pool)
            self.assertEqual([[row[0] for row in group] for group in results], [["first", "second", "third"], ["alone"]])
            prefix = results[0][0][1]
            self.assertNotEqual(prefix, results[1][0][1])
            for name, own, cache, gate in results[0]:
                self.assertEqual((own, cache, gate), (prefix, str(root / "work" / prefix / "c"), name))
            self.assertLess(ran.index("first"), ran.index("second"))
            self.assertLess(ran.index("second"), ran.index("third"))
            self.assertEqual(batch.run(pool), [])


if __name__ == "__main__":
    unittest.main()
