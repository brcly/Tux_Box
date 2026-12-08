from contextlib import nullcontext, redirect_stderr
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from project_tuxbox.runtime_shaders import ShaderRefused
from project_tuxbox.scarlett_prep import PREP_MANIFEST, announce_programs, prepare_scarlett


class ScarlettPreparation(unittest.TestCase):
    def test_ranks_new_refusals_and_keeps_cached_separate(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe = root / "game_scarlett_master.exe"
            exe.touch()
            exe.with_name("d3d12_xs.dll").touch()
            requests = root / "requests"
            requests.mkdir()
            for n in range(1, 8):
                (requests / (str(n) * 64 + ".dxbc")).touch()

            def compile_one(source, *args):
                n = int(source.stem[0])
                if n == 1:
                    return True
                if n == 2:
                    return False
                if n in (3, 4):
                    raise ShaderRefused(
                        f"xshader failed (65): s_load at 0x{n}0: dynamic soffset unsupported",
                        cached=False,
                    )
                if n == 5:
                    raise ShaderRefused("cached unsupported HLSL translation", cached=True)
                if n == 6:
                    raise ShaderRefused("xshader failed (65): unverified mesh shader bindings", cached=False)
                raise ValueError("invalid digest")

            stderr = io.StringIO()
            host = SimpleNamespace(env={"WINEPREFIX": str(root), "TUXBOX_PERSISTENT_DXC": "0"}, version="GE-Proton11-15")
            with patch("project_tuxbox.scarlett_prep.scarlett_requests", return_value=requests), \
                    patch("project_tuxbox.scarlett_prep.snapshot_compiler_cache", return_value=(None, None)), \
                    patch("project_tuxbox.scarlett_prep.desktop_progress", return_value=nullcontext(None)), \
                    patch("project_tuxbox.scarlett_prep.compile_request", side_effect=compile_one) as compile_mock, \
                    redirect_stderr(stderr):
                self.assertTrue(prepare_scarlett(exe, host))
            log = stderr.getvalue()
            self.assertEqual(compile_mock.call_count, 7)
            self.assertIn("1 compiled, 1 cached, 4 unsupported, 1 failed", log)
            self.assertIn("ProjectScarlett: 2 shaders compiled · 4 unsupported · 1 failed", log)
            self.assertIn("3 actionable, 1 cached before reasons were kept.", log)
            self.assertIn("2 x s_load at 0x_: dynamic soffset unsupported", log)
            self.assertIn("1 x unverified mesh shader bindings", log)
            self.assertNotIn("x cached unsupported HLSL", log)
            self.assertLess(log.index("2 x s_load"), log.index("1 x unverified"))

    def test_an_ordinary_launch_still_gets_the_shader_total(self):
        with TemporaryDirectory() as tmp:
            exe = Path(tmp) / "game_scarlett_master.exe"
            exe.write_bytes(b"title")
            host = SimpleNamespace(env={"WINEPREFIX": tmp})
            announce_programs(exe, host)
            self.assertNotIn("TUXBOX_SHADER_PROGRAMS", host.env)
            exe.with_name("shaders.rpf").write_bytes(b"pack")
            with patch("project_tuxbox.scarlett_prep.count_programs", return_value=25889):
                announce_programs(exe, host)
            self.assertEqual(host.env["TUXBOX_SHADER_PROGRAMS"], "25889")

    def test_counts_programs_not_requests(self):
        def container(program, extra=b""):
            parts = [(b"DXIL", program)] + ([(b"RTS0", extra)] if extra else [])
            table = 32 + 4 * len(parts)
            body, offsets = b"", []
            for tag, data in parts:
                offsets.append(table + len(body))
                body += tag + len(data).to_bytes(4, "little") + data
            head = b"DXBC" + bytes(20) + (table + len(body)).to_bytes(4, "little") + len(parts).to_bytes(4, "little")
            return head + b"".join(o.to_bytes(4, "little") for o in offsets) + body

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe = root / "game_scarlett_master.exe"
            exe.touch()
            exe.with_name("d3d12_xs.dll").touch()
            requests = root / "projectscarlett" / "requests"
            requests.mkdir(parents=True)
            # One program on three roots, one of which compiles, and one refused on both of its own.
            for n, (program, signature) in enumerate(
                    [(b"first", b"a"), (b"first", b"b"), (b"first", b""), (b"second", b"a"), (b"second", b"b")], 1):
                (requests / (str(n) * 64 + ".dxbc")).write_bytes(container(program, signature))

            def compile_one(source, *args):
                if source.stem[0] == "2":
                    return True
                raise ShaderRefused("xshader failed (65): unverified mesh shader bindings", cached=False)

            stderr = io.StringIO()
            host = SimpleNamespace(env={"WINEPREFIX": str(root), "TUXBOX_PERSISTENT_DXC": "0"}, version="GE-Proton11-15")
            with patch("project_tuxbox.scarlett_prep.scarlett_requests", return_value=requests), \
                    patch("project_tuxbox.scarlett_prep.count_programs", return_value=25889), \
                    patch("project_tuxbox.scarlett_prep.snapshot_compiler_cache", return_value=(None, None)), \
                    patch("project_tuxbox.scarlett_prep.desktop_progress", return_value=nullcontext(None)), \
                    patch("project_tuxbox.scarlett_prep.compile_request", side_effect=compile_one), \
                    redirect_stderr(stderr):
                self.assertTrue(prepare_scarlett(exe, host))
            log = stderr.getvalue()
            self.assertIn("ProjectScarlett: 1 of 25,889 shaders compiled · 1 unsupported", log)
            self.assertIn("5/5 requests", log)
            self.assertEqual(host.env["TUXBOX_SHADER_PROGRAMS"], "25889")

    def test_reports_expected_mesh_refusals_separately(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe = root / "game_scarlett_master.exe"
            exe.touch()
            exe.with_name("d3d12_xs.dll").touch()
            requests = root / "requests"
            requests.mkdir()
            for n in (1, 2, 3):
                (requests / (str(n) * 64 + ".dxbc")).touch()

            def compile_one(source, *args):
                n = int(source.stem[0])
                if n == 1:
                    raise ShaderRefused("xshader failed (65): mesh root signature missing", cached=False)
                if n == 2:
                    raise ShaderRefused("xshader failed (65): unrecognized mesh SRV/CBV root-table layout", cached=False)
                raise ShaderRefused("xshader failed (65): unverified mesh launch register", cached=False)

            stderr = io.StringIO()
            host = SimpleNamespace(env={"WINEPREFIX": str(root), "TUXBOX_PERSISTENT_DXC": "0"}, version="GE-Proton11-15")
            with patch("project_tuxbox.scarlett_prep.scarlett_requests", return_value=requests), \
                    patch("project_tuxbox.scarlett_prep.snapshot_compiler_cache", return_value=(None, None)), \
                    patch("project_tuxbox.scarlett_prep.desktop_progress", return_value=nullcontext(None)), \
                    patch("project_tuxbox.scarlett_prep.compile_request", side_effect=compile_one), \
                    redirect_stderr(stderr):
                self.assertTrue(prepare_scarlett(exe, host))
            log = stderr.getvalue()
            self.assertIn("1 actionable, 2 expected at pipeline creation (mesh_root_layout=2), 0 cached before reasons were kept.", log)
            self.assertIn("1 x unverified mesh launch register", log)
            self.assertNotIn("mesh root signature missing", log)
            self.assertNotIn("root-table layout", log)


class BoundedPreparation(unittest.TestCase):
    def test_bounded_queue_completes_every_request_once(self):
        from concurrent.futures import ThreadPoolExecutor
        from project_tuxbox.scarlett_prep import bounded_results
        seen=[]
        def source():
            for i in range(1000):
                seen.append(i)
                yield i
        with ThreadPoolExecutor(max_workers=3) as pool:
            out=bounded_results(pool,lambda n:n,source(),3)
            first=next(out)
            self.assertLessEqual(len(seen),7)
            self.assertCountEqual([first,*out],range(1000))
            self.assertEqual(len(seen),1000)

    def test_slow_request_does_not_block_fast_completion(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event
        from project_tuxbox.scarlett_prep import bounded_results
        release=Event()
        def compile_one(n):
            if n==0 and not release.wait(5):
                raise TimeoutError("test gate")
            return n
        with ThreadPoolExecutor(max_workers=2) as pool:
            out=bounded_results(pool,compile_one,range(20),2)
            try:
                first=next(out)
                self.assertNotEqual(first,0)
            finally:
                release.set()
            self.assertCountEqual([first,*out],range(20))

    def test_worker_failure_does_not_queue_remaining_archive(self):
        from concurrent.futures import ThreadPoolExecutor
        from project_tuxbox.scarlett_prep import bounded_results
        seen=[]
        def source():
            for i in range(100):
                seen.append(i)
                yield i
        def fail(_):
            raise RuntimeError("unexpected error")
        with ThreadPoolExecutor(max_workers=2) as pool:
            with self.assertRaisesRegex(RuntimeError,"unexpected error"):
                list(bounded_results(pool,fail,source(),2))
        self.assertEqual(len(seen),4)

    def test_prep_manifest_skips_unchanged_and_orders_largest_first(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe = root / "game_scarlett_master.exe"
            exe.touch()
            exe.with_name("d3d12_xs.dll").touch()
            requests = root / "requests"
            requests.mkdir()
            cache = root / "cache"
            cache.mkdir()
            small = requests / ("1" * 64 + ".dxbc")
            large = requests / ("2" * 64 + ".dxbc")
            refused = requests / ("3" * 64 + ".dxbc")
            small.write_bytes(b"s" * 16)
            large.write_bytes(b"l" * 128)
            refused.write_bytes(b"u" * 64)

            seen_order = []

            def compile_one(source, key, *args, **kwargs):
                seen_order.append(source.name)
                if source == refused:
                    (cache / f"{key}.unsupported").write_text(key)
                    (cache / f"{key}.reason").write_text("xshader failed (65): test refusal")
                    raise ShaderRefused("xshader failed (65): test refusal", cached=False)
                (cache / f"{key}.cso").write_bytes(b"dxil-" + source.name.encode())
                (cache / f"{key}.sha256").write_text("0" * 64)
                return True

            host = SimpleNamespace(env={"WINEPREFIX": str(root), "TUXBOX_PERSISTENT_DXC": "0",
                                        "TUXBOX_SHADER_PREP_JOBS": "1"}, version="GE-Proton11-15")
            with patch("project_tuxbox.scarlett_prep.scarlett_requests", return_value=requests), \
                    patch("project_tuxbox.scarlett_prep.snapshot_compiler_cache", return_value=(("x", "d", "v"), cache)), \
                    patch("project_tuxbox.scarlett_prep.desktop_progress", return_value=nullcontext(None)), \
                    patch("project_tuxbox.scarlett_prep.optimise_slow_shaders"), \
                    patch("project_tuxbox.scarlett_prep.compile_request", side_effect=compile_one) as mock_compile, \
                    redirect_stderr(io.StringIO()):
                self.assertTrue(prepare_scarlett(exe, host))
                self.assertEqual(seen_order, [large.name, refused.name, small.name])
                self.assertEqual(mock_compile.call_count, 3)
                self.assertTrue((cache / PREP_MANIFEST).is_file())

                # Second launch with unchanged files skips all three via the manifest.
                mock_compile.reset_mock()
                stderr = io.StringIO()
                with redirect_stderr(stderr):
                    self.assertTrue(prepare_scarlett(exe, host))
                self.assertEqual(mock_compile.call_count, 0)
                self.assertIn("0 compiled, 2 cached, 1 unsupported, 0 failed", stderr.getvalue())

                # Changing a request invalidates only that entry; VERIFY=1 re-checks all.
                small.write_bytes(b"s" * 20)
                self.assertTrue(prepare_scarlett(exe, host))
                self.assertEqual(mock_compile.call_count, 1)

                mock_compile.reset_mock()
                verify_host = SimpleNamespace(env={**host.env, "TUXBOX_SHADER_PREP_VERIFY": "1"}, version=host.version)
                self.assertTrue(prepare_scarlett(exe, verify_host))
                self.assertEqual(mock_compile.call_count, 3)


class PreparationStamp(unittest.TestCase):
    """A plain launch prepares again only when what preparation built for changed."""

    def setUp(self):
        self.temp = TemporaryDirectory()
        root = Path(self.temp.name)
        self.exe = root / "game" / "game_scarlett_master.exe"
        self.exe.parent.mkdir()
        self.exe.touch()
        self.provider = self.exe.with_name("d3d12_xs.dll")
        self.provider.write_bytes(b"provider 1")
        self.translator = root / "xshader"
        self.translator.write_bytes(b"translator 1")
        self.host = SimpleNamespace(env={"WINEPREFIX": str(root / "prefix")}, version="1795924817 GE-Proton11-15")
        self.compiler = patch("project_tuxbox.shader_prep.shader_compiler", return_value=self.translator)
        self.compiler.start()

    def tearDown(self):
        self.compiler.stop()
        self.temp.cleanup()

    def test_a_prefix_never_prepared_needs_preparation(self):
        from project_tuxbox.scarlett_prep import needs_preparation
        self.assertTrue(needs_preparation(self.exe, self.host))

    def test_nothing_changed_since_the_last_preparation(self):
        from project_tuxbox.scarlett_prep import needs_preparation, record_preparation
        record_preparation(self.exe, self.host)
        self.assertFalse(needs_preparation(self.exe, self.host))

    def test_a_new_translator_or_provider_needs_preparation(self):
        from project_tuxbox.scarlett_prep import needs_preparation, record_preparation
        for changed in (self.translator, self.provider):
            with self.subTest(changed=changed.name):
                record_preparation(self.exe, self.host)
                changed.write_bytes(changed.read_bytes() + b"+")
                self.assertTrue(needs_preparation(self.exe, self.host))

    def test_a_new_proton_build_needs_preparation(self):
        # vkd3d-proton keeps no pipeline cache written by another of its builds,
        # so the replayed pipelines are gone although the cache files remain.
        from project_tuxbox.scarlett_prep import needs_preparation, record_preparation
        record_preparation(self.exe, self.host)
        self.host.version = "1796543759 GE-Proton11-17"
        self.assertTrue(needs_preparation(self.exe, self.host))

    def test_a_missing_translator_leaves_the_decision_to_preparation(self):
        from project_tuxbox.scarlett_prep import needs_preparation, record_preparation
        record_preparation(self.exe, self.host)
        with patch("project_tuxbox.shader_prep.shader_compiler", side_effect=ValueError("not built")):
            self.assertTrue(needs_preparation(self.exe, self.host))

    def test_a_driver_cache_that_lost_most_of_itself_needs_preparation(self):
        from project_tuxbox.scarlett_prep import needs_preparation, record_preparation
        cache = Path(self.host.env["WINEPREFIX"]) / "shadercache" / "GLCache"
        cache.mkdir(parents=True)
        (cache / "tuxbox12.bin").write_bytes(bytes(1000))
        record_preparation(self.exe, self.host)
        (cache / "tuxbox12.bin").write_bytes(bytes(600))
        self.assertFalse(needs_preparation(self.exe, self.host))
        (cache / "tuxbox12.bin").write_bytes(bytes(400))
        self.assertTrue(needs_preparation(self.exe, self.host))

    def test_a_replay_whose_compiles_missed_the_prefix_cache_is_not_complete(self):
        from project_tuxbox.scarlett_prep import replay_reached_cache
        receipt = "d3d12-pso-replay PASS threads=8 records=14955 compute=1866 graphics=3229 failed=9860 driver_ms=9490824"
        self.assertFalse(replay_reached_cache(receipt, 21 << 30, (21 << 30) + 4096))
        self.assertTrue(replay_reached_cache(receipt, 21 << 30, (22 << 30)))
        # A warm replay finds everything in the cache and adds nothing.
        warm = receipt.replace("driver_ms=9490824", "driver_ms=41000")
        self.assertTrue(replay_reached_cache(warm, 21 << 30, 21 << 30))
