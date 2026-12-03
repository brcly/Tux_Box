from contextlib import contextmanager
import os
import unittest
from unittest import mock

from pathlib import Path
import struct
import tempfile

from project_tuxbox.verify import (
    _xwayland, guid_receipt, lanes_imports, missing_provider_imports, newest, private_x_server,
    screen_capture_problem, splash_skip_reason, stale_build, verify, xauthority_entry)


class LanesCompilerTests(unittest.TestCase):
    def test_explicit_compiler_is_staged_only_for_queue_mappings_with_private_paths_omitted(self):
        from project_tuxbox.verify import stage_lanes_compiler
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            compiler, guest = root / "private-sdk", root / "guest"
            compiler.mkdir()
            guest.mkdir()
            names = ("dxcompiler.dll", "dxil.dll")
            for name in names:
                (compiler / name).write_bytes(name.encode())
            self.assertEqual(stage_lanes_compiler("lanes-selftest-labels", guest, compiler), {})
            self.assertEqual(list(guest.iterdir()), [])
            hashes = stage_lanes_compiler("lanes-selftest-queue-page-mappings", guest, compiler)
            self.assertEqual(set(hashes), {f"windows-dxc/{name}" for name in names})
            for name in names:
                self.assertEqual((guest / name).read_bytes(), name.encode())

    def test_implicit_app_local_and_system_lookup_and_missing_explicit_dll(self):
        from project_tuxbox.verify import stage_lanes_compiler
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            guest, app = root / "guest", root / "lanes"
            guest.mkdir()
            app.mkdir()
            gate = "lanes-selftest-queue-page-mappings"
            with mock.patch("project_tuxbox.verify.BUILD", root):
                self.assertEqual(stage_lanes_compiler(gate, guest, None), {})
                (app / "dxcompiler.dll").write_bytes(b"compiler")
                self.assertEqual(set(stage_lanes_compiler(gate, guest, None)), {"windows-dxc/dxcompiler.dll"})
                self.assertEqual((guest / "dxcompiler.dll").read_bytes(), b"compiler")
                with self.assertRaisesRegex(ValueError, "dxil.dll") as error:
                    stage_lanes_compiler(gate, guest, app)
                self.assertNotIn(directory, str(error.exception))


class SplashSkipTests(unittest.TestCase):
    def test_only_software_presentation_skips_the_splash(self):
        self.assertIsNone(splash_skip_reason({}))
        self.assertIn("software", splash_skip_reason({"MESA_VK_WSI_DEBUG": "sw"}))


class PrivateXServerTests(unittest.TestCase):
    def test_cookie_record_matches_any_host_and_display(self):
        cookie = bytes(range(16))
        record = xauthority_entry(cookie)
        self.assertEqual(struct.unpack(">H", record[:2])[0], 0xFFFF)  # FamilyWild
        fields, at = [], 2
        while at < len(record):
            (size,) = struct.unpack(">H", record[at:at + 2])
            fields.append(record[at + 2:at + 2 + size])
            at += 2 + size
        self.assertEqual(fields, [b"", b"", b"MIT-MAGIC-COOKIE-1", cookie])

    def test_no_server_without_a_wayland_session_or_xwayland(self):
        with tempfile.TemporaryDirectory() as directory, \
             mock.patch("project_tuxbox.verify.sys.platform", "linux"), \
             mock.patch("project_tuxbox.verify.subprocess.Popen") as start:
            with mock.patch.dict("project_tuxbox.verify.os.environ", {}, clear=True), \
                 mock.patch("project_tuxbox.verify.shutil.which", return_value="/usr/bin/Xwayland"):
                with private_x_server(directory) as server:
                    self.assertIsNone(server)
            with mock.patch.dict("project_tuxbox.verify.os.environ", {"WAYLAND_DISPLAY": "wayland-0"}), \
                 mock.patch("project_tuxbox.verify.shutil.which", return_value=None):
                with private_x_server(directory) as server:
                    self.assertIsNone(server)
            start.assert_not_called()


    def test_glamor_is_dropped_only_for_another_mesa_gpu(self):
        started = []

        @contextmanager
        def xwayland(_path, display, _auth, _geometry, _timeout, options=()):
            started.append(options)
            yield (f":{display}", 4242)

        cases = (  # adapter driver, Xwayland's GPU -> environment, servers started
            ("amdgpu", "10de:2b85", {"MESA_VK_WSI_DEBUG": "sw"}, [(), ("-glamor", "off")]),
            ("amdgpu", "1002:13c0", {}, [()]),
            ("nvidia", "1002:13c0", {}, [()]),
            (None, "10de:2b85", {}, [()]),
        )
        for driver, device, environment, servers in cases:
            started.clear()
            with self.subTest(driver=driver, device=device), tempfile.TemporaryDirectory() as directory, \
                 mock.patch("project_tuxbox.verify.sys.platform", "linux"), \
                 mock.patch.dict("project_tuxbox.verify.os.environ", {"WAYLAND_DISPLAY": "wayland-0"}), \
                 mock.patch("project_tuxbox.verify.shutil.which", return_value="/usr/bin/Xwayland"), \
                 mock.patch("project_tuxbox.verify._free_display_number", return_value=5), \
                 mock.patch("project_tuxbox.verify._xwayland", xwayland), \
                 mock.patch("project_tuxbox.verify._adapter_driver", return_value=driver), \
                 mock.patch("project_tuxbox.verify._server_render_device", return_value=device):
                with private_x_server(directory, adapter="1002:13C0") as server:
                    self.assertEqual(server, (":5", str(Path(directory) / "Xauthority"), environment))
                self.assertEqual(started, servers)
        started.clear()
        with tempfile.TemporaryDirectory() as directory, \
             mock.patch("project_tuxbox.verify.sys.platform", "linux"), \
             mock.patch.dict("project_tuxbox.verify.os.environ", {"WAYLAND_DISPLAY": "wayland-0"}), \
             mock.patch("project_tuxbox.verify.shutil.which", return_value="/usr/bin/Xwayland"), \
             mock.patch("project_tuxbox.verify._free_display_number", return_value=5), \
             mock.patch("project_tuxbox.verify._xwayland", xwayland), \
             mock.patch("project_tuxbox.verify._server_render_device") as probe:
            with private_x_server(directory) as server:
                self.assertEqual(server[2], {})
            probe.assert_not_called()
        self.assertEqual(started, [()])

    def test_xwayland_keeps_out_of_the_guest_driver_cache(self):
        # With the guest's cache path and the driver's default cleanup, the server's
        # own driver deletes every unlocked file there once the folder passes its cap.
        environment = {"WAYLAND_DISPLAY": "wayland-0", "__GL_SHADER_DISK_CACHE_PATH": "/caches/nv",
                       "__GL_SHADER_DISK_CACHE_SIZE": "4294967296"}
        with mock.patch.dict("project_tuxbox.verify.os.environ", environment, clear=True), \
             mock.patch("project_tuxbox.verify.subprocess.Popen") as start:
            with _xwayland("/usr/bin/Xwayland", 5, "/tmp/auth", "640x480", 0) as server:
                self.assertIsNone(server)
        passed = start.call_args.kwargs["env"]
        self.assertNotIn("__GL_SHADER_DISK_CACHE_PATH", passed)
        self.assertEqual(passed["WAYLAND_DISPLAY"], "wayland-0")

class ScreenCaptureTests(unittest.TestCase):
    def test_only_an_x_display_on_linux_is_probed(self):
        with mock.patch("project_tuxbox.verify.ctypes.CDLL") as load:
            with mock.patch("project_tuxbox.verify.sys.platform", "win32"):
                self.assertIsNone(screen_capture_problem(display=":0"))
            with mock.patch("project_tuxbox.verify.sys.platform", "linux"):
                self.assertIsNone(screen_capture_problem(display=""))
            load.assert_not_called()

    def test_a_missing_xlib_leaves_the_guest_check_to_report(self):
        with mock.patch("project_tuxbox.verify.sys.platform", "linux"):
            self.assertIsNone(screen_capture_problem(display=":0", library="/nonexistent/libX11.so"))


class LanesImportsTests(unittest.TestCase):
    def test_game_imports_and_shared_os_services(self):
        pe = {"imports": [{"module": "d3d12_xs.dll"}, {"module": "api-ms-win-core-synch-l1-2-0.dll"}],
              "delay_imports": [{"module": "GameInput.DLL"}]}
        self.assertEqual(lanes_imports(pe), ["api-ms-win-core-synch-l1-2-0.dll", "d3d12_xs.dll", "gameinput.dll"])

    def test_desktop_bypasses_fail_in_either_table(self):
        for table in ("imports", "delay_imports"):
            for desktop in ("d3d12.dll", "dxgi.dll", "GDI32.dll", "USER32.dll", "XInput1_4.dll"):
                with self.subTest(table=table, dll=desktop):
                    pe = {"imports": [], "delay_imports": []}
                    pe[table].append({"module": desktop})
                    with self.assertRaisesRegex(ValueError, "Xbox title profile"):
                        lanes_imports(pe)


class ProviderImportTests(unittest.TestCase):
    def test_named_and_ordinal_expectations_match_without_export_lookup(self):
        modules = [
            {"module": "xmem.dll", "symbols": ["XMemAllocDefault", "XMemFreeDefault"]},
            {"module": "GameInput.dll", "symbols": ["#1"]},
        ]
        with mock.patch("project_tuxbox.verify.export_table") as exports:
            self.assertEqual(
                missing_provider_imports(modules, Path("xmem.dll"), ("XMemAllocDefault", "XMemFreeDefault")), [])
            self.assertEqual(missing_provider_imports(modules, Path("GameInput.dll"), ("#1",)), [])
        exports.assert_not_called()

    def test_ordinal_imports_resolve_against_provider_export_table(self):
        modules = [
            {"module": "XMEM.DLL", "symbols": ["#2", "#7"]},
            {"module": "d3d12_xs.dll", "symbols": ["#10", "#13"]},
        ]
        tables = {
            "xmem.dll": ({1: {"XMemAlloc"}, 2: {"XMemAllocDefault"}, 7: {"XMemFreeDefault"}}, set()),
            "d3d12_xs.dll": ({10: {"D3D12SerializeRootSignature"}, 13: {"D3D12XboxCreateDevice"}}, set()),
        }
        with mock.patch("project_tuxbox.verify.export_table", side_effect=lambda path: tables[path.name]):
            self.assertEqual(
                missing_provider_imports(modules, Path("xmem.dll"), ("XMemAllocDefault", "XMemFreeDefault")), [])
            self.assertEqual(
                missing_provider_imports(
                    modules, Path("d3d12_xs.dll"), ("D3D12SerializeRootSignature", "D3D12XboxCreateDevice")),
                [])

    def test_wrong_or_unknown_ordinals_and_missing_explicit_ordinals_fail(self):
        modules = [
            {"module": "xmem.dll", "symbols": ["#1", "#99"]},
            {"module": "GameInput.dll", "symbols": ["GameInputCreate"]},
        ]
        with mock.patch("project_tuxbox.verify.export_table", return_value=({1: {"XMemAlloc"}}, set())):
            self.assertEqual(
                missing_provider_imports(modules, Path("xmem.dll"), ("XMemAllocDefault", "XMemFreeDefault")),
                ["XMemAllocDefault", "XMemFreeDefault"])
        self.assertEqual(missing_provider_imports(modules, Path("GameInput.dll"), ("#1",)), ["#1"])


class GuidReceiptTests(unittest.TestCase):
    def test_named_identifier_imports_are_counted(self):
        modules = [{"module": "d3d12_xs.dll", "symbols": ["IID_ID3D12Device", "WKPDID_D3DDebugObjectName",
                                                          "D3D12XboxCreateDevice"]}]
        self.assertEqual(guid_receipt(modules, Path("d3d12_xs.dll")), "d3d12-guids PASS identifiers=2 bytes=32")

    def test_identifiers_imported_by_ordinal_resolve_against_the_provider(self):
        # MSVC's link.exe imports the identifiers by ordinal; lld-link and MinGW import them by name.
        modules = [{"module": "D3D12_XS.DLL", "symbols": ["#23", "#54", "#7"]}]
        table = ({23: {"IID_ID3D12Device"}, 54: {"WKPDID_D3DDebugObjectName"}, 7: {"D3D12XboxCreateDevice"}}, set())
        with mock.patch("project_tuxbox.verify.export_table", return_value=table):
            self.assertEqual(guid_receipt(modules, Path("d3d12_xs.dll")), "d3d12-guids PASS identifiers=2 bytes=32")


class MeshWorkerReceiptTests(unittest.TestCase):
    def test_exact_loaded_stages(self):
        from project_tuxbox.verify import missing_mesh_worker_receipt
        mesh, pixel, other = ("a"*64, "b"*64, "c"*64)
        log = (f"prepared mesh shader loaded, source SHA-256 {mesh}\n"
               f"prepared pixel shader loaded, source SHA-256 {pixel}\n")
        self.assertIsNone(missing_mesh_worker_receipt(log, {mesh, pixel, other}))
        self.assertIn("mesh", missing_mesh_worker_receipt(log, {pixel, other}))
        self.assertIn("pixel", missing_mesh_worker_receipt(log, {mesh, other}))
        self.assertIn("mesh", missing_mesh_worker_receipt(log.splitlines()[1], {mesh, pixel}))
        self.assertIn("mesh", missing_mesh_worker_receipt(log.replace(mesh, mesh+"f"), {mesh, pixel}))
        self.assertIn("pixel", missing_mesh_worker_receipt(log + f"prepared pixel shader loaded, source SHA-256 {other}\n", {mesh, pixel}))


class BuiltSuiteTests(unittest.TestCase):
    """A provider the sources outdate must stop verify, not pass on the old build."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.tree = Path(self.directory.name)
        for folder in ("build/xg-provider", "runtime/xg"):
            (self.tree / folder).mkdir(parents=True)
        self.binary = self.tree / "build/xg-provider/xg_xs.dll"
        self.binary.write_bytes(b"")
        self.source = self.tree / "runtime/xg/guest.cpp"
        self.source.write_text("")
        self.build_script = self.tree / "build.py"
        self.build_script.write_text("")
        for name, value in (("ROOT", self.tree), ("BUILD", self.tree / "build")):
            patch = mock.patch(f"project_tuxbox.verify.{name}", value)
            patch.start()
            self.addCleanup(patch.stop)

    def changed(self, path, seconds):
        """Give `path` a modification time `seconds` from the staged binary's."""
        stamp = self.binary.stat().st_mtime_ns + seconds * 1_000_000_000
        os.utime(path, ns=(stamp, stamp))

    def test_a_binary_newer_than_its_sources_passes(self):
        for path in (self.source, self.build_script):
            self.changed(path, -60)
        self.assertEqual(newest([self.tree / "runtime/xg"]), (self.source, self.source.stat().st_mtime_ns))
        self.assertIsNone(stale_build("xg-provider"))

    def test_a_source_newer_than_the_binary_stops_the_suite(self):
        self.changed(self.build_script, -60)
        self.changed(self.source, 60)
        with self.assertRaises(ValueError) as raised:
            verify(None, None, None, selected=("xg-provider",))
        message = str(raised.exception)
        self.assertIn("xg-provider", message)
        self.assertIn(str(self.binary), message)
        self.assertIn(str(self.source), message)
        self.assertIn("python build.py xg", message)
