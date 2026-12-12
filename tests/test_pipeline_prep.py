from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import shutil
import struct
import sys
import time
import unittest
from unittest.mock import patch

from project_tuxbox import pipeline_prep as prep


class PipelineCache(unittest.TestCase):
    def test_archive_promotion_growth_and_replacement(self):
        with TemporaryDirectory() as temp:
            exe = Path(temp) / "title.exe"
            main, pending = prep.archives(exe, {})
            pending.write_bytes(b"VKS" + b"A" * 77)
            previous = prep.archive_files([main, pending])
            pending.rename(main)
            with main.open("ab") as stream:
                stream.write(b"more pipelines")
            self.assertTrue(prep.still_cached(prep.archive_files([main, pending]), previous))
            main.write_bytes(b"VKS" + b"A" * 50)
            self.assertFalse(prep.still_cached(prep.archive_files([main]), previous))
            main.write_bytes(b"VKS" + b"B" * 100)
            self.assertFalse(prep.still_cached(prep.archive_files([main]), previous))
            self.assertFalse(prep.still_cached(prep.archive_files([main]), [["malformed"]]))
            self.assertEqual(prep.archives(exe, {"VKD3D_SHADER_CACHE_PATH": temp})[0].name,
                             "vkd3d-proton.title.exe.cache")

    @unittest.skipUnless(sys.platform == "linux", "Proton preparation uses Linux file locks")
    def test_driver_cache_reset_and_failed_gpu_run_retry(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            cache = root / "by_hlsl"
            cache.mkdir()
            exe = root / "title.exe"
            host = SimpleNamespace(env={"__GL_SHADER_DISK_CACHE_PATH": temp}, version="fixture", command=["wine"])
            records = []
            for archive, index in sorted(prep.COMPUTE_PIPELINES):
                records.append(dict(archive=archive, entry=index, cache_key=str(index)))
                (cache / f"{index}.cso").write_bytes(str(index).encode())
            plan = dict(shaders=records, executable_sha256="title", provider_sha256="provider")
            state = root / "tuxbox-pipelines/pipelines.json"
            driver = root / "GLCache"

            def compile_all(args, **kwargs):
                report = Path(args[3].removeprefix("Z:").replace("\\", "/"))
                report.write_text("".join(f"{r['cache_key']} 2.5\n" for r in records))
                (root / "vkd3d-proton.cache").write_bytes(b"VKS" + b"A" * 100)
                driver.mkdir(exist_ok=True)
                return SimpleNamespace(returncode=0)

            with patch.object(prep, "helper_binary", return_value=exe), \
                 patch.object(prep, "device_key", return_value=["test-gpu"]), \
                 patch.object(prep.subprocess, "run", return_value=SimpleNamespace(returncode=1)) as run:
                with self.assertRaisesRegex(ValueError, "no GPU result"):
                    prep.prepare_pipelines(exe, host, plan, cache)
                self.assertFalse(state.exists())
                run.side_effect = compile_all
                prep.prepare_pipelines(exe, host, plan, cache)
                self.assertEqual(len(json.loads(state.read_text())["pipeline_ms"]), len(records))
                prep.prepare_pipelines(exe, host, plan, cache)
                self.assertEqual(run.call_count, 2)
                driver.rename(root / "old-driver-cache")
                prep.prepare_pipelines(exe, host, plan, cache)
                self.assertEqual(run.call_count, 3)

    @unittest.skipUnless(sys.platform == "linux", "Proton preparation uses Linux file locks")
    def test_gpu_processes_leave_an_exported_driver_cache_in_place(self):
        # Given the path without SKIP_CLEANUP, the driver in vulkaninfo or the
        # helper deletes the title's cache once the folder passes its default cap.
        with TemporaryDirectory() as temp:
            root = Path(temp)
            cache = root / "by_hlsl"
            cache.mkdir()
            exe = root / "title.exe"
            host = SimpleNamespace(env={"__GL_SHADER_DISK_CACHE_PATH": temp}, version="fixture", command=["wine"])
            records = []
            for archive, index in sorted(prep.COMPUTE_PIPELINES):
                records.append(dict(archive=archive, entry=index, cache_key=str(index)))
                (cache / f"{index}.cso").write_bytes(str(index).encode())
            plan = dict(shaders=records, executable_sha256="title", provider_sha256="provider")
            with patch.object(prep, "helper_binary", return_value=exe), \
                 patch.object(prep, "device_key", return_value=["test-gpu"]) as probe, \
                 patch.object(prep.subprocess, "run", return_value=SimpleNamespace(returncode=1)) as run:
                with self.assertRaises(ValueError):
                    prep.prepare_pipelines(exe, host, plan, cache)
            for env in (probe.call_args.args[0], run.call_args.kwargs["env"]):
                self.assertEqual(env["__GL_SHADER_DISK_CACHE_PATH"], temp)
                self.assertEqual(env["__GL_SHADER_DISK_CACHE_SKIP_CLEANUP"], "1")
            self.assertNotIn("__GL_SHADER_DISK_CACHE_SKIP_CLEANUP", host.env)


class RecordedTranslations(unittest.TestCase):
    """Preparation rebuilds a record with the runtime's own compile, not a guess."""

    def record(self, root, name="abc", recipe="compute\nroot root.bin 4\n"):
        folder = root / name
        folder.mkdir()
        (folder / "recipe.txt").write_text(recipe, encoding="ascii")
        (folder / "guest.bin").write_bytes(b"DXBC" + bytes(28))
        (folder / "root.bin").write_bytes(b"RTS0")
        (folder / "cs.bin").write_bytes(b"stale")
        return folder

    def test_the_provider_s_key_names_the_shader_cache_entry(self):
        with TemporaryDirectory() as temp:
            folder = self.record(Path(temp), recipe="compute\nkey " + "a" * 64 + "\n")
            self.assertEqual(prep._recipe_key(folder), "a" * 64)

    def test_a_recipe_without_a_key_falls_back_to_compiling(self):
        with TemporaryDirectory() as temp:
            folder = self.record(Path(temp), recipe="compute\nroot root.bin 4\n")
            self.assertIsNone(prep._recipe_key(folder))

    def test_a_malformed_key_is_ignored(self):
        with TemporaryDirectory() as temp:
            folder = self.record(Path(temp), recipe="compute\nkey ../../etc/passwd\n")
            self.assertIsNone(prep._recipe_key(folder))

    def test_a_graphics_record_without_title_bytecode_is_dropped(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp) / "records"
            work = Path(temp) / "work"
            directory.mkdir()
            folder = directory / "graphics"
            folder.mkdir()
            (folder / "recipe.txt").write_text("replayable 1\nsize 64\nstage VS 8 vs.bin 4\n",
                                               encoding="ascii")
            (folder / "vs.bin").write_bytes(b"stale")
            staged, rebuilt, reused, kept, dropped = prep._current_translations(directory, work, None)
            self.assertEqual((rebuilt, reused, dropped), (0, 0, 1))
            self.assertFalse((staged / "graphics").exists())

    def test_a_rebuilt_shader_uses_this_translation_s_flags(self):
        with TemporaryDirectory() as temp:
            directory, work = Path(temp) / "records", Path(temp) / "work"
            directory.mkdir()
            self.record(directory, recipe="compute\nkey " + "b" * 64 + "\n")
            calls = {}

            def translate(command, **options):
                hlsl = Path(command[command.index("--hlsl-out") + 1])
                hlsl.write_text("void main(){}", encoding="utf-8")
                profile = Path(command[command.index("--profile-out") + 1])
                profile.write_text("cs_6_6", encoding="utf-8")
                return SimpleNamespace(returncode=0)

            def compile_dxil(dxc, dxv, target, hlsl, output, store, request, stage):
                # The runtime's own entry point takes paths, and reads them.
                self.assertIsInstance(hlsl, Path)
                self.assertIsInstance(output, Path)
                calls.update(target=target, request=request, store=store)
                output.write_bytes(b"fresh")
                return b"fresh"

            with patch.object(prep.subprocess, "run", side_effect=translate), \
                 patch("project_tuxbox.shader_prep.compiler_tools", return_value=("xshader", "dxc", "dxv")), \
                 patch("project_tuxbox.runtime_shaders.compile_dxil", side_effect=compile_dxil):
                staged, rebuilt, reused, kept, dropped = prep._current_translations(directory, work, None)
            self.assertEqual((rebuilt, reused, dropped), (1, 0, 0))
            self.assertEqual((staged / "abc" / "cs.bin").read_bytes(), b"fresh")
            self.assertEqual(calls, {"target": "cs_6_6", "request": "b" * 64, "store": None})

    def test_a_host_request_is_translated_for_that_host(self):
        # A provider on a 32-lane card asks for `<hash>_w32`, translated with
        # --wave32-host. Rebuilding it without the flag gives a different
        # program, whose pipeline the launch never looks up.
        for suffix, flags in (("", []), ("_w32", ["--wave32-host"]), ("_f64", ["--f64-host"]),
                              ("_w32_f64", ["--wave32-host", "--f64-host"])):
            with self.subTest(suffix=suffix), TemporaryDirectory() as temp:
                directory, work = Path(temp) / "records", Path(temp) / "work"
                directory.mkdir()
                self.record(directory, recipe="compute\nkey " + "c" * 64 + suffix + "\n")
                seen = {}

                def translate(command, **options):
                    seen["flags"] = [flag for flag in command if flag in ("--wave32-host", "--f64-host")]
                    Path(command[command.index("--hlsl-out") + 1]).write_text("void main(){}", encoding="utf-8")
                    Path(command[command.index("--profile-out") + 1]).write_text("cs_6_6", encoding="utf-8")
                    return SimpleNamespace(returncode=0)

                def compile_dxil(dxc, dxv, target, hlsl, output, store, request, stage):
                    seen["request"] = request
                    output.write_bytes(b"fresh")
                    return b"fresh"

                with patch.object(prep.subprocess, "run", side_effect=translate), \
                     patch("project_tuxbox.shader_prep.compiler_tools", return_value=("xshader", "dxc", "dxv")), \
                     patch("project_tuxbox.runtime_shaders.compile_dxil", side_effect=compile_dxil):
                    prep._current_translations(directory, work, None)
                self.assertEqual(seen, {"flags": flags, "request": "c" * 64 + suffix})

    def test_a_refused_compile_drops_the_record(self):
        with TemporaryDirectory() as temp:
            directory, work = Path(temp) / "records", Path(temp) / "work"
            directory.mkdir()
            self.record(directory)

            def translate(command, **options):
                Path(command[command.index("--hlsl-out") + 1]).write_text("void main(){}", encoding="utf-8")
                Path(command[command.index("--profile-out") + 1]).write_text("cs_6_6", encoding="utf-8")
                return SimpleNamespace(returncode=0)

            with patch.object(prep.subprocess, "run", side_effect=translate), \
                 patch("project_tuxbox.shader_prep.compiler_tools", return_value=("xshader", "dxc", "dxv")), \
                 patch("project_tuxbox.runtime_shaders.compile_dxil", side_effect=ValueError("refused")):
                staged, rebuilt, reused, kept, dropped = prep._current_translations(directory, work, None)
            self.assertEqual((rebuilt, reused, dropped), (0, 0, 1))
            self.assertFalse((staged / "abc").exists(),
                             "a shader an older translator wrote is not replayed")

    def test_records_are_translated_together_and_keep_their_own_output(self):
        with TemporaryDirectory() as temp:
            directory, work = Path(temp) / "records", Path(temp) / "work"
            directory.mkdir()
            for name in ("one", "two", "three", "four"):
                self.record(directory, name=name)

            def translate(command, **options):
                Path(command[command.index("--hlsl-out") + 1]).write_text("void main(){}", encoding="utf-8")
                Path(command[command.index("--profile-out") + 1]).write_text("cs_6_6", encoding="utf-8")
                return SimpleNamespace(returncode=0)

            def compile_dxil(dxc, dxv, target, hlsl, output, store, request, stage):
                # Each record's scratch name is its own, so nothing is written
                # over another record's output.
                output.write_bytes(hlsl.stem.encode("ascii"))
                return output.read_bytes()

            with patch.object(prep.subprocess, "run", side_effect=translate), \
                 patch("project_tuxbox.shader_prep.compiler_tools", return_value=("xshader", "dxc", "dxv")), \
                 patch("project_tuxbox.runtime_shaders.compile_dxil", side_effect=compile_dxil):
                staged, rebuilt, reused, kept, dropped = prep._current_translations(directory, work, None, jobs=4)
            self.assertEqual((rebuilt, reused, dropped), (4, 0, 0))
            names = sorted((staged / name / "cs.bin").read_bytes() for name in ("one", "two", "three", "four"))
            self.assertEqual(names, [str(index).encode("ascii") for index in range(4)])

    def graphics(self, root, name="gfx", title=True, root_file=True, replayable=True):
        folder = root / name
        folder.mkdir()
        lines = ["size 128", "stage VS 96 vs.bin 4", "stage PS 240 ps.bin 4", "root_at 48 4"]
        if replayable:
            lines.insert(0, "replayable 1")
        if title:
            lines.insert(1 if not replayable else 2, "title 1")
        lines.append("rooted VS PS")
        (folder / "vs.translated").write_bytes(b"DXIL-VS")
        (folder / "ps.translated").write_bytes(b"DXIL-PS")
        lines.append("translated VS vs.translated 7")
        lines.append("translated PS ps.translated 7")
        (folder / "recipe.txt").write_text("\n".join(lines) + "\n", encoding="ascii")
        (folder / "vs.bin").write_bytes(b"DXBV")
        (folder / "ps.bin").write_bytes(b"DXBP")
        (folder / "stream.bin").write_bytes(bytes(128))
        if root_file:
            (folder / "root.bin").write_bytes(b"RTS0")
        return folder

    def test_a_graphics_record_is_rebuilt_stage_by_stage_with_its_root(self):
        with TemporaryDirectory() as temp:
            directory, work = Path(temp) / "records", Path(temp) / "work"
            directory.mkdir()
            self.graphics(directory)
            seen = []

            def translate(command, **options):
                seen.append(command)
                Path(command[command.index("--hlsl-out") + 1]).write_text("void main(){}", encoding="utf-8")
                profile = "vs_6_0" if "vs.bin" in command[1] else "ps_6_0"
                Path(command[command.index("--profile-out") + 1]).write_text(profile, encoding="utf-8")
                return SimpleNamespace(returncode=0)

            def compile_dxil(dxc, dxv, target, hlsl, output, store, request, stage):
                output.write_bytes(f"dxil-{target}".encode("ascii"))
                return output.read_bytes()

            with patch.object(prep.subprocess, "run", side_effect=translate), \
                 patch("project_tuxbox.shader_prep.compiler_tools", return_value=("xshader", "dxc", "dxv")), \
                 patch("project_tuxbox.runtime_shaders.compile_dxil", side_effect=compile_dxil):
                staged, rebuilt, reused, kept, dropped = prep._current_translations(directory, work, None)
            self.assertEqual((rebuilt, dropped), (1, 0))
            self.assertEqual((staged / "gfx" / "vs.bin").read_bytes(), b"dxil-vs_6_0")
            self.assertEqual((staged / "gfx" / "ps.bin").read_bytes(), b"dxil-ps_6_0")
            self.assertTrue(all("--root" in command for command in seen),
                            "both stages were translated against the pipeline root")
            self.assertTrue((directory / "gfx" / "vs.bin").read_bytes() == b"DXBV",
                            "the record itself keeps the title's bytecode")

    def test_a_graphics_stage_reuses_the_dxil_stored_for_its_hlsl(self):
        # Prep 561 rebuilt 12,505 graphics records through DXC (11 minutes)
        # although the translator was unchanged: only compute looked in the store.
        class Store:
            def __init__(self):
                self.saved = {}

            @staticmethod
            def key_file(hlsl, target):
                return f"{target}:{hlsl.read_text(encoding='utf-8')}"

            def fetch(self, key, output, *, accept=None):
                data = self.saved.get(key)
                if data is not None and (accept is None or accept(data)):
                    output.write_bytes(data)
                    return data
                return None

            def save(self, key, data):
                self.saved[key] = data

        store = Store()
        compiled = []

        def translate(command, **options):
            stage = "vs" if "vs.bin" in command[1] else "ps"
            Path(command[command.index("--hlsl-out") + 1]).write_text(f"{stage} main", encoding="utf-8")
            Path(command[command.index("--profile-out") + 1]).write_text(f"{stage}_6_0", encoding="utf-8")
            return SimpleNamespace(returncode=0)

        def compile_dxil(dxc, dxv, target, hlsl, output, store, request, stage):
            compiled.append(target)
            output.write_bytes(f"dxil-{target}".encode("ascii"))
            return output.read_bytes()

        stages = {b"dxil-vs_6_0": 1, b"dxil-ps_6_0": 0}
        for expected in ((1, 0, 0), (0, 1, 0)):
            with self.subTest(expected=expected), TemporaryDirectory() as temp:
                directory, work = Path(temp) / "records", Path(temp) / "work"
                directory.mkdir()
                self.graphics(directory)
                compiled.clear()
                with patch.object(prep.subprocess, "run", side_effect=translate), \
                     patch("project_tuxbox.shader_prep.compiler_tools", return_value=("xshader", "dxc", "dxv")), \
                     patch("project_tuxbox.runtime_shaders.compile_dxil", side_effect=compile_dxil), \
                     patch("project_tuxbox.runtime_shaders.DxilStore.for_cache", return_value=store), \
                     patch("project_tuxbox.runtime_shaders.portable_stage", side_effect=stages.get):
                    staged, rebuilt, reused, kept, dropped = prep._current_translations(directory, work, Path(temp))
                self.assertEqual((rebuilt, reused, dropped), expected)
                self.assertEqual(compiled, ["vs_6_0", "ps_6_0"] if expected == (1, 0, 0) else [])
                self.assertEqual((staged / "gfx" / "vs.bin").read_bytes(), b"dxil-vs_6_0")
                self.assertEqual((staged / "gfx" / "ps.bin").read_bytes(), b"dxil-ps_6_0")

    def test_linked_mesh_rebuild_uses_the_current_pixel_signature(self):
        with TemporaryDirectory() as temp:
            work = Path(temp)
            record, target = work / "source", work / "staged"
            record.mkdir()
            target.mkdir()
            (record / "recipe.txt").write_text("stage PS 88 ps.bin 4\nstage MS 40 ms.bin 4\nlinked MS PS\n")
            (record / "root.bin").write_bytes(b"physical root")
            (record / "ps.bin").write_bytes(b"guest pixel with mirrored root")
            (record / "ms.bin").write_bytes(b"guest mesh with physical root")

            def translate(command, **options):
                stage = Path(command[1]).stem
                self.assertNotIn("--root", command)
                if stage == "ms":
                    self.assertEqual(Path(command[command.index("--link-pixel") + 1]), record / "ps.bin")
                    consumer = Path(command[command.index("--pixel-order") + 1])
                    self.assertEqual(consumer.read_bytes(), b"rebuilt ps_6_0")
                Path(command[command.index("--profile-out") + 1]).write_text(f"{stage}_6_0")
                return SimpleNamespace(returncode=0)

            with patch.object(prep.subprocess, "run", side_effect=translate), \
                 patch("project_tuxbox.runtime_shaders.compile_dxil",
                       side_effect=lambda dxc, dxv, profile, *args: f"rebuilt {profile}".encode()):
                self.assertTrue(prep._rebuild_graphics(record, target, work, 0, "xshader", "dxc", "dxv"))
            self.assertEqual((target / "ms.bin").read_bytes(), b"rebuilt ms_6_0")

    def test_a_graphics_record_that_cannot_be_rebuilt_replays_its_recording(self):
        with TemporaryDirectory() as temp:
            directory, work = Path(temp) / "records", Path(temp) / "work"
            directory.mkdir()
            self.graphics(directory)

            with patch.object(prep.subprocess, "run", return_value=SimpleNamespace(returncode=65)), \
                 patch("project_tuxbox.shader_prep.compiler_tools", return_value=("xshader", "dxc", "dxv")):
                staged, rebuilt, reused, kept, dropped = prep._current_translations(directory, work, None)
            self.assertEqual((rebuilt, kept, dropped), (0, 1, 0))
            # The runtime grafts what a command line cannot, so the translation the
            # record was written with is what a launch of the same build uses.
            self.assertEqual((staged / "gfx" / "vs.bin").read_bytes(), b"DXIL-VS")
            self.assertEqual((staged / "gfx" / "ps.bin").read_bytes(), b"DXIL-PS")

    def test_a_graphics_record_with_nothing_to_replay_is_dropped(self):
        with TemporaryDirectory() as temp:
            directory, work = Path(temp) / "records", Path(temp) / "work"
            directory.mkdir()
            folder = self.graphics(directory)
            for name in ("vs.translated", "ps.translated"):
                (folder / name).unlink()
            (folder / "recipe.txt").write_text(
                "replayable 1\nsize 128\ntitle 1\nstage VS 96 vs.bin 4\n"
                "stage PS 240 ps.bin 4\nroot_at 48 4\n", encoding="ascii")

            with patch.object(prep.subprocess, "run", return_value=SimpleNamespace(returncode=65)), \
                 patch("project_tuxbox.shader_prep.compiler_tools", return_value=("xshader", "dxc", "dxv")):
                staged, rebuilt, reused, kept, dropped = prep._current_translations(directory, work, None)
            self.assertEqual((rebuilt, kept, dropped), (0, 0, 1))
            self.assertFalse((staged / "gfx").exists())

    def test_a_graphics_record_holding_untranslated_console_code_is_dropped(self):
        # A launch whose translation failed passed the title's console bytecode
        # through, and the record kept it as "translated". Replaying console code
        # made vkd3d-proton crash the replay before any record after it ran.
        def console(stage):
            program = struct.pack("<II4sIII", stage << 16 | 0x60, 8, b"DXIL", 0, 20, 4) + b"XDAT" + b"NOBC"
            chunk = b"DXIL" + struct.pack("<I", len(program)) + program
            return b"DXBC" + bytes(20) + struct.pack("<II", 36 + len(chunk), 1) + struct.pack("<I", 36) + chunk

        with TemporaryDirectory() as temp:
            directory, work = Path(temp) / "records", Path(temp) / "work"
            directory.mkdir()
            folder = self.graphics(directory)
            (folder / "vs.translated").write_bytes(console(1))
            (folder / "ps.translated").write_bytes(console(0))

            # Its stages translate again from the title's bytecode, but the stream
            # around them came from that failed launch, and the rebuilt record
            # crashed the replay just the same. So it is dropped either way.
            for rebuilds in (False, True):
                with self.subTest(rebuilds=rebuilds), \
                     patch.object(prep, "_rebuild_graphics", return_value=rebuilds), \
                     patch("project_tuxbox.shader_prep.compiler_tools", return_value=("xshader", "dxc", "dxv")):
                    shutil.rmtree(work, ignore_errors=True)
                    staged, rebuilt, reused, kept, dropped = prep._current_translations(directory, work, None)
                    self.assertEqual((rebuilt, kept, dropped), (0, 0, 1))
                    self.assertFalse((staged / "gfx").exists())

    def test_a_graphics_record_with_a_stage_its_recipe_does_not_patch_is_dropped(self):
        # The provider appends a geometry stage to a screen-rectangle stream. A
        # record that missed it kept the stage's address in the recording run,
        # and vkd3d-proton read through that address and crashed the replay.
        def stream(geometry_address):
            vertex = struct.pack("<I4xQQ", 1, 0x1234, 4)
            geometry = struct.pack("<I4xQQ", 5, geometry_address, 4020)
            return vertex + geometry

        def run(directory, work):
            with patch.object(prep, "_rebuild_graphics", return_value=True), \
                 patch("project_tuxbox.shader_prep.compiler_tools", return_value=("xshader", "dxc", "dxv")):
                shutil.rmtree(work, ignore_errors=True)
                return prep._current_translations(directory, work, None)

        with TemporaryDirectory() as temp:
            directory, work = Path(temp) / "records", Path(temp) / "work"
            directory.mkdir()
            folder = self.graphics(directory)
            recipe = (folder / "recipe.txt").read_text(encoding="ascii")
            (folder / "recipe.txt").write_text(recipe.replace("stage VS 96 vs.bin 4", "stage VS 8 vs.bin 4")
                                               .replace("stage PS 240 ps.bin 4\n", ""), encoding="ascii")
            (folder / "stream.bin").write_bytes(stream(0x114BA84370))
            staged, rebuilt, reused, kept, dropped = run(directory, work)
            self.assertEqual((rebuilt, dropped), (0, 1))
            self.assertFalse((staged / "gfx").exists())
            # The same stream with no address in its geometry stage is replayed.
            (folder / "stream.bin").write_bytes(stream(0))
            staged, rebuilt, reused, kept, dropped = run(directory, work)
            self.assertEqual((rebuilt, dropped), (1, 0))
            # So is one whose recipe patches the geometry stage too.
            (folder / "stream.bin").write_bytes(stream(0x114BA84370))
            with (folder / "recipe.txt").open("a", encoding="ascii") as text:
                text.write("stage GS 32 gs.bin 4\n")
            (folder / "gs.bin").write_bytes(b"DXBG")
            staged, rebuilt, reused, kept, dropped = run(directory, work)
            self.assertEqual((rebuilt, dropped), (1, 0))

    def test_an_older_graphics_record_is_dropped(self):
        with TemporaryDirectory() as temp:
            directory, work = Path(temp) / "records", Path(temp) / "work"
            directory.mkdir()
            self.graphics(directory, title=False)
            staged, rebuilt, reused, kept, dropped = prep._current_translations(directory, work, None)
            self.assertEqual((rebuilt, dropped), (0, 1))
            self.assertFalse((staged / "gfx").exists(),
                             "a record without the title's bytecode cannot be rebuilt")

    def test_a_graphics_record_written_before_the_addresses_were_replaced_is_dropped(self):
        with TemporaryDirectory() as temp:
            directory, work = Path(temp) / "records", Path(temp) / "work"
            directory.mkdir()
            self.graphics(directory, replayable=False)
            staged, rebuilt, reused, kept, dropped = prep._current_translations(directory, work, None)
            self.assertEqual((rebuilt, dropped), (0, 1))
            self.assertFalse((staged / "gfx").exists(),
                             "a stream holding another process's addresses is not replayed")


class WarmingTheTitlesCache(unittest.TestCase):
    """vkd3d-proton names its pipeline cache after the executable, so the replay
    has to run under the name of the title about to start."""

    def test_the_replay_runs_as_a_copy_named_after_the_title(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            records = root / "records"
            records.mkdir()
            (records / "one").mkdir()
            (records / "one" / "recipe.txt").write_text("compute\n", encoding="ascii")
            replay = root / "build/d3d12-smoke/d3d12-pso-replay.exe"
            replay.parent.mkdir(parents=True)
            replay.write_bytes(b"helper")
            title = root / "AnythingTheUserRuns.exe"
            seen = {}

            class Host:
                env = {"WINEPREFIX": str(root / "prefix")}

                def run(self, executable, arguments, **options):
                    seen["executable"] = Path(executable)
                    seen["copied"] = Path(executable).read_bytes()
                    seen["options"] = options
                    return SimpleNamespace(returncode=0, stdout=b"d3d12-pso-replay PASS\n")

            with patch.object(prep, "ROOT", root), \
                 patch("project_tuxbox.host.configure_pipeline_cache"), \
                 patch.object(prep, "_current_translations", return_value=(records, 0, 0, 0, 0)):
                receipt = prep.warm_recorded_pipelines(Host(), records, None, title)
            self.assertEqual(seen["executable"].name, title.name)
            self.assertNotEqual(seen["executable"], replay, "the helper is not run under its own name")
            self.assertEqual(seen["copied"], b"helper")
            self.assertIn("output", seen["options"], "the guest writes to a file, not a pipe")
            self.assertEqual(receipt, "d3d12-pso-replay PASS")

    def test_without_an_executable_the_helper_keeps_its_own_name(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            records = root / "records"
            records.mkdir()
            (records / "one").mkdir()
            (records / "one" / "recipe.txt").write_text("compute\n", encoding="ascii")
            replay = root / "build/d3d12-smoke/d3d12-pso-replay.exe"
            replay.parent.mkdir(parents=True)
            replay.write_bytes(b"helper")
            seen = {}

            class Host:
                env = {"WINEPREFIX": str(root / "prefix")}

                def run(self, executable, arguments, **options):
                    seen["executable"] = Path(executable)
                    return SimpleNamespace(returncode=0, stdout=b"d3d12-pso-replay PASS\n")

            with patch.object(prep, "ROOT", root), \
                 patch("project_tuxbox.host.configure_pipeline_cache"), \
                 patch.object(prep, "_current_translations", return_value=(records, 0, 0, 0, 0)):
                prep.warm_recorded_pipelines(Host(), records)
            self.assertEqual(seen["executable"], replay)

    def test_the_receipt_is_reported_even_when_wine_speaks_last(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            records = root / "records"
            records.mkdir()
            (records / "one").mkdir()
            (records / "one" / "recipe.txt").write_text("compute\n", encoding="ascii")
            replay = root / "build/d3d12-smoke/d3d12-pso-replay.exe"
            replay.parent.mkdir(parents=True)
            replay.write_bytes(b"helper")

            class Host:
                env = {"WINEPREFIX": str(root / "prefix")}

                def run(self, executable, arguments, **options):
                    return SimpleNamespace(returncode=0, stdout=(
                        b"ntsync: up and running.\n"
                        b"d3d12-pso-replay PASS pci=1002:7480 records=1 compute=1\n"
                        b"wine: some trailing remark\n"))

            with patch.object(prep, "ROOT", root), \
                 patch("project_tuxbox.host.configure_pipeline_cache"), \
                 patch.object(prep, "_current_translations", return_value=(records, 0, 0, 0, 0)):
                receipt = prep.warm_recorded_pipelines(Host(), records)
            self.assertTrue(receipt.startswith("d3d12-pso-replay PASS"), receipt)

    def test_the_receipt_can_come_from_the_report_the_guest_writes(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            records = root / "records"
            records.mkdir()
            (records / "one").mkdir()
            (records / "one" / "recipe.txt").write_text("compute\n", encoding="ascii")
            replay = root / "build/d3d12-smoke/d3d12-pso-replay.exe"
            replay.parent.mkdir(parents=True)
            replay.write_bytes(b"helper")

            class Host:
                env = {"WINEPREFIX": str(root / "prefix")}

                def run(self, executable, arguments, **options):
                    # Proton's wrapper can swallow the child's stdout, but it
                    # passes the arguments through.
                    where = arguments[arguments.index("--report") + 1]
                    Path(where).write_text("d3d12-pso-replay PASS records=1 compute=1\n")
                    return SimpleNamespace(returncode=0, stdout=b"ntsync: up and running.\n")

            with patch.object(prep, "ROOT", root), \
                 patch("project_tuxbox.host.configure_pipeline_cache"), \
                 patch.object(prep, "_current_translations", return_value=(records, 0, 0, 0, 0)):
                receipt = prep.warm_recorded_pipelines(Host(), records)
            self.assertTrue(receipt.startswith("d3d12-pso-replay PASS"), receipt)


    def test_the_replay_compiles_into_the_driver_cache_the_launch_reads(self):
        # Without the prefix's NVIDIA cache, the replay's compiles went to the
        # driver's default folder, which the launch never reads.
        with TemporaryDirectory() as temp:
            root = Path(temp)
            records = root / "records"
            records.mkdir()
            replay = root / "build/d3d12-smoke/d3d12-pso-replay.exe"
            replay.parent.mkdir(parents=True)
            replay.write_bytes(b"helper")
            seen = {}

            class Host:
                env = {"WINEPREFIX": str(root / "prefix")}

                def run(self, executable, arguments, **options):
                    seen.update(self.env)
                    return SimpleNamespace(returncode=0, stdout=b"d3d12-pso-replay PASS records=0\n")

            with patch.object(prep, "ROOT", root), \
                 patch.object(prep, "_current_translations", return_value=(records, 0, 0, 0, 0)):
                prep.warm_recorded_pipelines(Host(), records)
            self.assertEqual(seen.get("__GL_SHADER_DISK_CACHE_PATH"), str(root / "prefix" / "shadercache"))
            self.assertEqual(seen.get("__GL_SHADER_DISK_CACHE_SKIP_CLEANUP"), "1")

    def test_the_replay_binds_constant_buffers_as_the_launch_does(self):
        # The launch configures the console's constant-buffer binding before the
        # title starts; a replay without it compiled pipelines the title never used.
        with TemporaryDirectory() as temp:
            root = Path(temp)
            records = root / "records"
            records.mkdir()
            replay = root / "build/d3d12-smoke/d3d12-pso-replay.exe"
            replay.parent.mkdir(parents=True)
            replay.write_bytes(b"helper")
            title = root / "Title.exe"
            seen = {}

            def configure(backend, env, executable, report):
                env["VKD3D_CONFIG"] = "force_raw_va_cbv"
                seen["configured"] = (backend, Path(executable))

            class Host:
                backend = "proton"
                env = {"WINEPREFIX": str(root / "prefix")}

                def run(self, executable, arguments, **options):
                    seen.update(self.env)
                    return SimpleNamespace(returncode=0, stdout=b"d3d12-pso-replay PASS records=0\n")

            with patch.object(prep, "ROOT", root), \
                 patch("project_tuxbox.console_cbv.configure_console_cbv", configure), \
                 patch.object(prep, "_current_translations", return_value=(records, 0, 0, 0, 0)):
                prep.warm_recorded_pipelines(Host(), records, None, title)
            self.assertEqual(seen.get("configured"), ("proton", title))
            self.assertEqual(seen.get("VKD3D_CONFIG"), "force_raw_va_cbv")

    def test_the_replay_reports_its_progress_while_it_runs(self):
        # The replay can run for twenty minutes with nothing else on screen, so
        # the guest writes how far it is and preparation shows it.
        with TemporaryDirectory() as temp:
            root = Path(temp)
            records = root / "records"
            records.mkdir()
            replay = root / "build/d3d12-smoke/d3d12-pso-replay.exe"
            replay.parent.mkdir(parents=True)
            replay.write_bytes(b"helper")

            class Host:
                env = {"WINEPREFIX": str(root / "prefix")}

                def run(self, executable, arguments, **options):
                    where = Path(self.env["TUXBOX_REPLAY_PROGRESS"])
                    for done in (0, 40, 100):
                        where.write_text(f"{done} 100 {done // 4}\n")
                        time.sleep(0.3)
                    return SimpleNamespace(returncode=0, stdout=b"d3d12-pso-replay PASS records=100\n")

            seen = []
            with patch.object(prep, "ROOT", root), patch.object(prep, "PROGRESS_SECONDS", 0.05), \
                 patch("project_tuxbox.host.configure_pipeline_cache"), \
                 patch.object(prep, "_current_translations", return_value=(records, 0, 0, 0, 0)):
                prep.warm_recorded_pipelines(Host(), records, lambda message, done, total: seen.append((done, total)))
            self.assertIn((40, 100), seen)
            self.assertIn((100, 100), seen)


class PipelineHelper(unittest.TestCase):
    """The build makes the helper; preparation only copies it under a name."""

    def test_the_built_helper_is_copied_under_the_titles_name(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            built = root / "build/pipeline-prep"
            built.mkdir(parents=True)
            (built / "pipeline-prep.exe").write_bytes(b"helper")
            (built / "source").write_text(prep.helper_digest() + "\n", encoding="ascii")
            with patch.object(prep, "HELPER_BUILD", built):
                output = prep.helper_binary(root / "work", "AnyTitle.exe", "abc")
            self.assertEqual(output.name, "AnyTitle.exe")
            self.assertEqual(output.read_bytes(), b"helper")

    def test_a_missing_helper_names_the_build(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            with patch.object(prep, "HELPER_BUILD", root / "missing"):
                with self.assertRaises(ValueError) as error:
                    prep.helper_binary(root / "work", "AnyTitle.exe", "abc")
            self.assertIn("build.py all", str(error.exception))

    def test_a_helper_built_from_other_sources_is_refused(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            built = root / "build/pipeline-prep"
            built.mkdir(parents=True)
            (built / "pipeline-prep.exe").write_bytes(b"helper")
            (built / "source").write_text("0" * 64 + "\n", encoding="ascii")
            with patch.object(prep, "HELPER_BUILD", built):
                with self.assertRaises(ValueError):
                    prep.helper_binary(root / "work", "AnyTitle.exe", "abc")
