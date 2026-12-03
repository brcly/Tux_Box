"""Tests that the provider builds against the declaration this repository publishes.

runtime/gameinput/console_abi.h declares the v0 record and the tables the provider fills, so the
provider, its control guest and Lanes' input guest need nothing from outside the tree. The
declaration pins every size and offset with a static_assert; the layout test below compiles a
probe against it to check the numbers a title relies on.
"""
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import build


class RecordingTools:
    def __init__(self):
        self.linker = "lld-link"
        self.compiles = []

    def rust_library(self, package, *, target_dir=None):
        return Path(package.replace("-", "_") + ".lib")

    def compile(self, source, directory, *extra, includes=()):
        self.compiles.append((Path(source).name, tuple(includes)))
        return Path(source).stem + ".obj"

    def link(self, output, *inputs, exports=None):
        pass


class GameInputBuildTests(unittest.TestCase):
    def test_the_provider_and_its_guest_compile_against_the_local_declaration(self):
        tools = RecordingTools()
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(build, "OUTPUT", Path(tmp) / "build"), \
                patch.object(build.subprocess, "run"):
            build.build_target(tools, "gameinput", None)

        includes = dict(tools.compiles)
        for source in ("abi.cpp", "guest.cpp"):
            self.assertEqual(includes[source], (build.ROOT / "runtime/gameinput",),
                             f"{source} must read console_abi.h")

    def test_lanes_input_compiles_against_the_local_declaration(self):
        tools = RecordingTools()
        with tempfile.TemporaryDirectory() as tmp, patch.object(build, "OUTPUT", Path(tmp)), \
                patch.object(build.subprocess, "run"), patch.object(build.shutil, "copyfile"):
            build.build_target(tools, "lanes", "/dxc")

        includes = dict(tools.compiles)
        self.assertEqual(includes["input.cpp"], (build.ROOT / "runtime/gameinput",),
                         "Lanes' input guest must read console_abi.h")


def staged_windows_headers():
    """Whether the Windows headers and CRT that clang-cl needs are in place."""
    return (build.xwin_root() / "sdk/include/um/windows.h").is_file()


@unittest.skipUnless(shutil.which("clang-cl") and staged_windows_headers(),
                     "needs clang-cl and staged Windows headers and CRT")
class GameInputLayoutTests(unittest.TestCase):
    def record_layout(self, directory):
        """The field offsets and size clang gives every record the probe touches."""
        probe = Path(directory) / "probe.cpp"
        probe.write_text("#define NOMINMAX\n#include <windows.h>\n#include <console_abi.h>\n"
                         "int probe = (int)sizeof(GameInputDeviceInfo);\n")
        tools = build.Toolchain()
        command = [tools.compiler[0], *tools.compiler[1:], "/nologo", "/c", "/O2", "/MT", "/Brepro",
                   "/std:c++17", "/EHsc"]
        for path in build.gameinput_includes():
            command += tools.include_flags(path)
        command += [*tools.includes, "-Xclang", "-fdump-record-layouts", "-Fo" + probe.stem + ".obj",
                    str(probe)]
        result = subprocess.run(command, cwd=directory, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        return self.parse(result.stdout + result.stderr)

    @staticmethod
    def parse(dump):
        """`name: {field or __size__: number}` for every record in a -fdump-record-layouts dump."""
        records, current = {}, None
        for line in dump.splitlines():
            header = re.match(r"^\s*0 \| (?:struct|class) (\w+)$", line)
            if header:
                current = records.setdefault(header.group(1), {})
                continue
            size = re.match(r"^\s*\| \[sizeof=(\d+), align=\d+", line)
            if current is not None and size:
                current["__size__"] = int(size.group(1))
                current = None
                continue
            field = re.match(r"^\s*(\d+) \|   (\S.*)$", line)
            if current is not None and field:
                current[field.group(2).split()[-1]] = int(field.group(1))
        return records

    def test_the_device_record_keeps_the_size_and_offsets_a_title_reads(self):
        with tempfile.TemporaryDirectory() as tmp:
            layout = self.record_layout(tmp)["GameInputDeviceInfo"]
        # infoSize is sizeof of the record, so a title copies exactly this many bytes.
        self.assertEqual(layout["__size__"], 320)
        expected = {"infoSize": 0, "productId": 6, "usage": 12, "hardwareVersion": 16,
                    "firmwareVersion": 24, "deviceId": 32, "deviceRootId": 64, "deviceFamily": 96,
                    "supportedInput": 104, "supportedRumbleMotors": 108, "inputReportCount": 112,
                    "deviceDescriptorSize": 156, "keyboardInfo": 208, "mouseInfo": 216,
                    "gamepadInfo": 256, "deviceDescriptorData": 312}
        self.assertEqual({name: layout[name] for name in expected}, expected)

    def test_the_states_a_title_reads_keep_their_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            layout = self.record_layout(tmp)
        self.assertEqual(layout["GameInputKeyState"]["__size__"], 12)
        self.assertEqual(layout["GameInputMouseState"]["__size__"], 40)
        self.assertEqual(layout["GameInputGamepadState"]["__size__"], 28)
