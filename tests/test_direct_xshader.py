import os
from pathlib import Path
import shutil
import struct
import subprocess
from tempfile import TemporaryDirectory
import unittest

from tools.reference.scarlett_worker_fixture import uav_shader


class DirectCompute(unittest.TestCase):
    def test_dxil_only_compute_cli(self):
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("set TUXBOX_XSHADER to exercise the compiler")
        with TemporaryDirectory() as work:
            folder = Path(work)
            source = folder / "input.dxbc"
            source.write_bytes(uav_shader([0x7e0002ff, 0x12345678, 0xbf810000]))
            output = folder / "compute.dxil"
            profile = folder / "profile"
            subprocess.run([compiler, source, "--dxil-out", output, "--profile-out", profile], check=True)
            data = output.read_bytes()
            self.assertEqual(data[:4], b"DXBC")
            count, = struct.unpack_from("<I", data, 28)
            chunks = struct.unpack_from(f"<{count}I", data, 32)
            dxil = next(at for at in chunks if data[at:at + 4] == b"DXIL")
            model, = struct.unpack_from("<I", data, dxil + 8)
            self.assertEqual(model >> 16, 5)
            self.assertEqual(profile.read_text(), f"cs_{(model >> 4) & 15}_{model & 15}")
            self.assertEqual({p.name for p in folder.iterdir()}, {"input.dxbc", "compute.dxil", "profile"})

            # The literal word of the last instruction is missing.
            source.write_bytes(uav_shader([0x7e0002ff]))
            invalid = folder / "invalid.dxil"
            refused = subprocess.run([compiler, source, "--dxil-out", invalid], capture_output=True, text=True)
            self.assertEqual(refused.returncode, 1, refused.stderr)
            self.assertIn("truncated shader instruction", refused.stderr)
            self.assertFalse(invalid.exists())

            # Changing the program kind exercises a valid container for a stage
            # whose direct writer has not been implemented.
            pixel = bytearray(uav_shader([0xbf810000]))
            first, second = struct.unpack_from("<II", pixel, 32)
            struct.pack_into("<I", pixel, first + 8, 0x60)
            pixel[second + 8 + 4 + 24] = 0
            source.write_bytes(pixel)
            unsupported = subprocess.run([compiler, source, "--dxil-out", invalid], capture_output=True, text=True)
            self.assertEqual(unsupported.returncode, 65, unsupported.stderr)
            self.assertIn("Pixel", unsupported.stderr)
            self.assertFalse(invalid.exists())
