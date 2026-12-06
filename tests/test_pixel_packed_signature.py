import os
from pathlib import Path
import shutil
import struct
import subprocess
from tempfile import TemporaryDirectory
import unittest

from tools.retired_direct import direct_compiler
from tools.check_direct_raster import program
from tools.compare_direct_dxil import parts


def packed_pixel_program(registers=18, packed=(6, 7, 8)):
    # Every varying stays live, including both values in each packed register.
    inputs = [("SV_Position", 0, 1, 3, 0, 15, 1)]
    code = [0x7e100280]  # v8 = 0
    for register in range(1, registers + 1):
        for col, mask in (((0, 7), (3, 8)) if register in packed else ((0, 15),)):
            inputs.append(("TEXCOORD", len(inputs) - 1, 0, 3, register, mask, 1 << col))
            attr = ((register - 1) << 10) | (col << 8)
            code.extend([0xc8100000 | attr, 0xc8110001 | attr, 0x3a101104])
    code.extend([0x3a101102, 0xf800180f, 0x08080808, 0xbf810000])
    return program(0, code, inputs, [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x302)


class PackedPixelSignature(unittest.TestCase):
    def test_live_packed_rows_have_distinct_serialized_keys(self):
        compiler = direct_compiler()
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "packed.dxbc"
            binary = source.with_suffix(".dxil")
            validator = shutil.which("dxv") or Path(os.environ.get("DXC") or "dxc").with_name("dxv")
            for registers, packed in ((8, (1,)), (18, (6, 7, 8)), (25, (2, 24))):
                with self.subTest(registers=registers, packed=packed):
                    source.write_bytes(packed_pixel_program(registers, packed))
                    subprocess.run([compiler, source, "--dxil-out", binary], check=True)
                    sig = dict(parts(binary.read_bytes()))[b"ISG1"]
                    count = struct.unpack_from("<I", sig)[0]
                    self.assertEqual(count, 1 + registers + len(packed))
                    rows = [struct.unpack_from("<6IBB", sig, 8 + 32 * i) for i in range(count)]
                    self.assertEqual(len({(row[5], row[1]) for row in rows}), count)
                    for register in packed:
                        self.assertEqual([row[6:] for row in rows if row[5] == register], [(7, 1), (8, 8)])
                    if Path(validator).is_file():
                        subprocess.run([validator, binary, "-o", Path(work) / "signed.dxil"], check=True)
