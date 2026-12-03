import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

from project_tuxbox.dxil_store import COMPUTE_FLAGS

ROOT = Path(__file__).resolve().parents[1]
# Each result is read back, so that no test is folded away.
MAIN = """
ByteAddressBuffer heap : register(t0);
ByteAddressBuffer rays : register(t1);
RWByteAddressBuffer output : register(u0);
[numthreads(64, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {
    uint4 a = rays.Load4(id.x * 64), b = rays.Load4(id.x * 64 + 16);
    uint4 c = rays.Load4(id.x * 64 + 32), d = rays.Load4(id.x * 64 + 48);
    output.Store4(id.x * 16, tb_bvh_intersect(heap, a.x, a.y, a.z, a.w, b.x, asfloat(b.y),
        asfloat(uint3(b.zw, c.x)), asfloat(c.yzw), asfloat(d.xyz)));
}
"""


class BvhNodeScratchTests(unittest.TestCase):
    def test_a_node_test_keeps_no_local_array(self):
        # The arrays of every inlined copy add up: one program held 21,408
        # bytes a thread of them, which NVIDIA's driver cannot serve.
        dxc = os.environ.get("DXC") or shutil.which("dxc")
        if not dxc:
            self.skipTest("set DXC for the console node test's local arrays")
        emitter = (ROOT / "tools/shader-compiler/src/hlsl/bvh_node.rs").read_text()
        helper = re.search(r'const HELPER: &str = r#"(.*?)"#;', emitter, re.DOTALL)[1]
        shader = (ROOT / "tools/reference/bvh-node/node.hlsl").read_text() + helper + MAIN
        with TemporaryDirectory() as directory:
            hlsl, ir = Path(directory, "node.hlsl"), Path(directory, "node.ll")
            hlsl.write_text(shader)
            for flags in ([], list(COMPUTE_FLAGS)):
                with self.subTest(flags=flags):
                    result = subprocess.run(
                        [dxc, "-T", "cs_6_6", "-E", "main", *flags, "-Fc", ir, "-Fo", Path(directory, "node.cso"), hlsl],
                        text=True, capture_output=True, timeout=60)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(re.findall(r"alloca \[.*\]", ir.read_text()), [])


if __name__ == "__main__":
    unittest.main()
