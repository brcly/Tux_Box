"""The DXC helper must record what the command line records about a program."""
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

SOURCE = Path(__file__).resolve().parents[1] / "tools/dxc_worker.cpp"
HLSL = """RWByteAddressBuffer output : register(u0);
[WaveSize(%d)]
[numthreads(64, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {
    output.Store(4 * id.x, WaveActiveSum(id.x) + WaveGetLaneCount());
}
"""


def tools():
    """(compiler, Microsoft DXC release directory), or None without both."""
    compiler, dxc = shutil.which("c++"), os.environ.get("DXC")
    if not compiler or not dxc:
        return None
    release = Path(dxc).resolve().parent.parent
    complete = (release / "include/dxc/dxcapi.h").is_file() and (release / "lib/libdxcompiler.so").is_file()
    return (compiler, release) if complete else None


def parts(path):
    data = path.read_bytes()
    count = struct.unpack_from("<I", data, 28)[0]
    return {data[at:at + 4]: data[at + 8:at + 8 + struct.unpack_from("<I", data, at + 4)[0]]
            for at in struct.unpack_from(f"<{count}I", data, 32)}


def back_edges(listing):
    """How many blocks return to each loop header of `main`, in a DXIL listing."""
    successors, block = {"0": []}, "0"
    body = listing.split("define void @main()", 1)[1].split("\n}", 1)[0]
    for line in body.splitlines():
        label = re.match(r"; <label>:(\d+)|([\w.$-]+):(?:\s|$)", line)
        if label:
            block = label[1] or label[2]
            successors[block] = []
        else:
            successors[block] += re.findall(r'label %"?([\w.$-]+)', line)
    counts, state, stack = {}, {"0": "open"}, [("0", iter(successors["0"]))]
    while stack:
        block, rest = stack[-1]
        for target in rest:
            if state.get(target) == "open":
                counts[target] = counts.get(target, 0) + 1
            elif target not in state:
                state[target] = "open"
                stack.append((target, iter(successors[target])))
                break
        else:
            state[block] = "done"
            stack.pop()
    return sorted(counts.values())


@unittest.skipUnless(sys.platform == "linux" and tools(), "needs a C++ compiler and DXC set to a Linux release")
class DxcWorkerTests(unittest.TestCase):
    def test_keeps_the_wave_size_a_program_requires(self):
        compiler, release = tools()
        environment = dict(os.environ, LD_LIBRARY_PATH=str(release / "lib"))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            worker = root / "worker"
            subprocess.run([compiler, "-std=c++17", "-O1", "-isystem", release / "include", SOURCE,
                            "-L", release / "lib", "-ldxcompiler", "-o", worker], check=True, timeout=180)
            requests, outputs = [], []
            for lanes in (32, 64):
                source = root / f"wave{lanes}.hlsl"
                source.write_text(HLSL % lanes)
                helped, direct = root / f"helper{lanes}.cso", root / f"dxc{lanes}.cso"
                requests.append(f"{source}\n{helped}\ncs_6_6\n-O1\n")
                outputs.append((helped, direct))
                subprocess.run([release / "bin/dxc", "-T", "cs_6_6", "-E", "main", "-O1", "-Fo", direct, source],
                               check=True, env=environment, timeout=60)
            run = subprocess.run([worker], input="".join(requests).encode(), capture_output=True,
                                 env=environment, timeout=60)
            self.assertEqual(run.stdout, b"ok\nok\n", run.stderr)
            for helped, direct in outputs:
                # The runtime reads the group's wave width from this part.
                self.assertEqual(parts(helped)[b"PSV0"], parts(direct)[b"PSV0"], helped.name)
                listing = subprocess.run([release / "bin/dxc", "-dumpbin", helped], capture_output=True, text=True,
                                         env=environment, timeout=60).stdout
                self.assertIn(f"WaveSize={helped.stem.removeprefix('helper')}", listing)

    def test_compute_optimiser_output_validates_with_the_runtime_flags(self):
        # cs_6_6 with the new inlining behaviour gets the helper's own optimiser.
        loop_hlsl = """RWByteAddressBuffer output : register(u0);
uint step(uint v, uint i) { return (v & 1u) != 0u ? v * 3u + i : v >> 1; }
[WaveSize(32)]
[numthreads(64, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {
    uint v = id.x;
    for (uint i = 0; i < output.Load(0); ++i) {
        [branch] if (WaveActiveAnyTrue(v == 1u)) { break; }
        v = step(v, i);
    }
    output.Store(4 * id.x, WaveActiveSum(v) + WaveGetLaneCount());
}
"""
        compiler, release = tools()
        environment = dict(os.environ, LD_LIBRARY_PATH=str(release / "lib"))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            worker = root / "worker"
            subprocess.run([compiler, "-std=c++17", "-O1", "-isystem", release / "include", SOURCE,
                            "-L", release / "lib", "-ldxcompiler", "-o", worker], check=True, timeout=180)
            source = root / "loop.hlsl"
            source.write_text(loop_hlsl)
            flags = ["-O1", "-disable-lifetime-markers", "-fnew-inlining-behavior"]
            helped, direct = root / "helped.cso", root / "direct.cso"
            subprocess.run([release / "bin/dxc", "-T", "cs_6_6", "-E", "main", *flags, "-Fo", direct, source],
                           check=True, env=environment, timeout=60)
            request = f"{source}\n{helped}\ncs_6_6\n{' '.join(flags)}\n"
            run = subprocess.run([worker], input=request.encode(), capture_output=True, env=environment, timeout=60)
            self.assertEqual(run.stdout, b"ok\n", run.stderr)
            subprocess.run([release / "bin/dxv", helped], check=True, env=environment, timeout=60)
            self.assertEqual(parts(helped)[b"PSV0"], parts(direct)[b"PSV0"])
            listing = subprocess.run([release / "bin/dxc", "-dumpbin", helped], capture_output=True, text=True,
                                     env=environment, timeout=60).stdout
            self.assertIn("WaveSize=32", listing)
            self.assertIn("dx.op.waveActiveOp", listing)

    def test_compute_optimiser_drops_the_passes_the_lean_list_leaves_out(self):
        # DXC's own -O1 list runs -indvars, which rewrites this loop's exit test from
        # `icmp ult` to `icmp eq`. The helper's cs_6_6 list has no -indvars, so the
        # test stays `icmp ult`.
        loop_hlsl = """RWByteAddressBuffer output : register(u0);
[numthreads(64, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {
    uint n = output.Load(0);
    uint s = 0;
    for (uint i = 0; i < n; ++i) { s += (i + 5u) * 3u + (n ^ 7u); output.Store(4 * i, s); }
    output.Store(4 * id.x, s);
}
"""
        compiler, release = tools()
        environment = dict(os.environ, LD_LIBRARY_PATH=str(release / "lib"))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            worker = root / "worker"
            subprocess.run([compiler, "-std=c++17", "-O1", "-isystem", release / "include", SOURCE,
                            "-L", release / "lib", "-ldxcompiler", "-o", worker], check=True, timeout=180)
            source = root / "loop.hlsl"
            source.write_text(loop_hlsl)
            flags = ["-O1", "-disable-lifetime-markers", "-fnew-inlining-behavior"]

            def listing(target, output):
                request = f"{source}\n{output}\n{target}\n{' '.join(flags)}\n"
                run = subprocess.run([worker], input=request.encode(), capture_output=True, env=environment,
                                     timeout=60)
                self.assertEqual(run.stdout, b"ok\n", run.stderr)
                return subprocess.run([release / "bin/dxc", "-dumpbin", output], capture_output=True, text=True,
                                      env=environment, timeout=60).stdout

            direct = root / "direct.cso"
            subprocess.run([release / "bin/dxc", "-T", "cs_6_6", "-E", "main", *flags, "-Fo", direct, source],
                           check=True, env=environment, timeout=60)
            stock = subprocess.run([release / "bin/dxc", "-dumpbin", direct], capture_output=True, text=True,
                                   env=environment, timeout=60).stdout
            self.assertNotIn("icmp ult", stock)
            self.assertIn("icmp ult", listing("cs_6_6", root / "lean.cso"))

    def test_o0_runs_simplifycfg_and_keeps_psv_and_wave_size(self):
        # Multiple sequential control-flow diamonds produce join blocks that -O0
        # retains without -simplifycfg.
        join_hlsl = """RWByteAddressBuffer output : register(u0);
[WaveSize(32)]
[numthreads(64, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {
    uint v = id.x;
    [branch] if ((v & 1u) != 0u) { v += 3u; } else { v += 5u; }
    [branch] if ((v & 2u) != 0u) { v ^= 7u; } else { v ^= 11u; }
    [branch] if ((v & 4u) != 0u) { v += 13u; } else { v += 17u; }
    output.Store(4 * id.x, WaveActiveSum(v) + WaveGetLaneCount());
}
"""
        compiler, release = tools()
        environment = dict(os.environ, LD_LIBRARY_PATH=str(release / "lib"))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            worker = root / "worker"
            subprocess.run([compiler, "-std=c++17", "-O1", "-isystem", release / "include", SOURCE,
                            "-L", release / "lib", "-ldxcompiler", "-o", worker], check=True, timeout=180)
            source = root / "join.hlsl"
            source.write_text(join_hlsl)
            helped, direct = root / "helped_o0.cso", root / "direct_o0.cso"
            subprocess.run([release / "bin/dxc", "-T", "cs_6_6", "-E", "main", "-O0", "-Fo", direct, source],
                           check=True, env=environment, timeout=60)
            request = f"{source}\n{helped}\ncs_6_6\n-O0 -opt-disable debug-nops\n"
            run = subprocess.run([worker], input=request.encode(), capture_output=True, env=environment, timeout=60)
            self.assertEqual(run.stdout, b"ok\n", run.stderr)
            subprocess.run([release / "bin/dxv", helped], check=True, env=environment, timeout=60)
            self.assertEqual(parts(helped)[b"PSV0"], parts(direct)[b"PSV0"])
            self.assertLess(helped.stat().st_size, direct.stat().st_size)
            listing = subprocess.run([release / "bin/dxc", "-dumpbin", helped], capture_output=True, text=True,
                                     env=environment, timeout=60).stdout
            self.assertIn("WaveSize=32", listing)

    def test_o0_loops_return_to_their_header_from_one_block(self):
        # dxil-spirv only supports one such block for each loop. With more it
        # recurses without end, and the thread creating the pipeline dies.
        loop_hlsl = """RWByteAddressBuffer output : register(u0);
[numthreads(64, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {
    uint pc = 0u, guard = 0u, v = id.x;
    [loop] while (pc != 9u && guard++ < 1000u) {
        if (pc < 2u) {
            if (pc == 0u) { v = v * 3u + 1u; pc = (v & 1u) != 0u ? 1u : 2u; }
            else { v ^= 5u; pc = (v & 2u) != 0u ? 2u : 3u; }
        } else if (pc == 2u) { v += 7u; pc = (v & 4u) != 0u ? 0u : 3u; }
        else { v -= 2u; pc = (v & 8u) != 0u ? 9u : 0u; }
    }
    output.Store(4 * id.x, v);
}
"""
        compiler, release = tools()
        environment = dict(os.environ, LD_LIBRARY_PATH=str(release / "lib"))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            worker = root / "worker"
            subprocess.run([compiler, "-std=c++17", "-O1", "-isystem", release / "include", SOURCE,
                            "-L", release / "lib", "-ldxcompiler", "-o", worker], check=True, timeout=180)
            source, helped = root / "loop.hlsl", root / "loop.cso"
            source.write_text(loop_hlsl)
            request = f"{source}\n{helped}\ncs_6_0\n-O0 -opt-disable debug-nops\n"
            run = subprocess.run([worker], input=request.encode(), capture_output=True, env=environment, timeout=60)
            self.assertEqual(run.stdout, b"ok\n", run.stderr)
            subprocess.run([release / "bin/dxv", helped], check=True, env=environment, timeout=60)
            listing = subprocess.run([release / "bin/dxc", "-dumpbin", helped], capture_output=True, text=True,
                                     env=environment, timeout=60).stdout
            self.assertEqual(back_edges(listing), [1])


if __name__ == "__main__":
    unittest.main()
