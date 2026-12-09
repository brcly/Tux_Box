#!/usr/bin/env python3
"""Check a translated 64-lane pixel light loop with GPU readback.

The console program (examples/support/light_loop_fixture.rs) takes the wave's
light range with MIN and MAX, ORs the lanes' light words and walks the bits in
a loop the translator can't prove uniform. Its translation runs each pixel as
a wave of its own, so the model walks each pixel's own range and word. Full and
scissored draws are compared with it word for word.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.frosty_gpu_guest import run_gpu_guest

SIDE = 16
GUARD = (17, 29, 43, 71)
MASK = 0xffffffff


def sha(path):
    """Return the SHA-256 identity of one tool, shader, or readback file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rotr(value, count):
    return (value >> count | value << (32 - count)) & MASK


def light_loop(x, y):
    """The fixture's export for one pixel that is its own wave."""
    low = x + y
    high = low + ((3 * x + y) & 31)
    mixed = (x * 0x9e3779b9 ^ y * 0x85ebca6b) & MASK
    first = mixed & rotr(mixed, 13)
    words = (first, rotr(first, 7) | x)
    count = high - low + 1
    acc = 0
    for word in range(low >> 5, (high >> 5) + 1):
        # The fixture's window: `count` bits from the range's start in this word.
        offset = min(max(low - 32 * word, 0), 31)
        width = min(count, 32 - offset)
        window = MASK if width == 32 else ((1 << width) - 1) << offset & MASK
        candidates = words[word] & window
        for bit in range(32):
            if candidates >> bit & 1:
                acc = (33 * acc + 32 * word + bit + 1) & MASK
    return acc, low, high, first


def expected(clipped):
    pixels = []
    for y in range(SIDE):
        for x in range(SIDE):
            color = light_loop(x, y)
            if clipped and not (3 <= x < 11 and 3 <= y < 11):
                color = GUARD
            pixels.append(struct.pack("<4I", *color))
    return b"".join(pixels)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("emitter", "provider", "proton", "prefix", "compiler-dir", "dxc", "dxv", "work", "output"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--adapter", required=True)
    a = ap.parse_args(argv)
    if a.work.exists() or a.output.exists():
        ap.error("fresh work/output required")
    a.work.mkdir(parents=True)
    fingerprints = {name: sha(getattr(a, name)) for name in ("emitter", "provider", "dxc", "dxv")}
    rows, shaders = [], {}
    with TemporaryDirectory(dir=a.work) as tmp:
        trial = Path(tmp)
        sources = {
            "vertex": "float4 main(uint id:SV_VertexID):SV_Position { return float4(id==2?3:-1,id==1?3:-1,0.5,1); }",
            "light_loop": subprocess.check_output([a.emitter], text=True, timeout=15),
        }
        for name, source in sources.items():
            hlsl = trial / (name + ".hlsl")
            hlsl.write_text(source)
            blob = trial / (name + ".cso")
            subprocess.run([a.dxc, "-T", "vs_6_0" if name == "vertex" else "ps_6_0", "-E", "main", "-O3", "-Fo", blob,
                            hlsl], check=True, timeout=60)
            subprocess.run([a.dxv, blob], check=True, timeout=30)
            shaders[name] = {"hlsl_sha256": sha(hlsl), "dxil_sha256": sha(blob)}
        exe, status, fields = run_gpu_guest(
            ROOT / "tools/reference/straight-pixel-quads/main.cpp", "straight-pixel-quads.exe",
            trial, a.work, a.proton, a.prefix, a.provider, a.compiler_dir,
            extra_env={"TUXBOX_NULL_PIPELINES": "0"})
        for clipped in (False, True):
            name = "light_loop" + ("_clipped" if clipped else "_full")
            want = expected(clipped)
            path = trial / (name + ".bin")
            data = path.read_bytes() if path.is_file() else b""
            row = dict(case=name, matched=data == want, expected_sha256=hashlib.sha256(want).hexdigest(),
                       actual_sha256=hashlib.sha256(data).hexdigest(), actual_bytes=len(data))
            if len(data) == len(want) and data != want:
                offset = next(i for i in range(0, len(want), 16) if data[i:i+16] != want[i:i+16])
                row.update(first_mismatch_pixel=[offset // 16 % SIDE, offset // 16 // SIDE],
                           expected=list(struct.unpack_from("<4I", want, offset)),
                           actual=list(struct.unpack_from("<4I", data, offset)),
                           mismatched_pixels=sum(data[i:i+16] != want[i:i+16] for i in range(0, len(want), 16)))
            rows.append(row)
        unchanged = fingerprints == {name: sha(getattr(a, name)) for name in fingerprints}
        report = dict(schema=1, scope="Synthetic 64-lane pixel light loop, each pixel its own wave",
                      passed=status == 0 and fields.get("adapter") == a.adapter.lower() and unchanged
                             and all(row["matched"] for row in rows),
                      adapter=fields.get("adapter"), guest_exit=status, cases=len(rows), pixels=SIDE*SIDE*len(rows),
                      tools_unchanged=unchanged, tools_sha256=fingerprints, guest_sha256=sha(exe), shaders=shaders, rows=rows)
        if fields.get("error"):
            report["error"] = fields["error"]
        with a.output.open("x") as stream:
            json.dump(report, stream, indent=2)
            stream.write("\n")
    print(report["passed"], report["cases"], report["pixels"],
          "failures", sum(not row["matched"] for row in rows), report.get("error", ""))
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
