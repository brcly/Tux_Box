#!/usr/bin/env python3
"""Check a pixel program's whole-wave OR, run over the host wave, with GPU readback.

The console compiler ORs a value over a pixel wave with DPP steps, a cross-row
permute and two lane reads. The translator runs that on the host wave
(`pixel_quad::host_wave_reductions`): a console wave holds whichever quads were
ready, so the host's grouping is one the console could have made.

Which pixels share a host wave is not predicted. Each pixel holds one bit that
depends on where it is, and the pixels in even columns are switched off before
the OR. A pixel that ran the OR (an odd column) must then read a value that
holds its own bit, no bit of a switched-off pixel, and the same value as the
other pixel of its quad that ran it; and every value read must be exactly the OR
of the bits of the pixels that read it. The covering draw must show more than
one such value, so a translation that ORs every pixel of the draw would fail.

`xor`, whose steps cannot repeat, must be refused by the translator.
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
from tools.frosty_gpu_guest import run_gpu_guest  # noqa: E402
from tools.check_quad_guard_gpu import GUARD, SIDE, TRIANGLES, sha, vertex_shader, pixels_of  # noqa: E402


def index(x, y):
    """The bit the fixture gives a pixel (`pixel_wave_or_fixture.rs`)."""
    return ((2 * y + x // 8) & 15) + (0 if x & 1 else 16)


def judge(colors):
    """Return the mismatches as (x, y, problem, actual) and the distinct ORs read."""
    covered = [color != GUARD for color in colors]
    wrong, readers = [], {}
    for y in range(SIDE):
        for x in range(SIDE):
            if not covered[y * SIDE + x]:
                continue
            color = colors[y * SIDE + x]
            bit = 1 << index(x, y)
            if color[1:] != (bit, x & 1, index(x, y)):
                wrong.append((x, y, "own bit, parity or index", color))
                continue
            if not x & 1:
                continue
            total = color[0]
            if not total & bit or total >> 16:
                wrong.append((x, y, "the OR lacks the own bit or holds a switched-off pixel's", color))
            partner = y ^ 1
            if covered[partner * SIDE + x] and colors[partner * SIDE + x][0] != total:
                wrong.append((x, y, "the two pixels of the quad that ran it read different values", color))
            readers[total] = readers.get(total, 0) | bit
    for total, bits in readers.items():
        if bits != total:
            wrong.append((-1, -1, f"value {total:#x} read by pixels whose bits OR to {bits:#x}", (total,)))
    return wrong, len(readers)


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
        negative = subprocess.run([a.emitter, "xor"], capture_output=True, text=True, timeout=15)
        refused = negative.returncode == 1 and not negative.stdout and (
            "wave operation requires complete 64-lane compute waves" in negative.stderr)
        sources = {"vertex_" + name: ("vs_6_0", vertex_shader(points)) for name, points in TRIANGLES.items()}
        sources["or"] = ("ps_6_6", subprocess.check_output([a.emitter, "or"], text=True, timeout=15))
        for name, (profile, source) in sources.items():
            hlsl = trial / (name + ".hlsl")
            hlsl.write_text(source)
            blob = trial / (name + ".cso")
            subprocess.run([a.dxc, "-T", profile, "-E", "main", "-O3", "-Fo", blob, hlsl], check=True, timeout=30)
            subprocess.run([a.dxv, blob], check=True, timeout=30)
            shaders[name] = {"hlsl_sha256": sha(hlsl), "dxil_sha256": sha(blob)}
        cases = [(f"or_{triangle}", triangle) for triangle in TRIANGLES]
        (trial / "cases.txt").write_text("".join(f"{name} vertex_{triangle} or\n" for name, triangle in cases))
        exe, status, fields = run_gpu_guest(
            ROOT / "tools/reference/quad-guard/main.cpp", "quad-guard.exe",
            trial, a.work, a.proton, a.prefix, a.provider, a.compiler_dir,
            extra_env={"TUXBOX_NULL_PIPELINES": "0"})
        full_values = 0
        for name, triangle in cases:
            path = trial / (name + ".bin")
            data = path.read_bytes() if path.is_file() else b""
            row = dict(case=name, actual_sha256=hashlib.sha256(data).hexdigest(), actual_bytes=len(data))
            if len(data) != 16 * SIDE * SIDE:
                row.update(matched=False)
            else:
                colors = pixels_of(data)
                wrong, values = judge(colors)
                row.update(matched=not wrong, distinct_ors=values, mismatches=len(wrong))
                if wrong:
                    x, y, problem, got = wrong[0]
                    row.update(first_mismatch_pixel=[x, y], problem=problem, actual=list(got))
                if triangle == "full":
                    full_values = values
                    if any(color == GUARD for color in colors):
                        row.update(matched=False, problem="the covering triangle left pixels out")
            rows.append(row)
        unchanged = fingerprints == {name: sha(getattr(a, name)) for name in fingerprints}
        report = dict(schema=1, scope="Synthetic pixel whole-wave OR run over the host wave; each pixel judged from the "
                                      "values the same draw read back",
                      passed=status == 0 and fields.get("adapter") == a.adapter.lower() and unchanged
                             and refused and full_values > 1 and all(row["matched"] for row in rows),
                      adapter=fields.get("adapter"), guest_exit=status, cases=len(rows), pixels=SIDE*SIDE*len(rows),
                      distinct_ors_in_the_covering_draw=full_values,
                      xor_refused=refused, xor_exit=negative.returncode, xor_error=negative.stderr.strip(),
                      tools_unchanged=unchanged, tools_sha256=fingerprints, guest_sha256=sha(exe), shaders=shaders, rows=rows)
        if fields.get("error"):
            report["error"] = fields["error"]
        with a.output.open("x") as stream:
            json.dump(report, stream, indent=2)
            stream.write("\n")
    print(report["passed"], report["cases"], report["pixels"], "xor_refused", refused,
          "distinct ORs in the covering draw:", full_values,
          "failures", sum(not row["matched"] for row in rows), report.get("error", ""))
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
