#!/usr/bin/env python3
"""Check pixel programs that branch on a count over the quad, with GPU readback.

The `counted` program takes the sum of a per-pixel value over its quad where
the quad has no helper pixel, and the pixel's own value otherwise. It is drawn
with a triangle that covers the whole target and with triangles whose slanted
edges cross quads at several angles and sub-pixel offsets, which leaves quads
with one, two and three helper pixels.

Coverage is not predicted: the clear colour marks the pixels a draw left out,
so the readback itself says which pixels of each quad the host covered. A
covered pixel must then hold the quad's sum if all four pixels of its quad are
covered, and its own value otherwise. The check fails unless the draws
together showed complete quads and quads with one, two and three helper pixels.

The `vestigial` program has the same guard around a quad sum of zero and must
write zero from both arms. `one-row`, whose guard differs within a quad, must
be refused by the translator.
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
# Triangles in pixel coordinates. The first covers the target; the others have
# no axis-aligned edge and no vertex on a pixel centre.
TRIANGLES = {
    "full": ((-16.0, -16.0), (48.0, -16.0), (-16.0, 48.0)),
    "wide": ((1.3, 1.2), (14.6, 3.7), (4.1, 13.9)),
    "tall": ((2.7, 0.4), (5.1, 15.8), (11.9, 14.2)),
    "thin": ((0.6, 2.1), (15.4, 6.3), (15.2, 9.9)),
    "sliver": ((0.2, 0.3), (15.9, 15.6), (0.4, 6.1)),
    "apex": ((0.5, 15.4), (15.5, 15.1), (8.2, 0.7)),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def value(x, y):
    return 99 + x + 32 * y


def vertex_shader(points):
    """A vertex shader that places one triangle given in pixel coordinates."""
    clip = ", ".join(f"float2({x / (SIDE / 2) - 1!r}, {1 - y / (SIDE / 2)!r})" for x, y in points)
    return ("float4 main(uint id : SV_VertexID) : SV_Position { "
            f"static const float2 corner[3] = {{ {clip} }}; return float4(corner[id], 0.5, 1); }}")


def pixels_of(data):
    return [struct.unpack_from("<4I", data, 16 * i) for i in range(SIDE * SIDE)]


def judge(variant, colors):
    """Compare one readback with the per-quad rule, by its own coverage.

    Returns the mismatches as (x, y, expected, actual) and the number of covered
    pixels in quads with 0, 1, 2 and 3 uncovered pixels.
    """
    covered = [color != GUARD for color in colors]
    classes = [0, 0, 0, 0]
    wrong = []
    for y in range(SIDE):
        for x in range(SIDE):
            if not covered[y * SIDE + x]:
                continue
            members = [((x & ~1) + dx, (y & ~1) + dy) for dy in (0, 1) for dx in (0, 1)]
            missing = sum(not covered[qy * SIDE + qx] for qx, qy in members)
            classes[missing] += 1
            if variant == "vestigial":
                want = (0, 0, 0, value(x, y))
            elif missing == 0:
                want = (sum(value(qx, qy) for qx, qy in members), 0, 0, value(x, y))
            else:
                want = (value(x, y), 1, 0, value(x, y))
            if colors[y * SIDE + x] != want:
                wrong.append((x, y, want, colors[y * SIDE + x]))
    return wrong, classes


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
        negative = subprocess.run([a.emitter, "one-row"], capture_output=True, text=True, timeout=15)
        refused = negative.returncode == 1 and not negative.stdout and (
            "quad exchange behind a conditional branch s_cbranch_vccnz" in negative.stderr)
        sources = {"vertex_" + name: ("vs_6_0", vertex_shader(points)) for name, points in TRIANGLES.items()}
        for variant in ("counted", "vestigial"):
            sources[variant] = ("ps_6_6", subprocess.check_output([a.emitter, variant], text=True, timeout=15))
        for name, (profile, source) in sources.items():
            hlsl = trial / (name + ".hlsl")
            hlsl.write_text(source)
            blob = trial / (name + ".cso")
            subprocess.run([a.dxc, "-T", profile, "-E", "main", "-O3", "-Fo", blob, hlsl], check=True, timeout=30)
            subprocess.run([a.dxv, blob], check=True, timeout=30)
            shaders[name] = {"hlsl_sha256": sha(hlsl), "dxil_sha256": sha(blob)}
        cases = [(f"{variant}_{triangle}", triangle, variant) for variant in ("counted", "vestigial") for triangle in TRIANGLES]
        (trial / "cases.txt").write_text("".join(f"{name} vertex_{triangle} {variant}\n" for name, triangle, variant in cases))
        exe, status, fields = run_gpu_guest(
            ROOT / "tools/reference/quad-guard/main.cpp", "quad-guard.exe",
            trial, a.work, a.proton, a.prefix, a.provider, a.compiler_dir,
            extra_env={"TUXBOX_NULL_PIPELINES": "0"})
        seen = [0, 0, 0, 0]
        for name, triangle, variant in cases:
            path = trial / (name + ".bin")
            data = path.read_bytes() if path.is_file() else b""
            row = dict(case=name, actual_sha256=hashlib.sha256(data).hexdigest(), actual_bytes=len(data))
            if len(data) != 16 * SIDE * SIDE:
                row.update(matched=False)
            else:
                wrong, classes = judge(variant, pixels_of(data))
                row.update(matched=not wrong, covered_by_missing_quad_pixels=classes, mismatches=len(wrong))
                if wrong:
                    x, y, want, got = wrong[0]
                    row.update(first_mismatch_pixel=[x, y], expected=list(want), actual=list(got))
                if variant == "counted":
                    seen = [total + count for total, count in zip(seen, classes)]
                if triangle == "full" and classes != [SIDE * SIDE, 0, 0, 0]:
                    row.update(matched=False, problem="the covering triangle left pixels out")
            rows.append(row)
        unchanged = fingerprints == {name: sha(getattr(a, name)) for name in fingerprints}
        every_class = all(count > 0 for count in seen)
        report = dict(schema=1, scope="Synthetic pixel guards on a count over the quad; each pixel judged by the per-quad rule "
                                      "from the coverage the same draw read back",
                      passed=status == 0 and fields.get("adapter") == a.adapter.lower() and unchanged
                             and refused and every_class and all(row["matched"] for row in rows),
                      adapter=fields.get("adapter"), guest_exit=status, cases=len(rows), pixels=SIDE*SIDE*len(rows),
                      counted_pixels_by_missing_quad_pixels=seen, every_quad_class_seen=every_class,
                      one_row_refused=refused, one_row_exit=negative.returncode, one_row_error=negative.stderr.strip(),
                      tools_unchanged=unchanged, tools_sha256=fingerprints, guest_sha256=sha(exe), shaders=shaders, rows=rows)
        if fields.get("error"):
            report["error"] = fields["error"]
        with a.output.open("x") as stream:
            json.dump(report, stream, indent=2)
            stream.write("\n")
    print(report["passed"], report["cases"], report["pixels"], "one_row_refused", refused,
          "covered pixels in quads missing 0/1/2/3:", *seen,
          "failures", sum(not row["matched"] for row in rows), report.get("error", ""))
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
