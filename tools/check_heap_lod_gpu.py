#!/usr/bin/env python3
"""Check level-of-detail queries of heap textures in pixel shaders on the GPU.

A synthetic console pixel program takes a 64x64 texture with seven mips from
the resource heap, scales the pixel position into its coordinates and exports
what `image_get_lod` returns: the clamped level and the unclamped one. It is
drawn for a 2D view (the control: this was translated before) and for a 2D-array
view, at scales that put the level below the chain, on whole levels, between
levels and past the last mip, and with different scales in u and v.

The reference is the isotropic level Direct3D defines: with u = x * su and
v = y * sv, one pixel step in x moves su * 64 texels and one in y moves sv * 64,
so the unclamped level is log2(max(su, sv) * 64), and the clamped level is that
held between 0 and 6.

Cards compute the level in fixed point and differ in how many fraction bits
they keep, so a result may differ from the reference by `TOLERANCE` of a level.
That figure is this check's choice, not a measured property of either card: the
report gives the largest difference seen, per quantity, so each card's real
precision is on record.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.frosty_gpu_guest import run_gpu_guest

SIDE, SIZE, LAST_MIP = 16, 64, 6
TOLERANCE = 1 / 16
# Levels the u and v scales ask for.
LEVELS = ((-1.0, -1.0), (0.0, 0.0), (0.5, 0.5), (1.3, 1.3), (2.75, 2.75), (5.0, 5.0), (6.0, 6.0), (8.0, 8.0),
          (3.0, 1.0), (1.0, 4.4))
VIEWS = {"2d": 0, "array": 1}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scale(level):
    """The coordinate change per pixel that moves 2**level texels."""
    return struct.unpack("<f", struct.pack("<f", 2.0 ** level / SIZE))[0]


def reference(u_level, v_level):
    """The (clamped, unclamped) level for the scales the two levels give, as the program's floats see them."""
    unclamped = math.log2(max(scale(u_level), scale(v_level)) * SIZE)
    return min(max(unclamped, 0.0), float(LAST_MIP)), unclamped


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
    rows, shaders, cases = [], {}, []
    with TemporaryDirectory(dir=a.work) as tmp:
        trial = Path(tmp)
        sources = {"vertex": ("vs_6_0", "float4 main(uint id:SV_VertexID):SV_Position { return float4(id==2?3:-1,id==1?3:-1,0.5,1); }")}
        for view in VIEWS:
            for index, (u_level, v_level) in enumerate(LEVELS):
                name = f"{view}_{index}"
                emitted = subprocess.check_output([a.emitter, view, repr(scale(u_level)), repr(scale(v_level))],
                                                  text=True, timeout=15)
                sources[name] = ("ps_6_6", emitted)
                cases.append((name, view, u_level, v_level))
        for name, (profile, source) in sources.items():
            hlsl = trial / (name + ".hlsl")
            hlsl.write_text(source)
            blob = trial / (name + ".cso")
            subprocess.run([a.dxc, "-T", profile, "-E", "main", "-O3", "-Fo", blob, hlsl], check=True, timeout=30)
            subprocess.run([a.dxv, blob], check=True, timeout=30)
            shaders[name] = sha(blob)
        (trial / "cases.txt").write_text("".join(f"{name} {name} {VIEWS[view]}\n" for name, view, _, _ in cases))
        exe, status, fields = run_gpu_guest(
            ROOT / "tools/reference/heap-lod/main.cpp", "heap-lod.exe",
            trial, a.work, a.proton, a.prefix, a.provider, a.compiler_dir,
            extra_env={"TUXBOX_NULL_PIPELINES": "0"})
        worst = {"clamped": 0.0, "unclamped": 0.0}
        for name, view, u_level, v_level in cases:
            want = reference(u_level, v_level)
            path = trial / (name + ".bin")
            data = path.read_bytes() if path.is_file() else b""
            row = dict(case=name, view=view, levels=[u_level, v_level], expected=list(want), actual_bytes=len(data))
            if len(data) != 16 * SIDE * SIDE:
                row.update(matched=False)
            else:
                pixels = [struct.unpack_from("<4f", data, 16 * i) for i in range(SIDE * SIDE)]
                errors = {"clamped": max(abs(p[0] - want[0]) for p in pixels),
                          "unclamped": max(abs(p[1] - want[1]) for p in pixels)}
                # NaN compares false with everything, so it fails the test below.
                ok = all(error <= TOLERANCE for error in errors.values())
                row.update(matched=ok, largest_difference=errors, first_pixel=list(pixels[0][:2]),
                           distinct_results=len({p[:2] for p in pixels}))
                for key, error in errors.items():
                    if not math.isnan(error):
                        worst[key] = max(worst[key], error)
            rows.append(row)
        unchanged = fingerprints == {name: sha(getattr(a, name)) for name in fingerprints}
        report = dict(schema=1, scope="Synthetic pixel level-of-detail queries of heap 2D and 2D-array views; the texels are "
                                      "never read; reference is the isotropic level of the scaled coordinates",
                      passed=status == 0 and fields.get("adapter") == a.adapter.lower() and unchanged
                             and all(row["matched"] for row in rows),
                      adapter=fields.get("adapter"), guest_exit=status, cases=len(rows), pixels=SIDE*SIDE*len(rows),
                      tolerance=TOLERANCE, largest_difference=worst,
                      tools_unchanged=unchanged, tools_sha256=fingerprints, guest_sha256=sha(exe), shaders=shaders, rows=rows)
        if fields.get("error"):
            report["error"] = fields["error"]
        with a.output.open("x") as stream:
            json.dump(report, stream, indent=2)
            stream.write("\n")
    print(report["passed"], report["cases"], report["pixels"], "largest difference clamped", round(worst["clamped"], 5),
          "unclamped", round(worst["unclamped"], 5), "failures", sum(not row["matched"] for row in rows),
          report.get("error", ""))
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
