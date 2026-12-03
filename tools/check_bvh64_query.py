#!/usr/bin/env python3
"""Run a translated BVH64 walk against one triangle and compare CommittedRayT.

The ray starts at (0.25, 0.25, -1) and points along +Z. The triangle is the
front face covering that point at z = 0, so the hit distance is 1. The
instance mask is 1, which is the mask the walk traces with.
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

HIT = struct.pack("<I", struct.unpack("<I", struct.pack("<f", 1.0))[0])
WORDS = 16


def instrument(hlsl):
    initial = "    v0 = gtid.x; v1 = gtid.y; v2 = gtid.z;"
    if hlsl.count(initial) != 1 or "tbScarlettScene1" not in hlsl or "CommittedRayT" not in hlsl:
        raise ValueError("unexpected BVH walk")
    ray = ("    v0 = gtid.x;\n"
           "    v1 = asuint(0.25f); v2 = asuint(0.25f); v3 = asuint(-1.0f);\n"
           "    v4 = 0u; v5 = 0u; v6 = asuint(1.0f);")
    return hlsl.replace(initial, ray)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("hlsl", "provider", "proton", "prefix", "compiler-dir", "dxc", "dxv", "work", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--adapter", required=True)
    args = parser.parse_args(argv)
    if args.work.exists() or args.output.exists():
        parser.error("fresh work/output required")
    args.work.mkdir(parents=True)
    source = instrument(args.hlsl.read_text())
    with TemporaryDirectory(dir=args.work) as tmp:
        trial = Path(tmp)
        hlsl = trial / "query.hlsl"
        hlsl.write_text(source)
        blob = trial / "query.cso"
        subprocess.run([args.dxc, "-T", "cs_6_5", "-E", "main", "-Fo", blob, hlsl], check=True, timeout=30)
        subprocess.run([args.dxv, blob], check=True, timeout=30)
        exe, status, fields = run_gpu_guest(
            ROOT / "tools/reference/ray-query/guest.cpp", "bvh64-query.exe", trial, args.work,
            args.proton, args.prefix, args.provider, args.compiler_dir,
            extra_env={"TUXBOX_NULL_PIPELINES": "0"})
        data = (trial / "query.bin").read_bytes() if (trial / "query.bin").is_file() else b""
        seed = b"".join(struct.pack("<I", 0x76540000 + i) for i in range(1, WORDS))
        matched = len(data) == WORDS * 4 and data[:4] == HIT and data[4:] == seed
        report = dict(
            schema=1, scope="Translated BVH64 closest-hit walk against one front-facing triangle",
            passed=status == 0 and fields.get("adapter") == args.adapter and matched,
            adapter=fields.get("adapter"), guest_exit=status, cases=1, compared_words=WORDS,
            hit_bits=HIT.hex(), actual=data[:4].hex() if data else "",
            dxc_sha256=digest(args.dxc), dxv_sha256=digest(args.dxv),
            provider_sha256=digest(args.provider), guest_sha256=digest(exe), shader_sha256=digest(blob))
        if fields.get("error"):
            report["error"] = fields["error"]
        with args.output.open("x") as stream:
            json.dump(report, stream, indent=2)
            stream.write("\n")
    print(report["passed"], "hit", report["actual"] or "missing", "words", WORDS)
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
