#!/usr/bin/env python3
"""Compare a Scarlett-compiled pixel shader with desktop DXC on full and clipped draws.

Supply synthetic HLSL and the Xbox objects compiled from that entry point.
The draw provides SV_Position, an empty root signature and one uint4 target.
For example, compile with Scarlett dxc -T ps_6_0 -E main -Fo probe.dxbc probe.hlsl,
then run this tool with probe.hlsl probe.dxbc --config FILE --xshader FILE.
"""
import argparse
import os
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.frosty_gpu_guest import run_gpu_guest
from tools.shader_harness import load_config, need


def compare(source, entry, obj, config, adapter, emitter, provider, work):
    dxc = Path(config["dxc"]).resolve()
    trial = work / "inputs"
    trial.mkdir()
    vertex = trial / "vertex.hlsl"
    vertex.write_text("float4 main(uint id:SV_VertexID):SV_Position{"
                      "return float4(id==1?3:-1,id==2?-3:1,0,1);}")
    subprocess.run([dxc, "-T", "vs_6_6", vertex, "-Fo", trial / "vertex.cso"], check=True)
    subprocess.run([dxc, "-T", "ps_6_6", "-E", entry, source, "-Fo", trial / "copy.cso"], check=True)
    translated = trial / "translated.dxil"
    subprocess.run([emitter, obj, "--dxil-out", translated], check=True)
    subprocess.run([dxc.with_name("dxv"), translated, "-o", trial / "inplace.cso"], check=True)
    with patch.dict(os.environ, adapter.get("env", {})):
        _, status, fields = run_gpu_guest(ROOT / "tools/reference/straight-pixel-quads/main.cpp", "compare.exe",
                                          trial, work, Path(config["proton"]), Path(adapter["prefix"]), provider,
                                          Path(config["windows_dxc"]))
    if status or fields.get("adapter") != adapter["id"].lower():
        raise RuntimeError(f"expected {adapter['id']}, guest returned {status} with {fields}")
    for draw in ("full", "clipped"):
        reference = (trial / f"copy_{draw}.bin").read_bytes()
        actual = (trial / f"inplace_{draw}.bin").read_bytes()
        if len(reference) != 16 * 16 * 16 or len(actual) != len(reference):
            raise ValueError(f"{obj.name} {draw} has an incomplete readback")
        for index, (expected, received) in enumerate(zip(struct.iter_unpack("<4I", reference),
                                                          struct.iter_unpack("<4I", actual))):
            if expected != received:
                raise ValueError(f"{adapter['name']} {obj.name} {draw} pixel ({index % 16},{index // 16}) "
                                 f"expected {expected}, received {received}")
    print(f"{adapter['name']} {obj.name} matched DXC on full and clipped draws", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("objects", nargs="+", type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--xshader", required=True, type=Path)
    parser.add_argument("--entry", default="main")
    parser.add_argument("--adapter", help="configured adapter name (defaults to all)")
    parser.add_argument("--provider", type=Path, default=ROOT / "build/lanes/d3d12_xs.dll")
    args = parser.parse_args()
    config = load_config(args.config)
    need(config, "dxc", "proton", "windows_dxc", "adapters")
    adapters = [a for a in config["adapters"] if args.adapter is None or a["name"] == args.adapter]
    if not adapters:
        parser.error("no matching adapter in config")
    for adapter in adapters:
        for obj in args.objects:
            with TemporaryDirectory(prefix="scarlett-pixel-") as work:
                compare(args.source.resolve(), args.entry, obj.resolve(), config, adapter, args.xshader.resolve(),
                        args.provider.resolve(), Path(work))


if __name__ == "__main__":
    main()
