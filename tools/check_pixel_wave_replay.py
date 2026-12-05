#!/usr/bin/env python3
"""Capture synthetic raster wave membership and replay the VCC branch across adapters.

The launch records come from six synthetic draws per adapter. Save them with
--save-capture to replay on a different machine with --load-capture. Every
readback contains four uint32s per pixel: wave width, first covered pixel ID,
lane index, and the vote and color in bits 1 and 0.
"""
import argparse
from collections import defaultdict
from itertools import product
import json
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

REFERENCE = ROOT / "tools/reference"
SIDE = 16
CLEAR = (17, 29, 43, 71)
SHADERS = ("wave_replay_full", "wave_replay_edge", "wave_replay_split")
DRAWS = tuple(f"{name}_{mode}" for name, mode in product(SHADERS, ("full", "clipped")))
WORDS = struct.Struct("<4I")
VERTEX = """float4 main(uint id : SV_VertexID) : SV_Position {
    return float4(id == 1 ? SCALE : -1, id == 2 ? -SCALE : 1, 0, 1);
}
"""
SPLIT_VERTEX = """float4 main(uint id : SV_VertexID) : SV_Position {
    float2 positions[6] = {float2(-1,1), float2(1,1), float2(-1,-1),
                           float2(-1,-1), float2(1,1), float2(1,-1)};
    return float4(positions[id], 0, 1);
}
"""


def guest(source, trial, adapter, config, provider):
    with patch.dict(os.environ, adapter.get("env", {})):
        _, status, fields = run_gpu_guest(source, "pixel-wave.exe", trial, trial.parent,
                                          Path(config["proton"]), Path(adapter["prefix"]), provider,
                                          Path(config["windows_dxc"]))
    if status or fields.get("adapter") != adapter["id"].lower():
        raise RuntimeError(f"expected {adapter['id']}, got {status} {fields}")
    return fields


def validate_draw(name, pixels):
    """Check the exact single-sample footprint before using a recorded draw."""
    if len(pixels) != SIDE * SIDE:
        raise ValueError(f"{name}: incomplete pixel readback")
    for pixel, record in enumerate(pixels):
        x, y = pixel % SIDE, pixel // SIDE
        in_triangle = "_edge_" not in name or x + y < SIDE - 1
        in_scissor = not name.endswith("_clipped") or (3 <= x < 11 and 3 <= y < 11)
        if (tuple(record) != CLEAR) != (in_triangle and in_scissor):
            raise ValueError(f"{name}: unexpected coverage at pixel {pixel}")


def measured_draws(archive):
    if archive["format"] not in ("pixel-wave-vcc-v1", "pixel-wave-vcc-helpers-v1"):
        raise ValueError("unknown raster wave capture format")
    if not archive["devices"]:
        raise ValueError("empty raster wave capture")
    for i, device in enumerate(archive["devices"]):
        for name in DRAWS:
            pixels = list(map(tuple, device["draws"][name]))
            validate_draw(name, pixels)
            yield f"capture{i}_{name}", pixels


def packets(pixels, helpers_only=False):
    """Recover each covered lane and its three companions in their measured wave slots."""
    groups = defaultdict(dict)
    widths = set()
    if len(pixels) != SIDE * SIDE:
        raise ValueError("incomplete pixel readback")
    for pixel, record in enumerate(pixels):
        if record == CLEAR:
            continue
        width, first, lane, _ = record
        widths.add(width)
        if (width not in (32, 64) or not 0 <= lane < width or not 0 <= first < len(pixels)
                or pixels[first][:2] != (width, first) or lane < pixels[first][2]):
            raise ValueError("invalid wave header")
        x, y = pixel % SIDE, pixel // SIDE
        if lane % 4 != x % 2 + 2 * (y % 2):
            raise ValueError("unexpected pixel quad lane order")
        for q in range(4):
            neighbor = (y & ~1) * SIDE + (x & ~1) + (q // 2) * SIDE + q % 2
            if groups[first].setdefault((lane & ~3) + q, neighbor) != neighbor:
                raise ValueError("two different pixels occupied the same guest lane")
    if len(widths) != 1:
        raise ValueError(f"expected a single observed wave width, got {widths}")
    width = widths.pop()
    data, expected = bytearray(), []
    for first, lanes in sorted(groups.items()):
        for lane in range(width):
            pixel = lanes.get(lane)
            if pixel is None:
                data.extend(WORDS.pack(0, 0, 0, 0))
                expected.append(None)
                continue
            record = pixels[pixel]
            # The adjacent primitive may cover a helper's screen position.
            visible = record[:3] == (width, first, lane)
            flag = int(not visible or (not helpers_only and pixel == 0))
            bits = 0xbf800000 if (pixel % SIDE ^ pixel // SIDE) & 1 else 0x3f800000
            data.extend(WORDS.pack(flag, bits, pixel, visible))
            expected.append((pixel, 1, record[3] & 1, record[3] >> 1) if visible else None)
    if sum(value is not None for value in expected) != sum(record != CLEAR for record in pixels):
        raise ValueError("lost a covered raster invocation")
    return width, len(groups), data, expected


def capture(trial, adapter, config, provider, helpers_only=False, retire=False, *, discard=False):
    vs = trial / "vertex.hlsl"
    vs.write_text(VERTEX)
    for name, scale in (("vertex", 3), ("wide_vertex", 1)):
        subprocess.run([config["dxc"], "-T", "vs_6_6", "-D", f"SCALE={scale}", vs,
                        "-Fo", trial / (name + ".cso")], check=True)
    vs.write_text(SPLIT_VERTEX)
    subprocess.run([config["dxc"], "-T", "vs_6_6", vs, "-Fo", trial / "wave_split_vertex.cso"], check=True)
    modes = [flag for flag, on in (("DISCARD_MASKS", discard), ("RETIRED_MASKS", retire),
                                    ("HELPERS_ONLY", helpers_only)) if on]
    if len(modes) > 1:
        raise ValueError("choose one pixel capture mode")
    defines = ["-D", modes[0]] if modes else []
    for name in SHADERS:
        subprocess.run([config["dxc"], "-T", "ps_6_6", *defines, REFERENCE / "pixel-wave/branch_capture.hlsl",
                        "-Fo", trial / (name + ".cso")], check=True)
    guest(REFERENCE / "straight-pixel-quads/main.cpp", trial, adapter, config, provider)
    return {name: list(WORDS.iter_unpack((trial / (name + ".bin")).read_bytes())) for name in DRAWS}


def split_wave_differences(cases):
    """Pixels that would select the wrong color if a guest wave64 voted in two halves."""
    differences = 0
    for width, _, data, expected in cases.values():
        if width != 64:
            continue
        lanes = list(WORDS.iter_unpack(data))
        for base in range(0, len(lanes), 32):
            vote = any(record[0] for record in lanes[base:base + 32])
            for (_, bits, _, _), wanted in zip(lanes[base:base + 32], expected[base:base + 32], strict=True):
                # Alternating signs sum to zero in every complete fragment quad.
                if wanted is not None and (vote and bits == 0x3f800000) != wanted[2]:
                    differences += 1
    return differences


def replay(trial, adapter, config, provider, cases, shader=REFERENCE / "pixel-wave/branch_replay.hlsl", *, retired=False):
    for width in {case[0] for case in cases.values()}:
        subprocess.run([config["dxc"], "-T", "cs_6_6", "-D", f"GUEST_WIDTH={width}",
                        *(["-D", "RETIRED_MASKS"] if retired else []), shader, "-Fo", trial / f"wave{width}.cso"], check=True)
    return run_packets(trial, adapter, config, provider, cases)


def run_packets(trial, adapter, config, provider, cases):
    """Dispatch the wave32/64 binaries in trial and compare all participating lanes."""
    with (trial / "cases.txt").open("w") as manifest:
        for name, (width, groups, data, expected) in cases.items():
            (trial / (name + ".input")).write_bytes(data)
            manifest.write(f"{name} wave{width} {name}.input {groups} {len(expected)}\n")
    fields = guest(REFERENCE / "independent-shaders/wave_pairs.cpp", trial, adapter, config, provider)
    checked = 0
    for name, (_, _, _, expected) in cases.items():
        if name + "_pipeline" in fields:
            raise RuntimeError(f"{adapter['name']} could not create {name} pipeline ({fields[name + '_pipeline']})")
        actual = (trial / (name + ".bin")).read_bytes()
        for lane, (record, wanted) in enumerate(zip(WORDS.iter_unpack(actual), expected, strict=True)):
            if wanted is not None:
                if record != wanted:
                    raise ValueError(f"{name} lane {lane}: expected {wanted}, got {record}")
                checked += 1
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--provider", type=Path, default=ROOT / "build/lanes/d3d12_xs.dll")
    parser.add_argument("--helpers-only", action="store_true", help="mark only raster helpers in new captures")
    parser.add_argument("--scarlett-replay", nargs=2, type=Path, metavar=("WAVE32", "WAVE64"),
                        help="also translate and run two Scarlett builds of branch_replay.hlsl")
    parser.add_argument("--xshader", type=Path, help="direct emitter to use with --scarlett-replay")
    archive = parser.add_mutually_exclusive_group()
    archive.add_argument("--save-capture", type=Path, help="write the six native readbacks per reference adapter")
    archive.add_argument("--load-capture", type=Path, help="use recorded launches from the reference adapters")
    args = parser.parse_args()
    if bool(args.scarlett_replay) != bool(args.xshader):
        parser.error("--scarlett-replay and --xshader must be supplied together")
    if args.load_capture and args.helpers_only:
        parser.error("--load-capture uses the capture's recorded predicate")
    config = load_config(args.config)
    need(config, "adapters", "dxc", "proton", "windows_dxc")
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    if args.load_capture:
        native = json.loads(args.load_capture.read_text())
    else:
        native = {"format": "pixel-wave-vcc-helpers-v1" if args.helpers_only else "pixel-wave-vcc-v1", "devices": []}
        for adapter in config["adapters"]:
            with TemporaryDirectory(dir=work) as temp:
                captured = capture(Path(temp), adapter, config, args.provider, args.helpers_only)
            native["devices"].append({"adapter": adapter["id"], "draws": captured})
        if args.save_capture:
            args.save_capture.write_text(json.dumps(native) + "\n")
    helpers_only = native["format"] == "pixel-wave-vcc-helpers-v1"
    cases = {name: packets(pixels, helpers_only) for name, pixels in measured_draws(native)}
    widths = sorted({case[0] for case in cases.values()})
    if widths != [32, 64]:
        raise ValueError(f"the cross-width check requires captures of both widths, observed {widths}")
    differences = split_wave_differences(cases)
    if differences == 0:
        raise ValueError("no covered pixel distinguished a guest wave64 vote from two wave32 votes")
    print(f"Splitting the reference wave64 ballots changed {differences} covered pixels")
    binaries = {}
    for width, obj in zip((32, 64), args.scarlett_replay or ()):
        dxil = work / f"branch{width}.dxil"
        signed = dxil.with_suffix(".cso")
        subprocess.run([args.xshader, obj, "--wave32-host", "--dxil-out", dxil], check=True)
        subprocess.run([Path(config["dxc"]).with_name("dxv"), dxil, "-o", signed], check=True)
        binaries[width] = signed.read_bytes()
    for adapter in config["adapters"]:
        with TemporaryDirectory(dir=work) as temp:
            checked = replay(Path(temp), adapter, config, args.provider, cases)
        print(f"{adapter['id']} reproduced {len(cases)} draws and {checked} covered pixels from wave32 and wave64")
        if binaries:
            with TemporaryDirectory(dir=work) as temp:
                trial = Path(temp)
                for width, binary in binaries.items():
                    (trial / f"wave{width}.cso").write_bytes(binary)
                checked = run_packets(trial, adapter, config, args.provider, cases)
            print(f"{adapter['name']} reproduced {checked} covered pixels with translated Scarlett VCC replay")


if __name__ == "__main__":
    main()
