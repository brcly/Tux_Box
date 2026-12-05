#!/usr/bin/env python3
"""Test when a pixel can replace wave-wide candidate enumeration with its own range."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.check_pixel_wave_replay import CLEAR, REFERENCE, SIDE, VERTEX, WORDS, guest
from tools.shader_harness import load_config, need

FORMATS = ("buffer", "image", "or")
CASES = ("near", "far", "bounded")
PEER = 4 * SIDE + 4


def inputs(kind, case):
    # Three observer records and one peer. Only the peer header changes near -> far.
    records = []
    for i, (word0, word1) in enumerate(((1, 1), (5, 3), (0, 2), (3, 1))):
        bound = int(i == 3 and case != "near")
        if kind == "buffer":
            bound *= 32
        if case == "bounded":
            if i == 3:
                word0 = 0
            else:
                word1 = 0
                if kind == "buffer":
                    word0 &= 1
        header = bound | bound << 16 if kind == "image" else bound
        records.append((header, bound, word0, word1))
    return records


def row(pixel):
    return 3 if pixel == PEER else pixel % 3


def interval(kind, record):
    if kind == "buffer":
        return record[:2]
    if kind == "image":
        return 32 * (record[0] & 65535), 32 * (record[0] >> 16) + 31
    return 0, 31


def fold(record, low, high):
    result = 0
    for bit in range(low, high + 1):
        if record[2 + bit // 32] & (1 << (bit % 32)):
            result = (33 * result + bit + 1) & 0xffffffff
    return result


def verify(pixels, kind, case, clipped):
    records = inputs(kind, case)
    groups = defaultdict(list)
    widths = set()
    if len(pixels) != SIDE * SIDE:
        raise ValueError("incomplete pixel readback")
    for pixel, (header, first, wave, local) in enumerate(pixels):
        covered = not clipped or (3 <= pixel % SIDE < 11 and 3 <= pixel // SIDE < 11)
        if not covered:
            if (header, first, wave, local) != CLEAR:
                raise ValueError(f"{kind} {case} wrote outside the scissor at {pixel}")
            continue
        width, lane = header >> 8, header & 255
        if width not in (32, 64) or lane >= width or first >= len(pixels):
            raise ValueError(f"invalid wave record at {pixel}")
        widths.add(width)
        groups[first].append(pixel)
    if len(widths) != 1:
        raise ValueError(f"expected one wave width per draw, observed {widths}")
    width = widths.pop()
    different = split = 0
    for first, members in groups.items():
        lanes = [pixels[p][0] & 255 for p in members]
        if first != members[lanes.index(min(lanes))] or len(set(lanes)) != len(lanes):
            raise ValueError(f"inconsistent wave membership for first pixel {first}")
        bounds = {p: interval(kind, records[row(p)]) for p in members}
        low = min(lo for lo, _ in bounds.values())
        high = max(hi for _, hi in bounds.values())
        for p in members:
            record = records[row(p)]
            expected = fold(record, low, high), fold(record, *bounds[p])
            if pixels[p][2:] != expected:
                raise ValueError(f"{kind} {case} pixel {p} expected {expected}, got {pixels[p][2:]}")
            different += expected[0] != expected[1]
            if width == 64:
                half = [bounds[q] for q in members if (pixels[p][0] & 32) == (pixels[q][0] & 32)]
                split += expected[0] != fold(record, min(v[0] for v in half), max(v[1] for v in half))
    return width, different, split


def run(trial, adapter, config, provider):
    vs = trial / "vertex.hlsl"
    vs.write_text(VERTEX)
    subprocess.run([config["dxc"], "-T", "vs_6_6", "-D", "SCALE=3", vs, "-Fo", trial / "vertex.cso"], check=True)
    for kind in FORMATS:
        shader = trial / f"{kind}.cso"
        subprocess.run([config["dxc"], "-T", "ps_6_6", "-D", "FORMAT_" + kind.upper(),
                        REFERENCE / "pixel-wave/range_election.hlsl", "-Fo", shader], check=True)
        for case in CASES:
            name = f"wave_range_{kind}_{case}"
            (trial / (name + ".input")).write_bytes(b"".join(WORDS.pack(*r) for r in inputs(kind, case)))
            (trial / (name + ".cso")).write_bytes(shader.read_bytes())
    guest(REFERENCE / "straight-pixel-quads/main.cpp", trial, adapter, config, provider)
    counts = {}
    for kind in FORMATS:
        for mode in ("full", "clipped"):
            draws = {}
            for case in CASES:
                path = trial / f"wave_range_{kind}_{case}_{mode}.bin"
                pixels = list(WORDS.iter_unpack(path.read_bytes()))
                width, differences, split = verify(pixels, kind, case, mode == "clipped")
                if (differences > 0) != (kind != "or" and case == "far"):
                    raise ValueError(f"{path.name} had {differences} lane-local differences")
                draws[case] = pixels
                counts[f"{kind}_{case}_{mode}"] = dict(width=width, local_differences=differences, split_differences=split)
            paired = zip(draws["near"], draws["far"], strict=True)
            changed = sum(a[2] != b[2] for p, (a, b) in enumerate(paired) if p != PEER)
            if (changed > 0) != (kind != "or"):
                raise ValueError(f"{kind} {mode} had {changed} observers react to the peer header")
            counts[f"{kind}_far_{mode}"]["observers_changed"] = changed
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--provider", type=Path, default=ROOT / "build/lanes/d3d12_xs.dll")
    args = p.parse_args()
    config = load_config(args.config)
    need(config, "dxc", "adapters", "windows_dxc", "proton")
    results = []
    for adapter in config["adapters"]:
        work = args.work.resolve() / adapter["name"]
        work.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=work) as trial:
            counts = run(Path(trial), adapter, config, args.provider)
        results.append(dict(adapter=adapter["id"], draws=counts))
        print(adapter["name"], {k: v for k, v in counts.items() if k.endswith("far_full")}, flush=True)
    widths = {draw["width"] for result in results for draw in result["draws"].values()}
    if widths != {32, 64}:
        raise ValueError(f"expected both wave widths, measured {widths}")
    if not any(draw["split_differences"] for result in results for draw in result["draws"].values()):
        raise ValueError("no pixel distinguished a 64-lane wave from two 32-lane groups")
    (args.work / "results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
