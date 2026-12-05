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
from tools.check_pixel_wave_replay import (CLEAR, REFERENCE, SIDE, VERTEX, WORDS, guest, measured_draws,
                                          packets, replay, run_packets)
from tools.shader_harness import load_config, need

CASES = {
    "buffer": ("near", "far", "bounded"),
    "image": ("near", "far", "bounded"),
    "or": ("near", "far", "bounded"),
    "indexed": ("center", "lower", "upper"),
    "clamped": ("center", "lower", "upper"),
}
PEER = 4 * SIDE + 4


def inputs(kind, case):
    if kind in ("indexed", "clamped"):
        # Move just one peer endpoint by one bit in the same word. The
        # independent candidate index may select bits on either side.
        return [(7 if i == 3 and case == "lower" else 8, 9 if i == 3 and case == "upper" else 8, mask, 0)
                for i, mask in enumerate((0x180, 0x300, 0x380, 0))]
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


def lane_input(kind, records, pixel):
    record = records[row(pixel)]
    if kind in ("indexed", "clamped"):
        return (*record[:2], *records[(pixel + 1) % 3][2:])
    if kind == "image":
        return (32 * (record[0] & 65535), 32 * (record[0] >> 16) + 31, *record[2:])
    return record if kind == "buffer" else (0, 31, *record[2:])


def fold(record, low, high):
    result = 0
    for bit in range(low, high + 1):
        if record[2 + bit // 32] & (1 << (bit % 32)):
            result = (33 * result + bit + 1) & 0xffffffff
    return result


def membership_range(pixels):
    """Replay synthetic candidate ranges in the covered slots of a measured pixel launch."""
    width, count, _, covered = packets(pixels)
    records = inputs("indexed", "lower")
    data = bytearray()
    expected = []
    for base in range(0, len(covered), width):
        slots = [lane_input("indexed", records, lane[0]) if lane is not None else None
                 for lane in covered[base:base + width]]
        low = min(record[0] for record in slots if record is not None)
        high = max(record[1] for record in slots if record is not None)
        for record in slots:
            if record is None:
                # Deliberately invalid contributors to catch inclusion of uncovered lanes.
                data.extend(WORDS.pack(0, (1 << 31) | 63, 0xffffffff, 0xffffffff))
                expected.append((0, 0, 0, 0))
            else:
                data.extend(WORDS.pack(*record))
                expected.append((low, high, fold(record, low, high), fold(record, *record[:2])))
    return width, count, data, expected


def participation_cases():
    # A reversed or neutral interval alone cannot establish that a disabled
    # lane was excluded. The excluded lanes here carry both endpoint extremes
    # and every bit, including bits missing from all contributors.
    cases = {}
    for width in (32, 64):
        packet = bytearray()
        expected = []
        for members in ((), (0,), (width - 1,), (1, width - 1), (15, 16), tuple(range(width))):
            slots = []
            for lane in range(width):
                if lane in members:
                    low = 3 if lane & 1 else 12
                    high = 53 if lane & 1 else 38
                    slots.append((low, high, 1 << (lane % 32), 1 << (31 - lane % 32)))
                else:
                    slots.append((0, 63, 0xffffffff, 0xffffffff))
            low = min((slots[i][0] for i in members), default=0xffffffff)
            high = max((slots[i][1] for i in members), default=0)
            union = [0, 0]
            for i in members:
                union[0] |= slots[i][2]
                union[1] |= slots[i][3]
            for lane, (lo, hi, a, b) in enumerate(slots):
                absent = lane not in members and lane % 3 == 0
                flags = (int(absent) << 31) | (int(lane not in members) << 30)
                # Alternate raw scalar results and a per-lane ordered election.
                raw = lane % 2 == 0
                packet.extend(WORDS.pack(lo, hi | flags | (int(raw) << 29), a, b))
                candidates = (lo, hi, a & union[0], b & union[1])
                values = union if raw else (fold(candidates, low, high), fold(candidates, lo, hi))
                expected.append((0, 0, 0, 0) if absent else (low, high, *values))
        cases[f"participation{width}"] = (width, len(expected) // width, packet, expected)
        # Keep each pixel's input and all four lanes of each quad together.
        # Swap the peer's quad across a wave boundary. Pixel zero stays put.
        for swapped in (False, True):
            pixels = list(range(2 * width))
            if swapped:
                pixels[4:8], pixels[width + 4:width + 8] = pixels[width + 4:width + 8], pixels[4:8]
            peer = width + 4
            data = bytearray()
            expected = []
            for start in (0, width):
                wave = pixels[start:start + width]
                low, high = (7, 9) if peer in wave else (8, 8)
                for pixel in wave:
                    record = (7, 9, 0, 0) if pixel == peer else (8, 8, 0x380, 0)
                    data.extend(WORDS.pack(*record))
                    expected.append((low, high, fold(record, low, high), fold(record, *record[:2])))
            cases[f"swap{width}_{int(swapped)}"] = (width, 2, data, expected)
    return cases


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
    packets = bytearray()
    expected_replay = []
    for first, members in groups.items():
        lanes = [pixels[p][0] & 255 for p in members]
        if first != members[lanes.index(min(lanes))] or len(set(lanes)) != len(lanes):
            raise ValueError(f"inconsistent wave membership for first pixel {first}")
        inputs_by_pixel = {p: lane_input(kind, records, p) for p in members}
        low = min(r[0] for r in inputs_by_pixel.values())
        high = max(r[1] for r in inputs_by_pixel.values())
        slots = [(0, (1 << 31) | 63, 0xffffffff, 0xffffffff)] * width
        wanted = [None] * width
        for lane, p in zip(lanes, members, strict=True):
            record = inputs_by_pixel[p]
            local = fold(record, *record[:2])
            expected = (local if kind == "clamped" else fold(record, low, high), local)
            if pixels[p][2:] != expected:
                raise ValueError(f"{kind} {case} pixel {p} expected {expected}, got {pixels[p][2:]}")
            different += expected[0] != expected[1]
            if width == 64:
                half = [inputs_by_pixel[q] for q in members if (pixels[p][0] & 32) == (pixels[q][0] & 32)]
                half_value = local if kind == "clamped" else fold(record, min(v[0] for v in half), max(v[1] for v in half))
                split += expected[0] != half_value
            slots[lane] = record
            wanted[lane] = (low, high, *pixels[p][2:])
        packets.extend(b"".join(WORDS.pack(*slot) for slot in slots))
        expected_replay.extend(wanted)
    return different, split, (width, len(groups), packets, expected_replay)


def run(trial, adapter, config, provider):
    vs = trial / "vertex.hlsl"
    vs.write_text(VERTEX)
    subprocess.run([config["dxc"], "-T", "vs_6_6", "-D", "SCALE=3", vs, "-Fo", trial / "vertex.cso"], check=True)
    for kind, cases in CASES.items():
        shader = trial / f"{kind}.cso"
        subprocess.run([config["dxc"], "-T", "ps_6_6", "-D", "FORMAT_" + kind.upper(),
                        REFERENCE / "pixel-wave/range_election.hlsl", "-Fo", shader], check=True)
        for case in cases:
            name = f"wave_range_{kind}_{case}"
            (trial / (name + ".input")).write_bytes(b"".join(WORDS.pack(*r) for r in inputs(kind, case)))
            (trial / (name + ".cso")).write_bytes(shader.read_bytes())
    guest(REFERENCE / "straight-pixel-quads/main.cpp", trial, adapter, config, provider)
    counts = {}
    captures = {}
    for kind, cases in CASES.items():
        for mode in ("full", "clipped"):
            draws = {}
            for case in cases:
                path = trial / f"wave_range_{kind}_{case}_{mode}.bin"
                pixels = list(WORDS.iter_unpack(path.read_bytes()))
                differences, split, packet = verify(pixels, kind, case, mode == "clipped")
                if (differences > 0) != (kind not in ("or", "clamped") and case in ("far", "lower", "upper")):
                    raise ValueError(f"{path.name} had {differences} lane-local differences")
                draws[case] = pixels
                key = f"{kind}_{case}_{mode}"
                counts[key] = dict(width=packet[0], local_differences=differences, split_differences=split)
                if kind != "clamped":
                    captures[key] = packet
            baseline, variants = ("center", ("lower", "upper")) if "center" in draws else ("near", ("far",))
            for variant in variants:
                paired = zip(draws[baseline], draws[variant], strict=True)
                changed = sum(a[2] != b[2] for p, (a, b) in enumerate(paired) if p != PEER)
                if (changed > 0) != (kind not in ("or", "clamped")):
                    raise ValueError(f"{kind} {variant} {mode} had {changed} observers react to the peer header")
                counts[f"{kind}_{variant}_{mode}"]["observers_changed"] = changed
    return counts, captures


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--provider", type=Path, default=ROOT / "build/lanes/d3d12_xs.dll")
    p.add_argument("--scarlett-replay", nargs=2, type=Path, metavar=("WAVE32", "WAVE64"),
                   help="also replay with TuxBox translations of the two Scarlett compute objects")
    p.add_argument("--xshader", type=Path, help="direct emitter to use with --scarlett-replay")
    p.add_argument("--membership", type=Path,
                   help="also replay synthetic candidate ranges in the slots recorded by the pixel-wave probe")
    args = p.parse_args()
    if bool(args.scarlett_replay) != bool(args.xshader):
        p.error("--scarlett-replay and --xshader must be supplied together")
    config = load_config(args.config)
    need(config, "dxc", "adapters", "windows_dxc", "proton")
    results = []
    captures = participation_cases()
    if args.membership:
        archive = json.loads(args.membership.read_text())
        for name, pixels in measured_draws(archive):
            captures["membership_" + name] = membership_range(pixels)
    for index, adapter in enumerate(config["adapters"]):
        work = args.work.resolve() / adapter["name"]
        work.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=work) as trial:
            counts, device_cases = run(Path(trial), adapter, config, args.provider)
        captures.update({f"capture{index}_{key}": value for key, value in device_cases.items()})
        results.append(dict(adapter=adapter["id"], draws=counts))
        print(adapter["name"], {k: v for k, v in counts.items() if k.endswith("far_full")}, flush=True)
    widths = {draw["width"] for result in results for draw in result["draws"].values()}
    if widths != {32, 64}:
        raise ValueError(f"expected both wave widths, measured {widths}")
    if not any(draw["split_differences"] for result in results for draw in result["draws"].values()):
        raise ValueError("no pixel distinguished a 64-lane wave from two 32-lane groups")
    translated = {}
    for width, obj in zip((32, 64), args.scarlett_replay or ()):
        dxil = args.work / f"range{width}.dxil"
        signed = dxil.with_suffix(".cso")
        subprocess.run([args.xshader, obj, "--wave32-host", "--dxil-out", dxil], check=True)
        subprocess.run([Path(config["dxc"]).with_name("dxv"), dxil, "-o", signed], check=True)
        translated[width] = signed.read_bytes()
    for adapter, result in zip(config["adapters"], results, strict=True):
        with TemporaryDirectory(dir=args.work / adapter["name"]) as temp:
            result["replayed_pixels"] = replay(Path(temp).resolve(), adapter, config, args.provider, captures,
                                               REFERENCE / "pixel-wave/range_replay.hlsl")
        print(f"{adapter['name']} reproduced {result['replayed_pixels']} capture and mask-control results", flush=True)
        if translated:
            with TemporaryDirectory(dir=args.work / adapter["name"]) as temp:
                trial = Path(temp).resolve()
                for width, binary in translated.items():
                    (trial / f"wave{width}.cso").write_bytes(binary)
                result["translated_replayed_pixels"] = run_packets(trial, adapter, config, args.provider, captures)
            print(f"{adapter['name']} verified {result['translated_replayed_pixels']} translated capture and mask-control results", flush=True)
    (args.work / "results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
