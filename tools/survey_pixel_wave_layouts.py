#!/usr/bin/env python3
"""Test coordinate-based wave layouts against synthetic rasterizer readbacks.

Read a --save-capture archive from check_pixel_wave_replay.py. Fixed partitions
allow waves to underfill. Compact scans skip absent quads and fill consecutive
wave slots in the resulting order. Both tests compare wave membership only.
"""
import argparse
from collections import defaultdict
from itertools import permutations
import json
from pathlib import Path

# The capture uses a 16x16 viewport. A quad coordinate has three X and three Y bits.
BITS = 6
QUADS = 1 << BITS
# Use single-primitive draws so a screen quad has one set of invocations.
DRAWS = ("wave_replay_full_full", "wave_replay_full_clipped",
         "wave_replay_edge_full", "wave_replay_edge_clipped")
CLEAR = (17, 29, 43, 71)


def observed(pixels):
    if len(pixels) != 256:
        raise ValueError("expected a 16x16 pixel readback")
    groups = defaultdict(set)
    widths = set()
    for pixel, record in enumerate(pixels):
        if tuple(record) == CLEAR:
            continue
        width, first, lane, _ = record
        if width not in (32, 64) or not 0 <= first < 256 or not 0 <= lane < width:
            raise ValueError("invalid wave header")
        widths.add(width)
        x, y = pixel % 16, pixel // 16
        groups[first].add((x // 2) | ((y // 2) << 3))
    if len(widths) != 1:
        raise ValueError("expected one wave width per draw")
    width = widths.pop()
    active = set().union(*groups.values())
    if sum(map(len, groups.values())) != len(active) or any(len(g) > width // 4 for g in groups.values()):
        raise ValueError("quad membership is inconsistent with a single-primitive draw")
    return width, frozenset(frozenset(group) for group in groups.values()), active


def partitions(rank):
    # A wave ID is a tuple of parities of coordinate bits. Two choices of
    # parity functions give the same partition exactly when their spans agree.
    spaces = {frozenset([0])}
    for _ in range(rank):
        spaces = {space.union(row ^ other for other in space)
                  for space in spaces for row in range(1, QUADS) if row not in space}
    return spaces


def fixed_layouts(cases, capacity):
    candidates = partitions(BITS - (capacity.bit_length() - 1))
    counts = [len(candidates)]
    for groups, _ in cases:
        # A fixed tile may launch several waves, but all quads in an observed
        # wave must agree on every coordinate parity that defines its tile.
        differences = {next(iter(group)) ^ quad for group in groups for quad in group}
        allowed = {row for row in range(QUADS) if all((row & diff).bit_count() % 2 == 0 for diff in differences)}
        candidates = {space for space in candidates if space.issubset(allowed)}
        counts.append(len(candidates))
    return counts


def compact_scans(cases, capacity):
    counts = [0] * (len(cases) + 1)
    for order in permutations(range(BITS)):
        coords = [sum(((index >> j) & 1) << bit for j, bit in enumerate(order)) for index in range(QUADS)]
        for flip in range(QUADS):
            counts[0] += 1
            for i, (groups, active) in enumerate(cases, 1):
                packed = [quad for coord in coords if (quad := coord ^ flip) in active]
                actual = frozenset(frozenset(packed[j:j + capacity]) for j in range(0, len(packed), capacity))
                if actual != groups:
                    break
                counts[i] += 1
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    archive = json.loads(parser.parse_args().capture.read_text())
    if archive["format"] != "pixel-wave-vcc-v1":
        raise ValueError("unsupported capture format")
    for device in archive["devices"]:
        draws = [observed(device["draws"][name]) for name in DRAWS]
        width = draws[0][0]
        if any(w != width for w, _, _ in draws):
            raise ValueError("inconsistent wave width across draws")
        cases = [(groups, active) for _, groups, active in draws]
        fixed = fixed_layouts(cases, width // 4)
        compact = compact_scans(cases, width // 4)
        print(f"{device['adapter']} wave{width}")
        print(f"{'Through draw':<28} {'Fixed partitions':>17} {'Compact scans':>14}")
        for name, nfixed, ncompact in zip(("Before draws", *DRAWS), fixed, compact, strict=True):
            print(f"{name:<28} {nfixed:17} {ncompact:14}")


if __name__ == "__main__":
    main()
