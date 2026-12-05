#!/usr/bin/env python3
"""Test coordinate-based wave layouts against synthetic rasterizer readbacks.

Read a --save-capture archive from check_pixel_wave_replay.py. Fixed partitions
allow waves to underfill. Compact scans skip absent quads and fill consecutive
wave slots in the resulting order. A third model streams four Morton-ordered
8x8 pixel tiles, checking the exact slot of every visible quad.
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


def slot_layout(pixels):
    """Return each single-primitive wave as a tuple of screen quads in hardware slot order."""
    if len(pixels) != 256:
        raise ValueError("expected a 16x16 pixel readback")
    groups = defaultdict(dict)
    widths = set()
    for pixel, record in enumerate(pixels):
        if tuple(record) == CLEAR:
            continue
        width, first, lane, _ = record
        if width not in (32, 64) or not 0 <= first < 256 or not 0 <= lane < width:
            raise ValueError("invalid wave header")
        widths.add(width)
        x, y = pixel % 16, pixel // 16
        if lane % 4 != (x & 1) + 2 * (y & 1):
            raise ValueError("unexpected lane inside screen quad")
        groups[first][pixel] = lane
    if len(widths) != 1:
        raise ValueError("expected one wave width per draw")
    width = widths.pop()
    seen = set()
    waves = []
    for first, lanes in groups.items():
        if first != min(lanes, key=lanes.get) or len(set(lanes.values())) != len(lanes):
            raise ValueError("inconsistent first pixel or duplicate lane")
        slots = [-1] * (width // 4)
        for pixel, lane in lanes.items():
            quad = (pixel % 16 // 2) | ((pixel // 32) << 3)
            slot = lane // 4
            if slots[slot] == -1 and quad not in seen:
                slots[slot] = quad
                seen.add(quad)
            elif slots[slot] != quad:
                raise ValueError("inconsistent screen quad or wave slot")
        waves.append(tuple(slots))
    return width, frozenset(waves)


def observed(pixels):
    width, waves = slot_layout(pixels)
    groups = frozenset(frozenset(q for q in wave if q >= 0) for wave in waves)
    return width, groups, set().union(*groups)


def tile_streams(width, waves):
    """Try all tile orders and optional flushes after each of the first three tiles."""
    capacity = width // 4
    active = {quad for wave in waves for quad in wave if quad >= 0}
    tiles = []
    for origin in (0, 4, 32, 36):
        quads = [origin + (i & 1) + ((i & 4) >> 1) + ((i & 2) << 2) + ((i & 8) << 1) for i in range(16)]
        tiles.append([quad for quad in quads if quad in active])
    matches = set()
    for order in permutations(range(4)):
        for breaks in range(8):
            expected = []
            stream = []
            for k, tile in enumerate(order):
                stream.extend(tiles[tile])
                if k == 3 or breaks & (1 << k):
                    for start in range(0, len(stream), capacity):
                        slot = stream[start:start + capacity]
                        expected.append(tuple(slot + [-1] * (capacity - len(slot))))
                    stream.clear()
            if frozenset(expected) == waves:
                matches.add((order, breaks))
    return matches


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
    analyzed = {}
    for device in archive["devices"]:
        draws = [observed(device["draws"][name]) for name in DRAWS]
        width = draws[0][0]
        if any(w != width for w, _, _ in draws):
            raise ValueError("inconsistent wave width across draws")
        cases = [(groups, active) for _, groups, active in draws]
        layouts = tuple(slot_layout(device["draws"][name])[1] for name in DRAWS)
        key = (device["adapter"], width)
        if layouts in analyzed.setdefault(key, set()):
            print(f"{device['adapter']} wave{width}: repeat matches a previously analyzed layout in all four draws")
            continue
        analyzed[key].add(layouts)
        fixed = fixed_layouts(cases, width // 4)
        compact = compact_scans(cases, width // 4)
        print(f"{device['adapter']} wave{width}")
        print(f"{'Through draw':<28} {'Fixed partitions':>17} {'Compact scans':>14}")
        for name, nfixed, ncompact in zip(("Before draws", *DRAWS), fixed, compact, strict=True):
            print(f"{name:<28} {nfixed:17} {ncompact:14}")
        matches = [tile_streams(width, layout) for layout in layouts]
        print("Tile stream candidates by draw:", dict(zip(DRAWS, map(len, matches), strict=True)))
        print("Tile stream candidates fitting all four draws:", len(set.intersection(*matches)))
    for (adapter, width), layouts in analyzed.items():
        print(f"{adapter} wave{width}: {len(layouts)} distinct sets of four measured layouts")


if __name__ == "__main__":
    main()
