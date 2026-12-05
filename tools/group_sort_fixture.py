"""Inputs and CPU oracle for an in-place, group-local sort of three-word records."""

from itertools import groupby


def sort_inputs(count, tile):
    groups = max(1, (count + tile - 1) // tile)
    # The descriptor starts after the leading guard. Seed unused elements too.
    seed = [0xdeadbeef] * 3
    rows = [(5000 + i, 0x2000 | ((51 * i + 31) % 128), 0x10000 + i) for i in range(groups * tile)]
    seed.extend(word for row in rows for word in row)
    seed.extend([0xdeadbeef] * 3)
    expected = seed.copy()
    for start in range(0, count, tile):
        end = min(count, start + tile)
        ordered = sorted(rows[start:end], key=lambda row: (row[1] & 127, row))
        expected[3 + 3 * start:3 + 3 * end] = [word for row in ordered for word in row]
    return ([count] + [0] * 63, [], [seed], [12], 0, groups, 1, [expected],
            {"live_records": count, "tile_records": tile, "first_element": 1})


def normalize_equal_keys(words, count, tile):
    """Equal keys can race within a tile. Preserve every other ordering and all guard words."""
    result = words.copy()
    for start in range(0, count, tile):
        first = 3 + 3 * start
        stop = 3 + 3 * min(count, start + tile)
        rows = (tuple(words[i:i + 3]) for i in range(first, stop, 3))
        groups = groupby(rows, key=lambda row: row[1] & 127)
        result[first:stop] = [word for _, ties in groups for row in sorted(ties) for word in row]
    return result
