#!/usr/bin/env python3
"""Summarise a TUXBOX_FRAME_LOG file: how frame times are spread, where in the
run the slow stretches are, and what the title's threads were doing in TuxBox
during the slow frames.

The log's extra columns add up, per frame, the time
title threads spent submitting work, creating pipelines and waiting for
presents, and how long GPU queues were held at title memory waits. A slow
frame whose parts add up to little was spent outside TuxBox: in the title's
own work, or waiting for something TuxBox doesn't time.

    python tools/frame_report.py frames.csv [--slow-ms 250] [--window-s 10]
"""
import argparse
import csv
import sys

# Column, label: the parts of a frame the presenting thread spent in TuxBox.
# Other threads' work overlaps the frame, so it is shown beside these.
THREAD_PARTS = [
    ("presenting_pipeline_ms", "pipeline creation"),
    ("presenting_submit_ms", "submitting work"),
    ("present_wait_ms", "waiting to present"),
]
# Logs written before the presenting thread was told apart.
OLD_PARTS = [
    ("pipeline_ms", "pipeline creation"),
    ("submit_ms", "submitting work"),
    ("present_wait_ms", "waiting to present"),
    ("fence_ms", "queue signal and wait calls"),
]


def read(path):
    with open(path, newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise SystemExit(f"{path}: no frames")
    for row in rows:
        for key, value in row.items():
            try:
                row[key] = float(value)
            except (TypeError, ValueError):
                pass
    return rows


def percentile(values, fraction):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(fraction * len(ordered)))]


def cause(row, parts):
    """The largest part of a frame, and the share of the frame it covers."""
    frame = row["frametime_ms"]
    name, value = max(((label, row.get(column, 0.0)) for column, label in parts), key=lambda part: part[1])
    if value < 0.05 * frame:
        return "outside TuxBox", 0.0
    return name, value / frame


def report(rows, slow_ms, window_s):
    times = [row["frametime_ms"] for row in rows]
    total_s = sum(times) / 1000
    lines = [f"{len(rows)} frames over {total_s:.0f} s, {len(rows) / max(total_s, 1e-9):.1f} fps on average",
             "frame time: median {:.1f} ms, 95th percentile {:.1f} ms, 99th {:.1f} ms, longest {:.0f} ms".format(
                 percentile(times, 0.5), percentile(times, 0.95), percentile(times, 0.99), max(times))]
    slow = [row for row in rows if row["frametime_ms"] >= slow_ms]
    slow_s = sum(row["frametime_ms"] for row in slow) / 1000
    lines.append(f"{len(slow)} frames of {slow_ms:.0f} ms or more took {slow_s:.0f} s, {100 * slow_s / max(total_s, 1e-9):.0f}% of the run")
    if not slow or "submit_ms" not in rows[0]:
        if slow:
            lines.append("this log has no breakdown columns; record it with a build that writes them")
        return lines

    parts = THREAD_PARTS if "presenting_submit_ms" in rows[0] else OLD_PARTS
    lines.append("")
    who = "the presenting thread" if parts is THREAD_PARTS else "all title threads together"
    lines.append(f"time in the slow frames, by what {who} was doing in TuxBox:")
    for column, label in parts:
        spent = sum(row.get(column, 0.0) for row in slow) / 1000
        lines.append(f"  {label:<28} {spent:8.1f} s  {100 * spent / max(slow_s, 1e-9):5.1f}%")
    outside = slow_s - sum(sum(row.get(column, 0.0) for row in slow) for column, _ in parts) / 1000
    lines.append(f"  {'everything else':<28} {max(outside, 0):8.1f} s  {100 * max(outside, 0) / max(slow_s, 1e-9):5.1f}%")
    held = sum(row.get("memory_wait_ms", 0.0) for row in slow) / 1000
    released = int(sum(row.get("memory_waits_released", 0.0) for row in slow))
    lines.append(f"  GPU queues held at title memory waits ending in these frames: {held:.1f} s, {released} released by the timeout")
    if parts is THREAD_PARTS:
        other = sum(row["pipeline_ms"] - row["presenting_pipeline_ms"] for row in slow) / 1000
        lines.append(f"  pipeline creation on other title threads, overlapping these frames: {other:.1f} s")

    causes = {}
    for row in slow:
        name, _ = cause(row, parts)
        causes.setdefault(name, [0, 0.0])
        causes[name][0] += 1
        causes[name][1] += row["frametime_ms"] / 1000
    lines.append("")
    lines.append("slow frames by their largest part:")
    for name, (count, seconds) in sorted(causes.items(), key=lambda item: -item[1][1]):
        lines.append(f"  {name:<28} {count:6} frames  {seconds:8.1f} s")

    windows = {}
    for row in slow:
        start = int(row["elapsed_ms"] / 1000 // window_s * window_s)
        windows.setdefault(start, []).append(row)
    lines.append("")
    lines.append(f"slowest {window_s:.0f} s stretches (run time, slow frames, their total, largest part):")
    ranked = sorted(windows.items(), key=lambda item: -sum(row["frametime_ms"] for row in item[1]))
    for start, frames in ranked[:10]:
        spent = sum(row["frametime_ms"] for row in frames) / 1000
        name, _ = cause(max(frames, key=lambda row: row["frametime_ms"]), parts)
        lines.append(f"  {start // 60:3.0f}:{start % 60:02.0f}  {len(frames):5} frames  {spent:7.1f} s  {name}")
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("log")
    parser.add_argument("--slow-ms", type=float, default=250.0, help="frames at least this long count as slow")
    parser.add_argument("--window-s", type=float, default=10.0, help="length of the stretches the run is split into")
    args = parser.parse_args(argv)
    print("\n".join(report(read(args.log), args.slow_ms, args.window_s)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
