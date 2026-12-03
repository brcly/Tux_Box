import csv
import tempfile
import unittest
from pathlib import Path

from tools import frame_report

COLUMNS = ["elapsed_ms", "frametime_ms", "submit_ms", "submits", "submit_lock_ms", "placement_ms", "host_submit_ms",
           "fence_ms", "pipeline_ms", "pipelines", "longest_pipeline_ms", "present_wait_ms", "memory_wait_ms",
           "memory_waits", "memory_waits_released", "longest_memory_wait_ms", "presenting_pipeline_ms",
           "presenting_submit_ms"]


def write(rows):
    folder = tempfile.mkdtemp()
    path = Path(folder) / "frames.csv"
    with open(path, "w", newline="") as file:
        out = csv.DictWriter(file, COLUMNS)
        out.writeheader()
        for row in rows:
            out.writerow({column: row.get(column, 0) for column in COLUMNS})
    return path


class FrameReportTests(unittest.TestCase):
    def test_slow_frames_are_attributed_to_their_largest_part(self):
        rows = [{"elapsed_ms": 1000 + 16 * i, "frametime_ms": 16} for i in range(100)]
        rows.append({"elapsed_ms": 70_000, "frametime_ms": 9000, "pipeline_ms": 8500, "pipelines": 1,
                     "presenting_pipeline_ms": 8000})
        # A long compile on another thread overlaps a fast frame and is not its cause.
        rows.append({"elapsed_ms": 70_100, "frametime_ms": 16, "pipeline_ms": 3000})
        rows.append({"elapsed_ms": 75_000, "frametime_ms": 5000, "memory_wait_ms": 5000, "memory_waits_released": 1})
        lines = frame_report.report(frame_report.read(write(rows)), 250, 10)
        text = "\n".join(lines)
        self.assertIn("2 frames of 250 ms or more took 14 s", text)
        self.assertIn("pipeline creation", text)
        self.assertIn("GPU queues held at title memory waits ending in these frames: 5.0 s, 1 released by the timeout", text)
        # The frame with nothing timed in TuxBox is counted as spent outside it.
        self.assertRegex(text, r"outside TuxBox\s+1 frames\s+5.0 s")
        self.assertRegex(text, r"pipeline creation\s+1 frames\s+9.0 s")
        self.assertIn("  1:10      2 frames     14.0 s  pipeline creation", text)
        self.assertIn("pipeline creation on other title threads, overlapping these frames: 0.5 s", text)

    def test_a_log_without_breakdown_columns_still_reports_times(self):
        folder = tempfile.mkdtemp()
        path = Path(folder) / "old.csv"
        path.write_text("elapsed_ms,frametime_ms\n0,16\n16,400\n")
        text = "\n".join(frame_report.report(frame_report.read(path), 250, 10))
        self.assertIn("1 frames of 250 ms or more", text)
        self.assertIn("no breakdown columns", text)


if __name__ == "__main__":
    unittest.main()
