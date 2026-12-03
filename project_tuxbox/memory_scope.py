"""Run a launch inside a systemd scope with memory limits.

A cold ProjectScarlett run can make the graphics driver compile thousands of
pipelines at once. Without a limit that takes the whole desktop into swap and
the kernel's OOM killer picks among everything running; inside a scope only the
launch is stopped. Preparation runs in the same scope as the game.
"""
import re
import shutil
import subprocess

GIB = 1 << 30
# Set inside the scope, so the relaunch does not start another.
MARKER = "TUXBOX_MEMORY_SCOPED"


def _kib(meminfo, field):
    match = re.search(rf"^{field}:\s+(\d+) kB", meminfo, re.MULTILINE)
    return int(match[1]) * 1024 if match else None


def scope_command(argv, environ, meminfo, *, available, pid, platform):
    """The command that runs `argv` in a scope, or None to run it as it is.

    The launch may use 70% of the machine's memory (pressure starts 2 GiB
    before that) and half its swap; the rest stays for the desktop.
    `TUXBOX_MEMORY_SCOPE=0` turns this off.
    """
    if (platform != "linux" or not available or environ.get(MARKER)
            or environ.get("TUXBOX_MEMORY_SCOPE") == "0"):
        return None
    memory, swap = _kib(meminfo, "MemTotal"), _kib(meminfo, "SwapTotal")
    if not memory or swap is None:
        return None
    limit = memory * 7 // 10 // GIB * GIB
    return ["systemd-run", "--user", "--scope", "--quiet", "--collect", f"--unit=tuxbox-{pid}",
            f"--property=MemoryMax={limit}", f"--property=MemoryHigh={max(limit - 2 * GIB, GIB)}",
            f"--property=MemorySwapMax={swap // 2 // GIB * GIB}", *argv]


def systemd_available():
    """Whether this session can start a user scope."""
    if not shutil.which("systemd-run") or not shutil.which("systemctl"):
        return False
    try:
        return subprocess.run(["systemctl", "--user", "is-system-running"], capture_output=True,
                              timeout=5).returncode in (0, 1)
    except (OSError, subprocess.SubprocessError):
        return False
