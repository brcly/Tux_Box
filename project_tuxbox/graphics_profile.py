"""Opt-in Project Scarlett launch profiles for Linux graphics comparisons."""
from contextlib import contextmanager
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import mkdtemp


PROFILES = {
    "packaged": "Packaged settings",
    "series-s": "Series S mode (experimental)",
}
CONSOLE_MODE_KEY = r"HKLM\Software\Microsoft\Windows NT\CurrentVersion\OEM"


def choose_profile(env):
    zenity = shutil.which("zenity", path=env.get("PATH"))
    if zenity and (env.get("DISPLAY") or env.get("WAYLAND_DISPLAY")):
        result = subprocess.run(
            [zenity, "--list", "--radiolist", "--title=Project Scarlett graphics",
             "--text=Series S mode uses a separate copy of the Wine prefix.",
             "--column=Select", "--column=Profile", "--column=ID",
             "--hide-column=3", "--print-column=3",
             "TRUE", PROFILES["packaged"], "packaged", "FALSE", PROFILES["series-s"], "series-s"],
            env=env, capture_output=True, text=True,
        )
        if result.returncode == 1:
            return None
        selected = result.stdout.strip()
        if result.returncode == 0 and selected in PROFILES:
            return selected
        raise ValueError("Could not open the graphics profile menu. Use --graphics-profile instead.")
    if not sys.stdin.isatty():
        raise ValueError("Use --graphics-profile in a non-interactive session")
    print(f"1. {PROFILES['packaged']}\n2. {PROFILES['series-s']} using a separate prefix")
    try:
        answer = input("Graphics profile [1, 2, or q] ").strip().lower()
    except EOFError:
        return None
    if answer == "q":
        return None
    if answer in ("", "1", "2"):
        return "series-s" if answer == "2" else "packaged"
    raise ValueError("Select graphics profile 1 or 2")


def series_s_prefix(prefix):
    """The Series S copy of `prefix`, kept between launches.

    The title compiles a Series S pipeline set the first time it runs with the
    console mode below. A temporary copy took those pipelines with it at exit,
    so every launch compiled the whole set again; the copy now stays next to
    the prefix it came from, under its own name.
    """
    return prefix.with_name(f"{prefix.name}-series-s")


def clone_prefix(prefix, target):
    """Copy `prefix` to `target` once, leaving no partial copy behind."""
    staging = Path(mkdtemp(dir=prefix.parent, prefix=f"{target.name}.new-")) / "prefix"
    try:
        subprocess.run(["cp", "-a", "--reflink=auto", "--", str(prefix), str(staging)], check=True)
        try:
            staging.rename(target)
        except OSError:
            # Another launch finished the same copy first: rename(2) refuses a
            # non-empty directory with ENOTEMPTY rather than FileExistsError.
            if not target.is_dir():
                raise
    finally:
        shutil.rmtree(staging.parent, ignore_errors=True)


@contextmanager
def graphics_profile(executable, host, selected, *, menu=False):
    if (host.backend not in ("proton", "wine")
            or executable.name.casefold() != "game_scarlett_master.exe"
            or not executable.with_name("shaders.rpf").is_file()):
        raise ValueError("The graphics profiles require Project Scarlett on Linux with Wine or Proton")
    if menu:
        selected = choose_profile(host.env)
    if selected != "series-s":
        yield PROFILES.get(selected)
        return

    prefix = Path(host.env["WINEPREFIX"])
    registry_tool = Path("drive_c/windows/system32/reg.exe")
    if not (prefix / registry_tool).is_file():
        raise ValueError("Series S mode needs an initialized Wine prefix")
    clone = series_s_prefix(prefix)
    if not clone.is_dir():
        clone_prefix(prefix, clone)
    # The copied pointer would write to the original prefix's title scratch.
    title_drive = clone / "dosdevices/t:"
    if title_drive.is_symlink() and not title_drive.resolve().is_relative_to(clone.resolve()):
        title_drive.unlink()
    env, command, offline = host.env, host.command, host.offline
    host.env = dict(env, WINEPREFIX=str(clone), UMU_RUNTIME_UPDATE="0")
    try:
        # The trial runs without network access, as --offline does. Bubblewrap
        # cannot do it everywhere: umu-run's container is Bubblewrap too, and on
        # some hosts it cannot make a namespace inside another Bubblewrap's.
        if not offline:
            host.isolate_network()
        # The title reads ConsoleMode from this key to select the console model.
        result = host.run(clone / registry_tool,
                          ["add", CONSOLE_MODE_KEY, "/v", "ConsoleMode", "/t", "REG_DWORD", "/d", "96", "/f"],
                          timeout=40, capture=True)
        if result.returncode:
            raise ValueError("Could not select Series S mode in the isolated prefix")
        yield PROFILES[selected]
    finally:
        host.env, host.command, host.offline = env, command, offline
