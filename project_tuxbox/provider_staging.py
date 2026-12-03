"""Keep the providers staged beside a game in step with the build.

A working copy is staged once by hand, and every
rebuild used to need the copy repeated. A launch that forgot it ran the older
providers with only a warning. The launcher now updates them itself.

Only a working copy is touched: a folder with a staged `d3d12_xs.dll`. Only a
provider already there is replaced, never added, and each is written beside the
old one and renamed over it, so a hard-linked copy never writes through into
the original package.
"""
import os
from pathlib import Path

from .inspect import digest

BUILD = Path(__file__).resolve().parents[1] / "build"

# Each provider and the build folder it comes from.
PROVIDERS = {
    "xmem.dll": ("xmem-smoke", "xmem.dll"),
    "tuxbox_xhttp.dll": ("xmem-smoke", "tuxbox_xhttp.dll"),
    "d3d12_xs.dll": ("d3d12-smoke", "d3d12_xs.dll"),
    "XboxBvhBuilder.dll": ("bvh", "XboxBvhBuilder.dll"),
    "xg_xs.dll": ("xg-provider", "xg_xs.dll"),
    "xapu.dll": ("xapu", "xapu.dll"),
    "chad.dll": ("xapu", "chad.dll"),
    "AcpHal.dll": ("acphal", "AcpHal.dll"),
    "xcrdapi.dll": ("xcrdapi", "xcrdapi.dll"),
    "GameInput.dll": ("gameinput", "GameInput.dll"),
    "xgameruntime.dll": ("xgameruntime", "xgameruntime.dll"),
}


def stage_providers(executable, report, *, built=BUILD):
    """Replace each staged provider that differs from its build.

    Returns the names replaced, as they are spelled in the game folder.
    """
    staged = {path.name.casefold(): path for path in executable.parent.iterdir() if path.is_file()}
    if "d3d12_xs.dll" not in staged:
        return []
    replaced = []
    for name, (folder, file) in PROVIDERS.items():
        target, source = staged.get(name.casefold()), built / folder / file
        if target is None or not source.is_file():
            continue
        old, new = digest(target), digest(source)
        if old == new:
            continue
        temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
        try:
            temporary.write_bytes(source.read_bytes())
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
        report(f"Staged the current {target.name} (was sha256={old[:12]}, now {new[:12]})")
        replaced.append(target.name)
    return replaced
