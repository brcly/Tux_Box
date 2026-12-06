"""Find an xshader that still has the retired direct DXIL backend.

Translations go RDNA 2 → HLSL → DXC. The backend that wrote DXIL straight
from the console program is kept in `tools/shader-compiler/retired/direct`
and builds only with `--features direct-dxil`; a default build lacks
`--dxil-out`. Checks of that backend use this to skip cleanly.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import unittest

FEATURE = "direct-dxil"
WITHOUT = f"xshader was built without the retired direct DXIL backend (cargo --features {FEATURE})"


def supports_direct(compiler):
    """Whether `compiler` accepts `--dxil-out`, by its own capabilities list."""
    try:
        run = subprocess.run([compiler, "--capabilities"], capture_output=True, text=True, timeout=30)
        return run.returncode == 0 and "--dxil-out" in json.loads(run.stdout)["options"]
    except (OSError, subprocess.SubprocessError, ValueError, KeyError):
        return False


def direct_compiler():
    """The test environment's xshader, or None when there is none.

    Raises `unittest.SkipTest` when the compiler exists but lacks the backend.
    """
    compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
    if compiler and not supports_direct(Path(compiler)):
        raise unittest.SkipTest(WITHOUT)
    return compiler
