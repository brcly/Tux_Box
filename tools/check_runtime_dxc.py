#!/usr/bin/env python3
"""Translate the synthetic console programs and compile them as the runtime does.

The programs are the ones Lanes builds (`examples/lanes/*_fixture.py`), so no
title data is needed. Each goes through `compile_request`, with the runtime's
own DXC flags, and must compile on the fast path: a compile that only succeeds
after the first flags fail (a DXC crash, a rejected option, a timeout) means
the translator now emits HLSL DXC mishandles, and every player pays for the
slower retry. A program the translator refuses without its root is reported,
not failed.

This covers the instructions Lanes uses. The shader harness's compile stage
does the same over recorded requests (see docs/SHADERS.md).

    python tools/check_runtime_dxc.py [--xshader PATH] [--dxc PATH]

Without the options it uses `TUXBOX_XSHADER` and `DXC`, as the Python tests do
(`tuxbox.py check` sets both), and stops with status 2 when either is missing.
"""
import argparse
import hashlib
import inspect
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from project_tuxbox.runtime_shaders import ShaderRefused, compile_request  # noqa: E402


def key_of(data):
    return hashlib.sha256(data).hexdigest()


def synthetic_programs():
    """Every console container the Lanes fixtures build without arguments, by name."""
    from examples.lanes import raster_fixture, shader_fixture, spill_fixture, wave_alloc_fixture

    programs = {}
    for module in (shader_fixture, raster_fixture, wave_alloc_fixture, spill_fixture):
        short = module.__name__.rsplit(".", 1)[-1]
        for name, build in inspect.getmembers(module, inspect.isfunction):
            if build.__module__ != module.__name__:
                continue
            if any(p.default is p.empty and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
                   for p in inspect.signature(build).parameters.values()):
                continue
            try:
                data = build()
            except Exception:  # A helper that isn't a program builder.
                continue
            if isinstance(data, (bytes, bytearray)) and bytes(data[:4]) == b"DXBC":
                programs[f"{short}.{name}"] = bytes(data)
    return programs


def run(tools, work, report=print):
    """Compile every synthetic program; return 1 if any failed or needed a slower path."""
    fast, refused, slower, failed = [], [], [], []
    for name, data in sorted(synthetic_programs().items()):
        key = key_of(data)
        with TemporaryDirectory(dir=work) as tmp:
            source, cache = Path(tmp) / f"{key}.dxbc", Path(tmp) / "cache"
            source.write_bytes(data)
            cache.mkdir()
            route = []
            try:
                compile_request(source, key, tools, cache, None, route=route)
            except ShaderRefused:
                refused.append(name)
                continue
            except Exception as error:  # Any failure to compile is a finding.
                failed.append(f"{name}: {error}")
                continue
            (fast if route == ["fast"] else slower).append(f"{name}: {' -> '.join(route)}")
    report(f"synthetic programs: {len(fast)} fast, {len(refused)} refused, {len(slower)} slower, {len(failed)} failed")
    for line in slower + failed:
        report(f"  {line}")
    return 1 if slower or failed else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--xshader", default=os.environ.get("TUXBOX_XSHADER"))
    parser.add_argument("--dxc", default=os.environ.get("DXC"), help="DXC; DXV is taken from beside it")
    args = parser.parse_args(argv)
    if not args.xshader or not args.dxc:
        print("needs the translator and a Linux DXC: pass --xshader and --dxc, or set TUXBOX_XSHADER and DXC")
        return 2
    dxc = Path(args.dxc)
    with TemporaryDirectory(prefix="tuxbox-runtime-dxc-") as work:
        return run((args.xshader, str(dxc), str(dxc.with_name("dxv"))), Path(work))


if __name__ == "__main__":
    sys.exit(main())
