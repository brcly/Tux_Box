#!/usr/bin/env python3
"""Check dispatch variants by rebinding static buffer or texture descriptors to one Scarlett pipeline."""
import argparse
import os
import re
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from frosty_gpu_guest import run_gpu_guest
from project_tuxbox.runtime_shaders import container_stage, portable_stage


def native_only(blob):
    """Replace the synthetic shader's portable program with NOBC, preserving its native sections."""
    if container_stage(blob, portable=False) != 5:
        raise ValueError("expected a Scarlett compute shader")
    if portable_stage(blob) is None:
        return blob
    data = bytearray(blob)
    count, = struct.unpack_from("<I", data, 28)
    for part, in struct.iter_unpack("<I", data[32:32 + 4 * count]):
        if data[part:part + 4] != b"DXIL":
            continue
        program = part + 8
        if data[program + 24:program + 28] != b"XDAT":
            raise ValueError("shader has no native Scarlett sections")
        sections, directory = struct.unpack_from("<II", data, program + 28)
        bits, size = struct.unpack_from("<II", data, program + 16)
        for i in range(sections):
            row = program + directory + 12 * i
            kind, offset, length = struct.unpack_from("<III", data, row)
            if (kind, offset + 24, length) == (7, bits + 8, size + 24):
                inner = program + offset
                words, = struct.unpack_from("<I", data, inner + 4)
                struct.pack_into("<I", data, inner + 4, words | 0x80000000)
                struct.pack_into("<I", data, inner + 20, 4)
                data[inner + 24:inner + length] = b"NOBC" + bytes(size - 4)
                struct.pack_into("<I", data, row + 8, 28)
                struct.pack_into("<I", data, program + 20, 4)
                data[4:20] = bytes(16)
                return bytes(data)
    raise ValueError("portable bitcode has no matching XDAT section")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shader", type=Path, required=True,
                        help="Scarlett cs_6_0 build of the selected control in tools/reference")
    parser.add_argument("--structured-stride", action="store_true",
                        help="test the structured-stride/read.hlsl control with copied static SRVs")
    for option in ("xshader", "provider", "proton", "prefix", "compiler-dir", "work"):
        parser.add_argument("--" + option, type=Path, required=True)
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    os.environ["TUXBOX_XSHADER"] = str(args.xshader.resolve())
    with TemporaryDirectory(dir=work) as temp:
        trial = Path(temp)
        control, name = ("structured-stride", "read") if args.structured_stride else ("typed-store", "store")
        (trial / f"{name}.cso").write_bytes(native_only(args.shader.read_bytes()))
        _, status, receipt = run_gpu_guest(ROOT / "tools/reference" / control / "guest.cpp", "guest.exe",
                                           trial, work, args.proton.resolve(), args.prefix, args.provider,
                                           args.compiler_dir, extra_env={"TUXBOX_LOG": "stderr"}, fresh_shader_cache=True)
        if status or receipt.get("status") != "ok":
            raise RuntimeError(f"guest exited {status}, {receipt}. See {work / 'gpu.log'}")
        if args.structured_stride:
            words = struct.unpack("<28I", (trial / "strides.bin").read_bytes())
            for i, stride in enumerate((16, 4, 28, 4, 16)):
                actual = words[4*i:4*i+4]
                expected = tuple(0xabc00000 + (lane + 1) * (stride // 4) for lane in range(4))
                if actual != expected:
                    raise ValueError(f"dispatch {i}, stride {stride}: got {actual}, expected {expected}")
            log = (work / "gpu.log").read_text()
            variants = re.findall(r"created dispatch variant CS .*? strides=\[\(\d+, (\d+)\)\]", log)
            if variants != ["4", "28"]:
                raise ValueError(f"expected one variant per nondefault stride, saw {variants}")
            expected = tuple(0xabc00000 + (lane + 1) * 7 for lane in range(4))
            if words[20:] != expected * 2:
                raise ValueError(f"split dispatch lost the stride or the final group: {words[20:]}")
            print("Six copied SRVs rebound to one PSO, including a split dispatch: all 28 words match")
            return
        log = (work / "gpu.log").read_text()
        variants = re.findall(r"created dispatch variant CS .*? split=false store=Some\((\w+)\)", log)
        if variants != ["Uint", "Sint", "Float"]:
            raise ValueError(f"expected three distinct pipelines reused across four dispatches, saw {variants}")
        if not re.search(r"created the group base variant of CS .*? split=true store=Some\(Float\)", log):
            raise ValueError("missing floating-point pipeline for the split dispatch")
        data = (trial / "views.bin").read_bytes()
        for index, fmt in enumerate(("R32_UINT", "R32_SINT", "R16_FLOAT", "R32_UINT", "R16_FLOAT")):
            half = fmt == "R16_FLOAT"
            got = struct.unpack_from("<4H" if half else "<4I", data, 512 * index)
            expected = (0xbc00,) * 4 if half else tuple(0xbf800001 + x for x in range(4))
            if got != expected:
                raise ValueError(f"dispatch {index} {fmt}: got {got}, expected {expected}")
            print(f"Dispatch {index}, {fmt}: all four texels match")
        last_group = struct.unpack_from("<4H", data, 4 * 512 + 256)
        if last_group != (0xc000,) * 4:
            raise ValueError(f"split dispatch lost the last guest group: {last_group}")
        print("Split dispatch: last group wrote all four texels in the second slice")


if __name__ == "__main__":
    main()
