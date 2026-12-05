#!/usr/bin/env python3
"""Exercise VCCNZ on WQM(live) minus saved live coverage with recorded guest wave slots."""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.check_pixel_wave_replay import (CLEAR, ROOT, SIDE, WORDS, capture, measured_draws, packets, replay,
                                           run_packets, validate_draw)
from tools.shader_harness import load_config


def survives(pixel):
    x, y = pixel % SIDE, pixel // SIDE
    return (x & 7, y & 7) != (1, 1) and (x // 2) % 4 != 2


def check_discard_draw(launch, pixels):
    """Compare a post-discard vote with its own wave's pre-discard ballot.

    These single-sample draws have no overlapping fragments at a sample. If
    every surviving quad is full, any packing gives a zero vote. A partial
    quad forces a nonzero vote for its own lanes under every packing.
    """
    checked = own_partial = 0
    any_partial = False
    for pixel, (initial, result) in enumerate(zip(launch, pixels, strict=True)):
        if (result != CLEAR) != (initial != CLEAR and survives(pixel)):
            raise ValueError(f"pixel {pixel} disagrees with expected survival")
        if result == CLEAR:
            continue
        low, high, header, state = result
        width, lane = divmod(header, 256)
        mask = low | (high << 32)
        if width not in (32, 64) or lane >= width or mask >> width or not (mask >> lane & 1):
            raise ValueError(f"pixel {pixel} reports an invalid ballot or lane")
        partial = any(((mask >> q) & 15) not in (0, 15) for q in range(0, width, 4))
        positive = partial and ((pixel % SIDE ^ pixel // SIDE) & 1) == 0
        if state != ((int(partial) << 1) | int(positive)):
            raise ValueError(f"pixel {pixel} disagrees with the branch or color for ballot {mask:#x}")
        any_partial |= partial
        own_partial += ((mask >> (lane & ~3)) & 15) != 15
        checked += 1
    return checked, own_partial, 0 if any_partial else checked


def retired_packets(width, rows):
    """Build one mask packet per measured slot. Only still-live lanes publish a color."""
    if width not in (32, 64) or not rows or len(rows) % width:
        raise ValueError("incomplete guest wave")
    data, expected = bytearray(), []
    for start in range(0, len(rows), width):
        wave = rows[start:start + width]
        saved = sum(1 << i for i, (live, _, _, _) in enumerate(wave) if live)
        active = sum(15 << q for q in range(0, width, 4) if saved & (15 << q))
        vote = int(bool(active & ~saved))
        for lane, (live, bits, pixel, covered) in enumerate(wave):
            flag = (active >> lane & 1) * 2 | live
            data.extend(WORDS.pack(flag, bits, pixel, covered))
            quad = wave[lane & ~3:(lane & ~3) + 4]
            # Synthetic inputs are exactly +1 or -1 in each participating quad.
            positive = bits == 0x3f800000 if vote else sum(word == 0x3f800000 for _, word, _, _ in quad) > 2
            expected.append((pixel, covered, int(positive), vote) if live else None)
    return width, len(rows) // width, data, expected


def retire_draw(pixels, *, recorded):
    width, _, launch, _ = packets(pixels, helpers_only=True)
    rows = []
    for _, bits, pixel, covered in WORDS.iter_unpack(launch):
        live = int(bool(covered and survives(pixel)))
        if recorded and covered and (pixels[pixel][3] >> 2 & 1) != live:
            raise ValueError(f"pixel {pixel} disagrees with the retirement mask")
        rows.append((live, bits, pixel, covered))
    case = retired_packets(width, rows)
    if recorded:
        for wanted in case[3]:
            if wanted is not None:
                pixel, _, positive, vote = wanted
                if pixels[pixel][3] & 3 != (vote << 1 | positive):
                    raise ValueError(f"pixel {pixel} disagrees with the guest mask and branch color")
    return case


def stale_launch_colors(pixels, case):
    """Count surviving pixels whose color would change if the launch-time vote were reused."""
    width, _, data, expected = case
    _, _, launch, _ = packets(pixels, helpers_only=True)
    initial = list(WORDS.iter_unpack(launch))
    actual = list(WORDS.iter_unpack(data))
    differences = 0
    for start in range(0, len(expected), width):
        launch_vote = any(flag for flag, *_ in initial[start:start + width])
        for lane, wanted in enumerate(expected[start:start + width], start):
            if wanted is not None:
                # Every live quad's alternating +/-1 pattern sums to zero.
                differences += bool(launch_vote and actual[lane][1] == 0x3f800000) != wanted[2]
    return differences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--layout-capture", required=True, type=Path, help="recorded wave32 and wave64 raster layouts")
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--provider", type=Path, default=ROOT / "build/lanes/d3d12_xs.dll")
    parser.add_argument("--scarlett-replay", nargs=2, type=Path, metavar=("WAVE32", "WAVE64"),
                        help="branch_replay.hlsl built with RETIRED_MASKS and SCARLETT_REPLAY")
    parser.add_argument("--xshader", type=Path)
    args = parser.parse_args()
    if bool(args.scarlett_replay) != bool(args.xshader):
        parser.error("--scarlett-replay and --xshader must be supplied together")
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    config = load_config(args.config)
    layouts = list(measured_draws(json.loads(args.layout_capture.read_text())))
    cases = {name: retire_draw(pixels, recorded=False) for name, pixels in layouts}
    if {case[0] for case in cases.values()} != {32, 64}:
        raise ValueError("the replay comparison needs both guest wave widths")
    differences = sum(stale_launch_colors(pixels, cases[name]) for name, pixels in layouts)
    if not differences:
        raise ValueError("no surviving pixel distinguished the live vote from the launch vote")
    print(f"Launch coverage gave the wrong branch color at {differences} surviving pixels in the recorded layouts")
    binaries = {}
    for width, obj in zip((32, 64), args.scarlett_replay or ()):
        dxil = work / f"live{width}.dxil"
        signed = dxil.with_suffix(".cso")
        subprocess.run([args.xshader, obj, "--wave32-host", "--dxil-out", dxil], check=True)
        subprocess.run([Path(config["dxc"]).with_name("dxv"), dxil, "-o", signed], check=True)
        binaries[width] = signed.read_bytes()
    for adapter in config["adapters"]:
        with TemporaryDirectory(dir=work) as tmp:
            draws = capture(Path(tmp), adapter, config, args.provider, retire=True)
        native = {}
        for name, pixels in draws.items():
            validate_draw(name, pixels)
            native["native_" + name] = retire_draw(pixels, recorded=True)
        print(f"{adapter['id']} native pixel-stage mask and color matched at "
              f"{sum(v is not None for case in native.values() for v in case[3])} surviving pixels")
        with TemporaryDirectory(dir=work) as tmp:
            discarded = capture(Path(tmp), adapter, config, args.provider, discard=True)
        counts = [check_discard_draw(draws[name], pixels) for name, pixels in discarded.items()]
        total, forced_on, forced_off = map(sum, zip(*counts, strict=True))
        print(f"{adapter['id']} actual discard matched at {total} pixels: {forced_on} forced on "
              f"by their own quad, {forced_off} forced off by draw coverage, "
              f"{total - forced_on - forced_off} require more information")
        combined = {**cases, **native}
        with TemporaryDirectory(dir=work) as tmp:
            count = replay(Path(tmp), adapter, config, args.provider, combined, retired=True)
        print(f"{adapter['id']} DXC replay matched {count} pixels")
        if binaries:
            with TemporaryDirectory(dir=work) as tmp:
                trial = Path(tmp)
                for width, binary in binaries.items():
                    (trial / f"wave{width}.cso").write_bytes(binary)
                count = run_packets(trial, adapter, config, args.provider, combined)
            print(f"{adapter['id']} direct DXIL replay matched {count} pixels")


if __name__ == "__main__":
    main()
