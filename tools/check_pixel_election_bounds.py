#!/usr/bin/env python3
"""Check a sufficient grouping-independence condition for a pixel candidate election.

The observer must contribute its own candidate word to the wave OR and test
that same word after election. The outer endpoints must enclose every possible
contributor at this dynamic instruction. The result concerns the elected bit
sequence only. Other wave operations in the shader need their own proof.
"""
import argparse
from contextlib import ExitStack
from functools import reduce
from itertools import product
import json
import mmap
from operator import or_
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.check_pixel_wave_replay import REFERENCE, WORDS, replay, run_packets
from tools.shader_harness import load_config, need

SOURCE = REFERENCE / "pixel-wave/election_bounds.hlsl"


def candidate_words(bounds, own):
    lo, hi = bounds
    if not (0 <= lo <= hi <= 0x7fffffff and hi - lo < 0x7fffffff):
        raise ValueError("range outside signed mask arithmetic")
    selected = []
    for word, value in enumerate(own):
        if not 0 <= value <= 0xffffffff:
            raise ValueError("candidate word outside 32 bits")
        if lo // 32 <= word <= hi // 32:
            first = max(0, lo - word * 32)
            count = min(hi - lo + 1, 32 - first)
            selected.append(value & (((1 << count) - 1) << first))
        else:
            selected.append(0)
    return tuple(selected)


def independent(local, outer, own):
    """Equal extreme bit sets imply identical ordered candidates for every intermediate wave."""
    if outer[0] > local[0] or local[1] > outer[1]:
        raise ValueError("outer interval must enclose local interval")
    return candidate_words(local, own) == candidate_words(outer, own)


def table_risk(headers, payloads):
    """Possible extra bits over every independently indexed header/payload pair.

    The inputs must cover all reachable headers and every enabled word in the
    resource snapshot for this election. Supersets are conservative. AND the
    locally selected bits across headers, OR the possible bits across payloads.
    This avoids iterating their Cartesian product or enumerating wave layouts.
    """
    if not headers or not payloads or not payloads[0]:
        raise ValueError("expected nonempty header and payload tables")
    count = len(payloads[0])
    for row in payloads:
        if len(row) != count or any(type(v) is not int or not 0 <= v <= 0xffffffff for v in row):
            raise ValueError("expected complete rows of 32-bit candidate words")
    possible = tuple(reduce(or_, column) for column in zip(*payloads, strict=True))
    common = possible
    for lo, hi in headers:
        if type(lo) is not int or type(hi) is not int or hi // 32 >= count:
            raise ValueError("header outside supplied word table")
        common = candidate_words((lo, hi), common)
    outer = (min(lo for lo, _ in headers), max(hi for _, hi in headers))
    widest = candidate_words(outer, possible)
    return tuple(wide & ~always for wide, always in zip(widest, common, strict=True))


UINT_VIEWS = {
    "R32_UINT": struct.Struct("<I"),
    "R32G32_UINT": struct.Struct("<2I"),
    "R32G32B32_UINT": struct.Struct("<3I"),
    "R32G32B32A32_UINT": struct.Struct("<4I"),
}


def typed_view(view, required_components, required_count):
    data, fmt, first, count = view
    element = UINT_VIEWS.get(fmt)
    if element is None or element.size < required_components * 4:
        raise ValueError(f"unsupported UINT buffer view: {fmt}")
    if (type(first) is not int or first < 0 or type(count) is not int or count < required_count
            or (first + count) * element.size > len(data)):
        raise ValueError("readback does not cover the descriptor and required element range")
    return lambda i: element.unpack_from(data, (first + i) * element.size)


def readback_risk(header_view, payload_view, max_cell):
    """Evaluate two identity-mapped typed SRVs of full resources at the same draw.

    The caller establishes the 1023 header clamp, the 13-element record address
    and an inclusive upper bound on the unsigned cell index at that draw.
    Summary bits gate the following twelve words. A header reaching a later
    word falls outside this check and table_risk rejects it.
    """
    if type(max_cell) is not int or not 0 <= max_cell <= (0xffffffff - 12) // 13:
        raise ValueError("cell range outside 32-bit record addressing")
    header = typed_view(header_view, 2, 1024)
    payload = typed_view(payload_view, 1, 13 * (max_cell + 1))
    possible = [0] * 12
    for base in range(0, 13 * (max_cell + 1), 13):
        summary = payload(base)[0]
        for word in range(12):
            if summary & (1 << word):
                possible[word] |= payload(base + 1 + word)[0]
    headers = {header(i)[:2] for i in range(1024)}
    return table_risk(headers, [possible])


def snapshot_risk(path):
    """Manifest views name a resource file, format, first_element and num_elements."""
    snapshot = json.loads(path.read_text())
    with ExitStack() as stack:
        def view(key):
            info = snapshot[key]
            if info["component_mapping"] != "identity":
                raise ValueError("readback requires identity SRV component mapping")
            source = stack.enter_context((path.parent / info["resource"]).open("rb"))
            data = stack.enter_context(mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ))
            return data, info["format"], info["first_element"], info["num_elements"]
        return readback_risk(view("header"), view("payload"), snapshot["max_cell"])


def quad_cases(width):
    local = (31, 32)
    words = ((1 << 31, 3), (3 << 30, 7), (0, 0), (1, 1 << 31))
    observer = [(*local, *own) for own in words]
    peers = [(4, (30, 32)), (width // 2, (31, 33)), (width - 4, (0, 63))]
    outer = (0, 63)
    stable = [independent(local, outer, own) for own in words]
    data, expected = bytearray(), []
    observed = [set() for _ in words]
    for included in product((False, True), repeat=len(peers)):
        slots = [None] * width
        slots[:4] = observer
        for use, (start, bounds) in zip(included, peers, strict=True):
            if use:
                slots[start:start + 4] = [(*bounds, 0, 0)] * 4
        members = [slot for slot in slots if slot is not None]
        wave = (min(s[0] for s in members), max(s[1] for s in members))
        for lane, slot in enumerate(slots):
            if slot is None:
                data.extend(WORDS.pack(0, 0x8000003f, 0xffffffff, 0xffffffff))
                expected.append((0, 0, 0, 0))
            else:
                data.extend(WORDS.pack(*slot))
                selected = candidate_words(wave, slot[2:])
                expected.append((*selected, *candidate_words(slot[:2], slot[2:])))
                if lane < 4:
                    observed[lane].add(selected)
    if stable != [len(values) == 1 for values in observed]:
        raise ValueError("extreme groups failed to exercise the predicted difference")
    return (width, len(expected) // width, data, expected), stable


def excluded_observer(width):
    # The first quad consumes the election but does not participate in the OR.
    # Swap the contributing quad's word while keeping every endpoint fixed.
    data, expected = bytearray(), []
    for peer_bit in (0, 1):
        for lane in range(width):
            if lane < 4:
                data.extend(WORDS.pack(0, 1 << 30, 1, 0))
                expected.append((peer_bit, 0, 1, 0))
            elif lane >= width - 4:
                data.extend(WORDS.pack(0, 0, peer_bit, 0))
                expected.append((peer_bit, 0, peer_bit, 0))
            else:
                data.extend(WORDS.pack(0, 0x8000003f, 0xffffffff, 0xffffffff))
                expected.append((0, 0, 0, 0))
    return width, 2, data, expected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="mode", required=True)
    tables = modes.add_parser("tables", help="check all independently indexed header/payload combinations")
    tables.add_argument("input", type=Path, help='JSON with "headers": [[low,high],...] and "payloads": [[word0,...],...]')
    readback = modes.add_parser("readback", help="check typed resource readbacks from the same draw",
                                description="Supply a JSON manifest with max_cell (proven inclusive bound) and "
                                "header and payload SRVs. Each SRV specifies resource (full binary buffer), "
                                "format, first_element, num_elements and component_mapping (identity).")
    readback.add_argument("input", type=Path)
    gpu = modes.add_parser("replay", help="compare reference and translated synthetic wave permutations")
    gpu.add_argument("--config", required=True, type=Path)
    gpu.add_argument("--work", required=True, type=Path)
    gpu.add_argument("--z3", type=Path, help="also verify the two bit-vector counterexample queries")
    gpu.add_argument("--scarlett-replay", nargs=2, type=Path, required=True, metavar=("WAVE32", "WAVE64"),
                     help="Scarlett builds of election_bounds.hlsl with SCARLETT_REPLAY and GUEST_WIDTH")
    gpu.add_argument("--xshader", type=Path, required=True)
    args = p.parse_args()
    if args.mode in ("tables", "readback"):
        if args.mode == "readback":
            risk = snapshot_risk(args.input)
        else:
            inputs = json.loads(args.input.read_text())
            risk = table_risk(inputs["headers"], inputs["payloads"])
        print(json.dumps(dict(eligible_lane_candidate_sequence="inconclusive" if any(risk) else "invariant",
                              possible_extra_bits_by_word=risk)))
        return
    if args.z3:
        result = subprocess.check_output([args.z3, SOURCE.with_suffix(".smt2")], text=True)
        if result.splitlines() != ["unsat", "unsat"]:
            raise ValueError(f"unexpected solver result: {result}")
    cfg = load_config(args.config)
    need(cfg, "adapters", "dxc", "proton", "windows_dxc")
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    cases = {}
    binaries = {}
    for width, obj in zip((32, 64), args.scarlett_replay, strict=True):
        cases[f"groups{width}"], stable = quad_cases(width)
        cases[f"excluded{width}"] = excluded_observer(width)
        print(f"wave{width}: grouping-independent observer lanes {stable}", flush=True)
        dxil = work / f"wave{width}.dxil"
        signed = dxil.with_suffix(".cso")
        subprocess.run([args.xshader, obj, "--wave32-host", "--dxil-out", dxil], check=True)
        subprocess.run([Path(cfg["dxc"]).with_name("dxv"), dxil, "-o", signed], check=True)
        binaries[width] = signed.read_bytes()
    results = []
    for adapter in cfg["adapters"]:
        with TemporaryDirectory(dir=work) as tmp:
            native = replay(Path(tmp), adapter, cfg, None, cases, SOURCE)
        with TemporaryDirectory(dir=work) as tmp:
            trial = Path(tmp)
            for width, binary in binaries.items():
                (trial / f"wave{width}.cso").write_bytes(binary)
            translated = run_packets(trial, adapter, cfg, None, cases)
        results.append(dict(adapter=adapter["name"], reference=native, translated=translated))
        print(results[-1], flush=True)
    (work / "results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
