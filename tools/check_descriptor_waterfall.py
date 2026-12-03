"""Check on a real GPU the descriptor waterfall loops the translator runs once.

A console compiler loads through a descriptor that differs per lane by serving
one heap index per pass of a loop. Where each console lane has a host thread,
the translator runs such a loop once, each lane with its own index
(`descriptor_waterfall`). Each synthetic wave32 ray-resolve program here keys
its lanes to heap indices, leaves some lanes out of EXEC, and loads through the
heap in a waterfall. The translation runs over a stand-in heap whose words name
the slot and the address, and every lane's registers are compared with what
the console computes: an active lane holds the word of its own slot, a lane
outside EXEC keeps its value. One program reads the loop's index afterwards,
so the translator keeps that loop; it runs as a control. Only the translator's
input and output are instrumented. No game data is needed.
"""
import argparse
import json
from pathlib import Path
import re
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from frosty_gpu_guest import run_gpu_guest  # noqa: E402
from project_tuxbox.dxil_store import COMPUTE_FLAGS  # noqa: E402
from project_tuxbox.inspect import digest  # noqa: E402

GROUPS = 4
LANES = GROUPS * 32
UNTOUCHED = 0x1234

# Each program's key per lane (v1, from the lane index in v0), the lanes it keeps in
# EXEC, and whether it reads the loop's index register afterwards.
PROGRAMS = {
    "four_keys": (["v_and_b32_e32 v1, 3, v0"], "v_cmp_gt_u32_e64 s1, 27, v0", False),
    "every_lane_its_own": (["v_mov_b32_e32 v1, v0"], "v_cmp_gt_u32_e64 s1, 32, v0", False),
    "one_key": (["v_mov_b32_e32 v1, 5"], "v_cmp_gt_u32_e64 s1, 32, v0", False),
    "even_lanes": (["v_and_b32_e32 v1, 7, v0"], "v_cmp_eq_u32_e64 s1, 0, v3", False),
    "no_lane": (["v_lshrrev_b32_e32 v1, 3, v0"], "v_cmp_gt_u32_e64 s1, 0, v0", False),
    "index_read_after": (["v_and_b32_e32 v1, 3, v0"], "v_cmp_gt_u32_e64 s1, 27, v0", True),
}


def key_of(name, lane):
    return {"four_keys": lane & 3, "every_lane_its_own": lane, "one_key": 5, "even_lanes": lane & 7,
            "no_lane": lane >> 3, "index_read_after": lane & 3}[name]


def active(name, lane):
    return {"four_keys": lane < 27, "every_lane_its_own": True, "one_key": True, "even_lanes": lane % 2 == 0,
            "no_lane": False, "index_read_after": lane < 27}[name]


def program(name):
    keys, keep, read_after = PROGRAMS[name]
    items = keys + [
        "v_and_b32_e32 v3, 1, v0",
        "v_lshlrev_b32_e32 v36, 5, v1",  # the heap byte offset of slot v1
        "v_lshlrev_b32_e32 v38, 2, v0",
        f"v_mov_b32_e32 v42, {UNTOUCHED:#x}",
        keep,
        "s_and_saveexec_b32 s2, s1",
        "s_mov_b32 s16, exec_lo",
        "s_mov_b32 s17, exec_lo",
        ("label", "loop"),
        "v_readfirstlane_b32 s8, v36",
        "v_cmpx_eq_u32_e32 s8, v36",
        "s_load_dwordx4 s[12:15], s[10:11], s8",
        "s_waitcnt lgkmcnt(0)",
        "buffer_load_dword v42, v38, s[12:15], 0 offen",
        "s_andn2_wrexec_b32 s17, s17",
        ("branch", "s_cbranch_execnz", "loop"),
        "s_mov_b32 exec_lo, s16",
        "s_waitcnt vmcnt(0)",
    ]
    if read_after:
        items.append("s_mov_b32 s20, s8")
    return items + ["s_mov_b32 exec_lo, s2"]


def assemble(llvm_mc, lines):
    result = subprocess.run([str(llvm_mc), "-triple=amdgcn-amd-amdhsa", "-mcpu=gfx1030",
                             "-mattr=+wavefrontsize32,-wavefrontsize64", "-show-encoding"],
                            input="\n".join(lines) + "\n", text=True, capture_output=True, check=True, timeout=20)
    encoded = re.findall(r"encoding: \[([^\]]+)\]", result.stdout)
    if len(encoded) != len(lines):
        raise ValueError("LLVM encoding count differs")
    return [list(struct.unpack(f"<{len(e.split(',')) // 4}I", bytes(int(v, 16) for v in e.split(","))))
            for e in encoded]


def words_of(llvm_mc, items):
    """The native words of a program, with branch offsets resolved to its labels."""
    encoded = iter(assemble(llvm_mc, [i for i in items if isinstance(i, str)]))
    sizes = [next(encoded) if isinstance(i, str) else i for i in items]
    labels, position = {}, 0
    for item, size in zip(items, sizes):
        if isinstance(item, str):
            position += len(size)
        elif item[0] == "label":
            labels[item[1]] = position
        else:
            position += 1
    out = []
    for item, size in zip(items, sizes):
        if isinstance(item, str):
            out += size
        elif item[0] == "branch":
            word = assemble(llvm_mc, [f"{item[1]} 0"])[0][0]
            out.append(word | ((labels[item[2]] - len(out) - 1) & 0xffff))
    return out + [0xbf810000]


HEAP = ('struct TBHeapRaw { uint slot; uint Load(uint at) { return slot * 65536u + at; } };\n'
        'TBHeapRaw tb_heap_raw(uint slot) { TBHeapRaw buffer; buffer.slot = slot; return buffer; }\n')


def instrument(hlsl):
    """The translation over a stand-in heap, storing four registers of each lane."""
    assert "[WaveSize(32)]" in hlsl and "[numthreads(32, 1, 1)]" in hlsl, "unexpected entry"
    # The guest binds no heap. Each slot is a buffer whose words name the slot and the address.
    hlsl = re.sub(r"ByteAddressBuffer (tb_heap_raw_\w+);", r"TBHeapRaw \1;", hlsl)
    hlsl = HEAP + re.sub(r"ResourceDescriptorHeap\[(.+?)\];", r"tb_heap_raw(\1);", hlsl)
    assert "ResourceDescriptorHeap" not in hlsl and "ByteAddressBuffer tb_heap" not in hlsl, "unexpected heap access"
    end = hlsl.rstrip().rfind("}")
    store = "    tb_out.Store4((gid.x * 32u + WaveGetLaneIndex()) * 16u, uint4(v42, v1, v36, exec_lo));\n"
    return ("ByteAddressBuffer tb_in : register(t0);\nRWByteAddressBuffer tb_out : register(u0);\n"
            + hlsl[:end] + store + "}\n")


def expected(name):
    out = []
    for lane in range(LANES):
        lane %= 32
        key = key_of(name, lane)
        mask = sum(1 << n for n in range(32))
        loaded = key * 65536 + lane * 4 if active(name, lane) else UNTOUCHED
        out.append((loaded, key, key * 32, mask))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("emitter", "llvm-mc", "dxc", "dxv", "provider", "proton", "prefix", "compiler-dir", "work",
                 "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--adapter", required=True)
    args = parser.parse_args(argv)
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=work) as tmp:
        trial = Path(tmp)
        shaders, cases, wrong = {}, [], {}
        for name, (_, _, read_after) in PROGRAMS.items():
            native = words_of(args.llvm_mc, program(name))
            emitted = subprocess.check_output([args.emitter.resolve(), *(f"{w:08x}" for w in native)], text=True,
                                              timeout=60)
            once = "NonUniformResourceIndex" in emitted
            if once == read_after:
                wrong[name] = "the loop was kept" if not read_after else "the loop ran once though its index is read"
            source, blob = trial / f"{name}.hlsl", trial / f"{name}.cso"
            source.write_text(instrument(emitted))
            subprocess.run([args.dxc, "-T", "cs_6_6", "-E", "main", *COMPUTE_FLAGS, "-Fo", blob, source],
                           check=True, timeout=60, capture_output=True)
            subprocess.run([args.dxv, blob], check=True, timeout=60, capture_output=True)
            shaders[name] = dict(hlsl_sha256=digest(source), dxil_sha256=digest(blob), run_once=once)
            (trial / f"{name}.input").write_bytes(bytes(LANES * 4))
            cases.append(f"{name} {name} {name}.input {GROUPS} {LANES}\n")
        (trial / "cases.txt").write_text("".join(cases))
        exe, status, fields = run_gpu_guest(
            ROOT / "tools/reference/independent-shaders/wave_pairs.cpp", "wave-pairs.exe", trial, work,
            args.proton.resolve(), args.prefix, args.provider, args.compiler_dir)
        compared = 0
        for name in PROGRAMS:
            path = trial / f"{name}.bin"
            actual = path.read_bytes() if path.is_file() else b""
            if len(actual) != LANES * 16:
                wrong.setdefault(name, "no readback")
                continue
            got = struct.unpack(f"<{LANES * 4}I", actual)
            compared += len(got)
            for lane, wanted in enumerate(expected(name)):
                if tuple(got[lane * 4:lane * 4 + 4]) != wanted:
                    wrong.setdefault(name, dict(lane=lane, got=got[lane * 4:lane * 4 + 4], wanted=wanted))
                    break
        passed = status == 0 and fields.get("adapter") == args.adapter and not wrong
        report = dict(passed=passed, scope="Synthetic wave32 descriptor waterfalls on one host lane per console lane",
                      adapter=fields.get("adapter"), guest_exit=status, cases=len(PROGRAMS), compared_words=compared,
                      expected_words=len(PROGRAMS) * LANES * 4, wrong=wrong, shaders=shaders,
                      emitter_sha256=digest(args.emitter), guest_sha256=digest(exe))
        if fields.get("error"):
            report["error"] = fields["error"]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    for name, detail in wrong.items():
        print(f"WRONG {name}: {detail}")
    if not passed:
        print(f"FAIL: {len(wrong)} of {len(PROGRAMS)} programs, guest exit {status}")
        return 1
    print(f"PASS: {len(PROGRAMS)} programs, {compared} words, adapter {fields['adapter']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
