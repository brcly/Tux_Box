#!/usr/bin/env python3
"""GPU readback of synthetic console NGG mesh programs on desktop D3D12.

Checks translator output, not the Xbox command-list or root replacement ABI.
The independently written pixel stage writes a constant to covered pixels.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from examples.lanes.raster_fixture import container, image, signature, pack, MESH_HEAP_READ_CODE
from tools.frosty_gpu_guest import run_gpu_guest

SRC = ROOT / "tools/reference/mesh"
COUNTS = (3, 67, 128, 0, 129)
DIRECT_CASES = (
    *(f"plain-{count}" for count in COUNTS), "bad-index", "wide-128", "widest-128",
    "bound-3", "bound-raw-3", "bound-constants-3", "clip-attributes-3", "scratch-3", "branch-3", "branch-67",
    "bound-first-3", "bound-first-varying-67", "count-scc0-3", "count-scc1-67", "guard-first-3", "guard-first-67", "scalar-first-3", "scalar-first-67", "scalar-branch-first-67",
    "heap-3", "heap-empty-3",
)
SOURCE_CASES = (*DIRECT_CASES, *(f"swizzle-{count}" for count in COUNTS), "half-3", "half-67", "half-128",
                "loop-3", "loop-67", "loop-128", "lds-128", "own-3")

# Guards that narrow EXEC to part of a group. The group exports all 128 lanes,
# so the triangle can use a lane the guard leaves out. Each entry names the
# triangle's three lanes and a program that leaves each lane's value in v40
# and the value that lane must hold in v41. The v41 selects use only the lane
# or wave index, and their constants are worked out by hand in the comments.
# Count 67 keeps wave 0 whole and lanes 64 to 66 of wave 1. Count 3 keeps
# lanes 0 to 2 and leaves wave 1 empty. Scalar instructions run once in a wave
# with any lane left, for all of its lanes. Vector writes reach kept lanes only.
MASK = {
    # Lanes 2 and 66 take the guarded 0.5. Lane 67 keeps its earlier 2.0.
    "mixed-67": ((2, 66, 67), """v_mov_b32 v40, 2.0
s_mov_b32 s21, 67
s_mov_b64 s[44:45], exec
v_cmpx_gt_u32 s21, v1
s_cbranch_execz 1
v_mov_b32 v40, 0.5
s_mov_b64 exec, s[44:45]
v_cmp_eq_u32 vcc, 67, v1
v_cndmask_b32 v41, 0.5, 2.0, vcc
"""),
    # Wave 0 enters and replaces its scalar, also for lane 3, which the guard
    # leaves out. Wave 1 branches past the write, so lane 64 reads 2.0.
    "empty-3": ((2, 3, 64), """s_mov_b32 s30, 2.0
s_mov_b32 s21, 3
s_mov_b64 s[44:45], exec
v_cmpx_gt_u32 s21, v1
s_cbranch_execz 1
s_mov_b32 s30, 0.5
s_mov_b64 exec, s[44:45]
v_mov_b32 v40, s30
v_cmp_eq_u32 vcc, 64, v1
v_cndmask_b32 v41, 0.5, 2.0, vcc
"""),
    # Both waves enter. Each writes its own scalar once: 0.5 in wave 0 and 1.0
    # in wave 1, where lanes 66 (kept) and 127 (left out) both read it.
    "scalar-67": ((1, 66, 127), """s_mov_b32 s30, 2.0
s_mov_b32 s21, 67
s_mov_b64 s[44:45], exec
v_cmpx_gt_u32 s21, v1
s_cbranch_execz 2
s_cmp_eq_u32 s1, 0
s_cselect_b32 s30, 0.5, 1.0
s_mov_b64 exec, s[44:45]
v_mov_b32 v40, s30
v_cmp_gt_u32 vcc, 64, v1
v_cndmask_b32 v41, 1.0, 0.5, vcc
"""),
    # A scalar branch inside the guard. Wave 0 falls through and lane 1 takes
    # 0.5. Wave 1 jumps to the other arm, which doubles lane 66 to 4.0. Lane
    # 67 is in the wave that doubles, outside the guard, and keeps 2.0.
    "branch-67": ((1, 66, 67), """v_mov_b32 v40, 2.0
s_mov_b32 s21, 67
s_mov_b64 s[44:45], exec
v_cmpx_gt_u32 s21, v1
s_cbranch_execz 5
s_cmp_lg_u32 s1, 0
s_cbranch_scc1 2
v_mov_b32 v40, 0.5
s_branch 1
v_add_f32 v40, v40, v40
s_mov_b64 exec, s[44:45]
v_cmp_eq_u32 vcc, 66, v1
v_cndmask_b32 v41, 0.5, 4.0, vcc
v_cmp_eq_u32 vcc, 67, v1
v_cndmask_b32 v41, v41, 2.0, vcc
"""),
    # An inner guard keeps the odd lanes of the outer one. Kept lanes take
    # 0.5, odd kept lanes add 1.0, and after the inner restore every kept lane
    # doubles. Lane 65 holds (0.5 + 1.0) * 2 = 3.0, lane 66 holds 0.5 * 2 =
    # 1.0, and lane 67, odd but outside the outer guard, keeps 2.0.
    "nested-67": ((65, 66, 67), """v_mov_b32 v40, 2.0
s_mov_b32 s21, 67
s_mov_b64 s[44:45], exec
v_cmpx_gt_u32 s21, v1
s_cbranch_execz 8
v_mov_b32 v40, 0.5
v_and_b32 v43, 1, v1
v_cmp_eq_u32 vcc, 1, v43
s_and_saveexec_b64 s[46:47], vcc
s_cbranch_execz 1
v_add_f32 v40, 1.0, v40
s_mov_b64 exec, s[46:47]
v_add_f32 v40, v40, v40
s_mov_b64 exec, s[44:45]
v_cmp_eq_u32 vcc, 65, v1
v_cndmask_b32 v41, 1.0, 3.0, vcc
v_cmp_eq_u32 vcc, 67, v1
v_cndmask_b32 v41, v41, 2.0, vcc
"""),
    # The narrowed mask saved inside the guard is all 64 lanes of wave 0, so
    # both words are -1, and lanes 0 to 2 of wave 1, so its words are 7 and 0.
    # A wrong low word leaves 0.5 and a wrong high word 2.0. Zero is required.
    "saved-67": ((1, 66, 67), """s_mov_b32 s21, 67
s_mov_b64 s[44:45], exec
v_cmpx_gt_u32 s21, v1
s_cbranch_execz 1
s_mov_b64 s[46:47], exec
s_mov_b64 exec, s[44:45]
s_cmp_eq_u32 s1, 0
s_cselect_b32 s32, -1, 7
s_cselect_b32 s33, -1, 0
s_cmp_eq_u32 s46, s32
s_cselect_b32 s30, 0, 0.5
s_cmp_eq_u32 s47, s33
s_cselect_b32 s31, 0, 2.0
v_mov_b32 v40, s30
v_add_f32 v40, s31, v40
v_mov_b32 v41, 0
"""),
}
# A lane that holds anything else moves right and up by the size of the
# difference. At any of the three corners that uncovers part of the grid.
MASK_CHECK = """v_sub_f32 v42, v40, v41
v_and_b32 v42, 0x7fffffff, v42
v_add_f32 v21, v42, v21
v_add_f32 v22, v42, v22
"""
MASK_CASES = tuple("mask-" + name for name in MASK)
# Not drawn yet: the guest has no entry for these names. Append MASK_CASES to
# SOURCE_CASES once translated_guest.cpp lists them.
# The direct compiler refuses a narrowed EXEC in a mesh program. Once it
# accepts one, enable the direct draws here; the guest runs each direct file
# it finds for these names. The half-* cases need the same lowering.
DIRECT_MASK_CASES = ()
DIRECT_CASES += DIRECT_MASK_CASES
# The retired direct DXIL backend draws these only with `--direct`.
DIRECT_DRAWS = tuple("direct-" + case for case in DIRECT_CASES)
CASES = SOURCE_CASES


def drawn_cases(direct=False):
    return (*CASES, *DIRECT_DRAWS) if direct else CASES

# Groups of 128 vertices with this many three-component elements beside their
# position: 58 components (29,696 bytes), and 64 components, exactly the
# 32 KiB a mesh may write with no primitive outputs.
WIDE = {"wide": 18, "widest": 20}

# The two 64-lane waves of a group run a loop over remaining lanes 1 and 9
# times. Its exit votes over the wave, and on a 32-lane host that vote meets
# the whole group at barriers. A wrong count moves the triangle off the grid.
# The VCC branch, never taken, makes the translation vote over guest waves.
LOOP = """v_cmp_lt_u32 vcc, 0x3ff, v1
s_cbranch_vccnz 1
s_nop 0
s_lshl_b32 s46, s1, 3
s_mov_b32 s47, 0
s_mov_b64 s[44:45], exec
s_add_u32 s47, s47, 1
s_cmp_gt_u32 s47, s46
s_cselect_b64 vcc, exec, 0
s_andn2_b64 s[44:45], s[44:45], vcc
s_cbranch_scc1 -5
s_sub_u32 s48, s47, s46
s_cmp_eq_u32 s48, 1
s_cselect_b32 s49, 0, 2.0
v_add_f32 v21, s49, v21
s_cmp_eq_u32 s20, 0"""


def program(count, swizzle=False, bad_index=False, half=False, loop=False, lds=False, own=False, wide=0, bound=False, clip_attributes=False, scratch=False, branch=False, first_load=False, mask=None):
    first = {67: 64, 128: 125}.get(count, 0)
    src = (SRC / "translated_shared_count.s").read_text()
    src = "\n".join(line for line in src.splitlines() if not line.startswith("//"))
    third = first + (3 if bad_index else 2)
    packed = first | ((first + 1) << 10) | (third << 20)
    up, right = first + 1, first + 2
    if mask:
        low, up, right = MASK[mask][0]
        packed = low | up << 10 | right << 20
    src = src.replace("s_mov_b32 s20, 3", f"s_mov_b32 s20, {count}")
    src = src.replace("v_mov_b32 v27, 0x00200400", f"v_mov_b32 v27, {packed:#x}")
    src = src.replace("v_cmp_eq_u32 vcc, 2, v1", f"v_cmp_eq_u32 vcc, {right}, v1")
    src = src.replace("v_cmp_eq_u32 vcc, 1, v1", f"v_cmp_eq_u32 vcc, {up}, v1")
    if mask:
        src = src.replace("s_cmp_eq_u32 s20, 0", MASK[mask][1] + MASK_CHECK + "s_cmp_eq_u32 s20, 0")
    if bound:
        # The root SRV contributes the word at byte four. Two root constants
        # complete the far corner. Either binding alone can collapse the triangle.
        reads = """s_mov_b32 s24, s8
s_mov_b32 s25, s9
s_or_b32 s25, s25, 0x10000
s_mov_b32 s26, -1
s_mov_b32 s27, 0x11014fac
s_buffer_load_dword s28, s[24:27], 4
s_waitcnt lgkmcnt(0)
v_mov_b32 v28, s28
v_add_f32 v28, s14, v28
v_add_f32 v28, s15, v28
"""
        if first_load:
            reads = reads.replace("s_buffer_load_dword s28, s[24:27], 4\ns_waitcnt lgkmcnt(0)",
                                  "v_mov_b32 v28, 4\nbuffer_load_dword v28, v28, s[24:27], 0 offen\n"
                                  "s_waitcnt vmcnt(0)\nv_readfirstlane_b32 s28, v28")
        src = src.replace("s_mov_b32 s20,", reads + "s_mov_b32 s20,").replace("-1.0, 3.0, vcc", "-1.0, v28, vcc")
    if branch:
        # Each guest wave chooses its own shift. Subtract the shift for the
        # wave holding all three live vertices and check the resulting coverage.
        expected = "-1.0" if first == 0 else "-2.0"
        select = ("s_mov_b64 s[40:41], exec\ns_cmp_eq_u32 s1, 0\ns_cbranch_scc0 2\ns_mov_b32 s30, 1.0\n"
                  "s_branch 1\ns_mov_b32 s30, 2.0\nv_add_f32 v21, s30, v21\n"
                  f"v_add_f32 v21, {expected}, v21\ns_mov_b64 exec, s[40:41]\n"
                  "s_cmp_eq_u32 s40, -1\ns_cselect_b32 s42, 0, 2.0\nv_add_f32 v21, s42, v21\n"
                  "s_cmp_eq_u32 s41, -1\ns_cselect_b32 s42, 0, 2.0\nv_add_f32 v21, s42, v21\n")
        src = src.replace("s_cmp_eq_u32 s20, 0", select + "s_cmp_eq_u32 s20, 0")
    if scratch:
        # The two separate 32-bit scratch values determine the live vertex count.
        src = src.replace("s_mov_b32 s20, 3", "s_setreg_imm32_b32 hwreg(20), 0x12340008\n"
                          "s_setreg_imm32_b32 hwreg(21), 0x12340005\n"
                          "s_getreg_b32 s28, hwreg(20)\ns_getreg_b32 s29, hwreg(21)\n"
                          "s_sub_i32 s20, s28, s29")
    if swizzle:
        # XOR1 before XOR1 exchange restores the group index. An identity
        # exchange instead makes the first triangle degenerate.
        src = src.replace(f"v_cmp_eq_u32 vcc, {first + 2}, v1",
                          "v_xor_b32 v25, 1, v1\nds_swizzle_b32 v26, v25 offset:0x41f\n"
                          f"s_waitcnt lgkmcnt(0)\nv_cmp_eq_u32 vcc, {first + 2}, v26")
        src = src.replace(f"v_cmp_eq_u32 vcc, {first + 1}, v1",
                          f"v_cmp_eq_u32 vcc, {first + 1}, v26")
    if half:
        # Keep the launch value's high half only until a guarded widening.
        src = src.replace("s_cmp_eq_u32 s20, 0",
            "s_mov_b64 s[44:45], exec\nv_cmpx_gt_u32 s20, v1\n"
            "s_cbranch_execz 2\nv_cvt_f16_f32 v7, v21\n"
            "v_cvt_f32_f16 v7, v7\ns_mov_b64 exec, s[44:45]\n"
            "s_cmp_eq_u32 s20, 0")
        src = src.replace("exp pos0 v21,v22,v23,v24 done", "exp pos0 v7,v22,v23,v24 done")
    if loop:
        src = src.replace("s_cmp_eq_u32 s20, 0", LOOP)
    if lds:
        # Lane 0 reads what lane 64 wrote. The two lanes are different waves of
        # the 128-wide group, so a missing barrier leaves the triangle degenerate.
        exchange = """v_xor_b32 v50, 64, v1
v_lshlrev_b32 v51, 2, v50
ds_write_b32 v51, v1
s_waitcnt lgkmcnt(0)
s_barrier
v_lshlrev_b32 v51, 2, v1
ds_read_b32 v60, v51
s_waitcnt lgkmcnt(0)
"""
        src = src.replace("v_lshl_add_u32 v1, s1, 6, v0\n", "v_lshl_add_u32 v1, s1, 6, v0\n" + exchange)
        src = src.replace("v_cmp_eq_u32 vcc, 0, v1", "v_cmp_eq_u32 vcc, 64, v60")
    if own:
        # Each lane's index selects its own slot in a register array. The xor
        # closes the pass, and the branch (-7) returns to the readfirstlane.
        # Lanes past the three vertices share slot 3, which is not a vertex.
        # Reading one lane's index for the whole wave makes the triangle degenerate.
        waterfall = """s_mov_b64 s[44:45], exec
v_min_u32 v67, 3, v1
v_mov_b32 v80, 0
v_mov_b32 v81, 1
v_mov_b32 v82, 2
v_mov_b32 v83, 4
v_readfirstlane_b32 s2, v67
v_cmp_eq_u32 vcc, s2, v67
s_and_saveexec_b64 vcc, vcc
s_mov_b32 m0, s2
v_movrels_b32 v64, v80
s_xor_b64 exec, exec, vcc
s_cbranch_execnz -7
s_mov_b64 exec, s[44:45]
"""
        src = src.replace("v_lshl_add_u32 v1, s1, 6, v0\n", "v_lshl_add_u32 v1, s1, 6, v0\n" + waterfall)
        src = src.replace("v_cmp_eq_u32 vcc, 0, v1", "v_cmp_eq_u32 vcc, 0, v64")
        src = src.replace("v_cmp_eq_u32 vcc, 2, v1", "v_cmp_eq_u32 vcc, 2, v64")
        src = src.replace("v_cmp_eq_u32 vcc, 1, v1", "v_cmp_eq_u32 vcc, 1, v64")
    if wide:
        # One parameter for each of the `wide` elements after the position, each two dwords.
        tags = "\n".join(f"v_mov_b32 v{30+n}, {struct.unpack('<I', struct.pack('<f', n + 1))[0]:#x}"
                         for n in range(wide))
        src = src.replace("s_cmp_eq_u32 s20, 0", tags + "\ns_cmp_eq_u32 s20, 0")
        position = "s_cbranch_execz 2\nexp pos0 v21,v22,v23,v24 done"
        src = src.replace(position, f"s_cbranch_execz {2 + 2 * wide}\nexp pos0 v21,v22,v23,v24 done\n"
                          + "\n".join(f"exp param{n} v21,v22,v{30+n},off" for n in range(wide)))
    if clip_attributes:
        # Two signature registers share PARAM0. Its first word packs 1 and
        # -2. Each row also has a third component. POS1 clips the left half.
        src = src.replace("s_cmp_eq_u32 s20, 0", "v_mov_b32 v30, 0xc0003c00\nv_mov_b32 v31, 0x3800\nv_mov_b32 v32, 0x42004000\nv_mov_b32 v33, 0x4400\ns_cmp_eq_u32 s20, 0")
        src = src.replace("s_cbranch_execz 2\nexp pos0 v21,v22,v23,v24 done",
                          "s_cbranch_execz 6\nexp pos0 v21,v22,v23,v24\n"
                          "exp pos1 v24,v21,off,off done\nexp param0 v30,v31,v32,v33")
    return src + "\n"


def assemble(llvm, src):
    run = subprocess.run([llvm, "-triple=amdgcn-amd-amdhsa", "-mcpu=gfx1030",
                          "-mattr=+wavefrontsize64,-wavefrontsize32", "-show-encoding"],
                         input=src, text=True, capture_output=True, check=True, timeout=30)
    raw = bytes(int(x, 16) for row in re.findall(r"encoding: \[([^\]]+)\]", run.stdout)
                for x in row.split(","))
    words = list(struct.unpack("<" + "I" * (len(raw) // 4), raw))
    # LLVM encodes the unused third VOP3 compare operand as inline zero;
    # the console recognizer's admitted form uses s0. It is not read.
    compares = [i for i, word in enumerate(words) if word in (0xd4c30000, 0xd4c30002)]
    if len(compares) != 2:
        raise ValueError("unexpected compare encoding")
    for i in compares:
        words[i + 1] &= ~(0x1ff << 18)
    return words


def shader(words, shared_bytes=0, wide=0, bound=False, clip_attributes=False, *, rooted=True, heap=False):
    elements = [("SV_Position", 0, 1, 3, 0, 15, 0)]
    elements += [("TEXCOORD", n, 0, 3, n + 1, 7, 0) for n in range(wide)]
    if clip_attributes:
        elements += [("TEXCOORD", 0, 0, 6, 1, 7, 0), ("TEXCOORD", 1, 0, 6, 2, 7, 0),
                     ("SV_ClipDistance", 0, 2, 3, 3, 3, 0)]
    info = bytearray(48)
    struct.pack_into("<I", info, 0, shared_bytes)
    info[24], info[27] = 13, 2
    struct.pack_into("<HH", info, 12, 128, 128)
    struct.pack_into("<3I", info, 36, 128, 1, 1)
    if bound:
        # The first root parameter belongs to the pixel stage.
        root = pack([1, 3, 24, 0, 0, 0, 4, 5, 60, 3, 7, 68, 1, 7, 76, 0, 0, 9, 3, 33, 1, 2])
        user = [[1, 0, 2, 9, 0x100], [0, 0, 2, 33, 0x206]]
        used = [[0x100, 0, 9, 1, 0x10004], [2, 0, 33, 0, 0x20604]]
        resources = pack([2, 16, 4, 3, 9, 9, 2, 1, 33, 33])
    else:
        root, user, used, resources = pack([1, 0, 24, 0, 24, 0]), (), (), pack([0])
    if heap:
        root = pack([1, 1, 24, 0, 0, 0x400, 4, 5, 36, 0, 0])
        user = [[5, 0, 1, 0, 0]]
    parts = [(b"OSGN", signature(elements)), (b"PSV0", pack([48]) + info + resources)]
    if heap:
        parts.append((b"SFI0", struct.pack("<Q", 1 << 25)))
    if rooted:
        parts.append((b"RTS0", root))
    return container(0xd0065, image(7, words, user, used), parts)


def varying_pixel(count):
    fields = " ".join(f"float3 t{n}:TEXCOORD{n};" for n in range(count))
    checks = " && ".join(f"all(abs(i.t{n}.xy-xy)<0.0001) && i.t{n}.z=={n+1}.0" for n in range(count))
    return ("RWByteAddressBuffer outputColor:register(u0); struct Inputs {float4 p:SV_Position;" + fields
            + "}; void main(Inputs i) {float2 xy=float2(i.p.x*0.25-1,1-i.p.y*0.25);"
            + f"uint ok=({checks})?0x2468ace0u:0xdeadu;"
            + "outputColor.Store(4*(uint(i.p.x)+uint(i.p.y)*8),ok);}")


def validate(status, fields, adapter, direct=False):
    expected = {f"{case}_{clip}{suffix}": adapter if suffix else "64"
                for case in drawn_cases(direct) for clip in ("full", "clipped") for suffix in ("", "_adapter")}
    return status == 0 and fields == expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("emitter", "dxc", "dxv", "llvm-mc", "provider", "proton", "prefix",
                 "compiler-dir", "work", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--direct", action="store_true",
                        help="also draw the retired direct DXIL backend's output (needs xshader built with direct-dxil)")
    a = parser.parse_args()
    if a.work.exists() or a.output.exists():
        parser.error("fresh work and output required")
    a.work.mkdir(parents=True)
    hashes, declared_hashes = {}, {}
    with TemporaryDirectory(dir=a.work) as tmp:
        trial = Path(tmp)
        for case in SOURCE_CASES:
            bad = case == "bad-index"
            count = 3 if bad else int(case.split("-")[-1])
            source = trial / (case + ".dxbc")
            lds = case.startswith("lds")
            wide = WIDE.get(case.split("-")[0], 0)
            bound = case.startswith("bound-")
            clip_attributes = case == "clip-attributes-3"
            mask = case.removeprefix("mask-") if case in MASK_CASES else None
            assembly = program(128 if mask else count, case.startswith("swizzle"), bad, case.startswith("half"),
                               case.startswith("loop"), lds, case.startswith("own"), wide, bound, clip_attributes,
                               case == "scratch-3", case.startswith("branch-"), case.startswith("bound-first-"), mask)
            if case == "bound-first-varying-67":
                # Only the first lane of wave one fetches the positive corner.
                # Reading lane zero of wave zero, or each lane's own value, fails the draw.
                assembly = assembly.replace("v_mov_b32 v28, 4", "v_cmp_eq_u32 vcc, 64, v1\nv_cndmask_b32 v28, 0, 4, vcc")
            if case.startswith("guard-first-"):
                leader = 64 if count == 67 else 0
                guard = (f"v_cmp_eq_u32 vcc, {leader}, v1\nv_cndmask_b32 v35, 2.0, 0, vcc\n"
                         "s_mov_b64 s[44:45], exec\nv_cmpx_gt_u32 s20, v1\ns_cbranch_execz 2\n"
                         "v_readfirstlane_b32 s35, v35\nv_add_f32 v21, s35, v21\n"
                         "s_mov_b64 exec, s[44:45]\n")
                assembly = assembly.replace("s_cmp_eq_u32 s20, 0", guard + "s_cmp_eq_u32 s20, 0")
            if case.startswith("scalar-"):
                # Lane zero is inactive during the arithmetic. The scalar must
                # still read 6.0 while that lane's VGPR retains its old 2.0.
                branch = "s_cmp_eq_u32 s1, 1\ns_cbranch_scc0 7\n" if case.startswith("scalar-branch-") else ""
                scalar = ("v_mov_b32 v35, 2.0\ns_mov_b64 s[44:45], exec\nv_cmpx_lt_u32 0, v1\n" + branch
                          + "v_cvt_f32_u32 v35, 3\nv_mul_f32 v35, 2.0, v35\nv_readfirstlane_b32 s35, v35\n"
                            "s_cmp_eq_u32 s35, 0x40c00000\ns_cselect_b32 s36, 0, 2.0\nv_add_f32 v21, s36, v21\n"
                            "s_mov_b64 exec, s[44:45]\nv_readfirstlane_b32 s37, v35\ns_cmp_eq_u32 s1, 0\n"
                            "s_cselect_b32 s38, 2.0, 6.0\ns_cmp_eq_u32 s37, s38\ns_cselect_b32 s36, 0, 2.0\n"
                            "v_add_f32 v21, s36, v21\nv_cmp_eq_u32 vcc, 0, v1\nv_cndmask_b32 v36, 6.0, 2.0, vcc\n"
                            "v_sub_f32 v36, v35, v36\nv_add_f32 v21, v36, v21\n")
                assembly = assembly.replace("s_cmp_eq_u32 s20, 0", scalar + "s_cmp_eq_u32 s20, 0")
            if case.startswith("count-"):
                sense = case.split("-")[1]
                cmp = "eq" if sense == "scc0" else "lg"
                loop = (f"s_mov_b32 s36, 0\ns_add_u32 s36, s36, 1\ns_cmp_{cmp}_u32 s36, 3\n"
                        f"s_cbranch_{sense} -3\ns_cmp_eq_u32 s36, 3\ns_cselect_b32 s37, 0, 2.0\n"
                        "v_add_f32 v21, s37, v21\n")
                assembly = assembly.replace("s_cmp_eq_u32 s20, 0", loop + "s_cmp_eq_u32 s20, 0")
            words = assemble(a.llvm_mc, assembly)
            heap = case.startswith("heap-")
            if heap:
                words = MESH_HEAP_READ_CODE
            source.write_bytes(shader(words, 512 if lds else 0, wide, bound, clip_attributes, heap=heap))
            hlsl = trial / (case + ".hlsl")
            profile = trial / (case + ".profile")
            dxil = trial / (case + ".cso")
            subprocess.run([a.emitter, source, "--hlsl-out", hlsl, "--profile-out", profile],
                           check=True, timeout=30)
            target = "ms_6_6" if heap else "ms_6_5"
            if profile.read_text() != target:
                raise ValueError("unexpected mesh profile")
            subprocess.run([a.dxc, "-T", target, "-E", "main", "-O3", "-Fo", dxil, hlsl],
                           check=True, timeout=30)
            subprocess.run([a.dxv, dxil], check=True, timeout=30)
            hashes[case] = hashlib.sha256(source.read_bytes()).hexdigest()
            if a.direct and case in DIRECT_CASES:
                unsigned = trial / (case + ".direct")
                signed = trial / ("direct-" + case + ".cso")
                subprocess.run([a.emitter, source, "--dxil-out", unsigned, "--profile-out", profile],
                               check=True, timeout=30)
                if profile.read_text() != "ms_6_6":
                    raise ValueError("unexpected direct mesh profile")
                if bound or heap:
                    # The HLSL reference uses the supplied root. Draw the direct
                    # result compiled solely from the shader's binding metadata.
                    declared = trial / (case + ".declared.dxbc")
                    declared.write_bytes(shader(words, wide=wide, bound=bound, rooted=False, heap=heap))
                    rooted_dxil = unsigned.read_bytes()
                    subprocess.run([a.emitter, declared, "--dxil-out", unsigned], check=True, timeout=30)
                    if unsigned.read_bytes() != rooted_dxil:
                        raise ValueError("declared mesh interface differs from verified root: " + case)
                    declared_hashes[case] = hashlib.sha256(declared.read_bytes()).hexdigest()
                subprocess.run([a.dxv, unsigned, "-o", signed], check=True, timeout=30)
        ps = trial / "pixel.hlsl"
        ps.write_text("RWByteAddressBuffer outputColor:register(u0); "
                      "void main(float4 position:SV_Position) { uint2 xy=uint2(position.xy); "
                      "outputColor.Store(4*(xy.x+xy.y*8),0x2468ace0u); }")
        subprocess.run([a.dxc, "-T", "ps_6_0", "-E", "main", "-O3", "-Fo", trial/"pixel.cso", ps],
                       check=True, timeout=30)
        subprocess.run([a.dxv, trial/"pixel.cso"], check=True, timeout=30)
        for name, count in WIDE.items():
            ps.write_text(varying_pixel(count))
            subprocess.run([a.dxc, "-T", "ps_6_0", "-Fo", trial / (name + "-pixel.cso"), ps], check=True, timeout=30)
        clip_pixel = trial / "clip-pixel.hlsl"
        clip_pixel.write_text("RWByteAddressBuffer outputColor:register(u0);"
                              "void main(float4 p:SV_Position,float3 a:TEXCOORD0,float3 b:TEXCOORD1){"
                              "outputColor.Store(4*(uint(p.x)+uint(p.y)*8),"
                              "all(a==float3(1,-2,0.5)) && all(b==float3(2,3,4)) ? 0x2468ace0u : 0u);}")
        subprocess.run([a.dxc, "-T", "ps_6_6", clip_pixel, "-Fo", trial / "clip-pixel.cso"], check=True, timeout=30)
        subprocess.run([a.dxv, trial / "clip-pixel.cso"], check=True, timeout=30)
        _, status, fields = run_gpu_guest(SRC/"translated_guest.cpp", "translated-mesh.exe", trial,
            a.work, a.proton, a.prefix, a.provider, a.compiler_dir,
            extra_env={"TUXBOX_NULL_PIPELINES": "0"}, timeout=90)
    passed = validate(status, fields, a.adapter.lower(), a.direct)
    cases = drawn_cases(a.direct)
    report = dict(passed=passed, scope="Synthetic console NGG translated to desktop D3D12 mesh shader",
                  adapter=a.adapter.lower(), cases=len(cases)*2, compared_words=len(cases)*128,
                  receipts=fields, source_sha256=hashes, declared_source_sha256=declared_hashes, guest_exit=status)
    with a.output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(f"{len(cases)*2} mesh draws; {len(cases)*128} words expected; {'PASS' if passed else 'FAIL'}")
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
