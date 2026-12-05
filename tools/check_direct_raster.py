#!/usr/bin/env python3
"""Draw a fullscreen triangle with directly translated RDNA2 vertex and pixel programs."""
import argparse
import itertools
import json
import re
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from examples.lanes.raster_fixture import SAMPLER_PIXEL_CODE, SAMPLER_PIXEL_RESOURCES, SAMPLER_PIXEL_USED, SAMPLER_PIXEL_USER
from examples.lanes.raster_fixture import PIXEL_CODE, PIXEL_RESOURCES, PIXEL_USED, PIXEL_USER
from examples.lanes.raster_fixture import constants_pixel, container, image, pixel, signature, validation
from tools.frosty_gpu_guest import run_gpu_guest
from tools.reference.portable_link_fixture import VERTEX_CODE


def program(stage, code, inputs, outputs, enabled=0, depth_control=0, wave32=False, user=(), used=(), bindings=(), features=0, root=None):
    data = bytearray(image(7 if stage else 5, code, user, used, inputs=enabled))
    if wave32:
        struct.pack_into("<I", data, 0x68 + 0x14, 1 << 5)
    if depth_control:
        struct.pack_into("<I", data, 0x68 + 0x18c, depth_control)
    parts = [
        (b"ISGN", signature(inputs)), (b"OSGN", signature(outputs)), (b"PSV0", validation(stage, bindings)),
    ]
    if root is not None:
        parts.append((b"RTS0", root))
    if features:
        parts.append((b"SFI0", struct.pack("<Q", features)))
    return container(stage << 16 | 0x60, data, parts)


def conservative_position_program(mode=5, register=0):
    # Fragment Z is the only launch VGPR. Add four times the selected low
    # half (0.03125) and export the result in MRTZ.X.
    code = (0x7e0202ff, 0x11112800, 0x7e0216f9, 0x48601, 0x06000300, 0xf8001881, 0, 0xbf810000)
    position = ("SV_Position", 0, 1, 3, 0, 15, 4)
    depth = ("SV_DepthGreaterEqual", 0, 67, 3, 0xffffffff, 1, 14)
    psv = bytearray(validation(0))
    psv[4] = 1  # Depth output.
    psv[32:34] = bytes((1, 1))  # One input and one output.
    psv[35] = 1  # One allocated input row.
    psv.extend(struct.pack("<5I", 4, 0, 1, 0, 16))  # Strings, indices, record size.
    psv.extend(struct.pack("<2I8B", 0, 0, 1, register, 0x44, 3, 3, mode, 0, 0))
    psv.extend(struct.pack("<2I8B", 0, 0, 1, 0, 1, 19, 3, 0, 0, 0))
    return container(0x60, image(5, code, inputs=1 << 10), [
        (b"ISGN", signature([position])), (b"OSGN", signature([depth])), (b"PSV0", psv)])


def texture_min_program(mode="full", *, wave32=False, returning=False, undefined=False, unknown_primitive=False, op="umin", dim=1, nsa=False, negative=False, wide=False, missing_high=False):
    # Integer texel coordinates and a value that crosses the initial value 17.
    code = [*SAMPLER_PIXEL_CODE[:4], 0x7e0c0f02, 0x7e0e0f03, 0x4a080cc8 if negative or wide else 0x4a080c89]
    if wide and not missing_high:
        code += [0x360a0c83]
    if dim == 2:
        code += [0x36100c81, 0x36120c81]
    if mode != "full":
        code += [0xbe94037e if wave32 else 0xbe94047e]
        if mode == "quad":
            code += [0xbefe097e if wave32 else 0xbefe0a7e]
        elif mode == "bounded":
            code += [0x36100c81, 0x7d8a1080, 0x877e6a7e if wave32 else 0x87fe6a7e,
                     0xbe96037e if wave32 else 0xbe96047e, 0x36100c84, 0x7daa1080]
        else:
            code += [0x36100c81, 0x7daa1080 if mode in ("mask", "primitive") else 0x7da41082]
        if mode == "primitive":
            code[0] = 0xbe800312
            code += [0xbf880003, 0xbefc0311 if unknown_primitive else 0xbefc0313]
    opcode = {"smin": 20, "umin": 21, "smax": 22, "umax": 23, "or": 25}[op]
    if nsa:
        code += [0x7e100291]  # Consecutive v8 is deliberately not the Z address.
    code += [(0xf0001300 if wide else 0xf0001100) | opcode << 18 | dim << 3 | (2 if nsa else 0) | (0x2000 if returning else 0),
             0x00010406 if not undefined else 0x00010418]
    if nsa:
        code += [0x00000007 if wide else 0xfafa0907]
    if mode == "bounded":
        code += [0xbefe0316 if wave32 else 0xbefe0416]
    if mode != "full":
        code += [0xbefe0314 if wave32 else 0xbefe0414]
    code += [0xf8001801, 2, 0xbf810000]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 3)],
                   [("SV_Target", 0, 64, 1, 0, 1, 0)], enabled=0x302, wave32=wave32,
                   user=[[3, 0, 1, 0, 18]] if mode == "primitive" else SAMPLER_PIXEL_USER,
                   used=[[0x303, 0, 0, 0, 0x11208 if mode == "primitive" else 0x10908]], bindings=[[6, 1, 0, 0]])


WIDE_TEXTURE_ATOMICS = tuple((f"uav_wide_{int(narrow)}_{mode}_{int(nsa)}", narrow, mode, nsa)
                            for narrow in (False, True) for mode in ("full", "mask", "empty")
                            for nsa in (False, True))


TEXTURE_MINS = tuple((f"uav_atomic_{mode}_{int(narrow)}", mode, narrow)
                     for mode in ("full", "mask", "empty", "bounded", "primitive") for narrow in (False, True))


TEXTURE_EXTREMA = tuple(
    (f"uav_extremum_{op}_{dim}_{int(narrow)}_{mode}_{int(nsa)}", op, dim, narrow, mode, nsa)
    for op in ("smin", "umin", "smax", "umax", "or") for dim in (1, 2)
    for mode in ("full", "mask", "empty")
    for narrow, nsa in [(mode == "empty" or op.endswith("max"), dim == 2 and mode == "mask")])


def survivor_execz_program(empty=True, predicate=False, terminal_wait=False):
    # Removed lanes and survivors are disjoint. A write in their
    # intersection leaves v8 intact even with an undefined VGPR source.
    # The SGPR write still executes, and EXECZ sees the surviving wave.
    live = [0xbe84047e, 0xbe80047e, 0x7e100f02, 0x360c1081,
            0x7da40c80, 0x8a847e04, 0xbf840000, 0x87fe047e if empty else 0xbefe0404, 0x7e100363, 0xbe860387,
            0x8afe7e00, 0x87fe047e, 0xbf880001, 0x4a0e1006,
            0xbefe0404, 0xf800180f, 0x07070707, 0xbf810000]
    if predicate:
        # VCC selects the upper pair in each four-pixel group. CMPX changes
        # EXEC, and a later SAVEEXEC still reads those original predicate bits.
        live[4:4] = [0x360e1082, 0x7d8a0e80]
        restore = live.index(0xbefe0404)
        live[restore:restore] = [0xbe8a246a, 0x7e0e029f, 0xbefe040a]
    branch = live.index(0xbf840000)
    live[branch] |= len(live) - branch - 1
    live.extend((0xbefe0404, *((0xbf8c3f70, 0xbf800000) if terminal_wait else ()), 0xf8001890, 0, 0xbf810000))
    return program(0, live, [("SV_Position", 0, 1, 3, 0, 15, 1)], [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102)


def uniform_loop_program(increment=0x4a121281):
    # Full quads accumulate fragment X for two or three iterations. The
    # counter and draw constant agree across the wave on every back edge.
    code = (0xbe94047e, 0xbefe0a7e, 0x7e0c0f02, 0x7e120280, 0x7e140287, 0x7e160208,
            0x4a161682, 0x4a141506, increment, 0x7d86130b, 0x87ea6a7e, 0xbf86fffb,
            0xbefe0414, 0xf800180f, 0x090a090a, 0xbf810000)
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)], [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102,
                   user=[[0, 0, 1, 500, 8]], used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])


def rotated_copy_loop_program(wave32=False, rounds=3, varying=False):
    # The first trip skips the copy into v8. The last trip leaves its new v10
    # uncopied, so both entry and exit register versions affect the output.
    mov = 0x300 if wave32 else 0x400
    code = [0xbea8007e | mov, 0xbefe097e if wave32 else 0xbefe0a7e,
            0x7e0c0f02, 0x7e100287, 0x7e120280, 0xbf820001, 0x7e10030a,
            0x4a140d08, 0x4a121306 if varying else 0x4a121281,
            0x7d860000 | (9 << 9) | (128 + rounds), 0xbf86fffb,
            0xbefe0028 | mov, 0xf800180f, 0x090a080a, 0xbf810000]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102, wave32=wave32)



def counted_loop_program(rounds=3, scc1=False, whole_quad=True, clobber_mask=False, explicit_exec=True):
    # A scalar counter controls a per-pixel integer accumulation. The branch
    # around the body also checks the zero-trip path and the loop's exit phis.
    code = [0xbea8047e] if explicit_exec else []
    if whole_quad:
        code += [0xbefe0a7e]
    code += [0x7e0c0f02, 0x7e000280, 0xbe9e0380, 0xbe9f0380 | rounds, 0xbf06801f, 0xbf850000]
    skip = len(code) - 1
    head = len(code)
    if clobber_mask:
        code += [0xbea80380]
    code += [0x801e811e, 0x4a000d00, 0xbf071f1e if scc1 else 0xbf061f1e]
    latch = len(code)
    code += [(0xbf850000 if scc1 else 0xbf840000) | ((head - latch - 1) & 0xffff)]
    code[skip] |= len(code) - skip - 1
    code += ([0xbefe0428] if explicit_exec else []) + [0x7e12021e, 0xf800180f, 0x09000900, 0xbf810000]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102)


def loop_complement_program(wave32=False, varying=False):
    mov = 0x300 if wave32 else 0x400
    code = [0xbea8007e | mov, 0xbefe097e if wave32 else 0xbefe0a7e,
            0x7e0c0f02, 0x360e0c81, 0x7e100280, 0xbe9e0380]
    head = len(code)
    code += [0x7e140306 if varying else 0x7e140297, 0xbeaa007e | mov,
             0x7daa0e80, 0xbf880002, 0x7e140306, 0x4a101508,
             0x8a7e7e2a if wave32 else 0x8afe7e2a, 0xbf880002,
             0x7e04050a, 0x4a101002, 0xbefe002a | mov,
             0x801e811e, 0xbf06831e]
    code += [0xbf840000 | ((head-len(code)-1) & 0xffff), 0xbefe0028 | mov,
             0xf800180f, 0x08080808, 0xbf810000]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102, wave32=wave32)


def predicate_loop_program(wave32=False, update=False, clobber=False):
    mov = 0x300 if wave32 else 0x400
    code = [0xbea8007e | mov, 0xbefe097e if wave32 else 0xbefe0a7e,
            0x7e0c0f02, 0x360e0c81, 0x7d8a0e80, 0x7e100280, 0xbe9e0380]
    head = len(code)
    # v10 = VCC ? x : 0. CMPX below changes EXEC alone.
    code += [0x02140c80, 0x4a101508, 0xbeaa007e | mov, 0x7daa0e80,
             0xbefe002a | mov, 0x801e811e]
    if update:
        code += [0x7d840e80]
    if clobber:
        code += [0xbeea0387]
    code += [0xbf06831e]
    code += [0xbf840000 | ((head - len(code) - 1) & 0xffff), 0xbefe0028 | mov,
             0xf800180f, 0x08080808, 0xbf810000]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102, wave32=wave32)


def unskipped_counter_program(wave32=False, empty=False, unbound=False):
    # A scalar loop runs even with empty EXEC. The VGPR write before the
    # loop is lane-predicated, and the export after the restore reads both.
    mov = 0x0300 if wave32 else 0x0400
    code = [0xbea8007e | mov, 0x7e0c0f02, 0x360e0c80 if empty else 0x360e0c81, 0x7e10028b,
            0x7daa0e80, 0x7e100297, 0xbe9e0380, 0x811e811d if unbound else 0x811e811e, 0xbf06821e,
            0xbf84fffd, 0xbefe0028 | mov, 0x7e12021e,
            0xf800180f, 0x09080908, 0xbf810000]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102, wave32=wave32)


def selected_counted_loop_program(rounds=3, wave32=False, empty=False, escape=False):
    mov = 0x0300 if wave32 else 0x0400
    code = [0xbea8007e | mov, 0xbefe097e if wave32 else 0xbefe0a7e,
            0x7e0c0f02, 0x360e0c80 if empty else 0x360e0c81, 0x7e10028b,
            0xbeaa007e | mov, 0x7daa0e80, 0xbf880000]
    outer = len(code) - 1
    code += [0xbe9e0380, 0xbe9f0380 | rounds, 0xbf06801f, 0xbf850000]
    skip = len(code) - 1
    head = len(code)
    code += [0x801e811e, 0x4a100d08, 0xbf071f1e]
    latch = len(code)
    code += [0xbf850000 | ((head - latch - 1) & 0xffff)]
    code[skip] |= len(code) - skip - 1
    code[outer] |= len(code) - outer - 1
    code += [0xbefe002a | mov]
    if escape:
        code += [0x7e10021e]
    code += [0xbefe0028 | mov, 0xf800180f, 0x08080808, 0xbf810000]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102, wave32=wave32)


SELECTED_COUNTED_LOOPS = tuple((f"selected_counted_{int(narrow)}_{int(empty)}_{rounds}", rounds, narrow, empty)
                               for narrow in (False, True) for empty in (False, True) for rounds in (0, 1, 3))


def mask_difference_program(wave32=False, empty=False, unrelated=False):
    mov = 0x0300 if wave32 else 0x0400
    code = [0xbea8007e | mov, 0xbefe097e if wave32 else 0xbefe0a7e,
            0x7e0c0f02, 0x360e0c80 if empty else 0x360e0c84, 0x7e10028b,
            0xbe94007e | mov, 0x7d8a0e80, 0xbe96006a | mov,
            0x877e167e if wave32 else 0x87fe167e,
            0x360e0c81, 0x7d8a0e80, 0x877e6a7e if wave32 else 0x87fe6a7e]
    if unrelated:
        code += [0x360e0c82, 0x7d8a0e80, 0xbe98006a | mov]
    code += [((0x8a6a187e if wave32 else 0x8aea187e) if unrelated
              else (0x8a6a167e if wave32 else 0x8aea167e)), 0xbf870001,
             0x7e100297, 0xbefe0014 | mov, 0xbefe0028 | mov, 0xf800180f, 0x08080808, 0xbf810000]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102, wave32=wave32)


def shrinking_exec_loop_program(wave32=False, limit_mask=7, escape=False, widen=False, form="and"):
    mov = 0x0300 if wave32 else 0x0400
    code = [0xbea8007e | mov, 0xbefe097e if wave32 else 0xbefe0a7e,
            0x7e0c0f02, 0x36140c80 | limit_mask, 0x7e100280, 0x7e120280, 0xbe9e0380]
    head = len(code)
    if widen:
        code += [0xbefe0028 | mov]
    if form == "cmpx":
        code += [0x7da21509]
    else:
        code += [0x7d821509, (0xbe943c6a if wave32 else 0xbe94246a) if form == "save"
                 else (0x877e6a7e if wave32 else 0x87fe6a7e)]
    if form == "branch":
        code += [0xbf06811e, 0xbf850001]
    code += [0x4a100d08, 0x4a121281, 0x801e811e]
    latch = len(code)
    if form == "split":
        code += [0xbf880001, 0xbf820000 | ((head - latch - 2) & 0xffff)]
    else:
        code += [0xbf890000 | ((head - latch - 1) & 0xffff)]
    code += [0xbefe0028 | mov]
    if escape:
        code += [0x7e10021e]
    code += [0xf800180f, 0x08080808, 0xbf810000]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102, wave32=wave32)


SHRINKING_LOOPS = tuple((f"shrinking_loop_{form}_{int(narrow)}_{limit}", narrow, limit, form)
                       for form in ("and", "cmpx", "save", "branch", "split")
                       for narrow in (False, True) for limit in (0, 1, 3, 7))


def nested_counted_loop_program(wave32=False, empty=False, outer_rounds=2, inner_rounds=3):
    mov = 0x0300 if wave32 else 0x0400
    code = [0xbea8007e | mov, 0xbefe097e if wave32 else 0xbefe0a7e,
            0x7e0c0f02, 0x360e0c80 if empty else 0x360e0c81, 0x7e10028b,
            0xbeaa007e | mov, 0x7daa0e80, 0xbf880000,
            0xbe9e0380, 0xbe9f0380 | outer_rounds, 0xbf06801f, 0xbf850000]
    guard = 7
    outer_skip = len(code) - 1
    outer_head = len(code)
    code += [0xbea00380, 0xbea10380 | inner_rounds, 0xbf068021, 0xbf850000]
    inner_skip = len(code) - 1
    inner_head = len(code)
    code += [0x80208120, 0x4a100d08, 0xbf072120]
    code += [0xbf850000 | ((inner_head - len(code) - 1) & 0xffff)]
    code[inner_skip] |= len(code) - inner_skip - 1
    code += [0x801e811e, 0xbf071f1e]
    code += [0xbf850000 | ((outer_head - len(code) - 1) & 0xffff)]
    code[outer_skip] |= len(code) - outer_skip - 1
    code[guard] |= len(code) - guard - 1
    code += [0xbefe002a | mov, 0xbefe0028 | mov, 0xf800180f, 0x08080808, 0xbf810000]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102, wave32=wave32)


NESTED_COUNTED_LOOPS = tuple((f"nested_counted_{int(narrow)}_{int(empty)}_{outer}_{inner}", narrow, empty, outer, inner)
                            for narrow in (False, True) for empty in (False, True)
                            for outer, inner in ((2, 3), (0, 3), (2, 0)))


def masked_scalar_loop_program(wave32=False, rounds=3, guarded=False, empty=False, widen_guard=False):
    mov = 0x0300 if wave32 else 0x0400
    code = [0xbea8007e | mov, 0xbefe097e if wave32 else 0xbefe0a7e,
            0xbeaa007e | mov, 0x7e0c0f02, 0x360e0c80 if empty else 0x360e0c84 if widen_guard else 0x360e0c81, 0x7e10028b,
            0xbe9e0380, 0xbe9f0380 | rounds, 0xbf06801f, 0xbf850000]
    skip = len(code) - 1
    head = len(code)
    code += [0xbefe002a | mov, 0x7d8a0e80, 0xbeac3c6a if wave32 else 0xbeac246a]
    body = [*([0xbefe002a | mov] if widen_guard else []), 0x4a100d08]
    if guarded:
        code += [0xbf880000 | len(body)]
    code += [*body, 0xbefe002c | mov, 0x801e811e, 0xbf071f1e]
    code += [0xbf850000 | ((head - len(code) - 1) & 0xffff)]
    code[skip] |= len(code) - skip - 1
    code += [0xbefe0028 | mov, 0xf800180f, 0x08080808, 0xbf810000]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102, wave32=wave32)


MASKED_SCALAR_LOOPS = tuple((f"masked_scalar_{int(narrow)}_{rounds}_{int(guarded)}_{int(empty)}",
                            narrow, rounds, guarded, empty)
                           for narrow in (False, True) for rounds in (0, 1, 3)
                           for guarded in (False, True) for empty in (False, True))


def quad_range_program(wave32=False, cross_quad=False, jump_into_pair=False, partial=False, different_source=False):
    save = 0xbe88037e if wave32 else 0xbe88047e
    expand = 0xbefe097e if wave32 else 0xbefe0a7e
    restore = 0xbefe0308 if wave32 else 0xbefe0408
    code = [save, *(() if partial else (expand,)), 0x7e0c0f02, 0x7e0e0f03, 0xd7460004, 0x04190907,
            0x7e0a02ff, 0x9e3779b1, 0xd5690004, 0x02020b04]
    # Scramble 16*y+x so unsigned extrema and OR give different answers.
    if jump_into_pair:
        code += [0xbf820002]
    for dest, opcode in enumerate((0x26000000, 0x28000000, 0x38000000), 5):
        code += [opcode | dest << 17 | (5 if different_source else 4) << 9 | 233, 0xde54c104,
                 opcode | dest << 17 | dest << 9 | 233, (0x00092400 if cross_quad else 0x93601200) | dest]
    code += [restore, 0xf800180f, 0x04070605, 0xbf810000]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 3)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x302, depth_control=0x1010, wave32=wave32)


def raster_byte_pack_program(mode=0):
    code = [0xbea8047e, 0xbefe0a7e, 0x7e0c0f02, 0x360e0c83, 0x7e1002ff, 0xdeadbeef]
    source = 2
    if mode == 1:
        code += [0x101404ff, 0x42000000]
        source = 10
    elif mode == 2:
        code += [0x08140480]
        source = 10
    elif mode == 3:
        code += [0x7e1402ff, 0x7fc12345]
        source = 10
    code += [0xd55e0008, 0x04220f00 | source, 0xbefe0428, 0xf800180f, 0x08080808, 0xbf810000]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102)


def rotated_mask_loop_program(wave32=False, missing_driver=False, scc_read=False, leading=False, clobber=False):
    # The first trip bypasses the back-edge-only EXEC restore. Every lane
    # accumulates X for (X & 3) + 1 trips, retiring independently.
    mov = 0x300 if wave32 else 0x400
    code = [0xbea8007e | mov, 0xbefe097e if wave32 else 0xbefe0a7e,
            0x7e0c0f02, 0x36120c83, 0x7e100280, 0x7e140280]
    if not missing_driver:
        code += [0xbe94007e | mov]
    entry = len(code)
    code += [0xbf820001, 0x877e1416 if wave32 else 0x87fe1416]
    if leading:
        code += [0x7e160309]
    code += [0xbe96007e | mov]
    if clobber:
        code += [0xbe970380]
    if scc_read:
        code += [0x850b8180]
    code += [0x4a100d08, 0x4a141481, 0x7da8130a,
             0x8a147e14 if wave32 else 0x8a947e14]
    code += [0xbf850000 | ((entry + 1 - len(code) - 1) & 0xffff),
             0xbefe0028 | mov, 0xf800180f, 0x08080808, 0xbf810000]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102, wave32=wave32)


def rotated_predicate_loop_program(wave32=False, empty=False, escape=False, widen=False, fresh=False, clobber=False, condition_select=False, scratch_mask=False, covered_inputs=False, driver_condition=None, narrow_again=False):
    mov = 0x300 if wave32 else 0x400
    code = [0xbea8007e | mov, 0xbefe097e if wave32 else 0xbefe0a7e,
            0x7e0c0f02, 0x36120c80 if empty else 0x36120c83,
            0x7e100280, 0xbe9e0380, 0xbe8e007e | mov, 0xbe84007e | mov]
    if covered_inputs:
        code[2:2] = [0x7e100280, 0xbefe0028 | mov]
    if fresh:
        code.remove(0x7e100280)
    if driver_condition is not None:
        code += [0xbe900380 | int(driver_condition), 0xbf068010,
                 0x8512807e if wave32 else 0x8592807e]
    entry = len(code)
    code += [0xbf820000]
    body = len(code)
    code += [0x877e0e00 if wave32 else 0x87fe0e00, 0x801e811e, 0x7e100297 if fresh else 0x4a100d08]
    if driver_condition is not None:
        add = code.pop()
        if narrow_again:
            code += [0x7daa1280]
        code += [0x8a6a127e if wave32 else 0x8aea127e, 0xbf860001, add]
    if scratch_mask:
        code += [0xbe800387]
    if widen:
        code += [0xbefe0028 | mov]
    test = len(code)
    code[entry] |= test - entry - 1
    code += [0xd4c20000, 0x00003d09]
    if condition_select:
        code += [0xd501000a, 0x00018280, 0x7d8414c1]
    code += [(0xbe803c6a if wave32 else 0xbe80246a) if condition_select else
             (0xbe803c00 if wave32 else 0xbe802400),
             0x8a0e7e0e if wave32 else 0x8a8e7e0e]
    if clobber:
        code += [0xbe800380 if wave32 else 0xbe810380]
    latch = len(code)
    code += [0xbf850000 | ((body - latch - 1) & 0xffff), 0xbefe0004 | mov]
    if escape:
        code += [0x7e10021e]
    code += [0xbefe0028 | mov, 0xf800180f, 0x08080808, 0xbf810000]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102, wave32=wave32)


def retiring_loop_program(wave32=False, limit=3, sampled=False):
    mov = 0x300 if wave32 else 0x400
    code = [0xbea8007e | mov, 0xbefe097e if wave32 else 0xbefe0a7e,
            0x7e0c0f02, 0x36140c87, 0x7e100280, 0x7e120280, 0x7e160280,
            0xbea0007e | mov, 0xbe9e0380]
    if sampled:
        code += list(SAMPLER_PIXEL_CODE[:SAMPLER_PIXEL_CODE.index(0xf09c0108)])
    if limit == 1:
        code += [0x7e140281]  # Every lane finishes on the first trip.
    elif limit == 8:
        code += [0x4a141481]  # Lanes finish on trips 1 through 8.
    # The first iteration bypasses the copies that commit a survivor's last result.
    padding = [0xbf800000] if wave32 else []
    code += [0xbf820002 + len(padding), *padding, 0x877e2022 if wave32 else 0x87fe2022, 0x7e100309]
    head = len(code)
    code += [0x811e811e, 0xbf02001e | ((128 + limit) << 8), 0xbf850000]
    if sampled:
        # Add the LOD-zero sample to the last value committed by this lane.
        code += [0xf09c0108, 0x00a10704, 0xbf8c3f70, 0x06120f08]
    else:
        code += [0x4a121081]
    code += [0xbea2007e | mov, 0x7da4141e, 0x7e16021e, 0x8a207e20 if wave32 else 0x8aa07e20]
    code += [0xbf850000 | ((head - 2 - len(code) - 1) & 0xffff)]
    join = len(code)
    code += [0xbefe0028 | mov, 0xf800180f, 0x080b0908, 0xbf810000]
    code[head + 2] |= len(code) - (head + 3)
    code += [0x7e1602c1, 0xbf820000 | ((join - len(code) - 2) & 0xffff), 0xbf810000]
    resources = dict(user=SAMPLER_PIXEL_USER, used=SAMPLER_PIXEL_USED, bindings=SAMPLER_PIXEL_RESOURCES) if sampled else {}
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102, wave32=wave32, **resources)


def check_retiring_loops(trial, clipped, sampled):
    suffix = "_clipped.bin" if clipped else "_full.bin"
    words = 0
    for narrow in (0, 1):
        for limit in ((3,) if sampled else (0, 1, 3, 8)):
            name = f"{'sample_' if sampled else ''}retiring_loop_{narrow}_{limit}"
            actual = (trial / (name + suffix)).read_bytes()
            reference = (trial / (name + "_reference" + suffix)).read_bytes()
            expected = bytearray()
            for y in range(16):
                for x in range(16):
                    if clipped and not (3 <= x < 11 and 3 <= y < 11):
                        expected.extend(struct.pack("<4I", 17, 29, 43, 71))
                        continue
                    goal = 1 if limit == 1 else (x & 7) + int(limit == 8)
                    prior, current, flag = (goal - 1, goal, goal) if 1 <= goal <= limit else (limit, limit, 0xffffffff)
                    if sampled:
                        expected.extend(struct.pack("<ffIf", 1.5 * prior, 1.5 * current, flag, 1.5 * prior))
                    else:
                        expected.extend(struct.pack("<4I", prior, current, flag, prior))
            if actual != reference or actual != expected:
                raise ValueError(f"{name}{suffix} early exit or trip-limit value differs from CPU or DXC")
            words += 2 * len(actual) // 4
    return words


def descriptor_retirement_program(wave32=False):
    # Fetch the texture descriptor each trip. Each column samples once, on
    # the trip on which its lanes leave the loop.
    mov = 0x0300 if wave32 else 0x0400
    code = [*SAMPLER_PIXEL_CODE[:2], *SAMPLER_PIXEL_CODE[4:14], 0xbea8007e | mov,
            0x7e0c0f02, 0x360c0c87, 0x7e100280, 0x7e120280, 0xbe9c007e | mov, 0xbe9e0380]
    head = len(code)
    code += [0xbefe001c | mov, 0x7d840c1e, 0xbe9a3c6a if wave32 else 0xbe9a246a,
             *SAMPLER_PIXEL_CODE[2:4], 0xbf8cc07f, *SAMPLER_PIXEL_CODE[14:17],
             0x7e100307, 0x7e12021e, 0x801e811e, 0x8a1c7e1c if wave32 else 0x8a9c7e1c, 0xbefe001c | mov]
    code += [0xbf850000 | ((head - len(code) - 1) & 0xffff), 0xbefe0028 | mov, 0xf800180f, 0x09080908, 0xbf810000]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)], [("SV_Target", 0, 64, 1, 0, 15, 0)],
                   enabled=0x102, wave32=wave32, user=SAMPLER_PIXEL_USER, used=SAMPLER_PIXEL_USED,
                   bindings=SAMPLER_PIXEL_RESOURCES)


def remaining_mask_loop_program(wave32=False, empty=False, escape=False, widen=False, undefined_driver=False,
                                typed_read=False):
    mov = 0x0300 if wave32 else 0x0400
    code = [0xbea8007e | mov, 0xbefe097e if wave32 else 0xbefe0a7e,
            0x7e0c0f02, 0x36120c87, 0x7e100280]
    bindings = {}
    if typed_read:
        # Load the fixed t3, space2 descriptor into s[16:19] before the loop.
        code[:0] = [0xbe890380, 0xf4080404, 0xfa000000]
        bindings = dict(user=[[3, 0, 1, 3, 8]], used=[[0x300, 0, 3, 4, 0x804]], bindings=[[3, 2, 3, 3]])
    if not undefined_driver:
        code += [(0xbe940080 if empty else 0xbe94007e) | mov]
    code += [0xbe9e0380]
    head = len(code)
    code += [0xbefe0014 | mov, 0x7d84121e, 0xbe963c6a if wave32 else 0xbe96246a]
    if widen:
        code += [0xbefe0028 | mov]
    if typed_read:
        # Read one of two elements while only the retiring lanes are active.
        code += [0x36180c81, 0xe0002000, 0x80040c0c, 0x7e180f0c, 0x4a101908]
    else:
        code += [0x4a100d08]
    code += [0x801e811e, 0x8a147e14 if wave32 else 0x8a947e14, 0xbefe0014 | mov]
    code += [0xbf850000 | ((head - len(code) - 1) & 0xffff)]
    code += [0xbefe0028 | mov]
    if escape:
        code += [0x7e10021e]
    code += [0xf800180f, 0x08080808, 0xbf810000]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102, wave32=wave32, **bindings)


REMAINING_MASK_LOOPS = tuple((f"remaining_mask_{int(narrow)}_{int(empty)}", narrow, empty, False)
                             for narrow in (False, True) for empty in (False, True)) + (
    ("remaining_mask_srv_0", False, False, True), ("remaining_mask_srv_1", True, False, True),
)


def wave32_scalar_hi_program(wave32=True):
    mov = 0x0300 if wave32 else 0x0400
    code = [0xbea8007e | mov, 0xbefe097e if wave32 else 0xbefe0a7e,
            0x80009f08, 0x92018000, 0x816ba000, 0x7e0c0f02, 0x7d820c87,
            0x7e080201, 0x7e0a026b, 0xbefe0028 | mov, 0xf800180f, 0x05040504, 0xbf810000]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102, wave32=wave32,
                   user=[[0, 0, 1, 500, 8]], used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])


COUNTED_LOOPS = tuple(
    (f"counted_{'scc1' if scc1 else 'scc0'}_{mode}_{rounds}", rounds, scc1, full, explicit)
    for scc1 in (False, True) for mode, full, explicit in (("plain", False, False), ("covered", False, True), ("full", True, True))
    for rounds in (0, 1, 3)
)
COUNTED_RESOURCE_LOOPS = tuple(
    (f"{'counted_cbv' if kind == 'cbv' else 'sample_counted_' + kind}_{mode}", kind, full, explicit)
    for kind in ("cbv", "lz", "l", "d", "implicit", "mix", "survivor_mix", "survivor_lz")
    for mode, full, explicit in (("plain", False, False), ("covered", False, True), ("full", True, True))
    if full or kind not in ("implicit", "mix", "survivor_mix", "survivor_lz")
)


VCC_RESOURCE_LOOPS = tuple(
    ("counted_cbv_vcc" if kind == "cbv" else f"sample_counted_{kind}_vcc", kind, True, True)
    for kind in ("cbv", "lz", "l", "d", "implicit", "mix", "survivor_lz"))


def counted_resource_loop_program(kind="cbv", whole_quad=True, clobber_descriptor=False, explicit_exec=True, vcc=False, varying=False):
    survivors = kind.startswith("survivor_")
    if survivors:
        kind = kind.removeprefix("survivor_")
    # Change the scalar byte offset on every trip and accumulate both loaded
    # words. Sampling variants accumulate three explicit-LOD/gradient results.
    if kind == "cbv":
        header = [0xbe890380, 0xf4080104, 0xfa000000]
        body = [0x8f20821e, 0xf4240402, 0x40000000, 0xbf8cc07f,
                0xd5250000, 0x02002100, 0xd5250001, 0x02002301]
        user, used, bindings = [[3, 0, 1, 5, 8]], [[0x302, 0, 5, 0, 0x804]], [[2, 1, 5, 5]]
        output = [0xf800180f, 0x01000100]
    else:
        sample_at = SAMPLER_PIXEL_CODE.index(0xf09c0108)
        header = list(SAMPLER_PIXEL_CODE[:sample_at])
        body = [0xf09c0108, 0x00a10704]
        if kind == "l":
            header += [0x7e0c0280]  # v6 = LOD 0
            body = [0xf0900108, 0x00a10704]
        elif kind == "d":
            header += [0x7e1002f0, 0x7e120280, 0x7e140280, 0x7e1602f0, 0x7e180304, 0x7e1a0305]
            body = [0xf0880108, 0x00a10708]
        elif kind in ("implicit", "mix"):
            body = [0xf0800108, 0x00a10704]
        body += [0xbf8c3f70]
        if kind == "mix":
            header += [0x7e1402ff, 0x4000]  # The low half in v10 is 2.0.
            body += [0xcc200000, 0x14021507]  # v0 += v7 * f16(v10)
        else:
            body += [0x06000f00]
        user, used, bindings = SAMPLER_PIXEL_USER, SAMPLER_PIXEL_USED, SAMPLER_PIXEL_RESOURCES
        output = [0xf8001801, 0]
    code = [0xbea8047e] if explicit_exec else []
    if survivors:
        # Kill even X, retain the survivor coverage, then expand its quads.
        code += [0x7e1c0f02, 0x361c1c81, 0x7da41c80, 0x8aa87e28, 0xbf840000, 0xbefe0428]
    if whole_quad:
        code += [0xbefe0a7e]
    code += [*header, 0xbe9e0380, 0x7e000280, 0x7e020280]
    head = len(code)
    if clobber_descriptor:
        code += [0xbe840380]
    code += [*body, 0x801e811e]
    code += [0xd4c2006a, 0x00020483 if varying else 0x00003c83] if vcc else [0xbf06831e]
    latch = len(code)
    code += [(0xbf860000 if vcc else 0xbf840000) | ((head - latch - 1) & 0xffff)]
    code += ([0xbefe0428] if explicit_exec else []) + [*output, 0xbf810000]
    if survivors:
        code[5] |= len(code) - 6
        code += [0xbefe0428, 0xf8001890, 0, 0xbf810000]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15 if kind == "cbv" else 1, 0)], enabled=0x102,
                   user=user, used=used, bindings=bindings)


def forward_mask_program(wave32=False, empty=False, widen=False, scalar_escape=False, restore_local=True, expand=False):
    # Inside an EXECZ arm, a local save bounds a second selection. Restoring
    # it is safe for skipped quads; restoring the outer mask here is not.
    mov = 0x0300 if wave32 else 0x0400
    body = [0xbe96007e | mov, 0x7d840e80,
            0xbefe0014 | mov if widen else (0x877e6a7e if wave32 else 0x87fe6a7e),
            *((0xbefe097e if wave32 else 0xbefe0a7e,) if expand else ()),
            0x7e100297, *((0xbefe0016 | mov,) if restore_local else ()), 0x4a101081]
    if scalar_escape:
        body.append(0xbe800397)
    code = (0xbe94007e | mov, 0x7e0c0f02, 0x360e0c81, 0x360c0c80 if empty else 0x360c0c84,
            0x7e10028b, 0x7daa0c80, 0xbf880000 + len(body), *body, 0xbefe0014 | mov,
            *((0x7e100200,) if scalar_escape else ()), 0xf800180f, 0x08080808, 0xbf810000)
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102, wave32=wave32)


SHARED_RESTORES = tuple(
    (f"shared_restore_{kind}_{int(narrow)}_{int(empty)}", narrow, empty,
     kind == "skip", kind == "wide", kind == "late")
    for kind in ("skip", "plain", "wide", "late") for narrow in (False, True) for empty in (False, True)
)


def shared_restore_program(wave32=False, empty=False, skipped=True, widen=False, late_skip=False):
    body = [0x7d840e80, 0xbe963c6a if wave32 else 0xbe96246a]
    inner = ([0xbefe0316 if wave32 else 0xbefe0416] if widen else []) + [0xbe800397, 0x7e100200]
    if late_skip:
        body.append(0xbf800000)
    if skipped or late_skip:
        body.append(0xbf880000 + len(inner))
    body += inner
    code = (0xbe94037e if wave32 else 0xbe94047e, 0x7e0c0f02, 0x360e0c81,
            0x360c0c80 if empty else 0x360c0c84, 0x7e10028b, 0x7daa0c80,
            0xbf880000 + len(body), *body, 0xbefe0314 if wave32 else 0xbefe0414,
            0xf800180f, 0x08080808, 0xbf810000)
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102, wave32=wave32)


def uniform_chain_program(wave32=False, empty=False, varying=False, nested=False):
    body = (0x7e120c08 if not varying else 0x7e120302, 0xd5510009, 0x03c9e509,
            0xd5540009, 0x02010109, 0x7e126709, 0x7e124909, 0x7c0412f2,
            0xbf860001, 0x7e100297, 0xbf800000)
    if nested:
        body = (*body[:7], 0xbe96037e if wave32 else 0xbe96047e, 0x7daa0e80, 0xbf880004,
                *body[7:], 0xbefe0316 if wave32 else 0xbefe0416)
    code = (0x7e0c0f02, 0x360e0c81, 0x360c0c80 if empty else 0x360c0c84, 0x7e10028b,
            0xbe94037e if wave32 else 0xbe94047e, 0x7daa0c80, 0xbf880000 + len(body),
            *body, 0xbefe0314 if wave32 else 0xbefe0414, 0xf800180f, 0x08080808, 0xbf810000)
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102, wave32=wave32,
                   user=[[0, 0, 1, 500, 8]], used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])


def guarded_scalar_program(export_value=()):
    # Quads with x & 4 clear skip both the scalar write and its vector use.
    code = (0xbe94047e, 0x7e0c0f02, 0x360c0c84, 0x7e10028b, 0x7daa0c80, 0xbf880002,
            0xbe800397, 0x7e100200, 0xbefe0414, *export_value, 0xf800180f, 0x08080808, 0xbf810000)
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)], [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102)


def guarded_branch_program(taken=True, escaping=False, immediate=False, common_restore=False):
    # Only quads with X bit two set execute the scalar comparison and branch.
    # The skipped branch must preserve v8's incoming value of eleven.
    inner = (0xbe800397 if taken else 0xbe80038b, 0xb4800017 if immediate else 0xbf069700,
             0xbf840003 if escaping else 0xbf840002 if common_restore else 0xbf840001, 0x7e100200, 0xbefd0380)
    code = (0xbe94047e, 0x7e0c0f02, 0x360c0c84, 0x7e10028b, 0x7daa0c80, 0xbf880005,
            *inner, 0xbefe0414, 0xf800180f, 0x08080808, 0xbf810000)
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102)


MASK_SELECTIONS = tuple(
    (f"mask_select_{int(condition)}_{int(invert)}_{int(narrow)}_{int(empty)}", condition, invert, narrow, empty)
    for condition in (False, True) for invert in (False, True) for narrow in (False, True) for empty in (False, True)
)
GUARDED_VCCS = tuple(
    (f"guarded_vcc_{int(taken)}_{int(narrow)}_{int(empty)}", taken, narrow, empty)
    for taken in (False, True) for narrow in (False, True) for empty in (False, True)
)
COMBINED_VCCS = tuple(
    (f"guarded_combine_{op}_{int(first)}_{int(second)}_{int(narrow)}_{int(empty)}_{int(firstlane)}",
     first, second, op, narrow, empty, firstlane)
    for op in ("and", "or", "xor", "andn", "select", "notor")
    for first in (False, True) for second in (False, True) for narrow in (False, True)
    for empty in (False, True) for firstlane in (False, True)
    if not empty or first and not second
)


def guarded_vcc_program(taken=True, wave32=False, empty=False, varying=False, escape=False):
    # Uniform data creates a predicate relative to selected lanes. A branch
    # may consume it only while the matching EXECZ guard proves nonempty EXEC.
    code = [0x7e0c0f02, 0x7e0e0f03, 0x360c0c80 if empty else 0x360c0c84,
            0x7e10028b, 0xbea8047e, 0x7daa0c80, 0xbf880000,
            0xbe860397 if taken else 0xbe86038b, 0xd4c20000,
            0x02012f07 if varying else 0x02012e06, 0x87ea007e]
    if not escape:
        code += [0xbf860001, 0x7e100297, 0xbf800000]
    code[6] |= len(code) - 7
    code += [0xbefe0428]
    if escape:
        code += [0xbf860001, 0x7e100297]
    code += [0xf800180f, 0x08080808, 0xbf810000]
    if wave32:
        masks = {0xbea8047e: 0xbea8037e, 0xbefe0428: 0xbefe0328, 0x87ea007e: 0x876a007e}
        code = [masks.get(word, word) for word in code]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x302, wave32=wave32)


def combined_vcc_program(first=True, second=False, op="and", wave32=False, empty=False, varying=False, escape=False,
                         firstlane=False, sgpr_select=False):
    # A root word supplies two uniform comparisons inside selected quads.
    # Their truth values remain dynamic until the draw binds that root word.
    code = [0x7e0c0f02, 0x7e0e0f03, 0x360c0c80 if empty else 0x360c0c84,
            0x7e10028b, 0xbea8047e, 0x7daa0c80, 0xbf880000, 0xbe860308,
            0xd4c20000, 0x02000c80 | int(first), 0xd4c20002,
            (0x02020e80 if varying else 0x02000c80) | int(second)]
    opcode = {"and": 0x87800200, "or": 0x88800200, "xor": 0x89800200,
              "andn": 0x8a800200, "select": 0x85800200, "notor": 0x88800200}[op]
    if op == "select":
        code += [0xbf068106]
    if op == "notor":
        code += [0x8980c100]
    code += [opcode, 0x87ea007e]
    if firstlane:
        code += [0xd501000a, 0x00012e91 if sgpr_select else 0x01a92e91, 0x7e0c050a, 0x7e100206]
    elif not escape:
        code += [0xbf860001, 0x7e100297, 0xbf800000]
    code[6] |= len(code) - 7
    code += [0xbefe0428]
    if escape:
        code += [0xbf860001, 0x7e100297]
    code += [0xf800180f, 0x08080808, 0xbf810000]
    if wave32:
        masks = {0xbea8047e: 0xbea8037e, 0xbefe0428: 0xbefe0328, 0x87ea007e: 0x876a007e,
                 opcode: opcode & ~(1 << 23), 0x8980c100: 0x8900c100}
        code = [masks.get(word, word) for word in code]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x302, wave32=wave32,
                   user=[[0, 0, 1, 500, 8]], used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])


def combined_vcc_result(first, second, op, clipped, firstlane):
    a, b = first != clipped, second != clipped
    flag = {"and": a and b, "or": a or b, "xor": a != b, "andn": a and not b,
            "select": a if not clipped else b, "notor": not a or b}[op]
    return 23 if flag else 17 if firstlane else 11


def carry_chain_program(wave32=False, sgpr=False, kind="add", bias=0, mode="full", missing=False, clobber=False, escape=False):
    mov = 0x300 if wave32 else 0x400
    code = [0xbea8007e | mov, 0xbefe097e if wave32 else 0xbefe0a7e,
            0x7e0c0f02, 0x4a0c0c80 | bias, 0x7e100281, 0x7e120280,
            0xd6ff0008, 0x02021106]
    if not missing:
        code += [0x7d8a0d06]
    if mode != "full":
        code += [0xbeaa007e | mov, 0x7e0e0f02, 0x360e0e80 if mode == "empty" else 0x360e0e81, 0x7daa0e80]
    dest = 20 if sgpr else 106
    if not missing:
        code += [(0xd70f0008 if kind == "add" else 0xd7100008) | dest << 8,
                 0x02018308 if kind == "add" else 0x02010308]
    if clobber:
        code += [0xbe950382]
    if kind == "add":
        code += [0xd5281409, 0x005212c1] if sgpr else [0x501212c1]
    else:
        code += [0xd5290009 | dest << 8, (dest << 18) | 0x00010109]
    if mode != "full":
        code += [0xbefe002a | mov]
    code += [0xbefe0028 | mov]
    if escape:
        code += [0x7e100214]
    code += [0xf800180f, 0x09080908, 0xbf810000]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x302, wave32=wave32)


CARRY_CHAINS = tuple((f"carry_chain_{int(narrow)}_{int(sgpr)}_{kind}_{bias}_{mode}", narrow, sgpr, kind, bias, mode)
                     for narrow in (False, True) for sgpr in (False, True) for kind in ("add", "sub")
                     for bias in (0, 24, 56) for mode in ("full", "odd", "empty"))


def guarded_carry_program(wave32=False, kind="sgpr", escape=False):
    mov = 0x300 if wave32 else 0x400
    code = [0xbea8007e | mov, 0xbefe097e if wave32 else 0xbefe0a7e,
            0x7e0c0f02, 0x7e10028b, 0x7d840d06]
    if kind == "sgpr":
        code += [0xbe96006a | mov]
    code += [0x360e0c84, 0xd4c50018, 0x02010107,
             0x877e187e if wave32 else 0x87fe187e, 0xbe94007e | mov, 0xbf880000]
    skip = len(code) - 1
    code += [0xbefe0014 | mov]
    if kind == "compact":
        code += [0x501010c1]
    else:
        code += [0xd70f1608 if kind == "sgpr" else 0xd70f6a08, 0x02018308]
    choose = [0xd5010008, 0x00592e8b if kind == "sgpr" else 0x01a92e8b]
    if not escape:
        code += choose
    code[skip] |= len(code) - skip - 1
    code += [0xbefe0028 | mov]
    if escape:
        code += choose
    code += [0xf800180f, 0x08080808, 0xbf810000]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102, wave32=wave32)


GUARDED_CARRIES = tuple((f"carry_guard_{int(narrow)}_{kind}", narrow, kind)
                        for narrow in (False, True) for kind in ("sgpr", "vcc", "compact"))


def pair_shift_program(op="left", wave32=False, bias=0, mode="full", missing=False):
    mov = 0x300 if wave32 else 0x400
    dst = 8 if wave32 else 10
    code = [0xbea8007e | mov, 0xbefe097e if wave32 else 0xbefe0a7e,
            0x7e0c0f02, 0x4a0c0c80 | bias, 0x7e1002ff, 0x12345678]
    if not missing:
        code += [0x7e1202ff, 0x89abcdef]
    code += [0x7e14028b, 0x7e16028d]
    if mode != "full":
        code += [0xbeaa007e | mov, 0x7e0e0f02, 0x360e0e80 if mode == "empty" else 0x360e0e81, 0x7daa0e80]
    shift = {"left": 0xd6ff0000, "right": 0xd7000000, "arith": 0xd7010000}[op]
    code += [shift | dst, 0x02021106]
    if mode != "full":
        code += [0xbefe002a | mov]
    code += [0xbefe0028 | mov, 0xf800180f, dst | (dst+1)<<8 | dst<<16 | (dst+1)<<24, 0xbf810000]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x302, wave32=wave32)


PAIR_SHIFTS = tuple((f"pair_shift_{op}_{int(narrow)}_{bias}_{mode}", op, narrow, bias, mode)
                    for op in ("left", "right", "arith") for narrow in (False, True)
                    for bias in (0, 24, 56, 64) for mode in ("full", "odd", "empty"))


def lane_waterfall_program(kind="numeric", wave32=False, mode="full", counter=False, escape=False, cross=False, implicit=False, counterk=False, vcc_carry=False, escape_read=False, changed_coords=False, partial_coords=False, stale_driver=False):
    mov = 0x300 if wave32 else 0x400
    nested = kind == "heapimplicit" and mode == "full"
    joined = mode in ("joined", "mixed")
    code = [0xbea8007e | mov, 0xbefe097e if wave32 else 0xbefe0a7e]
    if kind in ("heap", "heapimplicit"):
        code += [0xbe980309, 0xbe990380, *SAMPLER_PIXEL_CODE[4:10 if partial_coords or nested or joined else 14]]
    elif kind == "implicit":
        code += [0xbe980309, 0xbe990380, *SAMPLER_PIXEL_CODE[4:10]]
    elif kind == "sample":
        code += list(SAMPLER_PIXEL_CODE[:10])
    elif kind == "cbv":
        code += list(PIXEL_CODE[:5])
    code += [0x7e0c0f02, 0x360c0c81 if kind in ("heap", "heapimplicit") else 0x360c0c83, 0x7e10028b, 0xbe9e0380, 0xbeaa007e | mov]
    if joined:
        # A root constant selects an X or Y strip. Define UVs on the joined
        # mask before narrowing to odd rows. The negative case omits WQM on Y.
        wqm = 0xbefe097e if wave32 else 0xbefe0a7e
        code += [0xbf068008, 0xbf850005, 0x7e0e0f02, 0x360e0e84, 0x7daa0e80, wqm, 0xbf820004, 0x7e0e0f03]
        if mode == "joined":
            code += [0x360e0e84, 0x7daa0e80, wqm]
        else:
            code += [0x360e0e81, 0x7d8a0e80, 0x877e6a7e if wave32 else 0x87fe6a7e]
    if nested or kind == "implicit" and mode == "odd":
        # Coordinates first exist in the selected whole quads, including helpers.
        code += [0x7e0e0f02, 0x360e0e90, 0x7da40e80,
                 0xbefe097e if wave32 else 0xbefe0a7e]
    if kind in ("implicit", "heapimplicit") and not partial_coords:
        code += [0x7e080302, 0x7e0a02f0]
    if mode != "full":
        code += [0x7e0e0f03 if joined else 0x7e0e0f02, 0x360e0e80 if mode == "empty" else 0x360e0e81, 0x7daa0e80, 0xbf880000]
        skip = len(code) - 1
    if partial_coords:
        code += [0x7e080302, 0x7e0a02f0]
    # Place the driver just past the four sampler words and the table base.
    driver = 26 if kind == "heapimplicit" and mode == "odd" else 44
    code += [0xbe80007e | (driver << 16) | mov]
    if vcc_carry:
        code += [0x7e120297, 0x7d840d06]
    if nested:
        # Outer key y&1, inner key (x^y)&1. Recombining both must select x&1.
        code += [0x7e0e0f03, 0x360e0e81, 0x3a0c0d07, 0x7d8a0e80, 0xbeb2007e | mov]
        outer_head = len(code)
        code += [0x7e400507, 0x7da40e20, 0xbeb4007e | mov, 0xbe80007e | (driver << 16) | mov]
    head = len(code)
    if kind == "implicit" and mode == "odd":
        code += [0xbefd0380]  # s_mov_b32 null, 0 at the branch target
    code += [0x7e000506, 0x7da40c00]
    if nested:
        code += [0x89002000]  # s_xor_b32 s0, s0, s32
    if kind == "reset":
        code += [0xbe9e0380, 0xb79e0001, 0x7e10021e]
    elif counterk:
        code += [0xb79e0001, 0x7e10021e]
    elif vcc_carry:
        code += [0x0210128b, 0x7d840c80]
    elif counter:
        code += [0x801e811e, 0x7e10021e]
    elif cross:
        code += [0xd8d48000, 0x08000006]
    elif kind in ("heap", "heapimplicit"):
        code += [0x8f028500, 0xf40c010c, 0x04000000, 0xf0800108 if kind == "heapimplicit" else 0xf09c0108, 0x00a10804]
    elif kind == "cbv":
        code += [0x8f028200, 0xf4200082, 0x04000000, 0x4a101002]
    elif kind == "implicit":
        code += [0xf40c010c, 0xfa000000, 0xf0800108, 0x00a10804]
    elif kind == "sample":
        code += [0x7e080200, 0x7e080d04, 0x7e0a02ff, 0x3e800000,
                 0xd54b0004, 0x03fe0b04, 0x3e000000, 0x7e0a02f0, 0xf0800108 if implicit else 0xf09c0108, 0x00a10804]
    else:
        code += [0x93028700, 0x4a101002]
    if changed_coords:
        code += [0x7e0802f0]
    tail = (0xbe804700 if wave32 else 0xbe803a00) | (driver << 16) | driver
    code += [tail + (2 << 16) if stale_driver else tail]
    latch = len(code)
    code += [0xbf890000 | ((head - latch - 1) & 0xffff)]
    if nested:
        code += [0xbefe0034 | mov, 0xbeb24732 if wave32 else 0xbeb23a32]
        code += [0xbf890000 | ((outer_head - len(code) - 1) & 0xffff)]
    if mode != "full":
        code[skip] |= len(code) - skip - 1
    code += [0xbefe002a | mov, 0xbefe0028 | mov]
    if nested:
        code += [0x0210108b]  # v_cndmask_b32 v8, 11, v8, incoming VCC
    if escape_read:
        code += [0x7e000506, 0x7e100200]
    if escape:
        code += [0x7e100200]
    code += [0xf800180f, 0x08080808, 0xbf810000]
    kw = dict(user=[[0, 0, 1, 500, 8], [5, 0, 1, 0, 9]],
              used=[[2, 0, 500, 0, 0x804], [0x401, 0, 0, 0, 0]],
              bindings=[[2, 0, 500, 500], [1, 0, 0, 0]], features=1 << 25) if kind in ("heap", "heapimplicit") else dict(user=SAMPLER_PIXEL_USER, used=SAMPLER_PIXEL_USED, bindings=SAMPLER_PIXEL_RESOURCES) if kind in ("sample", "implicit") else (
        dict(user=PIXEL_USER, used=[[0x302, 16, 5, 0, 0x10904]], bindings=[[2, 1, 5, 5]]) if kind == "cbv" else {})
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x302, wave32=wave32, **kw)


LANE_WATERFALLS = tuple((f"{'sample_heap_' if kind in ('heap', 'heapimplicit') else 'sample_' if kind in ('sample', 'implicit') else ''}waterfall_lane_{kind}_{int(narrow)}_{mode}", kind, narrow, mode)
                        for kind in ("numeric", "cbv", "sample", "heap", "reset", "implicit", "heapimplicit") for narrow in (False, True)
                        for mode in (("full", "odd", "empty", "joined") if kind == "heapimplicit" else ("full", "odd", "empty")))


def private_sampler_layout_program(looped=False):
    # Original byte order sees the linear state first. Execution of the late
    # arm sees point first; relocation must retain the runtime's original slots.
    code = [0xbe9e0308, *SAMPLER_PIXEL_CODE[:4], *SAMPLER_PIXEL_CODE[10:14], 0x7e10028b,
            0xbf06801e, 0xbf850000]
    choose = len(code) - 1
    common = len(code)
    code += [*SAMPLER_PIXEL_CODE[4:10], 0xf09c0108, 0x00a10704, 0xbf820000]
    skip = len(code) - 1
    late = len(code)
    point = [0x10000000 if w == 0x18500000 else w for w in SAMPLER_PIXEL_CODE[4:10]]
    code += [*point, 0xf09c0108, 0x00a10804]
    back = len(code)
    code += [0xbf820000 | ((common - back - 1) & 0xffff)]
    join = len(code)
    if looped:
        code += [0xbe9e0380, 0x4a101081, 0x801e811e, 0xbf06831e, 0xbf84fffc]
    code += [0xf800180f, 0x08070807, 0xbf810000]
    code[choose] |= late - choose - 1
    code[skip] |= join - skip - 1
    return program(0, code, [], [("SV_Target", 0, 64, 1, 0, 15, 0)],
                   user=[*SAMPLER_PIXEL_USER, [0, 0, 1, 500, 8]],
                   used=[*SAMPLER_PIXEL_USED, [2, 0, 500, 0, 0x804]],
                   bindings=[*SAMPLER_PIXEL_RESOURCES, [1, 0, 1, 1], [2, 0, 500, 500]])


def uniform_waterfall_program(wave32=False, scalar_latch=False, varying=False, clobber=False):
    mov = 0x300 if wave32 else 0x400
    code = [0xbea8007e | mov, 0xbefe097e if wave32 else 0xbefe0a7e, 0xbeaa007e | mov,
            0xbeac007e | mov, 0x7e10028b, 0x7e0c0f02 if varying else 0x7e0c0208, 0xbe9e0380]
    head = len(code)
    code += [0x7e000506, 0x7da40c00, 0x4a101087, 0x801e811e]
    if clobber:
        code += [0xbeac0380]
    code += [0xbeac472c if wave32 else 0xbeac3a2c]
    latch = len(code)
    code += [(0xbf850000 if scalar_latch else 0xbf890000) | ((head - latch - 1) & 0xffff),
             0xbefe0028 | mov, 0x7e12021e, 0x7e140200, 0xf800180f, 0x080a0908, 0xbf810000]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x302, wave32=wave32,
                   user=[[0, 0, 1, 500, 8]], used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])


def shrinking_quad_validity_program(wave32=False, fresh=True):
    mov = 0x300 if wave32 else 0x400
    # Opcode destinations below are ordinary SGPR pairs, not VCC.
    and_exec = 0x877e0000 if wave32 else 0x87fe0000
    andn = 0x8a280000 if wave32 else 0x8aa80000
    wqm44 = 0xbeac0928 if wave32 else 0xbeac0a28
    code = [0xbea8007e | mov, 0xbefe097e if wave32 else 0xbefe0a7e, 0xbeaa007e | mov,
            0x7e0c0f02, 0x360c0c81, 0x7daa0c80, andn | 0x7e28, 0xbf840000]
    first = len(code) - 1
    code += [wqm44, and_exec | 0x2c2a]
    if fresh:
        code += [0x7e100297]
    code += [0xbeae007e | mov, 0x7e0c0f02, 0x360c0c84, 0x7daa0c80, andn | 0x7e28, 0xbf840000]
    second = len(code) - 1
    code += [wqm44, and_exec | 0x2c7e, wqm44, and_exec | 0x2c2a, 0x7e120308, 0xbefe0028 | mov,
             0xf800180f, 0x09090909, 0xbf810000]
    null = len(code)
    code += [0xbefe0028 | mov, 0xf8001890, 0, 0xbf810000]
    for at in (first, second):
        code[at] |= null - at - 1
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x302, wave32=wave32)


def accumulated_validity_program(wave32=False, missing=False, partial=False):
    mov = 0x300 if wave32 else 0x400
    code = [0xbea8007e | mov, 0xbefe097e if wave32 else 0xbefe0a7e, 0xbeaa007e | mov,
            0x7e0c0f02, 0x360c0c81, 0x7e0e0f03, 0x360e0e81,
            0x7daa0c80]
    if not missing:
        code += [0x7e101502] if partial else [0x7e100297]
    code += [0xbeac007e | mov, 0xbefe002a | mov, 0x7da40e80, 0xbf880002, 0xbe9e0381, 0x7e10029f,
             0xbefe002a | mov, 0xbefe002c | mov, 0x7e120308, 0xf800180f, 0x09090909, 0xbf810000]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 3)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x302, wave32=wave32)


def covered_alu_program(wave32=False, missing=False, exchange=False, kill=False, observe=False):
    mov = 0x300 if wave32 else 0x400
    code = [0xbea8007e | mov]
    if not missing:
        code += [0x7e140302]  # v10 receives position.x only in covered lanes
    code += [0xbefe097e if wave32 else 0xbefe0a7e, 0x561404f2, 0x7e160f0a]
    if exchange:
        code += [0xd8d48000, 0x0b00000b]  # a helper could supply an undefined v11
    if kill:
        code += [0x7da8168f, 0x8a287e28 if wave32 else 0x8aa87e28, 0xbf840000]
        skip = len(code) - 1
        if observe:
            code += [0xbeaa007e | mov]
    code += [0xbefe0028 | mov, 0xf800180f, 0x0b0b0b0b, 0xbf810000]
    if kill:
        code[skip] |= len(code) - skip - 1
        code += [0xbefe0028 | mov, 0xf8001890, 0, 0xbf810000]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102, wave32=wave32)


def strongest_definition_program(wave32=False, missing_word=False):
    mov = 0x300 if wave32 else 0x400
    code = [0xbea8007e | mov, 0xbefe097e if wave32 else 0xbefe0a7e,
            0x7e0c0f02, 0x360e0c84, 0x7e10028b, 0x7daa0e80, 0x7e121502,
            0xbeac007e | mov, 0x360e0c81, 0x7daa0e80]
    if not missing_word:
        code += [0x7e120302]
    code += [0xbeae007e | mov, 0x360e0c82, 0x7daa0e80,
             0x877e7e2e if wave32 else 0x87fe7e2e, 0xbefe002e | mov,
             0x7e100309, 0xbefe0028 | mov, 0xf800180f, 0x08080808, 0xbf810000]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102, wave32=wave32)


def nested_partial_program(wave32=False, bad_word=False, bad_high=False):
    mov = 0x300 if wave32 else 0x400
    code = [0xbea8007e | mov, 0xbefe097e if wave32 else 0xbefe0a7e,
            0xbeaa007e | mov, 0x7e0c0f02, 0x360e0c84, 0x7e10028b,
            0x7daa0e80, 0xbf880000, 0x7e121502]
    outer = 7
    code += [0x7e100309] if bad_word else [0x7e1016f9, 0x00050609] if bad_high else [0x7e101709]
    code[outer] |= len(code) - outer - 1
    code += [0x8a7e7e2a if wave32 else 0x8afe7e2a,
             0x360e0c81, 0xbeac007e | mov, 0x7daa0e80, 0xbf880001,
             0x7e10029f, 0xbefe002c | mov, 0xbefe002a | mov,
             0xbefe0028 | mov, 0xf800180f, 0x08080808, 0xbf810000]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102, wave32=wave32)


def scheduled_kill_program(wave32=False, empty=False):
    # The selected lanes write v7 before their removal. A surviving neighbor
    # can read that value after the shader restores whole-quad execution.
    mov = 0x300 if wave32 else 0x400
    wqm = 0x900 if wave32 else 0xa00
    and_mask = 0x877e0000 if wave32 else 0x87fe0000
    parity = (0x7e0c0280,) if empty else (0x7e0c0f02, 0x360c0c81)
    code = (0xbe84007e | mov, 0xbefe007e | wqm, *parity, 0x7e0e028b, 0xbe80007e | mov,
            0x7da40c80, 0x7e0e0297, 0x8a047e04 if wave32 else 0x8a847e04, 0xbf840008,
            0xbe8a0004 | wqm, and_mask | 0x0a00, 0x7e0802fa, 0xff0cb107, and_mask | 0x047e,
            0xf800180f, 0x04040404, 0xbf810000, 0xbefe0004 | mov, 0xf8001890, 0, 0xbf810000)
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102, wave32=wave32)


def guarded_discard_program(wave32=False, mode="mixed", side_effect=False):
    # Empty EXEC skips the subtraction. Both surviving paths restore the
    # saved quad mask before exporting the surviving lane values.
    mov = 0x300 if wave32 else 0x400
    wqm = 0x900 if wave32 else 0xa00
    and_exec = 0x877e0000 if wave32 else 0x87fe0000
    predicate = {"none": 0x7e0c0281, "all": 0x7e0c0280, "mixed": 0x360c0c81, "shared": 0x360c0c81}[mode]
    # A separate uniform edge enters the same subtraction with all lanes selected.
    shared = (0xbf068008, 0xbf850003) if mode == "shared" else ()
    code = [0xbe84007e | mov, 0xbefe007e | wqm, 0xbe80007e | mov,
            0x7e100297, 0x7e12029f, 0x7e1402af, 0x7e0c0f02, predicate, *shared,
            0x7da40c80, 0xbf890001, 0xbf820005,
            0x8a047e04 if wave32 else 0x8a847e04, 0xbf84000d,
            0xbe8e0004 | wqm, and_exec | 0x0e7e, 0xbf820002,
            (0xbe840080 | mov) if side_effect else 0xbf820001, 0xbf800000,
            0xbe8e0004 | wqm, and_exec | 0x0e00, and_exec | 0x047e,
            0xf800000f, 0x0a090806, 0xf800181f, 0x0608090a, 0xbf810000,
            0xbefe0004 | mov, 0xf8001890, 0, 0xbf810000]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", k, 64, 1, k, 15, 0) for k in range(2)], enabled=0x102, wave32=wave32,
                   user=[[0, 0, 1, 500, 8]], used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])


def scheduled_retire_program(wave32=False, empty=False):
    mov = 0x300 if wave32 else 0x400
    parity = 0x360c0c80 if empty else 0x360c0c81
    code = (0xbea8007e | mov, 0xbefe097e if wave32 else 0xbefe0a7e,
            0xbe8e007e | mov, 0x7e0c0f02, parity, 0x7e10028b,
            0x7da40c80, 0x7e100297, 0x8a0e7e0e if wave32 else 0x8a8e7e0e,
            0xbf840002, 0xbefe000e | mov, 0x7e10029f,
            0xbefe0028 | mov, 0xf800180f, 0x08080808, 0xbf810000)
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102, wave32=wave32)


def alias_guard_program(wave32=False, mode="quad", borrowed=False, escape=False, clobber=False, firstlane=False):
    mov = 0x300 if wave32 else 0x400
    mask = {"quad": 4, "odd": 1, "empty": 0}[mode]
    code = [0xbea8007e | mov, 0xbefe097e if wave32 else 0xbefe0a7e,
            0x7e0c0f02, 0x360e0c80 | mask, 0x7e10028b]
    if firstlane:
        code += [0x7e12028b]
    if borrowed:
        code += [0xbe94007e | mov]
    code += [0x7d8a0e80, 0x877e6a7e if wave32 else 0x87fe6a7e]
    if not borrowed:
        code += [0xbe94007e | mov]
    code += [0xbf880000]
    skip = len(code) - 1
    if clobber:
        code += [0xbe950382]
    # Write the mask immediately below s20, using the guest comparison width.
    code += [0xd4010000 | (19 if wave32 else 18), 0x00020c80]
    code += [0xbefe0014 | mov]
    code += [0x7e120297, 0x7e380509, 0x7e10021c] if firstlane else [0x7e100297]
    code += [0xbe9e039f]
    code[skip] |= len(code) - skip - 1
    code += [0xbefe0028 | mov]
    if escape:
        code += [0x7e10021e]
    code += [0xf800180f, 0x08080808, 0xbf810000]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102, wave32=wave32)


def joined_validity_program(wave32=False, half=False, missing=False, widen=False):
    mov = 0x300 if wave32 else 0x400
    code = [0xbea8007e | mov, 0xbefe097e if wave32 else 0xbefe0a7e,
            0x7e0c0f02, 0x7e10028b, 0xbf068008, 0xbf850000]
    choose = len(code) - 1
    code += [0x360e0c81, 0x7daa0e80, 0xbe94007e | mov,
             0x7e121502 if half else 0x7e120302, 0x897e7e7e if wave32 else 0x89fe7e7e, 0xbf820000]
    leave = len(code) - 1
    code[choose] |= len(code) - choose - 1
    code += [0x360e0c82, 0x7daa0e80, 0xbe94007e | mov]
    if not missing:
        code += [0x7e121502 if half else 0x7e120302]
    code += [0x897e7e7e if wave32 else 0x89fe7e7e]
    code[leave] |= len(code) - leave - 1
    code += [0xbefe0028 | mov if widen else 0xbefe0014 | mov,
             0x7e101709 if half else 0x7e100309, 0xbefe0028 | mov,
             0xf800180f, 0x08080808, 0xbf810000]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102, wave32=wave32,
                   user=[[0, 0, 1, 500, 8]], used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])


def partial_mask_restore_program(wave32=False, missing=False, high=False, full_word=False):
    mov = 0x300 if wave32 else 0x400
    code = [0xbea8007e | mov, 0xbefe097e if wave32 else 0xbefe0a7e,
            0x7e0c0f02, 0x360e0c84, 0x7e10028b, 0x7daa0e80, 0xbf880000]
    skip = len(code) - 1
    if not missing:
        code += [0x7e121502]
    code += [0xbeac007e | mov, 0x360e0c81, 0x7daa0e80, 0x7e100297,
             0x877e7e2c if wave32 else 0x87fe7e2c, 0xbefe002c | mov]
    code += [0x7e100309] if full_word else [0x7e1016f9, 0x00050609] if high else [0x7e101709]
    code[skip] |= len(code) - skip - 1
    code += [0xbefe0028 | mov, 0xf800180f, 0x08080808, 0xbf810000]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102, wave32=wave32)


def sdwa_compare_program(wave32=False, kind="byte", mode="full", missing=False):
    # Upper garbage must not enter a selected byte/word comparison. CMPX
    # changes EXEC only, and its guest restore preserves the unselected 11.
    mov = 0x300 if wave32 else 0x400
    code = [0xbea8007e | mov, 0xbefe097e if wave32 else 0xbefe0a7e,
            0x7e0c0f02, 0x360c0c83, 0x38100cff, 0xdeadbe80 if kind == "signed" else 0xdeadbe00,
            0x7e0c0308, 0x7e10028b]
    if not missing:
        code += [0x7e0e02ff, 0xbeef0002]
    if mode != "full":
        code += [0x36120c80 if mode == "empty" else 0x36120c81,
                 0x7daa1280]
    if kind == "arms":
        # Both halves of the saved mask initialize v12. The SDWA comparison
        # in the first arm selects a byte before writing its SGPR predicate.
        code += [0xbeaa007e | mov, 0x36120c82, 0x7daa1280,
                 0x7d840ef9, 0x04009406, 0xd501000c, 0x00512e8b,
                 0x8a7e7e2a if wave32 else 0x8afe7e2a, 0x7e18028b,
                 0xbefe002a | mov, 0x7e10030c]
    elif kind == "select":
        code += [0xbeaa007e | mov, 0xbe9b0382, 0x7da236f9, 0x86000006,
                 0x7e100297, 0xbefe002a | mov]
    elif kind == "signed":
        code += [0xbe9b03ff, 0xffffff82, 0x7d0236f9, 0x86080006, 0xd5010008, 0x01a92e8b]
    elif kind == "saved":
        code += [0x7d840ef9, 0x04009406, 0xd5010008, 0x00512e8b]
    else:
        code += [0x7d840ef9, 0x04000006, 0xd5010008, 0x01a92e8b]
    code += [0xbefe0028 | mov, 0xf800180f, 0x08080808, 0xbf810000]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102, wave32=wave32)


SDWA_COMPARES = tuple((f"sdwa_compare_{int(narrow)}_{kind}_{mode}", narrow, kind, mode)
                      for narrow in (False, True) for kind in ("byte", "saved", "select", "signed", "arms")
                      for mode in ("full", "odd", "empty"))


def narrow_compare_program(wave32=False, kind="half", bad=False):
    mov = 0x300 if wave32 else 0x400
    code = [0xbea8007e | mov, 0xbefe097e if wave32 else 0xbefe0a7e, 0x7e100297]
    if kind == "pair":
        code += [0x7e100280]
        if not bad:
            code += [0x7e120f02]
        code += [0x7dca1080, 0x7e100297, 0x0210108b]
    else:
        code += [0x7e121502]
        if bad:
            code += [0x7e1416f9, 0x00050609]
        if kind == "select":
            code[2] = 0x7e10028b
            code += [0xbeaa007e | mov, 0x7db212f0, 0x7e100297, 0xbefe002a | mov]
        elif kind == "saved":
            code += [0xd4c90014, 0x020212f0, 0xd5010008, 0x00512e8b]
        else:
            code += [0x7d9212f0, 0x0210108b]
    code += [0xbefe0028 | mov, 0xf800180f, 0x08080808, 0xbf810000]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x302, wave32=wave32)


NARROW_COMPARES = tuple((f"narrow_compare_{int(narrow)}_{kind}", narrow, kind)
                        for narrow in (False, True) for kind in ("half", "saved", "select", "pair"))


def dimensional_load_program(dim=2, wave32=False, mode="full", heap=False, missing=False):
    mov = 0x300 if wave32 else 0x400
    code = [0xbea8007e | mov, 0xbefe097e if wave32 else 0xbefe0a7e]
    if heap:
        code += [0xbe980309, 0xbe990380, 0x8f028508, 0xf40c010c, 0x04000000]
    else:
        code += list(SAMPLER_PIXEL_CODE[:4])
    code += [0x7e0c0f02, 0x36080c81, 0x7e0a0f03, 0x360a0a81]
    if dim == 2 and not missing:
        code += [0x2c0c0c81, 0x360c0c81]
    elif dim == 2:
        code += [0x7e0c029f]
    code += [0x7e10028b]
    if mode != "full":
        code += [0x7e120f02, 0x36121280 if mode == "empty" else 0x36121281,
                 0xbeaa007e | mov, 0x7daa1280, 0xbf880000]
        skip = len(code) - 1
    code += [0xf0000100 | dim << 3, 0x00010804 if not missing else 0x00010818]
    code += [0x06101080]
    if mode != "full":
        code[skip] |= len(code) - skip - 1
        code += [0xbefe002a | mov]
    code += [0xbefe0028 | mov, 0xf800180f, 0x08080808, 0xbf810000]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 3)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x302, wave32=wave32,
                   user=[[0, 0, 1, 500, 8], [5, 0, 1, 0, 9]] if heap else SAMPLER_PIXEL_USER,
                   used=[[2, 0, 500, 0, 0x804], [0x401, 0, 0, 0, 0]] if heap else SAMPLER_PIXEL_USED,
                   bindings=[[2, 0, 500, 500], [1, 0, 0, 0]] if heap else SAMPLER_PIXEL_RESOURCES,
                   features=1 << 25 if heap else 0)


DIMENSIONAL_LOADS = tuple((f"sample_{'heap_' if heap else ''}load_{kind}_{int(narrow)}_{mode}", dim, narrow, mode, heap)
                         for kind, dim in (("line", 0), ("volume", 2)) for narrow in (False, True)
                         for mode in ("full", "odd", "empty") for heap in (False, True))


def dimensional_sample_program(dim=0, wave32=False, mode="full", mismatch=False):
    mov = 0x300 if wave32 else 0x400
    code = [0xbea8007e | mov, 0xbefe097e if wave32 else 0xbefe0a7e,
            *SAMPLER_PIXEL_CODE[:14], 0x7e0c02ff, 0x3f400000, 0x7e10028b]
    if mode != "full":
        code += [0x7e120f02, 0x36121280 if mode == "empty" else 0x36121281,
                 0xbeaa007e | mov, 0x7daa1280, 0xbf880000]
        skip = len(code) - 1
    code += [0xf09c0100 | dim << 3, 0x00a10804]
    if mode != "full":
        code[skip] |= len(code) - skip - 1
        code += [0xbefe002a | mov]
    code += [0xbefe0028 | mov, 0xf800180f, 0x08080808, 0xbf810000]
    if mismatch:
        code[code.index(0xf09c0100 | dim << 3)] ^= 1 << 3
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x302, wave32=wave32,
                   user=SAMPLER_PIXEL_USER, used=SAMPLER_PIXEL_USED, bindings=SAMPLER_PIXEL_RESOURCES)


DIMENSIONAL_SAMPLES = tuple((f"sample_{kind}_{int(narrow)}_{mode}", dim, narrow, mode)
                           for kind, dim in (("line", 0), ("volume", 2))
                           for narrow in (False, True) for mode in ("full", "odd", "empty"))


def guarded_rounding_program(wave32=False, mode="odd", escape=False):
    mov = 0x300 if wave32 else 0x400
    save = 0x3c00 if wave32 else 0x2400
    code = [0xbea8007e | mov, 0xbefe097e if wave32 else 0xbefe0a7e,
            0x7e0c0f02, 0x7e1202ff, 0x3c00, 0x7e1002ff, 0x3f801c00, 0xba800881, 3,
            0x360e0c84, 0x7d8a0e80, 0xbe94006a | save, 0xbf880000]
    outer = len(code) - 1
    code += [0x360e0c81, 0x7d8a0e80 if mode == "odd" else 0x7d840e82 if mode == "empty" else 0x7d840d06,
             0xbe96006a | save, 0xbf880000]
    inner = len(code) - 1
    code += [0xba800881, 0, 0x7e121508]
    end = len(code)
    code[outer] |= end - outer - 1
    code[inner] |= end - inner - 1
    code += [0xbefe0014 | mov]
    if escape:
        code += [0x7e121508]
    code += [0xbefe0028 | mov, 0x7e141709, 0xf800180f, 0x0a0a0a0a, 0xbf810000]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102, wave32=wave32)


GUARDED_ROUNDING = tuple((f"round_guard_{int(narrow)}_{mode}", narrow, mode)
                         for narrow in (False, True) for mode in ("odd", "quad", "empty"))


def array_comparison_program(wave32=False, mode="full", nsa=False, missing_layer=False):
    at = SAMPLER_PIXEL_CODE.index(0xf09c0108)
    sampler = tuple(0xb0143092 if w == 0xb0140092 else w for w in SAMPLER_PIXEL_CODE[:at])
    code = [0xbe90030a, *sampler, 0xbea8037e if wave32 else 0xbea8047e,
            0x7e0602ff, 0x3e800000, 0x7e0802f0, 0x7e100287]
    if not missing_layer:
        code += [0x7e0c0c10]
    if mode != "full":
        code += [0x7e0e0f02, 0x360e0e81, 0x7daa0e80 if mode == "odd" else 0x7da40e82,
                 0xbf880003 if nsa else 0xbf880002]
    code += [0xf0bc012a if nsa else 0xf0bc0128, 0x00a10803]
    if nsa:
        code += [0x00060504]
    code += [0xbefe0328 if wave32 else 0xbefe0428, 0xf8001801, 8, 0xbf810000]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 1, 0)], enabled=0x102, wave32=wave32,
                   user=[*SAMPLER_PIXEL_USER, [0, 0, 1, 500, 0x10a]],
                   used=[*SAMPLER_PIXEL_USED, [2, 0, 500, 0, 0x10a04]],
                   bindings=[*SAMPLER_PIXEL_RESOURCES, [2, 0, 500, 500]])


ARRAY_COMPARISONS = tuple((f"sample_array_compare_{int(narrow)}_{mode}_{int(nsa)}", narrow, mode, nsa)
                          for narrow in (False, True) for mode in ("full", "odd", "empty")
                          for nsa in (False, True))


def half_conversion_program(wave32=False, mode="low", value=0x3fc00000):
    code = [0x7e1002ff, value, 0x7e121508]
    if mode == "move":
        code += [0x7e160309, 0x7e14170b, 0xf800180f, 0x0a0a0a0a, 0xbf810000]
    elif mode == "bad_move":
        code += [0x7e160309, 0xf800180f, 0x0b0b0b0b, 0xbf810000]
    elif mode == "pack":
        code += [0x7e1002ff, 0x40200000, 0x7e1214f9, 0x00061508,
                 0x7e141709, 0x7e1616f9, 0x00050609,
                 0xf800180f, 0x08090b0a, 0xbf810000]
    elif mode == "bad_full":
        code += [0xf800180f, 0x09090909, 0xbf810000]
    else:
        code += [0x7e1416f9, 0x00050609] if mode == "bad_high" else [0x7e141709]
        code += [0xf800180f, 0x0a0a0a0a, 0xbf810000]
    return program(0, code, [], [("SV_Target", 0, 64, 1, 0, 15, 0)], wave32=wave32)


HALF_CONVERSIONS = tuple((f"half_convert_{int(narrow)}_{mode}_{value}", narrow, mode, value)
                         for narrow in (False, True) for mode in ("low", "move", "pack")
                         for value in (0x3fc00000, 0xc0200000, 0x33800000, 0x477fe000))


def loop_uniformity_program(wave32=False, selected_update=True):
    mov = 0x300 if wave32 else 0x400
    code = [0xbea8007e | mov, 0xbefe097e if wave32 else 0xbefe0a7e,
            0x7e10028b, 0x7e0c0f02, 0x360c0c81, 0xbe9e0380]
    head = len(code)
    code += [0x7e000508, 0x7e120200, 0xbeaa007e | mov]
    if selected_update:
        code += [0x7daa0c80]
    code += [0x4a101081, 0xbefe002a | mov, 0x801e811e, 0xbf06821e]
    latch = len(code)
    code += [0xbf840000 | ((head - latch - 1) & 0xffff),
             0xbefe0028 | mov, 0xf800180f, 0x09090909, 0xbf810000]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102, wave32=wave32)


def unskipped_chain_program(wave32=False, mode="full", clobber=False):
    mov = 0x300 if wave32 else 0x400
    code = [0xbea8007e | mov, 0xbefe097e if wave32 else 0xbefe0a7e,
            0x7e10028b, 0x7e0c0f02, 0x7e0e0f03,
            0x360c0c80 if mode == "first_empty" else 0x360c0c84,
            0x360e0e80 if mode == "second_empty" else 0x360e0e81,
            0xbeaa007e | mov, 0x7daa0c80, 0x7e100297, 0xbeac007e | mov,
            0x7daa0e80, 0x7e10029f]
    if clobber:
        code += [0xbeaa038b if wave32 else 0xbeab038b]
    code += [0xbefe002a | mov, 0xbefe0028 | mov, 0xf800180f, 0x08080808, 0xbf810000]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 3)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x302, wave32=wave32)


UNSKIPPED_CHAINS = tuple((f"unskipped_chain_{int(narrow)}_{mode}", narrow, mode)
                         for narrow in (False, True) for mode in ("full", "first_empty", "second_empty"))


def terminal_export_program(wave32=False, mode="odd", targets=1, vm=True, earlier=False, restore=False, expand=False):
    mov = 0x300 if wave32 else 0x400
    code = [0xbea8007e | mov, 0xbefe097e if wave32 else 0xbefe0a7e,
            0x7e100297, 0x7e12029f, 0x7e1402af,
            0x7e0c0281 if mode == "full" else 0x7e0c0280 if mode == "empty" else 0x7e0c0f02]
    if mode == "odd":
        code += [0x360c0c81]
    if earlier:
        code += [0xf800000f, 0x08080808]
    code += [0x7daa0c80]
    if expand:
        code += [0xbefe097e if wave32 else 0xbefe0a7e]
    for target in range(int(earlier), targets):
        last = target == targets - 1
        code += [0xf800000f | target << 4 | (0x1800 if last and vm else 0), 0x01010101 * (8 + target)]
        if restore and target == 0:
            code += [0xbefe0028 | mov]
    code += [0xbf810000]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", k, 64, 1, k, 15, 0) for k in range(targets)], enabled=0x102, wave32=wave32)


TERMINAL_EXPORTS = tuple((f"terminal_export_{targets}_{int(narrow)}_{int(expand)}_{mode}", narrow, mode, targets, expand)
                         for targets in (1, 3) for narrow in (False, True) for expand in (False, True) for mode in ("full", "odd", "empty"))


def nested_live_program(wave32=False, empty=False, escape=False, bad_null=False):
    mov = 0x300 if wave32 else 0x400
    and_op = 0x87000000 if wave32 else 0x87800000
    code = [0xbe890380, 0xf4080004, 0xfa000000,
            0xbe9c007e | mov, 0xbefe097e if wave32 else 0xbefe0a7e, 0xbe9e007e | mov,
            0x7e10028b, 0x7e0c0f02, 0x360c0c83, 0x7e0e0f03, 0x360e0e81,
            0x7da40c84 if empty else 0x7da40c81, 0xbf880008,
            0xf4200400, 0xfa000000, 0x7d840e10,
            0xbe943c6a if wave32 else 0xbe94246a,
            0x8a1c7e1c if wave32 else 0x8a9c7e1c, 0xbf840007,
            and_op | 0x7e1c14, 0x7e10029f, and_op | 0x7e1c1e,
            0xbefe001c | mov, 0xf800180f, 0x08080808, 0xbf810000,
            0xbefe0014 | mov if bad_null else 0xbefe001c | mov,
            0xf8001890, 0, 0xbf810000]
    if escape:
        code[20] = 0xbe9c0014 | mov
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 3)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x302, wave32=wave32,
                   user=[[3, 0, 1, 5, 8]], used=[[0x302, 0, 5, 0, 0x804]], bindings=[[2, 1, 5, 5]])


def shared_backup_program(wave32=False, empty=False, missing=False):
    mov = 0x300 if wave32 else 0x400
    code = [0xbea8007e | mov, 0xbefe097e if wave32 else 0xbefe0a7e,
            0x7e10028b, 0x7e0c0f02, 0x7e0e0f03,
            0x360c0c80 if empty else 0x360c0c84, 0x360e0e80 if empty else 0x360e0e81,
            0xbf068008, 0xbf850005, 0xbeaa007e | mov, 0x7daa0c80, 0xbf880000,
            0x7e100297, 0xbf820000, 0xbeaa007e | mov, 0x7daa0e80, 0xbf880000, 0x7e10029f]
    common = len(code)
    for at in (11, 13, 16):
        code[at] |= common - at - 1
    if missing:
        code[14] = 0xbf800000
    code += [0xbefe002a | mov, 0xbefe0028 | mov, 0xf800180f, 0x08080808, 0xbf810000]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 3)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x302, wave32=wave32,
                   user=[[0, 0, 1, 500, 8]], used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])


def conditional_word_program(wave32=False, mode="guarded"):
    # The draw constant s10 chooses which load executes. On the guarded path
    # s21 records whether s20 was initialized. The unsafe variant lies about it.
    code = [0xbe890380, 0xf4080004, 0xfa000000, 0x7e10028b]
    if mode in ("reuse", "unsafe_reuse"):
        # The skipped arm keeps a table pointer in the same SGPR.
        code += [0xbe940308]
    if mode == "both":
        code += [0xbf06800a, 0xbf850003, 0xf4200500, 0xfa000010,
                 0xbf820002, 0xf4200500, 0xfa000000]
    elif mode in ("wqm", "vote"):
        # With whole-quad EXEC the vector flag is uniform. Without that proof,
        # the emitted wave vote can include invocations from another edge.
        if mode == "wqm":
            code += [0xbea8037e, 0xbefe097e] if wave32 else [0xbea8047e, 0xbefe0a7e]
        code += [0x7e0e0280, 0xbf06800a, 0xbf850003, 0xf4200500, 0xfa000010, 0x7e0e02c1,
                 0x7d840ec1, 0x8a6a6a7e if wave32 else 0x8aea6a7e, 0xbf870003]
    elif mode == "masked":
        # Bit 1 forces the guard on the missing edge regardless of s10.
        code += [0xbe950382, 0xbf06800a, 0xbf850003, 0xf4200500, 0xfa000010, 0xbe950380,
                 0x8816150a, 0x87168216, 0xbf850003]
    else:
        code += [0xbe9503c1 if mode in ("unsafe", "unsafe_reuse") else 0xbe950380,
                 0xbf06800a, 0xbf850003, 0xf4200500, 0xfa000010, 0xbe9503c1,
                 0xbf068015, 0xbf850003]
    code += [0x8714ff14, 0x100000, 0x7e100214]
    if mode == "wqm":
        code += [0xbefe0328 if wave32 else 0xbefe0428]
    if mode == "escape":
        code += [0x7e100214]  # Unconditional use after the second join.
    code += [0xf800180f, 0x08080808, 0xbf810000]
    return program(0, code, [], [("SV_Target", 0, 64, 1, 0, 15, 0)], wave32=wave32,
                   user=[[3, 0, 1, 5, 8], [0, 0, 1, 500, 0x10a]],
                   used=[[0x302, 0, 5, 0, 0x804], [2, 0, 500, 0, 0x10a04]], bindings=[[2, 1, 5, 5], [2, 0, 500, 500]])


CONDITIONAL_WORDS = tuple((f"conditional_word_{int(narrow)}_{mode}", narrow, mode)
                          for narrow in (False, True) for mode in ("guarded", "masked", "both", "wqm", "reuse"))


def uniform_buffer_program(wave32=False, mode="full", varying=False, cbv=False):
    mov = 0x300 if wave32 else 0x400
    code = [0xbea8007e | mov, 0xbefe097e if wave32 else 0xbefe0a7e,
            *PIXEL_CODE[:5], 0x7e10028b, 0x7e0c0f02, 0x7e120288,
            0x360c0c80 if mode == "empty" else 0x360c0c84]
    if varying:
        code[9:10] = [0x36120c81, 0x34121282]
    if mode != "full":
        code += [0xbeaa007e | mov, 0x7daa0c80, 0xbf880000]
        skip = len(code) - 1
    code += [0xe0301000, 0x80010709, 0xbf8c3f70, 0x7e3c0507, 0x7e10021e]
    if mode != "full":
        code[skip] |= len(code) - skip - 1
        code += [0xbefe002a | mov]
    code += [0xbefe0028 | mov, 0xf800180f, 0x08080808, 0xbf810000]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x302, wave32=wave32,
                   user=PIXEL_USER, used=[[0x302, 16, 5, 0, 0x10904]] if cbv else PIXEL_USED,
                   bindings=[[2, 1, 5, 5]] if cbv else PIXEL_RESOURCES)


UNIFORM_BUFFERS = tuple((f"{kind}_{int(narrow)}_{mode}", narrow, mode)
                       for kind in ("uniform_buffer", "uniform_cbv")
                       for narrow in (False, True) for mode in ("full", "odd", "empty"))


def vector_limits_program(op="max", missing=False):
    code = [0x7e0c0f02, 0x380c0cff, 0x80000000, 0x7e0e02ff, 0x40000003]
    if not missing:
        code += [0x7e1002c2]
    ops = {"max": [0x28120f06], "mulhi": [0xd56c0009, 0x02020f06],
           "median": [0xd5590009, 0x04220f06]}
    code += [*ops[op], 0xf800180f, 0x09090909, 0xbf810000]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102)


def scalar_limits_program(op="umin", limit=0x80000000):
    opcode = {"imin": 0x83000000, "umin": 0x83800000, "imax": 0x84000000, "umax": 0x84800000}[op]
    code = [0xbe8203ff, limit, opcode | 0x0208, 0x85018b97,
            0x7e000200, 0x7e020201, 0x7e040208, 0x7e060202,
            0xf800180f, 0x03020100, 0xbf810000]
    return program(0, code, [], [("SV_Target", 0, 64, 1, 0, 15, 0)],
                   user=[[0, 0, 1, 500, 8]], used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])


SCALAR_LIMITS = tuple((f"scalar_limits_{op}_{limit}", op, limit)
                      for op in ("imin", "umin", "imax", "umax") for limit in (0, 0x80000000))


def uniform_sample_program(wave32=False, mode="full", half=False, varying=False):
    mov = 0x300 if wave32 else 0x400
    at = SAMPLER_PIXEL_CODE.index(0xf09c0108)
    header = list(SAMPLER_PIXEL_CODE[:at])
    if half:
        coord = header.index(0x7e0802ff)
        header[coord:] = [0x7e1202ff, 0x3600, 0x7e1402ff, 0x3800, 0xd7110004, 0x00021509, 0xbf8cc07f]
    if varying:
        coord = header.index(0x7e0802ff)
        header[coord:coord + 2] = [0x7e080302, 0x100808ff, 0x3d000000]
    code = [0xbea8007e | mov, 0xbefe097e if wave32 else 0xbefe0a7e,
            *header, 0x7e10028b, 0x7e0c0f02, 0x360c0c80 if mode == "empty" else 0x360c0c84]
    if mode != "full":
        code += [0xbeaa007e | mov, 0x7daa0c80, 0xbf880000]
        skip = len(code) - 1
    code += [0xf09c0108, 0x40a10704 if half else 0x00a10704, 0xbf8c3f70,
             0x7e3c0507, 0x7e10021e]
    if mode != "full":
        code[skip] |= len(code) - skip - 1
        code += [0xbefe002a | mov]
    code += [0xbefe0028 | mov, 0xf800180f, 0x08080808, 0xbf810000]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x302, wave32=wave32,
                   user=SAMPLER_PIXEL_USER, used=SAMPLER_PIXEL_USED, bindings=SAMPLER_PIXEL_RESOURCES)


UNIFORM_SAMPLES = tuple((f"sample_uniform_{int(narrow)}_{int(half)}_{mode}", narrow, mode, half)
                        for narrow in (False, True) for half in (False, True) for mode in ("full", "odd", "empty"))


def crossing_nested_program(wave32=False):
    # The scalar edge enters the innermost selection before the outer restore.
    mov = 0x300 if wave32 else 0x400
    complement = 0x8a7e7e00 if wave32 else 0x8afe7e00
    code = [0xbea8007e | mov, 0xbefe097e if wave32 else 0xbefe0a7e, 0xbeaa007e | mov,
            0x7e0c0f02, 0x7e0e0f03, 0x36120c82, 0x360c0c81, 0x360e0e81, 0x7e10028b, 0x7e14028b,
            0x7daa1280, 0xbf880000]
    outer = len(code) - 1
    code += [0xbeac007e | mov, 0x7daa0c80, 0x7e100297, complement | 44, 0xbf880000]
    middle = len(code) - 1
    code += [0xbf068008, 0xbf850000]
    uniform = len(code) - 1
    code += [0xbeae007e | mov, 0x7daa0e80, 0x7e10029f, complement | 46, 0xbf880000, 0x7e1002af]
    for edge in (middle, uniform, len(code) - 2):
        code[edge] |= len(code) - edge - 1
    code += [0xbefe002c | mov, 0x7e140308]
    code[outer] |= len(code) - outer - 1
    code += [0xbefe002a | mov, 0xbefe0028 | mov, 0xf800180f, 0x0a080a08, 0xbf810000]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 3)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x302, wave32=wave32,
                   user=[[0, 0, 1, 500, 8]], used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])


def crossing_selection_program(wave32=False, empty=False, undefined=False):
    mov = 0x300 if wave32 else 0x400
    code = [0xbea8007e | mov, 0xbefe097e if wave32 else 0xbefe0a7e,
            0xbeaa007e | mov, 0x7e10028b, 0x7e0c0f02,
            0x360c0c80 if empty else 0x360c0c84,
            0xbf068008, 0xbf850003, 0x7daa0c80, 0xbf880002,
            0x7e100297, 0x4a101081, 0xbefe002a | mov, 0xbefe0028 | mov,
            0xf800180f, 0x08080808, 0xbf810000]
    if undefined:
        code[3] = 0xbf800000
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x302, wave32=wave32,
                   user=[[0, 0, 1, 500, 8]], used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])


def relative_join_program(wave32=False, empty=False, varying=False, escape=False):
    mov = 0x300 if wave32 else 0x400
    code = [0xbea8007e | mov, 0xbefe097e if wave32 else 0xbefe0a7e,
            0x7e10028b, 0x7e0c0f02, 0x360c0c80 if empty else 0x360c0c84,
            0x7daa0c80, 0xbf880000, 0xbf068008, 0xbf850003,
            0xd4c2006a, 0x00010080, 0xbf820002, 0xd4c2006a, 0x00010081]
    if varying:
        code[10] = 0x00020c80
    if not escape:
        code += [0x876a6a7e if wave32 else 0x87ea6a7e, 0xbf860001, 0x7e100297, 0xbf800000]
    code[6] |= len(code) - 7
    code += [0xbefe0028 | mov]
    if escape:
        code += [0xbf860001, 0x7e100297]
    code += [0xf800180f, 0x08080808, 0xbf810000]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x302, wave32=wave32,
                   user=[[0, 0, 1, 500, 8]], used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])


def joined_mask_program(wave32=False, vcc=False, bad_arm=False, predicate_use=False):
    code = [0xbea8047e, 0xbefe0a7e, 0x7e10028b, 0x7e0c0f02]
    if vcc:
        code += [0xd4c20000, 0x00001081, 0xd4c20002, 0x00001082]
    else:
        code += [0x360e0c81, 0x7d8a0e80, 0xbe80046a, 0x360e0c82, 0x7d8a0e80, 0xbe82046a]
    if predicate_use:
        code += [0x7e000297, 0x7e02028b]
    then = 0xbeea0400 if vcc else 0xbe840400
    other = 0xbeea0402 if vcc else 0xbe840402
    if bad_arm:
        other = 0xbeea0381 if vcc else 0xbe840381
    code += [0xbf068008, 0xbf850002, then, 0xbf820001, other]
    if predicate_use:
        code += [0x02100101]
    elif vcc:
        code += [0x87ea6a7e, 0xbf860001, 0x7e100297]
    else:
        code += [0xbeaa2404, 0xbf880001, 0x7e100297]
    code += [0xbefe0428, 0xf800180f, 0x08080808, 0xbf810000]
    if wave32:
        masks = {0xbea8047e: 0xbea8037e, 0xbefe0a7e: 0xbefe097e,
                 0xbe80046a: 0xbe80036a, 0xbe82046a: 0xbe82036a,
                 0xbeea0400: 0xbeea0300, 0xbeea0402: 0xbeea0302,
                 0xbe840400: 0xbe840300, 0xbe840402: 0xbe840302,
                 0x87ea6a7e: 0x876a6a7e, 0xbeaa2404: 0xbeaa3c04, 0xbefe0428: 0xbefe0328}
        code = [masks.get(word, word) for word in code]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x302, wave32=wave32,
                   user=[[0, 0, 1, 500, 8]], used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])


JOINED_MASKS = tuple((f"joined_mask_{int(narrow)}_{int(vcc)}", narrow, vcc)
                     for narrow in (False, True) for vcc in (False, True))


def typed_buffer_store_program(wave32=False, mode="full", missing=False, widen=False, srv=False):
    mov = 0x300 if wave32 else 0x400
    code = [0xbe890380, 0xf4080404, 0xfa000000, 0xbea8007e | mov,
            0x7e0c0f02, 0x7e0e0f03, 0xd7460006, 0x04190907,
            0x7e100302, 0x7e120303, 0x7e1402f2]
    if not missing:
        code += [0x7e1602f4]
    if widen:
        code += [0xbefe097e if wave32 else 0xbefe0a7e]
    if mode == "zero":
        code += [0x7da40c91]  # The single pixel with linear index 17 writes element zero.
    elif mode != "full":
        code += [0x360e0c81, 0x7da40e82 if mode == "empty" else 0x7daa0e80]
    if mode != "full":
        code += [0xbf880002]
    code += [0xe01c0000 if mode == "zero" else 0xe01c2000, 0x800408ff if mode == "zero" else 0x80040806,
             0xbefe0028 | mov, 0xf800180f, 0x0b0a0908, 0xbf810000]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 3)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x302, wave32=wave32,
                   user=[[3, 0, 1, 3, 8]], used=[[0x300 if srv else 0x303, 0, 3, 4, 0x804]],
                   bindings=[[3 if srv else 6, 2, 3, 3]])


TYPED_BUFFER_STORES = tuple((f"typed_store_{int(narrow)}_{mode}", narrow, mode)
                            for narrow in (False, True) for mode in ("full", "odd", "empty", "zero"))


def typed_buffer_read_program(channels=4, wave32=False, mode="full", uav=False, structured=False, bad_address=False):
    zero_index = mode.startswith("zero")
    selected_mode = mode.removeprefix("zero") or "full"
    mov = 0x0300 if wave32 else 0x0400
    code = [0xbe890380, 0xf4080404, 0xfa000000, 0xbea8007e | mov,
            0x7e0c0f02, 0x360c0c81, 0x7e10028b, 0x7e12028b, 0x7e14028b, 0x7e16028b]
    if selected_mode != "full":
        code += [0x7daa0c80 if selected_mode == "odd" else 0x7da40c82, 0xbf880002]
    code += [(0xe0000000 if zero_index else 0xe0002000) | (channels - 1) << 18 | (0x1000 if bad_address else 0), 0x800408ff if zero_index else 0x80040806,
             0xbefe0028 | mov, 0xf800180f, 0x0b0a0908, 0xbf810000]
    kind = (8 if uav else 5) if structured else (6 if uav else 3)
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x302, wave32=wave32,
                   user=[[3, 0, 1, 3, 8]], used=[[0x303 if uav else 0x300, 0, 3, 4, 0x804]],
                   bindings=[[kind, 2, 3, 3]])


TYPED_BUFFER_READS = tuple(
    (f"typed_read_{'uav' if uav else 'srv'}_{channels}_{int(narrow)}_{mode}", channels, narrow, mode, uav)
    for uav in (False, True) for channels in range(1, 5) for mode in ("full", "odd", "empty", "zero", "zeroodd", "zeroempty")
    for narrow in [uav or mode.endswith("empty")])


def parent_predicate_program(wave32=False, empty_parent=False, empty_child=False, escape=False, looped=False, rounds=3, clobber_alias=False):
    code = [0x7e0c0f02, 0x7e0e0f03, 0x360c0c80 if empty_parent else 0x360c0c84,
            0x360e0e80 if empty_child else 0x360e0e81, 0x7e10028b, 0xbea8047e,
            0x7daa0c80, 0xbf880000, 0xbe860308, 0xd4c20000, 0x00000c81,
            0xbeaa047e]
    if looped:
        code += [0xbe9e0380]
    head = len(code)
    code += [0x7d8a0e80, 0xbeac246a, 0xbf880000, 0x87ea007e]
    child_skip = len(code) - 2
    if escape:
        child = len(code)
        code += [0xbefe042a]
    code += [0xbf860001, 0x4a101083 if looped else 0x7e100297]
    if not escape:
        child = len(code)
        code += [0xbefe042a]
    if looped:
        if clobber_alias:
            code += [0xbeaa0400]
        code += [0x801e811e, 0xbf06801e | rounds << 8]
        latch = len(code)
        code += [0xbf840000 | ((head - latch - 1) & 0xffff)]
    outer = len(code)
    code += [0xbefe0428, 0xf800180f, 0x08080808, 0xbf810000]
    code[7] |= outer - 8
    code[child_skip] |= child - child_skip - 1
    if wave32:
        masks = {0xbea8047e: 0xbea8037e, 0xbeaa047e: 0xbeaa037e, 0xbeac246a: 0xbeac3c6a,
                 0x87ea007e: 0x876a007e, 0xbefe042a: 0xbefe032a, 0xbefe0428: 0xbefe0328,
                 0xbeaa0400: 0xbeaa0300}
        code = [masks.get(word, word) for word in code]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x302, wave32=wave32,
                   user=[[0, 0, 1, 500, 8]], used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])

PARENT_PREDICATES = tuple((f"parent_predicate_{int(narrow)}_{int(parent)}_{int(child)}", narrow, parent, child)
                          for narrow in (False, True) for parent, child in ((False, False), (True, False), (False, True)))


LOOP_PARENT_PREDICATES = tuple(
    (f"loop_parent_predicate_{int(narrow)}_{int(parent)}_{int(child)}_{rounds}", narrow, parent, child, rounds)
    for _, narrow, parent, child in PARENT_PREDICATES for rounds in (1,3))


def nested_vcc_loop_program(guarded=False, varying=False):
    code = [0xbea8047e, 0xbefe0a7e, 0x7e0e0280, 0x7e100280, 0x7e120280]
    outer = len(code)
    code += [0x7e140308]
    guard = None
    if guarded:
        code += [0xbf068008, 0xbf850000]
        guard = len(code) - 1
    inner = len(code)
    code += [0x4a121281, 0x4a141481, 0xd4c2006a, 0x00020483 if varying else 0x00021483,
             0x87ea6a7e]
    latch = len(code)
    code += [0xbf860000 | ((inner - latch - 1) & 0xffff)]
    if guard is not None:
        code[guard] |= len(code) - guard - 1
    code += [0x4a0e0e81, 0xd4c2006a, 0x00020e82, 0x87ea6a7e]
    latch = len(code)
    code += [0xbf860000 | ((outer - latch - 1) & 0xffff), 0xbefe0428,
             0xf800180f, 0x09090909, 0xbf810000]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x302,
                   user=[[0, 0, 1, 500, 8]], used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])


def resource_info_program(dim=1, mask=11, mip=0, wave32=False, mode="full", undefined=False, heap=False, short_descriptor=False, clobber_descriptor=False):
    mov = 0x0300 if wave32 else 0x0400
    descriptor = [0xbe800309, 0xbe810380, 0x8f028508, 0xf40c0100, 0x04000000] if heap else SAMPLER_PIXEL_CODE[:4]
    if heap and short_descriptor:
        descriptor[3] = 0xf4080100
    code = [*descriptor, 0xbea8007e | mov,
            0x7e10028b, 0x7e12028b, 0x7e14028b, 0x7e16028b, 0x7e180280 | mip]
    if mode != "full":
        code += [0x7e0c0f02, 0x360c0c80 | (mode == "odd"), 0x7daa0c80, 0xbf880002]
    if clobber_descriptor:
        code += [0xbe870380]
    code += [0xf0380000 | mask << 8 | dim << 3, 0x000108fa if undefined else 0x0001080c,
             0xbefe0028 | mov, 0xf800180f, 0x0b0a0908, 0xbf810000]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x302, wave32=wave32,
                   user=[[0, 0, 1, 500, 8], [5, 0, 1, 0, 9]] if heap else SAMPLER_PIXEL_USER,
                   used=[[2, 0, 500, 0, 0x804]] if heap else SAMPLER_PIXEL_USED,
                   bindings=[[2, 0, 500, 500]] if heap else SAMPLER_PIXEL_RESOURCES,
                   features=1 << 25 if heap else 0)


RESOURCE_INFOS = tuple(
    (f"{'sample_array_resinfo' if dim == 5 else 'sample_resinfo'}_{mask}_{mip}_{int(narrow)}_{mode}",
     dim, mask, mip, narrow, mode)
    for dim in (1, 5) for mask in ((1, 3, 8, 11) if dim == 1 else (4, 15, 9, 8))
    for mip in (0, 1) for mode, narrow in (("full", False), ("odd", False), ("empty", True))
    if mode == "full" or mask == (11 if dim == 1 else 15))


HEAP_RESOURCE_INFOS = tuple(
    (f"sample_heap_resinfo_{mask}_0_{int(mode == 'empty')}_{mode}", 1, mask, 0, mode == "empty", mode)
    for mask in (3, 8, 11) for mode in ("full", "odd", "empty"))


def descriptor_loop_program(wave32=False, clobber_high=False):
    mov = 0x0300 if wave32 else 0x0400
    code = [0xbea8007e | mov, 0xbefe097e if wave32 else 0xbefe0a7e,
            0xbe980309, 0xbe990380, *SAMPLER_PIXEL_CODE[4:14], 0xbe9e0380, 0x7e000280]
    head = len(code)
    code += [0xf40c010c, 0xfa000000, 0xf09c0108, 0x00a10704, 0xbf8c3f70, 0x06000f00]
    if clobber_high:
        code += [0xbe990381]
    code += [0x801e811e, 0xbf06831e]
    latch = len(code)
    code += [0xbf840000 | ((head - latch - 1) & 0xffff), 0xbefe0028 | mov,
             0xf8001801, 0, 0xbf810000]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 1, 0)], enabled=0x102, wave32=wave32,
                   user=SAMPLER_PIXEL_USER, used=SAMPLER_PIXEL_USED, bindings=SAMPLER_PIXEL_RESOURCES)


def quad_sum_branch_program(wave32=False, helpers=False):
    # Compare the sum of the four lane flags to zero. A helper count agrees
    # within a quad but different quads in the same guest wave can disagree.
    mov = 0x0300 if wave32 else 0x0400
    flags = ([0x890a147e if wave32 else 0x8a8a147e, 0xd5010004, 0x00290280]
             if helpers else [0x7e080208])  # v4 = helper flag or root constant
    code = [0xbe94007e | mov, 0xbefe097e if wave32 else 0xbefe0a7e, *flags,
            0x7e0e02fa, 0xff0cb104, 0x4a100f04, 0x7e1a02fa, 0xff0c4e08,
            0x4c0c1a80, 0x7d8a0d08,
            0x080c04ff, 0x40a00000, 0xbf870008,
            0x7e1002fa, 0xff0cb106, 0x06100d08,
            0x7e1202fa, 0xff0c4e08, 0x06101308, 0x7c021080, 0xbf820002,
            0x7c020c80, 0xbf800000, 0xd5010007, 0x01a92e8b,
            0xbefe0014 | mov, 0xf800180f, 0x07070707, 0xbf810000]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102, wave32=wave32,
                   user=[[0, 0, 1, 500, 8]], used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])


def check_quad_sum_branch(trial, name):
    words = 0
    for clipped in (False, True):
        suffix = "_clipped.bin" if clipped else "_full.bin"
        actual = (trial / (name + suffix)).read_bytes()
        reference = (trial / (name + "_reference" + suffix)).read_bytes()
        # On full draws the root constant selects the pixel's own sign. On
        # clipped draws a pair of columns centered on 5 contributes a zero sum.
        expected = [((23 if x < (4 if clipped else 5) else 11),) * 4
                    if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                    for y in range(16) for x in range(16)]
        if actual != reference or list(struct.iter_unpack("<4I", actual)) != expected:
            raise ValueError(f"{name}{suffix} quad-sum branch differs from CPU or DXC")
        words += 2 * len(actual) // 4
    return words


QUAD_SUM_REFERENCE = """cbuffer Choice : register(b500) { uint own; }
uint4 main(float4 p : SV_Position) : SV_Target {
    float v = 5.0 - p.x;
    if (!own) {
        v += QuadReadAcrossX(v);
        v += QuadReadAcrossY(v);
    }
    uint selected = v > 0.0 ? 23 : 11;
    return selected.xxxx;
}
"""


def scalar_vcc_scratch_program(wave32=False, high=False, after_compare=False, predicate=False):
    mov = 0x0300 if wave32 else 0x0400
    source = 107 if high else 106
    code = [0xbea8007e | mov, 0xbefe097e if wave32 else 0xbefe0a7e,
            0x8000bf08 | (source << 16), 0x7e0c0f02]
    if not after_compare:
        code += [0x7e100200 | source]
    code += [0x7d820c87]
    if after_compare:
        code += [0x7e100200 | source]
    if predicate:
        # A full integer in VCC is not a normalized predicate for this lane.
        code = code[:3] + [0x02100280]
    code += [0xbefe0028 | mov, 0xf800180f, 0x08080808, 0xbf810000]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x302, wave32=wave32,
                   user=[[0, 0, 1, 500, 8]], used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])


VCC_SCRATCH = tuple((f"vcc_scratch_{int(narrow)}_{int(high)}_{int(after)}", narrow, high, after)
                    for narrow in (False, True) for high in (False, True) for after in (False, True)
                    if not after or narrow and high)


def backward_diamond_program(conditional=False, looped=False):
    # A backward address does not imply a loop: both arms join the earlier
    # common block, which jumps over the later else arm to the export.
    code = [0x7e10028b, 0xbf068008, 0xbf850004, 0x7e100297, 0xbf820000,
            0x4a101087, 0xbf820000, 0x7e10029f]
    if conditional:
        code += [0xbf068108, 0xbf840000, 0x7e1002a9]
    else:
        code += [0xbf820000]
    export = len(code)
    if looped:
        code += [0xbe9e0380, 0x4a101081, 0x801e811e, 0xbf06831e, 0xbf84fffc]
    code += [0xf800180f, 0x08080808, 0xbf810000]
    code[4] = 0xbf820000 | (5 - 4 - 1)
    code[6] = 0xbf820000 | (export - 6 - 1)
    branch = 9 if conditional else 8
    code[branch] |= (5 - branch - 1) & 0xffff
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x302,
                   user=[[0, 0, 1, 500, 8]], used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])


def subset_restore_program(wave32=False, widen=False):
    # v8 exists on odd columns. Its value remains defined on the complement
    # of a narrower child, even though that complement has a new mask SSA ID.
    code = [0xbeac047e, 0xbefe0a7e, 0xbeaa047e, 0x7e0c0f02, 0x360e0c81,
            0x7e12028b, 0x7d8a0e80, 0x87fe6a7e, 0x7e100297, 0xbea8047e,
            0x360e0c83, 0x7d840e83, 0x87fe6a7e, 0x7e10029f,
            0x8afe7e2a if widen else 0x8afe7e28, 0x7e120308, 0xbefe042a,
            0x87fe2c7e, 0xf800180f, 0x09090909, 0xbf810000]
    if wave32:
        masks = {0xbeac047e: 0xbeac037e, 0xbefe0a7e: 0xbefe097e, 0xbeaa047e: 0xbeaa037e,
                 0x87fe6a7e: 0x877e6a7e, 0xbea8047e: 0xbea8037e, 0x8afe7e28: 0x8a7e7e28,
                 0x8afe7e2a: 0x8a7e7e2a, 0xbefe042a: 0xbefe032a, 0x87fe2c7e: 0x877e2c7e}
        code = [masks.get(word, word) for word in code]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x302, wave32=wave32)


def buffer_extremum_program(op="umax", wave32=False, mode="odd", returning=False, typed=False):
    opcode = {"smin": 53, "umin": 54, "smax": 55, "umax": 56}[op]
    code = [0xbe890380, 0xf4080404, 0xfa000000, 0xbea8047e,
            0x7e080f02, 0x7e0a0f03, 0x4a0c0880 | 17,
            0x7e0e0297]
    if mode == "quad":
        code += [0xbefe0a7e]
    if mode in ("odd", "empty"):
        code += [0x36100880 | (mode == "odd"), 0x7daa1080, 0xbf880002]
    if mode == "loop":
        code += [0x36120883, 0xbe9e0380, 0xbe94037e if wave32 else 0xbe94047e]
        head = len(code)
        code += [0x877e1428 if wave32 else 0x87fe1428]
    code += [0xe0002000 | (opcode << 18) | (0x4000 if returning else 0), 0x80040605]
    if mode == "loop":
        # Row y receives x+17 through x+17+(x&3), one value per trip.
        code += [0x4a0c0c81, 0x7da4121e, 0x801e811e,
                 0x8a147e14 if wave32 else 0x8a947e14]
        code += [0xbf850000 | ((head-len(code)-1) & 0xffff)]
    code += [0xbefe0428, 0xf800180f, 0x07070707, 0xbf810000]
    if wave32:
        masks = {0xbea8047e: 0xbea8037e, 0xbefe0428: 0xbefe0328, 0xbefe0a7e: 0xbefe097e}
        code = [masks.get(word, word) for word in code]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x302, wave32=wave32,
                   user=[[3, 0, 1, 18, 8]], used=[[0x303, 0, 18, 4, 0x804]], bindings=[[6 if typed else 8, 1, 18, 18]])


BUFFER_EXTREMA = tuple((f"buffer_extremum_{op}_{int(narrow)}_{mode}", op, narrow, mode)
                       for op in ("smin", "umin", "smax", "umax")
                       for narrow in (False, True) for mode in ("full", "odd", "empty", "loop"))


TYPED_EXTREMA = tuple((f"typed_extremum_{op}_{int(narrow)}_{mode}", op, narrow, mode)
                      for op in ("smin", "umin", "smax", "umax")
                      for narrow in (False, True) for mode in ("full", "odd", "empty"))


def complement_kill_program(wave32=False, empty=False):
    # The selection's complement removes coverage. The selected arm's write
    # survives, while the inactive lanes are sent to the null-export return.
    code = [0xbeac047e, 0xbefe0a7e, 0xbeaa047e, 0x7e0c0f02,
            0x360c0c80 if empty else 0x360c0c81, 0x7e10028b, 0x7d8a0c80,
            0xbea8246a, 0x7e100297, 0x8afe7e28, 0x8aac7e2c,
            0xbf840004, 0x87fe2c2a, 0xf800180f, 0x08080808, 0xbf810000,
            0xbefe042c, 0xf8001890, 0, 0xbf810000]
    if wave32:
        masks = {0xbeac047e: 0xbeac037e, 0xbefe0a7e: 0xbefe097e,
                 0xbeaa047e: 0xbeaa037e, 0xbea8246a: 0xbea83c6a,
                 0x8afe7e28: 0x8a7e7e28, 0x8aac7e2c: 0x8a2c7e2c,
                 0x87fe2c2a: 0x877e2c2a, 0xbefe042c: 0xbefe032c}
        code = [masks.get(word, word) for word in code]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x302, wave32=wave32)


def aliased_saveexec_program(wave32=False, empty=False, clobber=False, intersection=False):
    # The restore names an alias of the entry mask, rather than SAVEEXEC's
    # destination. A scalar compare in the arm needs the whole-quad guard.
    code = [0xbeac047e, 0xbefe0a7e, 0xbeaa047e, 0x7e0c0f02,
            0x360c0c80 if empty else 0x360c0c81, 0x7e10028b, 0x7d8a0c80,
            0xbea8246a, 0xbf880004, 0xbe860397, 0xbf068006,
            0x7e100297, 0xbf800000, 0xbefe042a, 0x87fe2c7e,
            0xf800180f, 0x08080808, 0xbf810000]
    if intersection:
        code[13] = 0x87fe2c2a
    if clobber:
        code[12] = 0xbeaa0381
    if wave32:
        masks = {0xbeac047e: 0xbeac037e, 0xbefe0a7e: 0xbefe097e,
                 0xbeaa047e: 0xbeaa037e, 0xbea8246a: 0xbea83c6a,
                 0xbefe042a: 0xbefe032a, 0x87fe2c7e: 0x877e2c7e, 0x87fe2c2a: 0x877e2c2a}
        code = [masks.get(word, word) for word in code]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x302, wave32=wave32)


def selected_mask_program(condition=True, invert=False, wave32=False, empty=False):
    # A scalar condition and a lane predicate build one mask. Its complement
    # may include other lanes, so SAVEEXEC must intersect it with the parent.
    code = [0x7e0c0f02, 0x7e0e0f03, 0x360c0c80 if empty else 0x360c0c84,
            0x360e0e81, 0x7e10028b, 0xbea8047e, 0x7daa0c80, 0xbf880000,
            0xbe860380 if condition else 0xbe860381, 0xbf800000 if condition is None else 0xbf068006, 0x8580807e,
            0x7d8a0e80, 0x88806a00]
    if invert:
        code += [0x8980c100]
    code += [0xbeaa2400, 0xbf880001, 0x7e100297, 0xbefe042a]
    code[7] |= len(code) - 8
    code += [0xbefe0428, 0xf800180f, 0x08080808, 0xbf810000]
    if wave32:
        masks = {0xbea8047e: 0xbea8037e, 0x8580807e: 0x8500807e, 0x88806a00: 0x88006a00,
                 0x8980c100: 0x8900c100, 0xbeaa2400: 0xbeaa3c00, 0xbefe042a: 0xbefe032a,
                 0xbefe0428: 0xbefe0328}
        code = [masks.get(word, word) for word in code]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x302, wave32=wave32)


def gradient_code(cube, clamp_register=None):
    # With integer pixel Y in v1, bits 1, 2 and 3 independently set the
    # clamp in v9, ds/dx in v10, and dt/dy in v11. Both cross terms are zero.
    code = [0x2c120281, 0x36121281, 0x7e120d09,
            0x2c140282, 0x36141481, 0x7e140d0a,
            0x2c160283, 0x36161681, 0x7e160d0b, 0x7e180280]
    # Nonsequential addresses: four gradients, coordinates, then optional clamp.
    last = 0x0605 if cube else 5
    opcode = 0xf088011c if cube else 0xf088010c
    if clamp_register is not None:
        last |= clamp_register << (16 if cube else 8)
        opcode |= 1 << 18
    return [*code, opcode, 0x00a1070a, 0x040b0c0c, last]


def planar_gradient_clamp_program(wave32=False, clamp_register=9):
    at = SAMPLER_PIXEL_CODE.index(0xf09c0108)
    code = [*SAMPLER_PIXEL_CODE[:at], 0x7e020f03, *gradient_code(False, clamp_register),
            *SAMPLER_PIXEL_CODE[at + 2:]]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 3)], [("SV_Target", 0, 64, 1, 0, 1, 0)],
                   enabled=0x302, wave32=wave32, user=SAMPLER_PIXEL_USER, used=SAMPLER_PIXEL_USED,
                   bindings=SAMPLER_PIXEL_RESOURCES)


def cube_sample_program(*, heap=False, guarded=False, wave32=False, lod=False, lod_register=9, gradient=None):
    # Pairs of pixel columns select successive faces. X and Y alternate
    # between the four texel centers in the hardware's [1, 2] coordinates.
    if heap:
        descriptor = (0xbe800309, 0xbe810380, 0x8f028508, 0xf40c0100, 0x04000000)
        user = [[0, 0, 1, 500, 8], [5, 0, 1, 0, 9]]
        used = [[2, 0, 500, 0, 0x804], SAMPLER_PIXEL_USED[1]]
        bindings = [[2, 0, 500, 500], SAMPLER_PIXEL_RESOURCES[1]]
    else:
        descriptor = SAMPLER_PIXEL_CODE[:4]
        user, used, bindings = SAMPLER_PIXEL_USER, SAMPLER_PIXEL_USED, SAMPLER_PIXEL_RESOURCES
    code = [*descriptor, *SAMPLER_PIXEL_CODE[4:10], 0x7e000f02, 0x7e020f03, 0x2c0c0081, 0x260c0c85,
            0x7e0c0d06, 0x36080081, 0x360a0281, 0x7e080d04, 0x7e0a0d05, 0x100808f0,
            0x100a0af0, 0x060808ff, 0x3fa00000, 0x060a0aff, 0x3fa00000, 0xbf8cc07f]
    if guarded:
        code += [0x7e0e02ff, 0x41300000, 0xbea8037e if wave32 else 0xbea8047e,
                 0x36100084, 0x7daa1080, 0xbf880000]
        skip = len(code) - 1
    if gradient in ("grad", "grad_cl"):
        code += gradient_code(True, lod_register if gradient == "grad_cl" else None)
    elif lod:
        # Nonsequential addresses put the row-selected LOD in v9.
        code += [0x2c120281, 0x36121281, 0x7e120d09, 0xf090011a, 0x00a10704, (lod_register << 16) | 0x0605]
    else:
        code += [0xf09c0118, 0x00a10704]
    if guarded:
        code[skip] |= len(code) - skip - 1
        code += [0xbefe0328 if wave32 else 0xbefe0428]
    code += SAMPLER_PIXEL_CODE[SAMPLER_PIXEL_CODE.index(0xf09c0108) + 2:]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 3)],
                   [("SV_Target", 0, 64, 1, 0, 1, 0)], enabled=0x302, wave32=wave32,
                   user=user, used=used, bindings=bindings, features=(1 << 25) if heap else 0)


def unskipped_nested_program(wave32=False, empty=False, escape=False, skip_else=False, crossing=False):
    # The outer arm can be skipped. Its inner if/else always executes its
    # scalar mask instructions, including comparisons into an SGPR pair.
    code = [0x7e0c0f02, 0x7e0e0f03, 0x360c0c80 if empty else 0x360c0c84,
            0x360e0e81, 0x7e10028b, 0x7e120291, 0x7e140297,
            0xbea8047e, 0x7daa0c80, 0xbf880000, 0xbe860397, 0xbeaa047e, 0x7daa0e80,
            0xd4c20000, 0x02020e81, 0xd5010008, 0x00021509,
            0x8afe7e2a, 0xd4c20000, 0x02020e80, 0xd5010008, 0x0002130a, 0xbefe042a]
    if skip_else:
        at = code.index(0x8afe7e2a) + 1
        code.insert(at, 0xbf880000 | (len(code) - at - 1 + int(crossing)))
    code[9] |= len(code) - 10
    code += [0xbefe0428]
    if escape:
        code += [0xd5010008, 0x00021509]
    code += [0xf800180f, 0x08080808, 0xbf810000]
    if wave32:
        masks = {0xbea8047e: 0xbea8037e, 0xbeaa047e: 0xbeaa037e, 0x8afe7e2a: 0x8a7e7e2a,
                 0xbefe042a: 0xbefe032a, 0xbefe0428: 0xbefe0328}
        code = [masks.get(word, word) for word in code]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x302, wave32=wave32)


GUARDED_QUADS = tuple((f"guarded_quad_{lane}_{int(narrow)}_{int(empty)}", lane, narrow, empty)
                      for lane in range(4) for narrow in (False, True) for empty in (False, True))


def guarded_quad_program(lane=0, wave32=False, empty=False, pattern=None):
    # Whole quads establish X + 1 before two nested masks. Odd rows read
    # one quad lane; a source lane outside EXEC contributes zero.
    code = [0xbea8047e, 0xbefe0a7e, 0x7e0c0f02, 0x7e0e0f03, 0x4a120c81,
            0x360c0c80 if empty else 0x360c0c84, 0x360e0e81, 0x7e10028b,
            0xbeaa047e, 0x7daa0c80, 0xbf880000]
    outer = len(code) - 1
    code += [0xbeac047e, 0x7daa0e80, 0xbf880000]
    inner = len(code) - 1
    code += [0xbe800397, 0xd8d40000 | (0x8000 + lane * 0x55 if pattern is None else pattern),
             0x08000009, 0xbf8cc07f]
    code[inner] |= len(code) - inner - 1
    code += [0xbefe042c]
    code[outer] |= len(code) - outer - 1
    code += [0xbefe042a, 0xbefe0428, 0xf800180f, 0x08080808, 0xbf810000]
    if wave32:
        masks = {0xbea8047e: 0xbea8037e, 0xbefe0a7e: 0xbefe097e, 0xbeaa047e: 0xbeaa037e,
                 0xbeac047e: 0xbeac037e, 0xbefe042c: 0xbefe032c,
                 0xbefe042a: 0xbefe032a, 0xbefe0428: 0xbefe0328}
        code = [masks.get(word, word) for word in code]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x302, wave32=wave32)


def guarded_quad_reference(lane, empty):
    return ("uint4 main(float4 p : SV_Position) : SV_Target {\n"
            "    uint x = (uint)p.x, y = (uint)p.y;\n"
            f"    uint q = QuadReadLaneAt((y & 1u) ? x + 1u : 0u, {lane}u);\n"
            f"    return (x & 4u) && (y & 1u) && {str(not empty).lower()} ? q.xxxx : 11u.xxxx;\n"
            "}\n")


def combined_vcc_reference(first, second, op, empty, firstlane):
    predicate = {"and": "a && b", "or": "a || b", "xor": "a != b", "andn": "a && !b",
                 "select": "index ? a : b", "notor": "!a || b"}[op]
    return ("cbuffer Choice : register(b500) { uint index; };\n"
            "uint4 main(float4 p : SV_Position) : SV_Target {\n"
            f"    bool a = index == {int(first)}u, b = index == {int(second)}u;\n"
            f"    uint value = ({predicate}) ? 23u : {17 if firstlane else 11}u;\n"
            f"    return ((uint)p.x & 4u) && {str(not empty).lower()} ? value.xxxx : 11u.xxxx;\n"
            "}\n")


NESTED_GUARDS = (
    ("nested_guard_cmpx", False, False, False),
    ("nested_guard_save", True, False, False),
    ("nested_guard_cmpx_else", False, True, False),
    ("nested_guard_save_else", True, True, False),
    ("nested_guard_empty", False, False, True),
    ("nested_guard_save_empty", True, True, True),
    ("nested_guard_cmpx32", False, False, False),
    ("nested_guard_save_else32", True, True, False),
    ("nested_guard_shared", False, False, False),
)


def nested_guard_program(saveexec=False, complement=False, empty=False, bad_restore=False, wave32=False, shared_restore=False):
    # Outer quads select X bit two. The inner mask selects odd rows. Scalar
    # writes belong to each guarded arm and vector writes preserve other lanes.
    code = [0x7e0c0f02, 0x7e0e0f03, 0x360c0c80 if empty else 0x360c0c84,
            0x360e0e81, 0x7e10028b, 0xbea8047e, 0x7daa0c80, 0xbf880000]
    code += [0x7d8a0e80, 0xbeaa246a] if saveexec else [0xbeaa047e, 0x7daa0e80]
    inner_skip = len(code)
    code += [0xbf880000, 0xbe800397, 0x7e100200]
    if complement:
        code[inner_skip] |= len(code) - inner_skip - 1
        code += [0x8afe7e2a]
        other_skip = len(code)
        code += [0xbf880000, 0xbe800391, 0x7e100200]
        code[other_skip] |= len(code) - other_skip - 1
    else:
        code[inner_skip] |= len(code) - inner_skip - 1
    code += [0xbefe0428 if bad_restore else 0xbefe042a, 0x4a101088]
    if shared_restore:
        code.pop(inner_skip + 3)  # the inner restore
        code[inner_skip] = 0xbf880000 | (len(code) - inner_skip - 1)
    code[7] |= len(code) - 8
    code += [0xbefe0428, 0xf800180f, 0x08080808, 0xbf810000]
    if wave32:
        masks = {0xbea8047e: 0xbea8037e, 0xbeaa047e: 0xbeaa037e,
                 0xbefe0428: 0xbefe0328, 0xbefe042a: 0xbefe032a,
                 0xbeaa246a: 0xbeaa3c6a, 0x8afe7e2a: 0x8a7e7e2a}
        code = [masks.get(word, word) for word in code]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x302, wave32=wave32)


def nested_sample_program(saveexec=False, shared_restore=False, gradients=False, heap=False, descriptor_inside=False,
                          heap_sampler=False, sampler_inside=False, lod=False):
    # Coordinates are established before either mask. The inner sample uses
    # implicit LOD and leaves every lane outside both selections at eleven.
    sample_at = SAMPLER_PIXEL_CODE.index(0xf09c0108)
    header = SAMPLER_PIXEL_CODE[:sample_at]
    if heap:
        header = (0xbe800309, 0xbe810380, 0x8f028508, 0xf40c0100, 0x04000000, *SAMPLER_PIXEL_CODE[4:sample_at])
    deferred = []
    if heap_sampler:
        header = (0xbe82030a, 0xbe830380, *SAMPLER_PIXEL_CODE[:4],
                  *SAMPLER_PIXEL_CODE[SAMPLER_PIXEL_CODE.index(0x7e0802ff):sample_at])
        sampler = (0xf4080501, 0xfa000010)
        if sampler_inside:
            deferred.extend(sampler)
        else:
            header = (*header[:6], *sampler, *header[6:])
    if lod:
        header = (*header, 0x7e200304, 0x7e220305, 0x7e240280)
    if heap and descriptor_inside:
        deferred, header = header[3:5], (*header[:3], *header[5:])
    code = [*header, 0x7e0c0f02, 0x7e0e0f03, 0x360c0c84,
            0x360e0e81, 0x7e1c028b, 0xbea8047e, 0x7daa0c80, 0xbf880000]
    outer_skip = len(code) - 1
    code += [0x7d8a0e80, 0xbeaa246a] if saveexec else [0xbeaa047e, 0x7daa0e80]
    inner_skip = len(code)
    sample = [0xf0800108, 0x00a10704]
    if gradients:
        # Explicit derivatives precede coordinates: dX=(.5,0), dY=(0,.5).
        sample = [0x7e1002f0, 0x7e120280, 0x7e140280, 0x7e1602f0,
                  0x7e180304, 0x7e1a0305, 0xf0880108, 0x00a10708]
    elif lod:
        sample = [0xf0900108, 0x00a10710]
    code += [0xbf880000, *deferred, *sample, 0xbf8c3f70, 0x7e1c0307]
    code[inner_skip] |= len(code) - inner_skip - 1
    if not shared_restore:
        code += [0xbefe042a]
    code[outer_skip] |= len(code) - outer_skip - 1
    code += [0xbefe0428, 0xf8001801, 14, 0xbf810000]
    user, used, bindings, features = SAMPLER_PIXEL_USER, SAMPLER_PIXEL_USED, SAMPLER_PIXEL_RESOURCES, 0
    if heap:
        user = [[0, 0, 1, 500, 8], [5, 0, 1, 0, 9]]
        used = [[2, 0, 500, 0, 0x804], [0x401, 0, 0, 0, 0]]
        bindings, features = [[2, 0, 500, 500], [1, 0, 0, 0]], 1 << 25
    if heap_sampler:
        user = [*SAMPLER_PIXEL_USER, [6, 0, 1, 0, 10]]
        used, bindings, features = SAMPLER_PIXEL_USED[:1], SAMPLER_PIXEL_RESOURCES[:1], 1 << 26
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 1, 0)], enabled=0x302,
                   user=user, used=used, bindings=bindings, features=features)


def signed_minmax_program():
    # Each pixel compares X minus eight with -2 and both signed extrema.
    code = (
        0x7e0c0f02, 0xd5260006, 0x02011106, 0xd5110008, 0x02018506, 0xd5120009,
        0x02018506, 0xd512000a, 0x0201ff06, 0x80000000, 0xd511000b, 0x0201ff06,
        0x7fffffff, 0xf800180f, 0x0b0a0908, 0xbf810000,
    )
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                   [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102)


def guarded_first_lane_program(source=0x7e120297, export_value=()):
    # Some quads skip the entire arm. Within an active quad every selected
    # lane supplies the same first-lane value, which only that arm consumes.
    code = (0xbe94047e, 0x7e0c0f02, 0x360c0c84, 0x7e10028b, 0x7daa0c80, 0xbf880003,
            source, 0x7e000509, 0x7e100200, 0xbefe0414, *export_value,
            0xf800180f, 0x08080808, 0xbf810000)
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)], [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102)


def guarded_coverage_kill_program(wave32=False, empty=False, twice=False, invalid=False, joining=False):
    position = ("SV_Position", 0, 1, 3, 0, 15, 0)
    target = ("SV_Target", 0, 64, 1, 0, 15, 0)
    mov = 0x300 if wave32 else 0x400
    # The outer selection contains a CBV read and an inner discard. Its
    # common restore intersects the saved ancestor directly with coverage.
    code = [0xbe890380, 0xf4080004, 0xfa000000, 0xbe9c007e | mov,
            0xbefe097e if wave32 else 0xbefe0a7e, 0xbe9e007e | mov,
            0x7e0c0f02, 0x360c0c83, 0x7e0e0f03, 0x360e0e81,
            0x7da40c84 if empty else 0x7da40c81,
            0xbf880000, 0xf4200400, 0xfa000000, 0x7d840e10,
            0xbe943c6a if wave32 else 0xbe94246a,
            0x8a1c7e1c if wave32 else 0x8a9c7e1c, 0xbf840000,
            0x877e1c1e if wave32 else 0x87fe1c1e]
    common = len(code) - 1
    code[11] |= common - 12
    code.extend((0x7e080297, 0xbefe001c | mov, 0xf800180f, 0x04040404, 0xbf810000))
    code[17] |= len(code) - 18
    code.extend((0xbefe001c | mov, 0xf8001890, 0, 0xbf810000))
    if invalid:
        # A temporary written only inside the arm is not the entry ancestor.
        code[common] = 0x877e1c14 if wave32 else 0x87fe1c14
    if joining:
        code = [*code[:10], 0xbf068080, 0xbf840000 | (common - 9), *code[10:]]
    if twice:
        first = [0x7e120f03, 0x36121283, 0x7da41283,
                 0x8a1c7e1c if wave32 else 0x8a9c7e1c,
                 0xbf840000, 0xbefe091c if wave32 else 0xbefe0a1c, 0xbe9e007e | mov, 0x7e16029f]
        code = [*code[:5], *first, *code[6:]]
        code[9] |= len(code) - 4 - 10
        code[code.index(0x7e080297)] = 0x7e08030b
    return program(0, code, [(*position[:-1], 3)], [target], enabled=0x302, wave32=wave32,
                   user=[[3, 0, 1, 5, 8]], used=[[0x302, 0, 5, 0, 0x804]], bindings=[[2, 1, 5, 5]])


def uniform_subset_kill_program(comparison_source=0x7e120c08, write=0x7e140297, expand=True, low_result=False, wave32=False):
    # A uniform float decides whether every selected lane survives or
    # every selected lane is removed. The complement keeps its old color.
    mov = 0x0300 if wave32 else 0x0400
    width = 0 if wave32 else 0x800000
    result = 1 if low_result else 10
    code = [0xbe820397, 0xbe84007e | mov, 0x7e0c0f02, 0x360c0c81, comparison_source, 0x7e00028b | result << 17,
            0x7d8a0c80, 0xbe803c6a if wave32 else 0xbe80246a, 0xbf880000, 0x7c0a1280, 0x876a6a7e | width, 0xbf870000,
            0x8a047e04 | width, 0xbf840000]
    wqm = 0xbe820904 if wave32 else 0xbe820a04
    if expand:
        code.append(wqm)
    code.append((0x877e027e if expand else 0x877e047e) | width)
    code[11] |= len(code) - 12
    code.append(0x7e020297 if low_result else write)
    code[8] |= len(code) - 9
    if expand:
        code.append(wqm)
    code.extend(((0x877e0200 if expand else 0x877e0400) | width, 0x877e047e | width,
                 0xf800180f, result * 0x01010101, 0xbf810000))
    code[13] |= len(code) - 14
    code.extend((0xbefe0004 | mov, 0xf8001890, 0, 0xbf810000))
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)], [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102, wave32=wave32,
        user=[[0, 0, 1, 500, 8]], used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])


def selected_first_lane_program(wave32=False, may_be_empty=False):
    # Coverage and WQM each contain every covered pixel. Choosing either can
    # change helper bits, but the first active lane sees the same broadcast.
    mov = 0x0300 if wave32 else 0x0400
    sources = 0x807e if may_be_empty else 0x147e
    code = (0xbe94007e | mov, 0xbefe097e if wave32 else 0xbefe0a7e, 0xbf078008,
            (0x85160000 if wave32 else 0x85960000) | sources, 0xbefe0016 | mov, 0x7e120208,
            0x7e180509, 0xbefe0014 | mov, 0x7e10020c, 0xf800180f, 0x08080808, 0xbf810000)
    return program(0, code, [], [("SV_Target", 0, 64, 1, 0, 15, 0)], wave32=wave32,
                   user=[[0, 0, 1, 500, 8]], used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])


def relative_vote_program(wave32=False, equal=False):
    # A draw constant selects coverage or an empty EXEC. The scalar write in
    # the zero-VCC arm remains observable after the original EXEC is restored.
    mov = 0x0300 if wave32 else 0x0400
    code = (0xbe94007e | mov, 0xbf078008, 0x8516807e if wave32 else 0x8596807e,
            0xbefe0016 | mov, 0xd4c20018, 0x00010208 if equal else 0x00010408,
            0x8a6a187e if wave32 else 0x8aea187e, 0xbe8a0387, 0xbf870001, 0xbe8a038b,
            0xbefe0014 | mov, 0x7e10020a, 0xf800180f, 0x08080808, 0xbf810000)
    return program(0, code, [], [("SV_Target", 0, 64, 1, 0, 15, 0)], wave32=wave32,
                   user=[[0, 0, 1, 500, 8]], used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])


QUAD_SIGN_INPUTS = (0x00000000, 0x80000000, 0x00000001, 0x00800000, 0xbf800000, 0x7f7fffff, 0x7f800000, 0x7fc00001)


def quad_sign_program(bits, wave32=False, varying=False, expose_scratch=False, survivors=False, keep_denorm_inputs=False):
    # One arm tests the sum across a quad, the other tests its source directly.
    # The wave chooses the arm using a separate, position-dependent predicate.
    mov = 0x300 if wave32 else 0x400
    code = [0xbe94007e | mov]
    if keep_denorm_inputs:
        code.append(0xbfa50001)  # Preserve FP32 input denormals and flush output denormals.
    if survivors:
        # Remove even columns, then expand the remaining coverage to whole quads.
        code += [0x7e100f02, 0x36101081, 0x7da41080, 0x8a147e14 if wave32 else 0x8a947e14, 0xbf840000]
    code += [0xbefe0914 if wave32 else 0xbefe0a14, 0x7e100f02, 0x36101081, 0x36101008, 0x7d8a1080]
    code += [0x7e0c0302] if varying else [0x7e0c02ff, bits]
    code += [0x7e12029f, 0xbf870008, 0x7e1202fa, 0xff0cb106, 0x06120d09, 0x7e1402fa, 0xff0c4e09,
             0x06121509, 0x7c021280, 0xbf820001, 0x7c020c80,
             0xd5010007, 0x01a92e8b, 0xbefe0314 if wave32 else 0xbefe0414,
             0xf800180f, 0x09070707 if expose_scratch else 0x07070707, 0xbf810000]
    if survivors:
        at = code.index(0xbf840000)
        code[at] |= len(code) - at - 1
        code += [0xbefe0014 | mov, 0xf8001890, 0, 0xbf810000]
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)], [("SV_Target", 0, 64, 1, 0, 15, 0)],
                   enabled=0x102, wave32=wave32, user=[[0, 0, 1, 500, 8]],
                   used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])


def same_first_lane_program(wave32=False, prior=0, varying=False):
    # On the zero-VCC edge, every active lane supplies zero to the scalar read.
    # The other edge keeps its incoming SGPR. Export both the SGPR and VCC.
    code = (0xbe94037e if wave32 else 0xbe94047e, 0xbefe097e if wave32 else 0xbefe0a7e,
            0xbe8a0380 | prior, 0x7e060f02, 0x36080681, 0x36080808, 0x7d8a0880, 0x7e0c0280,
            0xbf870007, 0x7e220306, 0x060c0d11, 0x7c020c80, 0xd5010006, 0x01a98280,
            0x7e140503 if varying else 0x7e140506, 0xbf800000,
            0xd5010007, 0x01a92e8b, 0x7e10020a, 0xbefe0314 if wave32 else 0xbefe0414,
            0xf800180f, 0x08030706, 0xbf810000)
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)], [("SV_Target", 0, 64, 1, 0, 15, 0)],
                   enabled=0x102, wave32=wave32, user=[[0, 0, 1, 500, 8]],
                   used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])


def flat_half_program(stage):
    # The signature names a half, while PSV assigns a full, noninterpolated
    # parameter channel. The guest can read both the word and its low half.
    position = ("SV_Position", 0, 1, 3, 0, 15, 0)
    vertex_id = ("SV_VertexID", 0, 6, 1, 0, 1, 1)
    attribute = ("TEXCOORD", 0, 0, 6, 1, 1, 1)
    target = ("SV_Target", 0, 64, 1, 0, 15, 0)
    if stage:
        inputs, outputs = [vertex_id], [position, attribute]
        # Each vertex exports a different word. Vertex zero supplies P0.
        code = (*VERTEX_CODE[:9], 0x4a1000ff, 0x3f803400, 0xf80000cf, 0x07060504,
                0xf8000a01, 8, 0xbf810000)
    else:
        inputs, outputs = [attribute], [target]
        code = (0xc8020002, 0x7e0216f9, 0x00040600, 0x7e0416f9, 0x00050600,
                0xf800180f, 0x00020100, 0xbf810000)
    psv = bytearray(validation(stage))
    psv[32:34] = bytes([len(inputs), len(outputs)])
    psv[35:37] = bytes([1 + max(row[4] for row in rows) for rows in (inputs, outputs)])
    names = b"\0TEXCOORD\0\0\0"
    psv.extend(struct.pack("<I", len(names)) + names + struct.pack("<3I", 1, 0, 16))
    for _, _, system, kind, register, mask, _ in inputs + outputs:
        psv.extend(struct.pack("<2I8B", int(system == 0), 0, 1, register, 0x40 | mask.bit_count(),
                               {0: 0, 1: 3, 6: 1, 64: 16}[system], kind, int(system == 0), 0, 0))
    return container(stage << 16 | 0x60, image(7 if stage else 5, code, [], []), [
        (b"ISGN", signature(inputs)), (b"OSGN", signature(outputs)), (b"PSV0", psv)])


def geometry_code():
    # A geometry invocation receives the three input offsets in v0/v1.
    # Read their positions through LDS, resize the triangle, then emit it.
    geometry = [0x9400ff03, 0x00080008, 0x92fe8000, 0xbf06c000, 0x85fe7ec1,
                0xd7650002, 0x000100c1, 0xd7660002, 0x000204c1,
                0xd543000c, 0x000a04b0,  # v12 = 48 * lane + s2
                0x341a0082, 0x361a1aff, 0x3fffc, 0x2c1c008e, 0x361c1cff, 0x3fffc,
                0x341e0282, 0xbe910380, 0xf4080108, 0xfa000040, # descriptor s[4:7] from s16 + 64
                0xf4240102, 0xfa000000]  # load X and Y offsets
    for vertex in range(3):
        pair = vertex * 0x404
        geometry.extend((0xd8dc0100, 0x0400000d + vertex, 0xd8dc0302, 0x0600000d + vertex,
                         0xd54b0004, 0x00120813, 0xd54b0005, 0x00160a13,
                         0xd8380100 + pair, 0x0005040c, 0xd8380302 + pair, 0x0007060c, 0xbf900022))
    geometry.extend((0xbf900012, 0xbf900003, 0xbf810000))
    return geometry


def geometry_root(visibility=4, kind=2, offset=2, flags=0):
    # Parameter zero holds the CBV at physical table element two. Parameter
    # one supplies the scale. The application uses different host registers.
    return struct.pack("<23I", 2, 2, 24, 0, 0, flags, 0, visibility, 48, 1, 4, 80, 1, 56,
                       kind, 1, 37, 4, 0, offset, 51, 7, 1)


def geometry_program(geometry, root=None):
    position = ("SV_Position", 0, 1, 3, 0, 15, 0)
    info = bytearray(validation(2, [[2, 2, 6, 6], [2, 1, 502, 502]]))
    struct.pack_into("<3I", info, 4, 3, 5, 1)  # triangle input, triangle strip output, stream zero
    struct.pack_into("<H", info, 30, 3)
    location = 0x30b if root is None else 0x10b
    parts = [(b"ISGN", signature([(*position[:-1], 15)])), (b"OSGN", signature([position])), (b"PSV0", info)]
    if root is not None:
        parts.append((b"RTS0", root))
    return container(0x20060, image(3, geometry,
        [[3, 16, 1, 6, 8], [0, 0, 1, 502, location]],
        [[0x302, 16, 6, 0, 0x804], [2, 0, 502, 0, location << 8 | 4]]), parts)


def raw_vertex_program(*, condition=None, position_arms=None, after_arms=(), skip_empty=True, position_select=None, packed_position=None, root=None,
                       user=None, used=None, bindings=None, extent=0xbe9203c1, format_word=0x11014fac):
    # Assemble a byte-address SRV from the root GPU address in s10:s11.
    # Each vertex fetches four position words at a 16-byte offset.
    code = (0x8811ff0b, 0x10000, 0xbe90030a, extent, 0xbe9303ff, format_word, 0x34000084,
            0xe0381000, 0x80040400, 0xbf8c3f70, 0xf80008cf, 0x07060504, 0xbf810000)
    if packed_position is not None:
        # Two signed normalized halves supply XY, or four normalized bytes supply XYZW.
        fetch = (0xe8c11000, 0x80040400, 0x7e0c0280, 0x7e0e02f2) if packed_position == "snorm" else (0xe9c31000, 0x80040400)
        code = (*code[:7], *fetch, *code[9:])
    if condition is not None:
        # A uniform buffer word selects EXEC or zero. The same mask drives an
        # explicit vector select and a VCC branch after the buffer read.
        code = (*code[:-3], 0xf4200208, 0xfa000030, 0xbf8cc07f, 0xbf078008, 0x8594807e,
                *condition, 0x061008f0, 0xd5010004, 0x00521104, 0x87ea147e, 0xbf860001,
                0x060a0af0, *code[-3:])
    if position_arms is not None:
        # Vertex 1 has byte offset 16. Each arm defines the exported X from
        # scratch, so the join must preserve the value written by that vertex.
        first, second = position_arms
        # A one-armed branch starts with the fetched X as its default.
        default = (0x7e120304,) if second is None else ()
        def arm(body):
            return (0xbf880000 | len(body), *body) if skip_empty else body
        alternate = () if second is None else (0x8afe7e14, *arm(second))
        code = (*code[:-3], *default, 0xbe94047e, 0x7da40090, *arm(first),
                *alternate, 0xbefe0414, *after_arms,
                0xf80008cf, 0x07060509, 0xbf810000)
    if position_select is not None:
        # The SGPR pair holds one comparison bit per vertex. Select X using
        # that vertex's bit, keeping the fetched Y, Z and W.
        code = (*code[:-3], 0xd4c20014, 0x00020090, *position_select, 0xd5010009, 0x0051e0f3,
                0xf80008cf, 0x07060509, 0xbf810000)
    return program(1, code, [("SV_VertexID", 0, 6, 1, 0, 1, 1)], [("SV_Position", 0, 1, 3, 0, 15, 0)],
                   user=[[1, 0, 2, 7, 10]] if user is None else user,
                   used=[[0x100, 0, 7, 1, 0xa04]] if used is None else used,
                   bindings=[[4, 3, 7, 7]] if bindings is None else bindings, root=root)


def heap_vertex_code():
    # Select a 32-byte descriptor, load one bias word and a 16-byte vertex,
    # then add the bias to X. The scalar load reuses the root index register.
    return [0xbe800309, 0xbe810380, 0x8f028508, 0xf4080400, 0x04000000,
            0xf4200208, 0xfa000030, 0x34000084, 0xe0381000, 0x80040400,
            0xbf8c0000, 0x06080808, 0xf80008cf, 0x07060504, 0xbf810000]


def heap_vertex_program(code):
    return program(1, code, [("SV_VertexID", 0, 6, 1, 0, 1, 1)], [("SV_Position", 0, 1, 3, 0, 15, 0)],
                   user=[[0, 0, 1, 500, 8], [5, 0, 1, 0, 9]], used=[[2, 0, 500, 0, 0x804]],
                   bindings=[[2, 0, 500, 500]], features=1 << 25)


def heap_texel_vertex_program(mip=False, sparse=False, short_descriptor=False, clobber=False, packed=False):
    # VertexID addresses a float4 position in a heap Texture1D. Two sparse
    # loads exercise the channel packing independently from the full load.
    code = [0xbe800309, 0xbe810380, 0x8f028508,
            0xf4080400 if short_descriptor else 0xf40c0400, 0x04000000]
    if mip:
        code += [0x7e020281]
    if clobber:
        code += [0xbe970380]
    op = 0xf0041000 if mip else 0xf0001000
    flags = 1 << 30 if packed else 0
    if sparse:
        code += [op | 0x500, 0x00040400 | flags, op | 0xa00, 0x00040600 | flags]
    else:
        code += [op | 0xf00, 0x00040400 | flags]
    code += [0xbf8c3f70, 0xf80008cf, 0x07050604 if sparse else 0x07060504, 0xbf810000]
    return heap_vertex_program(code)


def flat_heap_texel_vertex_program(clobber_vcc=False):
    body = [0x7e020281, *([0x7d840080] if clobber_vcc else [])]
    code = [0xbe8c0309, 0xbe8d0380, 0x8f0e8508, 0xf40c0406, 0x1c000000,
            0x7e020280, 0x7d840082, 0xbea8047e, 0x7da40081,
            0xbf880000 | len(body), *body, 0xbefe0428,
            0xf0041f00, 0x00040400, 0xbf8c3f70, 0x020a0af2,
            0xf80008cf, 0x07060504, 0xbf810000]
    return heap_vertex_program(code)


def shared_heap_texel_vertex_program(early_restore=False, clobber=False):
    # All narrowing EXECZ edges share the outer restore. The initial load
    # supplies the position of vertices which skip either selected region.
    code = [0xbe8c0309, 0xbe8d0380, 0x8f0e8508, 0xf40c0406, 0x1c000000,
            0xf0001f00, 0x00040400, 0xbf8c3f70, 0x7d840082,
            0xd4c20000, 0x02020081, 0xbea82400, 0xbf880000]
    outer = len(code) - 1
    code += [0xbeaa047e, 0x7da40081, 0xbf880000]
    inner = len(code) - 1
    code += [0x7e020281, 0xf0041f00, 0x00040400, 0xbf8c3f70]
    if clobber:
        code += [0xbea90380]
    code[inner] |= len(code) - inner - 1
    if early_restore:
        # Restoring the ancestor mask before its join would reactivate
        # vertices which skipped this parent arm.
        code += [0xbefe0428, 0x7e020280]
    code[outer] |= len(code) - outer - 1
    # CMPX changes EXEC only. The original VCC still selects vertex 2's Y.
    code += [0xbefe0428, 0x020a0af2, 0xf80008cf, 0x07060504, 0xbf810000]
    return heap_vertex_program(code)


def guarded_heap_texel_vertex_program(nested=False, deferred=False, invalid_mask=False, escape_scalar=False):
    descriptor = [0xf40c0406, 0x1c000000]
    code = [0xbe8c0309, 0xbe8d0380, 0x8f0e8508]
    if not deferred:
        code += descriptor
    code += [0xd4c20000, 0x02020081, 0xbea82400, 0xbf880000]
    first_skip = len(code) - 1
    code += [*(descriptor if deferred else []), 0x7e020281, 0xf0041f00, 0x00040400, 0xbf8c3f70]
    if invalid_mask:
        code += [0xbea90380]
    code[first_skip] |= len(code) - first_skip - 1
    code += [0x8afe7e28, 0xbf880000]
    other_skip = len(code) - 1
    if nested:
        code += [0xbeaa047e, 0x7da40082, 0xbf880000]
        inner_skip = len(code) - 1
        code += [*(descriptor if deferred else []), 0xf0001f00, 0x00040400, 0xbf8c3f70]
        code[inner_skip] |= len(code) - inner_skip - 1
        code += [0x8afe7e2a, 0xbf880000]
        inner_other = len(code) - 1
        code += [*(descriptor if deferred else []), 0xf0001f00, 0x00040400, 0xbf8c3f70]
        code[inner_other] |= len(code) - inner_other - 1
        code += [0xbefe042a]
    else:
        code += [*(descriptor if deferred else []), 0xf0001f00, 0x00040400, 0xbf8c3f70]
    code[other_skip] |= len(code) - other_skip - 1
    code += [0xbefe0428]
    if escape_scalar:
        code += [0xbf840001, 0xbf800000]
    code += [0xf80008cf, 0x07060504, 0xbf810000]
    return heap_vertex_program(code)


def vertex_texel_programs():
    shaders = {}
    for mip in (False, True):
        for sparse in (False, True):
            name = "heap_texel_vertex" + ("_sparse" if sparse else "") + ("_mip" if mip else "")
            shaders[name] = heap_texel_vertex_program(mip, sparse)
    for nested in (False, True):
        for deferred in (False, True):
            name = "heap_texel_vertex_guarded" + ("_nested" if nested else "") + ("_deferred" if deferred else "")
            shaders[name] = guarded_heap_texel_vertex_program(nested, deferred)
    shaders["heap_texel_vertex_shared"] = shared_heap_texel_vertex_program()
    shaders["heap_texel_vertex_guarded_flat"] = flat_heap_texel_vertex_program()
    return shaders


def vertex_texel_reference(name):
    mip = "(id == 1 ? 1 : 0)" if "guarded" in name or name.endswith("shared") else "1" if name.endswith("mip") else "0"
    return ("cbuffer Choice : register(b500) { uint index; };\n"
            "float4 main(uint id : SV_VertexID) : SV_Position {\n"
            "    Texture1D<float4> tex = ResourceDescriptorHeap[index];\n"
            f"    return tex.Load(int2(id, {mip}));\n"
            "}\n")


def vertex_texel_expected(name, clipped):
    mip = name.endswith(("mip", "shared")) or "guarded" in name
    right = (-.5 if clipped else 1) if mip else (.5 if clipped else 3)
    span = 8 * (right + 1)
    return b"".join(struct.pack("<4f", 6, 6, 6, 6)
                    if (not clipped or 3 <= x < 11 and 3 <= y < 11) and (x + .5) / span + (y + .5) / 32 < 1
                    else struct.pack("<4I", 17, 29, 43, 71)
                    for y in range(16) for x in range(16))


def raw_vertex_root(kind=3, visibility=1, flags=0):
    return struct.pack("<12I", 2, 1, 24, 0, 0, flags, kind, visibility, 36, 11, 5, 0)


def merged_vertex_code():
    # ES receives its fetch address in s12:s13 and the next stage in s6:s7.
    # Each lane writes its position and varying to its own 32-byte LDS record.
    return [0x9417ff03, 0x80000, 0x92fe8017, 0xbf06c017, 0x85fe7ec1,
            0xbe97030d, 0x870dff0d, 255, 0xbe8c210c, 0xbe980406,
            0x9386ff03, 0x40018, 0x8f068b06, 0xd7650002, 0x000100c1,
            0xd7660002, 0x000204c1, 0xd543000f, 0x00194102,
            0x7e160280, 0x7e1802f2, 0xd9380100, 0x000b090f, 0xd9340010,
            0x00000d0f, 0xbe860418, 0xbe8d0317, 0xbf8a0000, 0xbe802018, 0xbf810000]


def vertex_store_code(selected):
    work = (0xf4080404, 0xfa000000, 0x7e02028e, 0xbf8cc07f, 0xe0702000, 0x80040100)
    return [0xbe890380, 0xbe8c047e, 0x7da40080 + selected, 0xbf880000 + len(work),
            *work, 0xbefe040c, *VERTEX_CODE[:9], 0xf80008cf, 0x07060504, 0xbf810000]


def vertex_store_program(code):
    return program(1, code, [("SV_VertexID", 0, 6, 1, 0, 1, 1)], [("SV_Position", 0, 1, 3, 0, 15, 0)],
                   user=[[3, 0, 1, 18, 8]], used=[[0x303, 0, 18, 4, 0x804]], bindings=[[8, 1, 18, 18]])


def masked_sample_code(select):
    sample = SAMPLER_PIXEL_CODE.index(0xf09c0108)
    body = (*SAMPLER_PIXEL_CODE[2:10], 0xf0940108, 0x00a10703)
    return [*SAMPLER_PIXEL_CODE[:2], 0x7e0c0f02, 0x36020c83, 0x7e0e0287,
            0x100804f0, 0x7e0a02f0, 0x7e0602f2, 0xd4c2000c, 0x02020280 + select,
            0xbe8c240c, 0xbf880000 + len(body), *body, 0xbefe040c, *SAMPLER_PIXEL_CODE[sample + 2:]]


def masked_compare_code(select, *, after_restore=()):
    # The first comparison writes VCC. The second reuses the scalar pair that held
    # the texture descriptor. Each selected lane combines the two results.
    body = (*SAMPLER_PIXEL_CODE[2:4], 0x7d820c88, 0xf0000108, 0x00010404, 0xbf8c3f70,
            0xd4c10004, 0x02020885, 0x8784046a, 0xd5010007, 0x00112e8b)
    return (*SAMPLER_PIXEL_CODE[:2], 0x7e0c0f02, 0x36020c83, 0x7e080281, 0x7e0a0281,
            0x7e0e0287, 0xbe8c047e, 0x7da40280 + select, 0xbf880000 + len(body),
            *body, 0xbefe040c, *after_restore, 0xf8001801, 7, 0xbf810000)


def programs(packed=False):
    position = ("SV_Position", 0, 1, 3, 0, 15, 0)
    varying = ("TEXCOORD", 0, 0, 3, 1, 15, 0)
    target = ("SV_Target", 0, 64, 1, 0, 15, 0)
    # Export the position, then use v_fma_f32 to map its X coordinate to [0, 1].
    # Both parameter registers share the semantic name and have different indices.
    position_code = (*VERTEX_CODE[:9], 0xf80000cf, 0x07060504, 0xd54b0004, 0x03c1e104)
    vs = (*position_code, 0xf800020f, 0x07060504, 0xf8000a1f, 0x07060504, 0xbf810000)
    # Perspective-center I/J occupy v0:v1, fragment X/Y occupy v2:v3.
    ps = (0xc8100000, 0xc8110001, 0xc8140100, 0xc8150101,
          0xf800180f, 0x05040302, 0xbf810000)
    constant = (0x7e000297, 0x7e0202ae, 0x7e0402ff, 67, 0x7e0602ff, 89,
                0xbf800000, 0xbf800000, 0x5e080300, 0x5e0a0702, 0xf8001c0f, 0x00000504, 0xbf810000)
    vs_outputs = [position, varying, ("TEXCOORD", 1, 0, 3, 2, 15, 0)]
    ps_inputs = [(*position[:-1], 3), (*varying[:-1], 3)]
    if packed:
        # Two float semantics share one register. Two half semantics share the
        # register 8 and are both exported in one hardware parameter word.
        vs_outputs = [("TEXCOORD", 1, 0, 3, 1, 2, 0), ("TEXCOORD", 0, 0, 3, 1, 1, 0),
                      ("COLOR", 1, 0, 6, 8, 2, 0), ("COLOR", 0, 0, 6, 8, 1, 0), position]
        ps_inputs = [(*e[:-1], e[-2]) for e in vs_outputs]
        # The low half truncates a positive offset just below one binary16 ULP.
        # The high varies from 1 to 1 + 20/1024 across the triangle.
        vs = (*position_code, 0x061408ff, 0x3f801c00, 0x7e1802ff, 0x3f828000, 0x021618f2, 0x5e10170a,
              0xf8000203, 0x00000406, 0xf8000a11, 8, 0xbf810000)
        # Interpolate attr0.y and both halves of attr1.x. P2 replaces just
        # the low half of its destination, whose high half holds a sentinel.
        ps = (0xc8100100, 0xc8110101, 0x7e0a02ff, 0xabcd7654, 0x7e0c02ff, 0x12344321,
              0xd7420009, 0x02020001, 0xd75a0005, 0x04260201,
              0xd7420009, 0x02020101, 0xd75a0006, 0x04260301,
              0xf800180f, 0x06050402, 0xbf810000)
        # P1 and P2 alias in the first pair. The second writes a fresh register.
        # Both low halves are consumed by a conversion that overwrites the word.
        converted = (0xd7420005, 0x02020001, 0xd75a0005, 0x04160201, 0x7e0a1705,
                     0xd7420009, 0x02020101, 0xd75a0006, 0x04260301, 0x7e0c1706,
                     0xf800180f, 0x06050302, 0xbf810000)
    shaders = {
        "vertex": program(1, vs, [("SV_VertexID", 0, 6, 1, 0, 1, 1)], vs_outputs),
        "copy": program(0, ps, ps_inputs, [target], enabled=0x302),
        "inplace": program(0, converted, ps_inputs, [target], enabled=0x302) if packed else program(0, constant, [], [target]),
    }
    if packed:
        # RDNA2 stores the two vertex differences in binary16 before P1/P2.
        # 1 -> -3.005859375 has an inexact difference, rounded to -4.0078125.
        wide_vs = tuple(0xc0406000 if w == 0x3f828000 else w for w in vs)
        shaders["wide_vertex"] = program(1, wide_vs, [("SV_VertexID", 0, 6, 1, 0, 1, 1)], vs_outputs)
        shaders["half_delta"] = shaders["copy"]
        # The guest may declare more varyings than this pixel shader reads.
        # Leave the live packed attributes at their original registers.
        unused = [("TEXCOORD", 2 * row + col, 0, 3, row, mask, 0)
                  for row in range(9, 22) for col, mask in enumerate((7, 8))]
        shaders["copy"] = program(0, ps, [*unused, *ps_inputs], [target], enabled=0x302)
        # Set FP_ROUND16_64 to RTZ, issue both P1s, then retire P2s in reverse.
        rtz = (0xba800881, 3, *ps[:6], 0xd7420009, 0x02020001, 0xd742000a, 0x02020101,
               0xd75a0006, 0x042a0301, 0xd75a0005, 0x04260201, *ps[-3:])
        shaders["half_rtz"] = program(0, rtz, ps_inputs, [target], enabled=0x302)
        shaders["half_reset"] = program(0, (0xba800881, 3, 0xba800881, 0, *ps), ps_inputs, [target], enabled=0x302)
        # Both P2 destinations start uninitialized. Take only their low halves.
        consumers = (*rtz[:2], *rtz[8:-3], 0xd7110007, 0x00020d05,
                     0xcc200008, 0x1a020d05, 0x7e0c1706, 0xf800180f, 0x06080702, 0xbf810000)
        shaders["half_consumers"] = program(0, consumers, ps_inputs, [target], enabled=0x302)
        # The second hardware color export feeds the second declaration, SV_Target2.
        sparse = (*constant[:6], 0xf800000f, 0x03020100, 0xf800181f, 0x00010203, 0xbf810000)
        shaders["sparse"] = program(0, sparse, [], [target, ("SV_Target", 2, 64, 1, 2, 15, 0)])
    else:
        # A fetch-shader call populates four VGPRs for each live input row.
        # The unused COLOR between the two live rows occupies no guest VGPRs.
        fetched = (0xbe842104, 0x7e0c0280, 0x7e0e02f2, 0xf80000cf, 0x07060504,
                   0xf8000a03, 0x00000908, 0xbf810000)
        ia = [("POSITION", 0, 0, 3, 0, 3, 3), ("COLOR", 0, 0, 1, 3, 1, 0),
              ("TEXCOORD", 1, 0, 3, 7, 3, 3)]
        shaders["fetch_vertex"] = program(1, fetched, ia, [position, ("TEXCOORD", 0, 0, 3, 1, 3, 0)])
        shaders["fetched"] = program(0, ps, [ps_inputs[0], ("TEXCOORD", 0, 0, 3, 1, 3, 3)], [target], enabled=0x302)
        shaders["merged_vertex"] = program(1, merged_vertex_code(), ia, [position, ("TEXCOORD", 0, 0, 3, 1, 3, 0)])
        shaders["merged_fetched"] = shaders["fetched"]
        shaders["snorm_vertex"] = raw_vertex_program(packed_position="snorm")
        shaders["unorm_vertex"] = raw_vertex_program(packed_position="unorm")
        shaders["raw_vertex"] = raw_vertex_program()
        shaders["heap_raw_vertex"] = heap_vertex_program(heap_vertex_code())
        shaders.update(vertex_texel_programs())
        descriptor = heap_vertex_code()[:5]
        for name, read in (("heap_float_vertex", (0xe00c2000, 0x80040400, 0xbf8c3f70)),
                           ("heap_uint_vertex", (0xe0002000, 0x80040800, 0xbf8c3f70,
                                                 0x7e080d08, 0x100808ff, 0x3d800000, 0x060808f3,
                                                 0x7e0202ff, 0xc0400000, 0x7d840082, 0x020a02f2,
                                                 0x7e0c0280, 0x7e0e02f2))):
            # Float records supply the position directly. Unsigned elements
            # encode X in sixteenths and vertex ID supplies the other coordinates.
            shaders[name] = heap_vertex_program((*descriptor, *read, 0xf80008cf, 0x07060504, 0xbf810000))
        shaders["select_vertex"] = raw_vertex_program(position_select=())
        # Union vertices 0 and 1, then intersect with the nonzero vertices.
        # Only vertex 1 receives the positive X coordinate.
        shaders["mask_logic_vertex"] = raw_vertex_program(position_select=(
            0x7d840080, 0x88946a14, 0x7d8a0080, 0x8794146a))

        shaders["xor_vertex"] = raw_vertex_program(position_select=(0x7d840080, 0x88946a14, 0x89946a14))

        shaders["complement_vertex"] = raw_vertex_program(position_select=(
            0xd4c50014, 0x00020090, 0x8994c114))

        shaders["uniform_compare_vertex"] = raw_vertex_program(condition=(
            0xd4c20014, 0x00010008, 0x8aea147e, 0x8594807e))
        shaders["offset_vertex"] = raw_vertex_program(position_arms=((0x4e12008f, 0x7e120d09, 0x101212f0), None))
        # Each arm writes its own scalar immediate before the vertex reads it.
        shaders["arm_scalar_vertex"] = raw_vertex_program(position_arms=(
            (0xbe8203f0, 0x7e120202), (0xbe8203f3, 0x7e120202)))
        shaders["unskipped_vertex"] = raw_vertex_program(
            position_arms=((0x7e1202f0,), (0x7e1202f3,)), skip_empty=False)
        shaders["arms_vertex"] = raw_vertex_program(position_arms=((0x7e1202f0,), (0x7e1202f3,)))
        shaders["mask_raw_vertex"] = raw_vertex_program(condition=())
        # Convert the uniform reciprocal and use its high product to recover SCC.
        shaders["reciprocal_vertex"] = raw_vertex_program(condition=(
            0x7e120e08, 0x4a121281, 0x7e120d09, 0x7e125709, 0x0e1212f4,
            0x7e120f09, 0x7e120509, 0x9a89ff09, 0x80000000, 0xbf068009, 0x8594807e))
        # Complement the saved mask. Each uniform arm writes a different VGPR
        # value, then a first-lane read rebuilds the original scalar condition.
        shaders["first_vertex"] = raw_vertex_program(condition=(
            0x8aea147e, 0xbf860002, 0x7e120280, 0xbf820001, 0x7e120281,
            0x7e140309, 0x7e12050a, 0xbf068109, 0x8594807e,
        ))
        shaders["rooted_raw_vertex"] = raw_vertex_program(root=raw_vertex_root())
        # Read a fixed R32_FLOAT texture through its UAV descriptor.
        texel = (*SAMPLER_PIXEL_CODE[:4], 0x7e080281, 0x7e0a0281, 0xf0000108, 0x00010604,
                 0xbf8c3f70, 0xf8001801, 6, 0xbf810000)
        shaders["uav_texel"] = program(0, texel, [], [(*target[:5], 1, 0)], user=SAMPLER_PIXEL_USER,
                                       used=[[0x303, 0, 0, 0, 0x10908]], bindings=[[6, 1, 0, 0]])
        # Store one float4 at each covered pixel and export the X position.
        store = (*SAMPLER_PIXEL_CODE[:4], 0x7e0c0f02, 0x7e0e0f03, 0x7e0802f4, 0x7e0a02ff, 0x40400000,
                 0xf0201f08, 0x00010206, 0xf8001801, 2, 0xbf810000)
        shaders["uav_store"] = program(0, store, [(*position[:-1], 3)], [(*target[:5], 1, 0)], enabled=0x302,
                                       user=SAMPLER_PIXEL_USER, used=[[0x303, 0, 0, 0, 0x10908]], bindings=[[6, 1, 0, 0]])
        # The NSA word supplies Y separately. Swap X and Y so a lowering
        # that reads the consecutive VGPR instead writes the wrong texel.
        swapped = (*store[:9], 0xf0201f0a, 0x00010207, 0xfafbfc06, *store[11:])
        shaders["uav_store_nsa"] = program(0, swapped, [(*position[:-1], 3)], [(*target[:5], 1, 0)], enabled=0x302,
                                           user=SAMPLER_PIXEL_USER, used=[[0x303, 0, 0, 0, 0x10908]], bindings=[[6, 1, 0, 0]])
        guarded_store = (*store[:9], 0x36100c81, 0xbe94047e, 0x7daa1080, 0xbf880002,
                         *store[9:11], 0xbefe0414, *store[11:])
        shaders["uav_store_mask"] = program(0, guarded_store, [(*position[:-1], 3)], [(*target[:5], 1, 0)], enabled=0x302,
                                            user=SAMPLER_PIXEL_USER, used=[[0x303, 0, 0, 0, 0x10908]], bindings=[[6, 1, 0, 0]])
        for name, narrow, mode, nsa in WIDE_TEXTURE_ATOMICS:
            shaders[name] = texture_min_program(mode, wave32=narrow, op="umax", wide=True, nsa=nsa)
        for name, op, dim, narrow, mode, nsa in TEXTURE_EXTREMA:
            shaders[name] = texture_min_program(mode, wave32=narrow, op=op, dim=dim, nsa=nsa, negative=True)
        for name, mode, narrow in TEXTURE_MINS:
            shaders[name] = texture_min_program(mode, wave32=narrow)
        shaders["raw_table"] = pixel()
        # All helper and covered lanes read the same dword. Restore coverage
        # before taking the first lane and exporting its value.
        first_buffer = (0xbe8a047e, 0xbefe0a7e, *PIXEL_CODE[:8], 0xbefe040a,
                        0x7e180500, 0x7e00020c, *PIXEL_CODE[8:])
        shaders["first_buffer"] = program(0, first_buffer, [position], [(*target[:5], 1, 0)],
                                          user=PIXEL_USER, used=PIXEL_USED, bindings=PIXEL_RESOURCES)
        # Odd columns issue a raw SRV load. Even columns retain the sentinel.
        guarded_raw = (*PIXEL_CODE[:5], 0x7e080289, 0x7e100f02, 0x36021081, 0xbe8c047e, 0x7daa0280,
                       0xbf880002, 0xe0300000, 0x80010400, 0xbefe040c, 0xf800180f, 0x04040404, 0xbf810000)
        shaders["guarded_raw"] = program(0, guarded_raw, [(*position[:-1], 1)], [target], enabled=0x102,
                                        user=PIXEL_USER, used=PIXEL_USED, bindings=PIXEL_RESOURCES)
        # A two-word scalar read starts at byte four and crosses an element
        # boundary in the structured view. Only odd columns receive it.
        scalar_read = (*guarded_raw[:10], 0xbf880003, 0xf4240402, 0xfa000004, 0x7e080211, *guarded_raw[13:])
        for name, shape, kind in (("guarded_scalar_raw", 1, 4), ("guarded_scalar_struct", 8, 5)):
            shaders[name] = program(0, scalar_read, [(*position[:-1], 1)], [target], enabled=0x102, user=PIXEL_USER,
                                    used=[[0x300, 16, 3, shape, 0x10904]], bindings=[[kind, 2, 3, 3]])
        # Load a dword through the descriptor and return its byte count alongside it.
        count_code = (*PIXEL_CODE[:8], 0x7e020206, 0xf8001803, 0x0100, 0xbf810000)
        shaders["raw_count"] = program(0, count_code, [position], [(*target[:5], 3, 0)],
                                       user=PIXEL_USER, used=PIXEL_USED, bindings=PIXEL_RESOURCES)
        # Read two packed elements eight bytes apart. The address aliases the
        # first destination, so every component must use the original address.
        for name, encoding in (("raw_rgb10a2", 0xe9931000), ("raw_rgba8", 0xe9e31000), ("raw_rgba16", 0xea2b1000),
                               ("raw_unorm8", 0xe9c31000), ("raw_unorm16", 0xe8b91000), ("raw_snorm16", 0xe8c11000)):
            code = (*PIXEL_CODE[:5], 0x7e000f02, 0x36000081, 0x34000083, encoding, 0x80010000,
                    0xbf8c3f70, 0xf800180f, 0x03020100, 0xbf810000)
            if name in ("raw_snorm16", "raw_unorm16"):
                code = (*code[:-3], 0x7e040280, 0x7e060280, *code[-3:])  # only XY were loaded
            shaders[name] = program(0, code, [(*position[:-1], 1)], [target], enabled=0x102,
                                    user=PIXEL_USER, used=PIXEL_USED, bindings=PIXEL_RESOURCES)
        for narrow in (False, True):
            shaders[f"sample_retiring_loop_{int(narrow)}_3"] = retiring_loop_program(narrow, 3, sampled=True)
            shaders[f"sample_descriptor_retirement_{int(narrow)}"] = descriptor_retirement_program(narrow)
        for looped in (False, True):
            shaders[f"sample_private_layout_{int(looped)}"] = private_sampler_layout_program(looped)
        for name, narrow, mode, nsa in ARRAY_COMPARISONS:
            shaders[name] = array_comparison_program(narrow, mode, nsa)
        for name, dim, narrow, mode in DIMENSIONAL_SAMPLES:
            shaders[name] = dimensional_sample_program(dim, narrow, mode)
        for name, sample in (("sample_zero", 0xf09c0108), ("sample_auto", 0xf0800108)):
            code = tuple(sample if word == 0xf09c0108 else word for word in SAMPLER_PIXEL_CODE)
            shaders[name] = program(0, code, [position], [(*target[:5], 1, 0)], enabled=2,
                                    user=SAMPLER_PIXEL_USER, used=SAMPLER_PIXEL_USED, bindings=SAMPLER_PIXEL_RESOURCES)
        sample_at = SAMPLER_PIXEL_CODE.index(0xf09c0108)
        for name, narrow, mode, half in UNIFORM_SAMPLES:
            shaders[name] = uniform_sample_program(narrow, mode, half)
        shaders["sample_cube_guard"] = cube_sample_program(guarded=True)
        shaders["sample_cube_lod"] = cube_sample_program(lod=True)
        for narrow in (False, True):
            for mode in ("grad", "grad_cl"):
                shaders[f"sample_heap_cube_{int(narrow)}_{mode}"] = cube_sample_program(heap=True, wave32=narrow, gradient=mode)
            shaders[f"sample_grad_cl_{int(narrow)}"] = planar_gradient_clamp_program(narrow)
            shaders[f"sample_heap_cube_{int(narrow)}_lod"] = cube_sample_program(heap=True, wave32=narrow, lod=True)
            for guarded in (False, True):
                shaders[f"sample_heap_cube_{int(narrow)}_{int(guarded)}"] = cube_sample_program(
                    heap=True, guarded=guarded, wave32=narrow)
        shaders["sample_nested_cmpx"] = nested_sample_program()
        shaders["sample_nested_save"] = nested_sample_program(saveexec=True)
        shaders["sample_nested_shared"] = nested_sample_program(shared_restore=True)
        shaders["sample_nested_grad"] = nested_sample_program(gradients=True)
        shaders["sample_nested_grad_shared"] = nested_sample_program(shared_restore=True, gradients=True)
        shaders["sample_heap_sampler_nested"] = nested_sample_program(heap_sampler=True)
        shaders["sample_heap_sampler_nested_load"] = nested_sample_program(heap_sampler=True, sampler_inside=True)
        shaders["sample_heap_sampler_nested_grad"] = nested_sample_program(heap_sampler=True, gradients=True)
        shaders["sample_nested_lod"] = nested_sample_program(lod=True)
        shaders["sample_heap_nested"] = nested_sample_program(heap=True)
        shaders["sample_heap_nested_load"] = nested_sample_program(heap=True, descriptor_inside=True)
        shaders["sample_cube"] = cube_sample_program()
        # A one-texel X derivative gives LOD zero. A bias of one selects the
        # distinct 1x1 mip, while zero preserves the two base-level columns.
        for name, bias in (("sample_bias", 0x7e0602f2), ("sample_bias_zero", 0x7e060280)):
            code = (*SAMPLER_PIXEL_CODE[:sample_at], 0x100804f0, bias, 0xf0940108, 0x00a10703,
                    *SAMPLER_PIXEL_CODE[sample_at + 2:])
            shaders[name] = program(0, code, [(*position[:-1], 1)], [(*target[:5], 1, 0)], enabled=0x102,
                                    user=SAMPLER_PIXEL_USER, used=SAMPLER_PIXEL_USED, bindings=SAMPLER_PIXEL_RESOURCES)
        # Only column one of each four-column group samples. A neighbor's
        # coordinate supplies the derivative that selects the second mip.
        for name, select in (("sample_masked", 1), ("sample_masked_empty", 4)):
            shaders[name] = program(0, masked_sample_code(select), [(*position[:-1], 1)], [(*target[:5], 1, 0)], enabled=0x102,
                                    user=SAMPLER_PIXEL_USER, used=SAMPLER_PIXEL_USED, bindings=SAMPLER_PIXEL_RESOURCES)
        # A compare changes EXEC before the descriptor load. The fetch
        # overwrites its coordinate VGPR in the selected columns only.
        for name, select in (("sample_masked_texel", 1), ("sample_masked_texel_empty", 4)):
            body = (*SAMPLER_PIXEL_CODE[2:4], 0xf0000108, 0x00010404)
            code = (*SAMPLER_PIXEL_CODE[:2], 0x7e0c0f02, 0x36020c83, 0x7e080281, 0x7e0a0281,
                    0xbe8c047e, 0x7da40280 + select, 0xbf880000 + len(body), *body, 0xbefe040c,
                    0xf8001801, 4, 0xbf810000)
            shaders[name] = program(0, code, [(*position[:-1], 1)], [(*target[:5], 1, 0)], enabled=0x102,
                                    user=SAMPLER_PIXEL_USER, used=SAMPLER_PIXEL_USED, bindings=SAMPLER_PIXEL_RESOURCES)
        for name, select in (("sample_masked_compare", 1), ("sample_masked_compare_empty", 4)):
            code = masked_compare_code(select)
            shaders[name] = program(0, code, [(*position[:-1], 1)], [(*target[:5], 1, 0)], enabled=0x102,
                                    user=SAMPLER_PIXEL_USER, used=SAMPLER_PIXEL_USED, bindings=SAMPLER_PIXEL_RESOURCES)
        # Moving half a texel per pixel gives unclamped LOD -1. The sampler
        # clamps to level zero. Both query components are packed in DMASK order.
        lod = (*SAMPLER_PIXEL_CODE[:sample_at], 0x100804ff, 0x3e800000, 0xf1800308, 0x00a10704,
               0xf8001803, 0x0807, 0xbf810000)
        shaders["sample_lod"] = program(0, lod, [(*position[:-1], 1)], [(*target[:5], 3, 0)], enabled=0x102,
            user=SAMPLER_PIXEL_USER, used=SAMPLER_PIXEL_USED, bindings=SAMPLER_PIXEL_RESOURCES)
        lequal_sampler = tuple(0xb0143092 if w == 0xb0140092 else w for w in SAMPLER_PIXEL_CODE[:sample_at])
        comparison = (*lequal_sampler, 0x7e0602ff, 0x3e800000, 0xf0bc0108, 0x00a10703,
                      *SAMPLER_PIXEL_CODE[sample_at + 2:])
        shaders["sample_compare_zero"] = program(0, comparison, [position], [(*target[:5], 1, 0)], enabled=2,
            user=SAMPLER_PIXEL_USER, used=SAMPLER_PIXEL_USED, bindings=SAMPLER_PIXEL_RESOURCES)
        # Capture the root word before the texture descriptor overwrites s10.
        # Only the full draw samples. The clipped draw exports the initial 7.
        # Vary the scalar argument between 1 and 0 to exercise signed overflow,
        # the zero case of FF1, and a pair whose high word decides equality.
        integer = (0xbe8103ff, 0x80000000, 0x81820801, 0x8503878d, 0x8f049f08, 0xbe851304,
                   0xbe860380, 0xbe870308, 0xbf128006, 0x8506978b, 0x7e000205, 0x7e020203,
                   0x7e040202, 0x300404a1, 0x7e060206, 0xf800180f, 0x03020100, 0xbf810000)
        shaders["integer_flags"] = program(0, integer, [], [target], user=[[0, 0, 1, 500, 8]],
            used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])
        conditional = (0xbe90030a, *SAMPLER_PIXEL_CODE[:sample_at], 0x7e0e0287, 0xbf068010, 0xbf850002,
                       *SAMPLER_PIXEL_CODE[sample_at:])
        shaders["sample_conditional"] = program(0, conditional, [position], [(*target[:5], 1, 0)], enabled=2,
            user=[*SAMPLER_PIXEL_USER, [0, 0, 1, 500, 0x10a]],
            used=[*SAMPLER_PIXEL_USED, [2, 0, 500, 0, 0x10a04]],
            bindings=[*SAMPLER_PIXEL_RESOURCES, [2, 0, 500, 500]])
        array = (0xbe90030a, *SAMPLER_PIXEL_CODE[:sample_at], 0x7e0c0c10, 0xf09c0128, 0x00a10704,
                 *SAMPLER_PIXEL_CODE[sample_at + 2:])
        shaders["sample_array"] = program(0, array, [position], [(*target[:5], 1, 0)], enabled=2,
            user=[*SAMPLER_PIXEL_USER, [0, 0, 1, 500, 0x10a]],
            used=[*SAMPLER_PIXEL_USED, [2, 0, 500, 0, 0x10a04]],
            bindings=[*SAMPLER_PIXEL_RESOURCES, [2, 0, 500, 500]])
        # Read a texel from the slice selected by the root constant. In A16
        # the slice and mip share one VGPR, with the mip in its upper half.
        for name, operands in (
            ("sample_array_texel", (0x7e080281, 0x7e0a0281, 0x7e0c0210, 0xf0000128, 0x00010704)),
            ("sample_array_texel_mip_half", (0x7e080280, 0x7e0a0210, 0x380a0aff, 0x10000,
                                             0xf0040128, 0xc0010704, 0x7e0e1707)),
        ):
            code = (0xbe90030a, *SAMPLER_PIXEL_CODE[:4], *operands, *SAMPLER_PIXEL_CODE[sample_at + 2:])
            shaders[name] = program(0, code, [position], [(*target[:5], 1, 0)], enabled=2,
                user=[*SAMPLER_PIXEL_USER, [0, 0, 1, 500, 0x10a]],
                used=[*SAMPLER_PIXEL_USED, [2, 0, 500, 0, 0x10a04]],
                bindings=[*SAMPLER_PIXEL_RESOURCES, [2, 0, 500, 500]])
        # Coordinates are constant across the draw. The explicit gradients
        # select mip one on the full draw and mip zero on the clipped draw.
        gradients = (0x7e100c10, 0x7e120280, 0x7e140280, 0x7e160308)
        for name, instruction in (("sample_grad", (0x7e180304, 0x7e1a0305, 0xf0880108, 0x00a10708)),
                                  ("sample_grad_half", (0x7e1802ff, 0x38003600, 0xf0880108, 0x40a10708)),
                                  ("sample_array_grad", (0xf088012c, 0x00a10708, 0x040b0a09, 0x0805))):
            code = (0xbe90030a, *SAMPLER_PIXEL_CODE[:sample_at], *gradients, *instruction, *SAMPLER_PIXEL_CODE[sample_at + 2:])
            shaders[name] = program(0, code, [position], [(*target[:5], 1, 0)], enabled=2,
                user=[*SAMPLER_PIXEL_USER, [0, 0, 1, 500, 0x10a]],
                used=[*SAMPLER_PIXEL_USED, [2, 0, 500, 0, 0x10a04]],
                bindings=[*SAMPLER_PIXEL_RESOURCES, [2, 0, 500, 500]])
        # Both arms define v7. No value exists before the branch. The empty
        # descriptor path jumps over the load, and both paths reach one export.
        alternative = (0xbe90030a, *SAMPLER_PIXEL_CODE[:sample_at], 0xbf068010, 0xbf850003,
                       *SAMPLER_PIXEL_CODE[sample_at:sample_at + 2], 0xbf820001, 0x7e0e0287,
                       *SAMPLER_PIXEL_CODE[sample_at + 2:])
        shaders["sample_else"] = program(0, alternative, [position], [(*target[:5], 1, 0)], enabled=2,
            user=[*SAMPLER_PIXEL_USER, [0, 0, 1, 500, 0x10a]],
            used=[*SAMPLER_PIXEL_USED, [2, 0, 500, 0, 0x10a04]],
            bindings=[*SAMPLER_PIXEL_RESOURCES, [2, 0, 500, 500]])
        for name, instruction in [
            ("sample_nsa", (0x7e100305, 0x7e0a0280, 0xf09c010a, 0x00a10704, 8)),
            ("sample_offset", (0x7e040281, 0xf0dc010a, 0x00a10702, 0x504)),
            ("sample_half", (0x7e0802ff, 0x38003600, 0x7e0e02ff, 0x1234abcd, 0xf09c0108, 0xc0a10704, 0x7e0e1707)),
        ]:
            code = (*SAMPLER_PIXEL_CODE[:sample_at], *instruction, *SAMPLER_PIXEL_CODE[sample_at + 2:])
            shaders[name] = program(0, code, [position], [(*target[:5], 1, 0)], enabled=2,
                                    user=SAMPLER_PIXEL_USER, used=SAMPLER_PIXEL_USED, bindings=SAMPLER_PIXEL_RESOURCES)
        gather = (*SAMPLER_PIXEL_CODE[:sample_at], 0xf11c0108, 0x00a10404, 0xf800180f, 0x07060504, 0xbf810000)
        shaders["sample_gather"] = program(0, gather, [position], [target], enabled=2,
            user=SAMPLER_PIXEL_USER, used=SAMPLER_PIXEL_USED, bindings=SAMPLER_PIXEL_RESOURCES)
        # A quad may contain a single selected lane. Each gather component
        # has an independent previous value in the other three lanes.
        for name, select in (("sample_guarded_gather", 1), ("sample_guarded_gather_empty", 4)):
            setup = (0x7e100287, 0x7e12028b, 0x7e14028d, 0x7e160291,
                     0x7e0c0f02, 0x36020c83, 0xbe8c047e, 0x7da40280 + select)
            gather = (*SAMPLER_PIXEL_CODE[:sample_at], *setup, 0xbf880002, 0xf11c0108, 0x00a10804,
                      0xbefe040c, 0xf800180f, 0x0b0a0908, 0xbf810000)
            shaders[name] = program(0, gather, [(*position[:-1], 1)], [target], enabled=0x102,
                user=SAMPLER_PIXEL_USER, used=SAMPLER_PIXEL_USED, bindings=SAMPLER_PIXEL_RESOURCES)
        for name, load in [("sample_texel", (0xf0000108, 0x00010704)),
                           ("sample_texel_mip", (0xf0040108, 0x00010704)),
                           ("sample_texel_half", (0xf0000108, 0xc0010704, 0x7e0e1707))]:
            coords = (0x7e0802ff, 0x10001) if name.endswith("half") else (0x7e080281, 0x7e0a0281, 0x7e0c0280)
            code = (*SAMPLER_PIXEL_CODE[:4], *coords, *load, *SAMPLER_PIXEL_CODE[sample_at + 2:])
            shaders[name] = program(0, code, [position], [(*target[:5], 1, 0)], enabled=2,
                                    user=SAMPLER_PIXEL_USER, used=SAMPLER_PIXEL_USED, bindings=SAMPLER_PIXEL_RESOURCES)
        # The sampler descriptor is slot 1 of a directly indexed sampler heap.
        code = (0xbe82030a, 0xbe830380, *SAMPLER_PIXEL_CODE[:4], 0xf4080501, 0xfa000010,
                *SAMPLER_PIXEL_CODE[SAMPLER_PIXEL_CODE.index(0x7e0802ff):])
        shaders["sample_heap_sampler"] = program(0, code, [position], [(*target[:5], 1, 0)], enabled=2,
            user=[*SAMPLER_PIXEL_USER, [6, 0, 1, 0, 10]], used=SAMPLER_PIXEL_USED[:1],
            bindings=SAMPLER_PIXEL_RESOURCES[:1], features=1 << 26)
        # s20 holds slot 1 across both scalar loops. Its header and latch can
        # refer to one another in SSA even though neither loop writes s20.
        prefix = (0xbe82030a, 0xbe830380, *SAMPLER_PIXEL_CODE[:4], 0xf4080501, 0xfa000010)
        loops = (0xbe9e0380, 0xbe9f0380, 0x811f811f, 0xbf06831f, 0xbf84fffd,
                 0x811e811e, 0xbf06821e, 0xbf84fff9)
        for narrow in (False, True):
            shaders[f"sample_heap_sampler_counter_{int(narrow)}"] = program(
                0, (*prefix, *loops, *SAMPLER_PIXEL_CODE[SAMPLER_PIXEL_CODE.index(0x7e0802ff):]),
                [position], [(*target[:5], 1, 0)], enabled=2, wave32=narrow,
                user=[*SAMPLER_PIXEL_USER, [6, 0, 1, 0, 10]], used=SAMPLER_PIXEL_USED[:1],
                bindings=SAMPLER_PIXEL_RESOURCES[:1], features=1 << 26)
        # Root constant b500 chooses one of two sampler descriptors at draw time.
        code = (0xbe82030a, 0xbe830380, 0x890e8008, 0x8f0e840e, *SAMPLER_PIXEL_CODE[:4], 0xf4080501, 0x1c000000,
                *SAMPLER_PIXEL_CODE[SAMPLER_PIXEL_CODE.index(0x7e0802ff):])
        shaders["sample_dynamic_sampler"] = program(0, code, [position], [(*target[:5], 1, 0)], enabled=2,
            user=[*SAMPLER_PIXEL_USER, [0, 0, 1, 500, 8], [6, 0, 1, 0, 10]],
            used=[SAMPLER_PIXEL_USED[0], [2, 0, 500, 0, 0x804]], bindings=[SAMPLER_PIXEL_RESOURCES[0], [2, 0, 500, 500]],
            features=1 << 26)
        # A uniform branch loads either sampler slot 1 or 0 into the same SGPRs.
        code = (0xbe82030a, 0xbe830380, 0xbe8e0308, *SAMPLER_PIXEL_CODE[:4], 0xbf06810e, 0xbf840003,
                0xf4080501, 0xfa000010, 0xbf820002, 0xf4080501, 0xfa000000,
                *SAMPLER_PIXEL_CODE[SAMPLER_PIXEL_CODE.index(0x7e0802ff):])
        shaders["sample_branch_sampler"] = program(0, code, [position], [(*target[:5], 1, 0)], enabled=2,
            user=[*SAMPLER_PIXEL_USER, [0, 0, 1, 500, 8], [6, 0, 1, 0, 10]],
            used=[SAMPLER_PIXEL_USED[0], [2, 0, 500, 0, 0x804]], bindings=[SAMPLER_PIXEL_RESOURCES[0], [2, 0, 500, 500]],
            features=1 << 26)
        # Serialized 1.1 root with an SRV table at t0 space1, b500 root constants,
        # and a directly indexed sampler heap. The sampler offset comes from s9.
        root = struct.pack("<23I", 2, 2, 24, 0, 0, 0x800, 0, 0, 48, 1, 0, 80, 1, 56,
                           0, 1, 0, 1, 0, 0xffffffff, 500, 0, 1)
        code = (0xbe82030a, 0xbe830380, 0x8f0e8409, 0xbe800308, 0xbe810380,
                *SAMPLER_PIXEL_CODE[2:4], 0xf4080501, 0x1c000000, *SAMPLER_PIXEL_CODE[SAMPLER_PIXEL_CODE.index(0x7e0802ff):])
        shaders["sample_root_sampler"] = program(0, code, [position], [(*target[:5], 1, 0)], enabled=2,
            user=[[3, 0, 1, 0, 8], [0, 0, 1, 500, 0x109], [6, 0, 1, 0, 10]],
            used=[[0x300, 0, 0, 0, 0x808], [2, 0, 500, 0, 0x10904]], bindings=[SAMPLER_PIXEL_RESOURCES[0], [2, 0, 500, 500]],
            features=1 << 26, root=root)
        # A root constant chooses a guest texture descriptor in the resource heap.
        # The rootless binding uses the guest slot directly as its host index.
        code = (0xbe800309, 0xbe810380, 0x8f028508, 0xf40c0100, 0x04000000, *SAMPLER_PIXEL_CODE[4:])
        shaders["sample_heap"] = program(0, code, [position], [(*target[:5], 1, 0)], enabled=2,
            user=[[0, 0, 1, 500, 8], [5, 0, 1, 0, 9]],
            used=[[2, 0, 500, 0, 0x804], [0x401, 0, 0, 0, 0]],
            bindings=[[2, 0, 500, 500], [1, 0, 0, 0]], features=1 << 25)
        # Load a texel through the root-selected SRV. The float add consumes
        # the loaded channel twice and exposes which descriptor and mip were read.
        for name, operands in (("sample_heap_texel", (0x7e080281, 0x7e0a0281, 0xf0000108)),
                               ("sample_heap_mip", (0x7e080280, 0x7e0a0280, 0x7e0c0281, 0xf0040108))):
            load = (*code[:5], *operands, 0x00010704, 0xbf8c3f70, 0x060e0f07, 0xf8001801, 7, 0xbf810000)
            shaders[name] = program(0, load, [position], [(*target[:5], 1, 0)], enabled=2,
                user=[[0, 0, 1, 500, 8], [5, 0, 1, 0, 9]], used=[[2, 0, 500, 0, 0x804]],
                bindings=[[2, 0, 500, 500]], features=1 << 25)
        shaders["table_constants"] = constants_pixel()
        scratch = (0xba80f814, 0x12340009, 0xba80f815, 0x9876000b,
                   0xb900f814, 0xb901f815, 0x7e000200, 0x7e020201, 0xf800180f, 0x01000100, 0xbf810000)
        shaders["scratch_registers"] = program(0, scratch, [], [target])
        arithmetic = (0xbe880485, 0x87088308, 0x93088408,
                      0xd51a0000, 0x00001080,  # shift s8 left by zero; SRC2 is unused
                      0xd5860000, 0x00000100,  # convert v0; SRC1 and SRC2 are unused
                      0x0e0000f0, 0x560000f2,
                      0x7e025500, 0x7e044901, 0xd54b0003, 0x0401e101, 0xf800180f, 0x03020100, 0xbf810000)
        # Pack X and Y into one dword, then convert each unsigned half to f32.
        word_coords = (0x7e080f02, 0x7e0a0f03, 0x340a0a90, 0x38080b04, 0x7e0c0cf9, 0x00041604,
                       0x7e0e0cf9, 0x00051604, 0xf8001803, 0x0706, 0xbf810000)
        shaders["word_coords"] = program(0, word_coords, [(*position[:-1], 3)], [(*target[:5], 3, 0)], enabled=0x302)
        # Scale the selected low and high unsigned words after converting to float.
        scaled_words = (*word_coords[:5], 0x00044604, word_coords[6], 0x00054604, *word_coords[8:])
        shaders["scaled_words"] = program(0, scaled_words, [(*position[:-1], 3)], [(*target[:5], 3, 0)], enabled=0x302)
        # The selector picks bytes, sign fill, zero and one fill. The last
        # component is the upper word of the unsigned 64-bit product.
        bytes_and_product = (0x7e080f02, 0x380808ff, 0x8f01ab00, 0x7e0a02ff, 0x34de7801,
                             0x7e1002ff, 0x04050700, 0xd7440006, 0x04220905, 0x7e1002ff, 0x090a0c0d,
                             0xd7440007, 0x04220905, 0xd56a0008, 0x02020b04, 0xf8001807, 0x00080706, 0xbf810000)
        shaders["bytes_and_product"] = program(0, bytes_and_product, [(*position[:-1], 1)], [(*target[:5], 7, 0)], enabled=0x102)
        e64 = (0x7e0002f2, 0x7e0202f4, 0xd5070000, 0x00020300, 0xd52b0000, 0x00020300,
               0xf800180f, 0, 0xbf810000)
        shaders["e64"] = program(0, e64, [], [target])
        # VOP3 writes the comparison mask to an SGPR pair, independent of VCC.
        predicate = (0xd4030006, 0x0201e102, 0xd5010004, 0x00190280, 0xd76f0004, 0x020d0904, 0x2608088c,
                     0xf800180f, 0x04040404, 0xbf810000)
        shaders["predicate"] = program(0, predicate, [(*position[:-1], 1)], [target], enabled=0x102)
        shaders["flat_half_vertex"] = flat_half_program(1)
        shaders["flat_half_p0"] = flat_half_program(0)
        shaders["flat_p0"] = program(0, (0xc8020002, 0xf800180f, 0, 0xbf810000),
                                     [("TEXCOORD", 0, 0, 1, 1, 1, 1)], [target])
        conditional = (0x7e080281, 0xbf068008, 0xbe820397, 0xbf850001, 0x7e080282,
                       0x8584807e, 0xd5010006, 0x00100504, 0x85038182, 0x7e0e0203,
                       0xf800180f, 0x04070604, 0xbf810000)
        shaders["conditional_alu"] = program(0, conditional, [], [target], user=[[0, 0, 1, 500, 8]],
                                             used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])
        # Both branches target a join. The inner comparison is reached only
        # when the outer one falls through. Each skipped write retains its value.
        nested = (0x7e080281, 0x7e0a0282, 0xbf068008, 0xbf850004, 0x7e080283,
                  0xbf068108, 0xbf840001, 0x7e0a0284, 0xf800180f, 0x05040504, 0xbf810000)
        shaders["nested_branch"] = program(0, nested, [], [target], user=[[0, 0, 1, 500, 8]],
            used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])
        shaders["triangle_geometry"] = geometry_program(geometry_code())
        shaders["rooted_geometry"] = geometry_program(geometry_code(), geometry_root())
        # Each arm exports a different color and ends the program. The early
        # terminal block cannot fall into the second arm.
        early = (0xbf068008, 0xbf850004, 0x7e080282, 0xf800180f, 0x04040404, 0xbf810000,
                 0x7e080283, 0xf800180f, 0x04040404, 0xbf810000)
        shaders["early_return"] = program(0, early, [], [target], user=[[0, 0, 1, 500, 8]],
            used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])
        # Both arms export, then reach a shared return. The output values
        # need phis just like ordinary vector registers.
        joined = (*early[:5], 0xbf820003, *early[6:])
        shaders["joined_export"] = program(0, joined, [], [target], user=[[0, 0, 1, 500, 8]],
            used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])
        # VCC is nonempty exactly when the uniform root word is zero or two.
        # Keep both saved coverage predicates live across a scalar comparison.
        # Three crossing forward branches reach four distinct definitions
        # of v4. Every arm then reaches the same render-target export.
        dispatch = (0xbf068008, 0xbf850006, 0xbf068108, 0xbf850006, 0xbf068208, 0xbf850006,
                    0x7e0802a5, 0xbf820005, 0x7e08028b, 0xbf820003, 0x7e080291, 0xbf820001,
                    0x7e08029d, 0xf800180f, 0x04040404, 0xbf810000)
        for name in ("forward_join_low", "forward_join_high"):
            shaders[name] = program(0, dispatch, [], [target], user=[[0, 0, 1, 500, 8]],
                used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])
        # In whole-quad mode an all-or-empty scalar selection agrees even
        # in helper lanes. Its difference from EXEC controls a VCC branch.
        difference = (0xbe8e047e, 0xbefe0a7e, 0xbf068108, 0x858c807e, 0x8aea0c7e, 0xbefe040e,
                      0x7e080286, 0xbf870001, 0x7e080281, 0xf800180f, 0x04040404, 0xbf810000)
        shaders["difference_branch"] = program(0, difference, [], [target], user=[[0, 0, 1, 500, 8]],
            used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])
        mask_branch = (0x7e080281, 0xbf068008, 0x8584807e, 0xbf068208, 0x8586807e,
                       0x88840604, 0x87ea047e, 0xbf870001, 0x7e080286,
                       0xf800180f, 0x04040404, 0xbf810000)
        shaders["mask_branch"] = program(0, mask_branch, [], [target], user=[[0, 0, 1, 500, 8]],
                                         used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])
        broadcast = (0x7e080281, 0x7e020208, 0x7d840280, 0x87ea6a7e, 0xbf860001, 0x7e080286,
                     0xf800180f, 0x04040404, 0xbf810000)
        shaders["broadcast_branch"] = program(0, broadcast, [], [target], user=[[0, 0, 1, 500, 8]],
            used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])
        # Whole-quad arithmetic broadcasts the same root-derived value to
        # every lane. Reading the guest's first active lane must return it.
        first = (0xbe8a047e, 0xbefe0a7e, 0x7e020c08, 0x080202f2, 0x7e100501, 0xbefe040a, 0x7e080208,
                 0xf800180f, 0x04040404, 0xbf810000)
        shaders["first_uniform"] = program(0, first, [], [target], user=[[0, 0, 1, 500, 8]],
            used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])
        # Each converted byte is wave-uniform. Read the four first-lane
        # results after restoring coverage and export their binary32 bits.
        byte_reads = (0xbe8a047e, 0xbefe0a7e, 0x8809ff08, 0x44332210,
                      0x7e082209, 0x7e0a2409, 0x7e0c2609, 0x7e0e2809, 0xbefe040a,
                      0x7e180504, 0x7e1a0505, 0x7e1c0506, 0x7e1e0507,
                      0x7e08020c, 0x7e0a020d, 0x7e0c020e, 0x7e0e020f,
                      0xf800180f, 0x07060504, 0xbf810000)
        shaders["first_bytes"] = program(0, byte_reads, [], [target], user=[[0, 0, 1, 500, 8]],
            used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])
        # Read a packed binary16 root value and the median of that value, 0
        # and 1. The root bit distinguishes 1 from the next binary16 number.
        half_median = (0xbe8a047e, 0xbefe0a7e, 0x8809ff08, 0xa5a53c00, 0x7e081609,
                       0xd5570005, 0x104 | (0x80 << 9) | (0xf2 << 18), 0xbefe040a,
                       0x7e180504, 0x7e1a0505, 0x7e08020c, 0x7e0a020d,
                       0xf800180f, 0x05040504, 0xbf810000)
        shaders["first_half_median"] = program(0, half_median, [], [target], user=[[0, 0, 1, 500, 8]],
            used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])
        # Odd columns enter the arm. Its comparison changes only their output.
        compare_arm = (0x7e060f02, 0x36080681, 0x7e0c0286, 0xbe8a047e, 0x7daa0880, 0x7d820688,
                       0xd5010006, 0x01a92e8b, 0xbefe040a, 0xf800180f, 0x06060606, 0xbf810000)
        shaders["masked_compare_alu"] = program(0, compare_arm, [(*position[:-1], 1)], [target], enabled=0x102)
        # XOR a VCC predicate for X parity with an SGPR predicate for Y.
        parity = (0x7e0c0f02, 0x7e0e0f03, 0x360c0c81, 0x360e0e81, 0x7d8a0c80, 0xd4c50000, 0x00020e80,
                  0x8980006a, 0xd5010008, 0x00012e8b, 0xf800180f, 0x08080808, 0xbf810000)
        shaders["xor_pixel"] = program(0, parity, [(*position[:-1], 3)], [target], enabled=0x302)
        # Add the population count of X to Y. The unused third VOP3 field
        # names an uninitialized register.
        bit_count = (0x7e0c0f02, 0x7e0e0f03, 0xd7640008, 0x058e0f06,
                     0xf800180f, 0x08080808, 0xbf810000)
        shaders["bit_count"] = program(0, bit_count, [(*position[:-1], 3)], [target], enabled=0x302)
        # A signed scalar minimum sets SCC on a strict comparison. Fragment X
        # selects the low word of a right-shifted 64-bit concatenation.
        shift_min = (0x8109c108, 0x830a8009, 0x850b968b, 0x7e080f02, 0x7e0a02ff, 0x89abcdef,
                     0xd54e0006, 0x04120aff, 0x12345678, 0x7e0e020a, 0x7e10020b, 0xf800180f, 0x04080706, 0xbf810000)
        shaders["shift_min"] = program(0, shift_min, [(*position[:-1], 1)], [target], enabled=0x102,
            user=[[0, 0, 1, 500, 8]], used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])
        for narrow in (False, True):
            for empty in (False, True):
                shaders[f"scheduled_kill_{int(narrow)}_{int(empty)}"] = scheduled_kill_program(narrow, empty)
                shaders[f"scheduled_retire_{int(narrow)}_{int(empty)}"] = scheduled_retire_program(narrow, empty)
            for mode in ("none", "mixed", "all", "shared"):
                shaders[f"guarded_discard_{int(narrow)}_{mode}"] = guarded_discard_program(narrow, mode)
            shaders[f"quad_sum_branch_{int(narrow)}"] = quad_sum_branch_program(narrow)
        # Each failed equality narrows EXEC. All empty-mask branches share
        # the restore, so each column retains the value of its last live arm.
        cascade = (0x7e060f02, 0x36060683, 0x7e08028a, 0xbe8a047e, 0x7daa0680, 0xbf88000b,
                   0x7e080294, 0xbe8c047e, 0x7daa0681, 0xbf880007, 0x7e08029e, 0xbe8e047e,
                   0x7daa0682, 0xd4c20000, 0x00020683, 0xd5010004, 0x00015080,
                   0xbefe040a, 0xf800180f, 0x04040404, 0xbf810000)
        shaders["mask_cascade"] = program(0, cascade, [(*position[:-1], 1)], [target], enabled=0x102)
        vcc_chain = (*cascade[:5], 0xbf88000a, *cascade[6:9], 0xbf880006, *cascade[10:13], 0x7d840683, 0xd5010004, 0x01a95080, *cascade[17:])
        shaders["mask_cascade_vcc"] = program(0, vcc_chain, [(*position[:-1], 1)], [target], enabled=0x102)
        # Three lanes enter the outer block. Nested masks and their complements
        # partition those lanes before the original coverage is restored.
        nested_masks = (0x7e060f02, 0x36060683, 0x7e08028a, 0xbe8a047e, 0x7daa0680, 0xbf880009,
                        0x7d840681, 0xbe8c246a, 0x7e080294, 0x8afe7e0c, 0x7d840682, 0xbe8e246a,
                        0x7e08029e, 0x8afe7e0e, 0x7e0802a8, 0xbefe040a, 0xf800180f, 0x04040404, 0xbf810000)
        shaders["nested_lane_masks"] = program(0, nested_masks, [(*position[:-1], 1)], [target], enabled=0x102)
        # The prior destination is the third input of an accumulating multiply-add.
        # Root values 1 and 0 put the comparison on opposite sides of the branch.
        accum = (0x7e080c08, 0x7e0a02f2, 0x56080b05, 0x7c0408f4, 0x87ea6a7e, 0x7e0c0297,
                 0xbf870001, 0x7e0c028b, 0xf800180f, 0x06040604, 0xbf810000)
        shaders["uniform_accumulate"] = program(0, accum, [], [target], user=[[0, 0, 1, 500, 8]],
            used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])
        # Each incoming scalar branch supplies a different wave-uniform VGPR.
        # A first-lane read and a VCC branch both consume the joined value.
        joined = (0xbe94047e, 0xbefe0a7e, 0x7e080281, 0xbf068008, 0xbf850001, 0x7e080282,
                  0x7e180504, 0x7d840882, 0x7e0a0297, 0xbf870001, 0x7e0a028b,
                  0x7e0c020c, 0xbefe0414, 0xf800180f, 0x05060504, 0xbf810000)
        shaders["uniform_join"] = program(0, joined, [], [target], user=[[0, 0, 1, 500, 8]],
            used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])
        # VCC may contain different bits across a wave. The skipped arm
        # exchanges zero within whole quads and preserves its zero predicate.
        same_arm = (0xbe94047e, 0xbefe0a7e, 0x7e060f02, 0x36080681, 0x36080808, 0x7d8a0880,
                    0x7e0c0280, 0xbf870009, 0x7e0c0280, 0x7e0c02fa, 0xff0cb106,
                    0x7e2202fa, 0xff0c4e06, 0x060c0d11, 0x7c020c80, 0xd5010006, 0x01a98280,
                    0xd5010007, 0x01a92e8b, 0xbefe0414, 0xf800180f, 0x06030706, 0xbf810000)
        for narrow in (False, True):
            shaders[f"quad_sign_survivors_{int(narrow)}_3"] = quad_sign_program(QUAD_SIGN_INPUTS[3], narrow, survivors=True)
            for index, bits in enumerate(QUAD_SIGN_INPUTS):
                shaders[f"quad_sign_{int(narrow)}_{index}"] = quad_sign_program(bits, narrow)
            shaders[f"same_first_lane_{int(narrow)}"] = same_first_lane_program(narrow)
        shaders["same_vcc_arm"] = program(0, same_arm, [(*position[:-1], 1)], [target], enabled=0x102,
            user=[[0, 0, 1, 500, 8]], used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])
        # Extract and insert fields in a position-dependent word; include a
        # signed scalar field and negative 16-bit inline arithmetic.
        fields = (0xb0020007, 0xb782fffd, 0xb8020005, 0x7e000f02,
                  0xd7460001, 0x00090900, 0xd5480004, 0x02150501, 0xd54a0005, 0x0406089f,
                  0xd5690006, 0x02020b04, 0xd5580007, 0x041110c1, 0x9383ff02, 0x00020002,
                  0x9404ff02, 0x00030002, 0x4a0c0c03, 0x4a0e0e04, 0xf800180f, 0x07060504, 0xbf810000)
        # Pack the pixel column in byte 3. Both operations select that byte
        # before performing an integer AND or an unsigned-to-float conversion.
        packed_byte = (0xbe80038b, 0x7e080f02, 0x340a0898, 0x360c0af9, 0x03860600,
                       0x7e0e22f9, 0x00030605, 0xf800180f, 0x05040706, 0xbf810000)
        shaders["packed_byte"] = program(0, packed_byte, [(*position[:-1], 1)], [target], enabled=0x102)
        shaders["bitfields"] = program(0, fields, [(*position[:-1], 1)], [target], enabled=0x102)
        # Mix four different scalar and vector operands into the result. The
        # three-input ops reuse destinations from earlier instructions.
        tri = (0x7e000f02, 0x7e080285, 0x7e0c0287, 0xd7720004, 0x04014104, 0xd5780005, 0x020e0d04,
               0xd76d0006, 0x02460b04, 0xd5550007, 0x03060b04, 0xf800180f, 0x07060504, 0xbf810000)
        shaders["ternary_int"] = program(0, tri, [(*position[:-1], 1)], [target], enabled=0x102)
        shaders["arithmetic"] = program(0, arithmetic, [], [target])
        # A fixed CBV; the four returned dwords begin at byte offset 16.
        cbv = (0xbe890380, 0xf4080004, 0xfa000000, 0xf4280000, 0xfa000010,
               0x7e080200, 0x7e0a0201, 0x7e0c0202, 0x7e0e0203, 0xf800180f, 0x07060504, 0xbf810000)
        shaders["scalar_cbv"] = program(0, cbv, [], [target], user=[[3, 0, 1, 5, 8]],
                                        used=[[0x302, 0, 5, 0, 0x804]], bindings=[[2, 1, 5, 5]])
        for name, select in (("masked_cbv", 1), ("masked_cbv_empty", 4)):
            # Four defined vector values survive in the lanes skipping the CBV load.
            init = (0x7e080287, 0x7e0a028b, 0x7e0c028d, 0x7e0e029f)
            body = (*cbv[3:5], *cbv[5:9])
            code = (*cbv[:3], 0x7e100f02, 0x36021083, *init, 0xd4c2000c, 0x02020280 + select,
                    0xbe8c240c, 0xbf880000 + len(body), *body, 0xbefe040c, *cbv[9:])
            shaders[name] = program(0, code, [(*position[:-1], 1)], [target], enabled=0x102,
                                    user=[[3, 0, 1, 5, 8]], used=[[0x302, 0, 5, 0, 0x804]],
                                    bindings=[[2, 1, 5, 5]])
        # The two guarded arms load different CBV rows into scratch SGPRs.
        # Both arms initialize the previously unwritten output vector.
        def row(offset, *scalar_ops):
            return (0xf4280400, 0xfa000000 | offset, *scalar_ops, 0x7e080210, 0x7e0a0211, 0x7e0c0212, 0x7e0e0213)
        code = (*cbv[:3], 0x7e100f02, 0x36021083, 0xd4c2000c, 0x02020281, 0xbe8c240c,
                0xbf880008, *row(16, 0xbe910b11, 0x90118111), 0x8afe7e0c, 0xbf880006, *row(0), 0xbefe040c, *cbv[9:])
        shaders["masked_cbv_arms"] = program(0, code, [(*position[:-1], 1)], [target], enabled=0x102,
            user=[[3, 0, 1, 5, 8]], used=[[0x302, 0, 5, 0, 0x804]], bindings=[[2, 1, 5, 5]])
        # Some quads skip the load entirely. Inside selected quads the CBV
        # word chooses which rows to kill. All other covered lanes survive.
        for narrow in (False, True):
            for empty in (False, True):
                shaders[f"masked_cbv_nested_live_{int(narrow)}_{int(empty)}"] = nested_live_program(narrow, empty)
        for name, column in (("masked_cbv_kill", 1), ("masked_cbv_kill_empty", 4),
                             ("masked_cbv_kill_twice", 1)):
            code = [*cbv[:3], 0xbe9c047e, 0xbefe0a7e, 0xbe9e047e,
                    0x7e0c0f02, 0x360c0c83, 0x7e0e0f03, 0x360e0e81, 0x7da40c80 | column,
                    0xbf880000, 0xf4200400, 0xfa000000, 0x7d840e10, 0xbe94246a, 0x8a9c7e1c,
                    0xbf840000, 0xbe860a1c, 0x87fe067e, 0xbe860a1c, 0x87fe0614]
            code[11] |= len(code) - 12
            code.extend((0xbe940a1c, 0x87fe141e, 0x7e080297, 0xbefe041c, 0xf800180f, 0x04040404, 0xbf810000))
            code[17] |= len(code) - 18
            code.extend((0xbefe041c, 0xf8001890, 0, 0xbf810000))
            if name.endswith("twice"):
                # v11 is initialized only after the first kill expands its
                # survivors. The second kill can only narrow those quads.
                first_kill = [0x7e120f03, 0x36121283, 0x7da41283, 0x8a9c7e1c, 0xbf840000,
                              0xbefe0a1c, 0xbe9e047e, 0x7e16029f]
                code = [*code[:5], *first_kill, *code[6:]]
                code[9] |= len(code) - 4 - 10
                code[code.index(0x7e080297)] = 0x7e08030b
            shaders[name] = program(0, code, [(*position[:-1], 3)], [target], enabled=0x302,
                user=[[3, 0, 1, 5, 8]], used=[[0x302, 0, 5, 0, 0x804]], bindings=[[2, 1, 5, 5]])
        for narrow in (False, True):
            for mode in ("full", "empty", "twice", "join"):
                shaders[f"masked_cbv_covered_{int(narrow)}_{mode}"] = guarded_coverage_kill_program(
                    narrow, empty=mode == "empty", twice=mode == "twice", joining=mode == "join")
        # Each pixel changes one bit of its row using complementary EXEC
        # masks. The color records which arm ran, the UAV records the mutation.
        atomics = (0xbe890380, 0xf4080404, 0xfa000000, 0x7e080f02, 0x7e0a0f03, 0xd51a0006, 0x02010304,
                   0x36080881, 0x7e0e028d, 0xbf8cc07f, 0xbe8a047e, 0x7da40880, 0xbf880003,
                   0xe0e82000, 0x80040605, 0x7e0e0287, 0x8afe7e0a, 0xbf880004, 0x7e0c6f06,
                   0xe0e42000, 0x80040605, 0x7e0e028b, 0xbefe040a, 0xf800180f, 0x07070707, 0xbf810000)
        shaders["atomic_mask"] = program(0, atomics, [(*position[:-1], 3)], [target], enabled=0x302,
            user=[[3, 0, 1, 18, 8]], used=[[0x303, 0, 18, 4, 0x804]], bindings=[[8, 1, 18, 18]])
        # Only the selected vertex stores a payload at its vertex ID. An empty selection
        # must preserve the entire seeded UAV. All three vertices still rasterize.
        for name, selected in (("store_one_vertex", 1), ("store_empty_vertex", 5)):
            shaders[name] = vertex_store_program(vertex_store_code(selected))
        # The low bit of fragment X chooses a CBV row. A two-dword load at
        # byte offset 12 straddles two rows, with the address VGPR also a result.
        indexed_cbv = (0xbe890380, 0xf4080004, 0xfa000000, 0x7e080f02, 0x36000881,
                       0x7e0a02ff, 0x10000000, 0x7d820887, 0x02000b00, # x >= 8: large index
                       0x7e0a02ff, 4095, 0x7d82088b, 0x02000b00,       # x >= 12: final row
                       0xe034200c, 0x80000000, 0xf800180f, 0x01000100, 0xbf810000)
        shaders["indexed_cbv"] = program(0, indexed_cbv, [(*position[:-1], 1)], [target], enabled=0x102,
            user=[[3, 0, 1, 5, 8]], used=[[0x302, 0, 5, 0, 0x804]], bindings=[[2, 1, 5, 5]])
        # The fallthrough arm loads four CBV words. The taken arm keeps the
        # values set before the branch. The memory instruction stays in its arm.
        init = (0x7e080281, 0x7e0a0282, 0x7e0c0283, 0x7e0e0284)
        conditional_load = (*init, 0xbf06800a, 0xbf850009, *cbv)
        shaders["conditional_load"] = program(0, conditional_load, [], [target],
            user=[[3, 0, 1, 5, 8], [0, 0, 1, 500, 0x10a]],
            used=[[0x302, 0, 5, 0, 0x804], [2, 0, 500, 0, 0x10a04]], bindings=[[2, 1, 5, 5], [2, 0, 500, 500]])
        for name, narrow, mode in CONDITIONAL_WORDS:
            shaders[name] = conditional_word_program(narrow, mode)
        # The primitive mask follows a root table in s8. Interleave the two
        # interpolation pairs and finish them in reverse destination order.
        interp = (0xbe870309, 0xbefc0307, ps[0], ps[2], 0x7e140303, ps[3], ps[1],
                  0xf800180f, 0x05040a02, 0xbf810000)
        shaders["interleaved"] = program(0, interp, ps_inputs, [target], enabled=0x302,
                                         user=[[3, 0, 1, 0, 8]])
        # The fragment ABI puts facing in v0 when no earlier input is enabled.
        facing = (0xf800180f, 0, 0xbf810000)
        shaders["facing"] = program(0, facing, [position, ("SV_ClipDistance", 0, 2, 3, 1, 1, 0),
                                                ("SV_IsFrontFace", 0, 9, 1, 2, 1, 1)], [target], enabled=0x1000)
        # A triangle whose diagonal leaves helper lanes on both sides of a quad.
        # The guest also exports PARAM0 although the vertex signature only
        # declares position. The linked pixel shader consumes no varying.
        edge = (*VERTEX_CODE[:2], 0x3f840000, *VERTEX_CODE[3:9], 0xf80008cf, 0x07060504,
                0xf800020f, 0x07060504, 0xbf810000)
        shaders["edge_vertex"] = program(1, edge, [("SV_VertexID", 0, 6, 1, 0, 1, 1)], [position])
        for narrow in (False, True):
            save = 0xbe88037e if narrow else 0xbe88047e
            expand = 0xbefe097e if narrow else 0xbefe0a7e
            restore = 0xbefe0308 if narrow else 0xbefe0408
            # Seed v4 on helpers too. Overwrite on covered pixels only, then
            # fetch each neighbor's retained value and position in whole-quad mode.
            code = (0xbe88047e, expand, 0x7e08029f, 0xbefe0408, 0x7e080287, save, expand,
                    0x7e0c02fa, 0xff0cb104, 0x7e0e02fa, 0xff0c4e04,
                    0x7e1002fa, 0xff0cb102, restore, 0xf800180f, 0x08040706, 0xbf810000)
            shaders["wqm32" if narrow else "wqm64"] = program(
                0, code, [(*position[:-1], 3)], [target], enabled=0x302, wave32=narrow, depth_control=0x1010)
        swizzle = (0xbe88047e, 0xbefe0a7e, 0x7e0c0f02, 0x7e0e0f03, 0xd7460000, 0x04190907, 0x4a000081,
                   0xd8d48000, 0x04000000, 0xd8d48055, 0x05000000, 0xd8d480aa, 0x06000000, 0xd8d480ff, 0x07000000,
                   0xbefe0408, 0xf800180f, 0x07060504, 0xbf810000)
        for narrow in (False, True):
            shaders[f"quad_range_{32 if narrow else 64}"] = quad_range_program(narrow)
        shaders["swizzle"] = program(0, swizzle, [(*position[:-1], 3)], [target], enabled=0x302, depth_control=0x1010)
        # Odd X lanes execute four DS reads. Inactive destinations retain 63.
        # An active destination receives zero from each disabled source lane.
        masked = (0xbe8a047e, *swizzle[1:7], 0x36020c81, 0x7e0802bf, 0x7e0a02bf, 0x7e0c02bf, 0x7e0e02bf,
                  0xbe88047e, 0x7da40281, 0xbf880008, *swizzle[7:-4], 0xbefe0408, 0xbefe040a, *swizzle[-3:])
        shaders["swizzle_selected"] = program(0, masked, [(*position[:-1], 3)], [target], enabled=0x302, depth_control=0x1010)
        # The two masks partition the entry coverage. Both arms define v4
        # for the first time. v5 retains its previous value on odd columns.
        for name, skip in (("mask_else", ()), ("mask_else_skip", (0xbf880001,))):
            code = (0x7e0c0f02, 0x36020c81, 0x7e0a029f, 0xbe88047e, 0x7da40281, *skip,
                    0x7e080287, 0x8afe7e08, *((0xbf880002,) if skip else ()), 0x7e08028b,
                    0x7e0a028d, 0xbefe0408, 0xf800180f, 0x05040504, 0xbf810000)
            shaders[name] = program(0, code, [(*position[:-1], 1)], [target], enabled=0x102)
        # Scalar moves execute even with empty EXEC unless an explicit branch
        # skips them. The second arm and the join both consume the new s3.
        for name, compare in (("mask_scalar", 0x7da40281), ("mask_scalar_empty", 0x7da40282)):
            code = (0x7e0c0f02, 0x36020c81, 0xbe88047e, compare, 0xbe83038b, 0x7e080287,
                    0x8afe7e08, 0x7e080203, 0xbefe0408, 0x7e0a0203, 0xf800180f, 0x05040504, 0xbf810000)
            shaders[name] = program(0, code, [(*position[:-1], 1)], [target], enabled=0x102)
        # SAVEEXEC reads the condition before replacing its destination
        # with the old EXEC. Exercise aliasing for both guest wave sizes.
        for narrow in (False, True):
            compare = (0xd4c20008, 0x02020281)  # v_cmp_eq_u32 s[8:9], 1, v1
            save = 0xbe883c08 if narrow else 0xbe882408
            complement = 0x8a7e7e08 if narrow else 0x8afe7e08
            restore = 0xbefe0308 if narrow else 0xbefe0408
            code = (0x7e0c0f02, 0x36020c81, 0x7e0a029f, *compare, save, 0xbf880001,
                    0x7e080287, complement, 0xbf880002, 0x7e08028b, 0x7e0a028d, restore,
                    0xf800180f, 0x05040504, 0xbf810000)
            shaders["save_mask32" if narrow else "save_mask64"] = program(
                0, code, [(*position[:-1], 1)], [target], enabled=0x102, wave32=narrow)
            # Invert the per-lane compare before the aliased SAVEEXEC.
            invert = 0x8908c108 if narrow else 0x8988c108
            inverted = (*code[:5], invert, *code[5:])
            shaders["invert_mask32" if narrow else "invert_mask64"] = program(
                0, inverted, [(*position[:-1], 1)], [target], enabled=0x102, wave32=narrow)
            difference = 0x8a08087e if narrow else 0x8a88087e
            shaders["difference_mask32" if narrow else "difference_mask64"] = program(
                0, (*code[:5], difference, *code[5:]), [(*position[:-1], 1)], [target], enabled=0x102, wave32=narrow)
        # Select one covered lane per 4x4 tile, then expand that lane to its
        # 2x2 quad. Tiles with no covered seed keep their original value.
        selected = (0xbe88047e, 0xbefe0a7e, 0x7e08029f, 0x7e0a029f, 0xbefe0408,
                    0x7e0c0f02, 0x7e0e0f03, 0x360c0c83, 0x360e0e83, 0x380c0f06,
                    0x7d840c80, 0x87fe6a7e, 0xbe8a047e, 0xbefe0a7e, 0x7e080287, 0xbefe0408,
                    # Expand the saved selection into s[12:13], then use it for a second channel.
                    0xbe8c0a0a, 0xbefe040c, 0x7e0a028b, 0xbefe0408, 0xf800180f, 0x05040504, 0xbf810000)
        shaders["wqm_selected"] = program(0, selected, [(*position[:-1], 3)], [target], enabled=0x302)
        # Clear EXEC, then send its empty valid mask to the depth backend.
        discard = (0xbefe0480, 0xf8001890, 0, 0xbf810000)
        for name, control in [("early", 0x1050), ("late", 0x40)]:
            shaders[name] = program(0, discard, [], [], depth_control=control)
        for narrow in (False, True):
            # Compare each pixel's X parity; branch to the null export when the wave has no survivors.
            mov = 0x300 if narrow else 0x400
            tail = (0x7e080297, 0xf800180f, 0x04040404, 0xbf810000)
            kill = (0xbe80007e | mov, 0xbe84007e | mov, 0x7e040f02, 0xd7710002, 0x02010302, 0x7da40480,
                    0x8a047e04 if narrow else 0x8a847e04, 0xbf840005, 0x877e0400 if narrow else 0x87fe0400,
                    *tail, 0xbefe0004 | mov, 0xf8001890, 0, 0xbf810000)
            shaders["kill32" if narrow else "kill64"] = program(0, kill, [(*position[:-1], 1)], [target],
                                                                 enabled=0x102, wave32=narrow)
            save = 0xbe803c6a if narrow else 0xbe80246a
            masked = (*kill[:5], 0x7d840480, save, *kill[6:])
            shaders["kill_saved32" if narrow else "kill_saved64"] = program(
                0, masked, [(*position[:-1], 1)], [target], enabled=0x102, wave32=narrow)
        # A floating-point less-than comparison kills all pixels with X above one.
        kill = (0xbe80047e, 0xbe84047e, 0x7c2204f2, 0x8a847e04, 0xbf840005, 0x87fe0400,
                0x7e080297, 0xf800180f, 0x04040404, 0xbf810000, 0xbefe0404, 0xf8001890, 0, 0xbf810000)
        shaders["kill_lt"] = program(0, kill, [(*position[:-1], 1)], [target], enabled=0x102)
        # Compare two dwords as one u64. Only the high word changes.
        pair_kill = (0xbe80047e, 0xbe84047e, 0x7e0e0f02, 0x360e0e81, 0x7e0c0280,
                     0x7de40c80, *kill[3:])
        shaders["kill_pair"] = program(0, pair_kill, [(*position[:-1], 1)], [target], enabled=0x102)
        # An unordered comparison with a generated quiet NaN kills odd X.
        # Even X compares 1.0 with 1.0 and survives.
        nan_kill = (0xbe80047e, 0xbe84047e, 0x7e0c0f02, 0x360c0c81, 0x7d840c81,
                    0x7e0e02ff, 0x7fc00000, 0x020c0ef2, 0x7c3a0cf2, *kill[3:])
        shaders["kill_nan"] = program(0, nan_kill, [(*position[:-1], 1)], [target], enabled=0x102)
        for name, parity in [("kill_quad", (0x7e0c0f02, 0xd7710006, 0x02010306)), ("kill_all", (0x7e0c0280,))]:
            # Kill even X lanes, re-enable each survivor's quad, then read its killed X neighbor.
            compare = (0xd4d2007e, 0x02020c80) if name == "kill_quad" else (0x7da40c80,)
            guarded = (0xbe84047e, 0xbefe0a7e, *parity, 0xbe80047e, *compare, 0x8a847e04, 0xbf840009,
                       0xbe8a0a04, 0x87fe0a00, 0x7e0e0302, 0x7e0802fa, 0xff0cb107, 0x87fe047e,
                       0xf800180f, 0x04040404, 0xbf810000, 0xbefe0404, 0xf8001890, 0, 0xbf810000)
            shaders[name] = program(0, guarded, [(*position[:-1], 1)], [target], enabled=0x102)
        # Only covered lanes initialize v8. The intersection with saved coverage
        # keeps that value available, even when a survivor's quad includes a helper.
        for name, mask in [("survivor_saved", (0x87fe0400,)),
                           ("survivor_intersection", (0xbe8a0a04, 0x87fe0a00))]:
            live = [0xbe84047e, 0xbe80047e, 0x7e100f02, 0x360c1081, 0x7da40c80, 0x8a847e04,
                    0xbf840000, *mask, 0x4a0e1087, 0xbefe0404, 0xf800180f, 0x07070707, 0xbf810000]
            live[6] |= len(live) - 7
            live.extend((0xbefe0404, 0xf8001890, 0, 0xbf810000))
            shaders[name] = program(0, live, [(*position[:-1], 1)], [target], enabled=0x102)
        shaders["survivor_execz"] = survivor_execz_program()
        shaders["survivor_wait"] = survivor_execz_program(terminal_wait=True)
        for narrow in (False, True):
            for empty in (False, True):
                shaders[f"aliased_saveexec_{int(narrow)}_{int(empty)}"] = aliased_saveexec_program(narrow, empty)
                shaders[f"narrow_restore_{int(narrow)}_{int(empty)}"] = aliased_saveexec_program(narrow, empty, intersection=True)
                shaders[f"complement_kill_{int(narrow)}_{int(empty)}"] = complement_kill_program(narrow, empty)
        shaders["survivor_vcc"] = survivor_execz_program(predicate=True)
        # X selects one half of the pixels. Within that half, kill even Y
        # and write 31 to the remaining lanes. The other half keeps 11.
        code = [0xbe84047e, 0x7e0c0f02, 0x360c0c81, 0x7e0e0f03, 0x360e0e81, 0x7e10028b,
                0x7d8a0c80, 0xbe80246a, 0xbe82047e, 0x7da40e80, 0x8a847e04, 0xbf840000,
                0x87fe0402, 0x7e10029f, 0x87fe0400,
                0xf800180f, 0x08080808, 0xbf810000]
        code[11] |= len(code) - 12
        code.extend((0xbefe0404, 0xf8001890, 0, 0xbf810000))
        shaders["subset_kill"] = program(0, code, [(*position[:-1], 3)], [target], enabled=0x302)
        shaders["uniform_subset_kill"] = uniform_subset_kill_program()
        for narrow in (False, True):
            shaders[f"selected_first_lane_{int(narrow)}"] = selected_first_lane_program(narrow)
            for equal in (False, True):
                shaders[f"relative_vote_{int(narrow)}_{int(equal)}"] = relative_vote_program(narrow, equal)
            shaders[f"uniform_subset_kill_low_{int(narrow)}"] = uniform_subset_kill_program(low_result=True, wave32=narrow)
        # The first arm replaces a uniform word with fragment X. Pixels in
        # the complementary mask still hold the original 23 in v9.
        alternate = (0xbe94047e, 0x7e0c0f02, 0x360c0c84, 0x7e120297, 0x7e10028b, 0x7daa0c80,
                     0xbf880001, 0x7e120302, 0x8afe7e14, 0xbf880002, 0x7e000509,
                     0x7e100200, 0xbefe0414, 0xf800180f, 0x08080808, 0xbf810000)
        shaders["complement_first_lane"] = program(0, alternate, [(*position[:-1], 1)], [target], enabled=0x102)
        for narrow in (False, True):
            for empty in (False, True):
                shaders[f"shared_backup_{int(narrow)}_{int(empty)}"] = shared_backup_program(narrow, empty)
        for name, narrow, sgpr, kind, bias, mode in CARRY_CHAINS:
            shaders[name] = carry_chain_program(narrow, sgpr, kind, bias, mode)
        for bias in (0, 24, 56):
            shaders[f"carry_chain_1_1_add_{bias}_full_hi"] = carry_chain_program(True, True, bias=bias, clobber=True)
        for name, op, narrow, bias, mode in PAIR_SHIFTS:
            shaders[name] = pair_shift_program(op, narrow, bias, mode)
        for name, kind, narrow, mode in LANE_WATERFALLS:
            shaders[name] = lane_waterfall_program(kind, narrow, mode)
        for name, narrow, mode in UNIFORM_BUFFERS:
            shaders[name] = uniform_buffer_program(narrow, mode, cbv=name.startswith("uniform_cbv_"))
        for narrow in (False, True):
            for scalar in (False, True):
                shaders[f"waterfall_uniform_{int(narrow)}_{int(scalar)}"] = uniform_waterfall_program(narrow, scalar)
        for narrow in (False, True):
            shaders[f"quad_validity_{int(narrow)}"] = shrinking_quad_validity_program(narrow)
            shaders[f"accumulated_validity_{int(narrow)}"] = accumulated_validity_program(narrow)
        for narrow in (False, True):
            for leading in (False, True):
                shaders[f"rotated_mask_{int(narrow)}_{int(leading)}"] = rotated_mask_loop_program(narrow, leading=leading)
        for name, narrow, kind in GUARDED_CARRIES:
            shaders[name] = guarded_carry_program(narrow, kind)
        for narrow in (False, True):
            for empty in (False, True):
                shaders[f"rotated_test_{int(narrow)}_{int(empty)}"] = rotated_predicate_loop_program(narrow, empty)
                shaders[f"rotated_test_select_{int(narrow)}_{int(empty)}"] = rotated_predicate_loop_program(narrow, empty, condition_select=True)
                shaders[f"rotated_test_scratch_{int(narrow)}_{int(empty)}"] = rotated_predicate_loop_program(narrow, empty, scratch_mask=True)
                shaders[f"rotated_test_select_scratch_{int(narrow)}_{int(empty)}"] = rotated_predicate_loop_program(narrow, empty, condition_select=True, scratch_mask=True)
                for choice, label in ((False, "off"), (True, "on")):
                    shaders[f"rotated_test_driver_{label}_{int(narrow)}_{int(empty)}"] = rotated_predicate_loop_program(narrow, empty, driver_condition=choice)
                shaders[f"rotated_test_covered_{int(narrow)}_{int(empty)}"] = rotated_predicate_loop_program(narrow, empty, scratch_mask=True, covered_inputs=True)
        for name, narrow, mode in GUARDED_ROUNDING:
            shaders[name] = guarded_rounding_program(narrow, mode)
        for narrow in (False, True):
            shaders[f"nested_partial_{int(narrow)}"] = nested_partial_program(narrow)
            shaders[f"covered_alu_kill_{int(narrow)}"] = covered_alu_program(narrow, kill=True)
            shaders[f"crossing_nested_{int(narrow)}"] = crossing_nested_program(narrow)
            shaders[f"covered_alu_{int(narrow)}"] = covered_alu_program(narrow)
            shaders[f"strongest_definition_{int(narrow)}"] = strongest_definition_program(narrow)
        for narrow in (False, True):
            for mode in ("quad", "odd", "empty"):
                shaders[f"alias_guard_{int(narrow)}_{mode}"] = alias_guard_program(narrow, mode)
                shaders[f"alias_first_{int(narrow)}_{mode}"] = alias_guard_program(narrow, mode, firstlane=True)
        for narrow in (False, True):
            for half in (False, True):
                shaders[f"joined_validity_{int(narrow)}_{int(half)}"] = joined_validity_program(narrow, half)
        for narrow in (False, True):
            shaders[f"partial_mask_{int(narrow)}"] = partial_mask_restore_program(narrow)
        for name, dim, narrow, mode, heap in DIMENSIONAL_LOADS:
            shaders[name] = dimensional_load_program(dim, narrow, mode, heap)
        for name, narrow, kind, mode in SDWA_COMPARES:
            shaders[name] = sdwa_compare_program(narrow, kind, mode)
        for name, narrow, kind in NARROW_COMPARES:
            shaders[name] = narrow_compare_program(narrow, kind)
        for name, narrow, mode, value in HALF_CONVERSIONS:
            shaders[name] = half_conversion_program(narrow, mode, value)
        for narrow in (False, True):
            shaders[f"loop_uniform_safe_{int(narrow)}"] = loop_uniformity_program(narrow, False)
        for name, narrow, mode in UNSKIPPED_CHAINS:
            shaders[name] = unskipped_chain_program(narrow, mode)
        for name, narrow, mode, targets, expand in TERMINAL_EXPORTS:
            shaders[name] = terminal_export_program(narrow, mode, targets, expand=expand)
        for op in ("max", "mulhi", "median"):
            shaders["vector_limits_" + op] = vector_limits_program(op)
        for name, op, limit in SCALAR_LIMITS:
            shaders[name] = scalar_limits_program(op, limit)
        for narrow in (False, True):
            shaders[f"loop_complement_{int(narrow)}"] = loop_complement_program(narrow)
            for rounds in (1, 3):
                shaders[f"rotated_copy_{int(narrow)}_{rounds}"] = rotated_copy_loop_program(narrow, rounds)
        shaders["uniform_loop"] = uniform_loop_program()
        for name, narrow, parent, child, rounds in LOOP_PARENT_PREDICATES:
            shaders[name] = parent_predicate_program(narrow, parent, child, looped=True, rounds=rounds)
        for narrow in (False, True):
            for empty in (False, True):
                shaders[f"relative_join_{int(narrow)}_{int(empty)}"] = relative_join_program(narrow, empty)
                shaders[f"crossing_selection_{int(narrow)}_{int(empty)}"] = crossing_selection_program(narrow, empty)
        for name, narrow, vcc in JOINED_MASKS:
            shaders[name] = joined_mask_program(narrow, vcc)
        for name, narrow, mode in TYPED_BUFFER_STORES:
            shaders[name] = typed_buffer_store_program(narrow, mode)
        for name, channels, narrow, mode, uav in TYPED_BUFFER_READS:
            shaders[name] = typed_buffer_read_program(channels, narrow, mode, uav)
        for name, narrow, parent, child in PARENT_PREDICATES:
            shaders[name] = parent_predicate_program(narrow, parent, child)
        for guarded in (False, True):
            shaders[f"nested_vcc_{int(guarded)}"] = nested_vcc_loop_program(guarded)
        for name, dim, mask, mip, narrow, mode in RESOURCE_INFOS + HEAP_RESOURCE_INFOS:
            shaders[name] = resource_info_program(dim, mask, mip, narrow, mode, heap=name.startswith("sample_heap_resinfo_"))
        for narrow in (False, True):
            shaders[f"sample_descriptor_loop_{int(narrow)}"] = descriptor_loop_program(narrow)
        for name, narrow, high, after in VCC_SCRATCH:
            shaders[name] = scalar_vcc_scratch_program(narrow, high, after)
        for conditional in (False, True):
            shaders[f"backward_diamond_{int(conditional)}"] = backward_diamond_program(conditional)
            shaders[f"backward_diamond_loop_{int(conditional)}"] = backward_diamond_program(conditional, True)
        for name, op, narrow, mode in BUFFER_EXTREMA + TYPED_EXTREMA:
            shaders[name] = buffer_extremum_program(op, narrow, mode, typed=name.startswith("typed_"))
        for narrow in (False, True):
            shaders[f"subset_restore_{int(narrow)}"] = subset_restore_program(narrow)
        for narrow in (False, True):
            for limit in (0, 1, 3, 8):
                shaders[f"retiring_loop_{int(narrow)}_{limit}"] = retiring_loop_program(narrow, limit)
        for name, narrow, empty, typed in REMAINING_MASK_LOOPS:
            shaders[name] = remaining_mask_loop_program(narrow, empty, typed_read=typed)
        for mode in range(4):
            shaders[f"raster_pack_{mode}"] = raster_byte_pack_program(mode)
        shaders["wave32_scalar_hi"] = wave32_scalar_hi_program()
        for name, narrow, rounds, guarded, empty in MASKED_SCALAR_LOOPS:
            shaders[name] = masked_scalar_loop_program(narrow, rounds, guarded, empty)
        for name, narrow, limit, form in SHRINKING_LOOPS:
            shaders[name] = shrinking_exec_loop_program(narrow, limit, form=form)
        for name, narrow, empty, outer, inner in NESTED_COUNTED_LOOPS:
            shaders[name] = nested_counted_loop_program(narrow, empty, outer, inner)
        for narrow in (False, True):
            for empty in (False, True):
                shaders[f"mask_difference_{int(narrow)}_{int(empty)}"] = mask_difference_program(narrow, empty)
        for narrow in (False, True):
            for update in (False, True):
                shaders[f"predicate_loop_{int(narrow)}_{int(update)}"] = predicate_loop_program(narrow, update)
        for narrow, empty in itertools.product((False, True), repeat=2):
            shaders[f"unskipped_counter_{int(narrow)}_{int(empty)}"] = unskipped_counter_program(narrow, empty)
        for name, rounds, narrow, empty in SELECTED_COUNTED_LOOPS:
            shaders[name] = selected_counted_loop_program(rounds, narrow, empty)
        for name, rounds, scc1, full, explicit in COUNTED_LOOPS:
            shaders[name] = counted_loop_program(rounds, scc1, full, explicit_exec=explicit)
        for name, kind, full, explicit in COUNTED_RESOURCE_LOOPS + VCC_RESOURCE_LOOPS:
            shaders[name] = counted_resource_loop_program(kind, full, explicit_exec=explicit, vcc=name.endswith("_vcc"))
        shaders["guarded_first_lane"] = guarded_first_lane_program()
        shaders["signed_minmax"] = signed_minmax_program()
        shaders["guarded_scalar"] = guarded_scalar_program()
        for narrow in (False, True):
            for empty in (False, True):
                shaders[f"forward_mask_{int(narrow)}_{int(empty)}"] = forward_mask_program(narrow, empty)
                for kind, expand in (("lane", False), ("quad", True)):
                    shaders[f"mask_join_{kind}_{int(narrow)}_{int(empty)}"] = forward_mask_program(narrow, empty, restore_local=False, expand=expand)
                shaders[f"uniform_chain_{int(narrow)}_{int(empty)}"] = uniform_chain_program(narrow, empty)
                shaders[f"uniform_chain_nested_{int(narrow)}_{int(empty)}"] = uniform_chain_program(narrow, empty, nested=True)
        shaders["guarded_branch"] = guarded_branch_program()
        shaders["guarded_branch_skip"] = guarded_branch_program(taken=False)
        shaders["guarded_cmpk"] = guarded_branch_program(immediate=True)
        shaders["guarded_cmpk_skip"] = guarded_branch_program(taken=False, immediate=True)
        shaders["guarded_join"] = guarded_branch_program(common_restore=True)
        shaders["guarded_join_skip"] = guarded_branch_program(taken=False, common_restore=True)
        for name, narrow, empty, skipped, widen, late in SHARED_RESTORES:
            shaders[name] = shared_restore_program(narrow, empty, skipped, widen, late)
        for name, taken, narrow, empty in GUARDED_VCCS:
            shaders[name] = guarded_vcc_program(taken, narrow, empty)
        for name, first, second, op, narrow, empty, firstlane in COMBINED_VCCS:
            shaders[name] = combined_vcc_program(first, second, op, narrow, empty, firstlane=firstlane)
        for name, lane, narrow, empty in GUARDED_QUADS:
            shaders[name] = guarded_quad_program(lane, narrow, empty)
        for name, condition, invert, narrow, empty in MASK_SELECTIONS:
            shaders[name] = selected_mask_program(condition, invert, narrow, empty)
        for narrow in (False, True):
            for empty in (False, True):
                shaders[f"unskipped_mask_{int(narrow)}_{int(empty)}"] = unskipped_nested_program(narrow, empty)
                shaders[f"unskipped_mask_mixed_{int(narrow)}_{int(empty)}"] = unskipped_nested_program(narrow, empty, skip_else=True)
        for name, save, complement, empty in NESTED_GUARDS:
            shaders[name] = nested_guard_program(save, complement, empty, wave32=name.endswith("32"), shared_restore=name.endswith("shared"))
        shaders["covered_subset_kill"] = uniform_subset_kill_program(expand=False)
        # Two kills subtract from the same live mask. Each surviving pixel
        # must be odd in both X and Y, including at a clipped quad boundary.
        twice = [0xbe84047e, 0xbefe0a7e, 0x7e0c0f02, 0x360c0c81, 0x7e0e0f03, 0x360e0e81,
                 0x7da40c80, 0x8a847e04, 0xbf840000, 0xbefe0a04,
                 0x7da40e80, 0x8a847e04, 0xbf840000, 0xbefe0404,
                 0x7e080297, 0xf800180f, 0x04040404, 0xbf810000]
        tail = len(twice)
        for branch in (8, 12):
            twice[branch] |= tail - branch - 1
        twice.extend((0xbefe0404, 0xf8001890, 0, 0xbf810000))
        shaders["kill_twice"] = program(0, twice, [(*position[:-1], 3)], [target], enabled=0x302)
        # A uniform root word can bypass the X kill. Both arms still enter
        # the second kill with their own survivor masks and deferred discards.
        branched = (*twice[:6], 0xbf068008, 0xbf850004, *twice[6:])
        shaders["kill_branch"] = program(0, branched, [(*position[:-1], 3)], [target], enabled=0x302,
            user=[[0, 0, 1, 500, 8]], used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])
        # The uniform branch joins on the first instruction after the
        # all-dead test. Both paths expand their own current survivors.
        joined_kill = (*twice[:6], 0xbf068008, 0xbf850003, *twice[6:])
        shaders["kill_at_join"] = program(0, joined_kill, [(*position[:-1], 3)], [target], enabled=0x302,
            user=[[0, 0, 1, 500, 8]], used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])
        # The all-dead wave already took the null-export arm. A scalar
        # comparison in the surviving quads can therefore guard a uniform branch.
        live_branch = [*twice[:10], 0x7e080297, 0xd4c20000, 0x00010008,
                       0x87ea007e, 0xbf870001, 0x7e080287, 0xbefe0404,
                       0xf800180f, 0x04040404, 0xbf810000]
        live_branch[8] = 0xbf840000 | (len(live_branch) - 9)
        live_branch.extend((0xbefe0404, 0xf8001890, 0, 0xbf810000))
        shaders["survivor_branch"] = program(0, live_branch, [(*position[:-1], 3)], [target], enabled=0x302,
            user=[[0, 0, 1, 500, 8]], used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])
        # Broadcast in the expanded survivor quads and read the first active
        # lane after restoring the narrower, known nonempty coverage.
        first_live = [*twice[:10], 0x7e0a0208, 0xbefe0404, 0x7e180505, 0x7e08020c,
                      0xf800180f, 0x04040404, 0xbf810000]
        first_live[8] = 0xbf840000 | (len(first_live) - 9)
        first_live.extend((0xbefe0404, 0xf8001890, 0, 0xbf810000))
        shaders["survivor_first"] = program(0, first_live, [(*position[:-1], 3)], [target], enabled=0x302,
            user=[[0, 0, 1, 500, 8]], used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])
        # Convert a scalar input and subtract it from one only in live quads. Its first
        # active lane still yields the scalar result after narrowing EXEC.
        first_alu = [*twice[:10], 0x7e0a0c08, 0x080a0af2, 0xbefe0404, 0x7e180505, 0x7e08020c,
                     0xf800180f, 0x04040404, 0xbf810000]
        first_alu[8] = 0xbf840000 | (len(first_alu) - 9)
        first_alu.extend((0xbefe0404, 0xf8001890, 0, 0xbf810000))
        shaders["survivor_first_alu"] = program(0, first_alu, [(*position[:-1], 3)], [target], enabled=0x302,
            user=[[0, 0, 1, 500, 8]], used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])
        # The all-dead return sits between the two pieces of the live arm.
        # Its preceding unconditional jump carries the survivors to the export.
        cold = (*twice[:8], 0xbf840002, 0xbefe0404, 0xbf820004, 0xbefe0404, 0xf8001890, 0,
                0xbf810000, 0x7e080297, 0xf800180f, 0x04040404, 0xbf810000)
        shaders["kill_cold_return"] = program(0, cold, [(*position[:-1], 3)], [target], enabled=0x302)
        shaders["keep"] = program(0, discard[1:], [], [])
        # MRTZ exports depth in X and stencil reference in Y.
        mrtz = (0x7e0002ff, 0x3e000000, 0x7e02029d, 0xf8001883, 0x00000100, 0xbf810000)
        shaders["depth_export"] = program(0, (*mrtz[:3], 0xf8001881, 0, 0xbf810000), [], [
            ("SV_Depth", 0, 65, 3, 0xffffffff, 1, 14)])
        # Select packed 0.25 from the high half and halve it, or select
        # 0.3125 from the low half and double it, before exporting MRTZ.X.
        for name, semantic, system, select in (("depth_le", "SV_DepthLessEqual", 68, 0x5c600),
                                               ("depth_ge", "SV_DepthGreaterEqual", 67, 0x44600)):
            shaders[name] = program(0, (0x7e0002ff, 0x34003500, 0x7e0216f9, select, 0xf8001881, 1, 0xbf810000), [], [
                (semantic, 0, system, 3, 0xffffffff, 1, 14)])
        shaders["depth_position"] = conservative_position_program()
        shaders["depth_stencil"] = program(0, mrtz, [], [
            ("SV_Depth", 0, 65, 3, 0xffffffff, 1, 14), ("SV_StencilRef", 0, 69, 1, 0xffffffff, 1, 14)])

    return shaders



def draw(args, layout):
    packed = layout == "packed"
    sampling = layout in ("sampling", "sampler_heap")
    work = args.work / layout
    work.mkdir()
    words = 0
    max_error = 0.0
    depth_pixels = 0
    stencil_export = None
    with TemporaryDirectory(dir=work) as temp:
        trial = Path(temp)
        for name, data in programs(packed).items():
            if name != "vertex":
                if layout == "geometry":
                    if name not in ("triangle_geometry", "rooted_geometry", "e64"):
                        continue
                elif name in ("early", "late", "keep", "depth_export", "depth_stencil", "depth_le", "depth_ge", "depth_position"):
                    if layout != "depth":
                        continue
                elif layout == "depth" or name.endswith("geometry") or name.startswith("sample_") != sampling:
                    continue
            if sampling and name != "vertex":
                heap_sampler = name.startswith("sample_heap_sampler") or name in ("sample_dynamic_sampler", "sample_branch_sampler", "sample_root_sampler")
                if heap_sampler != (layout == "sampler_heap"):
                    continue
            source = trial / (name + ".dxbc")
            source.write_bytes(data)
            unsigned = trial / (name + ".dxil")
            subprocess.run([args.emitter, source, "--dxil-out", unsigned], check=True)
            subprocess.run([args.dxv, unsigned, "-o", trial / (name + ".cso")], check=True)
            if name in ("depth_le", "depth_ge", "depth_position"):
                semantic, value = ("SV_DepthLessEqual", 0.125) if name == "depth_le" else ("SV_DepthGreaterEqual", 0.625)
                reference = trial / (name + "_reference.hlsl")
                if name == "depth_position":
                    reference.write_text("float main(noperspective centroid float4 p : SV_Position) : "
                                         "SV_DepthGreaterEqual { return p.z + 0.125; }")
                else:
                    reference.write_text(f"float main() : {semantic} {{ return {value}; }}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference,
                                "-Fo", trial / (name + "_reference.cso")], check=True)
            if name.startswith(("scheduled_kill_", "scheduled_retire_")):
                predicate = "true" if name.endswith("_1") else "(uint(p.x) & 1) == 0"
                reference = trial / (name + "_reference.hlsl")
                shader = (f"if({predicate}) discard; uint v=23;" if name.startswith("scheduled_kill_")
                          else f"uint v={predicate}?23:31;")
                reference.write_text("uint4 main(float4 p:SV_Position):SV_Target{" + shader + "return v.xxxx;}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("sample_heap_cube_"):
                reference = trial / (name + "_reference.hlsl")
                mip = "(y >> 1) & 1u" if name.endswith("_lod") else "0"
                guard = "if (!(x & 4)) return asuint(11.0);" if name.endswith("_1") else ""
                sample = f"return asuint(tex.SampleLevel(samp, dirs[face], {mip}).x);"
                if name.endswith(("_grad", "_grad_cl")):
                    clamp = ", (y >> 1) & 1u" if name.endswith("_grad_cl") else ""
                    sample = f"""
    float3 ds[6] = {{float3(0,0,-2), float3(0,0,2), float3(2,0,0),
                    float3(2,0,0), float3(2,0,0), float3(-2,0,0)}};
    float3 dt[6] = {{float3(0,-2,0), float3(0,-2,0), float3(0,0,2),
                    float3(0,0,-2), float3(0,-2,0), float3(0,-2,0)}};
    return asuint(tex.SampleGrad(samp, dirs[face], ds[face] * ((y >> 2) & 1u),
                                 dt[face] * ((y >> 3) & 1u){clamp}).x);"""
                reference.write_text("""
cbuffer Choice : register(b500) { uint slot; };
SamplerState samp : register(s0);
uint main(float4 p : SV_Position) : SV_Target {
    uint x = uint(p.x), y = uint(p.y);
    """ + guard + """
    float u = (x & 1) ? 0.5 : -0.5;
    float v = (y & 1) ? 0.5 : -0.5;
    float3 dirs[6] = {float3(1,-v,-u), float3(-1,-v,u), float3(u,1,v),
                      float3(u,-1,-v), float3(u,-v,1), float3(-u,-v,-1)};
    TextureCube<float4> tex = ResourceDescriptorHeap[slot];
    uint face = min(x / 2, 5u);
""" + sample + """
}
""")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("sample_grad_cl_"):
                reference = trial / (name + "_reference.hlsl")
                reference.write_text("""
Texture2D<float4> tex : register(t0, space1);
SamplerState samp : register(s0);
uint main(float4 p : SV_Position) : SV_Target {
    uint y = uint(p.y);
    return asuint(tex.SampleGrad(samp, float2(.375,.5), float2((y >> 2) & 1u,0),
                                 float2(0,(y >> 3) & 1u), int2(0,0), (y >> 1) & 1u).x);
}
""")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("guarded_discard_"):
                mode = name.rsplit("_", 1)[1]
                value = {"none": "1u", "all": "0u", "mixed": "(uint(p.x)&1u)", "shared": "(selected & uint(p.x) & 1u)"}[mode]
                reference = trial / (name + "_reference.hlsl")
                reference.write_text("cbuffer Choice:register(b500){uint selected;} struct Out{uint4 a:SV_Target0;uint4 b:SV_Target1;};"
                                     f"Out main(float4 p:SV_Position){{uint v={value}; if(v==0) discard; Out o;"
                                     "o.a=uint4(v,23,31,47);o.b=o.a.wzyx;return o;}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("quad_sum_branch_"):
                reference = trial / (name + "_reference.hlsl")
                reference.write_text(QUAD_SUM_REFERENCE)
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("loop_parent_predicate_"):
                _, _, _, _, parent, child, rounds = name.split("_")
                reference = trial / (name + "_reference.hlsl")
                condition = "false" if int(parent) or int(child) else "selected && (uint(p.x)&4) && (uint(p.y)&1)"
                reference.write_text("cbuffer Choice:register(b500){uint selected;}"
                                     f"uint4 main(float4 p:SV_Position):SV_Target{{uint value=11+(({condition})?{rounds}*3u:0);return value.xxxx;}}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("joined_mask_"):
                _, _, _, vcc = name.split("_")
                reference = trial / (name + "_reference.hlsl")
                condition = "selected ? selected==1 : selected==2" if int(vcc) else "selected ? (x&1)!=0 : (x&2)!=0"
                reference.write_text("cbuffer Choice:register(b500){uint selected;}"
                                     f"uint4 main(float4 p:SV_Position):SV_Target{{uint x=uint(p.x);uint value=({condition})?23:11;return value.xxxx;}}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("typed_store_"):
                mode = name.rsplit("_", 1)[1]
                condition = {"full": "true", "odd": "(i&1)!=0", "empty": "false", "zero": "i==17"}[mode]
                index = "0" if mode == "zero" else "i"
                reference = trial / (name + "_reference.hlsl")
                reference.write_text("RWBuffer<float4> data:register(u3,space2);"
                                     "uint4 main(float4 p:SV_Position):SV_Target{uint i=16*uint(p.y)+uint(p.x);"
                                     f"float4 v=float4(p.xy,1,2);if({condition})data[{index}]=v;return asuint(v);" + "}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("typed_read_"):
                _, _, kind, channels, _, mode = name.split("_")
                channels = int(channels)
                reference = trial / (name + "_reference.hlsl")
                resource = "RWBuffer<float4> data:register(u3,space2);" if kind == "uav" else "Buffer<float4> data:register(t3,space2);"
                index = "0" if mode.startswith("zero") else "x&1"
                selected_mode = mode.removeprefix("zero") or "full"
                condition = {"full": "true", "odd": "(x&1)!=0", "empty": "false"}[selected_mode]
                assignments = ''.join(f"value[{k}]=asuint(loaded[{k}]);" for k in range(channels))
                reference.write_text(resource + "uint4 main(float4 p:SV_Position):SV_Target{uint x=uint(p.x);uint4 value=11;"
                                     f"if({condition}){{float4 loaded=data[{index}];{assignments}}}return value;" + "}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("parent_predicate_"):
                _, _, _, parent, child = name.split("_")
                reference = trial / (name + "_reference.hlsl")
                condition = "false" if int(parent) or int(child) else "selected && (uint(p.x)&4) && (uint(p.y)&1)"
                reference.write_text("cbuffer Choice:register(b500){uint selected;}"
                                     f"uint4 main(float4 p:SV_Position):SV_Target{{uint value={condition}?23:11;return value.xxxx;}}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("nested_vcc_"):
                reference = trial / (name + "_reference.hlsl")
                value = "selected?6u:0u" if name.endswith("_1") else "6u"
                reference.write_text("cbuffer Choice:register(b500){uint selected;}"
                                     f"uint4 main():SV_Target{{uint value={value};return value.xxxx;}}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            resource_infos = {name: (dim, mask, mip, mode) for name, dim, mask, mip, _, mode in RESOURCE_INFOS + HEAP_RESOURCE_INFOS}
            if name in resource_infos:
                dim, mask, mip, mode = resource_infos[name]
                fields = [f"d.x", "d.y"] + (["d.z"] if dim == 5 else [])
                fields = [field for k, field in enumerate(fields) if mask & (1 << k)] + (["mips"] if mask & 8 else [])
                values = fields + ["11u"] * (4 - len(fields))
                condition = {"full": "true", "odd": "(uint(p.x)&1)!=0", "empty": "false"}[mode]
                texture_type = "Texture2DArray<float>" if dim == 5 else "Texture2D<float>"
                dimensions = "d.x,d.y,d.z,mips" if dim == 5 else "d.x,d.y,mips"
                reference = trial / (name + "_reference.hlsl")
                heap = name.startswith("sample_heap_resinfo_")
                declaration = "cbuffer Choice:register(b500){uint selected;}" if heap else f"{texture_type} image:register(t0,space1);"
                access = f"{texture_type} image=ResourceDescriptorHeap[selected];" if heap else ""
                reference.write_text(declaration
                                     + "uint4 main(float4 p:SV_Position):SV_Target{uint3 d;uint mips;" + access
                                     + f"image.GetDimensions({mip}u,{dimensions});"
                                     f"return {condition}?uint4({','.join(values)}):uint4(11,11,11,11);" + "}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("sample_descriptor_loop_"):
                reference = trial / (name + "_reference.hlsl")
                reference.write_text("uint main():SV_Target{return asuint(4.5f);}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("vcc_scratch_"):
                reference = trial / (name + "_reference.hlsl")
                reference.write_text("cbuffer Choice:register(b500){uint selected;}"
                                     "uint4 main():SV_Target {uint value=selected+63;return value.xxxx;}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("backward_diamond_"):
                reference = trial / (name + "_reference.hlsl")
                increment = 3 if name.startswith("backward_diamond_loop_") else 0
                reference.write_text("cbuffer Choice:register(b500){uint selected;}"
                                     f"uint4 main():SV_Target {{uint value=(selected?30:38)+{increment};return value.xxxx;}}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("subset_restore_"):
                reference = trial / (name + "_reference.hlsl")
                reference.write_text("uint4 main(float4 p:SV_Position):SV_Target {uint x=uint(p.x);"
                                     "uint value=(x&3)==1?23:11;return value.xxxx;}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith(("buffer_extremum_", "typed_extremum_")):
                _, _, op, _, mode = name.split("_")
                reference = trial / (name + "_reference.hlsl")
                word_type = "int" if op.startswith("s") else "uint"
                function = "InterlockedMin" if op.endswith("min") else "InterlockedMax"
                condition = {"full": "true", "odd": "(x&1)!=0", "empty": "false", "loop": "true"}[mode]
                typed = name.startswith("typed_")
                resource = "RWBuffer<uint>" if typed else f"RWStructuredBuffer<{word_type}>"
                update = f"{function}(rows[y],{word_type}(x+17));"
                if mode == "loop":
                    update = f"for(uint i=0;i<=(x&3);++i){{{function}(rows[y],{word_type}(x+17+i));}}"
                if typed and op.startswith("s"):
                    operation = "min" if op.endswith("min") else "max"
                    update = ("uint old=rows[y];[allow_uav_condition]while(true){uint seen;"
                              f"uint desired=asuint({operation}(asint(old),int(x+17)));"
                              "InterlockedCompareExchange(rows[y],old,desired,seen);if(seen==old)break;old=seen;}")
                reference.write_text(f"{resource} rows:register(u18,space1);"
                                     "uint4 main(float4 p:SV_Position):SV_Target {uint x=uint(p.x),y=uint(p.y);"
                                     f"if({condition}){{{update}}}"
                                     "return uint4(23,23,23,23);}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("carry_chain_"):
                _, _, _, _, _, bias, mode = name.removesuffix("_hi").split("_")
                condition = {"full": "true", "odd": "(uint(p.x)&1)!=0", "empty": "false"}[mode]
                reference = trial / (name + "_reference.hlsl")
                reference.write_text("uint4 main(float4 p:SV_Position):SV_Target{"
                                     f"uint amount=(uint(p.x)+{bias})&63;uint64_t value=1ull<<amount;"
                                     f"if({condition})value-=1;uint2 words=uint2(uint(value),uint(value>>32));return words.xyxy;" + "}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("pair_shift_"):
                _, _, op, narrow, bias, mode = name.split("_")
                condition = {"full": "true", "odd": "(uint(p.x)&1)!=0", "empty": "false"}[mode]
                operation = "input<<amount" if op == "left" else "uint64_t(int64_t(input)>>amount)" if op == "arith" else "input>>amount"
                old = "uint2(0x12345678,0x89abcdef)" if narrow == "1" else "uint2(11,13)"
                reference = trial / (name + "_reference.hlsl")
                reference.write_text("uint4 main(float4 p:SV_Position):SV_Target{uint64_t input=0x89abcdef12345678ull;"
                                     f"uint amount=(uint(p.x)+{bias})&63;uint64_t shifted={operation};"
                                     f"uint2 words=({condition})?uint2(uint(shifted),uint(shifted>>32)):{old};"
                                     "return words.xyxy;}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith(("waterfall_lane_", "sample_waterfall_lane_", "sample_heap_waterfall_lane_")):
                kind, _, mode = name.split("_")[-3:]
                condition = {"full": "true", "odd": "(uint(p.x)&1)!=0", "empty": "false",
                             "joined": "((uint(selected?p.x:p.y)&4)!=0 && (uint(p.y)&1)!=0)"}[mode]
                if kind == "heapimplicit" and mode == "full":
                    condition = "(uint(p.y)&1)!=0"
                declaration = "cbuffer C:register(b5,space1){uint4 data;}" if kind == "cbv" else "Texture2D<float> tex:register(t0,space1);SamplerState s:register(s0);" if kind in ("sample", "implicit") else ""
                result = "11+data[index]" if kind == "cbv" else "asuint(tex.SampleLevel(s,float2(.125+.25*index,.5),0))" if kind == "sample" else "1" if kind == "reset" else "11+7*index"
                if kind in ("heap", "heapimplicit"):
                    declaration = "SamplerState s:register(s0);"
                    result = "asuint(tex.SampleLevel(s,float2(.375,.5),0))"
                if kind in ("implicit", "heapimplicit"):
                    result = "asuint(tex.SampleGrad(s,float2(p.x,.5),float2(1,0),float2(0,0)))"
                if mode == "joined":
                    declaration += "cbuffer C:register(b500){uint selected;}"
                reference = trial / (name + "_reference.hlsl")
                index_setup = "uint index=uint(p.x)&1;Texture2D<float> tex=ResourceDescriptorHeap[NonUniformResourceIndex(index)];" if kind in ("heap", "heapimplicit") else "uint index=uint(p.x)&3;"
                reference.write_text(declaration + "uint4 main(float4 p:SV_Position):SV_Target{" + index_setup +
                                     f"uint value=({condition})?({result}):11;return value.xxxx;" + "}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("sample_private_layout_"):
                reference = trial / (name + "_reference.hlsl")
                increment = 3 if name.endswith("_1") else 0
                reference.write_text("Texture2D<float> tex:register(t0,space1);"
                                     "SamplerState linearState:register(s1,space32765);SamplerState pointState:register(s0,space32765);"
                                     "cbuffer C:register(b500){uint selected;}"
                                     "uint4 main():SV_Target{uint a=asuint(tex.SampleLevel(linearState,float2(.375,.5),0));"
                                     f"uint b=(selected?11:asuint(tex.SampleLevel(pointState,float2(.375,.5),0)))+{increment};"
                                     "return uint4(a,b,a,b);}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith(("sample_load_", "sample_heap_load_")):
                heap = name.startswith("sample_heap_")
                kind, _, mode = name.split("_")[-3:]
                dimension = 1 if kind == "line" else 3
                declaration = "cbuffer C:register(b500){uint selected;}" if heap else f"Texture{dimension}D<float> tex:register(t0,space1);"
                resource = f"Texture{dimension}D<float> tex=ResourceDescriptorHeap[selected];" if heap else ""
                location = "int2(x&1,0)" if dimension == 1 else "int4(x&1,y&1,(x>>1)&1,0)"
                condition = {"full": "true", "odd": "(x&1)!=0", "empty": "false"}[mode]
                reference = trial / (name + "_reference.hlsl")
                reference.write_text(declaration + "uint4 main(float4 p:SV_Position):SV_Target{uint x=uint(p.x),y=uint(p.y);" + resource +
                                     f"uint value=({condition})?asuint(tex.Load({location})):11;return value.xxxx;" + "}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith(("sample_line_", "sample_volume_")):
                _, kind, _, mode = name.split("_")
                dimension = 1 if kind == "line" else 3
                coord = ".375" if kind == "line" else "float3(.375,.5,.75)"
                condition = {"full": "true", "odd": "(uint(p.x)&1)!=0", "empty": "false"}[mode]
                reference = trial / (name + "_reference.hlsl")
                reference.write_text(f"Texture{dimension}D<float> tex:register(t0,space1);SamplerState s:register(s0);"
                                     "uint4 main(float4 p:SV_Position):SV_Target{"
                                     f"uint value={condition}?asuint(tex.SampleLevel(s,{coord},0)):11;return value.xxxx;" + "}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("waterfall_uniform_"):
                reference = trial / (name + "_reference.hlsl")
                reference.write_text("cbuffer C:register(b500){uint selected;}"
                                     "uint4 main():SV_Target{return uint4(18,1,selected,18);}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith(("quad_validity_", "accumulated_validity_")):
                reference = trial / (name + "_reference.hlsl")
                body = "if((uint(p.x)&1)!=0||(uint(p.x)&4)!=0)discard;return uint4(23,23,23,23);" if name.startswith("quad_validity_") else "if((uint(p.x)&1)==0)discard;uint value=(uint(p.y)&1)?23:31;return value.xxxx;"
                reference.write_text("uint4 main(float4 p:SV_Position):SV_Target{" + body + "}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith(("nested_partial_", "strongest_definition_", "covered_alu_")):
                result = "(x&4)?asuint(p.x):(x&1)?31:11" if name.startswith("nested_partial_") else "((x&4)&&(x&1))?asuint(p.x):11"
                discard = "if(x<7)discard;" if name.startswith("covered_alu_kill_") else ""
                if name.startswith("covered_alu_"):
                    result = "uint(2*p.x)"
                reference = trial / (name + "_reference.hlsl")
                reference.write_text("uint4 main(float4 p:SV_Position):SV_Target{uint x=uint(p.x);"
                                     f"{discard}uint value={result};return value.xxxx;" + "}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("sample_array_compare_"):
                mode = name.split("_")[-2]
                condition = {"full": "true", "odd": "(uint(p.x)&1)!=0", "empty": "false"}[mode]
                reference = trial / (name + "_reference.hlsl")
                reference.write_text("Texture2DArray<float> t:register(t0,space1);SamplerComparisonState s:register(s0);"
                                     "cbuffer C:register(b500){uint selected;}"
                                     "uint main(float4 p:SV_Position):SV_Target{uint value=7;"
                                     f"if({condition})value=asuint(t.SampleCmpLevelZero(s,float3(.5,.5,selected),.25));"
                                     "return value;}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("carry_guard_"):
                reference = trial / (name + "_reference.hlsl")
                reference.write_text("uint4 main(float4 p:SV_Position):SV_Target{"
                                     "uint value=(uint(p.x)&4)?23:11;return value.xxxx;}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("rotated_test_"):
                empty = bool(int(name.rsplit("_", 1)[1]))
                reference = trial / (name + "_reference.hlsl")
                result = "0" if empty or "_driver_off_" in name else "x*(x&3)"
                reference.write_text("uint4 main(float4 p:SV_Position):SV_Target{uint x=uint(p.x);"
                                     f"uint value={result};return value.xxxx;" + "}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("round_guard_"):
                mode = name.rsplit("_", 1)[1]
                condition = "(x&4)&&(x&1)" if mode == "odd" else "(x&4)" if mode == "quad" else "false"
                reference = trial / (name + "_reference.hlsl")
                reference.write_text("uint4 main(float4 p:SV_Position):SV_Target{uint x=uint(p.x);"
                                     f"uint value=({condition})?0x3f802000:0x3f800000;return value.xxxx;" + "}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith(("alias_guard_", "alias_first_")):
                _, _, _, mode = name.split("_")
                mask = {"quad": 4, "odd": 1, "empty": 0}[mode]
                reference = trial / (name + "_reference.hlsl")
                reference.write_text("uint4 main(float4 p:SV_Position):SV_Target{"
                                     f"uint value=(uint(p.x)&{mask})?23:11;return value.xxxx;" + "}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("joined_validity_"):
                reference = trial / (name + "_reference.hlsl")
                reference.write_text("cbuffer C:register(b500){uint selected;}"
                                     "uint4 main(float4 p:SV_Position):SV_Target{"
                                     "uint mask=selected?1:2;uint value=(uint(p.x)&mask)?asuint(p.x):11;return value.xxxx;}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("partial_mask_"):
                reference = trial / (name + "_reference.hlsl")
                reference.write_text("uint4 main(float4 p:SV_Position):SV_Target{"
                                     "uint value=(uint(p.x)&4)?asuint(f16tof32(f32tof16(p.x))):11;return value.xxxx;}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("rotated_mask_"):
                reference = trial / (name + "_reference.hlsl")
                reference.write_text("uint4 main(float4 p:SV_Position):SV_Target{"
                                     "uint x=uint(p.x),value=x*((x&3)+1);return value.xxxx;}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("sdwa_compare_"):
                _, _, _, kind, mode = name.split("_")
                condition = "(uint(p.x)&3)<2" if kind in ("select", "signed") else "(uint(p.x)&3)==2"
                active = "false" if mode == "empty" else "(uint(p.x)&1)!=0" if mode == "odd" else "true"
                reference = trial / (name + "_reference.hlsl")
                reference.write_text("uint4 main(float4 p:SV_Position):SV_Target{"
                                     f"uint value=({active})&&({condition})?23:11;return value.xxxx;" + "}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("narrow_compare_"):
                reference = trial / (name + "_reference.hlsl")
                condition = "uint(p.x)!=0" if name.endswith("pair") else ".5<f16tof32(f32tof16(p.x))"
                reference.write_text("uint4 main(float4 p:SV_Position):SV_Target{"
                                     f"uint value=({condition})?23:11;return value.xxxx;" + "}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("half_convert_"):
                _, _, _, mode, literal = name.split("_")
                expression = f"asuint(f16tof32(f32tof16(asfloat({literal}u))))"
                result = expression + ".xxxx" if mode in ("low", "move") else f"uint4({expression},asuint(2.5),f32tof16(asfloat({literal}u))|(f32tof16(2.5)<<16),asuint(2.5))"
                reference = trial / (name + "_reference.hlsl")
                reference.write_text(f"uint4 main(float4 p:SV_Position):SV_Target{{return {result};}}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("loop_uniform_safe_"):
                reference = trial / (name + "_reference.hlsl")
                reference.write_text("uint4 main(float4 p:SV_Position):SV_Target{return uint4(12,12,12,12);}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("unskipped_chain_"):
                mode = "_".join(name.split("_")[3:])
                first = "false" if mode == "first_empty" else "(uint(p.x)&4)!=0"
                second = "false" if mode == "second_empty" else "(uint(p.y)&1)!=0"
                reference = trial / (name + "_reference.hlsl")
                reference.write_text("uint4 main(float4 p:SV_Position):SV_Target{"
                                     f"uint value=({first})?(({second})?31:23):11;return value.xxxx;" + "}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("terminal_export_"):
                _, _, target_text, _, expanded, mode = name.split("_")
                targets = int(target_text)
                condition = {"full": "true", "odd": "true" if expanded == "1" else "(uint(p.x)&1)!=0", "empty": "false"}[mode]
                fields = ";".join(f"uint4 c{k}:SV_Target{k}" for k in range(targets))
                stores = "".join(f"o.c{k}=uint4({value},{value},{value},{value});" for k, value in enumerate((23, 31, 47)[:targets]))
                reference = trial / (name + "_reference.hlsl")
                reference.write_text(f"struct Out{{{fields};}};Out main(float4 p:SV_Position){{"
                                     f"if(!({condition}))discard;Out o;{stores}return o;" + "}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("masked_cbv_nested_live_"):
                reference = trial / (name + "_reference.hlsl")
                condition = "false" if name.endswith("_1") else "(uint(p.x)&3)==1"
                reference.write_text("cbuffer Constants:register(b5,space1){uint4 data;}"
                                     "uint4 main(float4 p:SV_Position):SV_Target{uint value=11;"
                                     f"if({condition}){{if((uint(p.y)&1)==data.x)discard;value=31;}}"
                                     "return value.xxxx;}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("shared_backup_"):
                reference = trial / (name + "_reference.hlsl")
                value = "11u" if name.endswith("_1") else "selected?((uint(p.x)&4)?23:11):((uint(p.y)&1)?31:11)"
                reference.write_text("cbuffer Choice:register(b500){uint selected;}"
                                     f"uint4 main(float4 p:SV_Position):SV_Target{{uint value={value};return value.xxxx;}}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith(("uniform_buffer_", "uniform_cbv_")):
                reference = trial / (name + "_reference.hlsl")
                mode = name.rsplit("_", 1)[1]
                condition = {"full": "true", "odd": "(uint(p.x)&4)!=0", "empty": "false"}[mode]
                declaration = "cbuffer C:register(b5,space1){uint4 data;}" if name.startswith("uniform_cbv_") else "ByteAddressBuffer data:register(t3,space2);"
                load = "data.z" if name.startswith("uniform_cbv_") else "data.Load(8)"
                reference.write_text(declaration +
                                     "uint4 main(float4 p:SV_Position):SV_Target{"
                                     f"uint value={condition}?{load}:11;return value.xxxx;" + "}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("selected_first_lane_"):
                reference = trial / (name + "_reference.hlsl")
                reference.write_text("cbuffer C:register(b500){uint selected;} uint4 main():SV_Target{return selected.xxxx;}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("relative_vote_"):
                other = 1 if name.endswith("_1") else 2
                reference = trial / (name + "_reference.hlsl")
                reference.write_text("cbuffer C:register(b500){uint selected;} uint4 main():SV_Target{"
                                     f"return selected!=0 && selected!={other}?7u:11u;" + "}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("quad_sign_"):
                bits = QUAD_SIGN_INPUTS[int(name.rsplit("_", 1)[1])]
                reference = trial / (name + "_reference.hlsl")
                discard = "if(!(uint(p.x)&1))discard;" if "survivors" in name else ""
                reference.write_text("cbuffer C:register(b500){uint selected;} uint4 main(float4 p:SV_Position):SV_Target{"
                                     f"uint bits={bits}u;float v=asfloat((bits&0x7fffffffu)<0x00800000u?bits&0x80000000u:bits);"
                                     "float row=v+QuadReadAcrossX(v);float sum=row+QuadReadAcrossY(row);"
                                     "bool anySet=WaveActiveAnyTrue((uint(p.x)&selected&1)!=0);" + discard + "return (anySet?v:sum)>0?23u:11u;}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", "-Gis", "-denorm", "ftz", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("same_first_lane_"):
                reference = trial / (name + "_reference.hlsl")
                reference.write_text("cbuffer C:register(b500){uint selected;} uint4 main(float4 p:SV_Position):SV_Target{"
                                     "uint x=uint(p.x);return uint4(0,(x&selected&1)?23:11,x,0);}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("uniform_subset_kill_low_"):
                reference = trial / (name + "_reference.hlsl")
                reference.write_text("cbuffer C:register(b500){uint keep;} uint4 main(float4 p:SV_Position):SV_Target{"
                                     "bool selected=(uint(p.x)&1)!=0;if(selected&&!keep)discard;return selected?23u:11u;}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("vector_limits_"):
                op = name.split("_")[-1]
                value = {"max": "max(a,b)", "mulhi": "uint((int64_t(asint(a))*int64_t(asint(b)))>>32)",
                         "median": "max(min(a,b),min(max(a,b),c))"}[op]
                reference = trial / (name + "_reference.hlsl")
                reference.write_text("uint4 main(float4 p:SV_Position):SV_Target{uint a=0x80000000|uint(p.x),"
                                     "b=0x40000003,c=0xfffffffe;" + f"uint v={value};return v.xxxx;" + "}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("scalar_limits_"):
                _, _, op, limit_text = name.split("_")
                limit = int(limit_text)
                signed = op.startswith("i")
                compare = "<" if op.endswith("min") else ">"
                left, right = ("asint(selected)", f"asint({limit}u)") if signed else ("selected", f"{limit}u")
                reference = trial / (name + "_reference.hlsl")
                reference.write_text("cbuffer Choice:register(b500){uint selected;}"
                                     f"uint4 main():SV_Target{{bool pick={left}{compare}{right};"
                                     f"return uint4(pick?selected:{limit}u,pick?23:11,selected,{limit}u);}}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("sample_uniform_"):
                reference = trial / (name + "_reference.hlsl")
                mode = name.rsplit("_", 1)[1]
                condition = {"full": "true", "odd": "(uint(p.x)&4)!=0", "empty": "false"}[mode]
                reference.write_text("Texture2D<float> image:register(t0,space1);SamplerState sampler0:register(s0);"
                                     "uint4 main(float4 p:SV_Position):SV_Target{"
                                     f"uint value={condition}?asuint(image.SampleLevel(sampler0,float2(.375f,.5f),0)):11;"
                                     "return value.xxxx;}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith(("crossing_selection_", "crossing_nested_")):
                reference = trial / (name + "_reference.hlsl")
                value = "selected?11:12" if name.endswith("_1") else "selected?((uint(p.x)&4)?24:11):12"
                if name.startswith("crossing_nested_"):
                    value = "(uint(p.x)&2)?((uint(p.x)&1)?23:selected?((uint(p.y)&1)?31:47):11):11"
                reference.write_text("cbuffer Choice:register(b500){uint selected;}"
                                     f"uint4 main(float4 p:SV_Position):SV_Target{{uint value={value};return value.xxxx;}}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("relative_join_"):
                reference = trial / (name + "_reference.hlsl")
                condition = "false" if name.endswith("_1") else "selected && (uint(p.x)&4)"
                reference.write_text("cbuffer Choice:register(b500){uint selected;}"
                                     f"uint4 main(float4 p:SV_Position):SV_Target{{uint value={condition}?23:11;return value.xxxx;}}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("masked_cbv_covered_"):
                reference = trial / (name + "_reference.hlsl")
                condition = "false" if name.endswith("empty") else "(x&3)==1 && (y&1)==data.x"
                prior = "if((y&3)==3)discard;" if name.endswith("twice") else ""
                value = 31 if name.endswith("twice") else 23
                reference.write_text("cbuffer Constants:register(b5,space1){uint4 data;}"
                                     "uint4 main(float4 p:SV_Position):SV_Target{uint x=uint(p.x),y=uint(p.y);"
                                     + prior + f"if({condition})discard;return uint4({value},{value},{value},{value});" + "}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("complement_kill_"):
                reference = trial / (name + "_reference.hlsl")
                reference.write_text("uint4 main(float4 p:SV_Position):SV_Target {uint x=uint(p.x);"
                                     + ("discard;" if name.endswith("_1") else "if(!(x&1))discard;")
                                     + "return uint4(23,23,23,23);}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith(("aliased_saveexec_", "narrow_restore_")):
                reference = trial / (name + "_reference.hlsl")
                reference.write_text("uint4 main(float4 p:SV_Position):SV_Target {uint x=uint(p.x);"
                                     + ("uint value=11;" if name.endswith("_1") else "uint value=(x&1)?23:11;")
                                     + "return value.xxxx;}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("sample_descriptor_retirement_"):
                reference = trial / (name + "_reference.hlsl")
                reference.write_text("Texture2D<float> tex:register(t0,space1);SamplerState s:register(s0);"
                                     "uint4 main(float4 p:SV_Position):SV_Target{uint t=uint(p.x)&7;"
                                     "uint v=asuint(tex.SampleLevel(s,float2(.375,.5),0));return uint4(v,t,v,t);}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith(("retiring_loop_", "sample_retiring_loop_")):
                limit = int(name.rsplit("_", 1)[1])
                threshold = {1: "1u", 8: "(uint(p.x)&7u)+1u"}.get(limit, "uint(p.x)&7u")
                reference = trial / (name + "_reference.hlsl")
                sampled = name.startswith("sample_")
                declaration = "Texture2D<float> tex:register(t0,space1);SamplerState s:register(s0);" if sampled else ""
                value_type = "float" if sampled else "uint"
                increment = "tex.SampleLevel(s,float2(.375,.5),0)" if sampled else "1u"
                reference.write_text(declaration + "uint4 main(float4 p:SV_Position):SV_Target{uint flag=~0u;"
                                     f"{value_type} prior=0,next=0;for(uint i=1;i<={limit};++i){{next=prior+{increment};"
                                     f"if(i==({threshold})){{flag=i;break;}}prior=next;}}"
                                     "return uint4(asuint(prior),asuint(next),flag,asuint(prior));}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("remaining_mask_"):
                reference = trial / (name + "_reference.hlsl")
                if name.startswith("remaining_mask_srv_"):
                    reference.write_text("Buffer<float4> data:register(t3,space2);"
                                         "uint4 main(float4 p:SV_Position):SV_Target {return uint(data[uint(p.x)&1].x);}")
                else:
                    reference.write_text("uint4 main(float4 p:SV_Position):SV_Target {"
                                         + ("return uint4(0,0,0,0);}" if name.endswith("_1") else "uint x=uint(p.x);return x.xxxx;}"))
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("raster_pack_") or name == "wave32_scalar_hi":
                reference = trial / (name + "_reference.hlsl")
                if name == "wave32_scalar_hi":
                    reference.write_text("cbuffer Input:register(b500){uint selected;}"
                                         "uint4 main():SV_Target {uint n=(selected+31)&31;"
                                         "uint mask=n?((1u<<n)-1):0;uint high=selected+63;"
                                         "return uint4(mask,high,mask,high);}")
                else:
                    mode = int(name.rsplit("_", 1)[-1])
                    value = ("p.x", "p.x*32", "-p.x", "asfloat(0x7fc12345)")[mode]
                    reference.write_text("uint4 main(float4 p:SV_Position):SV_Target {"
                                         f"float value={value};uint byteValue=isnan(value)?0:uint(clamp(round(value),0,255));"
                                         "uint shift=8*(uint(p.x)&3);uint word=(0xdeadbeef&~(255u<<shift))|(byteValue<<shift);"
                                         "return word.xxxx;}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("masked_scalar_"):
                _, _, _, rounds, _, empty = name.split("_")
                reference = trial / (name + "_reference.hlsl")
                reference.write_text("uint4 main(float4 p:SV_Position):SV_Target {uint x=uint(p.x);"
                                     f"uint value=11+({'false' if int(empty) else '(x&1)!=0'}?{rounds}*x:0);"
                                     "return value.xxxx;}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("nested_counted_"):
                _, _, _, empty, outer, inner = name.split("_")
                reference = trial / (name + "_reference.hlsl")
                reference.write_text("uint4 main(float4 p:SV_Position):SV_Target {uint x=uint(p.x);"
                                     f"uint value=11+({'false' if int(empty) else '(x&1)!=0'}?{outer}*{inner}*x:0);"
                                     "return value.xxxx;}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("shrinking_loop_"):
                reference = trial / (name + "_reference.hlsl")
                limit = name.rsplit("_", 1)[-1]
                reference.write_text("uint4 main(float4 p:SV_Position):SV_Target {uint x=uint(p.x);"
                                     f"uint n=x&{limit};" + ("n-=uint(n>=2);" if "_branch_" in name else "")
                                     + "uint value=x*n;return value.xxxx;}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("mask_difference_"):
                reference = trial / (name + "_reference.hlsl")
                reference.write_text("uint4 main(float4 p:SV_Position):SV_Target {uint x=uint(p.x);"
                                     + ("uint value=11;" if name.endswith("_1") else "uint value=((x&5)==5)?23:11;")
                                     + "return value.xxxx;}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("loop_complement_"):
                reference = trial / (name + "_reference.hlsl")
                reference.write_text("uint4 main(float4 p:SV_Position):SV_Target{uint x=uint(p.x);"
                                     "uint value=3*((x&1)?x:23);return value.xxxx;}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("rotated_copy_"):
                rounds = int(name.rsplit("_", 1)[1])
                reference = trial / (name + "_reference.hlsl")
                reference.write_text("uint4 main(float4 p:SV_Position):SV_Target{uint x=uint(p.x);"
                                     f"return uint4(7+{rounds}*x,7+{rounds-1}*x,7+{rounds}*x,{rounds});" + "}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("predicate_loop_"):
                update = name.endswith("_1")
                reference = trial / (name + "_reference.hlsl")
                factor = "((x&1)?1:2)" if update else "((x&1)?3:0)"
                reference.write_text("uint4 main(float4 p:SV_Position):SV_Target {uint x=uint(p.x);"
                                     f"uint value=x*{factor};return value.xxxx;" + "}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("unskipped_counter_"):
                condition = "false" if name.endswith("_1") else "(uint(p.x)&1)!=0"
                reference = trial / (name + "_reference.hlsl")
                reference.write_text(f"uint4 main(float4 p:SV_Position):SV_Target {{uint v={condition}?23:11;"
                                     "return uint4(v,2,v,2);}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("selected_counted_"):
                _, _, narrow, empty, rounds = name.split("_")
                reference = trial / (name + "_reference.hlsl")
                reference.write_text("uint4 main(float4 p:SV_Position):SV_Target {uint x=uint(p.x);"
                                     f"uint value=11+({'false' if int(empty) else '(x&1)!=0'}?{rounds}*x:0);"
                                     "return value.xxxx;}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("uav_wide_"):
                _, _, _, mode, _ = name.split("_")
                condition = {"full": "true", "mask": "(x&1)!=0", "empty": "false"}[mode]
                reference = trial / (name + "_reference.hlsl")
                reference.write_text("RWTexture2D<uint64_t> image:register(u0,space1);"
                                     "uint main(float4 p:SV_Position):SV_Target{uint x=uint(p.x),y=uint(p.y);"
                                     "uint64_t value=(uint64_t(x&3)<<32)|uint64_t(x-8u);"
                                     f"if({condition})InterlockedMax(image[uint2(x,y)],value);return asuint(p.x);" + "}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("uav_extremum_"):
                _, _, op, dim, _, mode, _ = name.split("_")
                reference = trial / (name + "_reference.hlsl")
                texture_type = "RWTexture3D<uint>" if dim == "2" else "RWTexture2D<uint>"
                coordinate_type = "uint3" if dim == "2" else "uint2"
                coordinates = "x,y,x&1u" if dim == "2" else "x,y"
                condition = {"full": "true", "mask": "(x&1)!=0", "empty": "false"}[mode]
                operation = "min" if op.endswith("min") else "max"
                desired = "old|(x-8u)" if op == "or" else f"asuint({operation}(asint(old),int(x)-8))" if op.startswith("s") else f"{operation}(old,x-8u)"
                reference.write_text(f"{texture_type} image:register(u0,space1);"
                                     "uint main(float4 p:SV_Position):SV_Target{uint x=uint(p.x),y=uint(p.y);"
                                     f"{coordinate_type} at={coordinate_type}({coordinates});"
                                     f"if({condition}){{uint old=image[at];[allow_uav_condition]while(true){{"
                                     f"uint seen;uint desired={desired};InterlockedCompareExchange(image[at],old,desired,seen);"
                                     "if(seen==old)break;old=seen;}}return asuint(p.x);}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("uav_atomic_"):
                reference = trial / (name + "_reference.hlsl")
                condition = ("true" if "_full_" in name else "(uint(p.x)&1)!=0" if "_mask_" in name or "_primitive_" in name
                             else "(uint(p.x)&5)==5" if "_bounded_" in name else "false")
                reference.write_text("RWTexture2D<uint> image:register(u0,space1);"
                                     "uint main(float4 p:SV_Position):SV_Target {"
                                     f"if({condition}){{uint old;InterlockedMin(image[uint2(p.xy)],uint(p.x)+9,old);}}"
                                     "return asuint(p.x);}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith(("shared_restore_", "guarded_join")):
                reference = trial / (name + "_reference.hlsl")
                selection = "(x&4)" if name.startswith(("shared_restore_wide_", "guarded_join")) else "(x&4)&&!(x&1)"
                empty = name.endswith("_1") or name == "guarded_join_skip"
                reference.write_text("uint4 main(float4 p:SV_Position):SV_Target { uint x=uint(p.x);"
                                     + ("uint value=11;" if empty else f"uint value=({selection})?23:11;")
                                     + "return value.xxxx; }")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith(("forward_mask_", "uniform_chain_", "mask_join_")):
                reference = trial / (name + "_reference.hlsl")
                empty = name.endswith("_1")
                uniform = name.startswith("uniform_chain_")
                selection = "(x&4)&&(x&1)" if name.startswith("uniform_chain_nested_") else "(x&4)"
                joined = name.startswith("mask_join_")
                if joined:
                    selection = "(x&4)" if name.startswith("mask_join_quad_") else "(x&4)&&!(x&1)"
                reference.write_text(("cbuffer Input:register(b500){uint flag;}" if uniform else "")
                                     + "uint4 main(float4 p:SV_Position):SV_Target { uint x=uint(p.x);"
                                     + ("uint value=11;" if empty else f"uint value=({selection})?24:11;" if joined
                                        else f"uint value=({selection})&&flag?23:11;" if uniform
                                        else "uint value=(x&4)?((x&1)?12:24):11;")
                                     + "return value.xxxx; }")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            quad_cases = {name: (lane, empty) for name, lane, _, empty in GUARDED_QUADS}
            combined_cases = {name: (first, second, op, empty, firstlane)
                              for name, first, second, op, _, empty, firstlane in COMBINED_VCCS}
            if name in quad_cases or name in combined_cases:
                reference = trial / (name + "_reference.hlsl")
                reference.write_text(guarded_quad_reference(*quad_cases[name]) if name in quad_cases
                                     else combined_vcc_reference(*combined_cases[name]))
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith("heap_texel_vertex"):
                reference = trial / (name + "_reference.hlsl")
                reference.write_text(vertex_texel_reference(name))
                subprocess.run([args.dxv.with_name("dxc"), "-T", "vs_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name.startswith(("quad_range_", "counted_", "sample_counted_", "mask_select_", "unskipped_mask_", "guarded_vcc_", "guarded_cmpk", "sample_heap_sampler_nested", "sample_nested_lod")) or name in ("swizzle_selected", "interleaved", "raw_rgb10a2", "raw_unorm8", "raw_unorm16", "raw_snorm16"):
                reference = trial / (name + ".hlsl")
                compiled = "swizzle_reference" if name == "swizzle_selected" else name + "_reference"
                subprocess.run([args.emitter, source, "--hlsl-out", reference], check=True)
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (compiled + ".cso")], check=True)
            if name.startswith("conditional_word_"):
                fallback = "(lo.x & 0x100000u)" if name.endswith("_both") else "11u"
                valid = "pick && !(pick & 2u)" if name.endswith("_masked") else "pick"
                reference = trial / (name + "_reference.hlsl")
                reference.write_text("cbuffer Data: register(b5, space1){uint4 lo; uint4 hi;};"
                                     "cbuffer Choice: register(b500){uint pick;};"
                                     f"uint4 main():SV_Target{{return ({valid}) ? (hi.x & 0x100000u) : {fallback};}}")
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (name + "_reference.cso")], check=True)
            if name == "conditional_load" or name.startswith("conditional_word_"):
                # The bound CBV is valid on both draws. Check the IR as well so a
                # speculative read followed by a select cannot pass the test.
                listing = subprocess.check_output([args.dxv.with_name("dxc"), "-dumpbin", unsigned], text=True)
                branch = re.search(r"br i1 [^,]+, label %(\d+), label %(\d+)", listing)
                guarded = re.search(r"; <label>:(\d+)[^\n]*\n([^;]*?cbufferLoadLegacy[^\n]*i32 1\))", listing)
                reads = re.findall(r"call [^\n]*cbufferLoadLegacy[^\n]*i32 1\)", listing)
                if not branch or not guarded or guarded[1] != branch[1] or len(reads) != 1:
                    raise ValueError("conditional CBV load must execute only on the fallthrough arm")
        if layout == "geometry":
            geometry = trial / "triangle.hlsl"
            geometry.write_text("""cbuffer Transform : register(b6, space2) { float2 offset; };
cbuffer Scale : register(b502, space1) { float scale; };
struct Vertex { float4 p : SV_Position; };
[maxvertexcount(3)]
void main(triangle Vertex input[3], inout TriangleStream<Vertex> stream) {
    [unroll] for (uint k = 0; k < 3; k++) {
        Vertex v = input[k];
        v.p.xy = v.p.xy * scale + offset;
        stream.Append(v);
    }
    stream.RestartStrip();
}
""")
            subprocess.run([args.dxv.with_name("dxc"), "-T", "gs_6_6", geometry,
                            "-Fo", trial / "reference_geometry.cso"], check=True)
        if layout == "ordinary":
            reference = trial / "quad_range_reference.hlsl"
            reference.write_text("""uint4 main(float4 p : SV_Position) : SV_Target {
    uint word = (16 * uint(p.y) + uint(p.x)) * 0x9e3779b1u;
    uint x = QuadReadAcrossX(word), y = QuadReadAcrossY(word), xy = QuadReadAcrossDiagonal(word);
    return uint4(min(min(word, x), min(y, xy)), max(max(word, x), max(y, xy)), word | x | y | xy, word);
}
""")
            subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference,
                            "-Fo", trial / "quad_range_reference.cso"], check=True)
            vertex = trial / "clipping.hlsl"
            vertex.write_text("""struct Out { float4 pos : SV_Position; float clip : SV_ClipDistance; };
Out main(uint id : SV_VertexID) {
    Out v;
    v.pos = float4(id == 1 ? 3 : -1, id == 2 ? -3 : 1, 0, 1);
    v.clip = v.pos.x;
    return v;
}
""")
            subprocess.run([args.dxv.with_name("dxc"), "-T", "vs_6_6", "-E", "main", vertex,
                            "-Fo", trial / "clipping_vertex.cso"], check=True)
            vertex.write_text("""struct Out { float4 pos : SV_Position; nointerpolation uint value : TEXCOORD0; };
Out main(uint id : SV_VertexID) {
    Out v;
    v.pos = float4(id == 1 ? 3 : -1, id == 2 ? -3 : 1, 0, 1);
    v.value = 0x3400 + id;
    return v;
}
""")
            subprocess.run([args.dxv.with_name("dxc"), "-T", "vs_6_6", "-E", "main", vertex,
                            "-Fo", trial / "flat_vertex.cso"], check=True)
        guest = ROOT / "tools/reference/straight-pixel-quads/main.cpp"
        _, status, fields = run_gpu_guest(guest, "direct-raster.exe", trial, work, args.proton,
                                          args.prefix, args.provider, args.compiler_dir)
        if status or fields.get("adapter") != args.adapter.lower():
            raise RuntimeError(f"draw failed on {args.adapter}: {status} {fields}")
        if layout == "geometry":
            for suffix in ("_full.bin", "_clipped.bin"):
                pixels = (trial / ("triangle_geometry" + suffix)).read_bytes()
                rooted = (trial / ("rooted_geometry" + suffix)).read_bytes()
                reference = (trial / ("reference_geometry" + suffix)).read_bytes()
                colors = list(struct.iter_unpack("<4I", pixels))
                if (pixels != reference or rooted != reference or len(colors) != 256 or colors[5 * 16 + 4] == (17, 29, 43, 71)
                        or colors[10 * 16 + 10] != (17, 29, 43, 71)):
                    raise ValueError(f"geometry{suffix} emitted triangle differs from the DXC reference")
                words += (len(pixels) + len(rooted)) // 4
            return words, max_error, depth_pixels, stencil_export
        if layout == "depth":
            stencil_export = {"0": False, "1": True}[fields["stencil_export"]]
            depth_cases = ["early", "late", "keep", "depth_export", "depth_le", "depth_ge", "depth_position"]
            if stencil_export:
                depth_cases.append("depth_stencil")
            for name in depth_cases:
                for clipped in (False, True):
                    path = trial / (name + ("_clipped.bin" if clipped else "_full.bin"))
                    data = path.read_bytes()
                    if len(data) != 16 * 16 * 5:
                        raise ValueError(f"{path.name} has {len(data)} bytes")
                    depth_pixels += 16 * 16
                    if name in ("depth_le", "depth_ge", "depth_position"):
                        reference = trial / (name + "_reference" + ("_clipped.bin" if clipped else "_full.bin"))
                        if reference.read_bytes() != data:
                            raise ValueError(f"{path.name} differs from DXC depth/stencil readback")
                    for i in range(16 * 16):
                        x, y = i % 16, i // 16
                        written = name != "late" and (not clipped or (3 <= x < 11 and 3 <= y < 11))
                        depth = {"depth_export": 0.125, "depth_le": 0.125, "depth_ge": 0.625, "depth_position": 0.625, "depth_stencil": 0.125}.get(name, 0.25)
                        depth_stencil = (depth, 29 if name == "depth_stencil" else 7)
                        expected = depth_stencil if written else (0.75, 3)
                        actual = (struct.unpack_from("<f", data, 4 * i)[0], data[16 * 16 * 4 + i])
                        if actual != expected:
                            raise ValueError(f"{path.name} pixel {(x, y)}: {actual} != {expected}")
            return words, max_error, depth_pixels, stencil_export
        if layout == "sampler_heap":
            for clipped in (False, True):
                suffix = "_clipped.bin" if clipped else "_full.bin"
                for name in ("sample_heap_sampler", "sample_heap_sampler_counter_0", "sample_heap_sampler_counter_1",
                             "sample_dynamic_sampler", "sample_branch_sampler", "sample_root_sampler",
                             "sample_heap_sampler_nested", "sample_heap_sampler_nested_load", "sample_heap_sampler_nested_grad"):
                    actual = [r[0] for r in struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes())]
                    sampled = 0x40000000 if clipped else 0x3fc00000
                    expected = [(sampled if not name.startswith("sample_heap_sampler_nested") or x & 4 and y & 1 else 11)
                                if not clipped or 3 <= x < 11 and 3 <= y < 11 else 17
                                for y in range(16) for x in range(16)]
                    if name.startswith("sample_heap_sampler_nested"):
                        reference = [r[0] for r in struct.iter_unpack("<4I", (trial / (name + "_reference" + suffix)).read_bytes())]
                        if actual != reference:
                            raise ValueError(f"{name}{suffix} heap sampler differs from DXC")
                    if actual != expected:
                        raise ValueError(f"{name}{suffix} heap sampler differs from CPU")
                    words += len(actual)
            return words, max_error, depth_pixels, stencil_export
        if layout == "sampling":
            for name, narrow, mode, nsa in ARRAY_COMPARISONS:
                for clipped in (False, True):
                    suffix = "_clipped.bin" if clipped else "_full.bin"
                    actual = [r[0] for r in struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes())]
                    reference = [r[0] for r in struct.iter_unpack("<4I", (trial / (name + "_reference" + suffix)).read_bytes())]
                    sampled = 0x3f400000 if clipped else 0x3f800000
                    expected = [(sampled if mode == "full" or mode == "odd" and x & 1 else 7)
                                if not clipped or 3 <= x < 11 and 3 <= y < 11 else 17
                                for y in range(16) for x in range(16)]
                    if actual != reference or actual != expected:
                        raise ValueError(f"{name}{suffix} array depth comparison differs from CPU or DXC")
                    words += 2 * len(actual)
            for name, dim, _, mode, heap in DIMENSIONAL_LOADS:
                for clipped in (False, True):
                    suffix = "_clipped.bin" if clipped else "_full.bin"
                    actual = (trial / (name + suffix)).read_bytes()
                    reference = (trial / (name + "_reference" + suffix)).read_bytes()
                    expected = []
                    for y in range(16):
                        for x in range(16):
                            loaded = 1 if heap and clipped else 2 * (x & 1) + (2 * (y & 1) + 8 * ((x >> 1) & 1) if dim == 2 else 0)
                            number = struct.unpack("<I", struct.pack("<f", loaded))[0] if mode == "full" or mode == "odd" and x & 1 else 11
                            expected.append((number,) * 4 if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71))
                    if actual != reference or list(struct.iter_unpack("<4I", actual)) != expected:
                        raise ValueError(f"{name}{suffix} dimensional load differs from CPU or DXC")
                    words += 2 * len(actual) // 4
        for name, kind, _, mode in LANE_WATERFALLS:
            if layout != ("sampling" if kind in ("sample", "heap", "implicit", "heapimplicit") else "ordinary"):
                continue
            for clipped in (False, True):
                suffix = "_clipped.bin" if clipped else "_full.bin"
                actual = (trial / (name + suffix)).read_bytes()
                reference = (trial / (name + "_reference" + suffix)).read_bytes()
                expected = []
                for y in range(16):
                    for x in range(16):
                        index = x & (1 if kind in ("heap", "heapimplicit") else 3)
                        number = (0x3f800000 if index == 0 else 0x3fc00000) if kind == "heap" else 12 + index if kind == "cbv" else (0x3f800000, 0x3fc00000, 0x40200000, 0x40400000)[index] if kind == "sample" else 1 if kind == "reset" else 11 + 7 * index
                        if kind in ("implicit", "heapimplicit"):
                            number = 0x3f800000 if kind == "heapimplicit" and index == 0 else 0x41100000
                        selected = mode == "full" or mode == "odd" and x & 1
                        if mode == "joined":
                            selected = ((y if clipped else x) & 4) and (y & 1)
                        number = number if selected else 11
                        if kind == "heapimplicit" and mode == "full" and not y & 1:
                            number = 11
                        expected.append((number,) * 4 if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71))
                if actual != reference or list(struct.iter_unpack("<4I", actual)) != expected:
                    raise ValueError(f"{name}{suffix} independent waterfall differs from CPU or DXC")
                words += 2 * len(actual) // 4
        if layout == "sampling":
            for clipped in (False, True):
                words += check_retiring_loops(trial, clipped, sampled=True)
                for narrow in (0, 1):
                    name = f"sample_descriptor_retirement_{narrow}"
                    suffix = "_clipped.bin" if clipped else "_full.bin"
                    actual = (trial / (name + suffix)).read_bytes()
                    reference = (trial / (name + "_reference" + suffix)).read_bytes()
                    if actual != reference:
                        raise ValueError(f"{name}{suffix} differs from the DXC texture sample and trip index")
                    words += len(actual) // 4
            for looped in (False, True):
                name = f"sample_private_layout_{int(looped)}"
                for clipped in (False, True):
                    suffix = "_clipped.bin" if clipped else "_full.bin"
                    actual = (trial / (name + suffix)).read_bytes()
                    reference = (trial / (name + "_reference" + suffix)).read_bytes()
                    second = (0x40000000 if clipped else 11) + 3 * int(looped)
                    expected = [(0x3fc00000, second) * 2
                                if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                                for y in range(16) for x in range(16)]
                    if actual != reference or list(struct.iter_unpack("<4I", actual)) != expected:
                        raise ValueError(f"{name}{suffix} relocated sampler differs from CPU or DXC")
                    words += 2 * len(actual) // 4
            for name, dim, _, mode in DIMENSIONAL_SAMPLES:
                for clipped in (False, True):
                    suffix = "_clipped.bin" if clipped else "_full.bin"
                    actual = (trial / (name + suffix)).read_bytes()
                    reference = (trial / (name + "_reference" + suffix)).read_bytes()
                    expected = [((0x3f000000 if dim == 0 else 0x41180000) if mode == "full" or mode == "odd" and x & 1 else 11,) * 4
                                if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                                for y in range(16) for x in range(16)]
                    if actual != reference or list(struct.iter_unpack("<4I", actual)) != expected:
                        raise ValueError(f"{name}{suffix} dimensional sample differs from CPU or DXC")
                    words += 2 * len(actual) // 4
        if sampling:
            for clipped in (False, True):
                suffix = "_clipped.bin" if clipped else "_full.bin"
                for name, _, mode, _ in UNIFORM_SAMPLES:
                    actual = (trial / (name + suffix)).read_bytes()
                    reference = (trial / (name + "_reference" + suffix)).read_bytes()
                    expected = [((0x3fc00000 if mode == "full" or mode == "odd" and x & 4 else 11),) * 4
                                if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                                for y in range(16) for x in range(16)]
                    if actual != reference or list(struct.iter_unpack("<4I", actual)) != expected:
                        raise ValueError(f"{name}{suffix} uniform sample differs from CPU or DXC")
                    words += 2 * len(actual) // 4
                levels = [p[:2] for p in struct.iter_unpack("<4I", (trial / ("sample_lod" + suffix)).read_bytes())]
                expected_levels = [(0, 0xbf800000) if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29)
                                   for y in range(16) for x in range(16)]
                if levels != expected_levels:
                    raise ValueError(f"sample_lod{suffix} clamped and unclamped levels differ from the expected values")
                words += 2 * len(expected_levels)
                gather = (trial / ("sample_gather" + suffix)).read_bytes()
                expected = b"".join(struct.pack("<4f", 2, 4, 2, 0)
                                    if not clipped or 3 <= x < 11 and 3 <= y < 11
                                    else struct.pack("<4I", 17, 29, 43, 71)
                                    for y in range(16) for x in range(16))
                if gather != expected:
                    raise ValueError(f"sample_gather{suffix} texel order mismatch")
                words += len(expected) // 4
                for name in ("sample_guarded_gather", "sample_guarded_gather_empty"):
                    previous = struct.pack("<4I", 7, 11, 13, 17)
                    sampled = struct.pack("<4f", 2, 4, 2, 0)
                    clear = struct.pack("<4I", 17, 29, 43, 71)
                    expected = b"".join((sampled if name == "sample_guarded_gather" and x % 4 == 1 else previous)
                                        if not clipped or 3 <= x < 11 and 3 <= y < 11 else clear
                                        for y in range(16) for x in range(16))
                    if (trial / (name + suffix)).read_bytes() != expected:
                        raise ValueError(f"{name}{suffix} lost selected or unselected gather components")
                    words += len(expected) // 4
                cube = [r for r, _, _, _ in struct.iter_unpack("<4I", (trial / ("sample_cube" + suffix)).read_bytes())]
                expected_cube = [
                    struct.unpack("<I", struct.pack("<f", 10 * (min(x // 2, 5) + 1) + (x & 1) + 2 * (y & 1)))[0]
                    if not clipped or 3 <= x < 11 and 3 <= y < 11 else 17
                    for y in range(16) for x in range(16)
                ]
                if cube != expected_cube:
                    raise ValueError(f"sample_cube{suffix} face or texel mismatch")
                words += len(expected_cube)
                guarded = [r for r, _, _, _ in struct.iter_unpack("<4I", (trial / ("sample_cube_guard" + suffix)).read_bytes())]
                expected_guarded = [value if (index % 16) & 4 or value == 17 else 0x41300000
                                    for index, value in enumerate(expected_cube)]
                if guarded != expected_guarded:
                    raise ValueError(f"sample_cube_guard{suffix} selected or inactive value mismatch")
                words += len(expected_guarded)
                def read_red(name, draw_suffix=suffix):
                    data = (trial / (name + draw_suffix)).read_bytes()
                    return [r[0] for r in struct.iter_unpack("<4I", data)]

                # The bound cube is the same resource as slot one on the full
                # reference draw. Clipping affects only its covered pixels.
                bound = read_red("sample_cube_lod")
                lit = read_red("sample_heap_cube_0_lod_reference", "_full.bin")
                if bound != [v if base != 17 else 17 for v, base in zip(lit, expected_cube)]:
                    raise ValueError(f"sample_cube_lod{suffix} bound cube mip mismatch")
                words += len(bound)
                for narrow in (False, True):
                    name = f"sample_grad_cl_{int(narrow)}"
                    actual = read_red(name)
                    expected = [17 if base == 17 else 0x41100000 if (i // 16) & 14 else 0x3fc00000
                                for i, base in enumerate(expected_cube)]
                    if actual != expected or actual != read_red(name + "_reference"):
                        raise ValueError(f"{name}{suffix} mip differs from CPU or DXC")
                    words += len(actual)
                    for mode in ("0", "1", "lod", "grad", "grad_cl"):
                        name = f"sample_heap_cube_{int(narrow)}_{mode}"
                        actual, reference = read_red(name), read_red(name + "_reference")
                        if actual != reference or len(actual) != len(expected_cube):
                            raise ValueError(f"{name}{suffix} differs from the DXC cube draw")
                        for i, (value, base) in enumerate(zip(actual, expected_cube)):
                            y = i // 16
                            if mode in ("grad_cl", "lod") and not clipped and y & 2:
                                # Linear filtering at mip one crosses the 1x1 face's
                                # edges. DXC checks the blend and each face is 70..75.
                                if value != lit[i] or not 0x428c0000 <= value <= 0x42960000:
                                    raise ValueError(f"{name}{suffix} pixel {i} did not sample mip one")
                                continue
                            if mode in ("grad", "grad_cl") and not clipped and y & 12:
                                # With no clamp, the cube gradient selects a filtered
                                # LOD. Check against both endpoints at the same texel.
                                if not base < value <= lit[i | 32]:
                                    raise ValueError(f"{name}{suffix} pixel {i} outside gradient mip interval")
                                continue
                            expected = 0x3f800000 if clipped and base != 17 else base
                            if mode == "1" and base != 17 and not (i % 16 & 4):
                                expected = 0x41300000
                            if value != expected:
                                raise ValueError(f"{name}{suffix} pixel {i}: {value:#010x} != {expected:#010x}")
                        words += len(actual)
                for name in ("sample_nested_lod",):
                    actual = [r[0] for r in struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes())]
                    sampled = 0x40000000 if clipped and name.startswith("sample_heap_sampler") else 0x3fc00000
                    expected = [(sampled if x & 4 and y & 1 else 11)
                                if not clipped or 3 <= x < 11 and 3 <= y < 11 else 17
                                for y in range(16) for x in range(16)]
                    reference = [r[0] for r in struct.iter_unpack("<4I", (trial / (name + "_reference" + suffix)).read_bytes())]
                    if actual != expected or actual != reference:
                        raise ValueError(f"{name}{suffix} predicated sampler differs from CPU or DXC")
                    words += len(actual)
                for name in ("sample_nested_cmpx", "sample_nested_save", "sample_nested_shared", "sample_nested_grad", "sample_nested_grad_shared", "sample_heap_nested", "sample_heap_nested_load"):
                    actual = [r for r, _, _, _ in struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes())]
                    expected_nested = [((0x3f800000 if name.startswith("sample_heap_nested") and clipped else 0x3fc00000) if x & 4 and y & 1 else 11)
                                       if not clipped or 3 <= x < 11 and 3 <= y < 11 else 17
                                       for y in range(16) for x in range(16)]
                    if actual != expected_nested:
                        raise ValueError(f"{name}{suffix} nested sample or inactive pixel mismatch")
                    words += len(actual)
                for name, dim, mask, mip, _, mode in RESOURCE_INFOS + HEAP_RESOURCE_INFOS:
                    heap_small = name.startswith("sample_heap_resinfo_") and clipped
                    dimensions = [1 if heap_small else 2 >> mip] * 2 + ([2] if dim == 5 else [])
                    fields = [value for k, value in enumerate(dimensions) if mask & (1 << k)] + ([1 if heap_small else 2] if mask & 8 else [])
                    fields += [11] * (4 - len(fields))
                    expected = [tuple(fields) if (mode == "full" or mode == "odd" and x & 1)
                                and (not clipped or 3 <= x < 11 and 3 <= y < 11)
                                else (11,) * 4 if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17,29,43,71)
                                for y in range(16) for x in range(16)]
                    actual = list(struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes()))
                    reference = list(struct.iter_unpack("<4I", (trial / (name + "_reference" + suffix)).read_bytes()))
                    if actual != expected or actual != reference:
                        raise ValueError(f"{name}{suffix} resource query differs from CPU or DXC")
                    words += 4 * len(actual)
                for narrow in (False, True):
                    name = f"sample_descriptor_loop_{int(narrow)}"
                    actual = [r[0] for r in struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes())]
                    expected = [0x40900000 if not clipped or 3 <= x < 11 and 3 <= y < 11 else 17
                                for y in range(16) for x in range(16)]
                    reference = [r[0] for r in struct.iter_unpack("<4I", (trial / (name + "_reference" + suffix)).read_bytes())]
                    if actual != expected or actual != reference:
                        raise ValueError(f"{name}{suffix} descriptor loop differs from CPU or DXC")
                    words += len(actual)
                for name, kind, _, _ in COUNTED_RESOURCE_LOOPS + VCC_RESOURCE_LOOPS:
                    if kind == "cbv":
                        continue
                    actual = [r[0] for r in struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes())]
                    expected = [(0x41100000 if kind.endswith("mix") else 0x40900000)
                                if (not clipped or 3 <= x < 11 and 3 <= y < 11)
                                and (not kind.startswith("survivor_") or x & 1) else 17
                                for y in range(16) for x in range(16)]
                    reference = [r[0] for r in struct.iter_unpack("<4I", (trial / (name + "_reference" + suffix)).read_bytes())]
                    if actual != expected or actual != reference:
                        raise ValueError(f"{name}{suffix} scalar loop sampling differs from CPU or DXC")
                    words += len(actual)
                for name in ("sample_zero", "sample_auto", "sample_conditional", "sample_grad", "sample_grad_half", "sample_array_grad", "sample_array", "sample_else", "sample_compare_zero", "sample_bias", "sample_bias_zero", "sample_heap", "sample_heap_texel", "sample_heap_mip", "sample_offset", "sample_half", "sample_nsa", "sample_heap_sampler",
                             "sample_texel", "sample_texel_mip", "sample_masked", "sample_masked_empty", "sample_masked_texel", "sample_masked_texel_empty", "sample_masked_compare", "sample_masked_compare_empty", "sample_texel_half", "sample_array_texel", "sample_array_texel_mip_half", "sample_dynamic_sampler", "sample_branch_sampler", "sample_root_sampler"):
                    if name in ("sample_heap_sampler", "sample_dynamic_sampler", "sample_branch_sampler", "sample_root_sampler"):
                        continue
                    bits = [r for r, _, _, _ in struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes())]
                    filtered = 0x3f800000 if name == "sample_heap" and clipped else 0x3fc00000
                    if name in ("sample_heap_texel", "sample_heap_mip"):
                        filtered = 0x40000000 if clipped else (0x41000000 if name == "sample_heap_texel" else 0x41900000)
                    if name in ("sample_heap_sampler", "sample_dynamic_sampler", "sample_branch_sampler", "sample_root_sampler") and clipped:
                        filtered = 0x40000000
                    if name in ("sample_conditional", "sample_else") and clipped:
                        filtered = 7
                    if name.startswith("sample_texel"):
                        filtered = 0x40800000
                    if name == "sample_array_texel":
                        filtered = 0x40800000 if clipped else 0x41100000  # 4 or 9
                    if name == "sample_array_texel_mip_half":
                        filtered = 0x41500000 if clipped else 0x41880000  # 13 or 17
                    if name == "sample_offset":
                        filtered = 0x40400000
                    if name == "sample_compare_zero":
                        filtered = 0x3f200000  # Three of the four weighted comparisons pass (0.625).
                    if name in ("sample_array", "sample_array_grad", "sample_grad", "sample_grad_half") and not clipped:
                        filtered = 0x41100000  # The selected array slice or mip contains 9.0.
                    if name == "sample_bias":
                        filtered = 0x41100000  # 9.0 in mip 1
                    columns = [filtered] * 16 if name != "sample_bias_zero" else [0x3f800000] + [0x40400000] * 15
                    if name in ("sample_masked", "sample_masked_empty"):
                        columns = [0x41100000 if name == "sample_masked" and x % 4 == 1 else 7 for x in range(16)]
                    if name in ("sample_masked_compare", "sample_masked_compare_empty"):
                        columns = [(23 if x > 8 else 11) if name == "sample_masked_compare" and x % 4 == 1
                                   else 7 for x in range(16)]
                    if name in ("sample_masked_texel", "sample_masked_texel_empty"):
                        columns = [0x40800000 if name == "sample_masked_texel" and x % 4 == 1 else 1 for x in range(16)]
                    expected = [columns[x] if not clipped or 3 <= x < 11 and 3 <= y < 11 else 17
                                for y in range(16) for x in range(16)]
                    if bits != expected:
                        raise ValueError(f"{name}{suffix} unexpected sampled texture value")
                    words += len(expected)
            return words, max_error, depth_pixels, stencil_export
        for name in (("copy", "inplace", "half_delta", "half_rtz", "half_reset", "half_consumers") if packed else ("copy", "inplace", "interleaved", "interleaved_reference", "fetched", "merged_fetched")):
            for clipped in (False, True):
                path = trial / (name + ("_clipped.bin" if clipped else "_full.bin"))
                data = path.read_bytes()
                if len(data) != 16 * 16 * 16:
                    raise ValueError(f"{path.name} has {len(data)} bytes")
                for y in range(16):
                    for x in range(16):
                        at = (y * 16 + x) * 16
                        actual = data[at:at + 16]
                        if clipped and not (3 <= x < 11 and 3 <= y < 11):
                            expected = struct.pack("<4I", 17, 29, 43, 71)
                            matches = actual == expected
                        elif name == "inplace" and not packed:
                            expected = struct.pack("<4I", 23, 46, 67, 89)
                            matches = actual == expected
                        else:
                            px, py = x + 0.5, y + 0.5
                            u, v = px / 16, 1 - py / 8
                            if packed:
                                high = 1 + (v + 1) * 5 / 1024
                                if name in ("half_delta", "half_rtz", "half_reset", "half_consumers"):
                                    high = 1 - (v + 1) * 4.0078125 / 4
                                halves = struct.pack("<2e", 1 + u, high)
                                lo, hi = struct.unpack("<2H", halves)
                                if name in ("half_rtz", "half_consumers") and abs(struct.unpack_from("<e", halves, 2)[0]) > abs(high):
                                    hi -= 1
                                if name == "half_consumers":
                                    a, b = struct.unpack("<2e", struct.pack("<2H", lo, hi))
                                    expected = struct.pack("<fI2f", px, lo | (hi << 16), a * b, b)
                                    errors = [0.0]
                                    exact = actual == expected
                                elif name in ("copy", "half_delta", "half_rtz", "half_reset"):
                                    expected = struct.pack("<2f2I", px, u, 0xabcd0000 | lo, 0x12340000 | hi)
                                    got_u, = struct.unpack_from("<f", actual, 4)
                                    errors = [abs(got_u - u)]
                                    exact = actual[:4] == expected[:4] and actual[8:] == expected[8:]
                                else:
                                    expected = struct.pack("<4f", px, py, *struct.unpack("<2e", halves))
                                    errors = [0.0]
                                    exact = actual == expected
                            else:
                                expected = struct.pack("<4f", px, py, u, v)
                                got_u, got_v = struct.unpack_from("<2f", actual, 8)
                                errors = [abs(got_u - u), abs(got_v - v)]
                                exact = actual[:8] == expected[:8]
                            max_error = max(max_error, *errors)
                            matches = exact and all(err <= 4e-7 for err in errors)
                        if not matches:
                            raise ValueError(f"{path.name} pixel {(x, y)}: {actual.hex()} != {expected.hex()}")
                        words += 4
        if layout == "ordinary":
            for narrow in (False, True):
                words += check_quad_sum_branch(trial, f"quad_sum_branch_{int(narrow)}")
            for clipped in (False, True):
                suffix = "_clipped.bin" if clipped else "_full.bin"
                for name in ("store_one_vertex", "store_empty_vertex"):
                    observed = (trial / (name + "_uav" + suffix)).read_bytes()
                    expected_uav = [0xa55aaaaa] * 18
                    if name == "store_one_vertex":
                        expected_uav[1] = 14
                    if observed != struct.pack("<18I", *expected_uav):
                        raise ValueError(f"{name}{suffix} wrote unexpected vertex data")
                    color = struct.pack("<4f", 6, 6, 6, 6)
                    clear = struct.pack("<4I", 17, 29, 43, 71)
                    expected_color = b"".join(color if not clipped or 3 <= x < 11 and 3 <= y < 11 else clear
                                              for y in range(16) for x in range(16))
                    if (trial / (name + suffix)).read_bytes() != expected_color:
                        raise ValueError(f"{name}{suffix} failed to restore vertex EXEC")
                    words += len(expected_uav) + len(expected_color) // 4
                colors = (trial / ("atomic_mask" + suffix)).read_bytes()
                expected = [((7,) * 4 if x % 2 == 0 else (11,) * 4)
                            if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                            for y in range(16) for x in range(16)]
                rows = list(struct.unpack("<18I", (trial / ("atomic_mask_uav" + suffix)).read_bytes()))
                expected_rows = [0xa55aaaaa] * 18
                for y in range(16):
                    for x in range(16):
                        if not clipped or 3 <= x < 11 and 3 <= y < 11:
                            if x % 2:
                                expected_rows[y] &= ~(1 << x)
                            else:
                                expected_rows[y] |= 1 << x
                if list(struct.iter_unpack("<4I", colors)) != expected or rows != expected_rows:
                    raise ValueError(f"atomic_mask{suffix} color or UAV mismatch")
                words += len(colors) // 4 + len(rows)
                for name in ("masked_cbv", "masked_cbv_empty"):
                    data = (trial / (name + suffix)).read_bytes()
                    expected = [((0xff0022, 8, 34, 0xacab) if name == "masked_cbv" and x % 4 == 1 else (7, 11, 13, 31))
                                if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                                for y in range(16) for x in range(16)]
                    if list(struct.iter_unpack("<4I", data)) != expected:
                        raise ValueError(f"{name}{suffix} guarded constant-buffer mismatch")
                    words += len(data) // 4
                pixels = list(struct.iter_unpack("<4I", (trial / ("masked_cbv_arms" + suffix)).read_bytes()))
                expected = [((0xff0022, 0x08000000, 34, 0xacab) if x % 4 == 1 else (1, 2, 3, 4))
                            if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                            for y in range(16) for x in range(16)]
                if pixels != expected:
                    raise ValueError(f"masked_cbv_arms{suffix} complementary buffer reads mismatch")
                words += 4 * len(expected)
                for name in ("masked_cbv_kill", "masked_cbv_kill_empty", "masked_cbv_kill_twice"):
                    pixels = list(struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes()))
                    expected = [((31 if name.endswith("twice") else 23),) * 4
                                if (not clipped or 3 <= x < 11 and 3 <= y < 11)
                                and (not name.endswith("twice") or y % 4 != 3)
                                and (name.endswith("empty") or x % 4 != 1 or y % 2 == 0) else (17, 29, 43, 71)
                                for y in range(16) for x in range(16)]
                    if pixels != expected:
                        raise ValueError(f"{name}{suffix} guarded survivor mask mismatch")
                    words += 4 * len(expected)
                for narrow in (False, True):
                    for mode in ("full", "empty", "twice", "join"):
                        name = f"masked_cbv_covered_{int(narrow)}_{mode}"
                        actual = (trial / (name + suffix)).read_bytes()
                        reference = (trial / (name + "_reference" + suffix)).read_bytes()
                        expected = [((31 if mode == "twice" else 23),) * 4
                                    if (not clipped or 3 <= x < 11 and 3 <= y < 11)
                                    and (mode != "twice" or y % 4 != 3)
                                    and (mode == "empty" or x % 4 != 1 or y % 2 == 0) else (17, 29, 43, 71)
                                    for y in range(16) for x in range(16)]
                        if actual != reference or list(struct.iter_unpack("<4I", actual)) != expected:
                            raise ValueError(f"{name}{suffix} covered discard differs from CPU or DXC")
                        words += 2 * len(actual) // 4
                pixels = list(struct.iter_unpack("<IfII", (trial / ("packed_byte" + suffix)).read_bytes()))
                clear = struct.unpack("<IfII", struct.pack("<4I", 17, 29, 43, 71))
                expected = [(x & 11, float(x), x, x << 24)
                            if not clipped or 3 <= x < 11 and 3 <= y < 11 else clear
                            for y in range(16) for x in range(16)]
                if pixels != expected:
                    raise ValueError(f"packed_byte{suffix} selected source byte mismatch")
                words += 4 * len(expected)
                for name in ("guarded_raw", "guarded_scalar_raw", "guarded_scalar_struct"):
                    pixels = list(struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes()))
                    loaded = 0x971413e3 if clipped else 0x7ab1e001
                    if name != "guarded_raw":
                        loaded ^= 0xff00ff00
                    expected = [((loaded if x % 2 else 9),) * 4
                                if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                                for y in range(16) for x in range(16)]
                    if pixels != expected:
                        raise ValueError(f"{name}{suffix} selected buffer read mismatch")
                    words += 4 * len(expected)
                pixels = (trial / ("indexed_cbv" + suffix)).read_bytes()
                expected = bytearray()
                for y in range(16):
                    for x in range(16):
                        pair = (0xacab, 0xbedded) if x % 2 else (4, 0xff0022)
                        if x >= 8:
                            pair = (0x99173a4e, 0) if x >= 12 else (0, 0)
                        value = pair * 2 if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                        expected.extend(struct.pack("<4I", *value))
                if pixels != expected:
                    raise ValueError("per-pixel CBV load across rows differs from its addressed words")
                words += len(pixels) // 4
        if layout == "ordinary":
            for name, narrow, kind in GUARDED_CARRIES:
                for clipped in (False, True):
                    suffix = "_clipped.bin" if clipped else "_full.bin"
                    actual = (trial / (name + suffix)).read_bytes()
                    reference = (trial / (name + "_reference" + suffix)).read_bytes()
                    expected = [((23 if x & 4 else 11),) * 4
                                if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                                for y in range(16) for x in range(16)]
                    if actual != reference or list(struct.iter_unpack("<4I", actual)) != expected:
                        raise ValueError(f"{name}{suffix} guarded carry differs from CPU or DXC")
                    words += 2 * len(actual) // 4
            for narrow in (False, True):
                for empty in (False, True):
                    for family in ("rotated_test", "rotated_test_select", "rotated_test_scratch", "rotated_test_select_scratch", "rotated_test_covered", "rotated_test_driver_off", "rotated_test_driver_on"):
                        name = f"{family}_{int(narrow)}_{int(empty)}"
                        for clipped in (False, True):
                            suffix = "_clipped.bin" if clipped else "_full.bin"
                            actual = (trial / (name + suffix)).read_bytes()
                            reference = (trial / (name + "_reference" + suffix)).read_bytes()
                            expected = [((0 if empty or family == "rotated_test_driver_off" else x*(x&3)),) * 4
                                        if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                                        for y in range(16) for x in range(16)]
                            if actual != reference or list(struct.iter_unpack("<4I", actual)) != expected:
                                raise ValueError(f"{name}{suffix} rotated loop differs from CPU or DXC")
                            words += 2 * len(actual) // 4
            for name, narrow, mode in GUARDED_ROUNDING:
                for clipped in (False, True):
                    suffix = "_clipped.bin" if clipped else "_full.bin"
                    actual = (trial / (name + suffix)).read_bytes()
                    reference = (trial / (name + "_reference" + suffix)).read_bytes()
                    expected = [((0x3f802000 if x & 4 and (x & 1 if mode == "odd" else mode == "quad") else 0x3f800000),) * 4
                                if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                                for y in range(16) for x in range(16)]
                    if actual != reference or list(struct.iter_unpack("<4I", actual)) != expected:
                        raise ValueError(f"{name}{suffix} guarded rounding differs from CPU or DXC")
                    words += 2 * len(actual) // 4
            for family in ("nested_partial", "strongest_definition", "covered_alu", "covered_alu_kill", "crossing_nested"):
                for narrow in (False, True):
                    name = f"{family}_{int(narrow)}"
                    for clipped in (False, True):
                        suffix = "_clipped.bin" if clipped else "_full.bin"
                        actual = (trial / (name + suffix)).read_bytes()
                        reference = (trial / (name + "_reference" + suffix)).read_bytes()
                        expected = []
                        for y in range(16):
                            for x in range(16):
                                selected = bool(x & 4) if family == "nested_partial" else bool(x & 4 and x & 1)
                                number = struct.unpack("<I", struct.pack("<f", x + .5))[0] if selected else 31 if family == "nested_partial" and x & 1 else 11
                                if family.startswith("covered_alu"):
                                    number = 2*x + 1
                                if family == "crossing_nested":
                                    number = (23 if x & 1 else 11 if clipped else 31 if y & 1 else 47) if x & 2 else 11
                                visible = (not clipped or 3 <= x < 11 and 3 <= y < 11) and (family != "covered_alu_kill" or x >= 7)
                                expected.append((number,) * 4 if visible else (17, 29, 43, 71))
                        if actual != reference or list(struct.iter_unpack("<4I", actual)) != expected:
                            raise ValueError(f"{name}{suffix} partial-word definitions differ from CPU or DXC")
                        words += 2 * len(actual) // 4
            for narrow in (False, True):
                for mode in ("quad", "odd", "empty"):
                    for family in ("alias_guard", "alias_first"):
                        name = f"{family}_{int(narrow)}_{mode}"
                        mask = {"quad": 4, "odd": 1, "empty": 0}[mode]
                        for clipped in (False, True):
                            suffix = "_clipped.bin" if clipped else "_full.bin"
                            actual = (trial / (name + suffix)).read_bytes()
                            reference = (trial / (name + "_reference" + suffix)).read_bytes()
                            expected = [((23 if x & mask else 11),) * 4
                                        if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                                        for y in range(16) for x in range(16)]
                            if actual != reference or list(struct.iter_unpack("<4I", actual)) != expected:
                                raise ValueError(f"{name}{suffix} entry alias guard differs from CPU or DXC")
                            words += 2 * len(actual) // 4
            for narrow in (False, True):
                for half in (False, True):
                    name = f"joined_validity_{int(narrow)}_{int(half)}"
                    for clipped in (False, True):
                        suffix = "_clipped.bin" if clipped else "_full.bin"
                        actual = (trial / (name + suffix)).read_bytes()
                        reference = (trial / (name + "_reference" + suffix)).read_bytes()
                        expected = []
                        for y in range(16):
                            for x in range(16):
                                number = struct.unpack("<I", struct.pack("<f", x + .5))[0] if x & (2 if clipped else 1) else 11
                                expected.append((number,) * 4 if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71))
                        if actual != reference or list(struct.iter_unpack("<4I", actual)) != expected:
                            raise ValueError(f"{name}{suffix} joined validity differs from CPU or DXC")
                        words += 2 * len(actual) // 4
            for narrow in (False, True):
                name = f"partial_mask_{int(narrow)}"
                for clipped in (False, True):
                    suffix = "_clipped.bin" if clipped else "_full.bin"
                    actual = (trial / (name + suffix)).read_bytes()
                    reference = (trial / (name + "_reference" + suffix)).read_bytes()
                    expected = []
                    for y in range(16):
                        for x in range(16):
                            number = struct.unpack("<I", struct.pack("<f", x + .5))[0] if x & 4 else 11
                            expected.append((number,) * 4 if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71))
                    if actual != reference or list(struct.iter_unpack("<4I", actual)) != expected:
                        raise ValueError(f"{name}{suffix} low-half restore differs from CPU or DXC")
                    words += 2 * len(actual) // 4
            for narrow, leading in ((False, False), (False, True), (True, False), (True, True)):
                name = f"rotated_mask_{int(narrow)}_{int(leading)}"
                for clipped in (False, True):
                    suffix = "_clipped.bin" if clipped else "_full.bin"
                    actual = (trial / (name + suffix)).read_bytes()
                    reference = (trial / (name + "_reference" + suffix)).read_bytes()
                    expected = [(x * ((x & 3) + 1),) * 4
                                if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                                for y in range(16) for x in range(16)]
                    if actual != reference or list(struct.iter_unpack("<4I", actual)) != expected:
                        raise ValueError(f"{name}{suffix} rotated loop differs from CPU or DXC")
                    words += 2 * len(actual) // 4
            for name, narrow, kind, mode in SDWA_COMPARES:
                for clipped in (False, True):
                    suffix = "_clipped.bin" if clipped else "_full.bin"
                    actual = (trial / (name + suffix)).read_bytes()
                    reference = (trial / (name + "_reference" + suffix)).read_bytes()
                    expected = []
                    for y in range(16):
                        for x in range(16):
                            selected = x % 4 < 2 if kind in ("select", "signed") else x % 4 == 2
                            active = mode == "full" or mode == "odd" and x & 1
                            number = 23 if selected and active else 11
                            expected.append((number,) * 4 if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71))
                    if actual != reference or list(struct.iter_unpack("<4I", actual)) != expected:
                        raise ValueError(f"{name}{suffix} SDWA predicate differs from CPU or DXC")
                    words += 2 * len(actual) // 4
            carry_cases = [(name, bias, mode) for name, _, _, _, bias, mode in CARRY_CHAINS]
            carry_cases.extend((f"carry_chain_1_1_add_{bias}_full_hi", bias, "full") for bias in (0, 24, 56))
            for name, bias, mode in carry_cases:
                for clipped in (False, True):
                    suffix = "_clipped.bin" if clipped else "_full.bin"
                    actual = (trial / (name + suffix)).read_bytes()
                    reference = (trial / (name + "_reference" + suffix)).read_bytes()
                    expected = []
                    for y in range(16):
                        for x in range(16):
                            carry_value = 1 << ((x + bias) & 63)
                            if mode == "full" or mode == "odd" and x & 1:
                                carry_value -= 1
                            pair = (carry_value & 0xffffffff, carry_value >> 32)
                            expected.append(pair * 2 if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71))
                    if actual != reference or list(struct.iter_unpack("<4I", actual)) != expected:
                        raise ValueError(f"{name}{suffix} carry chain differs from CPU or DXC")
                    words += 2 * len(actual) // 4
            for name, op, narrow, bias, mode in PAIR_SHIFTS:
                for clipped in (False, True):
                    suffix = "_clipped.bin" if clipped else "_full.bin"
                    actual = (trial / (name + suffix)).read_bytes()
                    reference = (trial / (name + "_reference" + suffix)).read_bytes()
                    expected = []
                    for y in range(16):
                        for x in range(16):
                            amount = (x + bias) & 63
                            shift_input = 0x89abcdef12345678
                            if op == "arith":
                                shift_input -= 1 << 64
                            shifted = (shift_input << amount if op == "left" else shift_input >> amount) & ((1 << 64) - 1)
                            pair = (shifted & 0xffffffff, shifted >> 32) if mode == "full" or mode == "odd" and x & 1 else ((0x12345678, 0x89abcdef) if narrow else (11, 13))
                            expected.append(pair * 2 if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71))
                    if actual != reference or list(struct.iter_unpack("<4I", actual)) != expected:
                        raise ValueError(f"{name}{suffix} pair shift differs from CPU or DXC")
                    words += 2 * len(actual) // 4
        if not packed:
            for clipped, value in ((False, 0x7ab1e001), (True, 0x971413e3)):
                suffix = "_clipped.bin" if clipped else "_full.bin"
                for name in ("raw_position", "rooted_raw_position", "heap_raw_vertex", "heap_float_vertex", "heap_uint_vertex"):
                    data = (trial / (name + suffix)).read_bytes()
                    expected = b"".join(
                        struct.pack("<4f", 6, 6, 6, 6)
                        if not clipped or 3 <= x < 11 and 3 <= y < 11 and (x + .5) / 12 + (y + .5) / 32 < 1
                        else struct.pack("<4I", 17, 29, 43, 71)
                        for y in range(16) for x in range(16)
                    )
                    if data != expected:
                        raise ValueError(f"{name}{suffix} raw vertex position mismatch")
                    words += len(expected) // 4
                expected = b"".join(
                    struct.pack("<4f", 6, 6, 6, 6)
                    if (not clipped or 3 <= x < 11 and 3 <= y < 11) and (x + .5) / 12 + (y + .5) / 32 < 1
                    else struct.pack("<4I", 17, 29, 43, 71)
                    for y in range(16) for x in range(16))
                for name in vertex_texel_programs():
                    pixels = (trial / (name + suffix)).read_bytes()
                    reference = (trial / (name + "_reference" + suffix)).read_bytes()
                    if pixels != vertex_texel_expected(name, clipped) or pixels != reference:
                        raise ValueError(f"{name}{suffix} vertex texture position differs from CPU or DXC")
                    words += len(pixels) // 4
                for name in ("arms_vertex", "select_vertex", "mask_logic_vertex", "xor_vertex", "complement_vertex", "unskipped_vertex", "offset_vertex", "arm_scalar_vertex"):
                    if (trial / (name + suffix)).read_bytes() != expected:
                        raise ValueError(f"{name}{suffix} divergent vertex position mismatch")
                    words += len(expected) // 4
                for name, left, size in (("snorm_position", 0, 16), ("unorm_position", 8, 8)):
                    data = (trial / (name + suffix)).read_bytes()
                    expected = b"".join(
                        struct.pack("<4f", 6, 6, 6, 6)
                        if (not clipped or 3 <= x < 11 and 3 <= y < 11)
                        and x >= left and x - left + y + 1 < size
                        else struct.pack("<4I", 17, 29, 43, 71)
                        for y in range(16) for x in range(16)
                    )
                    if data != expected:
                        raise ValueError(f"{name}{suffix} packed vertex position mismatch")
                    words += len(expected) // 4
                expected_masked = b"".join(
                    struct.pack("<4f", 6, 6, 6, 6)
                    if not clipped or 4 <= x < 11 and 3 <= y < 11 and (x - 3.5) / 12 + (y + 4.5) / 32 < 1
                    else struct.pack("<4I", 17, 29, 43, 71)
                    for y in range(16) for x in range(16)
                )
                for name in ("mask_raw_position", "first_vertex", "uniform_compare_vertex", "reciprocal_vertex"):
                    if (trial / (name + suffix)).read_bytes() != expected_masked:
                        raise ValueError(f"{name}{suffix} vertex predicate mismatch")
                    words += len(expected_masked) // 4
                for name, scale in (("word_coords", 1), ("scaled_words", 2)):
                    data = (trial / (name + suffix)).read_bytes()
                    pairs = [values[:2] for values in struct.iter_unpack("<4I", data)]
                    expected_pairs = [struct.unpack("<2I", struct.pack("<2f", scale * x, scale * y))
                                      if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29)
                                      for y in range(16) for x in range(16)]
                    if pairs != expected_pairs:
                        raise ValueError(f"{name}{suffix} halfword conversion mismatch")
                    words += 2 * len(pairs)
                triples = [values[:3] for values in struct.iter_unpack("<4I", (trial / ("bytes_and_product" + suffix)).read_bytes())]
                expected_triples = [(0x01783400 | x, 0xff0000ff, ((0x8f01ab00 | x) * 0x34de7801) >> 32)
                                    if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43)
                                    for y in range(16) for x in range(16)]
                if triples != expected_triples:
                    raise ValueError(f"bytes_and_product{suffix} permutation or product mismatch")
                words += 3 * len(triples)
                for name in ("raw_rgb10a2", "raw_rgba8", "raw_rgba16", "raw_unorm8", "raw_unorm16", "raw_snorm16"):
                    expected = bytearray()
                    for y in range(16):
                        for x in range(16):
                            first, second = ((0x1a0f7c20, 0xa3218976) if x % 2 else (0x4ddfb811, 0x8e1c70d3))
                            if clipped and not (3 <= x < 11 and 3 <= y < 11):
                                expected.extend(struct.pack("<4I", 17, 29, 43, 71))
                            elif name == "raw_rgb10a2":
                                expected.extend(struct.pack("<4f", *((first >> shift & 1023) / 1023
                                                                     for shift in (0, 10, 20)), (first >> 30) / 3))
                            elif name == "raw_unorm8":
                                expected.extend(struct.pack("<4f", *(c / 255 for c in struct.pack("<I", first))))
                            elif name == "raw_unorm16":
                                halves = struct.unpack("<2H", struct.pack("<I", first))
                                expected.extend(struct.pack("<4f", *(c / 65535 for c in halves), 0, 0))
                            elif name == "raw_snorm16":
                                signed = struct.unpack("<2h", struct.pack("<I", first))
                                expected.extend(struct.pack("<4f", *(max(-1, c / 32767) for c in signed), 0, 0))
                            elif name == "raw_rgba8":
                                expected.extend(struct.pack("<4I", *struct.pack("<I", first)))
                            else:
                                expected.extend(struct.pack("<4I", *struct.unpack("<4H", struct.pack("<2I", first, second))))
                    names = (name, name + "_reference") if name in ("raw_rgb10a2", "raw_unorm8", "raw_unorm16", "raw_snorm16") else (name,)
                    for shader in names:
                        if expected != (trial / (shader + suffix)).read_bytes():
                            raise ValueError(f"{shader}{suffix} packed raw buffer component mismatch")
                        words += len(expected) // 4
                for name, _, mode, _ in WIDE_TEXTURE_ATOMICS:
                    for shader in (name, name + "_reference"):
                        data = (trial / (shader + suffix)).read_bytes()
                        for y in range(16):
                            for x in range(16):
                                covered = not clipped or 3 <= x < 11 and 3 <= y < 11
                                selected = mode == "full" or mode == "mask" and x & 1
                                red = struct.unpack_from("<I", data, (y * 16 + x) * 16)[0]
                                expected_red = struct.unpack("<I", struct.pack("<f", x + .5))[0] if covered else 17
                                candidate = ((x & 3) << 32) | ((x - 8) & 0xffffffff)
                                expected = max((1 << 32) | 17, candidate) if covered and selected else (1 << 32) | 17
                                actual = struct.unpack_from("<Q", data, 4096 + y * 256 + x * 8)[0]
                                if red != expected_red or actual != expected:
                                    raise ValueError(f"{shader}{suffix} uint64 atomic differs from CPU at ({x},{y}): {actual:#x} != {expected:#x}")
                        words += 256 * 3
                for name, op, dim, _, mode, _ in TEXTURE_EXTREMA:
                    for shader in (name, name + "_reference"):
                        data = (trial / (shader + suffix)).read_bytes()
                        for y in range(16):
                            for x in range(16):
                                covered = not clipped or 3 <= x < 11 and 3 <= y < 11
                                selected = mode == "full" or mode == "mask" and x & 1
                                red = struct.unpack_from("<I", data, (y * 16 + x) * 16)[0]
                                expected_red = struct.unpack("<I", struct.pack("<f", x + .5))[0] if covered else 17
                                if red != expected_red:
                                    raise ValueError(f"{shader}{suffix} color mismatch at ({x},{y})")
                                for z in range(2 if dim == 2 else 1):
                                    expected = 17
                                    if covered and selected and (dim != 2 or z == x & 1):
                                        candidate = x - 8 if op.startswith("s") else (x - 8) & 0xffffffff
                                        result = (17 | candidate) if op == "or" else min(17, candidate) if op.endswith("min") else max(17, candidate)
                                        expected = result & 0xffffffff
                                    texel = struct.unpack_from("<I", data, 4096 + z * 4096 + y * 256 + x * 4)[0]
                                    if texel != expected:
                                        raise ValueError(f"{shader}{suffix} atomic texel mismatch at ({x},{y},{z}): {texel} != {expected}")
                        words += 256 * (3 if dim == 2 else 2)
                for name, mode, _ in TEXTURE_MINS:
                    for shader in (name, name + "_reference"):
                        data = (trial / (shader + suffix)).read_bytes()
                        for y in range(16):
                            for x in range(16):
                                covered = not clipped or 3 <= x < 11 and 3 <= y < 11
                                selected = mode == "full" or mode in ("mask", "primitive") and x % 2 or mode == "bounded" and x & 5 == 5
                                red = struct.unpack_from("<I", data, (y * 16 + x) * 16)[0]
                                texel = struct.unpack_from("<I", data, 4096 + y * 256 + x * 4)[0]
                                expected_red = struct.unpack("<I", struct.pack("<f", x + .5))[0] if covered else 17
                                if red != expected_red or texel != (min(x + 9, 17) if covered and selected else 17):
                                    raise ValueError(f"{shader}{suffix} ({x},{y}) color or atomic texel mismatch: {red}, {texel}")
                        words += 512
                for name in ("uav_store", "uav_store_mask", "uav_store_nsa"):
                    data = (trial / (name + suffix)).read_bytes()
                    color, stored = data[:4096], data[4096:]
                    expected_red = [struct.pack("<f", x + .5) if not clipped or 3 <= x < 11 and 3 <= y < 11 else struct.pack("<I", 17)
                                    for y in range(16) for x in range(16)]
                    expected_uav = b"".join(struct.pack("<4f", (y if name == "uav_store_nsa" else x) + .5,
                                            (x if name == "uav_store_nsa" else y) + .5, 2, 3)
                                            if (name != "uav_store_mask" or x % 2) and (not clipped or 3 <= x < 11 and 3 <= y < 11) else struct.pack("<4f", 17, 29, 43, 71)
                                            for y in range(16) for x in range(16))
                    if [color[i:i + 4] for i in range(0, len(color), 16)] != expected_red or stored != expected_uav:
                        raise ValueError(f"{name}{suffix} color or storage texture mismatch")
                    words += len(expected_red) + len(stored) // 4
                pixels = struct.iter_unpack("<4I", (trial / ("uav_texel" + suffix)).read_bytes())
                expected = [0x40800000 if not clipped or 3 <= x < 11 and 3 <= y < 11 else 17
                            for y in range(16) for x in range(16)]
                if [r for r, _, _, _ in pixels] != expected:
                    raise ValueError(f"uav_texel{suffix} typed load mismatch")
                words += len(expected)
                pixels = list(struct.iter_unpack("<4I", (trial / ("shift_min" + suffix)).read_bytes()))
                expected = [((0x1234567889abcdef >> x) & 0xffffffff, 0xffffffff if clipped else 0,
                             11 if clipped else 22, x) if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                            for y in range(16) for x in range(16)]
                if pixels != expected:
                    raise ValueError(f"shift_min{suffix} signed minimum or bit alignment mismatch")
                words += 4 * len(expected)
                pixels = list(struct.iter_unpack("<4I", (trial / ("bit_count" + suffix)).read_bytes()))
                expected = [((x.bit_count() + y,) * 4 if not clipped or 3 <= x < 11 and 3 <= y < 11
                             else (17, 29, 43, 71)) for y in range(16) for x in range(16)]
                if pixels != expected:
                    raise ValueError(f"bit_count{suffix} population count or addend mismatch")
                words += 4 * len(pixels)
                pixels = list(struct.iter_unpack("<4I", (trial / ("complement_first_lane" + suffix)).read_bytes()))
                expected = [((11 if x & 4 else 23,) * 4 if not clipped or 3 <= x < 11 and 3 <= y < 11
                             else (17, 29, 43, 71)) for y in range(16) for x in range(16)]
                if pixels != expected:
                    raise ValueError(f"complement_first_lane{suffix} lost incoming value in complementary lanes")
                words += 4 * len(pixels)
                expected = [((23 if x & 4 else 11,) * 4 if not clipped or 3 <= x < 11 and 3 <= y < 11
                             else (17, 29, 43, 71)) for y in range(16) for x in range(16)]
                for name in ("guarded_first_lane", "guarded_scalar", "guarded_branch", "guarded_branch_skip", "guarded_cmpk", "guarded_cmpk_skip"):
                    pixels = list(struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes()))
                    comparison = [(11,) * 4 if pixel != (17, 29, 43, 71) else pixel for pixel in expected] if name in ("guarded_branch_skip", "guarded_cmpk_skip") else expected
                    if pixels != comparison:
                        raise ValueError(f"{name}{suffix} read or empty-arm mismatch")
                    if name.startswith("guarded_cmpk"):
                        reference = list(struct.iter_unpack("<4I", (trial / (name + "_reference" + suffix)).read_bytes()))
                        if pixels != reference:
                            raise ValueError(f"{name}{suffix} immediate comparison differs from DXC")
                    words += 4 * len(pixels)
                shared = [(name, empty, widen) for name, _, empty, _, widen, _ in SHARED_RESTORES]
                shared += [("guarded_join", False, True), ("guarded_join_skip", True, True)]
                for name, empty, widen in shared:
                    expected = [((23 if not empty and x & 4 and (widen or not x & 1) else 11,) * 4
                                 if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71))
                                for y in range(16) for x in range(16)]
                    pixels = list(struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes()))
                    reference = list(struct.iter_unpack("<4I", (trial / (name + "_reference" + suffix)).read_bytes()))
                    if pixels != expected or pixels != reference:
                        mismatch = next((i for i, values in enumerate(zip(pixels, expected, reference))
                                         if values[0] != values[1] or values[0] != values[2]), 0)
                        raise ValueError(f"{name}{suffix} shared restore mismatch at pixel {mismatch}: "
                                         f"direct={pixels[mismatch]}, expected={expected[mismatch]}, reference={reference[mismatch]}")
                    words += 4 * len(pixels)
                for narrow in (False, True):
                    for empty in (False, True):
                        name = f"forward_mask_{int(narrow)}_{int(empty)}"
                        expected = [((11 if empty or not x & 4 else 12 if x & 1 else 24,) * 4
                                     if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71))
                                    for y in range(16) for x in range(16)]
                        pixels = list(struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes()))
                        reference = list(struct.iter_unpack("<4I", (trial / (name + "_reference" + suffix)).read_bytes()))
                        if pixels != expected or pixels != reference:
                            raise ValueError(f"{name}{suffix} lost vector definitions at the local EXEC restore")
                        words += 4 * len(pixels)
                        name = f"uniform_chain_{int(narrow)}_{int(empty)}"
                        expected = [((23 if not empty and not clipped and x & 4 else 11,) * 4
                                     if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71))
                                    for y in range(16) for x in range(16)]
                        pixels = list(struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes()))
                        reference = list(struct.iter_unpack("<4I", (trial / (name + "_reference" + suffix)).read_bytes()))
                        if pixels != expected or pixels != reference:
                            raise ValueError(f"{name}{suffix} lost the uniform numeric dependency")
                        words += 4 * len(pixels)
                        name = f"uniform_chain_nested_{int(narrow)}_{int(empty)}"
                        expected = [((23 if not empty and not clipped and x & 4 and x & 1 else 11,) * 4
                                     if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71))
                                    for y in range(16) for x in range(16)]
                        pixels = list(struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes()))
                        reference = list(struct.iter_unpack("<4I", (trial / (name + "_reference" + suffix)).read_bytes()))
                        if pixels != expected or pixels != reference:
                            raise ValueError(f"{name}{suffix} lost uniformity in the nested EXEC subset")
                        words += 4 * len(pixels)
                        for kind in ("lane", "quad"):
                            name = f"mask_join_{kind}_{int(narrow)}_{int(empty)}"
                            expected = [((24 if not empty and x & 4 and (kind == "quad" or not x & 1) else 11,) * 4
                                         if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71))
                                        for y in range(16) for x in range(16)]
                            pixels = list(struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes()))
                            reference = list(struct.iter_unpack("<4I", (trial / (name + "_reference" + suffix)).read_bytes()))
                            if pixels != expected or pixels != reference:
                                raise ValueError(f"{name}{suffix} lost its changed mask at the shared join")
                            words += 4 * len(pixels)
                pixels = list(struct.iter_unpack("<4I", (trial / ("signed_minmax" + suffix)).read_bytes()))
                expected_signed = [tuple(v & 0xffffffff for v in (min(x - 8, -2), max(x - 8, -2), x - 8, x - 8))
                                   if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                                   for y in range(16) for x in range(16)]
                if pixels != expected_signed:
                    raise ValueError(f"signed_minmax{suffix} signed comparison mismatch")
                words += 4 * len(pixels)
                for name, taken, _, empty in GUARDED_VCCS:
                    pixels = list(struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes()))
                    expected = [(23 if taken and x & 4 and not empty else 11,) * 4
                                if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                                for y in range(16) for x in range(16)]
                    reference = list(struct.iter_unpack("<4I", (trial / (name + "_reference" + suffix)).read_bytes()))
                    if pixels != expected or pixels != reference:
                        raise ValueError(f"{name}{suffix} guarded VCC differs from CPU or DXC")
                    words += 4 * len(pixels)
                for name, lane, _, empty in GUARDED_QUADS:
                    pixels = list(struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes()))
                    expected = [((0 if lane < 2 else (x & ~1) + (lane & 1) + 1,) * 4
                                 if x & 4 and y & 1 and not empty else (11,) * 4)
                                if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                                for y in range(16) for x in range(16)]
                    reference = list(struct.iter_unpack("<4I", (trial / (name + "_reference" + suffix)).read_bytes()))
                    if pixels != expected or pixels != reference:
                        raise ValueError(f"{name}{suffix} guarded quad source mismatch")
                    words += 4 * len(pixels)
                for name, first, second, op, _, empty, firstlane in COMBINED_VCCS:
                    pixels = list(struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes()))
                    combined_value = combined_vcc_result(first, second, op, clipped, firstlane)
                    expected = [(combined_value if x & 4 and not empty else 11,) * 4
                                if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                                for y in range(16) for x in range(16)]
                    reference = list(struct.iter_unpack("<4I", (trial / (name + "_reference" + suffix)).read_bytes()))
                    if pixels != expected or pixels != reference:
                        raise ValueError(f"{name}{suffix} combined uniform predicate mismatch")
                    words += 4 * len(pixels)
                for name, condition, invert, _, empty in MASK_SELECTIONS:
                    pixels = list(struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes()))
                    expected = [((23 if x & 4 and not empty and bool(condition or y & 1) != invert else 11,) * 4)
                                if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                                for y in range(16) for x in range(16)]
                    reference = list(struct.iter_unpack("<4I", (trial / (name + "_reference" + suffix)).read_bytes()))
                    if pixels != expected or pixels != reference:
                        raise ValueError(f"{name}{suffix} scalar-selected mask differs from CPU or DXC")
                    words += 4 * len(pixels)
                for narrow in (False, True):
                    for empty in (False, True):
                        name = f"unskipped_mask_{int(narrow)}_{int(empty)}"
                        pixels = list(struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes()))
                        expected = [((23 if y & 1 else 17,) * 4 if x & 4 and not empty else (11,) * 4)
                                    if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                                    for y in range(16) for x in range(16)]
                        reference = list(struct.iter_unpack("<4I", (trial / (name + "_reference" + suffix)).read_bytes()))
                        if pixels != expected or pixels != reference:
                            raise ValueError(f"{name}{suffix} unskipped nested mask differs from CPU or DXC")
                        words += 4 * len(pixels)
                        name = f"unskipped_mask_mixed_{int(narrow)}_{int(empty)}"
                        pixels = list(struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes()))
                        reference = list(struct.iter_unpack("<4I", (trial / (name + "_reference" + suffix)).read_bytes()))
                        if pixels != expected or pixels != reference:
                            raise ValueError(f"{name}{suffix} mixed nested mask differs from CPU or DXC")
                        words += 4 * len(pixels)
                for name, _, complement, empty in NESTED_GUARDS:
                    pixels = list(struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes()))
                    expected_nested = [
                        ((31 if y & 1 else 11 if name.endswith("shared") else 25 if complement else 19,) * 4 if x & 4 and not empty else (11,) * 4)
                        if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                        for y in range(16) for x in range(16)
                    ]
                    if pixels != expected_nested:
                        raise ValueError(f"{name}{suffix} nested mask or restore mismatch")
                    words += 4 * len(pixels)
                for name, _, limit, form in SHRINKING_LOOPS:
                    pixels = list(struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes()))
                    expected = [(x * ((x & limit) - int(form == "branch" and x & limit >= 2)),) * 4
                                if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                                for y in range(16) for x in range(16)]
                    reference = list(struct.iter_unpack("<4I", (trial / (name + "_reference" + suffix)).read_bytes()))
                    if pixels != expected or pixels != reference:
                        raise ValueError(f"{name}{suffix} shrinking loop differs from CPU or DXC")
                    words += 4 * len(pixels)
                for narrow in (False, True):
                    for empty in (False, True):
                        for kind in ("aliased_saveexec", "narrow_restore"):
                            name = f"{kind}_{int(narrow)}_{int(empty)}"
                            pixels = list(struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes()))
                            expected = [(23 if x & 1 and not empty else 11,) * 4
                                        if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                                        for y in range(16) for x in range(16)]
                            reference = list(struct.iter_unpack("<4I", (trial / (name + "_reference" + suffix)).read_bytes()))
                            if pixels != expected or pixels != reference:
                                raise ValueError(f"{name}{suffix} bounded restore differs from CPU or DXC")
                            words += 4 * len(pixels)
                for narrow in (False, True):
                    name = f"loop_uniform_safe_{int(narrow)}"
                    actual = (trial / (name + suffix)).read_bytes()
                    reference = (trial / (name + "_reference" + suffix)).read_bytes()
                    expected = [(12,) * 4 if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                                for y in range(16) for x in range(16)]
                    if actual != reference or list(struct.iter_unpack("<4I", actual)) != expected:
                        raise ValueError(f"{name}{suffix} loop uniform value differs from CPU or DXC")
                    words += 2 * len(actual) // 4
                for narrow in (False, True):
                    for scalar in (False, True):
                        name = f"waterfall_uniform_{int(narrow)}_{int(scalar)}"
                        actual = (trial / (name + suffix)).read_bytes()
                        reference = (trial / (name + "_reference" + suffix)).read_bytes()
                        expected = [(18, 1, int(not clipped), 18)
                                    if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                                    for y in range(16) for x in range(16)]
                        if actual != reference or list(struct.iter_unpack("<4I", actual)) != expected:
                            raise ValueError(f"{name}{suffix} uniform waterfall differs from CPU or DXC")
                        words += 2 * len(actual) // 4
                for narrow in (False, True):
                    for family in ("quad_validity", "accumulated_validity"):
                        name = f"{family}_{int(narrow)}"
                        actual = (trial / (name + suffix)).read_bytes()
                        reference = (trial / (name + "_reference" + suffix)).read_bytes()
                        expected = []
                        for y in range(16):
                            for x in range(16):
                                kept = x & 5 == 0 if family == "quad_validity" else bool(x & 1)
                                number = 23 if family == "quad_validity" or y & 1 else 31
                                expected.append((number,) * 4 if kept and (not clipped or 3 <= x < 11 and 3 <= y < 11) else (17, 29, 43, 71))
                        if actual != reference or list(struct.iter_unpack("<4I", actual)) != expected:
                            raise ValueError(f"{name}{suffix} mask validity differs from CPU or DXC")
                        words += 2 * len(actual) // 4
                for name, _, _ in NARROW_COMPARES:
                    actual = (trial / (name + suffix)).read_bytes()
                    reference = (trial / (name + "_reference" + suffix)).read_bytes()
                    expected = [(23 if x else 11,) * 4
                                if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                                for y in range(16) for x in range(16)]
                    if actual != reference or list(struct.iter_unpack("<4I", actual)) != expected:
                        raise ValueError(f"{name}{suffix} narrow predicate differs from CPU or DXC")
                    words += 2 * len(actual) // 4
                for name, _, mode, half_bits in HALF_CONVERSIONS:
                    actual = (trial / (name + suffix)).read_bytes()
                    reference = (trial / (name + "_reference" + suffix)).read_bytes()
                    half = struct.unpack("<H", struct.pack("<e", struct.unpack("<f", struct.pack("<I", half_bits))[0]))[0]
                    expected_value = (half_bits,) * 4 if mode in ("low", "move") else (half_bits, 0x40200000, half | 0x41000000, 0x40200000)
                    expected = [expected_value if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                                for y in range(16) for x in range(16)]
                    if actual != reference or list(struct.iter_unpack("<4I", actual)) != expected:
                        raise ValueError(f"{name}{suffix} partial half conversion differs from CPU or DXC")
                    words += 2 * len(actual) // 4
                for name, _, mode in UNSKIPPED_CHAINS:
                    actual = (trial / (name + suffix)).read_bytes()
                    reference = (trial / (name + "_reference" + suffix)).read_bytes()
                    expected = [((31 if mode != "second_empty" and y & 1 else 23) if mode != "first_empty" and x & 4 else 11,) * 4
                                if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                                for y in range(16) for x in range(16)]
                    if actual != reference or list(struct.iter_unpack("<4I", actual)) != expected:
                        raise ValueError(f"{name}{suffix} unskipped CMPX chain differs from CPU or DXC")
                    words += 2 * len(actual) // 4
                for name, _, mode, targets, expand in TERMINAL_EXPORTS:
                    actual = (trial / (name + suffix)).read_bytes()
                    reference = (trial / (name + "_reference" + suffix)).read_bytes()
                    expected = [(value,) * 4 if (mode == "full" or mode == "odd" and (expand or x & 1))
                                and (not clipped or 3 <= x < 11 and 3 <= y < 11) else (17, 29, 43, 71)
                                for value in (23, 31, 47)[:targets] for y in range(16) for x in range(16)]
                    if actual != reference or list(struct.iter_unpack("<4I", actual)) != expected:
                        raise ValueError(f"{name}{suffix} terminal VM differs from CPU or DXC")
                    words += 2 * len(actual) // 4
                for narrow in (False, True):
                    for empty in (False, True):
                        name = f"masked_cbv_nested_live_{int(narrow)}_{int(empty)}"
                        actual = (trial / (name + suffix)).read_bytes()
                        reference = (trial / (name + "_reference" + suffix)).read_bytes()
                        expected = [((31 if not empty and x % 4 == 1 else 11),) * 4
                                    if (empty or x % 4 != 1 or y % 2 == 0)
                                    and (not clipped or 3 <= x < 11 and 3 <= y < 11) else (17, 29, 43, 71)
                                    for y in range(16) for x in range(16)]
                        if actual != reference or list(struct.iter_unpack("<4I", actual)) != expected:
                            raise ValueError(f"{name}{suffix} nested coverage differs from CPU or DXC")
                        words += 2 * len(actual) // 4
                for narrow in (False, True):
                    for empty in (False, True):
                        name = f"shared_backup_{int(narrow)}_{int(empty)}"
                        actual = (trial / (name + suffix)).read_bytes()
                        reference = (trial / (name + "_reference" + suffix)).read_bytes()
                        expected = [((11 if empty else 31 if clipped and y & 1 else 23 if not clipped and x & 4 else 11),) * 4
                                    if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                                    for y in range(16) for x in range(16)]
                        if actual != reference or list(struct.iter_unpack("<4I", actual)) != expected:
                            raise ValueError(f"{name}{suffix} shared EXEC backup differs from CPU or DXC")
                        words += 2 * len(actual) // 4
                for name, _, mode in UNIFORM_BUFFERS:
                    actual = (trial / (name + suffix)).read_bytes()
                    reference = (trial / (name + "_reference" + suffix)).read_bytes()
                    loaded = 3 if name.startswith("uniform_cbv_") else (0x971413e3 if clipped else 0x7ab1e001) ^ 0xff00ff00
                    expected = [((loaded if mode == "full" or mode == "odd" and x & 4 else 11),) * 4
                                if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                                for y in range(16) for x in range(16)]
                    if actual != reference or list(struct.iter_unpack("<4I", actual)) != expected:
                        raise ValueError(f"{name}{suffix} uniform indexed read differs from CPU or DXC")
                    words += 2 * len(actual) // 4
                for op in ("max", "mulhi", "median"):
                    name = "vector_limits_" + op
                    expected = []
                    for y in range(16):
                        for x in range(16):
                            a, b, c = 0x80000000 | x, 0x40000003, 0xfffffffe
                            alu_result = {"max": max(a, b), "mulhi": ((a - 2**32) * b >> 32) & 0xffffffff,
                                     "median": sorted((a, b, c))[1]}[op]
                            expected.append((alu_result,) * 4 if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17,29,43,71))
                    actual = (trial / (name + suffix)).read_bytes()
                    if list(struct.iter_unpack("<4I", actual)) != expected or actual != (trial / (name + "_reference" + suffix)).read_bytes():
                        raise ValueError(f"{name}{suffix} integer result differs from CPU or DXC")
                    words += len(actual) // 4
                for name, op, limit in SCALAR_LIMITS:
                    actual = (trial / (name + suffix)).read_bytes()
                    reference = (trial / (name + "_reference" + suffix)).read_bytes()
                    argument = int(not clipped)
                    bound = limit - (1 << 32) if op.startswith("i") and limit & 0x80000000 else limit
                    pick = argument < bound if op.endswith("min") else argument > bound
                    selected = (argument if pick else limit, 23 if pick else 11, argument, limit)
                    expected = [selected if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                                for y in range(16) for x in range(16)]
                    if actual != reference or list(struct.iter_unpack("<4I", actual)) != expected:
                        raise ValueError(f"{name}{suffix} scalar extrema differ from CPU or DXC")
                    words += 2 * len(actual) // 4
                for narrow in (False, True):
                    for empty in (False, True):
                        name = f"relative_join_{int(narrow)}_{int(empty)}"
                        actual = (trial / (name + suffix)).read_bytes()
                        reference = (trial / (name + "_reference" + suffix)).read_bytes()
                        expected = [((23 if not empty and not clipped and x & 4 else 11),) * 4
                                    if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                                    for y in range(16) for x in range(16)]
                        if actual != reference or list(struct.iter_unpack("<4I", actual)) != expected:
                            raise ValueError(f"{name}{suffix} joined predicate differs from CPU or DXC")
                        words += 2 * len(actual) // 4
                        name = f"crossing_selection_{int(narrow)}_{int(empty)}"
                        actual = (trial / (name + suffix)).read_bytes()
                        reference = (trial / (name + "_reference" + suffix)).read_bytes()
                        expected = [((12 if clipped else 24 if not empty and x & 4 else 11),) * 4
                                    if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                                    for y in range(16) for x in range(16)]
                        if actual != reference or list(struct.iter_unpack("<4I", actual)) != expected:
                            raise ValueError(f"{name}{suffix} crossing selection differs from CPU or DXC")
                        words += 2 * len(actual) // 4

                for narrow in (False, True):
                    for empty in (False, True):
                        name = f"complement_kill_{int(narrow)}_{int(empty)}"
                        pixels = list(struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes()))
                        expected = [(23,) * 4 if x & 1 and not empty
                                    and (not clipped or 3 <= x < 11 and 3 <= y < 11) else (17, 29, 43, 71)
                                    for y in range(16) for x in range(16)]
                        reference = list(struct.iter_unpack("<4I", (trial / (name + "_reference" + suffix)).read_bytes()))
                        if pixels != expected or pixels != reference:
                            raise ValueError(f"{name}{suffix} complement discard differs from CPU or DXC")
                        words += 4 * len(pixels)
                for name, _, parent, child, rounds in LOOP_PARENT_PREDICATES:
                    expected = [(11 + (3*rounds if not clipped and not parent and not child and x & 4 and y & 1 else 0),) * 4
                                if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17,29,43,71)
                                for y in range(16) for x in range(16)]
                    actual = list(struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes()))
                    reference = list(struct.iter_unpack("<4I", (trial / (name + "_reference" + suffix)).read_bytes()))
                    if actual != expected or actual != reference:
                        raise ValueError(f"{name}{suffix} invariant loop EXEC differs from CPU or DXC")
                    words += 4 * len(actual)
                for name, _, vcc in JOINED_MASKS:
                    expected = []
                    for y in range(16):
                        for x in range(16):
                            selected = not clipped if vcc else bool(x & (2 if clipped else 1))
                            expected.append((23 if selected else 11,) * 4
                                            if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17,29,43,71))
                    actual = list(struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes()))
                    reference = list(struct.iter_unpack("<4I", (trial / (name + "_reference" + suffix)).read_bytes()))
                    if actual != expected or actual != reference:
                        raise ValueError(f"{name}{suffix} joined mask differs from CPU or DXC")
                    words += 4 * len(actual)
                for name, _, mode in TYPED_BUFFER_STORES:
                    expected = [(0., 0., 0., 0.)] * 256
                    for i in range(256):
                        x, y = i % 16, i // 16
                        if clipped and not (3 <= x < 11 and 3 <= y < 11):
                            continue
                        if mode == "full" or mode == "odd" and x & 1 or mode == "zero" and i == 17:
                            expected[0 if mode == "zero" else i] = (x + .5, y + .5, 1., 2.)
                    actual = (trial / (name + "_uav" + suffix)).read_bytes()
                    reference = (trial / (name + "_reference_uav" + suffix)).read_bytes()
                    color = (trial / (name + suffix)).read_bytes()
                    if (list(struct.iter_unpack("<4f", actual)) != expected or actual != reference
                            or color != (trial / (name + "_reference" + suffix)).read_bytes()):
                        raise ValueError(f"{name}{suffix} typed buffer store differs from CPU or DXC")
                    words += (len(color) + len(actual)) // 4
                for name, channels, _, mode, _ in TYPED_BUFFER_READS:
                    values = [struct.unpack("<4I", struct.pack("<4f", *row))
                              for row in ((1.25,2.5,3.75,4.0),(5.5,6.75,7.0,8.25))]
                    selected_mode = mode.removeprefix("zero") or "full"
                    expected = []
                    for y in range(16):
                        for x in range(16):
                            if clipped and not (3 <= x < 11 and 3 <= y < 11):
                                expected.append((17,29,43,71))
                            elif selected_mode == "full" or selected_mode == "odd" and x & 1:
                                expected.append(values[0 if mode.startswith("zero") else x&1][:channels] + (11,) * (4-channels))
                            else:
                                expected.append((11,) * 4)
                    actual = list(struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes()))
                    reference = list(struct.iter_unpack("<4I", (trial / (name + "_reference" + suffix)).read_bytes()))
                    if actual != expected or actual != reference:
                        raise ValueError(f"{name}{suffix} typed buffer read differs from CPU or DXC")
                    words += 4 * len(actual)
                for name, _, parent, child in PARENT_PREDICATES:
                    expected = [(23 if not clipped and not parent and not child and x & 4 and y & 1 else 11,) * 4
                                if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17,29,43,71)
                                for y in range(16) for x in range(16)]
                    actual = list(struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes()))
                    reference = list(struct.iter_unpack("<4I", (trial / (name + "_reference" + suffix)).read_bytes()))
                    if actual != expected or actual != reference:
                        raise ValueError(f"{name}{suffix} parent-relative predicate differs from CPU or DXC")
                    words += 4 * len(actual)
                for guarded in (False, True):
                    name = f"nested_vcc_{int(guarded)}"
                    expected = [(0 if guarded and clipped else 6,) * 4
                                if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17,29,43,71)
                                for y in range(16) for x in range(16)]
                    actual = list(struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes()))
                    reference = list(struct.iter_unpack("<4I", (trial / (name + "_reference" + suffix)).read_bytes()))
                    if actual != expected or actual != reference:
                        raise ValueError(f"{name}{suffix} nested VCC loop differs from CPU or DXC")
                    words += 4 * len(actual)
                for name, _, _, _ in VCC_SCRATCH:
                    pixels = list(struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes()))
                    expected = [(63 if clipped else 64,) * 4
                                if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                                for y in range(16) for x in range(16)]
                    reference = list(struct.iter_unpack("<4I", (trial / (name + "_reference" + suffix)).read_bytes()))
                    if pixels != expected or pixels != reference:
                        raise ValueError(f"{name}{suffix} scalar VCC scratch differs from CPU or DXC")
                    words += 4 * len(pixels)
                for conditional in (False, True):
                    for looped in (False, True):
                        name = f"backward_diamond_{'loop_' if looped else ''}{int(conditional)}"
                        pixels = list(struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes()))
                        expected = [((38 if clipped else 30) + 3 * int(looped),) * 4
                                    if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                                    for y in range(16) for x in range(16)]
                        reference = list(struct.iter_unpack("<4I", (trial / (name + "_reference" + suffix)).read_bytes()))
                        if pixels != expected or pixels != reference:
                            raise ValueError(f"{name}{suffix} mixed loop layout differs from CPU or DXC")
                        words += 4 * len(pixels)
                for narrow in (False, True):
                    name = f"subset_restore_{int(narrow)}"
                    pixels = list(struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes()))
                    expected = [(23 if x & 3 == 1 else 11,) * 4
                                if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                                for y in range(16) for x in range(16)]
                    reference = list(struct.iter_unpack("<4I", (trial / (name + "_reference" + suffix)).read_bytes()))
                    if pixels != expected or pixels != reference:
                        raise ValueError(f"{name}{suffix} subset restore differs from CPU or DXC")
                    words += 4 * len(pixels)
                for name, op, _, mode in BUFFER_EXTREMA + TYPED_EXTREMA:
                    pixels = list(struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes()))
                    expected = [(23,) * 4 if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                                for y in range(16) for x in range(16)]
                    rows = list(struct.unpack("<18I", (trial / (name + "_uav" + suffix)).read_bytes()))
                    expected_rows = [0xa55aaaaa] * 18
                    for y in range(16):
                        for x in range(16):
                            if mode == "empty" or mode == "odd" and not x & 1 or clipped and not (3 <= x < 11 and 3 <= y < 11):
                                continue
                            old = expected_rows[y]
                            if op.startswith("s"):
                                old = old - 0x100000000 if old & 0x80000000 else old
                            result = min(old, x+17) if op.endswith("min") else max(old, x+17+((x&3) if mode == "loop" else 0))
                            expected_rows[y] = result & 0xffffffff
                    reference = list(struct.iter_unpack("<4I", (trial / (name + "_reference" + suffix)).read_bytes()))
                    reference_rows = list(struct.unpack("<18I", (trial / (name + "_reference_uav" + suffix)).read_bytes()))
                    if pixels != expected or rows != expected_rows or pixels != reference or rows != reference_rows:
                        raise ValueError(f"{name}{suffix} integer atomic differs from CPU or DXC")
                    words += 4 * len(pixels) + len(rows)
                words += check_retiring_loops(trial, clipped, sampled=False)
                for name, _, empty, typed in REMAINING_MASK_LOOPS:
                    pixels = list(struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes()))
                    row = [(1, 5)[x & 1] if typed else (0 if empty else x) for x in range(16)]
                    expected = [(row[x],) * 4
                                if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                                for y in range(16) for x in range(16)]
                    reference = list(struct.iter_unpack("<4I", (trial / (name + "_reference" + suffix)).read_bytes()))
                    if pixels != expected or pixels != reference:
                        raise ValueError(f"{name}{suffix} remaining-mask loop differs from CPU or DXC")
                    words += 4 * len(pixels)
                for name in [*(f"raster_pack_{mode}" for mode in range(4)), "wave32_scalar_hi"]:
                    pixels = list(struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes()))
                    expected = []
                    for y in range(16):
                        for x in range(16):
                            if clipped and not (3 <= x < 11 and 3 <= y < 11):
                                expected.append((17, 29, 43, 71))
                            elif name == "wave32_scalar_hi":
                                expected.append((0x7fffffff, 63) * 2 if clipped else (0, 64) * 2)
                            else:
                                mode = int(name.rsplit("_", 1)[-1])
                                pack_value = (x + .5, (x + .5) * 32, -(x + .5), 0)[mode]
                                pack_byte = max(0, min(255, round(pack_value)))
                                pack_shift = 8 * (x & 3)
                                pack_word = (0xdeadbeef & ~(255 << pack_shift)) | (pack_byte << pack_shift)
                                expected.append((pack_word,) * 4)
                    reference = list(struct.iter_unpack("<4I", (trial / (name + "_reference" + suffix)).read_bytes()))
                    if pixels != expected or pixels != reference:
                        raise ValueError(f"{name}{suffix} scalar or byte-pack result differs from CPU or DXC")
                    words += 4 * len(pixels)
                for name, _, rounds, _, empty in MASKED_SCALAR_LOOPS:
                    pixels = list(struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes()))
                    expected = [(11 + (rounds * x if x & 1 and not empty else 0),) * 4
                                if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                                for y in range(16) for x in range(16)]
                    reference = list(struct.iter_unpack("<4I", (trial / (name + "_reference" + suffix)).read_bytes()))
                    if pixels != expected or pixels != reference:
                        raise ValueError(f"{name}{suffix} masked scalar loop differs from CPU or DXC")
                    words += 4 * len(pixels)
                for name, _, empty, outer, inner in NESTED_COUNTED_LOOPS:
                    pixels = list(struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes()))
                    expected = [(11 + (outer * inner * x if x & 1 and not empty else 0),) * 4
                                if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                                for y in range(16) for x in range(16)]
                    reference = list(struct.iter_unpack("<4I", (trial / (name + "_reference" + suffix)).read_bytes()))
                    if pixels != expected or pixels != reference:
                        raise ValueError(f"{name}{suffix} nested loop differs from CPU or DXC")
                    words += 4 * len(pixels)
                for narrow in (False, True):
                    name = f"loop_complement_{int(narrow)}"
                    actual = (trial / (name + suffix)).read_bytes()
                    expected = [(3 * (x if x & 1 else 23),) * 4
                                if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                                for y in range(16) for x in range(16)]
                    if list(struct.iter_unpack("<4I", actual)) != expected or actual != (trial / (name + "_reference" + suffix)).read_bytes():
                        raise ValueError(f"{name}{suffix} complementary lanes differ from CPU or DXC")
                    words += len(actual) // 4
                    for rounds in (1, 3):
                        name = f"rotated_copy_{int(narrow)}_{rounds}"
                        actual = (trial / (name + suffix)).read_bytes()
                        expected = [(7 + rounds*x, 7 + (rounds-1)*x, 7 + rounds*x, rounds)
                                    if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                                    for y in range(16) for x in range(16)]
                        if list(struct.iter_unpack("<4I", actual)) != expected or actual != (trial / (name + "_reference" + suffix)).read_bytes():
                            raise ValueError(f"{name}{suffix} rotated copy differs from CPU or DXC")
                        words += len(actual) // 4
                    for update in (False, True):
                        name = f"predicate_loop_{int(narrow)}_{int(update)}"
                        pixels = list(struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes()))
                        reference = list(struct.iter_unpack("<4I", (trial / (name + "_reference" + suffix)).read_bytes()))
                        expected = [((x * ((1 if x & 1 else 2) if update else (3 if x & 1 else 0))),) * 4
                                    if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                                    for y in range(16) for x in range(16)]
                        if pixels != expected or pixels != reference:
                            raise ValueError(f"{name}{suffix} loop predicate differs from CPU or DXC")
                        words += 4 * len(pixels)
                for narrow, empty in itertools.product((False, True), repeat=2):
                    name = f"unskipped_counter_{int(narrow)}_{int(empty)}"
                    pixels = (trial / (name + suffix)).read_bytes()
                    reference = (trial / (name + "_reference" + suffix)).read_bytes()
                    if pixels != reference:
                        raise ValueError(f"{name}{suffix} counter or predicated write differs from DXC")
                    words += len(pixels) // 4
                for name, rounds, _, empty in SELECTED_COUNTED_LOOPS:
                    pixels = list(struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes()))
                    expected = [((11 + (rounds * x if x & 1 and not empty else 0)),) * 4
                                if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                                for y in range(16) for x in range(16)]
                    reference = list(struct.iter_unpack("<4I", (trial / (name + "_reference" + suffix)).read_bytes()))
                    if pixels != expected or pixels != reference:
                        raise ValueError(f"{name}{suffix} selected loop differs from CPU or DXC")
                    words += 4 * len(pixels)
                for narrow in (False, True):
                    for empty in (False, True):
                        name = f"mask_difference_{int(narrow)}_{int(empty)}"
                        pixels = list(struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes()))
                        expected = [(23 if x & 5 == 5 and not empty else 11,) * 4
                                    if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                                    for y in range(16) for x in range(16)]
                        reference = list(struct.iter_unpack("<4I", (trial / (name + "_reference" + suffix)).read_bytes()))
                        if pixels != expected or pixels != reference:
                            raise ValueError(f"{name}{suffix} mask difference differs from CPU or DXC")
                        words += 4 * len(pixels)
                for name, rounds, _, _, _ in COUNTED_LOOPS:
                    pixels = list(struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes()))
                    expected = [(rounds * x, rounds) * 2 if not clipped or 3 <= x < 11 and 3 <= y < 11
                                else (17, 29, 43, 71) for y in range(16) for x in range(16)]
                    reference = list(struct.iter_unpack("<4I", (trial / (name + "_reference" + suffix)).read_bytes()))
                    if pixels != expected or pixels != reference:
                        raise ValueError(f"{name}{suffix} scalar loop differs from CPU or DXC")
                    words += 4 * len(pixels)
                for name, kind, _, _ in COUNTED_RESOURCE_LOOPS + VCC_RESOURCE_LOOPS:
                    if kind != "cbv":
                        continue
                    pixels = list(struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes()))
                    expected = [(6, 9, 6, 9) if not clipped or 3 <= x < 11 and 3 <= y < 11
                                else (17, 29, 43, 71) for y in range(16) for x in range(16)]
                    reference = list(struct.iter_unpack("<4I", (trial / (name + "_reference" + suffix)).read_bytes()))
                    if pixels != expected or pixels != reference:
                        raise ValueError(f"{name}{suffix} scalar loop load differs from CPU or DXC")
                    words += 4 * len(pixels)
                pixels = list(struct.iter_unpack("<4I", (trial / ("uniform_loop" + suffix)).read_bytes()))
                rounds = 2 if clipped else 3
                expected = [((7 + rounds * x, rounds) * 2 if not clipped or 3 <= x < 11 and 3 <= y < 11
                             else (17, 29, 43, 71)) for y in range(16) for x in range(16)]
                if pixels != expected:
                    raise ValueError(f"uniform_loop{suffix} counter or per-pixel accumulation mismatch")
                words += 4 * len(pixels)
                pixels = (trial / ("xor_pixel" + suffix)).read_bytes()
                expected = b"".join(struct.pack("<4I", *((23 if (x ^ y) & 1 else 11,) * 4 if
                    not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)))
                    for y in range(16) for x in range(16))
                if pixels != expected:
                    raise ValueError("xor_pixel comparison mask mismatch")
                words += len(pixels) // 4
                pixels = list(struct.iter_unpack("<4I", (trial / ("masked_compare_alu" + suffix)).read_bytes()))
                expected = [((23 if x > 8 else 11) if x % 2 else 6,) * 4
                            if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                            for y in range(16) for x in range(16)]
                if pixels != expected:
                    raise ValueError(f"masked_compare_alu{suffix} per-lane comparison mismatch")
                words += 4 * len(expected)
                pixels = list(struct.iter_unpack("<4I", (trial / ("uniform_join" + suffix)).read_bytes()))
                joined = (1, 11) * 2 if clipped else (2, 23) * 2
                expected = [joined if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                            for y in range(16) for x in range(16)]
                if pixels != expected:
                    raise ValueError(f"uniform_join{suffix} first-lane read or wave branch mismatch")
                words += 4 * len(expected)
                pixels = list(struct.iter_unpack("<4I", (trial / ("uniform_accumulate" + suffix)).read_bytes()))
                accumulated = (0x3f800000, 11) * 2 if clipped else (0x40000000, 23) * 2
                expected = [accumulated if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                            for y in range(16) for x in range(16)]
                if pixels != expected:
                    raise ValueError(f"uniform_accumulate{suffix} accumulated comparison mismatch")
                words += 4 * len(expected)
                pixels = list(struct.iter_unpack("<4I", (trial / ("same_vcc_arm" + suffix)).read_bytes()))
                expected = [(0, 23 if x % 2 and not clipped else 11, x, 0)
                            if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                            for y in range(16) for x in range(16)]
                if pixels != expected:
                    raise ValueError(f"same_vcc_arm{suffix} branch join mismatch")
                words += 4 * len(expected)
                for narrow in (0, 1):
                    name = f"same_first_lane_{narrow}"
                    data = (trial / (name + suffix)).read_bytes()
                    if data != (trial / (name + "_reference" + suffix)).read_bytes() or list(struct.iter_unpack("<4I", data)) != expected:
                        raise ValueError(f"{name}{suffix} scalar or VCC differs from CPU or DXC")
                    words += len(expected) * 4
                for narrow in (0, 1):
                    name = f"selected_first_lane_{narrow}"
                    data = (trial / (name + suffix)).read_bytes()
                    selected = [(int(not clipped),) * 4 if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                                for y in range(16) for x in range(16)]
                    if data != (trial / (name + "_reference" + suffix)).read_bytes() or list(struct.iter_unpack("<4I", data)) != selected:
                        raise ValueError(f"{name}{suffix} selected first lane differs from CPU or DXC")
                    words += 4 * len(selected)
                    for equal in (0, 1):
                        name = f"relative_vote_{narrow}_{equal}"
                        data = (trial / (name + suffix)).read_bytes()
                        color = 11 if equal or clipped else 7
                        vote = [(color,) * 4 if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                                for y in range(16) for x in range(16)]
                        if data != (trial / (name + "_reference" + suffix)).read_bytes() or list(struct.iter_unpack("<4I", data)) != vote:
                            raise ValueError(f"{name}{suffix} empty mask or relative VCC predicate differs from CPU or DXC")
                        words += 4 * len(vote)
                    cases = [(f"quad_sign_{narrow}_{i}", bits, False) for i, bits in enumerate(QUAD_SIGN_INPUTS)]
                    cases.append((f"quad_sign_survivors_{narrow}_3", QUAD_SIGN_INPUTS[3], True))
                    for name, bits, survivors in cases:
                        data = (trial / (name + suffix)).read_bytes()
                        color = 23 if 0x00800000 <= bits <= 0x7f800000 else 11
                        signed = [(color,) * 4 if (not survivors or x % 2) and (not clipped or 3 <= x < 11 and 3 <= y < 11)
                                  else (17, 29, 43, 71) for y in range(16) for x in range(16)]
                        if data != (trial / (name + "_reference" + suffix)).read_bytes() or list(struct.iter_unpack("<4I", data)) != signed:
                            raise ValueError(f"{name}{suffix} uniform quad sum sign differs from CPU or DXC")
                        words += 4 * len(signed)
                for name in ("mask_cascade", "mask_cascade_vcc", "nested_lane_masks"):
                    pixels = list(struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes()))
                    expected = [(10 * (x % 4 + 1),) * 4 if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                                for y in range(16) for x in range(16)]
                    if pixels != expected:
                        raise ValueError(f"{name}{suffix} nested EXEC selection mismatch")
                    words += 4 * len(expected)
                data = (trial / ("raw_count" + suffix)).read_bytes()
                expected_count = 68 if clipped else 196
                for index, (red, green, _, _) in enumerate(struct.iter_unpack("<4I", data)):
                    x, y = index % 16, index // 16
                    expected = (value, expected_count) if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29)
                    if (red, green) != expected:
                        raise ValueError(f"raw_count{suffix} buffer contents or byte count mismatch")
                    words += 2
                expected = [value if not clipped or 3 <= x < 11 and 3 <= y < 11 else 17
                            for y in range(16) for x in range(16)]
                for name in ("raw_table", "first_buffer"):
                    path = trial / (name + suffix)
                    pixels = list(struct.iter_unpack("<4I", path.read_bytes()))
                    if [r for r, _, _, _ in pixels] != expected:
                        raise ValueError(f"{path.name} raw SRV readback mismatch")
                    words += len(expected)
                pixels = list(struct.iter_unpack("<4I", (trial / ("scalar_cbv" + suffix)).read_bytes()))
                expected = [(0xff0022, 8, 34, 0xacab)
                            if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                            for y in range(16) for x in range(16)]
                if pixels != expected:
                    raise ValueError(f"scalar_cbv{suffix} constant-buffer mismatch")
                words += 4 * len(expected)
                constants = 0x1234 ^ 0x67000 ^ 0x8900000 ^ 0xab000000
                for name in ("facing", "table_constants"):
                    pixels = list(struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes()))
                    expected = []
                    for y in range(16):
                        for x in range(16):
                            inside = not clipped or 3 <= x < 11 and 3 <= y < 11
                            if name == "facing":
                                expected.append((0 if clipped else 0xffffffff) if inside and x >= 8 else 17)
                            else:
                                expected.append(value ^ constants if inside else 17)
                    if [r for r, _, _, _ in pixels] != expected:
                        raise ValueError(f"{name}{suffix} pixel readback mismatch")
                    words += len(expected)
            for clipped in (False, True):
                suffix = "_clipped.bin" if clipped else "_full.bin"
                data = (trial / ("conditional_alu" + suffix)).read_bytes()
                expected = b"".join(struct.pack("<4I", *((1, 23, 2, 1) if clipped else (2, 2, 1, 2)))
                                    if not clipped or 3 <= x < 11 and 3 <= y < 11 else struct.pack("<4I", 17, 29, 43, 71)
                                    for y in range(16) for x in range(16))
                if data != expected:
                    raise ValueError(f"conditional_alu{suffix} skipped writes mismatch")
                words += len(data) // 4
                data = (trial / ("nested_branch" + suffix)).read_bytes()
                pair = (1, 2) if clipped else (3, 4)
                expected = b"".join(struct.pack("<4I", *(pair * 2))
                                    if not clipped or 3 <= x < 11 and 3 <= y < 11 else struct.pack("<4I", 17, 29, 43, 71)
                                    for y in range(16) for x in range(16))
                if data != expected:
                    raise ValueError(f"nested_branch{suffix} merged registers mismatch")
                words += len(data) // 4
                for name in ("mask_branch", "difference_branch", "forward_join_low", "forward_join_high", "broadcast_branch", "first_uniform", "early_return", "joined_export"):
                    data = (trial / (name + suffix)).read_bytes()
                    value = 1 if clipped == (name == "mask_branch") else 6
                    if name.startswith("forward_join_"):
                        value = (11, 17, 29, 37)[2 * (name == "forward_join_high") + int(clipped)]
                    if name in ("early_return", "joined_export"):
                        value = 3 if clipped else 2
                    if name == "first_uniform":
                        value = 0x3f800000 if clipped else 0
                    expected = b"".join(struct.pack("<4I", value, value, value, value)
                                        if not clipped or 3 <= x < 11 and 3 <= y < 11 else struct.pack("<4I", 17, 29, 43, 71)
                                        for y in range(16) for x in range(16))
                    if data != expected:
                        raise ValueError(f"{name}{suffix} uniform VCC branch mismatch")
                    words += len(data) // 4
                data = (trial / ("first_bytes" + suffix)).read_bytes()
                expected = b"".join(
                    struct.pack("<4f", 16 if clipped else 17, 34, 51, 68)
                    if not clipped or 3 <= x < 11 and 3 <= y < 11 else struct.pack("<4I", 17, 29, 43, 71)
                    for y in range(16) for x in range(16))
                if data != expected:
                    raise ValueError(f"first_bytes{suffix} converted scalar byte mismatch")
                words += len(data) // 4
                data = (trial / ("first_half_median" + suffix)).read_bytes()
                half = 1.0 if clipped else 1.0 + 2.0 ** -10
                expected = b"".join(struct.pack("<4f", half, 1, half, 1)
                                    if not clipped or 3 <= x < 11 and 3 <= y < 11 else struct.pack("<4I", 17, 29, 43, 71)
                                    for y in range(16) for x in range(16))
                if data != expected:
                    raise ValueError(f"first_half_median{suffix} first-lane result mismatch")
                words += len(data) // 4
                data = (trial / ("conditional_load" + suffix)).read_bytes()
                color = (1, 2, 3, 4) if clipped else (0xff0022, 8, 34, 0xacab)
                expected = b"".join(struct.pack("<4I", *color)
                                    if not clipped or 3 <= x < 11 and 3 <= y < 11 else struct.pack("<4I", 17, 29, 43, 71)
                                    for y in range(16) for x in range(16))
                if data != expected:
                    raise ValueError(f"conditional_load{suffix} CBV readback mismatch")
                words += len(data) // 4
                for name, _, mode in CONDITIONAL_WORDS:
                    value = (0 if mode == "both" else 11) if clipped else 0x100000
                    expected = b"".join(struct.pack("<4I", *((value,) * 4))
                                        if not clipped or 3 <= x < 11 and 3 <= y < 11 else struct.pack("<4I", 17, 29, 43, 71)
                                        for y in range(16) for x in range(16))
                    data = (trial / (name + suffix)).read_bytes()
                    if data != expected or data != (trial / (name + "_reference" + suffix)).read_bytes():
                        raise ValueError(f"{name}{suffix} guarded scalar word readback mismatch")
                    words += len(data) // 4
            data = (trial / "predicate_full.bin").read_bytes()
            expected = b"".join(struct.pack("<4I", *((12 if x == 0 else 3,) * 4))
                                for _ in range(16) for x in range(16))
            if data != expected:
                raise ValueError("explicit scalar-pair pixel predicate mismatch")
            words += len(data) // 4
            for name, pixel in (("flat_half_p0", struct.pack("<IffI", 0x3f803400, .25, 1.875, 0x3f803400)),
                                ("flat_p0", struct.pack("<4I", *((0x3400,) * 4))),
                                ("e64", struct.pack("<4f", 6, 6, 6, 6))):
                data = (trial / (name + "_full.bin")).read_bytes()
                if data != pixel * 256:
                    raise ValueError(f"{name} pixel readback mismatch: {data[:16].hex()}")
                words += len(data) // 4
            arithmetic = (trial / "arithmetic_full.bin").read_bytes()
            if arithmetic != struct.pack("<4f", 4, .25, 0, 4.125) * 256:
                raise ValueError("scalar and floating-point arithmetic readback mismatch")
            words += len(arithmetic) // 4
            columns = []
            for x in range(16):
                shifted = x * 16 + 20
                field = shifted >> 2 & 31
                merged = shifted & ~31 | field
                columns.append(struct.pack("<4I", field, merged, field * merged + 1, (min(field, 8) - 3) & 0xffffffff))
            ternary = []
            for x in range(16):
                r = 5 | 32 | x
                g = r ^ 7 ^ 3
                ternary.append(struct.pack("<4I", r, g, r + g + 17, max(r, g)))
            if (trial / "ternary_int_full.bin").read_bytes() != b"".join(ternary) * 16:
                raise ValueError("three-input raster integer results mismatch")
            words += 1024
            if (trial / "bitfields_full.bin").read_bytes() != b"".join(columns) * 16:
                raise ValueError("integer bitfield and signed arithmetic mismatch")
            words += 1024
            scratch = (trial / "scratch_registers_full.bin").read_bytes()
            expected = struct.pack("<4I", 0x12340009, 0x9876000b, 0x12340009, 0x9876000b) * 256
            if scratch != expected:
                raise ValueError("scratch register readback mismatch")
            words += len(expected) // 4
            for narrow in (0, 1):
                for mode in ("none", "mixed", "all", "shared"):
                    name = f"guarded_discard_{narrow}_{mode}"
                    for clipped in (False, True):
                        suffix = "_clipped.bin" if clipped else "_full.bin"
                        actual = (trial / (name + suffix)).read_bytes()
                        reference = (trial / (name + "_reference" + suffix)).read_bytes()
                        expected = [color if (mode == "none" or (mode == "mixed" or mode == "shared" and not clipped) and x & 1)
                                    and (not clipped or 3 <= x < 11 and 3 <= y < 11) else (17, 29, 43, 71)
                                    for color in ((1, 23, 31, 47), (47, 31, 23, 1)) for y in range(16) for x in range(16)]
                        if actual != reference or list(struct.iter_unpack("<4I", actual)) != expected:
                            raise ValueError(f"{name}{suffix} discard coverage differs from CPU or DXC")
                        words += 2 * len(actual) // 4
            for name in ("kill32", "kill64", "kill_saved32", "kill_saved64", "kill_pair", "kill_nan", "kill_lt"):
                data = (trial / (name + "_full.bin")).read_bytes()
                surviving = [x == 0 if name == "kill_lt" else x % 2 == (0 if name == "kill_nan" else 1) for x in range(16)]
                expected = b"".join(struct.pack("<4I", *((23,) * 4 if surviving[x] else (17, 29, 43, 71)))
                                    for _ in range(16) for x in range(16))
                if data != expected:
                    raise ValueError(f"{name} conditional discard coverage mismatch")
                words += len(expected) // 4
            for name in ("kill_twice", "kill_branch", "kill_at_join", "survivor_branch", "survivor_first", "survivor_first_alu", "kill_cold_return"):
                for clipped in (False, True):
                    suffix = "_clipped.bin" if clipped else "_full.bin"
                    pixels = (trial / (name + suffix)).read_bytes()
                    expected = bytearray()
                    for y in range(16):
                        for x in range(16):
                            inside = not clipped or 3 <= x < 11 and 3 <= y < 11
                            survives = (y % 2 or name in ("survivor_branch", "survivor_first", "survivor_first_alu", "kill_cold_return")) and inside and (x % 2 or name in ("kill_branch", "kill_at_join") and clipped)
                            value = 7 if name == "survivor_branch" and not clipped else 23
                            if name == "survivor_first":
                                value = int(not clipped)
                            elif name == "survivor_first_alu":
                                value = 0x3f800000 if clipped else 0
                            expected.extend(struct.pack("<4I", *((value,) * 4 if survives else (17, 29, 43, 71))))
                    if pixels != expected:
                        raise ValueError(f"{name} lost a coverage condition")
                    words += len(pixels) // 4
            for clipped in (False, True):
                suffix = "_clipped.bin" if clipped else "_full.bin"
                pixels = (trial / ("integer_flags" + suffix)).read_bytes()
                value = (0xffffffff, 7, 0xc0000000, 11) if clipped else (31, 13, 0x3fffffff, 23)
                expected = b"".join(struct.pack("<4I", *(value if not clipped or 3 <= x < 11 and 3 <= y < 11
                                                        else (17, 29, 43, 71))) for y in range(16) for x in range(16))
                if pixels != expected:
                    raise ValueError("scalar flags or signed vector shift mismatch")
                words += len(pixels) // 4
            for name in ("survivor_saved", "survivor_intersection", "survivor_execz", "survivor_wait", "survivor_vcc"):
                for clipped in (False, True):
                    suffix = "_clipped.bin" if clipped else "_full.bin"
                    pixels = (trial / (name + suffix)).read_bytes()
                    expected = b"".join(struct.pack("<4I", *(((31 if name == "survivor_vcc" and x & 2 else 7 + x),) * 4 if x % 2 and
                        (not clipped or 3 <= x < 11 and 3 <= y < 11) else (17, 29, 43, 71)))
                        for y in range(16) for x in range(16))
                    if pixels != expected:
                        raise ValueError(f"{name} lost a value defined before the kill")
                    words += len(pixels) // 4
            for clipped in (False, True):
                pixels = (trial / ("subset_kill_clipped.bin" if clipped else "subset_kill_full.bin")).read_bytes()
                expected = b"".join(struct.pack("<4I", *((31 if x % 2 else 11,) * 4 if
                    (not x % 2 or y % 2) and (not clipped or 3 <= x < 11 and 3 <= y < 11)
                    else (17, 29, 43, 71))) for y in range(16) for x in range(16))
                if pixels != expected:
                    raise ValueError("subset_kill changed pixels outside its selected mask")
                words += len(pixels) // 4
            for clipped in (False, True):
                suffix = "_clipped.bin" if clipped else "_full.bin"
                for name in ("uniform_subset_kill", "covered_subset_kill", "uniform_subset_kill_low_0", "uniform_subset_kill_low_1"):
                    pixels = (trial / (name + suffix)).read_bytes()
                    expected = b"".join(struct.pack("<4I", *((23 if x % 2 else 11,) * 4 if
                        not clipped or (3 <= x < 11 and 3 <= y < 11 and x % 2 == 0)
                        else (17, 29, 43, 71))) for y in range(16) for x in range(16))
                    if name.startswith("uniform_subset_kill_low_") and pixels != (trial / (name + "_reference" + suffix)).read_bytes():
                        raise ValueError(f"{name} differs from the DXC discard reference")
                    if pixels != expected:
                        raise ValueError(f"{name} lost its uniform discard condition")
                    words += len(pixels) // 4
            for narrow, empty, kill in itertools.product((0, 1), repeat=3):
                name = f"scheduled_{'kill' if kill else 'retire'}_{narrow}_{empty}"
                for clipped in (False, True):
                    suffix = "_clipped.bin" if clipped else "_full.bin"
                    data = (trial / (name + suffix)).read_bytes()
                    reference = (trial / (name + "_reference" + suffix)).read_bytes()
                    expected = []
                    for y in range(16):
                        for x in range(16):
                            selected = empty or x % 2 == 0
                            visible = not clipped or 3 <= x < 11 and 3 <= y < 11
                            color = 23 if kill or selected else 31
                            expected.append((color,) * 4 if visible and not (kill and selected) else (17, 29, 43, 71))
                    if data != reference or list(struct.iter_unpack("<4I", data)) != expected:
                        raise ValueError(f"{name}{suffix} scheduled write or survivor coverage mismatch")
                    words += len(data) // 4
            for name in ("kill_quad", "kill_all"):
                for clipped in (False, True):
                    suffix = "_clipped.bin" if clipped else "_full.bin"
                    data = (trial / (name + suffix)).read_bytes()
                    expected = bytearray()
                    for y in range(16):
                        for x in range(16):
                            if name == "kill_quad" and x % 2 and (not clipped or 3 <= x < 11 and 3 <= y < 11):
                                expected.extend(struct.pack("<4f", *((x - 0.5,) * 4)))
                            else:
                                expected.extend(struct.pack("<4I", 17, 29, 43, 71))
                    if data != expected:
                        raise ValueError(f"{name}{suffix} conditional whole-quad coverage mismatch")
                    words += len(expected) // 4
            for clipped in (False, True):
                suffix = "_clipped.bin" if clipped else "_full.bin"
                expected = []
                for y in range(16):
                    for x in range(16):
                        first = 16 * (y & ~1) + (x & ~1)
                        quad = [((first + offset) * 0x9e3779b1) & 0xffffffff for offset in (0, 1, 16, 17)]
                        own = quad[(x & 1) + 2 * (y & 1)]
                        expected.append((min(quad), max(quad), quad[0] | quad[1] | quad[2] | quad[3], own)
                                        if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71))
                for name in ("quad_range_32", "quad_range_64", "quad_range_32_reference", "quad_range_64_reference",
                             "quad_range_reference"):
                    values = list(struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes()))
                    if values != expected:
                        raise ValueError(f"{name}{suffix} quad min/max/OR readback mismatch")
                    words += len(values) * 4
                data = (trial / ("swizzle" + suffix)).read_bytes()
                expected = []
                for y in range(16):
                    for x in range(16):
                        origin = 1 + (x & ~1) + 16 * (y & ~1)
                        values = (origin, origin + 1, origin + 16, origin + 17)
                        expected.append(values if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71))
                if list(struct.iter_unpack("<4I", data)) != expected:
                    raise ValueError(f"swizzle{suffix} four quad broadcasts mismatch")
                words += len(data) // 4
                for i, values in enumerate(expected):
                    x, y = i % 16, i // 16
                    if not clipped or 3 <= x < 11 and 3 <= y < 11:
                        expected[i] = (0, values[1], 0, values[3]) if x % 2 else (63, 63, 63, 63)
                for name in ("swizzle_selected", "swizzle_reference"):
                    data = (trial / (name + suffix)).read_bytes()
                    if list(struct.iter_unpack("<4I", data)) != expected:
                        raise ValueError(f"{name}{suffix} inactive quad source or destination mismatch")
                    words += len(data) // 4
                for name in ("mask_else", "mask_else_skip", "save_mask32", "save_mask64", "invert_mask32", "invert_mask64", "difference_mask32", "difference_mask64", "mask_scalar", "mask_scalar_empty"):
                    data = (trial / (name + suffix)).read_bytes()
                    expected = [((7, 31, 7, 31) if x % 2 else (11, 13, 11, 13))
                                if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                                for y in range(16) for x in range(16)]
                    if name.startswith(("invert_mask", "difference_mask")):
                        expected = [((11, 13, 11, 13) if x % 2 else (7, 31, 7, 31))
                                    if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                                    for y in range(16) for x in range(16)]
                    if name.startswith("mask_scalar"):
                        expected = [(7 if name == "mask_scalar" and x % 2 else 11, 11) * 2
                                    if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                                    for y in range(16) for x in range(16)]
                    if list(struct.iter_unpack("<4I", data)) != expected:
                        raise ValueError(f"{name}{suffix} complementary EXEC writes mismatch")
                    words += len(data) // 4
            for name in ("wqm32", "wqm64", "wqm_selected"):
                data = (trial / (name + "_full.bin")).read_bytes()
                expected = bytearray()
                for y in range(16):
                    for x in range(16):
                        if name == "wqm_selected" and x <= y:
                            seed_x, seed_y = x & ~1, y & ~1
                            selected = seed_x % 4 == seed_y % 4 == 0 and seed_x <= seed_y
                            rg = (7, 11) if selected else (31, 31)
                            expected.extend(struct.pack("<4I", *rg, *rg))
                        elif x <= y:
                            expected.extend(struct.pack("<3If", 7 if (x ^ 1) <= y else 31,
                                                        7 if x <= (y ^ 1) else 31, 7, (x ^ 1) + 0.5))
                        else:
                            expected.extend(struct.pack("<4I", 17, 29, 43, 71))
                if data != expected:
                    raise ValueError(f"{name} quad-neighbor pixels differ from the triangle reference")
                words += len(expected) // 4
        if packed:
            for clipped in (False, True):
                path = trial / ("sparse_clipped.bin" if clipped else "sparse_full.bin")
                expected = bytearray()
                for color in [(23, 46, 67, 89), (17, 29, 43, 71), (89, 67, 46, 23)]:
                    for y in range(16):
                        for x in range(16):
                            value = (17, 29, 43, 71) if clipped and not (3 <= x < 11 and 3 <= y < 11) else color
                            expected.extend(struct.pack("<4I", *value))
                if path.read_bytes() != expected:
                    raise ValueError(f"{path.name} render targets differ from the reference")
                words += len(expected) // 4
    return words, max_error, depth_pixels, stencil_export


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("emitter", "provider", "proton", "prefix", "compiler-dir", "dxv", "work", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--adapter", required=True)
    args = parser.parse_args(argv)
    args.work.mkdir(parents=True, exist_ok=False)
    # Each layout runs in a fresh GPU process. Mixing geometry or sampling
    # with the depth draw exposed a driver fault during adapter comparisons.
    # Heap/static sampler transitions also failed with DXC reference shaders.
    # Isolate their guest state on every adapter while retaining both checks.
    results = [draw(args, layout) for layout in ("ordinary", "packed", "sampling", "sampler_heap", "geometry", "depth")]
    words = sum(r[0] for r in results)
    max_error = max(r[1] for r in results)
    report = dict(passed=True, adapter=args.adapter, words=words, max_interpolation_error=max_error, depth_stencil_pixels=sum(r[2] for r in results), shader_stencil_ref=results[-1][3])
    if not report["shader_stencil_ref"]:
        print("SKIP: this adapter does not support a pixel-shader stencil reference")
    args.output.write_text(json.dumps(report) + "\n")
    print(f"PASS: {words} color words and {report['depth_stencil_pixels']} depth/stencil pixels checked")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
