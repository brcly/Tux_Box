#!/usr/bin/env python3
"""Check on a real GPU that translated branches are decisions of the whole wave.

Each synthetic wave32 program branches on a lane mask, then runs a reduction
behind a mask branch, which the translator can only express by branching with
the whole wave; one program, which sends values between lanes, has no branch.
One program also runs as a ray tracing resolve shader, whose
interleaved loops become structured loops that branch with the whole wave, and
once with only an EXEC guard before its reduction, which stays a decision of the
wave too. Another exchanges lanes in the resolve mode. Others count the lanes
of a mask, find its first, retire lanes with a write to EXEC, read the lane
a mask elects, and read the PC. Two more read a lane inside a loop that lanes leave at different
times: a sum for each distinct key, and a read of lanes that have already left.
One walks the lanes in order, reading each by number and
writing the next one back, so that every pass depends on the one before; it
runs again in a group of 4 by 8 threads, which takes its thread numbers from
the lane.
Four more read a permuted lane behind branches: one only where that lane is in a
mask, one with quad permutes of both kinds, one before a reduction, whose
steps add DPP8 and row mirror sources, and one after interleaved loops.
The reference models the console: one program counter per wave,
shared scalar registers and per-lane vector writes under EXEC. Only the
translator's input and output are instrumented. No game data is needed.
"""
import argparse
import json
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from check_packed_integer_gpu import assemble  # noqa: E402
from check_wave_guard import cases  # noqa: E402
from frosty_gpu_guest import run_gpu_guest  # noqa: E402
from project_tuxbox.dxil_store import COMPUTE_FLAGS  # noqa: E402
from project_tuxbox.inspect import digest  # noqa: E402

WIDTH = 32
LIMIT = 1000
# The OR-saveexec, DPP and lane-read reduction of the translator's own fixture:
# s7 receives the sum of the active lanes' v0.
REDUCTION = [0xbe803dc1, 0xd5010002, 0x00020080, 0x4a0404e9, 0xde54c102, 0x4a0404e9, 0x93601202,
             0x4a0404e9, 0x00092402, 0x4a0404fa, 0xff094002, 0xd7780003, 0x02010102, 0x4a040503,
             0xd7600007, 0x00010102, 0xbefe0300]
OUTPUTS = ("s20", "s21", "v10", "s7")
COMPARE = f"v_cmp_lt_u32_e32 vcc_lo, 0x{LIMIT:x}, v0"
# Lanes exchanged in the ray tracing resolve mode: reversed within each quad,
# then swapped with the neighbour. A lane EXEC has not got gives zero. A scalar
# write behind a branch on EXEC follows, as in that mode's other program.
SWIZZLES = ["ds_swizzle_b32 v11, v0 offset:0x801b", "ds_swizzle_b32 v10, v11 offset:0x041f", COMPARE,
            "s_and_saveexec_b32 s10, vcc_lo", ("branch", "s_cbranch_execz", "done"), "s_mov_b32 s20, 7",
            ("label", "done"), "s_mov_b32 exec_lo, s10"]


def label(name):
    return ("label", name)


def branch(mnemonic, target):
    return ("branch", mnemonic, target)


# Every program may use s10-s11, s20-s23, v10-v12. s12 holds the entry EXEC.
BODIES = {
    # A scalar write behind a branch on VCC.
    "vccz": [COMPARE, branch("s_cbranch_vccz", "done"), "s_mov_b32 s20, 1", label("done"),
             "v_mov_b32_e32 v10, s20"],
    "vccnz": [COMPARE, "s_mov_b32 s20, 1", branch("s_cbranch_vccnz", "done"), "s_mov_b32 s20, 2", label("done")],
    # A scalar write in an EXEC-guarded block that no lane may enter.
    "execz": [COMPARE, "s_and_saveexec_b32 s10, vcc_lo", branch("s_cbranch_execz", "done"),
              "s_mov_b32 s20, 7", "v_mov_b32_e32 v10, 5", label("done"), "s_mov_b32 exec_lo, s10"],
    # The condition code of a mask operation, and a whole mask compared with zero.
    "scc": [COMPARE, "s_and_b32 s11, vcc_lo, exec_lo", branch("s_cbranch_scc0", "first"),
            "s_mov_b32 s20, 3", label("first"), "s_cmp_eq_u32 vcc_lo, 0", branch("s_cbranch_scc1", "done"),
            "s_mov_b32 s21, 4", label("done")],
    # Lanes leave a loop at different iterations; the wave stays until the last.
    "loop": ["v_and_b32_e32 v11, 7, v0", "s_mov_b32 s10, exec_lo", label("again"),
             "s_add_u32 s20, s20, 1", "v_cmp_lt_u32_e64 s11, s20, v11", "s_and_b32 exec_lo, exec_lo, s11",
             "v_add_nc_u32_e32 v10, 1, v10", branch("s_cbranch_execnz", "again"), "s_mov_b32 exec_lo, s10"],
    # Interleaved loops, structured with branches of the whole wave.
    "dispatch": [COMPARE, label("outer"), "s_add_u32 s20, s20, 1", label("inner"),
                 branch("s_cbranch_vccz", "quiet"), "s_add_u32 s21, s21, 1", label("quiet"),
                 "s_and_saveexec_b32 s10, vcc_lo", branch("s_cbranch_execz", "empty"),
                 "v_add_nc_u32_e32 v10, 1, v10", label("empty"), "s_mov_b32 exec_lo, s10",
                 "s_add_u32 s22, s22, 1", "s_cmp_lt_u32 s20, 3", branch("s_cbranch_scc1", "outer"),
                 "s_cmp_lt_u32 s22, 6", branch("s_cbranch_scc1", "inner")],
    # A mask filled behind a branch on a mask, then read as a number: its lanes
    # counted, its first found, and those below each lane counted.
    "counted": ["s_mov_b32 s11, 0", COMPARE, branch("s_cbranch_vccz", "none"), "s_and_b32 s11, vcc_lo, exec_lo",
                label("none"), "s_bcnt1_i32_b32 s20, s11", "s_ff1_i32_b32 s21, s11",
                "v_mbcnt_lo_u32_b32 v10, s11, 0"],
    # The lanes a block left out, taken from EXEC and its saved copy at once.
    "others": [COMPARE, "s_and_saveexec_b32 s10, vcc_lo", "v_mov_b32_e32 v10, 5", "s_andn2_wrexec_b32 s11, s10",
               branch("s_cbranch_scc0", "done"), "s_mov_b32 s20, 9", "v_mov_b32_e32 v10, 6", label("done"),
               "s_bcnt1_i32_b32 s21, s11", "s_mov_b32 exec_lo, s10"],
    # EXEC restored from a register that one path left a number in. Nothing runs
    # under it before the next restore.
    "stale": ["s_mov_b32 s10, exec_lo", COMPARE, branch("s_cbranch_vccz", "kept"), "s_mov_b32 s10, 5",
              label("kept"), "s_mov_b32 exec_lo, s10", "s_mov_b32 exec_lo, s12", "s_mov_b32 s20, 4",
              "v_mov_b32_e32 v10, s20"],
    # The first running lane, and the value that lane holds.
    "first": ["s_and_b32 s11, s12, exec_lo", "s_ff1_i32_b32 s11, s11", "v_readlane_b32 s21, v0, s11",
              "s_mov_b32 s20, s11"],
    # The PC, the same number in every lane, with a mask in s0, the source field
    # the decoder gives s_getpc_b64. Consecutive reads are an instruction apart.
    "pc": ["s_mov_b32 s0, exec_lo", "s_getpc_b64 s[10:11]", "s_getpc_b64 s[22:23]", "s_sub_u32 s20, s22, s10",
           "s_add_u32 s21, s11, s23", "v_mov_b32_e32 v10, s20"],
}


# A whole program body without branches, so nothing in it votes.
STRAIGHT_BODIES = {
    # Lanes 2n and 2n + 1 both send to lane n. The higher one that runs wins.
    "send": ["v_mbcnt_lo_u32_b32 v13, -1, 0", "v_lshrrev_b32_e32 v14, 1, v13", "v_lshlrev_b32_e32 v15, 2, v14",
             COMPARE, "s_and_saveexec_b32 s10, vcc_lo", "ds_permute_b32 v10, v15, v0", "s_mov_b32 exec_lo, s10"],
}


# Loops that lanes leave at different times, around a lane read. Each is a
# whole program body and needs no reduction after it.
LANE_READ_BODIES = {
    # For each distinct key among the pending lanes, add up the values of the
    # lanes that hold it with a lane-exchange sum, and give the first of them
    # the total.
    "keysum": [
        "v_and_b32_e32 v11, 3, v0", "v_mov_b32_e32 v10, 0", "v_mov_b32_e32 v13, 1", label("again"),
        "s_add_u32 s21, s21, 1", "v_cmp_ne_u32_e32 vcc_lo, 0, v13", "v_mov_b32_e32 v13, 0",
        "s_and_saveexec_b32 s8, vcc_lo", branch("s_cbranch_execz", "tail"),
        "v_readfirstlane_b32 s9, v11", "v_cmp_eq_u32_e64 s1, s9, v11", "s_and_saveexec_b32 s10, s1",
        branch("s_cbranch_execz", "other"), "v_mov_b32_e32 v1, v0", "v_mov_b32_e32 v14, 0",
        "s_or_saveexec_b32 s11, -1", "v_mov_b32_e32 v2, 0", "v_mov_b32_e32 v3, 0",
        "v_cndmask_b32_e64 v2, v2, v1, s11", "v_cndmask_b32_e64 v3, v3, v14, s11",
        *(line for move in ("dpp8:[1,0,3,2,5,4,7,6]", "dpp8:[2,2,0,0,6,6,4,4]", "dpp8:[4,4,4,4,0,0,0,0]",
                            "row_mirror bound_ctrl:1")
          for line in (f"v_mov_b32 v4, v2 {move}", f"v_mov_b32 v5, v3 {move}",
                       "v_add_co_u32 v2, vcc_lo, v4, v2", "v_add_co_ci_u32_e32 v3, vcc_lo, v5, v3, vcc_lo")),
        "v_permlanex16_b32 v4, v2, 0, 0", "v_permlanex16_b32 v5, v3, 0, 0",
        "v_add_co_u32 v2, vcc_lo, v4, v2", "v_add_co_ci_u32_e32 v3, vcc_lo, v5, v3, vcc_lo",
        "v_readlane_b32 s2, v2, 0", "v_readlane_b32 s3, v3, 0", "s_mov_b32 exec_lo, s11",
        "v_mbcnt_lo_u32_b32 v15, -1, 0", "s_ff1_i32_b32 s11, exec_lo", "v_cmpx_eq_i32_e32 s11, v15",
        branch("s_cbranch_execz", "other"), "v_lshl_add_u32 v10, s3, 16, s2", label("other"),
        "s_mov_b32 exec_lo, s10", "v_cndmask_b32_e64 v13, 0, 1, s1", "v_xor_b32_e32 v13, 1, v13",
        label("tail"), "s_mov_b32 exec_lo, s8", "v_cmp_ne_u32_e32 vcc_lo, 0, v13",
        "s_bcnt1_i32_b32 s1, vcc_lo", branch("s_cbranch_scc1", "again"),
        "s_bcnt1_i32_b32 s20, exec_lo",
    ],
    # A waterfall over the keys that reads two fixed lanes in every iteration,
    # whether or not they are still in the loop.
    "retired": [
        "v_and_b32_e32 v11, 3, v0", "v_mov_b32_e32 v10, 0", "s_mov_b32 s16, exec_lo",
        "s_mov_b32 s17, exec_lo", label("again"), "v_readfirstlane_b32 s18, v11",
        "v_cmpx_eq_u32_e32 s18, v11", "v_readlane_b32 s22, v0, 5",
        "v_readlane_b32 s23, v0, 30", "s_add_u32 s22, s22, s23", "s_xor_b32 s21, s21, s22",
        "s_add_u32 s21, s21, s20", "v_add_nc_u32_e32 v10, s22, v10",
        "s_add_u32 s20, s20, 1", "s_andn2_wrexec_b32 s17, s17", branch("s_cbranch_execnz", "again"),
        "s_mov_b32 exec_lo, s16",
    ],
}

# A walk over the lanes that carries a value from each lane to the next: pass n
# reads lane n by number and, where its value is odd, reads lane n + 1 and writes
# the sum of the two back to lane n + 1 alone. Every pass reads what the pass
# before wrote, and whether it writes depends on it too. v13 is the lane's own
# number. The branch inside the loop is what a program read one invocation at a
# time is refused for.
SWEEP = [
    "v_mbcnt_lo_u32_b32 v13, -1, 0", "v_mov_b32_e32 v10, v0", "s_mov_b32 s20, 0",
    # A 32-bit save of EXEC, which marks the program as one of 32-lane waves.
    "v_cmp_eq_u32_e32 vcc_lo, v13, v13", "s_and_saveexec_b32 s10, vcc_lo",
    label("again"), "v_readlane_b32 s22, v10, s20", "s_add_u32 s21, s20, 1", "s_and_b32 s24, s22, 1",
    branch("s_cbranch_scc0", "skip"), "v_readlane_b32 s23, v10, s21", "s_add_u32 s22, s22, s23",
    "v_cmpx_eq_u32_e32 s21, v13", "v_mov_b32_e32 v10, s22", "s_mov_b32 exec_lo, s10",
    label("skip"), "s_add_u32 s20, s20, 1", "s_cmp_lt_u32 s20, 31", branch("s_cbranch_scc1", "again"),
]

# Lane n, and the address of its partner lane for `ds_bpermute_b32`.
PARTNER = ["v_mbcnt_lo_u32_b32 v13, -1, 0", "v_xor_b32_e32 v14, 5, v13", "v_lshlrev_b32_e32 v15, 2, v14"]
QUAD = "row_mask:0xf bank_mask:0xf"
LANE_READ_BODIES |= {
    # Only the lanes whose partner is in the mask read it. The partner supplies its
    # value only if it has entered the block too.
    "permute": [*PARTNER, COMPARE, "s_and_b32 s11, vcc_lo, exec_lo", "v_lshlrev_b32_e64 v12, v14, 1",
                "v_and_b32_e32 v12, s11, v12", "s_and_saveexec_b32 s10, exec_lo", "v_cmpx_ne_u32_e32 0, v12",
                branch("s_cbranch_execz", "done"), "ds_bpermute_b32 v10, v15, v0", "s_add_u32 s20, s20, 1",
                label("done"), "s_mov_b32 exec_lo, s10", "s_bcnt1_i32_b32 s21, s11"],
    # A quad permute that reads lanes outside EXEC, one that reads zero from them,
    # and a permute of the first one's result.
    "quads": [*PARTNER, COMPARE, "s_and_saveexec_b32 s10, vcc_lo", branch("s_cbranch_execz", "done"),
              f"v_mov_b32_dpp v11, v0 quad_perm:[1,0,3,2] {QUAD} fi:1",
              f"v_add_nc_u32_dpp v10, v0, v11 quad_perm:[2,3,0,1] {QUAD} bound_ctrl:1",
              "ds_bpermute_b32 v12, v15, v11", "v_add_nc_u32_e32 v10, v12, v10", "s_add_u32 s20, s20, 1",
              label("done"), "s_mov_b32 exec_lo, s10"],
    # A reduction after the permute, at the end of the wave's branch.
    "permute_reduction": [*PARTNER, COMPARE, "s_and_saveexec_b32 s10, vcc_lo", branch("s_cbranch_execz", "done"),
                          "ds_bpermute_b32 v10, v15, v0", "s_add_u32 s20, s20, 1", ("words", REDUCTION),
                          label("done"), "s_mov_b32 exec_lo, s10"],
    # A walk that reads each lane by number and writes the next one back.
    "sweep": SWEEP,
    # Interleaved loops whose structured branches keep the wave together.
    "permute_dispatch": [*BODIES["dispatch"], "v_readlane_b32 s21, v0, 7", *PARTNER,
                         "s_and_saveexec_b32 s10, vcc_lo", branch("s_cbranch_execz", "done"),
                         "ds_bpermute_b32 v12, v15, v0", "v_add_nc_u32_e32 v10, v12, v10", label("done"),
                         "s_mov_b32 exec_lo, s10"],
}


def program(body, resolve=False, guarded=False):
    """Assembler lines and branch positions of one complete program."""
    if body in LANE_READ_BODIES.values() or body in STRAIGHT_BODIES.values():
        return ["s_mov_b32 s12, exec_lo", *body, "s_mov_b32 exec_lo, s12", "s_endpgm"]
    # No active lane skips the reduction. A branch on VCC around it is what the
    # targeted guards refuse. One on EXEC they accept as a vote of the wave,
    # which only a program without interleaved loops keeps.
    skip = ([branch("s_cbranch_execz", "end")] if guarded
            else ["v_cmp_eq_u32_e32 vcc_lo, v1, v1", branch("s_cbranch_vccz", "end")])
    return [
        "s_mov_b32 s12, exec_lo",
        # The resolve mode is selected by a compare into an odd scalar register.
        *(["v_cmp_eq_u32_e64 s31, 0, v1"] if resolve else []), *body, "s_mov_b32 exec_lo, s12",
        *skip, ("words", REDUCTION), label("end"), "s_endpgm",
    ]


def words_of(items, llvm_mc, *options):
    lines = [item for item in items if isinstance(item, str)]
    sizes, encoded = [], []
    for line in lines:
        encoded.append(assemble([line], llvm_mc, *options))
    offsets, position, queue = {}, 0, iter(encoded)
    for item in items:
        if isinstance(item, str):
            sizes.append(next(queue))
            position += len(sizes[-1])
        elif item[0] == "label":
            offsets[item[1]] = position
        else:
            position += 1 if item[0] == "branch" else len(item[1])
    words, queue = [], iter(encoded)
    for item in items:
        if isinstance(item, str):
            words += next(queue)
        elif item[0] == "words":
            words += item[1]
        elif item[0] == "branch":
            jump = (offsets[item[2]] - len(words) - 1) & 0xffff
            words += assemble([f"{item[1]} {jump}"], llvm_mc)
    return words


def permute_model(name, active, values):
    """`lane_read_model` of the programs that permute lanes behind branches."""
    lanes = range(len(values))
    taken = [active[i] and values[i] > LIMIT for i in lanes]
    if name == "permute":
        entered = [active[i] and taken[i ^ 5] for i in lanes]
        v10 = [values[i ^ 5] if entered[i] and entered[i ^ 5] else 0 for i in lanes]
        return [(int(any(entered)), sum(taken), v10[i], 0) for i in lanes]
    if name == "quads":
        across = [values[i ^ 1] if taken[i] else 0 for i in lanes]
        v10 = [(values[i ^ 2] * taken[i ^ 2] + across[i] + across[i ^ 5] * taken[i ^ 5]) & 0xffffffff
               if taken[i] else 0 for i in lanes]
        return [(int(any(taken)), 0, v10[i], 0) for i in lanes]
    if name == "permute_reduction":
        total = sum(values[i] for i in lanes if taken[i]) & 0xffffffff
        return [(int(any(taken)), 0, values[i ^ 5] if taken[i] and taken[i ^ 5] else 0, total) for i in lanes]
    rows = model("dispatch", active, values)
    return [(row[0], values[7], (row[2] + (values[i ^ 5] if taken[i] and taken[i ^ 5] else 0)) & 0xffffffff, 0)
            for i, row in zip(lanes, rows)]


def sweep_model(active, values, order=range(WIDTH - 1), write_back=True):
    """The console's registers after `SWEEP`.

    `order` and `write_back` exist for `sweep_discriminates`: a walk in another
    order, or one that never writes a lane back, is not this program.
    """
    x = [value if running else 0 for value, running in zip(values, active)]
    for n in order:
        if x[n] & 1 and active[n + 1] and write_back:
            x[n + 1] = (x[n] + x[n + 1]) & 0xffffffff
    return [(WIDTH - 1, WIDTH - 1, x[i], 0) for i in range(len(values))]


def sweep_discriminates():
    """Whether the inputs tell the walk from one in reverse and from one that writes nothing back."""
    reverse, silent = False, False
    for _, mask, values in inputs():
        active = [bool((mask >> lane) & 1) for lane in range(WIDTH)]
        right = sweep_model(active, values)
        reverse |= right != sweep_model(active, values, order=reversed(range(WIDTH - 1)))
        silent |= right != sweep_model(active, values, write_back=False)
    return reverse and silent


def lane_read_model(name, active, values):
    """The console's registers after `LANE_READ_BODIES[name]`."""
    if name == "sweep":
        return sweep_model(active, values)
    if name.startswith("permute") or name == "quads":
        return permute_model(name, active, values)
    lanes = range(len(values))
    keys = [value & 3 for value in values]
    v10, iterations, mixed = [0] * len(values), 0, 0
    pending = [i for i in lanes if active[i]]
    while True:
        # `v_readfirstlane_b32` reads lane 0 when EXEC is empty.
        key = keys[pending[0] if pending else 0]
        group = [i for i in pending if keys[i] == key]
        if name == "keysum":
            iterations += 1
            if group:
                total = sum(values[i] for i in group)
                v10[group[0]] = ((total >> 32 << 16) + total) & 0xffffffff
        else:
            read = (values[5] + values[30]) & 0xffffffff
            mixed = ((mixed ^ read) + iterations) & 0xffffffff
            for i in group:
                v10[i] = (v10[i] + read) & 0xffffffff
            iterations += 1
        pending = [i for i in pending if i not in group]
        if not pending:
            break
    s20, s21 = (sum(active), iterations) if name == "keysum" else (iterations, mixed)
    return [(s20, s21, v10[i], 0) for i in lanes]


def model(name, active, values):
    """The console's registers after `BODIES[name]`, as one row per lane."""
    lanes = range(len(values))
    if name in LANE_READ_BODIES:
        return lane_read_model(name, active, values)
    taken = [active[i] and values[i] > LIMIT for i in lanes]
    some = any(taken)
    if name == "send":
        sent = [0] * len(values)
        for i in lanes:
            if taken[i]:
                sent[i >> 1] = values[i]
        return [(0, 0, sent[i] if taken[i] else 0, 0) for i in lanes]
    s20 = s21 = 0
    v10 = [0] * len(values)
    if name == "swizzle":
        v11 = [values[i ^ 3] if active[i] and active[i ^ 3] else 0 for i in lanes]
        v10 = [v11[i ^ 1] if active[i] and active[i ^ 1] else 0 for i in lanes]
        s20, name = 7 * some, "none"
    if name == "vccz":
        s20 = int(some)
        v10 = [s20 if active[i] else 0 for i in lanes]
    elif name == "vccnz":
        s20 = 1 if some else 2
    elif name == "execz":
        s20 = 7 if some else 0
        v10 = [5 if taken[i] else 0 for i in lanes]
    elif name == "scc":
        s20, s21 = (3, 4) if some else (0, 0)
    elif name == "loop":
        limits = [values[i] & 7 for i in lanes]
        running = list(active)
        while True:
            s20 += 1
            running = [running[i] and s20 < limits[i] for i in lanes]
            v10 = [v10[i] + int(running[i]) for i in lanes]
            if not any(running):
                break
    elif name == "dispatch":
        s22, at = 0, "outer"
        while at:
            if at == "outer":
                s20 += 1
            s21 += int(some)
            v10 = [v10[i] + int(taken[i]) for i in lanes]
            s22 += 1
            at = "outer" if s20 < 3 else "inner" if s22 < 6 else None
    elif name == "counted":
        s20 = sum(taken)
        s21 = taken.index(True) if some else 0xffffffff
        v10 = [sum(taken[:i]) if active[i] else 0 for i in lanes]
    elif name == "others":
        others = [active[i] and not taken[i] for i in lanes]
        s20, s21 = 9 * any(others), sum(others)
        v10 = [5 if taken[i] else 6 if others[i] else 0 for i in lanes]
    elif name == "stale":
        s20 = 4
        v10 = [4 if active[i] else 0 for i in lanes]
    elif name == "pc":
        s20 = 4
        v10 = [4 if active[i] else 0 for i in lanes]
    elif name == "first":
        s20 = active.index(True) if any(active) else 0xffffffff
        s21 = values[s20 & (WIDTH - 1)]
    elif name != "none":
        raise ValueError(name)
    total = sum(v for v, a in zip(values, active) if a) & 0xffffffff if any(active) else 0
    return [(s20, s21, v10[i], total) for i in lanes]


def instrument(hlsl, resolve=False, straight=False):
    # A program that walks its lanes numbers them by the host wave, so its input
    # and output are indexed by that lane too.
    sweep = "    v0 = WaveGetLaneIndex(); v1 = gtid.y; v2 = gtid.z;"
    # In a group of 4 by 8 the walk takes all three coordinates from the lane.
    rows = "    v0 = WaveGetLaneIndex() % 4u; v1 = (WaveGetLaneIndex() / 4u) % 8u; v2 = WaveGetLaneIndex() / 32u;"
    if not resolve and rows + "\n" in hlsl:
        start = rows
        load = (start + "\n    uint tb_io = WaveGetLaneIndex(); uint input = output[tb_io];\n"
                "    exec_lo = input >> 31; v0 = input & 0x7fffffffu;")
        index, voted = "tb_io", ("WaveReadLaneAt",)
    elif not resolve and sweep + "\n" in hlsl:
        start = sweep
        load = (start + "\n    uint tb_io = v0; uint input = output[tb_io];\n"
                "    exec_lo = input >> 31; v0 = input & 0x7fffffffu;")
        index, voted = "tb_io", ("WaveReadLaneAt",)
    elif resolve:
        # This mode keeps whole masks and numbers its lanes by the host wave.
        start = "    v0 = WaveGetLaneIndex(); v1 = gtid.y; v2 = gtid.z; uint tb_lane_bit = 1u << v0;"
        load = (start + "\n    uint tb_io = v0; uint input = output[tb_io];\n"
                "    exec_lo = WaveActiveBallot((input >> 31) != 0u).x; v0 = input & 0x7fffffffu;")
        index, voted = "tb_io", ("exec_lo == 0u", "exec_lo != 0u")
    else:
        start = "    v0 = gtid.x; v1 = gtid.y; v2 = gtid.z;"
        load = ("    uint input = output[gtid.x];\n    exec_lo = input >> 31;\n"
                "    v0 = input & 0x7fffffffu; v1 = gtid.y; v2 = gtid.z;")
        index, voted = "gtid.x", ("WaveReadLaneAt" if straight else "WaveActiveAnyTrue",)
    if hlsl.count(start) != 1 or "[WaveSize(32)]" not in hlsl or not any(v in hlsl for v in voted):
        raise ValueError("fixture must branch with a whole wave32")
    hlsl = hlsl.replace(start, load)
    stores = []
    for column, register in enumerate(OUTPUTS):
        # A register the program never touches is not declared.
        value = register if register in hlsl.split() or f" {register} " in hlsl or f" {register}=" in hlsl else "0u"
        stores.append(f"    output[{32 * (column + 1)}u + {index}] = {value};\n")
    end = hlsl.rstrip().rfind("}")
    return "RWBuffer<uint> output : register(u0);\n" + hlsl[:end] + "".join(stores) + "}\n"


def inputs():
    yield from cases(WIDTH)
    yield "below", 0xffffffff, list(range(WIDTH))
    yield "one_above", 0xffffffff, [LIMIT + 1 if lane == 17 else lane for lane in range(WIDTH)]
    yield "inactive_above", 0x0000ffff, [lane if lane < 16 else LIMIT + lane for lane in range(WIDTH)]


def seed_and_expected(name, mask, values):
    seed = [0x76540000 + i for i in range(384)]
    active = [bool((mask >> lane) & 1) for lane in range(WIDTH)]
    seed[96:96 + WIDTH] = [v | (int(a) << 31) for v, a in zip(values, active)]
    expected = seed.copy()
    for lane, row in enumerate(model(name, active, values)):
        for column, word in enumerate(row):
            expected[96 + WIDTH * (column + 1) + lane] = word
    return struct.pack("<384I", *seed), struct.pack("<384I", *expected)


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
        expected, shaders = {}, {}
        bodies = BODIES | LANE_READ_BODIES | STRAIGHT_BODIES
        for name, body, resolve in [*((name, name, False) for name in bodies), ("resolve", "dispatch", True),
                                    ("guarded", "dispatch", False), ("swizzle", "swizzle", True),
                                    ("sweep_rows", "sweep", False)]:
            lines = SWIZZLES if body == "swizzle" else bodies[body]
            words = words_of(program(lines, resolve, name == "guarded"), args.llvm_mc)
            emitted = subprocess.check_output(
                [args.emitter.resolve(), *(["resolve"] if resolve else []), *(["rows"] if name.endswith("_rows") else []),
                 str(WIDTH),
                 *(f"{word:08x}" for word in words)], text=True, timeout=30)
            source = trial / f"{name}.hlsl"
            source.write_text(instrument(emitted, resolve, body in STRAIGHT_BODIES))
            blob = trial / f"{name}.cso"
            subprocess.run([args.dxc, "-T", "cs_6_6", "-E", "main", *COMPUTE_FLAGS, "-Fo", blob, source], check=True, timeout=30,
                           capture_output=True)
            subprocess.run([args.dxv, blob], check=True, timeout=30, capture_output=True)
            shaders[name] = dict(hlsl_sha256=digest(source), dxil_sha256=digest(blob),
                                 dispatched="tb_pc" in emitted,
                                 structured="[loop] while (true) { if (tb_g" in emitted)
            for case, mask, values in inputs():
                label_ = f"{name}_{case}"
                seed, expected[label_] = seed_and_expected(body, mask, values)
                (trial / f"{label_}.seed").write_bytes(seed)
                (trial / f"{label_}.cso").hardlink_to(blob)
        if any("tb_io" not in (trial / f"{name}.hlsl").read_text() for name in ("sweep", "sweep_rows")) \
                or not sweep_discriminates():
            raise ValueError("the lane walk must be numbered by the host wave and told apart by its inputs")
        if not all(shaders[name]["dispatched"] or shaders[name]["structured"] for name in ("dispatch", "resolve", "guarded", "permute_dispatch")):
            raise ValueError("the interleaved fixture must use the block dispatcher or structured CFG")
        (trial / "cases.txt").write_text("".join(f"{name} 0 uint 1\n" for name in expected))
        exe, status, fields = run_gpu_guest(
            ROOT / "tools/reference/independent-shaders/compute.cpp", "lockstep.exe", trial, work,
            args.proton.resolve(), args.prefix, args.provider, args.compiler_dir)
        wrong = {}
        for name, reference in expected.items():
            path = trial / f"{name}.bin"
            actual = path.read_bytes() if path.is_file() else b""
            if actual != reference:
                pairs = enumerate(zip(struct.unpack(f"<{len(actual) // 4}I", actual), struct.unpack("<384I", reference)))
                wrong[name] = next((dict(word=i, got=a, wanted=b) for i, (a, b) in pairs if a != b), "no readback")
        passed = status == 0 and fields.get("adapter") == args.adapter and not wrong
        report = dict(passed=passed, scope="Synthetic wave32 programs branching with the whole wave",
                      adapter=fields.get("adapter"), guest_exit=status, cases=len(expected),
                      compared_words=len(expected) * 384, wrong=wrong, shaders=shaders,
                      emitter_sha256=digest(args.emitter), guest_sha256=digest(exe))
        if fields.get("error"):
            report["error"] = fields["error"]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    for name, detail in wrong.items():
        print(f"WRONG {name}: {detail}")
    if not passed:
        print(f"FAIL: {len(wrong)} of {len(expected)} cases, guest exit {status}")
        return 1
    print(f"PASS: {len(expected)} cases, {len(expected) * 384} words, adapter {fields['adapter']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
