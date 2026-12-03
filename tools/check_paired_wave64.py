#!/usr/bin/env python3
"""Check on a real GPU the translation that runs two console lanes per host thread.

Each synthetic wave64 program uses lane masks, lane reads, row exchanges, shared
memory or interleaved loops. It is translated for 32-lane waves and run, and
every lane's registers are compared with a model of the console: one program
counter and one set of scalar registers per wave, vector writes under EXEC.
The programs also run in groups of 32, 36 and 48 threads, which fill part of a
console wave: its other lanes never start, and count only where a program widens
EXEC.
Only the translator's input and output are instrumented. No game data is needed.
"""
import argparse
import json
from pathlib import Path
import random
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

OUTPUTS = ("v10", "v11", "s20", "s21")
# A program that samples at its own thread coordinates with implicit derivatives, and the
# group shapes it runs in. In a group with rows a console program that takes derivatives
# has its threads two by two, so lanes 4k to 4k+3 are one two-by-two block: measured on
# RDNA2 with tools/measure_compute_quads.py. The stand-in texture returns the four
# derivatives and the coordinates it was given (see `instrument`).
QUADS = ['v_readfirstlane_b32 s24, v2', 's_lshl_b32 s24, s24, 5', 's_load_dwordx8 s[32:39], s[10:11], s24',
         's_lshl_b32 s25, s24, 4', 's_load_dwordx4 s[40:43], s[14:15], s25', 'v_cvt_f32_u32_e32 v4, v0',
         'v_cvt_f32_u32_e32 v5, v1', 'image_sample v[10:11], v[4:5], s[32:39], s[40:43] dmask:0x3 dim:SQ_RSRC_IMG_2D',
         's_mov_b32 s20, s32', 's_bcnt1_i32_b64 s21, exec']
QUAD_GROUPS = {"heap_quads_8x8": (8, 8), "heap_quads_16x8": (16, 8), "heap_quads_4x16": (4, 16), "heap_quads_64x1": (64, 1)}


def thread_of(lane, x, y):
    """The thread in console lane `lane` of a derivative-taking group: (x, y)."""
    if y == 1:
        return lane, 0
    block, across = lane // 4, x // 2
    return 2 * (block % across) + (lane & 1), 2 * (block // across) + ((lane >> 1) & 1)


def bits(value):
    return struct.unpack('<I', struct.pack('<f', float(value)))[0]


def number(word):
    return struct.unpack('<f', struct.pack('<I', word))[0]


def double(pair):
    return struct.unpack('<d', struct.pack('<Q', pair))[0]


M32, M64 = 0xffffffff, (1 << 64) - 1
WAVES = 256
START = ['v_lshrrev_b32_e32 v3, 31, v0', 'v_and_b32_e32 v0, 0x7fffffff, v0', 'v_cmpx_ne_u32_e32 0, v3']

def readlane_loop_program(vcc=False, shared=False, limit=17):
    """Lane 63 controls a wave-local loop; group barriers stay outside it."""
    return ['s_or_saveexec_b64 s[10:11], -1', 'v_and_b32_e32 v4, 7, v0',
            *([f'v_mov_b32_e32 v5, {limit}'] if vcc else []),
            'v_mov_b32_e32 v10, 0x12345678', 'v_mov_b32_e32 v11, 0x76543210',
            's_mov_b64 exec, s[10:11]', 's_mov_b32 s21, 0', 's_barrier',
            ('label', 'again'), 's_mov_b64 exec, -1', 'v_add_nc_u32_e32 v4, 1, v4',
            's_mov_b64 exec, s[10:11]', 'v_readlane_b32 s20, v4, 63',
            'v_add_nc_u32_e32 v10, s20, v10', 's_add_u32 s21, s21, 1',
            *(['v_cmp_lt_u32_e32 vcc, v4, v5', ('branch', 's_cbranch_vccnz', 'again')] if vcc else
              [f's_cmp_lt_u32 s20, {limit}', ('branch', 's_cbranch_scc1', 'again')]),
            *(['s_mov_b64 exec, -1', 'v_and_b32_e32 v6, 3, v2',
               'v_lshlrev_b32_e32 v7, 2, v6', 'v_cmpx_eq_u32_e32 0, v1',
               'v_mov_b32_e32 v8, s21', 'ds_write_b32 v7, v8', 's_mov_b64 exec, -1',
               's_barrier', 'v_xor_b32_e32 v6, 1, v6', 'v_lshlrev_b32_e32 v7, 2, v6',
               'ds_read_b32 v11, v7', 's_barrier', 's_mov_b64 exec, s[10:11]'] if shared else
              ['s_barrier', 'v_mov_b32_e32 v11, s21'])]


def masked_readlane_loop_program():
    """A nested EXEC mask preserves inactive sources and the guest's own exit."""
    return ['s_or_saveexec_b64 s[10:11], -1', 'v_and_b32_e32 v4, 7, v0',
            'v_mov_b32_e32 v5, 17', 'v_mov_b32_e32 v8, 0',
            'v_mov_b32_e32 v10, 0x12345678', 'v_mov_b32_e32 v11, 0x76543210',
            's_mov_b64 exec, s[10:11]', 's_mov_b32 s21, 0',
            ('label', 'again'), 'v_add_nc_u32_e32 v4, 1, v4', 'v_cmp_lt_u32_e32 vcc, v4, v5',
            's_and_saveexec_b64 s[12:13], vcc', ('branch', 's_cbranch_execz', 'restore'),
            'v_mov_b32_e32 v8, v4', 'v_add_nc_u32_e32 v10, v8, v10',
            ('label', 'restore'), 's_mov_b64 exec, s[12:13]', 'v_readlane_b32 s20, v8, 63',
            's_add_u32 s21, s21, 1', 's_cmp_lt_u32 s21, 19', ('branch', 's_cbranch_scc0', 'done'),
            's_cmp_lt_u32 s20, 16', ('branch', 's_cbranch_scc1', 'again'),
            ('label', 'done'), 's_barrier', 'v_mov_b32_e32 v11, s21']


def spill_loop_program(vector=False):
    """Lanes leave a loop at different times, and its scalars are spilled to vector lanes.

    v20 holds EXEC and a running sum, in lanes that may not run. The loop reads a lane
    that may have left it, or never started: lane 32 decides when the whole wave leaves,
    and the lanes still in the loop add lane 0. `vector` also reads v20 as a vector.
    """
    return ['s_mov_b64 s[10:11], exec', 'v_writelane_b32 v20, s10, 0', 'v_writelane_b32 v20, s11, 63',
            'v_writelane_b32 v20, 0x12345, 33', 's_mov_b64 exec, -1', 'v_and_b32_e32 v4, 7, v0',
            'v_mov_b32_e32 v5, 9', 'v_mov_b32_e32 v10, 0', 's_mov_b64 exec, s[10:11]', 's_mov_b32 s21, 0',
            ('label', 'again'), 's_or_saveexec_b64 s[12:13], -1', 'v_add_nc_u32_e32 v4, 1, v4',
            's_mov_b64 exec, s[12:13]', 'v_readlane_b32 s22, v4, 32', 'v_readlane_b32 s23, v4, 0',
            'v_readlane_b32 s10, v20, 33', 's_add_u32 s10, s10, s22', 'v_writelane_b32 v20, s10, 33',
            'v_add_nc_u32_e32 v10, s23, v10', 'v_cmp_lt_u32_e32 vcc, v4, v5', 's_and_b64 exec, exec, vcc',
            's_add_u32 s21, s21, 1', 's_cmp_lt_u32 s22, 17', ('branch', 's_cbranch_scc1', 'again'),
            'v_readlane_b32 s20, v20, 33', 'v_readlane_b32 s10, v20, 0', 'v_readlane_b32 s11, v20, 63',
            's_mov_b64 exec, s[10:11]', 's_lshl_b32 s24, s20, 13', 's_add_u32 s25, s20, 0x40300000',
            'v_cvt_f32_f64_e32 v11, s[24:25]', *(['v_xor_b32_e32 v10, v20, v10'] if vector else [])]


def f64_sum_loop_program():
    """Sum a double over the wave in a loop that lanes leave at different times."""
    def add(*moves):
        return [*moves, 'v_add_f64 v[2:3], v[8:9], v[2:3]']
    return ['s_or_saveexec_b64 s[10:11], -1', 'v_and_b32_e32 v4, 7, v0', 'v_mov_b32_e32 v5, 9',
            'v_mov_b32_e32 v10, 0', 'v_mov_b32_e32 v11, 0', 's_mov_b64 exec, s[10:11]', 's_mov_b32 s21, 0',
            ('label', 'again'), 's_or_saveexec_b64 s[12:13], -1', 'v_add_nc_u32_e32 v4, 1, v4',
            'v_cndmask_b32_e64 v6, 0, v0, s[12:13]', 'v_cvt_f64_u32_e32 v[2:3], v6',
            *[line for step in (1, 2, 4) for line in add(*(
                f'v_mov_b32 v{8 + k}, v{2 + k} dpp8:[{",".join(str(i ^ step) for i in range(8))}]' for k in (0, 1)))],
            *add(*(f'v_mov_b32_dpp v{8 + k}, v{2 + k} row_ror:8 row_mask:0xf bank_mask:0xf' for k in (0, 1))),
            *add('v_permlanex16_b32 v8, v2, 0, 0', 'v_permlanex16_b32 v9, v3, 0, 0'),
            'v_readlane_b32 s14, v2, 32', 'v_readlane_b32 s15, v3, 32', 'v_add_f64 v[2:3], s[14:15], v[2:3]',
            'v_readlane_b32 s16, v2, 0', 'v_readlane_b32 s17, v3, 0', 's_mov_b64 exec, s[12:13]',
            'v_cvt_f32_f64_e32 v11, s[16:17]', 'v_readlane_b32 s20, v4, 32', 'v_add_nc_u32_e32 v10, s20, v10',
            'v_cmp_lt_u32_e32 vcc, v4, v5', 's_and_b64 exec, exec, vcc', 's_add_u32 s21, s21, 1',
            's_cmp_lt_u32 s20, 12', ('branch', 's_cbranch_scc1', 'again'), 's_mov_b64 exec, s[10:11]']


def row_scan64_program():
    """A masked exclusive prefix scan with split low/high EXEC mask moves."""
    return ['s_or_saveexec_b64 s[10:11], -1', 'v_cndmask_b32_e64 v12, 0, v0, s[10:11]',
            'v_mov_b32_e32 v10, v12',
            'v_add_nc_u32_dpp v10, v10, v10 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1',
            *[f'v_add_nc_u32_dpp v10, v10, v10 row_shr:{n} row_mask:0xf bank_mask:0xf' for n in (2, 4, 8)],
            'v_mov_b32_e32 v11, 0x76543210',
            's_mov_b32 exec_lo, 0xffff0000', 's_mov_b32 exec_hi, 0xffff0000',
            'v_permlanex16_b32 v11, v10, -1, -1 op_sel:[1,0]', 'v_add_nc_u32_e32 v10, v11, v10',
            'v_readlane_b32 s20, v10, 31', 's_mov_b32 exec_lo, 0', 's_mov_b32 exec_hi, -1',
            'v_add_nc_u32_e32 v10, s20, v10', 's_mov_b32 exec_lo, -1', 's_mov_b32 exec_hi, -1',
            'v_sub_nc_u32_e32 v10, v10, v12', 'v_readlane_b32 s21, v10, 63',
            's_mov_b64 exec, s[10:11]', 'v_mov_b32_e32 v11, v12']


def interleaved_loops():
    """Two scalar loops whose bodies overlap without nesting, and no group barrier."""
    return ['s_mov_b32 s30, 0', 's_mov_b32 s31, 0', ('label', 'outer'), 's_add_u32 s30, s30, 1',
            ('label', 'inner'), 's_add_u32 s31, s31, 1', 'v_add_nc_u32_e32 v20, 1, v20',
            's_cmp_lt_u32 s30, 3', ('branch', 's_cbranch_scc1', 'outer'),
            's_cmp_lt_u32 s31, 5', ('branch', 's_cbranch_scc1', 'inner')]


def half_reduce_program():
    """Preserve each binary16 rounding in a six-level wave reduction tree."""
    return ['s_or_saveexec_b64 s[10:11], -1', 'v_cndmask_b32_e64 v10, 0, v0, s[10:11]',
            *[f'v_add_f16 v10, v10, v10 dpp8:[{",".join(str(i ^ step) for i in range(8))}]'
              for step in (1, 2, 4)],
            'v_add_f16_dpp v10, v10, v10 row_ror:8 row_mask:0xf bank_mask:0xf',
            'v_permlanex16_b32 v11, v10, 0, 0', 'v_add_f16_e32 v10, v11, v10',
            'v_readlane_b32 s20, v10, 32', 'v_add_f16_e32 v10, s20, v10',
            'v_readlane_b32 s20, v10, 0', 'v_mov_b32_e32 v11, v10',
            's_mov_b64 exec, s[10:11]', 's_bcnt1_i32_b64 s21, exec']


def half_add(left, right):
    """Round an exact sum of two finite binary16 operands to binary16."""
    a, b = (struct.unpack('<e', struct.pack('<H', word & 0xffff))[0] for word in (left, right))
    value = a + b
    try:
        return struct.unpack('<H', struct.pack('<e', value))[0]
    except OverflowError:
        return 0xfc00 if value < 0 else 0x7c00


def half_reduce_reference(data):
    # Balanced pair sums, rather than interpreting any shuffle or mask moves.
    level = [word & 0xffff if word >> 31 else 0 for word in data]
    while len(level) > 2:
        level = [half_add(level[i], level[i+1]) for i in range(0, len(level), 2)]
    total, upper = half_add(level[0], level[1]), half_add(level[1], level[1])
    active = sum(word >> 31 for word in data)
    # The last scalar read takes lane 0. Upper lanes still execute their add
    # with lane 32 and retain twice the upper subtotal; do not normalize them.
    return [[total if lane < 32 else upper, total if lane < 32 else upper, total, active]
            for lane in range(64)]


PROGRAMS = {
    'compare': ['v_cmp_lt_u32_e32 vcc, 0x3e8, v0', 's_bcnt1_i32_b64 s20, vcc', 's_ff1_i32_b64 s21, vcc',
                'v_cndmask_b32_e32 v10, 5, v0, vcc', 'v_cmp_lt_u32_e64 s[30:31], v1, v0',
                'v_cndmask_b32_e64 v11, v1, v0, s[30:31]'],
    'saveexec': ['v_cmp_lt_u32_e32 vcc, 0x3e8, v0', 's_and_saveexec_b64 s[10:11], vcc', ('branch', 's_cbranch_execz', 'end'),
                 'v_mbcnt_lo_u32_b32 v10, exec_lo, 0', 'v_mbcnt_hi_u32_b32 v10, exec_hi, v10',
                 'v_readfirstlane_b32 s20, v0', 's_bcnt1_i32_b64 s21, exec', 'v_add_nc_u32_e32 v11, s20, v1',
                 ('label', 'end'), 's_mov_b64 exec, s[10:11]'],
    # A compare that reads, as scalar values, the registers its mask replaces: the low word,
    # the high word, both words of a 64-bit value, and a mask the compare before left there.
    'mask_source': ['s_mov_b32 s30, 0x3e8', 's_mov_b32 s33, 0x5dc', 's_mov_b64 s[34:35], 0x3e8',
                    'v_mov_b32_e32 v6, v0', 'v_mov_b32_e32 v7, 0', 'v_cmp_lt_u32_e64 s[30:31], s30, v0',
                    's_bcnt1_i32_b64 s20, s[30:31]', 'v_cmp_lt_u32_e64 s[32:33], s33, v0',
                    'v_cmp_lt_u64_e64 s[34:35], s[34:35], v[6:7]', 'v_cndmask_b32_e64 v10, 5, v0, s[32:33]',
                    'v_cndmask_b32_e64 v11, v1, v0, s[34:35]', 's_and_b32 s30, s30, 0x7ff',
                    'v_cmp_lt_u32_e64 s[30:31], s30, v0', 'v_add_co_u32 v4, s[30:31], s30, v0',
                    'v_add_nc_u32_e32 v11, v4, v11', 's_bcnt1_i32_b64 s21, s[30:31]'],
    # A carry out that replaces an addend.
    'carry_source': ['s_mov_b32 s30, 0xfffffc00', 'v_add_co_u32 v10, s[30:31], s30, v0',
                     's_bcnt1_i32_b64 s20, s[30:31]', 'v_add_co_ci_u32_e64 v11, s[32:33], v1, 7, s[30:31]',
                     's_bcnt1_i32_b64 s21, s[32:33]'],
    # VCC holds two numbers, and the last instruction replaces them with a mask.
    'vcc_source': ['s_mov_b32 vcc_lo, 0x3e8', 's_mov_b32 vcc_hi, 0x5dc', 'v_add_nc_u32_e32 v10, vcc_lo, v0',
                   'v_cmp_lt_u32_e64 s[30:31], vcc_lo, v0', 's_bcnt1_i32_b64 s20, s[30:31]',
                   'v_cndmask_b32_e64 v11, vcc_hi, v0, s[30:31]', 'v_cmp_lt_u32_e32 vcc, vcc_hi, v0',
                   's_bcnt1_i32_b64 s21, vcc', 'v_cndmask_b32_e32 v10, 5, v10, vcc'],
    'mbcnt': ['v_cmp_lt_u32_e64 s[30:31], 0x3e8, v0', 'v_mbcnt_lo_u32_b32 v10, s30, 100', 'v_mbcnt_hi_u32_b32 v10, s31, v10',
              'v_mbcnt_lo_u32_b32 v11, -1, 0', 'v_mbcnt_hi_u32_b32 v11, -1, v11'],
    'waterfall': ['v_and_b32_e32 v4, 7, v0', 's_mov_b64 s[10:11], exec', ('label', 'again'),
                  'v_readfirstlane_b32 s20, v4', 'v_cmp_eq_u32_e32 vcc, s20, v4', 's_and_saveexec_b64 s[12:13], vcc',
                  's_bcnt1_i32_b64 s14, exec', 'v_mbcnt_lo_u32_b32 v5, exec_lo, 0', 'v_mbcnt_hi_u32_b32 v5, exec_hi, v5',
                  'v_lshlrev_b32_e32 v6, 8, v10', 'v_add_nc_u32_e32 v10, v6, v5', 'v_add_nc_u32_e32 v11, s14, v11',
                  's_add_u32 s21, s21, 1', 's_andn2_b64 exec, s[12:13], exec', ('branch', 's_cbranch_execnz', 'again'),
                  's_mov_b64 exec, s[10:11]'],
    # RDNA2's compare-to-EXEC leaves VCC alone, including the bits of lanes it turns off.
    # Lanes another mask already turned off keep their VCC bits too.
    'cmpx_vcc': ['v_cmp_lt_u32_e32 vcc, 0x3e8, v0', 'v_cmp_lt_u32_e64 s[30:31], v0, 0x5dc',
                 's_and_saveexec_b64 s[10:11], s[30:31]', 'v_cmpx_lt_u32_e32 0x64, v0', 'v_add_nc_u32_e32 v11, 1, v0',
                 's_mov_b64 exec, s[10:11]', 'v_cndmask_b32_e32 v10, 5, v0, vcc', 's_bcnt1_i32_b64 s20, vcc',
                 's_bcnt1_i32_b64 s21, exec'],
    'cmpx_carry': ['v_cmpx_lt_u32_e32 0x64, v0', 'v_add_co_u32 v10, s[30:31], v0, 0xfffffc00',
                   'v_add_co_ci_u32_e64 v11, s[32:33], v1, 7, s[30:31]', 's_bcnt1_i32_b64 s20, s[30:31]',
                   's_bcnt1_i32_b64 s21, exec'],
    'lanes': ['v_readlane_b32 s20, v0, 3', 'v_readlane_b32 s14, v0, 47', 's_add_u32 s20, s20, s14',
              'v_writelane_b32 v10, s14, 5', 'v_writelane_b32 v10, s20, 40', 'v_readfirstlane_b32 s21, v1',
              'v_readlane_b32 s15, v1, s21', 'v_add_nc_u32_e32 v11, s15, v0'],
    'dpp8': ['v_mov_b32_e32 v10, 11', 'v_mov_b32_e32 v11, 22', 'v_add_nc_u32 v10, v0, v1 dpp8:[1,0,3,2,5,4,7,6]',
             'v_max_u32 v11, v0, v0 dpp8:[7,7,7,7,7,7,7,7]'],
    'row_shift': ['v_mov_b32_e32 v10, 11', 'v_mov_b32_e32 v11, 22',
                  'v_mov_b32_dpp v10, v0 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1',
                  'v_mov_b32_dpp v11, v0 row_shl:3 row_mask:0xf bank_mask:0xf'],
    'row_masks': ['v_mov_b32_e32 v10, 11', 'v_mov_b32_e32 v11, 22',
                  'v_add_nc_u32_dpp v10, v0, v1 row_ror:5 row_mask:0xa bank_mask:0xf',
                  'v_or_b32_dpp v11, v0, v1 quad_perm:[3,2,1,0] row_mask:0xf bank_mask:0x5'],
    'permlane': ['v_mov_b32_e32 v10, 11', 'v_mov_b32_e32 v11, 22', 's_mov_b32 s30, 0x76543210', 's_mov_b32 s31, 0xfedcba98',
                 'v_permlanex16_b32 v10, v0, s30, s31', 's_mov_b32 s30, 0', 'v_permlanex16_b32 v11, v0, s30, s30'],
    'swizzle': ['v_mov_b32_e32 v10, 11', 'v_mov_b32_e32 v11, 22', 'v_cmp_lt_u32_e32 vcc, 0x3e8, v0',
                's_and_saveexec_b64 s[10:11], vcc', 'ds_swizzle_b32 v10, v0 offset:0x801b',
                'ds_swizzle_b32 v11, v0 offset:0x041f', 's_mov_b64 exec, s[10:11]'],
    'empty': ['v_cmpx_lt_u32_e32 0x100000, v0', ('branch', 's_cbranch_execz', 'skip'), 's_mov_b32 s20, 9',
              ('label', 'skip'), 'v_cmp_lt_u32_e32 vcc, 0, v1', ('branch', 's_cbranch_vccz', 'done'),
              's_mov_b32 s21, 4', ('label', 'done'), 'v_readfirstlane_b32 s14, v1', 'v_mov_b32_e32 v10, 1'],
    'dispatch': ['v_cmp_lt_u32_e32 vcc, 0x3e8, v0', 'v_mov_b32_e32 v10, 0', 's_mov_b32 s20, 0', 's_mov_b32 s21, 0', 's_mov_b32 s22, 0',
                 ('label', 'outer'), 's_add_u32 s20, s20, 1', ('label', 'inner'), ('branch', 's_cbranch_vccz', 'quiet'),
                 's_add_u32 s21, s21, 1', ('label', 'quiet'), 's_and_saveexec_b64 s[10:11], vcc', ('branch', 's_cbranch_execz', 'none'),
                 'v_readfirstlane_b32 s14, v0', 'v_add_nc_u32_e32 v10, s14, v10', ('label', 'none'), 's_mov_b64 exec, s[10:11]',
                 's_add_u32 s22, s22, 1', 's_cmp_lt_u32 s20, 3', ('branch', 's_cbranch_scc1', 'outer'),
                 's_cmp_lt_u32 s22, 6', ('branch', 's_cbranch_scc1', 'inner')],
    # Every lane publishes a value, waits, then reads one from the other half of the wave.
    'shared': ['v_mov_b32_e32 v10, 11', 'v_mov_b32_e32 v11, 22', 'v_lshlrev_b32_e32 v4, 2, v1', 'ds_write_b32 v4, v0', 's_barrier',
               'v_xor_b32_e32 v5, 63, v1', 'v_lshlrev_b32_e32 v5, 2, v5', 'ds_read_b32 v10, v5', 's_barrier',
               'v_mov_b32_e32 v6, 0x400', 'v_mov_b32_e32 v7, 0', 'ds_write_b32 v6, v7', 's_barrier', 'ds_add_u32 v6, v1', 's_barrier',
               'ds_read_b32 v11, v6'],
    'masks': ['v_cmp_lt_u32_e32 vcc, 0x3e8, v0', 's_not_b64 s[14:15], vcc', 's_and_b64 s[14:15], s[14:15], exec',
              's_bcnt1_i32_b64 s20, s[14:15]', 's_ff1_i32_b64 s21, s[14:15]', 's_or_saveexec_b64 s[10:11], -1',
              'v_cndmask_b32_e64 v10, 0, v1, s[14:15]', 's_mov_b64 exec, s[10:11]', 'v_add_nc_u32_e32 v11, 1, v1'],
    # Lanes are served in groups that share a value, and each group exchanges within its quads.
    'swizzle_loop': ['v_and_b32_e32 v4, 3, v0', 's_mov_b64 s[10:11], exec', ('label', 'again'),
                     'v_readfirstlane_b32 s20, v4', 'v_cmp_eq_u32_e32 vcc, s20, v4', 's_and_saveexec_b64 s[12:13], vcc',
                     'ds_swizzle_b32 v5, v0 offset:0x801b', 'v_add_nc_u32_e32 v10, v5, v10', 'v_mov_b32_e32 v11, v5',
                     's_add_u32 s21, s21, 1', 's_andn2_b64 exec, s[12:13], exec', ('branch', 's_cbranch_execnz', 'again'),
                     's_mov_b64 exec, s[10:11]'],
    # An inclusive prefix sum over the wave: within each row, then each row hands its
    # total to the next through a permute that reads lanes outside EXEC.
    'row_scan': ['s_or_saveexec_b64 s[10:11], -1', 'v_cndmask_b32_e64 v10, 0, v0, s[10:11]',
                 'v_add_nc_u32_dpp v10, v10, v10 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1',
                 'v_add_nc_u32_dpp v10, v10, v10 row_shr:2 row_mask:0xf bank_mask:0xf',
                 'v_add_nc_u32_dpp v10, v10, v10 row_shr:4 row_mask:0xf bank_mask:0xf',
                 'v_add_nc_u32_dpp v10, v10, v10 row_shr:8 row_mask:0xf bank_mask:0xf',
                 's_mov_b32 exec_lo, 0xffff0000', 's_mov_b32 exec_hi, 0xffff0000',
                 'v_permlanex16_b32 v11, v10, -1, -1 op_sel:[1,0]', 'v_add_nc_u32_e32 v10, v11, v10',
                 'v_readlane_b32 s20, v10, 31', 's_mov_b64 exec, s[10:11]', 's_bcnt1_i32_b64 s21, exec'],
    # The same permute where a lane outside EXEC supplies zero, and where it supplies nothing.
    'permlane_inactive': ['v_mov_b32_e32 v10, 11', 'v_mov_b32_e32 v11, 22', 's_mov_b32 s30, 0x76543210',
                          's_mov_b32 s31, 0xfedcba98', 'v_permlanex16_b32 v10, v0, s30, s31 op_sel:[0,1]',
                          'v_permlane16_b32 v11, v0, s31, s30 op_sel:[1,1]'],
    # A small array kept in registers v20 to v27: each lane reads and writes the element
    # its index names, one index value at a time through M0.
    'relative': ['v_and_b32_e32 v4, 3, v0', 'v_mov_b32_e32 v20, v1', 'v_add_nc_u32_e32 v21, 0x64, v1',
                 'v_lshlrev_b32_e32 v22, 8, v1', 'v_xor_b32_e32 v23, v0, v1', 's_mov_b64 s[10:11], exec',
                 ('label', 'again'), 'v_readfirstlane_b32 s20, v4', 'v_cmp_eq_u32_e32 vcc, s20, v4',
                 's_and_saveexec_b64 s[12:13], vcc', 's_mov_b32 m0, s20', 'v_movrels_b32 v10, v20',
                 'v_movreld_b32 v24, v0', 's_andn2_b64 exec, s[12:13], exec', ('branch', 's_cbranch_execnz', 'again'),
                 's_mov_b64 exec, s[10:11]', 's_mov_b32 m0, 1', 'v_movrelsd_b32 v5, v24',
                 'v_xor_b32_e32 v11, v24, v25', 'v_add_nc_u32_e32 v5, v26, v27', 'v_add_nc_u32_e32 v11, v11, v5',
                 'v_add_nc_u32_e32 v11, v11, v6', 's_mov_b32 s21, m0'],
    # A texture taken at a run-time heap index: the descriptor is copied to vector
    # registers and a waterfall reads it back to load from it. The check stands a
    # function of the heap index and the coordinate in for the heap (see `instrument`).
    'heap_waterfall': ['v_readfirstlane_b32 s24, v2', 's_and_b32 s24, s24, 255', 's_lshl_b32 s24, s24, 5',
                       'v_and_b32_e32 v4, 63, v1', 'v_and_b32_e32 v5, 7, v0',
                       's_load_dwordx8 s[12:19], s[10:11], s24',
                       *(f'v_mov_b32_e32 v{50 + k}, s{12 + k}' for k in range(8)),
                       's_mov_b64 s[2:3], exec', ('label', 'again'),
                       *(f'v_readfirstlane_b32 s{32 + k}, v{50 + k}' for k in range(8)),
                       'v_cmp_eq_u64_e32 vcc, s[32:33], v[50:51]', 'v_cmp_eq_u64_e64 s[0:1], s[34:35], v[52:53]',
                       's_and_b64 s[0:1], vcc, s[0:1]', 's_and_saveexec_b64 s[0:1], s[0:1]',
                       'image_load v10, v[4:5], s[32:39] dmask:0x1 dim:SQ_RSRC_IMG_2D',
                       's_xor_b64 exec, exec, s[0:1]', ('branch', 's_cbranch_execnz', 'again'),
                       's_mov_b64 exec, s[2:3]', 'v_mov_b32_e32 v11, v50', 's_mov_b32 s20, s32',
                       's_bcnt1_i32_b64 s21, exec'],
    # A sum over all 64 lanes, as a console compiler reduces a wave: lanes outside
    # EXEC add zero, groups of eight, rows, the two rows of a half, the two halves.
    'reduce': ['s_or_saveexec_b64 s[10:11], -1', 'v_cndmask_b32_e64 v10, 0, v0, s[10:11]',
               'v_add_nc_u32 v10, v10, v10 dpp8:[1,0,3,2,5,4,7,6]', 'v_add_nc_u32 v10, v10, v10 dpp8:[2,3,0,1,6,7,4,5]',
               'v_add_nc_u32 v10, v10, v10 dpp8:[4,5,6,7,0,1,2,3]',
               'v_add_nc_u32_dpp v10, v10, v10 row_ror:8 row_mask:0xf bank_mask:0xf', 's_mov_b32 s30, 0',
               'v_permlanex16_b32 v11, v10, s30, s30', 'v_add_nc_u32_e32 v10, v11, v10', 'v_readlane_b32 s14, v10, 32',
               'v_add_nc_u32_e32 v10, s14, v10', 'v_readlane_b32 s20, v10, 0', 's_mov_b64 exec, s[10:11]',
               's_bcnt1_i32_b64 s21, exec'],
}


def assemble(llvm_mc, lines):
    result = subprocess.run([str(llvm_mc), "-triple=amdgcn-amd-amdhsa", "-mcpu=gfx1030",
                             "-mattr=-wavefrontsize32,+wavefrontsize64", "-show-encoding"],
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


def split(text):
    return [t for t in re.split(r',\s*(?![^\[]*\])', text) if t]


class Wave:
    """One console wave: shared scalars and masks, per-lane vector registers."""
    def __init__(self, inputs, group, started=64):
        self.s = [0] * 128
        # Lanes past the group's threads hold registers but never start.
        self.vcc, self.exec, self.scc, self.m0 = 0, (1 << started) - 1, 0, 0
        self.lds = {}
        self.v = [[0] * 64 for _ in range(64)]
        self.v[0], self.v[1], self.v[2] = list(inputs), list(range(64)), [group] * 64

    def scalar(self, token, wide=False):
        if token == 'exec': return self.exec
        if token == 'vcc': return self.vcc
        if token == 'm0': return self.m0
        if token == 'exec_lo': return self.exec & M32
        if token == 'exec_hi': return self.exec >> 32
        if token == 'vcc_lo': return self.vcc & M32
        if token == 'vcc_hi': return self.vcc >> 32
        if m := re.fullmatch(r's\[(\d+):(\d+)\]', token): return self.s[int(m[1])] | self.s[int(m[2])] << 32
        if m := re.fullmatch(r's(\d+)', token):
            n = int(m[1]); return self.s[n] | (self.s[n + 1] << 32 if wide else 0)
        value = int(token, 0)
        return value & (M64 if wide else M32)

    def store(self, token, value):
        if token == 'exec': self.exec = value & M64
        elif token == 'exec_lo': self.exec = self.exec & ~M32 | value & M32
        elif token == 'exec_hi': self.exec = self.exec & M32 | (value & M32) << 32
        elif token == 'vcc': self.vcc = value & M64
        elif token == 'vcc_lo': self.vcc = self.vcc & ~M32 | value & M32
        elif token == 'vcc_hi': self.vcc = self.vcc & M32 | (value & M32) << 32
        elif token == 'm0': self.m0 = value & M32
        elif m := re.fullmatch(r's\[(\d+):(\d+)\]', token):
            self.s[int(m[1])], self.s[int(m[2])] = value & M32, (value >> 32) & M32
        else: self.s[int(token[1:])] = value & M32

    def value(self, token, lane):
        if m := re.fullmatch(r'v(\d+)', token): return self.v[int(m[1])][lane]
        if m := re.fullmatch(r'v\[(\d+):(\d+)\]', token): return self.v[int(m[1])][lane] | self.v[int(m[2])][lane] << 32
        return self.scalar(token)

    def active(self, lane): return (self.exec >> lane) & 1


def step(w, text):
    """Execute one instruction. DPP modifiers choose which lane the first source comes from."""
    modifiers = {}
    if m := re.search(r' dpp8:\[([\d,]+)\]', text):
        modifiers['dpp8'] = [int(x) for x in m[1].split(',')]; text = text[:m.start()]
    elif '_dpp ' in text:
        body = re.search(r' (row_shr|row_shl|row_ror|quad_perm):', text)
        tail, text = text[body.start():], text[:body.start()]
        modifiers['dpp16'] = dict(re.findall(r'(\w+):(\[[\d,]+\]|\w+)', tail))
    name, _, rest = text.partition(' ')
    if name == 's_barrier': return
    ops = split(rest)
    base = re.sub(r'_(e32|e64|dpp)$', '', name)
    if base.startswith('s_'):
        if base in ('s_mov_b32', 's_mov_b64'): w.store(ops[0], w.scalar(ops[1], base.endswith('64')))
        elif base == 's_add_u32':
            total = w.scalar(ops[1]) + w.scalar(ops[2]); w.store(ops[0], total); w.scc = int(total > M32)
        elif base == 's_bcnt1_i32_b64':
            n = bin(w.scalar(ops[1], True)).count('1'); w.store(ops[0], n); w.scc = int(n != 0)
        elif base == 's_barrier': pass
        elif base == 's_cmp_lt_u32': w.scc = int(w.scalar(ops[0]) < w.scalar(ops[1]))
        elif base == 's_ff1_i32_b64':
            x = w.scalar(ops[1], True); w.store(ops[0], ((x & -x).bit_length() - 1) & M32)
        elif base == 's_not_b64':
            x = ~w.scalar(ops[1], True) & M64; w.store(ops[0], x); w.scc = int(x != 0)
        elif base in ('s_and_b32', 's_lshl_b32'):
            a, b = w.scalar(ops[1]), w.scalar(ops[2])
            x = a & b if base == 's_and_b32' else a << (b & 31)
            w.store(ops[0], x); w.scc = int(x & M32 != 0)
        elif base == 's_load_dwordx4':
            w.store('s' + re.match(r's\[(\d+)', ops[0])[1], w.scalar(ops[2]) >> 4)
        elif base == 's_load_dwordx8':
            # The translation keeps a heap descriptor as its index, in the first word.
            w.store('s' + re.match(r's\[(\d+)', ops[0])[1], w.scalar(ops[2]) >> 5)
        elif base in ('s_and_b64', 's_or_b64', 's_andn2_b64', 's_xor_b64'):
            a, b = w.scalar(ops[1], True), w.scalar(ops[2], True)
            x = a & b if base == 's_and_b64' else a | b if base == 's_or_b64' else a ^ b if base == 's_xor_b64' else a & ~b & M64
            w.store(ops[0], x); w.scc = int(x != 0)
        elif base in ('s_and_saveexec_b64', 's_or_saveexec_b64'):
            source, old = w.scalar(ops[1], True), w.exec
            w.store(ops[0], old); w.exec = source & old if 'and' in base else source | old; w.scc = int(w.exec != 0)
        else: raise ValueError('model lacks ' + name)
        return
    if base == 'ds_swizzle_b32':
        off = int(re.search(r'offset:(\S+)', ops[1])[1], 0)
        src = ops[1].split()[0]
        old = [w.value(src, l) if w.active(l) else 0 for l in range(64)]
        for l in range(64):
            if not w.active(l): continue
            if off & 0x8000:
                partner = (l & ~3) | (((off & 0xff) >> (2 * (l & 3))) & 3)
            else:
                partner = (l & ~31) | (((l & (off & 31)) | ((off >> 5) & 31)) ^ ((off >> 10) & 31))
            w.v[int(ops[0][1:])][l] = old[partner]
        return
    if base == 'image_sample':
        # The hardware differences the lanes of a quad, whether or not EXEC has them.
        x, y = (int(n) for n in re.fullmatch(r'v\[(\d+):(\d+)\]', ops[1]).groups())
        at = [(number(w.v[x][l]), number(w.v[y][l])) for l in range(64)]
        first = int(re.match(r'v\[?(\d+)', ops[0])[1])
        for l in range(64):
            if not w.active(l): continue
            slope = lambda k, step: at[l | step][k] - at[l & ~step][k]
            w.v[first][l] = bits(slope(0, 1) + 16 * slope(0, 2) + 256 * slope(1, 1) + 4096 * slope(1, 2))
            w.v[first + 1][l] = bits(at[l][0] + 256 * at[l][1])
        return
    if base == 'image_load':
        slot = w.scalar('s' + re.match(r's\[(\d+)', ops[2])[1])
        x, y = (int(n) for n in re.fullmatch(r'v\[(\d+):(\d+)\]', ops[1]).groups())
        for l in range(64):
            if w.active(l): w.v[int(ops[0][1:])][l] = heap_texel(slot, w.v[x][l], w.v[y][l])
        return
    if base.startswith('ds_'):
        # One wave per group: its lanes are all of the group.
        for l in range(64):
            if not w.active(l): continue
            if base == 'ds_write_b32': w.lds[w.value(ops[0], l)] = w.value(ops[1], l)
            elif base == 'ds_add_u32':
                a = w.value(ops[0], l); w.lds[a] = (w.lds.get(a, 0) + w.value(ops[1], l)) & M32
        if base == 'ds_read_b32':
            for l in range(64):
                if w.active(l): w.v[int(ops[0][1:])][l] = w.lds.get(w.value(ops[1], l), 0)
        return
    if base == 'v_readfirstlane_b32':
        lane = next((l for l in range(64) if w.active(l)), 0); w.store(ops[0], w.value(ops[1], lane)); return
    if base == 'v_readlane_b32':
        w.store(ops[0], w.value(ops[1], w.scalar(ops[2]) & 63)); return
    if base == 'v_writelane_b32':
        w.v[int(ops[0][1:])][w.scalar(ops[2]) & 63] = w.scalar(ops[1]); return
    if base.startswith('v_cmp'):
        cmpx = base.startswith('v_cmpx')
        if cmpx: dst, a, b = 'exec', ops[-2], ops[-1]
        else: dst, a, b = ops
        test = {'lt': lambda x, y: x < y, 'eq': lambda x, y: x == y, 'ne': lambda x, y: x != y}[base.split('_')[2]]
        mask = sum(1 << l for l in range(64) if w.active(l) and test(w.value(a, l), w.value(b, l)))
        w.store(dst, mask); return
    if base in ('v_movrels_b32', 'v_movreld_b32', 'v_movrelsd_b32'):
        to, source = int(ops[0][1:]), int(ops[1][1:])
        if base != 'v_movrels_b32': to = (to + w.m0) & 255
        if base != 'v_movreld_b32': source = (source + w.m0) & 255
        old = list(w.v[source])
        for l in range(64):
            if w.active(l): w.v[to][l] = old[l]
        return
    if base in ('v_permlane16_b32', 'v_permlanex16_b32'):
        modifiers = re.search(r' op_sel:\[(\d),(\d)\]', ops[3])
        fetch_inactive, zero_inactive = (int(n) for n in modifiers.groups()) if modifiers else (0, 0)
        low, high = w.scalar(ops[2]), w.scalar(ops[3].split()[0]); old = [w.value(ops[1], l) for l in range(64)]
        for l in range(64):
            i = l & 15; sel = ((low if i < 8 else high) >> (4 * (i & 7))) & 15
            source = ((l & ~15) ^ (16 if base == 'v_permlanex16_b32' else 0)) | sel
            if not w.active(l): continue
            if fetch_inactive or w.active(source): w.v[int(ops[0][1:])][l] = old[source]
            elif zero_inactive: w.v[int(ops[0][1:])][l] = 0
        return
    if base in ('v_add_f64', 'v_cvt_f64_u32'):
        first = int(re.match(r'v\[(\d+)', ops[0])[1])
        for l in range(64):
            if not w.active(l): continue
            terms = [w.value(op, l) for op in ops[1:]]
            total = float(terms[0]) if base == 'v_cvt_f64_u32' else sum(double(term) for term in terms)
            w.v[first][l], w.v[first + 1][l] = struct.unpack('<2I', struct.pack('<d', total))
        return
    dst = int(ops[0][1:])
    if base in ('v_add_co_u32', 'v_add_co_ci_u32'):
        carry_out, a, b = ops[1], ops[2], ops[3]
        carry_in = w.scalar(ops[4], True) if base == 'v_add_co_ci_u32' else 0
        mask = 0
        for l in range(64):
            if w.active(l):
                total = w.value(a, l) + w.value(b, l) + ((carry_in >> l) & 1)
                w.v[dst][l] = total & M32; mask |= int(total > M32) << l
        w.store(carry_out, mask); return
    first = [w.value(ops[1], l) for l in range(64)]
    others = [[w.value(op, l) for l in range(64)] for op in ops[2:] if op != 'vcc']
    select = w.vcc if base == 'v_cndmask_b32' and (len(ops) < 4 or ops[3] == 'vcc') else (
        w.scalar(ops[3], True) if base == 'v_cndmask_b32' else 0)
    results = {}
    for l in range(64):
        if not w.active(l): continue
        a = first[l]
        if 'dpp8' in modifiers:
            source = (l & ~7) | modifiers['dpp8'][l & 7]
            a = first[source] if w.active(source) else 0
        if 'dpp16' in modifiers:
            m = modifiers['dpp16']
            rows, banks = int(m.get('row_mask', '0xf'), 0), int(m.get('bank_mask', '0xf'), 0)
            zero = int(m.get('bound_ctrl', '0'), 0)
            position = l & 15; inside = True
            if 'row_shr' in m: n = int(m['row_shr']); inside = position >= n; source = l - n
            elif 'row_shl' in m: n = int(m['row_shl']); inside = position + n < 16; source = l + n
            elif 'row_ror' in m: n = int(m['row_ror']); source = (l & ~15) | ((position - n) & 15)
            else: source = (l & ~3) | [int(x) for x in m['quad_perm'].strip('[]').split(',')][l & 3]
            valid = inside and bool(w.active(source & 63))
            if not (rows >> (l >> 4)) & (banks >> (l & 3)) & 1 or not (valid or zero): continue
            a = first[source] if valid else 0
        x = [o[l] for o in others]
        results[l] = {'v_mov_b32': lambda: a, 'v_add_nc_u32': lambda: a + x[0], 'v_add_f16': lambda: half_add(a, x[0]),
                      'v_sub_nc_u32': lambda: a - x[0], 'v_and_b32': lambda: a & x[0],
                      'v_or_b32': lambda: a | x[0], 'v_xor_b32': lambda: a ^ x[0], 'v_max_u32': lambda: max(a, x[0]),
                      'v_lshlrev_b32': lambda: x[0] << (a & 31), 'v_lshrrev_b32': lambda: x[0] >> (a & 31),
                      'v_cndmask_b32': lambda: x[0] if (select >> l) & 1 else a,
                      'v_cvt_f32_u32': lambda: bits(a),
                      'v_cvt_f32_f64': lambda: bits(double(a)),
                      'v_mbcnt_lo_u32_b32': lambda: x[0] + bin(a & ((1 << min(l, 32)) - 1)).count('1'),
                      'v_mbcnt_hi_u32_b32': lambda: x[0] + bin(a & ((1 << max(l - 32, 0)) - 1)).count('1')}[base]() & M32
    for l, result in results.items(): w.v[dst][l] = result


def heap_texel(slot, x, y):
    """The bits of the value the stand-in heap returns for a texel: exact in a float."""
    return struct.unpack('<I', struct.pack('<f', float(slot * 4096 + x * 64 + y)))[0]


HEAP = ('struct TBHeapTexture { uint slot; float4 Load(int3 at) '
        '{ return float4(float(slot * 4096u + uint(at.x) * 64u + uint(at.y)), 0.0, 0.0, 0.0); }\n'
        '    float4 Sample(uint sampler, float2 at) { return float4(ddx_fine(at.x) + 16.0 * ddy_fine(at.x) '
        '+ 256.0 * ddx_fine(at.y) + 4096.0 * ddy_fine(at.y), at.x + 256.0 * at.y, 0.0, 0.0); } };\n'
        'TBHeapTexture tb_heap_texture(uint slot) { TBHeapTexture texture; texture.slot = slot; return texture; }\n')


def model(items, inputs, group, started=64, threads=None):
    w = Wave(inputs, group, started)
    if threads:
        w.v[0], w.v[1], w.v[2] = [t[0] for t in threads], [t[1] for t in threads], [0] * 64
    labels = {item[1]: at for at, item in enumerate(items) if not isinstance(item, str) and item[0] == 'label'}
    at = steps = 0
    while at < len(items):
        item = items[at]; at += 1
        if item == 's_endpgm': break
        if isinstance(item, str): step(w, item)
        elif item[0] == 'branch':
            taken = {'s_cbranch_execz': w.exec == 0, 's_cbranch_execnz': w.exec != 0, 's_cbranch_vccz': w.vcc == 0,
                     's_cbranch_vccnz': w.vcc != 0, 's_cbranch_scc0': w.scc == 0, 's_cbranch_scc1': w.scc == 1}[item[1]]
            if taken: at = labels[item[2]]
        steps += 1
        assert steps < 10000, 'model did not finish'
    return [[w.v[int(r[1:])][l] if r[0] == 'v' else w.s[int(r[1:])] for r in OUTPUTS] for l in range(64)]


def model_group(items, inputs, first_wave, threads):
    """Cooperate at barriers; each guest wave keeps its own PC and scalars."""
    waves = [Wave(inputs[n:n+64], first_wave+n//64) for n in range(0, threads, 64)]
    shared, positions = {}, [0] * len(waves)
    for wave in waves:
        wave.lds = shared
    labels = {item[1]: at for at, item in enumerate(items) if not isinstance(item, str) and item[0] == 'label'}
    steps = 0
    while True:
        stopped = []
        for index, wave in enumerate(waves):
            at = positions[index]
            while at < len(items):
                item = items[at]
                at += 1
                if item == 's_barrier':
                    break
                if item == 's_endpgm':
                    at = len(items)
                    continue
                if isinstance(item, str):
                    step(wave, item)
                elif item[0] == 'branch':
                    taken = {'s_cbranch_execz': wave.exec == 0, 's_cbranch_execnz': wave.exec != 0,
                             's_cbranch_vccz': wave.vcc == 0, 's_cbranch_vccnz': wave.vcc != 0,
                             's_cbranch_scc0': wave.scc == 0, 's_cbranch_scc1': wave.scc == 1}[item[1]]
                    if taken:
                        at = labels[item[2]]
                steps += 1
                if steps >= 10000 * len(waves):
                    raise ValueError('group model did not finish')
            else:
                stopped.append(None)
                positions[index] = at
                continue
            stopped.append(at-1)
            positions[index] = at
        if all(at is None for at in stopped):
            break
        if len(set(stopped)) != 1:
            raise ValueError('guest waves did not rendezvous at the same barrier')
    return [[[w.v[int(r[1:])][lane] if r[0] == 'v' else w.s[int(r[1:])] for r in OUTPUTS]
             for lane in range(64)] for w in waves]


def readlane_loop_reference(data, limit):
    """Closed-form SCC reference, independently checked against the interpreter."""
    first = data[63] & 7
    trips = max(1, limit-first)
    last = first+trips
    total = (first+1+last)*trips//2
    return [[(0x12345678+total) & M32 if word >> 31 else 0x12345678,
             trips if word >> 31 else 0x76543210, last, trips] for word in data]


def row_scan64_reference(data):
    """Exclusive sums from the input, without interpreting DPP or EXEC moves.

    The permute leaves each upper row's preceding-row total in v11. Its other
    lanes keep their sentinel, until the final masked move writes active lanes.
    All arithmetic wraps at 32 bits, including the two scalar lane readbacks.
    """
    values = [word & 0x7fffffff if word >> 31 else 0 for word in data]
    prefix = [0]
    for value in values:
        prefix.append((prefix[-1] + value) & M32)
    return [[prefix[lane], values[lane] if word >> 31 else
             (sum(values[lane//32*32:lane//32*32+16]) & M32 if lane & 16 else 0x76543210),
             prefix[32], prefix[63]] for lane, word in enumerate(data)]


def instrument(hlsl, threads, own_threads=False):
    start = re.search(r'^    s\d+ = gid\.x; s\d+ = gid\.y; s\d+ = gid\.z;\n', hlsl, re.M)
    assert start and '[WaveSize(32)]' in hlsl, 'unexpected prologue'
    # A group holds whole console waves, or the started half of one.
    index = [f'(gid.x * {max(threads, 64)}u + tb_first + tb_pair + {32 * h}u)' for h in (0, 1)]
    load = ''.join(f'    v0__[{h}] = tb_in.Load({index[h]} * 4u); v1__[{h}] = tb_pair + {32 * h}u; '
                   f'v2__[{h}] = {index[h]} / 64u;\n' for h in (0, 1))
    stores = ''
    for column, register in enumerate(OUTPUTS):
        for h in (0, 1):
            name = f'{register}__[{h}]' if register[0] == 'v' else register
            written = rf'\b{register}__\[\w+\] = ' if register[0] == 'v' else rf'\b{name} = '
            value = name if re.search(written, hlsl) else '0u'
            stores += f'    tb_out.Store(({index[h]} * 4u + {column}u) * 4u, {value});\n'
    # A program that reads its thread coordinates keeps the ones the translation gave it.
    hlsl = hlsl[:start.end()] + ('' if own_threads else load) + hlsl[start.end():]
    if 'ResourceDescriptorHeap' in hlsl:
        # The guest binds no heap. Each slot is a texture whose texels name the slot and the coordinate.
        hlsl = re.sub(r'Texture2D<float4> (tb_heap_\w+);', r'TBHeapTexture \1;', hlsl)
        hlsl = re.sub(r'SamplerState (\w+) = SamplerDescriptorHeap\[[^;]*\];', r'uint \1 = 0u;', hlsl)
        hlsl = HEAP + re.sub(r'ResourceDescriptorHeap\[([^\]]+)\]', r'tb_heap_texture(\1)', hlsl)
        assert 'ResourceDescriptorHeap' not in hlsl and 'Texture2D' not in hlsl, 'unexpected heap access'
    end = hlsl.rstrip().rfind('}')
    return ('ByteAddressBuffer tb_in : register(t0);\nRWByteAddressBuffer tb_out : register(u0);\n'
            + hlsl[:end] + stores + '}\n')


def inputs(rng):
    words = []
    for wave in range(WAVES):
        density = rng.choice((1.0, 1.0, 0.8, 0.3, 0.05))
        empty = rng.choice((None, None, None, None, 0, 1, 2))
        top = rng.choice((8, 2000, 2000, 2000, 0x7fffffff))
        for lane in range(64):
            on = empty != 2 and rng.random() < density and lane // 32 != empty
            words.append((int(on) << 31) | rng.randrange(top))
    return words


def selected():
    """Each program in one console wave per group, some in four, and most in part of one."""
    single = [(name, body, 64) for name, body in PROGRAMS.items()]
    four = [(f"{name}_x4", PROGRAMS[name], 256) for name in ("saveexec", "waterfall", "permlane", "dispatch")]
    # Shared memory nothing wrote is undefined, and half the lanes never write.
    half = [(f"{name}_half" if threads == 32 else f"{name}_part{threads}", body, threads)
            for threads in (32, 36, 48) for name, body in PROGRAMS.items() if name != "shared"]
    quads = [(name, QUADS, x * y) for name, (x, y) in QUAD_GROUPS.items()]
    automatic = [(f"auto_readlane_{kind}{'_shared' if shared else ''}_x{threads//64}",
                  readlane_loop_program(vcc=kind == 'vcc', shared=shared), threads)
                 for kind in ('scc', 'vcc') for shared in (False, True)
                 for threads in ((128, 256) if shared else (64, 128, 256))]
    long = [('auto_readlane_long_x1', readlane_loop_program(limit=65545), 64)]
    early = [('auto_readlane_early_x4', readlane_loop_program() +
              ['s_cmp_lt_u32 s21, 15', ('branch', 's_cbranch_scc1', 'exit'), 's_add_u32 s20, s20, 100',
               's_endpgm', ('label', 'exit'), 's_add_u32 s20, s20, 200'], 256)]
    masked = [(f'auto_readlane_masked_x{threads//64}', masked_readlane_loop_program(), threads)
              for threads in (64, 128, 256)]
    scans = [(f'auto_row_scan{"_console" if console else ""}_x{threads//64}', row_scan64_program(), threads)
             for console in (False, True) for threads in (64, 128, 256)]
    scans += [(f'auto_row_scan_loops_x{threads//64}', interleaved_loops() + row_scan64_program(), threads)
              for threads in (64, 128)]
    halves = [(f'auto_half_reduce_x{threads//64}', half_reduce_program(), threads) for threads in (64, 128, 256)]
    spills = [(f'auto_readlane_{name}_x{threads//64}', body, threads) for threads in (64, 128, 256)
              for name, body in (('spill', spill_loop_program()), ('spill_vector', spill_loop_program(vector=True)),
                                 ('f64', f64_sum_loop_program()))]
    return single + four + half + quads + automatic + long + early + masked + scans + halves + spills


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("emitter", "llvm-mc", "dxc", "dxv", "provider", "proton", "prefix", "compiler-dir", "work",
                 "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--only", choices=['automatic', 'long', 'row-scan', 'half-reduction'],
                        help="Run automatic selection, the long loop, exclusive scans, or binary16 reductions")
    args = parser.parse_args(argv)
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    rng = random.Random(11)
    with TemporaryDirectory(dir=work) as tmp:
        trial = Path(tmp)
        expected, shaders, cases = {}, {}, []
        for name, body, threads in selected():
            automatic = name.startswith('auto_')
            scan = name.startswith('auto_row_scan')
            half_reduce = name.startswith('auto_half_reduce')
            if args.only == 'half-reduction' and not half_reduce:
                continue
            if args.only == 'row-scan' and not scan:
                continue
            if args.only == 'long' and name != 'auto_readlane_long_x1':
                continue
            if args.only == 'automatic' and not automatic:
                continue
            shape = QUAD_GROUPS.get(name)
            items = body if shape else START + body
            native = words_of(args.llvm_mc, items)
            if name.startswith('auto_row_scan_console_'):
                # Console OP_SEL[3] does not select another source or change the
                # fetch-inactive flag; LLVM cannot spell this console bit.
                sites = [i for i, word in enumerate(native) if word == 0xd778080b]
                assert len(sites) == 1, 'unexpected scan permute encoding'
                native[sites[0]] |= 0x4000
            emitted = subprocess.check_output(
                [args.emitter.resolve(), *(["auto"] if automatic else []), *(["heap"] if name.startswith("heap_") else []),
                 f"{shape[0]}x{shape[1]}" if shape else str(threads),
                 *(f"{w:08x}" for w in native)],
                text=True, timeout=60)
            source, blob = trial / f"{name}.hlsl", trial / f"{name}.cso"
            source.write_text(instrument(emitted, threads, own_threads=bool(shape)))
            subprocess.run([args.dxc, "-T", "cs_6_6", "-E", "main", *COMPUTE_FLAGS, "-Fo", blob, source],
                           check=True, timeout=60, capture_output=True)
            subprocess.run([args.dxv, blob], check=True, timeout=60, capture_output=True)
            shaders[name] = dict(hlsl_sha256=digest(source), dxil_sha256=digest(blob),
                                 selection='normal translate' if automatic else 'explicit paired API',
                                 reference='exclusive sum of inputs' if scan else
                                 'balanced binary16 pair sums' if half_reduce else 'console instruction model')
            data = inputs(rng)
            if half_reduce:
                finite = [0, 0x8000, 1, 0x3ff, 0x400, 0x1000, 0x3c00, 0x3c01, 0x3c02, 0xbc00, 0x2800, 0xa800]
                data = [(word & 0x80000000) | rng.choice(finite) for word in data]
                # Positive-only and negative-only overflow, with no inf-inf NaN
                # whose payload is not specified by the arithmetic oracle.
                data[-128:] = [0x80007bff]*64 + [0x8000fbff]*64
            if automatic:
                # Adjacent waves have different lane-63 bounds, including
                # empty/full, low/high-only and sparse EXEC masks.
                masks = [M64, 0, 1, 1 << 63, M32, M32 << 32, 0xaaaaaaaaaaaaaaaa, 0x5555555555555555]
                for wave in range(WAVES):
                    if wave < len(masks):
                        for lane in range(64):
                            index = wave*64+lane
                            data[index] = (data[index] & 0x7fffffff) | ((masks[wave] >> lane & 1) << 31)
                    if name.startswith('auto_readlane_'):
                        data[wave*64+63] = (data[wave*64+63] & 0x80000000) | (wave % 8)
            # Every lane publishes before any reads in the shared memory program.
            if name.startswith("shared"):
                data = [word | 0x80000000 for word in data]
            (trial / f"{name}.input").write_bytes(struct.pack(f"<{len(data)}I", *data))
            waves = max(threads, 64) // 64
            if scan:
                expected[name] = [row_scan64_reference(data[w*64:w*64+64]) for w in range(WAVES)]
            elif half_reduce:
                expected[name] = [half_reduce_reference(data[w*64:w*64+64]) for w in range(WAVES)]
            elif name == 'auto_readlane_long_x1':
                expected[name] = [readlane_loop_reference(data[w*64:w*64+64], 65545) for w in range(WAVES)]
            elif automatic:
                expected[name] = [wave for first in range(0, WAVES, waves)
                                  for wave in model_group(items, data[first*64:(first+waves)*64], first, threads)]
            else:
                expected[name] = [model(items, data[w * 64:w * 64 + 64], w, min(threads, 64),
                                        shape and [thread_of(w % waves * 64 + l, *shape) for l in range(64)])
                                  for w in range(WAVES)]
            cases.append(f"{name} {name} {name}.input {WAVES * 64 // max(threads, 64)} {WAVES * 64}\n")
        (trial / "cases.txt").write_text("".join(cases))
        exe, status, fields = run_gpu_guest(
            ROOT / "tools/reference/independent-shaders/wave_pairs.cpp", "wave-pairs.exe", trial, work,
            args.proton.resolve(), args.prefix, args.provider, args.compiler_dir)
        wrong, compared = {}, 0
        for name, waves in expected.items():
            path = trial / f"{name}.bin"
            actual = path.read_bytes() if path.is_file() else b""
            if len(actual) != WAVES * 64 * 16:
                wrong[name] = "no readback"
                continue
            got = struct.unpack(f"<{WAVES * 256}I", actual)
            compared += len(got)
            for index, value in enumerate(got):
                wave, lane, column = index // 256, index // 4 % 64, index % 4
                if value != waves[wave][lane][column]:
                    wrong[name] = dict(wave=wave, lane=lane, register=OUTPUTS[column], got=value,
                                       wanted=waves[wave][lane][column])
                    break
        passed = status == 0 and fields.get("adapter") == args.adapter and not wrong
        report = dict(passed=passed, scope="Synthetic wave64 programs on 32-lane host waves",
                      adapter=fields.get("adapter"), guest_exit=status, cases=len(expected),
                      compared_words=compared, expected_words=len(expected) * WAVES * 256, wrong=wrong, shaders=shaders,
                      emitter_sha256=digest(args.emitter), guest_sha256=digest(exe))
        if fields.get("error"):
            report["error"] = fields["error"]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    for name, detail in wrong.items():
        print(f"WRONG {name}: {detail}")
    if not passed:
        print(f"FAIL: {len(wrong)} of {len(expected)} programs, guest exit {status}")
        return 1
    print(f"PASS: {len(expected)} programs, {report['compared_words']} words, adapter {fields['adapter']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
