#!/usr/bin/env python3
"""Check on a real GPU an in-place counting sort through shared memory.

The synthetic console program sorts 12-byte records in place, one tile per
group: each thread loads 1, 2, 4 or 8 records, counts each record's 7-bit key
in a 128-bin shared histogram and keeps the rank the atomic returns. Two
64-lane waves scan the bins with row shifts, a cross-row permute and a lane
read, one adds the other's total, and every thread then stores its records
over the same buffer at bin offset plus rank. Groups have 256 or 512 threads.

The program is assembled for 64-lane waves and translated twice: as for any
host, and as for a host whose waves are at most 32 lanes (`--wave32-host`).
The report records the wave size each translation declares; a translation
that runs two console lanes per thread declares 32. The buffer holds the record
count in its first word and the records from byte 16. Each case must keep every
live record exactly once within its tile, order each tile by key (equal keys in
any order), and leave every other byte, including guards outside the view,
as seeded. Only the translator's input is instrumented. No game data is needed.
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
from check_paired_wave64 import words_of  # noqa: E402
from frosty_gpu_guest import run_gpu_guest  # noqa: E402
from project_tuxbox.inspect import digest  # noqa: E402
from reference.scarlett_worker_fixture import uav_shader  # noqa: E402

# The guest's `raw-large` view: it starts FIRST bytes into the buffer and
# covers VIEW bytes, with FIRST guard bytes after it.
FIRST, VIEW = 384, 65536
WORDS = (2 * FIRST + VIEW) // 4
HEADER, RECORD = 16, 12
SHAPES = ((256, 1), (256, 2), (512, 2), (512, 4), (512, 8))
WIDTHS = ("wave64", "wave32")


def program(threads, batch):
    """The sort for `threads` per group and `batch` records per thread.

    v0 is the thread's index, s4 the descriptor table and s5 the group.
    Record i of a thread lives in v[10+3i:12+3i], its rank in v[40+i]. Shared
    memory holds the bins at 0 and the first wave's total at 512.
    """
    tile = threads * batch
    code = ['s_mov_b32 s0, s4', 's_mov_b32 s1, 0', 's_load_dwordx4 s[16:19], s[0:1], 0',
            'v_lshlrev_b32_e32 v3, 2, v0', 'v_mov_b32_e32 v4, 0',
            # Clear the bins.
            'v_cmp_gt_u32_e32 vcc, 0x80, v0', 's_and_saveexec_b64 s[20:21], vcc',
            'ds_write_b32 v3, v4', 's_mov_b64 exec, s[20:21]',
            's_waitcnt lgkmcnt(0)',
            'buffer_load_dword v5, v4, s[16:19], 0 offen', 's_waitcnt vmcnt(0)',
            'v_readfirstlane_b32 s22, v5', f's_mul_i32 s23, s5, {tile}',
            's_barrier']
    for i in range(batch):
        record = f'v[{10 + 3 * i}:{12 + 3 * i}]'
        code += [f'v_add3_u32 v6, s23, {i * threads}, v0', 'v_cmp_gt_u32_e32 vcc, s22, v6',
                 's_and_saveexec_b64 s[20:21], vcc', f'v_mad_u32_u24 v7, v6, {RECORD}, {HEADER}',
                 f'buffer_load_dwordx3 {record}, v7, s[16:19], 0 offen', 's_waitcnt vmcnt(0)',
                 f'v_and_b32_e32 v8, 0x7f, v{11 + 3 * i}', 'v_lshlrev_b32_e32 v8, 2, v8', 'v_mov_b32_e32 v9, 1',
                 f'ds_add_rtn_u32 v{40 + i}, v8, v9', 's_waitcnt lgkmcnt(0)', 's_mov_b64 exec, s[20:21]']
    code += ['s_barrier',
             # Every wave scans bins[lane & 127]; only the first two keep their result.
             'v_and_b32_e32 v51, 0x7f, v0', 'v_lshlrev_b32_e32 v51, 2, v51', 'ds_read_b32 v60, v51',
             's_waitcnt lgkmcnt(0)',
             # An exclusive scan of the wave in the form a console compiler emits for a
             # prefix sum: inclusive sums in rows of 16, row 1 and 3 add the row before,
             # the upper half adds lane 31, and each lane subtracts its own count.
             's_or_saveexec_b64 s[28:29], -1', 'v_cndmask_b32_e64 v63, 0, v60, s[28:29]',
             'v_mov_b32_e32 v61, v63',
             'v_add_nc_u32_dpp v61, v61, v61 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1',
             *[f'v_add_nc_u32_dpp v61, v61, v61 row_shr:{n} row_mask:0xf bank_mask:0xf' for n in (2, 4, 8)],
             'v_mov_b32_e32 v62, 0',
             's_mov_b32 exec_lo, 0xffff0000', 's_mov_b32 exec_hi, 0xffff0000',
             'v_permlanex16_b32 v62, v61, -1, -1 op_sel:[1,0]', 'v_add_nc_u32_e32 v61, v62, v61',
             'v_readlane_b32 s24, v61, 31', 's_mov_b32 exec_lo, 0', 's_mov_b32 exec_hi, -1',
             'v_add_nc_u32_e32 v61, s24, v61', 's_mov_b32 exec_lo, -1', 's_mov_b32 exec_hi, -1',
             'v_sub_nc_u32_e32 v61, v61, v63', 'v_readlane_b32 s26, v61, 63',
             's_mov_b64 exec, s[28:29]',
             # The wave's total: the last exclusive sum and the last count.
             'v_readlane_b32 s27, v60, 63', 's_add_u32 s26, s26, s27',
             'v_lshrrev_b32_e32 v52, 6, v0', 'v_readfirstlane_b32 s25, v52',
             'v_mov_b32_e32 v53, s26', 's_cmp_eq_u32 s25, 0', 's_cbranch_scc0 BRANCH_PUBLISHED',
             's_mov_b64 exec, 1', 'ds_write_b32 v4, v53 offset:512', 's_mov_b64 exec, -1',
             'PUBLISHED', 's_waitcnt lgkmcnt(0)', 's_barrier',
             's_cmp_eq_u32 s25, 1', 's_cbranch_scc0 BRANCH_FIRST',
             'ds_read_b32 v54, v4 offset:512', 's_waitcnt lgkmcnt(0)', 'v_add_nc_u32_e32 v61, v54, v61',
             'FIRST', 'v_cmp_gt_u32_e32 vcc, 0x80, v0', 's_and_saveexec_b64 s[20:21], vcc',
             'ds_write_b32 v3, v61', 's_mov_b64 exec, s[20:21]', 's_waitcnt lgkmcnt(0)', 's_barrier']
    for i in range(batch):
        record = f'v[{10 + 3 * i}:{12 + 3 * i}]'
        code += [f'v_add3_u32 v6, s23, {i * threads}, v0', 'v_cmp_gt_u32_e32 vcc, s22, v6',
                 's_and_saveexec_b64 s[20:21], vcc',
                 f'v_and_b32_e32 v8, 0x7f, v{11 + 3 * i}', 'v_lshlrev_b32_e32 v8, 2, v8',
                 'ds_read_b32 v9, v8', 's_waitcnt lgkmcnt(0)', f'v_add3_u32 v9, s23, v9, v{40 + i}',
                 f'v_mad_u32_u24 v9, v9, {RECORD}, {HEADER}',
                 f'buffer_store_dwordx3 {record}, v9, s[16:19], 0 offen', 's_mov_b64 exec, s[20:21]']
    items = []
    for line in code:
        if line.startswith('s_cbranch_') and 'BRANCH_' in line:
            mnemonic, target = line.split(' BRANCH_')
            items.append(('branch', mnemonic, target))
        elif line.isupper():
            items.append(('label', line))
        else:
            items.append(line)
    return items


def record(i):
    return (5000 + i, 0x2000 | ((51 * i + 31) % 128), 0x10000 + i)


def counts(tile):
    """Live record counts: empty, partial, one full tile, and a tile and a part."""
    return (0, 37, 135, tile, tile + 73)


def seed(count):
    words = [0x76540000 + n for n in range(WORDS)]
    first = FIRST // 4
    words[first] = count
    for i in range(count):
        at = (FIRST + HEADER + RECORD * i) // 4
        words[at:at + 3] = record(i)
    return words


def verify(words, count, tile):
    """Why the readback is wrong, or None."""
    reference = seed(count)
    start, end = (FIRST + HEADER) // 4, (FIRST + HEADER + RECORD * count) // 4
    outside = [n for n in range(WORDS) if not start <= n < end and words[n] != reference[n]]
    if outside:
        return f"word {outside[0]} outside the records changed: {words[outside[0]]:#x}"
    for first in range(0, count, tile):
        last = min(first + tile, count)
        got = [tuple(words[start + 3 * n:start + 3 * n + 3]) for n in range(first, last)]
        if sorted(got) != sorted(record(n) for n in range(first, last)):
            return f"tile at record {first} lost or duplicated records"
        keys = [r[1] & 0x7f for r in got]
        if keys != sorted(keys):
            return f"tile at record {first} is not ordered by key"
    return None


def translate(xshader, native, hlsl, wave32):
    profile = hlsl.with_suffix(".profile")
    subprocess.run([xshader, native, "--hlsl-out", hlsl, "--profile-out", profile,
                    *(["--wave32-host"] if wave32 else [])], check=True, timeout=60, capture_output=True)
    return profile.read_text().strip()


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
        shaders, expected, cases = {}, {}, []
        for threads, batch in SHAPES:
            native = trial / f"sort_{threads}x{batch}.dxbc"
            native.write_bytes(uav_shader(words_of(args.llvm_mc, program(threads, batch)), width=threads))
            for width in WIDTHS:
                program_name = f"sort_{threads}x{batch}_{width}"
                source, blob = trial / f"{program_name}.hlsl", trial / f"{program_name}.cso"
                profile = translate(args.emitter.resolve(), native, source, width == "wave32")
                declared = re.search(r"\[WaveSize\((\d+)\)\]", source.read_text())
                lanes = declared.group(1) if declared else "any"
                subprocess.run([args.dxc, "-T", profile, "-E", "main", "-Fo", blob, source],
                               check=True, timeout=120, capture_output=True)
                subprocess.run([args.dxv, blob], check=True, timeout=60, capture_output=True)
                shaders[program_name] = dict(native_sha256=digest(native), hlsl_sha256=digest(source),
                                             dxil_sha256=digest(blob), profile=profile, wave_size=lanes)
                tile = threads * batch
                for count in counts(tile):
                    name = f"{program_name}_{count}"
                    (trial / f"{name}.seed").write_bytes(struct.pack(f"<{WORDS}I", *seed(count)))
                    (trial / f"{name}.cso").hardlink_to(blob)
                    if declared:
                        (trial / f"{name}.minwave").write_text(lanes)
                    expected[name] = (count, tile)
                    cases.append(f"{name} 0 raw-large {max(1, -(-count // tile))}\n")
        (trial / "cases.txt").write_text("".join(cases))
        exe, status, fields = run_gpu_guest(
            ROOT / "tools/reference/independent-shaders/compute.cpp", "lds-histogram-sort.exe", trial, work,
            args.proton.resolve(), args.prefix, args.provider, args.compiler_dir)
        wrong = {}
        for name, (count, tile) in expected.items():
            path = trial / f"{name}.bin"
            data = path.read_bytes() if path.is_file() else b""
            if len(data) != WORDS * 4:
                wrong[name] = "no readback"
                continue
            reason = verify(struct.unpack(f"<{WORDS}I", data), count, tile)
            if reason:
                wrong[name] = reason
        passed = status == 0 and fields.get("adapter") == args.adapter and not wrong
        report = dict(passed=passed, scope=__doc__.strip().splitlines()[0], adapter=fields.get("adapter"),
                      wave_lanes_max=fields.get("wave_lanes_max"), guest_exit=status, cases=len(expected),
                      wrong=wrong, shaders=shaders, xshader_sha256=digest(args.emitter), guest_sha256=digest(exe))
        if fields.get("error"):
            report["error"] = fields["error"]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    for name, reason in wrong.items():
        print(f"WRONG {name}: {reason}")
    if not passed:
        print(f"FAIL: {len(wrong)} of {len(expected)} cases, guest exit {status}, {fields.get('error', '')}")
        return 1
    print(f"PASS: {len(expected)} cases, adapter {fields['adapter']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
