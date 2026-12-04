#!/usr/bin/env python3
"""Check on a real GPU a group of at most 64 threads that widens EXEC to the whole wave64.

Each synthetic console program runs one 64-lane wave per group, in groups of
16 (4x4), 32 (32x1) or 64 (8x8) threads. Each thread starts with one input in
v6. The wave saves EXEC, sets it to all 64 lanes, and keeps each lane's input
only where the saved mask had the lane, so lanes past the group hold zero. It
then counts the lanes with a nonzero value with `s_bcnt1_i32_b64` of VCC,
restores EXEC, and every thread keeps the count. No barrier is used. Three more
programs do the same and then something else with the wave: one moves EXEC into a
vector register, which the two-lane form refuses; one exchanges each lane's input
within its quad with a DPP quad_perm; and one asks with `ds_bpermute_b32` for the
input of lane 63 - L, which a console wave64 reads within the lane's own 32-lane
half, as lane 31 - L % 32 of it. Every thread also keeps the input it received.

Each program is translated twice: as for any host, and as for a host whose
waves are at most 32 lanes. A translation must give every thread of the group
the count of its group's nonzero inputs and leave every other word, including
guards outside the view, as seeded. The translator may refuse a group it cannot
run: a 16-thread group leaves lanes of the lower half of the console wave with
no host thread. A refusal is reported as one, and passes only for the programs
and shapes listed in `REFUSED`. Only the translator's input and output are instrumented.
No game data is needed.
"""
import argparse
import itertools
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
from project_tuxbox.dxil_store import COMPUTE_FLAGS  # noqa: E402
from project_tuxbox.inspect import digest  # noqa: E402

PROGRAM = ["s_mov_b64 s[20:21], exec", "s_mov_b64 exec, -1", "v_cndmask_b32_e64 v7, 0, v6, s[20:21]",
           "v_cmp_ne_u32_e32 vcc, 0, v7", "s_bcnt1_i32_b64 s22, vcc", "s_mov_b64 exec, s[20:21]",
           "v_mov_b32_e32 v10, s22"]
LANE = ["v_mbcnt_lo_u32_b32 v12, -1, 0", "v_mbcnt_hi_u32_b32 v12, -1, v12"]
PROGRAMS = {"widen": PROGRAM, "exec_value": PROGRAM + ["v_mov_b32_e32 v11, exec_lo"],
            "quad": PROGRAM + ["v_mov_b32_dpp v11, v6 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf"],
            "bpermute": PROGRAM + LANE + ["v_xor_b32_e32 v12, 63, v12", "v_lshlrev_b32_e32 v12, 2, v12",
                                         "ds_bpermute_b32 v11, v12, v6", "s_waitcnt lgkmcnt(0)"]}
# The lane each lane of the programs that exchange inputs reads.
PARTNER = {"quad": lambda lane: lane ^ 1, "bpermute": lambda lane: (lane & 32) | (31 - lane % 32)}
# name: group shape.
SHAPES = {"4x4": (4, 4, 1), "32x1": (32, 1, 1), "8x8": (8, 8, 1)}
HOSTS = ("any", "wave32")
# Translations the translator may refuse: (program, shape name, host). Only a
# host with 64-lane waves runs the whole-wave count beside an EXEC value or a
# backward permute, and only in a group of whole console waves.
REFUSED = {*((program, "4x4", host) for program in ("widen", "quad") for host in HOSTS),
           ("exec_value", "8x8", "wave32"), ("bpermute", "8x8", "wave32"),
           *((program, shape, host) for program in ("exec_value", "bpermute") for shape in ("4x4", "32x1")
             for host in HOSTS)}
# The view holds 192 words: each console lane's input, then each thread's count,
# then the input each thread received from another lane.
WORDS, FIRST, COUNTS, RECEIVED = 384, 96, 64, 128
INPUT_SETS = 6


def threads(shape):
    x, y, z = shape
    return x * y * z


def inputs(case):
    """Lane k holds k + 1 when (37k + case) & 63 is below the case's threshold, else 0."""
    threshold = (0, 1, 64, 63, 17, 40)[case]
    return [k + 1 if (37 * k + case) % 64 < threshold else 0 for k in range(64)]


def model(shape, case):
    """The count each thread of the group keeps, as the console leaves it."""
    n = threads(shape)
    return [sum(1 for v in inputs(case)[:n] if v)] * n


def received(program, shape, case):
    """The input each thread receives from its partner lane; a lane past the group sends 0."""
    n = threads(shape)
    return [inputs(case)[PARTNER[program](lane)] if PARTNER[program](lane) < n else 0 for lane in range(n)]


def seed(case):
    words = [0x76540000 + n for n in range(WORDS)]
    words[FIRST:FIRST + 64] = inputs(case)
    return words


def verify(shape, case, words, program="widen"):
    """Why the readback is wrong, or None."""
    if len(words) != WORDS:
        return "no readback"
    expected = seed(case)
    counts = model(shape, case)
    expected[FIRST + COUNTS:FIRST + COUNTS + len(counts)] = counts
    if program in PARTNER:
        expected[FIRST + RECEIVED:FIRST + RECEIVED + len(counts)] = received(program, shape, case)
    for n, (got, want) in enumerate(zip(words, expected)):
        if got != want:
            lane = n - FIRST - COUNTS
            if 0 <= lane < len(counts):
                return f"thread {lane} counted {got:#x}, expected {want}"
            if 0 <= lane - RECEIVED + COUNTS < len(counts):
                return f"thread {lane - RECEIVED + COUNTS} received {got:#x}, expected {want:#x}"
            return f"word {n} changed: {got:#x}"
    return None


def instrument(hlsl, shape, exchanges=False):
    """Load each thread's input into v6 and store its v10, and its v11 for a program
    that `exchanges` inputs, after the program."""
    x, y, _ = shape
    n = threads(shape)
    start = "    v0 = gtid.x; v1 = gtid.y; v2 = gtid.z;\n"
    if hlsl.count(start) == 1:
        lane = f"(gtid.x + {x}u * gtid.y + {x * y}u * gtid.z)"
        load, stores = f"    v6 = output[{lane}];\n", f"    output[{COUNTS}u + {lane}] = v10;\n"
        if exchanges:
            stores += f"    output[{RECEIVED}u + {lane}] = v11;\n"
        hlsl = hlsl.replace(start, start + load)
    else:
        # Two console lanes per thread: lane `l` in one half and `l + 32` in the other.
        start = re.search(r"^    s\d+ = gid\.x; s\d+ = gid\.y; s\d+ = gid\.z;\n", hlsl, re.M)
        if not start or "tb_pair" not in hlsl or "[WaveSize(32)]" not in hlsl:
            raise ValueError("translation has neither one lane nor two lanes per thread")
        lanes = [f"(tb_first + tb_pair + {32 * half}u)" for half in (0, 1)]
        load = "".join(f"    v6__[{half}] = output[{lanes[half]}];\n" for half in (0, 1))
        stores = "".join(f"    if ({lanes[half]} < {n}u) output[{COUNTS}u + {lanes[half]}] = v10__[{half}];\n"
                         for half in (0, 1))
        if exchanges:
            stores += "".join(f"    if ({lanes[half]} < {n}u) output[{RECEIVED}u + {lanes[half]}] = v11__[{half}];\n"
                              for half in (0, 1))
        hlsl = hlsl[:start.end()] + load + hlsl[start.end():]
    end = hlsl.rstrip().rfind("}")
    return "RWBuffer<uint> output : register(u0);\n" + hlsl[:end] + stores + "}\n"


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
        shaders, trials, refused, native, translations = {}, {}, {}, set(), {}
        words = {program: words_of(args.llvm_mc, lines) for program, lines in PROGRAMS.items()}
        for program, (shape_name, shape), host in itertools.product(PROGRAMS, SHAPES.items(), HOSTS):
            shader = f"{program}_{shape_name}_{host}"
            translations[shader] = program, shape_name, host
            emitted = subprocess.run([args.emitter.resolve(), host, "x".join(map(str, shape)),
                                      *(f"{word:08x}" for word in words[program])],
                                     capture_output=True, text=True, timeout=30)
            if emitted.returncode == 65:
                refused[shader] = emitted.stderr.strip()
                continue
            emitted.check_returncode()
            source = trial / f"{shader}.hlsl"
            source.write_text(instrument(emitted.stdout, shape, program in PARTNER))
            paired = "tb_pair" in emitted.stdout
            blob = trial / f"{shader}.cso"
            subprocess.run([args.dxc, "-T", "cs_6_6", "-E", "main", *(COMPUTE_FLAGS if paired else ()), "-Fo",
                            blob, source], check=True, timeout=60, capture_output=True)
            subprocess.run([args.dxv, blob], check=True, timeout=60, capture_output=True)
            wave = re.search(r"\[WaveSize\((\d+)\)\]", emitted.stdout)
            shaders[shader] = dict(hlsl_sha256=digest(source), dxil_sha256=digest(blob),
                                   form="paired" if paired else "one lane per thread",
                                   wave_size=wave.group(1) if wave else "any")
            for case in range(INPUT_SETS):
                name = f"{shader}_{case}"
                trials[name] = shape, case, program
                (trial / f"{name}.seed").write_bytes(struct.pack(f"<{WORDS}I", *seed(case)))
                (trial / f"{name}.cso").hardlink_to(blob)
                if "[WaveSize(64)]" in emitted.stdout:
                    (trial / f"{name}.minwave").write_text("64\n")
                    native.add(name)
        (trial / "cases.txt").write_text("".join(f"{name} 0 uint 1\n" for name in trials))
        exe, status, fields = run_gpu_guest(
            ROOT / "tools/reference/independent-shaders/compute.cpp", "wave64-padded-group.exe", trial, work,
            args.proton.resolve(), args.prefix, args.provider, args.compiler_dir)
        # Only a host that reports narrower waves may leave the native 64-lane programs out.
        narrow = int(fields.get("wave_lanes_max", 0)) in range(1, 64)
        skipped = {name for name in native if narrow and fields.get(f"{name}_skipped") == "64"}
        wrong = {}
        for name, (shape, case, program) in trials.items():
            if name in skipped:
                continue
            path = trial / f"{name}.bin"
            data = path.read_bytes() if path.is_file() else b""
            reason = verify(shape, case, struct.unpack(f"<{len(data) // 4}I", data), program)
            if reason:
                wrong[name] = reason
        unexpected = {name: reason for name, reason in refused.items() if translations[name] not in REFUSED}
        ran = len(trials) - len(skipped)
        passed = status == 0 and fields.get("adapter") == args.adapter and not wrong and not unexpected and ran > 0
        report = dict(passed=passed, scope=__doc__.strip().splitlines()[0], adapter=fields.get("adapter"),
                      wave_lanes_max=fields.get("wave_lanes_max"), guest_exit=status, cases=ran,
                      native_wave64_cases_not_run=len(skipped), refused=refused, wrong=wrong, shaders=shaders,
                      emitter_sha256=digest(args.emitter), guest_sha256=digest(exe))
        if fields.get("error"):
            report["error"] = fields["error"]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    for name, reason in refused.items():
        print(f"REFUSED {name}{'' if name not in unexpected else ' (unexpected)'}: {reason}")
    for name, reason in wrong.items():
        print(f"WRONG {name}: {reason}")
    refusals = f", {len(refused)} translations refused" if refused else ""
    if not passed:
        print(f"FAIL: {len(wrong)} of {ran} cases wrong{refusals}, guest exit {status}, {fields.get('error', '')}")
        return 1
    note = f", {len(skipped)} native wave64 cases not run (host has no 64-lane waves)" if skipped else ""
    print(f"PASS: {ran} cases{refusals}, adapter {fields['adapter']}{note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
