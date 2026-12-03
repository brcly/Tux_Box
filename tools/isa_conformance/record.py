#!/usr/bin/env python3
"""Regenerate the console ISA conformance corpus from its case files.

The words and the expected decode both come from LLVM, which anyone can run:

* `llvm-mc` assembles each case for `gfx1030` (or the `# cpu:` the case names),
  so a case's words are exactly the assembler's encoding of its text;
* `llvm-objdump` reads those words back out of the assembled object, so the
  expected decode is the disassembler's own reading of the same bytes.

    python3 tools/isa_conformance/record.py matrix     # covering-array cases
    python3 tools/isa_conformance/record.py generate   # words, decode, coverage
    python3 tools/isa_conformance/record.py all

`generate` fails, listing every case, when a case does not assemble.
"""
import argparse
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from isa_conformance import model  # noqa: E402

FIXTURES = ROOT / "fixtures/isa-conformance"
CASES = FIXTURES / "cases"
MATRIX = FIXTURES / "matrix"
RECORD = FIXTURES / "expected.txt"
REPORT = FIXTURES / "matrix.txt"
COVERAGE = FIXTURES / "coverage.txt"
OPCODES = ROOT / "runtime/dxbc/src/rdna2/opcodes.rs"
DEFAULT_CPU = "gfx1030"
# LLVM names the encoding form of an instruction (`_e32` for the 32-bit VOP2
# form, `_e64` for the 64-bit VOP3 form, `_dpp`/`_sdwa` for the modified forms);
# the decoder names the operation, so the coverage fraction compares the base
# name.
ENCODING_SUFFIXES = ("_e32", "_e64", "_dpp", "_sdwa")
TRIPLE = "amdgcn"
# `<text>  // <address>: <word> [<word>...] [<symbol+offset>]`. The trailing
# annotation appears on a branch whose target is a symbol.
LINE = re.compile(r"^\s+(\S.*?)\s*//\s*[0-9A-Fa-f]+:\s*((?:[0-9A-F]{8}\s*)+)(?:<[^>]*>)?$")


def directives(path):
    """Case metadata: the stage, the comparison mode, and the target CPU."""
    stage, compare, cpu = "CS", "registers", DEFAULT_CPU
    for line in path.read_text().splitlines():
        if line.startswith("# stage:"):
            stage = line.split(":", 1)[1].strip()
        elif line.startswith("# compare:"):
            compare = line.split(":", 1)[1].strip()
        elif line.startswith("# cpu:"):
            cpu = line.split(":", 1)[1].strip()
    if compare not in ("registers", "mnemonic"):
        raise ValueError(f"{path.name}: unknown comparison {compare}")
    return {"stage": stage, "compare": compare, "cpu": cpu}


def body_of(path):
    return [line for line in path.read_text().splitlines() if line.strip() and not line.startswith("#")]


def case_files():
    files = sorted(CASES.glob("*.txt")) + sorted(MATRIX.glob("*.txt"))
    if not files:
        raise ValueError("no conformance cases")
    return files


def tool(name):
    if shutil.which(name) is None:
        raise ValueError(f"{name} is not on PATH; install LLVM to regenerate the corpus")
    return name


def assemble(path, meta, folder):
    """One case as (expected text, words) per instruction, in order."""
    source = folder / (path.stem + ".s")
    object_file = folder / (path.stem + ".o")
    source.write_text("\n".join(body_of(path)) + "\n")
    run = subprocess.run(
        [tool("llvm-mc"), f"-triple={TRIPLE}", f"-mcpu={meta['cpu']}", "-filetype=obj",
         "-o", str(object_file), str(source)],
        capture_output=True, text=True)
    if run.returncode != 0:
        raise ValueError(" ".join(run.stderr.split())[:300] or "llvm-mc failed")
    dump = subprocess.run(
        [tool("llvm-objdump"), "-d", "--no-show-raw-insn", str(object_file)],
        capture_output=True, text=True)
    if dump.returncode != 0:
        raise ValueError(" ".join(dump.stderr.split())[:300] or "llvm-objdump failed")
    instructions = []
    for line in dump.stdout.splitlines():
        match = LINE.match(line)
        if match:
            instructions.append((match.group(1).strip(), match.group(2).split()))
    if not instructions:
        raise ValueError("the assembled object holds no instructions")
    sourced = [line for line in body_of(path) if not line.strip().endswith(":")]
    if len(instructions) != len(sourced):
        raise ValueError(f"{len(instructions)} instructions decoded for {len(sourced)} in the case text")
    words = [word for _, instruction_words in instructions for word in instruction_words]
    if any(len(word) != 8 for word in words):
        raise ValueError("unexpected word width in the disassembly")
    if instructions[-1][0].split()[0] not in ("s_endpgm", "s_code_end"):
        raise ValueError("the case does not end the program")
    return instructions


def refresh_matrix():
    """Write the covering array as case files and its coverage counts."""
    selected, counts = model.covering_array()
    MATRIX.mkdir(parents=True, exist_ok=True)
    for stale in MATRIX.glob("*.txt"):
        stale.unlink()
    for combo in selected:
        stage, instructions = model.program(combo)
        compare = model.CLASSES[combo["class"]].get("compare", "registers")
        content = [f"# stage: {stage}", f"# compare: {compare}"] + instructions
        MATRIX.joinpath(model.case_id(combo) + ".txt").write_text("\n".join(content) + "\n")
    REPORT.write_text(
        "# Console ISA conformance matrix.\n"
        + "".join(f"{key} {value}\n" for key, value in sorted(dict(counts, selected=len(selected)).items()))
    )
    return counts


def opcode_table():
    """The decoder's opcode table as `(encoding, opcode, mnemonic)` keys."""
    arms = []
    for line in OPCODES.read_text().splitlines():
        if "=>" not in line or not line.lstrip().startswith("("):
            continue
        keys, name = line.split("=>", 1)
        name = re.search(r'"([a-z0-9_]+)"', name)
        if not name:
            continue
        for encoding, opcode in re.findall(r"\((\w+), (\d+)\)", keys):
            arms.append((encoding, int(opcode), name.group(1)))
    return arms


def base_mnemonic(mnemonic):
    for suffix in ENCODING_SUFFIXES:
        if mnemonic.endswith(suffix):
            return mnemonic[: -len(suffix)]
    return mnemonic


def coverage():
    arms = opcode_table()
    names = {name for _, _, name in arms}
    recorded = {base_mnemonic(line[5:].split()[0]) for line in RECORD.read_text().splitlines()
                if line.startswith("line ")}
    covered = names & recorded
    COVERAGE.write_text(
        "# Console ISA conformance coverage.\n"
        + "".join(f"{key} {value}\n" for key, value in (
            ("opcode_keys", len(arms)), ("opcode_names", len(names)),
            ("covered_names", len(covered)), ("covered_fraction", round(len(covered) / len(names), 4)),
            ("names", " ".join(sorted(covered))),
        ))
    )
    return len(covered), len(names)


def generate():
    record = [
        "# Console ISA conformance record.",
        "# Words come from llvm-mc for the case's target and the decode from",
        "# llvm-objdump on the object it assembled; see the README for commands.",
        "format 1",
    ]
    failures = []
    with TemporaryDirectory(prefix="isa-conformance-") as folder:
        folder = Path(folder)
        for path in case_files():
            meta = directives(path)
            try:
                instructions = assemble(path, meta, folder)
            except ValueError as error:
                failures.append(f"{path.stem}: {error}")
                continue
            record.append(f"case {path.stem} stage {meta['stage']} compare {meta['compare']}")
            record.append("bytes " + " ".join(word.lower() for _, words in instructions for word in words))
            record += [f"line {text}" for text, _ in instructions]
            record.append("end")
    if failures:
        print("these cases did not assemble:", file=sys.stderr)
        for failure in failures:
            print("  " + failure, file=sys.stderr)
        return 1
    RECORD.write_text("\n".join(record) + "\n")
    covered, names = coverage()
    return covered, names


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("matrix", "generate", "all"))
    args = parser.parse_args()
    if args.action in ("matrix", "all"):
        counts = refresh_matrix()
        print("matrix: " + " ".join(f"{key}={value}" for key, value in sorted(counts.items())))
    if args.action in ("generate", "all"):
        result = generate()
        if isinstance(result, int):
            return result
        covered, names = result
        print(f"record: {len(case_files())} cases; {covered} of {names} mnemonics")
    return 0


if __name__ == "__main__":
    sys.exit(main())
