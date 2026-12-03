"""The console ISA conformance fixtures stay consistent with each other.

`fixtures/isa-conformance/expected.txt` holds the expected decode of every
recorded encoding; `tools/isa_conformance/record.py` regenerates it with LLVM.
These checks fail when the case corpus, the covering array and the recorded
coverage drift apart, and when the corpus stops covering the opcode table.
"""
import re
import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "fixtures/isa-conformance"
sys.path.insert(0, str(ROOT / "tools"))

from isa_conformance import model  # noqa: E402

# A machine path or any way of pointing the corpus at an outside tool.
FORBIDDEN = (
    "/var/home/", "/home/", "/Users/", "C:\\", "Program Files", "os.environ", "getenv",
    "subprocess",
)


# LLVM names the encoding form of an instruction; the decoder names the
# operation. Kept in step with `tools/isa_conformance/record.py`.
ENCODING_SUFFIXES = ("_e32", "_e64", "_dpp", "_sdwa")


def base_mnemonic(mnemonic):
    for suffix in ENCODING_SUFFIXES:
        if mnemonic.endswith(suffix):
            return mnemonic[: -len(suffix)]
    return mnemonic


def directives(path):
    """Case metadata: the stage, the comparison mode, and the target CPU."""
    stage, compare, cpu = "CS", "registers", "gfx1030"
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


def opcode_table():
    """The decoder's opcode table as `(encoding, opcode, mnemonic)` keys."""
    arms = []
    source = (ROOT / "runtime/dxbc/src/rdna2/opcodes.rs").read_text()
    for line in source.splitlines():
        if "=>" not in line or not line.lstrip().startswith("("):
            continue
        keys, name = line.split("=>", 1)
        name = re.search(r'"([a-z0-9_]+)"', name)
        if not name:
            continue
        for encoding, opcode in re.findall(r"\((\w+), (\d+)\)", keys):
            arms.append((encoding, int(opcode), name.group(1)))
    return arms


def cases():
    return sorted((FIXTURES / "cases").glob("*.txt")) + sorted((FIXTURES / "matrix").glob("*.txt"))


def record():
    entries = []
    current = None
    for line in (FIXTURES / "expected.txt").read_text().splitlines():
        if line.startswith("case "):
            fields = line.split()
            current = {"id": fields[1], "compare": "registers", "bytes": [], "lines": []}
            for index in range(2, len(fields) - 1, 2):
                if fields[index] == "compare":
                    current["compare"] = fields[index + 1]
            entries.append(current)
        elif line.startswith("bytes "):
            current["bytes"] = line.split()[1:]
        elif line.startswith("line "):
            current["lines"].append(line[5:])
    return entries


def report(name):
    values = {}
    for line in (FIXTURES / name).read_text().splitlines():
        if line.startswith("#"):
            continue
        key, _, value = line.partition(" ")
        values[key] = value
    return values


class Record(unittest.TestCase):
    def test_every_case_is_recorded_once(self):
        files = {path.stem for path in cases()}
        recorded = [entry["id"] for entry in record()]
        self.assertEqual(sorted(files), sorted(recorded), "the record and the case files disagree")
        self.assertEqual(len(recorded), len(set(recorded)), "a case is recorded twice")

    def test_every_case_has_words_and_an_expected_decode(self):
        for entry in record():
            with self.subTest(case=entry["id"]):
                self.assertTrue(entry["bytes"], "no words recorded")
                for word in entry["bytes"]:
                    self.assertRegex(word, r"^[0-9a-f]{8}$")
                # The last instruction is the program's terminator.
                self.assertEqual(entry["bytes"][-1], "bf810000")
                self.assertGreaterEqual(len(entry["lines"]), 1)
                self.assertTrue(any(line.startswith("s_endpgm") for line in entry["lines"]))

    def test_case_metadata_matches_the_case_file(self):
        for entry in record():
            path = next(path for path in cases() if path.stem == entry["id"])
            with self.subTest(case=entry["id"]):
                self.assertEqual(directives(path)["compare"], entry["compare"])

    def test_the_record_holds_expected_values_only(self):
        prefixes = ("format ", "case ", "bytes ", "line ", "end")
        for line in (FIXTURES / "expected.txt").read_text().splitlines():
            if line.startswith("#") or not line:
                continue
            self.assertTrue(line.startswith(prefixes), f"unexpected record line: {line[:60]!r}")

    def test_the_corpus_does_not_reach_outside_the_tree(self):
        for path in [*cases(), FIXTURES / "expected.txt", FIXTURES / "matrix.txt",
                     FIXTURES / "coverage.txt", FIXTURES / "README.md",
                     ROOT / "tools/isa_conformance/model.py"]:
            text = path.read_text()
            for word in FORBIDDEN:
                with self.subTest(file=path.name, word=word):
                    self.assertTrue(word not in text, f"{path.name} names {word!r}")


class Matrix(unittest.TestCase):
    def test_covering_array_is_complete(self):
        recorded = report("matrix.txt")
        selected, computed = model.covering_array()
        self.assertEqual(int(recorded["selected"]), len(list((FIXTURES / "matrix").glob("*.txt"))))
        self.assertEqual(int(recorded["combinations"]), computed["combinations"])
        self.assertEqual(int(recorded["pairs"]), computed["pairs"])
        self.assertEqual(int(recorded["pairs_covered"]), computed["pairs_covered"])
        self.assertEqual(int(recorded["triples"]), computed["triples"])
        self.assertEqual(int(recorded["triples_covered"]), computed["triples_covered"])
        self.assertEqual(recorded["pairs_covered"], recorded["pairs"], "pairwise coverage is incomplete")
        self.assertEqual(recorded["triples_covered"], recorded["triples"], "a dangerous triple is missing")

    def test_matrix_cases_are_the_selected_combinations(self):
        selected, _ = model.covering_array()
        expected = {model.case_id(combo) for combo in selected}
        files = {path.stem for path in (FIXTURES / "matrix").glob("*.txt")}
        self.assertEqual(files, expected)
        for combo in selected:
            path = FIXTURES / "matrix" / (model.case_id(combo) + ".txt")
            text = path.read_text()
            with self.subTest(case=path.stem):
                self.assertIn(f"# stage: {model.STAGES[combo['stage']][0]}", text)
                for instruction in model.CLASSES[combo["class"]]["body"](combo["mode"]):
                    self.assertIn(instruction, text)

    def test_dangerous_triples_are_realized(self):
        selected, _ = model.covering_array()
        present = {frozenset(triple) for combo in selected for triple in model._triples(combo)}
        for triple in model.DANGEROUS_TRIPLES:
            with self.subTest(triple=triple):
                self.assertTrue(frozenset(triple) in present, f"{triple} is not realized")


class Coverage(unittest.TestCase):
    def test_recorded_fraction_matches_the_opcode_table(self):
        recorded = report("coverage.txt")
        arms = opcode_table()
        names = {name for _, _, name in arms}
        covered = names & {base_mnemonic(line[5:].split()[0]) for line in
                           (FIXTURES / "expected.txt").read_text().splitlines() if line.startswith("line ")}
        self.assertEqual(int(recorded["opcode_keys"]), len(arms))
        self.assertEqual(int(recorded["opcode_names"]), len(names))
        self.assertEqual(int(recorded["covered_names"]), len(covered))
        self.assertAlmostEqual(float(recorded["covered_fraction"]), len(covered) / len(names), places=4)

    def test_every_expected_mnemonic_is_in_the_opcode_table(self):
        # LLVM's encoding-form suffix is the only difference allowed between the
        # expected mnemonic and the decoder's name, so a typo or an instruction
        # our table lacks shows up here rather than as a decode failure.
        names = {name for _, _, name in opcode_table()}
        for line in (FIXTURES / "expected.txt").read_text().splitlines():
            if not line.startswith("line "):
                continue
            mnemonic = base_mnemonic(line[5:].split()[0])
            with self.subTest(mnemonic=mnemonic):
                self.assertIn(mnemonic, names)

    def test_matrix_and_encodings_cover_every_family_the_live_corpus_uses(self):
        # Families named in the coverage notes for the shipped corpus; the
        # conformance record must contain an instruction from each.
        families = {
            "scalar": ("s_",), "vector": ("v_",), "memory": ("buffer_", "tbuffer_", "image_", "flat_", "ds_"),
            "export": ("exp",), "interpolation": ("v_interp",),
        }
        mnemonics = {line[5:].split()[0] for line in
                     (FIXTURES / "expected.txt").read_text().splitlines() if line.startswith("line ")}
        for family, prefixes in families.items():
            with self.subTest(family=family):
                self.assertTrue(any(name.startswith(prefixes) for name in mnemonics), f"no {family} instruction")


if __name__ == "__main__":
    unittest.main()
