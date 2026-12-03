# Instruction decode fixtures

The assembly inputs describe short programs for the AMD GPU decoder. The recorder assembles them with `llvm-mc` and disassembles the resulting bytes with `llvm-objdump`. The tests compare the encoded words and decoded instructions with `expected.txt`.

From the repository root, run `python tools/isa_conformance/record.py all` to rebuild the generated cases and their expected output. Both LLVM tools must be on the path. [Recorder](../../tools/isa_conformance/record.py) · [Fixture tests](../../tests/test_isa_conformance.py)
