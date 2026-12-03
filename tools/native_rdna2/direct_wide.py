"""Register and input layouts for the native multiword kernels in check_direct."""
import random
import re
import struct

import check_model
import check_sad
import check_translated

SOURCES = list(enumerate(check_translated.INIT, 4))
FAMILIES = ("arith64", "f64_modes", "sad")


def inputs(family):
    """Split each native In record into six little-endian VGPRs for the DXIL probe."""
    if family == "arith64":
        rng = random.Random(check_translated.SEED)
        records = [check_translated.record(*row) for row in check_translated.edge_pairs()
                   + [check_translated.inputs(rng, i) for i in range(4096)]]
        ops = dict(check_translated.RESULTS)
    elif family == "f64_modes":
        rng = random.Random(check_model.SEED ^ 0x4e415456)
        records = [struct.pack("<QQII", *check_model.inputs(rng, i)) for i in range(4096)]
        ops = check_model.OPS
    else:
        rng = random.Random(check_sad.SEED ^ 0x4e415456)
        records = [struct.pack("<QQII", *check_sad.record(check_sad.inputs(rng, i))[0]) for i in range(4096)]
        ops = [kernel for kernel, _, _ in check_sad.KERNELS]
    rows = [struct.unpack("<6I", record) for record in records]
    return {op: op for op in ops}, {op: rows for op in ops}


def program(op, family, modeset, body):
    lines = [f"v_mov_b32 v{r}, 0x{v:x}" for r, v in SOURCES] + [modeset]
    if family == "sad":
        if op == "v_msad_u8":
            lines += ["v_msad_u8 v12, v4, v8, v6"]
            outputs = [12]
        elif op.startswith("v_mqsad_u32_u8_"):
            lines += ["v_mov_b32 v16, v6", "v_mov_b32 v17, v7", "v_mov_b32 v18, v9",
                      "v_xor_b32 v19, v6, v7", "v_mqsad_u32_u8 v[12:15], v[4:5], v8, v[16:19]"]
            outputs = [12, 13] if op.endswith("_0") else [14, 15]
        else:
            lines += [f"{op} v[12:13], v[4:5], v8, v[6:7]"]
            outputs = [12, 13]
    else:
        _, asm, operands = body
        regs = {"r": "v[12:13]", "r32": "v12", "x.a": "v[4:5]", "x.b": "v[6:7]",
                "s2": "v[8:9]", "a32": "v4", "b32": "v6", "c32": "v8", "x.c": "v8",
                "x.f": "v9", "d": "v[14:15]" if "_f64" in op else "v14"}
        # Read/write dot and half destinations have explicit C initializers.
        lines.append("v_mov_b32 v12, v8" if op == "v_dot2c_f32_f16" else "v_mov_b32 v12, 0")
        asm = re.sub(r"s_setreg_b32 hwreg\(HW_REG_MODE, 0, 10\), %\[m\]\n s_nop 7\n", "", asm, count=1)
        if "%[m]" in asm:
            raise ValueError(f"unexpected MODE write in {op}")
        asm = re.sub(r"%(\d+)", lambda m: regs[operands[int(m[1])][1]], asm)
        lines.extend(asm.splitlines())
        outputs = [12, 13] if operands[0][1] == "r" else [12]
    return [*lines, "s_endpgm"], outputs
