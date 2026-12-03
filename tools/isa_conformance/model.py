"""Factor model and covering array for console ISA conformance cases.

The failures that matter are interactions: a wave reduction crossed by a
divergent branch, a lane read inside a non-uniform loop, a quad exchange after
control flow. A one-construct corpus cannot express those, so the corpus is
built from a factor model and selected as a covering array.

Factors:

* ``class``   the instruction family the case exercises.
* ``context`` the control-flow or wave shape around it.
* ``stage``   the pipeline stage the program is assembled for.
* ``mode``    the operand or modifier form the instruction is encoded with.

A combination is *realizable* when the case text can be encoded at all; the
rest are counted and reported as skipped with the reason, so the coverage
fraction has a stated denominator.
"""

CLASSES = {
    # A DPP modifier reads its first source from a VGPR and cannot carry a
    # literal, a scalar source, or a clamp, so those modes have no encoding.
    "dpp-row-move": {
        "compare": "mnemonic",
        "modes": ("default", "bound-ctrl", "fi"),
        "body": lambda mode: [
            {
                "default": "v_add_f32 v1, v2, v3 row_shr:2",
                "bound-ctrl": "v_add_f32 v1, v2, v3 row_shr:2 bound_ctrl:1",
                "fi": "v_add_f32 v1, v2, v3 row_shr:2 fi:1",
            }[mode]
        ],
    },
    "dpp-quad-perm": {
        "compare": "mnemonic",
        "modes": ("default", "bound-ctrl"),
        "body": lambda mode: [
            {
                "default": "v_mov_b32 v1, v2 quad_perm:[1,0,3,2]",
                "bound-ctrl": "v_mov_b32 v1, v2 quad_perm:[1,0,3,2] bound_ctrl:1",
            }[mode]
        ],
    },
    "dpp8": {
        "compare": "mnemonic",
        "modes": ("default",),
        "body": lambda mode: ["v_mov_b32 v1, v2 dpp8:[0,1,2,3,4,5,6,7]"],
    },
    "vop3p": {
        "modes": ("default", "literal-operand", "clamp"),
        "body": lambda mode: [
            {
                "default": "v_pk_add_f16 v1, v2, v3",
                "literal-operand": "v_pk_add_f16 v1, v2, 0x3c003c00",
                "clamp": "v_pk_add_f16 v1, v2, v3 clamp",
            }[mode]
        ],
    },
    "wave-reduction": {
        "compare": "mnemonic",
        # A DPP modifier reads its first source from a VGPR, so the scalar and
        # literal forms have no encoding for this class.
        "modes": ("default",),
        "body": lambda mode: [
            {
                "default": "v_add_f32 v1, v2, v3 row_shr:4",
                "literal-operand": "v_add_f32 v1, v2, 0x3f800000 row_shr:4",
                "sgpr-source": "v_add_f32 v1, s0, v3 row_shr:4",
            }[mode],
            "v_add_f32 v1, v1, v1 row_shr:8",
            "v_readlane_b32 s0, v1, 0",
        ],
    },
    "lane-read": {
        "compare": "mnemonic",
        "modes": ("default", "literal-operand"),
        "body": lambda mode: [
            {
                "default": "v_readlane_b32 s0, v1, s2",
                "literal-operand": "v_readlane_b32 s0, v1, 5",
            }[mode]
        ],
    },
    "quad-exchange": {
        "compare": "mnemonic",
        "modes": ("default", "bound-ctrl"),
        "body": lambda mode: [
            {
                "default": "v_mov_b32 v1, v2 quad_perm:[1,0,3,2]",
                "bound-ctrl": "v_mov_b32 v1, v2 quad_perm:[1,0,3,2] bound_ctrl:1",
            }[mode],
            "v_readfirstlane_b32 s0, v1",
        ],
    },
    "mesh-launch": {
        "modes": ("default",),
        "body": lambda mode: [
            "s_bfe_u32 s3, s3, 0x00040018",
            "v_mbcnt_hi_u32_b32 v5, -1, 0",
            "v_mbcnt_lo_u32_b32 v5, 0, v5",
            "v_lshl_add_u32 v5, v5, 6, v1",
            "v_readfirstlane_b32 s5, v5",
        ],
    },
    "buffer-descriptor": {
        "modes": ("default", "sgpr-source", "literal-operand"),
        "body": lambda mode: [
            "s_load_dwordx4 s[0:3], s[4:5], 0x8",
            {
                "default": "buffer_load_dword v1, v2, s[0:3], 0 offen",
                "sgpr-source": "buffer_load_dword v1, v2, s[0:3], s6 offen",
                "literal-operand": "buffer_load_dword v1, v2, s[0:3], 0x40 offen",
            }[mode],
        ],
    },
    "image": {
        "modes": ("default",),
        "body": lambda mode: [
            "image_load v1, v[2:3], s[0:7] dmask:0x1 dim:2d",
            "image_gather4_lz v[1:4], v[5:6], s[0:7], s[8:11] dmask:0x1 dim:2d",
        ],
    },
    "scratch": {
        "compare": "mnemonic",
        "modes": ("default", "literal-operand"),
        "body": lambda mode: [
            {
                "default": "flat_load_dword v1, v[2:3]",
                "literal-operand": "flat_load_dword v1, v[2:3] glc slc",
            }[mode],
            "flat_store_dword v[2:3], v1",
        ],
    },
    "scalar-control": {
        "modes": ("default", "literal-operand"),
        "body": lambda mode: [
            "s_and_saveexec_b64 s[0:1], s[2:3]",
            {
                "default": "s_add_u32 s0, s0, s2",
                "literal-operand": "s_add_u32 s0, s0, 0x10000",
            }[mode],
            "s_or_b64 exec, exec, s[0:1]",
        ],
    },
}

CONTEXTS = {
    "straight": ([], []),
    # Only four lanes are active across the body, and the skip means the body
    # runs with that partial mask.
    "divergent-branch": (
        ["s_mov_b64 exec, 0x0000000f", "s_cbranch_execz Ldivide"],
        ["Ldivide:", "s_mov_b64 exec, -1"],
    ),
    # A real loop: the branch at the end targets the label before the body.
    "non-uniform-loop": (
        ["s_mov_b32 s0, 0", "Lloop:"],
        ["s_add_u32 s0, s0, 1", "s_cmp_lt_u32 s0, 4", "s_cbranch_scc1 Lloop"],
    ),
    "partial-wave": (["s_mov_b64 exec, 0x0000000f"], ["s_mov_b64 exec, -1"]),
    "helper-lanes": (["s_mov_b64 exec, 0xffff0000"], ["s_mov_b64 exec, -1"]),
}

STAGES = {
    "compute": ("CS", []),
    "pixel": ("PS", ["exp mrt0, v1, v2, v3, v4 done"]),
    "vertex": ("VS", ["exp pos0, v1, v2, v3, v4 done"]),
}

# Combinations whose interaction the refusal reports name explicitly. Each entry
# must be realized by at least one selected case.
DANGEROUS_TRIPLES = (
    (("class", "wave-reduction"), ("context", "divergent-branch"), ("stage", "compute")),
    (("class", "wave-reduction"), ("context", "non-uniform-loop"), ("stage", "compute")),
    (("class", "mesh-launch"), ("context", "divergent-branch"), ("stage", "compute")),
    (("class", "mesh-launch"), ("context", "partial-wave"), ("mode", "default")),
    (("class", "quad-exchange"), ("context", "helper-lanes"), ("stage", "pixel")),
    (("class", "quad-exchange"), ("context", "divergent-branch"), ("mode", "bound-ctrl")),
    (("class", "lane-read"), ("context", "non-uniform-loop"), ("mode", "default")),
    (("class", "dpp-row-move"), ("context", "partial-wave"), ("mode", "bound-ctrl")),
    (("class", "dpp-row-move"), ("context", "helper-lanes"), ("mode", "fi")),
    (("class", "buffer-descriptor"), ("context", "divergent-branch"), ("mode", "sgpr-source")),
)

FACTORS = ("class", "context", "stage", "mode")


def values(factor):
    return {
        "class": tuple(CLASSES),
        "context": tuple(CONTEXTS),
        "stage": tuple(STAGES),
        "mode": tuple(sorted({mode for entry in CLASSES.values() for mode in entry["modes"]})),
    }[factor]


def combination(factors):
    return dict(zip(FACTORS, factors))


def realized(combo):
    """Whether the corpus can build source text for this combination."""
    return (
        combo["class"] in CLASSES
        and combo["mode"] in CLASSES[combo["class"]]["modes"]
        and combo["context"] in CONTEXTS
        and combo["stage"] in STAGES
    )


def program(combo):
    """Instruction text for a combination, without the program wrapper."""
    prefix, suffix = CONTEXTS[combo["context"]]
    stage, epilogue = STAGES[combo["stage"]]
    body = CLASSES[combo["class"]]["body"](combo["mode"])
    return stage, prefix + body + suffix + epilogue + ["s_endpgm"]


def _pairs(combo):
    for first in range(len(FACTORS)):
        for second in range(first + 1, len(FACTORS)):
            yield (FACTORS[first], combo[FACTORS[first]]), (FACTORS[second], combo[FACTORS[second]])


def _triples(combo):
    for first in range(len(FACTORS)):
        for second in range(first + 1, len(FACTORS)):
            for third in range(second + 1, len(FACTORS)):
                yield tuple(
                    (FACTORS[index], combo[FACTORS[index]]) for index in (first, second, third)
                )


def covering_array():
    """Greedy pairwise array over the realizable combinations, plus the triples.

    Returns ``(selected, report)`` where ``selected`` is the ordered list of
    realized combinations and ``report`` carries the coverage arithmetic.
    """
    candidates = []
    for pattern in _product():
        combo = combination(pattern)
        if realized(combo):
            candidates.append(combo)
    universe = {pair for combo in candidates for pair in _pairs(combo)}
    triples = set(DANGEROUS_TRIPLES)
    selected, covered, covered_triples = [], set(), set()
    # Cover every listed triple first, then fall back to greedy pairwise.
    for triple in sorted(triples):
        for combo in candidates:
            if triple in set(_triples(combo)):
                if combo not in selected:
                    selected.append(combo)
                covered |= set(_pairs(combo))
                covered_triples |= {t for t in _triples(combo) if t in triples}
                break
    while covered != universe:
        best, gain = None, 0
        for combo in candidates:
            gain_here = len(set(_pairs(combo)) - covered)
            if gain_here > gain:
                best, gain = combo, gain_here
        if best is None:
            break
        covered |= set(_pairs(best))
        if best not in selected:
            selected.append(best)
    report = {
        "combinations": len(candidates),
        "pairs": len(universe),
        "pairs_covered": len(covered & universe),
        "triples": len(triples),
        "triples_covered": len(covered_triples & triples),
        "skipped": len(list(_product())) - len(candidates),
    }
    return selected, report


def _product():
    for klass in values("class"):
        for context in values("context"):
            for stage in values("stage"):
                for mode in values("mode"):
                    yield klass, context, stage, mode


def case_id(combo):
    return "matrix.{}.{}.{}.{}".format(*(combo[factor] for factor in FACTORS)).replace("_", "-")
