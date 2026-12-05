//! Register initialization and host launch for paired guest waves.
use super::allocation_wave::HEADER;
use super::*;

/// The compute prologue: registers, the two lanes this thread runs, and the host group.
pub(in crate::hlsl) fn prologue(em: &Emitter<'_>, header: &mut String, group_register: usize) {
    let [x, y, z] = compute_group(em.ex);
    let threads = x * y * z;
    // Part of a console wave is one whole host wave. Its upper lanes past the group start
    // inactive.
    let (host, upper) = if part_wave(threads) {
        match (1u32 << (threads - HALF_WAVE)) - 1 {
            0 => (HALF_WAVE, "0u".to_owned()),
            mask => (HALF_WAVE, format!("{mask:#x}u")),
        }
    } else {
        (threads / 2, "0xffffffffu".to_owned())
    };
    if em.workgroup_wave {
        header.push_str(HEADER);
    } else {
        let _ = writeln!(header, "[WaveSize(32)]\n[numthreads({host}, 1, 1)]");
        let _ = writeln!(header, "void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {{");
    }
    let _ = writeln!(
        header,
        "    uint exec_lo = 0xffffffffu, exec_hi = {upper}, vcc_lo = 0u, vcc_hi = 0u, scc = 0u, m0 = 0u, nul = 0u;"
    );
    em.heap_sampler_locals(header);
    // A register-relative move picks its register at run time, so such a program
    // keeps every vector register in one table.
    let table = em.insns.iter().any(relative_move);
    let mut names = Vec::new();
    for register in &em.regs {
        if is_vector_register(register) {
            if !table {
                names.push(format!("{register}__[2] = {{0u, 0u}}"));
            }
        } else if register == "tb_fp_mode" {
            names.push(format!("{register} = 0xc0u"));
        } else {
            names.push(format!("{register} = 0u"));
        }
    }
    let _ = writeln!(header, "    uint {};", names.join(", "));
    if table {
        let _ = writeln!(header, "    uint tb_v[256][2] = (uint[256][2])0;");
        for n in 0..256 {
            let _ = writeln!(header, "#define v{n}__ tb_v[{n}]");
        }
    }
    // Full subgroups follow the thread index, so each run of 32 threads is one wave.
    if !em.workgroup_wave {
        let _ = writeln!(header, "    uint tb_pair = WaveGetLaneIndex(), tb_first = (gtid.x / 32u) * 64u;");
    }
    // A program that takes derivatives in a group with rows has its threads two by two:
    // lanes 4k to 4k+3 are the block k, left to right and then down.
    let blocks = em.compute_derivatives && y > 1;
    for lane in 0..2 {
        let flat = format!("(tb_first + tb_pair + {}u)", 32 * lane);
        if blocks {
            let across = x / 2;
            let _ = writeln!(
                header,
                "    v0__[{lane}] = 2u * (({flat} / 4u) % {across}u) + ({flat} & 1u); v1__[{lane}] = 2u * (({flat} / 4u) / {across}u) + (({flat} >> 1u) & 1u); v2__[{lane}] = 0u;"
            );
            continue;
        }
        let _ = writeln!(
            header,
            "    v0__[{lane}] = {flat} % {x}u; v1__[{lane}] = ({flat} / {x}u) % {y}u; v2__[{lane}] = {flat} / {}u;",
            x * y
        );
    }
    let g = group_register;
    let _ = writeln!(header, "    s{} = gid.x; s{} = gid.y; s{} = gid.z;", g, g + 1, g + 2);
}
