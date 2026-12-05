//! Execute a wave64 allocator in one 32-thread workgroup. SV_GroupIndex names
//! the pair of guest lanes. Shared ballots and broadcasts need no physical
//! subgroup numbering or subgroup-size request.
use super::*;

/// The first-set-bit election, returning atomic, broadcast and full-width
/// prefix require a single scalar PC and both original EXEC words. Execute
/// the instructions themselves, so their registers and scheduling can vary.
pub(super) fn selects(ex: &ShaderExtract, ops: &[Insn]) -> bool {
    if ex.stage != Stage::Compute
        || !ops.iter().any(|i| i.mnemonic == "s_ff1_i32_b64" && i.src == [Opnd::ExecLo])
        || ex.fspx_config.is_some_and(|cfg| cfg[4] == 0x100001)
        || !ops.iter().any(|i| i.mnemonic == "buffer_atomic_add" && i.raw[0] & 0x4000 != 0)
        || !ops.iter().any(|i| i.mnemonic == "v_mbcnt_hi_u32_b32" && i.src.first() == Some(&Opnd::ExecHi))
        || !ops.iter().any(|i| matches!(i.mnemonic.as_str(), "v_readfirstlane_b32" | "v_readlane_b32"))
        || !(paired_wave64::console_wave64(ops) || paired_wave64::split_exec_wave64(ops))
    {
        return false;
    }
    let dims = compute_group(ex);
    let threads = dims.into_iter().fold(1u32, u32::saturating_mul);
    dims[2] <= 64
        && (64..=1024).contains(&threads)
        && threads.is_multiple_of(64)
        && ops.last().is_some_and(|i| i.mnemonic == "s_endpgm")
        && ops.iter().all(|i| {
            // Multiple guest waves may run successively only when none can
            // wait for a sibling, or share workgroup memory with one.
            let backward = i.enc == Enc::Sopp && Emitter::branch_cond(i.op).is_some() && branch_pc(i) <= i.pc();
            i.is_complete()
                && !matches!(i.enc, Enc::Flat | Enc::Mimg | Enc::Unknown)
                && !matches!(
                    i.mnemonic.as_str(),
                    "s_setpc_b64"
                        | "s_swappc_b64"
                        | "s_call_b64"
                        | "s_rfe_b64"
                        | "s_cbranch_i_fork"
                        | "s_cbranch_g_fork"
                        | "s_join_b64"
                )
                && (threads == 64 || !(i.enc == Enc::Ds || i.mnemonic == "s_barrier" || backward))
        })
}

pub(super) const DIRECT_REFUSAL: &str = "direct: workgroup wave64 allocator requires shared ballots and broadcasts";

pub(super) const HEADER: &str = r"
groupshared uint tb_wave_scratch[32];
uint tb_wave_read(uint value, uint source, uint pair) {
    GroupMemoryBarrierWithGroupSync();
    tb_wave_scratch[pair] = value;
    GroupMemoryBarrierWithGroupSync();
    return tb_wave_scratch[source & 31u];
}
#define tb_pair_read(value, source) tb_wave_read(value, source, tb_pair)
uint tb_wave_ballot(bool bit, uint pair) {
    GroupMemoryBarrierWithGroupSync();
    tb_wave_scratch[pair] = bit ? (1u << pair) : 0u;
    GroupMemoryBarrierWithGroupSync();
    uint mask = 0u;
    [unroll] for (uint i = 0u; i < 32u; ++i) mask |= tb_wave_scratch[i];
    return mask;
}
void tb_guest_wave(uint3 gid, uint tb_pair, uint tb_first) {
";

pub(super) fn entry(threads: u32, out: &mut String) {
    out.push_str("[numthreads(32, 1, 1)]\nvoid main(uint3 gid : SV_GroupID, uint pair : SV_GroupIndex) {\n");
    if threads == 64 {
        out.push_str("    tb_guest_wave(gid, pair, 0u);\n");
    } else {
        let _ = writeln!(out, "    [loop] for (uint first = 0u; first < {threads}u; first += 64u) {{");
        out.push_str("        tb_guest_wave(gid, pair, first);\n    }\n");
    }
    out.push_str("}\n");
}
