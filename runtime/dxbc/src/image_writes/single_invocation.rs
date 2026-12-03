//! Conditions under which one invocation can read a texture snapshot and write its aliased buffer.

use crate::rdna2::{self, Enc, Insn, Opnd};
use crate::{Dxbc, compute_threads, fssm, xdat};

/// True when every Xbox compute variant has one thread per group, reads images,
/// waits for those reads, and only then stores into buffers. The caller must
/// establish that the guest selected its native code, verify the executing
/// desktop shader, and dispatch just one group.
#[must_use]
pub fn reads_image_before_buffer_store(shader: &[u8]) -> bool {
    let Ok(container) = Dxbc::parse(shader) else { return false };
    if container.total_size as usize != shader.len() {
        return false;
    }
    let mut dxil = None;
    let mut psv_seen = false;
    for part in &container.chunks {
        let body = &shader[part.offset..part.offset + part.size];
        match &part.fourcc {
            b"DXIL" if dxil.is_none() => dxil = Some(body),
            b"PSV0" if !psv_seen && compute_threads(body) == Some([1; 3]) => psv_seen = true,
            // A second shader program could have a different access order.
            b"DXIL" | b"PSV0" | b"SHEX" | b"SHDR" | b"ACCC" => return false,
            _ => {}
        }
    }
    let Some(body) = dxil else { return false };
    let Some(header) = body.first_chunk() else { return false };
    if u32::from_le_bytes(*header) >> 16 != 5 || body.get(8..12) != Some(b"DXIL") {
        return false;
    }
    let Some(payload) = body.get(24..) else { return false };
    let Ok(variants) = xdat::programs(payload) else { return false };
    variants.iter().all(|program| {
        // The layout-6 compute stage uses FSSM directory slot 11.
        if fssm::compute_lds_bytes(program).is_none() {
            return false;
        }
        let Ok(decoded) = fssm::decode(program) else { return false };
        matches!(decoded.preamble, [_, 1, 1, 1]) && ordered_accesses(&decoded.isa)
    })
}

// A move or descriptor fetch must only write ordinary SGPRs. In particular
// changing EXEC could activate extra lanes even in a one-thread workgroup.
fn ordinary_destination(op: &Insn, width: u8) -> bool {
    // In the RDNA2 operand encoding s0..s105 precede the special registers.
    const ORDINARY_SGPRS: u8 = 106;
    matches!(op.dst.as_slice(), [Opnd::Sgpr(base)] if *base <= ORDINARY_SGPRS - width)
}

fn ordered_accesses(isa: &[u8]) -> bool {
    #[derive(PartialEq, Eq)]
    enum Phase {
        BeforeRead,
        PendingRead,
        CompletedRead,
        Storing,
    }
    let mut phase = Phase::BeforeRead;
    for op in rdna2::instructions(isa) {
        if !op.is_complete() {
            return false;
        }
        match (op.enc, op.mnemonic.as_str()) {
            (Enc::Mimg, "image_load") if phase != Phase::Storing && op.aux.mask != 0 => phase = Phase::PendingRead,
            (Enc::Sopp, "s_waitcnt") => {
                // GFX10 VM_CNT is split across SIMM16 bits [3:0] and [15:14].
                if phase == Phase::PendingRead && op.raw[0] & 0xc00f == 0 {
                    phase = Phase::CompletedRead;
                }
            }
            (
                Enc::Mubuf,
                "buffer_store_dword" | "buffer_store_dwordx2" | "buffer_store_dwordx3" | "buffer_store_dwordx4",
            ) if matches!(phase, Phase::CompletedRead | Phase::Storing) && op.raw[0] & (1 << 16) == 0 => {
                phase = Phase::Storing;
            }
            (
                Enc::Smem,
                "s_load_dword" | "s_load_dwordx2" | "s_load_dwordx4" | "s_load_dwordx8" | "s_load_dwordx16",
            ) if phase != Phase::Storing && ordinary_destination(&op, 1 << op.op) => {}
            (Enc::Sop1, "s_mov_b32") if ordinary_destination(&op, 1) => {}
            (Enc::Sop1, "s_mov_b64") if ordinary_destination(&op, 2) => {}
            (Enc::Vop1, "v_mov_b32") | (Enc::Sopp, "s_nop") => {}
            (Enc::Sopp, "s_endpgm") => return phase == Phase::Storing && op.offset + 4 == isa.len(),
            _ => return false,
        }
    }
    false
}

#[cfg(test)]
#[path = "../tests/single_invocation.rs"]
mod tests;
