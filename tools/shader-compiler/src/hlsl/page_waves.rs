//! Virtual shadow page shaders maintain independent 64-lane masks inside each
//! 256-thread group. Their elected atomics target several different buffers and
//! can subtract as well as add. Keep these memory operations in native order.
use super::{Emitter, Insn, Opnd, ShaderExtract, Stage, compute_group, packed_root::matches_program, r};

pub(super) fn recognize(ex: &ShaderExtract) -> bool {
    ex.stage == Stage::Compute
        && compute_group(ex) == [256, 1, 1]
        && [
            (488, 0x37edf39a5cfc0ea0),
            (568, 0x7c25b388d8bc92d2),
            (384, 0xc647b3791d6798f7),
            (428, 0x03e1a9c249a48aea),
            (1024, 0x3015c824d44da81d),
            (308, 0xd2f65235710d5348),
            (500, 0x2b0fe09ed7b1f4c2),
            (624, 0x88edbe82eaf6c826),
        ]
        .into_iter()
        .any(|(n, hash)| matches_program(&ex.isa, n, hash))
}

// The generic register representation stores each lane's bit of EXEC or an
// SGPR mask in the low bit of the pair's first register.
fn ballot_input(ins: &Insn) -> Option<Opnd> {
    match ins.mnemonic.as_str() {
        "s_cbranch_execz" => Some(Opnd::ExecLo),
        "s_ff1_i32_b64" | "s_bcnt1_i32_b64" => Some(ins.src[0]),
        "v_mbcnt_lo_u32_b32" if !matches!(ins.src[0], Opnd::ConstInt(-1)) => Some(ins.src[0]),
        "v_mbcnt_hi_u32_b32" => match ins.src[0] {
            Opnd::ExecHi => Some(Opnd::ExecLo),
            Opnd::Sgpr(n) if n != 0 => Some(Opnd::Sgpr(n - 1)),
            Opnd::Sgpr(_)
            | Opnd::Vgpr(_)
            | Opnd::VccLo
            | Opnd::VccHi
            | Opnd::ExecLo
            | Opnd::M0
            | Opnd::Scc
            | Opnd::Null
            | Opnd::ConstInt(_)
            | Opnd::ConstF32(_)
            | Opnd::Literal(_)
            | Opnd::Raw(_)
            | Opnd::Temp(_) => None,
        },
        _ => None,
    }
}

// Every scalar branch in these straight-line programs is wave-uniform, and
// every branch target is forward. Emit group rendezvous outside ALL guest
// branch guards. A skipped guest wave only writes its own scratch partition.
pub(super) fn rendezvous(idx: usize, ins: &Insn) -> Result<Option<String>, String> {
    if let Some(src) = ballot_input(ins) {
        return Ok(Some(format!("uint2 page_mask{idx} = tb_page_ballot(tb_wave_tid, ({} & 1u) != 0u);", r(&src)?)));
    }
    if ins.mnemonic == "v_readlane_b32" {
        return Ok(Some(format!(
            "uint page_value{idx} = tb_page_read(tb_wave_tid, {}, {});",
            r(&ins.src[0])?,
            r(&ins.src[1])?
        )));
    }
    Ok(None)
}

pub(super) fn emit(em: &mut Emitter<'_>, i: usize, ins: &Insn, target: Option<usize>) -> Result<bool, String> {
    let mask = format!("page_mask{i}");
    match ins.mnemonic.as_str() {
        "s_cbranch_execz" => {
            let target = target.ok_or("backward page wave branch")?;
            em.skip_to(target, Some(&format!("({mask}.x | {mask}.y) == 0u")));
        }
        "s_ff1_i32_b64" => {
            em.ws(&ins.dst[0], &format!("({mask}.x != 0u ? uint(firstbitlow({mask}.x)) : {mask}.y != 0u ? 32u + uint(firstbitlow({mask}.y)) : 0xffffffffu)"))?;
        }
        "s_bcnt1_i32_b64" => {
            em.ws(&ins.dst[0], &format!("(countbits({mask}.x) + countbits({mask}.y))"))?;
            em.line(&format!("scc = ({} != 0u);", r(&ins.dst[0])?));
        }
        "v_readlane_b32" => {
            let Opnd::Vgpr(s) = ins.dst[0] else {
                return Err("invalid scalar destination in page lane read".into());
            };
            em.ws(&Opnd::Sgpr(s), &format!("page_value{i}"))?;
        }
        "v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32" => {
            let high = ins.mnemonic == "v_mbcnt_hi_u32_b32";
            let bits = if high { "max(32u, tb_wave_tid & 63u) - 32u" } else { "min(32u, tb_wave_tid & 63u)" };
            let prefix = if ins.src[0] == Opnd::ConstInt(-1) {
                bits.to_string()
            } else {
                let word = if high { "y" } else { "x" };
                format!("countbits({mask}.{word} & {})", super::low_mask(bits))
            };
            em.wv(&ins.dst[0], &format!("({} + ({prefix}))", r(&ins.src[1])?))?;
        }
        _ => return Ok(false),
    }
    Ok(true)
}

fn ballot_function(clear: &str, vote: &str) -> String {
    format!(
        r#"uint2 tb_page_ballot(uint tid, bool vote) {{
    {clear}
    GroupMemoryBarrierWithGroupSync();
    {vote}
    GroupMemoryBarrierWithGroupSync();
    uint halfWave = (tid >> 6) * 2u;
    uint2 bits = uint2(page_bits[halfWave], page_bits[halfWave + 1u]);
    GroupMemoryBarrierWithGroupSync();
    return bits;
}}"#
    )
}

const SET_BIT: &str = "if (vote) InterlockedOr(page_bits[tid >> 5], 1u << (tid & 31u));";

pub(super) fn ballot_declarations(threads: u32) -> String {
    let words = threads.div_ceil(64) * 2;
    let clear = format!("if (tid < {words}u) page_bits[tid] = 0u;");
    format!("groupshared uint page_bits[{words}];\n{}\n", ballot_function(&clear, SET_BIT))
}

pub(super) fn declarations(group: [u32; 3], branchless: bool, existing_lds: Option<usize>) -> String {
    let (words, lanes) = if branchless {
        (64usize, 256usize)
    } else if group == [1024, 1, 1] {
        (32, 1024)
    } else if group == [128, 1, 1] {
        (4, 128)
    } else {
        (8, 256)
    };
    let total_words = words * 3;
    // The 3-bank ballot needs 2 extra banks of vote words. When the guest's own
    // groupshared allocation is unknown or leaves no room, keep the original
    // single-bank, 3-barrier form so the 32 KiB LDS limit always holds.
    if existing_lds.is_none_or(|n| n + (total_words + lanes) * 4 > 32768) {
        return legacy_declarations(words, lanes, branchless);
    }
    // Use 2-bank single-barrier tb_page_read when groupshared budget fits comfortably;
    // otherwise fall back to 1-bank (2 barriers) to respect the 32 KiB LDS limit.
    let double_read = existing_lds.is_some_and(|n| n + (total_words + lanes * 2) * 4 <= 32768);
    let read_elems = if double_read { lanes * 2 } else { lanes };
    let (init_clear, ballot_clear) = if branchless {
        // Each of the 64 lanes clears a distinct word with zero branches,
        // keeping the large field interpreter within the 1 MiB compiler stack.
        (
            "page_bits[tid] = 0u; page_bits[64u + tid] = 0u; page_bits[128u + tid] = 0u;".to_string(),
            "page_bits[next * 64u + tid] = 0u;".to_string(),
        )
    } else {
        (
            format!("if (tid < {total_words}u) page_bits[tid] = 0u;"),
            format!("if (tid < {words}u) page_bits[next * {words}u + tid] = 0u;"),
        )
    };
    let read_fn = if double_read {
        format!(
            r#"static uint tb_pr_bank = 0u;

uint tb_page_read(uint tid, uint value, uint lane) {{
    uint base = tb_pr_bank * {lanes}u;
    page_lane_values[base + tid] = value;
    GroupMemoryBarrierWithGroupSync();
    tb_pr_bank ^= 1u;
    return page_lane_values[base + ((tid & ~63u) | (lane & 63u))];
}}"#
        )
    } else {
        r#"uint tb_page_read(uint tid, uint value, uint lane) {
    page_lane_values[tid] = value;
    GroupMemoryBarrierWithGroupSync();
    uint result = page_lane_values[(tid & ~63u) | (lane & 63u)];
    GroupMemoryBarrierWithGroupSync();
    return result;
}"#
        .to_string()
    };
    format!(
        r#"
groupshared uint page_bits[{total_words}];
groupshared uint page_lane_values[{read_elems}];
static uint tb_pb_bank = 0u;

void tb_page_init(uint tid) {{
    {init_clear}
    GroupMemoryBarrierWithGroupSync();
}}

uint2 tb_page_ballot(uint tid, bool vote) {{
    uint base = tb_pb_bank * {words}u;
    uint next = select(tb_pb_bank == 2u, 0u, tb_pb_bank + 1u);
    InterlockedOr(page_bits[base + (tid >> 5)], uint(vote) << (tid & 31u));
    {ballot_clear}
    GroupMemoryBarrierWithGroupSync();
    uint halfWave = base + (tid >> 6) * 2u;
    tb_pb_bank = next;
    return uint2(page_bits[halfWave], page_bits[halfWave + 1u]);
}}

{read_fn}
"#
    )
}

/// Original single-bank form: clear, vote and read separated by three barriers.
fn legacy_declarations(words: usize, lanes: usize, branchless: bool) -> String {
    let (clear, vote) = if branchless {
        // Each of the 64 lanes clears a distinct word. Zero votes contribute
        // zero to the OR. Omitting both branches per vote keeps the large
        // field interpreter within the pipeline compiler's 1 MiB guest stack.
        ("page_bits[tid] = 0u;".to_string(), "InterlockedOr(page_bits[tid >> 5], uint(vote) << (tid & 31u));")
    } else {
        (format!("if (tid < {words}u) page_bits[tid] = 0u;"), SET_BIT)
    };
    let ballot = ballot_function(&clear, vote);
    format!(
        r#"
groupshared uint page_bits[{words}];
groupshared uint page_lane_values[{lanes}];

void tb_page_init(uint tid) {{}}

{ballot}

uint tb_page_read(uint tid, uint value, uint lane) {{
    page_lane_values[tid] = value;
    GroupMemoryBarrierWithGroupSync();
    uint result = page_lane_values[(tid & ~63u) | (lane & 63u)];
    GroupMemoryBarrierWithGroupSync();
    return result;
}}
"#
    )
}

#[cfg(test)]
#[path = "../tests/hlsl/page_waves.rs"]
mod tests;
