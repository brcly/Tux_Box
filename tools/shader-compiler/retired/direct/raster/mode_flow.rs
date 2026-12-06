//! A per-quad guard cannot export a guest wave's rounding-mode update.
//! Accept local FP_ROUND16_64 writes only when every continuing path either
//! overwrites that field or terminates before observing it again.
use super::{Insn, branch};
use std::collections::BTreeSet;

pub(super) fn rounding_write(ins: &Insn) -> bool {
    ins.mnemonic == "s_setreg_imm32_b32"
        && ins.raw[0] & 0xffff == 0x0881
        && ins.raw.get(1).is_some_and(|value| *value <= 3)
}

pub(super) fn local_rounding(code: &[Insn], start: usize, end: usize) -> bool {
    if !code[start..end].iter().any(rounding_write) {
        return true;
    }
    let mut pending = vec![end];
    let mut seen = BTreeSet::new();
    while let Some(at) = pending.pop() {
        if !seen.insert(at) {
            continue;
        }
        let Some(ins) = code.get(at) else { return false };
        let m = ins.mnemonic.as_str();
        if rounding_write(ins) || m == "s_endpgm" {
            continue;
        }
        // Every binary16 value is exactly representable in binary32.
        // Widening, explicit RTZ packing and raw packing do not read this field.
        if (m.contains("f16") && !matches!(m, "v_cvt_f32_f16" | "v_cvt_pkrtz_f16_f32" | "v_pack_b32_f16"))
            || m.contains("f64")
            || m == "s_getreg_b32" && ins.raw[0] & 63 == 1
            || matches!(m, "s_setpc_b64" | "s_swappc_b64")
        {
            return false;
        }
        let jump = m == "s_branch";
        if jump || m.starts_with("s_cbranch_") {
            let Ok(target) = branch::target(code, ins) else { return false };
            pending.push(target);
        }
        if !jump {
            pending.push(at + 1);
        }
    }
    true
}
