//! Decode the GFX10 instructions stored in native Xbox shader programs.
//! Instruction lengths, opcode names and register fields are defined by the
//! encoding, opcodes and operands modules respectively.

mod encoding;
mod opcodes;
mod operands;

/// Encoding family identified by the instruction prefix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Enc {
    /// Scalar ALU with two sources (SOP2).
    Sop2,
    /// Scalar ALU with a 16-bit immediate (SOPK).
    Sopk,
    /// Scalar ALU with one source (SOP1).
    Sop1,
    /// Scalar compare writing SCC (SOPC).
    Sopc,
    /// Scalar program control: branches, waits and messages (SOPP).
    Sopp,
    /// Scalar memory loads (SMEM).
    Smem,
    /// Vector ALU with two sources (VOP2).
    Vop2,
    /// Vector ALU with one source (VOP1).
    Vop1,
    /// Vector compare writing VCC (VOPC).
    Vopc,
    /// Vector ALU in the 64-bit encoding with modifiers (VOP3).
    Vop3,
    /// Vector parameter interpolation (VINTRP).
    Vinterp,
    /// Local data share access (DS).
    Ds,
    /// Untyped buffer memory (MUBUF).
    Mubuf,
    /// Typed buffer memory (MTBUF).
    Mtbuf,
    /// Image memory and sampling (MIMG).
    Mimg,
    /// Flat, global and scratch memory (FLAT).
    Flat,
    /// Export to a render target, position or parameter (EXP).
    Exp,
    /// A prefix this decoder does not know.
    Unknown,
}

/// Encoded register or value. A register group is named by its first register.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Opnd {
    /// Scalar register `s[n]`.
    Sgpr(u8),
    /// Vector register `v[n]`.
    Vgpr(u8),
    /// Low half of the vector condition code.
    VccLo,
    /// High half of the vector condition code.
    VccHi,
    /// Low half of the execution mask.
    ExecLo,
    /// High half of the execution mask.
    ExecHi,
    /// The M0 memory and message register.
    M0,
    /// The scalar condition code bit.
    Scc,
    /// The null destination, which discards writes.
    Null,
    /// An inline integer constant.
    ConstInt(i64),
    /// An inline floating-point constant.
    ConstF32(f32),
    /// A 32-bit literal that follows the instruction.
    Literal(u32),
    /// A source selector this decoder keeps undecoded.
    Raw(u16),
    /// Temporary allocated by the HLSL translator.
    Temp(u16),
}

/// Encoding-specific controls, such as a branch offset, export target, memory
/// access mask or a sub-dword addressing control word.
#[derive(Debug, Clone, Default)]
pub struct InsnAux {
    /// The encoding's main immediate: branch offset, memory offset, SIMM16 or export target.
    pub imm: i64,
    /// A small field mask, such as the image channel mask or the absolute-value and negate bits.
    pub mask: u8,
    /// A secondary immediate, such as an export or interpolation channel, or an output modifier.
    pub imm2: i64,
    /// The SDWA or DPP control word, when the instruction carries one.
    pub sdwa: Option<u32>,
}

/// One instruction and its position in the input byte stream.
#[derive(Debug, Clone)]
pub struct Insn {
    /// Byte offset of the instruction in the program.
    pub offset: usize,
    /// Length in dwords, including any literal.
    pub dwords: usize,
    /// The encoding family.
    pub enc: Enc,
    /// The opcode within its encoding.
    pub op: u32,
    /// The instruction's dwords as stored.
    pub raw: Vec<u32>,
    /// The opcode name, as the RDNA 2 ISA guide spells it.
    pub mnemonic: String,
    /// Destination operands.
    pub dst: Vec<Opnd>,
    /// Source operands.
    pub src: Vec<Opnd>,
    /// Encoding-specific controls.
    pub aux: InsnAux,
}

impl Insn {
    /// The byte offset as a signed program counter, for branch arithmetic.
    #[must_use]
    pub fn pc(&self) -> i64 {
        pc(self.offset)
    }

    /// Whether all dwords required by this instruction's encoding are present.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.raw
            .first()
            .is_some_and(|&first| self.raw.len() == encoding::instr_len(self.enc, first, self.raw.get(1).copied()))
    }
}

// Scalar bit counts and searches read a pair, but only overwrite one SGPR.
// S_BITREPLICATE_B64_B32 reads one SGPR and writes a pair.
/// Whether an instruction named `mnemonic` writes a 64-bit scalar result.
#[must_use]
pub fn wide_bit_result(mnemonic: &str) -> bool {
    mnemonic.ends_with("_b64") && !mnemonic.ends_with("_i32_b64") || mnemonic == "s_bitreplicate_b64_b32"
}

/// Whether `op` writes scalar register `register`, counting every register of a multi-dword result.
#[must_use]
pub fn writes_scalar(op: &Insn, register: u8) -> bool {
    let m = op.mnemonic.as_str();
    let width = if m.ends_with("dwordx16") {
        16
    } else if m.ends_with("dwordx8") {
        8
    } else if m.ends_with("dwordx4") {
        4
    } else if m.ends_with("dwordx2")
        || wide_bit_result(m)
        || (m.ends_with("_i64") && !m.ends_with("_i32_i64"))
        || m.ends_with("_u64")
        || m.starts_with("v_cmp")
        || matches!(m, "s_memtime" | "s_memrealtime")
    {
        2
    } else {
        1
    };
    op.dst.iter().any(|dst| {
        let base = match *dst {
            Opnd::Sgpr(n) => n,
            Opnd::Vgpr(n) if m == "v_readlane_b32" => n, // scalar destination in the VOP3 encoding
            Opnd::Vgpr(_)
            | Opnd::VccLo
            | Opnd::VccHi
            | Opnd::ExecLo
            | Opnd::ExecHi
            | Opnd::M0
            | Opnd::Scc
            | Opnd::Null
            | Opnd::ConstInt(_)
            | Opnd::ConstF32(_)
            | Opnd::Literal(_)
            | Opnd::Raw(_)
            | Opnd::Temp(_) => return false,
        };
        (base..base.saturating_add(width)).contains(&register)
    })
}

/// Includes VOP3B secondary scalar destinations when tracking a reaching definition.
#[must_use]
pub fn clobbers_scalar(op: &Insn, reg: u8) -> bool {
    if writes_scalar(op, reg) {
        return true;
    }
    if op.enc == Enc::Vop3
        && (op.mnemonic.contains("_co_")
            || matches!(
                op.mnemonic.as_str(),
                "v_mad_u64_u32" | "v_mad_i64_i32" | "v_div_scale_f32" | "v_div_scale_f64"
            ))
    {
        let dst = ((op.raw[0] >> 8) & 127) as u8;
        return reg == dst || reg == dst + 1;
    }
    op.enc == Enc::Vop3 && op.mnemonic == "v_readfirstlane_b32" && op.raw[0] & 127 == u32::from(reg)
}

/// Source interpretation of the overlapping legacy multiply-add encodings.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SourceIsa {
    /// Xbox's mixed instruction table, with GFX10.1 legacy MAC/MAD.
    #[default]
    Xbox,
    /// A program known to use the GFX10.3 legacy FMAC/FMA encodings.
    Gfx103,
}

impl std::str::FromStr for SourceIsa {
    type Err = &'static str;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        match name {
            "xbox" => Ok(Self::Xbox),
            "gfx10.3" => Ok(Self::Gfx103),
            _ => Err("--source-isa expects xbox or gfx10.3"),
        }
    }
}

/// Iterate over complete dwords, including available words of a truncated final
/// instruction. Offsets are relative to the start of `isa`, in bytes.
pub fn instructions(isa: &[u8]) -> impl Iterator<Item = Insn> + '_ {
    instructions_for(isa, SourceIsa::Xbox)
}

/// Decode using the supplied source target. It affects only the three
/// encodings shared by legacy MAC/MAD and fused FMAC/FMA.
pub fn instructions_for(isa: &[u8], source: SourceIsa) -> impl Iterator<Item = Insn> + '_ {
    let (words, _) = isa.as_chunks::<4>();
    let mut cursor = 0;
    std::iter::from_fn(move || {
        let rest = &words[cursor..];
        let first = u32::from_le_bytes(*rest.first()?);
        let next = rest.get(1).copied().map(u32::from_le_bytes);
        let enc = encoding::classify(first);
        let dwords = encoding::instr_len(enc, first, next).min(rest.len());
        let raw: Vec<_> = rest[..dwords].iter().copied().map(u32::from_le_bytes).collect();
        let op = encoding::opcode_field(enc, first, next);
        let name = match (source, opcodes::lookup(enc, op)) {
            (SourceIsa::Gfx103, Some("v_mac_legacy_f32")) => Some("v_fmac_legacy_f32"),
            (SourceIsa::Gfx103, Some("v_mad_legacy_f32")) => Some("v_fma_legacy_f32"),
            (_, name) => name,
        };
        let mnemonic = name.map_or_else(|| format!("{enc:?}<{op:#x}>").to_ascii_lowercase(), str::to_owned);
        // Note: VOPC V_CMPX_* decodes with VCC as its destination although
        // GFX10 writes only EXEC. Translator passes rely on that shape and the
        // emitter writes EXEC; changing it here needs those passes audited.
        let (dst, src, aux) = operands::decode_operands(enc, &raw);
        let offset = cursor * 4;
        cursor += dwords;
        Some(Insn { offset, dwords, enc, op, raw, mnemonic, dst, src, aux })
    })
}

/// A program byte offset as a signed program counter, for branch arithmetic.
/// Programs are far smaller than 2^63 bytes.
///
/// # Panics
///
/// If `offset` exceeds `i64::MAX`, which no program reaches.
#[must_use]
pub fn pc(offset: usize) -> i64 {
    i64::try_from(offset).expect("a program offset under 2^63")
}

/// The 32 bits a scalar operand receives from a decoded immediate: an inline
/// integer constant or a sign-extended SIMM16, both held as `i64`.
#[must_use]
pub fn low_word(k: i64) -> u32 {
    (k.cast_unsigned() & 0xffff_ffff) as u32
}

/// The displacement of a PC-relative jump, from the end of its `s_getpc_b64`.
///
/// `seq` is the jump's last three or four instructions: `s_getpc_b64 s[n:n+1]`,
/// `s_add_u32` or `s_sub_u32` of a constant to `sn`, for a long jump the carry
/// into `sn+1` (`s_addc_u32` of 0 or -1, `s_subb_u32` of 0), then
/// `s_setpc_b64 s[n:n+1]`. The compiler places out-of-range branch targets in
/// islands past the program's end and reaches them, and returns from them,
/// this way.
#[must_use]
pub fn pc_relative_jump(seq: &[Insn]) -> Option<i64> {
    let (pc, step, carry, jump) = match seq {
        [pc, step, carry, jump] => (pc, step, Some(carry), jump),
        [pc, step, jump] => (pc, step, None, jump),
        _ => return None,
    };
    let Some(&Opnd::Sgpr(base)) = pc.dst.first() else { return None };
    let low = Some(&Opnd::Sgpr(base));
    let high = Some(&Opnd::Sgpr(base.checked_add(1)?));
    let subtract = match step.mnemonic.as_str() {
        "s_add_u32" => false,
        "s_sub_u32" => true,
        _ => return None,
    };
    if pc.mnemonic != "s_getpc_b64"
        || jump.mnemonic != "s_setpc_b64"
        || jump.src.first() != low
        || step.dst.first() != low
        || step.src.first() != low
    {
        return None;
    }
    let constant = match step.src.get(1) {
        Some(Opnd::Literal(k)) => *k,
        Some(Opnd::ConstInt(k)) => low_word(*k),
        _ => return None,
    };
    let magnitude = match carry {
        // Without the carry the high word is unchanged: the low word must not wrap.
        None => i64::from(constant.cast_signed()),
        Some(carry) => {
            if carry.dst.first() != high || carry.src.first() != high {
                return None;
            }
            let word = match (carry.mnemonic.as_str(), carry.src.get(1), subtract) {
                ("s_addc_u32", Some(Opnd::ConstInt(k @ (0 | -1))), false) => *k,
                ("s_subb_u32", Some(Opnd::ConstInt(0)), true) => 0,
                _ => return None,
            };
            (word << 32) + i64::from(constant)
        }
    };
    Some(if subtract { -magnitude } else { magnitude })
}

/// Decode the full stream for consumers that need indexed instruction access.
#[must_use]
pub fn disassemble(isa: &[u8]) -> Vec<Insn> {
    instructions(isa).collect()
}

#[cfg(test)]
#[path = "../tests/rdna2/mod.rs"]
mod tests;
