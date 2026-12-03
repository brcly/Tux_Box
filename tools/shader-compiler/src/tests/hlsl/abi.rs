use super::*;

#[test]
fn scc_from_mask_skips_uniform_scalar_arithmetic_and_bit_counts() {
    let op = |mnemonic: &str, enc: Enc, opcode: u32, dst: Vec<Opnd>, src: Vec<Opnd>, offset: usize, imm: i64| {
        let mut ins = Insn {
            offset,
            dwords: 1,
            enc,
            op: opcode,
            raw: vec![0],
            mnemonic: mnemonic.into(),
            dst,
            src,
            aux: Default::default(),
        };
        ins.aux.imm = imm;
        ins
    };
    let add_pair = vec![
        op("s_add_u32", Enc::Sop2, 0, vec![Opnd::Sgpr(2)], vec![Opnd::Sgpr(0), Opnd::Literal(0x100)], 0, 0),
        op("s_addc_u32", Enc::Sop2, 4, vec![Opnd::Sgpr(3)], vec![Opnd::Sgpr(1), Opnd::ConstInt(0)], 8, 0),
    ];
    assert!(!scc_from_mask(&add_pair, 1));
    let bcnt_pair = vec![
        op("s_bcnt1_i32_b64", Enc::Sop1, 9, vec![Opnd::Sgpr(2)], vec![Opnd::Sgpr(4)], 0, 0),
        op("s_cbranch_scc1", Enc::Sopp, 5, vec![], vec![], 4, 2),
    ];
    assert!(!scc_from_mask(&bcnt_pair, 1));
    let mask_pair = vec![
        op("s_and_b64", Enc::Sop2, 15, vec![Opnd::Sgpr(2)], vec![Opnd::ExecLo, Opnd::VccLo], 0, 0),
        op("s_cbranch_scc1", Enc::Sopp, 5, vec![], vec![], 4, 2),
    ];
    assert!(scc_from_mask(&mask_pair, 1));
}
