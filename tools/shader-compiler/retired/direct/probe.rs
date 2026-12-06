//! A test program's registers in and out, for the checks that run each
//! instruction natively on an RDNA 2 card and compare every result word with
//! the translation (`tools/native_rdna2/check_direct.py`). Record
//! `DispatchThreadID.x` of a raw buffer at `u0` holds a program's inputs and then its
//! results: each `v_mov_b32 vN, literal` that names an input reads the
//! record's word instead of the literal, and the results are stored when the
//! program ends. The HLSL route edits its emitted text the same way
//! (`check_packed_integer_gpu.load_input`).
use super::Lowering;
use super::dx::{Kind, Resource};
use super::ir::Reg;
use crate::rdna2::{Insn, Opnd};
use std::cell::RefCell;
use tuxbox_dxil::module::{Attr, BinOp, Value};

/// A test program's record layout.
#[derive(Clone, Debug, Default)]
pub struct Probe {
    /// The register and placeholder literal of each input, in record order.
    pub inputs: Vec<(u8, u32)>,
    /// The registers stored after the inputs when the program ends.
    pub outputs: Vec<u8>,
    /// Words per record.
    pub stride: u32,
}

thread_local!(static PROBE: RefCell<Option<Probe>> = const { RefCell::new(None) });

/// Translate with `probe`'s registers in and out of the record buffer.
pub fn with_probe<T>(probe: Probe, run: impl FnOnce() -> T) -> T {
    PROBE.with(|p| *p.borrow_mut() = Some(probe));
    let result = run();
    PROBE.with(|p| *p.borrow_mut() = None);
    result
}

fn probe() -> Option<Probe> {
    PROBE.with(|p| p.borrow().clone())
}

impl Lowering<'_, '_> {
    /// The address of word `k` of this thread's record.
    fn record_word(&mut self, block: usize, stride: u32, k: u32) -> Value {
        let i32 = self.dx.t.i32;
        let thread = self.dx.op("dx.op.threadId.i32", i32, &[i32], &[Attr::NoUnwind, Attr::ReadNone]);
        let x = self.dx.i32(0);
        let call = self.dx.call(thread, 93, &[x]);
        let id = self.body.push(block, call, Some(i32));
        let stride = self.dx.i32(stride);
        let base = self.bin(block, BinOp::Mul, id, stride);
        let k = self.dx.i32(k);
        let word = self.bin(block, BinOp::Add, base, k);
        let four = self.dx.i32(4);
        self.bin(block, BinOp::Mul, word, four)
    }

    fn record_handle(&mut self) -> Value {
        self.handle(Resource { kind: Kind::RawUav, register: 0, space: 0 })
    }

    /// An input's move: the record's word in place of its placeholder.
    pub(super) fn probe_input(&mut self, ins: &Insn, block: usize) -> Option<Result<usize, String>> {
        let (Some(Opnd::Vgpr(reg)), Some(&Opnd::Literal(value))) = (ins.dst.first().copied(), ins.src.first()) else {
            return None;
        };
        if ins.mnemonic != "v_mov_b32" || ins.aux.sdwa.is_some() {
            return None;
        }
        let probe = probe()?;
        let k = probe.inputs.iter().position(|&input| input == (reg, value))?;
        let handle = self.record_handle();
        let address = self.record_word(block, probe.stride, u32::try_from(k).ok()?);
        let word = self.raw_word(block, handle, address);
        Some(self.write_vector(block, &Opnd::Vgpr(reg), word).map(|()| block))
    }

    /// The results, after the inputs in the record, as the program ends.
    pub(super) fn probe_outputs(&mut self, block: usize) -> Result<(), String> {
        let Some(probe) = probe() else { return Ok(()) };
        let handle = self.record_handle();
        let first = u32::try_from(probe.inputs.len()).map_err(|_| "direct: probe inputs")?;
        for (k, &reg) in (first..).zip(&probe.outputs) {
            let address = self.record_word(block, probe.stride, k);
            let word = self.body.read(Reg::V(reg), block);
            self.raw_store_word(block, handle, address, word);
        }
        Ok(())
    }
}
