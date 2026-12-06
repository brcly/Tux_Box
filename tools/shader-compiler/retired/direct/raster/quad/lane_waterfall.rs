//! A descriptor waterfall runs each selected lane's body exactly once. When
//! that body has no inter-lane observations, side effects or carried scalar
//! inputs, each lane may execute its own descriptor group independently.
use super::*;

pub(super) struct Independent {
    pub read: usize,
    pub scalars: BTreeSet<Reg>,
    pub quad_driver: Option<u8>,
    pub stable_samples: Vec<usize>,
}

impl QuadExec {
    /// Implicit derivatives can survive descriptor grouping only when all
    /// quad coordinates exist on entry and stay unchanged for every group.
    /// A coordinate written even after the sample affects later groups.
    fn stable_derivatives(
        &self,
        l: &Lowering,
        ins: &Insn,
        body: &[usize],
        available: &BTreeSet<Reg>,
        enclosed: bool,
    ) -> bool {
        if ins.mnemonic != "image_sample" || ins.aux.imm != 1 || ins.raw[1] & (1 << 30) != 0 {
            return false;
        }
        let [addresses @ .., Opnd::Sgpr(_), _] = ins.src.as_slice() else { return false };
        (0..2).all(|k| {
            let Ok(Opnd::Vgpr(coord)) = super::super::resources::image_address(ins, addresses, k) else {
                return false;
            };
            (enclosed || available.contains(&Reg::V(coord)))
                && body.iter().all(|&at| {
                    let op = &l.em.insns[at];
                    if op.mnemonic == "v_swap_b32" {
                        return false;
                    }
                    !op.dst.iter().any(|dst| {
                        let Opnd::Vgpr(base) = *dst else { return false };
                        (u16::from(base)..u16::from(base) + crate::hlsl::heap_offsets::result_words(op).max(1))
                            .contains(&u16::from(coord))
                    })
                })
        })
    }

    pub(super) fn independent_waterfall(
        &self,
        l: &mut Lowering,
        latch: usize,
        defined: &BTreeMap<Reg, Defined>,
        parent_samples: &[usize],
    ) -> Option<Independent> {
        let shape = self.waterfall_shape(l, latch, true)?;
        let whole =
            matches!(self.exec.lanes, Lanes::All | Lanes::SelectedQuads | Lanes::SurvivorQuads | Lanes::PriorQuads);
        let implicit = shape.body.iter().any(|&at| l.em.insns[at].mnemonic == "image_sample");
        // A group with implicit derivatives runs on a whole host quad. Only
        // the sample may access vector memory. All descriptor arithmetic must
        // be scalar so that an inactive neighbor observes the selected key.
        let grouped = implicit
            && shape.body.iter().all(|&at| {
                let ins = &l.em.insns[at];
                matches!(ins.enc, Enc::Smem | Enc::Sop1 | Enc::Sop2 | Enc::Sopk | Enc::Sopc)
                    || ins.mnemonic == "image_sample"
            });
        if implicit && !whole && !grouped {
            return None;
        }
        let mut available = BTreeSet::new();
        if implicit {
            let mut add = |defs: &BTreeMap<Reg, Defined>| {
                available.extend(
                    defs.iter()
                        .filter_map(|(&reg, &kind)| (matches!(reg, Reg::V(_)) && kind == Defined::Word).then_some(reg)),
                )
            };
            add(&self.all_lanes);
            if whole {
                add(defined);
            }
            let (zero, one) = (l.dx.i32(0), l.dx.i32(1));
            // Every neighbor of a selected lane is inside the enclosing WQM
            // mask, even when this descriptor loop starts with a smaller EXEC.
            for (&parent, snapshot) in &self.definitions {
                if l.body.quad_masks.contains_key(&parent) && l.body.mask_contains(parent, self.exec.bit, zero, one) {
                    add(snapshot);
                }
            }
        }
        for &at in &shape.body {
            let ins = &l.em.insns[at];
            if ins.src.iter().any(|op| matches!(op, Opnd::ExecLo | Opnd::ExecHi | Opnd::M0)) {
                return None;
            }
            let safe = match ins.enc {
                Enc::Sop1 | Enc::Sop2 | Enc::Sopk | Enc::Sopc => {
                    !ins.mnemonic.contains("getpc")
                        && !ins.mnemonic.contains("setpc")
                        && !ins.mnemonic.contains("getreg")
                        && !ins.mnemonic.contains("setreg")
                }
                Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vopc => {
                    ins.op < 0x7f00
                        && !crate::hlsl::is_quad_exchange(ins)
                        && !ins.mnemonic.contains("readlane")
                        && !ins.mnemonic.contains("readfirstlane")
                        && !ins.mnemonic.contains("writelane")
                        && !ins.mnemonic.contains("permlane")
                }
                Enc::Smem => {
                    (ins.mnemonic.starts_with("s_load_") || ins.mnemonic.starts_with("s_buffer_load_"))
                        && (matches!(
                            l.em.res.get(&at).map(Vec::as_slice),
                            Some([Res::Cb(_)
                                | Res::Raw(_, false)
                                | Res::Buf(_, false)
                                | Res::HeapLoad(_)
                                | Res::HeapSamplerLoad(_)])
                        ) || ins.op <= 4
                            && (l.em.dsel_loads.contains_key(&at) || l.em.root_sampler_loads.contains_key(&at)))
                }
                Enc::Mubuf | Enc::Mtbuf => {
                    ins.mnemonic.contains("load")
                        && matches!(
                            l.em.res.get(&at).map(Vec::as_slice),
                            Some([Res::CbDyn(_) | Res::Raw(_, false) | Res::Buf(_, false) | Res::HeapRaw(_)])
                        )
                }
                Enc::Mimg => {
                    matches!(
                        ins.mnemonic.trim_end_matches("_o"),
                        "image_load"
                            | "image_load_mip"
                            | "image_get_resinfo"
                            | "image_sample_lz"
                            | "image_sample_l"
                            | "image_sample_d"
                            | "image_sample_c_lz"
                            | "image_gather4_lz"
                    ) || self.stable_derivatives(l, ins, &shape.body, &available, parent_samples.contains(&at))
                }
                Enc::Sopp | Enc::Vinterp | Enc::Ds | Enc::Flat | Enc::Exp | Enc::Unknown => false,
            };
            let readonly_image = ins.enc != Enc::Mimg
                || l.em.res.get(&at).is_some_and(|views| {
                    views.iter().all(|view| {
                        matches!(
                            view,
                            Res::Tex(..)
                                | Res::HeapTexture(..)
                                | Res::Samp(_)
                                | Res::HeapSampler(_)
                                | Res::HeapSamplerDyn(_)
                        )
                    })
                });
            if !safe || !readonly_image {
                return None;
            }
        }
        let code = &l.em.insns;
        let tail = (l.current..latch)
            .rev()
            .find(|&at| !matches!(code[at].mnemonic.as_str(), "s_nop" | "v_nop" | "s_waitcnt"))?;
        // Each trip must retire its selected lanes from the next trip’s driver.
        if code[tail].dst != [Opnd::Sgpr(shape.driver)] {
            return None;
        }
        let written: BTreeSet<_> = (0..106)
            .filter(|&n| code[l.current..=tail].iter().any(|ins| crate::rdna2::clobbers_scalar(ins, n)))
            .collect();
        let mut local = BTreeSet::new();
        let mut scc_defined = false;
        let vcc_written = code[l.current..tail].iter().any(super::super::alu::writes_vcc);
        let mut vcc_defined = false;
        // A scalar accumulator can change once per other descriptor group.
        // Reject every read of a body-written scalar before its local write,
        // including hidden address/descriptor words and SMEM offset operands.
        for ins in &code[l.current..tail] {
            let implicit = crate::hlsl::emitter::live_reads::destination_reads(ins);
            if implicit.iter().any(|op| matches!(op, Opnd::Sgpr(n) if written.contains(n) && !local.contains(n))) {
                return None;
            }
            let reads_vcc = ins.src.iter().chain(&implicit).any(|op| matches!(op, Opnd::VccLo | Opnd::VccHi))
                || ins.mnemonic == "v_cndmask_b32" && ins.enc == Enc::Vop2
                || matches!(ins.mnemonic.as_str(), "v_add_co_ci_u32" | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32");
            if vcc_written && reads_vcc && !vcc_defined {
                return None;
            }
            if written.iter().any(|&n| {
                !local.contains(&n)
                    && (crate::hlsl::rewrite::reads_sgpr(ins, n)
                        || ins.mnemonic.ends_with("64")
                            && matches!(ins.enc, Enc::Vop3 | Enc::Vopc)
                            && ins
                                .src
                                .iter()
                                .take(2)
                                .any(|op| matches!(op, Opnd::Sgpr(base) if base.checked_add(1) == Some(n))))
            }) || crate::hlsl::reads_scc(ins) && !scc_defined
            {
                return None;
            }
            for &n in &written {
                if crate::rdna2::clobbers_scalar(ins, n) {
                    local.insert(n);
                }
            }
            if branch::invalidates_condition(ins) {
                scc_defined = true;
            }
            vcc_defined |= super::super::alu::writes_vcc(ins);
        }
        let mut scalars: BTreeSet<_> = written.into_iter().map(Reg::S).collect();
        scalars.insert(Reg::Scc); // WREXEC sets SCC on every trip.
        if vcc_written {
            scalars.extend([Reg::VccLo, Reg::VccHi]);
        }
        let stable_samples = shape.body.into_iter().filter(|&at| code[at].mnemonic == "image_sample").collect();
        Some(Independent { read: shape.read, scalars, quad_driver: grouped.then_some(shape.driver), stable_samples })
    }

    pub(in super::super) fn waterfall_lane_read(
        &mut self,
        l: &mut Lowering,
        block: usize,
        ins: &Insn,
        grouped: bool,
        defined: &mut BTreeMap<Reg, Defined>,
    ) -> Result<(), String> {
        let ([Opnd::Sgpr(dst)], [Opnd::Vgpr(src)]) = (ins.dst.as_slice(), ins.src.as_slice()) else {
            return Err("direct: malformed independent waterfall read".into());
        };
        l.check_raster_operand(&Opnd::Vgpr(*src), defined)?;
        let value = l.body.read(Reg::V(*src), block);
        self.clobber(*dst, 1);
        if grouped {
            // The quad guard and back edge both require a remaining lane.
            // Pick its index uniformly before reading the descriptor key.
            let i32 = l.dx.t.i32;
            let f = l.dx.op("dx.op.quadReadLaneAt.i32", i32, &[i32, i32], &[Attr::NoUnwind]);
            l.dx.uses_wave_ops();
            let mut lane = l.dx.i32(3);
            let zero = l.dx.i32(0);
            for n in (0..3).rev() {
                let index = l.dx.i32(n);
                let read = l.dx.call(f, 122, &[self.exec.bit, index]);
                let bit = l.body.push(block, read, Some(i32));
                let set = l.compare(block, Predicate::Ne, bit, zero);
                lane = l.select(block, set, index, lane);
            }
            let read = l.dx.call(f, 122, &[value, lane]);
            let key = l.body.push(block, read, Some(i32));
            l.body.write(Reg::S(*dst), block, key);
            defined.insert(Reg::S(*dst), Defined::Word);
            return Ok(());
        }
        l.body.write(Reg::S(*dst), block, value);
        defined.insert(Reg::S(*dst), Defined::Word);
        // Inside this independent body, SGPRs are shared by the selected
        // descriptor group. The guard's merge removes these temporary facts
        // before any later wave-wide consumer can observe them.
        self.broadcasts.insert(*src, (value, self.exec, value));
        Ok(())
    }
}
