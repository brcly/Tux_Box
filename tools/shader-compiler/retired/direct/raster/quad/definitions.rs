//! Vector initialization survives masked writes. A saved mask can restore
//! the validity known at its save, even after an inner selection writes VGPRs.
use super::*;
use std::sync::Arc;

pub(super) type Snapshots = HashMap<Value, Arc<BTreeMap<Reg, Defined>>>;

/// Initialization of a selected phi mask is checked on its corresponding
/// incoming edge. Only components initialized on both edges survive.
pub(super) fn joined_snapshot(
    left: &Snapshots,
    right: &Snapshots,
    a: Value,
    b: Value,
) -> Option<Arc<BTreeMap<Reg, Defined>>> {
    let mut known = (**left.get(&a)?).clone();
    let other = right.get(&b)?;
    known.retain(|reg, kind| {
        let Some(prior) = other.get(reg) else { return false };
        if *kind == Defined::LowHalf || *prior == Defined::LowHalf {
            *kind = Defined::LowHalf;
        }
        true
    });
    (!known.is_empty()).then(|| Arc::new(known))
}

pub(super) fn add_snapshot(target: &mut Snapshots, bit: Value, incoming: Arc<BTreeMap<Reg, Defined>>) {
    match target.entry(bit) {
        std::collections::hash_map::Entry::Vacant(slot) => {
            slot.insert(incoming);
        }
        std::collections::hash_map::Entry::Occupied(mut slot) => {
            let known = Arc::make_mut(slot.get_mut());
            for (&reg, &kind) in incoming.iter() {
                let prior = known.entry(reg).or_insert(kind);
                if kind == Defined::Word {
                    *prior = kind;
                }
            }
        }
    }
}

impl QuadExec {
    /// WQM can run lane-local arithmetic on a register initialized before
    /// WQM. Its result is usable by covered pixels after EXEC is restored.
    /// Quad exchanges and resource operations still require valid helpers.
    pub(in super::super) fn covered_alu(
        &mut self,
        l: &mut Lowering,
        block: usize,
        ins: &Insn,
        defined: &mut BTreeMap<Reg, Defined>,
    ) -> Result<bool, String> {
        let [Opnd::Vgpr(dst)] = ins.dst.as_slice() else { return Ok(false) };
        if self.exec.lanes != Lanes::All
            || super::super::alu::vector_pair(ins)
            || super::super::alu::result_kind(ins, defined) != Defined::Word
            || crate::hlsl::is_quad_exchange(ins)
        {
            return Ok(false);
        }
        let Some(sources) = uniform_alu_sources(ins) else { return Ok(false) };
        let Some(covered) = self.definitions.get(&self.coverage) else { return Ok(false) };
        let mut missing = Vec::new();
        for source in sources {
            let Opnd::Vgpr(n) = *source else { continue };
            let reg = Reg::V(n);
            if defined.get(&reg) != Some(&Defined::Word) {
                if covered.get(&reg) != Some(&Defined::Word) {
                    return Ok(false);
                }
                missing.push(reg);
            }
        }
        if missing.is_empty() {
            return Ok(false);
        }
        let mut inputs = defined.clone();
        inputs.extend(missing.into_iter().map(|reg| (reg, Defined::Word)));
        let reg = l.raster_alu(block, ins, &inputs)?;
        debug_assert_eq!(reg, Reg::V(*dst));
        defined.remove(&reg);
        self.broadcasts.remove(dst);
        self.all_lanes.remove(&reg);
        self.forget_definitions(&BTreeSet::from([reg]));
        Arc::make_mut(self.definitions.entry(self.coverage).or_default()).insert(reg, Defined::Word);
        Ok(true)
    }

    pub(super) fn forget_definitions(&mut self, writes: &BTreeSet<Reg>) {
        for prior in self.definitions.values_mut() {
            if writes.iter().any(|reg| prior.contains_key(reg)) {
                Arc::make_mut(prior).retain(|reg, _| !writes.contains(reg));
            }
        }
    }

    /// A mask assembled through scalar operations may still be a strict
    /// subset of coverage, even when it has no named lane classification.
    pub(in super::super) fn covered_mask(&self, l: &mut Lowering) -> bool {
        let zero = l.dx.i32(0);
        l.body.mask_contains(self.coverage, self.exec.bit, zero, l.dx.i32(1))
    }

    pub(in super::super) fn remember_definitions(&mut self, defined: &BTreeMap<Reg, Defined>) {
        self.definitions.insert(
            self.exec.bit,
            Arc::new(
                defined
                    .iter()
                    .filter_map(|(&reg, &kind)| {
                        (matches!(reg, Reg::V(_)) && matches!(kind, Defined::Word | Defined::LowHalf))
                            .then_some((reg, kind))
                    })
                    .collect(),
            ),
        );
    }

    pub(super) fn restore_definitions(&self, l: &mut Lowering, mask: Mask, defined: &mut BTreeMap<Reg, Defined>) {
        let zero = l.dx.i32(0);
        for (&parent, prior) in &self.definitions {
            if parent == mask.bit || l.body.mask_contains(parent, mask.bit, zero, l.dx.i32(1)) {
                for (&reg, &kind) in prior.iter() {
                    let prior = defined.entry(reg).or_insert(kind);
                    // Several enclosing masks may prove different amounts of
                    // the same word. Hash iteration must not choose the weaker
                    // proof when a full-word proof also covers this selection.
                    if *prior == Defined::LowHalf && kind == Defined::Word {
                        *prior = kind;
                    }
                }
            }
        }
    }

    pub(super) fn merge_definitions(&mut self, other: &Self) {
        self.definitions.retain(|mask, defined| {
            let Some(prior) = other.definitions.get(mask) else { return false };
            if Arc::ptr_eq(defined, prior) {
                return true;
            }
            Arc::make_mut(defined).retain(|reg, kind| {
                let Some(other) = prior.get(reg) else { return false };
                if *kind == Defined::LowHalf || *other == Defined::LowHalf {
                    *kind = Defined::LowHalf;
                }
                true
            });
            !defined.is_empty()
        });
    }

    pub(in super::super) fn forget_partial_definitions(&mut self, defined: &BTreeMap<Reg, Defined>) {
        // A half-only interpolation emitted without a known upper half must
        // not resurrect a full-word proof from an earlier mask interval. The
        // previously initialized lower half still exists in that interval.
        let partials: Vec<_> =
            defined.iter().filter_map(|(&reg, &kind)| (kind == Defined::LowHalf).then_some(reg)).collect();
        if partials.is_empty() {
            return;
        }
        for reg in &partials {
            if let Some(kind) = self.all_lanes.get_mut(reg) {
                *kind = Defined::LowHalf;
            }
        }
        for prior in self.definitions.values_mut() {
            if partials.iter().any(|reg| prior.contains_key(reg)) {
                for reg in &partials {
                    if let Some(kind) = Arc::make_mut(prior).get_mut(reg) {
                        *kind = Defined::LowHalf;
                    }
                }
            }
        }
    }
}
