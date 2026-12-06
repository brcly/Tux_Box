//! Launch registers a translated program reads that nothing supplies.
//!
//! The hardware fills some registers before a program starts: user data
//! (root constants, descriptor-table pointers, root descriptors, heap bases),
//! a few system values after them, and the pixel, vertex or thread inputs in
//! the first VGPRs. The translation assigns the ones it knows how to provide
//! in the setup code before the body, and resolves the descriptor registers
//! statically. Any other launch register the program reads before writing it
//! keeps its declared 0. `finish` lists those in a header line, so a
//! translation that runs with a missing input says so.
use super::*;

/// The launch registers whose meaning this layout knows: the SGPRs the user
/// data spans (root constants, and registers no row names inside that span),
/// the pixel stage's primitive mask after them, and the input VGPRs from
/// `.1.0` up to `.1.1` (the pixel barycentrics, below, are read only by
/// interpolation; compute thread IDs are always supplied). The user-data
/// registers a binding names are left out. SGPRs below the first user-data
/// register and other system values hold what no record describes, so they
/// are not listed. `None` without FSSM user-data records.
fn launch_registers(ex: &ShaderExtract) -> Option<(BTreeSet<u32>, (u32, u32))> {
    let rows = tuxbox_dxbc::compute_table::user_data_records(&ex.fssm)?;
    let (mut first, mut end) = (u32::MAX, 0);
    let mut bound = BTreeSet::new();
    for [class, _, width, _, location] in rows {
        let at = location & 0xff;
        let width = match class {
            0 => width,
            1 | 2 => 2,
            3 | 5 | 6 => 1,
            _ => continue,
        };
        if class != 0 {
            bound.extend(at..at + width);
        }
        first = first.min(at);
        end = end.max(at + width);
    }
    let mut sgprs: BTreeSet<u32> = (first.min(end)..end).filter(|n| !bound.contains(n)).collect();
    let vgprs = match ex.stage {
        Stage::Pixel => {
            sgprs.insert(end);
            let (from, to) = crate::meta::pixel_input_vgprs(&ex.fssm)?;
            (u32::try_from(from).ok()?, u32::try_from(to).ok()?)
        }
        Stage::Vertex => (0, 4),
        Stage::Compute => (0, 0),
        Stage::Geometry | Stage::Hull | Stage::Domain | Stage::Mesh | Stage::Amplification | Stage::Unknown(_) => {
            return None;
        }
    };
    Some((sgprs, vgprs))
}

/// Whether every read of SGPR `register` before it is written copies it on to M0,
/// directly or through other SGPRs: the pixel primitive mask that interpolation
/// takes from M0, which the translation does not need.
fn only_reaches_m0(insns: &[Insn], register: u8) -> bool {
    let mut holds = BTreeSet::from([register]);
    for ins in insns {
        let reads = ins.src.iter().any(|o| matches!(o, Opnd::Sgpr(n) if holds.contains(n)));
        if reads {
            match (ins.mnemonic.as_str(), ins.dst.as_slice()) {
                ("s_mov_b32", [Opnd::M0]) => {}
                ("s_mov_b32", [Opnd::Sgpr(n)]) => {
                    holds.insert(*n);
                    continue;
                }
                _ => return false,
            }
        }
        holds.retain(|&n| !crate::rdna2::clobbers_scalar(ins, n));
    }
    true
}

/// Registers the setup code `prologue` (the text of `main` before the body) assigns.
fn assigned(prologue: &str) -> BTreeSet<&str> {
    prologue
        .split([';', '\n', '{', '}'])
        .filter_map(|statement| {
            let (target, _) = statement.trim().split_once(" = ")?;
            let target = target.trim();
            let numbered = target.len() > 1 && target[1..].bytes().all(|b| b.is_ascii_digit());
            (numbered && (target.starts_with('s') || target.starts_with('v'))).then_some(target)
        })
        .collect()
}

impl Emitter<'_> {
    #[cfg(feature = "direct-dxil")]
    /// The pixel primitive mask follows the last user-data register. The
    /// rasterizer supplies the corresponding primitive for host interpolation.
    pub(in crate::hlsl) fn pixel_primitive_mask(&self) -> Option<u8> {
        if self.ex.stage != Stage::Pixel {
            return None;
        }
        let (regs, _) = launch_registers(self.ex)?;
        let r = u8::try_from(*regs.last()?).ok()?;
        (r >= 8 && only_reaches_m0(&self.insns, r)).then_some(r)
    }

    /// The header line naming the unsupplied launch registers, or nothing.
    pub(in crate::hlsl) fn unsupplied_line(&self) -> String {
        if self.unsupplied.is_empty() {
            return String::new();
        }
        format!("// unsupplied launch registers: {}\n", self.unsupplied.join(" "))
    }

    /// Record the entry-live launch registers that `header` (the translation up
    /// to the body) neither assigns nor binds.
    pub(in crate::hlsl) fn note_unsupplied(&mut self, header: &str) {
        let Some((sgprs, (first_vgpr, vgprs))) = launch_registers(self.ex) else { return };
        let prologue = header.rfind("main(").map_or(header, |at| &header[at..]);
        let assigned = assigned(prologue);
        let insns = &self.insns;
        let primitive_mask = (self.ex.stage == Stage::Pixel).then(|| sgprs.last().copied()).flatten();
        self.unsupplied = self
            .live
            .iter()
            .filter(|register| {
                let number = |prefix| register.strip_prefix(prefix).and_then(|n| n.parse::<u32>().ok());
                let launch = match (number('s'), number('v')) {
                    (Some(n), _) => {
                        sgprs.contains(&n)
                            && !(Some(n) == primitive_mask && u8::try_from(n).is_ok_and(|n| only_reaches_m0(insns, n)))
                    }
                    (_, Some(n)) => (first_vgpr..vgprs).contains(&n),
                    _ => false,
                };
                launch && !assigned.contains(register.as_str())
            })
            .cloned()
            .collect();
    }
}

#[cfg(test)]
#[path = "../../tests/hlsl/launch.rs"]
mod tests;
