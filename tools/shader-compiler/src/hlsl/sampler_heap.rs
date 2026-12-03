//! FSSM descriptor-table and root-constant entry registers.
use crate::{ShaderExtract, Stage, meta::RootParamKind};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct DirectSampler {
    pub register: u32,
    pub space: u32,
    pub count: u32,
    pub component: u32,
}

/// The title's own root parameters. The runtime appends its private root SRVs
/// (space 32766: the heap index map and the stride table) after them. The
/// console program was compiled without those, so they take no launch register
/// and are no part of the layout its registers follow.
pub(super) fn guest_params(root: &crate::meta::RootSig) -> &[crate::meta::RootParam] {
    let private = root
        .params
        .iter()
        .rev()
        .take_while(|p| matches!(p.kind, RootParamKind::Descriptor { kind: 3, space: 32766, .. }))
        .count();
    &root.params[..root.params.len() - private]
}

pub(super) fn constants(ex: &ShaderExtract) -> Option<(u8, DirectSampler)> {
    use tuxbox_dxbc::compute_table::records;
    let root = ex.root_sig.as_ref()?;
    // The pixel form names the index map itself; compute roots are matched as
    // the title declared them.
    let params = if ex.stage == Stage::Compute { guest_params(root) } else { root.params.as_slice() };
    let (index, start) = match (ex.stage, params) {
        (Stage::Pixel, [table, _, rest @ ..])
            if matches!(table.kind, RootParamKind::Table(_))
                && (rest.is_empty()
                    || matches!(rest, [map] if matches!(map.kind, RootParamKind::Descriptor {kind: 3, register: 0, space: 32766}))) =>
        {
            (1, 9u8)
        }
        (Stage::Compute, [table, _]) if matches!(table.kind, RootParamKind::Table(_)) => (1, 5),
        (Stage::Compute, [first, second, _])
            if matches!(first.kind, RootParamKind::Table(_)) && matches!(second.kind, RootParamKind::Table(_)) =>
        {
            (2, 6)
        }
        _ => return None,
    };
    let constants = &root.params[index];
    let RootParamKind::Constants { register, space, num32 } = constants.kind else {
        return None;
    };
    let index = u32::try_from(index).ok()?;
    if ex.stage == Stage::Compute
        && let Some(count) = renamed_constants(ex, index, start, num32, register)
    {
        return Some((start, DirectSampler { register, space, count, component: 0 }));
    }
    if !(1..=4).contains(&num32)
        || !records(&ex.fssm)?.any(|[class, offset, reg, _, location]| {
            class == 2 && offset == 0 && reg == register && location == (index << 16 | (u32::from(start) << 8) | 4)
        })
    {
        return None;
    }
    if !ex.resources.iter().any(|r| (r.res_type, r.space, r.lower, r.upper) == (2, space, register, register)) {
        return None;
    }
    Some((start, DirectSampler { register, space, count: num32, component: 0 }))
}

/// Root constants whose register differs between the program and the pipeline's root
/// signature. The console fills the launch registers by root parameter, so one program runs
/// under root signatures that number the constants differently; the host binds them by
/// register and needs the root signature's. Returns how many registers are filled.
fn renamed_constants(ex: &ShaderExtract, index: u32, start: u8, num32: u32, register: u32) -> Option<u32> {
    use tuxbox_dxbc::compute_table::{records, user_data_records};
    let mut rows = user_data_records(&ex.fssm)?.filter(|&[class, ..]| class == 0);
    let [_, 0, count @ 1..=4, name, location] = rows.next()? else { return None };
    if rows.next().is_some() || count > num32 || name == register || location != index << 8 | u32::from(start) {
        return None;
    }
    let mut used = records(&ex.fssm)?.filter(|&[class, ..]| class == 2);
    if used.next()? != [2, 0, name, 0, location << 8 | 4] || used.next().is_some() {
        return None;
    }
    let mut bound = ex.resources.iter().filter(|r| r.res_type == 2 && r.lower <= name && name <= r.upper);
    let binding = bound.next()?;
    (bound.next().is_none() && binding.lower == binding.upper).then_some(count)
}

/// Root constants of a root-less program: the first user SGPR and the constant buffer.
///
/// The FSSM user-data row of class 0 names the launch registers the root constants fill
/// (count, register, root parameter and first SGPR). The used-resource row of class 2
/// repeats register and location, and PSV gives the register's space. Accept the program
/// only when exactly one of each exists and all agree; the pipeline's root signature, which
/// the program was compiled against, holds the constants at that register.
pub(super) fn rootless_constants(ex: &ShaderExtract) -> Option<(u8, DirectSampler)> {
    if ex.root_sig.is_some() || !matches!(ex.stage, Stage::Pixel | Stage::Vertex | Stage::Compute) {
        return None;
    }
    launch_constants(ex).map(|(_, start, key)| (start, key))
}

/// Root constants of a vertex, pixel or compute program translated against a root signature,
/// whatever parameters come before them. The records are the ones `rootless_constants` reads. They also
/// number the root parameter, which must be one of constants that holds them all; the host
/// binds it under the register the root gives it.
pub(super) fn rooted_constants(ex: &ShaderExtract) -> Option<(u8, DirectSampler)> {
    let root = ex.root_sig.as_ref()?;
    // D3D12_SHADER_VISIBILITY: 1 vertex, 5 pixel. A compute root is visible to all.
    let own = match ex.stage {
        Stage::Vertex => 1,
        Stage::Pixel => 5,
        Stage::Compute => 0,
        Stage::Geometry | Stage::Hull | Stage::Domain | Stage::Mesh | Stage::Amplification | Stage::Unknown(_) => {
            return None;
        }
    };
    let (param, start, key) = launch_constants(ex)?;
    let param = root.params.get(param)?;
    let RootParamKind::Constants { register, space, num32 } = param.kind else {
        return None;
    };
    (key.count <= num32 && (param.visibility == 0 || param.visibility == own))
        .then_some((start, DirectSampler { register, space, ..key }))
}

/// The root parameter, first user SGPR and constant buffer of a program's only root constants.
fn launch_constants(ex: &ShaderExtract) -> Option<(usize, u8, DirectSampler)> {
    use tuxbox_dxbc::compute_table::{records, user_data_records};
    let mut rows = user_data_records(&ex.fssm)?.filter(|&[class, ..]| class == 0);
    let [_, 0, count @ 1..=32, register, location @ 0..=0xffff] = rows.next()? else { return None };
    if rows.next().is_some() {
        return None;
    }
    let mut used = records(&ex.fssm)?.filter(|&[class, ..]| class == 2);
    if used.next()? != [2, 0, register, 0, location << 8 | 4] || used.next().is_some() {
        return None;
    }
    let mut bound = ex.resources.iter().filter(|r| r.res_type == 2 && r.lower <= register && register <= r.upper);
    let binding = bound.next()?;
    if bound.next().is_some() || binding.lower != binding.upper {
        return None;
    }
    let start = (location & 0xff) as u8;
    (u32::from(start) + count <= 104).then_some((
        (location >> 8) as usize,
        start,
        DirectSampler { register, space: binding.space, count, component: 0 },
    ))
}

/// First SGPR after the user data of a compute program, where the hardware puts the group
/// ID. FSSM user-data rows name every launch argument: root constants (class 0, one SGPR
/// each), root descriptors (1 and 2, a pair), descriptor tables (3) and the heap bases
/// (5 and 6, one each). Static samplers (4) take no register.
pub(super) fn user_data_end(ex: &ShaderExtract) -> Option<usize> {
    let mut end = 0;
    for [class, _, width, _, location] in tuxbox_dxbc::compute_table::user_data_records(&ex.fssm)? {
        let width = match class {
            0 => width,
            1 | 2 => 2,
            3 | 5 | 6 => 1,
            4 => continue,
            _ => return None,
        };
        end = end.max((location & 0xff) as usize + width as usize);
    }
    (4..=100).contains(&end).then_some(end)
}

/// User SGPRs that root constants fill, read or not.
pub(super) fn constant_sgprs(ex: &ShaderExtract) -> Vec<String> {
    tuxbox_dxbc::compute_table::user_data_records(&ex.fssm)
        .into_iter()
        .flatten()
        .filter(|&[class, ..]| class == 0)
        .flat_map(|[_, _, count, _, location]| (0..count.min(104)).map(move |k| format!("s{}", (location & 0xff) + k)))
        .collect()
}

/// Whether the program's records say it uses a root constant.
pub(super) fn reads_constants(ex: &ShaderExtract) -> bool {
    tuxbox_dxbc::compute_table::records(&ex.fssm).into_iter().flatten().any(|[class, ..]| class == 2)
}

/// A header line naming the root constants a program reads and never receives: they stay zero.
/// Empty when there are none. Programs with a packed plan, and mesh programs, bind theirs by name.
pub(super) fn unresolved_inputs(ex: &ShaderExtract, packed: bool, live: &[String]) -> String {
    if packed || !matches!(ex.stage, Stage::Vertex | Stage::Pixel | Stage::Compute) {
        return String::new();
    }
    let filled = resolved_constants(ex, packed)
        .map_or_else(Vec::new, |(start, key)| (0..key.count).map(|k| format!("s{}", u32::from(start) + k)).collect());
    let unset: Vec<String> =
        constant_sgprs(ex).into_iter().filter(|reg| live.contains(reg) && !filled.contains(reg)).collect();
    if unset.is_empty() {
        return String::new();
    }
    format!("// unresolved inputs: {} (root constants)\n", unset.join(" "))
}

/// HLSL name of root constant `component`.
pub(super) fn constant_name(key: &DirectSampler, component: u32) -> String {
    match key.count {
        1..=4 => format!("tb_index{}_{}.{}", key.register, key.space, super::XYZW[component as usize]),
        _ => format!("tb_index{}_{}_{component}", key.register, key.space),
    }
}

/// The root constants the translation binds. A packed plan reads its arguments by name.
pub(super) fn resolved_constants(ex: &ShaderExtract, packed: bool) -> Option<(u8, DirectSampler)> {
    constants(ex).or_else(|| rootless_constants(ex).or_else(|| rooted_constants(ex)).filter(|_| !packed))
}

pub(super) fn init_constants(
    ex: &ShaderExtract,
    packed: bool,
    regs: &std::collections::BTreeSet<String>,
    output: &mut String,
) {
    use std::fmt::Write;
    let Some((start, key)) = resolved_constants(ex, packed) else {
        return;
    };
    for component in 0..key.count {
        let reg = format!("s{}", u32::from(start) + component);
        if regs.contains(&reg) {
            let _ = writeln!(output, "    {reg} = {};", constant_name(&key, component));
        }
    }
}

pub(super) fn index(ex: &ShaderExtract, entry: u8) -> Option<DirectSampler> {
    if ex.stage != Stage::Pixel || ex.root_sig.as_ref()?.flags & 0x800 == 0 {
        return None;
    }
    let (start, mut key) = constants(ex)?;
    key.component = u32::from(entry.checked_sub(start)?);
    (key.component < key.count).then_some(key)
}

/// These vertex shaders receive the table in s8 even after their generated fetch call.
pub(super) fn vertex_s8_table(ex: &ShaderExtract) -> bool {
    ex.stage == Stage::Vertex
        && tuxbox_dxbc::compute_table::records(&ex.fssm).is_some_and(|mut rows| {
            rows.len() != 0 && rows.all(|[class, _, _, _, loc]| matches!(class, 0x302 | 0x300) && loc >> 8 == 8)
        })
}

/// The root parameter of the descriptor table a vertex shader receives in
/// `sgpr`, when its own used-resource records place descriptors there. A
/// generated fetch call (`s_swappc_b64`) leaves those registers where the
/// records say, unlike the chained entry of a shader built to feed a geometry
/// shader. Every record for the register must name the same parameter.
pub(super) fn vertex_table_parameter(ex: &ShaderExtract, sgpr: u8) -> Option<usize> {
    if ex.stage != Stage::Vertex {
        return None;
    }
    let mut parameters = tuxbox_dxbc::compute_table::records(&ex.fssm)?
        .filter(|[class, _, _, _, loc]| matches!(class, 0x300 | 0x302 | 0x303) && (loc >> 8) & 0xff == u32::from(sgpr))
        .map(|[.., loc]| (loc >> 16) as usize);
    let parameter = parameters.next()?;
    parameters.all(|other| other == parameter).then_some(parameter)
}

/// Confirm that the pixel-stage resource uses the table slot in the shared raster root.
pub(super) fn matches_table(ex: &ShaderExtract, offset: u32, kind: u32, reg: u32, space: u32) -> bool {
    let (class, psv_type) = match kind {
        0 => (0x300, 3),
        1 => (0x303, 6),
        2 => (0x302, 2),
        _ => return false,
    };
    tuxbox_dxbc::compute_table::records(&ex.fssm).is_some_and(|mut rows| {
        rows.any(|[ty, pos, slot, _, _]| ty == class && pos.checked_mul(4) == Some(offset) && slot == reg)
    }) && ex.resources.iter().any(|r| (r.res_type, r.lower, r.upper, r.space) == (psv_type, reg, reg, space))
}

/// Requires the actual resource heap, its FSSM user-data location, and the
/// runtime's private guest-to-host descriptor index map in the raster root.
pub(super) fn resource_base(ex: &ShaderExtract) -> Option<u8> {
    let root = ex.root_sig.as_ref()?;
    if ex.stage != Stage::Pixel
        || ex.required_features? & (3 << 25) != 1 << 25
        || root.flags & 0x400 == 0
        || !matches!(root.params.as_slice(), [_, _, map] if matches!(map.kind, RootParamKind::Descriptor { kind: 3, register: 0, space: 32766 }))
    {
        return None;
    }
    let (_, c) = constants(ex)?;
    tuxbox_dxbc::compute_table::scalar_heap_operand(&ex.isa, c.count)?;
    u8::try_from(tuxbox_dxbc::compute_table::pixel_heap_base(&ex.fssm, c.count)?).ok()
}

/// Match the literal RDNA2 state of the normalized, isotropic samplers used
/// with direct textures to a static sampler in the supplied root signature.
/// Require every serialized state field before selecting a register. A static
/// sampler is immutable, so any register with identical state samples alike;
/// one the shader declares (PSV) is preferred. `compare` selects comparison
/// samplers (depth-compare image ops) and only those.
pub(super) fn inline_sampler(ex: &ShaderExtract, literal: [u32; 4], compare: bool) -> Option<(u32, u32)> {
    let state = |s: &[u32; 13]| -> Option<(u32, u32)> {
        let vis = s[12];
        // D3D12_SHADER_VISIBILITY: 0 all, 1 vertex, 5 pixel, 6 amplification, 7 mesh.
        if !(vis == 0
            || (vis == 1 && ex.stage == Stage::Vertex)
            || (vis == 5 && ex.stage == Stage::Pixel)
            || (vis == 6 && ex.stage == Stage::Amplification)
            || (vis == 7 && ex.stage == Stage::Mesh))
        {
            return None;
        }
        tuxbox_dxbc::inline_sampler::matches_static(literal, s, compare).then_some((s[10], s[11]))
    };
    let Some(root) = ex.root_sig.as_ref() else {
        // Root-less programs: the title's own root signature supplies the static
        // sampler, so bind the inline words to the one sampler PSV declares. Only
        // accept words shaped like a static sampler (no perf/reserved flags, MinLOD <= MaxLOD).
        let mut declared = ex.resources.iter().filter(|r| r.res_type == 1);
        let sampler = declared.next()?;
        if declared.next().is_some()
            || sampler.lower != sampler.upper
            || literal[1] & 0xff00_0000 != 0
            || (literal[1] & 0xfff) > ((literal[1] >> 12) & 0xfff)
        {
            return None;
        }
        return Some((sampler.lower, sampler.space));
    };
    let samplers = &root.static_samplers;
    let declared = |&(slot, space): &(u32, u32)| {
        ex.resources.iter().any(|r| (r.res_type, r.lower, r.upper, r.space) == (1, slot, slot, space))
    };
    samplers.iter().filter_map(state).find(declared).or_else(|| samplers.iter().find_map(state))
}

/// The register after every sampler register the root uses, static or in a table.
/// Missing literal states take registers from here (the same rule the runtime
/// applies when it appends them to the guest root).
pub(super) fn private_sampler_base(root: &tuxbox_dxbc::rootsig::RootSig) -> Option<u32> {
    let mut first = 0u32;
    for s in &root.static_samplers {
        first = first.max(s[10].checked_add(1)?);
    }
    for param in &root.params {
        if let RootParamKind::Table(ranges) = &param.kind {
            for r in ranges.iter().filter(|r| r.range_type == 3) {
                first = first.max(r.base_register.checked_add(r.num)?);
            }
        }
    }
    Some(first)
}

/// Map each mimg site whose literal sampler state is missing from the guest
/// root to the private register the runtime will append for it. The states are
/// recovered from the ISA, exactly as the runtime's `unmatched` does: a state
/// the root holds (with a visibility the stage sees) stays bound to that sampler.
pub(super) fn missing_private_samplers(ex: &ShaderExtract) -> Option<std::collections::BTreeMap<usize, u32>> {
    let root = ex.root_sig.as_ref()?;
    // Pixel programs take a register assignment from the runtime's own recovery
    // path, so keep the raster path refusing here.
    if ex.stage != Stage::Compute {
        return None;
    }
    if !ex.required_features.is_some_and(|flags| flags & (3 << 25) == 0 || ex.stage == Stage::Compute) {
        return None;
    }
    // A root with private samplers was built by its own recovery path, and so
    // is one with no static samplers whose samplers are all literals
    // (`inline_sampler::private`). The rest match `inline_sampler::unmatched`.
    let visibility = if ex.stage == Stage::Pixel { 5 } else { 0 };
    if (root.static_samplers.is_empty() && tuxbox_dxbc::inline_sampler::sites(&ex.isa, visibility).is_some())
        || root.static_samplers.iter().any(|s| s[11] == 32765)
    {
        return None;
    }
    let sites = tuxbox_dxbc::inline_sampler::literal_sites(&ex.isa, visibility)?;
    let visible = |s: &&[u32; 13]| s[12] == 0 || s[12] == visibility;
    let first = private_sampler_base(root)?;
    let missing: Vec<usize> = sites
        .descriptors
        .iter()
        .enumerate()
        .filter(|(_, desc)| {
            !root.static_samplers.iter().filter(visible).any(|s| tuxbox_dxbc::inline_sampler::same_state(desc, s))
        })
        .map(|(i, _)| i)
        .collect();
    if missing.is_empty() || u32::try_from(missing.len()).ok().and_then(|n| first.checked_add(n)).is_none() {
        return None;
    }
    let mut register_of = std::collections::HashMap::new();
    for (n, &i) in (0u32..).zip(&missing) {
        register_of.insert(i, first + n);
    }
    let mut sites_by_site = std::collections::BTreeMap::new();
    for (site, &desc) in &sites.sites {
        if let Some(reg) = register_of.get(&(desc as usize)) {
            sites_by_site.insert(*site, *reg);
        }
    }
    Some(sites_by_site)
}

/// An empty EXEC branch can skip inline sampler initialization only when the
/// immediately following image instruction is also inactive. In a full
/// compute wave ANDing EXEC with the preserved launch mask changes no bits.
pub(super) fn guarded_words(insns: &[super::Insn], image: usize, base: u8, group: [u32; 3]) -> Option<[u32; 4]> {
    use super::{Emitter, Enc, Opnd};
    use crate::rdna2::clobbers_scalar;
    let n = group.into_iter().try_fold(1u32, |n, w| n.checked_mul(w))?;
    let restore = image.checked_sub(1)?;
    let r = &insns[restore];
    let [Opnd::Sgpr(saved)] = *r.src.as_slice() else {
        return None;
    };
    let wave32 = match r.mnemonic.as_str() {
        "s_mov_b32" if n != 0 && n % 32 == 0 => true,
        "s_mov_b64" if n != 0 && n % 64 == 0 => false,
        _ => return None,
    };
    if r.dst != [Opnd::ExecLo] {
        return None;
    }
    let target = |i: &super::Insn| i.pc() + 4 + i.aux.imm * 4;
    let branch = insns[..restore].iter().rposition(|i| i.mnemonic == "s_cbranch_execz" && target(i) == r.pc())?;
    let guard = &insns[branch.checked_sub(1)?];
    let [Opnd::Sgpr(entry)] = *guard.src.as_slice() else {
        return None;
    };
    let saveexec_mnemonic = if wave32 { "s_and_saveexec_b32" } else { "s_and_saveexec_b64" };
    let capture_mnemonic = if wave32 { "s_mov_b32" } else { "s_mov_b64" };
    if guard.mnemonic != saveexec_mnemonic || guard.dst != [Opnd::Sgpr(saved)] || saved == entry {
        return None;
    }
    let capture = insns[..branch - 1]
        .iter()
        .position(|i| i.mnemonic == capture_mnemonic && i.dst == [Opnd::Sgpr(entry)] && i.src == [Opnd::ExecLo])?;
    if insns[..capture].iter().any(|i| {
        i.mnemonic.contains("branch")
            || i.mnemonic.contains("exec")
            || i.mnemonic.starts_with("v_cmpx")
            || i.dst.iter().any(|d| matches!(d, Opnd::ExecLo | Opnd::ExecHi))
    }) {
        return None;
    }
    let pair_clobbered = |i: &super::Insn, reg: u8| clobbers_scalar(i, reg) || (!wave32 && clobbers_scalar(i, reg + 1));
    if insns[capture + 1..branch - 1].iter().any(|i| pair_clobbered(i, entry)) {
        return None;
    }
    if insns.iter().enumerate().any(|(j, i)| {
        matches!(i.mnemonic.as_str(), "s_setpc_b64" | "s_swappc_b64" | "s_call_b64")
            || (i.enc == Enc::Sopp
                && Emitter::branch_cond(i.op).is_some()
                && (target(i) <= insns[capture].pc()
                    || ((guard.pc() + 1..=insns[image].pc()).contains(&target(i)) && j != branch)))
    }) {
        return None;
    }
    let mut words = [0; 4];
    let block = &insns[branch + 1..restore];
    if block.iter().any(|i| i.mnemonic.contains("branch") || pair_clobbered(i, saved)) {
        return None;
    }
    for (j, out) in (0u8..).zip(words.iter_mut()) {
        let reg = base.checked_add(j)?;
        let i = block.iter().rev().find(|op| clobbers_scalar(op, reg))?;
        if i.dst != [Opnd::Sgpr(reg)] {
            return None;
        }
        *out = match (i.mnemonic.as_str(), i.src.as_slice()) {
            ("s_movk_i32", []) => crate::rdna2::low_word(i.aux.imm),
            ("s_mov_b32", [Opnd::ConstInt(v)]) => crate::rdna2::low_word(*v),
            ("s_mov_b32", [Opnd::Literal(v)]) => *v,
            ("s_brev_b32", [Opnd::ConstInt(v)]) => crate::rdna2::low_word(*v).reverse_bits(),
            ("s_brev_b32", [Opnd::Literal(v)]) => v.reverse_bits(),
            _ => return None,
        };
    }
    Some(words)
}

#[cfg(test)]
#[path = "../tests/hlsl/sampler_heap.rs"]
mod tests;
