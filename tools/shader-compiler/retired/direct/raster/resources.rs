//! Fixed raster bindings. Table addresses and descriptor words are symbolic:
//! A resolved buffer count is also available to numeric instructions.
use super::{
    Defined, Enc, Insn, Lowering, Opnd, Reg, Res, mesh_views,
    quad::{self, QuadExec},
};
use std::collections::BTreeMap;

pub(super) fn entry(l: &mut Lowering, defined: &mut BTreeMap<Reg, Defined>) -> Result<(), String> {
    let em = l.em;
    if let Some((start, key)) = crate::hlsl::sampler_heap::resolved_constants(em.ex, false) {
        let regs = (0..key.count).filter_map(|k| u8::try_from(u32::from(start) + k).ok());
        if regs.clone().any(|r| {
            em.live.contains(&format!("s{r}"))
                || em
                    .insns
                    .iter()
                    .any(|op| op.enc == Enc::Smem && op.raw.get(1).is_some_and(|w| w >> 25 == u32::from(r)))
        }) {
            l.root_constants()?;
            for reg in regs {
                defined.insert(Reg::S(reg), Defined::Word);
            }
        }
    }
    if let Some(r) = em.resource_heap_base {
        defined.insert(Reg::S(r), Defined::HeapTable);
    }
    if let Some(mask) = em.pixel_primitive_mask() {
        defined.insert(Reg::S(mask), Defined::PrimitiveMask);
    }
    let tables = em.dsel_loads.values().map(|&(_, id)| (id >> 24) as u8);
    let sampler_tables = em.root_sampler_loads.values().map(|(table, _)| *table);
    for table in tables.chain(em.sampler_heap_base).chain(sampler_tables) {
        // A mesh user SGPR can appear as a raw root and as a table pointer.
        // Descriptor fetches through it need the table tag.
        if defined
            .insert(Reg::S(table), Defined::Table(table))
            .is_some_and(|old| !matches!(old, Defined::Table(_) | Defined::RawAddress(_, _)))
        {
            return Err("direct: overlapping table and root constant registers".into());
        }
    }
    if em.ex.stage == crate::Stage::Vertex
        && let Some(rows) = tuxbox_dxbc::compute_table::records(&em.ex.fssm)
    {
        for [class, _, _, _, loc] in rows {
            let base = loc.to_le_bytes()[1];
            if class == 0x100 && em.vertex_raw_argument(base).is_some() {
                for word in 0..2 {
                    if defined.insert(Reg::S(base + word), Defined::RawAddress(base, word)).is_some() {
                        return Err("direct: overlapping raw vertex argument".into());
                    }
                }
            }
        }
    }
    Ok(())
}

pub(super) fn lower(
    l: &mut Lowering,
    block: usize,
    ins: &Insn,
    defined: &mut BTreeMap<Reg, Defined>,
    quad: Option<&mut QuadExec>,
) -> Result<bool, String> {
    let i = l.current;
    // A resource list with alternatives needs its runtime selector. The
    // sampling path below handles one texture and a choice of sampler-heap slots.
    if l.em.bsel.contains_key(&i)
        || l.em.msel.get(&i).is_some_and(|choice| {
            choice.tex.len() != 1
                || choice.samp.len() < 2
                || !choice
                    .samp
                    .iter()
                    .all(|(_, view)| matches!(view, Res::Samp(slot) if l.em.heap_sampler_slots.contains(slot)))
        })
    {
        return Err("direct: unsupported raster descriptor choice".into());
    }
    if ins.mnemonic == "s_mov_b32"
        && let ([Opnd::Sgpr(dst)], [Opnd::Sgpr(src)]) = (ins.dst.as_slice(), ins.src.as_slice())
        && let Some(
            &value @ (Defined::Table(_) | Defined::HeapTable | Defined::PrimitiveMask | Defined::RawAddress(_, _)),
        ) = defined.get(&Reg::S(*src))
    {
        defined.insert(Reg::S(*dst), value);
        return Ok(true);
    }
    if let [Opnd::Sgpr(dst)] = ins.dst.as_slice() {
        let high = match (ins.mnemonic.as_str(), ins.src.as_slice()) {
            ("s_or_b32", [Opnd::Sgpr(src), Opnd::Literal(65536)]) => Some(*src),
            ("s_bitset1_b32", [Opnd::ConstInt(16)]) => Some(*dst),
            _ => None,
        };
        if let Some(Defined::RawAddress(root, 1)) = high.and_then(|r| defined.get(&Reg::S(r))).copied() {
            defined.insert(Reg::S(*dst), Defined::RawAddress(root, 2));
            return Ok(true);
        }
    }
    if ins.mnemonic == "s_mov_b32"
        && ins.dst == [Opnd::M0]
        && let [Opnd::Sgpr(src)] = ins.src.as_slice()
        && defined.get(&Reg::S(*src)) == Some(&Defined::PrimitiveMask)
    {
        return Ok(true);
    }
    if ins.enc == Enc::Smem && (ins.op <= 4 || (8..=12).contains(&ins.op)) {
        let ([Opnd::Sgpr(dst)], Some(Opnd::Sgpr(base))) = (ins.dst.as_slice(), ins.src.first()) else {
            return Err("direct: raster scalar load needs ordinary registers".into());
        };
        let width = 1u8 << (ins.op % 8);
        let end = dst.checked_add(width).filter(|end| *end <= 106).ok_or("direct: raster scalar load range")?;
        if ins.op <= 4 {
            let dynamic_sampler = match l.em.res.get(&i).map(Vec::as_slice) {
                Some([Res::HeapSamplerLoad(offset)])
                    if width == 4
                        && l.em
                            .sampler_heap_base
                            .is_some_and(|table| defined.get(&Reg::S(*base)) == Some(&Defined::Table(table))) =>
                {
                    let source = u8::try_from(*offset).map_err(|_| "direct: sampler offset register")?;
                    l.check_raster_operand(&Opnd::Sgpr(source), defined)?;
                    true
                }
                _ => false,
            };
            let root_sampler =
                l.em.root_sampler_loads
                    .get(&i)
                    .filter(|(table, _)| width == 4 && defined.get(&Reg::S(*base)) == Some(&Defined::Table(*table)));
            if root_sampler.is_some() {
                let offset = super::super::constants::soffset(ins.raw[1] >> 25)?
                    .ok_or("direct: missing root sampler byte offset")?;
                l.check_raster_operand(&offset, defined)?;
            }
            let heap = match l.em.res.get(&i).map(Vec::as_slice) {
                Some([Res::HeapLoad(src)])
                    if (width == 8
                        || width == 4 && matches!(l.em.ex.stage, crate::Stage::Vertex | crate::Stage::Mesh))
                        && defined.get(&Reg::S(*base)) == Some(&Defined::HeapTable)
                        && !l.em.heap_writes
                        && !l.em.heap_scene_loads.contains(&i) =>
                {
                    let r = u8::try_from(*src).map_err(|_| "direct: raster heap index register")?;
                    l.check_raster_operand(&Opnd::Sgpr(r), defined)?;
                    Some(*src)
                }
                Some([Res::HeapSamplerLoad(_)]) if dynamic_sampler => None,
                None if root_sampler.is_some() => None,
                None if matches!(width, 4 | 8)
                    && l.em.dsel_loads.get(&i).is_some_and(|(_, id)| {
                        defined.get(&Reg::S(*base)) == Some(&Defined::Table((id >> 24) as u8))
                    }) =>
                {
                    None
                }
                _ => {
                    return Err(format!("direct: unresolved raster descriptor load at {:#x}", ins.offset));
                }
            };
            let fields = match l.em.field_reads.get(&i) {
                Some(Ok(reads)) => Some(*reads),
                None => None,
                Some(Err(reason)) => {
                    return Err(format!(
                        "direct: unsupported numeric raster descriptor field at {:#x}: {reason}",
                        ins.offset
                    ));
                }
            };
            let count = matches!(
                fields,
                Some([_, Some(crate::hlsl::FieldRead::BufferCount { first, .. })])
                    if first == *dst && width == 4
            );
            if l.em.pointer_base(i).is_some() {
                return Err("direct: raster descriptor also read as an address".into());
            }
            let upper = base.checked_add(1).ok_or("direct: raster table register overflow")?;
            // The mesh FSSM class-5 launch argument supplies a one-word heap
            // base. An untouched adjacent SGPR contributes no address bits
            // to this descriptor fetch. Its numeric value remains undefined.
            let launch_heap = heap.is_some()
                && l.em.ex.stage == crate::Stage::Mesh
                && l.em.resource_heap_base == Some(*base)
                && defined.get(&Reg::S(upper)) == Some(&Defined::MeshHeapUpper);
            if !launch_heap
                && (defined.get(&Reg::S(upper)) != Some(&Defined::Word)
                    || l.body.read(Reg::S(upper), block) != l.dx.i32(0))
            {
                return Err("direct: raster table address with unknown high word".into());
            }
            if let Some(src) = heap {
                l.heap_load(i, block, src)?;
            }
            if fields.is_some() {
                l.field_reads(i, block)?;
            }
            if dynamic_sampler {
                l.scalar_memory(i, block)?;
            }
            let sampler_slot = l.em.dsel_loads.get(&i).and_then(|&(_, id)| {
                let table = (id >> 24) as u8;
                let offset = id & 0xff_ffff;
                (Some(table) == l.em.sampler_heap_base && width == 4 && offset % 16 == 0).then_some(offset / 16)
            });
            if let Some(slot) = sampler_slot {
                let value = l.dx.i32(slot);
                l.body.write(Reg::S(*dst), block, value);
            }
            for (k, r) in (0..).zip(*dst..end) {
                defined.insert(
                    Reg::S(r),
                    if let Some((_, key)) = root_sampler {
                        Defined::RootSamplerWord(*key, k)
                    } else if dynamic_sampler {
                        Defined::DynamicSamplerWord(*dst, k)
                    } else if sampler_slot.is_some() {
                        Defined::HeapSamplerWord(*dst, k)
                    } else if heap.is_some() && width == 4 {
                        Defined::HeapBufferWord(k)
                    } else if heap.is_some() {
                        Defined::HeapDescriptor(k)
                    } else if count && k == 2 {
                        Defined::BufferCount
                    } else {
                        Defined::Descriptor(k)
                    },
                );
            }
        } else {
            match l.em.res.get(&i).map(Vec::as_slice) {
                Some([Res::Cb(_) | Res::Raw(_, false) | Res::Buf(_, false)]) => {
                    check_buffer_descriptor(l, block, *base, defined)?
                }
                Some([Res::HeapBuffer(src)]) => check_heap_buffer(*base, *src, defined)?,
                _ => return Err("direct: unresolved raster scalar buffer load".into()),
            }
            if let Some(offset) = super::super::constants::soffset(ins.raw[1] >> 25)? {
                l.check_raster_operand(&offset, defined)?;
            }
            l.scalar_memory(i, block)?;
            for r in *dst..end {
                defined.insert(Reg::S(r), Defined::Word);
            }
        }
        if let Some(q) = quad {
            q.clobber(*dst, width);
        }
        return Ok(true);
    }
    if ins.enc == Enc::Mimg && ins.mnemonic == "image_get_resinfo" {
        let ([Opnd::Vgpr(dst)], [addresses @ .., Opnd::Sgpr(texture), _]) = (ins.dst.as_slice(), ins.src.as_slice())
        else {
            return Err("direct: raster dimension query operands".into());
        };
        let Some([view @ (Res::Tex(_, dim @ (1 | 5)) | Res::HeapTexture(_, dim @ (1 | 5)))]) =
            l.em.res.get(&i).map(Vec::as_slice)
        else {
            return Err("direct: raster dimension query needs a supported texture view".into());
        };
        if ins.aux.imm != i64::from(*dim) {
            return Err("direct: raster dimension query disagrees with its texture view".into());
        }
        check_texture(l, *texture, view, defined)?;
        read_image(l, block, ins, *dst, addresses, 1, defined, None)?;
        return Ok(true);
    }
    if ins.enc == Enc::Mimg && matches!(ins.mnemonic.as_str(), "image_load" | "image_load_mip") {
        let ([Opnd::Vgpr(dst)], [addresses @ .., Opnd::Sgpr(texture), _]) = (ins.dst.as_slice(), ins.src.as_slice())
        else {
            return Err("direct: raster texture load operands".into());
        };
        // Pixel and mesh 1D and 3D views use one or three integer coordinates. A16 packs
        // two 16-bit axes into one VGPR and is not this path. D16 is a result
        // format, not a coordinate packing, so it does not exclude the view.
        let dimensional =
            matches!(l.em.ex.stage, crate::Stage::Mesh | crate::Stage::Pixel) && ins.raw[1] & (1 << 30) == 0;
        let Some([view]) = l.em.res.get(&i).map(Vec::as_slice) else {
            return Err(format!(
                "direct: unsupported raster texture binding for {} at {:#x}",
                ins.mnemonic, ins.offset
            ));
        };
        // Vertex root constants and heap loads use the verified compute
        // descriptor ABI. Its eight-word texture descriptor also supports 1D.
        let vertex_heap_1d = l.em.ex.stage == crate::Stage::Vertex
            && l.em.compute_heap
            && !l.em.pixel_heap
            && ins.raw[1] & (1 << 30) == 0
            && matches!(view, Res::HeapTexture(_, 0));
        let dim = if let Res::Tex(_, d @ (1 | 5)) | Res::Uav(_, d @ 1) | Res::HeapTexture(_, d @ 1) = *view {
            d
        } else if dimensional && let Res::Tex(_, d @ (0 | 2)) | Res::HeapTexture(_, d @ (0 | 2)) = *view {
            d
        } else if l.em.ex.stage == crate::Stage::Mesh
            && let Res::HeapTexture(_, 5) = *view
        {
            5
        } else if vertex_heap_1d {
            0
        } else {
            return Err(format!(
                "direct: unsupported raster texture binding for {} at {:#x}",
                ins.mnemonic, ins.offset
            ));
        };
        if matches!(view, Res::HeapTexture(..))
            && !matches!(l.em.ex.stage, crate::Stage::Pixel | crate::Stage::Mesh)
            && !vertex_heap_1d
        {
            return Err("direct: raster heap texel loads require the pixel descriptor ABI".into());
        }
        if matches!(view, Res::Uav(..)) && (ins.mnemonic != "image_load" || l.em.ex.stage != crate::Stage::Pixel) {
            return Err("direct: raster typed UAV read requires a pixel image_load".into());
        }
        check_texture(l, *texture, view, defined)?;
        if ins.aux.imm != i64::from(dim) {
            return Err("direct: raster texture load dimension disagrees with the view".into());
        }
        let coords = match dim {
            0 => 1,
            2 | 5 => 3,
            _ => 2,
        } + u8::from(ins.mnemonic == "image_load_mip");
        read_image(l, block, ins, *dst, addresses, coords, defined, None)?;
        return Ok(true);
    }
    if ins.enc == Enc::Mimg
        && matches!(
            ins.mnemonic.trim_end_matches("_o"),
            "image_sample"
                | "image_sample_lz"
                | "image_sample_l"
                | "image_sample_d"
                | "image_sample_d_cl"
                | "image_sample_c_lz"
                | "image_sample_b"
                | "image_gather4_lz"
                | "image_get_lod"
        )
    {
        sample(l, block, ins, defined, quad)?;
        return Ok(true);
    }
    let packed = ins.enc == Enc::Mtbuf && ins.op < 4;
    let view = l.em.res.get(&i).map(Vec::as_slice);
    let heap_format = ins.enc == Enc::Mubuf
        && matches!(view, Some([Res::HeapRaw(_)]))
        && ins.aux.mask == 2
        && matches!(
            ins.mnemonic.as_str(),
            "buffer_load_format_x" | "buffer_load_format_xy" | "buffer_load_format_xyz" | "buffer_load_format_xyzw"
        );
    let typed = mesh_views::typed_access(l, ins, view)?;
    if packed || heap_format || typed || (ins.enc == Enc::Mubuf && ins.mnemonic.starts_with("buffer_load_dword")) {
        let ([Opnd::Vgpr(dst)], [address, Opnd::Sgpr(base), offset]) = (ins.dst.as_slice(), ins.src.as_slice()) else {
            return Err("direct: malformed raster buffer load".into());
        };
        if let Some([Res::HeapRaw(src)]) = view {
            check_heap_buffer(*base, *src, defined)?;
        } else {
            check_buffer_descriptor(l, block, *base, defined)?;
        }
        if packed {
            if !matches!(view, Some([Res::Raw(_, false)]))
                || !(matches!(ins.aux.imm2, 50 | 56 | 60 | 69) || (matches!(ins.aux.imm2, 23 | 24) && ins.op <= 1))
            {
                return Err("direct: unsupported packed raster buffer view or format".into());
            }
        } else if !typed
            && !matches!(view, Some([Res::Raw(_, false) | Res::Buf(_, false) | Res::CbDyn(_) | Res::HeapRaw(_)]))
        {
            return Err("direct: unresolved raster buffer load".into());
        }
        // A read-only buffer at a wave-uniform address returns the same word
        // in every active mesh lane. Check before replacing the destination:
        // the index or byte offset can occupy that very register. Another
        // stage can write a typed UAV between the reads of two lanes.
        let mut uniform = l.em.ex.stage == crate::Stage::Mesh
            && !matches!(view, Some([Res::TBuf(_, true)]))
            && matches!(offset, Opnd::Sgpr(_) | Opnd::ConstInt(_) | Opnd::Literal(_));
        l.check_raster_operand(offset, defined)?;
        if ins.aux.mask & 3 != 0 {
            l.check_raster_operand(address, defined)?;
            uniform &= matches!(address, Opnd::Vgpr(v) if defined.get(&Reg::V(*v)) == Some(&Defined::WaveUniform));
        }
        if ins.aux.mask & 3 == 3 {
            let Opnd::Vgpr(v) = address else { return Err("direct: raster buffer vector address".into()) };
            let offset = v.checked_add(1).ok_or("direct: raster buffer address overflow")?;
            l.check_raster_operand(&Opnd::Vgpr(offset), defined)?;
            uniform &= defined.get(&Reg::V(offset)) == Some(&Defined::WaveUniform);
        }
        let width = if packed {
            u8::try_from(ins.op + 1).expect("MTBUF load width")
        } else {
            match ins.mnemonic.as_str() {
                "buffer_load_dword" | "buffer_load_format_x" => 1,
                "buffer_load_dwordx2" | "buffer_load_format_xy" => 2,
                "buffer_load_dwordx3" | "buffer_load_format_xyz" => 3,
                "buffer_load_dwordx4" | "buffer_load_format_xyzw" => 4,
                _ => return Ok(false),
            }
        };
        let mut inputs = vec![*offset];
        if ins.aux.mask & 3 != 0 {
            inputs.push(*address);
        }
        if ins.aux.mask & 3 == 3
            && let Opnd::Vgpr(v) = address
        {
            inputs.push(Opnd::Vgpr(v + 1));
        }
        let read_uniform = if !packed
            && matches!(view, Some([Res::Raw(_, false) | Res::Buf(_, false) | Res::CbDyn(_)]))
            && let Some(quad) = quad
        {
            quad.uniform_read(l, block, &inputs, *dst, width, quad::Read::Buffer)?
        } else {
            false
        };
        if !read_uniform {
            if packed {
                l.typed_raw_load(i, block)?;
            } else {
                l.buffer(i, block)?;
            }
        }
        let value = if uniform { Defined::WaveUniform } else { Defined::Word };
        for k in 0..width {
            defined.insert(Reg::V(dst.checked_add(k).ok_or("direct: raster buffer destination overflow")?), value);
        }
        return Ok(true);
    }
    Ok(false)
}

/// Non-returning, element-indexed integer updates of a fixed structured UAV.
/// Each guest lane issues its update only when its EXEC bit is set.
pub(super) fn buffer_atomic(ins: &Insn) -> bool {
    ins.enc == Enc::Mubuf
        && matches!(
            ins.mnemonic.as_str(),
            "buffer_atomic_and"
                | "buffer_atomic_or"
                | "buffer_atomic_smin"
                | "buffer_atomic_umin"
                | "buffer_atomic_smax"
                | "buffer_atomic_umax"
        )
}

pub(super) fn texture_atomic(ins: &Insn) -> bool {
    matches!(
        ins.mnemonic.as_str(),
        "image_atomic_smin" | "image_atomic_umin" | "image_atomic_smax" | "image_atomic_umax" | "image_atomic_or"
    )
}

pub(super) fn image_update(ins: &Insn) -> bool {
    ins.mnemonic == "image_store" || texture_atomic(ins)
}

/// A non-returning integer update in a fixed 2D or 3D UAV. A verified
/// two-word 2D UMAX uses the shared typed uint64 lowering. The common
/// image lowering predicates the atomic on EXEC; the caller proves coverage.
pub(super) fn texture_atomic_update(
    l: &mut Lowering,
    block: usize,
    ins: &Insn,
    defined: &BTreeMap<Reg, Defined>,
) -> Result<(usize, [tuxbox_dxil::module::Value; 6]), String> {
    let ([Opnd::Vgpr(data)], [addresses @ .., Opnd::Sgpr(base), Opnd::Sgpr(_)]) =
        (ins.dst.as_slice(), ins.src.as_slice())
    else {
        return Err("direct: unsupported texture atomic operands".into());
    };
    let Some([Res::Uav(slot, dim @ (1 | 2))]) = l.em.res.get(&l.current).map(Vec::as_slice) else {
        return Err("direct: raster texture atomic needs a fixed 2D or 3D UAV".into());
    };
    let coords = if *dim == 2 { 3 } else { 2 };
    let wide =
        *dim == 1 && l.em.wide_visibility_uavs.contains(slot) && crate::hlsl::wide_atomic_coordinates(ins).is_ok();
    if ins.aux.imm != i64::from(*dim)
        || ins.aux.mask != if wide { 3 } else { 1 }
        || ins.raw[0] & (1 << 13) != 0
        || ins.raw[1] >> 30 != 0
        || l.em.msel.contains_key(&l.current)
    {
        return Err("direct: raster texture atomic needs a non-returning one-word UAV update".into());
    }
    check_descriptor(*base, 8, defined)?;
    let mut inputs = [l.dx.i32(0); 6];
    let words = if wide { 2 } else { 1 };
    for (k, value) in (0u8..coords + words).zip(&mut inputs) {
        let source = if k < coords {
            image_address(ins, addresses, k)?
        } else {
            Opnd::Vgpr(data.checked_add(k - coords).ok_or("direct: texture atomic data register overflow")?)
        };
        l.check_raster_operand(&source, defined)?;
        *value = l.read(block, &source)?;
    }
    Ok((l.image(l.current, block)?, inputs))
}

/// A full four-channel write to a fixed 2D UAV. Track every source consumed
/// by the side effect even if the shader exports an unrelated color.
pub(super) fn texture_write(
    l: &mut Lowering,
    block: usize,
    ins: &Insn,
    defined: &BTreeMap<Reg, Defined>,
) -> Result<(usize, [tuxbox_dxil::module::Value; 6]), String> {
    let ([Opnd::Vgpr(data)], [addresses @ .., Opnd::Sgpr(base), Opnd::Sgpr(_)]) =
        (ins.dst.as_slice(), ins.src.as_slice())
    else {
        return Err("direct: unsupported texture store operands".into());
    };
    if !matches!(l.em.res.get(&l.current).map(Vec::as_slice), Some([Res::Uav(_, 1)]))
        || ins.aux.imm != 1
        || ins.aux.mask != 15
        || ins.raw[1] >> 30 != 0
        || l.em.msel.contains_key(&l.current)
    {
        return Err("direct: raster texture store needs a fixed four-channel 2D UAV write".into());
    }
    check_descriptor(*base, 8, defined)?;
    let mut inputs = [l.dx.i32(0); 6];
    for (k, value) in (0u8..).zip(&mut inputs) {
        let source = if k < 2 {
            image_address(ins, addresses, k)?
        } else {
            Opnd::Vgpr(data.checked_add(k - 2).ok_or("direct: raster texture store register overflow")?)
        };
        l.check_raster_operand(&source, defined)?;
        *value = l.read(block, &source)?;
    }
    Ok((l.image(l.current, block)?, inputs))
}

pub(super) fn typed_store(
    l: &mut Lowering,
    block: usize,
    ins: &Insn,
    defined: &BTreeMap<Reg, Defined>,
) -> Result<(usize, [tuxbox_dxil::module::Value; 6]), String> {
    let ([Opnd::Vgpr(data)], [index @ Opnd::Vgpr(_), Opnd::Sgpr(base), Opnd::ConstInt(0)]) =
        (ins.dst.as_slice(), ins.src.as_slice())
    else {
        return Err("direct: malformed raster typed store".into());
    };
    let view = l.em.res.get(&l.current).map(Vec::as_slice);
    if !matches!(view, Some([Res::TBuf(slot, true)]) if !l.em.tbuf_uint.contains(slot))
        || !mesh_views::typed_access(l, ins, view)?
        || ins.aux.imm != 0
        || l.em.bsel.contains_key(&l.current)
    {
        return Err("direct: pixel format store requires a fixed four-channel typed UAV".into());
    }
    check_descriptor(*base, 4, defined)?;
    let mut inputs = [l.dx.i32(0); 6];
    inputs[0] = l.body.read(Reg::ExecLo, block);
    if ins.aux.mask == 2 {
        l.check_raster_operand(index, defined)?;
        inputs[1] = l.read(block, index)?;
    }
    for (k, value) in (0u8..).zip(&mut inputs[2..]) {
        let src = Opnd::Vgpr(data.checked_add(k).ok_or("direct: raster typed store register overflow")?);
        l.check_raster_operand(&src, defined)?;
        *value = l.read(block, &src)?;
    }
    Ok((l.buffer(l.current, block)?, inputs))
}

pub(super) fn structured_write(
    l: &mut Lowering,
    block: usize,
    ins: &Insn,
    defined: &BTreeMap<Reg, Defined>,
) -> Result<(usize, [tuxbox_dxil::module::Value; 3]), String> {
    let ([data @ Opnd::Vgpr(_)], [index @ Opnd::Vgpr(_), Opnd::Sgpr(base), Opnd::ConstInt(0)]) =
        (ins.dst.as_slice(), ins.src.as_slice())
    else {
        return Err("direct: raster write needs an indexed UAV".into());
    };
    let view = l.em.res.get(&l.current).map(Vec::as_slice);
    let indexed = matches!(view, Some([Res::Buf(_, true)]))
        || buffer_atomic(ins) && matches!(view, Some([Res::TBuf(slot, true)]) if l.em.tbuf_uint.contains(slot));
    if ins.aux.mask != 2 || (ins.aux.imm != 0 && (buffer_atomic(ins) || ins.aux.imm % 4 != 0)) || !indexed {
        return Err("direct: raster write needs a non-returning indexed UAV update".into());
    }
    check_descriptor(*base, 4, defined)?;
    l.check_raster_operand(index, defined)?;
    l.check_raster_operand(data, defined)?;
    let dependencies = [l.read(block, index)?, l.read(block, data)?, l.body.read(Reg::ExecLo, block)];
    Ok((l.buffer(l.current, block)?, dependencies))
}

fn check_heap_buffer(base: u8, descriptor: u16, defined: &BTreeMap<Reg, Defined>) -> Result<(), String> {
    if descriptor != u16::from(base)
        || !(0..4)
            .all(|k| base.checked_add(k).and_then(|r| defined.get(&Reg::S(r))) == Some(&Defined::HeapBufferWord(k)))
    {
        return Err(format!("direct: incomplete raster heap buffer descriptor at s{base}"));
    }
    Ok(())
}

fn check_buffer_descriptor(
    l: &mut Lowering,
    block: usize,
    base: u8,
    defined: &BTreeMap<Reg, Defined>,
) -> Result<(), String> {
    let Some(Defined::RawAddress(root, 0)) = defined.get(&Reg::S(base)) else {
        return check_descriptor(base, 4, defined);
    };
    let Some([Res::Raw(slot, false)]) = l.em.res.get(&l.current).map(Vec::as_slice) else {
        return Err("direct: root address did not resolve to a raw SRV".into());
    };
    let physical = (l.em.register_of(0, *slot), l.em.binding_spaces.get(&(0, *slot)).copied().unwrap_or(0));
    let binding =
        l.em.mesh_bindings
            .as_ref()
            .and_then(|mesh| mesh.raw.get(root).copied())
            .or_else(|| l.em.vertex_raw_argument(*root));
    if base > 102
        || binding != Some(physical)
        || defined.get(&Reg::S(base + 1)) != Some(&Defined::RawAddress(*root, 2))
        || [u32::MAX, 0x11014fac].into_iter().enumerate().any(|(i, value)| {
            let reg = Reg::S(base + 2 + u8::try_from(i).expect("descriptor word"));
            defined.get(&reg) != Some(&Defined::Word) || l.body.read(reg, block) != l.dx.i32(value)
        })
    {
        return Err("direct: incomplete raw root descriptor".into());
    }
    Ok(())
}

fn check_descriptor(base: u8, words: u8, defined: &BTreeMap<Reg, Defined>) -> Result<(), String> {
    if !(0..words).all(|k| {
        base.checked_add(k).and_then(|r| defined.get(&Reg::S(r))).is_some_and(|word| {
            *word == Defined::Descriptor(k) || words == 4 && k == 2 && *word == Defined::BufferCount
        })
    }) {
        return Err(format!("direct: incomplete raster buffer descriptor at s{base}"));
    }
    Ok(())
}

fn check_texture(l: &Lowering, texture: u8, view: &Res, defined: &BTreeMap<Reg, Defined>) -> Result<(), String> {
    if let Res::HeapTexture(src, _) = view {
        if *src != u16::from(texture)
            || l.em.heap_writes
            || !(0..8).all(|k| {
                texture.checked_add(k).and_then(|r| defined.get(&Reg::S(r))) == Some(&Defined::HeapDescriptor(k))
            })
        {
            return Err("direct: incomplete raster heap texture descriptor".into());
        }
    } else {
        check_descriptor(texture, 8, defined)?;
    }
    Ok(())
}

fn sample(
    l: &mut Lowering,
    block: usize,
    ins: &Insn,
    defined: &mut BTreeMap<Reg, Defined>,
    quad: Option<&mut QuadExec>,
) -> Result<(), String> {
    let i = l.current;
    let ([Opnd::Vgpr(dst)], [addresses @ .., Opnd::Sgpr(texture), Opnd::Sgpr(sampler)]) =
        (ins.dst.as_slice(), ins.src.as_slice())
    else {
        return Err("direct: raster sample operands".into());
    };
    let Some([view @ (Res::Tex(_, dim) | Res::HeapTexture(_, dim)), sampler_view]) =
        l.em.res.get(&i).map(Vec::as_slice)
    else {
        return Err(format!("direct: {} requires a supported texture view and sampler", ins.mnemonic));
    };
    let line_or_volume = mesh_views::line_or_volume_sample(l, ins, view);
    if line_or_volume.is_none() && !matches!(dim, 1 | 3 | 5) {
        return Err(format!("direct: {} requires a supported texture view and sampler", ins.mnemonic));
    }
    let cube = *dim == 3;
    if cube
        && (ins.aux.imm != 3
            || !matches!(
                ins.mnemonic.as_str(),
                "image_sample_l" | "image_sample_lz" | "image_sample_d" | "image_sample_d_cl"
            )
            || ins.raw[1] >> 30 != 0)
    {
        return Err("direct: unsupported raster cube sampling operation".into());
    }
    let array = *dim == 5;
    if array
        && (ins.aux.imm != 5
            || !matches!(
                ins.mnemonic.trim_end_matches("_o"),
                "image_sample"
                    | "image_sample_lz"
                    | "image_sample_l"
                    | "image_sample_d"
                    | "image_sample_d_cl"
                    | "image_sample_c_lz"
            ))
    {
        return Err("direct: unsupported raster texture array operation".into());
    }
    if ins.mnemonic.trim_end_matches("_o") == "image_sample_d_cl" && ins.aux.imm != i64::from(*dim) {
        return Err("direct: raster gradient clamp dimension disagrees with the view".into());
    }
    check_texture(l, *texture, view, defined)?;
    match sampler_view {
        Res::HeapSampler(key) => {
            if !(0..4).all(|k| {
                sampler.checked_add(k).and_then(|r| defined.get(&Reg::S(r))) == Some(&Defined::RootSamplerWord(*key, k))
            }) {
                return Err("direct: incomplete root-selected sampler descriptor".into());
            }
        }
        Res::HeapSamplerDyn(reg) if *reg == u16::from(*sampler) => {
            if !(0..4).all(|k| {
                sampler.checked_add(k).and_then(|r| defined.get(&Reg::S(r)))
                    == Some(&Defined::DynamicSamplerWord(*sampler, k))
            }) {
                return Err("direct: incomplete dynamic sampler descriptor".into());
            }
        }
        Res::Samp(slot) if l.em.heap_sampler_slots.contains(slot) => {
            if !(0..4).all(|k| {
                sampler.checked_add(k).and_then(|r| defined.get(&Reg::S(r)))
                    == Some(&Defined::HeapSamplerWord(*sampler, k))
            }) {
                return Err("direct: incomplete raster heap sampler descriptor".into());
            }
            if let Some(choice) = l.em.msel.get(&i) {
                if choice.samp_reg != u16::from(*sampler) || choice.tex[0].1 != *view {
                    return Err("direct: sampler choice does not match the image binding".into());
                }
                // SSA merges the slot written by each branch at the sample.
                l.res_override = Some((i, vec![*view, Res::HeapSamplerDyn(u16::from(*sampler))]));
            } else {
                let loaded = l.body.read(Reg::S(*sampler), block);
                if !l.body.phi_matches(loaded, l.dx.i32(*slot)) {
                    return Err("direct: fixed sampler does not match its loaded slot".into());
                }
            }
        }
        Res::Samp(_) => {
            if check_descriptor(*sampler, 4, defined).is_err() {
                for k in 0..4 {
                    let r = sampler.checked_add(k).ok_or("direct: raster sampler range")?;
                    l.check_raster_operand(&Opnd::Sgpr(r), defined)?;
                }
            }
        }
        Res::HeapLoad(_)
        | Res::HeapBuffer(_)
        | Res::HeapRaw(_)
        | Res::HeapTexture(..)
        | Res::Cb(_)
        | Res::Tex(..)
        | Res::HeapSamplerLoad(_)
        | Res::HeapSamplerDyn(_)
        | Res::Uav(..)
        | Res::Buf(..)
        | Res::Raw(..)
        | Res::TBuf(..)
        | Res::CbDyn(_)
        | Res::CodeTbl => return Err("direct: unresolved raster sampler".into()),
    }
    let lod = matches!(ins.mnemonic.trim_end_matches("_o"), "image_sample_l" | "image_sample_d_cl");
    let coords = line_or_volume.unwrap_or(2 + u8::from(array || cube) + u8::from(lod));
    let result = read_image(l, block, ins, *dst, addresses, coords, defined, quad);
    l.res_override = None;
    result
}

/// NSA encodes the used address VGPRs individually. Unused packed bytes
/// in the extension word do not name additional inputs.
pub(super) fn image_address(ins: &Insn, addresses: &[Opnd], k: u8) -> Result<Opnd, String> {
    if ins.aux.imm2 != 0 {
        return match addresses.get(usize::from(k)) {
            Some(op @ Opnd::Vgpr(_)) => Ok(*op),
            _ => Err("direct: missing raster texture address".into()),
        };
    }
    let [Opnd::Vgpr(first)] = addresses else { return Err("direct: malformed raster texture address".into()) };
    Ok(Opnd::Vgpr(first.checked_add(k).ok_or("direct: raster texture address overflow")?))
}

#[allow(clippy::too_many_arguments)]
fn read_image(
    l: &mut Lowering,
    block: usize,
    ins: &Insn,
    dst: u8,
    addresses: &[Opnd],
    coords: u8,
    defined: &mut BTreeMap<Reg, Defined>,
    quad: Option<&mut QuadExec>,
) -> Result<(), String> {
    let packed = ins.raw[1] & (1 << 30) != 0;
    let half_result = ins.raw[1] & (1 << 31) != 0;
    let words = if packed { coords.div_ceil(2) } else { coords };
    // Bias and comparison reference precede the coordinates in separate
    // registers even when A16 packs both coordinates into one dword.
    let prefix = match ins.mnemonic.trim_end_matches("_o") {
        "image_sample_b" | "image_sample_c_lz" => 1,
        // Horizontal and vertical derivatives have two full-width components
        // each, including for arrays and A16 coordinates.
        "image_sample_d" | "image_sample_d_cl" => 4,
        _ => 0,
    };
    let count = words + prefix + u8::from(ins.mnemonic.ends_with("_o"));
    let mut inputs = Vec::new();
    for k in 0..count {
        let op = image_address(ins, addresses, k)?;
        l.check_raster_operand(&op, defined)?;
        inputs.push(op);
    }
    let channels = if ins.mnemonic.starts_with("image_gather4") {
        4
    } else {
        u8::try_from(ins.aux.mask.count_ones()).expect("four image components")
    };
    let words = if half_result { channels.div_ceil(2) } else { channels };
    let uniform = if half_result && channels % 2 != 0 {
        false
    } else if let Some(quad) = quad {
        quad.uniform_read(l, block, &inputs, dst, words, quad::Read::Image)?
    } else {
        false
    };
    if !uniform {
        l.image(l.current, block)?;
    }
    for k in 0..words {
        let reg = Reg::V(dst.checked_add(k).ok_or("direct: raster texture destination overflow")?);
        let low_only = half_result && k * 2 + 1 == channels;
        defined.insert(reg, if low_only { Defined::LowHalf } else { Defined::Word });
    }
    Ok(())
}
