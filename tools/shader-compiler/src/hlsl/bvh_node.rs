//! `image_bvh_intersect_ray` and `image_bvh64_intersect_ray` over console nodes.
//!
//! A console walk asks the texture unit to test one node of its acceleration
//! structure: four boxes of a box node, or one triangle of a triangle node
//! (documented design: inputs are the node pointer, the ray
//! extent, origin, direction and inverse direction; bits 2..0 of the pointer
//! select the test and bits 31..3 a 64-byte node from the base in the
//! resource's word 0). The runtime keeps console-format copies of the title's
//! structures in one buffer and binds each title scene as a raw view of it
//! starting at the scene, so the walk's own address arithmetic reaches the
//! nodes; this test reads them there.
//!
//! The arithmetic is `tools/reference/bvh-node/node.hlsl`, which matches the
//! native instruction on a gfx1036 Radeon for the cases that control covers
//! (finite boxes, infinite inverse directions, closest-first sorting, the two
//! paired triangles XDXR stores per node). It is not bit-exact for every input:
//! box growth, tie order between equal distances and special values are not
//! verified.
use super::{Emitter, Insn, Opnd, Res};

/// The console-format buffer, bound once in a private space. Its first 256
/// bytes hold no structure: walks test pointers against zero for null, so no
/// scene or node may start at offset 0.
pub(super) const HEAP: &str = "tb_bvh_heap";

/// Marks a resolved scene: the low bits are the title structure's index in
/// the runtime's private scene order (`compute_scene::SCENE_SPACE`).
pub(super) const SCENE: u32 = 0x8000_0000;

/// Scenes whose offsets the runtime passes.
pub(super) const SCENES: u32 = 8;

/// The offset of scene `slot` (`SCENE | index`) in the buffer.
pub(super) fn scene_base(slot: u32) -> String {
    let index = slot & !SCENE;
    format!("tb_scene_base[{}].{}", index / 4, ["x", "y", "z", "w"][(index % 4) as usize])
}

/// Name of the per-instruction helper in the emitted HLSL.
pub(super) const CALL: &str = "tb_bvh_intersect(";

/// Emit one node test. `res` is the raw view the resource names.
pub(super) fn emit(em: &mut Emitter<'_>, idx: usize, ins: &Insn) -> Result<(), String> {
    let w1 = ins.raw.get(1).copied().unwrap_or(0);
    if (w1 >> 30) & 1 != 0 {
        return Err(format!("{} at {:#x}: 16-bit ray operands unsupported", ins.mnemonic, ins.offset));
    }
    let wide = ins.mnemonic == "image_bvh64_intersect_ray";
    let n = ins.src.len();
    let vaddr: Vec<&Opnd> = ins.src[..n - 1].iter().collect();
    if vaddr.len() != if wide { 12 } else { 11 } || !vaddr.iter().all(|o| matches!(o, Opnd::Vgpr(_))) {
        return Err(format!("{} at {:#x}: unexpected operands", ins.mnemonic, ins.offset));
    }
    let Some(Opnd::Sgpr(rsrc)) = ins.src.last() else {
        return Err(format!("{} at {:#x}: bad resource", ins.mnemonic, ins.offset));
    };
    let buffer = match em.res.get(&idx).and_then(|r| r.first()).copied() {
        Some(Res::Raw(_, false)) => {
            em.bvh_heap = true;
            HEAP.to_string()
        }
        other => return Err(format!("{} at {:#x}: nodes resolved to {other:?}", ins.mnemonic, ins.offset)),
    };
    let r = |o: &Opnd| super::r(o);
    let words: Vec<String> = (0..4u8)
        .map(|k| super::sreg_opnd(*rsrc + k))
        .map(|o| {
            em.touch(&o);
            r(&o)
        })
        .collect::<Result<_, _>>()?;
    for o in &vaddr {
        em.touch(o);
    }
    let v: Vec<String> = vaddr.iter().map(|o| r(o)).collect::<Result<_, _>>()?;
    let (node, rest) = if wide { (format!("{}, {}", v[0], v[1]), &v[2..]) } else { (format!("{}, 0u", v[0]), &v[1..]) };
    let t = em.tmp;
    em.tmp += 1;
    // Its own scope: the paired wave64 form emits an instruction once per
    // half, and a second declaration of `t` in one scope would not compile.
    em.line("{");
    em.line(&format!("uint4 t{t} = 0u;"));
    em.line("[branch] if (exec_lo & 1u) {");
    em.line(&format!(
        "    t{t} = tb_bvh_intersect({buffer}, {}, {}, {}, {node}, asfloat({}), asfloat(uint3({}, {}, {})), asfloat(uint3({}, {}, {})), asfloat(uint3({}, {}, {})));",
        words[0], words[1], words[3], rest[0], rest[1], rest[2], rest[3], rest[4], rest[5], rest[6], rest[7], rest[8], rest[9]
    ));
    em.line("}");
    let Some(Opnd::Vgpr(dst)) = ins.dst.first() else {
        return Err(format!("{} at {:#x}: bad destination", ins.mnemonic, ins.offset));
    };
    for k in 0..4u8 {
        em.wv(&Opnd::Vgpr(dst + k), &format!("t{t}.{}", ["x", "y", "z", "w"][k as usize]))?;
    }
    em.line("}");
    Ok(())
}

/// The helpers, added once to a program that calls them.
pub(super) fn declarations(hlsl: &str) -> String {
    if !hlsl.contains(CALL) {
        return String::new();
    }
    let mut out = String::from(include_str!("../../../reference/bvh-node/node.hlsl"));
    out += HELPER;
    out
}

const HELPER: &str = r#"
// One console node test. `base` and `flags` are words 0, 1 and 3 of the
// resource the walk built; the node lies at base * 256 + index * 64.
uint4 tb_bvh_intersect(ByteAddressBuffer nodes, uint base, uint flags, uint mode, uint pointer, uint pointerHigh,
                       float extent, float3 origin, float3 direction, float3 inverse) {
    uint type = pointer & 7u;
    if (type > 1u && type != 4u && type != 5u)
        return uint4(0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu);
    uint address = (base << 8) + (((pointer >> 3) | (pointerHigh << 29)) << 6);
    uint node[32];
    // Filled at constant indices only, so that the array becomes plain values:
    // a program holds one inlined copy of this per test, and their arrays all
    // count towards its scratch.
    [unroll] for (uint i = 0; i < 4; ++i) {
        uint4 low = nodes.Load4(address + 16u * i);
        uint4 high = 0u;
        if (type == 5u) high = nodes.Load4(address + 64u + 16u * i);
        node[4 * i] = low.x; node[4 * i + 1] = low.y; node[4 * i + 2] = low.z; node[4 * i + 3] = low.w;
        node[16 + 4 * i] = high.x; node[17 + 4 * i] = high.y; node[18 + 4 * i] = high.z; node[19 + 4 * i] = high.w;
    }
    if (type == 4u || type == 5u)
        return tb_bvh_boxes(node, type == 4u, origin, inverse, extent, (flags >> 31) != 0u);
    float4 hit = tb_bvh_paired_triangle(node, type, origin, direction);
    if (((mode >> 27) & 1u) != 0u)
        return asuint(hit);
    // Return mode 0: the node's triangle ID plus the triangle tested, and
    // whether the ray hit it within its extent.
    float t = hit.x / hit.y;
    bool inside = hit.x == hit.x && !isinf(hit.x) && t <= extent;
    return uint4(asuint(hit.x), asuint(hit.y), node[15] + type, inside ? 1u : 0u);
}
"#;
