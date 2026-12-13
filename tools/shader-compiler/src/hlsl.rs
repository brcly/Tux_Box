//! RDNA2 → HLSL translator (stage 3 of the shader pipeline).
//!
//! Model: one HLSL invocation == one RDNA2 *lane*. Every VGPR/SGPR is a `uint` holding the
//! raw 32-bit pattern (floats via asfloat/asuint), so no type inference is needed. Lane
//! masks used for control flow are represented by their bit for *this* lane (0/1).
//! Recognized wave64 ballots consumed as integer data retain both mask words. Descriptor-table pointers in user SGPRs are tracked symbolically: an
//! `s_load_dwordxN` from a never-written SGPR is a descriptor fetch from a root table, and
//! the way the descriptor is consumed (s_buffer_load → CBV, MIMG resource → SRV, MIMG
//! sampler → sampler) classifies the table. Slots map 1:1 to HLSL registers because the
//! title's root signature (UE layout) uses one SRV/CBV/sampler table per stage from
//! register 0.
//!
//! Scope: forward-only control flow (no loops yet). Anything not understood returns `Err`
//! naming the instruction — the caller must fall back; nothing is guessed.

use crate::meta::SigElement;
use crate::rdna2::{Enc, Insn, Opnd, disassemble};
use crate::{ShaderExtract, Stage};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as _;

// The direct DXIL backend is retired in favour of HLSL and DXC; its code is
// kept in `retired/direct` and builds only with the `direct-dxil` feature.
#[cfg(feature = "direct-dxil")]
#[path = "../retired/direct/mod.rs"]
mod direct;
#[cfg(not(feature = "direct-dxil"))]
#[path = "hlsl/direct_retired.rs"]
mod direct;
/// Registers in and out of a test program's records (`examples/direct_registers`).
#[cfg(feature = "direct-dxil")]
pub use direct::{Probe as DirectProbe, with_probe as with_direct_probe};

/// Why a translation has no direct DXIL when the backend is not built.
pub(in crate::hlsl) const DIRECT_RETIRED: &str =
    "direct: the direct DXIL backend is retired (build with --features direct-dxil)";

/// Whether this build lowers programs straight to DXIL (`direct-dxil`).
pub(in crate::hlsl) const fn direct_enabled() -> bool {
    cfg!(feature = "direct-dxil")
}
mod driver;
mod emitter;
use emitter::not_skipping;
mod rewrite;
mod text;
pub use driver::*;
use rewrite::*;
use text::*;

/// A structured buffer whose element size was inferred from this shader's own
/// accesses (no native stride record): `extent_bytes` is the largest offset it
/// touches in one element, `stride_bytes` the element size the translation declares.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StrideGuess {
    /// Whether the binding is a UAV.
    pub uav: bool,
    /// Shader register.
    pub register: u32,
    /// Register space.
    pub space: u32,
    /// The largest byte offset accessed within one element.
    pub extent_bytes: u32,
    /// The element size the translation declares.
    pub stride_bytes: u32,
    /// A hint for this binding that was refused (not a multiple of 4, or smaller than the extent).
    pub rejected_hint: Option<u32>,
}

thread_local! {
    static STORE_VIEW: std::cell::Cell<Option<(u32, u32, tuxbox_dxbc::store_view::Component)>> = const { std::cell::Cell::new(None) };
    static STRIDE_HINTS: std::cell::RefCell<BTreeMap<(bool, u32, u32), u32>> = const { std::cell::RefCell::new(BTreeMap::new()) };
    static STRIDE_REPORT: std::cell::RefCell<BTreeMap<(bool, u32, u32), StrideGuess>> = const { std::cell::RefCell::new(BTreeMap::new()) };
}

/// Use the static image UAV descriptor supplied for this compilation.
pub fn with_store_view<T>(view: Option<(u32, u32, tuxbox_dxbc::store_view::Component)>, run: impl FnOnce() -> T) -> T {
    struct Reset(Option<(u32, u32, tuxbox_dxbc::store_view::Component)>);
    impl Drop for Reset {
        fn drop(&mut self) {
            STORE_VIEW.set(self.0);
        }
    }
    let _reset = Reset(STORE_VIEW.replace(view));
    run()
}

/// Real view strides in bytes, by (UAV, host register, host space), for this thread's translations.
pub fn set_stride_hints(hints: BTreeMap<(bool, u32, u32), u32>) {
    STRIDE_HINTS.with(|h| *h.borrow_mut() = hints);
}

thread_local! {
    static HLSL_ONLY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The direct DXIL of this thread's last translation, or why it fell back.
    static DIRECT: std::cell::RefCell<Option<Result<Vec<u8>, String>>> = const { std::cell::RefCell::new(None) };
}

/// Emit only the HLSL side of a translation. Library callers normally receive both outputs.
pub fn hlsl_only<T>(run: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            HLSL_ONLY.set(self.0);
        }
    }
    let _restore = Restore(HLSL_ONLY.replace(true));
    run()
}

fn optional_direct(run: impl FnOnce() -> Result<Vec<u8>, String>) -> Result<Vec<u8>, String> {
    if !direct_enabled() {
        Err(DIRECT_RETIRED.into())
    } else if HLSL_ONLY.get() {
        Err("direct: HLSL-only translation".into())
    } else {
        run()
    }
}

/// The direct DXIL (`direct`) of this thread's last translation, or why it
/// keeps its HLSL; `None` when no translation reached the lowering.
#[must_use]
pub fn take_direct() -> Option<Result<Vec<u8>, String>> {
    DIRECT.with(|d| d.borrow_mut().take())
}

/// Descriptor heap test mode (`TUXBOX_HEAP_TEST=1`), for the GPU runner
/// only: a heap index `i` of view `v` becomes `HEAP_TEST_BASE + v * HEAP_TEST_SLOTS
/// + i % HEAP_TEST_SLOTS`, so a runner that fills one region per view type
/// gives every access a descriptor of its type, however the program computed
/// the index. Samplers use regions 0 and 1 (comparison) from
/// `SAMPLER_TEST_BASE`. Both shader paths apply the same mapping.
pub(in crate::hlsl) fn heap_test() -> bool {
    std::env::var("TUXBOX_HEAP_TEST").is_ok_and(|v| v.trim() == "1")
}

pub(in crate::hlsl) const HEAP_TEST_BASE: u32 = 4096;
pub(in crate::hlsl) const SAMPLER_TEST_BASE: u32 = 1024;
pub(in crate::hlsl) const HEAP_TEST_SLOTS: u32 = 4;

/// The test-mode subscript for heap index `index` in region `region` of a
/// heap starting at `base`, and the marker line the runner reads.
pub(in crate::hlsl) fn heap_test_subscript(base: u32, region: u32, index: &str) -> String {
    let start = base + region * HEAP_TEST_SLOTS;
    format!("({start}u + ({index}) % {HEAP_TEST_SLOTS}u)")
}

pub(in crate::hlsl) fn note_direct(result: &Result<Vec<u8>, String>) {
    DIRECT.with(|d| *d.borrow_mut() = Some(result.clone()));
}

/// Make `translated`'s direct DXIL the one [`take_direct`] returns. A
/// translation can run several attempts (a wave32 host retries a wave64
/// program paired), and only the one kept has the right DXIL.
pub fn keep_direct(translated: &Translated) {
    note_direct(&translated.direct);
}

/// The structured buffers this thread's translations sized by guess, since the last call.
#[must_use]
pub fn take_stride_report() -> Vec<StrideGuess> {
    STRIDE_REPORT.with(|r| std::mem::take(&mut *r.borrow_mut()).into_values().collect())
}

pub(in crate::hlsl) fn stride_hint(binding: (bool, u32, u32)) -> Option<u32> {
    STRIDE_HINTS.with(|h| h.borrow().get(&binding).copied())
}

pub(in crate::hlsl) fn record_stride_guess(guess: StrideGuess) {
    STRIDE_REPORT.with(|r| {
        r.borrow_mut().insert((guess.uav, guess.register, guess.space), guess);
    });
}
#[cfg(test)]
#[path = "tests/hlsl/buffer_loads.rs"]
mod buffer_loads;
mod classify_materials;
mod code_offset;
mod code_table;
mod compare;
#[cfg(test)]
#[path = "tests/hlsl/compute_swizzle.rs"]
mod compute_swizzle;
#[cfg(test)]
#[path = "tests/hlsl/cpu_oracle.rs"]
mod cpu_oracle;
#[cfg(test)]
#[path = "tests/hlsl/descriptor_waterfall.rs"]
mod descriptor_waterfall;
#[cfg(test)]
#[path = "tests/hlsl/exec_gated_loads.rs"]
mod exec_gated_loads_tests;
mod exec_group;
mod exec_snapshot;
mod float64;
mod float64_arith;
pub use float64_arith::with_host_f64;
mod float64_div;
mod fssm_bindings;
mod group_extrema;
mod hair_cluster;
mod hair_cluster_export;
mod hair_compact;
mod hair_multisample;
mod hair_visibility_indirect;
mod hair_visibility_single;
mod half_exact;
#[cfg(test)]
#[path = "tests/hlsl/heap_atomics.rs"]
mod heap_atomics;
#[cfg(test)]
#[path = "tests/hlsl/heap_image_store.rs"]
mod heap_image_store;
#[cfg(test)]
#[path = "tests/hlsl/heap_resinfo.rs"]
mod heap_resinfo;
#[cfg(test)]
#[path = "tests/hlsl/heap_writes.rs"]
mod heap_writes;
#[cfg(test)]
#[path = "tests/hlsl/image_cmpswap.rs"]
mod image_cmpswap;
#[cfg(test)]
#[path = "tests/hlsl/image_ops.rs"]
mod image_ops;
mod indexed_lane;
mod instance_cull;
mod instance_cull_hzb;
mod instance_cull_post;
mod instance_cull_tail;
mod instance_cull_views;
#[cfg(test)]
#[path = "tests/hlsl/instruction_inventory.rs"]
mod instruction_inventory;
mod int16;
mod int32;
mod lds_order;
mod lds_tile;
mod mesh;
mod mesh_bindings;
mod mesh_exports;
mod mesh_launch;
mod mesh_lds;
pub(crate) mod mesh_min_waterfall;
mod micropoly;
mod mixed_lane;
mod mubuf_offsets;
mod packed_root;
mod params;
mod particle_sort;
mod persistent;
mod persistent_lanes;
mod persistent_resources;
mod pixel_quad;
mod ps09_classify;
mod quad_forms;
mod quad_sad;
#[cfg(test)]
#[path = "tests/hlsl/raw_idxen.rs"]
mod raw_idxen;
#[cfg(test)]
#[path = "tests/hlsl/raw_width.rs"]
mod raw_width;
#[cfg(test)]
#[path = "tests/hlsl/sat_pk_u8_i16.rs"]
mod sat_pk_u8_i16;
mod scalar_bits;
mod scalar_values;
pub mod structured_cfg;
mod subsurface_setup;
mod uniform_control_flow;
mod uniform_texel;
mod wave_alloc;
#[cfg(test)]
#[path = "tests/hlsl/wide_atomic_test.rs"]
mod wide_atomic_test;
pub(crate) use crate::loop_guard;
use params::Param;
pub(crate) use params::{flat_registers, half_inputs, position_mode};
mod allocation_wave;
mod fspx_wave;
mod group_loops;
mod light_grid;
mod lockstep;
mod lone_lane;
mod mask_ballots;
mod page_waves;
mod paired_runs;
mod paired_wave64;
mod ray_resolve;
mod singleton_wave;
mod wave_cull;
mod wave_loops;
mod wave_sum;
pub use paired_wave64::translate_paired_wave64;
/// Generated HLSL above this size would need more than about 9 GB of DXC memory.
pub const MAX_HLSL_BYTES: usize = 8 << 20;
/// The budget for a program in structured form. DXC needs far less memory for it:
/// six 13 MB ProjectScarlett programs took 1.2 GB at `-O1` and 1.0 GB at `-O0`,
/// where their 7.9 MB skip-chain forms took 1.8 and 2.6 GB.
pub const MAX_STRUCTURED_HLSL_BYTES: usize = 16 << 20;

/// The compiler budget for `hlsl`: larger for a program in structured form, one
/// that neither skips through a chain of guards nor dispatches on a block counter.
#[must_use]
pub fn hlsl_budget(hlsl: &str) -> usize {
    if hlsl.contains("uint tb_skip = 0u;") || hlsl.contains("uint tb_pc") {
        MAX_HLSL_BYTES
    } else {
        MAX_STRUCTURED_HLSL_BYTES
    }
}
mod bvh_node;
mod descriptor_address;
mod descriptor_broadcast;
mod descriptor_size;
mod heap_offsets;
mod heap_origins;
mod lane_reads;
mod lane_slots;
mod operand_fields;
pub(crate) mod radiance_probe;
mod raw_index;
mod ray_query;
mod reflection_compact;
mod reflection_far;
mod sampler_heap;
pub(crate) mod scarlett_rays;
mod screen_gather;
use sampler_heap::DirectSampler;
mod coverage;
mod reflection_probe;
mod wave_scan;
use packed_root::{PackedRoot, RootAbi};

/// A translated program and what compiling it needs.
pub struct Translated {
    /// The generated HLSL.
    pub hlsl: String,
    /// The entry point name.
    pub entry: &'static str,
    /// Target profile for the generated HLSL.
    pub profile: &'static str,
    /// Per-vertex parameter reads require a shader-model 6.1 pixel shader.
    pub needs_barycentrics: bool,
    /// A two-word typed image atomic requires shader model 6.6.
    pub typed_int64_atomics: bool,
    /// Packed 8-bit dot products require shader model 6.4.
    pub packed_dot_product: bool,
    /// Required wave size for compute shaders with width-specific lane reads.
    pub required_wave_size: Option<u32>,
    /// Workgroup dimensions for the subset verified to tolerate either Scarlett wave width.
    pub portable_compute_group: Option<[u32; 3]>,
    /// Pixel shaders: the interpolation modifier of each input. Pass it to
    /// [`translate_linked`] when translating the stage that feeds this shader.
    pub ps_input_interp: InputInterp,
    /// The program as DXIL written directly (`direct`), or why it is not lowered
    /// yet and keeps its HLSL.
    pub direct: Result<Vec<u8>, String>,
}

/// Interpolation modifiers of a pixel shader's inputs, by semantic (`TEXCOORD0`), in input
/// signature order. Only inputs with a modifier are listed; the text is the HLSL modifier
/// as emitted (it may be the `TB_VERTEX_INPUT` macro).
///
/// DXC packs two signature elements into one register only if they have the same
/// interpolation mode. The pixel shader picks modifiers from how its microcode reads each
/// parameter (per-vertex, flat, centroid, integer), while the stage feeding it used to
/// declare none, so the two sides could be packed differently: D3D12 then rejects the
/// pipeline (`CREATEGRAPHICSPIPELINESTATE_SHADER_LINKAGE_REGISTERINDEX` /
/// `_REGISTERMASK`). Seen in Fortnite: a geometry shader wrote TEXCOORD0.xy and
/// SV_RenderTargetArrayIndex to r0.xy and r2.x, its pixel shader read TEXCOORD0 per vertex
/// (`nointerpolation`) and DXC packed SV_RenderTargetArrayIndex into r0.z.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct InputInterp(pub Vec<(String, String)>);

impl InputInterp {
    fn get(&self, semantic: &str) -> Option<&str> {
        self.0.iter().find(|(s, _)| s.eq_ignore_ascii_case(semantic)).map(|(_, m)| m.as_str())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sym {
    DirectRaw(u32),
    /// Root SRV address words 0 and 1, or word 1 after setting the byte stride.
    MeshRawAddress {
        register: u8,
        word: u8,
    },
    SamplerOffset(DirectSampler),
    HeapSampler(DirectSampler),
    HeapOffset,
    HeapDescriptor(u32, Option<usize>),
    /// Dword 1 and up of a descriptor fetched at a run-time heap index. The index itself
    /// lives in dword 0, so a use is valid only while the others are still the loaded ones.
    HeapWord(u8, Option<usize>),
    /// Guest sampler-heap index read at a run-time byte offset (compute sampler heap).
    HeapSamplerIndex(Option<usize>),
    /// Byte offset of a 16-byte sampler descriptor: a scalar shifted left by four.
    HeapSamplerOffset,
    /// See `lane_reads`.
    NoLaneRead,
    InlineWord(u32),
    Table(u8),
    Desc {
        table: u8,
        off: u32,
        k: u32,
    },
    /// Dword `k` of one of several descriptors (control-flow join of different `s_load`s,
    /// e.g. a loop that picks texture i of N). `set` indexes `Emitter::multi_sets`; which
    /// candidate is live is tracked at run time in a `tb_dsel<reg>` variable.
    Multi {
        set: u16,
        k: u32,
    },
    /// A PC-relative pointer into the shader's own code section (`s_getpc_b64` + offsets),
    /// used to read constant tables embedded after the program.
    Code,
    /// See `descriptor_size`. Kept under `descriptor_size::KEY` + the register.
    Size(descriptor_size::SizePart),
    /// See `descriptor_address`: a table descriptor's base address, or part of it.
    Address(descriptor_address::Part),
    /// The same on some paths into a block only (see the join in `resolve_resources`).
    MaybeAddress(descriptor_address::Part),
}

/// An image op whose texture and/or sampler register holds one of several descriptors.
/// Each candidate is `(descriptor id, resolved resource)`; the id is what the run-time
/// selector `tb_dsel<reg>` holds.
#[derive(Clone, Debug)]
struct MSel {
    tex_reg: u16,
    samp_reg: u16,
    tex: Vec<(u32, Res)>,
    samp: Vec<(u32, Res)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Res {
    HeapLoad(u16),
    HeapBuffer(u16),
    /// Byte-address buffer named by a heap index held in this SGPR (compute heap).
    HeapRaw(u16),
    HeapTexture(u16, u32),
    Cb(u32),
    Tex(u32, u32), // slot, dim
    Samp(u32),
    HeapSampler(DirectSampler),
    /// Sampler-heap byte offset in this SGPR becomes a sampler index (16-byte descriptors).
    HeapSamplerLoad(u16),
    /// Sampler named by the sampler-heap index held in this SGPR.
    HeapSamplerDyn(u16),
    Uav(u32, u32),   // slot, dim
    Buf(u32, bool),  // slot, is_uav (structured buffer)
    Raw(u32, bool),  // slot, is_uav (byte-address buffer)
    TBuf(u32, bool), // slot, is_uav (typed buffer)
    CbDyn(u32),      // constant buffer read through MUBUF (per-lane offset)
    CodeTbl,         // s_load from the code section (embedded constant table)
}

struct Emitter<'a> {
    lds_tile: Option<lds_tile::LdsTile>,
    packed: Option<PackedRoot>,
    ex: &'a ShaderExtract,
    insns: Vec<Insn>,
    res: HashMap<usize, Vec<Res>>, // per-instruction resolved resources
    cb_size: BTreeMap<u32, u32>,   // slot -> dwords
    in_place_buffer: std::cell::OnceCell<bool>,
    zero_buffer_offsets: std::cell::OnceCell<BTreeSet<(usize, u8)>>,
    ordinary_bit_sites: std::cell::OnceCell<BTreeSet<usize>>,
    smem_constants: std::cell::OnceCell<BTreeMap<(usize, u8), u32>>,
    tex: BTreeMap<u32, u32>, // slot -> dim
    samp: BTreeSet<u32>,
    samp_cmp: BTreeSet<u32>,
    uav: BTreeMap<u32, u32>,          // slot -> dim
    sbuf: BTreeMap<(bool, u32), u32>, // (is_uav, slot) -> element dwords used
    reflected_strides: BTreeSet<(bool, u32)>,
    /// PersistentClusterCull's validated buffer layout and cross-group UAV queue.
    persistent_queue: bool,
    /// Whether group barriers must fence device memory (`uav_accesses_conflict`),
    /// worked out at the first barrier.
    uav_barriers: std::cell::OnceCell<bool>,
    raw: BTreeSet<(bool, u32)>,
    // Native sites with a proven byte-stride-one linear descriptor.
    raw_byte_index: BTreeSet<usize>,
    tbuf: BTreeSet<(bool, u32)>, // typed buffers (is_uav, slot)
    tbuf_uint: BTreeSet<u32>,    // typed UAV slots whose element must be uint (atomics)
    /// Inferred integer element type of typed buffers: (is_uav, slot) -> 1 uint, 2 sint.
    tbuf_ty: BTreeMap<(bool, u32), u8>,
    /// Inferred integer texel type of textures read with texel fetches / written with image
    /// stores: (is_uav, slot) -> 1 uint, 2 sint. Absent = float (the default).
    bound_store: Option<(u32, tuxbox_dxbc::store_view::Component)>,
    img_ty: BTreeMap<(bool, u32), u8>,
    uses_heap_sampler: bool,
    resource_heap_base: Option<u8>,
    /// The heap base comes from FSSM user-data class 5. Compute reads that
    /// register directly (`compute_heap_base`); mesh adds the eight system SGPRs
    /// (`mesh_heap_base`) and then uses this same lowering.
    compute_heap: bool,
    /// A root-less pixel shader that indexes a descriptor heap (`pixel_heap_base`).
    pixel_heap: bool,
    /// Sampler registers bound through the root signature. A heap sampler with the same
    /// number would reuse the HLSL name.
    table_samplers: BTreeSet<u32>,
    /// Vertex programs: how the values of each typed heap load are used, as
    /// [float or unknown, uint, sint].
    heap_load_ty: HashMap<usize, [bool; 3]>,
    /// Pixel heap loads whose first typed consumers all require floating-point data.
    pixel_float_texel_loads: BTreeSet<usize>,
    /// Direct-heap `image_store` / `image_store_mip` element class: 0 float, 1 uint, 2 sint.
    heap_store_ty: HashMap<usize, u8>,
    /// The root carries TuxBox's guest-to-host heap index map (root SRV t0, space32766).
    heap_map: bool,
    /// The root carries TuxBox's per-slot buffer stride table (root SRV t1, space32766),
    /// one u32 per guest resource-heap slot: what the console keeps in word 1 of a V#.
    heap_strides: bool,
    /// A heap descriptor load filled word 1 from that table.
    heap_strides_used: bool,
    /// The root carries the runtime's heap write bitmap (root UAV u0, space32766;
    /// see `tuxbox_dxbc::heap_writes`): a heap image store sets its guest slot's bit.
    heap_writes: bool,
    /// Registers that receive a heap descriptor's guest slot in `tb_gslot_N`, and
    /// whether a store noted one in the bitmap.
    heap_slot_regs: BTreeSet<u16>,
    heap_writes_used: bool,
    /// The root carries the loop report (root UAV u1, space32766; see
    /// `crate::loop_report`): the key of site 0 of this program.
    loop_report: Option<u32>,
    /// An image view taken from the heap noted its slot in the bitmap's read half.
    heap_reads_used: bool,
    /// Compute sampler heap base SGPR (FSSM user-data class 6).
    sampler_heap_base: Option<u8>,
    /// Sampler slots read from that heap: bound from SamplerDescriptorHeap in main.
    heap_sampler_slots: BTreeSet<u32>,
    private_samplers: BTreeMap<usize, u32>,
    binding_spaces: BTreeMap<(u32, u32), u32>,
    mesh_bindings: Option<mesh_bindings::MeshBindings>,
    compute_derivatives: bool,
    /// Pixel-shader colour-export epilogues (see `find_export_epilogs`): pack instruction
    /// index -> capture id, and export instruction index -> the capture ids feeding its
    /// two packed operands (usize::MAX = operand not written).
    epilog_pack: HashMap<usize, usize>,
    epilog_exp: HashMap<usize, (usize, usize)>,
    /// Index of the instruction being emitted.
    cur_idx: usize,
    /// Structured buffers read with scalar loads (`s_buffer_load` through an SRV/UAV
    /// descriptor): they need the byte-offset helper.
    sbuf_flat: BTreeSet<(bool, u32)>,
    is_cs: bool,
    /// Nesting depth of emitted HLSL loops at the current instruction.
    loop_depth: u32,
    /// Resolved size or count query, or the binding refusal at this load.
    field_reads: BTreeMap<usize, Result<FieldReads, String>>,
    is_gs: bool,
    /// Compute shader uses LDS (groupshared memory).
    uses_lds: bool,
    /// Shader uses 64-bit LDS atomics (`tb_lds64`).
    uses_lds64: bool,
    /// Shader uses 64-bit buffer/flat atomics (`SM 6.6`).
    uses_int64_atomics: bool,
    /// Shader reads constant tables embedded in its code section.
    uses_code: bool,
    /// The program uses register-relative moves: VGPRs live in the `tb_v` array.
    vreg_array: bool,
    /// The program uses scalar register-relative moves: SGPRs live in `tb_s`.
    sreg_array: bool,
    /// Interned candidate lists `(table, offset)` for `Sym::Multi`.
    multi_sets: Vec<Vec<(u8, u32)>>,
    /// Image ops whose texture and/or sampler is one of several descriptors.
    /// UAV texture slots used with image atomics (declared `<uint>`).
    uav_uint: BTreeSet<u32>,
    /// Typed image slots carrying a two-word visibility value in a 64-bit atomic.
    wide_visibility_uavs: BTreeSet<u32>,
    /// Instruction where all 128 rasterizer threads vote in their logical wave.
    micropoly_vote: Option<usize>,
    view_cull: Option<instance_cull_views::ViewProgram>,
    /// The shader uses wave intrinsics (needs shader model 6: DXC only).
    required_wave_size: Option<u32>,
    // Proven whole-wave EXECZ guards of verified masked reductions.
    reduction_execz_guards: BTreeSet<usize>,
    /// Set when every branch is a decision of the whole wave (see `lockstep`),
    /// with the condition codes to vote after the instructions that set them.
    lockstep: Option<lockstep::Proof>,
    /// Structured loop latches with a verified guest trip bound.
    wave_bounded_latches: BTreeSet<usize>,
    portable_wave64: bool,
    msel: HashMap<usize, MSel>,
    /// Buffer ops (MUBUF, s_buffer_load) whose descriptor register holds one of several
    /// descriptors: (register key, candidates as (descriptor id, resource)).
    bsel: HashMap<usize, (u16, Vec<(u32, Res)>)>,
    /// Descriptor loads `(base register, descriptor id)` and base-dword moves `(dst, src)`
    /// per instruction, for maintaining the run-time `tb_dsel<reg>` selectors.
    root_sampler_loads: HashMap<usize, (u8, sampler_heap::DirectSampler)>,
    dsel_loads: HashMap<usize, (u16, u32)>,
    /// Descriptors whose size fields the program reads (`descriptor_size`).
    size_reads: BTreeSet<u32>,
    /// Buffer descriptors whose record count the program reads, and whether some
    /// read is certain (`descriptor_size`).
    count_reads: BTreeMap<u32, bool>,
    dsel_runtime: HashMap<usize, (u16, u8, u8, u32)>,
    dsel_moves: HashMap<usize, (u16, u16)>,
    /// Registers read before written (entry ABI), from `live_in`.
    live: Vec<String>,
    /// Entry-live launch registers no setup code assigns and no binding names (`launch`).
    unsupplied: Vec<String>,
    /// Pixel shader needs its position within the 2x2 quad (ds_swizzle).
    uses_quad: bool,
    compute_swizzle: bool,
    vote_defs: BTreeSet<usize>,
    vote_uses: BTreeMap<usize, usize>,
    /// Lane masks read as numbers.
    mask_ballots: Option<mask_ballots::Ballots>,
    exec_snapshots: exec_snapshot::Snapshots,
    reflected_lds_words: Option<u32>,
    hoisted_swizzle: Option<usize>,
    indexed_lane: bool,
    indexed_lane_wave32: bool,
    /// Complete 32-thread wave using independent one-word vector comparison masks.
    single_wave32: bool,
    resolve_wave32: bool,
    /// Each host thread runs two lanes of a console wave64 (see `paired_wave64`).
    paired: bool,
    workgroup_wave: bool,
    wave32_compare_masks: bool,
    exec_hi_read: bool,
    vcc_hi_read: bool,
    /// Emit per-instruction `// 0xXXXX <mnemonic>` comments. Enabled for small shaders
    /// (<= 1500 insns) or when `TB_ISA_COMMENTS` is set; omitted on large shaders so
    /// HLSL size stays compact for DXC.
    emit_isa_comments: bool,
    light_grid: bool,
    page_waves: bool,
    wave_cull: bool,
    /// Mesh first-lane reads for which a lane's own value is the one read.
    own_lane_reads: BTreeSet<usize>,
    /// Mesh samples whose sampler a lane picks among sampler-heap entries; the first word of
    /// such a descriptor then holds its heap index.
    chosen_samplers: BTreeSet<usize>,
    /// Instruction ranges of a mesh program's loops.
    loop_ranges: Vec<(usize, usize)>,
    /// Back-edge instruction indices proven safe for a shared exchange
    /// (single-wave group, uniform back-edge, no other branch in body).
    /// Back-edge indices of loops whose single-wave group runs an exchange the
    /// same number of times: only these vote in the emitted while loop.
    accepted_swizzle_loops: BTreeSet<usize>,
    /// `v_mov_b32 v, s` copies and the `v_readfirstlane_b32` reads proven to return
    /// them (see `descriptor_broadcast`).
    descriptor_copies: BTreeSet<usize>,
    descriptor_reads: BTreeSet<usize>,
    /// Loads through a buffer's own address, by instruction, with the
    /// descriptor whose buffer they read (`descriptor_address`).
    pointer_loads: BTreeMap<usize, u32>,
    /// Instructions that read such an address as data, with its descriptor.
    pointer_data: BTreeMap<usize, u32>,
    /// The resource each descriptor read through its own address resolved to.
    pointer_views: BTreeMap<u32, Res>,
    /// The program reads the console-format buffer (`bvh_node::HEAP`).
    bvh_heap: bool,
    has_bvh_test: bool,
    heap_scene_loads: BTreeSet<usize>,
    /// Lane-private group-memory slots, computed when first asked (`lane_slots`).
    lane_slot_facts: std::cell::OnceCell<Vec<Option<std::collections::HashMap<u8, lane_slots::Lane>>>>,
    /// First-lane reads whose result indexes a descriptor heap. With no active lane
    /// the console reads lane 0 and then touches nothing; here the result still
    /// indexes the heap, so it must not be whatever lane 0 holds.
    heap_index_reads: BTreeSet<usize>,
    /// First-lane reads of descriptor waterfalls run once (`descriptor_waterfall`):
    /// each lane keeps its own value.
    waterfall_lane_reads: BTreeSet<usize>,
    /// Those waterfalls' descriptor loads, and the registers holding what they loaded:
    /// a heap index that differs per lane.
    nonuniform_heap_loads: BTreeSet<usize>,
    nonuniform_heap_sgprs: BTreeSet<u16>,
    /// Nesting stack of whether each open loop is an accepted swizzle loop.
    in_accepted_swizzle_loop_stack: Vec<bool>,
    fspx_wave: Option<u32>,
    hair_multisample: bool,
    hoist_wave_exchanges: bool,
    /// Rendezvous whose vote `emit_program` took outside the guest branch guard.
    hoisted_votes: BTreeSet<usize>,
    /// The program calls `tb_group_any` (see `group_loops`).
    group_votes: bool,
    /// Inline BVH64 walks replaced by native queries (see `ray_query`), the
    /// scene descriptors to resolve, the scene each query reads and the
    /// committed-hit reads after them, all by instruction offset.
    ray_queries: BTreeMap<usize, ray_query::InlineQuery>,
    ray_query_captures: BTreeMap<usize, Vec<(u8, usize)>>,
    ray_query_scenes: BTreeMap<usize, usize>,
    ray_query_attrs: BTreeMap<usize, ray_query::AttrRead>,
    regs: BTreeSet<String>,
    body: String,
    tmp: usize,
    /// PS attribute index -> input register (registers the shader actually reads).
    ps_attrs: Vec<Param>,
    pulled_attrs: BTreeSet<usize>,
    /// Each pixel is a wave of its own.
    pixel_wave: bool,
    /// The host wave runs each whole-wave reduction of a pixel program
    /// (`pixel_quad::host_wave_reductions`).
    pixel_host_wave: bool,
    /// Entry WQM proven to dominate converged nonheap pixel axis swaps.
    straight_pixel_quad: Option<usize>,
    /// A pixel program lowered per quad whose guards test a count over the
    /// quad: EXEC starts as the pixel's coverage, and whole-quad mode turns the
    /// helper pixels on, so the program's own count of them is the console's.
    /// Every first-lane read of such a program was proved to read a value all
    /// lanes share, so each pixel reads its own.
    quad_coverage: bool,
    dispatched: bool,
    /// Mixed-lane Wave32 with whole-wave dispatch proven (`wave_loops::uniform_dispatch`):
    /// the host wave is the guest's and every branch is a decision of the whole wave,
    /// so its lanes stay converged in loops and in the block dispatcher.
    whole_wave_dispatch: bool,
    /// The reduction being emitted adds.
    pixel_sum: bool,
    flat_attrs: BTreeSet<usize>,
    /// VS parameter-export index -> output register.
    out_params: Vec<Param>,
    /// Pixel shader: the interpolation modifier given to each input (filled by `finish`).
    ps_in_interp: InputInterp,
    /// Stage feeding a pixel shader: modifiers to put on the matching outputs.
    out_interp: InputInterp,
    /// One function-scoped resource for each heap view of an SGPR. The local
    /// captures the descriptor at assignment.
    heap_locals: BTreeSet<(HeapView, u16)>,
    /// Views whose local still holds this SGPR's current heap index.
    heap_bound: BTreeSet<(HeapView, u16)>,
}

/// The image-size and buffer-count queries inferred for a descriptor load.
type FieldReads = [Option<FieldRead>; 2];

/// A descriptor word a load writes from the bound resource (`Emitter::field_reads`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FieldRead {
    /// Words 1 to 3 from `first`: a texture's width and height (`dim` as the
    /// image instructions record it), of `tex<slot>` or `uav<slot>`.
    TextureSize { first: u8, uav: bool, slot: u32, dim: u32 },
    /// Words 1 to 3 from `first`: the same encoding, of the heap texture whose
    /// index `first` holds, with `dim` as the image instructions record it.
    HeapTextureSize { first: u8, dim: u32 },
    /// Word 2 from `first`: a buffer's record count; `kind` 0 typed, 1 raw, 2 structured.
    BufferCount { first: u8, uav: bool, slot: u32, kind: u32 },
}

/// HLSL resource view of one `ResourceDescriptorHeap` index.
///
/// The index at every current heap subscript is an SGPR (a scalar shift, or
/// `v_readfirstlane` into an SGPR). That value is uniform for the lanes that
/// execute the assignment, so the subscript is `ResourceDescriptorHeap[sN]`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
enum HeapView {
    Raw,
    RawRw,
    Constants,
    Typed,
    TypedUint,
    TypedRw,
    Tex1D,
    Tex1DRw,
    Tex1DRwUint,
    Tex1DRwInt,
    Tex2D,
    Tex2DUint,
    Tex2DRw,
    Tex2DRwUint,
    Tex2DRwInt,
    Tex3D,
    Tex3DRw,
    Tex3DRwUint,
    Tex3DRwInt,
    TexCube,
    Tex1DArray,
    Tex1DArrayRw,
    Tex1DArrayRwUint,
    Tex1DArrayRwInt,
    Tex2DArray,
    Tex2DArrayRw,
    Tex2DArrayRwUint,
    Tex2DArrayRwInt,
    // Integer texel loads and scalar-uint image atomics.
    Tex1DUint,
    Tex1DInt,
    Tex2DInt,
    Tex3DUint,
    Tex3DInt,
    Tex1DArrayUint,
    Tex1DArrayInt,
    Tex2DArrayUint,
    Tex2DArrayInt,
    Tex1DRwScalarUint,
    Tex2DRwScalarUint,
    Tex3DRwScalarUint,
    Tex1DArrayRwScalarUint,
    Tex2DArrayRwScalarUint,
}

impl HeapView {
    /// A texture or image view, as opposed to a buffer or constants.
    fn is_image(self) -> bool {
        !matches!(
            self,
            HeapView::Raw
                | HeapView::RawRw
                | HeapView::Constants
                | HeapView::Typed
                | HeapView::TypedUint
                | HeapView::TypedRw
        )
    }

    fn hlsl(self) -> &'static str {
        match self {
            HeapView::Raw => "ByteAddressBuffer",
            HeapView::RawRw => "RWByteAddressBuffer",
            HeapView::Constants => "ConstantBuffer<TBHeapConstants>",
            HeapView::Typed => "Buffer<float4>",
            HeapView::TypedUint => "Buffer<uint4>",
            HeapView::TypedRw => "RWBuffer<float4>",
            HeapView::Tex1D => "Texture1D<float4>",
            HeapView::Tex1DRw => "RWTexture1D<float4>",
            HeapView::Tex1DRwUint => "RWTexture1D<uint4>",
            HeapView::Tex1DRwInt => "RWTexture1D<int4>",
            HeapView::Tex2D => "Texture2D<float4>",
            HeapView::Tex2DUint => "Texture2D<uint4>",
            HeapView::Tex2DRw => "RWTexture2D<float4>",
            HeapView::Tex2DRwUint => "RWTexture2D<uint4>",
            HeapView::Tex2DRwInt => "RWTexture2D<int4>",
            HeapView::Tex3D => "Texture3D<float4>",
            HeapView::Tex3DRw => "RWTexture3D<float4>",
            HeapView::Tex3DRwUint => "RWTexture3D<uint4>",
            HeapView::Tex3DRwInt => "RWTexture3D<int4>",
            HeapView::TexCube => "TextureCube<float4>",
            HeapView::Tex1DArray => "Texture1DArray<float4>",
            HeapView::Tex1DArrayRw => "RWTexture1DArray<float4>",
            HeapView::Tex1DArrayRwUint => "RWTexture1DArray<uint4>",
            HeapView::Tex1DArrayRwInt => "RWTexture1DArray<int4>",
            HeapView::Tex2DArray => "Texture2DArray<float4>",
            HeapView::Tex2DArrayRw => "RWTexture2DArray<float4>",
            HeapView::Tex2DArrayRwUint => "RWTexture2DArray<uint4>",
            HeapView::Tex2DArrayRwInt => "RWTexture2DArray<int4>",
            HeapView::Tex1DUint => "Texture1D<uint4>",
            HeapView::Tex1DInt => "Texture1D<int4>",
            HeapView::Tex2DInt => "Texture2D<int4>",
            HeapView::Tex3DUint => "Texture3D<uint4>",
            HeapView::Tex3DInt => "Texture3D<int4>",
            HeapView::Tex1DArrayUint => "Texture1DArray<uint4>",
            HeapView::Tex1DArrayInt => "Texture1DArray<int4>",
            HeapView::Tex2DArrayUint => "Texture2DArray<uint4>",
            HeapView::Tex2DArrayInt => "Texture2DArray<int4>",
            HeapView::Tex1DRwScalarUint => "RWTexture1D<uint>",
            HeapView::Tex2DRwScalarUint => "RWTexture2D<uint>",
            HeapView::Tex3DRwScalarUint => "RWTexture3D<uint>",
            HeapView::Tex1DArrayRwScalarUint => "RWTexture1DArray<uint>",
            HeapView::Tex2DArrayRwScalarUint => "RWTexture2DArray<uint>",
        }
    }

    fn local(self, sgpr: u16) -> String {
        let tag = match self {
            HeapView::Raw => "raw",
            HeapView::RawRw => "raww",
            HeapView::Constants => "cb",
            HeapView::Typed => "buf",
            HeapView::TypedUint => "bufu",
            HeapView::TypedRw => "rwbuf",
            HeapView::Tex1D => "t1",
            HeapView::Tex1DRw => "rwt1",
            HeapView::Tex1DRwUint => "rwt1u",
            HeapView::Tex1DRwInt => "rwt1i",
            HeapView::Tex2D => "t2",
            HeapView::Tex2DUint => "t2u",
            HeapView::Tex2DRw => "rwt2",
            HeapView::Tex2DRwUint => "rwt2u",
            HeapView::Tex2DRwInt => "rwt2i",
            HeapView::Tex3D => "t3",
            HeapView::Tex3DRw => "rwt3",
            HeapView::Tex3DRwUint => "rwt3u",
            HeapView::Tex3DRwInt => "rwt3i",
            HeapView::TexCube => "tc",
            HeapView::Tex1DArray => "t1a",
            HeapView::Tex1DArrayRw => "rwt1a",
            HeapView::Tex1DArrayRwUint => "rwt1au",
            HeapView::Tex1DArrayRwInt => "rwt1ai",
            HeapView::Tex2DArray => "t2a",
            HeapView::Tex2DArrayRw => "rwt2a",
            HeapView::Tex2DArrayRwUint => "rwt2au",
            HeapView::Tex2DArrayRwInt => "rwt2ai",
            HeapView::Tex1DUint => "t1u",
            HeapView::Tex1DInt => "t1i",
            HeapView::Tex2DInt => "t2i",
            HeapView::Tex3DUint => "t3u",
            HeapView::Tex3DInt => "t3i",
            HeapView::Tex1DArrayUint => "t1au",
            HeapView::Tex1DArrayInt => "t1ai",
            HeapView::Tex2DArrayUint => "t2au",
            HeapView::Tex2DArrayInt => "t2ai",
            HeapView::Tex1DRwScalarUint => "rwt1su",
            HeapView::Tex2DRwScalarUint => "rwt2su",
            HeapView::Tex3DRwScalarUint => "rwt3su",
            HeapView::Tex1DArrayRwScalarUint => "rwt1asu",
            HeapView::Tex2DArrayRwScalarUint => "rwt2asu",
        };
        format!("tb_heap_{tag}_{sgpr}")
    }
}

/// Whether the program reads or writes the guest's floating-point mode, which
/// selects rounding and denormal flushing. The emulated arithmetic follows it
/// (`tb_fp_mode`); a host intrinsic always keeps the host's own mode.
///
/// `s_round_mode` and `s_denorm_mode` set parts of it directly. `s_getreg_b32`,
/// `s_setreg_b32` and `s_setreg_imm32_b32` name their hardware register in the
/// low six bits of their first word, and `HW_REG_MODE` is register 1.
pub(in crate::hlsl) fn touches_fp_mode(insns: &[Insn]) -> bool {
    const HW_REG_MODE: u32 = 1;
    insns.iter().any(|i| {
        matches!((i.enc, i.op), (Enc::Sopp, 0x24 | 0x25))
            || (i.enc == Enc::Sopk
                && matches!(i.op, 0x12 | 0x13 | 0x15) // getreg, setreg, setreg_imm32
                && i.raw.first().is_some_and(|word| word & 63 == HW_REG_MODE))
    })
}

/// The 32-bit RDNA2 image atomics that lower to `Interlocked*` on a uint texel.
fn heap_image_atomic(mnemonic: &str) -> bool {
    matches!(
        mnemonic,
        "image_atomic_add"
            | "image_atomic_sub"
            | "image_atomic_umin"
            | "image_atomic_umax"
            | "image_atomic_smin"
            | "image_atomic_smax"
            | "image_atomic_and"
            | "image_atomic_or"
            | "image_atomic_xor"
            | "image_atomic_swap"
            | "image_atomic_cmpswap"
            | "image_atomic_inc"
            | "image_atomic_dec"
    )
}

/// Sum the byte sizes of all `groupshared` declarations in `hlsl`, returning `None`
/// if any declaration has a type or array bound that cannot be sized statically.
pub(in crate::hlsl) fn groupshared_bytes(hlsl: &str) -> Option<usize> {
    let mut defines: HashMap<&str, usize> = HashMap::new();
    for line in hlsl.lines() {
        if let Some(rest) = line.trim().strip_prefix("#define ")
            && let Some((name, val)) = rest.split_once(' ')
            && let Ok(n) = val.trim().trim_end_matches(['u', 'U']).parse::<usize>()
        {
            defines.insert(name.trim(), n);
        }
    }
    let parse_dim = |expr: &str| -> Option<usize> {
        let e = expr.trim();
        if let Ok(n) = e.trim_end_matches(['u', 'U']).parse::<usize>() {
            return Some(n);
        }
        if let Some(&n) = defines.get(e) {
            return Some(n);
        }
        if let Some((lhs, rhs)) = e.split_once('/') {
            let l =
                defines.get(lhs.trim()).copied().or_else(|| lhs.trim().trim_end_matches(['u', 'U']).parse().ok())?;
            let r = rhs.trim().trim_end_matches(['u', 'U']).parse::<usize>().ok()?;
            return (r != 0).then(|| l / r);
        }
        None
    };
    let mut bytes = 0usize;
    for decl in hlsl.lines().filter_map(|line| line.trim().strip_prefix("groupshared ")) {
        let (ty, variables) = decl.split_once(' ')?;
        let (elem_bytes, lanes) = if ty == "uint64_t" {
            (8usize, 1usize)
        } else {
            let scalar = ty.trim_end_matches(|c: char| c.is_ascii_digit());
            if !matches!(scalar, "uint" | "int" | "float") {
                return None;
            }
            let lanes = match &ty[scalar.len()..] {
                "" => 1usize,
                n => n.parse().ok()?,
            };
            (4usize, lanes)
        };
        for variable in variables.split_once(';')?.0.split(',') {
            let mut size = elem_bytes.checked_mul(lanes)?;
            for dim in variable.split('[').skip(1) {
                size = size.checked_mul(parse_dim(dim.split_once(']')?.0)?)?;
            }
            bytes = bytes.checked_add(size)?;
        }
    }
    Some(bytes)
}

/// Distance between the names of resources that share a register in different spaces.
const SPACE_ALIAS: u32 = 1 << 16;
/// Synthetic opcode of the wave-reduction instruction produced by `lower_wave_reductions`.
const OP_WAVE_REDUCE: u32 = 0x7ff0;
const OP_DPP_BINARY: u32 = 0x7ff5;
const OP_LOCAL_EXTREMA: u32 = 0x7fe3;
const OP_QUAD_MOVE: u32 = 0x7fe1;
const OP_ROW_XOR_MOVE: u32 = 0x7fe2;
const OP_ROW_SHARE_MOVE: u32 = 0x7fe3;
const OP_ROW_ROR_MOVE: u32 = 0x7fe4;
const OP_ROW_SHIFT_MOVE: u32 = 0x7fe5;
/// `v_mov_b32` with a DPP8 source: each lane reads lane `sel[lane % 8]` of its octet.
const OP_DPP8_MOVE: u32 = 0x7fe6;

use crate::rdna2::{wide_bit_result, writes_scalar};

#[cfg(test)]
#[path = "tests/hlsl.rs"]
mod tests;

#[cfg(test)]
#[path = "tests/hlsl/election_order_regression.rs"]
mod election_order_regression;

#[cfg(test)]
#[path = "tests/hlsl/reduction_execz_regression.rs"]
mod reduction_execz_regression;

#[cfg(test)]
#[path = "tests/hlsl/divergent_reduction.rs"]
mod divergent_reduction;

#[cfg(test)]
#[path = "tests/hlsl/pixel_light_loop.rs"]
mod pixel_light_loop;

#[cfg(test)]
#[path = "tests/hlsl/host_profiles.rs"]
mod host_profile_tests;

#[cfg(test)]
#[path = "tests/hlsl/rdna2_alu_gaps.rs"]
mod rdna2_alu_gap_tests;

#[cfg(test)]
#[path = "tests/hlsl/rdna2_lds_gaps.rs"]
mod rdna2_lds_gap_tests;

#[cfg(test)]
#[path = "tests/hlsl/float64_arith.rs"]
mod float64_arith_tests;

#[cfg(test)]
#[path = "tests/hlsl/rdna2_mem_gaps.rs"]
mod rdna2_mem_gap_tests;

#[cfg(test)]
#[path = "tests/hlsl/codegen_opt.rs"]
mod codegen_opt_tests;
#[cfg(test)]
#[path = "tests/loop_guard.rs"]
mod loop_guard_tests;

#[cfg(test)]
#[path = "tests/hlsl/uav_barriers.rs"]
mod uav_barrier_tests;

#[cfg(test)]
#[path = "tests/loop_report.rs"]
mod loop_report_tests;
