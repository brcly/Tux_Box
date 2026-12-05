//! RDNA 2 straight to DXIL, without HLSL or DXC.
//!
//! The lowering runs on the same prepared [`Emitter`] the HLSL text comes from,
//! after the instruction rewrites, the pattern analyses and resource
//! resolution, and gives each instruction the meaning its HLSL has: one host
//! thread per console lane, vector writes kept to lanes in EXEC, scalar values
//! computed in every lane. Control flow is the program's own: DXIL has
//! branches, so nothing is restructured. Registers become SSA values as they
//! are written (`ir`).
//!
//! Only what is ported is lowered; anything else is refused with the reason,
//! and the program keeps its HLSL until that part is ported.
mod approx;
mod arithmetic;
mod buffer;
mod bvh;
mod code;
mod constants;
mod double;
mod dx;
mod exchange;
mod fields;
mod float;
mod flow;
mod half;
mod heap;
mod image;
mod ir;
mod lds;
mod mix;
mod narrow;
mod passes;
mod probe;
mod product;
pub use probe::{Probe, with_probe};
mod paired;
mod pointer;
mod raster;
mod ray;
pub(in crate::hlsl) use raster::{lower_mesh, lower_raster};
mod sad;
mod scalar;
mod sdwa;
mod select;
mod tables;
mod vector;
mod votes;
mod walk;
mod wave;

use super::{Emitter, Res};
use crate::Stage;
use crate::rdna2::{Enc, Opnd};
pub(in crate::hlsl) use dx::MODEL;
use dx::{Dx, Kind, Resource};
use flow::{Flow, flow};
use ir::{Body, Reg};
use std::collections::{BTreeMap, BTreeSet};
use tuxbox_dxil::module::{Attr, BinOp, Cast, Constant, Instruction, Predicate, Type, Value};

/// DXIL for the prepared program, or why it is not lowered yet.
pub(in crate::hlsl) fn lower(em: &Emitter) -> Result<Vec<u8>, String> {
    gate(em)?;
    if !em.reduction_execz_guards.is_empty()
        && walk::loop_ranges(&em.insns).is_err_and(|reason| reason == walk::INTERLEAVED)
    {
        // A local EXECZ guard does not establish whole-wave arrival across
        // interleaved loops. Prepare again with the whole-wave proof.
        return Err(super::lockstep::DISPATCHED_VOTE.into());
    }
    lower_with(em)
}

/// The compact container for an empty compute dispatch.
pub(in crate::hlsl) fn empty(threads: [u32; 3]) -> Vec<u8> {
    let mut dx = Dx::new();
    let void = dx.t.void;
    let main_ty = dx.m.ty(Type::Function(void, vec![]));
    let main = dx.m.function("main", main_ty, &[]);
    let zero = dx.i32(0);
    let mut body = Body::new(1, dx.t.i32, dx.t.i1, zero);
    body.seal(0);
    body.push(0, Instruction::Return(None), None);
    ir::define(&mut dx, main, body);
    dx.finish(main, threads, None)
}

/// Why a program's own control flow can't be DXIL's: a loop with two entries.
const IRREDUCIBLE: &str = "direct: irreducible control flow not ported";

/// Why the dispatch loop can't run a program: its lanes can be in different
/// blocks at once, and a wave operation or barrier needs them together.
const DISPATCHED_WAVES: &str = "direct: irreducible control flow with wave operations or barriers not ported";

/// The lowering; for a program whose loops have several entries the same
/// lowering through one dispatch loop, or, where lanes must stay together,
/// walked as the HLSL's skip flags walk it (`walk`).
fn lower_with(em: &Emitter) -> Result<Vec<u8>, String> {
    let waits = super::lds_order::WaitBarriers::analyze(em, || super::mesh::loops(&em.insns));
    let needs_walk = waits.needs_walk(&em.insns);
    let mut sites = waits.exchange;
    sites.extend(waits.restored);
    let run = |dispatch: bool, walk: bool, passes: bool| {
        if dispatch && !sites.is_empty() {
            // Host subgroups can arrive in different dispatcher passes. The
            // guarded walk lets every invocation rendezvous at the same site.
            return Err(if passes {
                "direct: LDS wait in interleaved control flow".into()
            } else {
                DISPATCHED_WAVES.into()
            });
        }
        let walked = !passes
            && (walk
                || needs_walk
                || em.compute_swizzle
                || em.indexed_lane
                || (!em.whole_wave_dispatch && em.insns.iter().any(crate::hlsl::rewrite::is_quad_exchange)));
        let mut lowering = Lowering::new(em, passes, dispatch, walked, &sites)?;
        if dispatch {
            lowering.dispatch = Some(lowering.body.add_block());
        }
        if passes {
            lowering.start_passes()?;
        }
        lowering.run(walked)
    };
    // Interleaved loops the walk cannot hold are dispatched by passes, as the HLSL does.
    let or_passes = |result: Result<Vec<u8>, String>| match result {
        Err(reason) if reason == walk::INTERLEAVED => run(true, false, true),
        other => other,
    };
    match run(false, false, false) {
        Err(reason) if reason == IRREDUCIBLE => match run(true, false, false) {
            Err(reason) if reason == DISPATCHED_WAVES => or_passes(run(false, true, false)),
            other => other,
        },
        other => or_passes(other),
    }
}

/// The modes the lowering does not reproduce yet: each changes the prologue or
/// the meaning of instructions in the HLSL.
fn gate(em: &Emitter) -> Result<(), String> {
    if em.ex.stage != Stage::Compute || !em.is_cs {
        return Err("direct: only compute programs are lowered".into());
    }
    if em.paired
        && super::compute_group(em.ex).into_iter().product::<u32>() > 64
        && em.insns.iter().any(|ins| ins.mnemonic == "s_barrier")
        && !super::paired_wave64::barriers_on_straight_path(&em.insns)
    {
        return Err("direct: paired waves cannot prove workgroup barrier convergence".into());
    }
    // A loop that walks the host lanes must derive the guest thread numbers
    // solely from those lanes. A group-lane lookup would use host thread IDs.
    if super::lockstep::lane_sweep() && (em.required_wave_size != Some(32) || em.resolve_wave32 || em.uses_group_lane())
    {
        return Err("direct: lane sweep has another source of thread numbers".into());
    }
    let modes = [
        (em.packed.is_some(), "packed root"),
        (em.compute_swizzle && em.paired, "paired compute swizzle"),
        (em.indexed_lane && em.paired, "paired indexed lane"),
        (em.page_waves, "page waves"),
        (em.wave_cull, "wave cull"),
        // One guest wave of 32 (`single_wave32`): its LDS rendezvous and its
        // other rounding to f16 are not ported; widening a half is the same.
        (
            em.single_wave32
                && em
                    .insns
                    .iter()
                    .any(|i| i.enc == Enc::Ds || (i.mnemonic.contains("f16") && i.mnemonic != "v_cvt_f32_f16")),
            "single wave32 LDS or half floats",
        ),
        (em.mesh_bindings.is_some(), "mesh bindings"),
        (em.paired && (em.vreg_array || em.sreg_array), "paired relative register addressing"),
        (!em.exec_snapshots.sites.is_empty(), "exec snapshots"),
        (em.persistent_queue, "persistent queue"),
        (em.view_cull.is_some(), "view cull"),
        (em.portable_wave64, "portable wave64"),
        (em.fspx_wave.is_some(), "FSPX wave"),
        (em.light_grid, "light grid"),
        (em.hair_multisample, "hair multisample"),
        (em.hoist_wave_exchanges, "hoisted wave exchanges"),
        (em.uses_lds64, "64-bit LDS"),
        (em.micropoly_vote.is_some(), "micropoly vote"),
        (em.lds_tile.is_some(), "LDS tile"),
        (em.insns.iter().any(|i| i.enc == Enc::Mubuf && matches!(i.op, 0x71 | 0x72)), "globally coherent buffers"),
    ];
    if let Some((_, mode)) = modes.iter().find(|(on, _)| *on) {
        return Err(format!("direct: {mode} not ported"));
    }
    Ok(())
}

struct Lowering<'e, 'a> {
    em: &'e Emitter<'a>,
    lds_wait_barriers: &'e BTreeSet<usize>,
    sample_loops: BTreeMap<usize, bool>,
    derivatives: bool,
    dx: Dx,
    body: Body,
    /// The block of each instruction, and the block after the program.
    block_of: Vec<usize>,
    exit: usize,
    handles: BTreeMap<Resource, Value>,
    /// How many edges reach each program block, and how many have been added.
    expected: Vec<usize>,
    added: Vec<usize>,
    /// In the wave32 resolve mode (`Emitter::resolve_wave32`) every lane holds
    /// the whole wave's masks, and this is its own bit of them.
    lane_bit: Option<Value>,
    /// Temporaries made so far (SDWA's selected sources and results).
    temps: u16,
    /// The `tb_lds` global, once the program uses LDS.
    lds: Option<Value>,
    /// The `tb_code` table, once the program reads it.
    code: Option<Value>,
    /// Paired wave64 (`Emitter::paired`): the half being lowered, and the
    /// thread's lane in the host wave (`tb_pair`).
    half: u8,
    pair: Option<Value>,
    /// Lowering one lane's copy of a paired instruction.
    lane_copy: bool,
    /// For a program whose loops have several entries, the block every jump
    /// between program blocks goes through, choosing the next by `Reg::Pc`,
    /// as the HLSL's block dispatcher does.
    dispatch: Option<usize>,
    /// Scalar registers holding a heap index the lanes may disagree on
    /// (`nonuniform_heap_sgprs`), as of the instruction being lowered.
    nonuniform: BTreeSet<u8>,
    /// Only true while lowering lane-local ALU in a pixel export tail.
    unmasked_pixel_output: bool,
    /// The instruction being lowered (`Emitter::cur_idx`).
    current: usize,
    /// Publication generation for mesh wave-wide VCC votes through LDS.
    mesh_vote_gen: u32,
    /// Group thread index for a mesh program (`flattenedThreadIdInGroup`).
    mesh_lane: Option<Value>,
    /// `tb_swizzle`, the group's exchange array, once made (`walk`).
    swizzle: Option<Value>,
    /// The resources of the instruction lowered as one candidate of a
    /// run-time descriptor selection (`select`).
    res_override: Option<(usize, Vec<Res>)>,
    /// The registers a ray query's committed attributes are kept in (`ray`).
    ray_attributes: BTreeMap<(usize, crate::hlsl::ray_query::AttrKind), Opnd>,
    /// The dispatcher's tests in program order, for a program whose lanes
    /// meet in wave operations or barriers (`passes`).
    passes: Option<passes::Passes>,
}

impl<'e, 'a> Lowering<'e, 'a> {
    fn new(
        em: &'e Emitter<'a>,
        barrier_blocks: bool,
        dispatch: bool,
        walked: bool,
        lds_wait_barriers: &'e BTreeSet<usize>,
    ) -> Result<Self, String> {
        let insns = &em.insns;
        let block_of = flow::block_map(em, barrier_blocks)?;
        let sample_loops = flow::sample_loops(em, &block_of, dispatch, walked)?;
        // Pixel derivatives use raster quads. Only compute shaders need a thread-group layout.
        let derivatives = em.is_cs && sample_loops.values().any(|&in_loop| !in_loop);
        if derivatives {
            em.check_compute_derivatives()?;
            if em.paired {
                super::paired_wave64::check_derivative_group(super::compute_group(em.ex))?;
            } else {
                em.check_derivative_wave_layout()?;
            }
        }
        let exit = block_of[insns.len()];
        let mut dx = Dx::new();
        let zero = dx.i32(0);
        let mut body = Body::new(exit + 1, dx.t.i32, dx.t.i1, zero);
        // An indirect scalar write may alias any descriptor. Use the unknown
        // write bit when the index registers live in an addressable table.
        body.track_heap_writes = em.heap_writes && !em.sreg_array;
        let mut expected = vec![0; exit + 1];
        expected[block_of[0]] += 1;
        for i in 0..insns.len() {
            let (here, next) = (block_of[i], block_of[i + 1]);
            match flow(em, i)? {
                Flow::Next if next != here => expected[next] += 1,
                Flow::Next => {}
                Flow::Jump(t) => expected[block_of[t]] += 1,
                Flow::Conditional(t) => {
                    expected[block_of[t]] += 1;
                    expected[next] += 1;
                }
                Flow::GuardedJump(t) => {
                    expected[block_of[t]] += 1;
                    expected[exit] += 1;
                }
                Flow::End => expected[exit] += 1,
            }
        }
        let added = vec![0; exit + 1];
        Ok(Self {
            em,
            dx,
            body,
            block_of,
            exit,
            handles: BTreeMap::new(),
            expected,
            added,
            lane_bit: None,
            temps: 0,
            lds: None,
            code: None,
            half: 0,
            pair: None,
            lane_copy: false,
            lds_wait_barriers,
            sample_loops,
            derivatives,
            dispatch: None,
            nonuniform: BTreeSet::new(),
            unmasked_pixel_output: false,
            current: 0,
            mesh_vote_gen: 0,
            mesh_lane: None,
            swizzle: None,
            res_override: None,
            ray_attributes: BTreeMap::new(),
            passes: None,
        })
    }

    fn run(mut self, walked: bool) -> Result<Vec<u8>, String> {
        let insns = &self.em.insns;
        let void = self.dx.t.void;
        let main_ty = self.dx.m.ty(Type::Function(void, vec![]));
        let main = self.dx.m.function("main", main_ty, &[]);
        self.prologue()?;
        self.body.seal(0);
        let first = self.block_of[0];
        if self.dispatch.is_some() {
            let pc = self.dx.i32(u32::try_from(first).expect("few blocks"));
            self.body.write(Reg::Pc, 0, pc);
        }
        self.edge(0, first);
        let mut block = first;
        if walked {
            // Every lane walks the program, so each reaches every exchange.
            let last = self.walk(first)?;
            let exit = self.exit;
            self.body.push(last, Instruction::Branch(u32::try_from(exit).expect("few blocks")), None);
            self.body.add_edge(last, exit);
        }
        for i in (0..insns.len()).filter(|_| !walked) {
            if self.block_of[i] != self.block_of[i.saturating_sub(1)] && i > 0 {
                block = self.block_of[i];
            }
            self.current = i;
            if self.lds_wait_barriers.contains(&i) {
                block = self.barrier(block);
            }
            block = self.instruction(i, block)?;
            self.after_instruction(i, block)?;
            if self.block_of[i + 1] != self.block_of[i] && !self.terminated(i) {
                // Fall through to the next block.
                let next = self.block_of[i + 1];
                self.jump(block, next);
            }
        }
        self.probe_outputs(self.exit)?;
        self.body.push(self.exit, Instruction::Return(None), None);
        let passes = self.passes.is_some();
        match self.dispatch {
            Some(header) if self.passes.is_some() => self.build_passes(header)?,
            _ => self.build_dispatch(),
        }
        for b in 0..=self.exit {
            self.body.seal(b);
        }
        // The prologue ends once the handles the program needs are made.
        let entry = self.dispatch.unwrap_or(first);
        self.body.push(0, Instruction::Branch(u32::try_from(entry).expect("few blocks")), None);
        // Under whole-wave dispatch every branch is the wave's (`wave_loops`), so
        // the wave is in one block at a time.
        if self.dispatch.is_some()
            && !self.em.whole_wave_dispatch
            && !passes
            && (self.dx.wave_ops() || self.em.insns.iter().any(|x| x.enc == Enc::Sopp && x.op == 0x0a))
        {
            // Lanes of a dispatch loop can be in different blocks at once.
            return Err(DISPATCHED_WAVES.into());
        }
        if !self.body.reducible() {
            // DXIL needs every loop to have one entry; the HLSL path structures
            // such a program first.
            return Err(IRREDUCIBLE.into());
        }
        let threads = if self.em.paired { self.paired_threads() } else { super::compute_group(self.em.ex) };
        ir::define(&mut self.dx, main, self.body);
        // The wave width a lane read needs, as the HLSL's `[WaveSize]`.
        let wave = self.em.required_wave_size.filter(|_| !self.em.portable_wave64);
        Ok(self.dx.finish(main, threads, wave))
    }

    /// Record a control-flow edge; a program block is sealed once all the edges
    /// that reach it are in.
    fn edge(&mut self, from: usize, to: usize) {
        if let Some(d) = self.dispatch {
            let target = self.dispatch_target(d, from);
            self.body.add_edge(from, target);
            return;
        }
        self.body.add_edge(from, to);
        if to < self.added.len() {
            self.added[to] += 1;
            if self.added[to] == self.expected[to] && to != self.exit {
                self.body.seal(to);
            }
        }
    }

    /// A jump to program block `to`: direct, or through the dispatcher.
    fn jump(&mut self, from: usize, to: usize) {
        let target = match self.dispatch {
            Some(d) => {
                let pc = self.dx.i32(u32::try_from(to).expect("few blocks"));
                self.body.write(Reg::Pc, from, pc);
                self.dispatch_target(d, from)
            }
            None => to,
        };
        self.body.push(from, Instruction::Branch(u32::try_from(target).expect("few blocks")), None);
        self.edge(from, to);
    }

    /// A conditional jump between program blocks.
    fn jump_if(&mut self, from: usize, condition: Value, yes: usize, no: usize) {
        let to = |b: usize| u32::try_from(b).expect("few blocks");
        match self.dispatch {
            Some(d) => {
                let (y, n) = (self.dx.i32(to(yes)), self.dx.i32(to(no)));
                let pc = self.select(from, condition, y, n);
                self.body.write(Reg::Pc, from, pc);
                let target = self.dispatch_target(d, from);
                self.body.push(from, Instruction::Branch(to(target)), None);
                self.body.add_edge(from, target);
            }
            None => {
                self.body.push(from, Instruction::CondBranch(condition, to(yes), to(no)), None);
                self.edge(from, yes);
                self.edge(from, no);
            }
        }
    }

    /// Where a jump out of block `from` goes under dispatcher `d`: the
    /// dispatcher, or in a pass the test of the next program block.
    fn dispatch_target(&self, d: usize, from: usize) -> usize {
        match &self.passes {
            Some(passes) if from != 0 => passes.next(self.block_of[self.current]),
            _ => d,
        }
    }

    /// The dispatcher: a test of `Reg::Pc` for each program block in turn.
    fn build_dispatch(&mut self) {
        let Some(d) = self.dispatch else { return };
        let to = |b: usize| u32::try_from(b).expect("few blocks");
        let mut targets: Vec<usize> = self.block_of.clone();
        targets.push(self.exit);
        targets.sort_unstable();
        targets.dedup();
        self.body.seal(d);
        let mut test = d;
        for (k, &target) in targets.iter().enumerate() {
            if k + 1 == targets.len() {
                self.body.push(test, Instruction::Branch(to(target)), None);
                self.body.add_edge(test, target);
                break;
            }
            let pc = self.body.read(Reg::Pc, test);
            let here = self.dx.i32(to(target));
            let hit = self.compare(test, Predicate::Eq, pc, here);
            let next = self.body.add_block();
            self.body.push(test, Instruction::CondBranch(hit, to(target), to(next)), None);
            self.body.add_edge(test, target);
            self.body.add_edge(test, next);
            self.body.seal(next);
            test = next;
        }
    }

    fn terminated(&self, i: usize) -> bool {
        matches!(flow(self.em, i), Ok(Flow::Jump(_) | Flow::Conditional(_) | Flow::GuardedJump(_) | Flow::End))
    }

    /// EXEC holds this lane's bit, `v0`-`v2` the thread in its group, and the
    /// group ID follows the user data (`Emitter::group_id_register`).
    fn prologue(&mut self) -> Result<(), String> {
        self.register_tables();
        let one = self.dx.i32(1);
        let all = self.dx.i32(u32::MAX);
        self.body.set_initial(Reg::ExecLo, if self.em.resolve_wave32 { all } else { one });
        if self.em.paired {
            let mode = self.dx.i32(0xc0);
            self.body.set_initial(Reg::Hw(0), mode);
            self.paired_prologue()?;
            return self.group_and_constants();
        }
        // MODE as the HLSL starts it (`tb_fp_mode = 0xc0u`).
        let mode = self.dx.i32(0xc0);
        self.body.set_initial(Reg::Hw(0), mode);
        let i32 = self.dx.t.i32;
        let thread = self.dx.op("dx.op.threadIdInGroup.i32", i32, &[i32], &[Attr::NoUnwind, Attr::ReadNone]);
        for k in 0..3u8 {
            let c = self.dx.i32(u32::from(k));
            let call = self.dx.call(thread, 95, &[c]);
            let v = self.body.push(0, call, Some(i32));
            self.body.set_initial(Reg::V(k), v);
        }
        if self.em.resolve_wave32 {
            self.resolve_prologue();
        } else if crate::hlsl::lockstep::lane_sweep() {
            self.host_lane_numbers()?;
        }
        self.group_and_constants()
    }

    /// Under a lane sweep the thread number is the host's lane number
    /// (`lockstep::host_lane_number`): x fastest through the group's rows.
    fn host_lane_numbers(&mut self) -> Result<(), String> {
        let [x, y, z] = crate::hlsl::compute_group(self.em.ex);
        if self.derivatives && [x, y, z] != [32, 1, 1] {
            return Err("direct: lane sweep: derivatives in a group with rows".into());
        }
        let lane = self.lane_index(0);
        let flat = if x * y * z > 32 { self.multiwave_thread_index(lane)? } else { lane };
        if y == 1 && z == 1 {
            self.body.set_initial(Reg::V(0), flat);
            return Ok(());
        }
        let (kx, ky, kxy) = (self.dx.i32(x), self.dx.i32(y), self.dx.i32(x * y));
        let v0 = self.bin(0, BinOp::URem, flat, kx);
        let row = self.bin(0, BinOp::UDiv, flat, kx);
        let v1 = self.bin(0, BinOp::URem, row, ky);
        let v2 = self.bin(0, BinOp::UDiv, flat, kxy);
        for (k, v) in [v0, v1, v2].into_iter().enumerate() {
            self.body.set_initial(Reg::V(u8::try_from(k).expect("three")), v);
        }
        Ok(())
    }

    /// The group ID after the user data, then the root constants.
    fn group_and_constants(&mut self) -> Result<(), String> {
        let i32 = self.dx.t.i32;
        let group = self.dx.op("dx.op.groupId.i32", i32, &[i32], &[Attr::NoUnwind, Attr::ReadNone]);
        let g = self.em.group_id_register()?;
        for k in 0..3u8 {
            let c = self.dx.i32(u32::from(k));
            let call = self.dx.call(group, 94, &[c]);
            let v = self.body.push(0, call, Some(i32));
            let reg = u8::try_from(g + usize::from(k)).map_err(|_| "direct: group ID past s255")?;
            self.body.set_initial(Reg::S(reg), v);
        }
        // Root constants are written after the group ID, over it if they share registers.
        self.root_constants()
    }

    /// Vector register `n` of the console lane being lowered: in paired
    /// wave64 a host thread holds lanes n and n + 32 (`half` 0 and 1).
    fn vreg(&self, n: u8) -> Reg {
        if self.half == 1 { Reg::Vh(n) } else { Reg::V(n) }
    }

    fn reg(&self, o: &Opnd) -> Result<Reg, String> {
        Ok(match *o {
            Opnd::Sgpr(n) => Reg::S(n),
            Opnd::Vgpr(n) => self.vreg(n),
            Opnd::VccLo => Reg::VccLo,
            Opnd::VccHi => Reg::VccHi,
            Opnd::ExecLo => Reg::ExecLo,
            Opnd::ExecHi => Reg::ExecHi,
            Opnd::M0 => Reg::M0,
            Opnd::Scc => Reg::Scc,
            Opnd::Temp(n) => Reg::Temp(n),
            Opnd::Null | Opnd::ConstInt(_) | Opnd::ConstF32(_) | Opnd::Literal(_) | Opnd::Raw(_) => {
                return Err(format!("direct: operand {o:?} is not a register"));
            }
        })
    }

    fn read(&mut self, block: usize, o: &Opnd) -> Result<Value, String> {
        Ok(match *o {
            Opnd::ConstInt(v) => self.dx.i32(crate::rdna2::low_word(v)),
            Opnd::Literal(v) => self.dx.i32(v),
            Opnd::ConstF32(f) => self.dx.i32(f.to_bits()),
            Opnd::Null => self.dx.i32(0),
            Opnd::Sgpr(_)
            | Opnd::Vgpr(_)
            | Opnd::VccLo
            | Opnd::VccHi
            | Opnd::ExecLo
            | Opnd::ExecHi
            | Opnd::M0
            | Opnd::Scc
            | Opnd::Raw(_)
            | Opnd::Temp(_) => self.body.read(self.reg(o)?, block),
        })
    }

    fn write_scalar(&mut self, block: usize, o: &Opnd, value: Value) -> Result<(), String> {
        if *o != Opnd::Null {
            self.body.write(self.reg(o)?, block, value);
        }
        Ok(())
    }

    /// The 32-bit value of a constant operand, if it is one.
    fn known(&self, value: Value) -> Option<u32> {
        let Value::Constant(c) = value else { return None };
        let Constant::Int(ty, v) = self.dx.m.constant_of(c) else { return None };
        (*ty == self.dx.t.i32 || *ty == self.dx.t.i1).then(|| crate::rdna2::low_word(*v))
    }

    /// A 32-bit binary operation, folded when both operands are constants.
    fn bin(&mut self, block: usize, op: BinOp, a: Value, b: Value) -> Value {
        if let (Some(x), Some(y)) = (self.known(a), self.known(b)) {
            let folded = match op {
                BinOp::Add => Some(x.wrapping_add(y)),
                BinOp::Sub => Some(x.wrapping_sub(y)),
                BinOp::Mul => Some(x.wrapping_mul(y)),
                BinOp::And => Some(x & y),
                BinOp::Or => Some(x | y),
                BinOp::Xor => Some(x ^ y),
                BinOp::Shl => Some(x.wrapping_shl(y & 31)),
                BinOp::LShr => Some(x.wrapping_shr(y & 31)),
                BinOp::AShr => Some(x.cast_signed().wrapping_shr(y & 31).cast_unsigned()),
                BinOp::UDiv | BinOp::SDiv | BinOp::URem | BinOp::SRem => None,
            };
            if let Some(v) = folded {
                return self.dx.i32(v);
            }
        }
        // x + 0, x | 0, x ^ 0, x << 0 are x.
        if self.known(b) == Some(0)
            && matches!(op, BinOp::Add | BinOp::Sub | BinOp::Or | BinOp::Xor | BinOp::Shl | BinOp::LShr | BinOp::AShr)
        {
            return a;
        }
        if self.known(a) == Some(0) && matches!(op, BinOp::Add | BinOp::Or | BinOp::Xor) {
            return b;
        }
        let ty = self.dx.t.i32;
        self.body.push(block, Instruction::Binary(op, a, b), Some(ty))
    }

    /// Whether `value`'s low bit is set, as an `i1`; constant when `value` is.
    fn low_bit(&mut self, block: usize, value: Value, set: bool) -> Value {
        if let Some(x) = self.known(value) {
            let i1 = self.dx.t.i1;
            return self.dx.int(i1, i64::from((x & 1 != 0) == set));
        }
        let one = self.dx.i32(1);
        let zero = self.dx.i32(0);
        let bit = self.bin(block, BinOp::And, value, one);
        let predicate = if set { Predicate::Ne } else { Predicate::Eq };
        let i1 = self.dx.t.i1;
        self.body.push(block, Instruction::Compare(predicate, bit, zero), Some(i1))
    }

    /// `condition ? yes : no`, folded when the condition is constant or both sides agree.
    fn select(&mut self, block: usize, condition: Value, yes: Value, no: Value) -> Value {
        match self.known(condition) {
            Some(1) => return yes,
            Some(0) => return no,
            _ if yes == no => return yes,
            _ => {}
        }
        let ty = self.dx.t.i32;
        self.body.push(block, Instruction::Select(condition, yes, no), Some(ty))
    }

    /// A 32-bit integer compare as an `i1`, folded when both sides are constants.
    fn compare(&mut self, block: usize, predicate: Predicate, a: Value, b: Value) -> Value {
        let i1 = self.dx.t.i1;
        if let (Some(x), Some(y)) = (self.known(a), self.known(b)) {
            let (sx, sy) = (x.cast_signed(), y.cast_signed());
            let holds = match predicate {
                Predicate::Eq => Some(x == y),
                Predicate::Ne => Some(x != y),
                Predicate::Ugt => Some(x > y),
                Predicate::Uge => Some(x >= y),
                Predicate::Ult => Some(x < y),
                Predicate::Ule => Some(x <= y),
                Predicate::Sgt => Some(sx > sy),
                Predicate::Sge => Some(sx >= sy),
                Predicate::Slt => Some(sx < sy),
                Predicate::Sle => Some(sx <= sy),
                Predicate::FOeq
                | Predicate::FOgt
                | Predicate::FOge
                | Predicate::FOlt
                | Predicate::FOle
                | Predicate::FOne
                | Predicate::FOrd
                | Predicate::FUno
                | Predicate::FUeq
                | Predicate::FUgt
                | Predicate::FUge
                | Predicate::FUlt
                | Predicate::FUle
                | Predicate::FUne => None,
            };
            if let Some(holds) = holds {
                return self.dx.int(i1, i64::from(holds));
            }
        }
        self.body.push(block, Instruction::Compare(predicate, a, b), Some(i1))
    }

    /// An `i1` as 0 or 1.
    fn zext(&mut self, block: usize, flag: Value) -> Value {
        if let Some(x) = self.known(flag) {
            return self.dx.i32(x & 1);
        }
        let i32 = self.dx.t.i32;
        self.body.push(block, Instruction::Cast(Cast::ZExt, flag, i32), Some(i32))
    }

    /// `a | b` or `a & b` of two `i1`s, folded when either is constant.
    fn logic(&mut self, block: usize, op: BinOp, a: Value, b: Value) -> Value {
        let absorbing = u32::from(op == BinOp::Or);
        for (x, y) in [(a, b), (b, a)] {
            match self.known(x) {
                Some(k) if k & 1 == absorbing => return x,
                Some(_) => return y,
                None => {}
            }
        }
        let i1 = self.dx.t.i1;
        self.body.push(block, Instruction::Binary(op, a, b), Some(i1))
    }

    fn either(&mut self, block: usize, a: Value, b: Value) -> Value {
        self.logic(block, BinOp::Or, a, b)
    }

    fn both(&mut self, block: usize, a: Value, b: Value) -> Value {
        self.logic(block, BinOp::And, a, b)
    }

    /// The wave32 resolve prologue: the lane's bit, and `v0`-`v2` from the
    /// lane number when the group is not one row of 32.
    fn resolve_prologue(&mut self) {
        let i32 = self.dx.t.i32;
        let f = self.dx.op("dx.op.waveGetLaneIndex", i32, &[], &[Attr::NoUnwind, Attr::ReadOnly]);
        let call = self.dx.call(f, 111, &[]);
        self.dx.uses_wave_ops();
        let lane = self.body.push(0, call, Some(i32));
        let [tx, ty, _] = crate::hlsl::compute_group(self.em.ex);
        let one = self.dx.i32(1);
        let thirty_one = self.dx.i32(31);
        let amount = self.bin(0, BinOp::And, lane, thirty_one);
        self.lane_bit = Some(self.bin(0, BinOp::Shl, one, amount));
        self.body.set_initial(Reg::V(0), lane);
        if [tx, ty] != [32, 1] || crate::hlsl::compute_group(self.em.ex)[2] != 1 {
            let (x, y, xy) = (self.dx.i32(tx), self.dx.i32(ty), self.dx.i32(tx * ty));
            let v0 = self.body.push(0, Instruction::Binary(BinOp::URem, lane, x), Some(i32));
            let row = self.body.push(0, Instruction::Binary(BinOp::UDiv, lane, x), Some(i32));
            let v1 = self.body.push(0, Instruction::Binary(BinOp::URem, row, y), Some(i32));
            let v2 = self.body.push(0, Instruction::Binary(BinOp::UDiv, lane, xy), Some(i32));
            self.body.set_initial(Reg::V(0), v0);
            self.body.set_initial(Reg::V(1), v1);
            self.body.set_initial(Reg::V(2), v2);
        }
    }

    /// Whether a lane mask has this lane's bit, as an `i1`: bit 0 of a
    /// lane's own mask, or the lane's bit of a whole wave's.
    fn has_lane(&mut self, block: usize, mask: Value) -> Value {
        match self.lane_bit {
            Some(bit) => {
                let mine = self.bin(block, BinOp::And, mask, bit);
                let zero = self.dx.i32(0);
                self.compare(block, Predicate::Ne, mine, zero)
            }
            None => self.low_bit(block, mask, true),
        }
    }

    /// `WaveActiveAnyTrue`, for other modules.
    pub(super) fn wave_any_true_value(&mut self, block: usize, condition: Value) -> Value {
        self.wave_any_true(block, condition)
    }

    /// `WaveActiveAnyTrue`.
    fn wave_any_true(&mut self, block: usize, condition: Value) -> Value {
        let i1 = self.dx.t.i1;
        let f = self.dx.op("dx.op.waveAnyTrue", i1, &[i1], &[Attr::NoUnwind]);
        let call = self.dx.call(f, 113, &[condition]);
        self.dx.uses_wave_ops();
        self.body.push(block, call, Some(i1))
    }

    /// Whether this lane is in EXEC, as an `i1`.
    fn active(&mut self, block: usize) -> Value {
        let exec = self.body.read(Reg::ExecLo, block);
        self.has_lane(block, exec)
    }

    /// A vector register write, kept to lanes in EXEC.
    /// Run `then` only in lanes in EXEC; the block execution continues in.
    fn in_exec(
        &mut self,
        block: usize,
        then: impl FnOnce(&mut Self, usize) -> Result<(), String>,
    ) -> Result<usize, String> {
        let active = self.active(block);
        self.when(block, active, |l, inside| then(l, inside).map(|()| inside))
    }

    /// Run `then` only where the `i1` `condition` holds; `then` returns the
    /// block it ends in. The block execution continues in.
    fn when(
        &mut self,
        block: usize,
        condition: Value,
        then: impl FnOnce(&mut Self, usize) -> Result<usize, String>,
    ) -> Result<usize, String> {
        match self.known(condition) {
            Some(1) => return then(self, block),
            Some(0) => return Ok(block),
            _ => {}
        }
        let (inside, after) = (self.body.add_block(), self.body.add_block());
        let to = |b: usize| u32::try_from(b).expect("few blocks");
        self.body.push(block, Instruction::CondBranch(condition, to(inside), to(after)), None);
        self.body.add_edge(block, inside);
        self.body.add_edge(block, after);
        self.body.seal(inside);
        let end = then(self, inside)?;
        self.body.push(end, Instruction::Branch(to(after)), None);
        self.body.add_edge(end, after);
        self.body.seal(after);
        Ok(after)
    }

    /// The handle of a raw buffer, made in the prologue the first time.
    fn raw_handle(&mut self, slot: u32, uav: bool) -> Value {
        let kind = u32::from(uav);
        let register = self.em.register_of(kind, slot);
        let space = self.em.binding_spaces.get(&(kind, slot)).copied().unwrap_or(0);
        self.handle(Resource { kind: if uav { Kind::RawUav } else { Kind::Raw }, register, space })
    }

    /// The handle of `resource`, made in the prologue the first time.
    fn handle(&mut self, resource: Resource) -> Value {
        if let Some(&h) = self.handles.get(&resource) {
            return h;
        }
        let handle_ty = self.dx.t.handle;
        let create = self.dx.create_call(resource);
        let created = self.body.push_prologue(create, Some(handle_ty));
        let annotate = self.dx.annotate_call(created, resource.kind);
        if matches!(resource.kind, Kind::Raw | Kind::RawUav | Kind::Structured { .. }) {
            self.dx.uses_raw_buffers();
        }
        let h = self.body.push_prologue(annotate, Some(handle_ty));
        self.handles.insert(resource, h);
        self.dx.resources.push((resource, h));
        h
    }

    /// One word of a raw buffer at byte `address` (`ByteAddressBuffer.Load`).
    fn raw_word(&mut self, block: usize, handle: Value, address: Value) -> Value {
        let (ret, handle_ty, i8, i32) = (self.dx.t.ret_i32, self.dx.t.handle, self.dx.t.i8, self.dx.t.i32);
        let f = self.dx.op(
            "dx.op.rawBufferLoad.i32",
            ret,
            &[handle_ty, i32, i32, i8, i32],
            &[Attr::NoUnwind, Attr::ReadOnly],
        );
        let undef = self.dx.undef(i32);
        let mask = self.dx.int(i8, 1);
        let align = self.dx.i32(4);
        let call = self.dx.call(f, 139, &[handle, address, undef, mask, align]);
        let loaded = self.body.push(block, call, Some(ret));
        self.body.push(block, Instruction::ExtractValue(loaded, vec![0]), Some(i32))
    }

    /// Lower instruction `i` in `block`; the block that continues after it.
    fn instruction(&mut self, i: usize, block: usize) -> Result<usize, String> {
        let em = self.em;
        let ins = &em.insns[i];
        if let Some(result) = self.probe_input(ins, block) {
            return result;
        }
        if self.res_override.is_none()
            && let Some(block) = self.select_descriptor(i, block)?
        {
            return Ok(block);
        }
        if em.paired && !self.lane_copy && paired::per_lane(ins.enc) {
            self.lane_copy = true;
            let result = self.paired_lane(i, block);
            self.lane_copy = false;
            return result;
        }
        let m = ins.mnemonic.as_str();
        if m == "v_mov_b32"
            && let [source] = ins.src.as_slice()
            && let Some(word) = self.mask_word(i, block, source)
        {
            self.write_vector(block, &ins.dst[0], word)?;
            return Ok(block);
        }
        match m {
            "s_nop" | "v_nop" | "s_inst_prefetch" | "s_waitcnt" | "s_waitcnt_vscnt" | "s_waitcnt_vmcnt"
            | "s_waitcnt_lgkmcnt" | "s_waitcnt_expcnt" | "s_code_end" => Ok(block),
            "s_endpgm" => {
                let exit = self.exit;
                self.jump(block, exit);
                Ok(block)
            }
            "s_mov_b32" => {
                let v = self.read(block, &ins.src[0])?;
                self.write_scalar(block, &ins.dst[0], v)?;
                Ok(block)
            }
            _ if ins.enc == Enc::Sopp && matches!(ins.op, 2 | 4..=9) => self.branch(i, block),
            _ if ins.enc == Enc::Sop2 => self.sop2(ins, block),
            "tb_count_lanes" => self.count_lanes(i, ins, block),
            "tb_bvh64_ray_query" => self.ray_query(ins, block),
            "tb_bvh64_ray_attr" => self.ray_attribute_read(ins, block),
            "tb_mixed_writelane" => {
                // `mixed_lane::WRITE_LANE`: the host lane the selector names takes
                // the value, whatever its EXEC bit.
                let value = self.read(block, &ins.src[0])?;
                let lane = if let Opnd::ConstInt(k) = ins.src[1] {
                    self.dx.i32(crate::rdna2::low_word(k) & 31)
                } else {
                    let named = self.read(block, &ins.src[1])?;
                    let k31 = self.dx.i32(31);
                    self.bin(block, BinOp::And, named, k31)
                };
                let me = self.lane_index(block);
                let here = self.compare(block, Predicate::Eq, me, lane);
                let d = ins.dst[0];
                let old = self.read(block, &d)?;
                let new = self.select(block, here, value, old);
                self.write_scalar(block, &d, new)?;
                Ok(block)
            }
            "tb_wave32_readlane" => {
                // `indexed_lane::WAVE32_READ_LANE`: the lane a scalar names, of 32.
                if self.dispatch.is_some() && em.lockstep.is_none() {
                    return Err("direct: wave32 lane read in a dispatched program".into());
                }
                let value = self.read(block, &ins.src[0])?;
                let lane = if let Opnd::ConstInt(k @ 0..=31) = ins.src[1] {
                    self.dx.i32(u32::try_from(k).expect("0..=31"))
                } else {
                    let named = self.read(block, &ins.src[1])?;
                    let k = self.dx.i32(31);
                    self.bin(block, BinOp::And, named, k)
                };
                let read = self.read_lane(block, value, lane);
                self.write_scalar(block, &ins.dst[0], read)?;
                Ok(block)
            }
            _ if m == crate::hlsl::wave_alloc::TOTAL
                || m == crate::hlsl::wave_alloc::PREFIX
                || m.starts_with(crate::hlsl::wave_alloc::WAVE_ACTIVE)
                || m == "tb_first_active_lane" =>
            {
                self.whole_wave(ins, block)
            }
            "s_ff1_i32_b64" | "s_ff1_i32_b32" if crate::hlsl::lone_lane::on() && ins.src == [Opnd::ExecLo] => {
                self.first_exec_lane(ins, block)
            }
            // Each lane holds the whole mask in the wave32 resolve mode.
            "s_ff1_i32_b64" if ins.src == [Opnd::ExecLo] && !em.paired && self.lane_bit.is_none() => {
                self.first_exec_lane(ins, block)
            }
            crate::hlsl::rewrite::GROUP_READ => self.group_read(i, block),
            crate::hlsl::scarlett_rays::MNEMONIC => self.scarlett_query(ins, block),
            "v_movrels_b32" | "v_movreld_b32" | "v_movrelsd_b32" | "v_movrelsd_2_b32" | "v_swaprel_b32" => {
                self.vector_relative(ins, block)
            }
            "s_movrels_b32" | "s_movrels_b64" | "s_movreld_b32" | "s_movreld_b64" | "s_movrelsd_2_b32" => {
                self.scalar_relative(ins, block)
            }
            _ if ins.enc == Enc::Sop1 => self.sop1(i, ins, block),
            _ if ins.enc == Enc::Sopk => self.sopk(ins, block),
            _ if ins.enc == Enc::Sopc => self.sopc(ins, block),
            "v_readfirstlane_b32" if ins.aux.sdwa.is_none() => self.read_first_lane(ins, i, block),
            "v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32" if ins.aux.sdwa.is_none() && !em.paired => {
                self.mbcnt(i, ins, block)
            }
            _ if matches!(ins.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vopc) => self.vector(ins, block),
            _ if ins.enc == Enc::Smem => self.scalar_memory(i, block),
            _ if ins.enc == Enc::Mubuf => self.buffer(i, block),
            _ if ins.enc == Enc::Mtbuf => self.typed_raw_load(i, block),
            _ if ins.enc == Enc::Flat
                && em.pointer_loads.contains_key(&i)
                && crate::hlsl::emitter::flat_ext::is_flat_mem(m) =>
            {
                self.pointer_flat(i, block)
            }
            _ if ins.enc == Enc::Flat
                && !em.pointer_loads.contains_key(&i)
                && (m == "flat_load_ushort" || m.starts_with("flat_load_dword")) =>
            {
                self.code_flat_load(i, block)
            }
            _ if ins.enc == Enc::Ds => self.lds_access(ins, block),
            "s_barrier" if ins.enc == Enc::Sopp && ins.op == 0x0a => {
                Ok(self.group_fence(block, em.barrier_orders_uav(i)))
            }
            _ if ins.enc == Enc::Mimg && !em.packed.as_ref().is_some_and(|p| p.wide_images.contains(&i)) => {
                self.image(i, block)
            }
            _ => Err(format!("direct: {m} not ported")),
        }
    }

    /// `s_branch` and `s_cbranch_*`, on SCC, VCC's or EXEC's bit for this lane.
    fn branch(&mut self, i: usize, block: usize) -> Result<usize, String> {
        let shape = flow(self.em, i)?;
        let (Flow::Jump(t) | Flow::Conditional(t) | Flow::GuardedJump(t)) = shape else { unreachable!("a branch") };
        let target = self.block_of[t];
        if let Flow::Jump(_) = shape {
            self.jump(block, target);
            return Ok(block);
        }
        let taken = self.branch_condition(i, block);
        // A back edge carries the HLSL's hang budget (`loop_guard`): the
        // per-lane rounds, counted when the branch would be taken.
        let taken = if t <= i && !self.em.wave_bounded_latches.contains(&i) {
            // A loop that synchronizes the group has the group-uniform budget
            // (`tb_sync_guard`), every other the lane's own (`tb_guard`).
            let syncs = self.em.insns[t..=i].iter().any(|x| x.enc == Enc::Sopp && x.op == 0x0a);
            let reg = if syncs { Reg::SyncGuard } else { Reg::Guard };
            let guard = self.body.read(reg, block);
            let one = self.dx.i32(1);
            let next = self.bin(block, BinOp::Add, guard, one);
            let counted = self.select(block, taken, next, guard);
            self.body.write(reg, block, counted);
            let cap = self.dx.i32(flow::iteration_limit(self.em));
            let within = self.compare(block, Predicate::Ult, next, cap);
            self.both(block, taken, within)
        } else {
            taken
        };
        // A guarded unconditional jump ends the program when its budget runs out.
        let next = if let Flow::GuardedJump(_) = shape { self.exit } else { self.block_of[i + 1] };
        self.jump_if(block, taken, target, next);
        Ok(block)
    }

    /// Whether branch `i` is taken, as an `i1`, before any hang budget.
    fn branch_condition(&mut self, i: usize, block: usize) -> Value {
        let op = self.em.insns[i].op;
        let (reg, taken_if_set) = match op {
            4 => (Reg::Scc, false),
            5 => (Reg::Scc, true),
            6 => (Reg::VccLo, false),
            7 => (Reg::VccLo, true),
            8 => (Reg::ExecLo, false),
            9 => (Reg::ExecLo, true),
            _ => {
                let i1 = self.dx.t.i1;
                return self.dx.int(i1, 1);
            }
        };
        let value = self.body.read(reg, block);
        if self.em.paired
            && let Some(taken) = self.paired_branch(block, op)
        {
            return taken;
        }
        if self.em.lockstep.is_some() && matches!(op, 6..=9) {
            // One decision for the wave (`lockstep::branch_condition`): VCCZ and
            // EXECZ are taken when no lane's bit is set.
            let bit = self.low_bit(block, value, true);
            let any = self.wave_any_true(block, bit);
            if taken_if_set {
                return any;
            }
            let i1 = self.dx.t.i1;
            let yes = self.dx.int(i1, 1);
            return self.body.push(block, Instruction::Binary(BinOp::Xor, any, yes), Some(i1));
        }
        if self.lane_bit.is_some() && matches!(op, 6..=9) {
            // Every lane holds the whole mask (`wave_cull::branch_condition`).
            let zero = self.dx.i32(0);
            let p = if taken_if_set { Predicate::Ne } else { Predicate::Eq };
            return self.compare(block, p, value, zero);
        }
        if op == 8 && self.em.reduction_execz_guards.contains(&i) {
            // The guard reaches every invocation before the full-mask reduction.
            return self.execz_guard(block);
        }
        let whole_wave = matches!(op, 6..=9) && self.em.mask_ballots.as_ref().is_some_and(|b| b.branches.contains(&i));
        if !whole_wave {
            return self.low_bit(block, value, taken_if_set);
        }
        // Decided for the whole wave, as the console does (`mask_ballots::branch`):
        // taken on an empty mask when no lane's bit is set.
        let bit = self.low_bit(block, value, true);
        let any = self.wave_any_true(block, bit);
        if taken_if_set {
            return any;
        }
        let i1 = self.dx.t.i1;
        let yes = self.dx.int(i1, 1);
        self.body.push(block, Instruction::Binary(BinOp::Xor, any, yes), Some(i1))
    }

    /// A descriptor load from a root table writes nothing, as in the HLSL
    /// (`Emitter::emit_smem`), when the analysis resolved its uses to fixed
    /// bindings: no heap, sampler-heap or code-table load, no load through a
    /// buffer's address, no size read and no chosen sampler.
    fn scalar_memory(&mut self, i: usize, block: usize) -> Result<usize, String> {
        let em = self.em;
        let ins = &em.insns[i];
        let special = matches!(
            self.res_of(i).as_ref().and_then(|v| v.first()),
            Some(Res::HeapLoad(_) | Res::HeapSamplerLoad(_) | Res::CodeTbl)
        );
        let chosen = !em.chosen_samplers.is_empty()
            && ins.op == 2
            && matches!(ins.src.first(), Some(Opnd::Sgpr(base)) if em.sampler_heap_base == Some(*base));
        // A descriptor the program reads fields of (its size or element count), or
        // loads through as a scene, has its words written (`emit_texture_size`,
        // `emit_buffer_count`, the scene base).
        let fields = em.field_reads.contains_key(&i) || em.pointer_base(i).is_some();
        if ins.op <= 4 && !special && !chosen && !fields && !em.pointer_loads.contains_key(&i) {
            return Ok(block);
        }
        if let (true, Some(&Res::HeapLoad(offset))) = (ins.op <= 4, self.res_of(i).as_ref().and_then(|v| v.first())) {
            return self.heap_load(i, block, offset);
        }
        if ins.op <= 4 && em.pointer_loads.contains_key(&i) {
            return self.pointer_scalar_load(i, block);
        }
        if ins.op <= 4 && !em.pointer_loads.contains_key(&i) {
            match self.res_of(i).as_ref().and_then(|v| v.first()) {
                Some(Res::CodeTbl) => return self.code_table_load(i, block),
                // A sampler-heap descriptor: the heap starts at the pointer, so
                // the byte offset over 16 is the descriptor index.
                Some(&Res::HeapSamplerLoad(offset)) => {
                    let source = u8::try_from(offset).map_err(|_| "direct: sampler offset register")?;
                    let value = self.body.read(Reg::S(source), block);
                    let four = self.dx.i32(4);
                    let index = self.bin(block, BinOp::LShr, value, four);
                    self.write_scalar(block, &ins.dst[0], index)?;
                    return Ok(block);
                }
                _ => {}
            }
            if chosen {
                // A sampler the root chose: its index, then zero words.
                let Some(Opnd::Sgpr(dst)) = ins.dst.first().copied() else {
                    return Err("direct: chosen sampler into a special register".into());
                };
                for (k, value) in (0u8..).zip([crate::rdna2::low_word(ins.aux.imm) / 16, 0, 0, 0]) {
                    let v = self.dx.i32(value);
                    let reg = dst.checked_add(k).ok_or("direct: sampler words past s255")?;
                    self.body.write(Reg::S(reg), block, v);
                }
                return Ok(block);
            }
        }
        if ins.op <= 4 && fields && !em.pointer_loads.contains_key(&i) {
            return self.field_reads(i, block);
        }
        if (8..=12).contains(&ins.op) {
            let res = self.res_of(i).as_ref().and_then(|v| v.first()).copied();
            if matches!(res, Some(Res::Raw(slot, _)) if slot & crate::hlsl::bvh_node::SCENE != 0) {
                return Err("direct: s_buffer_load from a scene not ported".into());
            }
            return self.buffer_constants(ins, block, res);
        }
        let why = if special {
            "a heap, sampler-heap or code-table load"
        } else if chosen {
            "a chosen sampler"
        } else if fields {
            "a descriptor field read"
        } else if em.pointer_loads.contains_key(&i) {
            "a load through a buffer address"
        } else {
            "an unported scalar load"
        };
        Err(format!("direct: {} as {why} not ported", ins.mnemonic))
    }
}
