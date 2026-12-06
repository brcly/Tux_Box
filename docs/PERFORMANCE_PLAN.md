# In-world performance plan: ProjectScarlett

ProjectScarlett runs at 30 fps on the console, so the in-world target is 30 fps (33.3 ms frames). In TuxBox the world falls to about 0.1–0.2 fps from roughly 140–160 s after it loads, and it always has. This page tracks what has been measured, what is still a guess, and the work planned to reach the target. Update it as steps finish.

Fixes stay general. A change follows from what the title does (its memory, resources, root signatures and instructions), not from its name. See [Removing game-specific behavior](TITLE_INDEPENDENCE.md).

## Measured so far

All on an NVIDIA RTX 4070 Ti SUPER (16 GB) under GE-Proton. AMD runs are still missing.

| Finding | Evidence |
| --- | --- |
| The collapse is not caused by the diagnostics. | A clean provider with all tracing off collapses at the same time. |
| In the collapse, about 71% of the direct queue's GPU time was TuxBox copying placed textures: scatter 56%, regather 8%, gather 7%. Title command lists were 12%. | List-time sampler. Code: `device/placement/queue_use.rs`, `queue_copies.rs`. |
| The detile kernel wrote imported host pages at 0.2–1.8 GB/s. One thread per word, with the pages staged in video memory, reaches 14–16 GB/s. | `bench_scatter_parts`. Direct-queue scatter fell from 2,837 ms to about 270–370 ms per 5 s. The collapse remained. |
| Section-page write watches let 98% of gathers skip. | `TUXBOX_XMEM_SECTION_WATCH=1` run: the GPU was no longer saturated, and the collapse remained. |
| Placement CPU time is not the bottleneck. | Submit profile and timeline: gaps between work dominate. |
| Four title compute shaders now dominate GPU time, and their time per call grows during a run (one went from 74 ms to 446 ms per call). | Per-dispatch GPU timing. The shaders are CS_GeneratePrecisionVolume, CS_GatherRaymarchedLocalLightsClassified16, CS_ScreenProbes_TraceRays_RayBinning_BVH_Mixed_ShaderBinning_WithFar and CS_Gather_Classified_1. |
| Those shaders' loops run past 1,024 rounds. Capping loops at 1,024 made calls 5–12× faster, but the world still collapsed. | A loop-cap test run. A lower cap only hides the fault, so it is not a fix. |
| Ruled out for those shaders: dispatch size, contention with other queues, memory bandwidth and PCIe, host doubles, and unoptimised compiles. | `nvidia-smi` showed the SMs at 100% with memory at 0–1%. Dispatch sizes stay constant. |
| Some runs end in an NVIDIA Xid 13 MMU fault and device loss. It is a separate bug that depends on timing. | It does not occur with vkd3d breadcrumbs on, yet the collapse still does. Set aside until step 3. |

## What a faster implementation does differently

Another implementation that runs this title at 30+ fps was read for ideas only. It has no licence, so none of its code may be used. It differs from TuxBox in these ways:

- **GPU-written textures stay on the host.** The guest memory under such a texture keeps its old bytes. Only the few textures the CPU reads are copied out, into readback buffers the title is pointed at.
- **Textures are uploaded at title events.** A texture is uploaded when a view is created or changed and dropped when its memory is released. Nothing checks guest memory for texture changes before each batch.
- **Buffers have host copies.** Each copy is refreshed from the 64 KiB pages the title wrote, as TuxBox's watches do.
- **Its loop limit is looser: 2^20 rounds per loop.** Loops that count to a literal have no limit at all. It does not win by capping loops.
- **It is built for one title.** It patches the title's code and has per-shader rules. TuxBox will not do that, so only the general ideas carry over.

TuxBox does the opposite of the first two points. Every texture a batch may write is scattered back to guest memory, then gathered or regathered from it. Lazy publication (`device/placement/lazy.rs`) is meant to defer this until the CPU reads. It refuses any texture that shares bytes with an imported buffer or with another placed image, which looks like most render targets in this title. That is not yet measured; it is step 2.

## Plan

### Step 1: find the data behind the long loops (in progress)

- [x] Loop report, off unless `TUXBOX_LOOP_REPORT=1`. Every translated compute loop notes how many rounds it runs, and the runtime logs every 5 s the loops that reached 256 rounds or more. See `tuxbox_dxbc::loop_report`, the translator's `loop_report.rs` and the runtime's `device/loop_report.rs`.
- [x] First run with the report (2026-12-06). It ended at about +130 s of report time with the Xid 13 MMU fault and device loss (exit code 3). Program ids in the log are digests of that run's own request files.
  - **Long loops:** CS_GenerateShadowMasks_Checkerboard_NoHair, site 0, and CS_ShadowMaskPrunePrescalarizedLightMask, site 0. Hundreds of thousands of loop entries per 5 s reached 4,096–16,384 rounds, and some reached 32,768. The CS_Gather_Classified shaders stayed short, at about 256 rounds.
  - **How the CS_GenerateShadowMasks loop works:** it reads one header word from a 3D texture (`t85`, slice 0) that packs a 16-bit start and end slice. It then reads one word per slice from start to end, so its round count is `end − start`.
  - **Proven:** a 3D texture has at most 2,048 slices, so a range longer than that cannot be valid. The loops walk past the end of the texture, where every read returns 0.
  - **Unproven:** whether the bad header comes from bad data (a placement copy putting wrong bytes in `t85`) or from the translation. `t85` is declared `Texture3D<float4>` and its bits are read as `.x`; if the bound view has an integer format, D3D12 leaves that read undefined.
  - **Unproven:** whether the Xid 13 fault comes from these loops. Nested loops index other resources with offsets derived from the bad range, and root descriptors have no bounds checks.
  - **Report bug, fixed:** a reused readback buffer was decoded in full, including slots from an earlier batch, so some 5 s lines repeated old counts. The growth over time seen in this run is therefore not reliable. The same bug existed before the report: stale heap-write bitmaps could publish textures a batch never wrote. Only this batch's buffers are decoded now (`placement/heap_writes.rs`, `copied`).
- [x] Second run with the readback fix (2026-12-06). The collapse came on time, with 3–10 s frames from about 190 s. The run ended at 336 s with the Xid 13 fault again (exit code 5).
  - **The ranges are invalid from the first window in which the shader runs.** 18% of entries reached 1,024 rounds and 6% reached 8,192.
  - **They also grow:** about 30% of entries reached 1,024 rounds through the collapse, and up to 10,000 entries per 5 s reached 32,768.
  - **Only the two shadow-mask shaders' loops are ever long.**
- [x] Temporary tracing of 3D views. The title creates `R32_UINT` 3D textures from 8×8×40 to 80×45×192 and 320×180×13. None is deeper than 192 slices, so every loop over 2,048 rounds is reading past the texture.
- [x] Ruled out on NVIDIA: the float-typed read. Reading an `R32_UINT` 3D texture through `Texture3D<float4>` returned the stored bits exactly (0 of 256 words differed under vkd3d-proton). D3D12 leaves this undefined, so AMD may differ, and the translator's type vote is still worth fixing: a texel moved to a scalar register and used only by scalar integer instructions gets no vote and is declared `float4`.
- [x] Header probe (2026-12-06, temporary). The shader recorded its header reads into spare report words. The cache was copied to the probe build's fingerprint minus the probed shader, so only that shader compiled again.
  - **The bound texture:** `t85` is the `R32_UINT` 320×180×13 texture.
  - **Reads:** about 1.84 M per 5 s, and 10–12% have a range longer than 13 slices.
  - **The words are not slice ranges.** `0x54b75468` would be slices 21,608–21,687, and `0x21412505` has its end below its start.
  - **Later words, such as `0x01dc01ae`, are pairs of nearby integers** (430 and 476, 494 and 533, 553 and 594). As 16-bit floats they would be tiny subnormals. So the words are not depth bounds; they look like `[begin, end]` offsets or packed pairs of light indices. An early note here that called them 16-bit floats was wrong.
  - **The run ended with Xid 13 and exit code 5.** Across 8 windows, 1,546,400 of 14,745,600 header reads (10.5%) had a range longer than the texture.
- [x] Checked in the console code: the header load and the loop's load use the same descriptor (table offset `0xc0` of the same unchanged table pointer). The title walks slices `begin+1…end` of the same 13-slice texture, so on the console every range must fit in 13 slices. The translation reads the texture the title intended. The bytes in it are wrong.
- [ ] Find why slice 0 of the 320×180×13 `R32_UINT` texture holds the wrong words. Two explanations remain:
  1. **The 3D layout is wrong.** If the texture's contents pass through guest memory (scatter, gather or regather), a mismatch with the console's 3D tiling would mix slices, putting list words where slice 0's headers should be. The nearby integer pairs look like list entries.
  2. **Aliased memory.** The writer and the reader use different resources over the same bytes, and TuxBox keeps a separate image for each (see steps 2–3).

  Run 4 (2026-12-06, temporary trace of how the texture is filled; 435 s, closed by hand, no device loss):
  - The texture lives in imported queue-backed memory (layout 261, 4 KiB-swizzled volume) and is published at once because of a page-table overlap (`lazy::reason` = `PageTable`).
  - **Every read gathers it from guest memory. None was skipped as unchanged.** 18–69 gathers per 5 s; it was scattered back only 1–10 times per 5 s.
  - The 4 KiB volume decode gives exactly the texture's size (`0x3c0000`). The 2D decode would not. A wrong 3D decode is less likely, though it has not been checked against the console library.
  - **11.9% of header reads were bad** (3.94 M of 33.2 M), varying from 0 to 19% per window.
  - **The words look like pairs of 16-bit floats close to each other** (`0x2b63`/`0x29ee` ≈ 0.057/0.047, `0x5083`/`0x503e` ≈ 36.1/33.9). The words the probe called good mostly had `end ≤ start` with both halves in the same range, so they were not valid headers either. Per-tile min/max depth on a 320×180 tile grid would look like this. **Hypothesis:** slice 0 holds another resource's bytes over the same memory, and the header writer's output never reaches guest memory before the next gather.

  Run 5 (2026-12-06, temporary trace of what else writes this memory; 372 s, ended with the Xid 13 fault and exit code 5):
  - **The header writer is a UAV on the header texture itself** (all 13 slices). No alias view writes the headers.
  - **The GPU reads the texture from other host pages than its own address.** A queue page mapping puts it on one 3.75 MiB host run.
  - **Four other textures, at other addresses, are scattered over those same host pages:** a 1280×720 `R16G16_FLOAT` (`0x384000` bytes), a 640×360 `R32_UINT`, and two small `R16G16B16A16_FLOAT` textures. Each was scattered 3–10 times per 5 s, about once per frame, as often as the header itself. `R16G16_FLOAT` is the format the bad header words looked like.
  - **Why the header was gathered:** 1,147 times because the pages' write watch fired, which these scatters cause, and 129 times because nothing was held (after its own scatter). There were no CPU writes, page changes or recorded GPU writes.
  - **11.3% of header reads were bad** (3.11 M of 27.4 M).
  - **Still unproven:** that one of these scatters lands between the header's scatter and its reads. The console title may only reuse this memory at other times in the frame. TuxBox scatters every texture a batch may write, as whole images, so an image bound later can put stale bytes over the headers.

  Runs 6 and 7 (2026-12-06, ordered event log; run 7 ended with device loss, exit code 5):
  - **The watch bits on the header's pages were always "untracked"** (`[2]`). The run scripts do not set `TUXBOX_XMEM_SECTION_WATCH=1`, so these gathers say nothing about writes.
  - **Measured: the headers are overwritten within the batch that writes them.** In one direct-queue batch, the header texture is scattered first, then the 640×360 `R32_UINT` and the 1280×720 `R16G16_FLOAT` are scattered over the same host pages. Together they cover most of the header's bytes. The next batch scatters those textures again without the header. Every later gather of the header reads their bytes.
  - **Why it can happen:** a batch's scatter list holds the textures it writes plus every texture with a writable view in a bound heap (`candidates`, `placement.rs`). For queue-backed textures the scatter is recorded before the batch runs, so a candidate the title never wrote still goes back whole, with the bytes gathered at the batch's start. The alias check before it (`placement.rs`, "overlapping placed texture layouts") compares guest addresses only. These textures overlap through the queue mapping's host pages, so it never fires.
  - **Not yet known:** whether the title really wrote those textures in that batch, or whether they were only candidates.

  Runs 8 and 9 (2026-12-06; run 8 hit the Xid 13 fault 80 s after the texture appeared, so its window at 100 s never opened; run 9 used a window from 20 to 60 s, ran 487 s and was closed by hand):
  - **Measured:** in each batch that writes the headers, the header texture is in the batch's write list, and the four other textures are only heap `candidates`. Every one of those batches scatters all four candidates, whole, after the header, over the same host pages.
  - **The heap-write bitmap never reached publication for these batches** (no trace from `heap_writes::publish`), so it is not measured whether the title really wrote the candidates. If it had, the headers would be corrupt on the console as well.

  Candidate fixes:
  - **A.** Within a batch's scatter, record candidates before known writes, so bytes a batch is known to have written are not replaced by a candidate's copy of the batch's starting bytes. Small and general. Limit: if a candidate really was written over the same bytes, the known write wins whatever the title's order.
  - **B.** Skip a candidate's scatter on the GPU when its heap-write bit is clear, by gating the scatter kernel. This scatters only what was written, and it is the first part of step 3.

- [x] Fix A (2026-12-06, uncommitted): `copy_views` (`placement/queue_use.rs`) puts a batch's known writes after its candidates, and `Batch::new` takes which writers are known, in both `placement.rs` and the per-phase path (`handoffs.rs`). Until then, scatter order followed the textures' pointer order. Test: `known_writes_scatter_after_images_the_batch_only_may_write`, which failed before the change.
  - Run 10 hit Xid 13 at +52 s of report time, too early to judge.
  - **Run 11:** no bad header read in 16.45 M reads up to +127 s, when the reports stopped in the collapse. The longest loop anywhere reached 2^8–2^9 rounds, where the shadow-mask loops reached 2^14 before. Caveat: every word the probe kept was empty (`0` or `0xffffffff`), so it is not shown that real light lists reached the shader.
  - **The collapse is unchanged:** about 30 fps at 60–80 s, then 0.1–0.3 fps from 150 s, as in run 9.
  - **The Xid 13 fault is unchanged.** Run 10 hit it before any long loop or bad header, so the bad ranges are not its only cause.
  - **During the collapse the machine is mostly idle:** GPU 20% busy, the title's timed GPU work 2–8% of each second, CPU 88% idle, memory stalls about 1%. The title is waiting, not working.

- [x] Wait profile, runs 12–13 (2026-12-06, temporary span timers). In the collapse, the direct queue and the compute queues take turns holding the image lease (`Images::at_head`), and each turn lasts about 150–250 ms. The label holds chain across queues, so the title's main thread waits for the whole chain. What fills each turn is not yet measured.
- [ ] Fix B (2026-12-06, uncommitted, not yet run in game): gate each candidate's scatter on the GPU with its bit in the heap-write bitmap, so a candidate the batch never wrote is not scattered. Bit 0 means "unknown" and always scatters. The resident descriptor map now records which guest slot each resident slot holds (`IndexMap::guest_slot`), so the bit can be named. A candidate that can't be named is scattered as before. Tests: `a_resident_slot_names_the_guest_index_that_holds_it`, `a_candidate_is_gated_on_its_guest_slots_bit_in_each_list_that_indexes_its_heap`, and the GPU test `a_gated_scatter_writes_only_when_its_bit_or_the_unknown_bit_is_set`. The D3D12 suite passes on NVIDIA (681 passed, 8 ignored).
  - **Run 14** (fix B): the collapse is unchanged, with 0.1–0.2 fps from 160 s, as in run 13. In the collapse, the two queues' lease turns together still fill about 5 s of every 5 s, while placed-texture copies take only 0.4–1.6 s of it, so copies are not what fills a turn. Xid 13 at 220 s, exit code 3. The header texture's bytes are still in the candidate scatter list; whether the gate skips them happens on the GPU and was not measured.
  - **Run 15** (temporary GPU timestamps at the gate, before the scatter and at the end of each turn): until about 100 s only the direct queue takes the image lease. The compute queue first takes it at the collapse (0 turns per 20 s before, 60–150 after), so from then the two queues alternate. In the collapse, per 20 s:
    - direct queue turns ~9 s: from taking the lease to the GPU starting 4–7 s, the title's lists 2–5 s, the scatter 0.2–1.1 s;
    - compute queue turns ~7–15 s: from taking the lease to the GPU starting 5–9 s, the title's lists 2–6 s, the scatter ~0;
    - the worker sees the end at once (≤1 ms); recording the regathers takes 1.5–4.7 s on the CPU;
    - the compute queue spends 30–65 s per 20 s (summed over its batches) arriving at the gate, behind its earlier work and label waits.
    So about 60% of each turn passes before the title's lists start: regather recording, the regather copies, and the queue's wait. The run ended in Xid 13 at about 530 s (exit code 5). `TUXBOX_XMEM_SECTION_WATCH` was not set, so no regather could be skipped.
  - **Run 16** (as run 15, plus `TUXBOX_XMEM_SECTION_WATCH=1` and a temporary log of images both queues read under the lease):
    - The compute queue's first held batch came about 100 s after the first queue-backed batch, with the fps drop (6 fps in the 80–120 s window, 0.2–0.3 from 160 s). That batch read 235 images and wrote none. Each batch on either queue reads 235–293 images, so almost every image is shared, and the lease acts as one lock for both queues. 636 images were logged as read by both.
    - With the watch, the compute queue's turns shrank (2–6 s per 20 s, against 7–15 s in run 15) and its time before the GPU starts fell to 1–3.6 s. The direct queue's scatter grew to 1–3 s per 20 s. Recording regathers still took 2.3–6.2 s per 20 s of CPU, which is 15–25 ms on the critical path at each handoff.
    - The fps barely changed: 0.2–0.3 fps against 0.1–0.3 in run 15. Xid 13 at about 360 s, exit code 3.
  - What this shows: the collapse begins when compute batches start needing copies, so each label wait between the queues becomes a lease handoff with a gather, a regather or a scatter of hundreds of images, and the queues run one at a time. Trimming each handoff (fix B, the watch) helps little. Two directions remain: lease only the images a segment's commands use, or stop copying GPU-written images at all (step 3).
  - **Runs 17–18** (temporary tally of why each read image gathers): before the world loads, compute batches read no queue-backed images at all. With the world, they read the same 235+ images as the direct queue, so the change at ~100 s is the title starting async compute work, not a fault. Most compute gathers were images whose pages nothing changed, gathered only because `bindings_pending()` was true: any queued page remap anywhere turned off the skip for every image in the batch and in every regather (2,000–5,800 such gathers per 5 s on the compute queue, with "a later phase" never the reason). Runs ended in Xid 13 at 179–215 s.
- [x] Fix C (2026-12-06, uncommitted): a queued remap now stops the skip only for images over its pages. `PendingBindings::touches(range)` replaces the global check in `QueuedCopies::record`, for the first gather and for regathers. Test: `a_pending_remap_touches_only_ranges_over_its_page`. D3D12 suite: 682 passed, 8 ignored (NVIDIA).
  - **Run 19:** gathers for pending remaps fell from thousands to 0–20 per 5 s, and batches with nothing to copy now run without the lease. The fps still collapsed (1.0 fps at 140 s, 0.4 at 160 s), and Xid 13 ended the run at 220 s (exit code 5), so the collapse window was short.
  - **Run 20** (temporary timers around each step of `placement::submit`): in the collapse, `handoffs::plan` took 2.0–2.7 s of every 5 s (about 60 ms a submission), under the submission lock. Its page scan (`remapped::conflicts_in_batch`) builds a span for each 64 KiB page of every image in the batch, about 5.6 GiB of images, and sorts them. For a batch without phases the result was thrown away: both outcomes kept the whole-submission order. Over 4,096 batches logged "an ordered batch without phases".
- [x] Fix D (2026-12-06, uncommitted): `handoffs::order` decides whether a batch runs in phases, and skips the page scan when there are none. The alias report for such a batch is now made only for a direct copy conflict. Tests: `a_batch_without_phases_keeps_its_order_without_scanning_pages` (fails with the scan first, checked), `phases_run_only_for_a_conflict_they_can_order`. D3D12 suite: 684 passed, 8 ignored (NVIDIA).
  - **Run 21:** `handoffs::plan` fell from ~2.2 s to ~0.2 s per 5 s, and the whole placement from ~4 s to 1.4–2.5 s. The fps did not change: 0.3–0.7 from 140 s. Xid 13 at about 250 s (exit code 5). So the title is not waiting on placement CPU time.
  - **Runs 22–24:** `TUXBOX_LOG=stderr` output is not captured under Proton, so long log lines were split into pieces for these runs (temporary). In the collapse the presenting thread spends 350–1,400 ms per frame in placement over ~15 submissions, and GPU memory waits hold queues for 1.7–6.2 s per frame, the longest on the compute queue for one title label. `QueuedCopies::record` takes 15–22 ms a call: ~13 ms recording the gathers and scatters of the images that do copy, ~3 ms in `PendingBindings::touches` (it walks every pending remap for each image), ~1.6 ms in the XMem scan.
  - **Run 25** (temporary switch that ran every segment without the image lease; unsafe, removed afterwards): the collapse was unchanged (0.2–0.4 fps from 160 s) although no queue ever waited for the lease. **The lease is not the cause.** Even with no lease wait, the compute queue's GPU started ~89 ms after the worker opened its segment, of which ~20 ms is regather recording.
  - Ruled out as the cause of the collapse by measurement: scatter overwrites (fix A), candidate scatters (fix B), gather skips (fix C), placement CPU (fix D), the image lease (run 25).
  - Next: split the ~70 ms between the worker's signal and the GPU starting (regather copies on the worker's queue, vkd3d-proton's wait-before-signal handling of a CPU-signalled fence), and follow one long title label wait to the write that ends it.
  - **Run 26** (`TUXBOX_STACK_SAMPLE=1`): in the collapse the title threads' TuxBox time goes to `buffer_at` → `gpu_reservation` and VirtualQuery.
  - **Run 27** (temporary timer around `gpu_reservation`): XMem's reservation query took ~50 ms per 5 s before the collapse and 0.7–5.2 s per 5 s in it, at 12k–28k calls per window. Each call got slower; there were not more calls.
- [x] Fix E (2026-12-06, uncommitted): `TuxBoxQueryGpuReservation` asks Wine about the reservation without XMem's pool lock, then checks the record again (`reservations::verified`). Tests in `runtime/xmem/src/tests/reservations.rs`. Eight older XMem tests fail on this host with or without the change (watch and tracking tests).
  - **Run 28** (temporary timers for lock wait and system query): both still grow in the collapse. The system query rises from ~1 µs to 60–90 µs a call, and the lock wait reaches 5 s per 5 s in the last window, so other XMem work holds the lock. Stack samples: thread 0204 spent ~45% of the collapse in `page_mapping::submit` → `bind_published` → `reset_native_gpu_tiles` → `wait_for_queue`, and the other submitter ~45% waiting for the lock 0204 held.
  - **Run 29** (temporary timer in `reset_native_gpu_tiles`): 1,000–5,800 tile resets per 5 s, each with its own CPU wait for the initialization queue, 250–700 ms per 5 s in total. One publish reset each page buffer over the remapped pages separately.
- [x] Fix F (2026-12-06, uncommitted): `reset_native_gpu_tiles` takes every buffer's tiles, binds them all, then waits once. `bind_published` keeps each buffer locked until that wait, so readers never see tiles the GPU does not have yet. `refresh_cpu_pages` does the same. Test: `tile_resets_across_buffers_wait_for_the_queue_once` (3 waits without the change, checked). D3D12 suite: 685 passed, 8 ignored (NVIDIA).
  - **Run 30:** the reset wait and the lock wait behind it are gone from the samples, but the fps is unchanged: 2.3 at 140 s, 0.1–0.5 from 160 s. No Xid this run.
  - New reading of runs 28–30: until ~140 s the title submits 2 lists a frame and its GPU work is ~2% of the time with ~10 pipelines in use. At ~150 s that jumps to ~1,250 pipelines and ~25 submissions a frame. The "collapse" is the world starting to render. From then on frames take 2–5 s. Placement uses 0.8–1.5 s of that, the queues wait on title memory labels for 4–16 s per frame (summed over queues), and the title's GPU work is ~19% of the time. The submitting threads are mostly idle. Next: follow one long label wait to the write that ends it, and find what the title waits for between submissions.
- [ ] Trace where each long loop gets its bounds in the other slow shaders. Start with CS_GeneratePrecisionVolume, whose search loop reads its range from a depth-bin table at `t46`.
- [ ] Test whether the shaders read stale data. The hypothesis is that a regather copies guest memory over bytes the GPU has just written. Digest the resource after its writer runs and again before the slow dispatch. A difference with no CPU write between them proves it.

If the data is wrong, the fix belongs in placement, not in the shaders.

### Step 2: measure why textures cannot be deferred

- [ ] Run with `TUXBOX_LAZY_PUBLICATION=count` and record, for each GPU-written texture, why it was published at once: an overlapping imported buffer or an alias image.
- [ ] Measure how the shared bytes are used. Find whether anything reads them as the other resource after the GPU writes them. Examples are a buffer reading a render target's bytes, or a texture created over another texture's contents. Heaps shared only for memory reuse never do this.

### Step 3: keep GPU-written data on the GPU

Do this once step 2 shows that most overlaps are memory reuse only.

- [ ] A texture the GPU writes stays in video memory and becomes the current copy. Guest memory is updated only when something needs it:
  - A CPU read faults in, as lazy publication already does.
  - The GPU reads the same bytes as another resource. Publish only those cases, identified by what step 2 measures.
  - A CPU write marks the texture for upload through the write watch, as now.
- [ ] Keep the current behaviour behind a switch. Add a check mode that compares guest memory with the GPU copy at random points.
- [ ] Verify with the Lanes self-tests, the D3D12 regression controls and in-game runs on NVIDIA and AMD.

This should remove most of the scatter, gather and regather work and the title's waits on texture publication. It is the step most likely to reach the target.

### Step 4: remaining shader cost

- [ ] With correct data, measure the four compute shaders' time per call again. If one is still slow, compare its loop counts from the report with what its inputs say they should be.
- [ ] Measure shader compile time from a fresh cache, with and without the persistent DXC process. Prepare caches ahead of time if loading is still slow.

### Step 5: stability

- [ ] Run scripts must not set `TUXBOX_MEMORY_SCOPED=1`. It tells the launcher that a memory scope already exists, so the launcher skips its own limit. The game then shares a memory cgroup with the desktop, and out-of-memory kills can hit other programs.
- [ ] Return to the Xid 13 fault after step 3, which changes the timing it depends on.

## Working rules

- Change one thing per comparison run. Keep the caches, settings and play route the same.
- Every fix gets a test that fails without it.
- Shared code needs an AMD run as well as an NVIDIA one. Note which is missing.
- Say what is measured and what is a hypothesis. A hypothesis becomes a finding only after a test that could have disproved it.
