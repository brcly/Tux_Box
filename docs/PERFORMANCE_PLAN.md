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
| All title memory the GPU uses is host memory, imported with `OpenExistingHeapFromAddress1`: buffers, root views and the GPU page tiles. Only placed textures have video-memory images. A shader reaches host memory over PCIe: stores to it are 59× slower than to video memory, atomics 23–85×, and reads beyond the GPU's cache 6–24×. Reads that fit in the cache run at the same speed. | Temporary GPU test `temp_sysmem_bench` (2026-12-07), see step 3d. This weakens the "memory bandwidth and PCIe" row above: `nvidia-smi` saw little PCIe traffic, but atomics to host memory are slow at 2 GB/s of traffic. |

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

- [x] Fix A (2026-12-06): `copy_views` (`placement/queue_use.rs`) puts a batch's known writes after its candidates, and `Batch::new` takes which writers are known, in both `placement.rs` and the per-phase path (`handoffs.rs`). Until then, scatter order followed the textures' pointer order. Test: `known_writes_scatter_after_images_the_batch_only_may_write`, which failed before the change.
  - Run 10 hit Xid 13 at +52 s of report time, too early to judge.
  - **Run 11:** no bad header read in 16.45 M reads up to +127 s, when the reports stopped in the collapse. The longest loop anywhere reached 2^8–2^9 rounds, where the shadow-mask loops reached 2^14 before. Caveat: every word the probe kept was empty (`0` or `0xffffffff`), so it is not shown that real light lists reached the shader.
  - **The collapse is unchanged:** about 30 fps at 60–80 s, then 0.1–0.3 fps from 150 s, as in run 9.
  - **The Xid 13 fault is unchanged.** Run 10 hit it before any long loop or bad header, so the bad ranges are not its only cause.
  - **During the collapse the machine is mostly idle:** GPU 20% busy, the title's timed GPU work 2–8% of each second, CPU 88% idle, memory stalls about 1%. The title is waiting, not working.

- [x] Wait profile, runs 12–13 (2026-12-06, temporary span timers). In the collapse, the direct queue and the compute queues take turns holding the image lease (`Images::at_head`), and each turn lasts about 150–250 ms. The label holds chain across queues, so the title's main thread waits for the whole chain. What fills each turn is not yet measured.
- [ ] Fix B (2026-12-06, not yet run in game): gate each candidate's scatter on the GPU with its bit in the heap-write bitmap, so a candidate the batch never wrote is not scattered. Bit 0 means "unknown" and always scatters. The resident descriptor map now records which guest slot each resident slot holds (`IndexMap::guest_slot`), so the bit can be named. A candidate that can't be named is scattered as before. Tests: `a_resident_slot_names_the_guest_index_that_holds_it`, `a_candidate_is_gated_on_its_guest_slots_bit_in_each_list_that_indexes_its_heap`, and the GPU test `a_gated_scatter_writes_only_when_its_bit_or_the_unknown_bit_is_set`. The D3D12 suite passes on NVIDIA (681 passed, 8 ignored).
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
- [x] Fix C (2026-12-06): a queued remap now stops the skip only for images over its pages. `PendingBindings::touches(range)` replaces the global check in `QueuedCopies::record`, for the first gather and for regathers. Test: `a_pending_remap_touches_only_ranges_over_its_page`. D3D12 suite: 682 passed, 8 ignored (NVIDIA).
  - **Run 19:** gathers for pending remaps fell from thousands to 0–20 per 5 s, and batches with nothing to copy now run without the lease. The fps still collapsed (1.0 fps at 140 s, 0.4 at 160 s), and Xid 13 ended the run at 220 s (exit code 5), so the collapse window was short.
  - **Run 20** (temporary timers around each step of `placement::submit`): in the collapse, `handoffs::plan` took 2.0–2.7 s of every 5 s (about 60 ms a submission), under the submission lock. Its page scan (`remapped::conflicts_in_batch`) builds a span for each 64 KiB page of every image in the batch, about 5.6 GiB of images, and sorts them. For a batch without phases the result was thrown away: both outcomes kept the whole-submission order. Over 4,096 batches logged "an ordered batch without phases".
- [x] Fix D (2026-12-06): `handoffs::order` decides whether a batch runs in phases, and skips the page scan when there are none. The alias report for such a batch is now made only for a direct copy conflict. Tests: `a_batch_without_phases_keeps_its_order_without_scanning_pages` (fails with the scan first, checked), `phases_run_only_for_a_conflict_they_can_order`. D3D12 suite: 684 passed, 8 ignored (NVIDIA).
  - **Run 21:** `handoffs::plan` fell from ~2.2 s to ~0.2 s per 5 s, and the whole placement from ~4 s to 1.4–2.5 s. The fps did not change: 0.3–0.7 from 140 s. Xid 13 at about 250 s (exit code 5). So the title is not waiting on placement CPU time.
  - **Runs 22–24:** `TUXBOX_LOG=stderr` output is not captured under Proton, so long log lines were split into pieces for these runs (temporary). In the collapse the presenting thread spends 350–1,400 ms per frame in placement over ~15 submissions, and GPU memory waits hold queues for 1.7–6.2 s per frame, the longest on the compute queue for one title label. `QueuedCopies::record` takes 15–22 ms a call: ~13 ms recording the gathers and scatters of the images that do copy, ~3 ms in `PendingBindings::touches` (it walks every pending remap for each image), ~1.6 ms in the XMem scan.
  - **Run 25** (temporary switch that ran every segment without the image lease; unsafe, removed afterwards): the collapse was unchanged (0.2–0.4 fps from 160 s) although no queue ever waited for the lease. **The lease is not the cause.** Even with no lease wait, the compute queue's GPU started ~89 ms after the worker opened its segment, of which ~20 ms is regather recording.
  - Ruled out as the cause of the collapse by measurement: scatter overwrites (fix A), candidate scatters (fix B), gather skips (fix C), placement CPU (fix D), the image lease (run 25).
  - Next: split the ~70 ms between the worker's signal and the GPU starting (regather copies on the worker's queue, vkd3d-proton's wait-before-signal handling of a CPU-signalled fence), and follow one long title label wait to the write that ends it.
  - **Run 26** (`TUXBOX_STACK_SAMPLE=1`): in the collapse the title threads' TuxBox time goes to `buffer_at` → `gpu_reservation` and VirtualQuery.
  - **Run 27** (temporary timer around `gpu_reservation`): XMem's reservation query took ~50 ms per 5 s before the collapse and 0.7–5.2 s per 5 s in it, at 12k–28k calls per window. Each call got slower; there were not more calls.
- [x] Fix E (2026-12-06): `TuxBoxQueryGpuReservation` asks Wine about the reservation without XMem's pool lock, then checks the record again (`reservations::verified`). Tests in `runtime/xmem/src/tests/reservations.rs`. Eight older XMem tests fail on this host with or without the change (watch and tracking tests).
  - **Run 28** (temporary timers for lock wait and system query): both still grow in the collapse. The system query rises from ~1 µs to 60–90 µs a call, and the lock wait reaches 5 s per 5 s in the last window, so other XMem work holds the lock. Stack samples: thread 0204 spent ~45% of the collapse in `page_mapping::submit` → `bind_published` → `reset_native_gpu_tiles` → `wait_for_queue`, and the other submitter ~45% waiting for the lock 0204 held.
  - **Run 29** (temporary timer in `reset_native_gpu_tiles`): 1,000–5,800 tile resets per 5 s, each with its own CPU wait for the initialization queue, 250–700 ms per 5 s in total. One publish reset each page buffer over the remapped pages separately.
- [x] Fix F (2026-12-06): `reset_native_gpu_tiles` takes every buffer's tiles, binds them all, then waits once. `bind_published` keeps each buffer locked until that wait, so readers never see tiles the GPU does not have yet. `refresh_cpu_pages` does the same. Test: `tile_resets_across_buffers_wait_for_the_queue_once` (3 waits without the change, checked). D3D12 suite: 685 passed, 8 ignored (NVIDIA).
  - **Run 30:** the reset wait and the lock wait behind it are gone from the samples, but the fps is unchanged: 2.3 at 140 s, 0.1–0.5 from 160 s. No Xid this run.
  - New reading of runs 28–30: until ~140 s the title submits 2 lists a frame and its GPU work is ~2% of the time with ~10 pipelines in use. At ~150 s that jumps to ~1,250 pipelines and ~25 submissions a frame. The "collapse" is the world starting to render. From then on frames take 2–5 s. Placement uses 0.8–1.5 s of that, the queues wait on title memory labels for 4–16 s per frame (summed over queues), and the title's GPU work is ~19% of the time. The submitting threads are mostly idle. Next: follow one long label wait to the write that ends it, and find what the title waits for between submissions.
  - **Run 31** (timeline, `TUXBOX_TIMELINE`, temporary): about 25 hand-offs a frame. At each label wait the queue's copy worker opens a segment over ~2,900 images and closes it when the batch's GPU work is done. The direct queue's segments after a wait filled 40–77% of each in-world frame.
  - **Run 32** (event after the regather recording): regather recording has a median of 5 ms but a mean of 24 ms. The slowest quarter (36–190 ms) took 4.0 of the 5.8 s spent recording in 29 s. Each regather recorded every writer's mips and a scatter list that never runs, because the batch's scatter is the one recorded with its first gather (`queue_use.rs`, `copies[0].after`).
- [ ] Fix G (2026-12-06, needs a test): the regather records with no writers, so it only gathers what changed. Runs 33–34: per regather, recording fell from 3.4 to 0.6 ms on average, and regathers needing a GPU list fell from 14% to 1.6%. The fps did not change (0.1–0.7 from 140 s). Direct-queue segments after a wait still take 0.5–2.3 s per frame, now mostly between the queue reopening and its batch finishing on the GPU. Placement is 0.6–1.4 s per frame, and label holds up to 1.6 s per queue per frame. On screen, run 34 looked the best so far: the game did not freeze, and more textures appeared.
  - **Run 35** (GPU timestamps inside each segment, temporary): over 8 late frames (10 s) the direct queue was idle between segments 48% of the time, ran the title's lists 24%, scattered 18% (~7.8 ms a segment) and waited for the gate 9%. Of the idle time, placement was 1.6 s, label holds 0.3 s, and 2.9 s was the title not submitting. Placement took 40–290 ms even for batches with no textures. Over 5.6 s, placement CPU was 3.1 s: plan 483 ms (~1,070 images considered per batch), the ledger report 453 ms (one call; logging only), publication 454 ms, gather 194, scan 141, digest 135, resolve 118, flush 112, readback 73.
  - **Run 36** (clean: fix G only, no logging or tracing, frame log only): loading holds the title's own 33.3 ms. Once the world renders (16–28 submissions a frame) frames take 1–4 s, with 0.5–1.2 s of placement per frame, the same as the traced runs. The diagnostics do not explain the slowness. Xid 13 at the end of the run.
  - **Runs 44–45** (temporary switches: no scatter or regather, no publication, gather each image once): the in-world median is still 862 ms a frame, with 362 ms of placement. Removing every texture copy does not reach the target on its own.
  - **Run 49** (clean, `nvidia-smi dmon`): in the world the SMs are busy 60–100% while video memory bandwidth stays at 0–7% and PCIe carries 9–18 GB/s each way. **Run 50** (the same switches as run 44): PCIe falls to 0.1–1.5 GB/s. The PCIe traffic is TuxBox's texture copies to and from guest pages, not the title's shaders.
  - **Run 51** (run 44's switches plus stack samples): the title's five recording threads wait ~77% of the time. Of their recording time ~85% was `VirtualQuery`, called by `root_view_address` (`committed_run` walking regions that the section watch splits) for each root SRV or UAV, before it looked for an import that already covers the address. Placement at submit was ~14–18 ms a batch: `remapped::conflicts_in_batch`, lock waits between submitters, and the ledger report (logging only).
- [x] Fix H (2026-12-06): `root_view_import` reuses a live buffer over the whole root-view reach before the walk. Test: `a_root_view_inside_a_live_import_skips_the_committed_memory_walk` (fails without the change, checked). D3D12 suite: 687 passed, 8 ignored (NVIDIA).
  - **Run 52** (clean, with fix H): in-world median 1,249 ms against 1,172 ms in run 36, so no change. Recording is not on the frame's critical path. Xid 31 (MMU fault) ended the run at 184 s.
  - **Run 53** (temporary region timers in `placement::submit`, `temp_timers.rs`): in the world, per batch, execute ~8 ms, backing and refresh ~5 ms, plan ~4.5 ms, the submission lock ~3 ms, gather ~1.5 ms.
  - **Runs 55–61:** plan was `remapped::conflicts_in_batch`. Most in-world calls are unstable (bindings pending), so the page-span cache (fix I) rarely applies. ~90% of the time was `ShaderBuffers::resolved`: a batch's heaps hold ~180,000 buffer views (~100,000 distinct uses), collected into a set at every batch (~80 ms a call). The title rewrites buffer views between batches, so a cache keyed on a generation never hit (run 58).
- [x] Fix I (2026-12-07): `remapped::SpanCache` keeps each texture's host ranges while XMem's mapping state, the page buffers' tiles and the installed overrides stay the same. Test: `a_texture_resolves_its_host_ranges_again_only_when_its_key_moves_on`.
- [x] Fix J (2026-12-07): `DescriptorMap::noting` keeps each heap's buffer uses as counts, updated as views are stored, copied and cleared (`descriptors/noted.rs`). A batch takes a shared reference (`Reach`), and the CBV tables walk only what lies outside the heaps. Tests: `a_heap_keeps_what_its_views_reach_as_they_change`, `noted_values_are_visited_without_walking_the_heap_and_follow_every_change`. D3D12 suite: 690 passed (`charges::a_charge_counts_until_it_drops` failed once with an add overflow and passed on rerun).
  - That failure's cause, found 2026-12-08 with a temporary trace: `charges::committed` charges the size `GetResourceAllocationInfo` gives for a title committed resource's description, and for six resources made during each suite run that is `UINT64_MAX`, the call's error value. `main` makes the same six. While one is alive the video total wraps, and the test's sum overflows if it runs then. Not fixed yet.
  - **Run 62:** `resolved` fell from ~80 ms to ~0.1 ms a call and plan from 400–1,000 to 57–150 ms per 5 s. The in-world median stayed at ~1.2 s a frame. The slow-frame log shows the presenting thread spending 280–480 ms of each frame in placement.
  - **Run 63:** execute is `QueuedCopies::record` (~5 ms a batch); the host submit is ~0.15 ms. Each batch records the scatter of every texture it may write (~300), every mip.
  - **Run 64** (temporary switches: no scatter recorded or run, no publication): record ~2.5 ms a batch, placement 231 ms a frame, in-world median **713 ms** (p10 292). Even without copy-back or publication, the per-batch gather check, backing and refresh, and submission lock remain, and ~480 ms a frame is outside placement.
  - **Runs 65–70** (temporary queue-state sampler, `temp_states.rs`): queues are mostly idle or held on GPU-written labels. The longest holds wait on a writer list the title has recorded but not yet submitted, or on the writer queue's scatter or image lease. The sampler counted only submit and present as "title in TuxBox", so its "no title thread in TuxBox" share (50–90%) was wrong: see run 72.
  - **Runs 71–76** (stack samples, then path counters): the title's recording threads spend much of their time in TuxBox view creation. Per 5 s in the world, `address_srv` took 20–34k calls and 5.6–6.3 s of thread time, and `root_view_address` 4–10k calls and 2–8 s. Root views at GPU-reservation addresses asked Wine `VirtualQuery` two or three times each. Wine finds a region's size by scanning page flags to the end of the region: run 73 timed the same query at **114 µs** at an address in a ≥4 GiB reservation against 0.8 µs at its last page.
- [x] Fix K (2026-12-07): `committed_region` answers "not committed" for an unmapped page of an XMem GPU reservation from XMem's records (`unmapped_gpu_page`), without asking Wine. Used by `buffer_at` and `committed_run`. Test: `an_unmapped_page_of_a_graphics_reservation_is_not_committed_without_asking_the_system` (fails without the change, checked).
  - **Run 74:** `root_view_address` fell from 952 to 46 µs a call and the `buffer_at` commit check from 153 to 6 µs, about 65 s less title-thread time per run. The in-world frame time did not change (~1.4 s median in both runs).
  - **Runs 75–76:** what is left of `address_srv` (~270–360 µs a call) is `mapped_texture` for address-only texture SRVs. The title makes ~44k distinct placed textures in ~2 minutes; only 119 repeated an earlier address and description, so this is not churn. Each new texture in a GPU reservation costs ~1.8 ms for its page buffer: `CreateReservedResource` 0.9 ms, the per-page `gpu_tile` lookup 0.64 ms, and binding plus a CPU wait on the init queue 0.4 ms (0.8 ms when it waits). The native image adds ~0.5–0.75 ms. All of it runs under the page-mapping state lock and the texture-remap lock. Title thread 0208 spends 32% of world time in `address_srv` and 0204 13%; the submitting thread spends 5% in submit.
  - **Run 77** (stack samples with three title frames): the title gives TuxBox no event to signal; no fence completion event and no flip signal. Its blocked threads were inside TuxBox, on locks. The submitting thread spent ~44% waiting for the page-mapping state lock in `queue_copies::unchanged` (`PendingBindings::touches`, asked for each of hundreds of images per batch). Title threads hold that lock ~1.8 ms while making each new texture's page buffer. Thread 0204 waited ~43% on the texture-remap lock in `mapped_texture`.
- [x] Fix L (2026-12-07): the pages of queued remaps are kept behind a lock of their own (`page_mapping/pending.rs`), so `PendingBindings` never takes the state's lock. Test: `a_batch_asks_about_queued_remaps_without_waiting_for_the_mapping_state` (fails without the change, checked). D3D12 suite: 692 passed, 8 ignored (NVIDIA).
  - **Run 78:** the submitting thread's lock waits fell from ~44% to ~3.5%, and "every queue idle" from up to 92% to ~2%. The in-world median stayed at ~1.86 s (noisy traced runs). The title threads now wait in the title's own job system: `0x56a0d` is a counted semaphore wait, `0x3a158bf` polls a job handle with `Sleep(1)`, and `0x1e951bb` is a timer loop. Its job workers are idle 80% or more.
  - The critical path is now on the queues. The direct queue spends 40–50% of its time in texture scatter and 22–28% opening the image lease, with title batches at 3–4%. Compute queues spend 30–50% opening the image lease and 35–66% held on labels. The holds wait mostly on a writer queue in scatter: 2.5–4.5 s per 5 s. Next: step 3 (keep GPU-written data on the GPU, so a batch stops scattering every texture it may write) and the image lease.
  - What 30 fps needs: with ~25 submissions a frame, ~1.3 ms per hand-off in total. Today each costs ~30–45 ms of placement plus a copy segment. Per-batch work must stop scaling with the ~1,000 images bound to every batch: plan, gather and scan only what changed since the last batch (step 3 and an incremental placement).
- [ ] Trace where each long loop gets its bounds in the other slow shaders. Start with CS_GeneratePrecisionVolume, whose search loop reads its range from a depth-bin table at `t46`.
- [ ] Test whether the shaders read stale data. The hypothesis is that a regather copies guest memory over bytes the GPU has just written. Digest the resource after its writer runs and again before the slow dispatch. A difference with no CPU write between them proves it.

If the data is wrong, the fix belongs in placement, not in the shaders.

### Step 2: measure why textures cannot be deferred

- [ ] Run with `TUXBOX_LAZY_PUBLICATION=count` and record, for each GPU-written texture, why it was published at once: an overlapping imported buffer or an alias image.
- [ ] Measure how the shared bytes are used. Find whether anything reads them as the other resource after the GPU writes them. Examples are a buffer reading a render target's bytes, or a texture created over another texture's contents. Heaps shared only for memory reuse never do this.

- [x] Runs 79–80 (2026-12-07, temporary `temp_stale.rs`): what would read a queue-backed texture's pages if its scatter were deferred. Stale pages were tracked by physical host page, so a remap to another address counts. In run 79's ~100 s of world there were 4,529 writes (839 known, 3,690 candidates). 17,448 later reads were by the same texture (its own gather), and 1,004 were by another image over the same physical pages; every one of those was at another address, after a page-table remap, and none at the same address. Buffer SRVs, UAVs, root views and command buffers read stale pages **0** times. Run 80 (cut short by Xid 13 at 161 s) gave the same proportions. Every written texture it classified (235) was on shared-section pages, all held. CPU reads were not measured.
- [x] Run 81 (2026-12-07): new XMem export `TuxBoxHasCpuView` (apertures now record `cpu_access` for mappable reservations; test `memory_is_cpu_visible_when_any_address_showing_it_is_mappable`, checked to fail with the old `is_cpu`). Every written queue-backed texture it classified (235 of 235) has a CPU-reachable view, so "keep the scatter where the CPU can see the pages" would defer nothing. The run otherwise repeated runs 79–80: other images read 22% of writes (5,242 of 23,392), all after a remap; own gathers 99,752; buffers 0. Deferral therefore needs CPU protection: while a texture's pages are stale, its CPU views are inaccessible, and the first touch publishes it. The XMem suite has 8 failures that predate this change (private spans and tracking; 54 passed, 8 failed without it).
- [x] Run 82 (2026-12-07, temporary `xmem/src/physical_pages/temp_read_guard.rs`, `TUXBOX_TEMP_READ_GUARD=1`): while a written texture would be stale, every CPU-reachable view of its pages was made inaccessible, with today's scatter still on. 10,000–29,000 pages were guarded per 5 s across the 235 written textures; none of their views was held for a host import. A guard lasted until another image read the pages (4,280 times in ~100 s of world, so seconds at a time). CPU touches: **0** (title 0, d3d12_xs 0, other 0). The CPU does not read these pages while they would be stale, so CPU protection would cost only the protection changes.

### Step 3: keep GPU-written data on the GPU

Do this once step 2 shows that most overlaps are memory reuse only.

- [ ] A texture the GPU writes stays in video memory and becomes the current copy. Guest memory is updated only when something needs it:
  - A CPU read faults in, as lazy publication already does.
  - The GPU reads the same bytes as another resource. Publish only those cases, identified by what step 2 measures.
  - A CPU write marks the texture for upload through the write watch, as now.
- [x] Built (2026-12-07) for queue-backed textures, behind `TUXBOX_DEFER_SCATTER=1` (off by default, so today's behaviour stays):
  - `device/placement/ahead.rs` keeps each written texture as the owner of the host pages under it, and the texture skips its own gather while it is their current copy.
  - `QueuedCopies::record` stops recording its scatter. The scatter is recorded on demand as a publication list before the gathers, in write order:
    - when a batch reads another image over the pages, or the texture after its pages changed;
    - when an import overlaps it;
    - when nothing else holds it;
    - before a page-table update over its addresses (`publish_before_remap`, on the updating queue).
  - Phased batches still scatter as before.
  - Tests:
    - six registry tests in `tests/device/placement/ahead.rs`;
    - `a_deferred_writer_keeps_its_image_and_publishes_only_when_asked` for the per-image decision (`moves`).
    - These cover new code, so they could not fail before it.
  - D3D12 suite: 699 passed, 8 ignored (NVIDIA).
- [x] Check mode, `TUXBOX_DEFER_SCATTER=check`:
  - XMem guards the CPU views of an owner's pages: new `physical_pages/cpu_guard.rs`, with exports `TuxBoxGuardCpuViews`, `TuxBoxUnguardCpuViews` and `TuxBoxCpuGuardCounts`. It replaces the temporary read guard. Test: `every_cpu_view_of_a_stale_page_is_guarded_until_one_is_touched`.
  - Every 5 s the log reports touches, owners published after their pages moved, and publications by reason.
  - A touch is counted, not fixed: a fault handler cannot wait for the GPU. The guards run only in check mode, because runs 79–82 measured no CPU touches.
- [x] Runs 83–86 (2026-12-07, NVIDIA):
  - **Guard and check counts:**
    - 0 CPU touches, with up to 31,660 tokens guarded per 5 s.
    - 0 owners published after their pages moved.
    - Publications: 150–190 a second, all for reads. Remaps, imports and orphans: 0.
    - The guard covered nothing until it also took each texture's own address range: the GPU host pages are not XMem views (run 83).
  - **Queues, summed over whole runs (run 86 against run 78):**
    - The direct queue's texture scatter went from ~16% of its time to none.
    - The compute queues' image lease fell from ~25% to ~5%.
    - All queues are now idle 64–85%.
  - **Frames:** in-world medians were 1.31, 1.62, 1.73 and 1.37 s, on only 4–19 world frames each, against 1.77–1.86 s before. The gain is too small and too noisy to claim. The critical path has left the GPU queues.
  - **Xid 13:** all four runs ended in it (exit 3 or killed at 230 s), against 5 of the 8 runs before deferral. Orphan publication, the first suspect, is ruled out (0 in run 86). Not resolved.
- [ ] Find the new critical path: placement CPU time per batch (median 390–630 ms a frame) and the title's waits.
- [ ] Verify with the Lanes self-tests, the D3D12 regression controls, and an AMD run.

This should remove most of the scatter, gather and regather work and the title's waits on texture publication. It is the step most likely to reach the target.

- [x] Xid 13 cause found (runs 113–118, 2026-12-07). A root view in a GPU-only reservation was given the shared 4 MiB window buffer even at the window's end. In run 118 one had `0x41f0` bytes behind it, and the shader read `0x51f0` past it, into an unrelated freed texture's pages. Ruled out: the 3 s descriptor retire grace (0 early frees in 4 M). Fix: `view_window` (`device/heap/gpu_tiles.rs`) makes each shared read-only window reach a whole window past the view. Test `a_view_window_maps_a_window_past_the_view` fails on the old logic with the measured `0x41f0`. Runs 123–125: frame medians 1.41–1.53 s, no addressed faults, but run 124 still lost the device with no address reported. A few root views still bind single-view buffers with under 64 KiB behind them.

### Step 3b: host resources are the current copy of every texture

Decided 2026-12-07: TuxBox's memory model may change, but the title is never hooked or patched. Everything below lives in the APIs TuxBox already implements (D3D12.X calls, XMem page mapping, write watches).

Today every placed texture lives twice, in guest pages and in a host image, and the two are kept equal around every batch and label wait. That is where the in-world frame goes (placement CPU 400–600 ms, label waits around 1.6 s, and the Xid). It is also the likely cause of the corrupted textures (not yet measured). The new model:

- [x] Frame split, runs 123–126 (2026-12-07, frame log, state sampler, `TUXBOX_STACK_SAMPLE=1`). Per ~1.45 s world frame: 31 submits take ~500 ms of the presenting thread (placement ~435 ms); GPU queues sit on title labels ~1.6 s (summed); 34% of the time no title thread is in TuxBox's submit path and every queue is idle. No title thread is CPU-bound: they wait on each other, and the threads that make views wait inside TuxBox. Over run 126 (230 s) `address_srv` took **166 s** of title-thread time in 520k calls: making placed textures for views (`mapped_texture` → `register_texture` 72 s, a reserved page buffer per texture 66 s at 1.3 ms each, tile binds and queue waits 47 s, the remap lock 24 s). About 50k textures were made and 22k dropped, at 18.8k distinct addresses: streaming, not the same textures made again. Making a texture is the critical path.
- [ ] Make a placed texture without a reserved page buffer, tile binds or a queue wait on the title's thread: an image cut from a long-lived heap, filled from guest memory by one queued upload.
  - Measured (run 197, 2026-12-07): when the 8,192nd placed texture had its first GPU use, 50,963 had been made. The log reports at powers of two and the next report (16,384) never came, so by the end of the run, with 55,557 made, between 8,192 and 16,383 had been used: 70–85% were never read by the GPU. The run made 60,143 page buffers. So most of the page buffers, tile binds and waits on the title's thread serve textures the GPU never reads. Making a page buffer at a texture's first GPU use, or sharing one (texture windows), avoids most of that work. With windows on, run 200 made 2,349 page buffers in 165 s (run 197: 60,143 in 315 s).
- [ ] Check whether the corrupted textures are stale copies: compare a host image with its guest pages when it is sampled.
- [ ] A host image is the current copy. Guest pages under it are brought up to date only when the CPU touches them (the step 3 guards, on for every texture).
- [ ] Upload on events, not checks: a texture is filled from guest memory when it is placed, when a write watch sees the CPU write its pages, or when its pages are remapped. No gather or regather is checked per batch or per label wait.
- [ ] A remap that moves written pages from one texture to another copies image to image on the GPU, without a round trip through guest pages.
- [ ] Remove the per-batch work that only keeps the two copies equal (conflict scans, phases, the image lease) once nothing depends on it.
- [ ] Verify with the Lanes self-tests, the D3D12 regression controls, and an AMD run.

### Step 3c: host copies are the truth for GPU-written data

Decided 2026-12-07. This replaces the per-batch synchronisation in step 3b with one rule.

**Why.** Measured on NVIDIA with deferred scatter on and texture windows off:

- A world frame takes 1.2–1.5 s:
  - submit 450–550 ms, of which placement 350–500 ms;
  - label holds of 0.9–2.0 s per frame, summed over queues and overlapping.
- With copy-back and publication off (run 64), a frame took 712 ms.
- With every texture copy off (runs 44 and 50), a frame took 740–900 ms. The SMs were 60–100% busy and PCIe idle, and the slow title compute shaders remained.
- Descriptor work is off the critical path: fix K saved 65 s of title-thread time and the frame time did not change.

So about half of each frame keeps guest memory and host images equal around every batch, across ~1,000 images and ~25 batches. The other half is title shaders that slow down over a run. Whether those shaders read stale data is still a hypothesis (step 1, last item).

The layer described above treats the host as the current copy. TuxBox treats guest memory as the truth and checks it every batch. Runs 79–86 measured 0 CPU touches of pages the GPU had written and not yet copied back. Buffers read those pages 0 times. Every read by another image came after a page-table remap.

**The rule.** A placed texture the GPU writes is the current copy of its bytes. Its guest pages stay as they were until something proves it reads them there:

1. **A CPU touch.** XMem guards the CPU views of the pages, as check mode does today, for every owner and not only in check mode. The fault publishes the texture before the access resumes, as `lazy::handler` does for CPU-backed textures. Today a touch is only counted.
2. **Another image over the same physical pages.** For queue-backed textures `ahead::plan` already publishes on such a read. CPU-backed textures need the same test.
3. **A buffer view a batch binds over the pages**, rather than any import that merely covers them. Today `lazy::choose` refuses to defer a texture for an overlapping import alone (`Reason::Import`).

A host image is refreshed from guest pages only after an event: the write watch sees a CPU write, its pages are remapped, or a publication lands on them. Nothing is compared or digested per batch to find out.

**What stays out of scope.** The title is not hooked or patched. Texture windows (one page buffer shared by nearby textures, `TUXBOX_TEXTURE_WINDOWS`) stay parked and off by default. With windows on, the GPU faulted in runs 149–155. TuxBox's own descriptor tracking ruled out stale descriptors that TuxBox wrote, and vkd3d-proton's descriptor QA build could not run the title. The cause is not found.

**Order.** Each step gets a test that fails without it, and a run compared with run 165, which uses the same build without the step.

- [x] Runs 165–168: baselines, with a clean provider (temporary tracing removed), `TUXBOX_DEFER_SCATTER=1` and the section watch on.
  - **Run 165:** ended in Xid 13 (exit 5) 11 s into the world, after only 9 world frames: median 1.38 s, placement 462 ms, label holds 1.95 s per frame.
  - **Runs 166–168:** submit profile on; run 168 also had stack samples. All three ran the full 230 s with no Xid. Medians were 1.18, 1.62 and 1.21 s (44–54 world frames), with placement 362–456 ms per frame.
  - **Where placement goes:** two new profile steps time `handoffs::plan` ("order") and `copies.execute` ("copies", which includes the host submit). Over a ~7 s world window placement totals ~2 s:
    - copies 0.95–1.12 s, for ~3,000 queue-backed images per batch;
    - order 55–180 ms;
    - collecting views 150–185 ms;
    - the XMem scan 160–170 ms.
  - **CPU-backed publication** on the worker took ~250–350 ms per window for 470–790 MiB.
  - **Stack samples inside `placement::submit` (run 168):**
    - 35 of 80 units waited for the submission lock, so behind the other queue's placement;
    - 20 were `ahead::plan` checking every owner against every live import (`gpu_writes::any_import_overlaps`), every batch;
    - 11 were `Map` in `Transfer::back`.
- [ ] Imports checked on events (2026-12-07): an owner is checked against the imports when it is written (`Ahead::mark`). Each plan checks only the imports noted since the last plan (`gpu_writes::imports_since`). Tests: `imports_are_checked_when_an_owner_is_written_and_when_new_ones_appear`, `only_live_imports_noted_since_a_count_are_given_again`. They use the new interfaces, so they do not build without the change. D3D12 suite: 708 passed, 8 ignored (NVIDIA).
  - **Run 169:** copies fell from 8.1–9.4 to 7.5 ms per world batch, and order from 0.8–1.0 to 0.63 ms. The frame median (1.50 s) lies within the spread of runs 166–168 (1.18–1.62 s). Frame times vary too much between runs to show a change this small.
- [x] Runs 170–173: profile steps inside copies (`copies-plan`, `copies-record`, `copies-guest`, then `record-fresh` and `record-moves`).
  - **Per world batch (run 172, ~2,400 queue-backed images):**
    - copies 6.8 ms: record 5.8 ms (fresh 2.7, moves 0.08, the rest the recording itself), plan 0.7, guest lists 0.2;
    - views 1.6 ms, XMem scan 1.4 ms, order 0.8 ms.
    - XMem is scanned twice a batch, in the refresh and again in `record`.
  - **Placement totals ~330 ms of a ~1.3–1.5 s frame.** Removing all of it would still leave frames over 1 s.
  - **GPU (run 173, `TUXBOX_GPU_TIMING=1`):** the title's timed GPU work is 376 ms per second, so ~0.5 s of each frame; the GPU is not the limit. The longest pipelines are compute: `715c944b` 47 ms a call, once a frame; `1a676439` 19 ms; others 4–13 ms.
  - **Threads (run 168 stack samples, 12 world windows):**
    - The presenting thread (020c) waits in title code 92% of the time and is in placement 8%.
    - Title thread 0208 spends 52% in `address_srv` (making placed textures for views) and 42% waiting. 0204 spends 19% in it.
    - The recording threads wait ~97%.
    - So the frame waits on the title's own work, and the one busy title thread spends half its time making textures in TuxBox. This agrees with run 126.
  - **Xid 13** ended runs 165, 170 and 173 (3 of 9 runs since the cleanup). Run 171 never reached the world: the scripted button presses missed a prompt.
- [x] **Texture creation is on the frame's critical path** (runs 174–176, temporary spin, removed). A 2 ms spin per `mapped_texture` call, outside every lock, slowed loading so much that runs 174–175 never reached the world. Started only once the world was up (run 176), it cut the world rate from 0.58–0.75 fps (runs 166–173, counted from 20 s after the world appears) to **0.37 fps**. The title made ~280 calls a second there, so ~0.56 s of spin per second, and frame time roughly doubled. On the console a view of an address is a descriptor write. TuxBox makes a reserved image and a reserved page buffer, binds the buffer's tiles and waits on the CPU for the bind, all while holding the submission lock (`lock_texture_remaps`).
- [ ] Page buffer binds without a CPU wait (runs 177–178, reverted; patch kept outside the repo). Guest queues and regathers waited on the GPU instead; the tests failed without the change. Sampled `address_srv` time fell from 637 to 411 and the bind wait from 89 to 20, but the world rate did not change (0.58 fps). **Both runs ended in Xid 13** (9 s and 82 s into the world), against about 1 in 3 runs before. Like texture windows, a change to page-buffer timing seems to bring the fault on more often. So the fault comes next, before more work on page buffers.
- [ ] **Xid 13: what the GPU reads after it is freed** (runs 179–190, temporary tracing: QPC-stamped creation and destruction of reserved images and page buffers, matched to vkd3d's address log, which uses the same clock). Two kinds, both still open:
  - **A destroyed placed image read by title draws** (runs 179–183). Runs 182 and 183 each matched the faulting VA to one placed texture's reserved image: created and destroyed at vkd3d's bind and unbind times to within 0.3 ms. Each was destroyed 4.8 s and 12.2 s before the fault, and the title had made another texture at the same address. At the destruction no descriptor slot tracked by `placements.views` named either `Texture` sharing the image, and `imported_views` holds placed textures strongly. So whatever still names the image is outside the slot tracking, or is a recorded list. A 30 s retire grace gave two clean runs (184, 185), but run 186 with the usual 3 s was clean as well, so that proves nothing. Lead, unproven: a paged table materialised shorter than the range a shader indexes, which then reads stale bytes left in neighbouring free slots.
  - **A TuxBox texture gather reading a live page buffer** (run 188). The read hit a 2.75 MB reserved buffer 0x4c000 bytes in; vkd3d said the VA was mapped. The four unfinished commands were gathers (`detile`), recorded before the texture drops logged at the fault, so this is in-flight GPU work. The page buffer relies on tier 2 for reads of unbound tiles, so a tile still bound to released memory fits better than an unbound one. Unproven. Run 189 faulted the same way, but vkd3d reported no address. Run 190 named each gather (page buffer, guest VA, runs) in the fault trace and ran clean, 59 world frames at a median of 1,766 ms, so no gather has been named at a fault yet.
  - Run 195 on (2026-12-07): temporary ring trace (`temp_life.rs`, `TUXBOX_TEMP_LIFE=1` with `TUXBOX_TEMP_RING`). Every tile bind (queue, resource, tiles, heap, heap tile) and the making and dropping of import heaps and watched buffers (with GPU address) go into a ring of the last 2^20 events on the QPC clock. The ring is written to a file at device loss, so a faulting page-buffer address can be followed to its tile, the heap that tile was last bound to, and whether that heap was already gone. Analysis: `ringcheck.py` (outside the repo). What reading the code did not settle: binds run on the title's queue (`bind_live`) or on TuxBox's init queue (`initialize_gpu_tiles`, `reset_native_gpu_tiles`), and each releases old tiles only after its own queue's fence. Run 188's fault was one 4 KiB page, `ReadInvalid`, inside a tile vkd3d called mapped.
  - Runs 195–198 with the ring: 195–197 ran 300 s each with no fault (0.43–0.52 fps in the world). Run 198 (600 s) did not fault but froze at 240 s: a batch was refused ("remapped texture … needs queue-ordered upload", `page_remap::can_stage`), and the queue dropped its later batches. Run 166 froze the same way. That is a separate bug: a CPU-backed remapped texture read by a batch that holds on a title label.
  - Waiting for a random fault took too many launches. From run 200 on, two temporary checks (`temp_life.rs`) log each occurrence of the condition behind each kind, fault or not. Check A: a table handed to a command list holds a view of a released watched resource, split by whether the slot is one the program is known to read. Check B: an import heap is released while a live watched resource still has a tile bound to it, and how soon after a tile left the heap.
  - Run 200 (texture windows on, checks A and B): kind A, 165 s in. The GPU read a placed image (64x1024 BC1, 5 mips, 1 tile, guest `0xd90690000`) 5.96 s after it was destroyed, in the page at offset 0xb000, where its smallest mips lie. The draws in flight were 56 title mesh draws of one list, recorded from #125572 to #126169. The image was dropped at #125760, so the list was recorded across the drop and submitted after it. Neither check fired: in about 13,800 releases no watched resource had a view naming it, no table held a released view, and no heap went with tiles bound. vkd3d's address log had no earlier occupant of the image's VA range, and no watched buffer had covered it. So nothing the checks track named the image when it went. Their blind spots: they watched only resources TuxBox makes, and recorded UAVs as naming nothing.
  - Run 201 adds check C. Every resource a view names is watched from its first view, the title's included, and UAVs record their resource. A table is flagged when a slot the program reads was never written. Root views go to a second ring (guest address, host address, bytes behind it) for matching against a fault address.
  - Run 201 (2026-12-08, checks A–C): kind A again (kernel Xid 13, SM warp exception, MMU fault), and no check fired. The GPU read a reserved image (256x256 BC1, 7 mips, 1 tile, guest `0xeaa2d4000`) at offset 0x9000, `ReadInvalid`, about 10 s after TuxBox dropped it. Its making and dropping match vkd3d's bind and sparse unbind to within 0.1 ms. The 103 unfinished commands (of 122,194) were title mesh draws in one list, all recorded after the drop (the drop at #97,232, the oldest unfinished at #111,319). So unlike run 200, the list did not span the drop: whatever those draws read the image through was still in place after it went, by a path none of the checks sees. Lead, unproven: what vkd3d holds in a slot (two descriptor sets per slot) differs from what TuxBox believes the slot holds. vkd3d-proton's source writes and copies both sets, which weakens it. Next: read vkd3d's slot bytes and compare them with TuxBox's model of each slot (temporary `temp_slots.rs`).
  - Run 191 lost the device about 60 s into the world (kernel: SM warp exception, MMU fault, on one SM), with two title mesh draws in flight (PS `32a12ee2` + MS `e0d25faa`) and no address from vkd3d. That run was the first with the mesh-table copies below, which build pipelines that used to be refused. PS `32a12ee2` was translated by earlier builds, so it ran before them; whether this pipeline gained a copy is logged from run 192 on (TEMP "mesh copy").
- [x] **Mesh pipelines that blend into an integer target are refused** (fixed). `host_blend` turned blending off on integer targets for `CreateGraphicsPipelineState` only. Slot-86 streams kept it, vkd3d-proton refused the pipeline with E_INVALIDARG when the pixel shader writes that target, and all its draws were left out: PS `871dfeab` + MS `213e4201` with an R8_UINT RT 2 in every run, a likely cause of characters drawn black. Test `a_stream_that_blends_into_an_integer_target_builds` (DXC mesh shader through `stream::create`) fails without the fix. Runs 189 and 190 logged no integer-blend refusal.
- [x] **Mesh pixel stages lost root constants the mesh program renames** (fixed). The console binds root parameters by position, so a program's own records can name a parameter differently from the title's root: deferred material PS `ba133da2` reads parameter 4's two constants as b501 where the root declares b500. The mesh table moves a parameter the mesh program reads under another register to that register, mesh-only. Tables kept a pixel-only copy; root constants and root descriptors did not, while the pixel translation, made against the title's root, names b500. vkd3d-proton refused the pipeline ("Failed to remap CBV 0:500"), and its draws were left out (run 190, PS `ba133da2` + MS `f6c0beca`). Now every rewritten pixel-visible parameter gets the copy, and the draw sets the title's constants or descriptor on it too. Test `a_rewritten_root_parameter_keeps_a_pixel_copy_at_its_declared_register` fails without the fix. Run 191 logged no "Failed to remap" at all, but nothing in it names this pipeline either, so the draws are not yet seen in-game.
- [ ] **Hair strands: a vertex/pixel pair built from root-less translations**: `VS_HairStrandGeometry` `51d44051` + `PS_HairStrandGBuffer` `5bdf13f9` (run 190), "Failed to remap SRV 1:2". The pixel shader is refused root-less ("heap buffer in a pixel shader needs the console descriptor stride"), so it stays console code, and the vertex translation names t2 in space 1 from its own records, which the title's root does not declare there. The stride retry exists only on the reflected-table path, so this pair never reached it. Why: not yet known.
- [ ] **Two title shaders the translator refuses**, so their pipelines are stand-ins and their draws are skipped (128+ a run, "its root indexes the resource heap directly"). Both are weather particles, not the missing buildings:
  - [x] `PS_Weather_Particle_Prepass` `5899034c` ("unknown two-word visibility atomic [image_atomic_umax @ 0xe8c]"), fixed in the translator. Its 64-bit maximum sets GLC, so it returns the texel's previous value, and the program compares the returned depth word with its own right after; the emitter proved only the non-returning form. Test `a_returning_atomic_gives_back_the_previous_texel` fails without the fix, and the new GPU check `wide-returning` passes 741 texels on NVIDIA (RTX 4070 Ti SUPER); AMD not yet run. Not yet in-game: the new translator has its own cache key, so it needs a shader prep first.
  - [ ] `VS_Weather_Particle_Lighting` `e170458e` ("wave reduction at 0x3284 may execute in divergent control flow").
- [ ] Find which CPU-backed textures publish each batch, and why (`lazy::Reason`).
- [ ] Rule 1: guards on for every owner, and a touch publishes. Then make deferred scatter the default.
- [ ] Rules 2 and 3 for CPU-backed textures.
- [ ] Event-driven refresh: drop the per-batch compare for images with no event.
- [ ] Measure the slow title shaders again (step 4). If they recover, stale data was the cause.

### Step 3d: title GPU data in video memory

Found 2026-12-07. The title's own GPU work takes about 0.5 s of each world frame (run 173, `TUXBOX_GPU_TIMING`: 3.9 s of timed work in 10.5 s, about 8 frames). The console runs a whole frame in 33 ms on a GPU this card outruns, so the title's shaders run 15–30× slower here than they should. Compute shaders lead: `715c944b` (`CS_ScreenProbes_TraceRays_RayBinning_BVH_Mixed_ShaderBinning_WithFar`) 47 ms a call, `1a676439` 19 ms, `ac4eb1af` (`CS_InterpolateStrandStyle`) 4.3 ms, `bf50c290` (`CS_SolvePerSplineConstraint`) 4.7 ms. Their ray queries use host acceleration structures in video memory; their other buffers, including their UAV outputs, are title memory.

**Where title memory lives.** `buffer_at` imports committed title memory with `OpenExistingHeapFromAddress1`, and the GPU page tiles behind every GPU reservation (`gpu_tile`, `PagePools::direct_piece`) are imports of XMem's host pages too. So every buffer, root view, page buffer and window buffer the title's shaders use is host memory. Only placed textures have images in video memory.

**What that costs (measured).** Temporary GPU test `temp_sysmem_bench`, RTX 4070 Ti SUPER, PCIe 4.0 x16, resizable BAR on. The second of two passes, so caches are warm:

| Access, 65,536 threads | Video memory | Imported host memory | Slower |
| --- | --- | --- | --- |
| Dependent reads, 256 KiB and 4 MiB sets | 38 / 205 µs | 38 / 226 µs | 1–1.1× |
| Dependent reads, 64 MiB set | 294–565 µs | 3,469–7,214 µs | 6–24× |
| Coalesced reads, 64 MiB | 110 µs | 2,533 µs | 23× |
| Coalesced stores, 4 MiB | 43 µs | 2,548 µs | 59× |
| Scattered atomics, 4 MiB | 25 µs | 2,094 µs | 85× |
| Contended atomics, 64 words | 96 µs | 2,227 µs | 23× |

vkd3d-proton puts `UPLOAD` and `GPU_UPLOAD` heaps in video memory on this card, and both ran as fast as `DEFAULT`. A `GPU_UPLOAD` heap works as the tile pool of a reserved buffer (`temp_gpu_upload_tile_pool`), and the CPU writes it at 16 GB/s through its mapping, but reads it at only 0.05 GB/s.

**Hypothesis (not yet measured in the game).** Most of the title's GPU time is its stores, atomics and uncached reads going over PCIe. If so, moving the title's GPU data to video memory would cut its GPU time by an order of magnitude. It would also speed up TuxBox's own texture copies, which read and write the same pages.

- [x] In-game test (runs 193–194, 2026-12-07, temporary `TUXBOX_TEMP_VRAM_PIECES=1`, `device/heap/temp_vram.rs`): GPU page tiles in a `GPU_UPLOAD` heap, capped at 3 GiB. A page is copied from host memory when its heap is made, and again at a tile lookup when its host bytes changed. GPU writes stay in video memory. Committed-memory imports stay on the host. Run 194 is the same build and settings without the switch. Compared over the same span, the first three world windows of each (about 31 s):
  - **Several title shaders ran much faster** with their tiles in video memory. Pipelines with matching call counts: `5a8626cd` 26.3 → 1.5 ms a call (17×), `ac4eb1af` 2.9 → 0.39 ms (7×), `1a703579` 5.3 → 2.4 ms, `ea7447c4` 222 → 126 µs, `fb8e97e0` 19.0 → 12.3 ms. Others were unchanged (`c22139ce`, `d2c95be0`, `ae385cdc`) or slower (`c05c6ba9` 315 → 610 µs, `b192ed40` 9.0 → 21.5 ms, `4b8456d9` 5.1 → 24.6 ms); their inputs may have differed (next point).
  - **The title did different work**, so no frame-level gain can be read from the run. Timed GPU work halved (8.3 → 4.1 s), but 15 pipelines that make up most of run 194's time, among them `715c944b`, `bf50c290`, `1a676439` and `6078d70f`, never ran in run 193's windows, and a few ran only there. Submits per frame fell from 31 to 19 (median frame 940 against 1,612 ms). The experiment's coherence explains this: GPU writes never reached host memory, and the other import paths (committed memory, texture gathers and scatters) kept reading and writing the host copy. In the world it refreshed 4,096+ pages (256+ MiB) whose host bytes changed under the video-memory copy.
  - Both runs lost the device. Run 193 stopped presenting about 20 s before an Xid 109 (context switch timeout) at 208 s, so a hang the experiment probably caused (unproven). Run 194 hit the usual Xid 13 (SM warp exception, MMU fault) at 258 s with no address from vkd3d (its script had no fault tracing).
  - Result: confirmed for single shaders (up to 17×). Not measured for the frame. A coherent design must keep **one GPU copy of each physical page that every path uses**: tiles, committed imports, page buffers, gathers and scatters. CPU writes to these pages are frequent in the world, so they must reach the copy before each batch.
- [ ] The design: every GPU-used physical page gets a video-memory copy. GPU views map to the copy, so committed-memory imports (`buffer_at`) become tile-mapped buffers like the GPU reservations' window buffers, keyed by physical page. CPU writes reach it through XMem's write tracking (`TuxBoxScanPhysicalWrites`) before each batch. GPU writes stay there until the CPU touches the page: XMem's CPU guard (`TuxBoxGuardCpuViews`) faults, and the page is copied back. Labels and query results the CPU polls stay in host memory. Video memory is limited (16 GB here, ~9.7 GB already used), so a page that does not fit stays a host import, as today.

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
