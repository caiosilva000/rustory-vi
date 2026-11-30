# Roadmap and open problems

Updated 29 November 2026. Each problem lists what is already known, so you don't have to rediscover it. The deep detail, with addresses and every diagnostic switch, is in [native-host.md](native-host.md).

**Where it stands:** the game boots, plays its boot movie, shows the start screen and every setup screen, loads story mode and reaches the prologue. It crashes a few seconds into the prologue. Getting the prologue to play through is the top priority.

## 1. The prologue crash (top priority, [#15](https://github.com/LakshanSivakumar/Native-Victory-macOS/issues/15))

Two problems stop it, in this order:

1. **A stall on the first world frame trips the game's own watchdog.**
   - At the first world frame, the game binds about 1,100 pipelines for the first time.
   - About 69 of them are large compute shaders. Each took 0.2–0.6 s to translate, almost all of it in structurisation (`range::build`), and is then refused. Each was done in turn on the game's thread.
   - The game's watchdog fires 30 s into the frame: a deliberate null write at `image+0x23cf683`, then the fault at `image+0x55e56f8`.
   - **Fixed on branch `fix/prologue-crash`:** every shader is translated ahead on host worker threads as the game creates it (`VICTORY_NO_SHADER_PREWARM=1` turns it off). Being checked for memory cost before it lands.
   - A slowdown in queue submission after merging #76 (resources named at every draw) is being fixed on `fix/fps-decay`.
2. **Pointers read from data no shader filled in.**
   - Once in the world, the game reads arrays of *empty* half-float bounding boxes as pointers: `0xfc007c007c007c00`, `0xfc00fc00fc007c00`, or the float32 form `0x7f8000007f800000`. It then reads null+0x10 at `image+0x5592694`.
   - In both runs that showed it, a Metal assertion came just before: "bytes_per_row >= used_bytes_per_row". It followed the first use of a compute shader refused for "a cross-lane operation between host waves in divergent code".
   - **Leading guess (not proven):** a refused shader's output buffer keeps its initial empty boxes, and the CPU reads it.
   - `VICTORY_TRACE_OWNERS=1` names who owns the memory, and `VICTORY_DUMP_REFUSED=<dir>` dumps the refused shaders.
   - **Ruled out:** linear root views (those shaders go through the page table), pool pages owned twice (fixed by #108; a pool audit finds 0 differences), and GPU command buffers that fail (their signals are now paid on the CPU).

**Start here:** `crates/victory-gpu/src/native/shaders.rs`, `crates/victory-gpu/src/pipeline.rs`, `crates/victory-metal/src/gfx.rs`, and the run-game skill. `tools/macos/run-summary.sh <log>` shows how a run ended. `tools/macos/tester-report.sh` turns a log into a scrubbed attachment and a tester-report body.

## 2. Frame rate and memory in the world

- In the world, fps falls from about 15 to about 7 over 4 minutes. Something grows every frame; host texture copies are the main suspect (one tester counted 26,000 by frame 4096). Being investigated on `fix/fps-decay`.
- On a 24 GB Mac (`--console series-s --low-memory`), enabling heap `MTLResidencySet` by default (`>= 24 GiB`), batching residency removals until `use_heap_cb` (`Heap::retired`, cutting synchronous `remove_commit` calls from `2,904–7,221/s` to `0–1/s`), moving stateless/non-table list recording off `TITLE` (`with_list_only`, `RwLock<HEAPS>`, batched `mirror_range`, in-place `set_root_constants_at`, per-submission `remirror_tables` span dedup, and shader-variant caches) sped up boot/menus/loading to **`26.7 fps` overall (`frames 1..1984`, `19.7 fps` at `1920..1984`)**, cut `SetPipelineState` (`0xc8`) from `34,550 ms` to `< 340 ms` and root views/constants (`0x168`/`0x160`/`0x140`/`0x138`) from `22,987 ms` to `< 342 ms`, and avoided the `useResource` watchdog timeout. Once in 3D world frames (`frame 1753–1998+`), gameplay still drops to **`~0.3–2 fps`** (a 240s warm-cache run hit `Hang=2, Other=23, OutOfMemory=1` at `frame~2009` with `16,353 MiB` allocated; a 144s `VICTORY_PROFILE` run reached `frame 1801` with `0` GPU errors).
- Series X can run out of GPU memory at the world load, even on 24 GB ([#8](https://github.com/LakshanSivakumar/Native-Victory-macOS/issues/8), [#79](https://github.com/LakshanSivakumar/Native-Victory-macOS/issues/79), [#110](https://github.com/LakshanSivakumar/Native-Victory-macOS/issues/110)). A byte budget on host texture copies ([#294](https://github.com/LakshanSivakumar/Native-Victory-macOS/issues/294); `VICTORY_METAL_TEXTURE_BUDGET_MB`, off unless set, defaulted to `3072 MiB` under `--low-memory` up to 24 GB) gives up copies nothing uses past a byte limit; whether that frees enough on 16 GB is not measured yet. On a 24 GB M4 Pro the world load stopped with the budget off because copies overlap: 8.5 GB of copies over 1.7 GB of distinct title memory (#301). Series S is the default on Macs with 24 GB or less. The native host now logs Metal's own recommended working set size alongside the title's declared budget at startup, so a tester's log carries the numbers needed to set a real threshold.
- **Measured bottlenecks remaining to reach 30 fps in world gameplay** (from 24 GB `VICTORY_PROFILE=10`, `VICTORY_TRACE_TITLE_LOCKS=1`, and warm/cold Series S runs):
  - **Global `TITLE` mutex serialization (`queue::execute_x`, `0x118[#0]`)**: earlier `VICTORY_PROFILE=10` runs spent `85,702.8 ms` holding `TITLE` (`39,002.1 ms` blocked in `0x230`), and the `09:27` profiled run (`O6MKrc`) logged `116,845.7 ms` across `25,450` `0x1c8` calls, `112,546.6 ms` across `6,040` `0x118` (`execute_x`) calls, `48,836.0 ms` in `0x1e8` (`execute_indirect`), and `41,736.4 ms` in `0x230` (`create_placed_srv`). Landed: off-lock cold shader translations & Metal PSO compiles (`glue::with_list_compiled` with `5 ms` inline cap), single `SubmissionSnapshot` per `submit`, `descriptor::record` -> `mirror_recorded` fast path, `Shown::waiting_entries` O(1) lookup (`realize_deferred_for_heap` `create_placed_srv` `max_wait` `704.9 ms -> 19.4 ms`), `follow_title_pages` dirty-span ring filtering (`MAX_DIRTY_SPANS = 4096`), and batched `resources_named` slice/ref deduplication (`collect_table_view_refs` + `visit_view_refs`). Live world `execute_x` `max_hold_us` dropped from `1,661 ms` (`eSHa6Q`) / `1,165 ms` (`unf0iP`) to `396.8–430.0 ms` (`RIbJeY`, `23OiCd`). Remaining: splitting command prep/encoding (`collect`/`finish`/`prep`) and descriptor state off one global lock.
  - **~40,000/frame plain-store descriptor writes (`#43`)**: `remirror_tables` now merges overlapping descriptor table spans (`take_uncovered_table_spans`), skips empty pending maps before `mirrored.get`, and stores mirrored records in `MirroredSlots` (`Vec` + bitset up to `262,144`, `HashMap` overflow). Last-~20s world `remirror_us` dropped from `9,581.1 µs/exec` (`unf0iP`) to `1,297.5 µs/exec` (`23OiCd`), and `named_us` dropped from `11,126.9 µs/exec` to `610.0–1,416.9 µs/exec`. Remaining: patching store sites (`VICTORY_TRACE_DESCRIPTORS=sites`) and AVX masked stores (`crates/victory-loader/src/masked.rs`, #14/#50).
  - **Runtime `typed_views` buffer-backed texture churn.** Earlier world runs recorded `44,130` to `62,701` typed writes during submission (`324,149` / `151,693` live by frame `2048` in `O6MKrc`). The Metal backend now pools up to `4,096` compatible `TypeTextureBuffer` views per buffer and skips redundant residency updates when `(MTLResource, tex_view)` matches. In-shader typed buffer format decoding remains open.
  - **CPU texture detiling & 24 GB memory headroom**: `Layout::detile` still runs on CPU, while pre-change world runs reached `15.9–17.0 GiB` Metal allocations (`18,186 MiB` recommended working set) and triggered GPU hangs. Landed: pool-range coalescing + `PoolSlot` pool-slot migration (`pool_ranges`, eliminating `~3.56 GiB` overlap), `release_retired_heap_allocations`, read-only 2D mip-range aliasing (`mip_views` / `mip_starts`), sRGB twin sharing, placed-over-object covering, mip-selective dirty detection/staging (`MipRegions`), `known_only` `--low-memory` prewarm filtering, and `RunGuard` (`75%` working-set cap, `4s` in-flight watchdog, stop on first CB error). On 24 GB `--low-memory --headless`, `metal_mb` stays capped cleanly at `11.1–11.6 GiB` (`11,207–11,657 MiB`) with `0` GPU `OutOfMemory`/hangs/`RunGuard` trips and `0` swap growth. Remaining: GPU compute detiling (`textures.rs`).
  - **Serial queue & encoder ordering**: when residency sets are enabled, every command buffer waits via `MTLEvent` and every encoder waits via `MTLFence` (`metal-backend.md`) instead of translating `ResourceBarrier` (`0x1a0`).
  - **Cold Metal PSO compiles and late compute stalls.** Earlier rebuilds triggered `1,216` Metal compiles (`~551s` CPU compile in `QzDmXa`). Shared `metallibs/` and split `compute-<gpu>.metalarchive`, `mesh-<gpu>.metalarchive`, and `pipelines-<gpu>.metalarchive` archives now checkpoint past `MAX_SAVE_DEFER` (`20s`) off `inner`'s lock, skip unrasterized/fragmentless render+mesh staging, isolate broken descriptors via `recover_staged`, and skip `>16 MiB`/busy archives at `flush_for_shutdown()` so signal stops finish cleanly in `<0.3s` (`exit 143`) instead of hitting the title's 30s shutdown watchdog. In a 3-archive warm 180s Series S run (`23OiCd`), cold compile time fell from `551.1s` (`199` compute / `248` mesh / `263` render in `QzDmXa`) to `16.4s` (`12` compute `1.5s`, `33` mesh `6.3s`, `45` render `8.6s`, a **33.6×** drop), though 5 large world compute PSOs still spent `2.5–5.8s` each instantiating `from the archive` under `FailOnBinaryArchiveMiss`.
- Live guarded `--console series-s --low-memory --headless` verification on 30 November:
  - `unf0iP` (240s, warm `compute` + `pipelines` archives) cleared `frame 1920..2240` at **`12.1–27.8 fps`** (`2048..2112` at `27.8 fps`, `2112..2176` at `21.6 fps`) at `metal_mb = 11,207 MiB` with `0` GPU errors (`follow_us` cut `17×` vs `eSHa6Q`), before `flush_all()` timed out past the 30s shutdown watchdog (`exit 134`).
  - `RIbJeY` (150s) and `23OiCd` (180s, after `resources_named` batching, `MirroredSlots`, `mesh-<gpu>.metalarchive` split, and `flush_for_shutdown()`) both exited cleanly in `<0.3s` (`exit 143`) with `0` GPU errors, `0` swap growth (`1015 -> 959 MiB` in `23OiCd`), `execute_x` `max_hold_us = 396.8–430.0 ms`, `named` `610.0–1,416.9 µs/exec`, `remirror` `1,297.5–1,830.3 µs/exec`, and `follow` `173.4–357.5 µs/exec` in the last-~20s world window (`frame 1600..1792` at `17.8–29.5 fps`, `45,219` passes through `frame 1856+`). See [native host measurements](native-host.md#warm-low-memory-benchmarks-on-30-november).
- Textures the GPU writes and the CPU reads back (the water simulation) are copied back behind `VICTORY_TEXTURE_BACK=1`, off by default ([#46](https://github.com/LakshanSivakumar/Native-Victory-macOS/issues/46)). A world run on an M5 Pro names 22 textures at no measurable cost, then crashes before boats can be seen. Needed: a run past that crash.

## 3. Shader translation gaps ([#4](https://github.com/LakshanSivakumar/Native-Victory-macOS/issues/4))

Refused shaders drop their draws and dispatches. Unique refused shaders in the story load fell from 526 to about 150 on 27 November, and further translation fixes on 29 November brought offline corpus coverage to 3,981 / 4,110 overall (129 refused; 1,715 / 1,780 world-bound shaders, zero regressions). Refusals now name their exact cause. The largest groups left:
- a descriptor loaded from title memory at an address in a root constant (bindless; needs the host to map the address to a heap index);
- a lane-mask join of an untracked mask;
- cross-lane operations and LDS shared between the two host waves of a console wave, inside real per-lane branches (needs if-conversion so both host waves always arrive);
- a whole-wave section step the simulation does not follow.

Fixed on 27 November: compute root constants, sized from the root signature's `Num32BitValues` (#114); `v_pk_fmac_f16` constants; wave64 lane-mask joins; `s_absdiff_i32`; signed BC6H; ExecuteIndirect with a count buffer. A batch on `fix/shader-refusals-2` also covers samplers built from constant bit masks, the thread-group info SGPR, and LDS behind uniform branches; it is being merged.

Since then: image stores of some channels (#94), whole-wave float products (`WaveActiveProduct`, `v_mul_f32`), Wave32 64-bit pair move/XOR swaps carrying half-masks, restored-mask `v_writelane_b32`/`v_readlane_b32` spill paths, dominated `unneeded_edges` propagation, promoted derived mask-phi joins, arrayed image `GetDimensions` `dword 5`, lowered `EXEC == 0` skips, edge phi-mask seeding, `v_fma_mix*`/`v_cvt_f32_ubyte*` `dead_on_edge` clearing, low-16 `v_and_b32`/`v_bfe_*` reads of first-half interpolation registers, `v_mov_b32` forwarding in `Halves::sites`, and mesh primitive-byte budget accounting / `copy_params` preservation under the 32 KiB limit.

Translated shaders, pipelines and refusals are cached on disk between runs.

**Start here:** `crates/victory-shader/src/emit/`. Tests use hand-assembled GFX10 code (`gfx_refusal_tests.rs`), so a refusal shape can be fixed without the game.

## 4. Running without Rosetta (arm64 recompilation)

The whole game executable (about 440,000 functions) lifts to C in seconds and compiles to arm64 (about 80 minutes at 6 jobs). A contributor's branch ([#115](https://github.com/LakshanSivakumar/Native-Victory-macOS/pull/115)) boots it to the intro at 30 fps. It is being tested here, and it is 85 commits behind main.

## 5. Everything after that

- Reverb: the audio DSP's convolution has a synthetic CPU fallback behind `VICTORY_GUESS_DSP=1` (a fixed decaying-noise tail, not the title's own impulse response); default behaviour is unchanged (silence) until a real run judges whether it sounds right ([#17](https://github.com/LakshanSivakumar/Native-Victory-macOS/issues/17)). The hardware's impulse-response layout is still undocumented; `VICTORY_TRACE_DSP=1` logs the title's own `ir` data to help settle it.
- The Brightness logo draws as half a rectangle ([#16](https://github.com/LakshanSivakumar/Native-Victory-macOS/issues/16)): direct and indirect indexed rectangle-list draws now run via `DrawCall::IndexedRects` and the Metal `rect_gather` compute pass (`an_indexed_rectangle_list_draws_both_direct_and_indirect_with_offsets`); live visual confirmation on the Brightness screen and non-identity `SV_VertexID`-only indexed rects without vertex streams remain open.
- Mesh-shader pipelines: direct and indirect mesh dispatches run on the native host (#353 for the direct ones), under a guessed record layout and a guessed `DispatchMeshX` group count.
- Sparse title buffer views spanning unmapped gaps now back valid `PagePool` (`memory_entry`) subranges via zero-filled-gap Mach-VM aliases on macOS instead of falling back to null views.
- Culling, depth, stencil and write mask in guessed pipelines are still partly guessed.

## Solved recently

- **26–27 November:**
  - The Metal GPU timeout at about 53 s ([#2](https://github.com/LakshanSivakumar/Native-Victory-macOS/issues/2)): waits stay on the CPU until the GPU work is observed done.
  - Failed command buffers now still signal their fences ([#80](https://github.com/LakshanSivakumar/Native-Victory-macOS/issues/80)).
  - The black window on M1/M2 ([#26](https://github.com/LakshanSivakumar/Native-Victory-macOS/issues/26), #91).
  - The boot movie's green frames and stutter.
  - Pool pages owned twice after `VirtualFree` (#108); physical page numbers reused (#124); decommit keeps page views (#126).
- **Earlier:**
  - Black content draws.
  - The present pass.
  - Boxed glyphs (#6).
  - The "press A" start screen, now with keyboard and controller input.
  - The story-load deadlock.

## Good first contributions

- Run the game on your Mac and file a tester report; different chips and RAM sizes help, especially runs that reach the prologue.
- Pick a refused shader shape from section 3. It's self-contained and testable without the game.
- Turn a finding in native-host.md into a unit test.
- Improve `tools/macos/native-setup.sh` and `run-native.sh` for setups we haven't seen.
