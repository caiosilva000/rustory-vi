# Roadmap

Updated 29 November 2026. The technical detail behind every measurement, address, and diagnostic switch lives in [docs/ROADMAP.md](docs/ROADMAP.md), [docs/native-host.md](docs/native-host.md), and [docs/metal-backend.md](docs/metal-backend.md). Quick questions go on [Discord](https://discord.gg/E65kyCNgSS).

## Now: speed up world frames (currently ~0.3–2 fps on 24 GB)

- [ ] **Break global `TITLE` mutex serialization around `queue::execute_x`** (`85,702.8 ms` / `4,850` calls in a `144s` `VICTORY_PROFILE=10` run, blocking `create_placed_srv` `39.0s`, `compute_table` `36.4s`, `graphics_table` `30.9s`, `ResetX` `29.0s`, `execute_indirect` `26.6s`, `copy_simple` `19.4s`, and `dispatch` `13.8s`): split command preparation/Metal encoding and descriptor/heap recording off one global lock.
- [ ] **Pool or eliminate runtime `TypeTextureBuffer` (`typed_views`) churn**: world runs create `44k–62k` (`51,917` live) `TypeTextureBuffer` views (`write_typed_buffer`) during submission; pool identical buffer-backed `MTLTexture` views or decode typed buffer formats directly in shader IR.
- [ ] **Deduplicate overlapping placed texture copies (`#301`) & tune 24 GB memory pressure**: reduce `15.9–16.4 GiB` Metal working-set growth (`~1.9–2.3 GiB` swap on 24 GB Macs) and heavy world-frame `kIOGPUCommandBufferCallbackErrorHang` resets.
- [ ] **Persist `MTLBinaryArchive` across binary rebuilds & make late compiles async**: rebuilding `victory` triggered `1,216` cold Metal PSO compiles (`1,603.4 CPU-s`, up to `4.9s` / `>25s` timeout); warm runs drop to `87` compiles (`53.1s`). Keep compiled pipeline archives cached across rebuilds and avoid stalling world draws on synchronous compute PSO compiles.

## Next: major architecture wins toward 30 fps

- [ ] **GPU compute texture detiling** (`crates/victory-gpu/src/native/textures.rs`): move Xbox `X`/`T`/`D`/`S` software detiling off the CPU (`Layout::detile`, `487` copies by frame `1920`).
- [ ] **Patch plain-store descriptor writes (`#43`) & AVX masked stores (`#14`/`#50`)**: avoid scanning ~40,000 plain-store descriptor writes per frame in `remirror_tables` (`VICTORY_TRACE_DESCRIPTORS=sites` and `crates/victory-loader/src/masked.rs`).
- [ ] **Translate `ResourceBarrier` (`0x1a0`) dependencies**: replace the global `MTLEvent`/`MTLFence` serialization between every command buffer and encoder when residency sets are active (`docs/metal-backend.md`).
- [ ] **Run without Rosetta (ARM64 static recompilation, upstream `#115`)**: rebase and integrate native ARM64 C-lifted game execution (boots intro at 30 fps upstream).
- [ ] **Close remaining ~38–48 world shader refusals & indexed rect-lists (`#16`)**: divergent cross-lane wave if-conversion, descriptor-as-data bindless loads, untracked lane-mask joins, and indexed rectangle-list lowering.

## Anytime

- [ ] Run it on your Mac (`tools/macos/run-native.sh --low-memory --seconds 240`) and file a [tester report](https://github.com/starsix55/rustory-vi/issues/new?template=tester-report.yml).
- [ ] Make the setup scripts work on more Macs.
- [ ] Turn a finding in `docs/native-host.md` into a unit test.

## Done

- [x] Game boots natively (PE loader, TLS, exceptions, threads, ~1,000 Windows/Xbox syscalls) and loads assets through DirectStorage
- [x] Boot movie, start screen, menus (~20–30 fps), keyboard and hardware controller input, and CoreAudio sound (with optional `VICTORY_GUESS_DSP=1` reverb fallback)
- [x] Past the ~53 s Metal GPU timeout (`#2`) and prologue `useResource` watchdog timeout on 24 GB (`MTLResidencySet` enabled by default at `>= 24 GiB`, batched `Heap::retired` removals cutting `remove_commit` from `2.9k–7.2k/s` to `0–1/s`)
- [x] Lockless `with_list_only` recording for `SetPipelineState` (`34,550 ms` -> `< 340 ms`) and non-table root views/constants (`22,987 ms` -> `< 342 ms`), `RwLock<HEAPS>`, batched `mirror_range`, in-place root constants, per-submission `remirror_tables` span dedup, and shader/variant caches
- [x] Reached story mode & prologue world load cleanly on 24 GB (`26.7 fps` up to world entry; `2,038` frames in 240s warm run)
- [x] Bounded sparse Mach-VM aliases for page-pool buffer views across unmapped gaps, plus RDNA2 compressed int export, mesh `HALF`, and multi-edge structuring fixes
