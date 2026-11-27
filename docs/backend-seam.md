# The backend seam

`victory-backend` is the only contract between the title-facing GPU host
(`victory-gpu`) and a graphics API. `victory-metal` implements it. Nothing
above the seam names Metal, and nothing below it knows about Xbox resources,
title addresses or D3D12.X command streams.

The goal of this document is to keep that boundary explicit so a fix from an
upstream project can be integrated in one place, and so a second backend (a
future Xbox-ABI proxy host, for example) can implement the same contract
without rewriting the title host.

## Layers

| Layer | Crate | Knows about | Must not know about |
|---|---|---|---|
| Title ABI and command recording | `victory-gpu` (`list.rs`, `descriptor.rs`) | D3D12.X calls, title addresses, descriptor records | Metal, device allocation |
| Native host and scheduling | `victory-gpu` (`native/host.rs`, `native/title.rs`) | queues, fences, held work, pipeline cache, texture residency | Metal types |
| Backend contract | `victory-backend` | queues, fences, buffers, textures, heaps, passes | Metal, Xbox, D3D12.X |
| Metal implementation | `victory-metal` | `MTLDevice`, `MTLCommandQueue`, `MTLHeap`, residency | title addresses, D3D12.X |

## Contract slices

### `ComputeBackend`

Queues, fences, zero-copy title-memory buffers, compute pipelines, descriptor
heaps, submissions and completion. `wrap_title_memory` is the zero-copy rule:
the buffer is the guest pages, not a copy.

`memory_usage()` reports device allocation, how much of it is guest-backed
buffers (the title's own pages, not a host copy), and the recommended working
set. The host logs them (`VICTORY_TRACE_TEXTURE_MEMORY`), and a failed command
buffer's line carries them as they were when it was committed; they are the
first numbers to check when it fails with
`kIOGPUCommandBufferCallbackErrorOutOfMemory`.

`make_resident` is an idempotent convenience. A backend may implement it with
`MTLResidencySet`; it must not become a reason to name buffers on every
encoder, because that would serialize otherwise independent work.

### `ResourceBackend`

Descriptor heaps, textures, samplers and uploads. Additions made for the
hybrid memory work:

- `capabilities()` says which optional allocation paths the backend actually
  implements. Capabilities describe the implementation, not the API: Metal
  supports sparse textures, but until this backend creates one it reports
  `sparse_textures: false`.
- `allocated_size()` is the real device allocation (`MTLAllocation`'s
  `allocatedSize`). Title bytes and device bytes are different numbers and are
  reported separately.
- `clear_entry()` makes a heap entry name nothing again, so the resources it
  kept alive and resident are let go (the host calls it when the title releases
  the texture an entry shows).
- `create_texture_view()` is the only way two title descriptions of one range
  may share an image when their formats are view-compatible.
- `create_texture_over_memory()` is the zero-copy linear texture path. It is
  valid only for single-mip, single-sample 2D colour formats and
  `minimumLinearTextureAlignment`-aligned offsets and pitches.

### `GraphicsBackend`

Render pipelines and one ordered `PassSubmission` (compute, render, blit).
A pass boundary is an ordering point for title-memory accesses; dropping a
command must not silently join the passes either side of it. The host keeps
that split with its `cut` vector (`native/host.rs`).

### `PresentBackend`

The drawable layer and presentation. Presentation never waits for the GPU.

## Memory model

1. **Guest memory is zero copy.** A pool is one host buffer over the guest
   pages. There is no shadow copy and no copy-back in the native host.
2. **A host texture is a device copy of a guest texture**, because the console
   layout is tiled and Metal's is not. Sampled textures are copied from guest
   memory; render targets and UAV textures live only on the device after the
   GPU writes them.
3. **Backing identity is the title resource** (an object's key, or a placement's
   address and description). Two title resources over one range get a host
   texture each; the one exception is a placed R9G9B9E5 view over an R32_UINT
   object, which shares the object's. `Title::alias_opportunities` measures what
   sharing equal layouts through views, or overlapping ranges, could save;
   sharing them (an experiment that keyed host textures by range and layout)
   was left out because it needs per-alias GPU-write tracking the host does not
   have.
4. **GPU ownership is explicit.** `gpu_written` is set by a target bind, a
   clear, a copy destination or a UAV. A GPU-written texture may not be given
   up until its contents are downloaded or the title proves it no longer needs
   them.
5. **A heap entry shows its texture until the texture is released.** The host
   keeps which title texture each entry shows (`NativeHeap::images`). When the
   title releases the texture (its object's last reference, or the pool it was
   placed in), the entries that show it are cleared (`clear_entry`), which lets
   the device free it; the entries are written again when the title writes
   another record there or makes a texture at that address again. The title
   record, not the host entry, is the source of truth.
6. **Giving up a live texture is safe only for one nothing shows.** The texture
   budget (`VICTORY_TEXTURE_BUDGET_MB`) gives up sampled host textures that no
   heap entry shows, that the GPU never wrote, that are neither targets nor
   UAVs, that are not probed at every submission, and that nothing but the
   host's own maps holds. Their title memory is the source of truth: naming
   one again (a view, a target, a copy) makes the host texture again and
   uploads it. A texture an entry shows is not repointed at a spare: that
   needed a completion gate on the heap's last submission, and a restore before
   every list that can index the heap, which the host does not have.
7. **Budgets are backend working-set budgets.** The title's 13.5 GiB guest
   reservation and the host's device allocations compete for the same Apple
   Silicon memory. A host texture budget that ignores
   `recommendedMaxWorkingSetSize` is not a memory policy.
8. **Storage mode is not a memory saving by itself.** A 256 MiB synthetic
   measurement showed `Shared` and `Private` within 0.1 MiB of the same
   physical footprint and device allocation. Treat private storage as an
   access/compression policy, not as duplication removal.

## Switches this branch adds

Off by default unless a row says otherwise; each is read once.

| Variable | What it does |
|---|---|
| `VICTORY_TRACE_TEXTURE_MEMORY=1` | Every 64th frame: host textures against the title memory they stand for, the guest pools and what is resident of them, descriptor heaps, the device's allocation against its recommended working set, the process, and the system (compressor, paging, swap), host textures by kind. Every 512th: the alias opportunities and the largest textures. Also logs each budget eviction. |
| `VICTORY_TEXTURE_BUDGET_MB=N` | **On by default, 2048.** What the host textures the budget may give up (memory model 6) may add up to, in MiB; the largest go first. 0 gives up all of them. |
| `VICTORY_FRAME_DUMP_AT=<frame>,<file.ppm>` | Saves the presented frame at exactly that simulation frame, once, so two runs can be compared at the same state. |
| `VICTORY_TRACE_UPLOAD=1` | The first 64 mips detiled for upload: console format, size, row bytes. |
| `VICTORY_TRACE_DISPATCHES=1` | Every compute dispatch's group counts and thread dimensions (`VICTORY_TRACE_TARGETS` shows only the first six). |
| `VICTORY_TRACE_PIPELINE_TIME=1` | How long each compute and render pipeline took to make, and whether it was put off. |
| `VICTORY_TRACE_REALIZE=1` | One line per shader: its descriptor-table metadata. (The name is from the lazy realization this branch left out.) |
| `VICTORY_DSTORAGE_HALF=1` | A DirectStorage queue submits itself at half full again. By default it waits for the title's `Submit`: the title fills the page lists of its physical-page reads there, after enqueuing them all. |
| `VICTORY_SWAP_LIMIT_MB=N` (`run-native.sh`) | Refuses to start when system swap leaves under 512 MiB below `N`, and stops the run, saying so in the log, when swap passes `N`. A safety guard, not a successful run. |

## Upstream decisions

| Upstream | Adopted | Rejected / deferred | Reason |
|---|---|---|---|
| Xenia `shared_memory` | page valid/GPU-written split, one-shot watches, coalesced upload runs | EDRAM ownership/transfers | our targets are Metal textures, not guest-layout EDRAM |
| Xenia `texture_cache` | exact key, mip/slice extents | LRU and completion-gated reuse (the budget gives up the largest first), exact-key-only as the sole identity | overlapping ranges and views still duplicate |
| shadPS4 `texture_cache` | page-bucket range index, view arithmetic, dirty masks, download-before-free under pressure | exact-base-only `FindImageFromRange` | it does not find true overlaps |
| VIctory #2286/#2162/#2455 | one host texture per texture memory, alias groups, depth twins | code copy | D3D12 host; port invariants |
| VIctory descriptor host | clear viewing slots when the texture goes (`release_resource`, `clear_entry`) | repoint live slots to null and remirror on use | needs a completion gate and a restore before every list; see memory model 6 |
| XCL `console_heap.rs` | descriptors are values, slot copy renumbers, lazy shared-heap pages | D3D12 heap plumbing | Metal argument buffers hold resource IDs |
| Xenia `d3d12_command_processor` | two-level index → slot, fixed null stand-ins | completion-gated recycling, raw D3D12 code | portable design |
| DXMT/Mullion descriptor heaps | `{resource_id, metadata}` records, CPU slot table, typed nulls | Wine/D3D12 thunks | portable layout/invariants |
| VIPort `alias_source`/`alias_copy` | copy from a GPU-written alias when formats cannot share | direct code | different backend |
| XCL `gpu/tiling.rs` | GFX10 tiling and format conformance | runtime/Vulkan path | pure Rust tests are reusable |
| Leonida Xbox-ABI proxy | slot/ABI conformance vectors | runtime | Windows/D3D12/Vulkan, does not boot |
| DXMT/Mullion | placement heaps, allocation-info padding, private storage, working-set ceiling, completion thread, watchdog flight dump | global fence for every encoder, sparse/tier-3 until needed, Win32 plumbing | Metal-portable; some are concepts only |

## Rules for integrating a fix

1. Search the upstream repository, forks, branches and PRs first. Record the
   URL/commit in this document or in `experiments/README.md`.
2. Port the implementation, not just the idea, when the languages and
   backends match. If they do not, state the invariant and write a test.
3. Add a synthetic test at the seam. A fix that only works in a full game run
   is not adopted.
4. Measure the same workload before and after: title bytes, device allocation,
   unique backing storage, physical footprint, swap and the frame result.
5. Do not weaken a guard, lower resolution or quality, or fake completion to
   make a run pass.
