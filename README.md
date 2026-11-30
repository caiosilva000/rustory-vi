<p align="center">
  <img src="docs/images/rustory-banner.svg" alt="Rustory VI: VIctory, rewritten for Apple Silicon" width="100%">
</p>

<p align="center">
  <a href="https://discord.gg/E65kyCNgSS"><img alt="Join the Discord" src="https://img.shields.io/badge/Discord-Join%20the%20crew-5865F2?style=for-the-badge&logo=discord&logoColor=white"></a>
  <a href="ROADMAP.md"><img alt="Roadmap: what's next" src="https://img.shields.io/badge/Roadmap-What%27s%20next-24242b?style=for-the-badge"></a>
  <a href="CONTRIBUTING.md"><img alt="Contribute: pull requests welcome" src="https://img.shields.io/badge/Contribute-PRs%20welcome-24242b?style=for-the-badge"></a>
</p>

<p align="center">
  <img alt="Apple Silicon, M1 or newer" src="https://img.shields.io/badge/Apple%20Silicon-M1%2B-3a3a43?style=flat-square&logo=apple&logoColor=white">
  <img alt="macOS 15 or newer" src="https://img.shields.io/badge/macOS-15%2B-3a3a43?style=flat-square">
  <img alt="Rust, edition 2024" src="https://img.shields.io/badge/Rust-2024-3a3a43?style=flat-square&logo=rust&logoColor=white">
  <img alt="GPL-3.0 licence" src="https://img.shields.io/badge/licence-GPL--3.0-3a3a43?style=flat-square">
  <img alt="Status: prologue loads, world runs at ~0.3–2 fps" src="https://img.shields.io/badge/status-world%20loads%2C%20~1%20fps-orange?style=flat-square">
</p>

**Rustory VI** is a native Apple Silicon runtime for the Xbox Series build of GTA VI. The game's code runs in our own process, its graphics go straight to Metal, and there is no Wine, CrossOver or Game Porting Toolkit in between. It boots, plays the boot movie, renders the start/setup menus at 20–30 fps, and loads into the prologue's world. It is **not playable at full speed yet**.

It builds on [Native VIctory for macOS](https://github.com/LakshanSivakumar/Native-Victory-macOS) by LakshanSivakumar, which in turn builds on [VIctory](https://github.com/Marvisak/VIctory) by Marvisak. The foundation is theirs; see [Credits](#credits).

> [!IMPORTANT]
> **Not playable at 30 fps yet, though it now loads into the prologue.** The game boots natively on a Mac, plays its boot movie, and shows the start screen and setup screens on Metal at up to ~30 fps (`26.7 fps` across boot/menus on a 24 GB Mac) with sound, keyboard, and controller input. It then loads story mode into the prologue's world at **`~0.3–2 fps`**, where remaining lock contention, runtime texture/view churn, CPU detiling, and Rosetta overhead still dominate (see [ROADMAP.md](ROADMAP.md) and [docs/ROADMAP.md](docs/ROADMAP.md)).
> **No game files are included here, ever.** You need your own legally obtained copy of the game. Rustory VI is unofficial and not affiliated with Rockstar Games, Take-Two, Microsoft or Apple.

## Where are we?

<p align="center">
  <img src="docs/images/rustory-progress.svg" alt="Progress: Boots, Draws, Menus, and Story Loads reached; World speed and stability next." width="100%">
</p>

Menus run at 20–30 fps and story mode loads into the prologue; getting the 3D world to render cleanly and hit 30 fps is what comes next. See [ROADMAP.md](ROADMAP.md) and [docs/ROADMAP.md](docs/ROADMAP.md).

<details>
<summary>What the seven checkpoints and subsystems cover</summary>

| | Checkpoint | It counts when |
|:-:|---|---|
| ✅ | **Boots** | the game's own code starts and runs natively on a Mac |
| ✅ | **Draws** | frames appear in a window, rendered on Metal |
| ✅ | **Menus** | the start screen and menus react to the keyboard |
| ✅ | **Loads** | it gets through the loading screens into the prologue scene |
| ⬜ | **World** | the 3D world renders cleanly without missing geometry/darkness |
| ⬜ | **Plays** | you control a character and the world responds cleanly |
| ⬜ | **Steady** | a long session keeps 30 fps and doesn't crash or hang |

| Area | State |
| --- | --- |
| Loader: maps the game and its DLLs, TLS, exceptions, threads | ✅ Works |
| System calls: memory, files, threads, time, C runtime, sockets, audio (XAudio2), DirectStorage | ✅ Works for everything the boot and story load use |
| Sound | 🟡 Plays through CoreAudio (Windows Spatial Audio stream, mixed to stereo); reverb uses optional synthetic fallback (`VICTORY_GUESS_DSP=1`) |
| Loading: DirectStorage | ✅ Works cleanly with completion semantics and queued file refs |
| GPU: D3D12 on Metal | 🟡 Builds Metal pipelines (some inferred state, see [docs/native-host.md](docs/native-host.md)); per-heap `MTLResidencySet` + batched removals enabled by default from 24 GiB |
| Shaders: GFX10 → DXIL → Metal | 🟡 Translates world graphics/compute/mesh shaders (cached on disk); ~38–48 unique world shaders remain refused and skipped |
| Boot movie, menus, and input | ✅ Boot movie, menus, text/blending, keyboard, and Game Controller pads (Xbox, DualShock 4, DualSense) work |
| Running past ~50 s | ✅ Fixed: waits stay on the CPU ([#2](https://github.com/LakshanSivakumar/Native-Victory-macOS/issues/2)) |
| Story mode load & prologue | 🟡 Loads into the world; cold Metal compiles, CPU detiling, and occasional GPU hangs can still stall or degrade long world sessions |
| World frame rate & memory | 🔴 **~0.3–2 fps** in world frames (~`26.7 fps` up to world entry on 24 GB). Bottlenecks documented in [docs/ROADMAP.md](docs/ROADMAP.md) |
| Memory on 16 to 24 GB Macs | 🟡 Defaults to Xbox Series S (`--low-memory` defaults texture budget to `3072 MiB` up to 24 GB) and enables heap `MTLResidencySet` at `>= 24 GiB` (`16`/`18 GB` keep `useResource` unless `VICTORY_METAL_RESIDENCY_SETS=heap`) |
| Apple Silicon recompilation (no Rosetta) | 🟡 Experimental upstream branch boots intro at 30 fps ([#115](https://github.com/LakshanSivakumar/Native-Victory-macOS/pull/115)); not merged yet |

</details>

## How it works

<p align="center">
  <img src="docs/images/rustory-stack.svg" alt="The game's x86-64 code runs inside Rustory VI, which provides the loader, system calls, GPU host and shader translation. Rosetta 2 runs the code and Metal runs the graphics, on an Apple Silicon Mac." width="100%">
</p>

The game's x86-64 code runs under Rosetta 2. We reimplement the Windows and Xbox system calls it makes, turn the console's graphics commands into Metal, and translate its shaders on the way. Fewer layers than the Wine route means fewer places to break.

## Quick start

You need an Apple Silicon Mac on macOS 15 or newer with about 20 GB free, [rustup](https://rustup.rs) (not Homebrew's `rust`), Apple's free [Metal Shader Converter](https://developer.apple.com/metal/shader-converter/) 3.0 or newer, and **your own copy of the Xbox Series game files**.

```bash
git clone https://github.com/starsix55/rustory-vi.git
```

```bash
cd rustory-vi && tools/macos/native-setup.sh
```

```bash
tools/macos/run-native.sh /path/to/your/game/folder
```

The setup script checks Rosetta, the Xcode command line tools, rustup and the Shader Converter, tells you what's missing, then builds. Point the run script at the folder that holds `game_scarlett_master.exe`: a window opens, stays black for a few seconds, then shows the boot movie and the menus. The log lands in `runs/`.

<details>
<summary>Keyboard controls and flags</summary>

Click the window and the keyboard drives the game's gamepad. The run script also presses Enter for you every two seconds for the first 80 s, to get past the start screen.

| Keys | Pad |
|---|---|
| Enter, Space | A |
| Escape, Backspace | B |
| X, Y | X, Y |
| Arrow keys | D-pad |
| W A S D | left stick |
| Tab | Menu (Start) |
| Q, E | left, right shoulder |
| Z, C | left, right trigger |

**Controllers.** An Xbox pad, a PS4 DualShock 4 or a PS5 DualSense connected to the Mac (USB, or Bluetooth through System Settings → Bluetooth; on a DualShock 4 hold Share and PS until the light bar flashes to pair) drives the gamepad while the window is in front. The keyboard still works alongside it. On a PlayStation pad Cross, Circle, Square and Triangle are A, B, X and Y, Options is Menu, and Share or a touchpad click is View. With several controllers connected, the one you used last wins. The run log names the controller it picked (`controller: drives the pad`); if it says none, check that macOS sees the controller in System Settings → Game Controllers.

Add `--headless` to run without a window, `--seconds 240` to stop after a fixed duration, or `--low-memory` (which caps sampled textures at `3072 MiB` up to 24 GB Macs and defers texture uploads until needed). Both use the selected console profile (`--console series-s` is default up to 24 GB). `tools/macos/tester-report.sh` scrubs user/home paths from the newest log so you can share reports safely.

On macOS, the run stops at the first Metal command-buffer error, after four seconds of unreported GPU work, or when an allocation reaches 75% of Metal's recommended working set. The run log reports these stops as `GPU guard`. The memory limit can end a run while the world is loading.

</details>

Then [tell us how it went](https://github.com/starsix55/rustory-vi/issues/new?template=tester-report.yml). A tester report from your Mac, whatever chip and RAM it has, helps more than you'd think.

## Help us

| 🧪 **Test it** | 🎨 **Graphics & Metal** | 🦀 **Rust & systems** | 🧩 **Compilers** |
|---|---|---|---|
| Run it on your Mac and file a [tester report](https://github.com/starsix55/rustory-vi/issues/new?template=tester-report.yml). No code needed. | Breaking `TITLE` lock contention in `execute_x`, GPU texture detiling, `typed_views` pooling, refused shaders. | Missing system calls, barrier tracking, store-site patching, tests. | Native ARM64 recompilation (`#115`, dropping Rosetta). |

Pull requests are welcome from anyone, under any name. Start with [ROADMAP.md](ROADMAP.md), read [CONTRIBUTING](CONTRIBUTING.md), and ask on [Discord](https://discord.gg/E65kyCNgSS) before starting anything big.

## What this repo adds

Memory, residency, performance optimizations, and shader fixes on top of upstream:

- DirectStorage completion semantics, and keeping file references alive for queued reads
- Sharing host textures that alias the same title memory, and evicting unused ones under a budget (`3072 MiB` default for `--low-memory` up to 24 GB)
- Lazy descriptor-heap realization, default heap `MTLResidencySet` on `>= 24 GiB` Macs, and batched residency removals (`Heap::retired`)
- Lockless `with_list_only` recording for stateless/non-table DX12 list calls, `RwLock<HEAPS>`, batched `copy_simple`, in-place root constants, per-submission `remirror_tables` dedup, and shader/variant caches
- Native Metal texture copies, sparse page-pool Mach VM aliases, plus row-pitch, mip and depth/stencil layout fixes
- RDNA2/GFX10 shader fixes (compressed integer exports, mesh `HALF` inputs, multi-edge join structuring, `pending_masks` / `view_addresses` / `barrier_reads`)
- Memory accounting, `VICTORY_PROFILE` / `VICTORY_TRACE_RESIDENCY` telemetry, and the [backend seam doc](docs/backend-seam.md)

## Credits

Rustory VI exists because other people did the hard part first.

- **[Native VIctory for macOS](https://github.com/LakshanSivakumar/Native-Victory-macOS)** by [LakshanSivakumar](https://github.com/LakshanSivakumar) and contributors: the native macOS port this repo is built on.
- **[VIctory](https://github.com/Marvisak/VIctory)** by Marvisak and contributors: the Xbox Series emulator it all started from.
- **[VIctory for macOS](https://github.com/pragyaangaur/VIctory-macOS)** by Pragyaan Gaur and contributors: the Wine-based Mac route that came first.

Their full commit history is kept in this repository. We also studied design ideas from [Xenia](https://github.com/xenia-project/xenia), [shadPS4](https://github.com/shadps4-emu/shadPS4), [DXMT](https://github.com/3Shain/dxmt) and [XCL](https://github.com/xcl-dev/xcl); [docs/backend-seam.md](docs/backend-seam.md) says what we took and what we didn't. Licensed under the [GPL-3.0](LICENSE).

## Legal

This project contains no game code, assets, keys or Microsoft or Apple SDK files, and never will. You must supply your own legally obtained copy of the game. Do not post game files or links to them in issues or pull requests.

Not affiliated with or endorsed by Rockstar Games, Take-Two Interactive, Microsoft or Apple. All trademarks belong to their owners.
