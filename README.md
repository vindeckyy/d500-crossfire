# D500-CrossFire (`d500-crossfire`)

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Release](https://img.shields.io/badge/release-v2.3.1-0ea5e9.svg)](https://github.com/vindeckyy/d500-crossfire/releases/tag/v2.3.1)
[![Platform](https://img.shields.io/badge/platform-Linux-lightgrey.svg)](#quick-start)
[![Vulkan](https://img.shields.io/badge/Vulkan-1.3%20ICD%20v5-red.svg)](#v23-architecture-highlights)
[![GPUs](https://img.shields.io/badge/fuses-2%C3%97%20AMD%20GCN%201.0-important.svg)](#the-payoff)
[![Speedup](https://img.shields.io/badge/GPU--bound-1.97%C3%97%20FPS-brightgreen.svg)](#the-payoff)

A custom Linux **Virtual Multi-GPU Vulkan ICD driver** (`libvulkan_d500_crossfire.so`) that fuses two AMD FirePro D500 GPUs (GCN 1.0 Tahiti LE, Mac Pro 6,1 — or any identical dual-RADV AMD pair, with dedicated `si_dma` hardware async DMA on GFX6 Southern Islands and automatic pure-Vulkan fallback elsewhere) into a **single virtual Vulkan 1.3 GPU** (`AMD FirePro D500 x2 (CrossFire-VK)`).

It performs **real hardware dual-GPU rendering** — **Alternate Frame Rendering (AFR)** and **Split Frame Rendering (SFR)** — **not** frame generation or interpolation.

**In practice: up to 1.97×–2.08× the frame rate on GPU-bound and streaming workloads, and roughly halved frame time (30.5 ms → 15.4 ms), from the second GPU that is already in the machine.** No upscaling, no frame generation, no lowered settings. Measured numbers, and the conditions where it does *not* help, are in [The payoff](#the-payoff).

## The payoff

Same two GPUs, same settings, **~1.9×–2.0× real frames** — measured on this machine at 1920×1080 (`cf-bench --fullscreen`, pure GDDR5 VRAM + hardware async `si_dma`):

<p align="center">
  <img src="assets/payoff-chart.svg" alt="1080p Raymarcher Throughput — Single vs. Both FirePro D500s" width="100%">
</p>

| GPU-bound (`--iters 128`, AFR) | Mid (`--iters 64`, AFR) | High-FPS (`--iters 24`, AFR / SFR) |
| :---: | :---: | :---: |
| **▲ 1.97×** FPS &nbsp;·&nbsp; **+97%** | **▲ 1.94×** FPS &nbsp;·&nbsp; **+94%** | **▲ 1.93×** FPS &nbsp;·&nbsp; **+93%** |
| 32.8 → **64.6 FPS** | 64.9 → **125.9 FPS** | 168.5 → **324.5 / 323.5 FPS** |
| 30.5 ms → **15.4 ms** p50 *(−49.5%)* | 15.4 ms → **7.9 ms** p50 *(−48.7%)* | 5.87 ms → **3.05 ms** SFR p50 *(−48.0%)* |

> **30.5 ms → 15.4 ms** per frame is the difference between a title that stutters around 33 FPS and one that holds ~65 FPS — delivered strictly by *using the second GPU you already own*, with no upscaling, no frame generation, and no lowered settings. Full `AFR`/`SFR`, `--iters 12`, CPU draw-call, and VRAM streaming numbers are in [Measured Benchmarks](#measured-benchmarks-apple-mac-pro-61--dual-firepro-d500-linux-73--mesa-263-radv).

A title that is CPU-limited or frame-capped will still sit at ~1.0× no matter what the driver does. Every caveat lives in one place: **[Limits & compatibility](#limits--compatibility)**.

## Highlights

- **One GPU as far as your game is concerned.** Both D500s are presented as a
  single Vulkan 1.3 device (`AMD FirePro D500 x2`). No app changes, no per-title
  patches, no launcher hacks.
- **Real rendering, not interpolation.** Whole frames alternate between the GPUs
  (AFR) or each frame is split across both (SFR) — genuine parallel hardware work,
  never frame generation.
- **Works with what you already run.** Native Vulkan 1.0–1.3, DXVK 2.x / Proton 9.0
  (DX8–11), Unity, and OpenGL 4.6 through Mesa Zink in dual-GPU mode — plus automatic
  single-GPU `bufferDeviceAddress` fallback for DXVK 3.x and VKD3D-Proton (DX12).
  Steam `pressure-vessel` / Linux Runtime ready.
- **Diagnosable by design.** FPS logged every 10 s with no configuration, per-GPU
  render/copy/idle telemetry on demand, and a one-command `d500-cf-doctor` that
  tells you *why* something is not working.
- **No daemons, no system library overwrites, fully reversible.** Installs cleanly
  into `~/.local/share/d500-crossfire` and `~/.local/bin`, uses `sudo` only if
  required distro packages are missing, and `d500-cf uninstall` removes all
  session hooks, Flatpak overrides, and user files cleanly (never deleting a git
  checkout).

## Quick start

*Any Linux distro — zero source build required.*

**Runtime requirements:** a 64-bit Linux system with Mesa RADV, `libdrm` (`libdrm_amdgpu`), and **two identical AMD GPUs**. **No compiler, CMake, or `-dev` headers are required** when installing prebuilt releases — and if anything is missing on your distro, `install.sh` detects and installs it automatically.

### Option 1: One-Line Automatic Install (Recommended)

```bash
curl -fsSL https://raw.githubusercontent.com/vindeckyy/d500-crossfire/main/scripts/install.sh | bash
```

### Option 2: From a Release Tarball or Git Clone

Download `d500-crossfire-linux-x86_64.tar.gz` from [GitHub Releases](https://github.com/vindeckyy/d500-crossfire/releases) and run `./install.sh`, or install from a checkout:

```bash
git clone https://github.com/vindeckyy/d500-crossfire.git
cd d500-crossfire
./scripts/install.sh
```

What `install.sh` handles automatically:
1. **Auto-detects your distro, package manager & missing dependencies** (`pacman`, `apt`, `dnf`/`dnf5`, `zypper`, `xbps-install`, `apk`, `emerge`, `eopkg`, NixOS, and immutable desktops like **Bazzite**, **SteamOS**, and **Fedora Silverblue/Kinoite**) and downloads/installs only what is actually missing (including optional 32-bit Mesa RADV when Steam/Wine is present, and `/dev/dri/renderD*` group permissions if needed).
2. **Uses portable prebuilt binaries first** (`GLIBC <= 2.35`, statically linked `libstdc++`/`libgcc`, SHA-256 & `ldd -r` ABI-verified against your host libraries), **seamlessly falling back to an automatic native source build** only if no prebuilt matches your architecture/libc (or when `--from-source` is passed).
3. **Installs into a self-contained XDG user prefix** (`~/.local/share/d500-crossfire` + `~/.local/bin/d500-cf*`), auto-wires your desktop session (`uwsm`, `systemd` `environment.d`, KDE `plasma-workspace/env`, Debian/Ubuntu X11 `~/.xsessionrc`, OpenRC/runit `~/.profile`, and **Flatpak Steam**), and runs a live Vulkan fused-device check.

<details>
<summary><strong>Manual package commands by Linux distro (only if running with <code>--no-install-deps</code>)</strong></summary>

Inspect exact detected runtime and build package commands on any machine with `./scripts/install.sh --print-deps`:

- **Arch / CachyOS / EndeavourOS / Manjaro / Garuda / Artix / Omarchy (`pacman`)**:
  ```bash
  # Runtime only (prebuilt install):
  sudo pacman -S --needed libdrm vulkan-icd-loader vulkan-radeon vulkan-tools
  # Optional 32-bit Steam/Proton fallback (with [multilib] enabled):
  sudo pacman -S --needed lib32-vulkan-icd-loader lib32-vulkan-radeon
  ```
- **Ubuntu / Debian / Linux Mint / Pop!_OS / Zorin (`apt`)**:
  ```bash
  # Runtime only (prebuilt install):
  sudo apt-get update && sudo apt-get install -y libdrm2 libdrm-amdgpu1 libvulkan1 mesa-vulkan-drivers vulkan-tools
  # Optional 32-bit Steam/Proton fallback:
  sudo dpkg --add-architecture i386 && sudo apt-get update && sudo apt-get install -y libvulkan1:i386 mesa-vulkan-drivers:i386
  ```
- **Fedora / Nobara / Ultramarine / RHEL / AlmaLinux / Rocky (`dnf`)**:
  ```bash
  # Runtime only (prebuilt install):
  sudo dnf install -y libdrm vulkan-loader mesa-vulkan-drivers vulkan-tools
  # Optional 32-bit Steam/Proton fallback:
  sudo dnf install -y vulkan-loader.i686 mesa-vulkan-drivers.i686
  ```
- **openSUSE Tumbleweed & Leap (`zypper`)**:
  ```bash
  sudo zypper install -y libdrm2 libdrm_amdgpu1 libvulkan1 libvulkan_radeon vulkan-tools
  sudo zypper install -y libvulkan1-32bit libvulkan_radeon-32bit
  ```
- **Void Linux (`xbps-install`)**:
  ```bash
  sudo xbps-install -Sy libdrm vulkan-loader mesa-vulkan-radeon Vulkan-Tools
  ```
- **Immutable Desktops — Bazzite / SteamOS / Fedora Silverblue & Kinoite**:
  ```bash
  # Prebuilt install works directly in ~/.local with zero root or distrobox setup!
  ./scripts/install.sh
  ```
- **Gentoo / Alpine / Solus / NixOS** (source build auto-handled by `install.sh`, including required `libx11` / `libxcb` / `wayland` WSI headers):
  Run `./scripts/install.sh --print-deps` to view exact build & runtime package commands for your system.
- **Immutable OS source-build fallback**: When `--from-source` is requested on an immutable desktop without host compilers, `install.sh` automatically compiles a portable binary inside an ephemeral `podman` Fedora container (if `podman` is available).

</details>

After `install.sh` finishes:

```bash
# Log out and back in so your running compositor and Steam pick up the new session environment
d500-cf doctor      # confirm everything is live and healthy
```

### Managing the Driver (`d500-cf` CLI & Installer Flags)

| Command | Effect |
|---|---|
| `d500-cf status` | Show active GPUs, `si_dma` support, rendering mode, and session status |
| `d500-cf doctor` | Full health check (`--quiet` / `-q` for exit code `0`/`1` in scripts; zero Python required) |
| `d500-cf mode <afr\|sfr\|single>` | Switch default rendering mode across session configs & Flatpak Steam in one step |
| `d500-cf run [opts] <cmd...>` | Run a single game or Vulkan app on the fused GPU immediately (`--afr`, `--sfr`, `--single`, `--unlock-fps`, `--no-stats`) |
| `d500-cf gl [opts] <cmd...>` | Run an OpenGL 4.6 app routed through Mesa Zink on the fused GPU |
| `d500-cf bench --compare` | Run a 1-GPU (`SINGLE`) vs 2-GPU (`AFR`) 1080p FPS scaling comparison |
| `d500-cf disable` / `d500-cf enable [--mode MODE]` | Toggle global desktop enablement while keeping `d500-cf run` installed |
| `d500-cf update` | Update to the latest GitHub Release or rebuild from latest source |
| `d500-cf uninstall` | Remove all session hooks, Flatpak overrides, and installed user files |

<details>
<summary><strong>Full <code>install.sh</code> flag reference</strong></summary>

| Flag | Effect |
|---|---|
| `--prebuilt` | Use prebuilt binary only (never compile from source) |
| `--from-source`, `--build` | Force a native local C++20/LTO compile (auto-installs build deps if missing) |
| `--portable` | Pass `-DCF_PORTABLE_BINARY=ON` when compiling from source |
| `--tarball <file.tar.gz>` | Install from a downloaded local release archive |
| `--version <vX.Y.Z>` | Install a specific GitHub Release tag instead of `latest` |
| `--update` | Update an existing installation to the latest release or source |
| `--in-place` | Point session hooks directly at this git checkout instead of `~/.local` |
| `--mode <afr\|sfr\|single>` | Set default rendering mode (default: `afr`) |
| `--local-only`, `--no-global` | Install driver & `d500-cf` wrappers without global session hooks |
| `--enable-only` | Enable or refresh global session hooks for an existing install |
| `--disable-session` | Remove global session hooks while keeping installed driver files |
| `--prefix <dir>` | Custom install prefix (default: `~/.local/share/d500-crossfire`) |
| `--bin-dir <dir>` | Custom CLI symlink directory (default: `~/.local/bin`) |
| `--install-deps` | Force distro package installation even if runtime libraries are already present |
| `--no-install-deps` | Never invoke system package managers (check & report only) |
| `-y`, `--yes` | Automatic yes to package installation & permission prompts |
| `--non-interactive` | Never prompt on `/dev/tty` (accepts safe defaults) |
| `--print-deps` | Print detected distro runtime, build & 32-bit package commands without `sudo` |
| `--check` | Verify binary/build, ABI linkage, and unit tests without modifying user files |
| `--force` | Proceed even if fewer than 2 identical AMD GPUs are detected |
| `--uninstall` | Remove session hooks, Flatpak overrides, and installed user files |
| `-v`, `--verbose` | Stream full compiler and package-manager output |

</details>

To try it on one Steam game without enabling it globally, set Steam Launch Options to:

```
~/.local/bin/d500-cf-run %command%
```

> **Note on `vulkaninfo` & background apps:** Desktop compositors (`Hyprland`,
> `Xwayland`), `steam`, browsers, `mpv`, and `vulkaninfo` automatically bypass
> dual-GPU fusion into `SINGLE` mode so background processes never contend for
> peer queues, PCIe `si_dma`, or Tahiti's 1 GiB GART while a game is running.
> That is why `vulkaninfo --summary` reports `CrossFire-VK SINGLE` by default;
> run `D500_CF_FORCE_ALL=1 vulkaninfo --summary` to inspect the fused `AFR`/`SFR`
> device directly.

---

## Choosing a mode: `afr` vs `sfr`

There are two dual-GPU modes, plus `single` as a single-GPU fallback. **Start with
`afr`.** The table is here so the choice is informed, not guessed.

| | `afr` — Alternate Frame Rendering **(default)** | `sfr` — Split Frame Rendering |
|---|---|---|
| Split | whole frame N on one GPU, frame N+1 on the other | every frame halved horizontally; both GPUs render in parallel |
| Cross-GPU traffic | one **full** frame per odd frame (~1.38 ms 2-stage full-duplex `si_dma` @ 1080p) | **half** a frame per frame (~0.91 ms async `si_dma` @ 1080p) |
| Measured 1080p, GPU-bound (`--iters 128`) | **64.6 FPS · p50 15.4 ms** (**1.97×**) | **63.2 FPS · p50 15.7 ms** (**1.93×**) |
| Measured 1080p, High-FPS (`--iters 24`) | **324.5 FPS · avg 3.08 ms** (**1.93×**) | **323.5 FPS · p50 3.05 ms** (**1.92×**) |
| Per-frame latency | one full GPU frame time | **roughly half of one** (sub-single-frame latency!) |
| Characteristic artefact | temporal effects (TAA, SSR, auto-exposure, TAA-style particles) can flicker or ghost, because frame N reads frame N-1 produced on the *other* GPU | possible horizontal seam where full-screen effects sample across the split line; unscissored full-screen vertex work and offscreen shadow/G-buffer passes run on both GPUs (scissored UI/tile draws outside a GPU's half are culled) |

### Pick `afr` when

- You want the highest multi-pass 3D throughput (offscreen shadow/G-buffer passes also alternate cleanly between GPUs instead of running on both).
- The title has few temporal effects, or you can turn them off.
- You are unsure. Start here and only move if something looks wrong.

### Pick `sfr` when

- A title visibly **flickers or ghosts** under AFR and disabling TAA/SSR/auto-exposure
  fixes it but you'd rather keep them on.
- You want the lowest **input-to-photon latency** (~half a single GPU's render time, with hardware async SDMA keeping throughput within a few percent of AFR on single-pass workloads).

`single` is **not** a performance mode — it runs everything on GPU0 so you can A/B
against stock behaviour when diagnosing. See the Troubleshooting section.

### Switching

```bash
# Globally in one command (updates session config + Flatpak Steam):
d500-cf mode sfr

# Or per game, in Steam launch options, without touching anything global:
D500_CF_MODE=sfr %command%
```

Confirm which mode is actually live — the driver logs it on init and repeats it
every 10 s:

```
[d500-cf] Initialized Virtual Dual-GPU ICD | Mode: AFR (Alternate Frame Rendering) | ...
[d500-cf] Enabled Dual-GPU Hardware Async SDMA Engine (si_dma v1.0, rings=0x3/0x3)
[d500-cf] Checked dual-GPU queue submission enabled (sequential + async-cs-wsi-coalesce)
[d500-cf] FPS [AFR (Alternate Frame Rendering)] 64.6 (15.48 ms/frame) | GPU0=... GPU1=...
```

## v2.3 Architecture Highlights

- **Dedicated Dual-GPU Hardware Async SDMA Engine (`si_dma` v1.0, 2-Stage Full-Duplex Pipelined)**: RADV on GFX6 Tahiti only exposes a single Vulkan `GFX` queue, so Vulkan-level cross-GPU copies previously stalled all 24 CUs for ~4.2 ms at ~2.1 GB/s. `src/sdma.cpp` drives Tahiti's dedicated hardware `AMDGPU_HW_IP_DMA` (`si_dma`) engines directly via isolated `libdrm_amdgpu` contexts and `AMDGPU_GEM_CREATE_EXPLICIT_SYNC` same-GPU VRAM bounce buffers, splitting `>= 1 MiB` transfers into 2 full-duplex PCIe Gen3 x16 stages (`D500_CF_SDMA_PIPELINE=1`): GPU1 detiles locally in 240 GB/s GDDR5 VRAM (`0.16 ms` AFR / `0.09 ms` SFR), freeing all 24 CUs immediately while GPU0 `si_dma` begins streaming the first half concurrently with GPU1 `si_dma` writing the second half (`~1.38 ms` end-to-end @ 1080p vs `1.81 ms` sequential)!
- **`CfAsyncQueueWorker`, Intra-Submit `0`-Wait Coalescing & Hardware-Syncobj-Gated `T/2` Pacing (`D500_CF_ASYNC_QUEUE=1`)**: Offloads sequential dual-GPU `DRM_IOCTL_AMDGPU_CS` calls, `si_dma` handoffs, and X11 `vkQueuePresentKHR` onto a dedicated per-queue worker thread (`1 ns` `PR_SET_TIMERSLACK`), reducing render-thread `submit + present` blocking from `1.54–1.95 ms/frame` to **`0.01 ms/frame` (`10 µs`)**. Intra-submit `0`-wait offscreen passes coalesce automatically (`D500_CF_COALESCE_SUBMIT=1`), while background `T/2` odd-frame flushes poll GPU0's `soDone[0]` hardware syncobj (`timeout=0`) so an unsignaled cross-GPU wait is never queued ahead of GPU0's next even-frame 3D passes.
- **`CfMegaArena` Bitmask Sub-Allocator (`D500_CF_MEGA_ARENA=1`)**: Sub-allocates `<= 512 KiB` `HOST_VISIBLE` userptr buffers (`16 KiB` blocks) out of `16 MiB` `MegaUserptrChunk` BOs (`64 MiB` cap) and `<= 128 KiB` non-dedicated `DEVICE_LOCAL` VRAM allocations (`16 KiB` blocks) out of `16 MiB` `MegaVramChunk` BOs (`64 MiB` cap) — collapsing `200+` per-submit kernel `hmm_range_fault()` VMA walks to `1–4` without fragmenting 3 GiB VRAM or Tahiti's 1 GiB GART across multi-match map loads.
- **Predictive Single-GPU Secondary CB Recording & GFX6 Dynamic-State Deduplication**: Records `ONE_TIME_SUBMIT | RENDER_PASS_CONTINUE` secondary command buffers (e.g. Unity `NativeGfxJobs` workers) onto only the predicted AFR GPU (auto-learning `0`- vs `1`-frame worker lead parity) while capturing a compact L1 command tape (`secTape`) that transparently replays onto the peer GPU on any rare misprediction or untaped command. Byte-exact deduplication across `vkCmdSetVertexInputEXT`, 4-set + 8-dynamic-offset `vkCmdBindDescriptorSets`, `vkCmdSetStencilReference`, `vkCmdSetViewport`, `vkCmdSetScissor`, and VB/IB binds eliminates thousands of GFX6 hardware `CONTEXT_REG` context rolls on both GPUs, alongside stack-flattened `vkUpdateDescriptorSetWithTemplate`.
- **Half-Band SFR Transfers, Binary-Search Auto-Balancer & Zero-Area Scissor Draw Culling**: SFR transfers only GPU1's `[splitY .. H)` band into page-aligned bounce offset `0`, balances per-GPU ring busy time with band-proportional binary-search steps across `[16 .. H-16]`, and safely culls graphics draw calls whose clamped SFR scissor has zero area (`D500_CF_SFR_CULL=1`).
- **Idle-TTL & Pressure-Trimmed Slab Pools, Tahiti 1 GiB GART Guard & Asymmetric GPU0 WC-GTT Overflow (`D500_CF_ASYM_SPILL=1`)**: Clamps Tahiti's advertised GTT heap size (`640 MiB`) and budget (`512 MiB`) so engines never treat `gmc_v6_0`'s 1,024 MiB hardware GART as a 16 GiB overflow heap, restricts `VK_IMAGE_TILING_OPTIMAL` images to pure `DEVICE_LOCAL` types (preventing snooped-PCIe CMASK/tile faults), enforces a hard Tahiti GART circuit-breaker (`816/768 MiB`), and spills excess non-RT GPU0 allocations into uncached write-combined GTT while GPU1 uses its free 240 GB/s GDDR5 VRAM (`~2.37 GiB` advertised `VK_EXT_memory_budget`).
- **Exact Dual-GPU Synchronization & Tahiti-Hardened Sequential Submission**: Sequential dual-GPU `vkQueueSubmit` by default on GCN 1.0 Tahiti (hardware-guarded against concurrent dual-GPU `DRM_IOCTL_AMDGPU_CS` on shared `current->mm` `USERPTR` pages), `SYNC_FD` bridge pools, virtual-fence `waitAny`, dual-GPU `vkGetEventStatus`, parallel dual-GPU PSO compilation, and `CfQueryPool` per-query writer tracking.

---

## Measured Benchmarks (Apple Mac Pro 6,1 — Dual FirePro D500, Linux 7.3 + Mesa 26.3 RADV)

All numbers below are measured on the **100% stable shipping Tahiti configuration** (`D500_CF_DIRECT_PEER=0`, pure GDDR5 VRAM rendering + Hardware Async `si_dma` + `D500_CF_PACE=1`, 0 kernel warnings, 4-way SHA-256 bit-exact output):

### 1. Fullscreen 1920×1080 Procedural 3D Raymarcher (`cf-bench --fullscreen`, `IMMEDIATE`)

| Workload (1920×1080) | `SINGLE` (1× D500) | v2.2 `AFR` | **v2.3 `AFR` (Async SDMA)** | v2.2 `SFR` | **v2.3 `SFR` (Async SDMA)** |
|---|---:|---:|---:|---:|---:|
| **Heavy (`--iters 128`)** | 32.76 FPS (`p50 30.36 ms`) | 56.35 FPS (`1.72×`, `p50 17.17`) | **64.58 FPS (`1.97×`, `p50 15.42`, `p95 15.70`)** | 50.76 FPS (`1.55×`, `p50 19.61`) | **63.23 FPS (`1.93×`, `p50 15.72`, `p95 15.81`)** |
| **Mid (`--iters 64`)** | 64.90 FPS (`p50 15.32 ms`) | 100.93 FPS (`1.56×`, `p50 9.64`) | **125.91 FPS (`1.94×`, `p50 7.91`, `p99 8.12`)** | 83.72 FPS (`1.29×`, `p50 11.96`) | **124.09 FPS (`1.91×`, `p50 7.96`, `p99 8.28`)** |
| **High-FPS (`--iters 24`)** | 168.53 FPS (`p50 5.87 ms`) | 202.81 FPS (`1.20×`, `p50 4.84`) | **324.50 FPS (`1.93×`, `avg 3.08 ms`)** | 144.28 FPS (`0.86×`, `p50 6.94`) | **323.47 FPS (`1.92×`, `p50 3.05`, `p99 3.41`)** |
| **Ultra-Fast (`--iters 12`)** | 249.40 FPS (`p50 3.96 ms`) | — | **469.01 FPS (`1.88×`, `avg 2.13 ms`)** | — | **453.45 FPS (`1.82×`, `p50 2.18`, `p99 2.45`)** |

### 2. CPU Command-Recording & Asset-Streaming Stress Benchmarks

| Benchmark | `SINGLE` (1× D500) | v2.2 `AFR` / `SFR` | **v2.3 `AFR`** | **v2.3 `SFR`** |
|---|---:|---:|---:|---:|
| **`cpu_draw_bench --draws 4000`** (20,000 `vkCmd*`/frame) | 76.2 FPS (`0.49 ms` CPU) | 134.9 FPS (`1.32 ms`) / 74.1 FPS (`2.57 ms`) | **148.3 FPS (`1.95×`, `0.49 ms` CPU)** | **143.5 FPS (`1.88×`, `0.57 ms` CPU)** |
| **`alloc_free_stress`** (600f, 1.2 GB VRAM+RAM churn + queries) | 164.5 FPS (`p50 6.04 ms`) | 156.2 FPS (`0.95×`) / 273.8 FPS (`1.66×`) | **342.3 FPS (`2.08×`, `p50 2.89`, `p99 3.61`)** | **343.5 FPS (`2.09×`, `p50 2.82`, `p99 3.69`)** |

- **Pixel Bit-Exactness**: 1920×1080 presented swapchain dumps across `SINGLE`, `AFR` even (`GPU0`), `AFR` odd (`GPU1` + Async SDMA), and `SFR` (`GPU0` + `GPU1` + Async SDMA) produce the **exact same SHA-256 digest** (`9a6ae41f25a7a4d33c590f712020c8e164aecb3b708bbb5bc3f704a29f6f3fb5`).
- **FD & Resize Stability**: 25 consecutive live swapchain recreations + 600 SDMA-presented frames leak **0 file descriptors** (`fdStart=28, fdEnd=28`) and pass 900-frame multi-threaded `cf-unity-stress` torture runs (`9,600` unloaded handles + `1.36M` PSO stress ops) across both AFR and SFR with zero `amdgpu` kernel warnings.

### 3. Unity 6 URP *Combat Master* Replica (`cf-cm-sim --fullscreen`, 1920×1080) & Commercial Steam Gameplay
- **1920×1080 Unity 6 URP Multi-Threaded Replica (`probes/cm_sim_bench.cpp` — 4 `NativeGfxJobs` secondary-CB workers, 3 render passes [Shadow + `B10G11R11` HDR + ACES PostFX], `vkCmdSetVertexInputEXT`, 64 templated descriptor updates + 3 `vkQueueSubmit`s/frame, `1,200–2,000` live BOs)**:

| 1920×1080 URP Workload | Stock `SINGLE` | v2.3.1 `AFR` | **Optimized `SINGLE`** | **Optimized `AFR`** | Gain vs v2.3.1 `AFR` / Stock `SINGLE` |
|---|---:|---:|---:|---:|---:|
| **GPU-Heavy (`3,001` draws, `1,200` BOs, `ALU=14`)** | 147.1 FPS (`6.80 ms`) | 276.8 FPS (`3.61 ms`) | 197.9 FPS (`5.05 ms`) | **386.3 FPS (`2.59 ms`)** | **+39.6% (`1.40×`) / `2.63×` SINGLE** |
| **Balanced URP (`3,001` draws, `1,200` BOs, `ALU=6`)** | 230.0 FPS (`4.35 ms`) | 417.9 FPS (`2.39 ms`) | 307.6 FPS (`3.25 ms`) | **579.7–629.1 FPS (`1.59–1.73 ms`)** | **+39%–51% / `2.52×–2.74×` SINGLE** |
| **10-Player Firefight (`5,601` draws, `2,000` BOs, `q=0.035`)** | 185.7 FPS (`5.38 ms`) | 266.8 FPS (`3.75 ms`) | 288.6 FPS (`3.46 ms`) | **599.4 FPS (`1.67 ms`, `0.01 ms` sub)** | **`2.25×` (+125%) / `3.23×` SINGLE** |
| **High-Draw Low-Fill (`5,601` draws, `2,000` BOs, `q=0.030`)** | — | — | 382.8 FPS (`2.61 ms`) | **710.6–721.4 FPS (`1.39 ms`, `p99 2.19`)** | **`1.88×` Optimized `SINGLE`** |

- **Commercial Steam Game — *Combat Master* (Unity 6 Vulkan)**:
  - **1920×1080**: **96–134 FPS** (`1× D500` baseline) → **147–183 FPS** (`v1.0` AFR) → **200–263 FPS** (`v2.3.1` AFR) → **171–298 FPS sustained in-match (`p50 = 212.4 FPS`, `p90 = 298.1 FPS`, up to `460.0–469.8 FPS` / `2.13 ms/frame` in lobby)** verified across continuous **45+ minute** multi-match sessions (`271` 10-second telemetry windows, flat `GTT=374/237M`, `stalls=0`, zero `Suboptimal memory` downgrades). Set *Combat Master*'s in-game **Max FPS** slider from `240` to **`Unlimited` / `500`** (and optional `D500_CF_MAX_ANISO=4` if you want 4× instead of 16× anisotropic texture fetches on oblique floors/walls) to run uncapped.
  - **2560×1440**: **61–87 FPS** (`1× D500` baseline) → **101–149 FPS** (`v1.0` AFR, +64% to +79%).
- **Self-capped scenes / builds**: When an in-game frame limiter or main-thread cap is active (measured in a capped *Combat Master* session at ~45% per GPU and ~60–68% of one CPU core), frame rate sits at the title's own cap (~1.0×) while per-GPU thermal/power load drops — see [Limits & compatibility](#limits--compatibility).

---

## Building from Source

### Dependencies
- C++20 compiler (`g++` or `clang++`), `cmake` (≥ 3.16), `python3`, `git` (only if `FetchContent` needs to download Vulkan headers)
- Mesa RADV (`vulkan-radeon` / `mesa-vulkan-drivers` / `libvulkan_radeon` / `mesa-vulkan-ati`, plus optional 32-bit RADV for 32-bit games) and `libdrm` (`libdrm_amdgpu` dev headers)
- WSI development headers required by `vulkan.h`: `libx11-dev` (`libX11-devel`), `libxcb1-dev` (`libxcb-devel`), and `libwayland-dev` (`wayland-devel`)
- `vulkan-headers` + `vk.xml` (**Vulkan 1.4+**, optional — CMake automatically fetches Khronos `Vulkan-Headers v1.4.304` when system headers are missing or older, e.g., Ubuntu 24.04 LTS's Vulkan 1.3 package)
- Optional (for `cf-bench` & `cf-unity-stress`): `glslc` (`shaderc`) **or** `glslangValidator` (`glslang` / `glslang-tools`), `vulkan-loader` (`libvulkan-dev` / `vulkan-loader-devel`)

### CMake Options

| Option | Default | Description |
|---|---|---|
| `BUILD_BENCH` | `ON` | Build `cf-bench` + SPIR-V shaders when `glslc`/`glslangValidator`, `xcb`, and `libvulkan` are available |
| `BUILD_TESTING` | `ON` (via `CTest`) | Build GPU-independent `cf-sync-test` (`ctest`), plus opt-in `cf-queue-sync` / `cf-unity-stress` / `cf-cm-sim` targets |
| `CF_PORTABLE_BINARY` | `OFF` | Target baseline `x86-64`, statically link `libstdc++`/`libgcc`, and enable `GLIBC <= 2.35` linker shims (`src/portable_abi.cpp`) |
| `VK_HEADERS_DIR` | *(auto)* | Override path to Vulkan-Headers `include/` directory |
| `VK_XML_PATH` | *(auto)* | Override path to Khronos `vk.xml` registry file |

### Build
```bash
git clone https://github.com/vindeckyy/d500-crossfire.git
cd d500-crossfire
cmake -S . -B build
cmake --build build -j$(nproc)
```
This builds `build/libvulkan_d500_crossfire.so`, generates `d500_crossfire_icd.json`, and auto-detects your distro's 32-bit RADV library (`ELFCLASS32` across `/usr/lib32`, `/usr/lib/i386-linux-gnu`, `/usr/lib`, or `/run/opengl-driver-32/lib`) to generate `radeon_icd_i386.json`.

To build and verify a portable prebuilt release tarball (`GLIBC <= 2.35`, baseline `x86-64`, statically linked `libstdc++`/`libgcc`, `SHA256SUMS`) for distribution or GitHub Releases:
```bash
./scripts/package-release.sh [--version vX.Y.Z] [--out-dir dist]
```
Pushing any `v*` tag (or running the **Release Prebuilt Binaries** GitHub Actions workflow) builds, symbol-audits, tests, and publishes the prebuilt archives to GitHub Releases automatically.

### Verify queue synchronization

The CPU tests use the ICD entry points and a pair of simulated queues. They check signal consumption, fence completion, resource reuse, deferred presentation, and injected failures. They run without a display or Vulkan device.

```bash
cmake -S . -B build -DBUILD_TESTING=ON
cmake --build build --target cf-sync-test
ctest --test-dir build --output-on-failure
```

For hardware testing, `cf-queue-sync` needs a Vulkan 1.3 loader and runs without a window. It checks GPU readback and mixed timeline and binary waits. The optional `cf-unity-stress` target needs the benchmark dependencies and an X11 or Xwayland display. It opens a window and exercises asset unloading, secondary command buffers, query results, and swapchain replacement. Save open work before testing a driver that has caused a system reset.

```bash
cmake --build build --target cf-queue-sync cf-unity-stress cf-cm-sim -j$(nproc)
D500_CF_MODE=afr ./scripts/d500-cf-run ./build/cf-queue-sync
D500_CF_MODE=afr D500_CF_STRESS_FRAMES=900 D500_CF_STATS=1 ./scripts/d500-cf-run ./build/cf-unity-stress
D500_CF_MODE=afr D500_CF_PRESENT_MODE=immediate ./scripts/d500-cf-run ./build/cf-cm-sim --fullscreen --frames 900
```

To build and reproduce the standalone CPU command-recording (`probes/cpu_draw_bench.cpp`) and 1.2 GB VRAM+RAM churn (`probes/alloc_free_stress.cpp`) benchmarks from Table 2:

```bash
VK_INC="$(sed -n 's/^VK_HEADERS_DIR:[^=]*=//p' build/CMakeCache.txt)"
g++ -O3 -std=c++20 ${VK_INC:+-I"$VK_INC"} probes/cpu_draw_bench.cpp -lvulkan -lxcb -o build/cpu_draw_bench
g++ -O3 -std=c++20 ${VK_INC:+-I"$VK_INC"} probes/alloc_free_stress.cpp -lvulkan -lxcb -o build/alloc_free_stress

D500_CF_MODE=afr ./scripts/d500-cf-run ./build/cpu_draw_bench --draws 4000 --frames 300
D500_CF_MODE=afr ./scripts/d500-cf-run ./build/alloc_free_stress
```

Look for `Checked dual-GPU queue submission enabled (sequential + async-cs-wsi-coalesce)` (or `(sequential)` when `D500_CF_ASYNC_QUEUE=0`, or `(parallel)` on non-Tahiti GPUs with `D500_CF_ASYNC_SUBMIT=1`) in stderr or Unity's `Player.log` to confirm the running build. A `Device lost during` message identifies the failed operation, physical GPU, and underlying Vulkan result. An abrupt system restart can prevent the final message from reaching disk.

---

## Usage

### Run a Single App or Game
```bash
# Verify the virtual dual-GPU device (D500_CF_FORCE_ALL=1 overrides vulkaninfo's SINGLE-mode utility bypass)
D500_CF_FORCE_ALL=1 d500-cf run vulkaninfo --summary

# Run a Vulkan app in AFR (default) or SFR mode with optional wrapper flags
# (not sure which? see "Choosing a mode" above for measured trade-offs)
d500-cf run vkcube --present_mode 0
d500-cf run --sfr --unlock-fps --no-stats vkcube --present_mode 0

# Run an OpenGL 4.6 app routed through Mesa Zink (MESA_LOADER_DRIVER_OVERRIDE=zink) -> CrossFire-VK
d500-cf gl glxgears
```
> When running directly from an uninstalled git checkout, replace `d500-cf run` / `d500-cf gl` with `./scripts/d500-cf-run` / `./scripts/d500-cf-gl`.

Wrapper flags supported by `d500-cf-run` (and `d500-cf run` / `d500-cf gl`): `--mode <afr|sfr|single>`, `--afr`, `--sfr`, `--single`, `--unlock-fps` (`--immediate`), `--stats`, and `--no-stats` (`--quiet`). Place wrapper flags before the command (or use `--` before a command with its own flags).

### Steam Launch Options
If you ran `install.sh` and logged out and back in, **no Steam launch options are required** (`D500_CF_MODE=afr` and `D500_CF_PACE=1` are already active session-wide; remember to use **Proton 9.0** / DXVK 2.x for DX8–11 titles).

If you installed with `--local-only` (or if a Steam `pressure-vessel` container cannot see your session manifest), wrap the game command:
```bash
~/.local/bin/d500-cf-run %command%
```
To override VSync (unlock FPS) or select `sfr` / `single` per game:
```bash
D500_CF_PRESENT_MODE=immediate %command%
D500_CF_MODE=sfr %command%
```

**Flatpak Steam (`com.valvesoftware.Steam`)**: `install.sh` and `d500-cf mode` **automatically configure and update** Flatpak Steam overrides when Flatpak Steam is detected. If you need to apply it manually (or point at a git checkout):
```bash
flatpak override --user \
  --filesystem="$HOME/.local/share/d500-crossfire:ro" \
  --env=VK_DRIVER_FILES="$HOME/.local/share/d500-crossfire/d500_crossfire_icd.json:$HOME/.local/share/d500-crossfire/radeon_icd_i386.json" \
  --env=NODEVICE_SELECT=1 \
  --env=MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE=1 \
  --env=D500_CF_MODE=afr \
  --env=D500_CF_PACE=1 \
  com.valvesoftware.Steam
```

### Run the Built-In Benchmark
```bash
# Quick 1-GPU (SINGLE) vs 2-GPU (AFR) comparison (works with prebuilt installs too!)
d500-cf bench --compare

# Custom parameters (flags: --width, --height, --iters, --frames, --warmup, --lag, --fixed-time, --fullscreen, --gpu, --spv-dir)
d500-cf run --afr ./build/cf-bench --fullscreen --iters 128 --frames 160
d500-cf run --sfr ./build/cf-bench --fullscreen --iters 128 --frames 160
```

### Global Desktop Enablement (Optional)
Use `d500-cf enable [--mode afr|sfr|single]` and `d500-cf disable` to toggle global session hooks automatically (`uwsm`, `systemd` `environment.d`, KDE Plasma, X11 `~/.xsessionrc`, OpenRC/runit `~/.profile`, and Flatpak Steam), or export manually:
```bash
export VK_DRIVER_FILES="$HOME/.local/share/d500-crossfire/d500_crossfire_icd.json:$HOME/.local/share/d500-crossfire/radeon_icd_i386.json"
export VK_ICD_FILENAMES="$VK_DRIVER_FILES"
export NODEVICE_SELECT=1
export MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE=1
export D500_CF_MODE=afr
export D500_CF_PACE=1
export D500_CF_STATS=0
```

---

## Configuration Environment Variables

| Variable | Default | Description |
|---|---|---|
| `D500_CF_MODE` | `afr` | `afr` (Alternate Frame Rendering — highest FPS), `sfr` (Split Frame Rendering — lower single-frame latency, can flicker less with temporal effects), or `single` (GPU0 baseline, for A/B diagnosis). **See [Choosing a mode](#choosing-a-mode-afr-vs-sfr)** for measured numbers and when to pick each. |
| `D500_CF_FORCE_ALL` | `0` | `1` disables the utility-process auto-bypass (`vulkaninfo`, `Hyprland`, `Xwayland`, `steam`, `steamwebhelper`, browsers, `mpv`, etc.) so *every* process gets the fused dual-GPU device instead of lightweight `SINGLE` pass-through. |
| `D500_CF_SDMA` | `1` | `1` offloads cross-GPU PCIe transfers onto GFX6 Southern Islands' dedicated hardware `si_dma` v1.x engines (~9.94 GB/s, 0 GFX CU stalls) using `AMDGPU_GEM_CREATE_EXPLICIT_SYNC` local VRAM bounce buffers; `0` (or non-GFX6 DMA IP) falls back to pure-Vulkan userptr copies. |
| `D500_CF_SDMA_PIPELINE` | `1` | `1` splits `>= 1 MiB` `si_dma` transfers into 2 full-duplex PCIe Gen3 x16 pipelined stages (`~1.81 ms -> ~1.38 ms` @ 1080p); `0` uses single-stage sequential DMA. |
| `D500_CF_MEGA_ARENA` | `1` | `1` sub-allocates `<= 512 KiB` `HOST_VISIBLE` userptr allocations out of `16 MiB` mega-chunks (`64 MiB` cap) and `<= 128 KiB` non-dedicated `DEVICE_LOCAL` allocations out of `16 MiB` mega-VRAM chunks (`64 MiB` cap), collapsing per-submit kernel `hmm_range_fault()` and `global_bo_list` overhead; `0` uses individual slab allocations. |
| `D500_CF_ASYNC_QUEUE` | `1` | `1` offloads sequential dual-GPU `vkQueueSubmit`, `si_dma` handoff, and `vkQueuePresentKHR` onto a dedicated per-queue worker thread (`0.01 ms` render-thread submit+present cost, hardware `soDone[0]` syncobj-gated `T/2` pacing); `0` submits synchronously on the caller thread. |
| `D500_CF_COALESCE_SUBMIT` | `1` | `1` merges consecutive `0`-wait intra-`vkQueueSubmit` batches targeting the same GPU into a single `DRM_IOCTL_AMDGPU_CS` call; `0` dispatches each `VkSubmitInfo` separately. |
| `D500_CF_ASYM_SPILL` | `1` | `1` spills non-RT `DEVICE_LOCAL` allocations on display-driving GPU0 into uncached WC GTT when GPU0 VRAM fills ahead of headless GPU1, advertising up to `~2.24 GiB` `VK_EXT_memory_budget`; `0` disables WC-GTT overflow. |
| `D500_CF_MAX_ANISO` | `0` | Opt-in competitive anisotropy cap: `0` preserves application `maxAnisotropy` untouched (default); `1` disables sampler anisotropy; `2..16` clamps `VkSamplerCreateInfo::maxAnisotropy` to reduce GFX6 Tahiti TMU quad fetches on 16× anisotropic materials. |
| `D500_CF_DIRECT_PEER` | `0` | `0` renders peer frames in local VRAM. Direct host-backed rendering is disabled by default on Tahiti. |
| `D500_CF_OVERLAP_COPY` | `1` | `1` pipelines the odd-frame GPU0 retile and WSI flip with GPU0's next frame while `si_dma` streams across PCIe in parallel. |
| `D500_CF_ASYNC_SUBMIT` | `0` | `0` submits paired RADV batches sequentially (hardware-guarded on GCN 1.0 Tahiti to avoid concurrent dual-GPU `DRM_IOCTL_AMDGPU_CS` on shared `USERPTR` pages); `1` enables parallel worker submission on non-Tahiti GPUs. |
| `D500_CF_USERPTR_HOST` | `1` | `1` shares `HOST_VISIBLE` allocations via `16 MiB`-chunk `CfMegaArena` (`64 MiB` cap) + `48 MiB` pinned `MADV_DONTFORK` `USERPTR` pool (with `180`-frame idle-TTL, `384 MiB` GTT pressure trimming, and `816/768 MiB` Tahiti 1 GiB GART circuit-breaker); `0` forces the GTT shadow-sync fallback path. |
| `D500_CF_THP` | `0` | `0` uses 4KB-page `MADV_DONTFORK` userptr VMAs (prevents `khugepaged` PTE collapse on GCN 1.0); `1` enables 2MB THP |
| `D500_CF_SINGLE_RECORD` | `1` | `1` enables single-GPU AFR command recording on `ONE_TIME_SUBMIT` primary CBs and predictive single-GPU `ONE_TIME_SUBMIT \| RENDER_PASS_CONTINUE` secondary CBs (with self-healing L1 command tape fallback); `0` forces dual recording |
| `D500_CF_SFR_DYNAMIC` | `1` | `1` auto-balances SFR horizontal split using GPU0/GPU1 hardware timestamps (binary-search band subdivision); `0` uses static `D500_CF_SPLIT` |
| `D500_CF_SFR_CULL` | `1` | `1` culls SFR graphics draw calls whose clamped per-GPU scissor has zero area (when the bound pipeline has no pre-rasterization storage writes, queries, or transform feedback). |
| `D500_CF_SPLIT` | `0.5` | Initial/static horizontal split ratio for SFR (`0.1`–`0.9`; setting it disables auto-balance unless `D500_CF_SFR_DYNAMIC=1`) |
| `D500_CF_MIN_IMAGES` | `5` | Minimum swapchain image count, requested in **both** dual-GPU modes (`2`–`8`, clamped to `maxImageCount`). |
| `D500_CF_PACE` | `1` | `1` paces AFR odd frames to half-period spacing using a CPU-budget-aware deadline (tightens `p50`/`p95`/`p99` without throttling CPU-heavy frames). |
| `D500_CF_PACE_FACTOR` | `0.49` | Pacer target spacing as a fraction of the even-frame period (`0.20`–`1.00`). |
| `D500_CF_AFR_WEIGHT` | `0.5` | Share of AFR frames rendered by GPU0 (`0.05`–`1.0`). `0.5` is exact alternation; breaking 1:1 alternation lowers throughput because each GPU1 odd-frame handoff pairs directly with the following GPU0 present. Diagnostic only. |
| `D500_CF_DESC_REUSE_WAIT` | `1` | Waits for in-flight completion of the specific `VkDescriptorSet` being overwritten before `vkUpdateDescriptorSets` / `vkUpdateDescriptorSetWithTemplate` mutates descriptor memory (zero false stalls on unrelated sets sharing the same `VkDescriptorPool`). |
| `D500_CF_XFER_UNCACHED` | `1` | Pure-Vulkan fallback only (`D500_CF_SDMA=0`): prefers an uncached host memory type for `xferBuf`, falling back to `HOST_CACHED` when RADV offers no uncached `USERPTR` type. Ignored when `D500_CF_SDMA=1`. |
| `D500_CF_XFER_DMABUF` | `0` | Pure-Vulkan fallback only (`D500_CF_SDMA=0`): uses a `VK_EXT_external_memory_dma_buf` staging buffer instead of imported host pages. Kept `0` to avoid cross-GPU TTM ping-pong migration; ignored when `D500_CF_SDMA=1`. |
| `D500_CF_PRESENT_MODE` | *(app default)* | Override swapchain present mode: `immediate` (`0`), `mailbox` (`1`), or `fifo` (`2`). |
| `D500_CF_HAZARD_SYNC` | `0` | `1` copies dirty inter-frame render targets across PCIe when cross-GPU reads are detected. |
| `D500_CF_BDA` | `0` | Experimental: `1` forces `bufferDeviceAddress = VK_TRUE` in `afr`/`sfr` modes (`single` mode already advertises BDA automatically). Unsafe for general dual-GPU rendering because ~50% of mirrored buffers get distinct GPU0/GPU1 VAs. |
| `D500_CF_BDA_PROBE` | `0` | `1` logs whether GPU0 and GPU1 return identical `vkGetBufferDeviceAddress` values for each mirrored buffer. |
| `D500_CF_STATS` | `0` (`1` in wrapper) | `1` logs the full 1 Hz breakdown (FPS, GPU0/GPU1 counts, per-GPU render/copy/idle-gap, CPU acquire/present cost). **A one-line `FPS [mode] N (M ms/frame)` report is logged every 10 s regardless**, so a frame rate always reaches the log. Does not perturb `D500_CF_HAZARD_SYNC`. |
| `D500_CF_DUMP_FRAME` | `-1` | Frame index (`>= 0`) to capture from GPU0's presented swapchain image as a binary PPM (`P6`) image; requires `D500_CF_DUMP_PATH`. |
| `D500_CF_DUMP_PATH` | *(empty)* | Output file path for `D500_CF_DUMP_FRAME` (e.g. `D500_CF_DUMP_FRAME=120 D500_CF_DUMP_PATH=/tmp/frame120.ppm`). |
| `D500_CF_RADV_PATH` | *(auto)* | Explicit override path to `libvulkan_radeon.so`. |
| `D500_CF_DEBUG` | `0` | `1` enables verbose ICD debug logging (including dynamic SFR split adjustments and SDMA slot setup). |
| `D500_CF_STRESS_FRAMES` | `300` | Test harness only: total frame count executed by `build/cf-unity-stress`. |
| `D500_CF_FORCE_GTT0_SPILL` | `0` | Test harness only: `1` forces non-RT GPU0 `DEVICE_LOCAL` allocations onto the asymmetric WC-GTT overflow path regardless of current VRAM headroom. |

> **Lab-Only Tahiti Hardware Guard Overrides (Do Not Enable on Mac Pro 6,1 / GCN 1.0 Tahiti):**
> `D500_CF_FORCE_TAHITI_DIRECT_PEER=1` and `D500_CF_FORCE_TAHITI_ASYNC_SUBMIT=1` exist solely for kernel/hardware fault reproduction probes (`src/swapchain.cpp`, `src/instance.cpp`). On Tahiti (`0x6780..0x679f`), coherent-snooped PCIe CB/CMASK writes and concurrent dual-GPU `DRM_IOCTL_AMDGPU_CS` on shared `current->mm` `USERPTR` pages trigger PCIe completion timeouts and Apple SMC `MSSD=-2` hard resets. Leave both unset (`0`).

### Installer, CLI & Packaging Environment Variables

| Variable | Default | Description |
|---|---|---|
| `D500_CF_PREFIX` | *(auto)* | Override installed driver prefix lookup for `d500-cf` and `d500-cf-run`. |
| `D500_CF_REPO` | `vindeckyy/d500-crossfire` | GitHub `owner/repo` used by `install.sh` when fetching releases or source archives. |
| `D500_CF_BRANCH` | `main` | Branch name used by `install.sh` when falling back to a source archive download. |
| `D500_CF_RELEASE_BASE_URL` | *(GitHub Releases)* | Override base URL (e.g. local mirror or `file://` path) for prebuilt tarball + `SHA256SUMS`. |
| `D500_CF_SKIP_LIVE_SESSION` | `0` | `1` prevents `install.sh` from touching live `systemctl --user`, D-Bus, or Flatpak state. |
| `CF_BENCH_SPV_DIR` | *(auto relative to binary)* | Override directory containing `shader.vert.spv` and `shader.frag.spv` for `cf-bench`. |
| `CF_MAX_GLIBC_MINOR` | `35` | Maximum allowed `GLIBC_2.x` symbol version enforced by `scripts/package-release.sh`. |

> **Automatic RADV & X11 WSI safety variables:** On initialization, `src/icd_entry.cpp` automatically appends `zerovram` to `RADV_DEBUG` and sets `radv_wait_for_vm_map_updates=true` and `vk_x11_ignore_suboptimal=true` (if unset) to guarantee zero-cleared VRAM BOs, synchronous GPUVM map updates on GCN 1.0 Tahiti, and zero Xwayland `VK_SUBOPTIMAL_KHR` swapchain recreation storms. Any resulting Mesa notice (`RADV_DEBUG=zerovram is deprecated` or `default value of option ... overridden by environment`) is expected and harmless.

---

## Limits & compatibility

Transparent multi-GPU rendering delivers strong real FPS gains on GPU-bound Vulkan 1.0–1.3, DXVK 2.x (DX8–11), Unity, and Mesa Zink (OpenGL 4.6) titles, while respecting the physical boundaries of dual-GPU rendering:

- **Temporal inter-frame effects (TAA, FSR/XeSS, SSR/SSAO history, auto-exposure, GPU ping-pong particles)**: Frame $N$ reads Frame $N-1$'s render targets. In AFR, disabling TAA in-game, enabling `D500_CF_HAZARD_SYNC=1`, or switching to `D500_CF_MODE=sfr` mitigates flicker.
- **Cross-seam screen-space post-FX in SFR**: Full-screen blur/bloom/DOF sampling across `y = splitY` can create a visible midline seam. While `D500_CF_SFR_CULL=1` skips swapchain draws whose scissor lies wholly outside a GPU's half, unscissored full-screen geometry and offscreen shadow/G-buffer passes still execute on both GPUs.
- **DX12 (`VKD3D-Proton`) & DXVK 3.x (`VK_KHR_buffer_device_address`)**: Raw 64-bit GPU virtual addresses passed into shaders differ across two independent DRM devices (~50% VA mismatch rate across mirrored buffers) without kernel VA-pinning. The ICD advertises `bufferDeviceAddress = VK_FALSE` in `afr`/`sfr` modes (use **Proton 9.0 / DXVK 2.x** for dual-GPU DX8–11) and automatically advertises `bufferDeviceAddress = VK_TRUE` in `D500_CF_MODE=single` so DXVK 3.x and VKD3D-Proton titles can still run on GPU0.
- **Hardware scope (`si_dma` vs generic dual-RADV)**: Core dual-GPU fusion (`USERPTR` pools, AFR/SFR command router, `SYNC_FD` semaphore bridges, pure-Vulkan transfer fallback) runs on any two identical AMD RADV GPUs (preferring Mac Pro 6,1 PCI bus `06:00.0` or the first enumerated discrete GPU for WSI display). The ~9.94 GB/s hardware async DMA engine (`src/sdma.cpp`) specifically targets **GFX6 / GCN 1.0 Southern Islands `si_dma` v1.x** (FirePro D300/D500/D700, HD 7950/7970/7990, R9 280X) and automatically falls back to pure-Vulkan transfers on newer DMA IP versions.
- **Wayland / Hyprland fullscreen VSync**: If `render:direct_scanout = 1` with `allow_tearing = false`, fullscreen games may still sync to the monitor's DRM CRTC refresh rate until direct scanout is disabled or tearing is enabled.
- **Cross-GPU frame handoff is now offloaded to 2-stage full-duplex `si_dma` hardware (~0.32 ms 3D ring cost @ 1080p)**: With `D500_CF_SDMA=1` and `D500_CF_SDMA_PIPELINE=1` (defaults), GPU1 and GPU0 each spend only ~0.16 ms (`~0.10 ms` in SFR) on local 240 GB/s GDDR5 VRAM detile/retile while Tahiti's dedicated async DMA engines pipeline the frame across full-duplex PCIe 3.0 x16 (`~1.38 ms` @ 1080p) in parallel with shading, raising the 1080p dual-GPU ceiling past **469–720+ FPS**.
- **Frame-capped or CPU-bound titles will not benefit**: if the GPU, the CPU and the game's main thread are all well under 100% at once, the title is capping itself and dual-GPU scaling cannot lift it. Measured on *Combat Master*: ~45% per GPU, main thread ~60–68% of one core.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the complete technical deep dive, `amdgpu` `dma_resv` & PCIe bandwidth probe evidence, and synchronization model.

---

## Repository Structure

```
├── .github/workflows/        # Automated CI & prebuilt GitHub Release workflows (ci.yml, release.yml)
├── assets/                   # Responsive SVG benchmark chart for README (payoff-chart.svg)
├── ARCHITECTURE.md           # Full v2.3.1 architecture, hardware SDMA findings & safety model
├── CMakeLists.txt            # Cross-distro CMake build (portable static-stdlib mode, LTO, auto Vulkan-Headers)
├── shell.nix                 # Ready-to-use NixOS build & runtime development shell
├── d500_crossfire_icd.json.in# Template for generated 64-bit ICD manifest
├── radeon_icd_i386.json      # Auto-generated 32-bit RADV fallback manifest (multiarch/lib32/lib/NixOS)
├── scripts/
│   ├── install.sh            # Zero-compile prebuilt + auto-deps + source-fallback installer (curl|bash ready)
│   ├── d500-cf               # Unified management CLI (status, mode, doctor, run, gl, bench, update, uninstall)
│   ├── d500-cf-doctor        # Zero-Python health & environment diagnostics across desktops/distros
│   ├── d500-cf-run           # Vulkan / Proton / Steam launch wrapper (--mode, --unlock-fps, --no-stats)
│   ├── d500-cf-gl            # OpenGL-via-Zink launch wrapper
│   ├── package-release.sh    # Portable release builder, GLIBC/ELF symbol auditor & tarball packager
│   ├── gen_dispatch.py       # Khronos vk.xml -> O(log N) C++ dispatch & handle-unwrapper generator
│   └── detect_radv_icd.py    # ELFCLASS64/32 RADV library & manifest detector across all distros
├── src/
│   ├── cf_internal.h         # Virtual handles, arena allocator, config & telemetry
│   ├── icd_entry.cpp         # ICD v5 loader entry points & RADV loader
│   ├── instance.cpp          # Dual-GPU fusion, PCI display selection, SDMA init & PSO worker
│   ├── memory.cpp            # 64 MiB MegaArenas, 48 MiB USERPTR/VRAM pools, 1 GiB GART guard & GPU0 WC-GTT spill
│   ├── resources.cpp         # Mirrored resources, OPTIMAL-image VRAM mask, templated descriptors & PSO compile
│   ├── cmdbuf.cpp            # Single-GPU primary + predictive taped secondary AFR recorder, GFX6 dedup & SFR cull
│   ├── sync.cpp              # CfAsyncQueueWorker, intra-submit coalescing, AFR/SFR routing & SYNC_FD bridges
│   ├── sdma.h / sdma.cpp     # 2-stage full-duplex GFX6 si_dma hardware async DMA engine (libdrm_amdgpu)
│   ├── swapchain.cpp         # Async-SDMA peer swapchain, syncobj-gated T/2 AFR pacer & SFR balancer
│   ├── portable_abi.cpp      # GLIBC <= 2.35 portable linker shims for static libstdc++ release builds
│   └── icd.map               # ELF symbol visibility map
├── tests/                    # GPU-independent queue, MegaArena, predictive Sec-CB, async worker & GART guard tests
├── bench/                    # Fullscreen 3D raymarcher scaling benchmark (cf-bench)
└── probes/                   # Unity 6 URP replica (cm_sim_bench / cf-cm-sim), hardware interop, PCIe BW & stress probes
```


---

## Troubleshooting

Start with `d500-cf doctor` (or `./scripts/d500-cf-doctor` from a checkout) — it requires no Python and checks all of the below automatically (including querying the fused `AFR`/`SFR` device with `D500_CF_FORCE_ALL=1`).

**`vulkaninfo` says `CrossFire-VK SINGLE` even though `D500_CF_MODE=afr`.**
That is intentional: `vulkaninfo` (along with `Hyprland`, `Xwayland`, `steam`,
browsers, and media players) is on the utility-process auto-bypass list in
`src/icd_entry.cpp` so diagnostic and desktop tools never allocate peer swapchain
or `si_dma` resources. Run `D500_CF_FORCE_ALL=1 vulkaninfo --summary` to query
the `CrossFire-VK AFR` / `SFR` device directly; games are unaffected and run in
your configured dual-GPU mode.

**`vulkaninfo` still shows stock RADV / the game ignores the driver.**
The ICD manifest must point at a library that exists. Check with
`d500-cf doctor`, or directly:
`cat ~/.local/share/d500-crossfire/d500_crossfire_icd.json` (or `d500_crossfire_icd.json`
in a git checkout). If you moved the install or build directory, re-run
`d500-cf update` or `install.sh`.

**Enabled it globally but a game still uses stock RADV.** Steam's
`SteamLinuxRuntime` (pressure-vessel) rewrites `VK_DRIVER_FILES` into its own
override namespace. If the manifest is not reachable there, use the wrapper
(`~/.local/bin/d500-cf-run %command%` or `/path/to/d500-crossfire/scripts/d500-cf-run %command%`)
as the Steam launch option instead.

**Laggy and stuttery even though the FPS number looks fine.** This is frame
pacing, not throughput: frames arrive in bursts. `D500_CF_PACE` must be `1`
(the default since v2.1.5). If your config file says `1` but the compositor
session still exports `0`, you have not logged out since editing it — a running
compositor keeps its environment forever. Override per game meanwhile:
`D500_CF_PACE=1 %command%`.

**A `*.bak` in `~/.config/uwsm/env.d/` silently overrides your settings.** uwsm
sources *every* file in that directory in filename order, so a backup wins if it
sorts later. Keep backups outside it (e.g. `~/.config/d500-crossfire-backups/`).
`d500-cf-doctor` reports this explicitly.

**Low FPS and nothing is saturated.** Check whether the *game* is the limit: if
GPU, CPU and the main thread are all well under 100% simultaneously, the title is
frame-capping itself. Per-GPU engine time is readable from
`/proc/<pid>/fdinfo` (`drm-engine-gfx`). Also see the CPU-bound/SFR notes in
[ARCHITECTURE.md](ARCHITECTURE.md) §5.

**SFR is slower than AFR on multi-pass 3D titles.** Single-pass swapchain workloads now scale nearly identically in both modes (`63.2` vs `64.6 FPS` heavy, `318.1` vs `315.5 FPS` light) thanks to hardware async `si_dma` half-band transfers (`~0.43 ms`) and zero-area scissor culling. However, in titles with heavy offscreen shadow, G-buffer, or compute passes, SFR must run those offscreen passes on **both** GPUs whereas AFR alternates entire frames (including offscreen passes) between GPUs — see [Choosing a mode](#choosing-a-mode-afr-vs-sfr).

**A game refuses to start with "No adapters found" / "requires Vulkan 1.3".**
DXVK 3.x requires `bufferDeviceAddress`, which this ICD cannot offer coherently
across two devices: measured, **50% of mirrored buffers get a different device
address on GPU0 than on GPU1** (`0x101379000` vs `0x101386000`), so a shader on
one GPU would read the other's memory. Two ways out:

- **Run that title in `single` mode** (`D500_CF_MODE=single`). All work runs on
  GPU0, so only GPU0's addresses are ever used and BDA becomes coherent — the ICD
  therefore advertises `bufferDeviceAddress` automatically in `single` mode and
  DXVK 3.x initialises. You lose the second GPU, but the game runs.
- **Use a Proton/DXVK build with DXVK 2.x**, which does not require BDA. Verified
  working: **Proton 9.0 ships DXVK 2.5.1**, which still has no BDA requirement, and
  a DX11 title loads and runs on the fused device with it. DXVK 2.3.1 was also
  confirmed to enumerate the fused device correctly. Anything bundling DXVK 3.x
  (including current Proton Experimental) will refuse.

*Guild Wars 2* is an example of this: it is DX11 via DXVK 3.2.1, and it launches
and runs with `D500_CF_MODE=single`. There is no dual-GPU benefit for it because
DXVK 3 cannot use the fused device at all.

**Screen goes black, artefacts, or the machine hard-reboots.** Stop and read the
next section. Do not set `D500_CF_DIRECT_PEER=1`; that path is disabled on Tahiti
precisely because it trips the Apple SMC reset.

**Harmless Mesa warnings on stderr (`RADV_DEBUG=zerovram is deprecated`, `radv_wait_for_vm_map_updates overridden`, `vk_x11_ignore_suboptimal overridden`).**
`src/icd_entry.cpp` intentionally enables all three options so newly allocated VRAM BOs
are zero-cleared, GPUVM page-table updates complete synchronously on GCN 1.0
Tahiti before cross-GPU `USERPTR` / `SYNC_FD` submissions run, and Xwayland
`VK_SUBOPTIMAL_KHR` notices do not trigger per-frame swapchain recreations. No action is needed.

**Investigating a crash / silent reboot.** The driver logs
`FPS [mode] N (M ms/frame)` every 10 s by default, and `D500_CF_STATS=1` gives a
1 Hz breakdown including per-GPU render/copy/idle and CPU present cost. If the
whole machine dies silently, boot with `amdgpu.lockup_timeout=1000 amdgpu.gpu_recovery=0`
so a hung ring reaches the kernel log instead of triggering an unlogged reset,
optionally run a persistent `gpu-crash-log.service` breadcrumb sampler (see
[ARCHITECTURE.md](ARCHITECTURE.md) §4), and inspect `journalctl -k -b -1` after
reboot.

---

## License

[MIT](LICENSE)
