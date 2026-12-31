# D500-CrossFire (`d500-crossfire`)

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-Linux-lightgrey.svg)](#quick-start)
[![Vulkan](https://img.shields.io/badge/Vulkan-1.3%20ICD%20v5-red.svg)](#v22-architecture-highlights)
[![GPUs](https://img.shields.io/badge/fuses-2%C3%97%20AMD%20GCN%201.0-important.svg)](#the-payoff)
[![Speedup](https://img.shields.io/badge/GPU--bound-1.72%C3%97%20FPS-brightgreen.svg)](#the-payoff)

A custom Linux **Virtual Multi-GPU Vulkan ICD driver** (`libvulkan_d500_crossfire.so`) that fuses two AMD FirePro D500 GPUs (GCN 1.0 Tahiti LE, Mac Pro 6,1 — or any identical dual-RADV AMD setup) into a **single virtual Vulkan 1.3 GPU** (`AMD FirePro D500 x2 (CrossFire-VK)`).

It performs **real hardware dual-GPU rendering** — **Alternate Frame Rendering (AFR)** and **Split Frame Rendering (SFR)** — **not** frame generation or interpolation.

**In practice: about 1.7× the frame rate on GPU-bound titles, and roughly halved frame time (30.5 ms → 17.2 ms), from the second GPU that is already in the machine.** No upscaling, no frame generation, no lowered settings. Measured numbers, and the conditions where it does *not* help, are in [The payoff](#the-payoff).

## The payoff

Same two GPUs, same game settings, **~1.7× the frames** — measured on this exact
machine, 1920×1080, stock RADV vs CrossFire-VK:

```
GPU-bound workload (cf-bench, --iters 128)
  single D500    ████████████████                32.8 FPS    30.5 ms/frame
  both D500s     ███████████████████████████     56.4 FPS    17.2 ms/frame   ▲ 1.72x

Light workload (--iters 24)
  single D500    ██████████████████████          168.7 FPS    5.93 ms/frame
  both D500s     ██████████████████████████      202.4 FPS    4.94 ms/frame   ▲ 1.20x
```

30.5 ms → **17.2 ms** per frame is the difference between a title that stutters
around 33 FPS and one that holds ~56 FPS. That is a class change, not a tweak —
and it comes from *using the second GPU you already own*, not from upscaling,
frame generation, or lowered settings.

That is the GPU-bound case, which is where dual-GPU rendering pays. Light
workloads gain less (~1.2×) because a fixed handoff cost dominates once frames
get cheap, and a title that is CPU-limited or frame-capped will sit at ~1.0× no
matter what the driver does. Every caveat lives in one place: **[Limits &
compatibility](#limits--compatibility)**.

## Highlights

- **One GPU as far as your game is concerned.** Both D500s are presented as a
  single Vulkan 1.3 device (`AMD FirePro D500 x2`). No app changes, no per-title
  patches, no launcher hacks.
- **Real rendering, not interpolation.** Whole frames alternate between the GPUs
  (AFR) or each frame is split across both (SFR) — genuine parallel hardware work,
  never frame generation.
- **Works with what you already run.** Vulkan, DXVK (DX8–11), VKD3D-Proton (DX12),
  Unity, and OpenGL through Mesa Zink. Steam `pressure-vessel` / Linux Runtime ready.
- **Diagnosable by design.** FPS logged every 10 s with no configuration, per-GPU
  render/copy/idle telemetry on demand, and a one-command `d500-cf-doctor` that
  tells you *why* something is not working.
- **No root, no daemons, no permanent changes.** User-level install, one file to
  write and one file to delete. `--uninstall` reverts to stock RADV.

## Quick start

**Requirements:** a 64-bit Linux with Mesa RADV, `cmake` + a C++20 compiler, and **two identical AMD GPUs**. On Arch:

```bash
sudo pacman -S --needed base-devel cmake python vulkan-icd-loader vulkan-radeon
```

Then, as your normal user (**no sudo**):

```bash
git clone https://github.com/vindeckyy/d500-crossfire.git
cd d500-crossfire
./scripts/install.sh          # build, verify, and enable for your user
```

That single command checks your machine, builds the driver, runs the unit tests,
and writes the session environment file for your desktop (uwsm `env.d` or
systemd `environment.d`, whichever you have). Then:

```bash
# log out and back in  (a running compositor keeps its old environment)
./scripts/d500-cf-doctor      # confirm everything is live
```

`d500-cf-doctor` answers "is it actually working, and if not why", including the
traps that otherwise look like the driver doing nothing. Exit code is `0` when
healthy, so it is safe in scripts.

It defaults to **AFR**, the faster of the two dual-GPU modes. If a game flickers
or looks uneven, read [Choosing a mode](#choosing-a-mode-afr-vs-sfr) before
changing anything — it has the measured trade-off for both.

Useful flags:

| command | effect |
|---|---|
| `./scripts/install.sh --check` | build and verify only, change nothing |
| `./scripts/install.sh --uninstall` | remove the session wiring, keep the build |
| `./scripts/d500-cf-doctor --quiet` | exit code only |

To try it on one game without enabling it globally, use the launch wrapper or a
Steam launch option instead:

```
/full/path/to/d500-crossfire/scripts/d500-cf-run %command%
```

---


---

## Choosing a mode: `afr` vs `sfr`

There are two dual-GPU modes, plus `single` as a single-GPU fallback. **Start with
`afr`.** The table is here so the choice is informed, not guessed.

| | `afr` — Alternate Frame Rendering **(default)** | `sfr` — Split Frame Rendering |
|---|---|---|
| Split | whole frame N on one GPU, frame N+1 on the other | every frame halved horizontally; both GPUs render in parallel |
| Cross-GPU traffic | one **full** frame per odd frame (~3.5 ms at 1080p) | half a frame per frame, but **every** frame pays a merge + sync |
| Measured 1080p, GPU-bound | **56.4 FPS · p50 17.2 ms** | 50.9 FPS · p50 19.6 ms |
| Measured 1080p, light load | **202 FPS · p50 4.9 ms** | 139 FPS · p50 7.2 ms |
| Per-frame latency | one full GPU frame time | roughly half of one |
| Characteristic artefact | temporal effects (TAA, SSR, auto-exposure, TAA-style particles) can flicker or ghost, because frame N reads frame N-1 produced on the *other* GPU | possible horizontal seam where full-screen effects sample across the split line; vertex and shadow work is duplicated on both GPUs |

### Pick `afr` when

- You want the highest frame rate. It won on **both** loads measured here — this is
  the default for that reason.
- The title has few temporal effects, or you can turn them off.
- You are unsure. Start here and only move if something looks wrong.

### Pick `sfr` when

- A title visibly **flickers or ghosts** under AFR and disabling TAA/SSR/auto-exposure
  fixes it but you'd rather keep them on.
- Motion looks **uneven** because consecutive frames come from different GPUs (a
  "beating" cadence). SFR renders every frame with both GPUs, so its cadence is
  uniform — at the cost of throughput, as the numbers above show.
- You want the lowest *single-frame* latency and can afford the FPS.

On this hardware AFR measured better on throughput *and* median latency at both
loads, so treat SFR as a fix for an AFR-specific visual problem rather than a
speed-up.

`single` is **not** a performance mode — it runs everything on GPU0 so you can A/B
against stock behaviour when diagnosing. See the Troubleshooting section.

### Switching

```bash
# Globally, in your session environment file (see Quick start):
export D500_CF_MODE=sfr

# Or per game, in Steam launch options, without touching anything global:
D500_CF_MODE=sfr %command%
```

Confirm which mode is actually live — the driver logs it on init and repeats it
every 10 s:

```
[d500-cf] Initialized Virtual Dual-GPU ICD | Mode: AFR (Alternate Frame Rendering) | ...
[d500-cf] FPS [AFR (Alternate Frame Rendering)] 56.3 (17.76 ms/frame) | GPU0=... GPU1=...
```

## v2.2 Architecture Highlights

- **Pipelined AFR Pure-VRAM Peer Swapchain (Tahiti Hardware-Hardened Default)**: On GCN 1.0 Tahiti + Xeon E5 PCIe, peer GPU1 renders odd frames at full 240 GB/s in local GDDR5 VRAM (`D500_CF_DIRECT_PEER=0`, avoiding Tahiti CB/CMASK snooped-PCIe bus deadlocks) and pipelines its DMA copy-out concurrently behind GPU0's offscreen 3D passes (`D500_CF_OVERLAP_COPY=1`), with opt-in Direct-to-Userptr `OPTIMAL` available for non-Tahiti dual-RADV setups.
- **Single-GPU AFR Command Recording + Companion `uploadCb` + Mipmap/Secondary Replay**: On `ONE_TIME_SUBMIT` primary command buffers in AFR, locks swapchain command recording to the active target GPU, mirrors mid-frame buffer/texture uploads plus non-RT `vkCmdBlitImage`/`vkCmdCopyImage` mipmap chains and barriers onto `uploadCb[peer]`, and replays `RENDER_PASS_CONTINUE_BIT` secondary-CB queries/events cleanly outside render passes.
- **Zero-Churn 384 MiB Pinned `USERPTR` Slab Pool & Fence-Tracked Deferred Destruction**: Caches both `MADV_DONTFORK` VMAs and dual-GPU `VkDeviceMemory` handles (`256 KiB` size classes above `2 MiB` with FIFO eviction only above `384 MiB`), eliminating both `munmap()` `mmu_notifier` storms and `DRM_AMDGPU_GEM_USERPTR` / `gmc_v6_0` GPUVM page-table churn during 130k+ asset map transitions.
- **Exact Dual-GPU Synchronization & Tahiti-Hardened Sequential Submission**: Sequential dual-GPU `vkQueueSubmit` by default on GCN 1.0 Tahiti (hardware-guarded against concurrent dual-GPU `DRM_IOCTL_AMDGPU_CS` on shared `current->mm` `USERPTR` pages), present-boundary deferred odd-frame flushing, `SYNC_FD` bridge pools that consume and relay cross-GPU binary/timeline semaphores without re-waiting on exported payloads, full virtual-fence `waitAny`, and dual-GPU `vkGetEventStatus`.
- **Dynamic SFR Hardware Timestamp Load Balancing**: Automatically measures per-frame GPU0 (render + copy) vs GPU1 (render) hardware timestamps and smoothly shifts the 16-pixel-aligned horizontal split line to equalize both GPUs with zero added AFR input lag.
- **Parallel Dual-GPU Pipeline Compilation**: Persistent peer worker thread compiles GPU0 and GPU1 graphics/compute pipelines concurrently across two CPU cores (2× faster PSO compilation).
- **Per-Query GPU Ownership (`CfQueryPool`)**: Tracks which GPU wrote each timestamp/occlusion query in AFR so `vkGetQueryPoolResults` reads from the true writer GPU (fixing odd-frame GPU timestamps & preventing waits on unrecorded GPU0 queries).
- **Standalone Vulkan ICD (ICD Interface v5) & Steam Pressure Vessel Ready**: Links `libvulkan_radeon.so` with `-Wl,--no-as-needed` so Steam Linux Runtime captures RADV automatically; [scripts/gen_dispatch.py](scripts/gen_dispatch.py) generates O(log N) binary-search dispatch across **524 Vulkan entry points** and **648 struct/`pNext` unwrappers**.

---

*Rows marked `Direct` need hardware without the Tahiti guard; the shipping
`2-copy` rows are what you will measure yourself — see [section 1b](#1b-stability-vs-throughput-on-tahiti-gcn-10-what-is-actually-reachable).*

## Measured Benchmarks (Apple Mac Pro 6,1 — Dual FirePro D500, Linux 7.3 + Mesa 26.3 RADV)

### 1. Fullscreen 1920×1080 Procedural 3D Raymarcher (`cf-bench --fullscreen`, `IMMEDIATE`)

#### Heavy GPU-Bound Workload (`--iters 128`, 30.7 ms single-GPU)
| Configuration | Avg FPS | Avg ms | p50 ms | p99 ms | vs Single | Gain vs v1.0 |
|---|---:|---:|---:|---:|---:|---:|
| Native Single D500 (Stock RADV) | **32.57** | 30.70 | 30.38 | 35.81 | **1.00×** | — |
| CrossFire-VK v2.0 `SINGLE` | **32.55** | 30.72 | 30.37 | 35.84 | **0.999× (-0.06%)** | — |
| CrossFire-VK v1.0 `AFR` (2-copy) | 56.01 | 17.85 | 17.27 | 19.64 | 1.72× | baseline |
| **CrossFire-VK v2.0 `AFR` (Direct-OPTIMAL-THP)** | **63.34** | **15.79** | **15.55** | 21.40 | **1.95×** | **+13.1%** |
| CrossFire-VK v1.0 `SFR` (2-copy) | 49.94 | 20.03 | 19.94 | 20.78 | 1.53× | baseline |
| **CrossFire-VK v2.0 `SFR` (Dynamic + Direct)** | **62.10** | **16.10** | **15.96** | **20.49** | **1.91×** | **+24.3%** |

#### High-FPS 1080p Game Workload (`--iters 24`, 5.94 ms single-GPU)
| Configuration | Avg FPS | Avg ms | p50 ms | p99 ms | vs Single | Gain vs v1.0 |
|---|---:|---:|---:|---:|---:|---:|
| Native Single D500 (Stock RADV) | **168.40** | 5.94 | 5.86 | 6.29 | **1.00×** | — |
| CrossFire-VK v2.0 `SINGLE` | **168.38** | 5.94 | 5.85 | 6.36 | **0.9999× (-0.01%)** | — |
| CrossFire-VK v1.0 `AFR` (2-copy) | 198.94 | 5.03 | 4.92 | 5.55 | 1.18× | baseline |
| **CrossFire-VK v2.0 `AFR` (Direct-OPTIMAL-THP)** | **287.71** | **3.48** | **3.42** | **3.76** | **1.71×** | **+44.6% (+88.8 FPS)** |
| CrossFire-VK v1.0 `SFR` (2-copy) | 139.53 | 7.17 | 7.17 | 7.53 | 0.83× | baseline |
| **CrossFire-VK v2.0 `SFR` (Dynamic + Direct)** | **295.59** | **3.38** | **3.34** | **3.67** | **1.76×** | **+111.8% (+156.1 FPS)** |

### 1b. Stability-vs-throughput on Tahiti (GCN 1.0): what is actually reachable

The `SFR`/`AFR` numbers above were taken on the **direct zero-copy peer path**
(`Direct-OPTIMAL-Userptr`). That path is deliberately **disabled on Tahiti** and
cannot be used in a stable configuration:

- `try_create_direct_optimal_peer()` returns early for device IDs `0x6780..0x679f`
  (both FirePro D500s are `0x679e`) unless forced, and `D500_CF_DIRECT_PEER=0`
  disables it outright.
- The reason is documented at that guard: Tahiti's CB/CMASK metadata issues
  sub-cacheline read-modify-writes into coherent-snooped PCIe system memory,
  which hits PCIe completion timeouts and trips the Apple SMC `MSSD=-2` reset.

So the shipping configuration runs the **VRAM-render + userptr-DMA fallback**
(one extra full-frame copy). Expect roughly these numbers, measured here with
`cf-bench --fullscreen` at 1920×1080:

| workload | single GPU | AFR (default) | SFR |
|---|---:|---:|---:|
| GPU-bound (`--iters 128`) | 32.7 FPS / 30.6 ms | **56.1 FPS / p50 17.3 ms** | 50.2 FPS / p50 19.8 ms |
| light (`--iters 24`) | 168.5 FPS | **199–200 FPS** | 135 FPS |

Forcing the direct path (`D500_CF_DIRECT_PEER=1` plus the Tahiti force flag) will
reproduce the higher figures in the tables above, but it is the configuration
that hard-reboots this machine.

`D500_CF_PACE` defaults to **1** (present AFR frames in submission order). It is
marginally *faster* than the deferred odd present and cuts median frame time
roughly in half (p50 31.4 ms -> 17.3 ms), so leave it on.

### 2. 2560×1440 (1440p) Transfer & AFR Scaling (`clever_xfer_probe`, 14.75 MB/frame)
| Workload | Single D500 | v1.0 AFR (2-copy) | **v2.0 AFR (Direct-OPTIMAL-THP)** | Speedup vs Single | Gain vs v1.0 |
|---|---:|---:|---:|---:|---:|
| 1440p Heavy (`64` iters) | 36.1 FPS (27.69 ms) | 54.2 FPS (1.50×) | **68.0 FPS (1.88×)** | **1.88×** | **+25.5%** |
| 1440p High-FPS (`16` iters) | 134.8 FPS (7.42 ms) | 122.7 FPS (0.91×) | **223.5 FPS (1.66×)** | **1.66×** | **+82.2% (+101 FPS)** |

### 3. CPU Recording Overhead & Asset-Streaming Stress Benchmarks
- **4,000 Draw Calls / Frame (`probes/cpu_draw_bench.cpp`)**:
  - `SINGLE`: `1.32 ms` CPU record (`74.9 FPS`)
  - v1.0 AFR (Dual-Record): `2.48 ms` CPU record (`119.8 FPS`)
  - **v2.0 AFR (Single-GPU Record)**: **`1.36 ms` CPU record (-45.2% CPU overhead!)**, **`128.2 FPS`**
- **600-Frame Continuous Alloc/Destroy/Free + Mid-Frame Upload + QueryPool Stress (`probes/alloc_free_stress.cpp`, 1.2 GB churn)**:
  - v1.0 AFR (`vkDeviceWaitIdle` on free): `91.1 FPS` (`avg=10.97 ms`, `309/618` valid timestamps)
  - **v2.0 AFR (Hardware Fence-Tracked Deferred + `CfQueryPool`)**: **`198.8–201.6 FPS` (`2.18×` faster!)**, `p50=4.86 ms / p99=5.77 ms`, **`618/618` valid timestamps**, **zero `amdgpu` kernel faults**!
- **Pixel Bit-Exactness**: Presented GPU0 swapchain dumps across `SINGLE` (`ownerGpu=0`), `AFR v2.0` (`ownerGpu=1`), and `SFR v2.0` (`ownerGpu=-1`) produce the **identical SHA-256 hash**, and `direct_userptr_verify` confirms `0` pixel mismatches across 5 resolutions (`586×1030`, `1366×768`, `1920×1080` 1× & 10× alpha-blended overdraw, `2560×1440`) for both AFR and SFR.
- **OpenGL 4.6 via Mesa Zink (`d500-cf-gl glxgears`)**: **1,133.2 FPS** (`567 GPU0 / 567 GPU1`).

### 4. Commercial Steam Game — *Combat Master* (Unity 6 Vulkan, Unlocked `IMMEDIATE`)
- Validated inside `SteamLinuxRuntime_soldier` with v1.0 baseline scaling from **61–87 FPS → 101–149 FPS (+64% to +79%)** at 2560×1440 and **96–134 FPS → 147–183 FPS (+37% to +64%)** at 1920×1080; v2.0 further removes the 4.3 ms/7.8 ms GPU1→RAM copy bottleneck, cuts draw-call recording CPU work by ~45%, and eliminates `vkDeviceWaitIdle` streaming stalls.

---

## Building from Source

### Dependencies
- C++20 compiler (`g++` or `clang++`), `cmake` (≥ 3.16), `python3`
- Mesa RADV (`vulkan-radeon`, plus optional `lib32-vulkan-radeon` for 32-bit fallback)
- `vulkan-headers` (optional — CMake automatically fetches Khronos `Vulkan-Headers` if not installed system-wide)
- Optional (for `cf-bench`): `shaderc` (`glslc`), `libxcb`, `vulkan-icd-loader`

### Build
```bash
git clone https://github.com/vindeckyy/d500-crossfire.git
cd d500-crossfire
cmake -S . -B build
cmake --build build -j$(nproc)
```
This builds `build/libvulkan_d500_crossfire.so` and generates `d500_crossfire_icd.json`. With the optional benchmark dependencies it also builds `build/cf-bench`.

### Verify queue synchronization

The CPU tests use the ICD entry points and a pair of simulated queues. They check signal consumption, fence completion, resource reuse, deferred presentation, and injected failures. They run without a display or Vulkan device.

```bash
cmake -S . -B build -DBUILD_TESTING=ON
cmake --build build --target cf-sync-test
ctest --test-dir build --output-on-failure
```

For hardware testing, `cf-queue-sync` needs a Vulkan 1.3 loader and runs without a window. It checks GPU readback and mixed timeline and binary waits. The optional `cf-unity-stress` target needs the benchmark dependencies and an X11 or Xwayland display. It opens a window and exercises asset unloading, secondary command buffers, query results, and swapchain replacement. Save open work before testing a driver that has caused a system reset.

```bash
cmake --build build --target cf-queue-sync
D500_CF_MODE=afr ./scripts/d500-cf-run ./build/cf-queue-sync
cmake --build build --target cf-unity-stress
D500_CF_MODE=afr D500_CF_STATS=1 ./scripts/d500-cf-run ./build/cf-unity-stress
```

Look for `Checked dual-GPU queue submission enabled` in stderr or Unity's `Player.log` to confirm the running build. A `Device lost during` message identifies the failed operation, physical GPU, and underlying Vulkan result. An abrupt system restart can prevent the final message from reaching disk.

---

## Usage

### Run a Single App or Game
```bash
# Verify the virtual dual-GPU device
./scripts/d500-cf-run vulkaninfo --summary

# Run a Vulkan app in AFR (default) or SFR mode
# (not sure which? see "Choosing a mode" above for measured trade-offs)
./scripts/d500-cf-run vkcube --present_mode 0
D500_CF_MODE=sfr ./scripts/d500-cf-run vkcube --present_mode 0

# Run an OpenGL app routed through Mesa Zink -> CrossFire-VK
./scripts/d500-cf-gl glxgears
```

### Steam Launch Options
For native Vulkan games or Windows DX8/9/10/11 games (Proton / DXVK):
```bash
/path/to/d500-crossfire/scripts/d500-cf-run %command%
```
To override VSync (unlock FPS) or select SFR per game:
```bash
D500_CF_PRESENT_MODE=immediate /path/to/d500-crossfire/scripts/d500-cf-run %command%
D500_CF_MODE=sfr /path/to/d500-crossfire/scripts/d500-cf-run %command%
```

### Run the Built-In Benchmark
```bash
D500_CF_MODE=single ./scripts/d500-cf-run ./build/cf-bench --fullscreen --iters 128 --frames 160
D500_CF_MODE=afr    ./scripts/d500-cf-run ./build/cf-bench --fullscreen --iters 128 --frames 160
D500_CF_MODE=sfr    ./scripts/d500-cf-run ./build/cf-bench --fullscreen --iters 128 --frames 160
```

### Global Desktop Enablement (Optional)
Export `VK_DRIVER_FILES` in your session environment (for example `~/.config/uwsm/env.d/50-d500-crossfire` on Hyprland/Omarchy or `~/.config/environment.d/`):
```bash
export VK_DRIVER_FILES="/path/to/d500-crossfire/d500_crossfire_icd.json:/path/to/d500-crossfire/radeon_icd_i386.json"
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
| `D500_CF_FORCE_ALL` | `0` | `1` disables the utility-process bypass so *every* process gets the fused dual-GPU device, including lightweight utility processes that would otherwise stay single-GPU and never contend for the peer queues, PCIe DMA or GART while a game is running. |
| `D500_CF_DIRECT_PEER` | `0` | `0` renders peer frames in local VRAM. Direct host-backed rendering is disabled by default on Tahiti. |
| `D500_CF_OVERLAP_COPY` | `1` | `1` defers the odd-frame GPU0 copy and WSI present until the next `vkQueuePresentKHR` (or blocking acquire) so GPU1's DMA copy-out overlaps GPU0's next frame. |
| `D500_CF_ASYNC_SUBMIT` | `0` | `0` submits paired RADV batches sequentially (hardware-guarded on GCN 1.0 Tahiti to avoid concurrent dual-GPU `DRM_IOCTL_AMDGPU_CS` on shared `USERPTR` pages); `1` enables parallel worker submission on non-Tahiti GPUs. |
| `D500_CF_USERPTR_HOST` | `1` | `1` shares `HOST_VISIBLE` allocations via the 384 MiB pinned `MADV_DONTFORK` `USERPTR` pool; `0` forces the GTT shadow-sync fallback path. |
| `D500_CF_THP` | `0` | `0` uses 4KB-page `MADV_DONTFORK` userptr VMAs (prevents `khugepaged` PTE collapse on GCN 1.0); `1` enables 2MB THP |
| `D500_CF_SINGLE_RECORD` | `1` | `1` enables single-GPU AFR command recording on `ONE_TIME_SUBMIT` primary CBs; `0` forces dual recording |
| `D500_CF_SFR_DYNAMIC` | `1` | `1` auto-balances SFR horizontal split using GPU0/GPU1 hardware timestamps; `0` uses static `D500_CF_SPLIT` |
| `D500_CF_SPLIT` | `0.5` | Initial/static horizontal split ratio for SFR (`0.1`–`0.9`; setting it disables auto-balance unless `D500_CF_SFR_DYNAMIC=1`) |
| `D500_CF_MIN_IMAGES` | `5` | Minimum swapchain image count, requested in **both** dual-GPU modes (`2`–`8`, clamped to `maxImageCount`). This was gated on AFR until v2.1.4, so SFR silently ran at the app's 3 images and blocked **4.06 ms/frame** in `vkAcquireNextImageKHR` waiting for the compositor to release one. |
| `D500_CF_PACE` | `1` | `1` presents AFR frames in submission order (releases the submit mutex during the sleep). Better on **every** axis, not just smoothness: measured p50 31.4 → 17.3 ms at equal-or-higher FPS. `0` restores the deferred odd present. |
| `D500_CF_PACE_FACTOR` | `0.48` | Pacer target spacing as a fraction of the even-frame period (`0.20`–`1.00`). Lower gives a lower median but a worse tail (`0.40` → p50 14.3 / p99 21.4 vs `0.48` → p50 17.2 / p99 18.6). `1.00` collapses AFR to 49 FPS. |
| `D500_CF_AFR_WEIGHT` | `0.5` | Share of AFR frames rendered by GPU0. `0.5` is exact alternation. Lowering it is monotonically **worse** (0.45 → 184, 0.40 → 169, 0.25 → 135 FPS) because each GPU1 frame's handoff must land on the immediately following GPU0 present. Diagnostic only. |
| `D500_CF_DESC_REUSE_WAIT` | `1` | Waits for descriptor-pool reuse before `vkUpdateDescriptorSets` rewrites descriptor memory. Reset/Free always did this; updates did not, which let a streaming title recycle a set the GPU was still fetching. Measured **free** (56.34 vs 56.31 FPS). |
| `D500_CF_XFER_UNCACHED` | `1` | Prefers a non-cached host memory type for the staging buffer. Falls back to the cached type because RADV offers no uncached type for host-pointer imports (logged as `memoryType 5 flags=0xe (CACHED)`). |
| `D500_CF_XFER_DMABUF` | `0` | `1` uses a `VK_EXT_external_memory_dma_buf` staging buffer instead of imported host pages. Faster copy (3.97 → 3.53 ms) but **no** frame-rate change, so it stays off. Falls back to userptr on any failure. |
| `D500_CF_PRESENT_MODE` | *(app default)* | Override swapchain present mode: `immediate`, `mailbox`, or `fifo` |
| `D500_CF_HAZARD_SYNC` | `0` | `1` copies dirty inter-frame render targets across PCIe when cross-GPU reads are detected |
| `D500_CF_STATS` | `0` (`1` in wrapper) | `1` logs the full 1 Hz breakdown (FPS, GPU0/GPU1 counts, per-GPU render/copy/idle-gap, CPU acquire/present cost). **A one-line `FPS [mode] N (M ms/frame)` report is logged every 10 s regardless**, so a frame rate always reaches the log. Since v2.1.9 this no longer implies `D500_CF_HAZARD_SYNC`. |
| `D500_CF_DUMP_FRAME` | `-1` | Frame index to dump from GPU0's real swapchain image to `D500_CF_DUMP_PATH` (PPM) |
| `D500_CF_RADV_PATH` | *(auto)* | Explicit override path to `libvulkan_radeon.so` |
| `D500_CF_DEBUG` | `0` | `1` enables verbose ICD debug logging (including dynamic SFR split adjustments) |

---

## Limits & compatibility

Transparent multi-GPU rendering delivers strong real FPS gains on GPU-bound Vulkan, DXVK (DX8–11), Unity, and Zink (OpenGL) titles, but inherits the fundamental physical trade-offs of CrossFire/SLI:

- **Temporal inter-frame effects (TAA, FSR/XeSS, SSR/SSAO history, auto-exposure, GPU ping-pong particles)**: Frame $N$ reads Frame $N-1$'s render targets. In AFR, disabling TAA in-game, enabling `D500_CF_HAZARD_SYNC=1`, or switching to `D500_CF_MODE=sfr` mitigates flicker.
- **Cross-seam screen-space post-FX in SFR**: Full-screen blur/bloom/DOF sampling across `y = splitY` can create a visible midline seam; vertex and shadow work runs on both GPUs.
- **DX12 (`VKD3D-Proton`) / `VK_KHR_buffer_device_address`**: Raw 64-bit GPU virtual addresses passed into shaders differ across two independent DRM devices without kernel/driver VA-pinning. This ICD cleanly advertises `bufferDeviceAddress = VK_FALSE`.
- **Wayland / Hyprland fullscreen VSync**: If `render:direct_scanout = 1` with `allow_tearing = false`, fullscreen games may still sync to the monitor's DRM CRTC refresh rate until direct scanout is disabled or tearing is enabled.
- **Cross-GPU frame handoff is the hard ceiling (~3.5 ms/frame @ 1080p)**: GPU1's finished frame must come back through system RAM for GPU0 to present it. GPU→RAM writes measure ~2.4 GB/s here versus ~9.4 GB/s for reads, so 8.3 MB costs 3.5 ms per odd frame independent of render load. Not tunable: uncached host-pointer memory is not offered, and a dma-buf staging buffer changed it only 3.97 → 3.53 ms with no FPS effect. AFR accordingly sits at 96–97% of its structural maximum.
- **Frame-capped or CPU-bound titles will not benefit**: if the GPU, the CPU and the game's main thread are all well under 100% at once, the title is capping itself and dual-GPU scaling cannot lift it. Measured on *Combat Master*: ~45% per GPU, main thread ~60–68% of one core.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the complete technical deep dive, `amdgpu` `dma_resv` & PCIe bandwidth probe evidence, and synchronization model.

---

## Repository Structure

```
├── ARCHITECTURE.md           # Full v2.2 architecture, hardware probe findings & safety model
├── CMakeLists.txt            # Self-contained CMake build (auto-fetches Vulkan-Headers if needed)
├── d500_crossfire_icd.json.in# Template for generated 64-bit ICD manifest
├── radeon_icd_i386.json      # 32-bit RADV fallback manifest
├── scripts/
│   ├── gen_dispatch.py       # Khronos vk.xml -> O(log N) C++ dispatch & handle-unwrapper generator
│   ├── install.sh            # one-command build + enable (see Quick start)
│   ├── d500-cf-doctor        # "is it working, and if not why" diagnostics
│   ├── d500-cf-run           # Vulkan / Proton / Steam launch wrapper
│   └── d500-cf-gl            # OpenGL-via-Zink launch wrapper
├── src/
│   ├── cf_internal.h         # Virtual handles, arena allocator, config & telemetry
│   ├── icd_entry.cpp         # ICD v5 loader entry points & RADV loader
│   ├── instance.cpp          # Dual-GPU fusion, PCI display selection, parallel PSO worker
│   ├── memory.cpp            # 2MB-THP USERPTR host memory & fence-tracked deferred destruction
│   ├── resources.cpp         # Mirrored resources, parallel PSO compile, CfQueryPool ownership
│   ├── cmdbuf.cpp            # Single-GPU AFR recorder, lazy uploadCb & dynamic SFR timestamps
│   ├── sync.cpp              # AFR/SFR routing, fences and semaphore handoff
│   ├── swapchain.cpp         # Direct-OPTIMAL-THP zero-copy-out swapchain & dynamic SFR balancer
│   └── icd.map               # ELF symbol visibility map
├── tests/                    # GPU-independent queue regression tests
├── bench/                    # Fullscreen 3D raymarcher scaling benchmark (cf-bench)
└── probes/                   # Standalone hardware/kernel interop, PCIe BW, CPU & stress probes
```


---

## Troubleshooting

Start with `./scripts/d500-cf-doctor` — it checks all of the below automatically.

**`vulkaninfo` still shows one GPU / the game ignores the driver.**
The ICD manifest must point at a library that exists. Check with
`./scripts/d500-cf-doctor`, or directly:
`python3 -c 'import json;print(json.load(open("d500_crossfire_icd.json"))["ICD"]["library_path"])'`.
If you moved the build directory, regenerate the manifest or re-run `install.sh`.

**Enabled it globally but a game still uses stock RADV.** Steam's
`SteamLinuxRuntime` (pressure-vessel) rewrites `VK_DRIVER_FILES` into its own
override namespace. If the manifest is not reachable there, use the wrapper
(`scripts/d500-cf-run %command%`) as the launch option instead.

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
[ARCHITECTURE.md](ARCHITECTURE.md) §4.

**SFR is slower than AFR.** Expected, and measured rather than incidental: SFR halves
the cross-GPU transfer but pays a per-frame merge, and the ~3.5 ms/frame transfer
cost applies either way, so AFR wins on both throughput and median latency. Use
`sfr` only to fix an AFR-specific visual problem (temporal flicker, uneven cadence)
— see [Choosing a mode](#choosing-a-mode-afr-vs-sfr).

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

**Investigating a crash / silent reboot.** The driver logs
`FPS [mode] N (M ms/frame)` every 10 s by default, and `D500_CF_STATS=1` gives a
1 Hz breakdown including per-GPU render/copy/idle and CPU present cost. If the
whole machine dies silently, enable a breadcrumb logger (see
[ARCHITECTURE.md](ARCHITECTURE.md)) and set `amdgpu.lockup_timeout=1000` with
`gpu_recovery=0` so a hung ring is logged rather than vanishing. Check
`journalctl -k -b -1` after the reboot.

---

## License

[MIT](LICENSE)
