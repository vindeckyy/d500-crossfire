# D500-CrossFire (`d500-crossfire`)

A custom Linux **Virtual Multi-GPU Vulkan ICD driver** (`libvulkan_d500_crossfire.so`) that fuses two AMD FirePro D500 GPUs (GCN 1.0 Tahiti LE, Mac Pro 6,1 — or any identical dual-RADV AMD setup) into a **single virtual Vulkan 1.3 GPU** (`AMD FirePro D500 x2 (CrossFire-VK)`).

It performs **real hardware dual-GPU rendering** — **Alternate Frame Rendering (AFR)** and **Split Frame Rendering (SFR)** — **not** frame generation or interpolation.

---

## v2.0 Architecture Highlights

- **Zero-Copy-Out Direct-to-Userptr `OPTIMAL` Peer Swapchain**: Eliminates the entire `GPU1 → RAM` copy pass (`4.32 ms` @ 1080p / `7.82 ms` @ 1440p — previously bottlenecked by GCN 1.0's `1.93 GB/s` PCIe host-write ceiling!). GPU1 renders directly into an `OPTIMAL`-tiled `VkImage` backed by **2 MB Transparent Hugepages** (`VK_EXT_external_memory_host`, zero `dma_resv` coupling) with `< 0.1 ms` overhead even at **10× alpha-blended overdraw**. GPU0 binds an identical `OPTIMAL` `VkImage` onto the exact same physical RAM and executes ONE `8.5 GB/s` `vkCmdCopyImage` (**`1.0 ms` @ 1080p AFR**, **`0.59 ms` @ 1080p SFR**, **`1.75 ms` @ 1440p AFR** — **5.1×–5.5× lower transfer cost** than v1.0!).
- **Single-GPU AFR Command Recording + Lazy `uploadCb` + Zero-Alloc Hot Paths**: On `ONE_TIME_SUBMIT` primary command buffers in AFR, locks command recording to the active target GPU at render-pass/dispatch entry, removes unused 4 KB stack arenas on POD `vkCmd*`, eliminates per-submit/per-present heap allocations, and defers companion `uploadCb` recording until an actual mid-frame upload occurs — cutting driver CPU recording time by **45%** (within `0.04 ms` of native single-GPU across 4,000 draw calls/frame!).
- **Hardware Fence-Tracked Non-Stalling Deferred Destruction**: Replaces synchronous `vkDeviceWaitIdle` in `cf_vkFreeMemory` with dual-GPU hardware fence retirement and a 192 MB VRAM pressure cap. Eliminates asset-streaming frame-time stalls (**2.18× faster** under 1.2 GB VRAM/RAM churn) while guaranteeing zero GPU VM faults during Unity/engine map unloads.
- **Dynamic SFR Hardware Timestamp Load Balancing**: Automatically measures per-frame GPU0 (render + copy) vs GPU1 (render) hardware timestamps and smoothly shifts the 16-pixel-aligned horizontal split line to equalize both GPUs with zero added AFR input lag.
- **Parallel Dual-GPU Pipeline Compilation**: Persistent peer worker thread compiles GPU0 and GPU1 graphics/compute pipelines concurrently across two CPU cores (2× faster PSO compilation).
- **Per-Query GPU Ownership (`CfQueryPool`)**: Tracks which GPU wrote each timestamp/occlusion query in AFR so `vkGetQueryPoolResults` reads from the true writer GPU (fixing odd-frame GPU timestamps & preventing waits on unrecorded GPU0 queries).
- **Standalone Vulkan ICD (ICD Interface v5) & Steam Pressure Vessel Ready**: Links `libvulkan_radeon.so` with `-Wl,--no-as-needed` so Steam Linux Runtime captures RADV automatically; [scripts/gen_dispatch.py](scripts/gen_dispatch.py) generates O(log N) binary-search dispatch across **524 Vulkan entry points** and **648 struct/`pNext` unwrappers**.

---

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
This builds `build/libvulkan_d500_crossfire.so` (`-O3`), generates `d500_crossfire_icd.json`, and builds `build/cf-bench`.

---

## Usage

### Run a Single App or Game
```bash
# Verify the virtual dual-GPU device
./scripts/d500-cf-run vulkaninfo --summary

# Run a Vulkan app in AFR (default) or SFR mode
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
export D500_CF_PACE=0
export D500_CF_STATS=0
```

---

## Configuration Environment Variables

| Variable | Default | Description |
|---|---|---|
| `D500_CF_MODE` | `afr` | `afr` (Alternate Frame Rendering — highest FPS), `sfr` (Split Frame Rendering), or `single` (GPU0 baseline) |
| `D500_CF_DIRECT_PEER` | `0` | `0` renders peer frames in local GDDR5 VRAM (rock-solid on Tahiti + Xeon PCIe); `1` opt-in Direct-to-Userptr `OPTIMAL` |
| `D500_CF_OVERLAP_COPY` | `1` | `1` pipelines AFR odd-frame GPU0 copy-in behind Frame $N+1$ rendering (eliminates 4 ms `handoffSem0` GPU0 stall!) |
| `D500_CF_ASYNC_SUBMIT` | `1` | `1` offloads `DRM_IOCTL_AMDGPU_CS` & WSI `Present` syscalls onto dedicated per-GPU worker threads |
| `D500_CF_THP` | `0` | `0` uses 4KB-page `MADV_DONTFORK` userptr VMAs (prevents `khugepaged` PTE collapse on GCN 1.0); `1` enables 2MB THP |
| `D500_CF_SINGLE_RECORD` | `1` | `1` enables single-GPU AFR command recording on `ONE_TIME_SUBMIT` primary CBs; `0` forces dual recording |
| `D500_CF_SFR_DYNAMIC` | `1` | `1` auto-balances SFR horizontal split using GPU0/GPU1 hardware timestamps; `0` uses static `D500_CF_SPLIT` |
| `D500_CF_SPLIT` | `0.5` | Initial/static horizontal split ratio for SFR (`0.1`–`0.9`; setting it disables auto-balance unless `D500_CF_SFR_DYNAMIC=1`) |
| `D500_CF_MIN_IMAGES` | `5` *(AFR)* | Minimum swapchain image count requested in AFR mode (`2`–`8`, clamped to surface `maxImageCount`) |
| `D500_CF_PACE` | `0` | `1` enables Catalyst-style AFR frame pacing (releases submit mutex during sleep); `0` maximizes unlocked FPS |
| `D500_CF_PRESENT_MODE` | *(app default)* | Override swapchain present mode: `immediate`, `mailbox`, or `fifo` |
| `D500_CF_HAZARD_SYNC` | `0` | `1` copies dirty inter-frame render targets across PCIe when cross-GPU reads are detected |
| `D500_CF_STATS` | `0` (`1` in wrapper) | `1` logs 1 Hz telemetry (FPS, GPU0/GPU1/SFR frame counts, uploads, hazards) to stderr |
| `D500_CF_DUMP_FRAME` | `-1` | Frame index to dump from GPU0's real swapchain image to `D500_CF_DUMP_PATH` (PPM) |
| `D500_CF_RADV_PATH` | *(auto)* | Explicit override path to `libvulkan_radeon.so` |
| `D500_CF_DEBUG` | `0` | `1` enables verbose ICD debug logging (including dynamic SFR split adjustments) |

---

## Honest Compatibility Notes & Limitations

Transparent multi-GPU rendering delivers strong real FPS gains on GPU-bound Vulkan, DXVK (DX8–11), Unity, and Zink (OpenGL) titles, but inherits the fundamental physical trade-offs of CrossFire/SLI:

- **Temporal inter-frame effects (TAA, FSR/XeSS, SSR/SSAO history, auto-exposure, GPU ping-pong particles)**: Frame $N$ reads Frame $N-1$'s render targets. In AFR, disabling TAA in-game, enabling `D500_CF_HAZARD_SYNC=1`, or switching to `D500_CF_MODE=sfr` mitigates flicker.
- **Cross-seam screen-space post-FX in SFR**: Full-screen blur/bloom/DOF sampling across `y = splitY` can create a visible midline seam; vertex and shadow work runs on both GPUs.
- **DX12 (`VKD3D-Proton`) / `VK_KHR_buffer_device_address`**: Raw 64-bit GPU virtual addresses passed into shaders differ across two independent DRM devices without kernel/driver VA-pinning. This ICD cleanly advertises `bufferDeviceAddress = VK_FALSE`.
- **Wayland / Hyprland fullscreen VSync**: If `render:direct_scanout = 1` with `allow_tearing = false`, fullscreen games may still sync to the monitor's DRM CRTC refresh rate until direct scanout is disabled or tearing is enabled.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the complete technical deep dive, `amdgpu` `dma_resv` & PCIe bandwidth probe evidence, and synchronization model.

---

## Repository Structure

```
├── ARCHITECTURE.md           # Full v2.0 architecture, hardware probe findings & safety model
├── CMakeLists.txt            # Self-contained CMake build (auto-fetches Vulkan-Headers if needed)
├── d500_crossfire_icd.json.in# Template for generated 64-bit ICD manifest
├── radeon_icd_i386.json      # 32-bit RADV fallback manifest
├── scripts/
│   ├── gen_dispatch.py       # Khronos vk.xml -> O(log N) C++ dispatch & handle-unwrapper generator
│   ├── d500-cf-run           # Vulkan / Proton / Steam launch wrapper
│   └── d500-cf-gl            # OpenGL-via-Zink launch wrapper
├── src/
│   ├── cf_internal.h         # Virtual handles, arena allocator, config & telemetry
│   ├── icd_entry.cpp         # ICD v5 loader entry points & RADV loader
│   ├── instance.cpp          # Dual-GPU fusion, PCI display selection, parallel PSO worker
│   ├── memory.cpp            # 2MB-THP USERPTR host memory & fence-tracked deferred destruction
│   ├── resources.cpp         # Mirrored resources, parallel PSO compile, CfQueryPool ownership
│   ├── cmdbuf.cpp            # Single-GPU AFR recorder, lazy uploadCb & dynamic SFR timestamps
│   ├── sync.cpp              # Zero-alloc AFR/SFR router, fence/sem ownership, SYNC_FD bridging
│   ├── swapchain.cpp         # Direct-OPTIMAL-THP zero-copy-out swapchain & dynamic SFR balancer
│   └── icd.map               # ELF symbol visibility map
├── bench/                    # Fullscreen 3D raymarcher scaling benchmark (cf-bench)
└── probes/                   # Standalone hardware/kernel interop, PCIe BW, CPU & stress probes
```

## License

[MIT](LICENSE)
