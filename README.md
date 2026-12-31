# D500-CrossFire (`d500-crossfire`)

A custom Linux **Virtual Multi-GPU Vulkan ICD driver** (`libvulkan_d500_crossfire.so`) that fuses two AMD FirePro D500 GPUs (GCN 1.0 Tahiti LE, Mac Pro 6,1 — or any dual-RADV AMD setup) into a **single virtual Vulkan 1.3 GPU** (`AMD FirePro D500 x2 (CrossFire-VK)`).

It performs **real hardware dual-GPU rendering** — **Alternate Frame Rendering (AFR)** and **Split Frame Rendering (SFR)** — **not** frame generation or interpolation.

---

## Highlights

- **Standalone Vulkan ICD (ICD Interface v5)**: Loads `/usr/lib/libvulkan_radeon.so` directly (linked as `DT_NEEDED` so Steam Linux Runtime / Pressure Vessel containers capture RADV automatically), allowing standard layers (Steam Overlay, MangoHud, Validation Layers) to stack cleanly above the virtual GPU.
- **Exhaustive `vk.xml`-Generated Dispatch**: [scripts/gen_dispatch.py](scripts/gen_dispatch.py) parses Khronos `vk.xml` to generate O(1) handle mirroring across **520 Vulkan entry points** and **648 struct/`pNext` unwrappers**, supporting native Vulkan 1.0–1.3 games, DirectX 8–11 via DXVK, Unity Vulkan, and OpenGL 4.6 via Mesa Zink.
- **Solves Linux `amdgpu`/RADV Cross-GPU Serialization**: Uses **`VK_EXT_external_memory_host` (`AMDGPU_GEM_USERPTR`)** + **`SYNC_FD`** external semaphores instead of cross-device PRIME DMA-BUF, bypassing RADV `global_bo_list` implicit `dma_resv` serialization that otherwise throttles dual-GPU RADV to ~1x.
- **Two Multi-GPU Modes**:
  - **AFR (`D500_CF_MODE=afr`)**: Even frames on GPU0, odd frames on GPU1 with frame-boundary flipping, mid-frame upload splitting (`uploadCb`), 4-frame deferred destruction, dual-GPU drain on `vkFreeMemory`, and optional Catalyst-style frame pacing (`D500_CF_PACE=1`).
  - **SFR (`D500_CF_MODE=sfr`)**: Horizontal screen split (`renderArea` + dynamic/static scissor clamping) with zero added frame latency — scales even on 1-frame-in-flight workloads.

---

## Measured Benchmarks (Apple Mac Pro 6,1 — Dual FirePro D500, Linux 7.3 + Mesa 26.3 RADV)

### 1. GPU-Bound Procedural 3D Raymarcher (`cf-bench`, `--iters 384`, `IMMEDIATE`)

| Configuration | Avg FPS | Avg ms | p50 ms | p95 ms | p99 ms | Real Speedup |
|---|---:|---:|---:|---:|---:|---:|
| Native Single D500 (Stock RADV) | **36.84** | 27.14 | 27.05 | 28.29 | 30.49 | **1.00×** |
| CrossFire-VK `SINGLE` (GPU0 baseline) | **36.76** | 27.21 | 27.12 | 28.31 | 29.26 | **0.998×** |
| CrossFire-VK `AFR` (unpaced, lag=2) | **69.17** | 14.46 | 26.04 | 27.42 | 27.75 | **1.88×** |
| CrossFire-VK `AFR` + Frame Pacing (`D500_CF_PACE=1`) | **69.78** | 14.33 | **14.09** | **15.98** | **16.19** | **1.89×** |
| CrossFire-VK `SFR` (lag=2, zero added latency) | **69.72** | 14.34 | **14.25** | **15.10** | **16.38** | **1.89×** |
| CrossFire-VK `SFR` (1-frame-in-flight, `--lag 1`) | **70.48** | 14.19 | **14.17** | **14.50** | **15.72** | **1.93×** |

- **Bit-exact verification**: Presented GPU0 swapchain frame dumps across `SINGLE` (`ownerGpu=0`), `AFR` (`ownerGpu=1`, rendered entirely on GPU1), and `SFR` (`ownerGpu=-1`, top half GPU0 + bottom half GPU1) produce the **identical SHA-256 hash** across all pixels.

### 2. Commercial Steam Game — *Combat Master* (Unity 6 Vulkan, Unlocked `IMMEDIATE`)

#### 2560×1440 (1440p, 3D Lobby Scene)
| Phase | Single D500 | Dual D500 **AFR** | Real FPS Gain |
|---|---:|---:|---:|
| Lobby transition burst | 31.5 FPS (31.8 ms) | **45.9 FPS** (21.8 ms) | **+45.7% (`1.46×`)** |
| 3D Lobby — Sec 1 | 61.4 FPS (16.3 ms) | **100.6 FPS** (9.9 ms) | **+63.8% (`1.64×`)** |
| 3D Lobby — Sec 2 | 62.6 FPS (16.0 ms) | **111.9 FPS** (8.9 ms) | **+78.8% (`1.79×`)** |
| 3D Lobby — Sec 3 | 61.7 FPS (16.2 ms) | **105.9 FPS** (9.4 ms) | **+71.6% (`1.72×`)** |
| 3D Lobby — Sec 4 | 86.9 FPS (11.5 ms) | **148.6 FPS** (6.7 ms) | **+71.0% (`1.71×`)** |

#### 1920×1080 (1080p, 3D Lobby Scene)
| Phase | Single D500 | Dual D500 **AFR** | Dual D500 **SFR** | Best Gain |
|---|---:|---:|---:|---:|
| 3D Lobby — Sec 1 | 95.8 FPS | **156.9 FPS** | **140.5 FPS** | **+63.8% (`1.64×`)** |
| 3D Lobby — Sec 2 | 102.1 FPS | **147.2 FPS** | **119.9 FPS** | **+44.2% (`1.44×`)** |
| 3D Lobby — Sec 3 | 133.7 FPS | **183.3 FPS** | **177.4 FPS** | **+37.1% (`1.37×`)** |

*(On lightweight 2D splash/menu screens where one GPU already exceeds 200+ FPS, throughput is bounded by the PCIe frame transfer ceiling: ~287 FPS AFR / ~342 FPS SFR at 1080p, ~166 FPS AFR at 1440p.)*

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
This builds `build/libvulkan_d500_crossfire.so`, generates `d500_crossfire_icd.json`, and builds `build/cf-bench`.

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
D500_CF_MODE=single ./scripts/d500-cf-run ./build/cf-bench --iters 384 --frames 150
D500_CF_MODE=afr    ./scripts/d500-cf-run ./build/cf-bench --iters 384 --frames 150
D500_CF_MODE=sfr    ./scripts/d500-cf-run ./build/cf-bench --iters 384 --frames 150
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
| `D500_CF_MODE` | `afr` | `afr` (Alternate Frame Rendering), `sfr` (Split Frame Rendering), or `single` (GPU0 baseline) |
| `D500_CF_PACE` | `1` *(0 recommended for CPU-heavy games)* | `1` enables Catalyst-style AFR frame pacing; `0` disables render-thread pacing sleep |
| `D500_CF_SPLIT` | `0.5` | Horizontal split ratio for SFR (`0.1`–`0.9`) |
| `D500_CF_PRESENT_MODE` | *(app default)* | Override swapchain present mode: `immediate`, `mailbox`, or `fifo` |
| `D500_CF_HAZARD_SYNC` | `0` | `1` copies dirty inter-frame render targets across PCIe when cross-GPU reads are detected |
| `D500_CF_STATS` | `0` (`1` in wrapper) | `1` logs 1 Hz telemetry (FPS, GPU0/GPU1/SFR frame counts, uploads, hazards) to stderr |
| `D500_CF_DUMP_FRAME` | `-1` | Frame index to dump from GPU0's real swapchain image to `D500_CF_DUMP_PATH` (PPM) |
| `D500_CF_RADV_PATH` | *(auto)* | Explicit override path to `libvulkan_radeon.so` |
| `D500_CF_DEBUG` | `0` | `1` enables verbose ICD debug logging |

---

## Honest Compatibility Notes & Limitations

Transparent multi-GPU rendering delivers strong real FPS gains on GPU-bound Vulkan, DXVK (DX8–11), Unity, and Zink (OpenGL) titles, but inherits the fundamental physical trade-offs of CrossFire/SLI:

- **Temporal inter-frame effects (TAA, FSR/XeSS, SSR/SSAO history, auto-exposure, GPU ping-pong particles)**: Frame $N$ reads Frame $N-1$'s render targets. In AFR, disabling TAA in-game, enabling `D500_CF_HAZARD_SYNC=1`, or switching to `D500_CF_MODE=sfr` mitigates flicker.
- **Cross-seam screen-space post-FX in SFR**: Full-screen blur/bloom/DOF sampling across `y = splitY` can create a visible midline seam; vertex and shadow work runs on both GPUs.
- **DX12 (`VKD3D-Proton`) / `VK_KHR_buffer_device_address`**: Raw 64-bit GPU virtual addresses passed into shaders differ across two independent DRM devices without kernel/driver VA-pinning. This ICD cleanly advertises `bufferDeviceAddress = VK_FALSE`.
- **Wayland / Hyprland fullscreen VSync**: If `render:direct_scanout = 1` with `allow_tearing = false`, fullscreen games may still sync to the monitor's DRM CRTC refresh rate until direct scanout is disabled or tearing is enabled.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the complete technical deep dive, `amdgpu` `dma_resv` probe evidence, and synchronization model.

---

## Repository Structure

```
├── ARCHITECTURE.md           # Full architecture, dma_resv discovery, safety model & benchmarks
├── CMakeLists.txt            # Self-contained CMake build (auto-fetches Vulkan-Headers if needed)
├── d500_crossfire_icd.json.in# Template for generated 64-bit ICD manifest
├── radeon_icd_i386.json      # 32-bit RADV fallback manifest
├── scripts/
│   ├── gen_dispatch.py       # Khronos vk.xml -> C++ dispatch & handle-unwrapper generator
│   ├── d500-cf-run           # Vulkan / Proton / Steam launch wrapper
│   └── d500-cf-gl            # OpenGL-via-Zink launch wrapper
├── src/
│   ├── cf_internal.h         # Virtual handles, arena allocator, config & telemetry
│   ├── icd_entry.cpp         # ICD v5 loader entry points & RADV loader
│   ├── instance.cpp          # Dual-GPU fusion, PCI display selection, extension filtering
│   ├── memory.cpp            # Zero-dma_resv USERPTR host memory & dual-GPU VRAM manager
│   ├── resources.cpp         # Mirrored resources, pipelines, descriptor sets & templates
│   ├── cmdbuf.cpp            # Dual command buffer recorder, upload splitter & SFR clamping
│   ├── sync.cpp              # AFR/SFR router, fence/semaphore ownership, SYNC_FD bridging
│   ├── swapchain.cpp         # Virtual swapchain, pure-VRAM GPU1 targets & async presenter
│   └── icd.map               # ELF symbol visibility map
├── bench/                    # Heavy 3D raymarcher scaling benchmark (cf-bench)
└── probes/                   # Standalone hardware/kernel interop & dma_resv probes
```

## License

[MIT](LICENSE)
