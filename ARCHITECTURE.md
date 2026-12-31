# D500-CrossFire (`d500-crossfire`) — Virtual Dual-GPU Vulkan ICD Architecture

## 1. Objective & Honest Engineering Scope

**Goal:** Build a custom Linux Vulkan Installable Client Driver (ICD) that fuses both AMD FirePro D500 GPUs (GCN 1.0 Tahiti LE, `0000:06:00.0` display + `0000:02:00.0` headless) on the Apple Mac Pro 6,1 into **one virtual Vulkan GPU** (`AMD FirePro D500 x2 (CrossFire-VK)`), executing **real game rendering work** concurrently across both GPUs — **not** frame generation.

### The Crucial Kernel/RADV Discovery: Why Naive DMA-BUF Multi-GPU Serializes to 1x

During empirical hardware bring-up on Linux `7.3.10` + Mesa `26.3.1` RADV, our probes uncovered a critical kernel/driver pitfall:
- **PRIME DMA-BUF Serialization Trap:** RADV places every exported/imported PRIME `dma_buf` BO into the `VkDevice`'s `global_bo_list`. The Linux `amdgpu` kernel driver attaches an implicit `dma_resv` synchronization fence across devices for shared PRIME BOs in `global_bo_list`. Sharing even **one** PRIME DMA-BUF directly between GPU0's `VkDevice` and GPU1's `VkDevice` forces the kernel to serialize **every** command buffer across both GPUs (`29.69 FPS` instead of `64.21 FPS`).
- **The Zero-Serialization Breakthrough (`VK_EXT_external_memory_host`):**
  Both FirePro D500s expose `VK_EXT_external_memory_host`. Importing a page-aligned anonymous RAM region (`mmap`) independently on GPU0 and GPU1 creates two separate `AMDGPU_GEM_USERPTR` BOs backed by the **exact same physical RAM pages** with **zero shared kernel `dma_resv`**.
  - **Host-visible memory (`HOST_VISIBLE` UBOs/staging/dynamic VBOs):** Zero CPU memcpy, 100% coherent across both GPUs, **0% serialization**.
  - **GPU1 swapchain targets:** Allocated in GPU1's **pure local 3 GiB VRAM** (`mtype 0`) for full 240 GB/s bandwidth, copied out via shared `userptr` buffer + hardware `SYNC_FD` external semaphore (`VK_KHR_external_semaphore_fd`) with **~0.6 ms total end-to-end overhead**.

### Measured Live Benchmarks (Mac Pro 6,1 Dual FirePro D500)

#### Heavy Procedural 3D Volumetric Raymarcher (`cf-bench`, `--iters 384`, `586x1030`, `IMMEDIATE`)
| Configuration | Avg FPS | Avg ms | p50 ms | p95 ms | p99 ms | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| Native Single D500 (Stock RADV) | **36.84** | 27.14 | 27.05 | 28.29 | 30.49 | **1.00x** |
| CrossFire-VK `SINGLE` (GPU0 baseline) | **36.76** | 27.21 | 27.12 | 28.31 | 29.26 | **0.998x** |
| CrossFire-VK `AFR` (unpaced, lag=2) | **69.17** | 14.46 | 26.04 | 27.42 | 27.75 | **1.88x** |
| CrossFire-VK `AFR` + Frame Pacing (`D500_CF_PACE=1`) | **69.78** | 14.33 | **14.09** | **15.98** | **16.19** | **1.89x** |
| CrossFire-VK `SFR` (lag=2, zero added latency) | **69.72** | 14.34 | **14.25** | **15.10** | **16.38** | **1.89x** |
| CrossFire-VK `SFR` (1-frame-in-flight, `--lag 1`) | **70.48** | 14.19 | **14.17** | **14.50** | **15.72** | **1.93x** |

- **Pixel Verification:** SHA-256 of presented GPU0 `realSwapImage0` across `SINGLE` (`ownerGpu=0`), `AFR` (`ownerGpu=1`, rendered entirely on GPU1), and `SFR` (`ownerGpu=-1`, top half GPU0 + bottom half GPU1) is **100% bit-exact identical** (`02f2ccf2296254a0478055ae5d82b1e836521b8c658856d852e94526b356e03a`).
- **Real Commercial Game Validated:** *Combat Master* (Steam, Unity 6 Vulkan) boots inside `SteamLinuxRuntime_soldier`, mirrors mid-frame asset uploads, and scales from **61–62 FPS → 101–112 FPS (+64% to +79%)** at 2560×1440 and **96–134 FPS → 147–183 FPS (+37% to +64%)** at 1920×1080 in unlocked 3D gameplay.
- **OpenGL 4.6 via Mesa Zink Validated:** `d500-cf-gl` runs `glxinfo` and `glxgears` (30 GPU0 + 30 GPU1) through Mesa Zink → our dual-D500 Vulkan ICD.

---

## 2. AFR Frame-Boundary & Memory-Lifetime Safety Model

Real engines (such as Unity) rely on single-GPU FIFO queue guarantees:
1. Offscreen scene passes are often submitted *before* `vkAcquireNextImageKHR`, while the final swapchain pass + `VkFence` are submitted *after* acquire.
2. During map/asset unloads, once Frame $N$'s fence signals, the engine assumes Frame $N-1$ also completed and immediately calls `vkDestroy*` / `vkFreeMemory`.

In dual-GPU AFR, flipping GPUs inside `vkAcquireNextImageKHR` splits a single frame across both GPUs, and freeing VRAM or `munmap`-ing an `AMDGPU_GEM_USERPTR` region while the peer GPU is still finishing Frame $N-1$ triggers a GPU VM fault or kernel MMU-notifier deadlock on GCN 1.0 Tahiti.

`d500-crossfire` prevents this structurally:
- **Strict Frame-Boundary Flip:** `currentAfrGpu` flips exclusively inside `vkQueuePresentKHR`, keeping all pre-acquire offscreen passes and post-acquire swapchain passes of Frame $N$ on the same GPU.
- **Dual-GPU Drain on `vkFreeMemory`:** Drains both `dev[0]` and `dev[1]` (`vkDeviceWaitIdle`) and flushes all pending object destructions before freeing VRAM or calling `munmap` on shared `userptr` allocations.
- **4-Frame Deferred Destruction Queue:** `vkDestroyBuffer`, `vkDestroyImage`, `vkDestroyImageView`, `vkDestroyFramebuffer`, `vkDestroyPipeline`, `vkDestroyDescriptorPool`, and `vkDestroyCommandPool` are deferred for 4 frames and swept on `vkQueuePresentKHR` / `vkFreeMemory` / `vkDeviceWaitIdle`.
- **Zero Per-Frame Syncobj Churn:** Pre-allocated `spareAcquireSem0` rotated via `std::swap` eliminates per-odd-frame `vkCreateSemaphore` / `vkDestroySemaphore` kernel ioctls.
- **Steam Pressure Vessel Compatibility:** Linking `libvulkan_radeon.so` with `-Wl,--no-as-needed` ensures `capsule-capture-libs` mounts RADV and its Mesa/LLVM dependencies inside Steam Linux Runtime containers automatically.

---

## 3. System Architecture

```
  Native Vulkan / DXVK (DX8-11) / Mesa Zink (OpenGL 4.6) / Unity
                              |
                      libvulkan.so.1 (Loader)
                              |  (VK_DRIVER_FILES=d500_crossfire_icd.json)
                              v
        +-------------------------------------------------+
        |          libvulkan_d500_crossfire.so            |
        |   Virtual GPU: "AMD FirePro D500 x2"            |
        |                                                 |
        |  [1] ICD v5 Entry & vk.xml 520-Proc Dispatch    |
        |  [2] O(1) Dual-GPU Handle & Resource Mirror     |
        |  [3] Zero-dma_resv USERPTR Host Memory Manager  |
        |  [4] Dual Command Buffer + Upload Splitter      |
        |  [5] AFR / SFR Router, Pacer & Hazard Tracker   |
        |  [6] Async USERPTR + SYNC_FD Swapchain Presenter|
        +------------------------+------------------------+
                                 | dlopen("libvulkan_radeon.so")
                  +--------------+--------------+
                  v                             v
       +--------------------+        +--------------------+
       | RADV GPU0 (06:00)  |        | RADV GPU1 (02:00)  |
       | Display Connected  |<======>| Headless Render    |
       | WSI Swapchain      | USERPTR| Local 3 GiB VRAM   |
       | Even / Top-Half    | SYNC_FD| Odd / Bottom-Half  |
       +--------------------+        +--------------------+
```

---

## 4. Honest Compatibility Boundaries (Why "Every Game" Has Physical Limits)

Transparent multi-GPU rendering (CrossFire/SLI) is genuinely possible for many games — and we just proved **~1.9x real FPS** in both AFR and SFR — but certain modern engine architectures hit hard physical or API boundaries:

1. **Temporal Inter-Frame Dependencies (TAA, FSR/XeSS, SSR/SSAO history, auto-exposure, GPU ping-pong particles):**
   - Frame $N$ reads render targets written in Frame $N-1$. Under AFR, GPU1 holds Frame $N-1$ while GPU0 holds Frame $N-2$.
   - *Mitigation:* `d500-crossfire` tracks per-image `lastWriterGpu`, logs live `hazards=` counts in `D500_CF_STATS=1`, and supports `D500_CF_HAZARD_SYNC=1` to copy dirty render targets across PCIe — or switch to `D500_CF_MODE=sfr` / disable TAA in-game.
2. **Screen-Space Cross-Seam Post-Processing in SFR:**
   - Bloom/blur/DOF/SSAO/compute passes that sample across the horizontal split line `y = splitY` can produce a visible midline seam in `sfr` mode, and vertex/shadow work runs on both GPUs.
   - *Mitigation:* Use `D500_CF_MODE=afr` for deferred/heavy-post-FX games, and `D500_CF_MODE=sfr` for forward/fragment-bound/1-frame-in-flight games.
3. **DX12 (`VKD3D-Proton`) & `VK_KHR_buffer_device_address` (BDA):**
   - Raw 64-bit GPU virtual addresses passed into shaders differ between GPU0 and GPU1 without kernel-level identical VA reservation across two independent DRM devices. Our ICD cleanly reports `bufferDeviceAddress = VK_FALSE`, so Vulkan 1.0–1.3, DXVK (DX8/9/10/11), Unity, and Zink (OpenGL) work cleanly, while modern DX12 games requiring BDA via VKD3D-Proton are outside transparent handle-mirroring without kernel/RADV VA-pinning patches.
4. **CPU-Bound / VSync-Capped Games:**
   - Multi-GPU only increases FPS when GPU-bound. If a game is CPU-limited (Xeon E5 v2 single-thread) or locked to 60 Hz VSync, dual-GPU reduces per-GPU load/heat rather than raising the cap.
