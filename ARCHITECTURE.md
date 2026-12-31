# D500-CrossFire (`d500-crossfire`) — Virtual Dual-GPU Vulkan ICD v2.0 Architecture

## 1. Objective & Empirical Hardware Discoveries

**Goal:** Build a custom Linux Vulkan Installable Client Driver (ICD) that fuses both AMD FirePro D500 GPUs (GCN 1.0 Tahiti LE, `0000:06:00.0` display + `0000:02:00.0` headless) on the Apple Mac Pro 6,1 into **one virtual Vulkan GPU** (`AMD FirePro D500 x2 (CrossFire-VK)`), executing **real game rendering work** concurrently across both GPUs — **not** frame generation.

### Discovery #1: The Linux `amdgpu`/RADV PRIME DMA-BUF Serialization Trap
During hardware bring-up on Linux `7.3.10` + Mesa `26.3.1` RADV, our probes (`probes/serial_probe.cpp`, `probes/fix_serial_probe.cpp`) uncovered a critical kernel/driver pitfall:
- RADV inserts every exported/imported PRIME `dma_buf` BO into the `VkDevice`'s `global_bo_list`. The `amdgpu` kernel driver attaches an implicit cross-device `dma_resv` synchronization fence on shared PRIME BOs in `global_bo_list`.
- Sharing even **one** PRIME DMA-BUF between `dev[0]` and `dev[1]` (or transitively via a third transfer `VkDevice` touching both) forces the kernel to serialize **every** submission across both GPUs (`~1.0×` instead of `~1.95×`).
- **Fix (`VK_EXT_external_memory_host`):** Importing host RAM independently on GPU0 and GPU1 creates two completely independent `AMDGPU_GEM_USERPTR` kernel BOs backed by the **exact same physical RAM pages** with **zero shared `dma_resv`** — achieving 100% parallel dual-GPU execution.

### Discovery #2 (v2.0 Breakthrough): The `1.93 GB/s` vs `8.54 GB/s` PCIe Asymmetry & Zero-Copy-Out `OPTIMAL` Peer Images
Profiling raw PCIe 3.0 x16 bandwidth (`probes/bw_diag.cpp`, `probes/fast_xfer_probe.cpp`) exposed a dramatic asymmetry on GCN 1.0 Tahiti + Ivy Bridge-EP:
- **GPU → Host RAM write** (`CopyBuffer`, `CopyImageToBuffer`, `uvec4` compute shader, cached `mtype 5` GTT/userptr): hard-capped at **`1.93 GB/s`** (`4.32 ms` @ 1080p, `7.82 ms` @ 1440p). Uncached WC GTT (`mtype 2`) GPU writes were `0.18 GB/s` (`46.7 ms`).
- **Host RAM → GPU read** (`userptr mtype 5` → VRAM): runs at **`8.54 GB/s`** (`0.99 ms` @ 1080p, `1.72 ms` @ 1440p) — **4.4× faster**!

**The v2.0 Breakthrough (`probes/clever_xfer_probe.cpp`, `probes/direct_userptr_verify.cpp`):**
Because both FirePro D500s are identical Tahiti LE silicon running the exact same Mesa RADV driver, both GPUs compute the **byte-for-byte identical `VK_IMAGE_TILING_OPTIMAL` micro/macro-tile layout** (`mr[0].size == mr[1].size`, `mr[0].alignment == mr[1].alignment`):
1. Allocate a **2 MB-aligned Transparent Hugepage** (`posix_memalign(2MB)` + `madvise(MADV_HUGEPAGE)`) host buffer per swapchain slot (5 IOMMU pages instead of 2,074).
2. Bind **GPU1's `peerSwapImage1` (`OPTIMAL`)** AND **GPU0's `peerSwapImage0` (`OPTIMAL`)** directly to that exact same 2 MB THP RAM via `VK_EXT_external_memory_host`.
3. **GPU1 renders directly into `peerSwapImage1`** — tiles stream out through Tahiti's 512 KB L2 & Color Block cache *in parallel with shading*, with only **`0.06 ms` render difference** vs pure VRAM even at **10× alpha-blended overdraw** (`39.45 ms` vs `39.39 ms`)!
4. At `vkQueuePresentKHR`, GPU1 executes only a **`0.07 ms` CB/L2 cache-flush barrier** (ZERO pixel copy!), signals a hardware `SYNC_FD` semaphore, and GPU0 executes **one `8.5 GB/s` `vkCmdCopyImage(peerSwapImage0 → realSwapImage0)`**:
   - **1920×1080 AFR**: `5.20 ms` (v1.0) → **`1.01 ms`** (v2.0 — **5.1× faster**, `~2,000 FPS` amortized AFR ceiling)
   - **1920×1080 SFR**: `2.70 ms` (v1.0) → **`0.59 ms`** (v2.0 — **4.6× faster**)
   - **2560×1440 AFR**: `9.42 ms` (v1.0) → **`1.75 ms`** (v2.0 — **5.4× faster**, `~1,140 FPS` amortized AFR ceiling)
   - **Bit-exactness**: `0` pixel mismatches across `586×1030`, `1366×768`, `1920×1080` (1× & 10× blend), and `2560×1440`, for both full AFR and SFR half-frame copies, including `VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT` sRGB/UNORM aliasing.
5. If run on mismatched GPUs or an unsupported format, `swapchain.cpp` automatically falls back to the 2-copy 2MB-THP buffer path.

---

## 2. v2.0 CPU, Streaming & Load-Balancing Optimizations

### Single-GPU AFR Command Recording & Lazy `uploadCb`
- On `ONE_TIME_SUBMIT` primary command buffers in AFR mode, `cf_vkCmdBeginRenderPass`, `cf_vkCmdBeginRendering`, `cf_vkCmdDispatch*`, and swapchain blit/copy hooks lock `cb->activeRecordGpu = cb->recordedForGpu = targetGpu`.
- Every subsequent hand-written and `vk.xml`-generated `vkCmd*` executes **only** on `cb->real[targetGpu]`, while `decide_batch_routing` in `src/sync.cpp` strictly honors `cb->recordedForGpu`.
- Generated POD `vkCmd*` wrappers omit unused 4 KB `CfArena` stack frames, `cf_vkQueueSubmit`/`cf_vkWaitForFences`/`cf_vkQueuePresentKHR` use stack/arena storage (zero heap allocs per frame), proc lookup uses O(log N) binary search, and companion `uploadCb[0..1]` command buffers are begun/ended/reset **lazily** only when an actual mid-frame upload or non-RT texture barrier occurs.
- **Measured gain (`probes/cpu_draw_bench.cpp`, 4,000 draws/frame):** CPU recording drops from **`2.48 ms` → `1.36 ms` (-45.2%)**, within `0.04 ms` of native single-GPU (`1.32 ms`).

### Hardware Fence-Tracked Non-Stalling Deferred Destruction
Real engines (such as Unity) assume single-GPU FIFO completion: once Frame $N$'s fence signals, they immediately destroy objects and call `vkFreeMemory` on Frame $N-1$'s resources while the peer GPU may still be executing Frame $N-1$.
- **Strict Frame-Boundary Flip:** `currentAfrGpu` flips exclusively inside `vkQueuePresentKHR`, keeping all pre-acquire offscreen passes and post-acquire swapchain passes of Frame $N$ on the same GPU.
- **Non-Stalling Fence Retirement (`src/memory.cpp`):** Instead of calling synchronous `vkDeviceWaitIdle` in `cf_vkFreeMemory`, all `vkDestroy*` and `vkFreeMemory` (`munmap` / `free`) calls enqueue into `pendingDeferFns` and return in `< 1 µs`. At each present (or when deferred memory hits the **192 MB** high-water cap during massive map unloads), the batch is sealed behind empty hardware fence submits (`vkQueueSubmit(q->real[g], 0, nullptr, fence)`) on **both** GPUs and swept non-blockingly via `vkGetFenceStatus` once both hardware fences signal.
- **Measured gain (`probes/alloc_free_stress.cpp`, 600 frames churning 1.2 GB VRAM+RAM):** **`91.1 FPS` (v1.0) → `198.8–201.6 FPS` (v2.0, `2.18×` faster!)**, `p50=4.86 ms / p99=5.77 ms`, **zero `amdgpu` VM faults**.

### Dynamic SFR Hardware Timestamp Load Balancing
- In SFR mode, GPU0 renders `[0 .. splitY)` plus performs the `copyCb0` bottom-half blit and compositor scanout, while GPU1 renders `[splitY .. H)` plus a `0.07 ms` flush.
- `cmdbuf.cpp` & `swapchain.cpp` attach lightweight hardware `VK_QUERY_TYPE_TIMESTAMP` probes around GPU0 render, GPU0 copy, and GPU1 render, read them back non-blockingly on slot reuse, and smoothly converge `sfrSplitY` (quantized to 16-pixel macrotile boundaries, clamped `[30%, 70%]`) until `GPU0_total == GPU1_render`.
- Each slot stamps `slot.frameSplitY` during recording so `copyCb0` always copies the exact `[frameSplitY .. H)` band that GPU1 rendered — zero seams even during dynamic adjustments.

### Parallel Dual-GPU Pipeline Compilation & `CfQueryPool`
- `CfDevice` runs a persistent peer worker thread (`cf_run_parallel_gpu1`) so `vkCreateGraphicsPipelines` and `vkCreateComputePipelines` compile GPU0 and GPU1 shaders concurrently on two CPU cores.
- `CfQueryPool` tracks per-query `ownerGpu` across `vkCmdResetQueryPool` / `vkCmdBeginQuery` / `vkCmdWriteTimestamp*`, routing `vkGetQueryPoolResults` to the true writer GPU (`618/618` valid AFR timestamps vs `309/618` in v1.0).

---

## 3. System Architecture

```
  Native Vulkan / DXVK (DX8-11) / Mesa Zink (OpenGL 4.6) / Unity
                              |
                      libvulkan.so.1 (Loader)
                              |  (VK_DRIVER_FILES=d500_crossfire_icd.json)
                              v
        +-----------------------------------------------------+
        |          libvulkan_d500_crossfire.so (v2.0)         |
        |   Virtual GPU: "AMD FirePro D500 x2"                |
        |                                                     |
        |  [1] ICD v5 Entry & O(log N) 524-Proc Dispatch      |
        |  [2] Parallel Dual-GPU PSO Compile & CfQueryPool    |
        |  [3] 2MB-THP USERPTR Memory & Fence-Tracked Defer   |
        |  [4] Single-GPU AFR Recorder & Lazy uploadCb        |
        |  [5] Zero-Alloc AFR/SFR Router & SYNC_FD Bridging   |
        |  [6] Direct-OPTIMAL-THP Swapchain & Dynamic SFR     |
        +--------------------------+--------------------------+
                                   | dlopen("libvulkan_radeon.so")
                  +----------------+----------------+
                  v                                 v
       +--------------------+            +--------------------+
       | RADV GPU0 (06:00)  |            | RADV GPU1 (02:00)  |
       | Display Connected  |  2MB THP   | Headless Render    |
       | WSI Swapchain      |<==========>| Direct OPTIMAL Img |
       | Even / Top-Half    |  SYNC_FD   | Odd / Bottom-Half  |
       | 1-Copy (8.5 GB/s)  | (0.07ms!)  | Zero Copy-Out!     |
       +--------------------+            +--------------------+
```

---

## 4. Honest Compatibility Boundaries

Transparent multi-GPU rendering delivers **1.71×–1.95× real FPS** on GPU-bound Vulkan, DXVK (DX8–11), Unity, and Zink (OpenGL) workloads, while respecting physical API boundaries:

1. **Temporal Inter-Frame Dependencies (TAA, FSR/XeSS, SSR/SSAO history, auto-exposure, GPU ping-pong particles):**
   - Frame $N$ reads render targets written in Frame $N-1$. Under AFR, GPU1 holds Frame $N-1$ while GPU0 holds Frame $N-2$.
   - *Mitigation:* `d500-crossfire` tracks per-image `lastWriterGpu`, logs live `hazards=` counts when `D500_CF_STATS=1`, and supports `D500_CF_HAZARD_SYNC=1` — or disable TAA / use `D500_CF_MODE=sfr`.
2. **Screen-Space Cross-Seam Post-Processing in SFR:**
   - Full-screen blur/bloom/DOF sampling across `y = splitY` can produce a visible midline seam in `sfr` mode, and vertex/shadow passes run on both GPUs.
3. **DX12 (`VKD3D-Proton`) & `VK_KHR_buffer_device_address` (BDA):**
   - Raw 64-bit GPU virtual addresses passed into shaders differ across two independent DRM devices without kernel VA-pinning. This ICD cleanly advertises `bufferDeviceAddress = VK_FALSE`.
4. **CPU-Bound / VSync-Capped Games:**
   - Multi-GPU scales GPU-bound throughput; CPU-limited or VSync-locked workloads run cooler/quieter rather than exceeding the CPU/VSync cap.
