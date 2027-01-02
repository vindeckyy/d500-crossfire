# D500-CrossFire (`d500-crossfire`) — Virtual Dual-GPU Vulkan ICD v2.3.1 Architecture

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

> **Status in v2.2 → Solved in v2.3 via Dedicated Hardware Async SDMA (`si_dma`).**
> The direct-to-userptr peer path described in Discovery #2 remains **permanently
> disabled on Tahiti (`0x6780..0x679f`)**: Tahiti's CB/CMASK metadata issues
> sub-cacheline read-modify-writes into coherent-snooped PCIe system memory,
> tripping PCIe completion timeouts and Apple SMC `MSSD=-2` resets.
>
> ### Discovery #3 (v2.3 Breakthrough): Why RADV Hit `2.1 GB/s` — and Unlocking `9.94 GB/s` Zero-CU-Stall Hardware Async `si_dma`
> In v2.2, pure-VRAM rendering was safe, **but** RADV on GFX6 Southern Islands only
> exposes a single Vulkan queue (`queueFamilyCount = 1`, `GFX` ring). Consequently,
> `vkCmdCopyImageToBuffer` executed as a 3D/compute shader copy on `GFX` writing
> scattered cachelines over PCIe to snooped `USERPTR` RAM at **`2.13 GB/s` (`3.9–4.2 ms`
> @ 1080p)** while blocking all 24 CUs / 1,536 shaders on GPU1!
>
> Querying `amdgpu_query_hw_ip_info(AMDGPU_HW_IP_DMA)` and disassembling `si_dma_emit_copy_buffer`
> from the running `amdgpu.ko` revealed that **each FirePro D500 physically has two
> live hardware async DMA engines (`si_dma` v1.0, `rings_mask = 0x3`)** completely
> independent of the 3D `GFX` ring:
> 1. `src/sdma.cpp` opens isolated `amdgpu_device_initialize2(..., deduplicate_device=false)`
>    handles per GPU and allocates per-slot linear GDDR5 VRAM bounce BOs with
>    **`AMDGPU_GEM_CREATE_EXPLICIT_SYNC`** (preventing false implicit `dma_resv` stalls
>    against RADV's `global_bo_list`) imported into RADV on the same GPU.
> 2. GPU1 `GFX` performs only a **`0.16 ms` (`0.09 ms` SFR half-frame) local 240 GB/s
>    GDDR5 VRAM detile** (`peerSwapImage1 → sdmaVram1`) and immediately frees all 24 CUs
>    to render the next frame.
> 3. Chained explicitly via `SYNC_FD` / `drm_syncobj`, GPU1 `si_dma` streams
>    `sdmaVram1 → xferHostPtr` at **`9.94 GB/s` (`0.834 ms` full / `0.432 ms` SFR half)**,
>    and GPU0 `si_dma` streams `xferHostPtr → sdmaVram0` at **`8.47 GB/s` (`0.979 ms` full /
>    `0.477 ms` SFR half)** (`0.996 ms` simultaneous full-duplex!), followed by a **`0.16 ms`
>    (`0.11 ms` SFR) local GDDR5 VRAM retile** into `realSwapImage0`.
> 4. Combined with 2-stage full-duplex `si_dma` pipelining (`~1.38 ms` @ 1080p),
>    `CfAsyncQueueWorker` + hardware-syncobj-gated `T/2` pacing, `CfMegaArena` sub-allocation,
>    half-band page-aligned SFR copies, band-subdividing SFR load balancing, SFR zero-area
>    scissor draw culling, GFX6 dynamic-state deduplication, LTO, and `48 MiB` fence-retired
>    `USERPTR`/`DEVICE_LOCAL` slab pools, **v2.3+ surpasses even the unsafe v2.0 direct-userptr
>    numbers on the 100% stable pure-VRAM Tahiti profile**:
>    - `cf-bench` 1080p `--iters 128`: **64.58 FPS (`1.97×`, `p50=15.42 ms`)** AFR / **63.23 FPS (`1.93×`, `p50=15.72 ms`)** SFR
>    - `cf-bench` 1080p `--iters 64`:  **125.91 FPS (`1.94×`, `p50=7.91 ms`)** AFR / **124.09 FPS (`1.91×`, `p50=7.96 ms`)** SFR
>    - `cf-bench` 1080p `--iters 24`:  **324.50 FPS (`1.93×`, `avg=3.08 ms`)** AFR / **323.47 FPS (`1.92×`, `p50=3.05 ms`)** SFR
>    - `cf-bench` 1080p `--iters 12`:  **469.01 FPS (`1.88×`, `avg=2.13 ms`)** AFR / **453.45 FPS (`1.82×`, `p50=2.18 ms`)** SFR
>    - `cf-cm-sim` 1080p (5,601 draws, 2,000 BOs): **599.4 FPS (`1.67 ms`, `2.25×` v2.3.1 AFR, `3.23×` stock SINGLE)**; up to **710.6–721.4 FPS** low-fill
>    - `cpu_draw_bench` (4,000 draws): **148.3 FPS (`1.95×`, `0.49 ms` CPU)** AFR / **143.5 FPS (`1.88×`, `0.57 ms` CPU)** SFR
>    - `alloc_free_stress` (1.2 GB churn): **342.3 FPS (`2.08×`, `p50=2.89 ms`)** AFR / **343.5 FPS (`2.09×`, `p50=2.82 ms`)** SFR

---

## 2. v2.3 CPU, Memory-Pool, Pacing & SFR Load-Balancing Optimizations

### Predictive Single-GPU Secondary CB Recording, GFX6 State Deduplication & LTO (`-flto=auto`)
- On `ONE_TIME_SUBMIT` primary command buffers in AFR mode, `cf_vkCmdBeginRenderPass`, `cf_vkCmdBeginRendering`, `cf_vkCmdDispatch*`, and swapchain blit/copy hooks lock `cb->activeRecordGpu = cb->recordedForGpu = targetGpu`.
- **Predictive Single-GPU Secondary CBs with Self-Healing Tape (`src/cmdbuf.cpp`):** Multi-threaded engines like Unity 6 (`NativeGfxJobs`, 4 worker threads) record thousands of draws into `ONE_TIME_SUBMIT | RENDER_PASS_CONTINUE` secondary command buffers before `vkAcquireNextImageKHR`. `cf_vkBeginCommandBuffer` predicts the target AFR GPU (`secWorkerLeadParity` automatically learns `0`-frame vs `1`-frame worker lead parity!) and records RADV commands onto **only** that GPU while capturing a compact L1 command tape (`secTape`). If a secondary CB ever executes on the opposite GPU or encounters an untaped command mid-recording, `replay_sec_tape_to_gpu` transparently materializes and replays the peer command buffer with zero lost state.
- **Zero-`CfArena` GFX6 Dynamic-State & Multi-Set Descriptor Deduplication:** Hot command hooks (`SetVertexInputEXT`, 4-set + 8-dynamic-offset `BindDescriptorSets`, `SetStencilReference`, `BindPipeline`, `SetViewport`, `SetScissor`, `BindVertexBuffers`, `BindIndexBuffer`, `PushConstants`, `Draw*`, plus stack-flattened `vkUpdateDescriptorSetWithTemplate`) avoid `CfArena` stack frames and byte-deduplicate redundant state — eliminating thousands of GFX6 hardware `CONTEXT_REG` context rolls on both Tahiti GPUs (boosting even single-GPU `SINGLE` throughput by `+34%–55%` on Unity 6 URP workloads!).

### `CfMegaArena` Bitmask Sub-Allocator, `CfAsyncQueueWorker` & 2-Stage Full-Duplex `si_dma`
- **Eliminating Kernel `O(N_bos)` `hmm_range_fault()` & `global_bo_list` Scaling + Tahiti 1 GiB GART Protection (`src/memory.cpp`, `src/instance.cpp`, `src/resources.cpp`):** Profiling 1,200–2,000 live BOs in Unity 6 revealed that `200+` individual `AMDGPU_GEM_USERPTR` BOs triggered `200+` separate `hmm_range_fault()` page-table walks inside `amdgpu_cs_parser_bos()` on every `DRM_IOCTL_AMDGPU_CS`. `CfMegaArena` (`D500_CF_MEGA_ARENA=1`) packs `<= 512 KiB` `HOST_VISIBLE` allocations (`16 KiB` blocks) into `16 MiB` `MegaUserptrChunk` BOs (`64 MiB` cap) and `<= 128 KiB` non-dedicated `DEVICE_LOCAL` allocations (`16 KiB` blocks) into `16 MiB` `MegaVramChunk` BOs (`64 MiB` cap). Simultaneously, `instance.cpp` clamps Tahiti's non-`DEVICE_LOCAL` GTT heap size to `640 MiB` (`512 MiB` budget, overriding RADV's `15.65 GiB` report on a `1,024 MiB` hardware GART), `resources.cpp` restricts `VK_IMAGE_TILING_OPTIMAL` images to pure `DEVICE_LOCAL` memory types (never snooped `USERPTR`), and `memory.cpp` enforces a hard `816/768 MiB` Tahiti GART circuit-breaker with proactive GPU0 WC-GTT overflow (`total0 - 384 MiB`).
- **Zero-Sleep Async CS/WSI Worker & Hardware-Syncobj-Gated `T/2` Pacer (`src/sync.cpp`, `src/swapchain.cpp`, `src/sdma.cpp`):** `CfAsyncQueueWorker` (`D500_CF_ASYNC_QUEUE=1`) drains a 64-slot ticketed ringbuffer on a dedicated per-queue thread (preserving strict single-thread sequential `DRM_IOCTL_AMDGPU_CS` safety on Tahiti!), coalesces consecutive `0`-wait intra-submit batches (`D500_CF_COALESCE_SUBMIT=1`), cuts render-thread `submit + present` time to **`0.01 ms/frame`**, splits `>= 1 MiB` `si_dma` handoffs into 2 full-duplex PCIe Gen3 x16 stages (`~1.81 ms -> ~1.38 ms`), and polls GPU0's `soDone[0]` hardware syncobj (`timeout_nsec=0`) before background `T/2` odd-frame flushes so an unsignaled cross-GPU wait never blocks GPU0's single GFX ring ahead of even-frame 3D passes.
- **Measured Unity 6 URP Replica Gain (`probes/cm_sim_bench.cpp`, 1920×1080 fullscreen, 5,601 draws, 2,000 live BOs):** **`266.8 FPS` (`3.75 ms`, `v2.3.1` AFR) → `599.4 FPS` (`1.67 ms`, `2.25×` — more than doubled, `3.23×` stock single-GPU!)**, reaching **`710.6–721.4 FPS` (`1.39 ms`, `p99=2.19 ms`)** on high-draw low-fill 1080p scenes, and **`171–298 FPS` sustained (`p50=212.4`, `p90=298.1`, up to `469.8 FPS` in lobby)** across 45+ minute real *Combat Master* sessions.

### 48 MiB Pinned `USERPTR` + 48 MiB Fence-Retired `VRAM` Slab Pools, Tahiti 1 GiB GART Guard & GPU0 WC-GTT Overflow
Real engines (such as Unity) assume single-GPU FIFO completion: once Frame $N$'s fence signals, they immediately destroy objects and call `vkFreeMemory` on Frame $N-1$'s resources while the peer GPU may still be executing Frame $N-1$.
- **Strict Frame-Boundary Flip & Present-Thread Offscreen Single-GPU Recording:** `currentAfrGpu` flips exclusively inside `vkQueuePresentKHR`, keeping all pre-acquire offscreen passes and post-acquire swapchain passes of Frame $N$ on the same GPU, and `ONE_TIME_SUBMIT` primary offscreen passes recorded on the presentation thread lock directly to `currentAfrGpu` when free of unmirrored non-RT transfers.
- **Per-`CfDescriptorSet` In-Flight Reuse Gating (`src/resources.cpp`, `src/cmdbuf.cpp`, `src/sync.cpp`):** `CfCommandBuffer` tracks bound `CfDescriptorSet*` handles in an $O(1)$ 2-way set-associative epoch-tagged cache and stamps per-set `lastSubmitSerial[0..1]` at `vkQueueSubmit`. `vkUpdateDescriptorSets`, `vkUpdateDescriptorSetWithTemplate`, and `vkFreeDescriptorSets` wait *only* on the exact descriptor sets being mutated/freed (never on unrelated sets sharing a large `VkDescriptorPool`, which previously serialized AFR after Unity asset unloads).
- **Non-Stalling Fence Retirement, Dual Memory Pools & Pressure/TTL Reclamation (`src/memory.cpp`, `src/instance.cpp`):** All `vkDestroy*` and `vkFreeMemory` calls enqueue into `pendingDeferFns` and seal behind empty hardware fence submits on **both** GPUs. Once both fences signal, larger `HOST_VISIBLE` `MADV_DONTFORK` slabs recycle into `userptrPool` (up to **48 MiB**) and plain non-dedicated `DEVICE_LOCAL` allocations recycle into `vramPool` (up to **48 MiB** per GPU), complementing the `64 MiB` `MegaUserptr` and `64 MiB` `MegaVram` sub-allocators. `cf_maintenance_trim_pools` and `vkTrimCommandPool` automatically expire idle slabs (`>90` frames VRAM / `>180` frames `USERPTR`), trim pools whenever live sysfs `mem_info_vram_used` exceeds 72% (`65%` on budget queries) or Tahiti `mem_info_gtt_used` exceeds `384 MiB` of its `1,024 MiB` GART, clamp Tahiti's non-`DEVICE_LOCAL` GTT heap size to `640 MiB` (`512 MiB` budget), enforce a hard `816/768 MiB` GART circuit-breaker, and spill GPU0 overflow non-RT `DEVICE_LOCAL` allocations (`> total0 - 384 MiB`) into uncached WC GTT while GPU1 uses its free 240 GB/s GDDR5 VRAM (`+448 MiB` `VK_EXT_memory_budget` allowance).
- **CPU-Budget-Aware Pipelined AFR Pacer (`src/swapchain.cpp`):** Combines pipelined odd-frame SDMA overlap (`D500_CF_OVERLAP_COPY=1`) with half-period pacing (`waitSec = min(evenPeriod * pace_factor, evenPeriod - 1.35 * cpuElapsedSec)`), keeping `p50`–`p99` frame-time spread within `~0.2 ms` on GPU-bound frames without sleeping into the CPU preparation budget of streaming/CPU-heavy frames.
- **Measured gain (`probes/alloc_free_stress.cpp`, 600 frames churning 1.2 GB VRAM+RAM + queries):** **`156.2 FPS` (`0.95×` in v2.2 AFR) → `342.3 FPS` (`2.08×`, `p50=2.89 ms`, `p99=3.61 ms`) in v2.3 AFR** and **`343.5 FPS` (`2.09×`, `p50=2.82 ms`, `p99=3.69 ms`) in v2.3 SFR**, with **`618/618` valid timestamps**, **0 leaked FDs** across 25 live swapchain recreations, and **zero `amdgpu` VM faults**.

### Half-Band SFR Transfers, Binary-Search Auto-Balancer & Zero-Area Scissor Culling
- In SFR mode, GPU0 renders `[0 .. splitY)` and executes a `~0.11 ms` local VRAM `copyCb0` retile, while GPU1 renders `[splitY .. H)` and executes a `~0.09 ms` local VRAM `releaseCb1` detile of **only** `[splitY .. H)` into page-aligned bounce offset `0` (`~0.43 ms` GPU1 `si_dma` + `~0.48 ms` GPU0 `si_dma`).
- `update_sfr_dynamic_balance` measures per-GPU hardware timestamps (`render + local VRAM copy`) and subdivides the slower GPU's active vertical span (`[16 .. H-16]`, 16-pixel macrotile aligned) via binary-search steps without rejecting near-zero culled halves.
- When `D500_CF_SFR_CULL=1` (default), graphics draw calls in an SFR swapchain pass whose clamped per-GPU scissor has zero area are skipped on that GPU whenever the bound pipeline has no pre-rasterization storage writes, active queries, or transform feedback (lazily flushing any deferred empty scissor before unculled draws).

### Parallel Dual-GPU Pipeline Compilation & `CfQueryPool`
- `CfDevice` runs a persistent peer worker thread (`cf_run_parallel_gpu1`) so `vkCreateGraphicsPipelines` and `vkCreateComputePipelines` compile GPU0 and GPU1 shaders concurrently on two CPU cores.
- `CfQueryPool` tracks per-query `ownerGpu` across `vkCmdResetQueryPool` / `vkCmdBeginQuery` / `vkCmdWriteTimestamp*`, routing `vkGetQueryPoolResults` to the true writer GPU (`618/618` valid AFR timestamps vs `309/618` in v1.0).

---

## 3. System Architecture

```
  Native Vulkan 1.0-1.3 / DXVK 2.x (DX8-11) / Mesa Zink (OpenGL 4.6) / Unity
                              |
                      libvulkan.so.1 (Loader)
                              |  (VK_DRIVER_FILES=d500_crossfire_icd.json)
                              v
        +---------------------------------------------------------------+
        |           libvulkan_d500_crossfire.so (v2.3.1, LTO)           |
        |   Virtual GPU: "AMD FirePro D500 x2 (CrossFire-VK)"           |
        |                                                               |
        |  [1] ICD v5 Entry & O(log N) 524-Proc Dispatch (439D + 85I)   |
        |  [2] Parallel Dual-GPU PSO Compile & CfQueryPool Ownership    |
        |  [3] 64MB MegaArenas + 48MB Pools + 1GB GART Guard & WC Spill |
        |  [4] Single-GPU Primary + Taped Sec-CBs, Dedup & SFR Cull     |
        |  [5] CfAsyncQueueWorker, Coalescing & SYNC_FD Bridges         |
        |  [6] 2-Stage Full-Duplex Async SDMA & Syncobj-Gated Pacer     |
        +------------------------------+--------------------------------+
              dlopen("libvulkan_radeon.so") + isolated libdrm_amdgpu
             (linked --no-as-needed for Steam Pressure Vessel capture)
                  +--------------------+--------------------+
                  v                                         v
       +-----------------------+                 +-----------------------+
       |  GPU0 (PCI 06:00.0)   |  MADV_DONTFORK  |  GPU1 (PCI 02:00.0)   |
       |  Display WSI + 3D GFX |   Host Userptr  |  Headless 3D GFX      |
       |  Even / Top-Half VRAM |<===============>|  Odd / Bot-Half VRAM  |
       |  0.16ms VRAM Retile   |  si_dma0/1 Ring |  0.16ms VRAM Detile   |
       |  si_dma In: 8.47 GB/s |  SYNC_FD Chain  |  si_dma Out: 9.94GB/s |
       +-----------------------+                 +-----------------------+
```

---

## 4. Tahiti / GCN 1.0 Hardware Safety, Memory & Synchronization Invariants

Every hard reset (`Apple SMC MSSD=-2`), ring deadlock (`PKT3_WAIT_REG_MEM`), or kernel TTM slowdown encountered during Mac Pro 6,1 dual-Tahiti bring-up traced to a specific hardware or `amdgpu.ko` invariant now enforced directly in the ICD:

1. **Pure-VRAM Rendering Only — Never CB/CMASK over Snooped PCIe `USERPTR` (`src/swapchain.cpp`):**
   - On Tahiti (`0x6780..0x679f`), `D500_CF_DIRECT_PEER` is hardware-clamped off (`0`). Tahiti's Color Block / CMASK decompressors emit sub-cacheline read-modify-writes that trip PCIe completion timeouts when backed by coherent-snooped Xeon E5 v2 system RAM. All rendering targets local GDDR5 VRAM (`240 GB/s`).
2. **Serialized Dual-GPU `DRM_IOCTL_AMDGPU_CS` on Shared `current->mm` (`src/instance.cpp`, `src/sync.cpp`):**
   - Concurrent `DRM_IOCTL_AMDGPU_CS` ioctls from two threads against two Tahiti DRM devices sharing `AMDGPU_GEM_USERPTR` ranges in the same `mm_struct` race inside `amdgpu_ttm_tt_get_user_pages` / HMM notifier validation and trip `MSSD=-2`. `CfQueue::parallelSubmit` is hardware-clamped to `false` on Tahiti (`Checked dual-GPU queue submission enabled (sequential + async-cs-wsi-coalesce)`): `CfAsyncQueueWorker` offloads `DRM_IOCTL_AMDGPU_CS`, `si_dma`, and `vkQueuePresentKHR` off the render thread onto a **single** per-queue worker thread so dual-GPU CS ioctls never execute concurrently across threads, while shader PSO compilation (`cf_run_parallel_gpu1`) still runs concurrently across CPU cores.
3. **Isolated 4 KiB `MADV_DONTFORK` `mmap` VMAs — Never `MADV_HUGEPAGE` or `glibc` Heap (`src/memory.cpp`, `src/swapchain.cpp`):**
   - GCN 1.0 (`gmc_v6_0`) lacks recoverable XNACK page-fault replay. If `khugepaged` collapses 4 KiB pages into a 2 MiB Transparent Hugepage (or if `glibc` `free()` trims a neighboring heap chunk) while an `si_dma` or `GFX` userptr read is in flight, the `mmu_notifier` PTE invalidation faults `gmc_v6_0`. All shared host slabs use dedicated page-aligned `mmap` VMAs marked `MADV_DONTFORK` with `D500_CF_THP=0` by default.
4. **Same-GPU `AMDGPU_GEM_CREATE_EXPLICIT_SYNC` Bounce BOs — Never Cross-GPU `DMA_BUF` (`src/sdma.cpp`):**
   - Cross-GPU PRIME `DMA_BUF` sharing either serializes both devices via `global_bo_list` `dma_resv` fences or triggers `17–34 ms/frame` TTM buffer ping-pong migrations on alternating GPU access. Instead, `src/sdma.cpp` allocates one linear GDDR5 VRAM bounce BO **per GPU** with `AMDGPU_GEM_CREATE_EXPLICIT_SYNC` (imported only into that same GPU's RADV device) and bridges PCIe via dual `AMDGPU_GEM_USERPTR` mappings + explicit `SYNC_FD` / `drm_syncobj` handoffs.
   - The `si_dma` packet encoder (`DMA_PACKET(DMA_PACKET_COPY=3, sub_cmd=4 [byte-linear], count)` = `0x34000000 | count`, `0x0ff000`-byte 4 KiB-aligned chunks within the `0x0ffff8` hardware limit) specifically checks `AMDGPU_HW_IP_DMA` `hw_ip_version_major == 1` (GFX6 Southern Islands) and cleanly falls back to pure-Vulkan `xferBuf` copies on newer DMA IP generations or when `D500_CF_SDMA=0`.
5. **Bounded 1,024 MiB GART & 3 GiB VRAM Footprint (`64 MiB` MegaArenas + `48 MiB` Pools + `640 MiB` GTT Heap Clamp + `816/768 MiB` Circuit-Breaker + `OPTIMAL` Image Pure-VRAM Mask):**
   - Tahiti provides `1,024 MiB` of physical `gmc_v6_0` GART alongside `3,072 MiB` of GDDR5 VRAM (and RADV validates every `VkDeviceMemory` BO in `global_bo_list` simultaneously on every `DRM_IOCTL_AMDGPU_CS`), yet RADV advertises 50% of system RAM (`15.65 GiB`) for `memoryHeaps[1]`. `src/instance.cpp` clamps non-`DEVICE_LOCAL` GTT heap size to **`640 MiB`** (`512 MiB` `VK_EXT_memory_budget`), `src/resources.cpp` masks `VK_IMAGE_TILING_OPTIMAL` images to pure `DEVICE_LOCAL` non-`HOST_VISIBLE` memory types (preventing snooped-PCIe CMASK/tile faults), and `src/memory.cpp` caps deferred batches at **`32 MiB` / `512` items**, bounds `MegaUserptr`/`MegaVram` sub-allocators to **`4 × 16 MiB` (`64 MiB`)** each and `userptrPool`/`vramPool` to **`48 MiB`** each (`90`/`180`-frame idle TTL, trimmed above `72%` VRAM or `384 MiB` GTT), spills excess non-RT GPU0 `DEVICE_LOCAL` allocations (`> total0 - 384 MiB`) into uncached WC GTT (`<= 704 MiB`), and enforces a hard `816/768 MiB` Tahiti GART circuit-breaker.
6. **Lazy GCN 1.0 CMASK/FMASK/HTILE Peer Initialization & Companion `uploadCb` Signaling (`src/cmdbuf.cpp`, `src/resources.cpp`):**
   - Under AFR, an offscreen render target first cleared on GPU0 can be read or rendered on GPU1 on a later frame with uninitialized GCN 1.0 CMASK/FMASK/HTILE metadata, hanging CB/DB decompression. `cf_ensure_peer_image_initialized` tracks `CfImage::initGpuMask` and stages uninitialized peer attachments into the render pass's **`initialLayout`** (never `finalLayout`) before entry, while atomic `CfImage::wrapperRefs` refcounting prevents UAF when engines destroy `VkImage` handles ahead of cached `VkFramebuffer`/`VkImageView`/`VkDescriptorSet` wrappers.
   - Queries (`vkCmdResetQueryPool`, `vkCmdBeginQuery`/`EndQuery`, `vkCmdWriteTimestamp*`) and `VkEvent` operations recorded on a single-GPU AFR command buffer emit lightweight companion ops onto the peer GPU's `uploadCb` so subsequent `vkCmdCopyQueryPoolResults(WAIT_BIT)` or `vkCmdWaitEvents` calls never stall on `PKT3_WAIT_REG_MEM`.
7. **Utility-Process Auto-Bypass (`src/icd_entry.cpp`):**
   - Desktop compositors (`Hyprland`, `Xwayland`), `steam` / `steamwebhelper`, browsers, media players, and `vulkaninfo` automatically drop to `CfMode::SINGLE` unless `D500_CF_FORCE_ALL=1` is set, ensuring background processes allocate zero peer VRAM bounce BOs, `si_dma` contexts, or GART userptr slabs while a game runs.
8. **Zero-Cleared VRAM BOs, Synchronous GPUVM Map Updates & X11 Suboptimal Storm Suppression (`src/icd_entry.cpp`):**
   - `cf_get_radv_lib()` ensures `RADV_DEBUG` contains `zerovram` (prevents uninitialized `0xFFFFFFFF` indirect draw counts or SSBO loop bounds from hanging the GCN 1.0 GFX ring), defaults `radv_wait_for_vm_map_updates=true` (guarantees GPUVM PTE updates complete before cross-GPU `USERPTR` / `SYNC_FD` submissions execute), and defaults `vk_x11_ignore_suboptimal=true` (suppresses Xwayland `VK_SUBOPTIMAL_KHR` swapchain recreation storms).

### Crash & Hang Diagnostics on Mac Pro 6,1
- **Kernel parameters:** Booting with `amdgpu.lockup_timeout=1000 amdgpu.gpu_recovery=0` ensures a stalled `GFX` or `si_dma` ring logs its exact `VM_CONTEXT1_PROTECTION_FAULT_ADDR` / ring read-write pointers to `dmesg` (`journalctl -k -b -1`) rather than triggering a silent bus reset.
- **Live engine utilization & breadcrumbs:** Per-process GPU engine activity is exposed by the kernel in `/proc/<pid>/fdinfo/*` (`drm-engine-gfx` and `drm-engine-dma`). `d500-cf doctor` (`scripts/d500-cf-doctor`) also detects an optional `gpu-crash-log.service` systemd unit (a 1 Hz sampler logging CPU, load, memory, fan RPM, and GPU/SMC thermal sensors to `/var/log/gpu-crash-tail.log`) when diagnosing silent Apple SMC power cuts.

---

## 5. Honest Compatibility Boundaries

Transparent multi-GPU rendering delivers **1.88×–2.25× measured real FPS** across GPU-bound, high-FPS, draw-call-heavy, and streaming benchmarks on the stable Tahiti profile, while respecting physical API boundaries:

1. **Temporal Inter-Frame Dependencies (TAA, FSR/XeSS, SSR/SSAO history, auto-exposure, GPU ping-pong particles):**
   - Frame $N$ reads render targets written in Frame $N-1$. Under AFR, GPU1 holds Frame $N-1$ while GPU0 holds Frame $N-2$.
   - *Mitigation:* `d500-crossfire` tracks per-image `lastWriterGpu`, logs live `hazards=` counts when `D500_CF_STATS=1`, and supports `D500_CF_HAZARD_SYNC=1` — or disable TAA / use `D500_CF_MODE=sfr`.
2. **Screen-Space Cross-Seam Post-Processing in SFR:**
   - Full-screen blur/bloom/DOF sampling across `y = splitY` can produce a visible midline seam in `sfr` mode. While `D500_CF_SFR_CULL=1` skips swapchain draws whose scissor falls completely outside a GPU's band, unscissored full-screen draws and offscreen shadow/G-buffer passes execute on both GPUs.
3. **DX12 (`VKD3D-Proton`), DXVK 3.x & `VK_KHR_buffer_device_address` (BDA):**
   - Raw 64-bit GPU virtual addresses passed into shaders differ across two independent DRM devices (~50% mismatch rate across mirrored buffers) without kernel VA-pinning. The ICD advertises `bufferDeviceAddress = VK_FALSE` in dual-GPU `AFR`/`SFR` modes (use **DXVK 2.x / Proton 9.0** for dual-GPU DX8–11) and automatically enables `bufferDeviceAddress = VK_TRUE` in `SINGLE` mode so DXVK 3.x and VKD3D-Proton titles run cleanly on GPU0.
4. **CPU-Bound / VSync-Capped Games:**
   - Multi-GPU scales GPU-bound throughput; CPU-limited or VSync-locked workloads run cooler/quieter rather than exceeding the CPU/VSync cap.
   - Measured on a capped *Combat Master* session: the main thread sat at ~60–68% of one core with both GPUs near 45%. When GPU, CPU and main thread are *all* well under 100% simultaneously, the game is frame-capped, and no amount of dual-GPU scaling will raise it.
5. **Cross-GPU PCIe transfer overhead (~0.32 ms 3D ring cost @ 1080p with 2-stage full-duplex `si_dma`):**
   - By detiling/retiling locally in GDDR5 VRAM (`~0.16 ms` per GPU) and pipelining linear frames in 2 full-duplex stages (`~1.38 ms` @ 1080p) across PCIe 3.0 x16 on Tahiti's dedicated hardware `si_dma` engines (`9.94 GB/s` out / `8.47 GB/s` in) concurrently with 3D shading, cross-GPU transfer overhead is reduced below `0.35 ms` of 3D engine time at 1080p, enabling `1.88×–2.25×` scaling from 32 FPS all the way past 469–720+ FPS.

---

## 6. Portable Distribution, ABI Compatibility & Cross-Distro Runtime (`v2.3.1`)

- **Baseline Portable Binaries (`CMakeLists.txt`, `src/portable_abi.cpp`, `src/cf_internal.h`):**
  - Enabling `-DCF_PORTABLE_BINARY=ON` compiles with `-march=x86-64`, statically links `libstdc++` and `libgcc` (eliminating `GLIBCXX_*` runtime mismatches across distros), embeds an rpath for `/run/opengl-driver/lib`, and wraps toolchain-injected `arc4random` (`GLIBC_2.36`) and `__isoc23_strtoul` (`GLIBC_2.38`) symbols so prebuilt archives require only **`GLIBC <= 2.35`** (Ubuntu 22.04+, Debian 12+, Steam Linux Runtime `sniper`, Fedora, openSUSE, Arch/Omarchy, Void, Gentoo, Solus, RHEL 9+).
  - Driver integer parsing uses `cf_parse_int` / `cf_parse_u64` instead of `atoi` / `strtoull` to avoid C23 `__isoc23_*` symbol redirects on newer GCC/glibc builders.
  - System Vulkan header discovery verifies `VK_VERSION_1_4` (required by `VkMemoryMapInfo` / `VkMemoryUnmapInfo`) and automatically falls back to Khronos `Vulkan-Headers v1.4.304` via `FetchContent` when system headers are older (e.g., Ubuntu 24.04 LTS) or absent.
- **Generic Dual-GPU Display Selection (`src/instance.cpp`):**
  - Prefers Mac Pro 6,1 PCI bus `06:00.0` when present and otherwise selects the first enumerated discrete GPU for WSI display, supporting arbitrary identical dual-RADV AMD pairs with automatic pure-Vulkan transfer fallback outside GFX6 `si_dma` v1.x.
- **Automated Release Packaging & Zero-Python User Tooling:**
  - `scripts/package-release.sh` builds `-DCF_PORTABLE_BINARY=ON`, runs `cf-sync-test`, audits ELF dynamic dependencies and `GLIBC` symbol ceilings, strips binaries, and generates versioned/latest tarballs plus `SHA256SUMS` (automated by `.github/workflows/ci.yml` and `.github/workflows/release.yml`).
  - `scripts/install.sh` (curl-pipe ready), `scripts/d500-cf`, `scripts/d500-cf-doctor`, `scripts/d500-cf-run`, and `scripts/d500-cf-gl` operate without Python, auto-detecting distro packages, 64/32-bit ELF RADV paths, desktop session hooks (`uwsm`, `systemd` `environment.d`, KDE Plasma, X11 `~/.xsessionrc`, OpenRC/runit `~/.profile`, Flatpak Steam), and live Vulkan loader health.
  - `bench/cf_bench.cpp` resolves `shader.vert.spv` / `shader.frag.spv` relative to `/proc/self/exe` (falling back to `CF_BENCH_SPV_DIR` and `build/`), enabling relocatable benchmark installs in `~/.local/share/d500-crossfire`.
