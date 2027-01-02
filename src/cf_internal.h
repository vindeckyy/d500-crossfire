#pragma once

#define VK_USE_PLATFORM_WAYLAND_KHR
#define VK_USE_PLATFORM_XCB_KHR
#define VK_USE_PLATFORM_XLIB_KHR
#include <vulkan/vulkan.h>
#include <vulkan/vk_icd.h>
#include "cf_radv_dispatch.h"
#include "sdma.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// =============================================================================
// Configuration & Telemetry
// =============================================================================

enum class CfMode {
    AFR,    // Alternate Frame Rendering (even frames GPU0, odd frames GPU1)
    SFR,    // Split Frame Rendering (top half GPU0, bottom half GPU1)
    SINGLE, // GPU0-only baseline through our ICD
};

struct CfConfig {
    CfMode mode = CfMode::AFR;
    float sfr_split = 0.5f;
    bool sfr_dynamic = true;
    bool sfr_scissor_cull = true;   // Cull draws whose clamped SFR scissor has 0 area on that GPU!
    bool direct_peer_image = false; // MUST default false on Tahiti+Xeon: CB/CMASK over snooped PCIe deadlocks bus!
    bool swapchain_thp = false;     // Disabled by default: prevents khugepaged PTE collapse on GCN 1.0 userptr!
    bool afr_overlap_copy = true;   // Pipelined AFR odd-frame handoff: overlaps async si_dma + GPU0 retile/present with GPU0 next-frame render!
    bool async_submit = false;      // MUST default false on Tahiti: concurrent dual-GPU DRM_AMDGPU_CS on shared userptr mm_struct trips MSSD=-2!
    bool async_queue = true;        // Offload sequential DRM_IOCTL_AMDGPU_CS, SDMA handoff, X11 WSI present, and true-T/2 odd-frame pacing to a dedicated CfQueue worker thread!
    bool coalesce_submit = true;    // Coalesce back-to-back unfenced same-GPU VkSubmitInfo batches into a single DRM_IOCTL_AMDGPU_CS syscall!
    bool use_userptr_host = true;   // Share HOST_VISIBLE allocations via pooled MADV_DONTFORK userptr (0 forces GTT shadow-sync fallback)
    bool mega_arena = true;         // Sub-allocate small/medium HOST_VISIBLE userptr & DEVICE_LOCAL slabs from 32/64 MiB mega-BOs (slashes RADV global_bo_list & kernel hmm_range_fault by 50x!)
    bool asymmetric_gtt_spill = true; // Spill non-RT GPU0 DEVICE_LOCAL overflow to WC-GTT when display GPU0 VRAM is taxed by desktop apps while GPU1 stays 100% GDDR5!
    bool force_gtt0_spill_test = false; // Test-only hook (D500_CF_FORCE_GTT0_SPILL=1) to deterministically exercise asymmetric GPU0 WC-GTT spill!
    bool single_gpu_record = true;
    bool hazard_sync = false;
    bool stats = false;
    bool debug = false;
    // Gate descriptor updates on descriptor-pool reuse. Reset/Free already do
    // this; updates did not, letting an application rewrite descriptor memory
    // the GPU was still fetching (streaming titles do this constantly on map
    // load). Correctness first, with <0.1% measured cost.
    bool desc_reuse_wait = true;
    // Diagnostic: log whether both GPUs hand out the same device address for a
    // mirrored buffer. DXVK 3.x / VKD3D-Proton require bufferDeviceAddress,
    // which this ICD denies in dual-GPU modes because ~50% of mirrored buffers
    // get divergent GPU VAs across independent DRM devices (SINGLE mode enables
    // BDA automatically).
    bool bda_probe = false;
    // EXPERIMENTAL: advertise bufferDeviceAddress in dual-GPU modes instead of
    // forcing it off. bufferDeviceAddressMultiDevice stays permanently false.
    bool bda_enable = false;
    bool async_sdma = true; // Dedicated GFX6 si_dma hardware async DMA engine (~9.94 GB/s out, 8.47 GB/s in, 0 GFX CU stalls!)
    bool sdma_pipeline = true; // 3-stage full-duplex PCIe Gen3 x16 pipelined si_dma handoff (~1.81 ms -> ~1.25 ms @ 1080p!)
    int max_aniso = 0; // Opt-in maxAnisotropy cap (0 = app default untouched; 1 = off; 2..16 = clamp maxAnisotropy)
    // CPU-budget-aware half-period AFR pacer: spaces overlapped odd-frame
    // presents at ~0.49x of the even-frame period (tightening 1080p heavy p50
    // to 15.42 ms / p95 to 15.70 ms @ 64.58 FPS) without sleeping into the CPU
    // preparation budget of CPU-heavy or streaming frames.
    bool afr_pace = true;
    // Target spacing for the AFR pacer, as a fraction of the measured even-frame
    // period. Too small over-holds the pipeline (costs FPS); too large lets
    // bursty delivery back in (costs latency). Tuned empirically.
    float pace_factor = 0.49f;
    // Pure-Vulkan fallback only (async_sdma == false): prefer an uncached host
    // memory type for xferBuf, falling back to HOST_CACHED if RADV offers none.
    bool xfer_uncached = true;
    // Pure-Vulkan fallback only (async_sdma == false): use a dma-buf staging BO
    // instead of imported host pages. Kept off by default to avoid cross-GPU
    // TTM ping-pong migration; falls back to userptr on any failure.
    bool xfer_dmabuf = false;
    // Diagnostic only: share of AFR frames rendered by GPU0 (0.5 = strict 1:1
    // alternation, pairing each GPU1 odd-frame handoff with the next GPU0 present).
    float afr_gpu0_weight = 0.5f;
    bool force_min_swap_images = true;
    uint32_t min_swap_images = 5;
    bool min_swap_images_explicit = false;
    int force_present_mode = -1; // -1=app default, 0=IMMEDIATE, 1=MAILBOX, 2=FIFO
    int dump_frame = -1;
    std::string dump_path;
};

const CfConfig& cf_get_config();
const char* cf_mode_name(CfMode m);

// Portable base-10 integer parsers: avoids glibc >= 2.38 C23 __isoc23_strtol /
// __isoc23_strtoull symbol redirects so prebuilt binaries run on older distros
// (Ubuntu 22.04+, Debian 12+, RHEL 9+, Steam Linux Runtime sniper, etc.).
static inline int cf_parse_int(const char* s) {
    if (!s) return 0;
    while (*s == ' ' || *s == '\t' || *s == '\n' || *s == '\r') ++s;
    bool neg = false;
    if (*s == '-' || *s == '+') {
        neg = (*s == '-');
        ++s;
    }
    uint64_t acc = 0;
    while (*s >= '0' && *s <= '9') {
        acc = acc * 10u + (uint64_t)(*s - '0');
        if (acc > 0x7fffffffULL) break;
        ++s;
    }
    return neg ? -(int)acc : (int)acc;
}

static inline uint64_t cf_parse_u64(const char* s) {
    if (!s) return 0;
    while (*s == ' ' || *s == '\t' || *s == '\n' || *s == '\r') ++s;
    if (*s == '+') ++s;
    uint64_t acc = 0;
    while (*s >= '0' && *s <= '9') {
        acc = acc * 10u + (uint64_t)(*s - '0');
        ++s;
    }
    return acc;
}

#define CF_LOG(fmt, ...) do { \
    if (cf_get_config().debug) \
        std::fprintf(stderr, "[d500-cf] " fmt "\n", ##__VA_ARGS__); \
} while (0)

#define CF_INFO(fmt, ...) do { \
    std::fprintf(stderr, "[d500-cf] " fmt "\n", ##__VA_ARGS__); \
} while (0)

// =============================================================================
// Fast stack-first bump arena for handle/struct unwrapping
// =============================================================================

struct CfArena {
    alignas(16) uint8_t stackBuf[4096];
    size_t offset = 0;
    std::vector<void*> heapBlocks;

    CfArena() = default;
    ~CfArena() {
        for (void* p : heapBlocks) std::free(p);
    }
    CfArena(const CfArena&) = delete;
    CfArena& operator=(const CfArena&) = delete;

    template <typename T>
    T* alloc(size_t count) {
        size_t bytes = sizeof(T) * count;
        if (bytes == 0) return nullptr;
        size_t align = alignof(T) < 8 ? 8 : alignof(T);
        size_t aligned = (offset + align - 1) & ~(align - 1);
        if (aligned + bytes <= sizeof(stackBuf)) {
            void* p = stackBuf + aligned;
            offset = aligned + bytes;
            return reinterpret_cast<T*>(p);
        }
        void* p = std::aligned_alloc(align, ((bytes + align - 1) / align) * align);
        heapBlocks.push_back(p);
        return reinterpret_cast<T*>(p);
    }
};

// =============================================================================
// Global RADV ICD handle
// =============================================================================

struct RadvLibrary {
    void* handle = nullptr;
    PFN_vkGetInstanceProcAddr gipa = nullptr;
    PFN_vk_icdGetPhysicalDeviceProcAddr gpdpa = nullptr;
    PFN_vkNegotiateLoaderICDInterfaceVersion negotiate = nullptr;
    PFN_vkEnumerateInstanceVersion enumInstVer = nullptr;
    PFN_vkEnumerateInstanceExtensionProperties enumInstExt = nullptr;
    PFN_vkEnumerateInstanceLayerProperties enumInstLayer = nullptr;
    PFN_vkCreateInstance createInst = nullptr;
};

RadvLibrary& cf_get_radv_lib();

// =============================================================================
// Wrapped Handle Base & O(1) Unwrappers
// =============================================================================

// EVERY wrapped non-dispatchable handle places `uint64_t real[2]` at offset 0!
struct CfDualHandle {
    uint64_t real[2] = {0, 0};
};

// Forward declarations of dispatchable & stateful handles
struct CfInstance;
struct CfPhysicalDevice;
struct CfDevice;
struct CfQueue;
struct CfCommandBuffer;
struct CfDeviceMemory;
struct CfBuffer;
struct CfImage;
struct CfImageView;
struct CfFramebuffer;
struct CfRenderPass;
struct CfDescriptorSetLayout;
struct CfPipelineLayout;
struct CfPipeline;
struct CfSwapchain;
struct CfFence;
struct CfSemaphore;
struct CfCommandPool;
struct CfDescriptorPool;
struct CfDescriptorSet;
struct CfDescriptorUpdateTemplate;
struct CfQueryPool;

// Dispatchable handles MUST have VK_LOADER_DATA at offset 0!
struct CfPhysicalDevice {
    VK_LOADER_DATA loaderData;
    VkPhysicalDevice real[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    CfInstance* inst = nullptr;
    VkPhysicalDeviceMemoryProperties memProps[2]{};
    VkPhysicalDeviceProperties props[2]{};
    uint32_t pciDomain[2] = {0, 0};
    uint32_t pciBus[2] = {0, 0};
    uint32_t pciDevice[2] = {0, 0};
    uint32_t pciFunc[2] = {0, 0};
    uint64_t vramTotalBytes[2] = {0, 0};
    char sysfsVramUsedPath[2][128]{};
    char sysfsGttUsedPath[2][128]{};
    bool isTahiti = false;
    bool hasPeer = false;
    std::mutex activeDevMutex;
    std::atomic<CfDevice*> activeDevice{nullptr};
};

struct CfInstance {
    VK_LOADER_DATA loaderData;
    VkInstance real = VK_NULL_HANDLE;
    RadvInstanceDispatch radv{};
    CfPhysicalDevice* physDev = nullptr;
};

struct CfQueue {
    VK_LOADER_DATA loaderData;
    VkQueue real[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    CfDevice* dev = nullptr;
    uint32_t familyIndex = 0;
    uint32_t queueIndex = 0;
    std::mutex submitMutex;
    std::atomic<uint64_t> submitSerial[2]{0, 0};
    std::atomic<uint64_t> completedSerial[2]{0, 0};
    bool parallelSubmit = false;
    CfSwapchain* pendingPresent = nullptr; // protected by submitMutex

    // Dedicated peer-queue submit helper (never shared with PSO compilation worker,
    // and ALWAYS joined synchronously while submitMutex is held!).
    struct PeerSubmitWorker {
        std::mutex mtx;
        std::condition_variable cvWork;
        std::condition_variable cvDone;
        std::function<void()> task;
        bool hasTask = false;
        bool stop = false;
        uint64_t submitSeq = 0;
        uint64_t doneSeq = 0;
        std::thread thread;
    } peerWorker;

    // Only a completed import can be reused. Indexed by source GPU and
    // protected by submitMutex along with the two native queues.
    struct Bridge {
        VkSemaphore release = VK_NULL_HANDLE;
        VkSemaphore acquire = VK_NULL_HANDLE;
        VkFence consumed = VK_NULL_HANDLE;
    };
    std::vector<Bridge> bridges[2];

    // Dedicated sequential Async CS + SDMA + WSI Present + True-T/2 AFR Pacer worker!
    // Preserves Tahiti's single-thread sequential DRM_IOCTL_AMDGPU_CS hardware invariant while
    // freeing Unity's GfxDeviceWorker thread from kernel CS ioctls, X11 WSI waits, and pacer sleeps.
    struct AsyncSubmitBatch {
        std::vector<VkSemaphore> waitSems;
        std::vector<VkPipelineStageFlags> waitStages;
        std::vector<uint64_t> waitValues;
        std::vector<VkCommandBuffer> cmdBufs;
        std::vector<VkSemaphore> sigSems;
        std::vector<uint64_t> sigValues;
        bool hasTimeline = false;
    };
    enum class AsyncCmdKind : uint8_t {
        Submit = 0,
        Present = 1,
    };
    struct AsyncCmd {
        AsyncCmdKind kind = AsyncCmdKind::Submit;
        uint64_t ticket = 0;
        std::vector<AsyncSubmitBatch> submits;
        CfFence* fence = nullptr;
        CfSwapchain* sc = nullptr;
        uint32_t imgIdx = 0;
        int slotOwnerGpu = 0;
        std::vector<VkSemaphore> presentWaits;
    };
    struct AsyncWorker {
        static constexpr uint32_t kRingSize = 64;
        std::mutex mtx;
        std::condition_variable cvWork;
        std::condition_variable cvDone;
        AsyncCmd ring[kRingSize]{};
        uint64_t headTicket = 0;
        std::atomic<uint64_t> submitTicket{0};
        std::atomic<uint64_t> doneTicket{0};
        uint32_t waiters = 0;
        bool flushRequested = false;
        bool flushPendingOddReq = false;
        bool stop = false;
        bool active = false;
        bool oddAwaitingGpu0Submit = false;
        bool hasPendingPresentDeadline = false;
        std::chrono::steady_clock::time_point pendingPresentDeadline{};
        std::chrono::steady_clock::time_point pendingPresentFallbackDeadline{};
        std::thread thread;
    } asyncWorker;
};

struct CfTelemetry {
    std::atomic<uint64_t> totalFrames{0};
    std::atomic<uint64_t> gpu0Frames{0};
    std::atomic<uint64_t> gpu1Frames{0};
    std::atomic<uint64_t> sfrFrames{0};
    std::atomic<uint64_t> broadcastSubmits{0};
    std::atomic<uint64_t> uploadMirrors{0};
    std::atomic<uint64_t> crossGpuSemBridges{0};
    std::atomic<uint64_t> hazardDetections{0};
    std::atomic<uint64_t> hazardSyncs{0};
    std::atomic<uint64_t> reuseStalls{0};
    std::atomic<uint64_t> gpu0GttSpillCount{0};
    std::chrono::steady_clock::time_point lastReport = std::chrono::steady_clock::now();
    uint64_t lastTotalFrames = 0;
    uint64_t lastGpu0Frames = 0;
    uint64_t lastGpu1Frames = 0;
    uint64_t lastSfrFrames = 0;
    uint64_t lastReuseStalls = 0;
};

struct CfDevice {
    VK_LOADER_DATA loaderData;
    VkDevice real[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    CfPhysicalDevice* physDev = nullptr;
    RadvDeviceDispatch radv[2]{};
    // Cached hot-path config flags (1-cycle L1 read, zero atomic call_once per vkCmd*)
    CfMode mode = CfMode::AFR;
    bool hasPeer = false;
    std::atomic<bool> lost{false};
    bool trackHazards = false;
    bool singleGpuRecord = true;
    bool sfrScissorCull = true;

    std::mutex mutex;
    std::vector<CfQueue*> queues;
    CfQueue* primaryQueue = nullptr;
    CfSdmaEngine* sdma = nullptr;

    // Internal helper pools for cross-GPU transfers & hazard sync
    VkCommandPool internalPool[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkCommandBuffer hazardCb[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkSemaphore hazardSem[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkFence hazardFence[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};

    // Active shadow-mapped memories (fallback when userptr sharing isn't used)
    std::mutex shadowMemMutex;
    std::vector<CfDeviceMemory*> shadowMemories;

    // Live RT image registry (prevents dangling CfImage* during map unloads!)
    std::mutex liveImgMutex;
    std::unordered_set<CfImage*> liveRtImages;

    // Hardware fence-tracked non-stalling deferred destruction (zero vkDeviceWaitIdle bubbles!)
    struct DeferredBatch {
        VkFence fence[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
        CfQueue* queue = nullptr;
        uint64_t serial[2] = {0, 0};
        size_t bytesHeld = 0;
        std::vector<std::function<void()>> fns;
    };
    struct DeferFencePair {
        VkFence f[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    };
    std::mutex sweepMutex;
    std::mutex deferMutex;
    std::atomic<bool> hasDeferredItems{false};
    std::vector<std::function<void()>> pendingDeferFns;
    size_t pendingDeferBytes = 0;
    size_t totalDeferredBytes = 0;
    std::vector<DeferredBatch> activeDeferBatches;
    std::vector<DeferFencePair> freeDeferFences;

    // Recycled HOST_VISIBLE userptr slab pool: caches BOTH (hostPtr, hostSize) AND pinned
    // (VkDeviceMemory real[0..1]) up to 48 MiB with idle-TTL & sysfs GART pressure trimming!
    // Eliminates BOTH munmap() mmu_notifier storms AND DRM_AMDGPU_GEM_USERPTR / gmc_v6_0 GPUVM
    // page-table unmap/remap churn during match loads and 130k+ asset map unloads!
    struct UserptrPoolEntry {
        void* hostPtr = nullptr;
        size_t hostSize = 0;
        VkDeviceMemory real[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
        uint32_t realMemTypeIndex[2] = {0, 0};
        uint64_t retiredFrame = 0;
    };
    std::mutex userptrPoolMutex;
    std::deque<UserptrPoolEntry> userptrPool;
    size_t userptrPoolBytes = 0;

    // Fence-guarded recycled DEVICE_LOCAL VRAM slab pool (eliminates per-frame DRM_AMDGPU_GEM_CREATE +
    // GEM_VA + zerovram SDMA churn during asset streaming while trimming idle slabs & VRAM pressure!)
    struct VramPoolEntry {
        VkDeviceMemory real[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
        size_t allocSize = 0;
        uint32_t appMemTypeIndex = 0;
        uint32_t realMemTypeIndex[2] = {0, 0};
        uint64_t retiredFrame = 0;
    };
    std::mutex vramPoolMutex;
    std::deque<VramPoolEntry> vramPool;
    size_t vramPoolBytes = 0;

    // Mega-Arena Sub-Allocators: consolidate hundreds/thousands of small non-dedicated
    // HOST_VISIBLE userptr (<=512 KiB, 16 KiB blocks in 16 MiB chunks, 64 MiB cap) and DEVICE_LOCAL VRAM
    // (<=128 KiB, 16 KiB blocks in 16 MiB chunks, 64 MiB cap) allocations into a handful of amdgpu_bo handles!
    // Eliminates O(N_userptr) kernel hmm_range_fault() walks and O(N_bos) drm_exec_lock_obj CS overhead
    // without fragmenting 3 GiB VRAM or Tahiti's 1,024 MiB hardware GART across multi-match map loads.
    struct MegaUserptrChunk {
        static constexpr uint32_t kTotalBlocks = 1024; // 1024 * 16 KiB = 16 MiB
        static constexpr uint32_t kWords = kTotalBlocks / 64;
        void* hostPtr = nullptr;
        size_t hostSize = 0;
        VkDeviceMemory real[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
        uint32_t realMemTypeIndex[2] = {0, 0};
        uint64_t usedBits[kWords]{};
        uint32_t freeBlocks = kTotalBlocks;
        uint32_t activeAllocs = 0;
        uint64_t lastIdleFrame = 0;
    };
    struct MegaVramChunk {
        static constexpr uint32_t kTotalBlocks = 1024; // 1024 * 16 KiB = 16 MiB
        static constexpr uint32_t kWords = kTotalBlocks / 64;
        VkDeviceMemory real[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
        size_t chunkSize = 0;
        uint32_t appMemTypeIndex = 0;
        uint32_t realMemTypeIndex[2] = {0, 0};
        uint64_t usedBits[kWords]{};
        uint32_t freeBlocks = kTotalBlocks;
        uint32_t activeAllocs = 0;
        uint64_t lastIdleFrame = 0;
    };
    std::mutex megaUserptrMutex;
    std::vector<std::unique_ptr<MegaUserptrChunk>> megaUserptrChunks;
    std::mutex megaVramMutex;
    std::vector<std::unique_ptr<MegaVramChunk>> megaVramChunks;

    // Cached sysfs VRAM/GART pressure sampler (polled at most every 250 ms off the hot path)
    std::atomic<uint64_t> lastMemPressureCheckNs{0};
    std::atomic<uint64_t> lastPoolMaintNs{0};
    std::atomic<uint64_t> lastPoolMaintFrame{0};
    std::atomic<bool> vramPressureHigh{false};
    std::atomic<bool> gartPressureHigh{false};
    std::atomic<uint64_t> gpu0GttSpillBytes{0};

    // Current AFR scheduling state
    std::atomic<uint64_t> frameCounter{0};
    std::atomic<int> currentAfrGpu{0};
    std::atomic<uint32_t> swapchainCount{0};
    std::atomic<uint64_t> presentThreadTid{0};
    std::atomic<uint32_t> secWorkerLeadParity{0}; // Self-learning 0/1 frame lead for worker secondary CBs!
    CfTelemetry telemetry{};

    // Shared peer worker for pipeline compilation and paired queue submissions.
    // Exclusive ticketed slot: psoSlotInUse is ONLY cleared by the owning caller AFTER psoDoneSeq >= myTicket!
    std::mutex psoWorkerMutex;
    std::condition_variable psoWorkerCv;
    std::condition_variable psoWorkerDoneCv;
    std::function<void()> psoWorkerTask;
    bool psoSlotInUse = false;
    bool psoWorkerHasTask = false;
    bool psoWorkerStop = false;
    uint64_t psoSubmitSeq = 0;
    uint64_t psoDoneSeq = 0;
    std::thread psoWorkerThread;

    // AFR Frame Pacer state (Catalyst-style half-period pacing)
    std::chrono::steady_clock::time_point lastPresentTime{};
    std::chrono::steady_clock::time_point lastEvenPresentTime{};
    double emaEvenPeriodSec = 0.0;
    bool hasLastPresent = false;
};

struct CfCommandBuffer {
    VK_LOADER_DATA loaderData;
    VkCommandBuffer real[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkCommandBuffer uploadCb[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    CfDevice* dev = nullptr;
    CfCommandPool* pool = nullptr;
    uint32_t poolIndex = UINT32_MAX;
    VkCommandBufferLevel level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;

    // Classification & single-GPU AFR recording state reset on vkBeginCommandBuffer
    bool recording = false;
    bool oneTimeSubmit = false;
    uint8_t realBegunMask = 0; // bit g = real[g] was begun since last reset!
    bool secSingleTaped = false;
    bool secFromWorker = false;
    uint64_t secBeginFrame = 0;
    CfRenderPass* secInhRp = nullptr;
    uint32_t secInhSubpass = 0;
    CfFramebuffer* secInhFb = nullptr;
    VkBool32 secInhOcclusion = VK_FALSE;
    VkQueryControlFlags secInhQueryFlags = 0;
    VkQueryPipelineStatisticFlags secInhPipeStats = 0;
    std::vector<uint8_t> secTape;

    VkResult uploadError = VK_SUCCESS;
    bool uploadCbActive[2] = {false, false};
    bool uploadCbHasCmds[2] = {false, false};   // reset on vkBeginCommandBuffer: true ONLY if recorded THIS cycle!
    bool uploadCbEverBegun[2] = {false, false}; // cleared only on vkResetCommandBuffer / vkResetCommandPool
    VkCommandBufferUsageFlags beginFlags = 0;
    int activeRecordGpu = -1; // -1 = record both GPUs, 0 = GPU0 only, 1 = GPU1 only
    int recordedForGpu = -1;  // -1 = valid on both GPUs, 0/1 = ONLY recorded on that GPU!
    bool inRenderPass = false;
    bool currentPassIsSwapchain = false;
    bool currentPassSfrEligible = false;
    bool sfrTimestampActive = false;
    uint32_t sfrTimestampSlot = 0;
    VkExtent2D currentPassExtent{0, 0};

    int openQueryGpusMask = 0;
    bool hasDrawOrDispatch = false;
    bool hasUploadCommands = false;
    bool hasSharedHostWrite = false;
    bool hasDeviceLocalTransfer = false;
    bool hasUnmirroredTransfer = false;
    bool hasQueryResolve = false;
    CfQueryPool* lastResolvePool = nullptr;
    uint32_t lastResolveQuery = 0;
    bool touchesSwapchain = false;
    int swapchainImageIndex = -1;
    CfSwapchain* targetSwapchain = nullptr;

    // Intra-command-buffer CPU recording caches & safe SFR empty-scissor culling state
    CfDescriptorPool* lastDescPool = nullptr;
    VkPipeline lastGfxPipeline = VK_NULL_HANDLE;
    VkPipelineLayout lastGfxLayout = VK_NULL_HANDLE;
    VkDescriptorSet lastGfxDescSet0 = VK_NULL_HANDLE;
    VkDescriptorSet boundGfxSets[4]{};
    VkDescriptorSet boundGfxRealSets[2][4]{};
    uint8_t boundGfxValidMask = 0;
    uint8_t boundGfxDynCount = 0;
    uint32_t boundGfxDynOffsets[8]{};
    VkViewport lastViewport0{};
    bool hasLastViewport0 = false;
    VkRect2D lastScissor0{};
    bool hasLastScissor0 = false;
    VkStencilFaceFlags lastStencilFace = 0;
    uint32_t lastStencilRef = 0;
    bool hasLastStencilRef = false;
    VkBuffer lastVb0 = VK_NULL_HANDLE;
    VkDeviceSize lastVbOff0 = 0;
    bool hasLastVb0 = false;
    VkBuffer lastIb = VK_NULL_HANDLE;
    VkDeviceSize lastIbOff = 0;
    VkIndexType lastIbType = VK_INDEX_TYPE_UINT16;
    bool hasLastIb = false;
    uint8_t lastViBindCount = 0;
    uint8_t lastViAttrCount = 0;
    bool hasLastVi = false;
    VkVertexInputBindingDescription2EXT lastViBinds[4]{};
    VkVertexInputAttributeDescription2EXT lastViAttrs[8]{};
    bool boundPipeCanCullSfr = false;
    bool xfbActive = false;
    uint8_t sfrScissorEmptyMask = 0;      // bit g = clamped scissor 0 on GPU g has 0 area
    uint8_t sfrScissorDirtyEmptyMask = 0; // bit g = deferred 0-area scissor not yet flushed to RADV
    int32_t sfrDirtyBandY[2] = {0, 0};

    // Hardware completion tracking for safe peer-GPU reset/reuse
    struct WrittenQueryRange {
        CfQueryPool* pool = nullptr;
        uint32_t first = 0;
        uint32_t count = 0;
        bool reset = false;
    };
    enum class SecCompanionKind : uint8_t {
        ResetQuery,
        DummyBeginEndQuery,
        DummyTimestamp,
        SetEvent,
        ResetEvent,
    };
    struct SecCompanionOp {
        SecCompanionKind kind = SecCompanionKind::SetEvent;
        CfQueryPool* qp = nullptr;
        uint32_t first = 0;
        uint32_t count = 0;
        VkQueryControlFlags qFlags = 0;
        VkEvent event = VK_NULL_HANDLE;
    };
    std::atomic<CfQueue*> lastQueue{nullptr};
    std::atomic<uint64_t> lastSubmitSerial[2]{0, 0};
    std::atomic<CfQueue*> pendingAsyncQueue{nullptr};
    std::atomic<uint64_t> pendingAsyncTicket{0};
    static constexpr uint32_t kDescSetSeenSets = 256;
    static constexpr uint32_t kDescSetSeenSlots = kDescSetSeenSets * 2;
    uint32_t recordEpoch = 0;
    uint8_t descSetVictimWay = 0;
    CfDescriptorSet* seenDescSetPtr[kDescSetSeenSlots]{};
    uint32_t seenDescSetEpoch[kDescSetSeenSlots]{};
    std::vector<CfCommandBuffer*> secondaries;
    std::vector<CfDescriptorPool*> usedDescPools;
    std::vector<CfDescriptorSet*> usedDescSets;
    std::vector<WrittenQueryRange> writtenQueries;
    std::vector<SecCompanionOp> secCompanionOps;
    std::vector<CfImage*> uploadedImages; // non-owning per-CB set of images written via uploadCb

    // Inter-frame hazard & peer-RT metadata initialization tracking (retains CfImage* refs!)
    std::vector<CfImage*> writtenImages;
    std::vector<CfImage*> readImages;
    std::vector<std::pair<CfImage*, VkImageLayout>> touchedRtImages;

    ~CfCommandBuffer();
};

// =============================================================================
// Stateful Non-Dispatchable Handles (ALL start with `real[2]` at offset 0!)
// =============================================================================

struct CfDeviceMemory {
    VkDeviceMemory real[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    CfDevice* dev = nullptr;
    VkDeviceSize size = 0;
    VkDeviceSize arenaOffset = 0;
    CfDevice::MegaUserptrChunk* megaUserptrChunk = nullptr;
    CfDevice::MegaVramChunk* megaVramChunk = nullptr;
    uint16_t megaFirstBlock = 0;
    uint16_t megaBlockCount = 0;
    size_t hostAllocSize = 0;
    void* hostAllocPtr = nullptr; // Shared page-aligned RAM imported via VK_EXT_external_memory_host (zero dma_resv coupling!)
    bool hostAllocIsMalloc = false;
    uint32_t appMemTypeIndex = 0;
    uint32_t realMemTypeIndex[2] = {0, 0};
    bool isHostVisible = false;
    bool isUserptrShared = false;
    bool appImportedHostPtr = false;
    bool isShadowSynced = false;
    bool isAsymmetricGtt0 = false;
    VkDeviceSize gttSpillBytes0 = 0;
    void* mappedPtr0 = nullptr;
    void* mappedPtr1 = nullptr;
    VkDeviceSize mappedOffset = 0;
    VkDeviceSize mappedSize = 0;
};

struct CfBuffer {
    VkBuffer real[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    CfDevice* dev = nullptr;
    VkDeviceSize size = 0;
    VkBufferUsageFlags usage = 0;
    CfDeviceMemory* boundMem = nullptr;
    VkDeviceSize boundOffset = 0;
};

struct CfImage {
    VkImage real[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    CfDevice* dev = nullptr;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkExtent3D extent{0, 0, 1};
    uint32_t mipLevels = 1;
    uint32_t arrayLayers = 1;
    VkImageUsageFlags usage = 0;
    VkImageTiling tiling = VK_IMAGE_TILING_OPTIMAL;
    bool isSwapchain = false;
    CfSwapchain* swapchain = nullptr;
    int swapchainIndex = -1;

    // Atomic wrapper refcount prevents dangling CfImage* UAF when apps destroy VkImage
    // before cached VkFramebuffer / VkImageView / VkDescriptorSet / VkCommandBuffer wrappers!
    std::atomic<uint32_t> wrapperRefs{1};
    std::atomic<bool> destroyed{false};

    // Hazard & GCN 1.0 CMASK/FMASK/HTILE metadata initialization tracking
    std::atomic<uint8_t> initGpuMask{0}; // bit 0 = GPU0 initialized, bit 1 = GPU1 initialized
    int lastWriterGpu = -1; // -1 = synced on both, 0 = GPU0 only, 1 = GPU1 only
    bool isRenderTarget = false;
    // Lazy shared userptr staging buffer for hazard sync (zero dma_resv coupling!)
    void* syncHostPtr = nullptr;
    size_t syncHostSize = 0;
    VkBuffer syncBuf[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkDeviceMemory syncMem[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
};

struct CfImageView {
    VkImageView real[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    CfImage* image = nullptr;
};

struct CfRenderPass {
    VkRenderPass real[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    bool hasPresentFinalLayout = false;
    std::vector<VkAttachmentLoadOp> attachmentLoadOps;
    std::vector<VkAttachmentStoreOp> attachmentStoreOps;
    // A render pass consumes its attachments in initialLayout on entry. Peer
    // images must be staged into THAT layout, not finalLayout: initialising to
    // finalLayout leaves the peer's CMASK/HTILE metadata describing a surface
    // the pass is not entering in, which hangs the CB/DB on GCN 1.0.
    std::vector<VkImageLayout> attachmentInitialLayouts;
    std::vector<VkImageLayout> attachmentFinalLayouts;
};

struct CfFramebuffer {
    VkFramebuffer real[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    uint32_t width = 0;
    uint32_t height = 0;
    bool isSwapchain = false;
    CfSwapchain* swapchain = nullptr;
    int swapchainImageIndex = -1;
    std::vector<CfImage*> attachments;
};

struct CfDescriptorSetLayout {
    VkDescriptorSetLayout real[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    bool hasPreRasterStorage = false;
};

struct CfPipelineLayout {
    VkPipelineLayout real[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    bool hasPreRasterStorage = false;
};

struct CfPipeline {
    VkPipeline real[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    bool isGraphics = false;
    bool forcedDynamicScissor = false;
    bool canCullEmptySfrScissor = false;
    std::vector<VkRect2D> staticScissors;
};

struct CfCommandPool {
    VkCommandPool real[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    CfDevice* dev = nullptr;
    uint32_t queueFamilyIndex = 0;
    std::mutex mutex;
    std::vector<CfCommandBuffer*> allocated;
    std::atomic<CfQueue*> lastQueue{nullptr};
    std::atomic<uint64_t> lastSubmitSerial[2]{0, 0};
    std::atomic<CfQueue*> pendingAsyncQueue{nullptr};
    std::atomic<uint64_t> pendingAsyncTicket{0};
};

struct CfDescriptorPool {
    VkDescriptorPool real[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    std::mutex mutex;
    std::vector<CfDescriptorSet*> allocated;
    std::atomic<CfQueue*> lastQueue{nullptr};
    std::atomic<uint64_t> lastSubmitSerial[2]{0, 0};
    std::atomic<CfQueue*> pendingAsyncQueue{nullptr};
    std::atomic<uint64_t> pendingAsyncTicket{0};
};

struct CfDescriptorSet {
    VkDescriptorSet real[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    CfDescriptorPool* pool = nullptr;
    uint32_t poolIndex = UINT32_MAX;
    std::atomic<CfQueue*> lastQueue{nullptr};
    std::atomic<uint64_t> lastSubmitSerial[2]{0, 0};
    std::atomic<CfQueue*> pendingAsyncQueue{nullptr};
    std::atomic<uint64_t> pendingAsyncTicket{0};
    std::vector<CfImage*> sampledImages;
    std::vector<CfImage*> storageImages;

    ~CfDescriptorSet();
};

struct CfPrivateDataSlot {
    uint64_t real[2] = {0, 0};
    std::mutex mutex;
    std::unordered_map<uint64_t, uint64_t> values;
};

struct CfDescriptorUpdateTemplate {
    struct PatchEntry {
        uint32_t offset = 0;
        uint8_t isImageInfo = 0;
    };
    VkDescriptorUpdateTemplate real[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    std::vector<VkDescriptorUpdateTemplateEntry> entries;
    std::vector<PatchEntry> patches;
    size_t maxDataSize = 0;
};

struct CfQueryPool {
    VkQueryPool real[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkQueryType queryType = VK_QUERY_TYPE_OCCLUSION;
    uint32_t queryCount = 0;
    std::unique_ptr<std::atomic<int8_t>[]> ownerGpu; // last submitted writer
    std::unique_ptr<std::atomic<int8_t>[]> copyHint; // recording hint, never used for host waits
};

struct CfFence {
    VkFence real[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    // ownerGpu: 0 = GPU0, 1 = GPU1, -1 = BOTH GPUs, -2 = unused/virtual
    std::atomic<int> ownerGpu{-2};
    std::atomic<bool> virtualSignaled{false};
    std::atomic<CfQueue*> lastQueue{nullptr};
    std::atomic<uint64_t> signaledSerial[2]{0, 0};
    std::atomic<CfQueue*> pendingAsyncQueue{nullptr};
    std::atomic<uint64_t> pendingAsyncTicket{0};
};

struct CfSemaphore {
    VkSemaphore real[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    bool isTimeline = false;
    bool isWsiAcquire = false; // WSI acquire semaphores cannot export SYNC_FD until submitted to GPU0!
    // ownerGpu: 0 = GPU0, 1 = GPU1, -1 = BOTH GPUs, -2 = idle/unsignaled
    int ownerGpu = -2;
    bool pendingNoWait = false; // Virtual acquire sem for odd AFR frames!
    std::atomic<CfQueue*> pendingAsyncQueue{nullptr};
    std::atomic<uint64_t> pendingAsyncTicket{0};
};

struct CfSwapchainSlot {
    CfImage* cfImage = nullptr;
    VkImage realSwapImage0 = VK_NULL_HANDLE;
    VkImage peerSwapImage1 = VK_NULL_HANDLE;      // GPU1 render target (OPTIMAL userptr zero-copy-out OR pure VRAM fallback)
    VkDeviceMemory peerSwapMem1 = VK_NULL_HANDLE;

    // Non-Tahiti Direct-to-Userptr OPTIMAL fast path (disabled on Tahiti 0x6780..0x679f)
    bool directUserptrImage = false;
    VkImage peerSwapImage0 = VK_NULL_HANDLE;
    VkDeviceMemory peerSwapMem0 = VK_NULL_HANDLE;

    // Isolated page-aligned MADV_DONTFORK RAM staging buffer imported independently on GPU0 & GPU1 (zero dma_resv!)
    void* xferHostPtr = nullptr;
    size_t xferHostBytes = 0;
    bool xferHostIsMalloc = false;
    // Pure-VRAM peer path: Async-SDMA local VRAM bounce BOs (`sdma`) or pure-Vulkan `xferBuf` fallback
    VkBuffer xferBuf[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkDeviceMemory xferMem[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    CfSdmaSlot sdma{};

    VkSemaphore wsiAcquireSem0 = VK_NULL_HANDLE;  // Held on GPU0 until present copy
    bool wsiAcquirePending = false;
    VkSemaphore handoffSem1 = VK_NULL_HANDLE;     // Exportable SYNC_FD on GPU1
    VkSemaphore handoffSem0 = VK_NULL_HANDLE;     // Temporary SYNC_FD import target on GPU0
    VkSemaphore copyDoneSem0 = VK_NULL_HANDLE;    // Signaled by GPU0 copy -> waited by WSI present
    VkFence copyDoneFence0 = VK_NULL_HANDLE;      // Guards reuse of peerSwapImage1 + xferHostPtr
    bool copyInFlight = false;

    VkCommandBuffer releaseCb1 = VK_NULL_HANDLE;  // GPU1 cache-flush (direct) OR copy-out (fallback)
    VkCommandBuffer copyCb0 = VK_NULL_HANDLE;     // GPU0 copy peerSwapImage0/xferBuf[0] -> realSwapImage0

    uint32_t frameSplitY = 0;           // SFR splitY recorded for the frame in this slot
    uint32_t recordedReleaseSplitY = 0; // SFR splitY currently encoded in releaseCb1
    uint32_t recordedCopySplitY = 0;    // SFR splitY currently encoded in copyCb0
    int ownerGpu = 0; // 0 = GPU0, 1 = GPU1, -1 = SFR (both)
};

struct CfSwapchain {
    VkSwapchainKHR real[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE}; // real[0] = WSI swapchain
    CfDevice* dev = nullptr;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkExtent2D extent{0, 0};
    VkImageUsageFlags usage = 0;
    std::mutex wsiMutex; // Serializes X11/XCB WSI acquire on render thread against async worker present!
    std::vector<CfSwapchainSlot> slots;
    VkSemaphore spareAcquireSem0 = VK_NULL_HANDLE; // Rotated into slots without per-frame create/destroy!
    uint32_t sfrSplitY = 0;
    bool peerReady = false;
    bool directPeerActive = false;

    // The owning queue keeps this slot pending until the next swapchain pass,
    // a blocking acquire, or a drain. An acquire can run on a different thread.
    uint32_t pendingOddImgIdx = 0;
    std::atomic<CfQueue*> pendingOddQueue{nullptr};
    std::atomic<VkResult> pendingResult{VK_SUCCESS};

    // Dynamic SFR hardware timestamp load balancing
    VkQueryPool sfrQueryPool[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE}; // 4 queries per slot (0=rpStart,1=rpEnd,2=copyStart,3=copyEnd)
    float timestampPeriodNs[2] = {1.0f, 1.0f};
    double emaGpu0Ms = 0.0;
    double emaGpu1Ms = 0.0;
    uint64_t sfrFramesSinceAdjust = 0;
    bool sfrHasOneTimeCb = false;
    std::vector<bool> sfrQueryWritten;
};

// =============================================================================
// O(1) Handle Unwrapping Helpers
// =============================================================================

static inline VkDevice cf_unwrap_device(VkDevice d, int gpu) {
    return d ? reinterpret_cast<CfDevice*>(d)->real[gpu] : VK_NULL_HANDLE;
}

static inline VkQueue cf_unwrap_queue(VkQueue q, int gpu) {
    return q ? reinterpret_cast<CfQueue*>(q)->real[gpu] : VK_NULL_HANDLE;
}

static inline VkCommandBuffer cf_unwrap_cb(VkCommandBuffer cb, int gpu) {
    return cb ? reinterpret_cast<CfCommandBuffer*>(cb)->real[gpu] : VK_NULL_HANDLE;
}

template <typename T>
static inline T cf_unwrap_handle(T h, int gpu) {
    if (h == VK_NULL_HANDLE) return VK_NULL_HANDLE;
    const auto* dh = reinterpret_cast<const CfDualHandle*>(h);
    return reinterpret_cast<T>(dh->real[gpu]);
}

// =============================================================================
// Internal Cross-File Helpers
// =============================================================================

PFN_vkVoidFunction cf_lookup_instance_proc(const char* name);
PFN_vkVoidFunction cf_lookup_physdev_proc(const char* name);
PFN_vkVoidFunction cf_lookup_device_proc(const char* name);

static inline CfImage* cf_retain_image(CfImage* img) {
    if (img) img->wrapperRefs.fetch_add(1, std::memory_order_relaxed);
    return img;
}

static inline void cf_release_image(CfImage* img) {
    if (img && img->wrapperRefs.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        delete img;
    }
}

inline CfCommandBuffer::~CfCommandBuffer() {
    for (auto* img : writtenImages) cf_release_image(img);
    for (auto* img : readImages) cf_release_image(img);
    for (auto& p : touchedRtImages) cf_release_image(p.first);
}

inline CfDescriptorSet::~CfDescriptorSet() {
    for (auto* img : sampledImages) cf_release_image(img);
    for (auto* img : storageImages) cf_release_image(img);
}

void cf_sync_all_shadow_memories(CfDevice* dev);
uint64_t cf_read_sysfs_u64(const char* path);
void cf_trim_userptr_pool(CfDevice* dev, size_t targetMaxBytes);
void cf_trim_vram_pool(CfDevice* dev, size_t targetMaxBytes);
void cf_destroy_mega_arenas(CfDevice* dev);
void cf_maintenance_trim_pools(CfDevice* dev, bool aggressiveUnload = false);
void cf_materialize_sec_peer_during_recording(CfCommandBuffer* cb);
void cf_try_sweep_deferred_nonblocking(CfDevice* dev);
uint64_t cf_current_tid();
void cf_defer_destroy(CfDevice* dev, std::function<void()> fn, size_t bytesHeld = 0);
void cf_seal_and_sweep_deferred(CfDevice* dev, CfQueue* qLocked, bool forceDrainAll);
void cf_flush_deferred_destroys(CfDevice* dev, bool flushAll);
void cf_destroy_defer_fences(CfDevice* dev);
void cf_start_queue_async_worker(CfQueue* q);
void cf_stop_queue_async_worker(CfQueue* q);
void cf_wait_async_ticket(CfQueue* q, uint64_t ticket);
void cf_drain_async_queue(CfQueue* q, bool flushPendingOdd);
void cf_set_low_timerslack_once();

static inline bool cf_has_pending_async_work(const CfQueue* q) {
    return q && q->asyncWorker.active &&
           q->asyncWorker.doneTicket.load(std::memory_order_acquire) <
           q->asyncWorker.submitTicket.load(std::memory_order_acquire);
}

template <typename T>
static inline void cf_stamp_async_ticket(T* obj, CfQueue* q, uint64_t ticket) {
    if (!obj) return;
    obj->pendingAsyncQueue.store(q, std::memory_order_release);
    obj->pendingAsyncTicket.store(ticket, std::memory_order_release);
}

template <typename T>
static inline void cf_wait_obj_async_ticket(T* obj) {
    if (!obj) return;
    const uint64_t t = obj->pendingAsyncTicket.load(std::memory_order_acquire);
    if (t == 0) return;
    CfQueue* q = obj->pendingAsyncQueue.load(std::memory_order_acquire);
    if (q && q->asyncWorker.doneTicket.load(std::memory_order_acquire) < t) {
        cf_wait_async_ticket(q, t);
    }
}

[[nodiscard]] bool cf_wait_queue_serial_done(CfDevice* dev, CfQueue* q, uint64_t ser0, uint64_t ser1);

template <typename T>
[[nodiscard]] inline bool cf_wait_for_reuse(CfDevice* dev, T* object) {
    cf_wait_obj_async_ticket(object);
    return cf_wait_queue_serial_done(dev, object->lastQueue.load(std::memory_order_acquire),
                                     object->lastSubmitSerial[0].load(std::memory_order_acquire),
                                     object->lastSubmitSerial[1].load(std::memory_order_acquire));
}
VkResult cf_drain_all_queues_and_deferred(CfDevice* dev);

// After a partial submission we cannot undo the signals or work already queued
// on the other device. Stop issuing work and never wait for its missing fence.
inline VkResult cf_device_lost(CfDevice* dev, const char* operation, int gpu, VkResult result) {
    if (!dev->lost.exchange(true))
        CF_INFO("Device lost during %s on GPU%d (VkResult %d)", operation, gpu, (int)result);
    return VK_ERROR_DEVICE_LOST;
}
VkResult cf_flush_pending_present(CfDevice* dev, CfQueue* qLocked);
bool cf_is_pending_present_ready(CfDevice* dev, CfQueue* qLocked);
VkResult cf_present_locked(CfDevice* dev, CfQueue* qLocked, CfSwapchain* sc, uint32_t imgIdx,
                           int slotOwnerGpu, uint32_t waitSemCount, const VkSemaphore* pWaitSems,
                           bool asyncPacedMode, std::chrono::steady_clock::time_point* outPaceDeadline);
void cf_advance_queue_completed_serial(CfQueue* q, int g, uint64_t ser);
VkResult cf_transfer_signal(CfDevice* dev, CfQueue* q, int src, VkSemaphore release, VkSemaphore acquire);
VkResult cf_route_binary_wait(CfQueue* q, CfSemaphore* sem, int target, unsigned& waitMask);
void cf_destroy_bridges(CfQueue* q);
void cf_run_parallel_gpu1(CfDevice* dev, std::function<void()> gpu1Task, std::function<void()> gpu0Task);
bool cf_sync_image_hazard(CfDevice* dev, CfQueue* q, CfImage* img, int srcGpu, int dstGpu);
void cf_report_telemetry_if_due(CfDevice* dev);

// Memory type helper
uint32_t cf_find_mem_type(const VkPhysicalDeviceMemoryProperties& mp, uint32_t bits,
                          VkMemoryPropertyFlags req, VkMemoryPropertyFlags forbid = 0);
