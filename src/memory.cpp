#include "cf_internal.h"
#include "cf_unwrap_gen.h"
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <algorithm>
#include <bit>

uint64_t cf_current_tid() {
    thread_local uint64_t tl_tid = (uint64_t)syscall(SYS_gettid);
    return tl_tid;
}

// =============================================================================
// CrossFire-VK v2.3 Zero-Serialization Dual-GPU Memory Manager, Slab Pools &
// Hardware Fence-Tracked Non-Stalling Deferred Destruction
// - HOST_VISIBLE allocations -> isolated page-aligned MADV_DONTFORK RAM imported
//   independently onto GPU0 and GPU1 via VK_EXT_external_memory_host (zero shared
//   dma_resv serialization, zero CPU shadow memcpy) and recycled up to 256 MiB
//   in `userptrPool` without redundant host zeroing or GPUVM remap churn.
// - Non-dedicated DEVICE_LOCAL allocations -> recycled up to 128 MiB per GPU in
//   `vramPool` once dual-GPU retirement fences signal, with idle-TTL, live sysfs
//   VRAM/GART pressure trimming, and immediate OOM eviction.
// - vkFreeMemory / vkDestroy* in dual-GPU mode -> deferred behind real hardware
//   fences on BOTH GPUs (32 MiB / 512-item high-water cap protecting Tahiti's
//   1 GiB GART & 3 GiB VRAM) instead of synchronous vkDeviceWaitIdle stalls.
// =============================================================================

static bool is_host_visible_type(const VkPhysicalDeviceMemoryProperties& mp, uint32_t idx) {
    if (idx >= mp.memoryTypeCount) return false;
    return (mp.memoryTypes[idx].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
}

static const VkImportMemoryHostPointerInfoEXT* find_app_host_import(const void* pNext) {
    auto* cur = reinterpret_cast<const VkBaseInStructure*>(pNext);
    while (cur) {
        if (cur->sType == VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT) {
            return reinterpret_cast<const VkImportMemoryHostPointerInfoEXT*>(cur);
        }
        cur = cur->pNext;
    }
    return nullptr;
}

// Only OPTIMAL-tiled dedicated images cannot be imported via HOST_ALLOCATION_BIT_EXT unless
// explicitly created with VkExternalMemoryImageCreateInfo. Dedicated VkBuffers and LINEAR images CAN!
static bool has_non_linear_dedicated_image(const void* pNext) {
    auto* cur = reinterpret_cast<const VkBaseInStructure*>(pNext);
    while (cur) {
        if (cur->sType == VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO) {
            auto* ded = reinterpret_cast<const VkMemoryDedicatedAllocateInfo*>(cur);
            if (ded->image != VK_NULL_HANDLE) {
                auto* img = reinterpret_cast<CfImage*>(ded->image);
                if (!img || img->tiling != VK_IMAGE_TILING_LINEAR) return true;
            }
        }
        cur = cur->pNext;
    }
    return false;
}

// Clone pNext chain omitting VkMemoryDedicatedAllocateInfo & VkImportMemoryHostPointerInfoEXT
// so our single clean VkImportMemoryHostPointerInfoEXT never collides or duplicates in RADV!
static const void* strip_dedicated_and_host_import_pnext(CfArena& arena, const void* pNext) {
    if (!pNext) return nullptr;
    const auto* base = reinterpret_cast<const VkBaseInStructure*>(pNext);
    const void* rest = strip_dedicated_and_host_import_pnext(arena, base->pNext);
    if (base->sType == VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO ||
        base->sType == VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT) {
        return rest;
    }
    if (rest == base->pNext) return pNext;
    // Clone known small extension structs (e.g. VkMemoryPriorityAllocateInfoEXT / VkMemoryAllocateFlagsInfo)
    size_t cloneBytes = 64;
    if (base->sType == VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT)
        cloneBytes = sizeof(VkMemoryPriorityAllocateInfoEXT);
    else if (base->sType == VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO)
        cloneBytes = sizeof(VkMemoryAllocateFlagsInfo);
    auto* copy = reinterpret_cast<VkBaseInStructure*>(arena.alloc<uint8_t>(cloneBytes));
    std::memcpy(copy, base, cloneBytes);
    copy->pNext = reinterpret_cast<const VkBaseInStructure*>(rest);
    return copy;
}

static size_t align_page(VkDeviceSize sz) {
    size_t ps = (size_t)sysconf(_SC_PAGESIZE);
    if (ps < 4096) ps = 4096;
    return (size_t)((sz + ps - 1) & ~(VkDeviceSize)(ps - 1));
}

// Tight size classes (16 KB .. 64 MB, 256 KB granularity above 2 MB so 16 MB+4 KB slabs
// stay 16.25 MB instead of 24 MB!): pools BOTH (hostPtr, hostSize) AND pinned dual-GPU
// (VkDeviceMemory real[0..1]) up to 256 MiB USERPTR / 128 MiB VRAM with automatic idle-frame
// TTL expiry and live sysfs VRAM/GART high-water trimming (preventing 3 GiB VRAM / 1 GiB GART
// RADV global_bo_list overcommit & TTM eviction thrashing across multi-hour game sessions!).
static constexpr size_t kMinUserptrPoolBucket = 16ull * 1024ull;
static constexpr size_t kMaxUserptrEntryBytes = 64ull * 1024ull * 1024ull;
static constexpr size_t kMaxUserptrPoolBytes  = 256ull * 1024ull * 1024ull;
static constexpr size_t kMaxVramEntryBytes    = 32ull * 1024ull * 1024ull;
static constexpr size_t kMaxVramPoolBytes     = 128ull * 1024ull * 1024ull;
static constexpr uint64_t kVramPoolIdleFrames    = 240;  // ~2s @ 120 FPS: keeps active streaming hot, frees dead match slabs
static constexpr uint64_t kUserptrPoolIdleFrames = 1200; // ~10s @ 120 FPS: keeps Unity upload rings hot, unpins stale GART slabs

static uint64_t read_sysfs_u64(const char* path) {
    if (!path || !path[0]) return 0;
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return 0;
    char buf[48]{};
    ssize_t n = read(fd, buf, sizeof(buf) - 1);
    close(fd);
    if (n <= 0) return 0;
    return cf_parse_u64(buf);
}

static void refresh_gpu_mem_pressure(CfDevice* dev, bool forceNow) {
    if (!dev || !dev->physDev) return;
    const uint64_t nowNs = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    const uint64_t prevNs = dev->lastMemPressureCheckNs.load(std::memory_order_relaxed);
    if (!forceNow && prevNs != 0 && (nowNs - prevNs) < 250000000ull) return; // at most 4 Hz
    dev->lastMemPressureCheckNs.store(nowNs, std::memory_order_relaxed);

    const auto* pd = dev->physDev;
    bool vramHigh = false;
    bool gartHigh = false;
    const int gCount = pd->hasPeer ? 2 : 1;
    for (int g = 0; g < gCount; ++g) {
        if (pd->vramTotalBytes[g] > 0) {
            const uint64_t vramUsed = read_sysfs_u64(pd->sysfsVramUsedPath[g]);
            // Trigger above 78% total VRAM (e.g. >2,396 MiB on 3,072 MiB D500, leaving >675 MiB
            // headroom before TTM ever evicts active textures out of 240 GB/s GDDR5 into PCIe GTT).
            if (vramUsed > (pd->vramTotalBytes[g] * 78ull) / 100ull)
                vramHigh = true;
        }
        if (pd->isTahiti) {
            const uint64_t gttUsed = read_sysfs_u64(pd->sysfsGttUsedPath[g]);
            // Tahiti's hardware PCIe GART aperture is 1,024 MiB total; trim above 608 MiB.
            if (gttUsed > 608ull * 1024ull * 1024ull)
                gartHigh = true;
        }
    }
    dev->vramPressureHigh.store(vramHigh, std::memory_order_relaxed);
    dev->gartPressureHigh.store(gartHigh, std::memory_order_relaxed);
}

static size_t round_userptr_pool_size(size_t alignedSz) {
    if (alignedSz <= kMinUserptrPoolBucket) return kMinUserptrPoolBucket;
    if (alignedSz > kMaxUserptrEntryBytes) return alignedSz;
    constexpr size_t TWO_MB = 2ull * 1024ull * 1024ull;
    constexpr size_t STEP_256K = 256ull * 1024ull;
    if (alignedSz > TWO_MB) {
        return (alignedSz + STEP_256K - 1) & ~(STEP_256K - 1);
    }
    size_t p2 = std::bit_ceil(alignedSz);
    size_t half = p2 >> 1;
    size_t threeQuarters = half + (half >> 1);
    if (alignedSz <= threeQuarters && (threeQuarters & 4095ull) == 0)
        return threeQuarters;
    return p2;
}

static void free_host_alloc(void* ptr, size_t sz, bool /*isMalloc*/) {
    if (!ptr) return;
    munmap(ptr, sz);
}

static void destroy_userptr_pool_entry(CfDevice* dev, CfDevice::UserptrPoolEntry& e) {
    for (int g = 0; g < 2; ++g) {
        if (e.real[g]) {
            dev->radv[g].vkFreeMemory(dev->real[g], e.real[g], nullptr);
            e.real[g] = VK_NULL_HANDLE;
        }
    }
    if (e.hostPtr) {
        free_host_alloc(e.hostPtr, e.hostSize, false);
        e.hostPtr = nullptr;
    }
}

void cf_trim_userptr_pool(CfDevice* dev, size_t targetMaxBytes) {
    if (!dev) return;
    std::vector<CfDevice::UserptrPoolEntry> evicted;
    {
        std::lock_guard<std::mutex> lk(dev->userptrPoolMutex);
        while (dev->userptrPoolBytes > targetMaxBytes && !dev->userptrPool.empty()) {
            auto e = dev->userptrPool.front();
            dev->userptrPool.pop_front();
            dev->userptrPoolBytes = (dev->userptrPoolBytes >= e.hostSize) ? (dev->userptrPoolBytes - e.hostSize) : 0;
            evicted.push_back(e);
        }
    }
    for (auto& e : evicted) {
        destroy_userptr_pool_entry(dev, e);
    }
}

static void destroy_vram_pool_entry(CfDevice* dev, CfDevice::VramPoolEntry& e) {
    for (int g = 0; g < 2; ++g) {
        if (e.real[g]) {
            dev->radv[g].vkFreeMemory(dev->real[g], e.real[g], nullptr);
            e.real[g] = VK_NULL_HANDLE;
        }
    }
}

void cf_trim_vram_pool(CfDevice* dev, size_t targetMaxBytes) {
    if (!dev) return;
    std::vector<CfDevice::VramPoolEntry> evicted;
    {
        std::lock_guard<std::mutex> lk(dev->vramPoolMutex);
        while (dev->vramPoolBytes > targetMaxBytes && !dev->vramPool.empty()) {
            auto e = dev->vramPool.front();
            dev->vramPool.pop_front();
            dev->vramPoolBytes = (dev->vramPoolBytes >= e.allocSize) ? (dev->vramPoolBytes - e.allocSize) : 0;
            evicted.push_back(e);
        }
    }
    for (auto& e : evicted) {
        destroy_vram_pool_entry(dev, e);
    }
}

void cf_maintenance_trim_pools(CfDevice* dev, bool aggressiveUnload) {
    if (!dev || dev->lost.load()) return;
    refresh_gpu_mem_pressure(dev, aggressiveUnload);
    const bool vramHigh = dev->vramPressureHigh.load(std::memory_order_relaxed);
    const bool gartHigh = dev->gartPressureHigh.load(std::memory_order_relaxed);
    const uint64_t curFrame = dev->frameCounter.load(std::memory_order_relaxed);

    if (aggressiveUnload || vramHigh) {
        cf_trim_vram_pool(dev, 0);
    } else {
        std::vector<CfDevice::VramPoolEntry> expiredVram;
        {
            std::lock_guard<std::mutex> lk(dev->vramPoolMutex);
            auto it = dev->vramPool.begin();
            while (it != dev->vramPool.end()) {
                if (curFrame > it->retiredFrame && (curFrame - it->retiredFrame) > kVramPoolIdleFrames) {
                    dev->vramPoolBytes = (dev->vramPoolBytes >= it->allocSize) ? (dev->vramPoolBytes - it->allocSize) : 0;
                    expiredVram.push_back(*it);
                    it = dev->vramPool.erase(it);
                } else {
                    ++it;
                }
            }
        }
        for (auto& e : expiredVram) destroy_vram_pool_entry(dev, e);
    }

    if (gartHigh) {
        cf_trim_userptr_pool(dev, 32ull * 1024ull * 1024ull);
    } else {
        const uint64_t maxIdle = aggressiveUnload ? 60ull : kUserptrPoolIdleFrames;
        std::vector<CfDevice::UserptrPoolEntry> expiredUptr;
        {
            std::lock_guard<std::mutex> lk(dev->userptrPoolMutex);
            auto it = dev->userptrPool.begin();
            while (it != dev->userptrPool.end()) {
                if (curFrame > it->retiredFrame && (curFrame - it->retiredFrame) > maxIdle) {
                    dev->userptrPoolBytes = (dev->userptrPoolBytes >= it->hostSize) ? (dev->userptrPoolBytes - it->hostSize) : 0;
                    expiredUptr.push_back(*it);
                    it = dev->userptrPool.erase(it);
                } else {
                    ++it;
                }
            }
        }
        for (auto& e : expiredUptr) destroy_userptr_pool_entry(dev, e);
    }
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkAllocateMemory(
    VkDevice device,
    const VkMemoryAllocateInfo* pAllocateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkDeviceMemory* pMemory) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    const auto& mp0 = dev->physDev->memProps[0];
    const auto& mp1 = dev->physDev->memProps[1];

    auto* mem = new CfDeviceMemory();
    mem->dev = dev;
    mem->size = pAllocateInfo->allocationSize;
    mem->appMemTypeIndex = pAllocateInfo->memoryTypeIndex;
    mem->isHostVisible = is_host_visible_type(mp0, pAllocateInfo->memoryTypeIndex);

    CfArena arena;
    const auto* appImp = find_app_host_import(pAllocateInfo->pNext);

    // Fast path for HOST_VISIBLE memory (including VK_KHR_dedicated_allocation buffers & app-imported host ptrs):
    // 100% isolated private mmap() VMA (or app's own host ptr) imported independently onto GPU0 & GPU1
    // via VK_EXT_external_memory_host (zero dma_resv coupling, zero racy 16MB shadow memcpy!).
    if (((mem->isHostVisible && cf_get_config().use_userptr_host) || appImp != nullptr) && dev->hasPeer &&
        dev->mode != CfMode::SINGLE &&
        !has_non_linear_dedicated_image(pAllocateInfo->pNext) &&
        dev->radv[0].vkGetMemoryHostPointerPropertiesEXT &&
        dev->radv[1].vkGetMemoryHostPointerPropertiesEXT) {

        bool isAppPtr = (appImp != nullptr && appImp->pHostPointer != nullptr);
        size_t rawAlignedSz = isAppPtr
            ? (size_t)pAllocateInfo->allocationSize
            : align_page(std::max<VkDeviceSize>(pAllocateInfo->allocationSize, 4096));
        size_t alignedSz = (!isAppPtr && !pAllocator)
            ? round_userptr_pool_size(rawAlignedSz)
            : rawAlignedSz;

        // 0-syscall fast path: reuse pre-pinned dual-GPU userptr slab (real[0..1] + hostPtr) from userptrPool!
        // Zero DRM_AMDGPU_GEM_USERPTR, zero GEM_VA page-table edits, and zero gmc_v6_0 TLB flushes!
        if (!isAppPtr && !pAllocator && alignedSz <= kMaxUserptrEntryBytes) {
            CfDevice::UserptrPoolEntry hit{};
            bool found = false;
            {
                std::lock_guard<std::mutex> plk(dev->userptrPoolMutex);
                for (size_t i = dev->userptrPool.size(); i > 0; --i) {
                    if (dev->userptrPool[i - 1].hostSize == alignedSz) {
                        hit = dev->userptrPool[i - 1];
                        dev->userptrPool.erase(dev->userptrPool.begin() + (ptrdiff_t)(i - 1));
                        dev->userptrPoolBytes = (dev->userptrPoolBytes >= hit.hostSize)
                            ? (dev->userptrPoolBytes - hit.hostSize) : 0;
                        found = true;
                        break;
                    }
                }
            }
            if (found) {
                mem->real[0] = hit.real[0];
                mem->real[1] = hit.real[1];
                mem->realMemTypeIndex[0] = hit.realMemTypeIndex[0];
                mem->realMemTypeIndex[1] = hit.realMemTypeIndex[1];
                mem->hostAllocPtr = hit.hostPtr;
                mem->hostAllocSize = hit.hostSize;
                mem->hostAllocIsMalloc = false;
                mem->isUserptrShared = true;
                mem->appImportedHostPtr = false;
                *pMemory = reinterpret_cast<VkDeviceMemory>(mem);
                return VK_SUCCESS;
            }
        }

        void* hostPtr = nullptr;
        if (isAppPtr) {
            hostPtr = appImp->pHostPointer;
        } else {
            void* mpPtr = mmap(nullptr, alignedSz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (mpPtr != MAP_FAILED) {
                // Prevent fork() in Steam/Breakpad/Unity from ever marking userptr VMAs Copy-On-Write!
                madvise(mpPtr, alignedSz, MADV_DONTFORK);
                hostPtr = mpPtr;
            }
        }

        if (hostPtr) {
            bool ok = false;
            VkDeviceMemory tmpMem[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
            uint32_t tmpType[2] = {0, 0};
            VkExternalMemoryHandleTypeFlagBits hType = isAppPtr
                ? appImp->handleType
                : VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;

            for (int attempt = 0; attempt < 2; ++attempt) {
                ok = true;
                tmpMem[0] = tmpMem[1] = VK_NULL_HANDLE;
                for (int g = 0; g < 2; ++g) {
                    const auto& mp = (g == 0) ? mp0 : mp1;
                    VkMemoryHostPointerPropertiesEXT hp{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
                    if (dev->radv[g].vkGetMemoryHostPointerPropertiesEXT(
                            dev->real[g], hType, hostPtr, &hp) != VK_SUCCESS) {
                        ok = false; break;
                    }
                    uint32_t mtype = cf_find_mem_type(mp, hp.memoryTypeBits,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                    if (mtype == UINT32_MAX)
                        mtype = cf_find_mem_type(mp, hp.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
                    if (mtype == UINT32_MAX)
                        mtype = cf_find_mem_type(mp, hp.memoryTypeBits, 0);
                    if (mtype == UINT32_MAX) { ok = false; break; }

                    const VkMemoryAllocateInfo* unwrapped = cf_unwrap_VkMemoryAllocateInfo(arena, pAllocateInfo, g);
                    VkImportMemoryHostPointerInfoEXT imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
                    imp.handleType = hType;
                    imp.pHostPointer = hostPtr;
                    imp.pNext = strip_dedicated_and_host_import_pnext(arena, unwrapped->pNext);

                    VkMemoryAllocateInfo mai = *unwrapped;
                    mai.pNext = &imp;
                    mai.allocationSize = alignedSz;
                    mai.memoryTypeIndex = mtype;

                    VkResult ar = dev->radv[g].vkAllocateMemory(dev->real[g], &mai, pAllocator, &tmpMem[g]);
                    if (ar != VK_SUCCESS) {
                        ok = false; break;
                    }
                    tmpType[g] = mtype;
                }
                if (ok) break;
                for (int g = 0; g < 2; ++g) {
                    if (tmpMem[g]) {
                        dev->radv[g].vkFreeMemory(dev->real[g], tmpMem[g], pAllocator);
                        tmpMem[g] = VK_NULL_HANDLE;
                    }
                }
                bool hasDeferred = false;
                if (attempt == 0) {
                    {
                        std::lock_guard<std::mutex> dl(dev->deferMutex);
                        hasDeferred = (dev->totalDeferredBytes > 0 || !dev->pendingDeferFns.empty() || !dev->activeDeferBatches.empty());
                    }
                    {
                        std::lock_guard<std::mutex> plk(dev->userptrPoolMutex);
                        if (dev->userptrPoolBytes > 0) hasDeferred = true;
                    }
                    {
                        std::lock_guard<std::mutex> vlk(dev->vramPoolMutex);
                        if (dev->vramPoolBytes > 0) hasDeferred = true;
                    }
                }
                if (hasDeferred) {
                    cf_drain_all_queues_and_deferred(dev);
                    cf_trim_userptr_pool(dev, 0);
                    cf_trim_vram_pool(dev, 0);
                    continue;
                }
                break;
            }

            if (ok) {
                mem->real[0] = tmpMem[0];
                mem->real[1] = tmpMem[1];
                mem->realMemTypeIndex[0] = tmpType[0];
                mem->realMemTypeIndex[1] = tmpType[1];
                mem->hostAllocPtr = hostPtr;
                mem->hostAllocSize = isAppPtr ? 0 : alignedSz;
                mem->hostAllocIsMalloc = false;
                mem->isUserptrShared = true;
                mem->appImportedHostPtr = isAppPtr;
                *pMemory = reinterpret_cast<VkDeviceMemory>(mem);
                CF_LOG("Alloc HOST_VISIBLE userptr shared size=%llu (aligned=%zu appPtr=%d t0=%u t1=%u)",
                       (unsigned long long)mem->size, alignedSz, (int)isAppPtr, tmpType[0], tmpType[1]);
                return VK_SUCCESS;
            }
            for (int g = 0; g < 2; ++g) {
                if (tmpMem[g]) dev->radv[g].vkFreeMemory(dev->real[g], tmpMem[g], pAllocator);
            }
            if (!isAppPtr && hostPtr) {
                free_host_alloc(hostPtr, alignedSz, false);
            }
        }
    }

    // Fast O(1) 0-syscall reuse for plain non-dedicated DEVICE_LOCAL VRAM slabs!
    const bool eligibleVramPool = (!mem->isHostVisible && dev->hasPeer && dev->mode != CfMode::SINGLE &&
                                   !pAllocator && pAllocateInfo->pNext == nullptr);
    size_t vramPoolRoundedSz = 0;
    if (eligibleVramPool) {
        size_t rawVramAligned = align_page(std::max<VkDeviceSize>(pAllocateInfo->allocationSize, 4096));
        if (rawVramAligned <= kMaxVramEntryBytes) {
            vramPoolRoundedSz = round_userptr_pool_size(rawVramAligned);
            CfDevice::VramPoolEntry hit{};
            bool found = false;
            {
                std::lock_guard<std::mutex> vlk(dev->vramPoolMutex);
                for (size_t i = dev->vramPool.size(); i > 0; --i) {
                    const auto& cand = dev->vramPool[i - 1];
                    if (cand.allocSize == vramPoolRoundedSz &&
                        cand.appMemTypeIndex == pAllocateInfo->memoryTypeIndex) {
                        hit = cand;
                        dev->vramPool.erase(dev->vramPool.begin() + (ptrdiff_t)(i - 1));
                        dev->vramPoolBytes = (dev->vramPoolBytes >= hit.allocSize)
                            ? (dev->vramPoolBytes - hit.allocSize) : 0;
                        found = true;
                        break;
                    }
                }
            }
            if (found) {
                mem->real[0] = hit.real[0];
                mem->real[1] = hit.real[1];
                mem->realMemTypeIndex[0] = hit.realMemTypeIndex[0];
                mem->realMemTypeIndex[1] = hit.realMemTypeIndex[1];
                mem->hostAllocSize = hit.allocSize;
                *pMemory = reinterpret_cast<VkDeviceMemory>(mem);
                return VK_SUCCESS;
            }
        }
    }

    // Standard path: DEVICE_LOCAL independent dual-VRAM allocation, OR shadow-synced fallback for HOST_VISIBLE!
    // If deferred frees are holding VRAM and a 3 GiB D500 reports OOM, drain deferred queue once and retry!
    for (int attempt = 0; attempt < 2; ++attempt) {
        VkResult failRes = VK_SUCCESS;
        for (int g = 0; g < 2; ++g) {
            VkMemoryAllocateInfo vramMai;
            const VkMemoryAllocateInfo* unwrapped = nullptr;
            if (vramPoolRoundedSz > 0) {
                vramMai = *pAllocateInfo;
                vramMai.allocationSize = vramPoolRoundedSz;
                unwrapped = &vramMai;
            } else {
                unwrapped = cf_unwrap_VkMemoryAllocateInfo(arena, pAllocateInfo, g);
            }
            VkResult r = dev->radv[g].vkAllocateMemory(dev->real[g], unwrapped, pAllocator, &mem->real[g]);
            if (r != VK_SUCCESS) {
                if (g == 1 && mem->real[0]) {
                    dev->radv[0].vkFreeMemory(dev->real[0], mem->real[0], pAllocator);
                    mem->real[0] = VK_NULL_HANDLE;
                }
                failRes = r;
                break;
            }
            mem->realMemTypeIndex[g] = unwrapped->memoryTypeIndex;
        }
        if (failRes == VK_SUCCESS) {
            if (vramPoolRoundedSz > 0) mem->hostAllocSize = vramPoolRoundedSz;
            break;
        }
        bool hasDeferred = false;
        if (attempt == 0 && (failRes == VK_ERROR_OUT_OF_DEVICE_MEMORY || failRes == VK_ERROR_OUT_OF_HOST_MEMORY)) {
            {
                std::lock_guard<std::mutex> dl(dev->deferMutex);
                hasDeferred = (dev->totalDeferredBytes > 0 || !dev->pendingDeferFns.empty() || !dev->activeDeferBatches.empty());
            }
            {
                std::lock_guard<std::mutex> plk(dev->userptrPoolMutex);
                if (dev->userptrPoolBytes > 0) hasDeferred = true;
            }
            {
                std::lock_guard<std::mutex> vlk(dev->vramPoolMutex);
                if (dev->vramPoolBytes > 0) hasDeferred = true;
            }
        }
        if (hasDeferred) {
            vramPoolRoundedSz = 0; // On OOM retry, allocate exact requested size without pool rounding
            cf_drain_all_queues_and_deferred(dev);
            cf_trim_userptr_pool(dev, 0);
            cf_trim_vram_pool(dev, 0);
            continue;
        }
        delete mem;
        return failRes;
    }

    if (mem->isHostVisible && !mem->isUserptrShared && dev->mode != CfMode::SINGLE) {
        mem->isShadowSynced = true;
        std::lock_guard<std::mutex> lock(dev->shadowMemMutex);
        dev->shadowMemories.push_back(mem);
        CF_LOG("Alloc HOST_VISIBLE shadow-sync fallback size=%llu (type=%u)",
               (unsigned long long)mem->size, mem->appMemTypeIndex);
    }

    *pMemory = reinterpret_cast<VkDeviceMemory>(mem);
    return VK_SUCCESS;
}

// =============================================================================
// Hardware Fence-Tracked Non-Stalling Deferred Destruction!
// Lock order invariant: dev->mutex (snapshot only) -> q->submitMutex -> dev->deferMutex
// =============================================================================

static constexpr size_t kDeferHighWaterBytes = 32ull * 1024ull * 1024ull; // 32 MB cap (protects 1024MB Tahiti GART & 3GB VRAM!)
static constexpr size_t kDeferHighWaterCount = 512;

void cf_advance_queue_completed_serial(CfQueue* q, int g, uint64_t ser) {
    if (!q || ser == 0 || g < 0 || g > 1) return;
    uint64_t cur = q->completedSerial[g].load(std::memory_order_acquire);
    while (ser > cur && !q->completedSerial[g].compare_exchange_weak(cur, ser, std::memory_order_release, std::memory_order_acquire)) {
    }
}

void cf_defer_destroy(CfDevice* dev, std::function<void()> fn, size_t bytesHeld) {
    // Account for hidden RADV/driver struct + BO metadata overhead even on non-memory Vulkan handles
    size_t accountedBytes = bytesHeld ? bytesHeld : 4096;
    bool hitSoftCap = false;
    bool hitHardCap = false;
    {
        std::lock_guard<std::mutex> lock(dev->deferMutex);
        dev->pendingDeferFns.push_back(std::move(fn));
        dev->pendingDeferBytes += accountedBytes;
        dev->totalDeferredBytes += accountedBytes;
        dev->hasDeferredItems.store(true, std::memory_order_release);
        hitSoftCap = (dev->pendingDeferFns.size() >= kDeferHighWaterCount ||
                      dev->totalDeferredBytes >= kDeferHighWaterBytes);
        hitHardCap = (dev->pendingDeferFns.size() >= kDeferHighWaterCount * 4 ||
                      dev->totalDeferredBytes >= kDeferHighWaterBytes * 2);
    }
    if (hitHardCap && dev->primaryQueue) {
        std::lock_guard<std::mutex> ql(dev->primaryQueue->submitMutex);
        cf_seal_and_sweep_deferred(dev, dev->primaryQueue, false);
    } else if (hitSoftCap && dev->primaryQueue) {
        std::unique_lock<std::mutex> ql(dev->primaryQueue->submitMutex, std::try_to_lock);
        if (ql.owns_lock()) {
            cf_seal_and_sweep_deferred(dev, dev->primaryQueue, false);
        }
    }
}

void cf_seal_and_sweep_deferred(CfDevice* dev, CfQueue* qLocked, bool forceDrainAll) {
    // The queue lock orders this batch after submitted work. The device lock
    // prevents another queue recycling the oldest fences while we wait.
    std::lock_guard<std::mutex> sweep(dev->sweepMutex);
    if (dev->lost.load()) return;
    // 1. Seal pending destroys behind empty hardware fence signals on BOTH GPUs!
    std::vector<std::function<void()>> toSealFns;
    size_t toSealBytes = 0;
    CfDevice::DeferFencePair pair{};
    bool needSeal = false;
    {
        std::lock_guard<std::mutex> lock(dev->deferMutex);
        if (!dev->pendingDeferFns.empty()) {
            needSeal = true;
            toSealFns.swap(dev->pendingDeferFns);
            toSealBytes = dev->pendingDeferBytes;
            dev->pendingDeferBytes = 0;
            if (!dev->freeDeferFences.empty()) {
                pair = dev->freeDeferFences.back();
                dev->freeDeferFences.pop_back();
            }
        }
    }

    if (needSeal && qLocked) {
        uint64_t ser[2] = {0, 0};
        for (int g = 0; g < 2; ++g) {
            VkResult r;
            if (!pair.f[g]) {
                VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
                r = dev->radv[g].vkCreateFence(dev->real[g], &fci, nullptr, &pair.f[g]);
            } else {
                r = dev->radv[g].vkResetFences(dev->real[g], 1, &pair.f[g]);
            }
            ser[g] = qLocked->submitSerial[g].load(std::memory_order_acquire);
            if (r == VK_SUCCESS)
                r = dev->radv[g].vkQueueSubmit(qLocked->real[g], 0, nullptr, pair.f[g]);
            if (r != VK_SUCCESS) {
                // Retain this batch for the final device drain. Never poll or
                // recycle a fence for a submission that didn't reach RADV.
                cf_device_lost(dev, "deferred retirement", g, r);
                break;
            }
        }
        std::lock_guard<std::mutex> lock(dev->deferMutex);
        CfDevice::DeferredBatch batch;
        batch.fence[0] = pair.f[0];
        batch.fence[1] = pair.f[1];
        batch.queue = qLocked;
        batch.serial[0] = ser[0];
        batch.serial[1] = ser[1];
        batch.bytesHeld = toSealBytes;
        batch.fns = std::move(toSealFns);
        dev->activeDeferBatches.push_back(std::move(batch));
        if (dev->lost.load()) return;
    } else if (needSeal) {
        for (auto& fn : toSealFns) fn();
        std::lock_guard<std::mutex> lock(dev->deferMutex);
        dev->totalDeferredBytes = (dev->totalDeferredBytes >= toSealBytes) ? (dev->totalDeferredBytes - toSealBytes) : 0;
    }

    // 2. Non-blockingly sweep any sealed batches whose BOTH GPU fences are signaled!
    auto sweep_ready = [&](std::vector<std::function<void()>>& outFns) {
        std::lock_guard<std::mutex> lock(dev->deferMutex);
        auto it = dev->activeDeferBatches.begin();
        while (it != dev->activeDeferBatches.end()) {
            bool done = true;
            for (int g = 0; g < 2; ++g) {
                VkResult r = forceDrainAll ? VK_SUCCESS :
                    dev->radv[g].vkGetFenceStatus(dev->real[g], it->fence[g]);
                if (r == VK_SUCCESS) cf_advance_queue_completed_serial(it->queue, g, it->serial[g]);
                else if (r == VK_NOT_READY) done = false;
                else {
                    cf_device_lost(dev, "check retirement fence", g, r);
                    return;
                }
            }
            if (done) {
                for (auto& fn : it->fns) outFns.push_back(std::move(fn));
                dev->totalDeferredBytes = (dev->totalDeferredBytes >= it->bytesHeld) ? (dev->totalDeferredBytes - it->bytesHeld) : 0;
                dev->freeDeferFences.push_back({{it->fence[0], it->fence[1]}});
                it = dev->activeDeferBatches.erase(it);
            } else {
                break;
            }
        }
    };

    std::vector<std::function<void()>> readyFns;
    sweep_ready(readyFns);
    for (auto& fn : readyFns) fn();
    readyFns.clear();

    // Reclaim the oldest batch under pressure. Stop immediately on device
    // failure instead of spinning forever on the same unsignaled pair.
    while (!forceDrainAll && !dev->lost.load()) {
        CfDevice::DeferFencePair oldestWait{};
        bool overCap = false;
        {
            std::lock_guard<std::mutex> lock(dev->deferMutex);
            if (dev->totalDeferredBytes > kDeferHighWaterBytes && !dev->activeDeferBatches.empty()) {
                overCap = true;
                oldestWait = {{dev->activeDeferBatches.front().fence[0], dev->activeDeferBatches.front().fence[1]}};
            }
        }
        if (!overCap) break;
        for (int g = 0; g < 2; ++g) {
            VkResult r = dev->radv[g].vkWaitForFences(dev->real[g], 1, &oldestWait.f[g], VK_TRUE, UINT64_MAX);
            if (r != VK_SUCCESS) {
                cf_device_lost(dev, "wait retirement fence", g, r);
                return;
            }
        }
        sweep_ready(readyFns);
        for (auto& fn : readyFns) fn();
        readyFns.clear();
    }
    {
        std::lock_guard<std::mutex> lock(dev->deferMutex);
        dev->hasDeferredItems.store(!dev->pendingDeferFns.empty() || !dev->activeDeferBatches.empty(),
                                    std::memory_order_release);
    }
}

bool cf_wait_queue_serial_done(CfDevice* dev, CfQueue* q, uint64_t ser0, uint64_t ser1) {
    if (dev->lost.load()) return false;
    if (!q || dev->mode == CfMode::SINGLE || !dev->hasPeer) return true;
    bool need0 = (ser0 > 0) && (q->completedSerial[0].load(std::memory_order_acquire) < ser0);
    bool need1 = (ser1 > 0) && (q->completedSerial[1].load(std::memory_order_acquire) < ser1);
    if (!need0 && !need1) return true;

    std::lock_guard<std::mutex> ql(q->submitMutex);
    // First sweep any already-completed deferred fences (zero GPU stall if hardware already finished!)
    cf_seal_and_sweep_deferred(dev, q, false);
    if (dev->lost.load()) return false;

    uint64_t needed[2] = {ser0, ser1};
    for (int g = 0; g < 2; ++g) {
        if (needed[g] > 0 && q->completedSerial[g].load(std::memory_order_acquire) < needed[g]) {
            // If an active deferred-retirement fence already covers `needed[g]`, wait ONLY up
            // to that fence rather than draining newer pipelined frames with vkQueueWaitIdle!
            VkFence coverFence = VK_NULL_HANDLE;
            uint64_t coverSerial = 0;
            {
                std::lock_guard<std::mutex> dl(dev->deferMutex);
                for (const auto& b : dev->activeDeferBatches) {
                    if (b.queue == q && b.serial[g] >= needed[g] && b.fence[g]) {
                        coverFence = b.fence[g];
                        coverSerial = b.serial[g];
                        break;
                    }
                }
            }
            if (coverFence) {
                VkResult r = dev->radv[g].vkWaitForFences(dev->real[g], 1, &coverFence, VK_TRUE, UINT64_MAX);
                if (r != VK_SUCCESS) {
                    cf_device_lost(dev, "wait before reuse", g, r);
                    return false;
                }
                cf_advance_queue_completed_serial(q, g, coverSerial);
                continue;
            }
            uint64_t curSub = q->submitSerial[g].load(std::memory_order_acquire);
            VkResult r = dev->radv[g].vkQueueWaitIdle(q->real[g]);
            if (r != VK_SUCCESS) {
                cf_device_lost(dev, "wait before reuse", g, r);
                return false;
            }
            cf_advance_queue_completed_serial(q, g, curSub);
        }
    }
    return true;
}

VkResult cf_drain_all_queues_and_deferred(CfDevice* dev) {
    if (!dev) return VK_SUCCESS;
    std::vector<CfQueue*> qs;
    {
        std::lock_guard<std::mutex> dl(dev->mutex);
        qs = dev->queues;
    }
    std::vector<std::unique_lock<std::mutex>> qLocks;
    qLocks.reserve(qs.size());
    for (auto* q : qs) qLocks.emplace_back(q->submitMutex);

    for (auto* q : qs) cf_flush_pending_present(dev, q);
    for (int g = 0; g < 2; ++g) {
        VkResult r = dev->radv[g].vkDeviceWaitIdle(dev->real[g]);
        if (r != VK_SUCCESS) {
            cf_device_lost(dev, "device wait idle", g, r);
            continue;
        }
        for (auto* q : qs) cf_advance_queue_completed_serial(q, g, q->submitSerial[g].load());
    }
    if (dev->lost.load()) return VK_ERROR_DEVICE_LOST;
    cf_flush_deferred_destroys(dev, true);
    return VK_SUCCESS;
}

void cf_flush_deferred_destroys(CfDevice* dev, bool flushAll) {
    // Called after vkDeviceWaitIdle on both GPUs (flushAll == true) or non-blocking sweep
    if (!flushAll) {
        if (dev->primaryQueue) {
            std::lock_guard<std::mutex> ql(dev->primaryQueue->submitMutex);
            cf_seal_and_sweep_deferred(dev, dev->primaryQueue, false);
        }
        return;
    }

    std::vector<std::function<void()>> allFns;
    {
        std::lock_guard<std::mutex> lock(dev->deferMutex);
        for (auto& b : dev->activeDeferBatches) {
            for (auto& fn : b.fns) allFns.push_back(std::move(fn));
            dev->freeDeferFences.push_back({{b.fence[0], b.fence[1]}});
        }
        dev->activeDeferBatches.clear();
        for (auto& fn : dev->pendingDeferFns) allFns.push_back(std::move(fn));
        dev->pendingDeferFns.clear();
        dev->pendingDeferBytes = 0;
        dev->totalDeferredBytes = 0;
        dev->hasDeferredItems.store(false, std::memory_order_release);
    }
    for (auto& fn : allFns) fn();
}

void cf_destroy_defer_fences(CfDevice* dev) {
    std::lock_guard<std::mutex> lock(dev->deferMutex);
    for (auto& p : dev->freeDeferFences) {
        for (int g = 0; g < 2; ++g)
            if (p.f[g]) dev->radv[g].vkDestroyFence(dev->real[g], p.f[g], nullptr);
    }
    dev->freeDeferFences.clear();
}

VKAPI_ATTR void VKAPI_CALL cf_vkFreeMemory(
    VkDevice device, VkDeviceMemory memory, const VkAllocationCallbacks* pAllocator) {
    if (!memory) return;
    auto* dev = reinterpret_cast<CfDevice*>(device);
    auto* mem = reinterpret_cast<CfDeviceMemory*>(memory);

    if (mem->isShadowSynced) {
        std::lock_guard<std::mutex> lock(dev->shadowMemMutex);
        auto& v = dev->shadowMemories;
        v.erase(std::remove(v.begin(), v.end(), mem), v.end());
    }

    // Non-stalling hardware fence-tracked deferred free in dual-GPU mode!
    // Note: if appImportedHostPtr is true, app owns hostAllocPtr and may free/munmap it immediately
    // after vkFreeMemory returns, so app-imported host pointers MUST drain & unpin synchronously!
    if (dev->mode != CfMode::SINGLE && dev->hasPeer && !pAllocator && !mem->appImportedHostPtr) {
        mem->mappedPtr0 = nullptr;
        size_t heldBytes = (size_t)std::max<VkDeviceSize>(mem->size, mem->hostAllocSize);
        cf_defer_destroy(dev, [dev, mem]() {
            if (mem->mappedPtr1) {
                dev->radv[1].vkUnmapMemory(dev->real[1], mem->real[1]);
                mem->mappedPtr1 = nullptr;
            }
            // CRITICAL GCN 1.0 TAHITI STABILITY + PERFORMANCE:
            // Cache BOTH (hostAllocPtr, hostAllocSize) AND pinned (mem->real[0..1]) together in userptrPool
            // up to 256 MiB (evicting oldest unused startup size classes FIFO only when over cap).
            // Eliminates BOTH munmap() mmu_notifier storms AND DRM_AMDGPU_GEM_USERPTR / gmc_v6_0 GPUVM
            // page-table unmap/remap churn on active 16.25 MiB Unity staging slabs!
            refresh_gpu_mem_pressure(dev, false);
            const size_t effUserptrCap = dev->gartPressureHigh.load(std::memory_order_relaxed)
                ? (32ull * 1024ull * 1024ull)
                : kMaxUserptrPoolBytes;
            if (mem->isUserptrShared && !mem->appImportedHostPtr &&
                mem->hostAllocPtr && mem->real[0] && mem->real[1] &&
                mem->hostAllocSize <= kMaxUserptrEntryBytes &&
                mem->hostAllocSize <= effUserptrCap &&
                !dev->lost.load()) {
                std::vector<CfDevice::UserptrPoolEntry> evicted;
                {
                    std::lock_guard<std::mutex> plk(dev->userptrPoolMutex);
                    while (dev->userptrPoolBytes + mem->hostAllocSize > effUserptrCap &&
                           !dev->userptrPool.empty()) {
                        auto old = dev->userptrPool.front();
                        dev->userptrPool.pop_front();
                        dev->userptrPoolBytes = (dev->userptrPoolBytes >= old.hostSize)
                            ? (dev->userptrPoolBytes - old.hostSize) : 0;
                        evicted.push_back(old);
                    }
                    if (dev->userptrPoolBytes + mem->hostAllocSize <= effUserptrCap) {
                        CfDevice::UserptrPoolEntry entry{};
                        entry.hostPtr = mem->hostAllocPtr;
                        entry.hostSize = mem->hostAllocSize;
                        entry.real[0] = mem->real[0];
                        entry.real[1] = mem->real[1];
                        entry.realMemTypeIndex[0] = mem->realMemTypeIndex[0];
                        entry.realMemTypeIndex[1] = mem->realMemTypeIndex[1];
                        entry.retiredFrame = dev->frameCounter.load(std::memory_order_relaxed);
                        dev->userptrPool.push_back(entry);
                        dev->userptrPoolBytes += mem->hostAllocSize;
                        mem->hostAllocPtr = nullptr;
                        mem->real[0] = VK_NULL_HANDLE;
                        mem->real[1] = VK_NULL_HANDLE;
                    }
                }
                for (auto& old : evicted) {
                    destroy_userptr_pool_entry(dev, old);
                }
                if (!mem->hostAllocPtr) {
                    delete mem;
                    return;
                }
            }
            // Recycle plain fence-retired DEVICE_LOCAL VRAM slabs in vramPool ONLY while VRAM has safe headroom!
            const bool vramHigh = dev->vramPressureHigh.load(std::memory_order_relaxed);
            if (vramHigh) {
                cf_trim_vram_pool(dev, 0);
            } else if (!mem->isHostVisible && !mem->isUserptrShared && !mem->hostAllocPtr &&
                mem->hostAllocSize > 0 && mem->hostAllocSize <= kMaxVramEntryBytes &&
                mem->real[0] && mem->real[1] && !dev->lost.load()) {
                std::vector<CfDevice::VramPoolEntry> evicted;
                bool pooled = false;
                {
                    std::lock_guard<std::mutex> vlk(dev->vramPoolMutex);
                    while (dev->vramPoolBytes + mem->hostAllocSize > kMaxVramPoolBytes &&
                           !dev->vramPool.empty()) {
                        auto old = dev->vramPool.front();
                        dev->vramPool.pop_front();
                        dev->vramPoolBytes = (dev->vramPoolBytes >= old.allocSize)
                            ? (dev->vramPoolBytes - old.allocSize) : 0;
                        evicted.push_back(old);
                    }
                    if (dev->vramPoolBytes + mem->hostAllocSize <= kMaxVramPoolBytes) {
                        CfDevice::VramPoolEntry ve{};
                        ve.real[0] = mem->real[0];
                        ve.real[1] = mem->real[1];
                        ve.allocSize = mem->hostAllocSize;
                        ve.appMemTypeIndex = mem->appMemTypeIndex;
                        ve.realMemTypeIndex[0] = mem->realMemTypeIndex[0];
                        ve.realMemTypeIndex[1] = mem->realMemTypeIndex[1];
                        ve.retiredFrame = dev->frameCounter.load(std::memory_order_relaxed);
                        dev->vramPool.push_back(ve);
                        dev->vramPoolBytes += mem->hostAllocSize;
                        mem->real[0] = VK_NULL_HANDLE;
                        mem->real[1] = VK_NULL_HANDLE;
                        pooled = true;
                    }
                }
                for (auto& old : evicted) destroy_vram_pool_entry(dev, old);
                if (pooled) {
                    delete mem;
                    return;
                }
            }
            for (int g = 0; g < 2; ++g) {
                if (mem->real[g]) {
                    dev->radv[g].vkFreeMemory(dev->real[g], mem->real[g], nullptr);
                    mem->real[g] = VK_NULL_HANDLE;
                }
            }
            if (mem->hostAllocPtr && !mem->appImportedHostPtr) {
                free_host_alloc(mem->hostAllocPtr, mem->hostAllocSize, mem->hostAllocIsMalloc);
                mem->hostAllocPtr = nullptr;
            }
            delete mem;
        }, heldBytes);

        // If deferred memory hits the 32 MB cap (e.g., giant map unload), reclaim oldest completed batch!
        bool hitCap = false;
        {
            std::lock_guard<std::mutex> lock(dev->deferMutex);
            hitCap = (dev->totalDeferredBytes >= kDeferHighWaterBytes);
        }
        if (hitCap && dev->primaryQueue) {
            std::lock_guard<std::mutex> ql(dev->primaryQueue->submitMutex);
            cf_seal_and_sweep_deferred(dev, dev->primaryQueue, false);
        }
        return;
    }

    // Custom allocator, app-imported host pointer, or SINGLE mode: immediate free
    if (dev->mode != CfMode::SINGLE && dev->hasPeer) {
        cf_drain_all_queues_and_deferred(dev);
    }
    if (mem->mappedPtr1) {
        dev->radv[1].vkUnmapMemory(dev->real[1], mem->real[1]);
        mem->mappedPtr1 = nullptr;
    }
    for (int g = 0; g < 2; ++g) {
        if (mem->real[g]) dev->radv[g].vkFreeMemory(dev->real[g], mem->real[g], pAllocator);
    }
    if (mem->hostAllocPtr && !mem->appImportedHostPtr) {
        free_host_alloc(mem->hostAllocPtr, mem->hostAllocSize, mem->hostAllocIsMalloc);
        mem->hostAllocPtr = nullptr;
    }
    delete mem;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkMapMemory(
    VkDevice device, VkDeviceMemory memory, VkDeviceSize offset, VkDeviceSize size,
    VkMemoryMapFlags flags, void** ppData) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    auto* mem = reinterpret_cast<CfDeviceMemory*>(memory);

    if (mem->isUserptrShared && mem->hostAllocPtr) {
        *ppData = reinterpret_cast<uint8_t*>(mem->hostAllocPtr) + offset;
        mem->mappedPtr0 = *ppData;
        mem->mappedOffset = offset;
        mem->mappedSize = (size == VK_WHOLE_SIZE) ? (mem->size - offset) : size;
        return VK_SUCCESS;
    }

    VkResult r = dev->radv[0].vkMapMemory(dev->real[0], mem->real[0], offset, size, flags, ppData);
    if (r != VK_SUCCESS) return r;
    if (mem->isShadowSynced) {
        std::lock_guard<std::mutex> lock(dev->shadowMemMutex);
        mem->mappedPtr0 = *ppData;
        mem->mappedOffset = offset;
        mem->mappedSize = (size == VK_WHOLE_SIZE) ? (mem->size - offset) : size;
        dev->radv[1].vkMapMemory(dev->real[1], mem->real[1], offset, size, flags, &mem->mappedPtr1);
    } else {
        mem->mappedPtr0 = *ppData;
        mem->mappedOffset = offset;
        mem->mappedSize = (size == VK_WHOLE_SIZE) ? (mem->size - offset) : size;
    }
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkMapMemory2(
    VkDevice device, const VkMemoryMapInfo* pMemoryMapInfo, void** ppData) {
    return cf_vkMapMemory(device, pMemoryMapInfo->memory, pMemoryMapInfo->offset,
                          pMemoryMapInfo->size, pMemoryMapInfo->flags, ppData);
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkMapMemory2KHR(
    VkDevice device, const VkMemoryMapInfoKHR* pMemoryMapInfo, void** ppData) {
    return cf_vkMapMemory2(device, pMemoryMapInfo, ppData);
}

static void mirror_shadow_mem(CfDeviceMemory* mem, VkDeviceSize offset, VkDeviceSize size) {
    if (!mem->isShadowSynced || !mem->mappedPtr0 || !mem->mappedPtr1) return;
    VkDeviceSize start = (offset > mem->mappedOffset) ? (offset - mem->mappedOffset) : 0;
    VkDeviceSize copyLen = (size == VK_WHOLE_SIZE) ? (mem->mappedSize - start) : size;
    if (start + copyLen > mem->mappedSize) copyLen = mem->mappedSize - start;
    if (copyLen > 0) {
        std::memcpy(reinterpret_cast<uint8_t*>(mem->mappedPtr1) + start,
                    reinterpret_cast<const uint8_t*>(mem->mappedPtr0) + start,
                    copyLen);
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkUnmapMemory(VkDevice device, VkDeviceMemory memory) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    auto* mem = reinterpret_cast<CfDeviceMemory*>(memory);
    if (mem->isUserptrShared) {
        mem->mappedPtr0 = nullptr;
        return;
    }
    if (mem->isShadowSynced) {
        std::lock_guard<std::mutex> lock(dev->shadowMemMutex);
        mirror_shadow_mem(mem, mem->mappedOffset, mem->mappedSize);
        if (mem->mappedPtr1) {
            dev->radv[1].vkUnmapMemory(dev->real[1], mem->real[1]);
            mem->mappedPtr1 = nullptr;
        }
        mem->mappedPtr0 = nullptr;
        dev->radv[0].vkUnmapMemory(dev->real[0], mem->real[0]);
        return;
    }
    mem->mappedPtr0 = nullptr;
    dev->radv[0].vkUnmapMemory(dev->real[0], mem->real[0]);
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkUnmapMemory2(VkDevice device, const VkMemoryUnmapInfo* pMemoryUnmapInfo) {
    cf_vkUnmapMemory(device, pMemoryUnmapInfo->memory);
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkUnmapMemory2KHR(VkDevice device, const VkMemoryUnmapInfoKHR* pMemoryUnmapInfo) {
    return cf_vkUnmapMemory2(device, pMemoryUnmapInfo);
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkFlushMappedMemoryRanges(
    VkDevice device, uint32_t memoryRangeCount, const VkMappedMemoryRange* pMemoryRanges) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    CfArena arena;
    VkMappedMemoryRange* r0 = arena.alloc<VkMappedMemoryRange>(memoryRangeCount);
    VkMappedMemoryRange* r1 = arena.alloc<VkMappedMemoryRange>(memoryRangeCount);
    uint32_t r0Count = 0, r1Count = 0;
    for (uint32_t i = 0; i < memoryRangeCount; ++i) {
        auto* mem = reinterpret_cast<CfDeviceMemory*>(pMemoryRanges[i].memory);
        if (mem->isUserptrShared) continue;
        r0[r0Count] = pMemoryRanges[i];
        r0[r0Count].memory = mem->real[0];
        r0Count++;
        if (mem->isShadowSynced) {
            mirror_shadow_mem(mem, pMemoryRanges[i].offset, pMemoryRanges[i].size);
            r1[r1Count] = pMemoryRanges[i];
            r1[r1Count].memory = mem->real[1];
            r1Count++;
        }
    }
    VkResult res = VK_SUCCESS;
    if (r0Count > 0) res = dev->radv[0].vkFlushMappedMemoryRanges(dev->real[0], r0Count, r0);
    if (r1Count > 0) dev->radv[1].vkFlushMappedMemoryRanges(dev->real[1], r1Count, r1);
    return res;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkInvalidateMappedMemoryRanges(
    VkDevice device, uint32_t memoryRangeCount, const VkMappedMemoryRange* pMemoryRanges) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    CfArena arena;
    VkMappedMemoryRange* r0 = arena.alloc<VkMappedMemoryRange>(memoryRangeCount);
    uint32_t r0Count = 0;
    for (uint32_t i = 0; i < memoryRangeCount; ++i) {
        auto* mem = reinterpret_cast<CfDeviceMemory*>(pMemoryRanges[i].memory);
        if (mem->isUserptrShared) continue;
        r0[r0Count] = pMemoryRanges[i];
        r0[r0Count].memory = mem->real[0];
        r0Count++;
    }
    if (r0Count == 0) return VK_SUCCESS;
    return dev->radv[0].vkInvalidateMappedMemoryRanges(dev->real[0], r0Count, r0);
}

VKAPI_ATTR void VKAPI_CALL cf_vkGetDeviceMemoryCommitment(
    VkDevice device, VkDeviceMemory memory, VkDeviceSize* pCommittedMemoryInBytes) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    auto* mem = reinterpret_cast<CfDeviceMemory*>(memory);
    dev->radv[0].vkGetDeviceMemoryCommitment(dev->real[0], mem->real[0], pCommittedMemoryInBytes);
}

void cf_sync_all_shadow_memories(CfDevice* dev) {
    std::lock_guard<std::mutex> lock(dev->shadowMemMutex);
    if (dev->shadowMemories.empty()) return;
    for (auto* mem : dev->shadowMemories) {
        if (mem->mappedPtr0 && mem->mappedPtr1) {
            mirror_shadow_mem(mem, mem->mappedOffset, mem->mappedSize);
        }
    }
}
