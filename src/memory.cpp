#include "cf_internal.h"
#include "cf_unwrap_gen.h"
#include <sys/mman.h>
#include <unistd.h>
#include <algorithm>

// =============================================================================
// Zero-Serialization Dual-GPU Memory Manager!
// - HOST_VISIBLE allocations -> shared page-aligned RAM imported independently
//   onto GPU0 and GPU1 via VK_EXT_external_memory_host (AMDGPU_GEM_USERPTR)!
//   Why NOT PRIME DMA-BUF? Because RADV adds PRIME DMA-BUFs to global_bo_list
//   and amdgpu attaches an implicit dma_resv fence across both GPUs, serializing
//   all rendering to 1x! USERPTR creates two completely independent kernel BOs
//   backed by the exact same physical RAM pages -> ZERO CPU copy AND ZERO
//   kernel dma_resv serialization!
// - Fallback: dual local allocation + CPU shadow memcpy if userptr import isn't
//   compatible with a dedicated allocation.
// - DEVICE_LOCAL (non-host-visible) -> independent 3 GiB VRAM per D500!
// =============================================================================

static bool is_host_visible_type(const VkPhysicalDeviceMemoryProperties& mp, uint32_t idx) {
    if (idx >= mp.memoryTypeCount) return false;
    return (mp.memoryTypes[idx].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
}

static bool has_dedicated_alloc(const void* pNext) {
    auto* cur = reinterpret_cast<const VkBaseInStructure*>(pNext);
    while (cur) {
        if (cur->sType == VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO) return true;
        cur = cur->pNext;
    }
    return false;
}

static size_t align_page(VkDeviceSize sz) {
    size_t ps = (size_t)sysconf(_SC_PAGESIZE);
    if (ps < 4096) ps = 4096;
    return (size_t)((sz + ps - 1) & ~(VkDeviceSize)(ps - 1));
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

    // Fast path for HOST_VISIBLE memory: shared userptr RAM imported on BOTH GPUs
    // with zero memcpy AND zero amdgpu dma_resv coupling!
    if (mem->isHostVisible && dev->physDev->hasPeer &&
        cf_get_config().mode != CfMode::SINGLE &&
        !has_dedicated_alloc(pAllocateInfo->pNext) &&
        dev->radv[0].vkGetMemoryHostPointerPropertiesEXT &&
        dev->radv[1].vkGetMemoryHostPointerPropertiesEXT) {

        size_t alignedSz = align_page(pAllocateInfo->allocationSize);
        void* hostPtr = mmap(nullptr, alignedSz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (hostPtr != MAP_FAILED) {
            bool ok = true;
            VkDeviceMemory tmpMem[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
            uint32_t tmpType[2] = {0, 0};

            for (int g = 0; g < 2; ++g) {
                const auto& mp = (g == 0) ? mp0 : mp1;
                VkMemoryHostPointerPropertiesEXT hp{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
                if (dev->radv[g].vkGetMemoryHostPointerPropertiesEXT(
                        dev->real[g], VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, hostPtr, &hp) != VK_SUCCESS) {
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
                imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
                imp.pHostPointer = hostPtr;
                imp.pNext = unwrapped->pNext;

                VkMemoryAllocateInfo mai = *unwrapped;
                mai.pNext = &imp;
                mai.allocationSize = alignedSz;
                mai.memoryTypeIndex = mtype;

                if (dev->radv[g].vkAllocateMemory(dev->real[g], &mai, pAllocator, &tmpMem[g]) != VK_SUCCESS) {
                    ok = false; break;
                }
                tmpType[g] = mtype;
            }

            if (ok) {
                mem->real[0] = tmpMem[0];
                mem->real[1] = tmpMem[1];
                mem->realMemTypeIndex[0] = tmpType[0];
                mem->realMemTypeIndex[1] = tmpType[1];
                mem->hostAllocPtr = hostPtr;
                mem->hostAllocSize = alignedSz;
                mem->isUserptrShared = true;
                *pMemory = reinterpret_cast<VkDeviceMemory>(mem);
                CF_LOG("Alloc HOST_VISIBLE userptr shared size=%llu (aligned=%zu t0=%u t1=%u)",
                       (unsigned long long)mem->size, alignedSz, tmpType[0], tmpType[1]);
                return VK_SUCCESS;
            }
            for (int g = 0; g < 2; ++g) {
                if (tmpMem[g]) dev->radv[g].vkFreeMemory(dev->real[g], tmpMem[g], pAllocator);
            }
            munmap(hostPtr, alignedSz);
        }
    }

    // Standard path: DEVICE_LOCAL independent dual-VRAM allocation, OR shadow-synced fallback for HOST_VISIBLE!
    for (int g = 0; g < 2; ++g) {
        const VkMemoryAllocateInfo* unwrapped = cf_unwrap_VkMemoryAllocateInfo(arena, pAllocateInfo, g);
        VkResult r = dev->radv[g].vkAllocateMemory(dev->real[g], unwrapped, pAllocator, &mem->real[g]);
        if (r != VK_SUCCESS) {
            if (g == 1) dev->radv[0].vkFreeMemory(dev->real[0], mem->real[0], pAllocator);
            delete mem;
            return r;
        }
        mem->realMemTypeIndex[g] = unwrapped->memoryTypeIndex;
    }

    if (mem->isHostVisible && !mem->isUserptrShared && cf_get_config().mode != CfMode::SINGLE) {
        mem->isShadowSynced = true;
        std::lock_guard<std::mutex> lock(dev->shadowMemMutex);
        dev->shadowMemories.push_back(mem);
        CF_LOG("Alloc HOST_VISIBLE shadow-sync fallback size=%llu (type=%u)",
               (unsigned long long)mem->size, mem->appMemTypeIndex);
    }

    *pMemory = reinterpret_cast<VkDeviceMemory>(mem);
    return VK_SUCCESS;
}

void cf_defer_destroy(CfDevice* dev, std::function<void()> fn) {
    uint64_t retire = dev->frameCounter.load(std::memory_order_relaxed) + 4;
    std::lock_guard<std::mutex> lock(dev->deferMutex);
    dev->deferredDestroys.push_back({retire, std::move(fn)});
}

void cf_flush_deferred_destroys(CfDevice* dev, bool flushAll) {
    std::vector<std::function<void()>> toRun;
    {
        std::lock_guard<std::mutex> lock(dev->deferMutex);
        if (dev->deferredDestroys.empty()) return;
        uint64_t cur = dev->frameCounter.load(std::memory_order_relaxed);
        auto it = dev->deferredDestroys.begin();
        while (it != dev->deferredDestroys.end()) {
            if (flushAll || cur >= it->retireFrame) {
                toRun.push_back(std::move(it->fn));
                it = dev->deferredDestroys.erase(it);
            } else {
                ++it;
            }
        }
    }
    for (auto& fn : toRun) fn();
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
    // CRITICAL AFR SAFETY: In single-GPU FIFO queues, waiting on Frame N guarantees Frame N-1 finished.
    // In dual-GPU AFR, the other GPU may still be finishing Frame N-1 when the engine frees VRAM/userptr!
    // Drain BOTH GPUs and flush deferred object destructions before freeing memory or unmapping userptr!
    if (cf_get_config().mode != CfMode::SINGLE && dev->physDev->hasPeer) {
        dev->radv[0].vkDeviceWaitIdle(dev->real[0]);
        dev->radv[1].vkDeviceWaitIdle(dev->real[1]);
    }
    cf_flush_deferred_destroys(dev, true);
    if (mem->mappedPtr1) {
        dev->radv[1].vkUnmapMemory(dev->real[1], mem->real[1]);
        mem->mappedPtr1 = nullptr;
    }
    for (int g = 0; g < 2; ++g) {
        if (mem->real[g]) dev->radv[g].vkFreeMemory(dev->real[g], mem->real[g], pAllocator);
    }
    if (mem->hostAllocPtr) {
        munmap(mem->hostAllocPtr, mem->hostAllocSize);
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
    mem->mappedPtr0 = *ppData;
    mem->mappedOffset = offset;
    mem->mappedSize = (size == VK_WHOLE_SIZE) ? (mem->size - offset) : size;
    if (mem->isShadowSynced) {
        dev->radv[1].vkMapMemory(dev->real[1], mem->real[1], offset, size, flags, &mem->mappedPtr1);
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
        mirror_shadow_mem(mem, mem->mappedOffset, mem->mappedSize);
        if (mem->mappedPtr1) {
            dev->radv[1].vkUnmapMemory(dev->real[1], mem->real[1]);
            mem->mappedPtr1 = nullptr;
        }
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
        if (mem->isUserptrShared) continue; // Coherent CPU RAM already visible to both GPUs!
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
    for (auto* mem : dev->shadowMemories) {
        if (mem->mappedPtr0 && mem->mappedPtr1) {
            mirror_shadow_mem(mem, mem->mappedOffset, mem->mappedSize);
        }
    }
}
