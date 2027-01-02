#include "cf_internal.h"
#include <sys/mman.h>
#include <unistd.h>
#include <algorithm>
#include <cmath>
#include <thread>

// --- CPU-side per-frame cost probes (diagnostic only) -----------------------
// Frame time exceeds the GPU-executed render+copy windows by several ms. These
// separate "the ICD is doing CPU/syscall work" from "the frames are idle", which
// the GPU timestamps alone cannot distinguish.
static std::atomic<int64_t> g_cpuAcquireNs{0};
static std::atomic<int64_t> g_cpuPresentNs{0};
static std::atomic<uint64_t> g_cpuFrameCount{0};

struct CfScopedTimer {
    std::atomic<int64_t>* slot;
    std::chrono::steady_clock::time_point t0;
    explicit CfScopedTimer(std::atomic<int64_t>* s)
        : slot(s), t0(std::chrono::steady_clock::now()) {}
    ~CfScopedTimer() {
        slot->fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() - t0).count(),
                        std::memory_order_relaxed);
    }
};


// =============================================================================
// CrossFire-VK v2.3 Dual-GPU Swapchain, Hardware Async SDMA & Pacing Engine
// - GPU0 (06:00.0): Owns the real WSI VkSwapchainKHR & presents every frame in order.
// - GPU1 (02:00.0): Renders odd frames (AFR) or bottom band [splitY..H) (SFR) into
//   pure local GDDR5 VRAM (`peerSwapImage1`), avoiding coherent-snooped PCIe CB/CMASK
//   traffic on GCN 1.0 Tahiti.
// - Hardware Async SDMA (`src/sdma.cpp`, default on GFX6 `si_dma` v1.x):
//     1. GPU1 `GFX` detiles locally in 240 GB/s VRAM (`peerSwapImage1 -> sdmaVram1`,
//        ~0.16 ms AFR / ~0.09 ms SFR) and immediately frees all 24 CUs.
//     2. GPU1 `si_dma` streams `sdmaVram1 -> xferHostPtr` at ~9.94 GB/s (~0.83 ms
//        full / ~0.43 ms half) and GPU0 `si_dma` streams `xferHostPtr -> sdmaVram0`
//        at ~8.47 GB/s (~0.98 ms full / ~0.48 ms half) via `SYNC_FD`/`drm_syncobj`.
//     3. GPU0 `GFX` retiles locally (`sdmaVram0 -> realSwapImage0`, ~0.16 ms AFR /
//        ~0.11 ms SFR) and queues WSI presentation, paced by the CPU-budget-aware
//        half-period AFR pacer (`D500_CF_PACE=1`) or balanced by the binary-search
//        band-subdividing SFR load balancer (`D500_CF_SFR_DYNAMIC=1`).
// - Automatic fallback to pure-Vulkan `xferBuf` copies when `D500_CF_SDMA=0` or on
//   non-GFX6 DMA IP, and optional direct-userptr peer images on non-Tahiti GPUs.
// =============================================================================

static uint32_t format_bpp(VkFormat fmt) {
    switch (fmt) {
        case VK_FORMAT_R5G6B5_UNORM_PACK16:
        case VK_FORMAT_B5G6R5_UNORM_PACK16:
            return 2;
        case VK_FORMAT_R16G16B16A16_SFLOAT:
        case VK_FORMAT_R16G16B16A16_UNORM:
            return 8;
        case VK_FORMAT_R32G32B32A32_SFLOAT:
            return 16;
        default:
            return 4;
    }
}

static size_t align_up(size_t sz, size_t a) {
    return (sz + a - 1) & ~(a - 1);
}

static size_t align_page_sz(size_t sz) {
    size_t ps = (size_t)sysconf(_SC_PAGESIZE);
    if (ps < 4096) ps = 4096;
    return align_up(sz, ps);
}

// Allocate isolated private page-aligned MADV_DONTFORK mmap VMA (NEVER glibc posix_memalign/heap;
// optional 2MB THP alignment only when swapchain_thp is explicitly enabled on non-Tahiti GPUs).
static bool alloc_thp_host_ram(size_t minBytes, void*& outPtr, size_t& outBytes, bool& outIsMalloc) {
    constexpr size_t TWO_MB = 2 * 1024 * 1024;
    outIsMalloc = false;
    if (cf_get_config().swapchain_thp && minBytes >= TWO_MB / 2) {
        size_t sz = align_up(minBytes, TWO_MB);
        void* raw = mmap(nullptr, sz + TWO_MB, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (raw != MAP_FAILED) {
            uintptr_t addr = reinterpret_cast<uintptr_t>(raw);
            uintptr_t aligned = (addr + TWO_MB - 1) & ~(TWO_MB - 1);
            if (aligned > addr) munmap(raw, aligned - addr);
            size_t tail = (addr + sz + TWO_MB) - (aligned + sz);
            if (tail > 0) munmap(reinterpret_cast<void*>(aligned + sz), tail);
            void* ptr = reinterpret_cast<void*>(aligned);
            madvise(ptr, sz, MADV_DONTFORK);
            madvise(ptr, sz, MADV_HUGEPAGE);
            std::memset(ptr, 0, sz);
            outPtr = ptr;
            outBytes = sz;
            return true;
        }
    }
    size_t sz = align_page_sz(std::max<size_t>(minBytes, 4096));
    void* ptr = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (ptr == MAP_FAILED) {
        outPtr = nullptr;
        outBytes = 0;
        return false;
    }
    madvise(ptr, sz, MADV_DONTFORK);
    std::memset(ptr, 0, sz);
    outPtr = ptr;
    outBytes = sz;
    return true;
}

static void free_thp_host_ram(void* ptr, size_t bytes, bool /*isMalloc*/) {
    if (!ptr) return;
    munmap(ptr, bytes);
}

static VkResult record_slot_release_cb1(CfDevice* dev, CfSwapchain* sc, CfSwapchainSlot& slot,
                                        uint32_t slotIdx, uint32_t splitY) {
    const bool isSfr = (dev->mode == CfMode::SFR);
    const uint32_t W = sc->extent.width;
    const uint32_t H = sc->extent.height;
    const uint32_t yOff = isSfr ? std::min(splitY, H - 1) : 0;
    const uint32_t copyH = isSfr ? (H - yOff) : H;

    VkResult r = dev->radv[1].vkResetCommandBuffer(slot.releaseCb1, 0);
    if (r != VK_SUCCESS) return r;
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    r = dev->radv[1].vkBeginCommandBuffer(slot.releaseCb1, &bi);
    if (r != VK_SUCCESS) return r;

    const bool tsRelease = ((isSfr || cf_get_config().stats) && sc->sfrQueryPool[1] != VK_NULL_HANDLE);
    if (tsRelease) {
        dev->radv[1].vkCmdResetQueryPool(slot.releaseCb1, sc->sfrQueryPool[1], slotIdx * 4 + 2, 2);
        dev->radv[1].vkCmdWriteTimestamp(slot.releaseCb1, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                         sc->sfrQueryPool[1], slotIdx * 4 + 2);
    }

    if (slot.directUserptrImage) {
        VkImageMemoryBarrier flush1{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        flush1.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        flush1.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        flush1.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        flush1.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        flush1.image = slot.peerSwapImage1;
        flush1.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        dev->radv[1].vkCmdPipelineBarrier(slot.releaseCb1, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                          VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                          0, 0, nullptr, 0, nullptr, 1, &flush1);
    } else {
        // Detile peerSwapImage1 -> xferBuf[1] (0.16ms AFR / 0.10ms SFR in local GDDR5 VRAM when SDMA is active!)
        // In SFR mode, copy ONLY GPU1's bottom band [yOff .. H) into bufferOffset = 0 (page-aligned!).
        VkImageMemoryBarrier b1{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b1.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        b1.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        b1.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        b1.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        b1.image = slot.peerSwapImage1;
        b1.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        dev->radv[1].vkCmdPipelineBarrier(slot.releaseCb1, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                          VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b1);

        VkBufferImageCopy bic{};
        bic.bufferOffset = 0;
        bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        bic.imageOffset = {0, (int32_t)yOff, 0};
        bic.imageExtent = {W, copyH, 1};
        dev->radv[1].vkCmdCopyImageToBuffer(slot.releaseCb1, slot.peerSwapImage1,
                                            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, slot.xferBuf[1], 1, &bic);

        b1.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        b1.dstAccessMask = 0;
        b1.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        b1.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        VkBufferMemoryBarrier bb1{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
        bb1.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        bb1.dstAccessMask = slot.sdma.active ? VK_ACCESS_MEMORY_READ_BIT : VK_ACCESS_HOST_READ_BIT;
        bb1.buffer = slot.xferBuf[1];
        bb1.offset = 0;
        bb1.size = VK_WHOLE_SIZE;
        dev->radv[1].vkCmdPipelineBarrier(
            slot.releaseCb1, VK_PIPELINE_STAGE_TRANSFER_BIT,
            slot.sdma.active ? VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT
                             : (VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT),
            0, 0, nullptr, 1, &bb1, 1, &b1);
    }

    if (tsRelease) {
        dev->radv[1].vkCmdWriteTimestamp(slot.releaseCb1, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                         sc->sfrQueryPool[1], slotIdx * 4 + 3);
    }
    r = dev->radv[1].vkEndCommandBuffer(slot.releaseCb1);
    if (r == VK_SUCCESS) slot.recordedReleaseSplitY = yOff;
    return r;
}

static VkResult record_slot_copy_cb0(CfDevice* dev, CfSwapchain* sc, CfSwapchainSlot& slot, uint32_t slotIdx, uint32_t splitY) {
    const bool isSfr = (dev->mode == CfMode::SFR);
    const uint32_t W = sc->extent.width;
    const uint32_t H = sc->extent.height;
    const uint32_t yOff = isSfr ? std::min(splitY, H - 1) : 0;
    const uint32_t copyH = isSfr ? (H - yOff) : H;

    VkResult r = dev->radv[0].vkResetCommandBuffer(slot.copyCb0, 0);
    if (r != VK_SUCCESS) return r;
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    r = dev->radv[0].vkBeginCommandBuffer(slot.copyCb0, &bi);
    if (r != VK_SUCCESS) return r;

    bool tsCopy = ((isSfr || cf_get_config().stats) && sc->sfrQueryPool[0] != VK_NULL_HANDLE);
    if (tsCopy) {
        dev->radv[0].vkCmdResetQueryPool(slot.copyCb0, sc->sfrQueryPool[0], slotIdx * 4 + 2, 2);
        dev->radv[0].vkCmdWriteTimestamp(slot.copyCb0, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                         sc->sfrQueryPool[0], slotIdx * 4 + 2);
    }

    if (slot.directUserptrImage) {
        // Direct OPTIMAL userptr 1-copy: GPU0 reads OPTIMAL tiles from shared 2MB THP RAM @ 8.5 GB/s!
        VkImageMemoryBarrier b0[2] = {};
        b0[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b0[0].srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
        b0[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        b0[0].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        b0[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        b0[0].image = slot.peerSwapImage0;
        b0[0].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

        b0[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b0[1].srcAccessMask = isSfr ? VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT : 0;
        b0[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b0[1].oldLayout = isSfr ? VK_IMAGE_LAYOUT_PRESENT_SRC_KHR : VK_IMAGE_LAYOUT_UNDEFINED;
        b0[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b0[1].image = slot.realSwapImage0;
        b0[1].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

        dev->radv[0].vkCmdPipelineBarrier(
            slot.copyCb0,
            isSfr ? (VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT)
                  : VK_PIPELINE_STAGE_HOST_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, b0);

        VkImageCopy ic{};
        ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        ic.srcOffset = {0, (int32_t)yOff, 0};
        ic.dstOffset = {0, (int32_t)yOff, 0};
        ic.extent = {W, copyH, 1};
        dev->radv[0].vkCmdCopyImage(slot.copyCb0,
            slot.peerSwapImage0, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            slot.realSwapImage0, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ic);

        b0[0].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        b0[0].dstAccessMask = 0;
        b0[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        b0[0].newLayout = VK_IMAGE_LAYOUT_GENERAL;

        b0[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b0[1].dstAccessMask = 0;
        b0[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b0[1].newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;

        dev->radv[0].vkCmdPipelineBarrier(
            slot.copyCb0, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 2, b0);
    } else {
        // Fallback 2-copy path: linear userptr xferBuf[0] -> realSwapImage0
        VkImageMemoryBarrier b0{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b0.srcAccessMask = isSfr ? VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT : 0;
        b0.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b0.oldLayout = isSfr ? VK_IMAGE_LAYOUT_PRESENT_SRC_KHR : VK_IMAGE_LAYOUT_UNDEFINED;
        b0.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b0.image = slot.realSwapImage0;
        b0.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        dev->radv[0].vkCmdPipelineBarrier(slot.copyCb0,
            isSfr ? VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b0);

        VkBufferImageCopy bic{};
        bic.bufferOffset = 0; // Matches releaseCb1 & page-aligned SDMA offset 0!
        bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        bic.imageOffset = {0, (int32_t)yOff, 0};
        bic.imageExtent = {W, copyH, 1};
        dev->radv[0].vkCmdCopyBufferToImage(slot.copyCb0, slot.xferBuf[0], slot.realSwapImage0,
                                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);

        b0.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b0.dstAccessMask = 0;
        b0.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b0.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        dev->radv[0].vkCmdPipelineBarrier(slot.copyCb0, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                          VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 1, &b0);
    }

    if (tsCopy) {
        dev->radv[0].vkCmdWriteTimestamp(slot.copyCb0, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                         sc->sfrQueryPool[0], slotIdx * 4 + 3);
    }

    r = dev->radv[0].vkEndCommandBuffer(slot.copyCb0);
    if (r == VK_SUCCESS) slot.recordedCopySplitY = yOff;
    return r;
}

static bool try_create_direct_optimal_peer(CfDevice* dev, CfSwapchain* sc, CfSwapchainSlot& slot,
                                           const VkSwapchainCreateInfoKHR* swCi) {
    const auto& cfg = cf_get_config();
    if (!cfg.direct_peer_image) return false;
    // CRITICAL HARDWARE GUARD (GCN 1.0 Tahiti 0x6780..0x679f + Xeon E5 v2 IIO):
    // Tahiti's CB Color Block ROPs + CMASK metadata issuing random sub-cacheline RMWs into
    // coherent-snooped PCIe system RAM (MTYPE=CC) hits PCIe Completion Timeouts -> SMC MSSD=-2 reset!
    // Always keep Tahiti peer rendering in local 240 GB/s GDDR5 VRAM unless explicitly forced for lab probes.
    uint32_t devId = dev->physDev->props[0].deviceID;
    if (dev->physDev->props[0].vendorID == 0x1002 && devId >= 0x6780 && devId <= 0x679f) {
        const char* forceTahiti = std::getenv("D500_CF_FORCE_TAHITI_DIRECT_PEER");
        if (!forceTahiti || cf_parse_int(forceTahiti) == 0) return false;
    }
    // Direct OPTIMAL layout sharing requires identical GPU vendor & device IDs (e.g. dual FirePro D500)
    if (dev->physDev->props[0].vendorID != dev->physDev->props[1].vendorID ||
        dev->physDev->props[0].deviceID != dev->physDev->props[1].deviceID) {
        return false;
    }
    if (!dev->radv[0].vkGetMemoryHostPointerPropertiesEXT ||
        !dev->radv[1].vkGetMemoryHostPointerPropertiesEXT) {
        return false;
    }

    const uint32_t W = sc->extent.width;
    const uint32_t H = sc->extent.height;

    VkExternalMemoryImageCreateInfo extI{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO};
    extI.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;

    VkImageFormatListCreateInfo fmtList{};
    if (swCi) {
        for (auto* p = reinterpret_cast<const VkBaseInStructure*>(swCi->pNext); p; p = p->pNext) {
            if (p->sType == VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO) {
                fmtList = *reinterpret_cast<const VkImageFormatListCreateInfo*>(p);
                fmtList.pNext = nullptr;
                extI.pNext = &fmtList;
                break;
            }
        }
    }

    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, &extI};
    if (swCi && (swCi->flags & VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR)) {
        ici.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
    }
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = sc->format;
    ici.extent = {W, H, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = sc->usage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VkImage img[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkDeviceMemory mem[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkMemoryRequirements mr[2]{};

    auto cleanup = [&]() {
        for (int g = 0; g < 2; ++g) {
            if (img[g]) dev->radv[g].vkDestroyImage(dev->real[g], img[g], nullptr);
            if (mem[g]) dev->radv[g].vkFreeMemory(dev->real[g], mem[g], nullptr);
        }
        if (slot.xferHostPtr) {
            free_thp_host_ram(slot.xferHostPtr, slot.xferHostBytes, slot.xferHostIsMalloc);
            slot.xferHostPtr = nullptr;
            slot.xferHostBytes = 0;
        }
    };

    for (int g = 0; g < 2; ++g) {
        if (dev->radv[g].vkCreateImage(dev->real[g], &ici, nullptr, &img[g]) != VK_SUCCESS) {
            cleanup(); return false;
        }
        dev->radv[g].vkGetImageMemoryRequirements(dev->real[g], img[g], &mr[g]);
    }
    // Verify both identical GPUs computed identical OPTIMAL surface size & alignment
    if (mr[0].size != mr[1].size || mr[0].alignment != mr[1].alignment) {
        cleanup(); return false;
    }

    size_t reqSz = std::max<size_t>((size_t)mr[0].size, 4096);
    if (!alloc_thp_host_ram(reqSz, slot.xferHostPtr, slot.xferHostBytes, slot.xferHostIsMalloc)) {
        cleanup(); return false;
    }

    for (int g = 0; g < 2; ++g) {
        VkMemoryHostPointerPropertiesEXT hp{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
        if (dev->radv[g].vkGetMemoryHostPointerPropertiesEXT(
                dev->real[g], VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, slot.xferHostPtr, &hp) != VK_SUCCESS) {
            cleanup(); return false;
        }
        uint32_t bits = mr[g].memoryTypeBits & hp.memoryTypeBits;
        uint32_t mt = cf_find_mem_type(dev->physDev->memProps[g], bits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mt == UINT32_MAX) mt = cf_find_mem_type(dev->physDev->memProps[g], bits, 0);
        if (mt == UINT32_MAX) { cleanup(); return false; }

        VkImportMemoryHostPointerInfoEXT imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
        imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        imp.pHostPointer = slot.xferHostPtr;
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &imp};
        mai.allocationSize = slot.xferHostBytes;
        mai.memoryTypeIndex = mt;
        if (dev->radv[g].vkAllocateMemory(dev->real[g], &mai, nullptr, &mem[g]) != VK_SUCCESS) {
            cleanup(); return false;
        }
        if (dev->radv[g].vkBindImageMemory(dev->real[g], img[g], mem[g], 0) != VK_SUCCESS) {
            cleanup(); return false;
        }
    }

    slot.peerSwapImage0 = img[0];
    slot.peerSwapMem0   = mem[0];
    slot.peerSwapImage1 = img[1];
    slot.peerSwapMem1   = mem[1];
    slot.directUserptrImage = true;
    return true;
}


// Cross-GPU staging buffer backed by a dma-buf. GPU1 exports it, GPU0 imports
// it, so both see the same memory - but unlike an imported host pointer it is a
// real amdgpu BO with normal (uncached) GPU mapping, which is what restores
// write-combining on the frame readback.
static bool cf_create_dmabuf_staging(CfDevice* dev, CfSwapchainSlot& slot, size_t bytes) {
    if (!dev->radv[1].vkGetMemoryFdKHR || !dev->radv[0].vkGetMemoryFdKHR) return false;
    for (int g = 0; g < 2; ++g) {
        VkExternalMemoryBufferCreateInfo extB{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
        extB.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &extB};
        bci.size = bytes;
        bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if (dev->radv[g].vkCreateBuffer(dev->real[g], &bci, nullptr, &slot.xferBuf[g]) != VK_SUCCESS)
            return false;
    }
    VkMemoryRequirements mr1{};
    dev->radv[1].vkGetBufferMemoryRequirements(dev->real[1], slot.xferBuf[1], &mr1);
    VkExportMemoryAllocateInfo ex{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
    ex.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    VkMemoryAllocateInfo am1{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &ex};
    am1.allocationSize = mr1.size;
    am1.memoryTypeIndex = cf_find_mem_type(dev->physDev->memProps[1], mr1.memoryTypeBits, 0,
                                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (am1.memoryTypeIndex == UINT32_MAX) return false;
    if (dev->radv[1].vkAllocateMemory(dev->real[1], &am1, nullptr, &slot.xferMem[1]) != VK_SUCCESS) return false;
    if (dev->radv[1].vkBindBufferMemory(dev->real[1], slot.xferBuf[1], slot.xferMem[1], 0) != VK_SUCCESS) return false;

    VkMemoryGetFdInfoKHR gf{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
    gf.memory = slot.xferMem[1];
    gf.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    int fd = -1;
    if (dev->radv[1].vkGetMemoryFdKHR(dev->real[1], &gf, &fd) != VK_SUCCESS || fd < 0) return false;

    VkMemoryRequirements mr0{};
    dev->radv[0].vkGetBufferMemoryRequirements(dev->real[0], slot.xferBuf[0], &mr0);
    VkImportMemoryFdInfoKHR imf{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR};
    imf.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    imf.fd = fd;
    VkMemoryAllocateInfo am0{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &imf};
    am0.allocationSize = mr0.size;
    am0.memoryTypeIndex = cf_find_mem_type(dev->physDev->memProps[0], mr0.memoryTypeBits, 0,
                                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    bool ok = (am0.memoryTypeIndex != UINT32_MAX) &&
              dev->radv[0].vkAllocateMemory(dev->real[0], &am0, nullptr, &slot.xferMem[0]) == VK_SUCCESS &&
              dev->radv[0].vkBindBufferMemory(dev->real[0], slot.xferBuf[0], slot.xferMem[0], 0) == VK_SUCCESS;
    close(fd);
    if (!ok) return false;
    slot.xferHostBytes = bytes;
    if (cf_get_config().stats) CF_INFO("staging buffer: dma-buf (%zu bytes)", bytes);
    return true;
}

static VkResult create_peer_slot_resources(CfDevice* dev, CfSwapchain* sc, CfSwapchainSlot& slot, uint32_t idx,
                                       const VkSwapchainCreateInfoKHR* swCi) {
    const uint32_t W = sc->extent.width;
    const uint32_t H = sc->extent.height;
    const uint32_t bpp = format_bpp(sc->format);

    VkResult r;
    // 1. Optional direct-to-userptr OPTIMAL peer image (disabled on Tahiti 0x6780..0x679f)
    if (!try_create_direct_optimal_peer(dev, sc, slot, swCi)) {
        // Default Tahiti-safe path: pure GDDR5 VRAM render target on GPU1 + isolated MADV_DONTFORK
        // host staging VMA driven by Hardware Async SDMA (`cf_sdma_init_slot`) or pure-Vulkan fallback
        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        if (swCi && (swCi->flags & VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR)) {
            ici.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
        }
        VkImageFormatListCreateInfo fmtList{};
        if (swCi) {
            for (auto* p = reinterpret_cast<const VkBaseInStructure*>(swCi->pNext); p; p = p->pNext) {
                if (p->sType == VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO) {
                    fmtList = *reinterpret_cast<const VkImageFormatListCreateInfo*>(p);
                    fmtList.pNext = nullptr;
                    ici.pNext = &fmtList;
                    break;
                }
            }
        }
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = sc->format;
        ici.extent = {W, H, 1};
        ici.mipLevels = 1;
        ici.arrayLayers = 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = sc->usage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

        r = dev->radv[1].vkCreateImage(dev->real[1], &ici, nullptr, &slot.peerSwapImage1);
        if (r != VK_SUCCESS) return r;

        VkMemoryRequirements mr1{};
        dev->radv[1].vkGetImageMemoryRequirements(dev->real[1], slot.peerSwapImage1, &mr1);
        VkMemoryAllocateInfo mai1{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai1.allocationSize = mr1.size;
        mai1.memoryTypeIndex = cf_find_mem_type(dev->physDev->memProps[1], mr1.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mai1.memoryTypeIndex == UINT32_MAX) return VK_ERROR_OUT_OF_DEVICE_MEMORY;
        r = dev->radv[1].vkAllocateMemory(dev->real[1], &mai1, nullptr, &slot.peerSwapMem1);
        if (r != VK_SUCCESS) return r;
        r = dev->radv[1].vkBindImageMemory(dev->real[1], slot.peerSwapImage1, slot.peerSwapMem1, 0);
        if (r != VK_SUCCESS) return r;

        size_t rawBytes = (size_t)W * H * bpp;
        const bool sdmaOk = cf_sdma_init_slot(dev, slot, rawBytes);
        const bool dmabufOk = !sdmaOk && cf_get_config().xfer_dmabuf && cf_create_dmabuf_staging(dev, slot, rawBytes);
        if (!sdmaOk && !dmabufOk &&
            !alloc_thp_host_ram(rawBytes, slot.xferHostPtr, slot.xferHostBytes, slot.xferHostIsMalloc))
            return VK_ERROR_OUT_OF_HOST_MEMORY;

        for (int g = 0; g < 2 && !sdmaOk && !dmabufOk; ++g) {
            VkExternalMemoryBufferCreateInfo extB{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
            extB.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
            VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &extB};
            bci.size = slot.xferHostBytes;
            bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            r = dev->radv[g].vkCreateBuffer(dev->real[g], &bci, nullptr, &slot.xferBuf[g]);
            if (r != VK_SUCCESS) return r;

            VkMemoryRequirements bmr{};
            dev->radv[g].vkGetBufferMemoryRequirements(dev->real[g], slot.xferBuf[g], &bmr);
            VkMemoryHostPointerPropertiesEXT hp{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
            r = dev->radv[g].vkGetMemoryHostPointerPropertiesEXT(
                    dev->real[g], VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, slot.xferHostPtr, &hp);
            if (r != VK_SUCCESS) return r;

            uint32_t bits = bmr.memoryTypeBits & hp.memoryTypeBits;
            uint32_t mt = UINT32_MAX;
            if (cf_get_config().xfer_uncached) {
                // Write-combined first: GPU1 streams a full frame into this buffer
                // over PCIe and the CPU never reads it, so cached memory is pure
                // overhead (every DMA write needs CPU cache maintenance).
                mt = cf_find_mem_type(dev->physDev->memProps[g], bits,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
            }
            if (mt == UINT32_MAX)
                mt = cf_find_mem_type(dev->physDev->memProps[g], bits,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            if (mt == UINT32_MAX) mt = cf_find_mem_type(dev->physDev->memProps[g], bits, 0);
            if (mt == UINT32_MAX) return VK_ERROR_OUT_OF_DEVICE_MEMORY;
            if (cf_get_config().stats) {
                static std::atomic<uint32_t> once{0};
                if (once.fetch_add(1, std::memory_order_relaxed) < 2) {
                    const auto& mtp = dev->physDev->memProps[g].memoryTypes[mt];
                    CF_INFO("xfer buffer GPU%d: memoryType %u flags=0x%x%s", g, mt,
                            (unsigned)mtp.propertyFlags,
                            (mtp.propertyFlags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) ? " (CACHED)" : " (uncached/WC)");
                }
            }

            VkImportMemoryHostPointerInfoEXT imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
            imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
            imp.pHostPointer = slot.xferHostPtr;
            VkMemoryAllocateInfo bmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &imp};
            bmai.allocationSize = slot.xferHostBytes;
            bmai.memoryTypeIndex = mt;
            r = dev->radv[g].vkAllocateMemory(dev->real[g], &bmai, nullptr, &slot.xferMem[g]);
            if (r != VK_SUCCESS) return r;
            r = dev->radv[g].vkBindBufferMemory(dev->real[g], slot.xferBuf[g], slot.xferMem[g], 0);
            if (r != VK_SUCCESS) return r;
        }
    }

    // 2. Sync primitives for this slot
    VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    r = dev->radv[0].vkCreateSemaphore(dev->real[0], &sci, nullptr, &slot.wsiAcquireSem0);
    if (r != VK_SUCCESS) return r;

    // handoffSem0 is the IMPORT TARGET of cf_transfer_signal(q, 1, handoffSem1,
    // handoffSem0), so it must be created with the SYNC_FD handle type as well.
    // Importing into a semaphore that lacks it fails with
    // VK_ERROR_INVALID_EXTERNAL_HANDLE (-1000072003), which is already observed
    // in this project's own logs and used to latch DEVICE_LOST immediately after
    // load-in, freezing the frame with no kernel-side trace.
    VkExportSemaphoreCreateInfo esci{VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO};
    esci.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
    VkSemaphoreCreateInfo sci1{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &esci};
    r = dev->radv[0].vkCreateSemaphore(dev->real[0], &sci1, nullptr, &slot.handoffSem0);
    if (r != VK_SUCCESS) return r;
    r = dev->radv[0].vkCreateSemaphore(dev->real[0], &sci, nullptr, &slot.copyDoneSem0);
    if (r != VK_SUCCESS) return r;

    // handoffSem1 is the export source on GPU1.
    r = dev->radv[1].vkCreateSemaphore(dev->real[1], &sci1, nullptr, &slot.handoffSem1);
    if (r != VK_SUCCESS) return r;

    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    r = dev->radv[0].vkCreateFence(dev->real[0], &fci, nullptr, &slot.copyDoneFence0);
    if (r != VK_SUCCESS) return r;

    // 3. Pre-record GPU1 releaseCb1 & GPU0 copyCb0!
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    cbai.commandPool = dev->internalPool[1];
    r = dev->radv[1].vkAllocateCommandBuffers(dev->real[1], &cbai, &slot.releaseCb1);
    if (r != VK_SUCCESS) return r;
    cbai.commandPool = dev->internalPool[0];
    r = dev->radv[0].vkAllocateCommandBuffers(dev->real[0], &cbai, &slot.copyCb0);
    if (r != VK_SUCCESS) return r;

    slot.frameSplitY = sc->sfrSplitY;
    if (dev->mode == CfMode::SFR && slot.sdma.active) {
        uint32_t yOff = std::min(sc->sfrSplitY, H - 1);
        cf_sdma_update_slot_bytes(dev, slot, (size_t)(H - yOff) * W * bpp);
    }
    r = record_slot_release_cb1(dev, sc, slot, idx, sc->sfrSplitY);
    if (r != VK_SUCCESS) return r;
    return record_slot_copy_cb0(dev, sc, slot, idx, sc->sfrSplitY);
}

static void update_sfr_dynamic_balance(CfDevice* dev, CfSwapchain* sc, uint32_t slotIdx) {
    const auto& cfg = cf_get_config();
    if (cfg.stats || cfg.debug) {
        static std::atomic<uint32_t> seen{0};
        if (seen.fetch_add(1, std::memory_order_relaxed) < 3)
            CF_INFO("SFR balancer entry: mode=%s dynamic=%d hasOneTimeCb=%d qp=%p/%p "
                    "slotIdx=%u writtenSize=%zu written=%d",
                    cf_mode_name(dev->mode), (int)cfg.sfr_dynamic, (int)sc->sfrHasOneTimeCb,
                    (void*)sc->sfrQueryPool[0], (void*)sc->sfrQueryPool[1], slotIdx,
                    sc->sfrQueryWritten.size(),
                    slotIdx < sc->sfrQueryWritten.size() ? (int)sc->sfrQueryWritten[slotIdx] : -1);
    }
    if (dev->mode != CfMode::SFR || !cfg.sfr_dynamic || !sc->sfrHasOneTimeCb) return;
    if (!sc->sfrQueryPool[0] || !sc->sfrQueryPool[1]) return;
    if (slotIdx >= sc->sfrQueryWritten.size() || !sc->sfrQueryWritten[slotIdx]) return;

    uint64_t q0[4] = {}, q1[4] = {};
    VkResult r0 = dev->radv[0].vkGetQueryPoolResults(
        dev->real[0], sc->sfrQueryPool[0], slotIdx * 4, 4, sizeof(q0), q0, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
    VkResult r1 = dev->radv[1].vkGetQueryPoolResults(
        dev->real[1], sc->sfrQueryPool[1], slotIdx * 4, 4, sizeof(q1), q1, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
    sc->sfrQueryWritten[slotIdx] = false;
    if (r0 != VK_SUCCESS || r1 != VK_SUCCESS) {
        if (cfg.stats || cfg.debug) {
            static std::atomic<uint32_t> nrdy{0};
            if (nrdy.fetch_add(1, std::memory_order_relaxed) < 3)
                CF_INFO("SFR balancer readback not ready: GPU0=%d GPU1=%d", (int)r0, (int)r1);
        }
        return;
    }
    if (q0[1] <= q0[0] || q1[1] <= q1[0]) {
        if (cfg.stats || cfg.debug) {
            static std::atomic<uint32_t> zero{0};
            if (zero.fetch_add(1, std::memory_order_relaxed) < 3)
                CF_INFO("SFR balancer timestamps unusable: q0=[%llu %llu %llu %llu] "
                        "q1=[%llu %llu %llu %llu] period0=%.4f period1=%.4f",
                        (unsigned long long)q0[0], (unsigned long long)q0[1],
                        (unsigned long long)q0[2], (unsigned long long)q0[3],
                        (unsigned long long)q1[0], (unsigned long long)q1[1],
                        (unsigned long long)q1[2], (unsigned long long)q1[3],
                        sc->timestampPeriodNs[0], sc->timestampPeriodNs[1]);
        }
        return;
    }

    double g0RenderMs  = (double)(q0[1] - q0[0]) * sc->timestampPeriodNs[0] * 1e-6;
    double g0CopyMs    = (q0[3] > q0[2]) ? ((double)(q0[3] - q0[2]) * sc->timestampPeriodNs[0] * 1e-6) : 0.0;
    double g1RenderMs  = (double)(q1[1] - q1[0]) * sc->timestampPeriodNs[1] * 1e-6;
    double g1ReleaseMs = (q1[3] > q1[2]) ? ((double)(q1[3] - q1[2]) * sc->timestampPeriodNs[1] * 1e-6) : 0.0;

    // With >=2 frames in flight, GPU1 does not execute copyCb0 so it naturally runs ahead of GPU0
    // by the async SDMA flight time; balancing total ring busy time on GPU0 (render + local VRAM retile)
    // against GPU1 (render + local VRAM detile) keeps both 3D engines at ~100% utilization!
    double g0EffectiveMs = g0RenderMs + g0CopyMs;
    double g1EffectiveMs = g1RenderMs + g1ReleaseMs;
    if ((g0EffectiveMs + g1EffectiveMs) <= 0.05 || g0EffectiveMs < 0.0 || g1EffectiveMs < 0.0 ||
        g0EffectiveMs > 500.0 || g1EffectiveMs > 500.0) {
        if (cfg.stats || cfg.debug) {
            static std::atomic<uint32_t> rng{0};
            if (rng.fetch_add(1, std::memory_order_relaxed) < 3)
                CF_INFO("SFR balancer out of range: g0 render=%.3f copy=%.3f | g1 render=%.3f rel=%.3f ms",
                        g0RenderMs, g0CopyMs, g1RenderMs, g1ReleaseMs);
        }
        return;
    }

    sc->emaGpu0Ms = (sc->emaGpu0Ms == 0.0) ? g0EffectiveMs : (0.75 * sc->emaGpu0Ms + 0.25 * g0EffectiveMs);
    sc->emaGpu1Ms = (sc->emaGpu1Ms == 0.0) ? g1EffectiveMs : (0.75 * sc->emaGpu1Ms + 0.25 * g1EffectiveMs);

    if (cfg.stats) {
        static std::atomic<uint32_t> dbgTick{0};
        if ((dbgTick.fetch_add(1, std::memory_order_relaxed) % 64) == 0)
            CF_INFO("STATS [%s] GPU0 render=%.2f copy=%.2f busy=%.2f ms | GPU1 render=%.2f rel=%.2f busy=%.2f ms | splitY=%u/%u",
                    cf_mode_name(dev->mode), g0RenderMs, g0CopyMs, g0EffectiveMs,
                    g1RenderMs, g1ReleaseMs, g1EffectiveMs,
                    sc->sfrSplitY, sc->extent.height);
    }

    double diffFrac = (sc->emaGpu1Ms - sc->emaGpu0Ms) / (sc->emaGpu0Ms + sc->emaGpu1Ms);
    const uint64_t adjustInterval = (std::fabs(diffFrac) > 0.20) ? 4 : 8;
    if (++sc->sfrFramesSinceAdjust < adjustInterval) return;
    sc->sfrFramesSinceAdjust = 0;

    if (std::fabs(diffFrac) < 0.020) return; // deadband: within 2.0% is optimal

    const uint32_t H = sc->extent.height;
    if (H < 32) return;
    // Subdivide the slower GPU's active band (binary-search convergence without edge overshoot!)
    const double activeSpan = (diffFrac < 0.0) ? (double)sc->sfrSplitY : (double)(H - sc->sfrSplitY);
    int32_t deltaPx = (int32_t)std::round(diffFrac * 0.50 * activeSpan);
    int32_t minY = 16;
    int32_t maxY = (int32_t)H - 16;
    int32_t nextY = std::clamp((int32_t)sc->sfrSplitY + deltaPx, minY, maxY);
    nextY = (H >= 128) ? ((nextY + 8) & ~15) : ((nextY + 2) & ~3);
    nextY = std::clamp(nextY, minY, maxY);
    if ((uint32_t)nextY != sc->sfrSplitY) {
        sc->sfrSplitY = (uint32_t)nextY;
        // Reset EMA after moving splitY so subsequent adjustments only sample the new split geometry
        sc->emaGpu0Ms = 0.0;
        sc->emaGpu1Ms = 0.0;
        CF_LOG("SFR Auto-Balance: splitY=%u/%u (%.1f%%) [diff=%.1f%%]",
               sc->sfrSplitY, H, 100.0 * sc->sfrSplitY / H, diffFrac * 100.0);
    }
}

// Also used for an unpublished, partially initialized swapchain. No queue
// ever references it until every peer image and synchronization object exists.
static void destroy_swapchain_resources(CfDevice* dev, CfSwapchain* sc,
                                        const VkAllocationCallbacks* pAllocator) {
    for (auto& slot : sc->slots) {
        if (slot.copyCb0) dev->radv[0].vkFreeCommandBuffers(dev->real[0], dev->internalPool[0], 1, &slot.copyCb0);
        if (slot.releaseCb1) dev->radv[1].vkFreeCommandBuffers(dev->real[1], dev->internalPool[1], 1, &slot.releaseCb1);
        if (slot.copyDoneFence0) dev->radv[0].vkDestroyFence(dev->real[0], slot.copyDoneFence0, nullptr);
        if (slot.copyDoneSem0) dev->radv[0].vkDestroySemaphore(dev->real[0], slot.copyDoneSem0, nullptr);
        if (slot.handoffSem0) dev->radv[0].vkDestroySemaphore(dev->real[0], slot.handoffSem0, nullptr);
        if (slot.wsiAcquireSem0) dev->radv[0].vkDestroySemaphore(dev->real[0], slot.wsiAcquireSem0, nullptr);
        if (slot.handoffSem1) dev->radv[1].vkDestroySemaphore(dev->real[1], slot.handoffSem1, nullptr);
        if (slot.peerSwapImage0) dev->radv[0].vkDestroyImage(dev->real[0], slot.peerSwapImage0, nullptr);
        if (slot.peerSwapMem0) dev->radv[0].vkFreeMemory(dev->real[0], slot.peerSwapMem0, nullptr);
        for (int g = 0; g < 2; ++g) {
            if (slot.xferBuf[g]) dev->radv[g].vkDestroyBuffer(dev->real[g], slot.xferBuf[g], nullptr);
            if (slot.xferMem[g]) dev->radv[g].vkFreeMemory(dev->real[g], slot.xferMem[g], nullptr);
        }
        cf_sdma_destroy_slot(dev, slot);
        if (slot.peerSwapImage1) dev->radv[1].vkDestroyImage(dev->real[1], slot.peerSwapImage1, nullptr);
        if (slot.peerSwapMem1) dev->radv[1].vkFreeMemory(dev->real[1], slot.peerSwapMem1, nullptr);
        if (slot.xferHostPtr) free_thp_host_ram(slot.xferHostPtr, slot.xferHostBytes, slot.xferHostIsMalloc);
        if (slot.cfImage) {
            slot.cfImage->destroyed.store(true, std::memory_order_release);
            slot.cfImage->real[0] = VK_NULL_HANDLE;
            slot.cfImage->real[1] = VK_NULL_HANDLE;
            slot.cfImage->swapchain = nullptr;
            cf_release_image(slot.cfImage);
            slot.cfImage = nullptr;
        }
    }
    for (int g = 0; g < 2; ++g) {
        if (sc->sfrQueryPool[g]) dev->radv[g].vkDestroyQueryPool(dev->real[g], sc->sfrQueryPool[g], nullptr);
    }
    if (sc->spareAcquireSem0) dev->radv[0].vkDestroySemaphore(dev->real[0], sc->spareAcquireSem0, nullptr);
    if (sc->real[0]) dev->radv[0].vkDestroySwapchainKHR(dev->real[0], sc->real[0], pAllocator);
    delete sc;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkCreateSwapchainKHR(
    VkDevice device, const VkSwapchainCreateInfoKHR* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkSwapchainKHR* pSwapchain) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    const auto& cfg = cf_get_config();

    if (dev->lost.load()) return VK_ERROR_DEVICE_LOST;
    VkSwapchainCreateInfoKHR ci = *pCreateInfo;
    ci.imageUsage |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (cfg.dump_frame >= 0) ci.imageUsage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    if (cfg.force_present_mode >= 0) {
        ci.presentMode = (VkPresentModeKHR)cfg.force_present_mode;
    }
    if (ci.oldSwapchain != VK_NULL_HANDLE) {
        auto* oldSc = reinterpret_cast<CfSwapchain*>(ci.oldSwapchain);
        if (dev->primaryQueue) cf_drain_async_queue(dev->primaryQueue, true);
        if (auto* q = oldSc->pendingOddQueue.load()) {
            cf_drain_async_queue(q, true);
            std::lock_guard<std::mutex> lock(q->submitMutex);
            if (q->pendingPresent == oldSc && cf_flush_pending_present(dev, q) == VK_ERROR_DEVICE_LOST)
                return VK_ERROR_DEVICE_LOST;
        }
        ci.oldSwapchain = oldSc->real[0];
    }

    VkSwapchainKHR realSc = VK_NULL_HANDLE;
    VkResult r = dev->radv[0].vkCreateSwapchainKHR(dev->real[0], &ci, pAllocator, &realSc);
    if (r != VK_SUCCESS && cfg.force_present_mode >= 0) {
        ci.presentMode = VK_PRESENT_MODE_MAILBOX_KHR;
        r = dev->radv[0].vkCreateSwapchainKHR(dev->real[0], &ci, pAllocator, &realSc);
        if (r != VK_SUCCESS) {
            ci.presentMode = pCreateInfo->presentMode;
            r = dev->radv[0].vkCreateSwapchainKHR(dev->real[0], &ci, pAllocator, &realSc);
        }
    }
    if (r != VK_SUCCESS) return r;

    auto* sc = new CfSwapchain();
    auto fail = [&](VkResult error) {
        destroy_swapchain_resources(dev, sc, pAllocator);
        return error;
    };
    sc->real[0] = realSc;
    sc->dev = dev;
    sc->surface = pCreateInfo->surface;
    sc->format = pCreateInfo->imageFormat;
    sc->extent = pCreateInfo->imageExtent;
    sc->usage = pCreateInfo->imageUsage;
    sc->sfrSplitY = std::max(1u, std::min(sc->extent.height - 1, (uint32_t)(sc->extent.height * cfg.sfr_split)));
    if (sc->extent.height >= 64) {
        sc->sfrSplitY = std::max(16u, std::min(sc->extent.height - 16, (sc->sfrSplitY + 8) & ~15u));
    }

    uint32_t imgCount = 0;
    r = dev->radv[0].vkGetSwapchainImagesKHR(dev->real[0], realSc, &imgCount, nullptr);
    if (r != VK_SUCCESS) return fail(r);
    if (!imgCount) return fail(VK_ERROR_INITIALIZATION_FAILED);
    std::vector<VkImage> realImgs(imgCount);
    r = dev->radv[0].vkGetSwapchainImagesKHR(dev->real[0], realSc, &imgCount, realImgs.data());
    if (r != VK_SUCCESS) return fail(r == VK_INCOMPLETE ? VK_ERROR_INITIALIZATION_FAILED : r);

    // Create timestamp query pools for dynamic SFR auto-balancing (4 queries per swapchain slot)
    if (dev->hasPeer && ((dev->mode == CfMode::SFR && cfg.sfr_dynamic) ||
                         ((cfg.stats || cfg.debug) &&
                          (dev->mode == CfMode::AFR || dev->mode == CfMode::SINGLE)))) {
        sc->sfrQueryWritten.assign(imgCount, false);
        for (int g = 0; g < 2; ++g) {
            sc->timestampPeriodNs[g] = dev->physDev->props[g].limits.timestampPeriod;
            if (sc->timestampPeriodNs[g] <= 0.0f) sc->timestampPeriodNs[g] = 1.0f;
            VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
            qpci.queryCount = imgCount * 4;
            r = dev->radv[g].vkCreateQueryPool(dev->real[g], &qpci, nullptr, &sc->sfrQueryPool[g]);
            if (r != VK_SUCCESS) return fail(r);
        }
    }

    sc->slots.resize(imgCount);
    const bool allPeerOk = dev->hasPeer;
    bool allDirect = true;
    for (uint32_t i = 0; i < imgCount; ++i) {
        auto& slot = sc->slots[i];
        slot.realSwapImage0 = realImgs[i];
        if (allPeerOk) {
            r = create_peer_slot_resources(dev, sc, slot, i, pCreateInfo);
            if (r != VK_SUCCESS) {
                CF_INFO("Failed to create peer swapchain slot %u (VkResult %d)", i, (int)r);
                return fail(r);
            }
            if (!slot.directUserptrImage) allDirect = false;
        }
        auto* cfImg = new CfImage();
        cfImg->dev = dev;
        cfImg->real[0] = slot.realSwapImage0;
        cfImg->real[1] = allPeerOk ? slot.peerSwapImage1 : VK_NULL_HANDLE;
        cfImg->format = sc->format;
        cfImg->extent = {sc->extent.width, sc->extent.height, 1};
        cfImg->usage = sc->usage;
        cfImg->isSwapchain = true;
        cfImg->swapchain = sc;
        cfImg->swapchainIndex = (int)i;
        slot.cfImage = cfImg;
    }
    sc->peerReady = allPeerOk && (dev->mode != CfMode::SINGLE);
    sc->directPeerActive = sc->peerReady && allDirect;
    VkSemaphoreCreateInfo spSci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    r = dev->radv[0].vkCreateSemaphore(dev->real[0], &spSci, nullptr, &sc->spareAcquireSem0);
    if (r != VK_SUCCESS) return fail(r);
    dev->swapchainCount.fetch_add(1);

    const bool sdmaActive = sc->peerReady && !sc->slots.empty() && sc->slots[0].sdma.active;
    CF_INFO("Created Dual-GPU Swapchain %ux%u (%u images, fmt=%d, pm=%d[req=%d], mode=%s, xfer=%s)",
            sc->extent.width, sc->extent.height, imgCount, (int)sc->format,
            (int)ci.presentMode, (int)pCreateInfo->presentMode,
            cf_mode_name(dev->mode),
            !sc->peerReady ? "OFF" :
            (sc->directPeerActive ? (cfg.swapchain_thp ? "Direct-OPTIMAL-THP (Zero-Copy-Out!)" : "Direct-OPTIMAL-Userptr (Zero-Copy-Out!)")
                                  : (sdmaActive
                                     ? "VRAM-Render + Hardware-Async-SDMA (si_dma)"
                                     : (cfg.afr_overlap_copy && dev->mode == CfMode::AFR
                                        ? "VRAM-Render + Pipelined-Overlap-DMA"
                                        : "VRAM-Render + Userptr-DMA"))));

    *pSwapchain = reinterpret_cast<VkSwapchainKHR>(sc);
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL cf_vkDestroySwapchainKHR(
    VkDevice device, VkSwapchainKHR swapchain, const VkAllocationCallbacks* pAllocator) {
    if (!swapchain) return;
    auto* dev = reinterpret_cast<CfDevice*>(device);
    auto* sc = reinterpret_cast<CfSwapchain*>(swapchain);

    cf_drain_all_queues_and_deferred(dev);

    dev->swapchainCount.fetch_sub(1);
    destroy_swapchain_resources(dev, sc, pAllocator);
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkGetSwapchainImagesKHR(
    VkDevice device, VkSwapchainKHR swapchain, uint32_t* pSwapchainImageCount, VkImage* pSwapchainImages) {
    (void)device;
    auto* sc = reinterpret_cast<CfSwapchain*>(swapchain);
    uint32_t total = (uint32_t)sc->slots.size();
    if (!pSwapchainImages) {
        *pSwapchainImageCount = total;
        return VK_SUCCESS;
    }
    uint32_t n = std::min(*pSwapchainImageCount, total);
    for (uint32_t i = 0; i < n; ++i)
        pSwapchainImages[i] = reinterpret_cast<VkImage>(sc->slots[i].cfImage);
    bool incomplete = (*pSwapchainImageCount < total);
    *pSwapchainImageCount = n;
    return incomplete ? VK_INCOMPLETE : VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkAcquireNextImageKHR(
    VkDevice device, VkSwapchainKHR swapchain, uint64_t timeout,
    VkSemaphore semaphore, VkFence fence, uint32_t* pImageIndex) {
    CfScopedTimer _acqTimer(&g_cpuAcquireNs);
    auto* dev = reinterpret_cast<CfDevice*>(device);
    auto* sc = reinterpret_cast<CfSwapchain*>(swapchain);
    auto* cfSem = reinterpret_cast<CfSemaphore*>(semaphore);
    auto* cfFence = reinterpret_cast<CfFence*>(fence);

    if (dev->lost.load()) return VK_ERROR_DEVICE_LOST;
    if (cfSem) cf_wait_obj_async_ticket(cfSem);
    if (cfFence) cf_wait_obj_async_ticket(cfFence);

    VkResult pending = sc->pendingResult.load();
    if (pending < 0) return pending;

    // WSI acquire helper: serialize X11/XCB WSI acquire against async worker present via sc->wsiMutex!
    // Always try a 0-ns non-blocking acquire first whenever async work or a pipelined odd frame is in
    // flight so sc->wsiMutex is never held across a blocking wait while the worker needs to present!
    auto acquire_wsi_with_pending_guard = [&](VkSemaphore sem0, VkFence fence0) -> VkResult {
        CfQueue* oddQ = sc->pendingOddQueue.load();
        CfQueue* priQ = dev->primaryQueue;
        if (oddQ || cf_has_pending_async_work(priQ)) {
            VkResult tr;
            {
                std::lock_guard<std::mutex> wlk(sc->wsiMutex);
                tr = dev->radv[0].vkAcquireNextImageKHR(dev->real[0], sc->real[0], 0, sem0, fence0, pImageIndex);
            }
            if (tr != VK_NOT_READY && tr != VK_TIMEOUT) return tr;
            // Step 1: drain queued ring presents without prematurely flushing pendingPresent!
            if (cf_has_pending_async_work(priQ)) {
                cf_drain_async_queue(priQ, false);
                {
                    std::lock_guard<std::mutex> wlk(sc->wsiMutex);
                    tr = dev->radv[0].vkAcquireNextImageKHR(dev->real[0], sc->real[0], 0, sem0, fence0, pImageIndex);
                }
                if (tr != VK_NOT_READY && tr != VK_TIMEOUT) return tr;
            }
            // Step 2: WSI truly has 0 free images left -> flush pendingPresent to return the odd image
            if (priQ) cf_drain_async_queue(priQ, true);
            if (auto* q = sc->pendingOddQueue.load()) {
                cf_drain_async_queue(q, true);
                std::lock_guard<std::mutex> lock(q->submitMutex);
                if (q->pendingPresent == sc) cf_flush_pending_present(dev, q);
            }
            if (dev->lost.load()) return VK_ERROR_DEVICE_LOST;
            VkResult r = sc->pendingResult.load();
            if (r < 0) return r;
            if (timeout == 0) return tr;
        }
        std::lock_guard<std::mutex> wlk(sc->wsiMutex);
        return dev->radv[0].vkAcquireNextImageKHR(dev->real[0], sc->real[0], timeout, sem0, fence0, pImageIndex);
    };

    // CRITICAL: Keep all passes of Frame N (pre-acquire offscreen shadow/HDR passes AND
    // post-acquire swapchain pass) on the EXACT SAME GPU! currentAfrGpu flips at vkQueuePresentKHR.
    int targetGpu = 0;
    if (sc->peerReady) {
        if (dev->mode == CfMode::AFR) {
            targetGpu = dev->currentAfrGpu.load(std::memory_order_relaxed);
        } else if (dev->mode == CfMode::SFR) {
            targetGpu = -1;
        }
    }

    if (targetGpu == 0) {
        VkSemaphore realSem0 = cfSem ? cfSem->real[0] : VK_NULL_HANDLE;
        VkFence realFence0 = cfFence ? cfFence->real[0] : VK_NULL_HANDLE;
        VkResult r = acquire_wsi_with_pending_guard(realSem0, realFence0);
        if (r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR) {
            auto& slot = sc->slots[*pImageIndex];
            slot.ownerGpu = 0;
            slot.wsiAcquirePending = false;
            if (cfSem) { cfSem->ownerGpu = 0; cfSem->pendingNoWait = false; cfSem->isWsiAcquire = true; }
            if (cfFence) {
                cfFence->lastQueue.store(nullptr, std::memory_order_release);
                cfFence->signaledSerial[0].store(0, std::memory_order_release);
                cfFence->signaledSerial[1].store(0, std::memory_order_release);
                cfFence->ownerGpu.store(0, std::memory_order_release);
                cfFence->virtualSignaled.store(false, std::memory_order_release);
            }
        }
        return r;
    }

    if (targetGpu == -1) {
        VkSemaphore realSem0 = cfSem ? cfSem->real[0] : VK_NULL_HANDLE;
        VkFence realFence0 = cfFence ? cfFence->real[0] : VK_NULL_HANDLE;
        VkResult r = acquire_wsi_with_pending_guard(realSem0, realFence0);
        if (r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR) {
            auto& slot = sc->slots[*pImageIndex];
            if (slot.copyInFlight) {
                VkResult done = dev->radv[0].vkWaitForFences(dev->real[0], 1, &slot.copyDoneFence0, VK_TRUE, UINT64_MAX);
                if (done != VK_SUCCESS) return cf_device_lost(dev, "wait copy fence", 0, done);
                slot.copyInFlight = false;
                update_sfr_dynamic_balance(dev, sc, *pImageIndex);
            }
            slot.ownerGpu = -1;
            slot.wsiAcquirePending = false;
            slot.frameSplitY = sc->sfrSplitY;
            if (cfSem) { cfSem->ownerGpu = 0; cfSem->pendingNoWait = false; cfSem->isWsiAcquire = true; }
            if (cfFence) {
                cfFence->lastQueue.store(nullptr, std::memory_order_release);
                cfFence->signaledSerial[0].store(0, std::memory_order_release);
                cfFence->signaledSerial[1].store(0, std::memory_order_release);
                cfFence->ownerGpu.store(0, std::memory_order_release);
                cfFence->virtualSignaled.store(false, std::memory_order_release);
            }
        }
        return r;
    }

    // AFR Odd Frame (GPU1): reuse pre-allocated spareAcquireSem0 (zero per-frame kernel syncobj churn!)
    VkResult r = acquire_wsi_with_pending_guard(sc->spareAcquireSem0, VK_NULL_HANDLE);
    if (r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR) {
        return r;
    }

    auto& slot = sc->slots[*pImageIndex];
    if (slot.copyInFlight) {
        // Ensures GPU0 finished reading slot's direct-userptr image before GPU1 overwrites it!
        VkResult done = dev->radv[0].vkWaitForFences(dev->real[0], 1, &slot.copyDoneFence0, VK_TRUE, UINT64_MAX);
        if (done != VK_SUCCESS) return cf_device_lost(dev, "wait copy fence", 0, done);
        slot.copyInFlight = false;
    }
    std::swap(slot.wsiAcquireSem0, sc->spareAcquireSem0);
    slot.wsiAcquirePending = true;
    slot.ownerGpu = 1;

    if (cfSem) {
        cfSem->ownerGpu = 1;
        cfSem->pendingNoWait = true;
        cfSem->isWsiAcquire = false;
    }
    if (cfFence) {
        cfFence->lastQueue.store(nullptr, std::memory_order_release);
        cfFence->signaledSerial[0].store(0, std::memory_order_release);
        cfFence->signaledSerial[1].store(0, std::memory_order_release);
        cfFence->ownerGpu.store(-2, std::memory_order_release);
        cfFence->virtualSignaled.store(true, std::memory_order_release);
    }
    return r;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkAcquireNextImage2KHR(
    VkDevice device, const VkAcquireNextImageInfoKHR* pAcquireInfo, uint32_t* pImageIndex) {
    return cf_vkAcquireNextImageKHR(device, pAcquireInfo->swapchain, pAcquireInfo->timeout,
                                    pAcquireInfo->semaphore, pAcquireInfo->fence, pImageIndex);
}

void cf_report_telemetry_if_due(CfDevice* dev) {
    // Run 4 Hz pool TTL & sysfs VRAM/GART pressure maintenance independently of the 10s log cadence!
    // Previously gated behind the 10s early return below, which allowed 200+ MiB of retired slabs
    // to sit pinned across map transitions right when Unity queried VK_EXT_memory_budget.
    cf_maintenance_trim_pools(dev, false);

    const auto& cfg = cf_get_config();
    auto now = std::chrono::steady_clock::now();
    auto& t = dev->telemetry;
    double dt = std::chrono::duration<double>(now - t.lastReport).count();
    // Always report, slowly. A title that dies silently otherwise leaves no frame
    // rate on record at all, which is why "FPS is low" stayed unquantified for so
    // long. STATS=1 keeps the detailed 1 Hz breakdown instead of this one line.
    if (dt < (cfg.stats ? 1.0 : 10.0)) return;

    uint64_t tot = t.totalFrames.load(std::memory_order_relaxed);
    uint64_t g0  = t.gpu0Frames.load(std::memory_order_relaxed);
    uint64_t g1  = t.gpu1Frames.load(std::memory_order_relaxed);
    uint64_t sfr = t.sfrFrames.load(std::memory_order_relaxed);
    uint64_t stalls = t.reuseStalls.load(std::memory_order_relaxed);
    uint64_t spillM = dev->gpu0GttSpillBytes.load(std::memory_order_relaxed) >> 20;
    uint64_t vram0M = 0, vram1M = 0, gtt0M = 0, gtt1M = 0;
    if (dev->physDev) {
        vram0M = cf_read_sysfs_u64(dev->physDev->sysfsVramUsedPath[0]) >> 20;
        gtt0M  = cf_read_sysfs_u64(dev->physDev->sysfsGttUsedPath[0]) >> 20;
        if (dev->hasPeer) {
            vram1M = cf_read_sysfs_u64(dev->physDev->sysfsVramUsedPath[1]) >> 20;
            gtt1M  = cf_read_sysfs_u64(dev->physDev->sysfsGttUsedPath[1]) >> 20;
        }
    }

    double fps = (tot - t.lastTotalFrames) / dt;
    double ms = fps > 0.0 ? (1000.0 / fps) : 0.0;
    if (!cfg.stats) {
        CF_INFO("FPS [%s] %.1f (%.2f ms/frame) | GPU0=%llu GPU1=%llu | VRAM=%llu/%lluM GTT=%llu/%lluM spill=%lluM stalls=%llu",
                cf_mode_name(dev->mode), fps, ms,
                (unsigned long long)(g0 - t.lastGpu0Frames),
                (unsigned long long)(g1 - t.lastGpu1Frames),
                (unsigned long long)vram0M, (unsigned long long)vram1M,
                (unsigned long long)gtt0M, (unsigned long long)gtt1M,
                (unsigned long long)spillM,
                (unsigned long long)(stalls - t.lastReuseStalls));
        t.lastReport = now;
        t.lastTotalFrames = tot;
        t.lastGpu0Frames = g0;
        t.lastGpu1Frames = g1;
        t.lastSfrFrames = sfr;
        t.lastReuseStalls = stalls;
        return;
    }
    CF_INFO("STATS [%s] %.1f FPS (%.2f ms) | frames: GPU0=%llu GPU1=%llu SFR=%llu | VRAM=%llu/%lluM GTT=%llu/%lluM spill=%lluM stalls=%llu | broadcasts=%llu uploads=%llu hazards=%llu(synced=%llu)",
            cf_mode_name(dev->mode), fps, ms,
            (unsigned long long)(g0 - t.lastGpu0Frames),
            (unsigned long long)(g1 - t.lastGpu1Frames),
            (unsigned long long)(sfr - t.lastSfrFrames),
            (unsigned long long)vram0M, (unsigned long long)vram1M,
            (unsigned long long)gtt0M, (unsigned long long)gtt1M,
            (unsigned long long)spillM,
            (unsigned long long)(stalls - t.lastReuseStalls),
            (unsigned long long)t.broadcastSubmits.load(std::memory_order_relaxed),
            (unsigned long long)t.uploadMirrors.load(std::memory_order_relaxed),
            (unsigned long long)t.hazardDetections.load(std::memory_order_relaxed),
            (unsigned long long)t.hazardSyncs.load(std::memory_order_relaxed));

    {
        const int64_t aq = g_cpuAcquireNs.exchange(0, std::memory_order_relaxed);
        const int64_t pr = g_cpuPresentNs.exchange(0, std::memory_order_relaxed);
        const uint64_t cf = g_cpuFrameCount.exchange(0, std::memory_order_relaxed);
        const double denom = (double)(cf ? cf : 1);
        CF_INFO("STATS cpu/frame: acquire=%.3f ms  present=%.3f ms  (calls=%llu)",
                (double)aq / 1e6 / denom, (double)pr / 1e6 / denom,
                (unsigned long long)cf);
    }
    t.lastReport = now;
    t.lastTotalFrames = tot;
    t.lastGpu0Frames = g0;
    t.lastGpu1Frames = g1;
    t.lastSfrFrames = sfr;
    t.lastReuseStalls = stalls;
}

static void maybe_dump_presented_frame(CfDevice* dev, CfQueue* q, CfSwapchain* sc, CfSwapchainSlot& slot) {
    const auto& cfg = cf_get_config();
    if (cfg.dump_frame < 0 || cfg.dump_path.empty()) return;
    uint64_t fidx = dev->telemetry.totalFrames.load(std::memory_order_relaxed);
    if ((int64_t)fidx != cfg.dump_frame) return;

    dev->radv[0].vkQueueWaitIdle(q->real[0]);
    uint32_t W = sc->extent.width, H = sc->extent.height;
    size_t bytes = (size_t)W * H * 4;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = bytes; bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkBuffer buf = VK_NULL_HANDLE; VkDeviceMemory mem = VK_NULL_HANDLE;
    if (dev->radv[0].vkCreateBuffer(dev->real[0], &bci, nullptr, &buf) != VK_SUCCESS) return;
    VkMemoryRequirements mr{}; dev->radv[0].vkGetBufferMemoryRequirements(dev->real[0], buf, &mr);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = cf_find_mem_type(dev->physDev->memProps[0], mr.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    if (mai.memoryTypeIndex == UINT32_MAX)
        mai.memoryTypeIndex = cf_find_mem_type(dev->physDev->memProps[0], mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    if (dev->radv[0].vkAllocateMemory(dev->real[0], &mai, nullptr, &mem) == VK_SUCCESS) {
        dev->radv[0].vkBindBufferMemory(dev->real[0], buf, mem, 0);
        VkCommandBuffer cb = dev->hazardCb[0];
        dev->radv[0].vkResetCommandBuffer(cb, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        dev->radv[0].vkBeginCommandBuffer(cb, &bi);
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.oldLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR; b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        b.image = slot.realSwapImage0; b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        dev->radv[0].vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
        VkBufferImageCopy bic{}; bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}; bic.imageExtent = {W, H, 1};
        dev->radv[0].vkCmdCopyImageToBuffer(cb, slot.realSwapImage0, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buf, 1, &bic);
        b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL; b.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        dev->radv[0].vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
        dev->radv[0].vkEndCommandBuffer(cb);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
        dev->radv[0].vkQueueSubmit(q->real[0], 1, &si, VK_NULL_HANDLE);
        dev->radv[0].vkQueueWaitIdle(q->real[0]);
        uint8_t* ptr = nullptr;
        if (dev->radv[0].vkMapMemory(dev->real[0], mem, 0, bytes, 0, (void**)&ptr) == VK_SUCCESS) {
            FILE* fp = std::fopen(cfg.dump_path.c_str(), "wb");
            if (fp) {
                std::fprintf(fp, "P6\n%u %u\n255\n", W, H);
                bool isBgra = (sc->format == VK_FORMAT_B8G8R8A8_UNORM || sc->format == VK_FORMAT_B8G8R8A8_SRGB);
                std::vector<uint8_t> rgb((size_t)W * H * 3);
                for (size_t p = 0; p < (size_t)W * H; ++p) {
                    rgb[p * 3 + 0] = isBgra ? ptr[p * 4 + 2] : ptr[p * 4 + 0];
                    rgb[p * 3 + 1] = ptr[p * 4 + 1];
                    rgb[p * 3 + 2] = isBgra ? ptr[p * 4 + 0] : ptr[p * 4 + 2];
                }
                std::fwrite(rgb.data(), 1, rgb.size(), fp);
                std::fclose(fp);
                CF_INFO("Dumped frame %llu (%ux%u, ownerGpu=%d) -> %s",
                        (unsigned long long)fidx, W, H, slot.ownerGpu, cfg.dump_path.c_str());
            }
            dev->radv[0].vkUnmapMemory(dev->real[0], mem);
        }
        dev->radv[0].vkFreeMemory(dev->real[0], mem, nullptr);
    }
    dev->radv[0].vkDestroyBuffer(dev->real[0], buf, nullptr);
}

static void cf_probe_afr_frame_cost(CfDevice* dev, CfSwapchain* sc, uint32_t slotIdx);

bool cf_is_pending_present_ready(CfDevice* dev, CfQueue* q) {
    auto* sc = q ? q->pendingPresent : nullptr;
    if (!sc || sc->pendingOddImgIdx >= sc->slots.size()) return true;
    return cf_sdma_is_handoff_ready(dev, sc->slots[sc->pendingOddImgIdx]);
}

VkResult cf_flush_pending_present(CfDevice* dev, CfQueue* q) {
    auto* sc = q->pendingPresent;
    if (!sc) return VK_SUCCESS;
    q->pendingPresent = nullptr;
    sc->pendingOddQueue.store(nullptr);
    if (dev->lost.load()) return VK_ERROR_DEVICE_LOST;
    const uint32_t oddIdx = sc->pendingOddImgIdx;
    auto& oddSlot = sc->slots[oddIdx];
    VkSemaphore waits0[2];
    VkPipelineStageFlags stages0[2];
    uint32_t w0Cnt = 0;

    waits0[w0Cnt] = oddSlot.handoffSem0;
    stages0[w0Cnt++] = VK_PIPELINE_STAGE_TRANSFER_BIT;
    if (oddSlot.wsiAcquirePending && oddSlot.wsiAcquireSem0) {
        waits0[w0Cnt] = oddSlot.wsiAcquireSem0;
        stages0[w0Cnt] = VK_PIPELINE_STAGE_TRANSFER_BIT;
        w0Cnt++;
        oddSlot.wsiAcquirePending = false;
    }

    VkResult reset = dev->radv[0].vkResetFences(dev->real[0], 1, &oddSlot.copyDoneFence0);
    if (reset != VK_SUCCESS) return cf_device_lost(dev, "reset copy fence", 0, reset);
    VkSubmitInfo si0{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si0.waitSemaphoreCount = w0Cnt;
    si0.pWaitSemaphores = w0Cnt ? waits0 : nullptr;
    si0.pWaitDstStageMask = w0Cnt ? stages0 : nullptr;
    si0.commandBufferCount = 1;
    si0.pCommandBuffers = &oddSlot.copyCb0;
    si0.signalSemaphoreCount = 1;
    si0.pSignalSemaphores = &oddSlot.copyDoneSem0;
    VkResult r0 = dev->radv[0].vkQueueSubmit(q->real[0], 1, &si0, oddSlot.copyDoneFence0);
    if (r0 != VK_SUCCESS) return cf_device_lost(dev, "submit frame copy", 0, r0);
    oddSlot.copyInFlight = true;

    maybe_dump_presented_frame(dev, q, sc, oddSlot);

    VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores = &oddSlot.copyDoneSem0;
    pi.swapchainCount = 1;
    pi.pSwapchains = &sc->real[0];
    pi.pImageIndices = &oddIdx;
    VkResult result;
    {
        std::lock_guard<std::mutex> wlk(sc->wsiMutex);
        result = dev->radv[0].vkQueuePresentKHR(q->real[0], &pi);
    }
    cf_probe_afr_frame_cost(dev, sc, oddIdx);
    if (result == VK_ERROR_DEVICE_LOST) return cf_device_lost(dev, "deferred present", 0, result);
    if (result != VK_SUCCESS) sc->pendingResult.store(result);
    return result;
}

// AFR per-GPU frame-cost probe (diagnostic only). In AFR exactly one GPU records
// the swapchain pass for a given frame, so try both pools and use whichever has
// a ready result. The `written` flag is only consumed on a successful read: a
// read issued in the same submission as the write returns VK_NOT_READY, and
// clearing the flag there would discard the sample permanently.
static void cf_probe_afr_frame_cost(CfDevice* dev, CfSwapchain* sc, uint32_t slotIdx) {
    if (dev->mode == CfMode::SFR) return; // SFR timestamps belong to update_sfr_dynamic_balance!
    const auto& cfg = cf_get_config();
    if (!(cfg.stats || cfg.debug)) return;
    if (slotIdx >= sc->sfrQueryWritten.size() || !sc->sfrQueryWritten[slotIdx]) return;
    for (int g = 0; g < 2; ++g) {
        if (!sc->sfrQueryPool[g]) continue;
        uint64_t q[2] = {};
        VkResult r = dev->radv[g].vkGetQueryPoolResults(dev->real[g], sc->sfrQueryPool[g],
            slotIdx * 4, 2, sizeof(q), q, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
        if (r != VK_SUCCESS || q[1] <= q[0]) continue; // not ready, or not the producer
        const double per = sc->timestampPeriodNs[g] * 1e-6;
        const double ms = (double)(q[1] - q[0]) * per;
        // Also report how long this GPU sat idle since its own previous frame
        // ended. Render time alone cannot tell a GPU-bound wall apart from the
        // driver serialising the two producers.
        static uint64_t lastEnd[2] = {0, 0};
        static double emaMs[2] = {0.0, 0.0};
        static double emaGap[2] = {0.0, 0.0};
        if (lastEnd[g] && q[0] > lastEnd[g]) {
            const double gap = (double)(q[0] - lastEnd[g]) * per;
            if (gap < 500.0) emaGap[g] = (emaGap[g] == 0.0) ? gap : (0.85 * emaGap[g] + 0.15 * gap);
        }
        lastEnd[g] = q[1];
        emaMs[g] = (emaMs[g] == 0.0) ? ms : (0.85 * emaMs[g] + 0.15 * ms);
        // Release/readback cost, timed on the producing GPU itself.
        static double emaCopy[2] = {0.0, 0.0};
        uint64_t cq[2] = {};
        if (dev->radv[g].vkGetQueryPoolResults(dev->real[g], sc->sfrQueryPool[g],
                slotIdx * 4 + 2, 2, sizeof(cq), cq, sizeof(uint64_t),
                VK_QUERY_RESULT_64_BIT) == VK_SUCCESS && cq[1] > cq[0]) {
            const double cms = (double)(cq[1] - cq[0]) * per;
            emaCopy[g] = (emaCopy[g] == 0.0) ? cms : (0.85 * emaCopy[g] + 0.15 * cms);
        }
        sc->sfrQueryWritten[slotIdx] = false; // consume only now
        static std::atomic<uint32_t> tick{0};
        if ((tick.fetch_add(1, std::memory_order_relaxed) % 32) == 0)
            CF_INFO("STATS [%s] GPU0 render=%.2f copy=%.2f gap=%.2f | GPU1 render=%.2f copy=%.2f gap=%.2f ms",
                    cf_mode_name(dev->mode), emaMs[0], emaCopy[0], emaGap[0],
                    emaMs[1], emaCopy[1], emaGap[1]);
        return;
    }
}

// Advance the AFR frame counter and decide which physical GPU renders the next
// frame. At weight 0.5 this reproduces the historical strict alternation
// (fnum & 1) exactly; other weights spread GPU0's share evenly over the
// sequence with a Bresenham-style accumulator, so runs stay short and the
// handoff pipeline never starves.
static inline void cf_afr_advance_gpu(CfDevice* dev) {
    uint64_t fnum = dev->frameCounter.fetch_add(1, std::memory_order_relaxed) + 1;
    const float w = cf_get_config().afr_gpu0_weight;
    if (w > 0.5f - 1e-6f && w < 0.5f + 1e-6f) {
        dev->currentAfrGpu.store(static_cast<int>(fnum & 1ULL), std::memory_order_relaxed);
        return;
    }
    constexpr uint32_t kDen = 1000;
    uint32_t num = static_cast<uint32_t>(w * static_cast<float>(kDen) + 0.5f);
    if (num == 0) { dev->currentAfrGpu.store(1, std::memory_order_relaxed); return; }
    if (num >= kDen) { dev->currentAfrGpu.store(0, std::memory_order_relaxed); return; }
    const uint64_t prev = (fnum * num) / kDen;
    const uint64_t cur = ((fnum + 1) * num) / kDen;
    dev->currentAfrGpu.store(cur > prev ? 0 : 1, std::memory_order_relaxed);
}

VkResult cf_present_locked(CfDevice* dev, CfQueue* q, CfSwapchain* sc, uint32_t imgIdx,
                           int slotOwnerGpu, uint32_t waitSemCount, const VkSemaphore* pWaitSems,
                           bool asyncPacedMode, std::chrono::steady_clock::time_point* outPaceDeadline) {
    if (outPaceDeadline) *outPaceDeadline = std::chrono::steady_clock::time_point{};
    if (dev->lost.load()) return VK_ERROR_DEVICE_LOST;

    auto& slot = sc->slots[imgIdx];

    // Flush any deferred odd present still open on this queue before presenting the next frame.
    if (cf_flush_pending_present(dev, q) == VK_ERROR_DEVICE_LOST) return VK_ERROR_DEVICE_LOST;
    VkResult prevOddRes = VK_SUCCESS;
    if (!asyncPacedMode) {
        prevOddRes = sc->pendingResult.exchange(VK_SUCCESS);
        if (prevOddRes < 0) return prevOddRes;
    }

    // Case 1: GPU0-only frame -> direct WSI present (0 copies, 0 heap allocs!)
    if (slotOwnerGpu == 0 || !sc->peerReady) {
        VkSemaphore waits0Stack[16];
        VkSemaphore* waits0 = waits0Stack;
        CfArena overflowArena;
        uint32_t waitCnt0 = 0;
        if (waitSemCount > 0) {
            if (waitSemCount > 16)
                waits0 = overflowArena.alloc<VkSemaphore>(waitSemCount);
            for (uint32_t i = 0; i < waitSemCount; ++i) {
                auto* s = reinterpret_cast<CfSemaphore*>(pWaitSems[i]);
                unsigned mask;
                VkResult r = cf_route_binary_wait(q, s, 0, mask);
                if (r != VK_SUCCESS) return r;
                if (mask & 1u) waits0[waitCnt0++] = s->real[0];
            }
        }
        VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
        pi.waitSemaphoreCount = waitCnt0;
        pi.pWaitSemaphores = waitCnt0 ? waits0 : nullptr;
        pi.swapchainCount = 1;
        pi.pSwapchains = &sc->real[0];
        pi.pImageIndices = &imgIdx;

        maybe_dump_presented_frame(dev, q, sc, slot);

        // Update AFR frame pacer period estimate on even frames (reject >80ms loading spikes!)
        auto now = std::chrono::steady_clock::now();
        if (dev->hasLastPresent) {
            double dt = std::chrono::duration<double>(now - dev->lastEvenPresentTime).count();
            if (dt > 0.0005 && dt < 0.08) {
                dev->emaEvenPeriodSec = (dev->emaEvenPeriodSec == 0.0) ? dt : (0.85 * dev->emaEvenPeriodSec + 0.15 * dt);
            }
        }
        dev->lastEvenPresentTime = now;
        dev->lastPresentTime = now;
        dev->hasLastPresent = true;

        VkResult r;
        {
            std::lock_guard<std::mutex> wlk(sc->wsiMutex);
            r = dev->radv[0].vkQueuePresentKHR(q->real[0], &pi);
        }
        cf_probe_afr_frame_cost(dev, sc, imgIdx);
        if (dev->hasDeferredItems.load(std::memory_order_relaxed)) {
            cf_seal_and_sweep_deferred(dev, q, false);
        }
        if (r == VK_ERROR_DEVICE_LOST) return cf_device_lost(dev, "present", 0, r);
        if (asyncPacedMode && r != VK_SUCCESS) sc->pendingResult.store(r);
        if (dev->lost.load()) return VK_ERROR_DEVICE_LOST;
        return (r != VK_SUCCESS) ? r : prevOddRes;
    }

    // Case 2: AFR Odd Frame (GPU1) OR SFR Frame (GPU0 top + GPU1 bottom)!
    const bool isSfr = (slotOwnerGpu == -1);

    constexpr uint32_t MAX_STACK_SEMS = 16;
    VkSemaphore w1Stack[MAX_STACK_SEMS], w0Stack[MAX_STACK_SEMS];
    VkPipelineStageFlags st1Stack[MAX_STACK_SEMS], st0Stack[MAX_STACK_SEMS];
    uint32_t maxSems = waitSemCount + 2;
    CfArena overflowArena;
    VkSemaphore* waits1 = (maxSems <= MAX_STACK_SEMS) ? w1Stack : overflowArena.alloc<VkSemaphore>(maxSems);
    VkPipelineStageFlags* stages1 = (maxSems <= MAX_STACK_SEMS) ? st1Stack : overflowArena.alloc<VkPipelineStageFlags>(maxSems);
    VkSemaphore* waits0 = (maxSems <= MAX_STACK_SEMS) ? w0Stack : overflowArena.alloc<VkSemaphore>(maxSems);
    VkPipelineStageFlags* stages0 = (maxSems <= MAX_STACK_SEMS) ? st0Stack : overflowArena.alloc<VkPipelineStageFlags>(maxSems);
    uint32_t w1Cnt = 0, w0Cnt = 0;

    for (uint32_t i = 0; i < waitSemCount; ++i) {
        auto* s = reinterpret_cast<CfSemaphore*>(pWaitSems[i]);
        unsigned mask;
        VkResult r = cf_route_binary_wait(q, s, isSfr ? -1 : 1, mask);
        if (r != VK_SUCCESS) return r;
        if (mask & 2u) {
            waits1[w1Cnt] = s->real[1];
            stages1[w1Cnt++] = VK_PIPELINE_STAGE_TRANSFER_BIT;
        }
        if (mask & 1u) {
            waits0[w0Cnt] = s->real[0];
            stages0[w0Cnt++] = VK_PIPELINE_STAGE_TRANSFER_BIT;
        }
    }

    if (isSfr) {
        const uint32_t H = sc->extent.height;
        const uint32_t yOff = std::min(slot.frameSplitY, H - 1);
        if (slot.recordedReleaseSplitY != yOff) {
            VkResult rec1 = record_slot_release_cb1(dev, sc, slot, imgIdx, yOff);
            if (rec1 != VK_SUCCESS) return cf_device_lost(dev, "record frame release", 1, rec1);
        }
        if (slot.sdma.active) {
            size_t copyBytes = (size_t)(H - yOff) * sc->extent.width * format_bpp(sc->format);
            cf_sdma_update_slot_bytes(dev, slot, copyBytes);
        }
        if (slot.recordedCopySplitY != yOff) {
            VkResult rec0 = record_slot_copy_cb0(dev, sc, slot, imgIdx, yOff);
            if (rec0 != VK_SUCCESS) return cf_device_lost(dev, "record frame copy", 0, rec0);
        }
    }

    // Step 1 on GPU1: local VRAM detile (when SDMA active) or DMA copy-out -> signal SYNC_FD!
    VkSubmitInfo si1{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si1.waitSemaphoreCount = w1Cnt;
    si1.pWaitSemaphores = w1Cnt ? waits1 : nullptr;
    si1.pWaitDstStageMask = w1Cnt ? stages1 : nullptr;
    si1.commandBufferCount = 1;
    si1.pCommandBuffers = &slot.releaseCb1;
    si1.signalSemaphoreCount = 1;
    si1.pSignalSemaphores = &slot.handoffSem1;

    const auto& cfg = cf_get_config();
    VkResult r1 = dev->radv[1].vkQueueSubmit(q->real[1], 1, &si1, VK_NULL_HANDLE);
    if (r1 != VK_SUCCESS) return cf_device_lost(dev, "submit frame release", 1, r1);
    VkResult handoff = slot.sdma.active
        ? cf_sdma_submit_handoff(dev, q, slot)
        : cf_transfer_signal(dev, q, 1, slot.handoffSem1, slot.handoffSem0);
    if (handoff != VK_SUCCESS) return handoff;

    // Pipelined AFR overlap: GPU1 detile + dual-GPU async SDMA are already running in hardware!
    if (!isSfr && !sc->directPeerActive && cfg.afr_overlap_copy && (slot.sdma.active || !cfg.afr_pace) &&
        cfg.dump_frame < 0 && sc->slots.size() >= 4) {
        q->pendingPresent = sc;
        sc->pendingOddImgIdx = imgIdx;
        sc->pendingOddQueue = q;
        if (dev->hasDeferredItems.load(std::memory_order_relaxed)) {
            cf_seal_and_sweep_deferred(dev, q, false);
        }
        auto now = std::chrono::steady_clock::now();
        const bool doPace = cfg.afr_pace && dev->emaEvenPeriodSec > 0.0012 && dev->hasLastPresent;
        const auto evenT = dev->lastEvenPresentTime;
        const double evenPeriod = dev->emaEvenPeriodSec;
        dev->lastPresentTime = now;
        dev->hasLastPresent = true;

        if (asyncPacedMode) {
            // Schedule true-T/2 flush on CfAsyncQueueWorker:
            // Poll hardware soDone[0] syncobj at T/2 so we NEVER queue an unsignaled cross-GPU
            // handoffSem0 wait onto GPU0's single GFX ring ahead of Even Frame 2k+2's 3D passes!
            const int64_t sdmaUs = (slot.sdma.active && slot.sdma.numStages >= 2) ? 1380 : 1820;
            auto sdmaDone = now + std::chrono::microseconds(sdmaUs);
            if (doPace) {
                auto paceTarget = evenT + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                    std::chrono::duration<double>(evenPeriod * (double)cfg.pace_factor));
                if (outPaceDeadline) *outPaceDeadline = std::max(paceTarget, sdmaDone);
            } else if (outPaceDeadline) {
                *outPaceDeadline = sdmaDone;
            }
            q->asyncWorker.oddAwaitingGpu0Submit = false;
            q->asyncWorker.pendingPresentFallbackDeadline = now + std::chrono::milliseconds(16);
            return dev->lost.load() ? VK_ERROR_DEVICE_LOST : VK_SUCCESS;
        }
        return dev->lost.load() ? VK_ERROR_DEVICE_LOST : prevOddRes;
    }

    waits0[w0Cnt] = slot.handoffSem0;
    stages0[w0Cnt++] = VK_PIPELINE_STAGE_TRANSFER_BIT;
    if (slot.wsiAcquirePending && slot.wsiAcquireSem0) {
        waits0[w0Cnt] = slot.wsiAcquireSem0;
        stages0[w0Cnt] = VK_PIPELINE_STAGE_TRANSFER_BIT;
        w0Cnt++;
        slot.wsiAcquirePending = false;
    }

    VkResult reset = dev->radv[0].vkResetFences(dev->real[0], 1, &slot.copyDoneFence0);
    if (reset != VK_SUCCESS) return cf_device_lost(dev, "reset copy fence", 0, reset);
    VkSubmitInfo si0{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si0.waitSemaphoreCount = w0Cnt;
    si0.pWaitSemaphores = w0Cnt ? waits0 : nullptr;
    si0.pWaitDstStageMask = w0Cnt ? stages0 : nullptr;
    si0.commandBufferCount = 1;
    si0.pCommandBuffers = &slot.copyCb0;
    si0.signalSemaphoreCount = 1;
    si0.pSignalSemaphores = &slot.copyDoneSem0;
    VkResult r0 = dev->radv[0].vkQueueSubmit(q->real[0], 1, &si0, slot.copyDoneFence0);
    if (r0 != VK_SUCCESS) return cf_device_lost(dev, "submit frame copy", 0, r0);
    slot.copyInFlight = true;

    maybe_dump_presented_frame(dev, q, sc, slot);

    VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores = &slot.copyDoneSem0;
    pi.swapchainCount = 1;
    pi.pSwapchains = &sc->real[0];
    pi.pImageIndices = &imgIdx;

    VkResult rp;
    {
        std::lock_guard<std::mutex> wlk(sc->wsiMutex);
        rp = dev->radv[0].vkQueuePresentKHR(q->real[0], &pi);
    }
    cf_probe_afr_frame_cost(dev, sc, imgIdx);
    if (dev->hasDeferredItems.load(std::memory_order_relaxed)) {
        cf_seal_and_sweep_deferred(dev, q, false);
    }
    dev->lastPresentTime = std::chrono::steady_clock::now();
    dev->hasLastPresent = true;
    if (rp == VK_ERROR_DEVICE_LOST) return cf_device_lost(dev, "present", 0, rp);
    if (asyncPacedMode && rp != VK_SUCCESS) sc->pendingResult.store(rp);
    if (dev->lost.load()) return VK_ERROR_DEVICE_LOST;
    return (rp != VK_SUCCESS) ? rp : prevOddRes;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkQueuePresentKHR(VkQueue queue, const VkPresentInfoKHR* pPresentInfo) {
    CfScopedTimer _presTimer(&g_cpuPresentNs);
    g_cpuFrameCount.fetch_add(1, std::memory_order_relaxed);
    auto* q = reinterpret_cast<CfQueue*>(queue);
    auto* dev = q->dev;

    if (dev->lost.load()) return VK_ERROR_DEVICE_LOST;
    if (pPresentInfo->swapchainCount == 0) return VK_SUCCESS;
    dev->presentThreadTid.store(cf_current_tid(), std::memory_order_relaxed);
    if (dev->hasPeer && dev->mode != CfMode::SINGLE) {
        cf_set_low_timerslack_once();
    }

    auto* sc = reinterpret_cast<CfSwapchain*>(pPresentInfo->pSwapchains[0]);
    const uint32_t imgIdx = pPresentInfo->pImageIndices[0];
    auto& slot = sc->slots[imgIdx];
    const auto& cfg = cf_get_config();

    // Fast Zero-Sleep Async Present + True-T/2 Background Pacer Path!
    if (q->asyncWorker.active && cfg.dump_frame < 0 &&
        pPresentInfo->pResults == nullptr && pPresentInfo->swapchainCount == 1 &&
        pPresentInfo->pNext == nullptr) {
        VkResult prevOddRes = sc->pendingResult.exchange(VK_SUCCESS);
        if (prevOddRes < 0) {
            cf_drain_async_queue(q, true);
            return prevOddRes;
        }
        const int slotOwner = (!sc->peerReady) ? 0 : slot.ownerGpu;
        dev->telemetry.totalFrames.fetch_add(1, std::memory_order_relaxed);
        if (slotOwner == 0)      dev->telemetry.gpu0Frames.fetch_add(1, std::memory_order_relaxed);
        else if (slotOwner == -1) dev->telemetry.sfrFrames.fetch_add(1, std::memory_order_relaxed);
        else                     dev->telemetry.gpu1Frames.fetch_add(1, std::memory_order_relaxed);

        // Advance AFR target GPU immediately so Unity's GfxDeviceWorker can start acquiring & recording
        // the next frame on the alternate GPU with zero wait!
        if (slotOwner != -1 && sc->peerReady && dev->mode == CfMode::AFR) {
            cf_afr_advance_gpu(dev);
        }

        auto& aw = q->asyncWorker;
        uint64_t ticket = 0;
        {
            std::unique_lock<std::mutex> alk(aw.mtx);
            aw.cvDone.wait(alk, [&]() {
                return (aw.submitTicket.load(std::memory_order_relaxed) -
                        aw.doneTicket.load(std::memory_order_relaxed)) < CfQueue::AsyncWorker::kRingSize;
            });
            ticket = aw.submitTicket.load(std::memory_order_relaxed) + 1;
            auto& cmd = aw.ring[(ticket - 1) % CfQueue::AsyncWorker::kRingSize];
            cmd.kind = CfQueue::AsyncCmdKind::Present;
            cmd.ticket = ticket;
            cmd.sc = sc;
            cmd.imgIdx = imgIdx;
            cmd.slotOwnerGpu = slotOwner;
            cmd.presentWaits.assign(pPresentInfo->pWaitSemaphores,
                                    pPresentInfo->pWaitSemaphores + pPresentInfo->waitSemaphoreCount);
            for (uint32_t i = 0; i < pPresentInfo->waitSemaphoreCount; ++i) {
                cf_stamp_async_ticket(reinterpret_cast<CfSemaphore*>(pPresentInfo->pWaitSemaphores[i]), q, ticket);
            }
            aw.submitTicket.store(ticket, std::memory_order_release);
        }
        aw.cvWork.notify_one();
        cf_report_telemetry_if_due(dev);
        return dev->lost.load() ? VK_ERROR_DEVICE_LOST : prevOddRes;
    }

    // Synchronous fallback path (SINGLE mode, D500_CF_ASYNC_QUEUE=0, frame dump, or multi-swapchain/pResults)
    cf_drain_async_queue(q, false);
    std::unique_lock<std::mutex> lock(q->submitMutex);
    if (dev->lost.load()) return VK_ERROR_DEVICE_LOST;

    VkResult prevChk = sc->pendingResult.load();
    if (prevChk < 0) {
        sc->pendingResult.store(VK_SUCCESS);
        if (pPresentInfo->pResults) pPresentInfo->pResults[0] = prevChk;
        return prevChk;
    }

    const int slotOwner = (!sc->peerReady) ? 0 : slot.ownerGpu;
    const bool isSfr = (slotOwner == -1);
    dev->telemetry.totalFrames.fetch_add(1, std::memory_order_relaxed);
    if (slotOwner == 0) dev->telemetry.gpu0Frames.fetch_add(1, std::memory_order_relaxed);
    else if (isSfr)     dev->telemetry.sfrFrames.fetch_add(1, std::memory_order_relaxed);
    else                dev->telemetry.gpu1Frames.fetch_add(1, std::memory_order_relaxed);

    const auto savedEvenT = dev->lastEvenPresentTime;
    const double savedEvenPeriod = dev->emaEvenPeriodSec;
    const bool hadLastPresent = dev->hasLastPresent;

    VkResult outRes = cf_present_locked(dev, q, sc, imgIdx, slotOwner,
                                        pPresentInfo->waitSemaphoreCount, pPresentInfo->pWaitSemaphores,
                                        false, nullptr);
    if (pPresentInfo->pResults) pPresentInfo->pResults[0] = outRes;
    if (outRes == VK_ERROR_DEVICE_LOST) return outRes;

    if (!isSfr && sc->peerReady && dev->mode == CfMode::AFR) {
        cf_afr_advance_gpu(dev);
    }
    cf_report_telemetry_if_due(dev);
    const bool deferredOdd = (q->pendingPresent == sc);
    lock.unlock();

    if (deferredOdd && cfg.afr_pace && savedEvenPeriod > 0.0015 && hadLastPresent && outRes >= 0) {
        auto now = std::chrono::steady_clock::now();
        double cpuElapsedSec = std::chrono::duration<double>(now - savedEvenT).count();
        double midSec  = savedEvenPeriod * (double)cfg.pace_factor;
        double safeSec = savedEvenPeriod - 1.35 * std::max(0.0, cpuElapsedSec);
        double waitSec = std::min(midSec, safeSec);
        if (waitSec > cpuElapsedSec + 0.00015) {
            auto target = savedEvenT + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                std::chrono::duration<double>(waitSec));
            if (target > now) {
                std::this_thread::sleep_until(target);
            }
        }
    }
    return outRes;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkGetDeviceGroupPresentCapabilitiesKHR(
    VkDevice device, VkDeviceGroupPresentCapabilitiesKHR* pCaps) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    return dev->radv[0].vkGetDeviceGroupPresentCapabilitiesKHR(dev->real[0], pCaps);
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkGetDeviceGroupSurfacePresentModesKHR(
    VkDevice device, VkSurfaceKHR surface, VkDeviceGroupPresentModeFlagsKHR* pModes) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    return dev->radv[0].vkGetDeviceGroupSurfacePresentModesKHR(dev->real[0], surface, pModes);
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkGetPhysicalDevicePresentRectanglesKHR(
    VkPhysicalDevice physicalDevice, VkSurfaceKHR surface, uint32_t* pRectCount, VkRect2D* pRects) {
    auto* pd = reinterpret_cast<CfPhysicalDevice*>(physicalDevice);
    return pd->inst->radv.vkGetPhysicalDevicePresentRectanglesKHR(pd->real[0], surface, pRectCount, pRects);
}
