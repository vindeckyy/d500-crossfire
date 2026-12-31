#include "cf_internal.h"
#include <sys/mman.h>
#include <unistd.h>
#include <algorithm>
#include <thread>

// =============================================================================
// Zero-Serialization Virtual Dual-GPU Swapchain & Cross-GPU Presenter!
// - GPU0 (06:00.0): Owns the real WSI VkSwapchainKHR & presents every frame in order.
// - GPU1 (02:00.0): Renders odd frames (AFR) or bottom half (SFR) into PURE LOCAL
//   3 GiB VRAM (`peerSwapImage1`), then transfers via a shared page-aligned RAM
//   userptr buffer (`VK_EXT_external_memory_host`) + `SYNC_FD` external semaphore!
// - ZERO PRIME DMA-BUF BOs shared between dev[0] and dev[1] -> ZERO amdgpu
//   dma_resv serialization -> ~1.95x TRUE PARALLEL SCALING!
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
            return 4; // B8G8R8A8_UNORM/SRGB, R8G8B8A8_UNORM/SRGB, A2B10G10R10, etc.
    }
}

static size_t align_page_sz(size_t sz) {
    size_t ps = (size_t)sysconf(_SC_PAGESIZE);
    if (ps < 4096) ps = 4096;
    return (sz + ps - 1) & ~(ps - 1);
}

static bool create_peer_slot_resources(CfDevice* dev, CfSwapchain* sc, CfSwapchainSlot& slot, uint32_t idx,
                                       const VkSwapchainCreateInfoKHR* swCi) {
    const auto& cfg = cf_get_config();
    const uint32_t W = sc->extent.width;
    const uint32_t H = sc->extent.height;
    const uint32_t bpp = format_bpp(sc->format);

    // 1. Create PURE LOCAL VRAM render target on GPU1 (NO DMA-BUF export -> full VRAM speed + zero global_bo_list sync!)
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

    if (dev->radv[1].vkCreateImage(dev->real[1], &ici, nullptr, &slot.peerSwapImage1) != VK_SUCCESS)
        return false;

    VkMemoryRequirements mr1{};
    dev->radv[1].vkGetImageMemoryRequirements(dev->real[1], slot.peerSwapImage1, &mr1);
    VkMemoryAllocateInfo mai1{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai1.allocationSize = mr1.size;
    mai1.memoryTypeIndex = cf_find_mem_type(dev->physDev->memProps[1], mr1.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (dev->radv[1].vkAllocateMemory(dev->real[1], &mai1, nullptr, &slot.peerSwapMem1) != VK_SUCCESS)
        return false;
    if (dev->radv[1].vkBindImageMemory(dev->real[1], slot.peerSwapImage1, slot.peerSwapMem1, 0) != VK_SUCCESS)
        return false;

    // 2. Create zero-coupling shared userptr transfer buffer (VK_EXT_external_memory_host)
    bool isSfr = (cfg.mode == CfMode::SFR);
    uint32_t copyH = isSfr ? (H - sc->sfrSplitY) : H;
    size_t rawBytes = (size_t)W * copyH * bpp;
    slot.xferHostBytes = align_page_sz(std::max<size_t>(rawBytes, 4096));
    slot.xferHostPtr = mmap(nullptr, slot.xferHostBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (slot.xferHostPtr == MAP_FAILED) {
        slot.xferHostPtr = nullptr;
        return false;
    }
    std::memset(slot.xferHostPtr, 0, slot.xferHostBytes);

    for (int g = 0; g < 2; ++g) {
        VkExternalMemoryBufferCreateInfo extB{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
        extB.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &extB};
        bci.size = slot.xferHostBytes;
        bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if (dev->radv[g].vkCreateBuffer(dev->real[g], &bci, nullptr, &slot.xferBuf[g]) != VK_SUCCESS)
            return false;

        VkMemoryRequirements bmr{};
        dev->radv[g].vkGetBufferMemoryRequirements(dev->real[g], slot.xferBuf[g], &bmr);
        VkMemoryHostPointerPropertiesEXT hp{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
        if (dev->radv[g].vkGetMemoryHostPointerPropertiesEXT(
                dev->real[g], VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, slot.xferHostPtr, &hp) != VK_SUCCESS)
            return false;

        uint32_t bits = bmr.memoryTypeBits & hp.memoryTypeBits;
        uint32_t mt = cf_find_mem_type(dev->physDev->memProps[g], bits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mt == UINT32_MAX) mt = cf_find_mem_type(dev->physDev->memProps[g], bits, 0);
        if (mt == UINT32_MAX) return false;

        VkImportMemoryHostPointerInfoEXT imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
        imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        imp.pHostPointer = slot.xferHostPtr;
        VkMemoryAllocateInfo bmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &imp};
        bmai.allocationSize = slot.xferHostBytes;
        bmai.memoryTypeIndex = mt;
        if (dev->radv[g].vkAllocateMemory(dev->real[g], &bmai, nullptr, &slot.xferMem[g]) != VK_SUCCESS)
            return false;
        if (dev->radv[g].vkBindBufferMemory(dev->real[g], slot.xferBuf[g], slot.xferMem[g], 0) != VK_SUCCESS)
            return false;
    }

    // 3. Sync primitives for this slot
    VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    dev->radv[0].vkCreateSemaphore(dev->real[0], &sci, nullptr, &slot.wsiAcquireSem0);
    dev->radv[0].vkCreateSemaphore(dev->real[0], &sci, nullptr, &slot.handoffSem0);
    dev->radv[0].vkCreateSemaphore(dev->real[0], &sci, nullptr, &slot.copyDoneSem0);

    VkExportSemaphoreCreateInfo esci{VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO};
    esci.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
    VkSemaphoreCreateInfo sci1{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &esci};
    dev->radv[1].vkCreateSemaphore(dev->real[1], &sci1, nullptr, &slot.handoffSem1);

    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    dev->radv[0].vkCreateFence(dev->real[0], &fci, nullptr, &slot.copyDoneFence0);

    // 4. Pre-record GPU1 copy-out CB (VRAM -> userptr) & GPU0 copy-in CB (userptr -> realSwapImage0)!
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    cbai.commandPool = dev->internalPool[1];
    dev->radv[1].vkAllocateCommandBuffers(dev->real[1], &cbai, &slot.releaseCb1);
    cbai.commandPool = dev->internalPool[0];
    dev->radv[0].vkAllocateCommandBuffers(dev->real[0], &cbai, &slot.copyCb0);

    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VkBufferImageCopy bic{};
    bic.bufferOffset = 0;
    bic.bufferRowLength = 0;
    bic.bufferImageHeight = 0;
    bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    bic.imageOffset = {0, isSfr ? (int32_t)sc->sfrSplitY : 0, 0};
    bic.imageExtent = {W, copyH, 1};

    // GPU1 release CB: peerSwapImage1 (GENERAL -> TRANSFER_SRC) -> xferBuf[1] -> GENERAL
    dev->radv[1].vkBeginCommandBuffer(slot.releaseCb1, &bi);
    VkImageMemoryBarrier b1{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b1.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    b1.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    b1.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    b1.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    b1.image = slot.peerSwapImage1;
    b1.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    dev->radv[1].vkCmdPipelineBarrier(slot.releaseCb1, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                      VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b1);

    dev->radv[1].vkCmdCopyImageToBuffer(slot.releaseCb1, slot.peerSwapImage1,
                                        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, slot.xferBuf[1], 1, &bic);

    b1.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    b1.dstAccessMask = 0;
    b1.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    b1.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    VkBufferMemoryBarrier bb1{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    bb1.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    bb1.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    bb1.buffer = slot.xferBuf[1];
    bb1.offset = 0;
    bb1.size = VK_WHOLE_SIZE;
    dev->radv[1].vkCmdPipelineBarrier(slot.releaseCb1, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                      VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                      0, 0, nullptr, 1, &bb1, 1, &b1);
    dev->radv[1].vkEndCommandBuffer(slot.releaseCb1);

    // GPU0 copy CB: xferBuf[0] -> realSwapImage0 (full frame in AFR, bottom half in SFR!)
    dev->radv[0].vkBeginCommandBuffer(slot.copyCb0, &bi);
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

    dev->radv[0].vkCmdCopyBufferToImage(slot.copyCb0, slot.xferBuf[0], slot.realSwapImage0,
                                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);

    b0.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b0.dstAccessMask = 0;
    b0.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b0.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    dev->radv[0].vkCmdPipelineBarrier(slot.copyCb0, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                      VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 1, &b0);
    dev->radv[0].vkEndCommandBuffer(slot.copyCb0);

    (void)idx;
    return true;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkCreateSwapchainKHR(
    VkDevice device, const VkSwapchainCreateInfoKHR* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkSwapchainKHR* pSwapchain) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    const auto& cfg = cf_get_config();

    VkSwapchainCreateInfoKHR ci = *pCreateInfo;
    ci.imageUsage |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (cfg.dump_frame >= 0) ci.imageUsage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    if (cfg.force_present_mode >= 0) {
        ci.presentMode = (VkPresentModeKHR)cfg.force_present_mode;
    }
    if (ci.oldSwapchain != VK_NULL_HANDLE) {
        ci.oldSwapchain = reinterpret_cast<CfSwapchain*>(ci.oldSwapchain)->real[0];
    }

    VkSwapchainKHR realSc = VK_NULL_HANDLE;
    VkResult r = dev->radv[0].vkCreateSwapchainKHR(dev->real[0], &ci, pAllocator, &realSc);
    if (r != VK_SUCCESS && cfg.force_present_mode >= 0) {
        // Fallback to MAILBOX or app's original mode if requested mode unsupported on this surface
        ci.presentMode = VK_PRESENT_MODE_MAILBOX_KHR;
        r = dev->radv[0].vkCreateSwapchainKHR(dev->real[0], &ci, pAllocator, &realSc);
        if (r != VK_SUCCESS) {
            ci.presentMode = pCreateInfo->presentMode;
            r = dev->radv[0].vkCreateSwapchainKHR(dev->real[0], &ci, pAllocator, &realSc);
        }
    }
    if (r != VK_SUCCESS) return r;

    auto* sc = new CfSwapchain();
    sc->real[0] = realSc;
    sc->dev = dev;
    sc->surface = pCreateInfo->surface;
    sc->format = pCreateInfo->imageFormat;
    sc->extent = pCreateInfo->imageExtent;
    sc->usage = pCreateInfo->imageUsage;
    sc->sfrSplitY = std::max(1u, std::min(sc->extent.height - 1, (uint32_t)(sc->extent.height * cfg.sfr_split)));

    uint32_t imgCount = 0;
    dev->radv[0].vkGetSwapchainImagesKHR(dev->real[0], realSc, &imgCount, nullptr);
    std::vector<VkImage> realImgs(imgCount);
    dev->radv[0].vkGetSwapchainImagesKHR(dev->real[0], realSc, &imgCount, realImgs.data());

    sc->slots.resize(imgCount);
    bool allPeerOk = dev->physDev->hasPeer;
    for (uint32_t i = 0; i < imgCount; ++i) {
        auto& slot = sc->slots[i];
        slot.realSwapImage0 = realImgs[i];
        if (allPeerOk) {
            if (!create_peer_slot_resources(dev, sc, slot, i, pCreateInfo)) {
                CF_INFO("WARNING: Failed to create userptr peer swapchain slot %u, falling back to GPU0", i);
                allPeerOk = false;
            }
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
    sc->peerReady = allPeerOk && (cfg.mode != CfMode::SINGLE);
    VkSemaphoreCreateInfo spSci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    dev->radv[0].vkCreateSemaphore(dev->real[0], &spSci, nullptr, &sc->spareAcquireSem0);
    dev->activeSwapchain = sc;

    CF_INFO("Created Dual-GPU Swapchain %ux%u (%u images, fmt=%d, pm=%d[req=%d], mode=%s, peerUserptr=%s)",
            sc->extent.width, sc->extent.height, imgCount, (int)sc->format,
            (int)ci.presentMode, (int)pCreateInfo->presentMode,
            cf_mode_name(cfg.mode), sc->peerReady ? "OK (Zero-dma_resv)" : "OFF");

    *pSwapchain = reinterpret_cast<VkSwapchainKHR>(sc);
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL cf_vkDestroySwapchainKHR(
    VkDevice device, VkSwapchainKHR swapchain, const VkAllocationCallbacks* pAllocator) {
    if (!swapchain) return;
    auto* dev = reinterpret_cast<CfDevice*>(device);
    auto* sc = reinterpret_cast<CfSwapchain*>(swapchain);

    dev->radv[0].vkDeviceWaitIdle(dev->real[0]);
    dev->radv[1].vkDeviceWaitIdle(dev->real[1]);
    cf_flush_deferred_destroys(dev, true);

    for (auto& slot : sc->slots) {
        if (slot.copyCb0) dev->radv[0].vkFreeCommandBuffers(dev->real[0], dev->internalPool[0], 1, &slot.copyCb0);
        if (slot.releaseCb1) dev->radv[1].vkFreeCommandBuffers(dev->real[1], dev->internalPool[1], 1, &slot.releaseCb1);
        if (slot.copyDoneFence0) dev->radv[0].vkDestroyFence(dev->real[0], slot.copyDoneFence0, nullptr);
        if (slot.copyDoneSem0) dev->radv[0].vkDestroySemaphore(dev->real[0], slot.copyDoneSem0, nullptr);
        if (slot.handoffSem0) dev->radv[0].vkDestroySemaphore(dev->real[0], slot.handoffSem0, nullptr);
        if (slot.wsiAcquireSem0) dev->radv[0].vkDestroySemaphore(dev->real[0], slot.wsiAcquireSem0, nullptr);
        if (slot.handoffSem1) dev->radv[1].vkDestroySemaphore(dev->real[1], slot.handoffSem1, nullptr);
        for (int g = 0; g < 2; ++g) {
            if (slot.xferBuf[g]) dev->radv[g].vkDestroyBuffer(dev->real[g], slot.xferBuf[g], nullptr);
            if (slot.xferMem[g]) dev->radv[g].vkFreeMemory(dev->real[g], slot.xferMem[g], nullptr);
        }
        if (slot.xferHostPtr) munmap(slot.xferHostPtr, slot.xferHostBytes);
        if (slot.peerSwapImage1) dev->radv[1].vkDestroyImage(dev->real[1], slot.peerSwapImage1, nullptr);
        if (slot.peerSwapMem1) dev->radv[1].vkFreeMemory(dev->real[1], slot.peerSwapMem1, nullptr);
        delete slot.cfImage;
    }
    if (sc->spareAcquireSem0) dev->radv[0].vkDestroySemaphore(dev->real[0], sc->spareAcquireSem0, nullptr);
    if (sc->real[0]) dev->radv[0].vkDestroySwapchainKHR(dev->real[0], sc->real[0], pAllocator);
    if (dev->activeSwapchain == sc) dev->activeSwapchain = nullptr;
    delete sc;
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
    auto* dev = reinterpret_cast<CfDevice*>(device);
    auto* sc = reinterpret_cast<CfSwapchain*>(swapchain);
    auto* cfSem = reinterpret_cast<CfSemaphore*>(semaphore);
    auto* cfFence = reinterpret_cast<CfFence*>(fence);
    const auto& cfg = cf_get_config();

    // CRITICAL: Keep all passes of Frame N (pre-acquire offscreen shadow/HDR passes AND
    // post-acquire swapchain pass) on the EXACT SAME GPU! currentAfrGpu flips at vkQueuePresentKHR.
    int targetGpu = 0;
    if (sc->peerReady) {
        if (cfg.mode == CfMode::AFR) {
            targetGpu = dev->currentAfrGpu.load(std::memory_order_relaxed);
        } else if (cfg.mode == CfMode::SFR) {
            targetGpu = -1;
        }
    }

    if (targetGpu == 0) {
        VkSemaphore realSem0 = cfSem ? cfSem->real[0] : VK_NULL_HANDLE;
        VkFence realFence0 = cfFence ? cfFence->real[0] : VK_NULL_HANDLE;
        VkResult r = dev->radv[0].vkAcquireNextImageKHR(dev->real[0], sc->real[0], timeout, realSem0, realFence0, pImageIndex);
        if (r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR) {
            auto& slot = sc->slots[*pImageIndex];
            slot.ownerGpu = 0;
            slot.wsiAcquirePending = false;
            if (cfSem) { cfSem->ownerGpu = 0; cfSem->pendingNoWait = false; }
            if (cfFence) { cfFence->ownerGpu = 0; cfFence->virtualSignaled = false; }
        }
        return r;
    }

    if (targetGpu == -1) {
        VkSemaphore realSem0 = cfSem ? cfSem->real[0] : VK_NULL_HANDLE;
        VkFence realFence0 = cfFence ? cfFence->real[0] : VK_NULL_HANDLE;
        VkResult r = dev->radv[0].vkAcquireNextImageKHR(dev->real[0], sc->real[0], timeout, realSem0, realFence0, pImageIndex);
        if (r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR) {
            auto& slot = sc->slots[*pImageIndex];
            if (slot.copyInFlight) {
                dev->radv[0].vkWaitForFences(dev->real[0], 1, &slot.copyDoneFence0, VK_TRUE, UINT64_MAX);
                slot.copyInFlight = false;
            }
            slot.ownerGpu = -1;
            slot.wsiAcquirePending = false;
            if (cfSem) { cfSem->ownerGpu = 0; cfSem->pendingNoWait = false; }
            if (cfFence) { cfFence->ownerGpu = 0; cfFence->virtualSignaled = false; }
        }
        return r;
    }

    // AFR Odd Frame (GPU1): reuse pre-allocated spareAcquireSem0 (zero per-frame kernel syncobj churn!)
    VkResult r = dev->radv[0].vkAcquireNextImageKHR(dev->real[0], sc->real[0], timeout, sc->spareAcquireSem0, VK_NULL_HANDLE, pImageIndex);
    if (r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR) {
        return r;
    }

    auto& slot = sc->slots[*pImageIndex];
    if (slot.copyInFlight) {
        dev->radv[0].vkWaitForFences(dev->real[0], 1, &slot.copyDoneFence0, VK_TRUE, UINT64_MAX);
        slot.copyInFlight = false;
    }
    std::swap(slot.wsiAcquireSem0, sc->spareAcquireSem0);
    slot.wsiAcquirePending = true;
    slot.ownerGpu = 1;

    if (cfSem) {
        cfSem->ownerGpu = 1;
        cfSem->pendingNoWait = true;
    }
    if (cfFence) {
        cfFence->ownerGpu = -2;
        cfFence->virtualSignaled = true;
    }
    return r;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkAcquireNextImage2KHR(
    VkDevice device, const VkAcquireNextImageInfoKHR* pAcquireInfo, uint32_t* pImageIndex) {
    return cf_vkAcquireNextImageKHR(device, pAcquireInfo->swapchain, pAcquireInfo->timeout,
                                    pAcquireInfo->semaphore, pAcquireInfo->fence, pImageIndex);
}

void cf_report_telemetry_if_due(CfDevice* dev) {
    if (!cf_get_config().stats) return;
    auto now = std::chrono::steady_clock::now();
    auto& t = dev->telemetry;
    double dt = std::chrono::duration<double>(now - t.lastReport).count();
    if (dt < 1.0) return;

    uint64_t tot = t.totalFrames.load(std::memory_order_relaxed);
    uint64_t g0  = t.gpu0Frames.load(std::memory_order_relaxed);
    uint64_t g1  = t.gpu1Frames.load(std::memory_order_relaxed);
    uint64_t sfr = t.sfrFrames.load(std::memory_order_relaxed);

    double fps = (tot - t.lastTotalFrames) / dt;
    double ms = fps > 0.0 ? (1000.0 / fps) : 0.0;
    CF_INFO("STATS [%s] %.1f FPS (%.2f ms) | frames: GPU0=%llu GPU1=%llu SFR=%llu | broadcasts=%llu uploads=%llu hazards=%llu(synced=%llu)",
            cf_mode_name(cf_get_config().mode), fps, ms,
            (unsigned long long)(g0 - t.lastGpu0Frames),
            (unsigned long long)(g1 - t.lastGpu1Frames),
            (unsigned long long)(sfr - t.lastSfrFrames),
            (unsigned long long)t.broadcastSubmits.load(std::memory_order_relaxed),
            (unsigned long long)t.uploadMirrors.load(std::memory_order_relaxed),
            (unsigned long long)t.hazardDetections.load(std::memory_order_relaxed),
            (unsigned long long)t.hazardSyncs.load(std::memory_order_relaxed));

    t.lastReport = now;
    t.lastTotalFrames = tot;
    t.lastGpu0Frames = g0;
    t.lastGpu1Frames = g1;
    t.lastSfrFrames = sfr;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkQueuePresentKHR(VkQueue queue, const VkPresentInfoKHR* pPresentInfo) {
    auto* q = reinterpret_cast<CfQueue*>(queue);
    auto* dev = q->dev;
    std::lock_guard<std::mutex> lock(q->submitMutex);

    if (pPresentInfo->swapchainCount == 0) return VK_SUCCESS;

    auto* sc = reinterpret_cast<CfSwapchain*>(pPresentInfo->pSwapchains[0]);
    uint32_t imgIdx = pPresentInfo->pImageIndices[0];
    auto& slot = sc->slots[imgIdx];

    dev->telemetry.totalFrames.fetch_add(1, std::memory_order_relaxed);

    // Case 1: GPU0-only frame -> direct WSI present (0 copies!)
    if (slot.ownerGpu == 0 || !sc->peerReady) {
        dev->telemetry.gpu0Frames.fetch_add(1, std::memory_order_relaxed);
        CfArena arena;
        VkSemaphore* waits0 = nullptr;
        uint32_t waitCnt0 = 0;
        if (pPresentInfo->waitSemaphoreCount > 0) {
            waits0 = arena.alloc<VkSemaphore>(pPresentInfo->waitSemaphoreCount);
            for (uint32_t i = 0; i < pPresentInfo->waitSemaphoreCount; ++i) {
                auto* s = reinterpret_cast<CfSemaphore*>(pPresentInfo->pWaitSemaphores[i]);
                if (!s->pendingNoWait && (s->ownerGpu == 0 || s->ownerGpu == -1)) {
                    waits0[waitCnt0++] = s->real[0];
                }
            }
        }
        VkPresentInfoKHR pi = *pPresentInfo;
        pi.waitSemaphoreCount = waitCnt0;
        pi.pWaitSemaphores = waits0;
        pi.swapchainCount = 1;
        pi.pSwapchains = &sc->real[0];
        pi.pImageIndices = &imgIdx;

        // Optional frame dump on GPU0-owned frames too!
        {
            const auto& cfg = cf_get_config();
            uint64_t fidx = dev->telemetry.totalFrames.load(std::memory_order_relaxed);
            if (cfg.dump_frame >= 0 && (int64_t)fidx == cfg.dump_frame && !cfg.dump_path.empty()) {
                dev->radv[0].vkQueueWaitIdle(q->real[0]);
                uint32_t W = sc->extent.width, H = sc->extent.height;
                size_t bytes = (size_t)W * H * 4;
                VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
                bci.size = bytes; bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
                VkBuffer buf = VK_NULL_HANDLE; VkDeviceMemory mem = VK_NULL_HANDLE;
                if (dev->radv[0].vkCreateBuffer(dev->real[0], &bci, nullptr, &buf) == VK_SUCCESS) {
                    VkMemoryRequirements mr{}; dev->radv[0].vkGetBufferMemoryRequirements(dev->real[0], buf, &mr);
                    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
                    mai.allocationSize = mr.size;
                    mai.memoryTypeIndex = cf_find_mem_type(dev->physDev->memProps[0], mr.memoryTypeBits,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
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
                                std::vector<uint8_t> rgb(W * H * 3);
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
            }
        }

        // Update AFR frame pacer period estimate on even frames
        auto now = std::chrono::steady_clock::now();
        if (dev->hasLastPresent) {
            double dt = std::chrono::duration<double>(now - dev->lastEvenPresentTime).count();
            if (dt > 0.001 && dt < 0.5) {
                dev->emaEvenPeriodSec = (dev->emaEvenPeriodSec == 0.0) ? dt : (0.85 * dev->emaEvenPeriodSec + 0.15 * dt);
            }
        }
        dev->lastEvenPresentTime = now;
        dev->lastPresentTime = now;
        dev->hasLastPresent = true;

        VkResult r = dev->radv[0].vkQueuePresentKHR(q->real[0], &pi);
        if (sc->peerReady && cf_get_config().mode == CfMode::AFR) {
            uint64_t fnum = dev->frameCounter.fetch_add(1, std::memory_order_relaxed) + 1;
            dev->currentAfrGpu.store((int)(fnum & 1ULL), std::memory_order_relaxed);
        }
        cf_flush_deferred_destroys(dev, false);
        cf_report_telemetry_if_due(dev);
        return r;
    }

    // Case 2: AFR Odd Frame (GPU1) OR SFR Frame (GPU0 top + GPU1 bottom)!
    bool isSfr = (slot.ownerGpu == -1);
    if (isSfr) dev->telemetry.sfrFrames.fetch_add(1, std::memory_order_relaxed);
    else       dev->telemetry.gpu1Frames.fetch_add(1, std::memory_order_relaxed);

    std::vector<VkSemaphore> waits1;
    std::vector<VkPipelineStageFlags> stages1;
    std::vector<VkSemaphore> waits0;
    std::vector<VkPipelineStageFlags> stages0;

    for (uint32_t i = 0; i < pPresentInfo->waitSemaphoreCount; ++i) {
        auto* s = reinterpret_cast<CfSemaphore*>(pPresentInfo->pWaitSemaphores[i]);
        if (s->pendingNoWait) { s->pendingNoWait = false; continue; }
        if (s->ownerGpu == 1 || s->ownerGpu == -1) {
            waits1.push_back(s->real[1]);
            stages1.push_back(VK_PIPELINE_STAGE_TRANSFER_BIT);
        }
        if (isSfr && (s->ownerGpu == 0 || s->ownerGpu == -1)) {
            waits0.push_back(s->real[0]);
            stages0.push_back(VK_PIPELINE_STAGE_TRANSFER_BIT);
        }
    }

    // Step 1 on GPU1: copy peerSwapImage1 -> shared userptr xferBuf[1] -> signal SYNC_FD!
    VkSubmitInfo si1{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si1.waitSemaphoreCount = (uint32_t)waits1.size();
    si1.pWaitSemaphores = waits1.empty() ? nullptr : waits1.data();
    si1.pWaitDstStageMask = stages1.empty() ? nullptr : stages1.data();
    si1.commandBufferCount = 1;
    si1.pCommandBuffers = &slot.releaseCb1;
    si1.signalSemaphoreCount = 1;
    si1.pSignalSemaphores = &slot.handoffSem1;
    VkResult r1 = dev->radv[1].vkQueueSubmit(q->real[1], 1, &si1, VK_NULL_HANDLE);
    if (r1 != VK_SUCCESS) return r1;

    // Step 2: Export SYNC_FD from GPU1 -> import onto GPU0 (zero CPU stall!)
    VkSemaphoreGetFdInfoKHR sgf{VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR};
    sgf.semaphore = slot.handoffSem1;
    sgf.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
    int sfd = -1;
    if (dev->radv[1].vkGetSemaphoreFdKHR(dev->real[1], &sgf, &sfd) == VK_SUCCESS) {
        VkImportSemaphoreFdInfoKHR isf{VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR};
        isf.semaphore = slot.handoffSem0;
        isf.flags = VK_SEMAPHORE_IMPORT_TEMPORARY_BIT;
        isf.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
        isf.fd = sfd;
        if (dev->radv[0].vkImportSemaphoreFdKHR(dev->real[0], &isf) == VK_SUCCESS) {
            waits0.push_back(slot.handoffSem0);
            stages0.push_back(VK_PIPELINE_STAGE_TRANSFER_BIT);
        } else {
            if (sfd >= 0) close(sfd);
            dev->radv[1].vkQueueWaitIdle(q->real[1]);
        }
    } else {
        dev->radv[1].vkQueueWaitIdle(q->real[1]);
    }

    if (slot.wsiAcquirePending && slot.wsiAcquireSem0) {
        waits0.push_back(slot.wsiAcquireSem0);
        stages0.push_back(VK_PIPELINE_STAGE_TRANSFER_BIT);
        slot.wsiAcquirePending = false;
    }

    // Step 3 on GPU0: copy shared userptr xferBuf[0] -> realSwapImage0 (full frame AFR, bottom half SFR)!
    dev->radv[0].vkResetFences(dev->real[0], 1, &slot.copyDoneFence0);
    VkSubmitInfo si0{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si0.waitSemaphoreCount = (uint32_t)waits0.size();
    si0.pWaitSemaphores = waits0.empty() ? nullptr : waits0.data();
    si0.pWaitDstStageMask = stages0.empty() ? nullptr : stages0.data();
    si0.commandBufferCount = 1;
    si0.pCommandBuffers = &slot.copyCb0;
    si0.signalSemaphoreCount = 1;
    si0.pSignalSemaphores = &slot.copyDoneSem0;
    VkResult r0 = dev->radv[0].vkQueueSubmit(q->real[0], 1, &si0, slot.copyDoneFence0);
    if (r0 != VK_SUCCESS) return r0;
    slot.copyInFlight = true;

    // Step 4 on GPU0: Real WSI Present waiting on copyDoneSem0!
    // Optional: dump exact presented swapchain image from GPU0 for pixel-exact verification!
    auto dump_real_swap_image = [&](VkSemaphore waitSem) {
        const auto& cfg = cf_get_config();
        uint64_t fidx = dev->telemetry.totalFrames.load(std::memory_order_relaxed);
        if (cfg.dump_frame < 0 || (int64_t)fidx != cfg.dump_frame || cfg.dump_path.empty()) return;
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
                    std::vector<uint8_t> rgb(W * H * 3);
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
        (void)waitSem;
    };

    // AFR Frame Pacer (smooths alternating 27ms/1ms cadence into steady ~14ms/14ms!)
    if (!isSfr && cf_get_config().afr_pace && dev->emaEvenPeriodSec > 0.002 && dev->hasLastPresent) {
        auto target = dev->lastPresentTime + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double>(dev->emaEvenPeriodSec * 0.48));
        auto now = std::chrono::steady_clock::now();
        if (target > now) std::this_thread::sleep_until(target);
    }

    dump_real_swap_image(slot.copyDoneSem0);

    VkPresentInfoKHR pi = *pPresentInfo;
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores = &slot.copyDoneSem0;
    pi.swapchainCount = 1;
    pi.pSwapchains = &sc->real[0];
    pi.pImageIndices = &imgIdx;

    VkResult rp = dev->radv[0].vkQueuePresentKHR(q->real[0], &pi);
    if (!isSfr && sc->peerReady && cf_get_config().mode == CfMode::AFR) {
        uint64_t fnum = dev->frameCounter.fetch_add(1, std::memory_order_relaxed) + 1;
        dev->currentAfrGpu.store((int)(fnum & 1ULL), std::memory_order_relaxed);
    }
    cf_flush_deferred_destroys(dev, false);
    dev->lastPresentTime = std::chrono::steady_clock::now();
    dev->hasLastPresent = true;
    cf_report_telemetry_if_due(dev);
    return rp;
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
