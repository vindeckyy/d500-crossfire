#include "cf_internal.h"
#include "cf_unwrap_gen.h"

VKAPI_ATTR VkResult VKAPI_CALL cf_vkCreateSampler(
    VkDevice device, const VkSamplerCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkSampler* pSampler) {
    auto* d = reinterpret_cast<CfDevice*>(device);
    if (!pCreateInfo || !pSampler) return VK_ERROR_INITIALIZATION_FAILED;
    VkSamplerCreateInfo sci = *pCreateInfo;
    const int capAniso = cf_get_config().max_aniso;
    if (capAniso > 0 && sci.anisotropyEnable == VK_TRUE) {
        if (capAniso == 1) {
            sci.anisotropyEnable = VK_FALSE;
            sci.maxAnisotropy = 1.0f;
        } else if (sci.maxAnisotropy > static_cast<float>(capAniso)) {
            sci.maxAnisotropy = static_cast<float>(capAniso);
        }
    }
    auto* h = new CfDualHandle{};
    CfArena arena;
    for (int g = 0; g < 2; ++g) {
        auto fn = d->radv[g].vkCreateSampler;
        if (!fn) {
            if (g == 1 && h->real[0] && d->radv[0].vkDestroySampler)
                d->radv[0].vkDestroySampler(d->real[0], reinterpret_cast<VkSampler>(h->real[0]), pAllocator);
            delete h;
            return VK_ERROR_EXTENSION_NOT_PRESENT;
        }
        VkSampler outH = VK_NULL_HANDLE;
        VkResult r = fn(d->real[g], cf_unwrap_VkSamplerCreateInfo(arena, &sci, g), pAllocator, &outH);
        if (r != VK_SUCCESS) {
            if (g == 1 && h->real[0] && d->radv[0].vkDestroySampler)
                d->radv[0].vkDestroySampler(d->real[0], reinterpret_cast<VkSampler>(h->real[0]), pAllocator);
            delete h;
            return r;
        }
        h->real[g] = reinterpret_cast<uint64_t>(outH);
    }
    *pSampler = reinterpret_cast<VkSampler>(h);
    return VK_SUCCESS;
}
#include <sys/mman.h>
#include <algorithm>

// =============================================================================
// Buffers & Images
// =============================================================================

VKAPI_ATTR VkResult VKAPI_CALL cf_vkCreateBuffer(
    VkDevice device, const VkBufferCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkBuffer* pBuffer) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    auto* buf = new CfBuffer();
    buf->dev = dev;
    buf->size = pCreateInfo->size;
    buf->usage = pCreateInfo->usage;

    // Attach HOST_ALLOCATION_BIT_EXT external memory compatibility so ANY buffer can
    // bind cleanly to our shared zero-copy HOST_VISIBLE USERPTR slabs as well as normal VRAM!
    bool alreadyHasExt = false;
    for (auto* p = reinterpret_cast<const VkBaseInStructure*>(pCreateInfo->pNext); p; p = p->pNext) {
        if (p->sType == VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO) {
            alreadyHasExt = true;
            break;
        }
    }

    VkExternalMemoryBufferCreateInfo extBuf{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
    extBuf.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    extBuf.pNext = pCreateInfo->pNext;

    VkBufferCreateInfo bci = *pCreateInfo;
    if (!alreadyHasExt) {
        bci.pNext = &extBuf;
    }

    for (int g = 0; g < 2; ++g) {
        VkResult r = dev->radv[g].vkCreateBuffer(dev->real[g], &bci, pAllocator, &buf->real[g]);
        if (r != VK_SUCCESS && !alreadyHasExt) {
            r = dev->radv[g].vkCreateBuffer(dev->real[g], pCreateInfo, pAllocator, &buf->real[g]);
        }
        if (r != VK_SUCCESS) {
            if (g == 1) dev->radv[0].vkDestroyBuffer(dev->real[0], buf->real[0], pAllocator);
            delete buf;
            return r;
        }
    }
    *pBuffer = reinterpret_cast<VkBuffer>(buf);
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL cf_vkDestroyBuffer(
    VkDevice device, VkBuffer buffer, const VkAllocationCallbacks* pAllocator) {
    if (!buffer) return;
    auto* dev = reinterpret_cast<CfDevice*>(device);
    auto* buf = reinterpret_cast<CfBuffer*>(buffer);
    if (dev->mode != CfMode::SINGLE && dev->hasPeer && !pAllocator) {
        cf_defer_destroy(dev, [dev, buf]() {
            for (int g = 0; g < 2; ++g)
                if (buf->real[g]) dev->radv[g].vkDestroyBuffer(dev->real[g], buf->real[g], nullptr);
            delete buf;
        });
        return;
    }
    for (int g = 0; g < 2; ++g) {
        if (buf->real[g]) dev->radv[g].vkDestroyBuffer(dev->real[g], buf->real[g], pAllocator);
    }
    delete buf;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkCreateImage(
    VkDevice device, const VkImageCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkImage* pImage) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    auto* img = new CfImage();
    img->dev = dev;
    img->format = pCreateInfo->format;
    img->extent = pCreateInfo->extent;
    img->mipLevels = pCreateInfo->mipLevels;
    img->arrayLayers = pCreateInfo->arrayLayers;
    img->usage = pCreateInfo->usage;
    img->tiling = pCreateInfo->tiling;
    img->isRenderTarget = (pCreateInfo->usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                                  VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                                                  VK_IMAGE_USAGE_STORAGE_BIT)) != 0;

    VkImageCreateInfo ici = *pCreateInfo;
    // If hazard sync is enabled and this is a render target / storage image, ensure TRANSFER_SRC/DST bits
    if (cf_get_config().hazard_sync && img->isRenderTarget) {
        ici.usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    }

    VkExternalMemoryImageCreateInfo extImg{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO};
    extImg.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    extImg.pNext = ici.pNext;
    bool addExt = (ici.tiling == VK_IMAGE_TILING_LINEAR);
    if (addExt) ici.pNext = &extImg;

    for (int g = 0; g < 2; ++g) {
        VkResult r = dev->radv[g].vkCreateImage(dev->real[g], &ici, pAllocator, &img->real[g]);
        if (r != VK_SUCCESS) {
            r = dev->radv[g].vkCreateImage(dev->real[g], pCreateInfo, pAllocator, &img->real[g]);
        }
        if (r != VK_SUCCESS) {
            if (g == 1) dev->radv[0].vkDestroyImage(dev->real[0], img->real[0], pAllocator);
            delete img;
            return r;
        }
    }
    if (img->isRenderTarget) {
        std::lock_guard<std::mutex> lock(dev->liveImgMutex);
        dev->liveRtImages.insert(img);
    }
    *pImage = reinterpret_cast<VkImage>(img);
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL cf_vkDestroyImage(
    VkDevice device, VkImage image, const VkAllocationCallbacks* pAllocator) {
    if (!image) return;
    auto* dev = reinterpret_cast<CfDevice*>(device);
    auto* img = reinterpret_cast<CfImage*>(image);
    if (img->isSwapchain) return; // Swapchain owns its images
    img->destroyed.store(true, std::memory_order_release);
    if (img->isRenderTarget) {
        std::lock_guard<std::mutex> lock(dev->liveImgMutex);
        dev->liveRtImages.erase(img);
    }
    if (dev->mode != CfMode::SINGLE && dev->hasPeer && !pAllocator) {
        cf_defer_destroy(dev, [dev, img]() {
            for (int g = 0; g < 2; ++g) {
                if (img->syncBuf[g]) { dev->radv[g].vkDestroyBuffer(dev->real[g], img->syncBuf[g], nullptr); img->syncBuf[g] = VK_NULL_HANDLE; }
                if (img->syncMem[g]) { dev->radv[g].vkFreeMemory(dev->real[g], img->syncMem[g], nullptr); img->syncMem[g] = VK_NULL_HANDLE; }
                if (img->real[g]) { dev->radv[g].vkDestroyImage(dev->real[g], img->real[g], nullptr); img->real[g] = VK_NULL_HANDLE; }
            }
            if (img->syncHostPtr) { munmap(img->syncHostPtr, img->syncHostSize); img->syncHostPtr = nullptr; }
            cf_release_image(img);
        });
        return;
    }
    for (int g = 0; g < 2; ++g) {
        if (img->syncBuf[g]) { dev->radv[g].vkDestroyBuffer(dev->real[g], img->syncBuf[g], nullptr); img->syncBuf[g] = VK_NULL_HANDLE; }
        if (img->syncMem[g]) { dev->radv[g].vkFreeMemory(dev->real[g], img->syncMem[g], nullptr); img->syncMem[g] = VK_NULL_HANDLE; }
        if (img->real[g]) { dev->radv[g].vkDestroyImage(dev->real[g], img->real[g], pAllocator); img->real[g] = VK_NULL_HANDLE; }
    }
    if (img->syncHostPtr) { munmap(img->syncHostPtr, img->syncHostSize); img->syncHostPtr = nullptr; }
    cf_release_image(img);
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkCreateImageView(
    VkDevice device, const VkImageViewCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkImageView* pView) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    auto* iv = new CfImageView();
    iv->image = cf_retain_image(reinterpret_cast<CfImage*>(pCreateInfo->image));
    CfArena arena;
    for (int g = 0; g < 2; ++g) {
        if (g == 1 && (!iv->image || iv->image->real[1] == VK_NULL_HANDLE)) {
            iv->real[1] = VK_NULL_HANDLE;
            continue;
        }
        const VkImageViewCreateInfo* u = cf_unwrap_VkImageViewCreateInfo(arena, pCreateInfo, g);
        VkResult r = dev->radv[g].vkCreateImageView(dev->real[g], u, pAllocator, &iv->real[g]);
        if (r != VK_SUCCESS) {
            if (g == 1) dev->radv[0].vkDestroyImageView(dev->real[0], iv->real[0], pAllocator);
            cf_release_image(iv->image);
            delete iv;
            return r;
        }
    }
    *pView = reinterpret_cast<VkImageView>(iv);
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL cf_vkDestroyImageView(
    VkDevice device, VkImageView imageView, const VkAllocationCallbacks* pAllocator) {
    if (!imageView) return;
    auto* dev = reinterpret_cast<CfDevice*>(device);
    auto* iv = reinterpret_cast<CfImageView*>(imageView);
    if (dev->mode != CfMode::SINGLE && dev->hasPeer && !pAllocator) {
        cf_defer_destroy(dev, [dev, iv]() {
            for (int g = 0; g < 2; ++g)
                if (iv->real[g]) dev->radv[g].vkDestroyImageView(dev->real[g], iv->real[g], nullptr);
            cf_release_image(iv->image);
            iv->image = nullptr;
            delete iv;
        });
        return;
    }
    for (int g = 0; g < 2; ++g) {
        if (iv->real[g]) dev->radv[g].vkDestroyImageView(dev->real[g], iv->real[g], pAllocator);
    }
    cf_release_image(iv->image);
    iv->image = nullptr;
    delete iv;
}

// =============================================================================
// Memory Requirements & Binding
// =============================================================================

VKAPI_ATTR void VKAPI_CALL cf_vkGetBufferMemoryRequirements(
    VkDevice device, VkBuffer buffer, VkMemoryRequirements* pMemoryRequirements) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    auto* buf = reinterpret_cast<CfBuffer*>(buffer);
    VkMemoryRequirements mr0{}, mr1{};
    dev->radv[0].vkGetBufferMemoryRequirements(dev->real[0], buf->real[0], &mr0);
    dev->radv[1].vkGetBufferMemoryRequirements(dev->real[1], buf->real[1], &mr1);
    pMemoryRequirements->size = std::max(mr0.size, mr1.size);
    pMemoryRequirements->alignment = std::max(mr0.alignment, mr1.alignment);
    pMemoryRequirements->memoryTypeBits = mr0.memoryTypeBits & mr1.memoryTypeBits;
    if (pMemoryRequirements->memoryTypeBits == 0) pMemoryRequirements->memoryTypeBits = mr0.memoryTypeBits;
}

VKAPI_ATTR void VKAPI_CALL cf_vkGetBufferMemoryRequirements2(
    VkDevice device, const VkBufferMemoryRequirementsInfo2* pInfo, VkMemoryRequirements2* pMemoryRequirements) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    CfArena arena;
    const auto* u0 = cf_unwrap_VkBufferMemoryRequirementsInfo2(arena, pInfo, 0);
    dev->radv[0].vkGetBufferMemoryRequirements2(dev->real[0], u0, pMemoryRequirements);
    if (dev->mode != CfMode::SINGLE && dev->hasPeer) {
        const auto* u1 = cf_unwrap_VkBufferMemoryRequirementsInfo2(arena, pInfo, 1);
        VkMemoryRequirements2 mr1{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
        dev->radv[1].vkGetBufferMemoryRequirements2(dev->real[1], u1, &mr1);
        auto& out = pMemoryRequirements->memoryRequirements;
        out.size = std::max(out.size, mr1.memoryRequirements.size);
        out.alignment = std::max(out.alignment, mr1.memoryRequirements.alignment);
        uint32_t bits = out.memoryTypeBits & mr1.memoryRequirements.memoryTypeBits;
        if (bits != 0) out.memoryTypeBits = bits;
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkGetBufferMemoryRequirements2KHR(
    VkDevice device, const VkBufferMemoryRequirementsInfo2* pInfo, VkMemoryRequirements2* pMemoryRequirements) {
    cf_vkGetBufferMemoryRequirements2(device, pInfo, pMemoryRequirements);
}

// CRITICAL GCN 1.0 TAHITI HARDWARE SAFETY:
// Never let applications bind non-dedicated VK_IMAGE_TILING_OPTIMAL images (which may carry
// CMASK/FMASK/HTILE compression metadata and lack VkExternalMemoryImageCreateInfo) to HOST_VISIBLE
// memory types backed by snooped AMDGPU_GEM_USERPTR RAM! Restricting OPTIMAL images in dual-GPU
// mode to pure DEVICE_LOCAL memory types guarantees 240 GB/s GDDR5 rendering on GPU1 (with safe
// uncached WC-GTT overflow on GPU0 when needed) and prevents both Tahiti MSSD=-2 PCIe timeouts
// and 1 GiB GART exhaustion ("Suboptimal memory type used for image because of low memory").
static inline void mask_optimal_image_mem_types(CfDevice* dev, VkImageTiling tiling, uint32_t& memoryTypeBits) {
    if (!dev || !dev->hasPeer || dev->mode == CfMode::SINGLE || !dev->physDev) return;
    if (tiling != VK_IMAGE_TILING_OPTIMAL) return;
    const auto& mp = dev->physDev->memProps[0];
    uint32_t pureVramMask = 0;
    for (uint32_t t = 0; t < mp.memoryTypeCount && t < 32u; ++t) {
        const VkMemoryPropertyFlags f = mp.memoryTypes[t].propertyFlags;
        if ((f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) && !(f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
            pureVramMask |= (1u << t);
        }
    }
    if ((memoryTypeBits & pureVramMask) != 0) {
        memoryTypeBits &= pureVramMask;
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkGetImageMemoryRequirements(
    VkDevice device, VkImage image, VkMemoryRequirements* pMemoryRequirements) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    auto* img = reinterpret_cast<CfImage*>(image);
    VkMemoryRequirements mr0{}, mr1{};
    dev->radv[0].vkGetImageMemoryRequirements(dev->real[0], img->real[0], &mr0);
    if (img->real[1] != VK_NULL_HANDLE) {
        dev->radv[1].vkGetImageMemoryRequirements(dev->real[1], img->real[1], &mr1);
        pMemoryRequirements->size = std::max(mr0.size, mr1.size);
        pMemoryRequirements->alignment = std::max(mr0.alignment, mr1.alignment);
        pMemoryRequirements->memoryTypeBits = mr0.memoryTypeBits & mr1.memoryTypeBits;
        if (pMemoryRequirements->memoryTypeBits == 0) pMemoryRequirements->memoryTypeBits = mr0.memoryTypeBits;
    } else {
        *pMemoryRequirements = mr0;
    }
    if (img) mask_optimal_image_mem_types(dev, img->tiling, pMemoryRequirements->memoryTypeBits);
}

VKAPI_ATTR void VKAPI_CALL cf_vkGetImageMemoryRequirements2(
    VkDevice device, const VkImageMemoryRequirementsInfo2* pInfo, VkMemoryRequirements2* pMemoryRequirements) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    auto* img = reinterpret_cast<CfImage*>(pInfo->image);
    CfArena arena;
    const auto* u0 = cf_unwrap_VkImageMemoryRequirementsInfo2(arena, pInfo, 0);
    dev->radv[0].vkGetImageMemoryRequirements2(dev->real[0], u0, pMemoryRequirements);
    if (dev->mode != CfMode::SINGLE && dev->hasPeer && img && img->real[1] != VK_NULL_HANDLE) {
        const auto* u1 = cf_unwrap_VkImageMemoryRequirementsInfo2(arena, pInfo, 1);
        VkMemoryRequirements2 mr1{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
        dev->radv[1].vkGetImageMemoryRequirements2(dev->real[1], u1, &mr1);
        auto& out = pMemoryRequirements->memoryRequirements;
        out.size = std::max(out.size, mr1.memoryRequirements.size);
        out.alignment = std::max(out.alignment, mr1.memoryRequirements.alignment);
        uint32_t bits = out.memoryTypeBits & mr1.memoryRequirements.memoryTypeBits;
        if (bits != 0) out.memoryTypeBits = bits;
    }
    if (img) mask_optimal_image_mem_types(dev, img->tiling, pMemoryRequirements->memoryRequirements.memoryTypeBits);
}

VKAPI_ATTR void VKAPI_CALL cf_vkGetImageMemoryRequirements2KHR(
    VkDevice device, const VkImageMemoryRequirementsInfo2* pInfo, VkMemoryRequirements2* pMemoryRequirements) {
    cf_vkGetImageMemoryRequirements2(device, pInfo, pMemoryRequirements);
}

VKAPI_ATTR void VKAPI_CALL cf_vkGetDeviceBufferMemoryRequirements(
    VkDevice device, const VkDeviceBufferMemoryRequirements* pInfo, VkMemoryRequirements2* pMemoryRequirements) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    dev->radv[0].vkGetDeviceBufferMemoryRequirements(dev->real[0], pInfo, pMemoryRequirements);
    if (dev->mode != CfMode::SINGLE && dev->hasPeer && dev->radv[1].vkGetDeviceBufferMemoryRequirements) {
        VkMemoryRequirements2 mr1{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
        dev->radv[1].vkGetDeviceBufferMemoryRequirements(dev->real[1], pInfo, &mr1);
        auto& out = pMemoryRequirements->memoryRequirements;
        out.size = std::max(out.size, mr1.memoryRequirements.size);
        out.alignment = std::max(out.alignment, mr1.memoryRequirements.alignment);
        uint32_t bits = out.memoryTypeBits & mr1.memoryRequirements.memoryTypeBits;
        if (bits != 0) out.memoryTypeBits = bits;
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkGetDeviceBufferMemoryRequirementsKHR(
    VkDevice device, const VkDeviceBufferMemoryRequirements* pInfo, VkMemoryRequirements2* pMemoryRequirements) {
    cf_vkGetDeviceBufferMemoryRequirements(device, pInfo, pMemoryRequirements);
}

VKAPI_ATTR void VKAPI_CALL cf_vkGetDeviceImageMemoryRequirements(
    VkDevice device, const VkDeviceImageMemoryRequirements* pInfo, VkMemoryRequirements2* pMemoryRequirements) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    dev->radv[0].vkGetDeviceImageMemoryRequirements(dev->real[0], pInfo, pMemoryRequirements);
    if (dev->mode != CfMode::SINGLE && dev->hasPeer && dev->radv[1].vkGetDeviceImageMemoryRequirements) {
        VkMemoryRequirements2 mr1{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
        dev->radv[1].vkGetDeviceImageMemoryRequirements(dev->real[1], pInfo, &mr1);
        auto& out = pMemoryRequirements->memoryRequirements;
        out.size = std::max(out.size, mr1.memoryRequirements.size);
        out.alignment = std::max(out.alignment, mr1.memoryRequirements.alignment);
        uint32_t bits = out.memoryTypeBits & mr1.memoryRequirements.memoryTypeBits;
        if (bits != 0) out.memoryTypeBits = bits;
    }
    if (pInfo && pInfo->pCreateInfo) {
        mask_optimal_image_mem_types(dev, pInfo->pCreateInfo->tiling,
                                     pMemoryRequirements->memoryRequirements.memoryTypeBits);
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkGetDeviceImageMemoryRequirementsKHR(
    VkDevice device, const VkDeviceImageMemoryRequirements* pInfo, VkMemoryRequirements2* pMemoryRequirements) {
    cf_vkGetDeviceImageMemoryRequirements(device, pInfo, pMemoryRequirements);
}

// DIAGNOSTIC ONLY. Query both devices' addresses for the same logical buffer and
// report whether they agree. If mirrored allocations consistently land on the
// same device address on both GPUs, bufferDeviceAddress could be advertised
// safely; if they differ, BDA support would need address translation.
static void cf_probe_bda_addresses(CfDevice* dev, CfBuffer* buf) {
    if (!cf_get_config().bda_probe) return;
    if (!dev->radv[0].vkGetBufferDeviceAddress || !dev->radv[1].vkGetBufferDeviceAddress) return;
    if (!dev->hasPeer || dev->mode == CfMode::SINGLE) return;
    VkBufferDeviceAddressInfo info{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    info.buffer = buf->real[0];
    const VkDeviceAddress a0 = dev->radv[0].vkGetBufferDeviceAddress(dev->real[0], &info);
    info.buffer = buf->real[1];
    const VkDeviceAddress a1 = dev->radv[1].vkGetBufferDeviceAddress(dev->real[1], &info);
    static std::atomic<uint64_t> same{0}, diff{0};
    if (a0 == a1) ++same; else ++diff;
    const uint64_t total = same.load() + diff.load();
    static std::atomic<uint64_t> nextReport{64};
    if (total <= 6)
        CF_INFO("BDA probe: buffer %llu -> gpu0=0x%llx gpu1=0x%llx (%s)",
                (unsigned long long)total, (unsigned long long)a0,
                (unsigned long long)a1, (a0 == a1) ? "SAME" : "DIFFER");
    if (total >= nextReport.load()) {
        nextReport.store(total + 256);
        CF_INFO("BDA probe: %llu identical, %llu differing (%.1f%% match)",
                (unsigned long long)same.load(), (unsigned long long)diff.load(),
                100.0 * same.load() / (double)(same.load() + diff.load()));
    }
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkBindBufferMemory(
    VkDevice device, VkBuffer buffer, VkDeviceMemory memory, VkDeviceSize memoryOffset) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    auto* buf = reinterpret_cast<CfBuffer*>(buffer);
    auto* mem = reinterpret_cast<CfDeviceMemory*>(memory);
    buf->boundMem = mem;
    buf->boundOffset = memoryOffset;
    const VkDeviceSize realOff = (mem ? mem->arenaOffset : 0) + memoryOffset;
    for (int g = 0; g < 2; ++g) {
        VkResult r = dev->radv[g].vkBindBufferMemory(dev->real[g], buf->real[g], mem->real[g], realOff);
        if (r != VK_SUCCESS) return r;
    }
    cf_probe_bda_addresses(dev, buf);
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkBindBufferMemory2(
    VkDevice device, uint32_t bindInfoCount, const VkBindBufferMemoryInfo* pBindInfos) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    CfArena arena;
    for (uint32_t i = 0; i < bindInfoCount; ++i) {
        auto* buf = reinterpret_cast<CfBuffer*>(pBindInfos[i].buffer);
        buf->boundMem = reinterpret_cast<CfDeviceMemory*>(pBindInfos[i].memory);
        buf->boundOffset = pBindInfos[i].memoryOffset;
    }
    for (int g = 0; g < 2; ++g) {
        VkBindBufferMemoryInfo* arr = arena.alloc<VkBindBufferMemoryInfo>(bindInfoCount);
        for (uint32_t i = 0; i < bindInfoCount; ++i) {
            arr[i] = *cf_unwrap_VkBindBufferMemoryInfo(arena, &pBindInfos[i], g);
            auto* mem = reinterpret_cast<CfDeviceMemory*>(pBindInfos[i].memory);
            if (mem) arr[i].memoryOffset += mem->arenaOffset;
        }
        VkResult r = dev->radv[g].vkBindBufferMemory2(dev->real[g], bindInfoCount, arr);
        if (r != VK_SUCCESS) return r;
    }
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkBindBufferMemory2KHR(
    VkDevice device, uint32_t bindInfoCount, const VkBindBufferMemoryInfo* pBindInfos) {
    return cf_vkBindBufferMemory2(device, bindInfoCount, pBindInfos);
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkBindImageMemory(
    VkDevice device, VkImage image, VkDeviceMemory memory, VkDeviceSize memoryOffset) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    auto* img = reinterpret_cast<CfImage*>(image);
    auto* mem = reinterpret_cast<CfDeviceMemory*>(memory);
    const VkDeviceSize realOff = (mem ? mem->arenaOffset : 0) + memoryOffset;
    for (int g = 0; g < 2; ++g) {
        VkResult r = dev->radv[g].vkBindImageMemory(dev->real[g], img->real[g], mem->real[g], realOff);
        if (r != VK_SUCCESS) return r;
    }
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkBindImageMemory2(
    VkDevice device, uint32_t bindInfoCount, const VkBindImageMemoryInfo* pBindInfos) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    CfArena arena;
    for (int g = 0; g < 2; ++g) {
        VkBindImageMemoryInfo* arr = arena.alloc<VkBindImageMemoryInfo>(bindInfoCount);
        for (uint32_t i = 0; i < bindInfoCount; ++i) {
            arr[i] = *cf_unwrap_VkBindImageMemoryInfo(arena, &pBindInfos[i], g);
            auto* mem = reinterpret_cast<CfDeviceMemory*>(pBindInfos[i].memory);
            if (mem) arr[i].memoryOffset += mem->arenaOffset;
        }
        VkResult r = dev->radv[g].vkBindImageMemory2(dev->real[g], bindInfoCount, arr);
        if (r != VK_SUCCESS) return r;
    }
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkBindImageMemory2KHR(
    VkDevice device, uint32_t bindInfoCount, const VkBindImageMemoryInfo* pBindInfos) {
    return cf_vkBindImageMemory2(device, bindInfoCount, pBindInfos);
}

// =============================================================================
// RenderPasses & Framebuffers
// =============================================================================

static inline VkImageLayout remap_gpu1_layout(VkImageLayout l) {
    if (l == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR) return VK_IMAGE_LAYOUT_GENERAL;
    return l;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkCreateRenderPass(
    VkDevice device, const VkRenderPassCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkRenderPass* pRenderPass) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    auto* rp = new CfRenderPass();
    for (uint32_t i = 0; i < pCreateInfo->attachmentCount; ++i) {
        const auto& a = pCreateInfo->pAttachments[i];
        rp->attachmentLoadOps.push_back(a.loadOp);
        rp->attachmentStoreOps.push_back(a.storeOp);
        rp->attachmentInitialLayouts.push_back(a.initialLayout);
        rp->attachmentFinalLayouts.push_back(a.finalLayout);
        if (a.finalLayout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR)
            rp->hasPresentFinalLayout = true;
    }

    // GPU0: original render pass
    VkResult r0 = dev->radv[0].vkCreateRenderPass(dev->real[0], pCreateInfo, pAllocator, &rp->real[0]);
    if (r0 != VK_SUCCESS) { delete rp; return r0; }

    // GPU1: remap PRESENT_SRC_KHR -> GENERAL so DMA-BUF peer swapchain images flush cleanly!
    VkRenderPassCreateInfo ci1 = *pCreateInfo;
    std::vector<VkAttachmentDescription> atts1(pCreateInfo->pAttachments,
                                               pCreateInfo->pAttachments + pCreateInfo->attachmentCount);
    for (auto& a : atts1) {
        a.initialLayout = remap_gpu1_layout(a.initialLayout);
        a.finalLayout = remap_gpu1_layout(a.finalLayout);
    }
    ci1.pAttachments = atts1.empty() ? nullptr : atts1.data();

    VkResult r1 = dev->radv[1].vkCreateRenderPass(dev->real[1], &ci1, pAllocator, &rp->real[1]);
    if (r1 != VK_SUCCESS) {
        dev->radv[0].vkDestroyRenderPass(dev->real[0], rp->real[0], pAllocator);
        delete rp;
        return r1;
    }
    *pRenderPass = reinterpret_cast<VkRenderPass>(rp);
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkCreateRenderPass2(
    VkDevice device, const VkRenderPassCreateInfo2* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkRenderPass* pRenderPass) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    auto* rp = new CfRenderPass();
    for (uint32_t i = 0; i < pCreateInfo->attachmentCount; ++i) {
        const auto& a = pCreateInfo->pAttachments[i];
        rp->attachmentLoadOps.push_back(a.loadOp);
        rp->attachmentStoreOps.push_back(a.storeOp);
        rp->attachmentInitialLayouts.push_back(a.initialLayout);
        rp->attachmentFinalLayouts.push_back(a.finalLayout);
        if (a.finalLayout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR)
            rp->hasPresentFinalLayout = true;
    }
    VkResult r0 = dev->radv[0].vkCreateRenderPass2(dev->real[0], pCreateInfo, pAllocator, &rp->real[0]);
    if (r0 != VK_SUCCESS) { delete rp; return r0; }

    VkRenderPassCreateInfo2 ci1 = *pCreateInfo;
    std::vector<VkAttachmentDescription2> atts1(pCreateInfo->pAttachments,
                                                pCreateInfo->pAttachments + pCreateInfo->attachmentCount);
    for (auto& a : atts1) {
        a.initialLayout = remap_gpu1_layout(a.initialLayout);
        a.finalLayout = remap_gpu1_layout(a.finalLayout);
    }
    ci1.pAttachments = atts1.empty() ? nullptr : atts1.data();
    VkResult r1 = dev->radv[1].vkCreateRenderPass2(dev->real[1], &ci1, pAllocator, &rp->real[1]);
    if (r1 != VK_SUCCESS) {
        dev->radv[0].vkDestroyRenderPass(dev->real[0], rp->real[0], pAllocator);
        delete rp;
        return r1;
    }
    *pRenderPass = reinterpret_cast<VkRenderPass>(rp);
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkCreateRenderPass2KHR(
    VkDevice device, const VkRenderPassCreateInfo2* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkRenderPass* pRenderPass) {
    return cf_vkCreateRenderPass2(device, pCreateInfo, pAllocator, pRenderPass);
}

VKAPI_ATTR void VKAPI_CALL cf_vkDestroyRenderPass(
    VkDevice device, VkRenderPass renderPass, const VkAllocationCallbacks* pAllocator) {
    if (!renderPass) return;
    auto* dev = reinterpret_cast<CfDevice*>(device);
    auto* rp = reinterpret_cast<CfRenderPass*>(renderPass);
    if (dev->mode != CfMode::SINGLE && dev->hasPeer && !pAllocator) {
        cf_defer_destroy(dev, [dev, rp]() {
            for (int g = 0; g < 2; ++g)
                if (rp->real[g]) dev->radv[g].vkDestroyRenderPass(dev->real[g], rp->real[g], nullptr);
            delete rp;
        });
        return;
    }
    for (int g = 0; g < 2; ++g) {
        if (rp->real[g]) dev->radv[g].vkDestroyRenderPass(dev->real[g], rp->real[g], pAllocator);
    }
    delete rp;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkCreateFramebuffer(
    VkDevice device, const VkFramebufferCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkFramebuffer* pFramebuffer) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    auto* fb = new CfFramebuffer();
    fb->width = pCreateInfo->width;
    fb->height = pCreateInfo->height;

    if (!(pCreateInfo->flags & VK_FRAMEBUFFER_CREATE_IMAGELESS_BIT) && pCreateInfo->pAttachments) {
        for (uint32_t i = 0; i < pCreateInfo->attachmentCount; ++i) {
            auto* iv = reinterpret_cast<CfImageView*>(pCreateInfo->pAttachments[i]);
            if (iv && iv->image) {
                fb->attachments.push_back(cf_retain_image(iv->image));
                if (iv->image->isSwapchain) {
                    fb->isSwapchain = true;
                    fb->swapchain = iv->image->swapchain;
                    fb->swapchainImageIndex = iv->image->swapchainIndex;
                }
            }
        }
    }

    CfArena arena;
    for (int g = 0; g < 2; ++g) {
        const auto* u = cf_unwrap_VkFramebufferCreateInfo(arena, pCreateInfo, g);
        VkResult r = dev->radv[g].vkCreateFramebuffer(dev->real[g], u, pAllocator, &fb->real[g]);
        if (r != VK_SUCCESS) {
            if (g == 1) dev->radv[0].vkDestroyFramebuffer(dev->real[0], fb->real[0], pAllocator);
            for (auto* a : fb->attachments) cf_release_image(a);
            fb->attachments.clear();
            delete fb;
            return r;
        }
    }
    *pFramebuffer = reinterpret_cast<VkFramebuffer>(fb);
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL cf_vkDestroyFramebuffer(
    VkDevice device, VkFramebuffer framebuffer, const VkAllocationCallbacks* pAllocator) {
    if (!framebuffer) return;
    auto* dev = reinterpret_cast<CfDevice*>(device);
    auto* fb = reinterpret_cast<CfFramebuffer*>(framebuffer);
    if (dev->mode != CfMode::SINGLE && dev->hasPeer && !pAllocator) {
        cf_defer_destroy(dev, [dev, fb]() {
            for (int g = 0; g < 2; ++g)
                if (fb->real[g]) dev->radv[g].vkDestroyFramebuffer(dev->real[g], fb->real[g], nullptr);
            for (auto* a : fb->attachments) cf_release_image(a);
            fb->attachments.clear();
            delete fb;
        });
        return;
    }
    for (int g = 0; g < 2; ++g) {
        if (fb->real[g]) dev->radv[g].vkDestroyFramebuffer(dev->real[g], fb->real[g], pAllocator);
    }
    for (auto* a : fb->attachments) cf_release_image(a);
    fb->attachments.clear();
    delete fb;
}

// =============================================================================
// DescriptorSetLayout, PipelineLayout & Graphics/Compute Pipelines
// =============================================================================

VKAPI_ATTR VkResult VKAPI_CALL cf_vkCreateDescriptorSetLayout(
    VkDevice device, const VkDescriptorSetLayoutCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkDescriptorSetLayout* pSetLayout) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    auto* dsl = new CfDescriptorSetLayout();
    constexpr VkShaderStageFlags kPreRasterStages =
        VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT |
        VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT | VK_SHADER_STAGE_GEOMETRY_BIT |
        VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT;
    if (pCreateInfo && pCreateInfo->pBindings) {
        for (uint32_t i = 0; i < pCreateInfo->bindingCount; ++i) {
            const auto& b = pCreateInfo->pBindings[i];
            if ((b.stageFlags & kPreRasterStages) &&
                (b.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
                 b.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC ||
                 b.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
                 b.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER)) {
                dsl->hasPreRasterStorage = true;
                break;
            }
        }
    }
    CfArena arena;
    for (int g = 0; g < 2; ++g) {
        const auto* u = cf_unwrap_VkDescriptorSetLayoutCreateInfo(arena, pCreateInfo, g);
        VkResult r = dev->radv[g].vkCreateDescriptorSetLayout(dev->real[g], u, pAllocator, &dsl->real[g]);
        if (r != VK_SUCCESS) {
            if (g == 1) dev->radv[0].vkDestroyDescriptorSetLayout(dev->real[0], dsl->real[0], pAllocator);
            delete dsl;
            return r;
        }
    }
    *pSetLayout = reinterpret_cast<VkDescriptorSetLayout>(dsl);
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL cf_vkDestroyDescriptorSetLayout(
    VkDevice device, VkDescriptorSetLayout descriptorSetLayout, const VkAllocationCallbacks* pAllocator) {
    if (!descriptorSetLayout) return;
    auto* dev = reinterpret_cast<CfDevice*>(device);
    auto* dsl = reinterpret_cast<CfDescriptorSetLayout*>(descriptorSetLayout);
    if (dev->mode != CfMode::SINGLE && dev->hasPeer && !pAllocator) {
        cf_defer_destroy(dev, [dev, dsl]() {
            for (int g = 0; g < 2; ++g)
                if (dsl->real[g]) dev->radv[g].vkDestroyDescriptorSetLayout(dev->real[g], dsl->real[g], nullptr);
            delete dsl;
        });
        return;
    }
    for (int g = 0; g < 2; ++g)
        if (dsl->real[g]) dev->radv[g].vkDestroyDescriptorSetLayout(dev->real[g], dsl->real[g], pAllocator);
    delete dsl;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkCreatePipelineLayout(
    VkDevice device, const VkPipelineLayoutCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkPipelineLayout* pPipelineLayout) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    auto* pl = new CfPipelineLayout();
    if (pCreateInfo && pCreateInfo->pSetLayouts) {
        for (uint32_t i = 0; i < pCreateInfo->setLayoutCount; ++i) {
            const auto* dsl = reinterpret_cast<const CfDescriptorSetLayout*>(pCreateInfo->pSetLayouts[i]);
            if (dsl && dsl->hasPreRasterStorage) {
                pl->hasPreRasterStorage = true;
                break;
            }
        }
    }
    CfArena arena;
    for (int g = 0; g < 2; ++g) {
        const auto* u = cf_unwrap_VkPipelineLayoutCreateInfo(arena, pCreateInfo, g);
        VkResult r = dev->radv[g].vkCreatePipelineLayout(dev->real[g], u, pAllocator, &pl->real[g]);
        if (r != VK_SUCCESS) {
            if (g == 1) dev->radv[0].vkDestroyPipelineLayout(dev->real[0], pl->real[0], pAllocator);
            delete pl;
            return r;
        }
    }
    *pPipelineLayout = reinterpret_cast<VkPipelineLayout>(pl);
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL cf_vkDestroyPipelineLayout(
    VkDevice device, VkPipelineLayout pipelineLayout, const VkAllocationCallbacks* pAllocator) {
    if (!pipelineLayout) return;
    auto* dev = reinterpret_cast<CfDevice*>(device);
    auto* pl = reinterpret_cast<CfPipelineLayout*>(pipelineLayout);
    if (dev->mode != CfMode::SINGLE && dev->hasPeer && !pAllocator) {
        cf_defer_destroy(dev, [dev, pl]() {
            for (int g = 0; g < 2; ++g)
                if (pl->real[g]) dev->radv[g].vkDestroyPipelineLayout(dev->real[g], pl->real[g], nullptr);
            delete pl;
        });
        return;
    }
    for (int g = 0; g < 2; ++g)
        if (pl->real[g]) dev->radv[g].vkDestroyPipelineLayout(dev->real[g], pl->real[g], pAllocator);
    delete pl;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkCreateGraphicsPipelines(
    VkDevice device, VkPipelineCache pipelineCache, uint32_t createInfoCount,
    const VkGraphicsPipelineCreateInfo* pCreateInfos,
    const VkAllocationCallbacks* pAllocator, VkPipeline* pPipelines) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    bool isSfr = (cf_get_config().mode == CfMode::SFR);

    std::vector<CfPipeline*> wraps(createInfoCount, nullptr);
    std::vector<VkPipeline> raw0(createInfoCount, VK_NULL_HANDLE);
    std::vector<VkPipeline> raw1(createInfoCount, VK_NULL_HANDLE);

    CfArena arena;
    for (uint32_t i = 0; i < createInfoCount; ++i) {
        wraps[i] = new CfPipeline();
        wraps[i]->isGraphics = true;
        const auto& ci = pCreateInfos[i];
        const auto* pl = reinterpret_cast<const CfPipelineLayout*>(ci.layout);
        const bool rastDiscard = ci.pRasterizationState && ci.pRasterizationState->rasterizerDiscardEnable;
        const uint32_t scCnt = ci.pViewportState ? ci.pViewportState->scissorCount : 0;
        wraps[i]->canCullEmptySfrScissor = (!rastDiscard && scCnt == 1 && (!pl || !pl->hasPreRasterStorage));
    }

    auto build_unwrapped = [&](int g) {
        VkGraphicsPipelineCreateInfo* arr = arena.alloc<VkGraphicsPipelineCreateInfo>(createInfoCount);
        for (uint32_t i = 0; i < createInfoCount; ++i) {
            arr[i] = *cf_unwrap_VkGraphicsPipelineCreateInfo(arena, &pCreateInfos[i], g);
            // In SFR mode, if pipeline has static scissors (no VK_DYNAMIC_STATE_SCISSOR),
            // inject VK_DYNAMIC_STATE_SCISSOR so vkCmdBindPipeline can clamp per-GPU halves!
            if (isSfr && arr[i].pViewportState && arr[i].pViewportState->scissorCount > 0) {
                bool hasDynScissor = false;
                if (arr[i].pDynamicState) {
                    for (uint32_t d = 0; d < arr[i].pDynamicState->dynamicStateCount; ++d) {
                        VkDynamicState ds = arr[i].pDynamicState->pDynamicStates[d];
                        if (ds == VK_DYNAMIC_STATE_SCISSOR || ds == VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT) {
                            hasDynScissor = true;
                            break;
                        }
                    }
                }
                if (!hasDynScissor && arr[i].pViewportState->pScissors) {
                    if (g == 0) {
                        wraps[i]->forcedDynamicScissor = true;
                        wraps[i]->staticScissors.assign(
                            arr[i].pViewportState->pScissors,
                            arr[i].pViewportState->pScissors + arr[i].pViewportState->scissorCount);
                    }
                    uint32_t oldCnt = arr[i].pDynamicState ? arr[i].pDynamicState->dynamicStateCount : 0;
                    VkDynamicState* newDs = arena.alloc<VkDynamicState>(oldCnt + 1);
                    if (oldCnt > 0) {
                        std::memcpy(newDs, arr[i].pDynamicState->pDynamicStates, oldCnt * sizeof(VkDynamicState));
                    }
                    newDs[oldCnt] = VK_DYNAMIC_STATE_SCISSOR;
                    auto* dynCi = arena.alloc<VkPipelineDynamicStateCreateInfo>(1);
                    *dynCi = {VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
                              arr[i].pDynamicState ? arr[i].pDynamicState->pNext : nullptr,
                              0, oldCnt + 1, newDs};
                    arr[i].pDynamicState = dynCi;
                }
            }
        }
        return arr;
    };

    VkPipelineCache pc0 = cf_unwrap_handle(pipelineCache, 0);
    VkPipelineCache pc1 = cf_unwrap_handle(pipelineCache, 1);
    auto* arr0 = build_unwrapped(0);
    auto* arr1 = build_unwrapped(1);

    VkResult r0 = VK_SUCCESS, r1 = VK_SUCCESS;
    if (!pAllocator) {
        cf_run_parallel_gpu1(dev,
            [&]() { r1 = dev->radv[1].vkCreateGraphicsPipelines(dev->real[1], pc1, createInfoCount, arr1, nullptr, raw1.data()); },
            [&]() { r0 = dev->radv[0].vkCreateGraphicsPipelines(dev->real[0], pc0, createInfoCount, arr0, nullptr, raw0.data()); }
        );
    } else {
        r0 = dev->radv[0].vkCreateGraphicsPipelines(dev->real[0], pc0, createInfoCount, arr0, pAllocator, raw0.data());
        r1 = dev->radv[1].vkCreateGraphicsPipelines(dev->real[1], pc1, createInfoCount, arr1, pAllocator, raw1.data());
    }

    for (uint32_t i = 0; i < createInfoCount; ++i) {
        if (raw0[i] != VK_NULL_HANDLE && raw1[i] != VK_NULL_HANDLE) {
            wraps[i]->real[0] = raw0[i];
            wraps[i]->real[1] = raw1[i];
            pPipelines[i] = reinterpret_cast<VkPipeline>(wraps[i]);
        } else {
            if (raw0[i]) dev->radv[0].vkDestroyPipeline(dev->real[0], raw0[i], pAllocator);
            if (raw1[i]) dev->radv[1].vkDestroyPipeline(dev->real[1], raw1[i], pAllocator);
            delete wraps[i];
            pPipelines[i] = VK_NULL_HANDLE;
        }
    }
    return (r0 != VK_SUCCESS) ? r0 : r1;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkCreateComputePipelines(
    VkDevice device, VkPipelineCache pipelineCache, uint32_t createInfoCount,
    const VkComputePipelineCreateInfo* pCreateInfos,
    const VkAllocationCallbacks* pAllocator, VkPipeline* pPipelines) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    std::vector<VkPipeline> raw0(createInfoCount, VK_NULL_HANDLE);
    std::vector<VkPipeline> raw1(createInfoCount, VK_NULL_HANDLE);
    CfArena arena;

    auto build = [&](int g) {
        auto* arr = arena.alloc<VkComputePipelineCreateInfo>(createInfoCount);
        for (uint32_t i = 0; i < createInfoCount; ++i)
            arr[i] = *cf_unwrap_VkComputePipelineCreateInfo(arena, &pCreateInfos[i], g);
        return arr;
    };
    auto* arr0 = build(0);
    auto* arr1 = build(1);
    VkPipelineCache pc0 = cf_unwrap_handle(pipelineCache, 0);
    VkPipelineCache pc1 = cf_unwrap_handle(pipelineCache, 1);
    VkResult r0 = VK_SUCCESS, r1 = VK_SUCCESS;
    if (!pAllocator) {
        cf_run_parallel_gpu1(dev,
            [&]() { r1 = dev->radv[1].vkCreateComputePipelines(dev->real[1], pc1, createInfoCount, arr1, nullptr, raw1.data()); },
            [&]() { r0 = dev->radv[0].vkCreateComputePipelines(dev->real[0], pc0, createInfoCount, arr0, nullptr, raw0.data()); }
        );
    } else {
        r0 = dev->radv[0].vkCreateComputePipelines(dev->real[0], pc0, createInfoCount, arr0, pAllocator, raw0.data());
        r1 = dev->radv[1].vkCreateComputePipelines(dev->real[1], pc1, createInfoCount, arr1, pAllocator, raw1.data());
    }

    for (uint32_t i = 0; i < createInfoCount; ++i) {
        if (raw0[i] && raw1[i]) {
            auto* cp = new CfPipeline();
            cp->real[0] = raw0[i];
            cp->real[1] = raw1[i];
            cp->isGraphics = false;
            pPipelines[i] = reinterpret_cast<VkPipeline>(cp);
        } else {
            if (raw0[i]) dev->radv[0].vkDestroyPipeline(dev->real[0], raw0[i], pAllocator);
            if (raw1[i]) dev->radv[1].vkDestroyPipeline(dev->real[1], raw1[i], pAllocator);
            pPipelines[i] = VK_NULL_HANDLE;
        }
    }
    return (r0 != VK_SUCCESS) ? r0 : r1;
}

VKAPI_ATTR void VKAPI_CALL cf_vkDestroyPipeline(
    VkDevice device, VkPipeline pipeline, const VkAllocationCallbacks* pAllocator) {
    if (!pipeline) return;
    auto* dev = reinterpret_cast<CfDevice*>(device);
    auto* cp = reinterpret_cast<CfPipeline*>(pipeline);
    if (dev->mode != CfMode::SINGLE && dev->hasPeer && !pAllocator) {
        cf_defer_destroy(dev, [dev, cp]() {
            for (int g = 0; g < 2; ++g)
                if (cp->real[g]) dev->radv[g].vkDestroyPipeline(dev->real[g], cp->real[g], nullptr);
            delete cp;
        }, 32768);
        return;
    }
    for (int g = 0; g < 2; ++g) {
        if (cp->real[g]) dev->radv[g].vkDestroyPipeline(dev->real[g], cp->real[g], pAllocator);
    }
    delete cp;
}

// =============================================================================
// Descriptor Pools, Sets, Updates & Templates
// =============================================================================

VKAPI_ATTR VkResult VKAPI_CALL cf_vkCreateDescriptorPool(
    VkDevice device, const VkDescriptorPoolCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkDescriptorPool* pDescriptorPool) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    auto* dp = new CfDescriptorPool();
    for (int g = 0; g < 2; ++g) {
        VkResult r = dev->radv[g].vkCreateDescriptorPool(dev->real[g], pCreateInfo, pAllocator, &dp->real[g]);
        if (r != VK_SUCCESS) {
            if (g == 1) dev->radv[0].vkDestroyDescriptorPool(dev->real[0], dp->real[0], pAllocator);
            delete dp;
            return r;
        }
    }
    *pDescriptorPool = reinterpret_cast<VkDescriptorPool>(dp);
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL cf_vkDestroyDescriptorPool(
    VkDevice device, VkDescriptorPool descriptorPool, const VkAllocationCallbacks* pAllocator) {
    if (!descriptorPool) return;
    auto* dev = reinterpret_cast<CfDevice*>(device);
    auto* dp = reinterpret_cast<CfDescriptorPool*>(descriptorPool);
    if (dev->mode != CfMode::SINGLE && dev->hasPeer && !pAllocator) {
        cf_defer_destroy(dev, [dev, dp]() {
            for (int g = 0; g < 2; ++g)
                if (dp->real[g]) dev->radv[g].vkDestroyDescriptorPool(dev->real[g], dp->real[g], nullptr);
            for (auto* ds : dp->allocated) delete ds;
            dp->allocated.clear();
            delete dp;
        });
        return;
    }
    for (int g = 0; g < 2; ++g) {
        if (dp->real[g]) dev->radv[g].vkDestroyDescriptorPool(dev->real[g], dp->real[g], pAllocator);
    }
    for (auto* ds : dp->allocated) delete ds;
    dp->allocated.clear();
    delete dp;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkResetDescriptorPool(
    VkDevice device, VkDescriptorPool descriptorPool, VkDescriptorPoolResetFlags flags) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    auto* dp = reinterpret_cast<CfDescriptorPool*>(descriptorPool);
    if (!cf_wait_for_reuse(dev, dp)) return VK_ERROR_DEVICE_LOST;
    VkResult res = VK_SUCCESS;
    for (int g = 0; g < 2; ++g) {
        VkResult r = dev->radv[g].vkResetDescriptorPool(dev->real[g], dp->real[g], flags);
        if (r != VK_SUCCESS && res == VK_SUCCESS) res = r;
    }
    std::lock_guard<std::mutex> lock(dp->mutex);
    for (auto* ds : dp->allocated) delete ds;
    dp->allocated.clear();
    return res;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkAllocateDescriptorSets(
    VkDevice device, const VkDescriptorSetAllocateInfo* pAllocateInfo, VkDescriptorSet* pDescriptorSets) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    auto* dp = reinterpret_cast<CfDescriptorPool*>(pAllocateInfo->descriptorPool);
    uint32_t cnt = pAllocateInfo->descriptorSetCount;
    std::vector<VkDescriptorSet> raw0(cnt), raw1(cnt);
    CfArena arena;

    const auto* u0 = cf_unwrap_VkDescriptorSetAllocateInfo(arena, pAllocateInfo, 0);
    VkResult r0 = dev->radv[0].vkAllocateDescriptorSets(dev->real[0], u0, raw0.data());
    if (r0 != VK_SUCCESS) return r0;

    const auto* u1 = cf_unwrap_VkDescriptorSetAllocateInfo(arena, pAllocateInfo, 1);
    VkResult r1 = dev->radv[1].vkAllocateDescriptorSets(dev->real[1], u1, raw1.data());
    if (r1 != VK_SUCCESS) {
        dev->radv[0].vkFreeDescriptorSets(dev->real[0], dp->real[0], cnt, raw0.data());
        return r1;
    }

    std::lock_guard<std::mutex> lock(dp->mutex);
    for (uint32_t i = 0; i < cnt; ++i) {
        auto* ds = new CfDescriptorSet();
        ds->real[0] = raw0[i];
        ds->real[1] = raw1[i];
        ds->pool = dp;
        ds->poolIndex = (uint32_t)dp->allocated.size();
        dp->allocated.push_back(ds);
        pDescriptorSets[i] = reinterpret_cast<VkDescriptorSet>(ds);
    }
    return VK_SUCCESS;
}

// Wait ONLY for the specific descriptor sets being mutated or freed — NEVER
// false-stall on unrelated sets sharing the same VkDescriptorPool! In Unity 6,
// dynamic per-frame sets and static material sets share large VkDescriptorPools
// after asset unloads; pool-wide waiting called vkQueueWaitIdle on the peer GPU
// every frame, collapsing 2x parallel AFR (~180 FPS) to 1x serialized (~96 FPS).
static bool wait_descriptor_sets_idle(CfDevice* dev, CfDescriptorSet* const* sets, uint32_t count) {
    if (!dev || !dev->hasPeer || dev->mode == CfMode::SINGLE || count == 0) return true;
    CfQueue* q = nullptr;
    uint64_t maxSer0 = 0, maxSer1 = 0;
    for (uint32_t i = 0; i < count; ++i) {
        CfDescriptorSet* ds = sets[i];
        if (!ds) continue;
        cf_wait_obj_async_ticket(ds);
        CfQueue* dsq = ds->lastQueue.load(std::memory_order_acquire);
        if (!dsq) continue;
        uint64_t s0 = ds->lastSubmitSerial[0].load(std::memory_order_acquire);
        uint64_t s1 = ds->lastSubmitSerial[1].load(std::memory_order_acquire);
        const bool busy0 = (s0 > 0) && (dsq->completedSerial[0].load(std::memory_order_acquire) < s0);
        const bool busy1 = (s1 > 0) && (dsq->completedSerial[1].load(std::memory_order_acquire) < s1);
        if (!busy0 && !busy1) continue;
        if (!q || dsq == q) {
            q = dsq;
            if (busy0 && s0 > maxSer0) maxSer0 = s0;
            if (busy1 && s1 > maxSer1) maxSer1 = s1;
        } else {
            if (!cf_wait_queue_serial_done(dev, dsq, busy0 ? s0 : 0, busy1 ? s1 : 0))
                return false;
        }
    }
    if (q && (maxSer0 > 0 || maxSer1 > 0)) {
        if (!cf_wait_queue_serial_done(dev, q, maxSer0, maxSer1))
            return false;
    }
    return true;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkFreeDescriptorSets(
    VkDevice device, VkDescriptorPool descriptorPool,
    uint32_t descriptorSetCount, const VkDescriptorSet* pDescriptorSets) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    auto* dp = reinterpret_cast<CfDescriptorPool*>(descriptorPool);
    CfArena arena;
    auto** cfSets = arena.alloc<CfDescriptorSet*>(descriptorSetCount);
    VkDescriptorSet* raw0 = arena.alloc<VkDescriptorSet>(descriptorSetCount);
    VkDescriptorSet* raw1 = arena.alloc<VkDescriptorSet>(descriptorSetCount);
    for (uint32_t i = 0; i < descriptorSetCount; ++i) {
        cfSets[i] = reinterpret_cast<CfDescriptorSet*>(pDescriptorSets[i]);
        raw0[i] = cf_unwrap_handle(pDescriptorSets[i], 0);
        raw1[i] = cf_unwrap_handle(pDescriptorSets[i], 1);
    }
    if (!wait_descriptor_sets_idle(dev, cfSets, descriptorSetCount)) return VK_ERROR_DEVICE_LOST;
    VkResult r0 = dev->radv[0].vkFreeDescriptorSets(dev->real[0], dp->real[0], descriptorSetCount, raw0);
    VkResult r1 = dev->radv[1].vkFreeDescriptorSets(dev->real[1], dp->real[1], descriptorSetCount, raw1);
    {
        std::lock_guard<std::mutex> lock(dp->mutex);
        for (uint32_t i = 0; i < descriptorSetCount; ++i) {
            auto* ds = cfSets[i];
            if (!ds) continue;
            uint32_t idx = ds->poolIndex;
            if (idx < dp->allocated.size() && dp->allocated[idx] == ds) {
                CfDescriptorSet* back = dp->allocated.back();
                dp->allocated[idx] = back;
                if (back) back->poolIndex = idx;
                dp->allocated.pop_back();
            } else {
                dp->allocated.erase(std::remove(dp->allocated.begin(), dp->allocated.end(), ds), dp->allocated.end());
            }
            delete ds;
        }
    }
    return (r0 != VK_SUCCESS) ? r0 : r1;
}

VKAPI_ATTR void VKAPI_CALL cf_vkUpdateDescriptorSets(
    VkDevice device, uint32_t descriptorWriteCount, const VkWriteDescriptorSet* pDescriptorWrites,
    uint32_t descriptorCopyCount, const VkCopyDescriptorSet* pDescriptorCopies) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    // Gate exclusively on the individual CfDescriptorSet(s) being overwritten or copied —
    // never on the entire CfDescriptorPool, which would serialize GPU0 and GPU1 whenever
    // Frame N and Frame N+1 update distinct descriptor sets from the same shared pool!
    if (cf_get_config().desc_reuse_wait && dev->hasPeer && dev->mode != CfMode::SINGLE) {
        CfDescriptorSet* stackSets[32];
        const uint32_t maxSets = descriptorWriteCount + descriptorCopyCount * 2;
        CfArena gateArena;
        CfDescriptorSet** sets = (maxSets <= 32) ? stackSets : gateArena.alloc<CfDescriptorSet*>(maxSets);
        uint32_t nSets = 0;
        for (uint32_t i = 0; i < descriptorWriteCount; ++i)
            sets[nSets++] = reinterpret_cast<CfDescriptorSet*>(pDescriptorWrites[i].dstSet);
        for (uint32_t i = 0; i < descriptorCopyCount; ++i) {
            sets[nSets++] = reinterpret_cast<CfDescriptorSet*>(pDescriptorCopies[i].srcSet);
            sets[nSets++] = reinterpret_cast<CfDescriptorSet*>(pDescriptorCopies[i].dstSet);
        }
        if (!wait_descriptor_sets_idle(dev, sets, nSets)) {
            dev->lost.store(true, std::memory_order_relaxed);
            return;
        }
    }
    // Only track sampled/storage RT images when hazard tracking or stats telemetry is active
    if (dev->trackHazards) {
        for (uint32_t i = 0; i < descriptorWriteCount; ++i) {
            const auto& w = pDescriptorWrites[i];
            auto* ds = reinterpret_cast<CfDescriptorSet*>(w.dstSet);
            if (!ds || !w.pImageInfo) continue;
            bool isImg = (w.descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
                          w.descriptorType == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
                          w.descriptorType == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT ||
                          w.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
            if (!isImg) continue;
            auto& vec = (w.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) ? ds->storageImages : ds->sampledImages;
            if (vec.size() > 64) {
                for (auto* oldImg : vec) cf_release_image(oldImg);
                vec.clear(); // bound growth on reused descriptor sets
            }
            for (uint32_t j = 0; j < w.descriptorCount; ++j) {
                auto* iv = reinterpret_cast<CfImageView*>(w.pImageInfo[j].imageView);
                if (iv && iv->image && iv->image->isRenderTarget && !iv->image->isSwapchain) {
                    if (std::find(vec.begin(), vec.end(), iv->image) == vec.end())
                        vec.push_back(cf_retain_image(iv->image));
                }
            }
        }
    }

    CfArena arena;
    for (int g = 0; g < 2; ++g) {
        VkWriteDescriptorSet* uw = nullptr;
        if (descriptorWriteCount > 0) {
            uw = arena.alloc<VkWriteDescriptorSet>(descriptorWriteCount);
            for (uint32_t i = 0; i < descriptorWriteCount; ++i)
                uw[i] = *cf_unwrap_VkWriteDescriptorSet(arena, &pDescriptorWrites[i], g);
        }
        VkCopyDescriptorSet* uc = nullptr;
        if (descriptorCopyCount > 0) {
            uc = arena.alloc<VkCopyDescriptorSet>(descriptorCopyCount);
            for (uint32_t i = 0; i < descriptorCopyCount; ++i)
                uc[i] = *cf_unwrap_VkCopyDescriptorSet(arena, &pDescriptorCopies[i], g);
        }
        dev->radv[g].vkUpdateDescriptorSets(dev->real[g], descriptorWriteCount, uw, descriptorCopyCount, uc);
    }
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkCreateDescriptorUpdateTemplate(
    VkDevice device, const VkDescriptorUpdateTemplateCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkDescriptorUpdateTemplate* pDescriptorUpdateTemplate) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    auto* tpl = new CfDescriptorUpdateTemplate();
    tpl->entries.assign(pCreateInfo->pDescriptorUpdateEntries,
                        pCreateInfo->pDescriptorUpdateEntries + pCreateInfo->descriptorUpdateEntryCount);
    size_t maxSz = 0;
    for (const auto& e : tpl->entries) {
        size_t elemSz = 0;
        uint8_t isImg = 0;
        switch (e.descriptorType) {
            case VK_DESCRIPTOR_TYPE_SAMPLER:
            case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
            case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
            case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
            case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
                elemSz = sizeof(VkDescriptorImageInfo);
                isImg = 1;
                break;
            case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
            case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
                elemSz = sizeof(VkBufferView);
                break;
            default:
                elemSz = sizeof(VkDescriptorBufferInfo);
                break;
        }
        size_t end = e.offset + (e.descriptorCount > 0 ? (e.descriptorCount - 1) * e.stride + elemSz : 0);
        if (end > maxSz) maxSz = end;
        for (uint32_t i = 0; i < e.descriptorCount; ++i) {
            tpl->patches.push_back({(uint32_t)(e.offset + i * e.stride), isImg});
        }
    }
    tpl->maxDataSize = maxSz;

    CfArena arena;
    for (int g = 0; g < 2; ++g) {
        const auto* u = cf_unwrap_VkDescriptorUpdateTemplateCreateInfo(arena, pCreateInfo, g);
        VkResult r = dev->radv[g].vkCreateDescriptorUpdateTemplate(dev->real[g], u, pAllocator, &tpl->real[g]);
        if (r != VK_SUCCESS) {
            if (g == 1) dev->radv[0].vkDestroyDescriptorUpdateTemplate(dev->real[0], tpl->real[0], pAllocator);
            delete tpl;
            return r;
        }
    }
    *pDescriptorUpdateTemplate = reinterpret_cast<VkDescriptorUpdateTemplate>(tpl);
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkCreateDescriptorUpdateTemplateKHR(
    VkDevice device, const VkDescriptorUpdateTemplateCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkDescriptorUpdateTemplate* pDescriptorUpdateTemplate) {
    return cf_vkCreateDescriptorUpdateTemplate(device, pCreateInfo, pAllocator, pDescriptorUpdateTemplate);
}

VKAPI_ATTR void VKAPI_CALL cf_vkDestroyDescriptorUpdateTemplate(
    VkDevice device, VkDescriptorUpdateTemplate tplH, const VkAllocationCallbacks* pAllocator) {
    if (!tplH) return;
    auto* dev = reinterpret_cast<CfDevice*>(device);
    auto* tpl = reinterpret_cast<CfDescriptorUpdateTemplate*>(tplH);
    if (dev->mode != CfMode::SINGLE && dev->hasPeer && !pAllocator) {
        cf_defer_destroy(dev, [dev, tpl]() {
            for (int g = 0; g < 2; ++g)
                if (tpl->real[g]) dev->radv[g].vkDestroyDescriptorUpdateTemplate(dev->real[g], tpl->real[g], nullptr);
            delete tpl;
        });
        return;
    }
    for (int g = 0; g < 2; ++g) {
        if (tpl->real[g]) dev->radv[g].vkDestroyDescriptorUpdateTemplate(dev->real[g], tpl->real[g], pAllocator);
    }
    delete tpl;
}

VKAPI_ATTR void VKAPI_CALL cf_vkDestroyDescriptorUpdateTemplateKHR(
    VkDevice device, VkDescriptorUpdateTemplate tplH, const VkAllocationCallbacks* pAllocator) {
    cf_vkDestroyDescriptorUpdateTemplate(device, tplH, pAllocator);
}

static inline void cf_patch_template_bytes(uint8_t* dst, const CfDescriptorUpdateTemplate* tpl, int gpu) {
    const auto* p = tpl->patches.data();
    const size_t n = tpl->patches.size();
    for (size_t i = 0; i < n; ++i) {
        uint8_t* slot = dst + p[i].offset;
        if (p[i].isImageInfo) {
            auto* ii = reinterpret_cast<VkDescriptorImageInfo*>(slot);
            ii->sampler = cf_unwrap_handle(ii->sampler, gpu);
            ii->imageView = cf_unwrap_handle(ii->imageView, gpu);
        } else {
            // Both VkBufferView and VkDescriptorBufferInfo::buffer place the 64-bit handle at offset 0!
            auto* h = reinterpret_cast<VkBuffer*>(slot);
            *h = cf_unwrap_handle(*h, gpu);
        }
    }
}

void cf_unwrap_template_data(CfArena& arena, const CfDescriptorUpdateTemplate* tpl,
                             const void* pData, int gpu, const void** outData) {
    if (!pData || tpl->maxDataSize == 0) { *outData = pData; return; }
    uint8_t* dst = arena.alloc<uint8_t>(tpl->maxDataSize);
    std::memcpy(dst, pData, tpl->maxDataSize);
    cf_patch_template_bytes(dst, tpl, gpu);
    *outData = dst;
}

VKAPI_ATTR void VKAPI_CALL cf_vkUpdateDescriptorSetWithTemplate(
    VkDevice device, VkDescriptorSet descriptorSet,
    VkDescriptorUpdateTemplate descriptorUpdateTemplate, const void* pData) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    auto* ds = reinterpret_cast<CfDescriptorSet*>(descriptorSet);
    if (cf_get_config().desc_reuse_wait && dev->hasPeer && dev->mode != CfMode::SINGLE && ds) {
        if (!wait_descriptor_sets_idle(dev, &ds, 1)) {
            dev->lost.store(true, std::memory_order_relaxed);
            return;
        }
    }
    auto* tpl = reinterpret_cast<CfDescriptorUpdateTemplate*>(descriptorUpdateTemplate);
    const int gEnd = (dev->mode == CfMode::SINGLE || !dev->hasPeer) ? 1 : 2;
    if (!pData || tpl->maxDataSize == 0) {
        for (int g = 0; g < gEnd; ++g)
            dev->radv[g].vkUpdateDescriptorSetWithTemplate(
                dev->real[g], cf_unwrap_handle(descriptorSet, g), tpl->real[g], pData);
        return;
    }
    if (tpl->maxDataSize <= 512) {
        alignas(16) uint8_t stackBuf[512];
        for (int g = 0; g < gEnd; ++g) {
            std::memcpy(stackBuf, pData, tpl->maxDataSize);
            cf_patch_template_bytes(stackBuf, tpl, g);
            dev->radv[g].vkUpdateDescriptorSetWithTemplate(
                dev->real[g], cf_unwrap_handle(descriptorSet, g), tpl->real[g], stackBuf);
        }
        return;
    }
    CfArena arena;
    for (int g = 0; g < gEnd; ++g) {
        const void* uData = nullptr;
        cf_unwrap_template_data(arena, tpl, pData, g, &uData);
        dev->radv[g].vkUpdateDescriptorSetWithTemplate(
            dev->real[g], cf_unwrap_handle(descriptorSet, g), tpl->real[g], uData);
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkUpdateDescriptorSetWithTemplateKHR(
    VkDevice device, VkDescriptorSet descriptorSet,
    VkDescriptorUpdateTemplate descriptorUpdateTemplate, const void* pData) {
    cf_vkUpdateDescriptorSetWithTemplate(device, descriptorSet, descriptorUpdateTemplate, pData);
}

// =============================================================================
// Query Pools, Pipeline Caches & Debug Markers
// =============================================================================

VKAPI_ATTR VkResult VKAPI_CALL cf_vkCreateQueryPool(
    VkDevice device, const VkQueryPoolCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkQueryPool* pQueryPool) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    auto* qp = new CfQueryPool();
    qp->queryType = pCreateInfo->queryType;
    qp->queryCount = pCreateInfo->queryCount;
    qp->ownerGpu = std::make_unique<std::atomic<int8_t>[]>(pCreateInfo->queryCount);
    qp->copyHint = std::make_unique<std::atomic<int8_t>[]>(pCreateInfo->queryCount);
    for (uint32_t i = 0; i < pCreateInfo->queryCount; ++i) {
        qp->ownerGpu[i].store(-1, std::memory_order_relaxed);
        qp->copyHint[i].store(-1, std::memory_order_relaxed);
    }
    for (int g = 0; g < 2; ++g) {
        VkResult r = dev->radv[g].vkCreateQueryPool(dev->real[g], pCreateInfo, pAllocator, &qp->real[g]);
        if (r != VK_SUCCESS) {
            if (g == 1) dev->radv[0].vkDestroyQueryPool(dev->real[0], qp->real[0], pAllocator);
            delete qp;
            return r;
        }
    }
    *pQueryPool = reinterpret_cast<VkQueryPool>(qp);
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL cf_vkDestroyQueryPool(
    VkDevice device, VkQueryPool queryPool, const VkAllocationCallbacks* pAllocator) {
    if (!queryPool) return;
    auto* dev = reinterpret_cast<CfDevice*>(device);
    auto* qp = reinterpret_cast<CfQueryPool*>(queryPool);
    if (dev->mode != CfMode::SINGLE && dev->hasPeer && !pAllocator) {
        cf_defer_destroy(dev, [dev, qp]() {
            for (int g = 0; g < 2; ++g)
                if (qp->real[g]) dev->radv[g].vkDestroyQueryPool(dev->real[g], qp->real[g], nullptr);
            delete qp;
        });
        return;
    }
    for (int g = 0; g < 2; ++g) {
        if (qp->real[g]) dev->radv[g].vkDestroyQueryPool(dev->real[g], qp->real[g], pAllocator);
    }
    delete qp;
}

VKAPI_ATTR void VKAPI_CALL cf_vkResetQueryPool(
    VkDevice device, VkQueryPool queryPool, uint32_t firstQuery, uint32_t queryCount) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    if (dev->primaryQueue) cf_drain_async_queue(dev->primaryQueue, false);
    auto* qp = reinterpret_cast<CfQueryPool*>(queryPool);
    for (uint32_t i = firstQuery; i < firstQuery + queryCount && i < qp->queryCount; ++i) {
        qp->ownerGpu[i].store(-1, std::memory_order_relaxed);
        qp->copyHint[i].store(-1, std::memory_order_relaxed);
    }
    for (int g = 0; g < 2; ++g) {
        if (dev->radv[g].vkResetQueryPool)
            dev->radv[g].vkResetQueryPool(dev->real[g], qp->real[g], firstQuery, queryCount);
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkResetQueryPoolEXT(
    VkDevice device, VkQueryPool queryPool, uint32_t firstQuery, uint32_t queryCount) {
    cf_vkResetQueryPool(device, queryPool, firstQuery, queryCount);
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkGetQueryPoolResults(
    VkDevice device, VkQueryPool queryPool, uint32_t firstQuery, uint32_t queryCount,
    size_t dataSize, void* pData, VkDeviceSize stride, VkQueryResultFlags flags) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    auto* qp = reinterpret_cast<CfQueryPool*>(queryPool);
    if (dev->lost.load()) return VK_ERROR_DEVICE_LOST;
    if (queryCount == 0) return VK_SUCCESS;
    if (dev->primaryQueue) cf_drain_async_queue(dev->primaryQueue, false);

    int firstOwner = (firstQuery < qp->queryCount && qp->ownerGpu[firstQuery].load(std::memory_order_relaxed) == 1) ? 1 : 0;
    bool uniform = true;
    for (uint32_t i = 1; i < queryCount && (firstQuery + i) < qp->queryCount; ++i) {
        int og = (qp->ownerGpu[firstQuery + i].load(std::memory_order_relaxed) == 1) ? 1 : 0;
        if (og != firstOwner) { uniform = false; break; }
    }
    if (uniform) {
        return dev->radv[firstOwner].vkGetQueryPoolResults(
            dev->real[firstOwner], qp->real[firstOwner], firstQuery, queryCount, dataSize, pData, stride, flags);
    }

    // Mixed per-query GPU ownership: fetch each query from the GPU that actually wrote it!
    VkResult res = VK_SUCCESS;
    uint8_t* dst = reinterpret_cast<uint8_t*>(pData);
    for (uint32_t i = 0; i < queryCount; ++i) {
        uint32_t qIdx = firstQuery + i;
        int og = (qIdx < qp->queryCount && qp->ownerGpu[qIdx].load(std::memory_order_relaxed) == 1) ? 1 : 0;
        size_t elemSz = (stride > 0) ? (size_t)stride : (dataSize / queryCount);
        VkResult r = dev->radv[og].vkGetQueryPoolResults(
            dev->real[og], qp->real[og], qIdx, 1, elemSz, dst + i * elemSz, stride, flags);
        if (r != VK_SUCCESS && res == VK_SUCCESS) res = r;
    }
    return res;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkGetPipelineCacheData(
    VkDevice device, VkPipelineCache pipelineCache, size_t* pDataSize, void* pData) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    return dev->radv[0].vkGetPipelineCacheData(dev->real[0], cf_unwrap_handle(pipelineCache, 0), pDataSize, pData);
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkMergePipelineCaches(
    VkDevice device, VkPipelineCache dstCache, uint32_t srcCacheCount, const VkPipelineCache* pSrcCaches) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    CfArena arena;
    VkResult res = VK_SUCCESS;
    for (int g = 0; g < 2; ++g) {
        const auto* srcs = cf_unwrap_handle_array(arena, pSrcCaches, srcCacheCount, g);
        VkResult r = dev->radv[g].vkMergePipelineCaches(dev->real[g], cf_unwrap_handle(dstCache, g), srcCacheCount, srcs);
        if (r != VK_SUCCESS && res == VK_SUCCESS) res = r;
    }
    return res;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkSetDebugUtilsObjectNameEXT(
    VkDevice device, const VkDebugUtilsObjectNameInfoEXT* pNameInfo) {
    (void)device; (void)pNameInfo;
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkSetDebugUtilsObjectTagEXT(
    VkDevice device, const VkDebugUtilsObjectTagInfoEXT* pTagInfo) {
    (void)device; (void)pTagInfo;
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkDebugMarkerSetObjectNameEXT(
    VkDevice device, const VkDebugMarkerObjectNameInfoEXT* pNameInfo) {
    (void)device; (void)pNameInfo;
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkDebugMarkerSetObjectTagEXT(
    VkDevice device, const VkDebugMarkerObjectTagInfoEXT* pTagInfo) {
    (void)device; (void)pTagInfo;
    return VK_SUCCESS;
}

// =============================================================================
// Vulkan 1.3 Core / VK_EXT_private_data Safe Handle Map
// (Never pass wrapped uint64_t objectHandle pointers into RADV's vk_object_base cast!)
// =============================================================================

VKAPI_ATTR VkResult VKAPI_CALL cf_vkCreatePrivateDataSlot(
    VkDevice device, const VkPrivateDataSlotCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkPrivateDataSlot* pPrivateDataSlot) {
    (void)device; (void)pCreateInfo; (void)pAllocator;
    auto* slot = new CfPrivateDataSlot();
    *pPrivateDataSlot = reinterpret_cast<VkPrivateDataSlot>(slot);
    return VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL cf_vkCreatePrivateDataSlotEXT(
    VkDevice device, const VkPrivateDataSlotCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkPrivateDataSlot* pPrivateDataSlot) {
    return cf_vkCreatePrivateDataSlot(device, pCreateInfo, pAllocator, pPrivateDataSlot);
}

VKAPI_ATTR void VKAPI_CALL cf_vkDestroyPrivateDataSlot(
    VkDevice device, VkPrivateDataSlot privateDataSlot, const VkAllocationCallbacks* pAllocator) {
    (void)device; (void)pAllocator;
    if (!privateDataSlot) return;
    delete reinterpret_cast<CfPrivateDataSlot*>(privateDataSlot);
}
VKAPI_ATTR void VKAPI_CALL cf_vkDestroyPrivateDataSlotEXT(
    VkDevice device, VkPrivateDataSlot privateDataSlot, const VkAllocationCallbacks* pAllocator) {
    cf_vkDestroyPrivateDataSlot(device, privateDataSlot, pAllocator);
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkSetPrivateData(
    VkDevice device, VkObjectType objectType, uint64_t objectHandle,
    VkPrivateDataSlot privateDataSlot, uint64_t data) {
    (void)device; (void)objectType;
    if (!privateDataSlot) return VK_SUCCESS;
    auto* slot = reinterpret_cast<CfPrivateDataSlot*>(privateDataSlot);
    std::lock_guard<std::mutex> lk(slot->mutex);
    if (data == 0) slot->values.erase(objectHandle);
    else           slot->values[objectHandle] = data;
    return VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL cf_vkSetPrivateDataEXT(
    VkDevice device, VkObjectType objectType, uint64_t objectHandle,
    VkPrivateDataSlot privateDataSlot, uint64_t data) {
    return cf_vkSetPrivateData(device, objectType, objectHandle, privateDataSlot, data);
}

VKAPI_ATTR void VKAPI_CALL cf_vkGetPrivateData(
    VkDevice device, VkObjectType objectType, uint64_t objectHandle,
    VkPrivateDataSlot privateDataSlot, uint64_t* pData) {
    (void)device; (void)objectType;
    if (!pData) return;
    if (!privateDataSlot) { *pData = 0; return; }
    auto* slot = reinterpret_cast<CfPrivateDataSlot*>(privateDataSlot);
    std::lock_guard<std::mutex> lk(slot->mutex);
    auto it = slot->values.find(objectHandle);
    *pData = (it != slot->values.end()) ? it->second : 0ULL;
}
VKAPI_ATTR void VKAPI_CALL cf_vkGetPrivateDataEXT(
    VkDevice device, VkObjectType objectType, uint64_t objectHandle,
    VkPrivateDataSlot privateDataSlot, uint64_t* pData) {
    cf_vkGetPrivateData(device, objectType, objectHandle, privateDataSlot, pData);
}
