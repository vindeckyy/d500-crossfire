#include "cf_internal.h"
#include "cf_unwrap_gen.h"
#include <algorithm>

extern void cf_unwrap_template_data(CfArena& arena, const CfDescriptorUpdateTemplate* tpl,
                                    const void* pData, int gpu, const void** outData);

// =============================================================================
// Command Pools & Dual Command Buffer Allocation
// Each virtual CfCommandBuffer owns:
//   - real[0], real[1]: full command stream for GPU0 & GPU1
//   - uploadCb[0], uploadCb[1]: upload/transfer/barrier-only mirror for peer GPU
//     so mid-frame texture/buffer uploads stay synced across both GPUs in AFR!
// =============================================================================

VKAPI_ATTR VkResult VKAPI_CALL cf_vkCreateCommandPool(
    VkDevice device, const VkCommandPoolCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkCommandPool* pCommandPool) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    auto* cp = new CfCommandPool();
    cp->dev = dev;
    cp->queueFamilyIndex = pCreateInfo->queueFamilyIndex;

    for (int g = 0; g < 2; ++g) {
        VkResult r = dev->radv[g].vkCreateCommandPool(dev->real[g], pCreateInfo, pAllocator, &cp->real[g]);
        if (r != VK_SUCCESS) {
            if (g == 1) dev->radv[0].vkDestroyCommandPool(dev->real[0], cp->real[0], pAllocator);
            delete cp;
            return r;
        }
    }
    *pCommandPool = reinterpret_cast<VkCommandPool>(cp);
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL cf_vkDestroyCommandPool(
    VkDevice device, VkCommandPool commandPool, const VkAllocationCallbacks* pAllocator) {
    if (!commandPool) return;
    auto* dev = reinterpret_cast<CfDevice*>(device);
    auto* cp = reinterpret_cast<CfCommandPool*>(commandPool);
    if (cf_get_config().mode != CfMode::SINGLE && dev->physDev->hasPeer && !pAllocator) {
        cf_defer_destroy(dev, [dev, cp]() {
            for (int g = 0; g < 2; ++g)
                if (cp->real[g]) dev->radv[g].vkDestroyCommandPool(dev->real[g], cp->real[g], nullptr);
            for (auto* cb : cp->allocated) delete cb;
            cp->allocated.clear();
            delete cp;
        });
        return;
    }
    for (int g = 0; g < 2; ++g) {
        if (cp->real[g]) dev->radv[g].vkDestroyCommandPool(dev->real[g], cp->real[g], pAllocator);
    }
    for (auto* cb : cp->allocated) delete cb;
    cp->allocated.clear();
    delete cp;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkResetCommandPool(
    VkDevice device, VkCommandPool commandPool, VkCommandPoolResetFlags flags) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    auto* cp = reinterpret_cast<CfCommandPool*>(commandPool);
    VkResult res = VK_SUCCESS;
    for (int g = 0; g < 2; ++g) {
        VkResult r = dev->radv[g].vkResetCommandPool(dev->real[g], cp->real[g], flags);
        if (r != VK_SUCCESS && res == VK_SUCCESS) res = r;
    }
    return res;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkAllocateCommandBuffers(
    VkDevice device, const VkCommandBufferAllocateInfo* pAllocateInfo, VkCommandBuffer* pCommandBuffers) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    auto* cp = reinterpret_cast<CfCommandPool*>(pAllocateInfo->commandPool);
    uint32_t cnt = pAllocateInfo->commandBufferCount;

    std::vector<VkCommandBuffer> raw0(cnt), raw1(cnt), up0(cnt, VK_NULL_HANDLE), up1(cnt, VK_NULL_HANDLE);
    VkCommandBufferAllocateInfo ai = *pAllocateInfo;

    ai.commandPool = cp->real[0];
    VkResult r0 = dev->radv[0].vkAllocateCommandBuffers(dev->real[0], &ai, raw0.data());
    if (r0 != VK_SUCCESS) return r0;

    ai.commandPool = cp->real[1];
    VkResult r1 = dev->radv[1].vkAllocateCommandBuffers(dev->real[1], &ai, raw1.data());
    if (r1 != VK_SUCCESS) {
        dev->radv[0].vkFreeCommandBuffers(dev->real[0], cp->real[0], cnt, raw0.data());
        return r1;
    }

    // Allocate companion upload-mirror primary CBs for primary CBs
    if (pAllocateInfo->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
        ai.commandPool = cp->real[0];
        dev->radv[0].vkAllocateCommandBuffers(dev->real[0], &ai, up0.data());
        ai.commandPool = cp->real[1];
        dev->radv[1].vkAllocateCommandBuffers(dev->real[1], &ai, up1.data());
    }

    std::lock_guard<std::mutex> lock(cp->mutex);
    for (uint32_t i = 0; i < cnt; ++i) {
        auto* cb = new CfCommandBuffer();
        set_loader_magic_value(&cb->loaderData);
        cb->dev = dev;
        cb->pool = cp;
        cb->level = pAllocateInfo->level;
        cb->real[0] = raw0[i];
        cb->real[1] = raw1[i];
        cb->uploadCb[0] = up0[i];
        cb->uploadCb[1] = up1[i];
        cp->allocated.push_back(cb);
        pCommandBuffers[i] = reinterpret_cast<VkCommandBuffer>(cb);
    }
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL cf_vkFreeCommandBuffers(
    VkDevice device, VkCommandPool commandPool,
    uint32_t commandBufferCount, const VkCommandBuffer* pCommandBuffers) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    auto* cp = reinterpret_cast<CfCommandPool*>(commandPool);
    std::vector<VkCommandBuffer> r0, r1;
    r0.reserve(commandBufferCount * 2);
    r1.reserve(commandBufferCount * 2);
    {
        std::lock_guard<std::mutex> lock(cp->mutex);
        for (uint32_t i = 0; i < commandBufferCount; ++i) {
            auto* cb = reinterpret_cast<CfCommandBuffer*>(pCommandBuffers[i]);
            if (!cb) continue;
            if (cb->real[0]) r0.push_back(cb->real[0]);
            if (cb->uploadCb[0]) r0.push_back(cb->uploadCb[0]);
            if (cb->real[1]) r1.push_back(cb->real[1]);
            if (cb->uploadCb[1]) r1.push_back(cb->uploadCb[1]);
            cp->allocated.erase(std::remove(cp->allocated.begin(), cp->allocated.end(), cb), cp->allocated.end());
            delete cb;
        }
    }
    if (!r0.empty()) dev->radv[0].vkFreeCommandBuffers(dev->real[0], cp->real[0], (uint32_t)r0.size(), r0.data());
    if (!r1.empty()) dev->radv[1].vkFreeCommandBuffers(dev->real[1], cp->real[1], (uint32_t)r1.size(), r1.data());
}

static void reset_cb_state(CfCommandBuffer* cb) {
    cb->recording = false;
    cb->inRenderPass = false;
    cb->currentPassIsSwapchain = false;
    cb->currentPassSfrEligible = false;
    cb->currentPassExtent = {0, 0};
    cb->hasDrawOrDispatch = false;
    cb->hasUploadCommands = false;
    cb->touchesSwapchain = false;
    cb->swapchainImageIndex = -1;
    cb->targetSwapchain = nullptr;
    cb->writtenImages.clear();
    cb->readImages.clear();
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkResetCommandBuffer(
    VkCommandBuffer commandBuffer, VkCommandBufferResetFlags flags) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    reset_cb_state(cb);
    VkResult res = VK_SUCCESS;
    for (int g = 0; g < 2; ++g) {
        VkResult r = cb->dev->radv[g].vkResetCommandBuffer(cb->real[g], flags);
        if (r != VK_SUCCESS && res == VK_SUCCESS) res = r;
        if (cb->uploadCb[g]) cb->dev->radv[g].vkResetCommandBuffer(cb->uploadCb[g], flags);
    }
    return res;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkBeginCommandBuffer(
    VkCommandBuffer commandBuffer, const VkCommandBufferBeginInfo* pBeginInfo) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    reset_cb_state(cb);
    cb->recording = true;

    CfArena arena;
    for (int g = 0; g < 2; ++g) {
        const auto* u = cf_unwrap_VkCommandBufferBeginInfo(arena, pBeginInfo, g);
        VkResult r = cb->dev->radv[g].vkBeginCommandBuffer(cb->real[g], u);
        if (r != VK_SUCCESS) return r;
        if (cb->uploadCb[g]) {
            VkCommandBufferBeginInfo ubi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            ubi.flags = pBeginInfo->flags;
            cb->dev->radv[g].vkBeginCommandBuffer(cb->uploadCb[g], &ubi);
        }
    }
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkEndCommandBuffer(VkCommandBuffer commandBuffer) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    cb->recording = false;
    VkResult res = VK_SUCCESS;
    for (int g = 0; g < 2; ++g) {
        VkResult r = cb->dev->radv[g].vkEndCommandBuffer(cb->real[g]);
        if (r != VK_SUCCESS && res == VK_SUCCESS) res = r;
        if (cb->uploadCb[g]) cb->dev->radv[g].vkEndCommandBuffer(cb->uploadCb[g]);
    }
    return res;
}

// =============================================================================
// SFR Half-Screen Rect Clamping Helper
// =============================================================================

static VkRect2D clamp_rect_for_sfr(const VkRect2D& r, uint32_t H, uint32_t splitY, int gpu) {
    int32_t y0 = r.offset.y;
    int32_t y1 = r.offset.y + (int32_t)r.extent.height;
    int32_t band0 = (gpu == 0) ? 0 : (int32_t)splitY;
    int32_t band1 = (gpu == 0) ? (int32_t)splitY : (int32_t)H;
    int32_t cy0 = std::max(y0, band0);
    int32_t cy1 = std::min(y1, band1);
    VkRect2D out = r;
    if (cy1 <= cy0) {
        out.offset.y = band0;
        out.extent.height = 0;
    } else {
        out.offset.y = cy0;
        out.extent.height = (uint32_t)(cy1 - cy0);
    }
    return out;
}

static uint32_t get_sfr_split_y(CfCommandBuffer* cb) {
    if (cb->targetSwapchain && cb->targetSwapchain->sfrSplitY > 0)
        return cb->targetSwapchain->sfrSplitY;
    uint32_t h = cb->currentPassExtent.height;
    return std::max(1u, std::min(h - 1, (uint32_t)(h * cf_get_config().sfr_split)));
}

static void record_unique_img(std::vector<CfImage*>& vec, CfImage* img) {
    if (!img || img->isSwapchain) return;
    if (std::find(vec.begin(), vec.end(), img) == vec.end())
        vec.push_back(img);
}

// =============================================================================
// Render Pass & Dynamic Rendering Hooks
// =============================================================================

VKAPI_ATTR void VKAPI_CALL cf_vkCmdBeginRenderPass(
    VkCommandBuffer commandBuffer, const VkRenderPassBeginInfo* pRenderPassBegin, VkSubpassContents contents) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    auto* fb = reinterpret_cast<CfFramebuffer*>(pRenderPassBegin->framebuffer);
    auto* rp = reinterpret_cast<CfRenderPass*>(pRenderPassBegin->renderPass);
    cb->inRenderPass = true;
    cb->currentPassIsSwapchain = (fb && fb->isSwapchain);
    cb->currentPassExtent = {fb ? fb->width : pRenderPassBegin->renderArea.extent.width,
                             fb ? fb->height : pRenderPassBegin->renderArea.extent.height};

    if (fb && fb->isSwapchain) {
        cb->touchesSwapchain = true;
        cb->swapchainImageIndex = fb->swapchainImageIndex;
        cb->targetSwapchain = fb->swapchain;
    }

    // Track non-swapchain attachment writes/reads for hazard detection
    if (fb && rp) {
        for (size_t i = 0; i < fb->attachments.size(); ++i) {
            CfImage* img = fb->attachments[i];
            if (!img || img->isSwapchain) continue;
            if (i < rp->attachmentLoadOps.size() && rp->attachmentLoadOps[i] == VK_ATTACHMENT_LOAD_OP_LOAD) {
                record_unique_img(cb->readImages, img);
            }
            if (i < rp->attachmentStoreOps.size() && rp->attachmentStoreOps[i] == VK_ATTACHMENT_STORE_OP_STORE) {
                record_unique_img(cb->writtenImages, img);
            }
        }
    }

    // Also inspect imageless framebuffer attachments in pNext (VkRenderPassAttachmentBeginInfo)
    for (auto* p = reinterpret_cast<const VkBaseInStructure*>(pRenderPassBegin->pNext); p; p = p->pNext) {
        if (p->sType == VK_STRUCTURE_TYPE_RENDER_PASS_ATTACHMENT_BEGIN_INFO) {
            auto* abi = reinterpret_cast<const VkRenderPassAttachmentBeginInfo*>(p);
            for (uint32_t i = 0; i < abi->attachmentCount; ++i) {
                auto* iv = reinterpret_cast<CfImageView*>(abi->pAttachments[i]);
                if (iv && iv->image && iv->image->isSwapchain) {
                    cb->currentPassIsSwapchain = true;
                    cb->touchesSwapchain = true;
                    cb->swapchainImageIndex = iv->image->swapchainIndex;
                    cb->targetSwapchain = iv->image->swapchain;
                }
            }
        }
    }

    cb->currentPassSfrEligible = (cf_get_config().mode == CfMode::SFR && cb->currentPassIsSwapchain && cb->currentPassExtent.height >= 4);

    CfArena arena;
    for (int g = 0; g < 2; ++g) {
        VkRenderPassBeginInfo bi = *cf_unwrap_VkRenderPassBeginInfo(arena, pRenderPassBegin, g);
        if (cb->currentPassSfrEligible) {
            bi.renderArea = clamp_rect_for_sfr(bi.renderArea, cb->currentPassExtent.height, get_sfr_split_y(cb), g);
        }
        cb->dev->radv[g].vkCmdBeginRenderPass(cb->real[g], &bi, contents);
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdBeginRenderPass2(
    VkCommandBuffer commandBuffer, const VkRenderPassBeginInfo* pRenderPassBegin, const VkSubpassBeginInfo* pSubpassBeginInfo) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    auto* fb = reinterpret_cast<CfFramebuffer*>(pRenderPassBegin->framebuffer);
    cb->inRenderPass = true;
    cb->currentPassIsSwapchain = (fb && fb->isSwapchain);
    cb->currentPassExtent = {fb ? fb->width : pRenderPassBegin->renderArea.extent.width,
                             fb ? fb->height : pRenderPassBegin->renderArea.extent.height};
    if (fb && fb->isSwapchain) {
        cb->touchesSwapchain = true;
        cb->swapchainImageIndex = fb->swapchainImageIndex;
        cb->targetSwapchain = fb->swapchain;
    }
    cb->currentPassSfrEligible = (cf_get_config().mode == CfMode::SFR && cb->currentPassIsSwapchain && cb->currentPassExtent.height >= 4);

    CfArena arena;
    for (int g = 0; g < 2; ++g) {
        VkRenderPassBeginInfo bi = *cf_unwrap_VkRenderPassBeginInfo(arena, pRenderPassBegin, g);
        if (cb->currentPassSfrEligible) {
            bi.renderArea = clamp_rect_for_sfr(bi.renderArea, cb->currentPassExtent.height, get_sfr_split_y(cb), g);
        }
        cb->dev->radv[g].vkCmdBeginRenderPass2(cb->real[g], &bi, pSubpassBeginInfo);
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdBeginRenderPass2KHR(
    VkCommandBuffer commandBuffer, const VkRenderPassBeginInfo* pRenderPassBegin, const VkSubpassBeginInfo* pSubpassBeginInfo) {
    cf_vkCmdBeginRenderPass2(commandBuffer, pRenderPassBegin, pSubpassBeginInfo);
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdEndRenderPass(VkCommandBuffer commandBuffer) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    cb->inRenderPass = false;
    cb->currentPassIsSwapchain = false;
    cb->currentPassSfrEligible = false;
    for (int g = 0; g < 2; ++g)
        cb->dev->radv[g].vkCmdEndRenderPass(cb->real[g]);
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdEndRenderPass2(
    VkCommandBuffer commandBuffer, const VkSubpassEndInfo* pSubpassEndInfo) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    cb->inRenderPass = false;
    cb->currentPassIsSwapchain = false;
    cb->currentPassSfrEligible = false;
    for (int g = 0; g < 2; ++g)
        cb->dev->radv[g].vkCmdEndRenderPass2(cb->real[g], pSubpassEndInfo);
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdEndRenderPass2KHR(
    VkCommandBuffer commandBuffer, const VkSubpassEndInfo* pSubpassEndInfo) {
    cf_vkCmdEndRenderPass2(commandBuffer, pSubpassEndInfo);
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdNextSubpass(VkCommandBuffer commandBuffer, VkSubpassContents contents) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    for (int g = 0; g < 2; ++g) cb->dev->radv[g].vkCmdNextSubpass(cb->real[g], contents);
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdNextSubpass2(
    VkCommandBuffer commandBuffer, const VkSubpassBeginInfo* pSubpassBeginInfo, const VkSubpassEndInfo* pSubpassEndInfo) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    for (int g = 0; g < 2; ++g) cb->dev->radv[g].vkCmdNextSubpass2(cb->real[g], pSubpassBeginInfo, pSubpassEndInfo);
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdNextSubpass2KHR(
    VkCommandBuffer commandBuffer, const VkSubpassBeginInfo* pSubpassBeginInfo, const VkSubpassEndInfo* pSubpassEndInfo) {
    cf_vkCmdNextSubpass2(commandBuffer, pSubpassBeginInfo, pSubpassEndInfo);
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdBeginRendering(
    VkCommandBuffer commandBuffer, const VkRenderingInfo* pRenderingInfo) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    cb->inRenderPass = true;
    cb->currentPassIsSwapchain = false;
    cb->currentPassExtent = pRenderingInfo->renderArea.extent;

    for (uint32_t i = 0; i < pRenderingInfo->colorAttachmentCount; ++i) {
        const auto& att = pRenderingInfo->pColorAttachments[i];
        auto* iv = reinterpret_cast<CfImageView*>(att.imageView);
        if (iv && iv->image) {
            if (iv->image->isSwapchain) {
                cb->currentPassIsSwapchain = true;
                cb->touchesSwapchain = true;
                cb->swapchainImageIndex = iv->image->swapchainIndex;
                cb->targetSwapchain = iv->image->swapchain;
            } else {
                if (att.loadOp == VK_ATTACHMENT_LOAD_OP_LOAD) record_unique_img(cb->readImages, iv->image);
                if (att.storeOp == VK_ATTACHMENT_STORE_OP_STORE) record_unique_img(cb->writtenImages, iv->image);
            }
        }
    }
    cb->currentPassSfrEligible = (cf_get_config().mode == CfMode::SFR && cb->currentPassIsSwapchain && cb->currentPassExtent.height >= 4);

    CfArena arena;
    for (int g = 0; g < 2; ++g) {
        VkRenderingInfo ri = *cf_unwrap_VkRenderingInfo(arena, pRenderingInfo, g);
        if (cb->currentPassSfrEligible) {
            ri.renderArea = clamp_rect_for_sfr(ri.renderArea, cb->currentPassExtent.height, get_sfr_split_y(cb), g);
        }
        cb->dev->radv[g].vkCmdBeginRendering(cb->real[g], &ri);
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdBeginRenderingKHR(
    VkCommandBuffer commandBuffer, const VkRenderingInfo* pRenderingInfo) {
    cf_vkCmdBeginRendering(commandBuffer, pRenderingInfo);
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdEndRendering(VkCommandBuffer commandBuffer) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    cb->inRenderPass = false;
    cb->currentPassIsSwapchain = false;
    cb->currentPassSfrEligible = false;
    for (int g = 0; g < 2; ++g) cb->dev->radv[g].vkCmdEndRendering(cb->real[g]);
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdEndRenderingKHR(VkCommandBuffer commandBuffer) {
    cf_vkCmdEndRendering(commandBuffer);
}

// =============================================================================
// SFR Scissor & Pipeline Bind Hooks
// =============================================================================

VKAPI_ATTR void VKAPI_CALL cf_vkCmdSetScissor(
    VkCommandBuffer commandBuffer, uint32_t firstScissor, uint32_t scissorCount, const VkRect2D* pScissors) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    CfArena arena;
    for (int g = 0; g < 2; ++g) {
        if (cb->currentPassSfrEligible && scissorCount > 0) {
            VkRect2D* clamped = arena.alloc<VkRect2D>(scissorCount);
            uint32_t splitY = get_sfr_split_y(cb);
            for (uint32_t i = 0; i < scissorCount; ++i)
                clamped[i] = clamp_rect_for_sfr(pScissors[i], cb->currentPassExtent.height, splitY, g);
            cb->dev->radv[g].vkCmdSetScissor(cb->real[g], firstScissor, scissorCount, clamped);
        } else {
            cb->dev->radv[g].vkCmdSetScissor(cb->real[g], firstScissor, scissorCount, pScissors);
        }
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdSetScissorWithCount(
    VkCommandBuffer commandBuffer, uint32_t scissorCount, const VkRect2D* pScissors) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    CfArena arena;
    for (int g = 0; g < 2; ++g) {
        if (cb->currentPassSfrEligible && scissorCount > 0) {
            VkRect2D* clamped = arena.alloc<VkRect2D>(scissorCount);
            uint32_t splitY = get_sfr_split_y(cb);
            for (uint32_t i = 0; i < scissorCount; ++i)
                clamped[i] = clamp_rect_for_sfr(pScissors[i], cb->currentPassExtent.height, splitY, g);
            cb->dev->radv[g].vkCmdSetScissorWithCount(cb->real[g], scissorCount, clamped);
        } else {
            cb->dev->radv[g].vkCmdSetScissorWithCount(cb->real[g], scissorCount, pScissors);
        }
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdSetScissorWithCountEXT(
    VkCommandBuffer commandBuffer, uint32_t scissorCount, const VkRect2D* pScissors) {
    cf_vkCmdSetScissorWithCount(commandBuffer, scissorCount, pScissors);
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdBindPipeline(
    VkCommandBuffer commandBuffer, VkPipelineBindPoint pipelineBindPoint, VkPipeline pipeline) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    auto* cp = reinterpret_cast<CfPipeline*>(pipeline);
    for (int g = 0; g < 2; ++g) {
        cb->dev->radv[g].vkCmdBindPipeline(cb->real[g], pipelineBindPoint, cp ? cp->real[g] : VK_NULL_HANDLE);
    }
    if (cp && cp->forcedDynamicScissor && !cp->staticScissors.empty()) {
        cf_vkCmdSetScissor(commandBuffer, 0, (uint32_t)cp->staticScissors.size(), cp->staticScissors.data());
    }
}

// =============================================================================
// Descriptor Binding (Hazard Read Tracking)
// =============================================================================

VKAPI_ATTR void VKAPI_CALL cf_vkCmdBindDescriptorSets(
    VkCommandBuffer commandBuffer, VkPipelineBindPoint pipelineBindPoint, VkPipelineLayout layout,
    uint32_t firstSet, uint32_t descriptorSetCount, const VkDescriptorSet* pDescriptorSets,
    uint32_t dynamicOffsetCount, const uint32_t* pDynamicOffsets) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    for (uint32_t i = 0; i < descriptorSetCount; ++i) {
        auto* ds = reinterpret_cast<CfDescriptorSet*>(pDescriptorSets[i]);
        if (!ds) continue;
        for (auto* img : ds->sampledImages) record_unique_img(cb->readImages, img);
        for (auto* img : ds->storageImages) {
            record_unique_img(cb->readImages, img);
            record_unique_img(cb->writtenImages, img);
        }
    }
    CfArena arena;
    for (int g = 0; g < 2; ++g) {
        const auto* sets = cf_unwrap_handle_array(arena, pDescriptorSets, descriptorSetCount, g);
        cb->dev->radv[g].vkCmdBindDescriptorSets(
            cb->real[g], pipelineBindPoint, cf_unwrap_handle(layout, g),
            firstSet, descriptorSetCount, sets, dynamicOffsetCount, pDynamicOffsets);
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdBindDescriptorSets2(
    VkCommandBuffer commandBuffer, const VkBindDescriptorSetsInfo* pInfo) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    CfArena arena;
    for (int g = 0; g < 2; ++g) {
        const auto* u = cf_unwrap_VkBindDescriptorSetsInfo(arena, pInfo, g);
        cb->dev->radv[g].vkCmdBindDescriptorSets2(cb->real[g], u);
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdBindDescriptorSets2KHR(
    VkCommandBuffer commandBuffer, const VkBindDescriptorSetsInfo* pInfo) {
    cf_vkCmdBindDescriptorSets2(commandBuffer, pInfo);
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdPushDescriptorSet(
    VkCommandBuffer commandBuffer, VkPipelineBindPoint pipelineBindPoint, VkPipelineLayout layout,
    uint32_t set, uint32_t descriptorWriteCount, const VkWriteDescriptorSet* pDescriptorWrites) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    CfArena arena;
    for (int g = 0; g < 2; ++g) {
        auto* uw = arena.alloc<VkWriteDescriptorSet>(descriptorWriteCount);
        for (uint32_t i = 0; i < descriptorWriteCount; ++i)
            uw[i] = *cf_unwrap_VkWriteDescriptorSet(arena, &pDescriptorWrites[i], g);
        cb->dev->radv[g].vkCmdPushDescriptorSet(
            cb->real[g], pipelineBindPoint, cf_unwrap_handle(layout, g), set, descriptorWriteCount, uw);
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdPushDescriptorSetKHR(
    VkCommandBuffer commandBuffer, VkPipelineBindPoint pipelineBindPoint, VkPipelineLayout layout,
    uint32_t set, uint32_t descriptorWriteCount, const VkWriteDescriptorSet* pDescriptorWrites) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    CfArena arena;
    for (int g = 0; g < 2; ++g) {
        auto* uw = arena.alloc<VkWriteDescriptorSet>(descriptorWriteCount);
        for (uint32_t i = 0; i < descriptorWriteCount; ++i)
            uw[i] = *cf_unwrap_VkWriteDescriptorSet(arena, &pDescriptorWrites[i], g);
        cb->dev->radv[g].vkCmdPushDescriptorSetKHR(
            cb->real[g], pipelineBindPoint, cf_unwrap_handle(layout, g), set, descriptorWriteCount, uw);
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdPushDescriptorSetWithTemplate(
    VkCommandBuffer commandBuffer, VkDescriptorUpdateTemplate descriptorUpdateTemplate,
    VkPipelineLayout layout, uint32_t set, const void* pData) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    auto* tpl = reinterpret_cast<CfDescriptorUpdateTemplate*>(descriptorUpdateTemplate);
    CfArena arena;
    for (int g = 0; g < 2; ++g) {
        const void* uData = nullptr;
        cf_unwrap_template_data(arena, tpl, pData, g, &uData);
        cb->dev->radv[g].vkCmdPushDescriptorSetWithTemplate(
            cb->real[g], tpl->real[g], cf_unwrap_handle(layout, g), set, uData);
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdPushDescriptorSetWithTemplateKHR(
    VkCommandBuffer commandBuffer, VkDescriptorUpdateTemplate descriptorUpdateTemplate,
    VkPipelineLayout layout, uint32_t set, const void* pData) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    auto* tpl = reinterpret_cast<CfDescriptorUpdateTemplate*>(descriptorUpdateTemplate);
    CfArena arena;
    for (int g = 0; g < 2; ++g) {
        const void* uData = nullptr;
        cf_unwrap_template_data(arena, tpl, pData, g, &uData);
        cb->dev->radv[g].vkCmdPushDescriptorSetWithTemplateKHR(
            cb->real[g], tpl->real[g], cf_unwrap_handle(layout, g), set, uData);
    }
}

// =============================================================================
// Draw & Dispatch Hooks (Marks CB as Render/Compute Work!)
// =============================================================================

VKAPI_ATTR void VKAPI_CALL cf_vkCmdDraw(
    VkCommandBuffer commandBuffer, uint32_t vertexCount, uint32_t instanceCount,
    uint32_t firstVertex, uint32_t firstInstance) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    cb->hasDrawOrDispatch = true;
    for (int g = 0; g < 2; ++g)
        cb->dev->radv[g].vkCmdDraw(cb->real[g], vertexCount, instanceCount, firstVertex, firstInstance);
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdDrawIndexed(
    VkCommandBuffer commandBuffer, uint32_t indexCount, uint32_t instanceCount,
    uint32_t firstIndex, int32_t vertexOffset, uint32_t firstInstance) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    cb->hasDrawOrDispatch = true;
    for (int g = 0; g < 2; ++g)
        cb->dev->radv[g].vkCmdDrawIndexed(cb->real[g], indexCount, instanceCount, firstIndex, vertexOffset, firstInstance);
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdDrawIndirect(
    VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset, uint32_t drawCount, uint32_t stride) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    cb->hasDrawOrDispatch = true;
    for (int g = 0; g < 2; ++g)
        cb->dev->radv[g].vkCmdDrawIndirect(cb->real[g], cf_unwrap_handle(buffer, g), offset, drawCount, stride);
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdDrawIndexedIndirect(
    VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset, uint32_t drawCount, uint32_t stride) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    cb->hasDrawOrDispatch = true;
    for (int g = 0; g < 2; ++g)
        cb->dev->radv[g].vkCmdDrawIndexedIndirect(cb->real[g], cf_unwrap_handle(buffer, g), offset, drawCount, stride);
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdDrawIndirectCount(
    VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset,
    VkBuffer countBuffer, VkDeviceSize countBufferOffset, uint32_t maxDrawCount, uint32_t stride) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    cb->hasDrawOrDispatch = true;
    for (int g = 0; g < 2; ++g)
        cb->dev->radv[g].vkCmdDrawIndirectCount(cb->real[g], cf_unwrap_handle(buffer, g), offset,
            cf_unwrap_handle(countBuffer, g), countBufferOffset, maxDrawCount, stride);
}
VKAPI_ATTR void VKAPI_CALL cf_vkCmdDrawIndirectCountKHR(
    VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkBuffer c, VkDeviceSize co, uint32_t m, uint32_t s) {
    cf_vkCmdDrawIndirectCount(cb, b, o, c, co, m, s);
}
VKAPI_ATTR void VKAPI_CALL cf_vkCmdDrawIndirectCountAMD(
    VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkBuffer c, VkDeviceSize co, uint32_t m, uint32_t s) {
    cf_vkCmdDrawIndirectCount(cb, b, o, c, co, m, s);
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdDrawIndexedIndirectCount(
    VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset,
    VkBuffer countBuffer, VkDeviceSize countBufferOffset, uint32_t maxDrawCount, uint32_t stride) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    cb->hasDrawOrDispatch = true;
    for (int g = 0; g < 2; ++g)
        cb->dev->radv[g].vkCmdDrawIndexedIndirectCount(cb->real[g], cf_unwrap_handle(buffer, g), offset,
            cf_unwrap_handle(countBuffer, g), countBufferOffset, maxDrawCount, stride);
}
VKAPI_ATTR void VKAPI_CALL cf_vkCmdDrawIndexedIndirectCountKHR(
    VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkBuffer c, VkDeviceSize co, uint32_t m, uint32_t s) {
    cf_vkCmdDrawIndexedIndirectCount(cb, b, o, c, co, m, s);
}
VKAPI_ATTR void VKAPI_CALL cf_vkCmdDrawIndexedIndirectCountAMD(
    VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkBuffer c, VkDeviceSize co, uint32_t m, uint32_t s) {
    cf_vkCmdDrawIndexedIndirectCount(cb, b, o, c, co, m, s);
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdDispatch(
    VkCommandBuffer commandBuffer, uint32_t x, uint32_t y, uint32_t z) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    cb->hasDrawOrDispatch = true;
    for (int g = 0; g < 2; ++g) cb->dev->radv[g].vkCmdDispatch(cb->real[g], x, y, z);
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdDispatchIndirect(
    VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    cb->hasDrawOrDispatch = true;
    for (int g = 0; g < 2; ++g)
        cb->dev->radv[g].vkCmdDispatchIndirect(cb->real[g], cf_unwrap_handle(buffer, g), offset);
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdDispatchBase(
    VkCommandBuffer commandBuffer, uint32_t bx, uint32_t by, uint32_t bz, uint32_t x, uint32_t y, uint32_t z) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    cb->hasDrawOrDispatch = true;
    for (int g = 0; g < 2; ++g) cb->dev->radv[g].vkCmdDispatchBase(cb->real[g], bx, by, bz, x, y, z);
}
VKAPI_ATTR void VKAPI_CALL cf_vkCmdDispatchBaseKHR(
    VkCommandBuffer cb, uint32_t bx, uint32_t by, uint32_t bz, uint32_t x, uint32_t y, uint32_t z) {
    cf_vkCmdDispatchBase(cb, bx, by, bz, x, y, z);
}

// =============================================================================
// Transfer & Barrier Hooks (Mirrors Asset Uploads into uploadCb[0..1]!)
// =============================================================================

static inline VkImageLayout remap_barrier_layout_gpu1(CfImage* img, VkImageLayout l) {
    if (img && img->isSwapchain && l == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR)
        return VK_IMAGE_LAYOUT_GENERAL;
    return l;
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdCopyBuffer(
    VkCommandBuffer commandBuffer, VkBuffer srcBuffer, VkBuffer dstBuffer,
    uint32_t regionCount, const VkBufferCopy* pRegions) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    auto* src = reinterpret_cast<CfBuffer*>(srcBuffer);
    auto* dst = reinterpret_cast<CfBuffer*>(dstBuffer);
    // Mirror uploads from host-visible staging or non-render buffers into uploadCb!
    bool isUpload = (!cb->inRenderPass && cb->uploadCb[0] != VK_NULL_HANDLE);
    if (isUpload) cb->hasUploadCommands = true;
    for (int g = 0; g < 2; ++g) {
        cb->dev->radv[g].vkCmdCopyBuffer(cb->real[g], src->real[g], dst->real[g], regionCount, pRegions);
        if (isUpload)
            cb->dev->radv[g].vkCmdCopyBuffer(cb->uploadCb[g], src->real[g], dst->real[g], regionCount, pRegions);
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdCopyBuffer2(VkCommandBuffer commandBuffer, const VkCopyBufferInfo2* pCopyBufferInfo) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    bool isUpload = (!cb->inRenderPass && cb->uploadCb[0] != VK_NULL_HANDLE);
    if (isUpload) cb->hasUploadCommands = true;
    CfArena arena;
    for (int g = 0; g < 2; ++g) {
        const auto* u = cf_unwrap_VkCopyBufferInfo2(arena, pCopyBufferInfo, g);
        cb->dev->radv[g].vkCmdCopyBuffer2(cb->real[g], u);
        if (isUpload) cb->dev->radv[g].vkCmdCopyBuffer2(cb->uploadCb[g], u);
    }
}
VKAPI_ATTR void VKAPI_CALL cf_vkCmdCopyBuffer2KHR(VkCommandBuffer cb, const VkCopyBufferInfo2* info) {
    cf_vkCmdCopyBuffer2(cb, info);
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdCopyBufferToImage(
    VkCommandBuffer commandBuffer, VkBuffer srcBuffer, VkImage dstImage,
    VkImageLayout dstImageLayout, uint32_t regionCount, const VkBufferImageCopy* pRegions) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    auto* dst = reinterpret_cast<CfImage*>(dstImage);
    if (dst && dst->isSwapchain) {
        cb->touchesSwapchain = true;
        cb->swapchainImageIndex = dst->swapchainIndex;
        cb->targetSwapchain = dst->swapchain;
    }
    bool isUpload = (!cb->inRenderPass && cb->uploadCb[0] && dst && !dst->isSwapchain);
    if (isUpload) cb->hasUploadCommands = true;
    for (int g = 0; g < 2; ++g) {
        VkImageLayout l = (g == 1) ? remap_barrier_layout_gpu1(dst, dstImageLayout) : dstImageLayout;
        cb->dev->radv[g].vkCmdCopyBufferToImage(cb->real[g], cf_unwrap_handle(srcBuffer, g), dst->real[g], l, regionCount, pRegions);
        if (isUpload)
            cb->dev->radv[g].vkCmdCopyBufferToImage(cb->uploadCb[g], cf_unwrap_handle(srcBuffer, g), dst->real[g], l, regionCount, pRegions);
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdCopyBufferToImage2(
    VkCommandBuffer commandBuffer, const VkCopyBufferToImageInfo2* pInfo) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    auto* dst = reinterpret_cast<CfImage*>(pInfo->dstImage);
    if (dst && dst->isSwapchain) {
        cb->touchesSwapchain = true; cb->swapchainImageIndex = dst->swapchainIndex; cb->targetSwapchain = dst->swapchain;
    }
    bool isUpload = (!cb->inRenderPass && cb->uploadCb[0] && dst && !dst->isSwapchain);
    if (isUpload) cb->hasUploadCommands = true;
    CfArena arena;
    for (int g = 0; g < 2; ++g) {
        const auto* u = cf_unwrap_VkCopyBufferToImageInfo2(arena, pInfo, g);
        cb->dev->radv[g].vkCmdCopyBufferToImage2(cb->real[g], u);
        if (isUpload) cb->dev->radv[g].vkCmdCopyBufferToImage2(cb->uploadCb[g], u);
    }
}
VKAPI_ATTR void VKAPI_CALL cf_vkCmdCopyBufferToImage2KHR(VkCommandBuffer cb, const VkCopyBufferToImageInfo2* pInfo) {
    cf_vkCmdCopyBufferToImage2(cb, pInfo);
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdCopyImageToBuffer(
    VkCommandBuffer commandBuffer, VkImage srcImage, VkImageLayout srcImageLayout,
    VkBuffer dstBuffer, uint32_t regionCount, const VkBufferImageCopy* pRegions) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    auto* src = reinterpret_cast<CfImage*>(srcImage);
    for (int g = 0; g < 2; ++g) {
        VkImageLayout l = (g == 1) ? remap_barrier_layout_gpu1(src, srcImageLayout) : srcImageLayout;
        cb->dev->radv[g].vkCmdCopyImageToBuffer(cb->real[g], src->real[g], l, cf_unwrap_handle(dstBuffer, g), regionCount, pRegions);
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdCopyImageToBuffer2(
    VkCommandBuffer commandBuffer, const VkCopyImageToBufferInfo2* pInfo) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    CfArena arena;
    for (int g = 0; g < 2; ++g) {
        const auto* u = cf_unwrap_VkCopyImageToBufferInfo2(arena, pInfo, g);
        cb->dev->radv[g].vkCmdCopyImageToBuffer2(cb->real[g], u);
    }
}
VKAPI_ATTR void VKAPI_CALL cf_vkCmdCopyImageToBuffer2KHR(VkCommandBuffer cb, const VkCopyImageToBufferInfo2* pInfo) {
    cf_vkCmdCopyImageToBuffer2(cb, pInfo);
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdCopyImage(
    VkCommandBuffer commandBuffer, VkImage srcImage, VkImageLayout srcImageLayout,
    VkImage dstImage, VkImageLayout dstImageLayout, uint32_t regionCount, const VkImageCopy* pRegions) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    auto* src = reinterpret_cast<CfImage*>(srcImage);
    auto* dst = reinterpret_cast<CfImage*>(dstImage);
    if (dst && dst->isSwapchain) {
        cb->touchesSwapchain = true; cb->swapchainImageIndex = dst->swapchainIndex; cb->targetSwapchain = dst->swapchain;
    }
    record_unique_img(cb->readImages, src);
    record_unique_img(cb->writtenImages, dst);
    bool isUpload = (!cb->inRenderPass && cb->uploadCb[0] && dst && !dst->isSwapchain && src && !src->isRenderTarget);
    if (isUpload) cb->hasUploadCommands = true;
    for (int g = 0; g < 2; ++g) {
        VkImageLayout sl = (g == 1) ? remap_barrier_layout_gpu1(src, srcImageLayout) : srcImageLayout;
        VkImageLayout dl = (g == 1) ? remap_barrier_layout_gpu1(dst, dstImageLayout) : dstImageLayout;
        cb->dev->radv[g].vkCmdCopyImage(cb->real[g], src->real[g], sl, dst->real[g], dl, regionCount, pRegions);
        if (isUpload)
            cb->dev->radv[g].vkCmdCopyImage(cb->uploadCb[g], src->real[g], sl, dst->real[g], dl, regionCount, pRegions);
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdCopyImage2(VkCommandBuffer commandBuffer, const VkCopyImageInfo2* pInfo) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    auto* dst = reinterpret_cast<CfImage*>(pInfo->dstImage);
    if (dst && dst->isSwapchain) {
        cb->touchesSwapchain = true; cb->swapchainImageIndex = dst->swapchainIndex; cb->targetSwapchain = dst->swapchain;
    }
    CfArena arena;
    for (int g = 0; g < 2; ++g) {
        const auto* u = cf_unwrap_VkCopyImageInfo2(arena, pInfo, g);
        cb->dev->radv[g].vkCmdCopyImage2(cb->real[g], u);
    }
}
VKAPI_ATTR void VKAPI_CALL cf_vkCmdCopyImage2KHR(VkCommandBuffer cb, const VkCopyImageInfo2* pInfo) {
    cf_vkCmdCopyImage2(cb, pInfo);
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdBlitImage(
    VkCommandBuffer commandBuffer, VkImage srcImage, VkImageLayout srcImageLayout,
    VkImage dstImage, VkImageLayout dstImageLayout, uint32_t regionCount, const VkImageBlit* pRegions, VkFilter filter) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    auto* src = reinterpret_cast<CfImage*>(srcImage);
    auto* dst = reinterpret_cast<CfImage*>(dstImage);
    if (dst && dst->isSwapchain) {
        cb->touchesSwapchain = true; cb->swapchainImageIndex = dst->swapchainIndex; cb->targetSwapchain = dst->swapchain;
    }
    record_unique_img(cb->readImages, src);
    record_unique_img(cb->writtenImages, dst);
    for (int g = 0; g < 2; ++g) {
        VkImageLayout sl = (g == 1) ? remap_barrier_layout_gpu1(src, srcImageLayout) : srcImageLayout;
        VkImageLayout dl = (g == 1) ? remap_barrier_layout_gpu1(dst, dstImageLayout) : dstImageLayout;
        cb->dev->radv[g].vkCmdBlitImage(cb->real[g], src->real[g], sl, dst->real[g], dl, regionCount, pRegions, filter);
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdBlitImage2(VkCommandBuffer commandBuffer, const VkBlitImageInfo2* pInfo) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    auto* dst = reinterpret_cast<CfImage*>(pInfo->dstImage);
    if (dst && dst->isSwapchain) {
        cb->touchesSwapchain = true; cb->swapchainImageIndex = dst->swapchainIndex; cb->targetSwapchain = dst->swapchain;
    }
    CfArena arena;
    for (int g = 0; g < 2; ++g) {
        const auto* u = cf_unwrap_VkBlitImageInfo2(arena, pInfo, g);
        cb->dev->radv[g].vkCmdBlitImage2(cb->real[g], u);
    }
}
VKAPI_ATTR void VKAPI_CALL cf_vkCmdBlitImage2KHR(VkCommandBuffer cb, const VkBlitImageInfo2* pInfo) {
    cf_vkCmdBlitImage2(cb, pInfo);
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdResolveImage(
    VkCommandBuffer commandBuffer, VkImage srcImage, VkImageLayout srcImageLayout,
    VkImage dstImage, VkImageLayout dstImageLayout, uint32_t regionCount, const VkImageResolve* pRegions) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    auto* src = reinterpret_cast<CfImage*>(srcImage);
    auto* dst = reinterpret_cast<CfImage*>(dstImage);
    if (dst && dst->isSwapchain) {
        cb->touchesSwapchain = true; cb->swapchainImageIndex = dst->swapchainIndex; cb->targetSwapchain = dst->swapchain;
    }
    for (int g = 0; g < 2; ++g) {
        VkImageLayout sl = (g == 1) ? remap_barrier_layout_gpu1(src, srcImageLayout) : srcImageLayout;
        VkImageLayout dl = (g == 1) ? remap_barrier_layout_gpu1(dst, dstImageLayout) : dstImageLayout;
        cb->dev->radv[g].vkCmdResolveImage(cb->real[g], src->real[g], sl, dst->real[g], dl, regionCount, pRegions);
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdResolveImage2(VkCommandBuffer commandBuffer, const VkResolveImageInfo2* pInfo) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    auto* dst = reinterpret_cast<CfImage*>(pInfo->dstImage);
    if (dst && dst->isSwapchain) {
        cb->touchesSwapchain = true; cb->swapchainImageIndex = dst->swapchainIndex; cb->targetSwapchain = dst->swapchain;
    }
    CfArena arena;
    for (int g = 0; g < 2; ++g) {
        const auto* u = cf_unwrap_VkResolveImageInfo2(arena, pInfo, g);
        cb->dev->radv[g].vkCmdResolveImage2(cb->real[g], u);
    }
}
VKAPI_ATTR void VKAPI_CALL cf_vkCmdResolveImage2KHR(VkCommandBuffer cb, const VkResolveImageInfo2* pInfo) {
    cf_vkCmdResolveImage2(cb, pInfo);
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdUpdateBuffer(
    VkCommandBuffer commandBuffer, VkBuffer dstBuffer, VkDeviceSize dstOffset, VkDeviceSize dataSize, const void* pData) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    bool isUpload = (!cb->inRenderPass && cb->uploadCb[0] != VK_NULL_HANDLE);
    if (isUpload) cb->hasUploadCommands = true;
    for (int g = 0; g < 2; ++g) {
        VkBuffer b = cf_unwrap_handle(dstBuffer, g);
        cb->dev->radv[g].vkCmdUpdateBuffer(cb->real[g], b, dstOffset, dataSize, pData);
        if (isUpload) cb->dev->radv[g].vkCmdUpdateBuffer(cb->uploadCb[g], b, dstOffset, dataSize, pData);
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdFillBuffer(
    VkCommandBuffer commandBuffer, VkBuffer dstBuffer, VkDeviceSize dstOffset, VkDeviceSize size, uint32_t data) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    bool isUpload = (!cb->inRenderPass && cb->uploadCb[0] != VK_NULL_HANDLE);
    if (isUpload) cb->hasUploadCommands = true;
    for (int g = 0; g < 2; ++g) {
        VkBuffer b = cf_unwrap_handle(dstBuffer, g);
        cb->dev->radv[g].vkCmdFillBuffer(cb->real[g], b, dstOffset, size, data);
        if (isUpload) cb->dev->radv[g].vkCmdFillBuffer(cb->uploadCb[g], b, dstOffset, size, data);
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdClearColorImage(
    VkCommandBuffer commandBuffer, VkImage image, VkImageLayout imageLayout,
    const VkClearColorValue* pColor, uint32_t rangeCount, const VkImageSubresourceRange* pRanges) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    auto* img = reinterpret_cast<CfImage*>(image);
    if (img && img->isSwapchain) {
        cb->touchesSwapchain = true; cb->swapchainImageIndex = img->swapchainIndex; cb->targetSwapchain = img->swapchain;
    }
    for (int g = 0; g < 2; ++g) {
        VkImageLayout l = (g == 1) ? remap_barrier_layout_gpu1(img, imageLayout) : imageLayout;
        cb->dev->radv[g].vkCmdClearColorImage(cb->real[g], img->real[g], l, pColor, rangeCount, pRanges);
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdClearDepthStencilImage(
    VkCommandBuffer commandBuffer, VkImage image, VkImageLayout imageLayout,
    const VkClearDepthStencilValue* pDepthStencil, uint32_t rangeCount, const VkImageSubresourceRange* pRanges) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    auto* img = reinterpret_cast<CfImage*>(image);
    for (int g = 0; g < 2; ++g) {
        cb->dev->radv[g].vkCmdClearDepthStencilImage(cb->real[g], img->real[g], imageLayout, pDepthStencil, rangeCount, pRanges);
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdPipelineBarrier(
    VkCommandBuffer commandBuffer, VkPipelineStageFlags srcStageMask, VkPipelineStageFlags dstStageMask,
    VkDependencyFlags dependencyFlags,
    uint32_t memoryBarrierCount, const VkMemoryBarrier* pMemoryBarriers,
    uint32_t bufferMemoryBarrierCount, const VkBufferMemoryBarrier* pBufferMemoryBarriers,
    uint32_t imageMemoryBarrierCount, const VkImageMemoryBarrier* pImageMemoryBarriers) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    CfArena arena;

    bool mirrorUploadBarrier = (!cb->inRenderPass && cb->uploadCb[0] != VK_NULL_HANDLE);

    for (int g = 0; g < 2; ++g) {
        VkBufferMemoryBarrier* bb = nullptr;
        if (bufferMemoryBarrierCount > 0) {
            bb = arena.alloc<VkBufferMemoryBarrier>(bufferMemoryBarrierCount);
            for (uint32_t i = 0; i < bufferMemoryBarrierCount; ++i) {
                bb[i] = pBufferMemoryBarriers[i];
                bb[i].buffer = cf_unwrap_handle(bb[i].buffer, g);
            }
        }
        VkImageMemoryBarrier* ib = nullptr;
        VkImageMemoryBarrier* upIb = nullptr;
        uint32_t upIbCount = 0;
        if (imageMemoryBarrierCount > 0) {
            ib = arena.alloc<VkImageMemoryBarrier>(imageMemoryBarrierCount);
            upIb = arena.alloc<VkImageMemoryBarrier>(imageMemoryBarrierCount);
            for (uint32_t i = 0; i < imageMemoryBarrierCount; ++i) {
                auto* img = reinterpret_cast<CfImage*>(pImageMemoryBarriers[i].image);
                ib[i] = pImageMemoryBarriers[i];
                ib[i].image = img ? img->real[g] : VK_NULL_HANDLE;
                if (g == 1) {
                    ib[i].oldLayout = remap_barrier_layout_gpu1(img, ib[i].oldLayout);
                    ib[i].newLayout = remap_barrier_layout_gpu1(img, ib[i].newLayout);
                }
                if (mirrorUploadBarrier && img && !img->isSwapchain && !img->isRenderTarget) {
                    upIb[upIbCount++] = ib[i];
                }
            }
        }
        cb->dev->radv[g].vkCmdPipelineBarrier(
            cb->real[g], srcStageMask, dstStageMask, dependencyFlags,
            memoryBarrierCount, pMemoryBarriers,
            bufferMemoryBarrierCount, bb,
            imageMemoryBarrierCount, ib);
        if (mirrorUploadBarrier && (bufferMemoryBarrierCount > 0 || upIbCount > 0 || memoryBarrierCount > 0)) {
            cb->dev->radv[g].vkCmdPipelineBarrier(
                cb->uploadCb[g], srcStageMask, dstStageMask, dependencyFlags,
                memoryBarrierCount, pMemoryBarriers,
                bufferMemoryBarrierCount, bb,
                upIbCount, upIb);
        }
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdPipelineBarrier2(
    VkCommandBuffer commandBuffer, const VkDependencyInfo* pDependencyInfo) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    CfArena arena;
    bool mirrorUploadBarrier = (!cb->inRenderPass && cb->uploadCb[0] != VK_NULL_HANDLE);

    for (int g = 0; g < 2; ++g) {
        VkDependencyInfo di = *cf_unwrap_VkDependencyInfo(arena, pDependencyInfo, g);
        if (g == 1 && di.imageMemoryBarrierCount > 0) {
            auto* ib = arena.alloc<VkImageMemoryBarrier2>(di.imageMemoryBarrierCount);
            std::memcpy(ib, di.pImageMemoryBarriers, di.imageMemoryBarrierCount * sizeof(VkImageMemoryBarrier2));
            for (uint32_t i = 0; i < di.imageMemoryBarrierCount; ++i) {
                auto* origImg = reinterpret_cast<CfImage*>(pDependencyInfo->pImageMemoryBarriers[i].image);
                ib[i].oldLayout = remap_barrier_layout_gpu1(origImg, ib[i].oldLayout);
                ib[i].newLayout = remap_barrier_layout_gpu1(origImg, ib[i].newLayout);
            }
            di.pImageMemoryBarriers = ib;
        }
        cb->dev->radv[g].vkCmdPipelineBarrier2(cb->real[g], &di);
        if (mirrorUploadBarrier) {
            // Filter out swapchain/RT image barriers for uploadCb
            VkDependencyInfo udi = di;
            if (pDependencyInfo->imageMemoryBarrierCount > 0) {
                auto* uib = arena.alloc<VkImageMemoryBarrier2>(pDependencyInfo->imageMemoryBarrierCount);
                uint32_t uc = 0;
                for (uint32_t i = 0; i < pDependencyInfo->imageMemoryBarrierCount; ++i) {
                    auto* origImg = reinterpret_cast<CfImage*>(pDependencyInfo->pImageMemoryBarriers[i].image);
                    if (origImg && !origImg->isSwapchain && !origImg->isRenderTarget) {
                        uib[uc++] = di.pImageMemoryBarriers[i];
                    }
                }
                udi.imageMemoryBarrierCount = uc;
                udi.pImageMemoryBarriers = uib;
            }
            if (udi.memoryBarrierCount > 0 || udi.bufferMemoryBarrierCount > 0 || udi.imageMemoryBarrierCount > 0) {
                cb->dev->radv[g].vkCmdPipelineBarrier2(cb->uploadCb[g], &udi);
            }
        }
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdPipelineBarrier2KHR(
    VkCommandBuffer commandBuffer, const VkDependencyInfo* pDependencyInfo) {
    cf_vkCmdPipelineBarrier2(commandBuffer, pDependencyInfo);
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdExecuteCommands(
    VkCommandBuffer commandBuffer, uint32_t commandBufferCount, const VkCommandBuffer* pCommandBuffers) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    for (uint32_t i = 0; i < commandBufferCount; ++i) {
        auto* sec = reinterpret_cast<CfCommandBuffer*>(pCommandBuffers[i]);
        if (!sec) continue;
        if (sec->hasDrawOrDispatch) cb->hasDrawOrDispatch = true;
        if (sec->hasUploadCommands) cb->hasUploadCommands = true;
        for (auto* img : sec->readImages) record_unique_img(cb->readImages, img);
        for (auto* img : sec->writtenImages) record_unique_img(cb->writtenImages, img);
    }
    CfArena arena;
    for (int g = 0; g < 2; ++g) {
        const auto* cbs = cf_unwrap_cb_array(arena, pCommandBuffers, commandBufferCount, g);
        cb->dev->radv[g].vkCmdExecuteCommands(cb->real[g], commandBufferCount, cbs);
    }
}
