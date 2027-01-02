#include "cf_internal.h"
#include "cf_unwrap_gen.h"
#include <algorithm>

extern void cf_unwrap_template_data(CfArena& arena, const CfDescriptorUpdateTemplate* tpl,
                                    const void* pData, int gpu, const void** outData);

// =============================================================================
// CrossFire-VK v2.3 Command Buffers:
//   1. Single-GPU AFR Command Recording: On ONE_TIME_SUBMIT primary CBs in AFR,
//      locks `activeRecordGpu` to the target GPU at swapchain pass/dispatch entry
//      and takes direct single-GPU fast paths with zero CfArena allocations.
//   2. Intra-Pass State Deduplication: Skips redundant graphics BindPipeline,
//      SetViewport(0, 1), and BindDescriptorSets(set 0, 0 dynamic offsets) calls.
//   3. Safe SFR Zero-Area Scissor Draw Culling (`D500_CF_SFR_CULL=1`): Skips SFR
//      swapchain draws whose clamped per-GPU scissor has zero area when the bound
//      pipeline has no pre-rasterization storage writes, queries, or XFB.
//   4. Lazy `uploadCb` & Peer Metadata Init: Lazily records companion upload/event/
//      query ops and initializes GCN 1.0 CMASK/FMASK/HTILE peer attachments.
//   5. Dynamic SFR Timestamp Probes: Measures per-GPU render+copy ring time to
//      drive band-subdividing binary-search horizontal split balancing.
// =============================================================================

enum class SecTapeTag : uint8_t {
    BindPipeline = 1,
    SetViewport,
    SetScissor,
    SetScissorWithCount,
    SetStencilReference,
    SetStencilCompareMask,
    SetStencilWriteMask,
    SetDepthBias,
    SetBlendConstants,
    SetLineWidth,
    SetVertexInputEXT,
    BindDescriptorSets,
    BindVertexBuffers,
    BindIndexBuffer,
    PushConstants,
    ClearAttachments,
    Draw,
    DrawIndexed,
    DrawIndirect,
    DrawIndexedIndirect,
};

static inline void tape_bytes(std::vector<uint8_t>& t, const void* src, size_t n) {
    if (n == 0) return;
    const size_t o = t.size();
    t.resize(o + n);
    std::memcpy(t.data() + o, src, n);
}

template <typename T>
static inline void tape_pod(std::vector<uint8_t>& t, const T& v) {
    tape_bytes(t, &v, sizeof(T));
}

template <typename T>
static inline T tape_read_pod(const uint8_t*& p) {
    T v;
    std::memcpy(&v, p, sizeof(T));
    p += sizeof(T);
    return v;
}

static VkResult begin_sec_on_gpu(CfCommandBuffer* cb, int g) {
    VkCommandBufferInheritanceInfo inh{VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO};
    inh.renderPass = cb->secInhRp ? cb->secInhRp->real[g] : VK_NULL_HANDLE;
    inh.subpass = cb->secInhSubpass;
    inh.framebuffer = cb->secInhFb ? cb->secInhFb->real[g] : VK_NULL_HANDLE;
    inh.occlusionQueryEnable = cb->secInhOcclusion;
    inh.queryFlags = cb->secInhQueryFlags;
    inh.pipelineStatistics = cb->secInhPipeStats;

    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = cb->beginFlags;
    bi.pInheritanceInfo = &inh;
    VkResult r = cb->dev->radv[g].vkBeginCommandBuffer(cb->real[g], &bi);
    if (r == VK_SUCCESS) cb->realBegunMask |= (uint8_t)(1u << g);
    return r;
}

static void replay_sec_tape_to_gpu(CfCommandBuffer* cb, int g) {
    auto& radv = cb->dev->radv[g];
    VkCommandBuffer rcb = cb->real[g];
    const uint8_t* p = cb->secTape.data();
    const uint8_t* const end = p + cb->secTape.size();
    while (p < end) {
        const auto tag = static_cast<SecTapeTag>(*p++);
        switch (tag) {
            case SecTapeTag::BindPipeline: {
                auto bp = tape_read_pod<VkPipelineBindPoint>(p);
                auto* cp = tape_read_pod<CfPipeline*>(p);
                radv.vkCmdBindPipeline(rcb, bp, cp ? cp->real[g] : VK_NULL_HANDLE);
                break;
            }
            case SecTapeTag::SetViewport: {
                uint32_t first = tape_read_pod<uint32_t>(p);
                uint32_t cnt = tape_read_pod<uint32_t>(p);
                const auto* vps = reinterpret_cast<const VkViewport*>(p);
                p += sizeof(VkViewport) * cnt;
                radv.vkCmdSetViewport(rcb, first, cnt, vps);
                break;
            }
            case SecTapeTag::SetScissor: {
                uint32_t first = tape_read_pod<uint32_t>(p);
                uint32_t cnt = tape_read_pod<uint32_t>(p);
                const auto* scs = reinterpret_cast<const VkRect2D*>(p);
                p += sizeof(VkRect2D) * cnt;
                radv.vkCmdSetScissor(rcb, first, cnt, scs);
                break;
            }
            case SecTapeTag::SetScissorWithCount: {
                uint32_t cnt = tape_read_pod<uint32_t>(p);
                const auto* scs = reinterpret_cast<const VkRect2D*>(p);
                p += sizeof(VkRect2D) * cnt;
                radv.vkCmdSetScissorWithCount(rcb, cnt, scs);
                break;
            }
            case SecTapeTag::SetStencilReference: {
                auto face = tape_read_pod<VkStencilFaceFlags>(p);
                uint32_t ref = tape_read_pod<uint32_t>(p);
                radv.vkCmdSetStencilReference(rcb, face, ref);
                break;
            }
            case SecTapeTag::SetStencilCompareMask: {
                auto face = tape_read_pod<VkStencilFaceFlags>(p);
                uint32_t m = tape_read_pod<uint32_t>(p);
                radv.vkCmdSetStencilCompareMask(rcb, face, m);
                break;
            }
            case SecTapeTag::SetStencilWriteMask: {
                auto face = tape_read_pod<VkStencilFaceFlags>(p);
                uint32_t m = tape_read_pod<uint32_t>(p);
                radv.vkCmdSetStencilWriteMask(rcb, face, m);
                break;
            }
            case SecTapeTag::SetDepthBias: {
                float c = tape_read_pod<float>(p);
                float cl = tape_read_pod<float>(p);
                float sl = tape_read_pod<float>(p);
                radv.vkCmdSetDepthBias(rcb, c, cl, sl);
                break;
            }
            case SecTapeTag::SetBlendConstants: {
                const float* bc = reinterpret_cast<const float*>(p);
                p += sizeof(float) * 4;
                radv.vkCmdSetBlendConstants(rcb, bc);
                break;
            }
            case SecTapeTag::SetLineWidth: {
                float w = tape_read_pod<float>(p);
                radv.vkCmdSetLineWidth(rcb, w);
                break;
            }
            case SecTapeTag::SetVertexInputEXT: {
                uint32_t bCnt = tape_read_pod<uint32_t>(p);
                uint32_t aCnt = tape_read_pod<uint32_t>(p);
                const auto* binds = reinterpret_cast<const VkVertexInputBindingDescription2EXT*>(p);
                p += sizeof(VkVertexInputBindingDescription2EXT) * bCnt;
                const auto* attrs = reinterpret_cast<const VkVertexInputAttributeDescription2EXT*>(p);
                p += sizeof(VkVertexInputAttributeDescription2EXT) * aCnt;
                if (radv.vkCmdSetVertexInputEXT)
                    radv.vkCmdSetVertexInputEXT(rcb, bCnt, bCnt ? binds : nullptr, aCnt, aCnt ? attrs : nullptr);
                break;
            }
            case SecTapeTag::BindDescriptorSets: {
                auto bp = tape_read_pod<VkPipelineBindPoint>(p);
                auto layout = tape_read_pod<VkPipelineLayout>(p);
                uint32_t firstSet = tape_read_pod<uint32_t>(p);
                uint32_t setCnt = tape_read_pod<uint32_t>(p);
                uint32_t dynCnt = tape_read_pod<uint32_t>(p);
                const auto* wrappedSets = reinterpret_cast<const VkDescriptorSet*>(p);
                p += sizeof(VkDescriptorSet) * setCnt;
                const auto* dynOffs = reinterpret_cast<const uint32_t*>(p);
                p += sizeof(uint32_t) * dynCnt;
                VkDescriptorSet stackSets[16];
                std::vector<VkDescriptorSet> heapSets;
                VkDescriptorSet* outSets = stackSets;
                if (setCnt > 16) { heapSets.resize(setCnt); outSets = heapSets.data(); }
                for (uint32_t i = 0; i < setCnt; ++i) outSets[i] = cf_unwrap_handle(wrappedSets[i], g);
                radv.vkCmdBindDescriptorSets(rcb, bp, cf_unwrap_handle(layout, g), firstSet, setCnt, outSets,
                                             dynCnt, dynCnt ? dynOffs : nullptr);
                break;
            }
            case SecTapeTag::BindVertexBuffers: {
                uint32_t first = tape_read_pod<uint32_t>(p);
                uint32_t cnt = tape_read_pod<uint32_t>(p);
                const auto* wBufs = reinterpret_cast<const VkBuffer*>(p);
                p += sizeof(VkBuffer) * cnt;
                const auto* offs = reinterpret_cast<const VkDeviceSize*>(p);
                p += sizeof(VkDeviceSize) * cnt;
                VkBuffer stackBufs[16];
                std::vector<VkBuffer> heapBufs;
                VkBuffer* outBufs = stackBufs;
                if (cnt > 16) { heapBufs.resize(cnt); outBufs = heapBufs.data(); }
                for (uint32_t i = 0; i < cnt; ++i) outBufs[i] = cf_unwrap_handle(wBufs[i], g);
                radv.vkCmdBindVertexBuffers(rcb, first, cnt, outBufs, offs);
                break;
            }
            case SecTapeTag::BindIndexBuffer: {
                auto buf = tape_read_pod<VkBuffer>(p);
                auto off = tape_read_pod<VkDeviceSize>(p);
                auto it = tape_read_pod<VkIndexType>(p);
                radv.vkCmdBindIndexBuffer(rcb, cf_unwrap_handle(buf, g), off, it);
                break;
            }
            case SecTapeTag::PushConstants: {
                auto layout = tape_read_pod<VkPipelineLayout>(p);
                auto stages = tape_read_pod<VkShaderStageFlags>(p);
                uint32_t off = tape_read_pod<uint32_t>(p);
                uint32_t sz = tape_read_pod<uint32_t>(p);
                const void* vals = p;
                p += sz;
                radv.vkCmdPushConstants(rcb, cf_unwrap_handle(layout, g), stages, off, sz, vals);
                break;
            }
            case SecTapeTag::ClearAttachments: {
                uint32_t aCnt = tape_read_pod<uint32_t>(p);
                uint32_t rCnt = tape_read_pod<uint32_t>(p);
                const auto* atts = reinterpret_cast<const VkClearAttachment*>(p);
                p += sizeof(VkClearAttachment) * aCnt;
                const auto* rects = reinterpret_cast<const VkClearRect*>(p);
                p += sizeof(VkClearRect) * rCnt;
                radv.vkCmdClearAttachments(rcb, aCnt, atts, rCnt, rects);
                break;
            }
            case SecTapeTag::Draw: {
                uint32_t vc = tape_read_pod<uint32_t>(p);
                uint32_t ic = tape_read_pod<uint32_t>(p);
                uint32_t fv = tape_read_pod<uint32_t>(p);
                uint32_t fi = tape_read_pod<uint32_t>(p);
                radv.vkCmdDraw(rcb, vc, ic, fv, fi);
                break;
            }
            case SecTapeTag::DrawIndexed: {
                uint32_t ic = tape_read_pod<uint32_t>(p);
                uint32_t inst = tape_read_pod<uint32_t>(p);
                uint32_t fi = tape_read_pod<uint32_t>(p);
                int32_t vo = tape_read_pod<int32_t>(p);
                uint32_t finst = tape_read_pod<uint32_t>(p);
                radv.vkCmdDrawIndexed(rcb, ic, inst, fi, vo, finst);
                break;
            }
            case SecTapeTag::DrawIndirect: {
                auto buf = tape_read_pod<VkBuffer>(p);
                auto off = tape_read_pod<VkDeviceSize>(p);
                uint32_t dc = tape_read_pod<uint32_t>(p);
                uint32_t st = tape_read_pod<uint32_t>(p);
                radv.vkCmdDrawIndirect(rcb, cf_unwrap_handle(buf, g), off, dc, st);
                break;
            }
            case SecTapeTag::DrawIndexedIndirect: {
                auto buf = tape_read_pod<VkBuffer>(p);
                auto off = tape_read_pod<VkDeviceSize>(p);
                uint32_t dc = tape_read_pod<uint32_t>(p);
                uint32_t st = tape_read_pod<uint32_t>(p);
                radv.vkCmdDrawIndexedIndirect(rcb, cf_unwrap_handle(buf, g), off, dc, st);
                break;
            }
        }
    }
}

void cf_materialize_sec_peer_during_recording(CfCommandBuffer* cb) {
    if (!cb || !cb->secSingleTaped) return;
    const int peer = 1 - cb->activeRecordGpu;
    cb->secSingleTaped = false;
    if (peer >= 0 && peer <= 1 && !(cb->realBegunMask & (1u << peer))) {
        if (begin_sec_on_gpu(cb, peer) == VK_SUCCESS) {
            replay_sec_tape_to_gpu(cb, peer);
        }
    }
    cb->activeRecordGpu = -1;
    cb->recordedForGpu = -1;
    cb->secTape.clear();
}

static void materialize_sec_peer_after_end(CfCommandBuffer* cb, int g) {
    if (!cb || g < 0 || g > 1) return;
    if (!(cb->realBegunMask & (1u << g))) {
        if (begin_sec_on_gpu(cb, g) == VK_SUCCESS) {
            replay_sec_tape_to_gpu(cb, g);
            cb->dev->radv[g].vkEndCommandBuffer(cb->real[g]);
        }
    }
    cb->recordedForGpu = -1;
}

static inline void get_gpu_range(const CfCommandBuffer* cb, int& gStart, int& gEnd) {
    if (cb->activeRecordGpu >= 0) {
        gStart = cb->activeRecordGpu;
        gEnd = gStart + 1;
    } else {
        gStart = 0;
        gEnd = 2;
    }
}

static inline void maybe_lock_afr_gpu(CfCommandBuffer* cb, int preferredGpu) {
    if (cb->recordedForGpu >= 0) return;
    if (!cb->oneTimeSubmit || cb->dev->mode != CfMode::AFR || !cb->dev->hasPeer || !cb->dev->singleGpuRecord)
        return;
    // Never switch a CB to single-GPU mid-stream if an earlier transfer/non-RT image
    // barrier was already recorded into real[peer] instead of uploadCb[peer]!
    if (cb->hasUnmirroredTransfer)
        return;
    int target = preferredGpu;
    if (target != 0 && target != 1) {
        // Offscreen passes recorded on the presentation thread (after at least one swapchain
        // exists) cannot race ahead of vkQueuePresentKHR's frame flip, so locking them to
        // currentAfrGpu safely halves CPU recording work on shadow/HDR/compute passes too!
        // Worker threads (e.g. background bake jobs) keep dual-recording so they can never split.
        const uint64_t ptid = cb->dev->presentThreadTid.load(std::memory_order_relaxed);
        if (ptid != 0 && cb->dev->swapchainCount.load(std::memory_order_relaxed) > 0 &&
            cf_current_tid() == ptid) {
            target = cb->dev->currentAfrGpu.load(std::memory_order_relaxed);
        }
    }
    if (target != 0 && target != 1)
        return;
    cb->activeRecordGpu = target;
    cb->recordedForGpu = target;
}

static inline bool is_render_pass_secondary(const CfCommandBuffer* cb) {
    return cb->level == VK_COMMAND_BUFFER_LEVEL_SECONDARY &&
           (cb->beginFlags & VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT) != 0;
}

static inline bool can_mirror_upload(const CfCommandBuffer* cb) {
    return (!cb->inRenderPass && !is_render_pass_secondary(cb) &&
            cb->dev->mode == CfMode::AFR && cb->dev->hasPeer);
}

// Companion uploadCb[g] is NEVER inside a render pass, so query dummy-signals & event mirrors
// can be recorded into primary uploadCb[g] even while cb->real[g] IS inside a render pass!
// For RENDER_PASS_CONTINUE_BIT secondary CBs, companion ops are deferred onto the parent primary's
// uploadCb[g] at vkCmdExecuteCommands (never executing occlusion queries in a non-RP secondary CB!).
static inline bool can_mirror_peer_companion(const CfCommandBuffer* cb) {
    return (cb->dev->mode == CfMode::AFR && cb->dev->hasPeer && !is_render_pass_secondary(cb));
}

static inline bool should_defer_sec_companion(const CfCommandBuffer* cb) {
    return (cb->dev->mode == CfMode::AFR && cb->dev->hasPeer && is_render_pass_secondary(cb));
}

// Primary uploadCb[0..1] is pre-allocated in cf_vkAllocateCommandBuffers; lazy allocation here
// (guarded by pool->mutex) covers non-render-pass secondary companions and unit-test fixtures.
static bool ensure_upload_cb_begun(CfCommandBuffer* cb, int g) {
    if (cb->uploadError != VK_SUCCESS) return false;
    auto& radv = cb->dev->radv[g];
    if (!cb->uploadCb[g]) {
        std::unique_lock<std::mutex> plk;
        if (cb->pool) plk = std::unique_lock<std::mutex>(cb->pool->mutex);
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = cb->pool->real[g];
        ai.level = cb->level;
        ai.commandBufferCount = 1;
        cb->uploadError = radv.vkAllocateCommandBuffers(cb->dev->real[g], &ai, &cb->uploadCb[g]);
        if (cb->uploadError != VK_SUCCESS) return false;
    }
    if (!cb->uploadCbActive[g]) {
        VkCommandBufferInheritanceInfo inherit{VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO};
        VkCommandBufferBeginInfo ubi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        ubi.flags = cb->beginFlags & ~VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT;
        if (cb->level == VK_COMMAND_BUFFER_LEVEL_SECONDARY) ubi.pInheritanceInfo = &inherit;
        cb->uploadError = radv.vkBeginCommandBuffer(cb->uploadCb[g], &ubi);
        if (cb->uploadError != VK_SUCCESS) return false;
        cb->uploadCbActive[g] = true;
        cb->uploadCbEverBegun[g] = true;
    }
    cb->uploadCbHasCmds[g] = true;
    return true;
}

template <typename T>
static inline void record_unique_ptr(std::vector<T*>& vec, T* p) {
    if (!p) return;
    for (T* x : vec) if (x == p) return;
    vec.push_back(p);
}

static inline bool is_uploaded_image(const CfCommandBuffer* cb, const CfImage* img) {
    if (!img) return false;
    for (const CfImage* x : cb->uploadedImages) if (x == img) return true;
    return false;
}

// Determine which peer uploadCb(s) should receive mirrored uploads:
// - If recordedForGpu >= 0, ONLY peer = 1 - recordedForGpu can ever submit uploadCb!
// - If recordedForGpu == -1, both uploadCb[0] and uploadCb[1] may be needed if a render pass appears later.
static inline void get_upload_mirror_range(const CfCommandBuffer* cb, int& uStart, int& uEnd) {
    if (cb->recordedForGpu >= 0) {
        uStart = 1 - cb->recordedForGpu;
        uEnd = uStart + 1;
    } else {
        uStart = 0;
        uEnd = 2;
    }
}

static inline VkImageLayout remap_barrier_layout_gpu1(CfImage* img, VkImageLayout l) {
    if (img && img->isSwapchain && l == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR)
        return VK_IMAGE_LAYOUT_GENERAL;
    return l;
}

static inline VkImageAspectFlags cf_image_full_aspect(VkFormat fmt) {
    switch (fmt) {
        case VK_FORMAT_D16_UNORM_S8_UINT:
        case VK_FORMAT_D24_UNORM_S8_UINT:
        case VK_FORMAT_D32_SFLOAT_S8_UINT:
            return VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
        case VK_FORMAT_D16_UNORM:
        case VK_FORMAT_X8_D24_UNORM_PACK32:
        case VK_FORMAT_D32_SFLOAT:
            return VK_IMAGE_ASPECT_DEPTH_BIT;
        case VK_FORMAT_S8_UINT:
            return VK_IMAGE_ASPECT_STENCIL_BIT;
        default:
            return VK_IMAGE_ASPECT_COLOR_BIT;
    }
}

// CRITICAL GCN 1.0 TAHITI HARDWARE SAFETY:
// RADV enables CMASK, FMASK, and HTILE compression on color/MSAA/depth VkImages (COMPRESSION_EN=1)
// and ONLY initializes those VRAM metadata buffers when THAT GPU transitions from VK_IMAGE_LAYOUT_UNDEFINED!
// In AFR mode, if an RT/Depth image is created and first used on Frame N (GPU0), peer GPU1 must ALSO
// execute a one-time UNDEFINED -> layout transition via uploadCb[peer] before Frame N+1 samples or
// renders to it with oldLayout != UNDEFINED (preventing CB/DB/TA hangs on uninitialized metadata!).
static inline void cf_ensure_peer_image_initialized(CfCommandBuffer* cb, CfImage* img, VkImageLayout targetLayout) {
    if (!cb || !img || img->isSwapchain || img->destroyed.load(std::memory_order_acquire) ||
        !cb->dev->hasPeer || cb->dev->mode != CfMode::AFR) return;
    if ((img->initGpuMask.load(std::memory_order_relaxed) & 0x3u) == 0x3u) return;

    VkImageAspectFlags aspect = cf_image_full_aspect(img->format);
    VkImageLayout initLayout = targetLayout;
    if (initLayout == VK_IMAGE_LAYOUT_UNDEFINED || initLayout == VK_IMAGE_LAYOUT_PREINITIALIZED) {
        initLayout = (aspect & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT))
            ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
            : VK_IMAGE_LAYOUT_GENERAL;
    }

    if (cb->level == VK_COMMAND_BUFFER_LEVEL_SECONDARY) {
        for (const auto& p : cb->touchedRtImages) {
            if (p.first == img) return;
        }
        cb->touchedRtImages.emplace_back(cf_retain_image(img), initLayout);
        return;
    }

    if (cb->activeRecordGpu == 0 || cb->activeRecordGpu == 1) {
        img->initGpuMask.fetch_or((uint8_t)(1u << cb->activeRecordGpu), std::memory_order_relaxed);
    }

    if (!can_mirror_peer_companion(cb)) return;
    int uStart, uEnd;
    get_upload_mirror_range(cb, uStart, uEnd);
    for (int g = uStart; g < uEnd; ++g) {
        uint8_t bit = (uint8_t)(1u << g);
        if (img->initGpuMask.load(std::memory_order_relaxed) & bit) continue;
        uint8_t prev = img->initGpuMask.fetch_or(bit, std::memory_order_acq_rel);
        if (prev & bit) continue;
        if (!img->real[g] || img->destroyed.load(std::memory_order_acquire)) continue;

        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.srcAccessMask = 0;
        b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b.newLayout = (g == 1) ? remap_barrier_layout_gpu1(img, initLayout) : initLayout;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = img->real[g];
        b.subresourceRange = {aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};

        cb->hasUploadCommands = true;
        if (!ensure_upload_cb_begun(cb, g)) return;
        cb->dev->radv[g].vkCmdPipelineBarrier(
            cb->uploadCb[g],
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            0, 0, nullptr, 0, nullptr, 1, &b);
    }
}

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
    if (dev->mode != CfMode::SINGLE && dev->hasPeer && !pAllocator) {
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
    // CRITICAL AFR SAFETY: Guarantee BOTH GPUs finished all submitted CBs (including broadcast
    // uploads & uploadCb mirrors) from this pool before resetting IB memory! 1ns fast-path if done.
    if (!cf_wait_for_reuse(dev, cp)) return VK_ERROR_DEVICE_LOST;
    VkResult res = VK_SUCCESS;
    int gEnd = (dev->mode == CfMode::SINGLE) ? 1 : 2;
    for (int g = 0; g < gEnd; ++g) {
        VkResult r = dev->radv[g].vkResetCommandPool(dev->real[g], cp->real[g], flags);
        if (r != VK_SUCCESS && res == VK_SUCCESS) res = r;
    }
    std::lock_guard<std::mutex> lock(cp->mutex);
    for (auto* cb : cp->allocated) {
        cb->realBegunMask = 0;
        cb->uploadCbActive[0] = cb->uploadCbActive[1] = false;
        cb->uploadCbHasCmds[0] = cb->uploadCbHasCmds[1] = false;
        cb->uploadCbEverBegun[0] = cb->uploadCbEverBegun[1] = false;
    }
    return res;
}

VKAPI_ATTR void VKAPI_CALL cf_vkTrimCommandPool(
    VkDevice device, VkCommandPool commandPool, VkCommandPoolTrimFlags flags) {
    if (!commandPool) return;
    auto* dev = reinterpret_cast<CfDevice*>(device);
    auto* cp = reinterpret_cast<CfCommandPool*>(commandPool);
    // CRITICAL AFR SAFETY: Unity calls vkTrimCommandPool after mass asset unloads!
    // Must guarantee BOTH GPUs finished all submitted CBs from this pool before RADV trims IB BOs,
    // and reclaim retired deferred batches + stale VRAM/GART pool slabs immediately!
    if (!cf_wait_for_reuse(dev, cp)) return;
    {
        std::lock_guard<std::mutex> lock(cp->mutex);
        int gEnd = (dev->mode == CfMode::SINGLE) ? 1 : 2;
        for (int g = 0; g < gEnd; ++g) {
            if (dev->radv[g].vkTrimCommandPool && cp->real[g])
                dev->radv[g].vkTrimCommandPool(dev->real[g], cp->real[g], flags);
        }
    }
    if (dev->mode != CfMode::SINGLE && dev->hasPeer) {
        cf_flush_deferred_destroys(dev, false);
        cf_maintenance_trim_pools(dev, true);
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkTrimCommandPoolKHR(
    VkDevice device, VkCommandPool commandPool, VkCommandPoolTrimFlags flags) {
    cf_vkTrimCommandPool(device, commandPool, flags);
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

    // Pre-allocate companion upload-mirror primary CBs up front (zero pool allocation races during vkCmd* recording!)
    if (pAllocateInfo->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY && dev->mode == CfMode::AFR && dev->hasPeer) {
        ai.commandPool = cp->real[0];
        VkResult u0 = dev->radv[0].vkAllocateCommandBuffers(dev->real[0], &ai, up0.data());
        if (u0 != VK_SUCCESS) {
            dev->radv[0].vkFreeCommandBuffers(dev->real[0], cp->real[0], cnt, raw0.data());
            dev->radv[1].vkFreeCommandBuffers(dev->real[1], cp->real[1], cnt, raw1.data());
            return u0;
        }
        ai.commandPool = cp->real[1];
        VkResult u1 = dev->radv[1].vkAllocateCommandBuffers(dev->real[1], &ai, up1.data());
        if (u1 != VK_SUCCESS) {
            dev->radv[0].vkFreeCommandBuffers(dev->real[0], cp->real[0], cnt, up0.data());
            dev->radv[0].vkFreeCommandBuffers(dev->real[0], cp->real[0], cnt, raw0.data());
            dev->radv[1].vkFreeCommandBuffers(dev->real[1], cp->real[1], cnt, raw1.data());
            return u1;
        }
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
        cb->poolIndex = (uint32_t)cp->allocated.size();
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
    if (!cf_wait_for_reuse(dev, cp)) return;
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
            uint32_t idx = cb->poolIndex;
            if (idx < cp->allocated.size() && cp->allocated[idx] == cb) {
                CfCommandBuffer* back = cp->allocated.back();
                cp->allocated[idx] = back;
                if (back) back->poolIndex = idx;
                cp->allocated.pop_back();
            } else {
                cp->allocated.erase(std::remove(cp->allocated.begin(), cp->allocated.end(), cb), cp->allocated.end());
            }
            delete cb;
        }
    }
    if (!r0.empty()) dev->radv[0].vkFreeCommandBuffers(dev->real[0], cp->real[0], (uint32_t)r0.size(), r0.data());
    if (!r1.empty()) dev->radv[1].vkFreeCommandBuffers(dev->real[1], cp->real[1], (uint32_t)r1.size(), r1.data());
}

static inline void invalidate_cb_draw_state_cache(CfCommandBuffer* cb) {
    cb->lastGfxPipeline = VK_NULL_HANDLE;
    cb->lastGfxLayout = VK_NULL_HANDLE;
    cb->lastGfxDescSet0 = VK_NULL_HANDLE;
    cb->boundGfxValidMask = 0;
    cb->boundGfxDynCount = 0xFF;
    cb->hasLastViewport0 = false;
    cb->hasLastScissor0 = false;
    cb->hasLastStencilRef = false;
    cb->hasLastVb0 = false;
    cb->hasLastIb = false;
    cb->hasLastVi = false;
    cb->boundPipeCanCullSfr = false;
    cb->sfrScissorEmptyMask = 0;
    cb->sfrScissorDirtyEmptyMask = 0;
}

static inline void reset_cb_state(CfCommandBuffer* cb) {
    cb->recording = false;
    cb->oneTimeSubmit = false;
    cb->secSingleTaped = false;
    cb->secFromWorker = false;
    cb->secBeginFrame = 0;
    cb->secInhRp = nullptr;
    cb->secInhSubpass = 0;
    cb->secInhFb = nullptr;
    cb->secInhOcclusion = VK_FALSE;
    cb->secInhQueryFlags = 0;
    cb->secInhPipeStats = 0;
    if (!cb->secTape.empty()) cb->secTape.clear();
    cb->uploadError = VK_SUCCESS;
    cb->uploadCbActive[0] = false;
    cb->uploadCbActive[1] = false;
    cb->uploadCbHasCmds[0] = false;
    cb->uploadCbHasCmds[1] = false;
    cb->beginFlags = 0;
    cb->activeRecordGpu = -1;
    cb->recordedForGpu = -1;
    cb->inRenderPass = false;
    cb->currentPassIsSwapchain = false;
    cb->currentPassSfrEligible = false;
    cb->sfrTimestampActive = false;
    cb->sfrTimestampSlot = 0;
    cb->currentPassExtent = {0, 0};
    cb->openQueryGpusMask = 0;
    cb->hasDrawOrDispatch = false;
    cb->hasUploadCommands = false;
    cb->hasSharedHostWrite = false;
    cb->hasDeviceLocalTransfer = false;
    cb->hasUnmirroredTransfer = false;
    cb->hasQueryResolve = false;
    cb->lastResolvePool = nullptr;
    cb->lastResolveQuery = 0;
    cb->touchesSwapchain = false;
    cb->swapchainImageIndex = -1;
    cb->targetSwapchain = nullptr;
    cb->lastDescPool = nullptr;
    cb->xfbActive = false;
    invalidate_cb_draw_state_cache(cb);
    if (++cb->recordEpoch == 0) {
        std::memset(cb->seenDescSetEpoch, 0, sizeof(cb->seenDescSetEpoch));
        cb->recordEpoch = 1;
    }
    cb->secondaries.clear();
    if (!cb->usedDescPools.empty()) cb->usedDescPools.clear();
    if (!cb->usedDescSets.empty()) cb->usedDescSets.clear();
    if (!cb->writtenQueries.empty()) cb->writtenQueries.clear();
    if (!cb->secCompanionOps.empty()) cb->secCompanionOps.clear();
    if (!cb->uploadedImages.empty()) cb->uploadedImages.clear();
    if (!cb->writtenImages.empty()) {
        for (auto* img : cb->writtenImages) cf_release_image(img);
        cb->writtenImages.clear();
    }
    if (!cb->readImages.empty()) {
        for (auto* img : cb->readImages) cf_release_image(img);
        cb->readImages.clear();
    }
    if (!cb->touchedRtImages.empty()) {
        for (auto& p : cb->touchedRtImages) cf_release_image(p.first);
        cb->touchedRtImages.clear();
    }
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkResetCommandBuffer(
    VkCommandBuffer commandBuffer, VkCommandBufferResetFlags flags) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    if (!cf_wait_for_reuse(cb->dev, cb)) return VK_ERROR_DEVICE_LOST;
    bool ever0 = cb->uploadCbEverBegun[0];
    bool ever1 = cb->uploadCbEverBegun[1];
    uint8_t begunMask = cb->realBegunMask;
    reset_cb_state(cb);
    cb->realBegunMask = 0;
    cb->uploadCbEverBegun[0] = false;
    cb->uploadCbEverBegun[1] = false;

    int gEnd = (cb->dev->mode == CfMode::SINGLE) ? 1 : 2;
    VkResult res = VK_SUCCESS;
    for (int g = 0; g < gEnd; ++g) {
        if (begunMask == 0 || (begunMask & (1u << g))) {
            VkResult r = cb->dev->radv[g].vkResetCommandBuffer(cb->real[g], flags);
            if (r != VK_SUCCESS && res == VK_SUCCESS) res = r;
        }
        bool wasEver = (g == 0) ? ever0 : ever1;
        if (wasEver && cb->uploadCb[g]) {
            VkResult r = cb->dev->radv[g].vkResetCommandBuffer(cb->uploadCb[g], flags);
            if (r != VK_SUCCESS && res == VK_SUCCESS) res = r;
        }
    }
    return res;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkBeginCommandBuffer(
    VkCommandBuffer commandBuffer, const VkCommandBufferBeginInfo* pBeginInfo) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    // Protect implicit reset on pools with RESET_COMMAND_BUFFER_BIT if peer GPU is still executing!
    if (!cf_wait_for_reuse(cb->dev, cb)) return VK_ERROR_DEVICE_LOST;
    reset_cb_state(cb);
    cb->realBegunMask = 0;
    cb->recording = true;
    cb->beginFlags = pBeginInfo->flags;
    const bool isOneTime = (pBeginInfo->flags & VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT) != 0;
    cb->oneTimeSubmit = (cb->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) && isOneTime;

    // SINGLE mode: record ONLY on GPU0! Zero GPU1 work!
    if (cb->dev->mode == CfMode::SINGLE || !cb->dev->hasPeer) {
        cb->activeRecordGpu = 0;
        cb->recordedForGpu = 0;
        cb->realBegunMask = 1u;
        if (!pBeginInfo->pInheritanceInfo && !pBeginInfo->pNext) {
            return cb->dev->radv[0].vkBeginCommandBuffer(cb->real[0], pBeginInfo);
        }
        CfArena arena;
        const auto* u = cf_unwrap_VkCommandBufferBeginInfo(arena, pBeginInfo, 0);
        return cb->dev->radv[0].vkBeginCommandBuffer(cb->real[0], u);
    }

    // Predictive Single-GPU Secondary CB Recording (Unity NativeGfxJobs / multi-threaded URP):
    // Records ONE_TIME_SUBMIT | RENDER_PASS_CONTINUE secondary CBs onto only the predicted AFR GPU
    // while capturing a compact L1 command tape that self-heals on any rare misprediction!
    if (cb->level == VK_COMMAND_BUFFER_LEVEL_SECONDARY && isOneTime &&
        (pBeginInfo->flags & VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT) != 0 &&
        cb->dev->mode == CfMode::AFR && cb->dev->singleGpuRecord &&
        !pBeginInfo->pNext && pBeginInfo->pInheritanceInfo && !pBeginInfo->pInheritanceInfo->pNext &&
        cb->dev->swapchainCount.load(std::memory_order_relaxed) > 0) {
        const auto* inh = pBeginInfo->pInheritanceInfo;
        auto* inhRp = reinterpret_cast<CfRenderPass*>(inh->renderPass);
        auto* inhFb = reinterpret_cast<CfFramebuffer*>(inh->framebuffer);
        cb->secInhRp = inhRp;
        cb->secInhSubpass = inh->subpass;
        cb->secInhFb = inhFb;
        cb->secInhOcclusion = inh->occlusionQueryEnable;
        cb->secInhQueryFlags = inh->queryFlags;
        cb->secInhPipeStats = inh->pipelineStatistics;

        if (inhFb) {
            if (inhFb->isSwapchain) {
                cb->touchesSwapchain = true;
                cb->swapchainImageIndex = inhFb->swapchainImageIndex;
                cb->targetSwapchain = inhFb->swapchain;
            }
            for (size_t i = 0; i < inhFb->attachments.size(); ++i) {
                CfImage* img = inhFb->attachments[i];
                if (img && !img->isSwapchain) {
                    VkImageLayout fl = (inhRp && i < inhRp->attachmentInitialLayouts.size())
                        ? inhRp->attachmentInitialLayouts[i] : VK_IMAGE_LAYOUT_GENERAL;
                    cf_ensure_peer_image_initialized(cb, img, fl);
                }
            }
        }

        int predGpu = -1;
        if (inhFb && inhFb->isSwapchain && inhFb->swapchain &&
            inhFb->swapchainImageIndex >= 0 && inhFb->swapchainImageIndex < (int)inhFb->swapchain->slots.size()) {
            predGpu = inhFb->swapchain->slots[inhFb->swapchainImageIndex].ownerGpu;
        }
        if (predGpu != 0 && predGpu != 1) {
            const uint64_t ptid = cb->dev->presentThreadTid.load(std::memory_order_relaxed);
            const int curGpu = cb->dev->currentAfrGpu.load(std::memory_order_relaxed);
            if (ptid != 0 && cf_current_tid() == ptid) {
                predGpu = curGpu;
            } else {
                cb->secFromWorker = true;
                cb->secBeginFrame = cb->dev->frameCounter.load(std::memory_order_relaxed);
                const uint32_t lead = cb->dev->secWorkerLeadParity.load(std::memory_order_relaxed);
                predGpu = (lead & 1u) ? (1 - curGpu) : curGpu;
            }
        }
        if (predGpu == 0 || predGpu == 1) {
            cb->oneTimeSubmit = true;
            cb->activeRecordGpu = predGpu;
            cb->recordedForGpu = predGpu;
            cb->secSingleTaped = true;
            if (cb->secTape.capacity() < 32768) cb->secTape.reserve(65536);
            cb->secTape.clear();
            return begin_sec_on_gpu(cb, predGpu);
        }
    }

    // Dual-GPU mode: begin real[0] & real[1]; keep uploadCb[0..1] LAZY until an upload happens!
    cb->realBegunMask = 3u;
    if (!pBeginInfo->pInheritanceInfo && !pBeginInfo->pNext) {
        VkResult r0 = cb->dev->radv[0].vkBeginCommandBuffer(cb->real[0], pBeginInfo);
        if (r0 != VK_SUCCESS) return r0;
        return cb->dev->radv[1].vkBeginCommandBuffer(cb->real[1], pBeginInfo);
    }
    CfArena arena;
    for (int g = 0; g < 2; ++g) {
        const auto* u = cf_unwrap_VkCommandBufferBeginInfo(arena, pBeginInfo, g);
        VkResult r = cb->dev->radv[g].vkBeginCommandBuffer(cb->real[g], u);
        if (r != VK_SUCCESS) return r;
    }
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkEndCommandBuffer(VkCommandBuffer commandBuffer) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    cb->recording = false;

    if (cb->dev->mode == CfMode::SINGLE || !cb->dev->hasPeer) {
        return cb->dev->radv[0].vkEndCommandBuffer(cb->real[0]);
    }

    VkResult res = cb->uploadError;
    for (int g = 0; g < 2; ++g) {
        if (cb->realBegunMask & (1u << g)) {
            VkResult r = cb->dev->radv[g].vkEndCommandBuffer(cb->real[g]);
            if (r != VK_SUCCESS && res == VK_SUCCESS) res = r;
        }
        if (cb->uploadCbActive[g]) {
            VkResult r = cb->dev->radv[g].vkEndCommandBuffer(cb->uploadCb[g]);
            if (r != VK_SUCCESS && res == VK_SUCCESS) res = r;
            cb->uploadCbActive[g] = false;
        }
    }
    return res;
}

// =============================================================================
// SFR Half-Screen Rect Clamping & Timestamp Helpers
// =============================================================================

static inline VkRect2D clamp_rect_for_sfr(const VkRect2D& r, uint32_t H, uint32_t splitY, int gpu) {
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

static inline uint32_t get_sfr_split_y(CfCommandBuffer* cb) {
    if (cb->targetSwapchain) {
        if (cb->swapchainImageIndex >= 0 && cb->swapchainImageIndex < (int)cb->targetSwapchain->slots.size()) {
            uint32_t sy = cb->targetSwapchain->slots[cb->swapchainImageIndex].frameSplitY;
            if (sy > 0 && sy < cb->currentPassExtent.height) return sy;
        }
        if (cb->targetSwapchain->sfrSplitY > 0 && cb->targetSwapchain->sfrSplitY < cb->currentPassExtent.height)
            return cb->targetSwapchain->sfrSplitY;
    }
    uint32_t h = cb->currentPassExtent.height;
    return std::max(1u, std::min(h - 1, (uint32_t)(h * cf_get_config().sfr_split)));
}

static inline void maybe_begin_sfr_timestamps(CfCommandBuffer* cb) {
    cb->sfrTimestampActive = false;
    // Timestamps are also recorded for AFR swapchain passes (diagnostics only),
    // but strictly keep the SFR split bookkeeping below to real SFR passes: the
    // eligibility flag drives clamp_rect_for_sfr and stamps slot.frameSplitY,
    // which the handoff copy uses as a y-offset. Applying either during AFR
    // would split the render and copy a single band.
    const bool sfrPass = cb->currentPassSfrEligible;
    const bool tsPass = sfrPass ||
        ((cb->dev->mode == CfMode::AFR || cb->dev->mode == CfMode::SINGLE) &&
         cb->currentPassIsSwapchain && cb->currentPassExtent.height >= 4);
    if (!tsPass || !cb->targetSwapchain || cb->swapchainImageIndex < 0) return;
    auto* sc = cb->targetSwapchain;
    if (cb->oneTimeSubmit) sc->sfrHasOneTimeCb = true;
    uint32_t idx = (uint32_t)cb->swapchainImageIndex;
    if (sfrPass && idx < sc->slots.size()) {
        sc->slots[idx].frameSplitY = sc->sfrSplitY;
    }
    if (!sc->sfrQueryPool[0] || !sc->sfrQueryPool[1] || !cb->oneTimeSubmit) return;
    // Only stamp the GPUs this command buffer is actually recorded on. In AFR a
    // frame is recorded on exactly one GPU, so touching both would write into a
    // command buffer that is never submitted and read back as zero.
    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);
    for (int g = gStart; g < gEnd; ++g) {
        cb->dev->radv[g].vkCmdResetQueryPool(cb->real[g], sc->sfrQueryPool[g], idx * 4, 2);
        cb->dev->radv[g].vkCmdWriteTimestamp(cb->real[g], VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                             sc->sfrQueryPool[g], idx * 4 + 0);
    }
    cb->sfrTimestampActive = true;
    cb->sfrTimestampSlot = idx;
}

static inline void maybe_end_sfr_timestamps(CfCommandBuffer* cb) {
    if (!cb->sfrTimestampActive || !cb->targetSwapchain) return;
    auto* sc = cb->targetSwapchain;
    uint32_t idx = cb->sfrTimestampSlot;
    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);
    for (int g = gStart; g < gEnd; ++g) {
        cb->dev->radv[g].vkCmdWriteTimestamp(cb->real[g], VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                             sc->sfrQueryPool[g], idx * 4 + 1);
    }
    if (idx < sc->sfrQueryWritten.size()) sc->sfrQueryWritten[idx] = true;
    cb->sfrTimestampActive = false;
}

static inline void record_unique_img(std::vector<CfImage*>& vec, CfImage* img) {
    if (!img || img->isSwapchain) return;
    if (std::find(vec.begin(), vec.end(), img) == vec.end())
        vec.push_back(cf_retain_image(img));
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

    int preferredGpu = -1;
    if (fb && fb->isSwapchain) {
        cb->touchesSwapchain = true;
        cb->swapchainImageIndex = fb->swapchainImageIndex;
        cb->targetSwapchain = fb->swapchain;
        if (fb->swapchain && fb->swapchainImageIndex >= 0 &&
            fb->swapchainImageIndex < (int)fb->swapchain->slots.size()) {
            preferredGpu = fb->swapchain->slots[fb->swapchainImageIndex].ownerGpu;
        }
    }

    if (cb->dev->trackHazards && fb && rp) {
        for (size_t i = 0; i < fb->attachments.size(); ++i) {
            CfImage* img = fb->attachments[i];
            if (!img || img->isSwapchain) continue;
            if (i < rp->attachmentLoadOps.size() && rp->attachmentLoadOps[i] == VK_ATTACHMENT_LOAD_OP_LOAD)
                record_unique_img(cb->readImages, img);
            if (i < rp->attachmentStoreOps.size() && rp->attachmentStoreOps[i] == VK_ATTACHMENT_STORE_OP_STORE)
                record_unique_img(cb->writtenImages, img);
        }
    }

    if (pRenderPassBegin->pNext) {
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
                        if (iv->image->swapchain && iv->image->swapchainIndex >= 0 &&
                            iv->image->swapchainIndex < (int)iv->image->swapchain->slots.size()) {
                            preferredGpu = iv->image->swapchain->slots[iv->image->swapchainIndex].ownerGpu;
                        }
                    }
                }
            }
        }
    }

    // Lock single-GPU AFR recording BEFORE calling vkCmdBeginRenderPass!
    maybe_lock_afr_gpu(cb, preferredGpu);

    if (fb) {
        for (size_t i = 0; i < fb->attachments.size(); ++i) {
            CfImage* img = fb->attachments[i];
            if (img && !img->isSwapchain) {
                VkImageLayout fl = (rp && i < rp->attachmentInitialLayouts.size()) ? rp->attachmentInitialLayouts[i] : VK_IMAGE_LAYOUT_GENERAL;
                cf_ensure_peer_image_initialized(cb, img, fl);
            }
        }
    }
    if (pRenderPassBegin->pNext) {
        for (auto* p = reinterpret_cast<const VkBaseInStructure*>(pRenderPassBegin->pNext); p; p = p->pNext) {
            if (p->sType == VK_STRUCTURE_TYPE_RENDER_PASS_ATTACHMENT_BEGIN_INFO) {
                auto* abi = reinterpret_cast<const VkRenderPassAttachmentBeginInfo*>(p);
                for (uint32_t i = 0; i < abi->attachmentCount; ++i) {
                    auto* iv = reinterpret_cast<CfImageView*>(abi->pAttachments[i]);
                    if (iv && iv->image && !iv->image->isSwapchain) {
                        VkImageLayout fl = (rp && i < rp->attachmentInitialLayouts.size()) ? rp->attachmentInitialLayouts[i] : VK_IMAGE_LAYOUT_GENERAL;
                        cf_ensure_peer_image_initialized(cb, iv->image, fl);
                    }
                }
            }
        }
    }

    cb->currentPassSfrEligible = (cb->dev->mode == CfMode::SFR && cb->currentPassIsSwapchain && cb->currentPassExtent.height >= 4);
    invalidate_cb_draw_state_cache(cb);
    maybe_begin_sfr_timestamps(cb);

    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);

    if (!pRenderPassBegin->pNext) {
        for (int g = gStart; g < gEnd; ++g) {
            VkRenderPassBeginInfo bi = *pRenderPassBegin;
            bi.renderPass = rp ? rp->real[g] : VK_NULL_HANDLE;
            bi.framebuffer = fb ? fb->real[g] : VK_NULL_HANDLE;
            if (cb->currentPassSfrEligible) {
                bi.renderArea = clamp_rect_for_sfr(bi.renderArea, cb->currentPassExtent.height, get_sfr_split_y(cb), g);
            }
            cb->dev->radv[g].vkCmdBeginRenderPass(cb->real[g], &bi, contents);
        }
        return;
    }

    CfArena arena;
    for (int g = gStart; g < gEnd; ++g) {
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
    auto* rp = reinterpret_cast<CfRenderPass*>(pRenderPassBegin->renderPass);
    cb->inRenderPass = true;
    cb->currentPassIsSwapchain = (fb && fb->isSwapchain);
    cb->currentPassExtent = {fb ? fb->width : pRenderPassBegin->renderArea.extent.width,
                             fb ? fb->height : pRenderPassBegin->renderArea.extent.height};
    int preferredGpu = -1;
    if (fb && fb->isSwapchain) {
        cb->touchesSwapchain = true;
        cb->swapchainImageIndex = fb->swapchainImageIndex;
        cb->targetSwapchain = fb->swapchain;
        if (fb->swapchain && fb->swapchainImageIndex >= 0 &&
            fb->swapchainImageIndex < (int)fb->swapchain->slots.size()) {
            preferredGpu = fb->swapchain->slots[fb->swapchainImageIndex].ownerGpu;
        }
    }
    if (cb->dev->trackHazards && fb && rp) {
        for (size_t i = 0; i < fb->attachments.size(); ++i) {
            CfImage* img = fb->attachments[i];
            if (!img || img->isSwapchain) continue;
            if (i < rp->attachmentLoadOps.size() && rp->attachmentLoadOps[i] == VK_ATTACHMENT_LOAD_OP_LOAD)
                record_unique_img(cb->readImages, img);
            if (i < rp->attachmentStoreOps.size() && rp->attachmentStoreOps[i] == VK_ATTACHMENT_STORE_OP_STORE)
                record_unique_img(cb->writtenImages, img);
        }
    }
    if (pRenderPassBegin->pNext) {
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
                        if (iv->image->swapchain && iv->image->swapchainIndex >= 0 &&
                            iv->image->swapchainIndex < (int)iv->image->swapchain->slots.size()) {
                            preferredGpu = iv->image->swapchain->slots[iv->image->swapchainIndex].ownerGpu;
                        }
                    }
                }
            }
        }
    }
    maybe_lock_afr_gpu(cb, preferredGpu);
    if (fb) {
        for (size_t i = 0; i < fb->attachments.size(); ++i) {
            CfImage* img = fb->attachments[i];
            if (img && !img->isSwapchain) {
                VkImageLayout fl = (rp && i < rp->attachmentInitialLayouts.size()) ? rp->attachmentInitialLayouts[i] : VK_IMAGE_LAYOUT_GENERAL;
                cf_ensure_peer_image_initialized(cb, img, fl);
            }
        }
    }
    if (pRenderPassBegin->pNext) {
        for (auto* p = reinterpret_cast<const VkBaseInStructure*>(pRenderPassBegin->pNext); p; p = p->pNext) {
            if (p->sType == VK_STRUCTURE_TYPE_RENDER_PASS_ATTACHMENT_BEGIN_INFO) {
                auto* abi = reinterpret_cast<const VkRenderPassAttachmentBeginInfo*>(p);
                for (uint32_t i = 0; i < abi->attachmentCount; ++i) {
                    auto* iv = reinterpret_cast<CfImageView*>(abi->pAttachments[i]);
                    if (iv && iv->image && !iv->image->isSwapchain) {
                        VkImageLayout fl = (rp && i < rp->attachmentInitialLayouts.size()) ? rp->attachmentInitialLayouts[i] : VK_IMAGE_LAYOUT_GENERAL;
                        cf_ensure_peer_image_initialized(cb, iv->image, fl);
                    }
                }
            }
        }
    }
    cb->currentPassSfrEligible = (cb->dev->mode == CfMode::SFR && cb->currentPassIsSwapchain && cb->currentPassExtent.height >= 4);
    invalidate_cb_draw_state_cache(cb);
    maybe_begin_sfr_timestamps(cb);

    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);
    CfArena arena;
    for (int g = gStart; g < gEnd; ++g) {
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
    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);
    for (int g = gStart; g < gEnd; ++g)
        cb->dev->radv[g].vkCmdEndRenderPass(cb->real[g]);
    maybe_end_sfr_timestamps(cb);
    cb->inRenderPass = false;
    cb->currentPassIsSwapchain = false;
    cb->currentPassSfrEligible = false;
    cb->sfrScissorEmptyMask = 0;
    cb->sfrScissorDirtyEmptyMask = 0;
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdEndRenderPass2(
    VkCommandBuffer commandBuffer, const VkSubpassEndInfo* pSubpassEndInfo) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);
    for (int g = gStart; g < gEnd; ++g)
        cb->dev->radv[g].vkCmdEndRenderPass2(cb->real[g], pSubpassEndInfo);
    maybe_end_sfr_timestamps(cb);
    cb->inRenderPass = false;
    cb->currentPassIsSwapchain = false;
    cb->currentPassSfrEligible = false;
    cb->sfrScissorEmptyMask = 0;
    cb->sfrScissorDirtyEmptyMask = 0;
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdEndRenderPass2KHR(
    VkCommandBuffer commandBuffer, const VkSubpassEndInfo* pSubpassEndInfo) {
    cf_vkCmdEndRenderPass2(commandBuffer, pSubpassEndInfo);
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdNextSubpass(VkCommandBuffer commandBuffer, VkSubpassContents contents) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    cb->sfrScissorEmptyMask = 0;
    cb->sfrScissorDirtyEmptyMask = 0;
    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);
    for (int g = gStart; g < gEnd; ++g) cb->dev->radv[g].vkCmdNextSubpass(cb->real[g], contents);
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdNextSubpass2(
    VkCommandBuffer commandBuffer, const VkSubpassBeginInfo* pSubpassBeginInfo, const VkSubpassEndInfo* pSubpassEndInfo) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    cb->sfrScissorEmptyMask = 0;
    cb->sfrScissorDirtyEmptyMask = 0;
    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);
    for (int g = gStart; g < gEnd; ++g) cb->dev->radv[g].vkCmdNextSubpass2(cb->real[g], pSubpassBeginInfo, pSubpassEndInfo);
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

    int preferredGpu = -1;
    for (uint32_t i = 0; i < pRenderingInfo->colorAttachmentCount; ++i) {
        const auto& att = pRenderingInfo->pColorAttachments[i];
        auto* iv = reinterpret_cast<CfImageView*>(att.imageView);
        if (iv && iv->image) {
            if (iv->image->isSwapchain) {
                cb->currentPassIsSwapchain = true;
                cb->touchesSwapchain = true;
                cb->swapchainImageIndex = iv->image->swapchainIndex;
                cb->targetSwapchain = iv->image->swapchain;
                if (iv->image->swapchain && iv->image->swapchainIndex >= 0 &&
                    iv->image->swapchainIndex < (int)iv->image->swapchain->slots.size()) {
                    preferredGpu = iv->image->swapchain->slots[iv->image->swapchainIndex].ownerGpu;
                }
            } else if (cb->dev->trackHazards) {
                if (att.loadOp == VK_ATTACHMENT_LOAD_OP_LOAD) record_unique_img(cb->readImages, iv->image);
                if (att.storeOp == VK_ATTACHMENT_STORE_OP_STORE) record_unique_img(cb->writtenImages, iv->image);
            }
        }
    }
    maybe_lock_afr_gpu(cb, preferredGpu);
    for (uint32_t i = 0; i < pRenderingInfo->colorAttachmentCount; ++i) {
        const auto& att = pRenderingInfo->pColorAttachments[i];
        auto* iv = reinterpret_cast<CfImageView*>(att.imageView);
        if (iv && iv->image && !iv->image->isSwapchain)
            cf_ensure_peer_image_initialized(cb, iv->image, att.imageLayout);
        auto* riv = reinterpret_cast<CfImageView*>(att.resolveImageView);
        if (riv && riv->image && !riv->image->isSwapchain)
            cf_ensure_peer_image_initialized(cb, riv->image, att.resolveImageLayout);
    }
    if (pRenderingInfo->pDepthAttachment) {
        auto* div = reinterpret_cast<CfImageView*>(pRenderingInfo->pDepthAttachment->imageView);
        if (div && div->image && !div->image->isSwapchain)
            cf_ensure_peer_image_initialized(cb, div->image, pRenderingInfo->pDepthAttachment->imageLayout);
    }
    if (pRenderingInfo->pStencilAttachment) {
        auto* siv = reinterpret_cast<CfImageView*>(pRenderingInfo->pStencilAttachment->imageView);
        if (siv && siv->image && !siv->image->isSwapchain)
            cf_ensure_peer_image_initialized(cb, siv->image, pRenderingInfo->pStencilAttachment->imageLayout);
    }
    cb->currentPassSfrEligible = (cb->dev->mode == CfMode::SFR && cb->currentPassIsSwapchain && cb->currentPassExtent.height >= 4);
    invalidate_cb_draw_state_cache(cb);
    maybe_begin_sfr_timestamps(cb);

    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);
    CfArena arena;
    for (int g = gStart; g < gEnd; ++g) {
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
    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);
    for (int g = gStart; g < gEnd; ++g) cb->dev->radv[g].vkCmdEndRendering(cb->real[g]);
    maybe_end_sfr_timestamps(cb);
    cb->inRenderPass = false;
    cb->currentPassIsSwapchain = false;
    cb->currentPassSfrEligible = false;
    cb->sfrScissorEmptyMask = 0;
    cb->sfrScissorDirtyEmptyMask = 0;
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdEndRenderingKHR(VkCommandBuffer commandBuffer) {
    cf_vkCmdEndRendering(commandBuffer);
}

// =============================================================================
// SFR Scissor, Viewport, Pipeline & Vertex/Index/PushConstant Fast Paths!
// =============================================================================

static inline void flush_sfr_dirty_empty_scissors(CfCommandBuffer* cb) {
    uint8_t dirty = cb->sfrScissorDirtyEmptyMask;
    if (!dirty) return;
    for (int g = 0; g < 2; ++g) {
        if (dirty & (1u << g)) {
            VkRect2D emptyRect{{0, cb->sfrDirtyBandY[g]}, {0, 0}};
            cb->dev->radv[g].vkCmdSetScissor(cb->real[g], 0, 1, &emptyRect);
        }
    }
    cb->sfrScissorDirtyEmptyMask = 0;
}

static inline uint8_t get_sfr_draw_skip_mask(CfCommandBuffer* cb) {
    if (!cb->currentPassSfrEligible) return 0;
    if (cb->boundPipeCanCullSfr && cb->dev->sfrScissorCull && !cb->openQueryGpusMask && !cb->xfbActive) {
        return cb->sfrScissorEmptyMask;
    }
    if (cb->sfrScissorDirtyEmptyMask) flush_sfr_dirty_empty_scissors(cb);
    return 0;
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdSetScissor(
    VkCommandBuffer commandBuffer, uint32_t firstScissor, uint32_t scissorCount, const VkRect2D* pScissors) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    if (!cb->currentPassSfrEligible) {
        if (firstScissor == 0 && scissorCount == 1 && pScissors) {
            if (cb->hasLastScissor0 && std::memcmp(&cb->lastScissor0, pScissors, sizeof(VkRect2D)) == 0)
                return;
            cb->lastScissor0 = pScissors[0];
            cb->hasLastScissor0 = true;
        } else if (firstScissor == 0) {
            cb->hasLastScissor0 = false;
        }
    }
    const int ag = cb->activeRecordGpu;
    if (ag >= 0) {
        if (scissorCount > 0) {
            if (cb->secSingleTaped) {
                tape_pod(cb->secTape, SecTapeTag::SetScissor);
                tape_pod(cb->secTape, firstScissor);
                tape_pod(cb->secTape, scissorCount);
                tape_bytes(cb->secTape, pScissors, sizeof(VkRect2D) * scissorCount);
            }
            cb->dev->radv[ag].vkCmdSetScissor(cb->real[ag], firstScissor, scissorCount, pScissors);
        }
        return;
    }

    if (!cb->currentPassSfrEligible || scissorCount == 0) {
        if (scissorCount > 0) {
            cb->dev->radv[0].vkCmdSetScissor(cb->real[0], firstScissor, scissorCount, pScissors);
            cb->dev->radv[1].vkCmdSetScissor(cb->real[1], firstScissor, scissorCount, pScissors);
        }
        return;
    }

    const uint32_t H = cb->currentPassExtent.height;
    const uint32_t splitY = get_sfr_split_y(cb);
    if (firstScissor == 0 && scissorCount == 1 && cb->dev->sfrScissorCull) {
        const VkRect2D& r = pScissors[0];
        uint8_t emptyMask = 0;
        for (int g = 0; g < 2; ++g) {
            VkRect2D c = clamp_rect_for_sfr(r, H, splitY, g);
            if (c.extent.height == 0 || c.extent.width == 0) {
                emptyMask |= (uint8_t)(1u << g);
                cb->sfrScissorDirtyEmptyMask |= (uint8_t)(1u << g);
                cb->sfrDirtyBandY[g] = c.offset.y;
            } else {
                cb->sfrScissorDirtyEmptyMask &= (uint8_t)~(1u << g);
                cb->dev->radv[g].vkCmdSetScissor(cb->real[g], 0, 1, &c);
            }
        }
        cb->sfrScissorEmptyMask = emptyMask;
        return;
    }

    cb->sfrScissorEmptyMask = 0;
    cb->sfrScissorDirtyEmptyMask = 0;
    VkRect2D stackClamped[8];
    CfArena arena;
    VkRect2D* clamped = (scissorCount <= 8) ? stackClamped : arena.alloc<VkRect2D>(scissorCount);
    for (int g = 0; g < 2; ++g) {
        for (uint32_t i = 0; i < scissorCount; ++i)
            clamped[i] = clamp_rect_for_sfr(pScissors[i], H, splitY, g);
        cb->dev->radv[g].vkCmdSetScissor(cb->real[g], firstScissor, scissorCount, clamped);
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdSetScissorWithCount(
    VkCommandBuffer commandBuffer, uint32_t scissorCount, const VkRect2D* pScissors) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    cb->hasLastScissor0 = false;
    cb->sfrScissorEmptyMask = 0;
    cb->sfrScissorDirtyEmptyMask = 0;
    const int ag = cb->activeRecordGpu;
    if (ag >= 0) {
        if (cb->secSingleTaped) {
            tape_pod(cb->secTape, SecTapeTag::SetScissorWithCount);
            tape_pod(cb->secTape, scissorCount);
            if (scissorCount > 0 && pScissors)
                tape_bytes(cb->secTape, pScissors, sizeof(VkRect2D) * scissorCount);
        }
        cb->dev->radv[ag].vkCmdSetScissorWithCount(cb->real[ag], scissorCount, pScissors);
        return;
    }

    if (!cb->currentPassSfrEligible || scissorCount == 0) {
        cb->dev->radv[0].vkCmdSetScissorWithCount(cb->real[0], scissorCount, pScissors);
        cb->dev->radv[1].vkCmdSetScissorWithCount(cb->real[1], scissorCount, pScissors);
        return;
    }

    VkRect2D stackClamped[8];
    CfArena arena;
    VkRect2D* clamped = (scissorCount <= 8) ? stackClamped : arena.alloc<VkRect2D>(scissorCount);
    uint32_t splitY = get_sfr_split_y(cb);
    for (int g = 0; g < 2; ++g) {
        for (uint32_t i = 0; i < scissorCount; ++i)
            clamped[i] = clamp_rect_for_sfr(pScissors[i], cb->currentPassExtent.height, splitY, g);
        cb->dev->radv[g].vkCmdSetScissorWithCount(cb->real[g], scissorCount, clamped);
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdSetScissorWithCountEXT(
    VkCommandBuffer commandBuffer, uint32_t scissorCount, const VkRect2D* pScissors) {
    cf_vkCmdSetScissorWithCount(commandBuffer, scissorCount, pScissors);
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdSetViewport(
    VkCommandBuffer commandBuffer, uint32_t firstViewport, uint32_t viewportCount, const VkViewport* pViewports) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    if (firstViewport == 0 && viewportCount == 1 && pViewports) {
        if (cb->hasLastViewport0 && std::memcmp(&cb->lastViewport0, pViewports, sizeof(VkViewport)) == 0)
            return;
        cb->lastViewport0 = pViewports[0];
        cb->hasLastViewport0 = true;
    } else if (firstViewport == 0) {
        cb->hasLastViewport0 = false;
    }
    const int ag = cb->activeRecordGpu;
    if (ag >= 0) {
        if (cb->secSingleTaped && viewportCount > 0 && pViewports) {
            tape_pod(cb->secTape, SecTapeTag::SetViewport);
            tape_pod(cb->secTape, firstViewport);
            tape_pod(cb->secTape, viewportCount);
            tape_bytes(cb->secTape, pViewports, sizeof(VkViewport) * viewportCount);
        }
        cb->dev->radv[ag].vkCmdSetViewport(cb->real[ag], firstViewport, viewportCount, pViewports);
        return;
    }
    cb->dev->radv[0].vkCmdSetViewport(cb->real[0], firstViewport, viewportCount, pViewports);
    cb->dev->radv[1].vkCmdSetViewport(cb->real[1], firstViewport, viewportCount, pViewports);
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdSetStencilReference(
    VkCommandBuffer commandBuffer, VkStencilFaceFlags faceMask, uint32_t reference) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    if (cb->hasLastStencilRef && cb->lastStencilFace == faceMask && cb->lastStencilRef == reference)
        return;
    if (faceMask == VK_STENCIL_FACE_FRONT_AND_BACK || !cb->hasLastStencilRef || cb->lastStencilFace == faceMask) {
        cb->lastStencilFace = faceMask;
        cb->lastStencilRef = reference;
        cb->hasLastStencilRef = true;
    } else {
        cb->hasLastStencilRef = false;
    }
    const int ag = cb->activeRecordGpu;
    if (ag >= 0) {
        if (cb->secSingleTaped) {
            tape_pod(cb->secTape, SecTapeTag::SetStencilReference);
            tape_pod(cb->secTape, faceMask);
            tape_pod(cb->secTape, reference);
        }
        cb->dev->radv[ag].vkCmdSetStencilReference(cb->real[ag], faceMask, reference);
        return;
    }
    cb->dev->radv[0].vkCmdSetStencilReference(cb->real[0], faceMask, reference);
    cb->dev->radv[1].vkCmdSetStencilReference(cb->real[1], faceMask, reference);
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdSetStencilCompareMask(
    VkCommandBuffer commandBuffer, VkStencilFaceFlags faceMask, uint32_t compareMask) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    const int ag = cb->activeRecordGpu;
    if (ag >= 0) {
        if (cb->secSingleTaped) {
            tape_pod(cb->secTape, SecTapeTag::SetStencilCompareMask);
            tape_pod(cb->secTape, faceMask);
            tape_pod(cb->secTape, compareMask);
        }
        cb->dev->radv[ag].vkCmdSetStencilCompareMask(cb->real[ag], faceMask, compareMask);
        return;
    }
    cb->dev->radv[0].vkCmdSetStencilCompareMask(cb->real[0], faceMask, compareMask);
    cb->dev->radv[1].vkCmdSetStencilCompareMask(cb->real[1], faceMask, compareMask);
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdSetStencilWriteMask(
    VkCommandBuffer commandBuffer, VkStencilFaceFlags faceMask, uint32_t writeMask) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    const int ag = cb->activeRecordGpu;
    if (ag >= 0) {
        if (cb->secSingleTaped) {
            tape_pod(cb->secTape, SecTapeTag::SetStencilWriteMask);
            tape_pod(cb->secTape, faceMask);
            tape_pod(cb->secTape, writeMask);
        }
        cb->dev->radv[ag].vkCmdSetStencilWriteMask(cb->real[ag], faceMask, writeMask);
        return;
    }
    cb->dev->radv[0].vkCmdSetStencilWriteMask(cb->real[0], faceMask, writeMask);
    cb->dev->radv[1].vkCmdSetStencilWriteMask(cb->real[1], faceMask, writeMask);
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdSetDepthBias(
    VkCommandBuffer commandBuffer, float depthBiasConstantFactor, float depthBiasClamp, float depthBiasSlopeFactor) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    const int ag = cb->activeRecordGpu;
    if (ag >= 0) {
        if (cb->secSingleTaped) {
            tape_pod(cb->secTape, SecTapeTag::SetDepthBias);
            tape_pod(cb->secTape, depthBiasConstantFactor);
            tape_pod(cb->secTape, depthBiasClamp);
            tape_pod(cb->secTape, depthBiasSlopeFactor);
        }
        cb->dev->radv[ag].vkCmdSetDepthBias(cb->real[ag], depthBiasConstantFactor, depthBiasClamp, depthBiasSlopeFactor);
        return;
    }
    cb->dev->radv[0].vkCmdSetDepthBias(cb->real[0], depthBiasConstantFactor, depthBiasClamp, depthBiasSlopeFactor);
    cb->dev->radv[1].vkCmdSetDepthBias(cb->real[1], depthBiasConstantFactor, depthBiasClamp, depthBiasSlopeFactor);
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdSetBlendConstants(
    VkCommandBuffer commandBuffer, const float blendConstants[4]) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    const int ag = cb->activeRecordGpu;
    if (ag >= 0) {
        if (cb->secSingleTaped && blendConstants) {
            tape_pod(cb->secTape, SecTapeTag::SetBlendConstants);
            tape_bytes(cb->secTape, blendConstants, sizeof(float) * 4);
        }
        cb->dev->radv[ag].vkCmdSetBlendConstants(cb->real[ag], blendConstants);
        return;
    }
    cb->dev->radv[0].vkCmdSetBlendConstants(cb->real[0], blendConstants);
    cb->dev->radv[1].vkCmdSetBlendConstants(cb->real[1], blendConstants);
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdSetLineWidth(
    VkCommandBuffer commandBuffer, float lineWidth) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    const int ag = cb->activeRecordGpu;
    if (ag >= 0) {
        if (cb->secSingleTaped) {
            tape_pod(cb->secTape, SecTapeTag::SetLineWidth);
            tape_pod(cb->secTape, lineWidth);
        }
        cb->dev->radv[ag].vkCmdSetLineWidth(cb->real[ag], lineWidth);
        return;
    }
    cb->dev->radv[0].vkCmdSetLineWidth(cb->real[0], lineWidth);
    cb->dev->radv[1].vkCmdSetLineWidth(cb->real[1], lineWidth);
}

// Zero-CfArena + Byte-Deduplicated VK_EXT_vertex_input_dynamic_state Fast Path!
// (74% of Combat Master's 2,999 pipelines use dynamic vertex input; neither struct holds Vulkan handles!)
VKAPI_ATTR void VKAPI_CALL cf_vkCmdSetVertexInputEXT(
    VkCommandBuffer commandBuffer,
    uint32_t vertexBindingDescriptionCount,
    const VkVertexInputBindingDescription2EXT* pVertexBindingDescriptions,
    uint32_t vertexAttributeDescriptionCount,
    const VkVertexInputAttributeDescription2EXT* pVertexAttributeDescriptions) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    bool canCache = (vertexBindingDescriptionCount <= 4 && vertexAttributeDescriptionCount <= 8);
    if (canCache) {
        for (uint32_t i = 0; i < vertexBindingDescriptionCount; ++i)
            if (pVertexBindingDescriptions[i].pNext != nullptr) { canCache = false; break; }
        if (canCache) {
            for (uint32_t i = 0; i < vertexAttributeDescriptionCount; ++i)
                if (pVertexAttributeDescriptions[i].pNext != nullptr) { canCache = false; break; }
        }
    }
    if (canCache) {
        const size_t bBytes = sizeof(VkVertexInputBindingDescription2EXT) * vertexBindingDescriptionCount;
        const size_t aBytes = sizeof(VkVertexInputAttributeDescription2EXT) * vertexAttributeDescriptionCount;
        if (cb->hasLastVi &&
            cb->lastViBindCount == vertexBindingDescriptionCount &&
            cb->lastViAttrCount == vertexAttributeDescriptionCount &&
            (bBytes == 0 || std::memcmp(cb->lastViBinds, pVertexBindingDescriptions, bBytes) == 0) &&
            (aBytes == 0 || std::memcmp(cb->lastViAttrs, pVertexAttributeDescriptions, aBytes) == 0)) {
            return;
        }
        cb->lastViBindCount = (uint8_t)vertexBindingDescriptionCount;
        cb->lastViAttrCount = (uint8_t)vertexAttributeDescriptionCount;
        if (bBytes) std::memcpy(cb->lastViBinds, pVertexBindingDescriptions, bBytes);
        if (aBytes) std::memcpy(cb->lastViAttrs, pVertexAttributeDescriptions, aBytes);
        cb->hasLastVi = true;
    } else {
        cb->hasLastVi = false;
    }

    const int ag = cb->activeRecordGpu;
    if (ag >= 0) {
        if (cb->secSingleTaped) {
            if (!canCache) {
                // pNext present on binding/attribute -> fall back to dual-recording so caller stack pNext isn't taped
                cf_materialize_sec_peer_during_recording(cb);
            } else {
                tape_pod(cb->secTape, SecTapeTag::SetVertexInputEXT);
                tape_pod(cb->secTape, vertexBindingDescriptionCount);
                tape_pod(cb->secTape, vertexAttributeDescriptionCount);
                if (vertexBindingDescriptionCount > 0)
                    tape_bytes(cb->secTape, pVertexBindingDescriptions,
                               sizeof(VkVertexInputBindingDescription2EXT) * vertexBindingDescriptionCount);
                if (vertexAttributeDescriptionCount > 0)
                    tape_bytes(cb->secTape, pVertexAttributeDescriptions,
                               sizeof(VkVertexInputAttributeDescription2EXT) * vertexAttributeDescriptionCount);
                if (cb->dev->radv[ag].vkCmdSetVertexInputEXT)
                    cb->dev->radv[ag].vkCmdSetVertexInputEXT(cb->real[ag],
                        vertexBindingDescriptionCount, pVertexBindingDescriptions,
                        vertexAttributeDescriptionCount, pVertexAttributeDescriptions);
                return;
            }
        } else {
            if (cb->dev->radv[ag].vkCmdSetVertexInputEXT)
                cb->dev->radv[ag].vkCmdSetVertexInputEXT(cb->real[ag],
                    vertexBindingDescriptionCount, pVertexBindingDescriptions,
                    vertexAttributeDescriptionCount, pVertexAttributeDescriptions);
            return;
        }
    }
    for (int g = 0; g < 2; ++g) {
        if (cb->dev->radv[g].vkCmdSetVertexInputEXT)
            cb->dev->radv[g].vkCmdSetVertexInputEXT(cb->real[g],
                vertexBindingDescriptionCount, pVertexBindingDescriptions,
                vertexAttributeDescriptionCount, pVertexAttributeDescriptions);
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdClearAttachments(
    VkCommandBuffer commandBuffer, uint32_t attachmentCount, const VkClearAttachment* pAttachments,
    uint32_t rectCount, const VkClearRect* pRects) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    if (attachmentCount == 0 || rectCount == 0 || !pAttachments || !pRects) return;
    const int ag = cb->activeRecordGpu;
    if (ag >= 0) {
        if (cb->secSingleTaped) {
            tape_pod(cb->secTape, SecTapeTag::ClearAttachments);
            tape_pod(cb->secTape, attachmentCount);
            tape_pod(cb->secTape, rectCount);
            tape_bytes(cb->secTape, pAttachments, sizeof(VkClearAttachment) * attachmentCount);
            tape_bytes(cb->secTape, pRects, sizeof(VkClearRect) * rectCount);
        }
        cb->dev->radv[ag].vkCmdClearAttachments(cb->real[ag], attachmentCount, pAttachments, rectCount, pRects);
        return;
    }
    if (!cb->currentPassSfrEligible) {
        cb->dev->radv[0].vkCmdClearAttachments(cb->real[0], attachmentCount, pAttachments, rectCount, pRects);
        cb->dev->radv[1].vkCmdClearAttachments(cb->real[1], attachmentCount, pAttachments, rectCount, pRects);
        return;
    }
    const uint32_t H = cb->currentPassExtent.height;
    const uint32_t splitY = get_sfr_split_y(cb);
    VkClearRect stackRects[8];
    CfArena arena;
    VkClearRect* clamped = (rectCount <= 8) ? stackRects : arena.alloc<VkClearRect>(rectCount);
    for (int g = 0; g < 2; ++g) {
        uint32_t outCnt = 0;
        for (uint32_t i = 0; i < rectCount; ++i) {
            VkRect2D cr = clamp_rect_for_sfr(pRects[i].rect, H, splitY, g);
            if (cr.extent.width > 0 && cr.extent.height > 0) {
                clamped[outCnt] = pRects[i];
                clamped[outCnt].rect = cr;
                outCnt++;
            }
        }
        if (outCnt > 0)
            cb->dev->radv[g].vkCmdClearAttachments(cb->real[g], attachmentCount, pAttachments, outCnt, clamped);
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdBindPipeline(
    VkCommandBuffer commandBuffer, VkPipelineBindPoint pipelineBindPoint, VkPipeline pipeline) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    auto* cp = reinterpret_cast<CfPipeline*>(pipeline);
    if (pipelineBindPoint == VK_PIPELINE_BIND_POINT_GRAPHICS) {
        if (pipeline == cb->lastGfxPipeline && !(cp && cp->forcedDynamicScissor))
            return;
        cb->lastGfxPipeline = pipeline;
        cb->boundPipeCanCullSfr = cp && cp->canCullEmptySfrScissor;
    }
    const int ag = cb->activeRecordGpu;
    if (ag >= 0) {
        if (cb->secSingleTaped) {
            tape_pod(cb->secTape, SecTapeTag::BindPipeline);
            tape_pod(cb->secTape, pipelineBindPoint);
            tape_pod(cb->secTape, cp);
        }
        cb->dev->radv[ag].vkCmdBindPipeline(cb->real[ag], pipelineBindPoint, cp ? cp->real[ag] : VK_NULL_HANDLE);
    } else {
        cb->dev->radv[0].vkCmdBindPipeline(cb->real[0], pipelineBindPoint, cp ? cp->real[0] : VK_NULL_HANDLE);
        cb->dev->radv[1].vkCmdBindPipeline(cb->real[1], pipelineBindPoint, cp ? cp->real[1] : VK_NULL_HANDLE);
    }
    if (cp && cp->forcedDynamicScissor && !cp->staticScissors.empty()) {
        cf_vkCmdSetScissor(commandBuffer, 0, (uint32_t)cp->staticScissors.size(), cp->staticScissors.data());
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdBindVertexBuffers(
    VkCommandBuffer commandBuffer, uint32_t firstBinding, uint32_t bindingCount,
    const VkBuffer* pBuffers, const VkDeviceSize* pOffsets) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    if (firstBinding == 0 && bindingCount == 1 && pBuffers && pOffsets) {
        if (cb->hasLastVb0 && cb->lastVb0 == pBuffers[0] && cb->lastVbOff0 == pOffsets[0])
            return;
        cb->lastVb0 = pBuffers[0];
        cb->lastVbOff0 = pOffsets[0];
        cb->hasLastVb0 = true;
    } else if (firstBinding == 0) {
        cb->hasLastVb0 = false;
    }
    const int ag = cb->activeRecordGpu;
    if (ag >= 0 && cb->secSingleTaped && bindingCount > 0 && pBuffers && pOffsets) {
        tape_pod(cb->secTape, SecTapeTag::BindVertexBuffers);
        tape_pod(cb->secTape, firstBinding);
        tape_pod(cb->secTape, bindingCount);
        tape_bytes(cb->secTape, pBuffers, sizeof(VkBuffer) * bindingCount);
        tape_bytes(cb->secTape, pOffsets, sizeof(VkDeviceSize) * bindingCount);
    }
    if (bindingCount == 1) {
        if (ag >= 0) {
            VkBuffer b = cf_unwrap_handle(pBuffers[0], ag);
            cb->dev->radv[ag].vkCmdBindVertexBuffers(cb->real[ag], firstBinding, 1, &b, pOffsets);
            return;
        }
        VkBuffer b0 = cf_unwrap_handle(pBuffers[0], 0);
        VkBuffer b1 = cf_unwrap_handle(pBuffers[0], 1);
        cb->dev->radv[0].vkCmdBindVertexBuffers(cb->real[0], firstBinding, 1, &b0, pOffsets);
        cb->dev->radv[1].vkCmdBindVertexBuffers(cb->real[1], firstBinding, 1, &b1, pOffsets);
        return;
    }
    if (bindingCount <= 16) {
        VkBuffer stackBufs[16];
        if (ag >= 0) {
            for (uint32_t i = 0; i < bindingCount; ++i) stackBufs[i] = cf_unwrap_handle(pBuffers[i], ag);
            cb->dev->radv[ag].vkCmdBindVertexBuffers(cb->real[ag], firstBinding, bindingCount, stackBufs, pOffsets);
            return;
        }
        for (int g = 0; g < 2; ++g) {
            for (uint32_t i = 0; i < bindingCount; ++i) stackBufs[i] = cf_unwrap_handle(pBuffers[i], g);
            cb->dev->radv[g].vkCmdBindVertexBuffers(cb->real[g], firstBinding, bindingCount, stackBufs, pOffsets);
        }
        return;
    }
    CfArena arena;
    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);
    for (int g = gStart; g < gEnd; ++g) {
        const auto* bufs = cf_unwrap_handle_array(arena, pBuffers, bindingCount, g);
        cb->dev->radv[g].vkCmdBindVertexBuffers(cb->real[g], firstBinding, bindingCount, bufs, pOffsets);
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdBindIndexBuffer(
    VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset, VkIndexType indexType) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    if (cb->hasLastIb && cb->lastIb == buffer && cb->lastIbOff == offset && cb->lastIbType == indexType)
        return;
    cb->lastIb = buffer;
    cb->lastIbOff = offset;
    cb->lastIbType = indexType;
    cb->hasLastIb = true;
    const int ag = cb->activeRecordGpu;
    if (ag >= 0) {
        if (cb->secSingleTaped) {
            tape_pod(cb->secTape, SecTapeTag::BindIndexBuffer);
            tape_pod(cb->secTape, buffer);
            tape_pod(cb->secTape, offset);
            tape_pod(cb->secTape, indexType);
        }
        cb->dev->radv[ag].vkCmdBindIndexBuffer(cb->real[ag], cf_unwrap_handle(buffer, ag), offset, indexType);
        return;
    }
    cb->dev->radv[0].vkCmdBindIndexBuffer(cb->real[0], cf_unwrap_handle(buffer, 0), offset, indexType);
    cb->dev->radv[1].vkCmdBindIndexBuffer(cb->real[1], cf_unwrap_handle(buffer, 1), offset, indexType);
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdPushConstants(
    VkCommandBuffer commandBuffer, VkPipelineLayout layout, VkShaderStageFlags stageFlags,
    uint32_t offset, uint32_t size, const void* pValues) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    if (layout != cb->lastGfxLayout) {
        cb->lastGfxDescSet0 = VK_NULL_HANDLE;
        cb->boundGfxValidMask = 0;
        cb->boundGfxDynCount = 0xFF;
    }
    const int ag = cb->activeRecordGpu;
    if (ag >= 0) {
        if (cb->secSingleTaped && size > 0 && pValues) {
            tape_pod(cb->secTape, SecTapeTag::PushConstants);
            tape_pod(cb->secTape, layout);
            tape_pod(cb->secTape, stageFlags);
            tape_pod(cb->secTape, offset);
            tape_pod(cb->secTape, size);
            tape_bytes(cb->secTape, pValues, size);
        }
        cb->dev->radv[ag].vkCmdPushConstants(cb->real[ag], cf_unwrap_handle(layout, ag), stageFlags, offset, size, pValues);
        return;
    }
    cb->dev->radv[0].vkCmdPushConstants(cb->real[0], cf_unwrap_handle(layout, 0), stageFlags, offset, size, pValues);
    cb->dev->radv[1].vkCmdPushConstants(cb->real[1], cf_unwrap_handle(layout, 1), stageFlags, offset, size, pValues);
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdBeginTransformFeedbackEXT(
    VkCommandBuffer commandBuffer, uint32_t firstCounterBuffer, uint32_t counterBufferCount,
    const VkBuffer* pCounterBuffers, const VkDeviceSize* pCounterBufferOffsets) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    if (cb->secSingleTaped) cf_materialize_sec_peer_during_recording(cb);
    cb->xfbActive = true;
    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);
    CfArena arena;
    for (int g = gStart; g < gEnd; ++g) {
        if (!cb->dev->radv[g].vkCmdBeginTransformFeedbackEXT) continue;
        const VkBuffer* bufs = (pCounterBuffers && counterBufferCount > 0)
            ? cf_unwrap_handle_array(arena, pCounterBuffers, counterBufferCount, g) : nullptr;
        cb->dev->radv[g].vkCmdBeginTransformFeedbackEXT(cb->real[g], firstCounterBuffer, counterBufferCount, bufs, pCounterBufferOffsets);
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdEndTransformFeedbackEXT(
    VkCommandBuffer commandBuffer, uint32_t firstCounterBuffer, uint32_t counterBufferCount,
    const VkBuffer* pCounterBuffers, const VkDeviceSize* pCounterBufferOffsets) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    if (cb->secSingleTaped) cf_materialize_sec_peer_during_recording(cb);
    cb->xfbActive = false;
    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);
    CfArena arena;
    for (int g = gStart; g < gEnd; ++g) {
        if (!cb->dev->radv[g].vkCmdEndTransformFeedbackEXT) continue;
        const VkBuffer* bufs = (pCounterBuffers && counterBufferCount > 0)
            ? cf_unwrap_handle_array(arena, pCounterBuffers, counterBufferCount, g) : nullptr;
        cb->dev->radv[g].vkCmdEndTransformFeedbackEXT(cb->real[g], firstCounterBuffer, counterBufferCount, bufs, pCounterBufferOffsets);
    }
}

// =============================================================================
// Descriptor Binding (Fast Stack Unwrap + Optional Hazard Tracking)
// =============================================================================

static inline void record_cb_desc_set(CfCommandBuffer* cb, CfDescriptorSet* ds) {
    if (!ds) return;
    if (ds->pool && ds->pool != cb->lastDescPool) {
        cb->lastDescPool = ds->pool;
        record_unique_ptr(cb->usedDescPools, ds->pool);
    }
    const uintptr_t v = reinterpret_cast<uintptr_t>(ds);
    const uint32_t base = ((uint32_t)((v >> 5) ^ (v >> 14) ^ (v >> 23)) &
                           (CfCommandBuffer::kDescSetSeenSets - 1u)) * 2u;
    const uint32_t ep = cb->recordEpoch;
    if (cb->seenDescSetEpoch[base] == ep && cb->seenDescSetPtr[base] == ds)
        return;
    if (cb->seenDescSetEpoch[base + 1] == ep && cb->seenDescSetPtr[base + 1] == ds)
        return;
    uint32_t slot;
    if (cb->seenDescSetEpoch[base] != ep) {
        slot = base;
    } else if (cb->seenDescSetEpoch[base + 1] != ep) {
        slot = base + 1;
    } else {
        cb->descSetVictimWay ^= 1u;
        slot = base + cb->descSetVictimWay;
    }
    cb->seenDescSetEpoch[slot] = ep;
    cb->seenDescSetPtr[slot] = ds;
    cb->usedDescSets.push_back(ds);
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdBindDescriptorSets(
    VkCommandBuffer commandBuffer, VkPipelineBindPoint pipelineBindPoint, VkPipelineLayout layout,
    uint32_t firstSet, uint32_t descriptorSetCount, const VkDescriptorSet* pDescriptorSets,
    uint32_t dynamicOffsetCount, const uint32_t* pDynamicOffsets) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    const int ag = cb->activeRecordGpu;
    const bool dualTrack = (cb->dev->mode != CfMode::SINGLE && cb->dev->hasPeer);
    const bool trackHaz = cb->dev->trackHazards;

    // Multi-Set + UNIFORM_BUFFER_DYNAMIC Graphics Fast Path (covers 99%+ of Unity 6 URP draws!):
    // Caches boundGfxSets[0..3] + unwrapped real[0..1][0..3] + dynamicOffsets[0..7].
    // - Full (sets + dynamicOffsets) match -> 3ns instant skip!
    // - Same sets with new dynamicOffsets  -> skips associative hash + handle unwrap!
    if (pipelineBindPoint == VK_PIPELINE_BIND_POINT_GRAPHICS &&
        descriptorSetCount > 0 && (firstSet + descriptorSetCount) <= 4 && dynamicOffsetCount <= 8) {
        if (layout != cb->lastGfxLayout) {
            cb->lastGfxLayout = layout;
            cb->boundGfxValidMask = 0;
            cb->boundGfxDynCount = 0xFF;
        }
        uint32_t changedMask = 0;
        for (uint32_t i = 0; i < descriptorSetCount; ++i) {
            const uint32_t s = firstSet + i;
            const uint8_t bit = (uint8_t)(1u << s);
            if (!(cb->boundGfxValidMask & bit) || cb->boundGfxSets[s] != pDescriptorSets[i]) {
                changedMask |= (1u << i);
            }
        }
        const bool dynSame = (firstSet == 0) &&
                             (cb->boundGfxDynCount == dynamicOffsetCount) &&
                             (dynamicOffsetCount == 0 ||
                              std::memcmp(cb->boundGfxDynOffsets, pDynamicOffsets, sizeof(uint32_t) * dynamicOffsetCount) == 0);
        if (changedMask == 0 && dynSame) {
            return;
        }
        if (changedMask != 0) {
            for (uint32_t i = 0; i < descriptorSetCount; ++i) {
                if (!(changedMask & (1u << i))) continue;
                const uint32_t s = firstSet + i;
                VkDescriptorSet ws = pDescriptorSets[i];
                auto* ds = reinterpret_cast<CfDescriptorSet*>(ws);
                cb->boundGfxSets[s] = ws;
                cb->boundGfxRealSets[0][s] = ds ? ds->real[0] : VK_NULL_HANDLE;
                cb->boundGfxRealSets[1][s] = ds ? ds->real[1] : VK_NULL_HANDLE;
                cb->boundGfxValidMask |= (uint8_t)(1u << s);
                if (dualTrack) record_cb_desc_set(cb, ds);
                if (trackHaz && ds) {
                    for (auto* img : ds->sampledImages) record_unique_img(cb->readImages, img);
                    for (auto* img : ds->storageImages) {
                        record_unique_img(cb->readImages, img);
                        record_unique_img(cb->writtenImages, img);
                    }
                }
            }
        }
        if (firstSet == 0) {
            cb->boundGfxDynCount = (uint8_t)dynamicOffsetCount;
            if (dynamicOffsetCount > 0)
                std::memcpy(cb->boundGfxDynOffsets, pDynamicOffsets, sizeof(uint32_t) * dynamicOffsetCount);
        } else {
            cb->boundGfxDynCount = 0xFF;
        }

        if (ag >= 0) {
            if (cb->secSingleTaped) {
                tape_pod(cb->secTape, SecTapeTag::BindDescriptorSets);
                tape_pod(cb->secTape, pipelineBindPoint);
                tape_pod(cb->secTape, layout);
                tape_pod(cb->secTape, firstSet);
                tape_pod(cb->secTape, descriptorSetCount);
                tape_pod(cb->secTape, dynamicOffsetCount);
                tape_bytes(cb->secTape, pDescriptorSets, sizeof(VkDescriptorSet) * descriptorSetCount);
                if (dynamicOffsetCount > 0)
                    tape_bytes(cb->secTape, pDynamicOffsets, sizeof(uint32_t) * dynamicOffsetCount);
            }
            cb->dev->radv[ag].vkCmdBindDescriptorSets(
                cb->real[ag], pipelineBindPoint, cf_unwrap_handle(layout, ag),
                firstSet, descriptorSetCount, &cb->boundGfxRealSets[ag][firstSet],
                dynamicOffsetCount, pDynamicOffsets);
            return;
        }
        cb->dev->radv[0].vkCmdBindDescriptorSets(
            cb->real[0], pipelineBindPoint, cf_unwrap_handle(layout, 0),
            firstSet, descriptorSetCount, &cb->boundGfxRealSets[0][firstSet],
            dynamicOffsetCount, pDynamicOffsets);
        cb->dev->radv[1].vkCmdBindDescriptorSets(
            cb->real[1], pipelineBindPoint, cf_unwrap_handle(layout, 1),
            firstSet, descriptorSetCount, &cb->boundGfxRealSets[1][firstSet],
            dynamicOffsetCount, pDynamicOffsets);
        return;
    }

    if (pipelineBindPoint == VK_PIPELINE_BIND_POINT_GRAPHICS) {
        cb->lastGfxLayout = layout;
        cb->boundGfxValidMask = 0;
        cb->boundGfxDynCount = 0xFF;
    }

    if (dualTrack) {
        for (uint32_t i = 0; i < descriptorSetCount; ++i) {
            record_cb_desc_set(cb, reinterpret_cast<CfDescriptorSet*>(pDescriptorSets[i]));
        }
    }
    if (trackHaz) {
        for (uint32_t i = 0; i < descriptorSetCount; ++i) {
            auto* ds = reinterpret_cast<CfDescriptorSet*>(pDescriptorSets[i]);
            if (!ds) continue;
            for (auto* img : ds->sampledImages) record_unique_img(cb->readImages, img);
            for (auto* img : ds->storageImages) {
                record_unique_img(cb->readImages, img);
                record_unique_img(cb->writtenImages, img);
            }
        }
    }

    if (ag >= 0 && cb->secSingleTaped && descriptorSetCount > 0) {
        tape_pod(cb->secTape, SecTapeTag::BindDescriptorSets);
        tape_pod(cb->secTape, pipelineBindPoint);
        tape_pod(cb->secTape, layout);
        tape_pod(cb->secTape, firstSet);
        tape_pod(cb->secTape, descriptorSetCount);
        tape_pod(cb->secTape, dynamicOffsetCount);
        tape_bytes(cb->secTape, pDescriptorSets, sizeof(VkDescriptorSet) * descriptorSetCount);
        if (dynamicOffsetCount > 0)
            tape_bytes(cb->secTape, pDynamicOffsets, sizeof(uint32_t) * dynamicOffsetCount);
    }

    if (descriptorSetCount == 1) {
        if (ag >= 0) {
            VkDescriptorSet s = cf_unwrap_handle(pDescriptorSets[0], ag);
            cb->dev->radv[ag].vkCmdBindDescriptorSets(
                cb->real[ag], pipelineBindPoint, cf_unwrap_handle(layout, ag),
                firstSet, 1, &s, dynamicOffsetCount, pDynamicOffsets);
            return;
        }
        VkDescriptorSet s0 = cf_unwrap_handle(pDescriptorSets[0], 0);
        VkDescriptorSet s1 = cf_unwrap_handle(pDescriptorSets[0], 1);
        cb->dev->radv[0].vkCmdBindDescriptorSets(
            cb->real[0], pipelineBindPoint, cf_unwrap_handle(layout, 0),
            firstSet, 1, &s0, dynamicOffsetCount, pDynamicOffsets);
        cb->dev->radv[1].vkCmdBindDescriptorSets(
            cb->real[1], pipelineBindPoint, cf_unwrap_handle(layout, 1),
            firstSet, 1, &s1, dynamicOffsetCount, pDynamicOffsets);
        return;
    }

    if (descriptorSetCount <= 8) {
        VkDescriptorSet stackSets[8];
        if (ag >= 0) {
            for (uint32_t i = 0; i < descriptorSetCount; ++i)
                stackSets[i] = cf_unwrap_handle(pDescriptorSets[i], ag);
            cb->dev->radv[ag].vkCmdBindDescriptorSets(
                cb->real[ag], pipelineBindPoint, cf_unwrap_handle(layout, ag),
                firstSet, descriptorSetCount, stackSets, dynamicOffsetCount, pDynamicOffsets);
            return;
        }
        for (int g = 0; g < 2; ++g) {
            for (uint32_t i = 0; i < descriptorSetCount; ++i)
                stackSets[i] = cf_unwrap_handle(pDescriptorSets[i], g);
            cb->dev->radv[g].vkCmdBindDescriptorSets(
                cb->real[g], pipelineBindPoint, cf_unwrap_handle(layout, g),
                firstSet, descriptorSetCount, stackSets, dynamicOffsetCount, pDynamicOffsets);
        }
        return;
    }

    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);
    CfArena arena;
    for (int g = gStart; g < gEnd; ++g) {
        const auto* sets = cf_unwrap_handle_array(arena, pDescriptorSets, descriptorSetCount, g);
        cb->dev->radv[g].vkCmdBindDescriptorSets(
            cb->real[g], pipelineBindPoint, cf_unwrap_handle(layout, g),
            firstSet, descriptorSetCount, sets, dynamicOffsetCount, pDynamicOffsets);
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdBindDescriptorSets2(
    VkCommandBuffer commandBuffer, const VkBindDescriptorSetsInfo* pInfo) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    if (cb->secSingleTaped) cf_materialize_sec_peer_during_recording(cb);
    cb->lastGfxDescSet0 = VK_NULL_HANDLE;
    cb->boundGfxValidMask = 0;
    cb->boundGfxDynCount = 0xFF;
    if (cb->dev->mode != CfMode::SINGLE && cb->dev->hasPeer && pInfo->pDescriptorSets) {
        for (uint32_t i = 0; i < pInfo->descriptorSetCount; ++i) {
            record_cb_desc_set(cb, reinterpret_cast<CfDescriptorSet*>(pInfo->pDescriptorSets[i]));
        }
    }
    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);
    CfArena arena;
    for (int g = gStart; g < gEnd; ++g) {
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
    if (cb->secSingleTaped) cf_materialize_sec_peer_during_recording(cb);
    if (set < 4) cb->boundGfxValidMask &= (uint8_t)~(1u << set);
    if (set == 0 || layout != cb->lastGfxLayout) cb->lastGfxDescSet0 = VK_NULL_HANDLE;
    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);
    CfArena arena;
    for (int g = gStart; g < gEnd; ++g) {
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
    if (cb->secSingleTaped) cf_materialize_sec_peer_during_recording(cb);
    if (set < 4) cb->boundGfxValidMask &= (uint8_t)~(1u << set);
    if (set == 0 || layout != cb->lastGfxLayout) cb->lastGfxDescSet0 = VK_NULL_HANDLE;
    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);
    CfArena arena;
    for (int g = gStart; g < gEnd; ++g) {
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
    if (cb->secSingleTaped) cf_materialize_sec_peer_during_recording(cb);
    if (set < 4) cb->boundGfxValidMask &= (uint8_t)~(1u << set);
    if (set == 0 || layout != cb->lastGfxLayout) cb->lastGfxDescSet0 = VK_NULL_HANDLE;
    auto* tpl = reinterpret_cast<CfDescriptorUpdateTemplate*>(descriptorUpdateTemplate);
    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);
    CfArena arena;
    for (int g = gStart; g < gEnd; ++g) {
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
    if (cb->secSingleTaped) cf_materialize_sec_peer_during_recording(cb);
    if (set < 4) cb->boundGfxValidMask &= (uint8_t)~(1u << set);
    if (set == 0 || layout != cb->lastGfxLayout) cb->lastGfxDescSet0 = VK_NULL_HANDLE;
    auto* tpl = reinterpret_cast<CfDescriptorUpdateTemplate*>(descriptorUpdateTemplate);
    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);
    CfArena arena;
    for (int g = gStart; g < gEnd; ++g) {
        const void* uData = nullptr;
        cf_unwrap_template_data(arena, tpl, pData, g, &uData);
        cb->dev->radv[g].vkCmdPushDescriptorSetWithTemplateKHR(
            cb->real[g], tpl->real[g], cf_unwrap_handle(layout, g), set, uData);
    }
}

// =============================================================================
// Draw & Dispatch Hooks (Single-GPU AFR + SFR Empty-Scissor Culling Fast Path!)
// =============================================================================

VKAPI_ATTR void VKAPI_CALL cf_vkCmdDraw(
    VkCommandBuffer commandBuffer, uint32_t vertexCount, uint32_t instanceCount,
    uint32_t firstVertex, uint32_t firstInstance) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    cb->hasDrawOrDispatch = true;
    const int ag = cb->activeRecordGpu;
    if (ag >= 0) {
        if (cb->secSingleTaped) {
            tape_pod(cb->secTape, SecTapeTag::Draw);
            tape_pod(cb->secTape, vertexCount);
            tape_pod(cb->secTape, instanceCount);
            tape_pod(cb->secTape, firstVertex);
            tape_pod(cb->secTape, firstInstance);
        }
        cb->dev->radv[ag].vkCmdDraw(cb->real[ag], vertexCount, instanceCount, firstVertex, firstInstance);
        return;
    }
    const uint8_t skip = get_sfr_draw_skip_mask(cb);
    if (!(skip & 1u)) cb->dev->radv[0].vkCmdDraw(cb->real[0], vertexCount, instanceCount, firstVertex, firstInstance);
    if (!(skip & 2u)) cb->dev->radv[1].vkCmdDraw(cb->real[1], vertexCount, instanceCount, firstVertex, firstInstance);
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdDrawIndexed(
    VkCommandBuffer commandBuffer, uint32_t indexCount, uint32_t instanceCount,
    uint32_t firstIndex, int32_t vertexOffset, uint32_t firstInstance) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    cb->hasDrawOrDispatch = true;
    const int ag = cb->activeRecordGpu;
    if (ag >= 0) {
        if (cb->secSingleTaped) {
            tape_pod(cb->secTape, SecTapeTag::DrawIndexed);
            tape_pod(cb->secTape, indexCount);
            tape_pod(cb->secTape, instanceCount);
            tape_pod(cb->secTape, firstIndex);
            tape_pod(cb->secTape, vertexOffset);
            tape_pod(cb->secTape, firstInstance);
        }
        cb->dev->radv[ag].vkCmdDrawIndexed(cb->real[ag], indexCount, instanceCount, firstIndex, vertexOffset, firstInstance);
        return;
    }
    const uint8_t skip = get_sfr_draw_skip_mask(cb);
    if (!(skip & 1u)) cb->dev->radv[0].vkCmdDrawIndexed(cb->real[0], indexCount, instanceCount, firstIndex, vertexOffset, firstInstance);
    if (!(skip & 2u)) cb->dev->radv[1].vkCmdDrawIndexed(cb->real[1], indexCount, instanceCount, firstIndex, vertexOffset, firstInstance);
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdDrawIndirect(
    VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset, uint32_t drawCount, uint32_t stride) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    cb->hasDrawOrDispatch = true;
    const int ag = cb->activeRecordGpu;
    if (ag >= 0) {
        if (cb->secSingleTaped) {
            tape_pod(cb->secTape, SecTapeTag::DrawIndirect);
            tape_pod(cb->secTape, buffer);
            tape_pod(cb->secTape, offset);
            tape_pod(cb->secTape, drawCount);
            tape_pod(cb->secTape, stride);
        }
        cb->dev->radv[ag].vkCmdDrawIndirect(cb->real[ag], cf_unwrap_handle(buffer, ag), offset, drawCount, stride);
        return;
    }
    const uint8_t skip = get_sfr_draw_skip_mask(cb);
    if (!(skip & 1u)) cb->dev->radv[0].vkCmdDrawIndirect(cb->real[0], cf_unwrap_handle(buffer, 0), offset, drawCount, stride);
    if (!(skip & 2u)) cb->dev->radv[1].vkCmdDrawIndirect(cb->real[1], cf_unwrap_handle(buffer, 1), offset, drawCount, stride);
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdDrawIndexedIndirect(
    VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset, uint32_t drawCount, uint32_t stride) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    cb->hasDrawOrDispatch = true;
    const int ag = cb->activeRecordGpu;
    if (ag >= 0) {
        if (cb->secSingleTaped) {
            tape_pod(cb->secTape, SecTapeTag::DrawIndexedIndirect);
            tape_pod(cb->secTape, buffer);
            tape_pod(cb->secTape, offset);
            tape_pod(cb->secTape, drawCount);
            tape_pod(cb->secTape, stride);
        }
        cb->dev->radv[ag].vkCmdDrawIndexedIndirect(cb->real[ag], cf_unwrap_handle(buffer, ag), offset, drawCount, stride);
        return;
    }
    const uint8_t skip = get_sfr_draw_skip_mask(cb);
    if (!(skip & 1u)) cb->dev->radv[0].vkCmdDrawIndexedIndirect(cb->real[0], cf_unwrap_handle(buffer, 0), offset, drawCount, stride);
    if (!(skip & 2u)) cb->dev->radv[1].vkCmdDrawIndexedIndirect(cb->real[1], cf_unwrap_handle(buffer, 1), offset, drawCount, stride);
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdDrawIndirectCount(
    VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset,
    VkBuffer countBuffer, VkDeviceSize countBufferOffset, uint32_t maxDrawCount, uint32_t stride) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    if (cb->secSingleTaped) cf_materialize_sec_peer_during_recording(cb);
    cb->hasDrawOrDispatch = true;
    const int ag = cb->activeRecordGpu;
    if (ag >= 0) {
        cb->dev->radv[ag].vkCmdDrawIndirectCount(cb->real[ag], cf_unwrap_handle(buffer, ag), offset,
            cf_unwrap_handle(countBuffer, ag), countBufferOffset, maxDrawCount, stride);
        return;
    }
    const uint8_t skip = get_sfr_draw_skip_mask(cb);
    for (int g = 0; g < 2; ++g)
        if (!(skip & (1u << g)))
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
    if (cb->secSingleTaped) cf_materialize_sec_peer_during_recording(cb);
    cb->hasDrawOrDispatch = true;
    const int ag = cb->activeRecordGpu;
    if (ag >= 0) {
        cb->dev->radv[ag].vkCmdDrawIndexedIndirectCount(cb->real[ag], cf_unwrap_handle(buffer, ag), offset,
            cf_unwrap_handle(countBuffer, ag), countBufferOffset, maxDrawCount, stride);
        return;
    }
    const uint8_t skip = get_sfr_draw_skip_mask(cb);
    for (int g = 0; g < 2; ++g)
        if (!(skip & (1u << g)))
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

VKAPI_ATTR void VKAPI_CALL cf_vkCmdDrawMultiEXT(
    VkCommandBuffer commandBuffer, uint32_t drawCount, const VkMultiDrawInfoEXT* pVertexInfo,
    uint32_t instanceCount, uint32_t firstInstance, uint32_t stride) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    if (cb->secSingleTaped) cf_materialize_sec_peer_during_recording(cb);
    cb->hasDrawOrDispatch = true;
    const int ag = cb->activeRecordGpu;
    if (ag >= 0) {
        if (cb->dev->radv[ag].vkCmdDrawMultiEXT)
            cb->dev->radv[ag].vkCmdDrawMultiEXT(cb->real[ag], drawCount, pVertexInfo, instanceCount, firstInstance, stride);
        return;
    }
    const uint8_t skip = get_sfr_draw_skip_mask(cb);
    for (int g = 0; g < 2; ++g)
        if (!(skip & (1u << g)) && cb->dev->radv[g].vkCmdDrawMultiEXT)
            cb->dev->radv[g].vkCmdDrawMultiEXT(cb->real[g], drawCount, pVertexInfo, instanceCount, firstInstance, stride);
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdDrawMultiIndexedEXT(
    VkCommandBuffer commandBuffer, uint32_t drawCount, const VkMultiDrawIndexedInfoEXT* pIndexInfo,
    uint32_t instanceCount, uint32_t firstInstance, uint32_t stride, const int32_t* pVertexOffset) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    if (cb->secSingleTaped) cf_materialize_sec_peer_during_recording(cb);
    cb->hasDrawOrDispatch = true;
    const int ag = cb->activeRecordGpu;
    if (ag >= 0) {
        if (cb->dev->radv[ag].vkCmdDrawMultiIndexedEXT)
            cb->dev->radv[ag].vkCmdDrawMultiIndexedEXT(cb->real[ag], drawCount, pIndexInfo, instanceCount, firstInstance, stride, pVertexOffset);
        return;
    }
    const uint8_t skip = get_sfr_draw_skip_mask(cb);
    for (int g = 0; g < 2; ++g)
        if (!(skip & (1u << g)) && cb->dev->radv[g].vkCmdDrawMultiIndexedEXT)
            cb->dev->radv[g].vkCmdDrawMultiIndexedEXT(cb->real[g], drawCount, pIndexInfo, instanceCount, firstInstance, stride, pVertexOffset);
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdDispatch(
    VkCommandBuffer commandBuffer, uint32_t x, uint32_t y, uint32_t z) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    cb->hasDrawOrDispatch = true;
    maybe_lock_afr_gpu(cb, -1);
    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);
    for (int g = gStart; g < gEnd; ++g) cb->dev->radv[g].vkCmdDispatch(cb->real[g], x, y, z);
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdDispatchIndirect(
    VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    cb->hasDrawOrDispatch = true;
    maybe_lock_afr_gpu(cb, -1);
    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);
    for (int g = gStart; g < gEnd; ++g)
        cb->dev->radv[g].vkCmdDispatchIndirect(cb->real[g], cf_unwrap_handle(buffer, g), offset);
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdDispatchBase(
    VkCommandBuffer commandBuffer, uint32_t bx, uint32_t by, uint32_t bz, uint32_t x, uint32_t y, uint32_t z) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    cb->hasDrawOrDispatch = true;
    maybe_lock_afr_gpu(cb, -1);
    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);
    for (int g = gStart; g < gEnd; ++g) cb->dev->radv[g].vkCmdDispatchBase(cb->real[g], bx, by, bz, x, y, z);
}
VKAPI_ATTR void VKAPI_CALL cf_vkCmdDispatchBaseKHR(
    VkCommandBuffer cb, uint32_t bx, uint32_t by, uint32_t bz, uint32_t x, uint32_t y, uint32_t z) {
    cf_vkCmdDispatchBase(cb, bx, by, bz, x, y, z);
}

// =============================================================================
// Transfer & Barrier Hooks (Lazy uploadCb Mirroring + Shared Userptr Race Guard!)
// =============================================================================

VKAPI_ATTR void VKAPI_CALL cf_vkCmdCopyBuffer(
    VkCommandBuffer commandBuffer, VkBuffer srcBuffer, VkBuffer dstBuffer,
    uint32_t regionCount, const VkBufferCopy* pRegions) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    auto* src = reinterpret_cast<CfBuffer*>(srcBuffer);
    auto* dst = reinterpret_cast<CfBuffer*>(dstBuffer);
    bool dstShared = (dst && dst->boundMem && dst->boundMem->isUserptrShared);
    if (dstShared) cb->hasSharedHostWrite = true;
    else {
        cb->hasDeviceLocalTransfer = true;
        if (cb->activeRecordGpu < 0) cb->hasUnmirroredTransfer = true;
    }

    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);
    for (int g = gStart; g < gEnd; ++g) {
        cb->dev->radv[g].vkCmdCopyBuffer(cb->real[g], src->real[g], dst->real[g], regionCount, pRegions);
    }
    if (!dstShared && can_mirror_upload(cb)) {
        cb->hasUploadCommands = true;
        int uStart, uEnd;
        get_upload_mirror_range(cb, uStart, uEnd);
        for (int g = uStart; g < uEnd; ++g) {
            if (!ensure_upload_cb_begun(cb, g)) return;
            cb->dev->radv[g].vkCmdCopyBuffer(cb->uploadCb[g], src->real[g], dst->real[g], regionCount, pRegions);
        }
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdCopyBuffer2(VkCommandBuffer commandBuffer, const VkCopyBufferInfo2* pCopyBufferInfo) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    auto* dst = reinterpret_cast<CfBuffer*>(pCopyBufferInfo->dstBuffer);
    bool dstShared = (dst && dst->boundMem && dst->boundMem->isUserptrShared);
    if (dstShared) cb->hasSharedHostWrite = true;
    else {
        cb->hasDeviceLocalTransfer = true;
        if (cb->activeRecordGpu < 0) cb->hasUnmirroredTransfer = true;
    }

    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);
    CfArena arena;
    for (int g = gStart; g < gEnd; ++g) {
        const auto* u = cf_unwrap_VkCopyBufferInfo2(arena, pCopyBufferInfo, g);
        cb->dev->radv[g].vkCmdCopyBuffer2(cb->real[g], u);
    }
    if (!dstShared && can_mirror_upload(cb)) {
        cb->hasUploadCommands = true;
        int uStart, uEnd;
        get_upload_mirror_range(cb, uStart, uEnd);
        for (int g = uStart; g < uEnd; ++g) {
            if (!ensure_upload_cb_begun(cb, g)) return;
            const auto* u = cf_unwrap_VkCopyBufferInfo2(arena, pCopyBufferInfo, g);
            cb->dev->radv[g].vkCmdCopyBuffer2(cb->uploadCb[g], u);
        }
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
        if (dst->swapchain && dst->swapchainIndex >= 0 && dst->swapchainIndex < (int)dst->swapchain->slots.size())
            maybe_lock_afr_gpu(cb, dst->swapchain->slots[dst->swapchainIndex].ownerGpu);
    } else if (dst) {
        cb->hasDeviceLocalTransfer = true;
        if (cb->activeRecordGpu < 0) cb->hasUnmirroredTransfer = true;
        cf_ensure_peer_image_initialized(cb, dst, dstImageLayout);
    }
    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);
    for (int g = gStart; g < gEnd; ++g) {
        VkImageLayout l = (g == 1) ? remap_barrier_layout_gpu1(dst, dstImageLayout) : dstImageLayout;
        cb->dev->radv[g].vkCmdCopyBufferToImage(cb->real[g], cf_unwrap_handle(srcBuffer, g), dst->real[g], l, regionCount, pRegions);
    }
    if (can_mirror_upload(cb) && dst && !dst->isSwapchain) {
        cb->hasUploadCommands = true;
        record_unique_ptr(cb->uploadedImages, dst);
        int uStart, uEnd;
        get_upload_mirror_range(cb, uStart, uEnd);
        for (int g = uStart; g < uEnd; ++g) {
            if (!ensure_upload_cb_begun(cb, g)) return;
            VkImageLayout l = (g == 1) ? remap_barrier_layout_gpu1(dst, dstImageLayout) : dstImageLayout;
            cb->dev->radv[g].vkCmdCopyBufferToImage(cb->uploadCb[g], cf_unwrap_handle(srcBuffer, g), dst->real[g], l, regionCount, pRegions);
        }
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdCopyBufferToImage2(
    VkCommandBuffer commandBuffer, const VkCopyBufferToImageInfo2* pInfo) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    auto* dst = reinterpret_cast<CfImage*>(pInfo->dstImage);
    if (dst && dst->isSwapchain) {
        cb->touchesSwapchain = true; cb->swapchainImageIndex = dst->swapchainIndex; cb->targetSwapchain = dst->swapchain;
        if (dst->swapchain && dst->swapchainIndex >= 0 && dst->swapchainIndex < (int)dst->swapchain->slots.size())
            maybe_lock_afr_gpu(cb, dst->swapchain->slots[dst->swapchainIndex].ownerGpu);
    } else if (dst) {
        cb->hasDeviceLocalTransfer = true;
        if (cb->activeRecordGpu < 0) cb->hasUnmirroredTransfer = true;
        cf_ensure_peer_image_initialized(cb, dst, pInfo->dstImageLayout);
    }
    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);
    CfArena arena;
    for (int g = gStart; g < gEnd; ++g) {
        const auto* u = cf_unwrap_VkCopyBufferToImageInfo2(arena, pInfo, g);
        cb->dev->radv[g].vkCmdCopyBufferToImage2(cb->real[g], u);
    }
    if (can_mirror_upload(cb) && dst && !dst->isSwapchain) {
        cb->hasUploadCommands = true;
        record_unique_ptr(cb->uploadedImages, dst);
        int uStart, uEnd;
        get_upload_mirror_range(cb, uStart, uEnd);
        for (int g = uStart; g < uEnd; ++g) {
            if (!ensure_upload_cb_begun(cb, g)) return;
            const auto* u = cf_unwrap_VkCopyBufferToImageInfo2(arena, pInfo, g);
            cb->dev->radv[g].vkCmdCopyBufferToImage2(cb->uploadCb[g], u);
        }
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
    auto* dst = reinterpret_cast<CfBuffer*>(dstBuffer);
    if (src && !src->isSwapchain) cf_ensure_peer_image_initialized(cb, src, srcImageLayout);
    if (dst && dst->boundMem && dst->boundMem->isUserptrShared) cb->hasSharedHostWrite = true;
    else cb->hasDeviceLocalTransfer = true;
    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);
    for (int g = gStart; g < gEnd; ++g) {
        VkImageLayout l = (g == 1) ? remap_barrier_layout_gpu1(src, srcImageLayout) : srcImageLayout;
        cb->dev->radv[g].vkCmdCopyImageToBuffer(cb->real[g], src->real[g], l, cf_unwrap_handle(dstBuffer, g), regionCount, pRegions);
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdCopyImageToBuffer2(
    VkCommandBuffer commandBuffer, const VkCopyImageToBufferInfo2* pInfo) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    auto* src = reinterpret_cast<CfImage*>(pInfo->srcImage);
    auto* dst = reinterpret_cast<CfBuffer*>(pInfo->dstBuffer);
    if (src && !src->isSwapchain) cf_ensure_peer_image_initialized(cb, src, pInfo->srcImageLayout);
    if (dst && dst->boundMem && dst->boundMem->isUserptrShared) cb->hasSharedHostWrite = true;
    else cb->hasDeviceLocalTransfer = true;
    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);
    CfArena arena;
    for (int g = gStart; g < gEnd; ++g) {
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
        if (dst->swapchain && dst->swapchainIndex >= 0 && dst->swapchainIndex < (int)dst->swapchain->slots.size())
            maybe_lock_afr_gpu(cb, dst->swapchain->slots[dst->swapchainIndex].ownerGpu);
    } else {
        cb->hasDeviceLocalTransfer = true;
        if (cb->activeRecordGpu < 0 && src && dst && !src->isSwapchain &&
            !src->isRenderTarget && !dst->isRenderTarget)
            cb->hasUnmirroredTransfer = true;
    }
    if (src && !src->isSwapchain) cf_ensure_peer_image_initialized(cb, src, srcImageLayout);
    if (dst && !dst->isSwapchain) cf_ensure_peer_image_initialized(cb, dst, dstImageLayout);
    if (cb->dev->trackHazards) {
        record_unique_img(cb->readImages, src);
        record_unique_img(cb->writtenImages, dst);
    }
    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);
    for (int g = gStart; g < gEnd; ++g) {
        VkImageLayout sl = (g == 1) ? remap_barrier_layout_gpu1(src, srcImageLayout) : srcImageLayout;
        VkImageLayout dl = (g == 1) ? remap_barrier_layout_gpu1(dst, dstImageLayout) : dstImageLayout;
        cb->dev->radv[g].vkCmdCopyImage(cb->real[g], src->real[g], sl, dst->real[g], dl, regionCount, pRegions);
    }
    if (can_mirror_upload(cb) && dst && !dst->isSwapchain &&
        src && !src->isSwapchain && !src->isRenderTarget && !dst->isRenderTarget) {
        cb->hasUploadCommands = true;
        record_unique_ptr(cb->uploadedImages, dst);
        int uStart, uEnd;
        get_upload_mirror_range(cb, uStart, uEnd);
        for (int g = uStart; g < uEnd; ++g) {
            if (!ensure_upload_cb_begun(cb, g)) return;
            VkImageLayout sl = (g == 1) ? remap_barrier_layout_gpu1(src, srcImageLayout) : srcImageLayout;
            VkImageLayout dl = (g == 1) ? remap_barrier_layout_gpu1(dst, dstImageLayout) : dstImageLayout;
            cb->dev->radv[g].vkCmdCopyImage(cb->uploadCb[g], src->real[g], sl, dst->real[g], dl, regionCount, pRegions);
        }
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdCopyImage2(VkCommandBuffer commandBuffer, const VkCopyImageInfo2* pInfo) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    auto* src = reinterpret_cast<CfImage*>(pInfo->srcImage);
    auto* dst = reinterpret_cast<CfImage*>(pInfo->dstImage);
    if (dst && dst->isSwapchain) {
        cb->touchesSwapchain = true; cb->swapchainImageIndex = dst->swapchainIndex; cb->targetSwapchain = dst->swapchain;
        if (dst->swapchain && dst->swapchainIndex >= 0 && dst->swapchainIndex < (int)dst->swapchain->slots.size())
            maybe_lock_afr_gpu(cb, dst->swapchain->slots[dst->swapchainIndex].ownerGpu);
    } else {
        cb->hasDeviceLocalTransfer = true;
        if (cb->activeRecordGpu < 0 && src && dst && !src->isSwapchain &&
            !src->isRenderTarget && !dst->isRenderTarget)
            cb->hasUnmirroredTransfer = true;
    }
    if (src && !src->isSwapchain) cf_ensure_peer_image_initialized(cb, src, pInfo->srcImageLayout);
    if (dst && !dst->isSwapchain) cf_ensure_peer_image_initialized(cb, dst, pInfo->dstImageLayout);
    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);
    CfArena arena;
    for (int g = gStart; g < gEnd; ++g) {
        const auto* u = cf_unwrap_VkCopyImageInfo2(arena, pInfo, g);
        cb->dev->radv[g].vkCmdCopyImage2(cb->real[g], u);
    }
    if (can_mirror_upload(cb) && dst && !dst->isSwapchain &&
        src && !src->isSwapchain && !src->isRenderTarget && !dst->isRenderTarget) {
        cb->hasUploadCommands = true;
        record_unique_ptr(cb->uploadedImages, dst);
        int uStart, uEnd;
        get_upload_mirror_range(cb, uStart, uEnd);
        for (int g = uStart; g < uEnd; ++g) {
            if (!ensure_upload_cb_begun(cb, g)) return;
            const auto* u = cf_unwrap_VkCopyImageInfo2(arena, pInfo, g);
            cb->dev->radv[g].vkCmdCopyImage2(cb->uploadCb[g], u);
        }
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
        if (dst->swapchain && dst->swapchainIndex >= 0 && dst->swapchainIndex < (int)dst->swapchain->slots.size())
            maybe_lock_afr_gpu(cb, dst->swapchain->slots[dst->swapchainIndex].ownerGpu);
    } else {
        cb->hasDeviceLocalTransfer = true;
        if (cb->activeRecordGpu < 0 && src && dst && !src->isSwapchain &&
            !src->isRenderTarget && !dst->isRenderTarget)
            cb->hasUnmirroredTransfer = true;
    }
    if (src && !src->isSwapchain) cf_ensure_peer_image_initialized(cb, src, srcImageLayout);
    if (dst && !dst->isSwapchain) cf_ensure_peer_image_initialized(cb, dst, dstImageLayout);
    if (cb->dev->trackHazards) {
        record_unique_img(cb->readImages, src);
        record_unique_img(cb->writtenImages, dst);
    }
    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);
    for (int g = gStart; g < gEnd; ++g) {
        VkImageLayout sl = (g == 1) ? remap_barrier_layout_gpu1(src, srcImageLayout) : srcImageLayout;
        VkImageLayout dl = (g == 1) ? remap_barrier_layout_gpu1(dst, dstImageLayout) : dstImageLayout;
        cb->dev->radv[g].vkCmdBlitImage(cb->real[g], src->real[g], sl, dst->real[g], dl, regionCount, pRegions, filter);
    }
    // Mirror non-RT texture blit chains (e.g. streamed texture mipmap generation) onto uploadCb[peer]!
    // Never mirror blits targeting isRenderTarget images whose pre-blit barriers were intentionally skipped.
    if (can_mirror_upload(cb) && dst && !dst->isSwapchain && src && !src->isSwapchain &&
        !src->isRenderTarget && !dst->isRenderTarget) {
        cb->hasUploadCommands = true;
        record_unique_ptr(cb->uploadedImages, dst);
        int uStart, uEnd;
        get_upload_mirror_range(cb, uStart, uEnd);
        for (int g = uStart; g < uEnd; ++g) {
            if (!ensure_upload_cb_begun(cb, g)) return;
            VkImageLayout sl = (g == 1) ? remap_barrier_layout_gpu1(src, srcImageLayout) : srcImageLayout;
            VkImageLayout dl = (g == 1) ? remap_barrier_layout_gpu1(dst, dstImageLayout) : dstImageLayout;
            cb->dev->radv[g].vkCmdBlitImage(cb->uploadCb[g], src->real[g], sl, dst->real[g], dl, regionCount, pRegions, filter);
        }
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdBlitImage2(VkCommandBuffer commandBuffer, const VkBlitImageInfo2* pInfo) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    auto* src = reinterpret_cast<CfImage*>(pInfo->srcImage);
    auto* dst = reinterpret_cast<CfImage*>(pInfo->dstImage);
    if (dst && dst->isSwapchain) {
        cb->touchesSwapchain = true; cb->swapchainImageIndex = dst->swapchainIndex; cb->targetSwapchain = dst->swapchain;
        if (dst->swapchain && dst->swapchainIndex >= 0 && dst->swapchainIndex < (int)dst->swapchain->slots.size())
            maybe_lock_afr_gpu(cb, dst->swapchain->slots[dst->swapchainIndex].ownerGpu);
    } else {
        cb->hasDeviceLocalTransfer = true;
        if (cb->activeRecordGpu < 0 && src && dst && !src->isSwapchain &&
            !src->isRenderTarget && !dst->isRenderTarget)
            cb->hasUnmirroredTransfer = true;
    }
    if (src && !src->isSwapchain) cf_ensure_peer_image_initialized(cb, src, pInfo->srcImageLayout);
    if (dst && !dst->isSwapchain) cf_ensure_peer_image_initialized(cb, dst, pInfo->dstImageLayout);
    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);
    CfArena arena;
    for (int g = gStart; g < gEnd; ++g) {
        const auto* u = cf_unwrap_VkBlitImageInfo2(arena, pInfo, g);
        cb->dev->radv[g].vkCmdBlitImage2(cb->real[g], u);
    }
    if (can_mirror_upload(cb) && dst && !dst->isSwapchain && src && !src->isSwapchain &&
        !src->isRenderTarget && !dst->isRenderTarget) {
        cb->hasUploadCommands = true;
        record_unique_ptr(cb->uploadedImages, dst);
        int uStart, uEnd;
        get_upload_mirror_range(cb, uStart, uEnd);
        for (int g = uStart; g < uEnd; ++g) {
            if (!ensure_upload_cb_begun(cb, g)) return;
            const auto* u = cf_unwrap_VkBlitImageInfo2(arena, pInfo, g);
            cb->dev->radv[g].vkCmdBlitImage2(cb->uploadCb[g], u);
        }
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
        if (dst->swapchain && dst->swapchainIndex >= 0 && dst->swapchainIndex < (int)dst->swapchain->slots.size())
            maybe_lock_afr_gpu(cb, dst->swapchain->slots[dst->swapchainIndex].ownerGpu);
    } else {
        cb->hasDeviceLocalTransfer = true;
        if (cb->activeRecordGpu < 0 && src && dst && !src->isSwapchain &&
            !src->isRenderTarget && !dst->isRenderTarget)
            cb->hasUnmirroredTransfer = true;
    }
    if (src && !src->isSwapchain) cf_ensure_peer_image_initialized(cb, src, srcImageLayout);
    if (dst && !dst->isSwapchain) cf_ensure_peer_image_initialized(cb, dst, dstImageLayout);
    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);
    for (int g = gStart; g < gEnd; ++g) {
        VkImageLayout sl = (g == 1) ? remap_barrier_layout_gpu1(src, srcImageLayout) : srcImageLayout;
        VkImageLayout dl = (g == 1) ? remap_barrier_layout_gpu1(dst, dstImageLayout) : dstImageLayout;
        cb->dev->radv[g].vkCmdResolveImage(cb->real[g], src->real[g], sl, dst->real[g], dl, regionCount, pRegions);
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdResolveImage2(VkCommandBuffer commandBuffer, const VkResolveImageInfo2* pInfo) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    auto* src = reinterpret_cast<CfImage*>(pInfo->srcImage);
    auto* dst = reinterpret_cast<CfImage*>(pInfo->dstImage);
    if (dst && dst->isSwapchain) {
        cb->touchesSwapchain = true; cb->swapchainImageIndex = dst->swapchainIndex; cb->targetSwapchain = dst->swapchain;
        if (dst->swapchain && dst->swapchainIndex >= 0 && dst->swapchainIndex < (int)dst->swapchain->slots.size())
            maybe_lock_afr_gpu(cb, dst->swapchain->slots[dst->swapchainIndex].ownerGpu);
    } else {
        cb->hasDeviceLocalTransfer = true;
        if (cb->activeRecordGpu < 0 && src && dst && !src->isSwapchain &&
            !src->isRenderTarget && !dst->isRenderTarget)
            cb->hasUnmirroredTransfer = true;
    }
    if (src && !src->isSwapchain) cf_ensure_peer_image_initialized(cb, src, pInfo->srcImageLayout);
    if (dst && !dst->isSwapchain) cf_ensure_peer_image_initialized(cb, dst, pInfo->dstImageLayout);
    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);
    CfArena arena;
    for (int g = gStart; g < gEnd; ++g) {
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
    auto* dst = reinterpret_cast<CfBuffer*>(dstBuffer);
    bool dstShared = (dst && dst->boundMem && dst->boundMem->isUserptrShared);
    if (dstShared) cb->hasSharedHostWrite = true;
    else {
        cb->hasDeviceLocalTransfer = true;
        if (cb->activeRecordGpu < 0) cb->hasUnmirroredTransfer = true;
    }

    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);
    for (int g = gStart; g < gEnd; ++g) {
        cb->dev->radv[g].vkCmdUpdateBuffer(cb->real[g], cf_unwrap_handle(dstBuffer, g), dstOffset, dataSize, pData);
    }
    if (!dstShared && can_mirror_upload(cb)) {
        cb->hasUploadCommands = true;
        int uStart, uEnd;
        get_upload_mirror_range(cb, uStart, uEnd);
        for (int g = uStart; g < uEnd; ++g) {
            if (!ensure_upload_cb_begun(cb, g)) return;
            cb->dev->radv[g].vkCmdUpdateBuffer(cb->uploadCb[g], cf_unwrap_handle(dstBuffer, g), dstOffset, dataSize, pData);
        }
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdFillBuffer(
    VkCommandBuffer commandBuffer, VkBuffer dstBuffer, VkDeviceSize dstOffset, VkDeviceSize size, uint32_t data) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    auto* dst = reinterpret_cast<CfBuffer*>(dstBuffer);
    bool dstShared = (dst && dst->boundMem && dst->boundMem->isUserptrShared);
    if (dstShared) cb->hasSharedHostWrite = true;
    else {
        cb->hasDeviceLocalTransfer = true;
        if (cb->activeRecordGpu < 0) cb->hasUnmirroredTransfer = true;
    }

    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);
    for (int g = gStart; g < gEnd; ++g) {
        cb->dev->radv[g].vkCmdFillBuffer(cb->real[g], cf_unwrap_handle(dstBuffer, g), dstOffset, size, data);
    }
    if (!dstShared && can_mirror_upload(cb)) {
        cb->hasUploadCommands = true;
        int uStart, uEnd;
        get_upload_mirror_range(cb, uStart, uEnd);
        for (int g = uStart; g < uEnd; ++g) {
            if (!ensure_upload_cb_begun(cb, g)) return;
            cb->dev->radv[g].vkCmdFillBuffer(cb->uploadCb[g], cf_unwrap_handle(dstBuffer, g), dstOffset, size, data);
        }
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdClearColorImage(
    VkCommandBuffer commandBuffer, VkImage image, VkImageLayout imageLayout,
    const VkClearColorValue* pColor, uint32_t rangeCount, const VkImageSubresourceRange* pRanges) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    auto* img = reinterpret_cast<CfImage*>(image);
    if (img && img->isSwapchain) {
        cb->touchesSwapchain = true; cb->swapchainImageIndex = img->swapchainIndex; cb->targetSwapchain = img->swapchain;
        if (img->swapchain && img->swapchainIndex >= 0 && img->swapchainIndex < (int)img->swapchain->slots.size())
            maybe_lock_afr_gpu(cb, img->swapchain->slots[img->swapchainIndex].ownerGpu);
    } else if (img) {
        cb->hasDeviceLocalTransfer = true;
        cf_ensure_peer_image_initialized(cb, img, imageLayout);
    }
    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);
    for (int g = gStart; g < gEnd; ++g) {
        VkImageLayout l = (g == 1) ? remap_barrier_layout_gpu1(img, imageLayout) : imageLayout;
        cb->dev->radv[g].vkCmdClearColorImage(cb->real[g], img->real[g], l, pColor, rangeCount, pRanges);
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdClearDepthStencilImage(
    VkCommandBuffer commandBuffer, VkImage image, VkImageLayout imageLayout,
    const VkClearDepthStencilValue* pDepthStencil, uint32_t rangeCount, const VkImageSubresourceRange* pRanges) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    auto* img = reinterpret_cast<CfImage*>(image);
    if (img && !img->isSwapchain) {
        cb->hasDeviceLocalTransfer = true;
        cf_ensure_peer_image_initialized(cb, img, imageLayout);
    }
    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);
    for (int g = gStart; g < gEnd; ++g) {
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
    if (cb->secSingleTaped) cf_materialize_sec_peer_during_recording(cb);

    if (imageMemoryBarrierCount > 0) {
        for (uint32_t i = 0; i < imageMemoryBarrierCount; ++i) {
            auto* img = reinterpret_cast<CfImage*>(pImageMemoryBarriers[i].image);
            if (img && !img->isSwapchain) {
                cb->hasDeviceLocalTransfer = true;
                if (cb->activeRecordGpu < 0 && !img->isRenderTarget)
                    cb->hasUnmirroredTransfer = true;
                cf_ensure_peer_image_initialized(cb, img, pImageMemoryBarriers[i].newLayout);
            }
        }
    }

    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);

    // Check if we need lazy uploadCb mirroring (for non-RT texture barriers, uploaded texture/mipgen images, or after an upload began!)
    bool hasUploadImg = false;
    bool mirrorEligible = can_mirror_upload(cb);
    if (mirrorEligible && imageMemoryBarrierCount > 0) {
        for (uint32_t i = 0; i < imageMemoryBarrierCount; ++i) {
            auto* img = reinterpret_cast<CfImage*>(pImageMemoryBarriers[i].image);
            if (img && !img->isSwapchain && (!img->isRenderTarget || is_uploaded_image(cb, img))) {
                hasUploadImg = true;
                break;
            }
        }
    }
    bool doMirror = mirrorEligible && (hasUploadImg || (cb->hasUploadCommands && (bufferMemoryBarrierCount > 0 || memoryBarrierCount > 0)));

    // Fast path: zero buffer & image barriers (pure memory barrier)
    if (bufferMemoryBarrierCount == 0 && imageMemoryBarrierCount == 0) {
        for (int g = gStart; g < gEnd; ++g) {
            cb->dev->radv[g].vkCmdPipelineBarrier(cb->real[g], srcStageMask, dstStageMask, dependencyFlags,
                memoryBarrierCount, pMemoryBarriers, 0, nullptr, 0, nullptr);
        }
        if (doMirror && memoryBarrierCount > 0) {
            int uStart, uEnd;
            get_upload_mirror_range(cb, uStart, uEnd);
            for (int g = uStart; g < uEnd; ++g) {
                if (!ensure_upload_cb_begun(cb, g)) return;
                cb->dev->radv[g].vkCmdPipelineBarrier(cb->uploadCb[g], srcStageMask, dstStageMask, dependencyFlags,
                    memoryBarrierCount, pMemoryBarriers, 0, nullptr, 0, nullptr);
            }
        }
        return;
    }

    CfArena arena;
    auto record_for_gpu = [&](int g, bool toReal, bool toUpload) {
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
            if (toUpload) upIb = arena.alloc<VkImageMemoryBarrier>(imageMemoryBarrierCount);
            for (uint32_t i = 0; i < imageMemoryBarrierCount; ++i) {
                auto* img = reinterpret_cast<CfImage*>(pImageMemoryBarriers[i].image);
                ib[i] = pImageMemoryBarriers[i];
                ib[i].image = img ? img->real[g] : VK_NULL_HANDLE;
                if (g == 1) {
                    ib[i].oldLayout = remap_barrier_layout_gpu1(img, ib[i].oldLayout);
                    ib[i].newLayout = remap_barrier_layout_gpu1(img, ib[i].newLayout);
                }
                if (toUpload && img && !img->isSwapchain && (!img->isRenderTarget || is_uploaded_image(cb, img))) {
                    upIb[upIbCount++] = ib[i];
                }
            }
        }
        if (toReal) {
            cb->dev->radv[g].vkCmdPipelineBarrier(
                cb->real[g], srcStageMask, dstStageMask, dependencyFlags,
                memoryBarrierCount, pMemoryBarriers,
                bufferMemoryBarrierCount, bb,
                imageMemoryBarrierCount, ib);
        }
        if (toUpload && (bufferMemoryBarrierCount > 0 || upIbCount > 0 || memoryBarrierCount > 0)) {
            cb->hasUploadCommands = true;
            if (!ensure_upload_cb_begun(cb, g)) return;
            cb->dev->radv[g].vkCmdPipelineBarrier(
                cb->uploadCb[g], srcStageMask, dstStageMask, dependencyFlags,
                memoryBarrierCount, pMemoryBarriers,
                bufferMemoryBarrierCount, bb,
                upIbCount, upIb);
        }
    };

    int uStart = 0, uEnd = 0;
    if (doMirror) get_upload_mirror_range(cb, uStart, uEnd);
    for (int g = 0; g < 2; ++g) {
        bool toReal = (g >= gStart && g < gEnd);
        bool toUpload = (doMirror && g >= uStart && g < uEnd);
        if (toReal || toUpload) record_for_gpu(g, toReal, toUpload);
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdPipelineBarrier2(
    VkCommandBuffer commandBuffer, const VkDependencyInfo* pDependencyInfo) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    if (cb->secSingleTaped) cf_materialize_sec_peer_during_recording(cb);
    if (pDependencyInfo->imageMemoryBarrierCount > 0) {
        for (uint32_t i = 0; i < pDependencyInfo->imageMemoryBarrierCount; ++i) {
            auto* img = reinterpret_cast<CfImage*>(pDependencyInfo->pImageMemoryBarriers[i].image);
            if (img && !img->isSwapchain) {
                cb->hasDeviceLocalTransfer = true;
                if (cb->activeRecordGpu < 0 && !img->isRenderTarget)
                    cb->hasUnmirroredTransfer = true;
                cf_ensure_peer_image_initialized(cb, img, pDependencyInfo->pImageMemoryBarriers[i].newLayout);
            }
        }
    }
    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);

    bool hasUploadImg = false;
    bool mirrorEligible = can_mirror_upload(cb);
    if (mirrorEligible && pDependencyInfo->imageMemoryBarrierCount > 0) {
        for (uint32_t i = 0; i < pDependencyInfo->imageMemoryBarrierCount; ++i) {
            auto* img = reinterpret_cast<CfImage*>(pDependencyInfo->pImageMemoryBarriers[i].image);
            if (img && !img->isSwapchain && (!img->isRenderTarget || is_uploaded_image(cb, img))) {
                hasUploadImg = true;
                break;
            }
        }
    }
    bool doMirror = mirrorEligible && (hasUploadImg || (cb->hasUploadCommands && (pDependencyInfo->bufferMemoryBarrierCount > 0 || pDependencyInfo->memoryBarrierCount > 0)));
    int uStart = 0, uEnd = 0;
    if (doMirror) get_upload_mirror_range(cb, uStart, uEnd);

    CfArena arena;
    for (int g = 0; g < 2; ++g) {
        bool toReal = (g >= gStart && g < gEnd);
        bool toUpload = (doMirror && g >= uStart && g < uEnd);
        if (!toReal && !toUpload) continue;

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
        if (toReal) cb->dev->radv[g].vkCmdPipelineBarrier2(cb->real[g], &di);
        if (toUpload) {
            VkDependencyInfo udi = di;
            if (pDependencyInfo->imageMemoryBarrierCount > 0) {
                auto* uib = arena.alloc<VkImageMemoryBarrier2>(pDependencyInfo->imageMemoryBarrierCount);
                uint32_t uc = 0;
                for (uint32_t i = 0; i < pDependencyInfo->imageMemoryBarrierCount; ++i) {
                    auto* origImg = reinterpret_cast<CfImage*>(pDependencyInfo->pImageMemoryBarriers[i].image);
                    if (origImg && !origImg->isSwapchain && (!origImg->isRenderTarget || is_uploaded_image(cb, origImg))) {
                        uib[uc++] = di.pImageMemoryBarriers[i];
                    }
                }
                udi.imageMemoryBarrierCount = uc;
                udi.pImageMemoryBarriers = uib;
            }
            if (udi.memoryBarrierCount > 0 || udi.bufferMemoryBarrierCount > 0 || udi.imageMemoryBarrierCount > 0) {
                cb->hasUploadCommands = true;
                if (!ensure_upload_cb_begun(cb, g)) return;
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
    int secSwapGpu = -1;
    for (uint32_t i = 0; i < commandBufferCount; ++i) {
        auto* sec = reinterpret_cast<CfCommandBuffer*>(pCommandBuffers[i]);
        if (!sec) continue;
        if (sec->touchesSwapchain) {
            cb->touchesSwapchain = true;
            cb->swapchainImageIndex = sec->swapchainImageIndex;
            cb->targetSwapchain = sec->targetSwapchain;
            if (sec->targetSwapchain && sec->swapchainImageIndex >= 0 &&
                sec->swapchainImageIndex < (int)sec->targetSwapchain->slots.size()) {
                secSwapGpu = sec->targetSwapchain->slots[sec->swapchainImageIndex].ownerGpu;
            }
        }
    }
    if (cb->recordedForGpu < 0) {
        maybe_lock_afr_gpu(cb, secSwapGpu);
    }

    for (uint32_t i = 0; i < commandBufferCount; ++i) {
        auto* sec = reinterpret_cast<CfCommandBuffer*>(pCommandBuffers[i]);
        if (!sec) continue;
        if (sec->secFromWorker && cb->activeRecordGpu >= 0) {
            const uint64_t fNow = cb->dev->frameCounter.load(std::memory_order_relaxed);
            if (fNow >= sec->secBeginFrame) {
                cb->dev->secWorkerLeadParity.store((uint32_t)((fNow - sec->secBeginFrame) & 1ULL),
                                                   std::memory_order_relaxed);
            }
        }
        if (sec->hasDrawOrDispatch) cb->hasDrawOrDispatch = true;
        if (sec->hasUploadCommands) cb->hasUploadCommands = true;
        if (sec->hasSharedHostWrite) cb->hasSharedHostWrite = true;
        if (sec->hasDeviceLocalTransfer) cb->hasDeviceLocalTransfer = true;
        record_unique_ptr(cb->secondaries, sec);
        if (sec->hasQueryResolve) {
            cb->hasQueryResolve = true;
            cb->lastResolvePool = sec->lastResolvePool;
            cb->lastResolveQuery = sec->lastResolveQuery;
        }
        for (auto* dp : sec->usedDescPools) record_unique_ptr(cb->usedDescPools, dp);
        for (const auto& rt : sec->touchedRtImages)
            cf_ensure_peer_image_initialized(cb, rt.first, rt.second);
        cb->writtenQueries.insert(cb->writtenQueries.end(), sec->writtenQueries.begin(), sec->writtenQueries.end());
        if (!sec->secCompanionOps.empty()) {
            if (should_defer_sec_companion(cb)) {
                cb->secCompanionOps.insert(cb->secCompanionOps.end(), sec->secCompanionOps.begin(), sec->secCompanionOps.end());
            } else if (can_mirror_peer_companion(cb)) {
                cb->hasUploadCommands = true;
                int first, end;
                get_upload_mirror_range(cb, first, end);
                for (int g = first; g < end; ++g) {
                    if (!ensure_upload_cb_begun(cb, g)) return;
                    for (const auto& op : sec->secCompanionOps) {
                        switch (op.kind) {
                            case CfCommandBuffer::SecCompanionKind::ResetQuery:
                                cb->dev->radv[g].vkCmdResetQueryPool(cb->uploadCb[g], op.qp->real[g], op.first, op.count);
                                break;
                            case CfCommandBuffer::SecCompanionKind::DummyBeginEndQuery:
                                cb->dev->radv[g].vkCmdBeginQuery(cb->uploadCb[g], op.qp->real[g], op.first, op.qFlags);
                                cb->dev->radv[g].vkCmdEndQuery(cb->uploadCb[g], op.qp->real[g], op.first);
                                break;
                            case CfCommandBuffer::SecCompanionKind::DummyTimestamp:
                                cb->dev->radv[g].vkCmdWriteTimestamp(cb->uploadCb[g], VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, op.qp->real[g], op.first);
                                break;
                            case CfCommandBuffer::SecCompanionKind::SetEvent:
                                cb->dev->radv[g].vkCmdSetEvent(cb->uploadCb[g], cf_unwrap_handle(op.event, g), VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
                                break;
                            case CfCommandBuffer::SecCompanionKind::ResetEvent:
                                cb->dev->radv[g].vkCmdResetEvent(cb->uploadCb[g], cf_unwrap_handle(op.event, g), VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
                                break;
                        }
                    }
                }
            }
        }
        if (sec->hasUploadCommands && can_mirror_peer_companion(cb)) {
            int first, end;
            get_upload_mirror_range(cb, first, end);
            for (int g = first; g < end; ++g) {
                if (!sec->uploadCbHasCmds[g]) continue;
                if (!ensure_upload_cb_begun(cb, g)) return;
                cb->dev->radv[g].vkCmdExecuteCommands(cb->uploadCb[g], 1, &sec->uploadCb[g]);
            }
        }
        if (cb->dev->trackHazards) {
            for (auto* img : sec->readImages) record_unique_img(cb->readImages, img);
            for (auto* img : sec->writtenImages) record_unique_img(cb->writtenImages, img);
        }
    }
    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);
    for (int g = gStart; g < gEnd; ++g) {
        for (uint32_t i = 0; i < commandBufferCount; ++i) {
            auto* sec = reinterpret_cast<CfCommandBuffer*>(pCommandBuffers[i]);
            if (sec && sec->recordedForGpu >= 0 && sec->recordedForGpu != g) {
                materialize_sec_peer_after_end(sec, g);
            }
        }
    }
    if (commandBufferCount <= 16) {
        VkCommandBuffer stackCbs[16];
        for (int g = gStart; g < gEnd; ++g) {
            for (uint32_t i = 0; i < commandBufferCount; ++i)
                stackCbs[i] = cf_unwrap_cb(pCommandBuffers[i], g);
            cb->dev->radv[g].vkCmdExecuteCommands(cb->real[g], commandBufferCount, stackCbs);
        }
    } else {
        CfArena arena;
        for (int g = gStart; g < gEnd; ++g) {
            const auto* cbs = cf_unwrap_cb_array(arena, pCommandBuffers, commandBufferCount, g);
            cb->dev->radv[g].vkCmdExecuteCommands(cb->real[g], commandBufferCount, cbs);
        }
    }
    // Secondary command buffers disturb bound primary command buffer state per Vulkan spec!
    invalidate_cb_draw_state_cache(cb);
}

// =============================================================================
// Query Pool & Event Command Hooks
// Prevents GCN 1.0 Tahiti PKT3_WAIT_REG_MEM hardware GFX ring deadlocks in AFR!
// - Every single-GPU query/event also signals its peer hardware object via uploadCb[peer],
//   guaranteeing availability == 1 on BOTH GPUs so WAIT_BIT / WaitEvents can NEVER stall!
// - Exact query GPU ownership is stamped at vkQueueSubmit time (zero thread race!) and
//   vkCmdCopyQueryPoolResults writes shared userptr readback buffers exclusively from the
//   GPU that executed the real query (preventing dummy 0 overwrites!).
// =============================================================================

VKAPI_ATTR void VKAPI_CALL cf_vkCmdResetQueryPool(
    VkCommandBuffer commandBuffer, VkQueryPool queryPool, uint32_t firstQuery, uint32_t queryCount) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    auto* qp = reinterpret_cast<CfQueryPool*>(queryPool);
    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);
    cb->writtenQueries.push_back({qp, firstQuery, queryCount, true});
    for (uint32_t i = firstQuery; i < firstQuery + queryCount && i < qp->queryCount; ++i)
        qp->copyHint[i].store(-1, std::memory_order_relaxed);
    for (int g = gStart; g < gEnd; ++g)
        cb->dev->radv[g].vkCmdResetQueryPool(cb->real[g], qp->real[g], firstQuery, queryCount);

    if (should_defer_sec_companion(cb)) {
        cb->secCompanionOps.push_back({CfCommandBuffer::SecCompanionKind::ResetQuery, qp, firstQuery, queryCount, 0, VK_NULL_HANDLE});
    } else if (can_mirror_peer_companion(cb)) {
        cb->hasUploadCommands = true;
        int uStart, uEnd;
        get_upload_mirror_range(cb, uStart, uEnd);
        for (int g = uStart; g < uEnd; ++g) {
            if (!ensure_upload_cb_begun(cb, g)) return;
            cb->dev->radv[g].vkCmdResetQueryPool(cb->uploadCb[g], qp->real[g], firstQuery, queryCount);
        }
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdBeginQuery(
    VkCommandBuffer commandBuffer, VkQueryPool queryPool, uint32_t query, VkQueryControlFlags flags) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    if (cb->secSingleTaped) cf_materialize_sec_peer_during_recording(cb);
    auto* qp = reinterpret_cast<CfQueryPool*>(queryPool);
    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);
    if (query < qp->queryCount)
        qp->copyHint[query].store((int8_t)cb->activeRecordGpu, std::memory_order_relaxed);
    cb->writtenQueries.push_back({qp, query, 1});
    for (int g = gStart; g < gEnd; ++g) {
        cb->dev->radv[g].vkCmdBeginQuery(cb->real[g], qp->real[g], query, flags);
        cb->openQueryGpusMask |= (1 << g);
    }
    if (qp->queryType == VK_QUERY_TYPE_OCCLUSION || qp->queryType == VK_QUERY_TYPE_PIPELINE_STATISTICS) {
        if (should_defer_sec_companion(cb)) {
            cb->secCompanionOps.push_back({CfCommandBuffer::SecCompanionKind::DummyBeginEndQuery, qp, query, 1, flags, VK_NULL_HANDLE});
        } else if (can_mirror_peer_companion(cb)) {
            cb->hasUploadCommands = true;
            int uStart, uEnd;
            get_upload_mirror_range(cb, uStart, uEnd);
            for (int g = uStart; g < uEnd; ++g) {
                if (!ensure_upload_cb_begun(cb, g)) return;
                cb->dev->radv[g].vkCmdBeginQuery(cb->uploadCb[g], qp->real[g], query, flags);
                cb->dev->radv[g].vkCmdEndQuery(cb->uploadCb[g], qp->real[g], query);
            }
        }
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdEndQuery(
    VkCommandBuffer commandBuffer, VkQueryPool queryPool, uint32_t query) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    if (cb->secSingleTaped) cf_materialize_sec_peer_during_recording(cb);
    auto* qp = reinterpret_cast<CfQueryPool*>(queryPool);
    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);
    int mask = cb->openQueryGpusMask;
    for (int g = 0; g < 2; ++g) {
        if ((g >= gStart && g < gEnd) || (mask & (1 << g))) {
            cb->dev->radv[g].vkCmdEndQuery(cb->real[g], qp->real[g], query);
        }
    }
    cb->openQueryGpusMask = 0;
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdCopyQueryPoolResults(
    VkCommandBuffer commandBuffer, VkQueryPool queryPool, uint32_t firstQuery, uint32_t queryCount,
    VkBuffer dstBuffer, VkDeviceSize dstOffset, VkDeviceSize stride, VkQueryResultFlags flags) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    auto* qp = reinterpret_cast<CfQueryPool*>(queryPool);
    auto* dst = reinterpret_cast<CfBuffer*>(dstBuffer);
    if (!qp || !dst || queryCount == 0) return;

    cb->hasQueryResolve = true;
    cb->lastResolvePool = qp;
    cb->lastResolveQuery = firstQuery;

    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);

    // Non-AFR or non-shared destination buffer: emit directly (dummy-signaling prevents any WAIT_BIT hang!)
    if (cb->dev->mode != CfMode::AFR || !cb->dev->hasPeer || !dst->boundMem || !dst->boundMem->isUserptrShared) {
        for (int g = gStart; g < gEnd; ++g) {
            cb->dev->radv[g].vkCmdCopyQueryPoolResults(
                cb->real[g], qp->real[g], firstQuery, queryCount, dst->real[g], dstOffset, stride, flags);
        }
        return;
    }

    cb->hasSharedHostWrite = true;
    // AFR + shared userptr readback buffer: route each query strictly to the GPU that actually wrote it!
    for (uint32_t i = 0; i < queryCount; ) {
        uint32_t qIdx = firstQuery + i;
        int8_t og = (qIdx < qp->queryCount) ? qp->copyHint[qIdx].load(std::memory_order_acquire) : -1;
        uint32_t run = 1;
        while (i + run < queryCount) {
            uint32_t nIdx = firstQuery + i + run;
            int8_t nog = (nIdx < qp->queryCount) ? qp->copyHint[nIdx].load(std::memory_order_acquire) : -1;
            if (nog != og) break;
            run++;
        }
        VkDeviceSize subOff = dstOffset + (VkDeviceSize)i * stride;
        if (og == 0 || og == 1) {
            // Known owner GPU `og`: emit on cb->real[og] (if active) AND cb->uploadCb[og] (if cb routes to peer!)
            if (og >= gStart && og < gEnd) {
                cb->dev->radv[og].vkCmdCopyQueryPoolResults(
                    cb->real[og], qp->real[og], qIdx, run, dst->real[og], subOff, stride, flags);
            }
            if (can_mirror_peer_companion(cb)) {
                int uStart, uEnd;
                get_upload_mirror_range(cb, uStart, uEnd);
                if (og >= uStart && og < uEnd) {
                    cb->hasUploadCommands = true;
                    if (!ensure_upload_cb_begun(cb, og)) return;
                    cb->dev->radv[og].vkCmdCopyQueryPoolResults(
                        cb->uploadCb[og], qp->real[og], qIdx, run, dst->real[og], subOff, stride, flags);
                }
            }
        } else {
            // Unsubmitted same-frame query (og == -1): record on gStart..gEnd; decide_batch_routing
            // routes standalone resolves to the submitted writer.
            for (int g = gStart; g < gEnd; ++g) {
                cb->dev->radv[g].vkCmdCopyQueryPoolResults(
                    cb->real[g], qp->real[g], qIdx, run, dst->real[g], subOff, stride, flags);
            }
        }
        i += run;
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdWriteTimestamp(
    VkCommandBuffer commandBuffer, VkPipelineStageFlagBits pipelineStage, VkQueryPool queryPool, uint32_t query) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    if (cb->secSingleTaped) cf_materialize_sec_peer_during_recording(cb);
    auto* qp = reinterpret_cast<CfQueryPool*>(queryPool);
    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);
    if (query < qp->queryCount)
        qp->copyHint[query].store((int8_t)cb->activeRecordGpu, std::memory_order_relaxed);
    cb->writtenQueries.push_back({qp, query, 1});
    for (int g = gStart; g < gEnd; ++g)
        cb->dev->radv[g].vkCmdWriteTimestamp(cb->real[g], pipelineStage, qp->real[g], query);
    if (should_defer_sec_companion(cb)) {
        cb->secCompanionOps.push_back({CfCommandBuffer::SecCompanionKind::DummyTimestamp, qp, query, 1, 0, VK_NULL_HANDLE});
    } else if (can_mirror_peer_companion(cb)) {
        cb->hasUploadCommands = true;
        int uStart, uEnd;
        get_upload_mirror_range(cb, uStart, uEnd);
        for (int g = uStart; g < uEnd; ++g) {
            if (!ensure_upload_cb_begun(cb, g)) return;
            cb->dev->radv[g].vkCmdWriteTimestamp(cb->uploadCb[g], VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp->real[g], query);
        }
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdWriteTimestamp2(
    VkCommandBuffer commandBuffer, VkPipelineStageFlags2 stage, VkQueryPool queryPool, uint32_t query) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    if (cb->secSingleTaped) cf_materialize_sec_peer_during_recording(cb);
    auto* qp = reinterpret_cast<CfQueryPool*>(queryPool);
    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);
    if (query < qp->queryCount)
        qp->copyHint[query].store((int8_t)cb->activeRecordGpu, std::memory_order_relaxed);
    cb->writtenQueries.push_back({qp, query, 1});
    for (int g = gStart; g < gEnd; ++g)
        cb->dev->radv[g].vkCmdWriteTimestamp2(cb->real[g], stage, qp->real[g], query);
    if (should_defer_sec_companion(cb)) {
        cb->secCompanionOps.push_back({CfCommandBuffer::SecCompanionKind::DummyTimestamp, qp, query, 1, 0, VK_NULL_HANDLE});
    } else if (can_mirror_peer_companion(cb)) {
        cb->hasUploadCommands = true;
        int uStart, uEnd;
        get_upload_mirror_range(cb, uStart, uEnd);
        for (int g = uStart; g < uEnd; ++g) {
            if (!ensure_upload_cb_begun(cb, g)) return;
            cb->dev->radv[g].vkCmdWriteTimestamp(cb->uploadCb[g], VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp->real[g], query);
        }
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdWriteTimestamp2KHR(
    VkCommandBuffer commandBuffer, VkPipelineStageFlags2 stage, VkQueryPool queryPool, uint32_t query) {
    cf_vkCmdWriteTimestamp2(commandBuffer, stage, queryPool, query);
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdSetEvent(
    VkCommandBuffer commandBuffer, VkEvent event, VkPipelineStageFlags stageMask) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    if (cb->secSingleTaped) cf_materialize_sec_peer_during_recording(cb);
    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);
    for (int g = gStart; g < gEnd; ++g)
        cb->dev->radv[g].vkCmdSetEvent(cb->real[g], cf_unwrap_handle(event, g), stageMask);
    if (should_defer_sec_companion(cb)) {
        cb->secCompanionOps.push_back({CfCommandBuffer::SecCompanionKind::SetEvent, nullptr, 0, 0, 0, event});
    } else if (can_mirror_peer_companion(cb)) {
        cb->hasUploadCommands = true;
        int uStart, uEnd;
        get_upload_mirror_range(cb, uStart, uEnd);
        for (int g = uStart; g < uEnd; ++g) {
            if (!ensure_upload_cb_begun(cb, g)) return;
            cb->dev->radv[g].vkCmdSetEvent(cb->uploadCb[g], cf_unwrap_handle(event, g), VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
        }
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdResetEvent(
    VkCommandBuffer commandBuffer, VkEvent event, VkPipelineStageFlags stageMask) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    if (cb->secSingleTaped) cf_materialize_sec_peer_during_recording(cb);
    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);
    for (int g = gStart; g < gEnd; ++g)
        cb->dev->radv[g].vkCmdResetEvent(cb->real[g], cf_unwrap_handle(event, g), stageMask);
    if (should_defer_sec_companion(cb)) {
        cb->secCompanionOps.push_back({CfCommandBuffer::SecCompanionKind::ResetEvent, nullptr, 0, 0, 0, event});
    } else if (can_mirror_peer_companion(cb)) {
        cb->hasUploadCommands = true;
        int uStart, uEnd;
        get_upload_mirror_range(cb, uStart, uEnd);
        for (int g = uStart; g < uEnd; ++g) {
            if (!ensure_upload_cb_begun(cb, g)) return;
            cb->dev->radv[g].vkCmdResetEvent(cb->uploadCb[g], cf_unwrap_handle(event, g), VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
        }
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdWaitEvents(
    VkCommandBuffer commandBuffer, uint32_t eventCount, const VkEvent* pEvents,
    VkPipelineStageFlags srcStageMask, VkPipelineStageFlags dstStageMask,
    uint32_t memoryBarrierCount, const VkMemoryBarrier* pMemoryBarriers,
    uint32_t bufferMemoryBarrierCount, const VkBufferMemoryBarrier* pBufferMemoryBarriers,
    uint32_t imageMemoryBarrierCount, const VkImageMemoryBarrier* pImageMemoryBarriers) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    if (cb->secSingleTaped) cf_materialize_sec_peer_during_recording(cb);
    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);
    CfArena arena;
    for (int g = gStart; g < gEnd; ++g) {
        const VkEvent* evs = cf_unwrap_handle_array(arena, pEvents, eventCount, g);
        VkBufferMemoryBarrier* bb = nullptr;
        if (bufferMemoryBarrierCount > 0) {
            bb = arena.alloc<VkBufferMemoryBarrier>(bufferMemoryBarrierCount);
            for (uint32_t i = 0; i < bufferMemoryBarrierCount; ++i) {
                bb[i] = pBufferMemoryBarriers[i];
                bb[i].buffer = cf_unwrap_handle(bb[i].buffer, g);
            }
        }
        VkImageMemoryBarrier* ib = nullptr;
        if (imageMemoryBarrierCount > 0) {
            ib = arena.alloc<VkImageMemoryBarrier>(imageMemoryBarrierCount);
            for (uint32_t i = 0; i < imageMemoryBarrierCount; ++i) {
                auto* img = reinterpret_cast<CfImage*>(pImageMemoryBarriers[i].image);
                ib[i] = pImageMemoryBarriers[i];
                ib[i].image = img ? img->real[g] : VK_NULL_HANDLE;
                if (g == 1) {
                    ib[i].oldLayout = remap_barrier_layout_gpu1(img, ib[i].oldLayout);
                    ib[i].newLayout = remap_barrier_layout_gpu1(img, ib[i].newLayout);
                }
            }
        }
        cb->dev->radv[g].vkCmdWaitEvents(
            cb->real[g], eventCount, evs, srcStageMask, dstStageMask,
            memoryBarrierCount, pMemoryBarriers,
            bufferMemoryBarrierCount, bb,
            imageMemoryBarrierCount, ib);
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdSetEvent2(
    VkCommandBuffer commandBuffer, VkEvent event, const VkDependencyInfo* pDependencyInfo) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    if (cb->secSingleTaped) cf_materialize_sec_peer_during_recording(cb);
    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);
    CfArena arena;
    for (int g = gStart; g < gEnd; ++g) {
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
        cb->dev->radv[g].vkCmdSetEvent2(cb->real[g], cf_unwrap_handle(event, g), &di);
    }
    if (should_defer_sec_companion(cb)) {
        cb->secCompanionOps.push_back({CfCommandBuffer::SecCompanionKind::SetEvent, nullptr, 0, 0, 0, event});
    } else if (can_mirror_peer_companion(cb)) {
        cb->hasUploadCommands = true;
        int uStart, uEnd;
        get_upload_mirror_range(cb, uStart, uEnd);
        for (int g = uStart; g < uEnd; ++g) {
            if (!ensure_upload_cb_begun(cb, g)) return;
            cb->dev->radv[g].vkCmdSetEvent(cb->uploadCb[g], cf_unwrap_handle(event, g), VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
        }
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdSetEvent2KHR(
    VkCommandBuffer commandBuffer, VkEvent event, const VkDependencyInfo* pDependencyInfo) {
    cf_vkCmdSetEvent2(commandBuffer, event, pDependencyInfo);
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdResetEvent2(
    VkCommandBuffer commandBuffer, VkEvent event, VkPipelineStageFlags2 stageMask) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    if (cb->secSingleTaped) cf_materialize_sec_peer_during_recording(cb);
    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);
    for (int g = gStart; g < gEnd; ++g)
        cb->dev->radv[g].vkCmdResetEvent2(cb->real[g], cf_unwrap_handle(event, g), stageMask);
    if (should_defer_sec_companion(cb)) {
        cb->secCompanionOps.push_back({CfCommandBuffer::SecCompanionKind::ResetEvent, nullptr, 0, 0, 0, event});
    } else if (can_mirror_peer_companion(cb)) {
        cb->hasUploadCommands = true;
        int uStart, uEnd;
        get_upload_mirror_range(cb, uStart, uEnd);
        for (int g = uStart; g < uEnd; ++g) {
            if (!ensure_upload_cb_begun(cb, g)) return;
            cb->dev->radv[g].vkCmdResetEvent2(cb->uploadCb[g], cf_unwrap_handle(event, g), VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT);
        }
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdResetEvent2KHR(
    VkCommandBuffer commandBuffer, VkEvent event, VkPipelineStageFlags2 stageMask) {
    cf_vkCmdResetEvent2(commandBuffer, event, stageMask);
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdWaitEvents2(
    VkCommandBuffer commandBuffer, uint32_t eventCount, const VkEvent* pEvents,
    const VkDependencyInfo* pDependencyInfos) {
    auto* cb = reinterpret_cast<CfCommandBuffer*>(commandBuffer);
    if (cb->secSingleTaped) cf_materialize_sec_peer_during_recording(cb);
    for (uint32_t e = 0; e < eventCount; ++e) {
        for (uint32_t i = 0; i < pDependencyInfos[e].imageMemoryBarrierCount; ++i) {
            auto* img = reinterpret_cast<CfImage*>(pDependencyInfos[e].pImageMemoryBarriers[i].image);
            if (img && !img->isSwapchain)
                cf_ensure_peer_image_initialized(cb, img, pDependencyInfos[e].pImageMemoryBarriers[i].newLayout);
        }
    }
    int gStart, gEnd;
    get_gpu_range(cb, gStart, gEnd);
    CfArena arena;
    for (int g = gStart; g < gEnd; ++g) {
        const VkEvent* evs = cf_unwrap_handle_array(arena, pEvents, eventCount, g);
        auto* dis = arena.alloc<VkDependencyInfo>(eventCount);
        for (uint32_t e = 0; e < eventCount; ++e) {
            dis[e] = *cf_unwrap_VkDependencyInfo(arena, &pDependencyInfos[e], g);
            if (g == 1 && dis[e].imageMemoryBarrierCount > 0) {
                auto* ib = arena.alloc<VkImageMemoryBarrier2>(dis[e].imageMemoryBarrierCount);
                std::memcpy(ib, dis[e].pImageMemoryBarriers, dis[e].imageMemoryBarrierCount * sizeof(VkImageMemoryBarrier2));
                for (uint32_t i = 0; i < dis[e].imageMemoryBarrierCount; ++i) {
                    auto* origImg = reinterpret_cast<CfImage*>(pDependencyInfos[e].pImageMemoryBarriers[i].image);
                    ib[i].oldLayout = remap_barrier_layout_gpu1(origImg, ib[i].oldLayout);
                    ib[i].newLayout = remap_barrier_layout_gpu1(origImg, ib[i].newLayout);
                }
                dis[e].pImageMemoryBarriers = ib;
            }
        }
        cb->dev->radv[g].vkCmdWaitEvents2(cb->real[g], eventCount, evs, dis);
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkCmdWaitEvents2KHR(
    VkCommandBuffer commandBuffer, uint32_t eventCount, const VkEvent* pEvents,
    const VkDependencyInfo* pDependencyInfos) {
    cf_vkCmdWaitEvents2(commandBuffer, eventCount, pEvents, pDependencyInfos);
}
