#include <vulkan/vulkan.h>
#include <vulkan/vk_icd.h>
#include <dlfcn.h>
#include <unistd.h>
#include <sys/mman.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <fstream>
#include <chrono>

#define VK_CHECK(expr) do { \
    VkResult _r = (expr); \
    if (_r != VK_SUCCESS) { fprintf(stderr, "VK_CHECK fail line %d: %s -> %d\n", __LINE__, #expr, (int)_r); return 1; } \
} while(0)

struct FrameUBO { float time; float aspect; uint32_t iters; uint32_t frameIndex; };

static std::vector<uint32_t> read_spv(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    size_t sz = (size_t)f.tellg(); f.seekg(0);
    std::vector<uint32_t> d((sz + 3) / 4); f.read((char*)d.data(), sz); return d;
}

static size_t align_up(size_t v, size_t a) { return (v + a - 1) & ~(a - 1); }

static int test_resolution(VkDevice dev[2], VkQueue q[2], PFN_vkGetDeviceProcAddr pGdpa,
                           const std::vector<uint32_t>& vspv, const std::vector<uint32_t>& fspv,
                           uint32_t W, uint32_t H, int overdrawPasses) {
    #define F(n, g) ((PFN_##n)pGdpa(dev[g], #n))
    const size_t RAW = (size_t)W * H * 4;
    printf("\n--- Testing %ux%u (overdraw=%dx, MUTABLE sRGB+UNORM, SFR split & dynamic changing frames) ---\n",
           W, H, overdrawPasses);

    VkCommandPool pool[2]; VkFence fence[2];
    VkSemaphore sem1, sem0;
    VkExportSemaphoreCreateInfo esci{VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO};
    esci.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
    VkSemaphoreCreateInfo sci1{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &esci};
    VkSemaphoreCreateInfo sci0{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    VK_CHECK(F(vkCreateSemaphore, 1)(dev[1], &sci1, nullptr, &sem1));
    VK_CHECK(F(vkCreateSemaphore, 0)(dev[0], &sci0, nullptr, &sem0));

    for (int g = 0; g < 2; ++g) {
        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT; cpci.queueFamilyIndex = 0;
        VK_CHECK(F(vkCreateCommandPool, g)(dev[g], &cpci, nullptr, &pool[g]));
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VK_CHECK(F(vkCreateFence, g)(dev[g], &fci, nullptr, &fence[g]));
    }

    auto alloc_cb = [&](int g) {
        VkCommandBuffer cb = VK_NULL_HANDLE;
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = pool[g]; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
        F(vkAllocateCommandBuffers, g)(dev[g], &cbai, &cb);
        return cb;
    };

    // Shared UBO
    void* uboHost = mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    auto* ubo = (FrameUBO*)uboHost;
    *ubo = {1.0f, (float)W / (float)H, 4, 0};

    VkFormat fmtListArr[2] = { VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_B8G8R8A8_SRGB };
    VkImageFormatListCreateInfo fmtList{VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO, nullptr, 2, fmtListArr};

    auto make_userptr_img = [&](VkImageTiling tiling, VkImage outImg[2], VkDeviceMemory outMem[2], void*& outPtr, size_t& outSz) -> bool {
        VkExternalMemoryImageCreateInfo extI{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO, &fmtList};
        extI.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        VkImageCreateInfo imci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, &extI};
        imci.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
        imci.imageType = VK_IMAGE_TYPE_2D; imci.format = VK_FORMAT_B8G8R8A8_UNORM;
        imci.extent = {W, H, 1}; imci.mipLevels = 1; imci.arrayLayers = 1;
        imci.samples = VK_SAMPLE_COUNT_1_BIT; imci.tiling = tiling;
        imci.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

        VkMemoryRequirements mr[2]{};
        for (int g = 0; g < 2; ++g) {
            if (F(vkCreateImage, g)(dev[g], &imci, nullptr, &outImg[g]) != VK_SUCCESS) return false;
            F(vkGetImageMemoryRequirements, g)(dev[g], outImg[g], &mr[g]);
        }
        if (mr[0].size != mr[1].size || mr[0].alignment != mr[1].alignment) {
            printf("  [WARN] mr mismatch: gpu0=(%llu,%llu) gpu1=(%llu,%llu)\n",
                   (unsigned long long)mr[0].size, (unsigned long long)mr[0].alignment,
                   (unsigned long long)mr[1].size, (unsigned long long)mr[1].alignment);
        }
        size_t reqSz = std::max(mr[0].size, mr[1].size);
        size_t align = (reqSz >= 2*1024*1024) ? (2*1024*1024) : 4096;
        outSz = align_up(reqSz, align);
        posix_memalign(&outPtr, align, outSz);
        if (align >= 2*1024*1024) madvise(outPtr, outSz, MADV_HUGEPAGE);
        memset(outPtr, 0, outSz);

        for (int g = 0; g < 2; ++g) {
            VkMemoryHostPointerPropertiesEXT hp{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
            F(vkGetMemoryHostPointerPropertiesEXT, g)(dev[g], VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, outPtr, &hp);
            uint32_t bits = mr[g].memoryTypeBits & hp.memoryTypeBits;
            if (!bits) return false;
            uint32_t mt = (bits & (1u << 5)) ? 5u : (uint32_t)__builtin_ctz(bits);
            VkImportMemoryHostPointerInfoEXT imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
            imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT; imp.pHostPointer = outPtr;
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &imp};
            mai.allocationSize = outSz; mai.memoryTypeIndex = mt;
            if (F(vkAllocateMemory, g)(dev[g], &mai, nullptr, &outMem[g]) != VK_SUCCESS) return false;
            if (F(vkBindImageMemory, g)(dev[g], outImg[g], outMem[g], 0) != VK_SUCCESS) return false;
        }
        return true;
    };

    // Create GPU0 destination VRAM image + GPU1 VRAM reference image
    VkImage vramImg[2]; VkDeviceMemory vramMem[2];
    for (int g = 0; g < 2; ++g) {
        VkImageCreateInfo imci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, &fmtList};
        imci.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
        imci.imageType = VK_IMAGE_TYPE_2D; imci.format = VK_FORMAT_B8G8R8A8_UNORM;
        imci.extent = {W, H, 1}; imci.mipLevels = 1; imci.arrayLayers = 1;
        imci.samples = VK_SAMPLE_COUNT_1_BIT; imci.tiling = VK_IMAGE_TILING_OPTIMAL;
        imci.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        VK_CHECK(F(vkCreateImage, g)(dev[g], &imci, nullptr, &vramImg[g]));
        VkMemoryRequirements mr{}; F(vkGetImageMemoryRequirements, g)(dev[g], vramImg[g], &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; mai.allocationSize = mr.size; mai.memoryTypeIndex = 0;
        VK_CHECK(F(vkAllocateMemory, g)(dev[g], &mai, nullptr, &vramMem[g]));
        VK_CHECK(F(vkBindImageMemory, g)(dev[g], vramImg[g], vramMem[g], 0));
    }

    // Build alpha-blended overdraw pipeline (using B8G8R8A8_SRGB view!) on both GPUs
    VkRenderPass rp[2]; VkPipelineLayout pl[2]; VkDescriptorSet ds[2]; VkPipeline pipe[2];
    for (int g = 0; g < 2; ++g) {
        VkExternalMemoryBufferCreateInfo ext{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
        ext.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &ext};
        bci.size = 4096; bci.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
        VkBuffer uboBuf; VK_CHECK(F(vkCreateBuffer, g)(dev[g], &bci, nullptr, &uboBuf));
        VkImportMemoryHostPointerInfoEXT imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
        imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT; imp.pHostPointer = uboHost;
        VkMemoryAllocateInfo umai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &imp}; umai.allocationSize = 4096; umai.memoryTypeIndex = 5;
        VkDeviceMemory uboMem; VK_CHECK(F(vkAllocateMemory, g)(dev[g], &umai, nullptr, &uboMem));
        VK_CHECK(F(vkBindBufferMemory, g)(dev[g], uboBuf, uboMem, 0));

        VkAttachmentDescription att{};
        att.format = VK_FORMAT_B8G8R8A8_SRGB; att.samples = VK_SAMPLE_COUNT_1_BIT;
        att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED; att.finalLayout = VK_IMAGE_LAYOUT_GENERAL;
        VkAttachmentReference ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkSubpassDescription sub{}; sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sub.colorAttachmentCount = 1; sub.pColorAttachments = &ref;
        VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
        rpci.attachmentCount = 1; rpci.pAttachments = &att; rpci.subpassCount = 1; rpci.pSubpasses = &sub;
        VK_CHECK(F(vkCreateRenderPass, g)(dev[g], &rpci, nullptr, &rp[g]));

        VkDescriptorSetLayoutBinding ub{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dslci.bindingCount = 1; dslci.pBindings = &ub;
        VkDescriptorSetLayout dsl; VK_CHECK(F(vkCreateDescriptorSetLayout, g)(dev[g], &dslci, nullptr, &dsl));
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1; plci.pSetLayouts = &dsl;
        VK_CHECK(F(vkCreatePipelineLayout, g)(dev[g], &plci, nullptr, &pl[g]));
        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = 1; dpci.poolSizeCount = 1; dpci.pPoolSizes = &dps;
        VkDescriptorPool dp; VK_CHECK(F(vkCreateDescriptorPool, g)(dev[g], &dpci, nullptr, &dp));
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = dp; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &dsl;
        VK_CHECK(F(vkAllocateDescriptorSets, g)(dev[g], &dsai, &ds[g]));
        VkDescriptorBufferInfo dbi{uboBuf, 0, sizeof(FrameUBO)};
        VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds[g], 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &dbi, nullptr};
        F(vkUpdateDescriptorSets, g)(dev[g], 1, &wds, 0, nullptr);

        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        VkShaderModule vm, fm;
        smci.codeSize = vspv.size()*4; smci.pCode = vspv.data(); VK_CHECK(F(vkCreateShaderModule, g)(dev[g], &smci, nullptr, &vm));
        smci.codeSize = fspv.size()*4; smci.pCode = fspv.data(); VK_CHECK(F(vkCreateShaderModule, g)(dev[g], &smci, nullptr, &fm));
        VkPipelineShaderStageCreateInfo st[2] = {
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main", nullptr},
        };
        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO}; ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkViewport vp{0, 0, (float)W, (float)H, 0, 1}; VkRect2D sc{{0, 0}, {W, H}};
        VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO}; rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO}; ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineColorBlendAttachmentState cba{};
        cba.blendEnable = VK_TRUE;
        cba.srcColorBlendFactor = VK_BLEND_FACTOR_CONSTANT_ALPHA;
        cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA;
        cba.colorBlendOp = VK_BLEND_OP_ADD;
        cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
        cba.alphaBlendOp = VK_BLEND_OP_ADD;
        cba.colorWriteMask = 0xF;
        VkPipelineColorBlendStateCreateInfo cbs{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        cbs.attachmentCount = 1; cbs.pAttachments = &cba;
        cbs.blendConstants[3] = 0.25f;
        VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        gpci.stageCount = 2; gpci.pStages = st; gpci.pVertexInputState = &vi; gpci.pInputAssemblyState = &ia;
        gpci.pViewportState = &vps; gpci.pRasterizationState = &rs; gpci.pMultisampleState = &ms;
        gpci.pColorBlendState = &cbs; gpci.layout = pl[g]; gpci.renderPass = rp[g];
        VK_CHECK(F(vkCreateGraphicsPipelines, g)(dev[g], VK_NULL_HANDLE, 1, &gpci, nullptr, &pipe[g]));
    }

    auto make_render_cb = [&](int g, VkImage img) {
        VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        ivci.image = img; ivci.viewType = VK_IMAGE_VIEW_TYPE_2D; ivci.format = VK_FORMAT_B8G8R8A8_SRGB;
        ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkImageView iv; F(vkCreateImageView, g)(dev[g], &ivci, nullptr, &iv);
        VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        fbci.renderPass = rp[g]; fbci.attachmentCount = 1; fbci.pAttachments = &iv;
        fbci.width = W; fbci.height = H; fbci.layers = 1;
        VkFramebuffer fb; F(vkCreateFramebuffer, g)(dev[g], &fbci, nullptr, &fb);
        VkCommandBuffer cb = alloc_cb(g);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        F(vkBeginCommandBuffer, g)(cb, &bi);
        VkClearValue cv{}; cv.color = {{0.1f, 0.2f, 0.3f, 1.0f}};
        VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        rpbi.renderPass = rp[g]; rpbi.framebuffer = fb; rpbi.renderArea = {{0, 0}, {W, H}};
        rpbi.clearValueCount = 1; rpbi.pClearValues = &cv;
        F(vkCmdBeginRenderPass, g)(cb, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
        F(vkCmdBindPipeline, g)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe[g]);
        F(vkCmdBindDescriptorSets, g)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pl[g], 0, 1, &ds[g], 0, nullptr);
        for (int p = 0; p < overdrawPasses; ++p) F(vkCmdDraw, g)(cb, 3, 1, 0, 0);
        F(vkCmdEndRenderPass, g)(cb);
        F(vkEndCommandBuffer, g)(cb);
        return cb;
    };

    auto readback0 = [&](std::vector<uint8_t>& out) {
        out.resize(RAW);
        VkBuffer b; VkDeviceMemory m;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = RAW; bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        F(vkCreateBuffer, 0)(dev[0], &bci, nullptr, &b);
        VkMemoryRequirements mr{}; F(vkGetBufferMemoryRequirements, 0)(dev[0], b, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; mai.allocationSize = mr.size; mai.memoryTypeIndex = 5;
        F(vkAllocateMemory, 0)(dev[0], &mai, nullptr, &m);
        F(vkBindBufferMemory, 0)(dev[0], b, m, 0);
        VkCommandBuffer cb = alloc_cb(0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        F(vkBeginCommandBuffer, 0)(cb, &bi);
        VkImageMemoryBarrier imb{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        imb.oldLayout = VK_IMAGE_LAYOUT_GENERAL; imb.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        imb.image = vramImg[0]; imb.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        F(vkCmdPipelineBarrier, 0)(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &imb);
        VkBufferImageCopy bic{}; bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}; bic.imageExtent = {W, H, 1};
        F(vkCmdCopyImageToBuffer, 0)(cb, vramImg[0], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, b, 1, &bic);
        imb.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL; imb.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        F(vkCmdPipelineBarrier, 0)(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 1, &imb);
        F(vkEndCommandBuffer, 0)(cb);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
        F(vkResetFences, 0)(dev[0], 1, &fence[0]); F(vkQueueSubmit, 0)(q[0], 1, &si, fence[0]);
        F(vkWaitForFences, 0)(dev[0], 1, &fence[0], VK_TRUE, UINT64_MAX);
        void* p = nullptr; F(vkMapMemory, 0)(dev[0], m, 0, RAW, 0, &p);
        memcpy(out.data(), p, RAW);
        F(vkUnmapMemory, 0)(dev[0], m);
    };

    VkCommandBuffer cbVram0 = make_render_cb(0, vramImg[0]);
    VkCommandBuffer cbVram1 = make_render_cb(1, vramImg[1]);
    auto time_cb = [&](int g, VkCommandBuffer cb) {
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
        for (int i = 0; i < 4; ++i) { F(vkResetFences, g)(dev[g], 1, &fence[g]); F(vkQueueSubmit, g)(q[g], 1, &si, fence[g]); F(vkWaitForFences, g)(dev[g], 1, &fence[g], VK_TRUE, UINT64_MAX); }
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 20; ++i) { F(vkResetFences, g)(dev[g], 1, &fence[g]); F(vkQueueSubmit, g)(q[g], 1, &si, fence[g]); F(vkWaitForFences, g)(dev[g], 1, &fence[g], VK_TRUE, UINT64_MAX); }
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 20.0;
    };

    double vram1Ms = time_cb(1, cbVram1);
    printf("  GPU1 VRAM %dx blended overdraw render:   %.2f ms\n", overdrawPasses, vram1Ms);

    for (VkImageTiling t : {VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_TILING_LINEAR}) {
        VkImage uImg[2]{}; VkDeviceMemory uMem[2]{}; void* uPtr = nullptr; size_t uSz = 0;
        if (!make_userptr_img(t, uImg, uMem, uPtr, uSz)) {
            printf("  %s userptr: UNSUPPORTED\n", t == VK_IMAGE_TILING_OPTIMAL ? "OPTIMAL" : "LINEAR ");
            continue;
        }
        VkCommandBuffer cbU1 = make_render_cb(1, uImg[1]);
        double u1Ms = time_cb(1, cbU1);

        // Tiny flush-only releaseCb1
        VkCommandBuffer cbFlush1 = alloc_cb(1);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        F(vkBeginCommandBuffer, 1)(cbFlush1, &bi);
        VkImageMemoryBarrier fb1{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        fb1.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        fb1.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        fb1.oldLayout = VK_IMAGE_LAYOUT_GENERAL; fb1.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        fb1.image = uImg[1]; fb1.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        F(vkCmdPipelineBarrier, 1)(cbFlush1, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 0, nullptr, 1, &fb1);
        F(vkEndCommandBuffer, 1)(cbFlush1);

        // GPU0 full copy AND SFR bottom-half copy!
        uint32_t splitY = H / 2;
        auto make_copy0 = [&](uint32_t y0, uint32_t h) {
            VkCommandBuffer cb = alloc_cb(0);
            F(vkBeginCommandBuffer, 0)(cb, &bi);
            VkImageMemoryBarrier b0[2] = {
                {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_TRANSFER_READ_BIT,
                 VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                 uImg[0], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
                {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                 (y0 == 0) ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                 VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, vramImg[0], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
            };
            F(vkCmdPipelineBarrier, 0)(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, b0);
            VkImageCopy ic{};
            ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            ic.srcOffset = {0, (int32_t)y0, 0}; ic.dstOffset = {0, (int32_t)y0, 0};
            ic.extent = {W, h, 1};
            F(vkCmdCopyImage, 0)(cb, uImg[0], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, vramImg[0], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ic);
            b0[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL; b0[0].newLayout = VK_IMAGE_LAYOUT_GENERAL;
            b0[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; b0[1].newLayout = VK_IMAGE_LAYOUT_GENERAL;
            F(vkCmdPipelineBarrier, 0)(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 2, b0);
            F(vkEndCommandBuffer, 0)(cb);
            return cb;
        };
        VkCommandBuffer cbCopyFull = make_copy0(0, H);
        VkCommandBuffer cbCopyHalf = make_copy0(splitY, H - splitY);
        double flushMs = time_cb(1, cbFlush1);
        double fullMs = time_cb(0, cbCopyFull);
        double halfMs = time_cb(0, cbCopyHalf);

        // Verify 10 dynamic changing frames bit-exact (full AFR AND SFR split)!
        int mismatchesFull = 0, mismatchesSfr = 0;
        for (uint32_t f = 1; f <= 10; ++f) {
            ubo->time = 0.5f * f;
            ubo->frameIndex = f;
            // Reference on GPU0
            VkSubmitInfo s0{VK_STRUCTURE_TYPE_SUBMIT_INFO}; s0.commandBufferCount = 1; s0.pCommandBuffers = &cbVram0;
            F(vkResetFences, 0)(dev[0], 1, &fence[0]); F(vkQueueSubmit, 0)(q[0], 1, &s0, fence[0]);
            F(vkWaitForFences, 0)(dev[0], 1, &fence[0], VK_TRUE, UINT64_MAX);
            std::vector<uint8_t> ref; readback0(ref);

            // GPU1 direct render + flush -> SYNC_FD -> GPU0 full copy
            VkCommandBuffer g1c[2] = {cbU1, cbFlush1};
            VkSubmitInfo s1{VK_STRUCTURE_TYPE_SUBMIT_INFO}; s1.commandBufferCount = 2; s1.pCommandBuffers = g1c;
            s1.signalSemaphoreCount = 1; s1.pSignalSemaphores = &sem1;
            F(vkQueueSubmit, 1)(q[1], 1, &s1, VK_NULL_HANDLE);
            VkSemaphoreGetFdInfoKHR gf{VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR};
            gf.semaphore = sem1; gf.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
            int sfd = -1; F(vkGetSemaphoreFdKHR, 1)(dev[1], &gf, &sfd);
            VkImportSemaphoreFdInfoKHR imp{VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR};
            imp.semaphore = sem0; imp.flags = VK_SEMAPHORE_IMPORT_TEMPORARY_BIT;
            imp.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT; imp.fd = sfd;
            F(vkImportSemaphoreFdKHR, 0)(dev[0], &imp);
            VkPipelineStageFlags ws = VK_PIPELINE_STAGE_TRANSFER_BIT;
            VkSubmitInfo sc{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            sc.waitSemaphoreCount = 1; sc.pWaitSemaphores = &sem0; sc.pWaitDstStageMask = &ws;
            sc.commandBufferCount = 1; sc.pCommandBuffers = &cbCopyFull;
            F(vkResetFences, 0)(dev[0], 1, &fence[0]); F(vkQueueSubmit, 0)(q[0], 1, &sc, fence[0]);
            F(vkWaitForFences, 0)(dev[0], 1, &fence[0], VK_TRUE, UINT64_MAX);
            std::vector<uint8_t> gotFull; readback0(gotFull);
            if (memcmp(ref.data(), gotFull.data(), RAW) != 0) mismatchesFull++;

            // SFR half-copy test (GPU0 already has ref in top half; copy bottom half from uImg[0])
            F(vkResetFences, 0)(dev[0], 1, &fence[0]);
            VkSubmitInfo sh{VK_STRUCTURE_TYPE_SUBMIT_INFO}; sh.commandBufferCount = 1; sh.pCommandBuffers = &cbCopyHalf;
            F(vkQueueSubmit, 0)(q[0], 1, &sh, fence[0]);
            F(vkWaitForFences, 0)(dev[0], 1, &fence[0], VK_TRUE, UINT64_MAX);
            std::vector<uint8_t> gotSfr; readback0(gotSfr);
            if (memcmp(ref.data(), gotSfr.data(), RAW) != 0) mismatchesSfr++;
        }

        printf("  %s userptr (%6.2f MB): render=%5.2fms (vs VRAM %5.2fms) | flush=%.2fms | copyFull=%4.2fms | copyHalf=%4.2fms | mismatch(full=%d, sfr=%d)\n",
               t == VK_IMAGE_TILING_OPTIMAL ? "OPTIMAL" : "LINEAR ",
               uSz / (1024.0 * 1024.0), u1Ms, vram1Ms, flushMs, fullMs, halfMs, mismatchesFull, mismatchesSfr);
    }
    return 0;
}

int main() {
    void* lib = dlopen("/usr/lib/libvulkan_radeon.so", RTLD_NOW | RTLD_LOCAL);
    auto pGipa = (PFN_vkGetInstanceProcAddr)dlsym(lib, "vk_icdGetInstanceProcAddr");
    auto pCreateInst = (PFN_vkCreateInstance)pGipa(VK_NULL_HANDLE, "vkCreateInstance");
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO}; app.apiVersion = VK_API_VERSION_1_3;
    const char* iexts[] = { VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME, VK_KHR_EXTERNAL_MEMORY_CAPABILITIES_EXTENSION_NAME, VK_KHR_EXTERNAL_SEMAPHORE_CAPABILITIES_EXTENSION_NAME };
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app; ici.enabledExtensionCount = 3; ici.ppEnabledExtensionNames = iexts;
    VkInstance inst; VK_CHECK(pCreateInst(&ici, nullptr, &inst));
    auto pEnumPD = (PFN_vkEnumeratePhysicalDevices)pGipa(inst, "vkEnumeratePhysicalDevices");
    auto pGetPDProps2 = (PFN_vkGetPhysicalDeviceProperties2)pGipa(inst, "vkGetPhysicalDeviceProperties2");
    auto pCreateDev = (PFN_vkCreateDevice)pGipa(inst, "vkCreateDevice");
    auto pGdpa = (PFN_vkGetDeviceProcAddr)pGipa(inst, "vkGetDeviceProcAddr");
    uint32_t cnt = 4; VkPhysicalDevice rawPds[4]; VK_CHECK(pEnumPD(inst, &cnt, rawPds));
    VkPhysicalDevice pds[2] = {rawPds[0], rawPds[1]};
    for (uint32_t i = 0; i < cnt; ++i) {
        VkPhysicalDevicePCIBusInfoPropertiesEXT pci{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT};
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &pci};
        pGetPDProps2(rawPds[i], &p2);
        if (pci.pciBus == 6) pds[0] = rawPds[i]; else if (pci.pciBus == 2) pds[1] = rawPds[i];
    }
    const char* dexts[] = { VK_KHR_EXTERNAL_MEMORY_EXTENSION_NAME, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME, VK_KHR_EXTERNAL_SEMAPHORE_EXTENSION_NAME, VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME };
    float prio = 1.0f; VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci; dci.enabledExtensionCount = 4; dci.ppEnabledExtensionNames = dexts;
    VkDevice dev[2]; VkQueue q[2];
    for (int g = 0; g < 2; ++g) { VK_CHECK(pCreateDev(pds[g], &dci, nullptr, &dev[g])); ((PFN_vkGetDeviceQueue)pGdpa(dev[g], "vkGetDeviceQueue"))(dev[g], 0, 0, &q[g]); }

    auto vspv = read_spv("build/shader.vert.spv");
    auto fspv = read_spv("build/shader.frag.spv");

    test_resolution(dev, q, pGdpa, vspv, fspv, 586, 1030, 1);
    test_resolution(dev, q, pGdpa, vspv, fspv, 1366, 768, 4);
    test_resolution(dev, q, pGdpa, vspv, fspv, 1920, 1080, 1);
    test_resolution(dev, q, pGdpa, vspv, fspv, 1920, 1080, 10);
    test_resolution(dev, q, pGdpa, vspv, fspv, 2560, 1440, 1);
    return 0;
}
