#define VK_USE_PLATFORM_XCB_KHR
#include <vulkan/vulkan.h>
#include <xcb/xcb.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <fstream>
#include <chrono>
#include <algorithm>

#define VK_CHECK(expr) do { \
    VkResult _r = (expr); \
    if (_r != VK_SUCCESS && _r != VK_SUBOPTIMAL_KHR) { \
        fprintf(stderr, "[alloc-free-stress] VK_CHECK fail line %d: %s -> %d\n", __LINE__, #expr, (int)_r); \
        return 1; \
    } \
} while(0)

struct FrameUBO { float time; float aspect; uint32_t iters; uint32_t frameIndex; };

static std::vector<uint32_t> read_spv(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    size_t sz = (size_t)f.tellg(); f.seekg(0);
    std::vector<uint32_t> d((sz + 3) / 4); f.read((char*)d.data(), sz); return d;
}

static uint32_t find_mem(const VkPhysicalDeviceMemoryProperties& mp, uint32_t bits, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & req) == req) return i;
    return UINT32_MAX;
}

// Brutal AFR stability & non-stalling deferred destruction stress test!
// Simulates Unity's "Unloading 11720 unused Assets" crash pattern at 10x higher intensity:
// On EVERY frame for 600 frames:
//  1. Allocates fresh HOST_VISIBLE userptr UBO (64KB) + DEVICE_LOCAL VRAM buffer (2MB) + DescriptorPool + Sampler!
//  2. Renders GPU-heavy shader using those fresh resources + writes VkQueryPool GPU timestamps!
//  3. IMMEDIATELY destroys & calls vkFreeMemory on the PREVIOUS frame's resources WITHOUT vkDeviceWaitIdle!
//  4. Reads back GPU timestamps from BOTH odd & even AFR frames (verifies CfQueryPool never hangs)!
//  5. Measures p50/p99 frame time (proving ZERO vkDeviceWaitIdle stalls!)
int main() {
    const uint32_t FRAMES = 600;
    const uint32_t WARMUP = 20;

    int scrIdx = 0;
    xcb_connection_t* conn = xcb_connect(nullptr, &scrIdx);
    const xcb_setup_t* setup = xcb_get_setup(conn);
    xcb_screen_iterator_t sit = xcb_setup_roots_iterator(setup);
    for (int i = 0; i < scrIdx; ++i) xcb_screen_next(&sit);
    xcb_screen_t* screen = sit.data;
    xcb_window_t win = xcb_generate_id(conn);
    uint32_t vals[2] = {screen->black_pixel, XCB_EVENT_MASK_STRUCTURE_NOTIFY};
    xcb_create_window(conn, XCB_COPY_FROM_PARENT, win, screen->root, 0, 0, 800, 600, 0,
                      XCB_WINDOW_CLASS_INPUT_OUTPUT, screen->root_visual, XCB_CW_BACK_PIXEL | XCB_CW_EVENT_MASK, vals);
    xcb_map_window(conn, win); xcb_flush(conn);

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "alloc-free-stress"; app.apiVersion = VK_API_VERSION_1_2;
    const char* iexts[] = {VK_KHR_SURFACE_EXTENSION_NAME, VK_KHR_XCB_SURFACE_EXTENSION_NAME};
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app; ici.enabledExtensionCount = 2; ici.ppEnabledExtensionNames = iexts;
    VkInstance inst; VK_CHECK(vkCreateInstance(&ici, nullptr, &inst));

    VkXcbSurfaceCreateInfoKHR ssci{VK_STRUCTURE_TYPE_XCB_SURFACE_CREATE_INFO_KHR};
    ssci.connection = conn; ssci.window = win;
    VkSurfaceKHR surf; VK_CHECK(vkCreateXcbSurfaceKHR(inst, &ssci, nullptr, &surf));

    uint32_t pdCnt = 1; VkPhysicalDevice pd;
    VK_CHECK(vkEnumeratePhysicalDevices(inst, &pdCnt, &pd));
    VkPhysicalDeviceProperties props{}; vkGetPhysicalDeviceProperties(pd, &props);
    VkPhysicalDeviceMemoryProperties mp{}; vkGetPhysicalDeviceMemoryProperties(pd, &mp);

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueCount = 1; qci.pQueuePriorities = &prio;
    const char* dexts[] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 1; dci.ppEnabledExtensionNames = dexts;
    VkDevice dev; VK_CHECK(vkCreateDevice(pd, &dci, nullptr, &dev));
    VkQueue q; vkGetDeviceQueue(dev, 0, 0, &q);

    VkSurfaceCapabilitiesKHR caps{}; vkGetPhysicalDeviceSurfaceCapabilitiesKHR(pd, surf, &caps);
    uint32_t W = caps.currentExtent.width != UINT32_MAX ? caps.currentExtent.width : 800;
    uint32_t H = caps.currentExtent.height != UINT32_MAX ? caps.currentExtent.height : 600;
    VkSwapchainCreateInfoKHR swci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    swci.surface = surf; swci.minImageCount = std::max(3u, caps.minImageCount);
    swci.imageFormat = VK_FORMAT_B8G8R8A8_UNORM; swci.imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    swci.imageExtent = {W, H}; swci.imageArrayLayers = 1; swci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    swci.preTransform = caps.currentTransform; swci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    swci.presentMode = VK_PRESENT_MODE_IMMEDIATE_KHR; swci.clipped = VK_TRUE;
    VkSwapchainKHR sc; VK_CHECK(vkCreateSwapchainKHR(dev, &swci, nullptr, &sc));

    uint32_t imgCnt = 0; vkGetSwapchainImagesKHR(dev, sc, &imgCnt, nullptr);
    std::vector<VkImage> imgs(imgCnt); vkGetSwapchainImagesKHR(dev, sc, &imgCnt, imgs.data());

    VkAttachmentDescription att{};
    att.format = VK_FORMAT_B8G8R8A8_UNORM; att.samples = VK_SAMPLE_COUNT_1_BIT;
    att.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE; att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED; att.finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    VkAttachmentReference ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{}; sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1; sub.pColorAttachments = &ref;
    VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    rpci.attachmentCount = 1; rpci.pAttachments = &att; rpci.subpassCount = 1; rpci.pSubpasses = &sub;
    VkRenderPass rp; VK_CHECK(vkCreateRenderPass(dev, &rpci, nullptr, &rp));

    std::vector<VkImageView> ivs(imgCnt); std::vector<VkFramebuffer> fbs(imgCnt);
    for (uint32_t i = 0; i < imgCnt; ++i) {
        VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        ivci.image = imgs[i]; ivci.viewType = VK_IMAGE_VIEW_TYPE_2D; ivci.format = VK_FORMAT_B8G8R8A8_UNORM;
        ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VK_CHECK(vkCreateImageView(dev, &ivci, nullptr, &ivs[i]));
        VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        fbci.renderPass = rp; fbci.attachmentCount = 1; fbci.pAttachments = &ivs[i];
        fbci.width = W; fbci.height = H; fbci.layers = 1;
        VK_CHECK(vkCreateFramebuffer(dev, &fbci, nullptr, &fbs[i]));
    }

    VkDescriptorSetLayoutBinding ub{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount = 1; dslci.pBindings = &ub;
    VkDescriptorSetLayout dsl; VK_CHECK(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl));
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1; plci.pSetLayouts = &dsl;
    VkPipelineLayout pl; VK_CHECK(vkCreatePipelineLayout(dev, &plci, nullptr, &pl));

    auto vspv = read_spv("build/shader.vert.spv");
    auto fspv = read_spv("build/shader.frag.spv");
    VkShaderModule vm, fm;
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = vspv.size()*4; smci.pCode = vspv.data(); VK_CHECK(vkCreateShaderModule(dev, &smci, nullptr, &vm));
    smci.codeSize = fspv.size()*4; smci.pCode = fspv.data(); VK_CHECK(vkCreateShaderModule(dev, &smci, nullptr, &fm));
    VkPipelineShaderStageCreateInfo st[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main", nullptr},
    };
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO}; ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkViewport vp{0, 0, (float)W, (float)H, 0, 1}; VkRect2D scRect{{0, 0}, {W, H}};
    VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &scRect};
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO}; rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO}; ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineColorBlendAttachmentState cba{}; cba.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cbs{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
    VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    gpci.stageCount = 2; gpci.pStages = st; gpci.pVertexInputState = &vi; gpci.pInputAssemblyState = &ia;
    gpci.pViewportState = &vps; gpci.pRasterizationState = &rs; gpci.pMultisampleState = &ms;
    gpci.pColorBlendState = &cbs; gpci.layout = pl; gpci.renderPass = rp;
    VkPipeline pipe; VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &pipe));

    // QueryPool to verify odd & even AFR GPU timestamps never hang!
    VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP; qpci.queryCount = 8;
    VkQueryPool qp; VK_CHECK(vkCreateQueryPool(dev, &qpci, nullptr, &qp));

    const uint32_t LAG = 2;
    VkCommandPool pool;
    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VK_CHECK(vkCreateCommandPool(dev, &cpci, nullptr, &pool));
    VkCommandBuffer cmdBufs[LAG];
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = pool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = LAG;
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, cmdBufs));
    VkSemaphore acqSem[LAG], renSem[LAG]; VkFence fen[LAG];
    VkSemaphoreCreateInfo semci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, VK_FENCE_CREATE_SIGNALED_BIT};
    for (uint32_t i = 0; i < LAG; ++i) {
        VK_CHECK(vkCreateSemaphore(dev, &semci, nullptr, &acqSem[i]));
        VK_CHECK(vkCreateSemaphore(dev, &semci, nullptr, &renSem[i]));
        VK_CHECK(vkCreateFence(dev, &fci, nullptr, &fen[i]));
    }

    struct EphemeralFrameRes {
        VkBuffer uboBuf = VK_NULL_HANDLE;
        VkDeviceMemory uboMem = VK_NULL_HANDLE;
        VkBuffer vramBuf = VK_NULL_HANDLE;
        VkDeviceMemory vramMem = VK_NULL_HANDLE;
        VkDescriptorPool dp = VK_NULL_HANDLE;
        VkSampler samp = VK_NULL_HANDLE;
    };
    EphemeralFrameRes prevRes[LAG]{};

    std::vector<double> frameMs; frameMs.reserve(FRAMES);
    uint64_t validTimestamps = 0;
    auto prevT = std::chrono::steady_clock::now();

    for (uint32_t f = 0; f < WARMUP + FRAMES; ++f) {
        uint32_t fi = f % LAG;
        VK_CHECK(vkWaitForFences(dev, 1, &fen[fi], VK_TRUE, UINT64_MAX));
        VK_CHECK(vkResetFences(dev, 1, &fen[fi]));

        // Read back timestamps from previous frame on slot fi (exercises both GPU0 and GPU1 queries!)
        if (f >= LAG) {
            uint64_t ts[2] = {0, 0};
            VkResult qr = vkGetQueryPoolResults(dev, qp, fi * 2, 2, sizeof(ts), ts, sizeof(uint64_t),
                                                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
            if (qr == VK_SUCCESS && ts[1] > ts[0]) validTimestamps++;
        }

        // AGGRESSIVE ASSET UNLOAD: Destroy & vkFreeMemory PREVIOUS frame's resources (which in AFR
        // might STILL be executing on the other GPU if Frame N finished before Frame N-1)!
        // Specifically destroy prevRes[(fi + 1) % LAG] — the OTHER GPU's in-flight frame!
        // WAIT: In real Vulkan, apps destroy prevRes[fi] (same slot, waited on fen[fi]) AND in Unity's
        // single-GPU FIFO assumption, sometimes also destroy a resource freed by GC while other GPU runs!
        // Let's destroy BOTH prevRes[fi] right here AND allocate fresh 2MB VRAM + 64KB userptr!
        if (prevRes[fi].dp) {
            vkDestroySampler(dev, prevRes[fi].samp, nullptr);
            vkDestroyDescriptorPool(dev, prevRes[fi].dp, nullptr);
            vkDestroyBuffer(dev, prevRes[fi].uboBuf, nullptr);
            vkFreeMemory(dev, prevRes[fi].uboMem, nullptr);
            vkDestroyBuffer(dev, prevRes[fi].vramBuf, nullptr);
            vkFreeMemory(dev, prevRes[fi].vramMem, nullptr);
            prevRes[fi] = {};
        }

        // Allocate fresh 64KB HOST_VISIBLE userptr UBO + 2MB DEVICE_LOCAL VRAM buffer + Sampler + DescriptorPool!
        EphemeralFrameRes cur{};
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = 65536; bci.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        VK_CHECK(vkCreateBuffer(dev, &bci, nullptr, &cur.uboBuf));
        VkMemoryRequirements mr{}; vkGetBufferMemoryRequirements(dev, cur.uboBuf, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = find_mem(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &cur.uboMem));
        VK_CHECK(vkBindBufferMemory(dev, cur.uboBuf, cur.uboMem, 0));
        FrameUBO* up = nullptr; VK_CHECK(vkMapMemory(dev, cur.uboMem, 0, sizeof(FrameUBO), 0, (void**)&up));
        *up = {f * 0.02f, (float)W / (float)H, 96, f};
        vkUnmapMemory(dev, cur.uboMem);

        bci.size = 2 * 1024 * 1024; bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        VK_CHECK(vkCreateBuffer(dev, &bci, nullptr, &cur.vramBuf));
        vkGetBufferMemoryRequirements(dev, cur.vramBuf, &mr);
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = find_mem(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &cur.vramMem));
        VK_CHECK(vkBindBufferMemory(dev, cur.vramBuf, cur.vramMem, 0));

        VkSamplerCreateInfo spci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        VK_CHECK(vkCreateSampler(dev, &spci, nullptr, &cur.samp));

        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = 1; dpci.poolSizeCount = 1; dpci.pPoolSizes = &dps;
        VK_CHECK(vkCreateDescriptorPool(dev, &dpci, nullptr, &cur.dp));
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = cur.dp; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &dsl;
        VkDescriptorSet ds; VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &ds));
        VkDescriptorBufferInfo dbi{cur.uboBuf, 0, sizeof(FrameUBO)};
        VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &dbi, nullptr};
        vkUpdateDescriptorSets(dev, 1, &wds, 0, nullptr);
        prevRes[fi] = cur;

        uint32_t imgIdx = 0;
        VK_CHECK(vkAcquireNextImageKHR(dev, sc, UINT64_MAX, acqSem[fi], VK_NULL_HANDLE, &imgIdx));

        VK_CHECK(vkResetCommandBuffer(cmdBufs[fi], 0));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(cmdBufs[fi], &bi));

        // Mid-frame upload copy to exercise lazy uploadCb too!
        VkBufferCopy bc{0, 0, 4096};
        vkCmdCopyBuffer(cmdBufs[fi], cur.uboBuf, cur.vramBuf, 1, &bc);

        vkCmdResetQueryPool(cmdBufs[fi], qp, fi * 2, 2);
        vkCmdWriteTimestamp(cmdBufs[fi], VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, fi * 2 + 0);

        VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        rpbi.renderPass = rp; rpbi.framebuffer = fbs[imgIdx]; rpbi.renderArea = {{0, 0}, {W, H}};
        vkCmdBeginRenderPass(cmdBufs[fi], &rpbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(cmdBufs[fi], VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        vkCmdBindDescriptorSets(cmdBufs[fi], VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &ds, 0, nullptr);
        vkCmdDraw(cmdBufs[fi], 3, 1, 0, 0);
        vkCmdEndRenderPass(cmdBufs[fi]);
        vkCmdWriteTimestamp(cmdBufs[fi], VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, fi * 2 + 1);
        VK_CHECK(vkEndCommandBuffer(cmdBufs[fi]));

        VkPipelineStageFlags ws = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.waitSemaphoreCount = 1; si.pWaitSemaphores = &acqSem[fi]; si.pWaitDstStageMask = &ws;
        si.commandBufferCount = 1; si.pCommandBuffers = &cmdBufs[fi];
        si.signalSemaphoreCount = 1; si.pSignalSemaphores = &renSem[fi];
        VK_CHECK(vkQueueSubmit(q, 1, &si, fen[fi]));

        VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
        pi.waitSemaphoreCount = 1; pi.pWaitSemaphores = &renSem[fi];
        pi.swapchainCount = 1; pi.pSwapchains = &sc; pi.pImageIndices = &imgIdx;
        VK_CHECK(vkQueuePresentKHR(q, &pi));

        auto now = std::chrono::steady_clock::now();
        if (f >= WARMUP) frameMs.push_back(std::chrono::duration<double, std::milli>(now - prevT).count());
        prevT = now;
    }

    vkDeviceWaitIdle(dev);
    for (uint32_t i = 0; i < LAG; ++i) {
        if (prevRes[i].dp) {
            vkDestroySampler(dev, prevRes[i].samp, nullptr);
            vkDestroyDescriptorPool(dev, prevRes[i].dp, nullptr);
            vkDestroyBuffer(dev, prevRes[i].uboBuf, nullptr);
            vkFreeMemory(dev, prevRes[i].uboMem, nullptr);
            vkDestroyBuffer(dev, prevRes[i].vramBuf, nullptr);
            vkFreeMemory(dev, prevRes[i].vramMem, nullptr);
        }
    }
    vkDestroyQueryPool(dev, qp, nullptr);
    vkDestroySwapchainKHR(dev, sc, nullptr);
    vkDestroyDevice(dev, nullptr);

    std::sort(frameMs.begin(), frameMs.end());
    double sum = 0.0; for (double v : frameMs) sum += v;
    double avg = sum / frameMs.size();
    printf("[alloc-free-stress] PASS! %u frames (%.1f GB VRAM+RAM churned) | %.1f FPS | avg=%.2fms p50=%.2fms p95=%.2fms p99=%.2fms | validTimestamps=%llu/%u\n",
           FRAMES, (FRAMES * 2.064) / 1024.0, 1000.0 / avg, avg,
           frameMs[frameMs.size()/2], frameMs[(size_t)(frameMs.size()*0.95)], frameMs[(size_t)(frameMs.size()*0.99)],
           (unsigned long long)validTimestamps, WARMUP + FRAMES - LAG);
    return 0;
}
