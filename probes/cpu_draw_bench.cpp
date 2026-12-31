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
        fprintf(stderr, "[cpu-draw-bench] VK_CHECK fail line %d: %s -> %d\n", __LINE__, #expr, (int)_r); \
        return 1; \
    } \
} while(0)

struct FrameUBO { float time; float aspect; uint32_t iters; uint32_t frameIndex; };

static std::vector<uint32_t> read_spv(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { fprintf(stderr, "Failed to open %s\n", path); exit(1); }
    size_t sz = (size_t)f.tellg(); f.seekg(0);
    std::vector<uint32_t> d((sz + 3) / 4); f.read((char*)d.data(), sz); return d;
}

static uint32_t find_mem(const VkPhysicalDeviceMemoryProperties& mp, uint32_t bits, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & req) == req) return i;
    return UINT32_MAX;
}

// Benchmarks CPU command-buffer recording overhead with 4,000 draw calls/frame
// (bind pipeline + bind descriptor set + set viewport + set scissor + push/draw)
// to measure the real-world Unity / DXVK CPU gain of Single-GPU AFR Recording + Lazy uploadCb!
int main(int argc, char** argv) {
    uint32_t drawsPerFrame = 4000;
    uint32_t frames = 200;
    uint32_t warmup = 30;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--draws") == 0 && i + 1 < argc) drawsPerFrame = atoi(argv[++i]);
        else if (strcmp(argv[i], "--frames") == 0 && i + 1 < argc) frames = atoi(argv[++i]);
        else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) warmup = atoi(argv[++i]);
    }

    int scrIdx = 0;
    xcb_connection_t* conn = xcb_connect(nullptr, &scrIdx);
    const xcb_setup_t* setup = xcb_get_setup(conn);
    xcb_screen_iterator_t sit = xcb_setup_roots_iterator(setup);
    for (int i = 0; i < scrIdx; ++i) xcb_screen_next(&sit);
    xcb_screen_t* screen = sit.data;
    xcb_window_t win = xcb_generate_id(conn);
    uint32_t vals[2] = {screen->black_pixel, XCB_EVENT_MASK_STRUCTURE_NOTIFY};
    xcb_create_window(conn, XCB_COPY_FROM_PARENT, win, screen->root, 0, 0, 640, 360, 0,
                      XCB_WINDOW_CLASS_INPUT_OUTPUT, screen->root_visual, XCB_CW_BACK_PIXEL | XCB_CW_EVENT_MASK, vals);
    xcb_map_window(conn, win); xcb_flush(conn);

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "cpu-draw-bench"; app.apiVersion = VK_API_VERSION_1_2;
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
    uint32_t W = caps.currentExtent.width != UINT32_MAX ? caps.currentExtent.width : 640;
    uint32_t H = caps.currentExtent.height != UINT32_MAX ? caps.currentExtent.height : 360;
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
    att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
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

    // UBO + DescriptorSet + Pipeline with dynamic viewport & scissor
    VkBuffer uboBuf; VkDeviceMemory uboMem;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = sizeof(FrameUBO); bci.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    VK_CHECK(vkCreateBuffer(dev, &bci, nullptr, &uboBuf));
    VkMemoryRequirements mr{}; vkGetBufferMemoryRequirements(dev, uboBuf, &mr);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = find_mem(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &uboMem));
    VK_CHECK(vkBindBufferMemory(dev, uboBuf, uboMem, 0));
    FrameUBO* uboPtr = nullptr; VK_CHECK(vkMapMemory(dev, uboMem, 0, sizeof(FrameUBO), 0, (void**)&uboPtr));
    *uboPtr = {1.0f, (float)W / (float)H, 1, 0};

    VkDescriptorSetLayoutBinding b{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount = 1; dslci.pBindings = &b;
    VkDescriptorSetLayout dsl; VK_CHECK(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl));
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1; plci.pSetLayouts = &dsl;
    VkPipelineLayout pl; VK_CHECK(vkCreatePipelineLayout(dev, &plci, nullptr, &pl));
    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 1; dpci.poolSizeCount = 1; dpci.pPoolSizes = &dps;
    VkDescriptorPool dp; VK_CHECK(vkCreateDescriptorPool(dev, &dpci, nullptr, &dp));
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = dp; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &dsl;
    VkDescriptorSet ds; VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &ds));
    VkDescriptorBufferInfo dbi{uboBuf, 0, sizeof(FrameUBO)};
    VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &dbi, nullptr};
    vkUpdateDescriptorSets(dev, 1, &wds, 0, nullptr);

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
    VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO}; vps.viewportCount = 1; vps.scissorCount = 1;
    VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dyci{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, 2, dyn};
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO}; rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO}; ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineColorBlendAttachmentState cba{}; cba.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cbs{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
    VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    gpci.stageCount = 2; gpci.pStages = st; gpci.pVertexInputState = &vi; gpci.pInputAssemblyState = &ia;
    gpci.pViewportState = &vps; gpci.pDynamicState = &dyci; gpci.pRasterizationState = &rs; gpci.pMultisampleState = &ms;
    gpci.pColorBlendState = &cbs; gpci.layout = pl; gpci.renderPass = rp;
    VkPipeline pipe; VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &pipe));

    const uint32_t LAG = 2;
    VkCommandPool pool;
    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VK_CHECK(vkCreateCommandPool(dev, &cpci, nullptr, &pool));
    VkCommandBuffer cbsArr[LAG];
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = pool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = LAG;
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, cbsArr));
    VkSemaphore acqSem[LAG], renSem[LAG]; VkFence fen[LAG];
    VkSemaphoreCreateInfo semci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, VK_FENCE_CREATE_SIGNALED_BIT};
    for (uint32_t i = 0; i < LAG; ++i) {
        VK_CHECK(vkCreateSemaphore(dev, &semci, nullptr, &acqSem[i]));
        VK_CHECK(vkCreateSemaphore(dev, &semci, nullptr, &renSem[i]));
        VK_CHECK(vkCreateFence(dev, &fci, nullptr, &fen[i]));
    }

    double sumRecordUs = 0.0;
    auto benchStart = std::chrono::steady_clock::now();

    for (uint32_t f = 0; f < warmup + frames; ++f) {
        if (f == warmup) {
            sumRecordUs = 0.0;
            benchStart = std::chrono::steady_clock::now();
        }
        uint32_t fi = f % LAG;
        VK_CHECK(vkWaitForFences(dev, 1, &fen[fi], VK_TRUE, UINT64_MAX));
        VK_CHECK(vkResetFences(dev, 1, &fen[fi]));
        uint32_t imgIdx = 0;
        VK_CHECK(vkAcquireNextImageKHR(dev, sc, UINT64_MAX, acqSem[fi], VK_NULL_HANDLE, &imgIdx));

        auto rec0 = std::chrono::steady_clock::now();
        VK_CHECK(vkResetCommandBuffer(cbsArr[fi], 0));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(cbsArr[fi], &bi));
        VkClearValue cv{}; cv.color = {{0.05f, 0.05f, 0.1f, 1.0f}};
        VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        rpbi.renderPass = rp; rpbi.framebuffer = fbs[imgIdx]; rpbi.renderArea = {{0, 0}, {W, H}};
        rpbi.clearValueCount = 1; rpbi.pClearValues = &cv;
        vkCmdBeginRenderPass(cbsArr[fi], &rpbi, VK_SUBPASS_CONTENTS_INLINE);

        // Draw 4,000 tiny 2x2-scissored draws so CPU command-buffer recording dominates!
        VkViewport vp{0, 0, (float)W, (float)H, 0, 1};
        for (uint32_t d = 0; d < drawsPerFrame; ++d) {
            VkRect2D scRect{{(int32_t)(d % (W - 4)), (int32_t)((d / 64) % (H - 4))}, {2, 2}};
            vkCmdBindPipeline(cbsArr[fi], VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            vkCmdBindDescriptorSets(cbsArr[fi], VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &ds, 0, nullptr);
            vkCmdSetViewport(cbsArr[fi], 0, 1, &vp);
            vkCmdSetScissor(cbsArr[fi], 0, 1, &scRect);
            vkCmdDraw(cbsArr[fi], 3, 1, 0, 0);
        }
        vkCmdEndRenderPass(cbsArr[fi]);
        VK_CHECK(vkEndCommandBuffer(cbsArr[fi]));
        double recUs = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - rec0).count();
        if (f >= warmup) sumRecordUs += recUs;

        VkPipelineStageFlags ws = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.waitSemaphoreCount = 1; si.pWaitSemaphores = &acqSem[fi]; si.pWaitDstStageMask = &ws;
        si.commandBufferCount = 1; si.pCommandBuffers = &cbsArr[fi];
        si.signalSemaphoreCount = 1; si.pSignalSemaphores = &renSem[fi];
        VK_CHECK(vkQueueSubmit(q, 1, &si, fen[fi]));

        VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
        pi.waitSemaphoreCount = 1; pi.pWaitSemaphores = &renSem[fi];
        pi.swapchainCount = 1; pi.pSwapchains = &sc; pi.pImageIndices = &imgIdx;
        VK_CHECK(vkQueuePresentKHR(q, &pi));
    }
    vkDeviceWaitIdle(dev);
    double totalSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - benchStart).count();
    printf("[cpu-draw-bench] %s | %u draws/frame | CPU record=%.2f ms/frame | Total=%.1f FPS (%.2f ms/frame)\n",
           props.deviceName, drawsPerFrame, (sumRecordUs / frames) / 1000.0, frames / totalSec, 1000.0 * totalSec / frames);
    return 0;
}
