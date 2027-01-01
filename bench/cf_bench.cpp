#define VK_USE_PLATFORM_XCB_KHR
#include <vulkan/vulkan.h>
#include <xcb/xcb.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <fstream>
#include <chrono>
#include <algorithm>

#define VK_CHECK(expr) do { \
    VkResult _r = (expr); \
    if (_r != VK_SUCCESS && _r != VK_SUBOPTIMAL_KHR) { \
        fprintf(stderr, "[cf-bench] VK_CHECK failed at line %d: %s -> %d\n", __LINE__, #expr, (int)_r); \
        return 1; \
    } \
} while(0)

struct FrameUBO {
    float time;
    float aspect;
    uint32_t iters;
    uint32_t frameIndex;
};

static int bench_parse_int(const char* s) {
    if (!s) return 0;
    while (*s == ' ' || *s == '\t') ++s;
    bool neg = false;
    if (*s == '-' || *s == '+') { neg = (*s == '-'); ++s; }
    int acc = 0;
    while (*s >= '0' && *s <= '9') { acc = acc * 10 + (*s - '0'); ++s; }
    return neg ? -acc : acc;
}

static std::string resolve_spv_dir(const char* explicitDir) {
    auto has_shaders = [](const std::string& d) -> bool {
        if (d.empty()) return false;
        std::string v = d + "/shader.vert.spv";
        std::string f = d + "/shader.frag.spv";
        return access(v.c_str(), R_OK) == 0 && access(f.c_str(), R_OK) == 0;
    };
    if (explicitDir && *explicitDir && has_shaders(explicitDir)) return explicitDir;
    if (const char* envDir = std::getenv("CF_BENCH_SPV_DIR")) {
        if (*envDir && has_shaders(envDir)) return envDir;
    }
    char exePath[1024] = {};
    ssize_t n = readlink("/proc/self/exe", exePath, sizeof(exePath) - 1);
    if (n > 0) {
        exePath[n] = '\0';
        std::string exeDir(exePath);
        size_t sl = exeDir.find_last_of('/');
        if (sl != std::string::npos) {
            exeDir.resize(sl);
            const std::string rels[] = {
                exeDir,
                exeDir + "/../share/d500-crossfire",
                exeDir + "/../share",
                exeDir + "/../lib",
            };
            for (const auto& cand : rels) {
                if (has_shaders(cand)) return cand;
            }
        }
    }
    if (has_shaders("build")) return "build";
#ifdef CF_BENCH_SPV_DIR
    if (has_shaders(CF_BENCH_SPV_DIR)) return CF_BENCH_SPV_DIR;
    return CF_BENCH_SPV_DIR;
#else
    return "build";
#endif
}

static std::vector<uint32_t> read_spv(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { fprintf(stderr, "Failed to open %s\n", path); std::exit(1); }
    size_t sz = (size_t)f.tellg();
    f.seekg(0);
    std::vector<uint32_t> data((sz + 3) / 4);
    f.read(reinterpret_cast<char*>(data.data()), sz);
    return data;
}

static uint32_t find_mem(const VkPhysicalDeviceMemoryProperties& mp, uint32_t bits, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & req) == req)
            return i;
    return UINT32_MAX;
}

int main(int argc, char** argv) {
    uint32_t W = 1920, H = 1080;
    uint32_t iters = 96;
    uint32_t totalFrames = 240;
    uint32_t warmupFrames = 30;
    uint32_t maxLag = 2;
    const char* spvDirArg = nullptr;
    int fixedTime = 0;
    int fullscreen = 0;
    int gpuIndex = -1;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--width") == 0 && i + 1 < argc) W = (uint32_t)bench_parse_int(argv[++i]);
        else if (strcmp(argv[i], "--height") == 0 && i + 1 < argc) H = (uint32_t)bench_parse_int(argv[++i]);
        else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = (uint32_t)bench_parse_int(argv[++i]);
        else if (strcmp(argv[i], "--frames") == 0 && i + 1 < argc) totalFrames = (uint32_t)bench_parse_int(argv[++i]);
        else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) warmupFrames = (uint32_t)bench_parse_int(argv[++i]);
        else if (strcmp(argv[i], "--lag") == 0 && i + 1 < argc) maxLag = (uint32_t)bench_parse_int(argv[++i]);
        else if (strcmp(argv[i], "--fixed-time") == 0) fixedTime = 1;
        else if (strcmp(argv[i], "--fullscreen") == 0) fullscreen = 1;
        else if (strcmp(argv[i], "--gpu") == 0 && i + 1 < argc) gpuIndex = bench_parse_int(argv[++i]);
        else if (strcmp(argv[i], "--spv-dir") == 0 && i + 1 < argc) spvDirArg = argv[++i];
    }
    std::string spvDirStr = resolve_spv_dir(spvDirArg);
    const char* spvDir = spvDirStr.c_str();

    // Create XCB window (works via XWayland on Wayland and native X11, supports IMMEDIATE/MAILBOX!)
    int scrIdx = 0;
    xcb_connection_t* conn = xcb_connect(nullptr, &scrIdx);
    if (xcb_connection_has_error(conn)) {
        fprintf(stderr, "Failed to connect to XCB display\n");
        return 1;
    }
    const xcb_setup_t* setup = xcb_get_setup(conn);
    xcb_screen_iterator_t sit = xcb_setup_roots_iterator(setup);
    for (int i = 0; i < scrIdx; ++i) xcb_screen_next(&sit);
    xcb_screen_t* screen = sit.data;

    xcb_window_t win = xcb_generate_id(conn);
    uint32_t mask = XCB_CW_BACK_PIXEL | XCB_CW_EVENT_MASK;
    uint32_t vals[2] = {screen->black_pixel, XCB_EVENT_MASK_STRUCTURE_NOTIFY};
    xcb_create_window(conn, XCB_COPY_FROM_PARENT, win, screen->root,
                      0, 0, (uint16_t)W, (uint16_t)H, 0,
                      XCB_WINDOW_CLASS_INPUT_OUTPUT, screen->root_visual, mask, vals);
    xcb_map_window(conn, win);
    if (fullscreen) {
        auto get_atom = [&](const char* name) {
            auto c = xcb_intern_atom(conn, 0, (uint16_t)strlen(name), name);
            auto* r = xcb_intern_atom_reply(conn, c, nullptr);
            xcb_atom_t a = r ? r->atom : XCB_ATOM_NONE;
            free(r);
            return a;
        };
        xcb_atom_t wmState = get_atom("_NET_WM_STATE");
        xcb_atom_t wmFs = get_atom("_NET_WM_STATE_FULLSCREEN");
        xcb_client_message_event_t ev{};
        ev.response_type = XCB_CLIENT_MESSAGE;
        ev.format = 32;
        ev.window = win;
        ev.type = wmState;
        ev.data.data32[0] = 1; // _NET_WM_STATE_ADD
        ev.data.data32[1] = wmFs;
        ev.data.data32[2] = 0;
        ev.data.data32[3] = 1;
        xcb_send_event(conn, 0, screen->root,
                       XCB_EVENT_MASK_SUBSTRUCTURE_REDIRECT | XCB_EVENT_MASK_SUBSTRUCTURE_NOTIFY,
                       reinterpret_cast<const char*>(&ev));
    }
    xcb_flush(conn);
    if (fullscreen) {
        usleep(200000);
        xcb_generic_event_t* e = nullptr;
        while ((e = xcb_poll_for_event(conn)) != nullptr) free(e);
    }

    // Instance
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "cf-bench";
    app.apiVersion = VK_API_VERSION_1_2;
    const char* instExts[] = {VK_KHR_SURFACE_EXTENSION_NAME, VK_KHR_XCB_SURFACE_EXTENSION_NAME};
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    ici.enabledExtensionCount = 2;
    ici.ppEnabledExtensionNames = instExts;
    VkInstance inst;
    VK_CHECK(vkCreateInstance(&ici, nullptr, &inst));

    VkXcbSurfaceCreateInfoKHR sci{VK_STRUCTURE_TYPE_XCB_SURFACE_CREATE_INFO_KHR};
    sci.connection = conn; sci.window = win;
    VkSurfaceKHR surface;
    VK_CHECK(vkCreateXcbSurfaceKHR(inst, &sci, nullptr, &surface));

    uint32_t pdCnt = 0;
    VK_CHECK(vkEnumeratePhysicalDevices(inst, &pdCnt, nullptr));
    std::vector<VkPhysicalDevice> pds(pdCnt);
    VK_CHECK(vkEnumeratePhysicalDevices(inst, &pdCnt, pds.data()));
    VkPhysicalDevice pd = pds[(gpuIndex >= 0 && (uint32_t)gpuIndex < pdCnt) ? gpuIndex : 0];
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(pd, &props);
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = 0; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    const char* devExts[] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 1; dci.ppEnabledExtensionNames = devExts;
    VkDevice dev;
    VK_CHECK(vkCreateDevice(pd, &dci, nullptr, &dev));
    VkQueue queue;
    vkGetDeviceQueue(dev, 0, 0, &queue);

    // Swapchain
    VkSurfaceCapabilitiesKHR caps{};
    VK_CHECK(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(pd, surface, &caps));
    uint32_t fmtCnt = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(pd, surface, &fmtCnt, nullptr);
    std::vector<VkSurfaceFormatKHR> fmts(fmtCnt);
    vkGetPhysicalDeviceSurfaceFormatsKHR(pd, surface, &fmtCnt, fmts.data());
    VkSurfaceFormatKHR chosenFmt = fmts[0];
    for (auto& f : fmts) {
        if (f.format == VK_FORMAT_B8G8R8A8_UNORM) { chosenFmt = f; break; }
    }

    uint32_t pmCnt = 0;
    vkGetPhysicalDeviceSurfacePresentModesKHR(pd, surface, &pmCnt, nullptr);
    std::vector<VkPresentModeKHR> pms(pmCnt);
    vkGetPhysicalDeviceSurfacePresentModesKHR(pd, surface, &pmCnt, pms.data());
    VkPresentModeKHR chosenPm = VK_PRESENT_MODE_FIFO_KHR;
    for (auto pm : pms) {
        if (pm == VK_PRESENT_MODE_IMMEDIATE_KHR) { chosenPm = pm; break; }
    }
    if (chosenPm == VK_PRESENT_MODE_FIFO_KHR) {
        for (auto pm : pms) {
            if (pm == VK_PRESENT_MODE_MAILBOX_KHR) { chosenPm = pm; break; }
        }
    }

    VkExtent2D extent = {W, H};
    if (caps.currentExtent.width != UINT32_MAX && caps.currentExtent.width > 0) {
        // Respect requested size clamped to surface limits
        extent.width = std::clamp(W, caps.minImageExtent.width, caps.maxImageExtent.width);
        extent.height = std::clamp(H, caps.minImageExtent.height, caps.maxImageExtent.height);
    }
    uint32_t imgCount = std::max(caps.minImageCount, std::max(3u, maxLag + 1));
    if (caps.maxImageCount > 0 && imgCount > caps.maxImageCount) imgCount = caps.maxImageCount;

    VkSwapchainCreateInfoKHR swci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    swci.surface = surface;
    swci.minImageCount = imgCount;
    swci.imageFormat = chosenFmt.format;
    swci.imageColorSpace = chosenFmt.colorSpace;
    swci.imageExtent = extent;
    swci.imageArrayLayers = 1;
    swci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    swci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    swci.preTransform = caps.currentTransform;
    swci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    swci.presentMode = chosenPm;
    swci.clipped = VK_TRUE;

    VkSwapchainKHR swapchain;
    VK_CHECK(vkCreateSwapchainKHR(dev, &swci, nullptr, &swapchain));

    uint32_t scImgCnt = 0;
    vkGetSwapchainImagesKHR(dev, swapchain, &scImgCnt, nullptr);
    std::vector<VkImage> scImgs(scImgCnt);
    vkGetSwapchainImagesKHR(dev, swapchain, &scImgCnt, scImgs.data());

    printf("[cf-bench] GPU: %s | %ux%u | iters=%u | lag=%u | swapImgs=%u | presentMode=%d\n",
           props.deviceName, extent.width, extent.height, iters, maxLag, scImgCnt, (int)chosenPm);
    fflush(stdout);

    // RenderPass
    VkAttachmentDescription att{};
    att.format = chosenFmt.format;
    att.samples = VK_SAMPLE_COUNT_1_BIT;
    att.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att.finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;

    VkAttachmentReference attRef{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &attRef;

    VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    rpci.attachmentCount = 1; rpci.pAttachments = &att;
    rpci.subpassCount = 1; rpci.pSubpasses = &sub;
    VkRenderPass rp;
    VK_CHECK(vkCreateRenderPass(dev, &rpci, nullptr, &rp));

    std::vector<VkImageView> views(scImgCnt);
    std::vector<VkFramebuffer> fbs(scImgCnt);
    for (uint32_t i = 0; i < scImgCnt; ++i) {
        VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        ivci.image = scImgs[i];
        ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        ivci.format = chosenFmt.format;
        ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VK_CHECK(vkCreateImageView(dev, &ivci, nullptr, &views[i]));

        VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        fbci.renderPass = rp; fbci.attachmentCount = 1; fbci.pAttachments = &views[i];
        fbci.width = extent.width; fbci.height = extent.height; fbci.layers = 1;
        VK_CHECK(vkCreateFramebuffer(dev, &fbci, nullptr, &fbs[i]));
    }

    // Per-in-flight-slot UBOs (HOST_VISIBLE | HOST_COHERENT -> tests our zero-copy DMA-BUF shared UBO!)
    VkDescriptorSetLayoutBinding uboBind{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount = 1; dslci.pBindings = &uboBind;
    VkDescriptorSetLayout dsl;
    VK_CHECK(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl));

    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1; plci.pSetLayouts = &dsl;
    VkPipelineLayout pipeLayout;
    VK_CHECK(vkCreatePipelineLayout(dev, &plci, nullptr, &pipeLayout));

    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, maxLag};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = maxLag; dpci.poolSizeCount = 1; dpci.pPoolSizes = &dps;
    VkDescriptorPool descPool;
    VK_CHECK(vkCreateDescriptorPool(dev, &dpci, nullptr, &descPool));

    std::vector<VkBuffer> uboBufs(maxLag);
    std::vector<VkDeviceMemory> uboMems(maxLag);
    std::vector<FrameUBO*> uboPtrs(maxLag);
    std::vector<VkDescriptorSet> descSets(maxLag);
    std::vector<VkDescriptorSetLayout> dsls(maxLag, dsl);

    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = descPool; dsai.descriptorSetCount = maxLag; dsai.pSetLayouts = dsls.data();
    VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, descSets.data()));

    for (uint32_t i = 0; i < maxLag; ++i) {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = sizeof(FrameUBO);
        bci.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
        VK_CHECK(vkCreateBuffer(dev, &bci, nullptr, &uboBufs[i]));
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(dev, uboBufs[i], &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = find_mem(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &uboMems[i]));
        VK_CHECK(vkBindBufferMemory(dev, uboBufs[i], uboMems[i], 0));
        VK_CHECK(vkMapMemory(dev, uboMems[i], 0, sizeof(FrameUBO), 0, (void**)&uboPtrs[i]));

        VkDescriptorBufferInfo dbi{uboBufs[i], 0, sizeof(FrameUBO)};
        VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        wds.dstSet = descSets[i]; wds.dstBinding = 0; wds.descriptorCount = 1;
        wds.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; wds.pBufferInfo = &dbi;
        vkUpdateDescriptorSets(dev, 1, &wds, 0, nullptr);
    }

    // Shaders & Pipeline
    std::string vpath = std::string(spvDir) + "/shader.vert.spv";
    std::string fpath = std::string(spvDir) + "/shader.frag.spv";
    auto vspv = read_spv(vpath.c_str());
    auto fspv = read_spv(fpath.c_str());

    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    VkShaderModule vertMod, fragMod;
    smci.codeSize = vspv.size() * 4; smci.pCode = vspv.data();
    VK_CHECK(vkCreateShaderModule(dev, &smci, nullptr, &vertMod));
    smci.codeSize = fspv.size() * 4; smci.pCode = fspv.data();
    VK_CHECK(vkCreateShaderModule(dev, &smci, nullptr, &fragMod));

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vertMod, "main", nullptr};
    stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fragMod, "main", nullptr};

    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkViewport vp{0, 0, (float)extent.width, (float)extent.height, 0.0f, 1.0f};
    VkRect2D scRect{{0, 0}, extent};
    VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vps.viewportCount = 1; vps.pViewports = &vp; vps.scissorCount = 1; vps.pScissors = &scRect;

    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL; rs.cullMode = VK_CULL_MODE_NONE; rs.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineColorBlendAttachmentState cba{};
    cba.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cbState{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cbState.attachmentCount = 1; cbState.pAttachments = &cba;

    VkDynamicState dynStates[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynCi{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dynCi.dynamicStateCount = 2; dynCi.pDynamicStates = dynStates;

    VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    gpci.stageCount = 2; gpci.pStages = stages;
    gpci.pVertexInputState = &vi; gpci.pInputAssemblyState = &ia;
    gpci.pViewportState = &vps; gpci.pRasterizationState = &rs;
    gpci.pMultisampleState = &ms; gpci.pColorBlendState = &cbState;
    gpci.pDynamicState = &dynCi;
    gpci.layout = pipeLayout; gpci.renderPass = rp; gpci.subpass = 0;

    VkPipeline pipeline;
    VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &pipeline));

    // Command pool + per-slot sync
    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = 0;
    VkCommandPool cmdPool;
    VK_CHECK(vkCreateCommandPool(dev, &cpci, nullptr, &cmdPool));

    std::vector<VkCommandBuffer> cbs(maxLag);
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = cmdPool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = maxLag;
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, cbs.data()));

    std::vector<VkSemaphore> imgAvail(maxLag), renderDone(maxLag);
    std::vector<VkFence> fences(maxLag);
    VkSemaphoreCreateInfo semCi{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    VkFenceCreateInfo fCi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    fCi.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    for (uint32_t i = 0; i < maxLag; ++i) {
        VK_CHECK(vkCreateSemaphore(dev, &semCi, nullptr, &imgAvail[i]));
        VK_CHECK(vkCreateSemaphore(dev, &semCi, nullptr, &renderDone[i]));
        VK_CHECK(vkCreateFence(dev, &fCi, nullptr, &fences[i]));
    }

    auto tStart = std::chrono::steady_clock::now();
    std::vector<double> frameTimesMs;
    frameTimesMs.reserve(totalFrames);
    auto lastFrameT = tStart;

    for (uint32_t f = 0; f < warmupFrames + totalFrames; ++f) {
        uint32_t slot = f % maxLag;
        VK_CHECK(vkWaitForFences(dev, 1, &fences[slot], VK_TRUE, UINT64_MAX));
        VK_CHECK(vkResetFences(dev, 1, &fences[slot]));

        uint32_t imgIdx = 0;
        VkResult ar = vkAcquireNextImageKHR(dev, swapchain, UINT64_MAX, imgAvail[slot], VK_NULL_HANDLE, &imgIdx);
        if (ar != VK_SUCCESS && ar != VK_SUBOPTIMAL_KHR) break;

        // Update UBO (written once on CPU -> shared via DMA-BUF to BOTH GPUs!)
        uboPtrs[slot]->time = fixedTime ? 1.5f : (float)f * 0.016f;
        uboPtrs[slot]->aspect = (float)extent.width / (float)extent.height;
        uboPtrs[slot]->iters = iters;
        uboPtrs[slot]->frameIndex = f;

        VK_CHECK(vkResetCommandBuffer(cbs[slot], 0));
        VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(cbs[slot], &cbbi));

        VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        rpbi.renderPass = rp; rpbi.framebuffer = fbs[imgIdx];
        rpbi.renderArea = {{0, 0}, extent};
        vkCmdBeginRenderPass(cbs[slot], &rpbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(cbs[slot], VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
        vkCmdSetViewport(cbs[slot], 0, 1, &vp);
        vkCmdSetScissor(cbs[slot], 0, 1, &scRect);
        vkCmdBindDescriptorSets(cbs[slot], VK_PIPELINE_BIND_POINT_GRAPHICS, pipeLayout, 0, 1, &descSets[slot], 0, nullptr);
        vkCmdDraw(cbs[slot], 3, 1, 0, 0);
        vkCmdEndRenderPass(cbs[slot]);
        VK_CHECK(vkEndCommandBuffer(cbs[slot]));

        VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.waitSemaphoreCount = 1; si.pWaitSemaphores = &imgAvail[slot]; si.pWaitDstStageMask = &waitStage;
        si.commandBufferCount = 1; si.pCommandBuffers = &cbs[slot];
        si.signalSemaphoreCount = 1; si.pSignalSemaphores = &renderDone[slot];
        VK_CHECK(vkQueueSubmit(queue, 1, &si, fences[slot]));

        VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
        pi.waitSemaphoreCount = 1; pi.pWaitSemaphores = &renderDone[slot];
        pi.swapchainCount = 1; pi.pSwapchains = &swapchain; pi.pImageIndices = &imgIdx;
        vkQueuePresentKHR(queue, &pi);

        auto now = std::chrono::steady_clock::now();
        if (f == warmupFrames) {
            tStart = now;
            lastFrameT = now;
        } else if (f > warmupFrames) {
            frameTimesMs.push_back(std::chrono::duration<double, std::milli>(now - lastFrameT).count());
            lastFrameT = now;
        }
    }

    vkDeviceWaitIdle(dev);
    auto tEnd = std::chrono::steady_clock::now();
    double elapsedSec = std::chrono::duration<double>(tEnd - tStart).count();
    double avgFps = (double)totalFrames / elapsedSec;
    double avgMs = (elapsedSec * 1000.0) / (double)totalFrames;

    std::sort(frameTimesMs.begin(), frameTimesMs.end());
    double p50 = frameTimesMs.empty() ? 0 : frameTimesMs[frameTimesMs.size() / 2];
    double p95 = frameTimesMs.empty() ? 0 : frameTimesMs[(size_t)(frameTimesMs.size() * 0.95)];
    double p99 = frameTimesMs.empty() ? 0 : frameTimesMs[(size_t)(frameTimesMs.size() * 0.99)];

    printf("[cf-bench] RESULT: %.2f FPS | avg=%.2f ms | p50=%.2f ms | p95=%.2f ms | p99=%.2f ms (%u frames in %.2fs)\n",
           avgFps, avgMs, p50, p95, p99, totalFrames, elapsedSec);

    vkDestroySwapchainKHR(dev, swapchain, nullptr);
    vkDestroyDevice(dev, nullptr);
    vkDestroySurfaceKHR(inst, surface, nullptr);
    vkDestroyInstance(inst, nullptr);
    xcb_destroy_window(conn, win);
    xcb_disconnect(conn);
    return 0;
}
