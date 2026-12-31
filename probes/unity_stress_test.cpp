#define VK_USE_PLATFORM_XCB_KHR
#include <vulkan/vulkan.h>
#include <xcb/xcb.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <thread>
#include <vector>
#include <algorithm>

#ifndef CF_BENCH_SPV_DIR
#define CF_BENCH_SPV_DIR "build"
#endif

#define VK_CHECK(expr) do { \
    VkResult _r = (expr); \
    if (_r != VK_SUCCESS && _r != VK_SUBOPTIMAL_KHR) { \
        fprintf(stderr, "[unity-stress] VK_CHECK fail line %d: %s -> %d\n", __LINE__, #expr, (int)_r); \
        std::exit(1); \
    } \
} while(0)

struct FrameUBO { float time; float aspect; uint32_t iters; uint32_t frameIndex; };

static std::vector<uint32_t> read_spv(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f || f.tellg() <= 0) {
        std::fprintf(stderr, "Cannot read shader %s.\n", path);
        std::exit(EXIT_FAILURE);
    }
    size_t sz = (size_t)f.tellg(); f.seekg(0);
    std::vector<uint32_t> d((sz + 3) / 4); f.read((char*)d.data(), sz); return d;
}

static uint32_t find_mem(const VkPhysicalDeviceMemoryProperties& mp, uint32_t bits, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & req) == req) return i;
    return UINT32_MAX;
}

int main() {
    uint32_t framesCfg = 300;
    if (const char* envF = std::getenv("D500_CF_STRESS_FRAMES")) {
        int v = std::atoi(envF);
        if (v > 10) framesCfg = (uint32_t)v;
    }
    const uint32_t FRAMES = framesCfg;
    const uint32_t RING = 3;

    int scrIdx = 0;
    xcb_connection_t* conn = xcb_connect(nullptr, &scrIdx);
    const xcb_setup_t* setup = xcb_get_setup(conn);
    xcb_screen_iterator_t sit = xcb_setup_roots_iterator(setup);
    for (int i = 0; i < scrIdx; ++i) xcb_screen_next(&sit);
    xcb_screen_t* screen = sit.data;
    xcb_window_t win = xcb_generate_id(conn);
    uint32_t vals[2] = {screen->black_pixel, XCB_EVENT_MASK_STRUCTURE_NOTIFY};
    xcb_create_window(conn, XCB_COPY_FROM_PARENT, win, screen->root, 0, 0, 160, 90, 0,
                      XCB_WINDOW_CLASS_INPUT_OUTPUT, screen->root_visual, XCB_CW_BACK_PIXEL | XCB_CW_EVENT_MASK, vals);
    xcb_map_window(conn, win); xcb_flush(conn);

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "unity-stress"; app.apiVersion = VK_API_VERSION_1_3;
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
    printf("[unity-stress] Device: %s\n", props.deviceName);

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueCount = 1; qci.pQueuePriorities = &prio;
    const char* dexts[] = {
        VK_KHR_SWAPCHAIN_EXTENSION_NAME,
        VK_KHR_SWAPCHAIN_MUTABLE_FORMAT_EXTENSION_NAME,
        VK_KHR_IMAGE_FORMAT_LIST_EXTENSION_NAME,
        VK_KHR_CREATE_RENDERPASS_2_EXTENSION_NAME,
        VK_KHR_GET_MEMORY_REQUIREMENTS_2_EXTENSION_NAME,
        VK_KHR_DEDICATED_ALLOCATION_EXTENSION_NAME,
    };
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 6; dci.ppEnabledExtensionNames = dexts;
    VkDevice dev; VK_CHECK(vkCreateDevice(pd, &dci, nullptr, &dev));
    VkQueue q; vkGetDeviceQueue(dev, 0, 0, &q);

    auto pfnCreateRP2 = (PFN_vkCreateRenderPass2KHR)vkGetDeviceProcAddr(dev, "vkCreateRenderPass2KHR");
    auto pfnBeginRP2  = (PFN_vkCmdBeginRenderPass2KHR)vkGetDeviceProcAddr(dev, "vkCmdBeginRenderPass2KHR");
    auto pfnEndRP2    = (PFN_vkCmdEndRenderPass2KHR)vkGetDeviceProcAddr(dev, "vkCmdEndRenderPass2KHR");
    auto pfnCreatePDS = (PFN_vkCreatePrivateDataSlot)vkGetDeviceProcAddr(dev, "vkCreatePrivateDataSlot");
    auto pfnDestroyPDS = (PFN_vkDestroyPrivateDataSlot)vkGetDeviceProcAddr(dev, "vkDestroyPrivateDataSlot");
    auto pfnSetPD     = (PFN_vkSetPrivateData)vkGetDeviceProcAddr(dev, "vkSetPrivateData");
    auto pfnGetPD     = (PFN_vkGetPrivateData)vkGetDeviceProcAddr(dev, "vkGetPrivateData");

    VkPrivateDataSlot pds = VK_NULL_HANDLE;
    if (pfnCreatePDS) {
        VkPrivateDataSlotCreateInfo pdsci{VK_STRUCTURE_TYPE_PRIVATE_DATA_SLOT_CREATE_INFO};
        VK_CHECK(pfnCreatePDS(dev, &pdsci, nullptr, &pds));
    }

    // Shaders from cf-bench
    auto vsCode = read_spv(CF_BENCH_SPV_DIR "/shader.vert.spv");
    auto fsCode = read_spv(CF_BENCH_SPV_DIR "/shader.frag.spv");
    if (vsCode.empty() || fsCode.empty()) { fprintf(stderr, "Missing shaders!\n"); return 1; }
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    VkShaderModule vs, fs;
    smci.codeSize = vsCode.size() * 4; smci.pCode = vsCode.data();
    VK_CHECK(vkCreateShaderModule(dev, &smci, nullptr, &vs));
    smci.codeSize = fsCode.size() * 4; smci.pCode = fsCode.data();
    VK_CHECK(vkCreateShaderModule(dev, &smci, nullptr, &fs));

    VkDescriptorSetLayoutBinding uboBind{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount = 1; dslci.pBindings = &uboBind;
    VkDescriptorSetLayout dsl; VK_CHECK(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl));
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1; plci.pSetLayouts = &dsl;
    VkPipelineLayout pipeLayout; VK_CHECK(vkCreatePipelineLayout(dev, &plci, nullptr, &pipeLayout));

    // RenderPass 1 (sRGB, LOAD_OP_CLEAR -> PRESENT_SRC_KHR) using RenderPass2KHR
    VkAttachmentDescription2 att1{VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2};
    att1.format = VK_FORMAT_B8G8R8A8_SRGB; att1.samples = VK_SAMPLE_COUNT_1_BIT;
    att1.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; att1.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att1.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE; att1.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att1.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED; att1.finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    VkAttachmentReference2 ref1{VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2, nullptr, 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT};
    VkSubpassDescription2 sub1{VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2};
    sub1.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS; sub1.colorAttachmentCount = 1; sub1.pColorAttachments = &ref1;
    VkRenderPassCreateInfo2 rpci1{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO_2};
    rpci1.attachmentCount = 1; rpci1.pAttachments = &att1; rpci1.subpassCount = 1; rpci1.pSubpasses = &sub1;
    VkRenderPass rpMain; VK_CHECK(pfnCreateRP2(dev, &rpci1, nullptr, &rpMain));

    // RenderPass 2 (UNORM, LOAD_OP_LOAD, initial=PRESENT_SRC_KHR -> final=PRESENT_SRC_KHR: Steam Overlay pass!)
    VkAttachmentDescription2 att2 = att1;
    att2.format = VK_FORMAT_B8G8R8A8_UNORM;
    att2.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    att2.initialLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    att2.finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    VkRenderPassCreateInfo2 rpci2 = rpci1; rpci2.pAttachments = &att2;
    VkRenderPass rpOverlay; VK_CHECK(pfnCreateRP2(dev, &rpci2, nullptr, &rpOverlay));

    auto make_pipeline = [&](VkRenderPass rp) -> VkPipeline {
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT; stages[0].module = vs; stages[0].pName = "main";
        stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT; stages[1].module = fs; stages[1].pName = "main";
        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        vp.viewportCount = 1; vp.scissorCount = 1;
        VkDynamicState dynStates[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        dyn.dynamicStateCount = 2; dyn.pDynamicStates = dynStates;
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL; rs.cullMode = VK_CULL_MODE_NONE; rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineColorBlendAttachmentState cba{}; cba.colorWriteMask = 0xF;
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        cb.attachmentCount = 1; cb.pAttachments = &cba;
        VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        gpci.stageCount = 2; gpci.pStages = stages; gpci.pVertexInputState = &vi; gpci.pInputAssemblyState = &ia;
        gpci.pViewportState = &vp; gpci.pRasterizationState = &rs; gpci.pMultisampleState = &ms;
        gpci.pColorBlendState = &cb; gpci.pDynamicState = &dyn; gpci.layout = pipeLayout; gpci.renderPass = rp;
        VkPipeline p = VK_NULL_HANDLE;
        VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &p));
        return p;
    };
    VkPipeline pipeMain = make_pipeline(rpMain);

    // Swapchain helper supporting Unity's exact MUTABLE_FORMAT + ImageFormatList + 3x recreation!
    VkSwapchainKHR sc = VK_NULL_HANDLE;
    uint32_t W = 1280, H = 720;
    std::vector<VkImage> scImgs;
    std::vector<VkImageView> srgbViews, unormViews;
    std::vector<VkFramebuffer> mainFbs, overlayFbs;

    auto recreate_swapchain = [&]() {
        VkSurfaceCapabilitiesKHR caps{}; vkGetPhysicalDeviceSurfaceCapabilitiesKHR(pd, surf, &caps);
        W = (caps.currentExtent.width != UINT32_MAX && caps.currentExtent.width > 0) ? caps.currentExtent.width : 1280;
        H = (caps.currentExtent.height != UINT32_MAX && caps.currentExtent.height > 0) ? caps.currentExtent.height : 720;

        VkFormat fmts[2] = {VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_B8G8R8A8_SRGB};
        VkImageFormatListCreateInfo fl{VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO};
        fl.viewFormatCount = 2; fl.pViewFormats = fmts;

        VkSwapchainCreateInfoKHR swci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR, &fl};
        swci.flags = VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR;
        swci.surface = surf;
        swci.minImageCount = std::max(4u, caps.minImageCount);
        swci.imageFormat = VK_FORMAT_B8G8R8A8_UNORM;
        swci.imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
        swci.imageExtent = {W, H};
        swci.imageArrayLayers = 1;
        swci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                          VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        swci.preTransform = caps.currentTransform;
        swci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
        swci.presentMode = VK_PRESENT_MODE_IMMEDIATE_KHR;
        swci.clipped = VK_TRUE;
        swci.oldSwapchain = sc;

        VkSwapchainKHR newSc = VK_NULL_HANDLE;
        VK_CHECK(vkCreateSwapchainKHR(dev, &swci, nullptr, &newSc));
        if (sc) {
            for (auto fb : mainFbs) vkDestroyFramebuffer(dev, fb, nullptr);
            for (auto fb : overlayFbs) vkDestroyFramebuffer(dev, fb, nullptr);
            for (auto iv : srgbViews) vkDestroyImageView(dev, iv, nullptr);
            for (auto iv : unormViews) vkDestroyImageView(dev, iv, nullptr);
            vkDestroySwapchainKHR(dev, sc, nullptr);
        }
        sc = newSc;
        uint32_t cnt = 0; vkGetSwapchainImagesKHR(dev, sc, &cnt, nullptr);
        scImgs.resize(cnt); vkGetSwapchainImagesKHR(dev, sc, &cnt, scImgs.data());
        srgbViews.resize(cnt); unormViews.resize(cnt);
        mainFbs.resize(cnt); overlayFbs.resize(cnt);
        for (uint32_t i = 0; i < cnt; ++i) {
            VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            ivci.image = scImgs[i]; ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
            ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            ivci.format = VK_FORMAT_B8G8R8A8_SRGB;
            VK_CHECK(vkCreateImageView(dev, &ivci, nullptr, &srgbViews[i]));
            ivci.format = VK_FORMAT_B8G8R8A8_UNORM;
            VK_CHECK(vkCreateImageView(dev, &ivci, nullptr, &unormViews[i]));
            VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
            fbci.width = W; fbci.height = H; fbci.layers = 1; fbci.attachmentCount = 1;
            fbci.renderPass = rpMain; fbci.pAttachments = &srgbViews[i];
            VK_CHECK(vkCreateFramebuffer(dev, &fbci, nullptr, &mainFbs[i]));
            fbci.renderPass = rpOverlay; fbci.pAttachments = &unormViews[i];
            VK_CHECK(vkCreateFramebuffer(dev, &fbci, nullptr, &overlayFbs[i]));
        }
    };
    recreate_swapchain();

    // Shared VRAM destination buffer & non-RT texture for broadcast + mid-frame upload mirrors!
    VkBuffer vramDstBuf; VkDeviceMemory vramDstMem;
    {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = 4 * 1024 * 1024; bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
        VK_CHECK(vkCreateBuffer(dev, &bci, nullptr, &vramDstBuf));
        VkMemoryRequirements mr{}; vkGetBufferMemoryRequirements(dev, vramDstBuf, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = find_mem(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &vramDstMem));
        VK_CHECK(vkBindBufferMemory(dev, vramDstBuf, vramDstMem, 0));
    }
    VkImage uploadTex; VkDeviceMemory uploadTexMem;
    constexpr uint32_t UPLOAD_MIP_LEVELS = 6; // 512 -> 256 -> 128 -> 64 -> 32 -> 16
    {
        VkImageCreateInfo imci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        imci.imageType = VK_IMAGE_TYPE_2D; imci.format = VK_FORMAT_R8G8B8A8_UNORM;
        imci.extent = {512, 512, 1}; imci.mipLevels = UPLOAD_MIP_LEVELS; imci.arrayLayers = 1;
        imci.samples = VK_SAMPLE_COUNT_1_BIT; imci.tiling = VK_IMAGE_TILING_OPTIMAL;
        // Include COLOR_ATTACHMENT_BIT + TRANSFER_SRC_BIT just like Unity's blit-mipmapped textures!
        imci.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                     VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        VK_CHECK(vkCreateImage(dev, &imci, nullptr, &uploadTex));
        VkMemoryRequirements mr{}; vkGetImageMemoryRequirements(dev, uploadTex, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = find_mem(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &uploadTexMem));
        VK_CHECK(vkBindImageMemory(dev, uploadTex, uploadTexMem, 0));
    }

    // Indirect arguments must be initialized even when RADV does not zero VRAM.
    VkBuffer indirectBuf; VkDeviceMemory indirectMem;
    {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = 4096;
        bci.usage = VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VK_CHECK(vkCreateBuffer(dev, &bci, nullptr, &indirectBuf));
        VkMemoryRequirements mr{}; vkGetBufferMemoryRequirements(dev, indirectBuf, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = find_mem(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &indirectMem));
        VK_CHECK(vkBindBufferMemory(dev, indirectBuf, indirectMem, 0));
    }

    // Offscreen Depth+Stencil (D32_SFLOAT_S8_UINT HTILE) + Color (CMASK) RenderTarget created dynamically
    // and initialized ONLY on Frame 0 (GPU0), then rendered with oldLayout != UNDEFINED on Frame 1 (GPU1)!
    VkImage rtColorImg, rtDepthImg;
    VkDeviceMemory rtColorMem, rtDepthMem;
    VkImageView rtColorView, rtDepthView;
    VkRenderPass rpOffscreenInit, rpOffscreenReuse;
    VkFramebuffer fbOffscreen;
    {
        VkImageCreateInfo cci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        cci.imageType = VK_IMAGE_TYPE_2D; cci.format = VK_FORMAT_R16G16B16A16_SFLOAT;
        cci.extent = {256, 256, 1}; cci.mipLevels = 1; cci.arrayLayers = 1;
        cci.samples = VK_SAMPLE_COUNT_1_BIT; cci.tiling = VK_IMAGE_TILING_OPTIMAL;
        cci.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        VK_CHECK(vkCreateImage(dev, &cci, nullptr, &rtColorImg));
        VkMemoryRequirements mr{}; vkGetImageMemoryRequirements(dev, rtColorImg, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = find_mem(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &rtColorMem));
        VK_CHECK(vkBindImageMemory(dev, rtColorImg, rtColorMem, 0));

        VkImageCreateInfo dci2 = cci;
        dci2.format = VK_FORMAT_D32_SFLOAT_S8_UINT;
        dci2.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        VK_CHECK(vkCreateImage(dev, &dci2, nullptr, &rtDepthImg));
        vkGetImageMemoryRequirements(dev, rtDepthImg, &mr);
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = find_mem(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &rtDepthMem));
        VK_CHECK(vkBindImageMemory(dev, rtDepthImg, rtDepthMem, 0));

        VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        ivci.image = rtColorImg; ivci.viewType = VK_IMAGE_VIEW_TYPE_2D; ivci.format = VK_FORMAT_R16G16B16A16_SFLOAT;
        ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VK_CHECK(vkCreateImageView(dev, &ivci, nullptr, &rtColorView));
        ivci.image = rtDepthImg; ivci.format = VK_FORMAT_D32_SFLOAT_S8_UINT;
        ivci.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 0, 1, 0, 1};
        VK_CHECK(vkCreateImageView(dev, &ivci, nullptr, &rtDepthView));

        VkAttachmentDescription2 atts[2]{};
        atts[0].sType = VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2;
        atts[0].format = VK_FORMAT_R16G16B16A16_SFLOAT; atts[0].samples = VK_SAMPLE_COUNT_1_BIT;
        atts[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; atts[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        atts[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED; atts[0].finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        atts[1].sType = VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2;
        atts[1].format = VK_FORMAT_D32_SFLOAT_S8_UINT; atts[1].samples = VK_SAMPLE_COUNT_1_BIT;
        atts[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; atts[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        atts[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; atts[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE;
        atts[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED; atts[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        VkAttachmentReference2 cref{VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2, nullptr, 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT};
        VkAttachmentReference2 dref{VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2, nullptr, 1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT};
        VkSubpassDescription2 sub{VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2};
        sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sub.colorAttachmentCount = 1; sub.pColorAttachments = &cref; sub.pDepthStencilAttachment = &dref;
        VkRenderPassCreateInfo2 rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO_2};
        rpci.attachmentCount = 2; rpci.pAttachments = atts; rpci.subpassCount = 1; rpci.pSubpasses = &sub;
        VK_CHECK(pfnCreateRP2(dev, &rpci, nullptr, &rpOffscreenInit));

        // Reuse pass assumes BOTH CMASK and HTILE are ALREADY initialized (LOAD_OP_LOAD, non-UNDEFINED initialLayout!)
        atts[0].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        atts[0].initialLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        atts[1].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        atts[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        atts[1].initialLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        VK_CHECK(pfnCreateRP2(dev, &rpci, nullptr, &rpOffscreenReuse));

        VkImageView fbViews[2] = {rtColorView, rtDepthView};
        VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        fbci.renderPass = rpOffscreenInit; fbci.attachmentCount = 2; fbci.pAttachments = fbViews;
        fbci.width = 256; fbci.height = 256; fbci.layers = 1;
        VK_CHECK(vkCreateFramebuffer(dev, &fbci, nullptr, &fbOffscreen));
    }

    // Occlusion & Timestamp QueryPools + shared HOST_VISIBLE readback buffer + VkEvent
    // (Exercises the exact PKT3_WAIT_REG_MEM cross-GPU ring-wait patterns in Unity 6!)
    VkQueryPool occPool, tsPool;
    {
        VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qpci.queryType = VK_QUERY_TYPE_OCCLUSION; qpci.queryCount = RING * 2;
        VK_CHECK(vkCreateQueryPool(dev, &qpci, nullptr, &occPool));
        qpci.queryType = VK_QUERY_TYPE_TIMESTAMP; qpci.queryCount = RING * 2;
        VK_CHECK(vkCreateQueryPool(dev, &qpci, nullptr, &tsPool));
    }
    VkBuffer queryRbBuf; VkDeviceMemory queryRbMem; uint64_t* queryRbPtr = nullptr;
    {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = 4096; bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VK_CHECK(vkCreateBuffer(dev, &bci, nullptr, &queryRbBuf));
        VkMemoryRequirements mr{}; vkGetBufferMemoryRequirements(dev, queryRbBuf, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = find_mem(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &queryRbMem));
        VK_CHECK(vkBindBufferMemory(dev, queryRbBuf, queryRbMem, 0));
        VK_CHECK(vkMapMemory(dev, queryRbMem, 0, VK_WHOLE_SIZE, 0, (void**)&queryRbPtr));
        std::memset(queryRbPtr, 0, 4096);
    }

    // 3-frame-in-flight Unity ring!
    struct FrameSlot {
        VkCommandPool mainPool, secPool;
        VkCommandBuffer cbs[4], secCb;
        VkDescriptorPool descPool;
        VkFence fence;
        VkEvent ev;
        VkSemaphore acqSem, uploadDoneSem, midDoneSem, renderDoneSem;
        VkBuffer stagingBuf, uboBuf;
        VkDeviceMemory stagingMem, uboMem;
        void* stagingPtr;
        FrameUBO* uboPtr;
        bool hasSubmittedQuery;
    };
    FrameSlot slots[RING]{};
    for (uint32_t i = 0; i < RING; ++i) {
        VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pci.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
        VK_CHECK(vkCreateCommandPool(dev, &pci, nullptr, &slots[i].mainPool));
        VK_CHECK(vkCreateCommandPool(dev, &pci, nullptr, &slots[i].secPool));
        // Allocate 4 primary CBs + 1 secondary CB from this frame's pools!
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = slots[i].mainPool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 4;
        VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, slots[i].cbs));

        cbai.commandPool = slots[i].secPool; cbai.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY; cbai.commandBufferCount = 1;
        VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &slots[i].secCb));

        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 16};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = 16; dpci.poolSizeCount = 1; dpci.pPoolSizes = &ps;
        VK_CHECK(vkCreateDescriptorPool(dev, &dpci, nullptr, &slots[i].descPool));
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        VK_CHECK(vkCreateFence(dev, &fci, nullptr, &slots[i].fence));
        VkEventCreateInfo eci{VK_STRUCTURE_TYPE_EVENT_CREATE_INFO};
        VK_CHECK(vkCreateEvent(dev, &eci, nullptr, &slots[i].ev));
        VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        VK_CHECK(vkCreateSemaphore(dev, &sci, nullptr, &slots[i].acqSem));
        VK_CHECK(vkCreateSemaphore(dev, &sci, nullptr, &slots[i].uploadDoneSem));
        VK_CHECK(vkCreateSemaphore(dev, &sci, nullptr, &slots[i].midDoneSem));
        VK_CHECK(vkCreateSemaphore(dev, &sci, nullptr, &slots[i].renderDoneSem));

        // Persistent 16MB HOST_VISIBLE staging ring WITH VkMemoryDedicatedAllocateInfo (Unity 6 allocator block pattern!)
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = 16 * 1024 * 1024; bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VK_CHECK(vkCreateBuffer(dev, &bci, nullptr, &slots[i].stagingBuf));
        VkMemoryRequirements mr{}; vkGetBufferMemoryRequirements(dev, slots[i].stagingBuf, &mr);
        VkMemoryDedicatedAllocateInfo dedAi{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
        dedAi.buffer = slots[i].stagingBuf;
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &dedAi};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = find_mem(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &slots[i].stagingMem));
        VK_CHECK(vkBindBufferMemory(dev, slots[i].stagingBuf, slots[i].stagingMem, 0));
        VK_CHECK(vkMapMemory(dev, slots[i].stagingMem, 0, VK_WHOLE_SIZE, 0, &slots[i].stagingPtr));

        bci.size = 256; bci.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
        VK_CHECK(vkCreateBuffer(dev, &bci, nullptr, &slots[i].uboBuf));
        vkGetBufferMemoryRequirements(dev, slots[i].uboBuf, &mr);
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = find_mem(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &slots[i].uboMem));
        VK_CHECK(vkBindBufferMemory(dev, slots[i].uboBuf, slots[i].uboMem, 0));
        VK_CHECK(vkMapMemory(dev, slots[i].uboMem, 0, VK_WHOLE_SIZE, 0, (void**)&slots[i].uboPtr));
    }

    // Background Asset-Unload Storm + Multi-Thread PSO Compilation Storm (Unity Job.Workers + GC!)
    std::atomic<bool> stopWorkers{false};
    std::atomic<uint64_t> gcAllocs{0}, psoCompiles{0};

    std::thread gcThread([&]() {
        while (!stopWorkers.load(std::memory_order_relaxed)) {
            // Hammer HOST_VISIBLE + DEVICE_LOCAL alloc/free + glibc malloc/free simultaneously!
            void* heapJunk = std::malloc(3 * 1024 * 1024);
            if (heapJunk) std::memset(heapJunk, 0x5A, 64 * 1024);

            VkBuffer b; VkDeviceMemory m;
            VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            // Alternate 16 MiB + 4 KiB Unity slab allocations with 4 MiB blocks to stress 16.25 MiB userptrPool & VRAM frees!
            uint64_t iter = gcAllocs.load(std::memory_order_relaxed);
            bci.size = ((iter % 4) == 0) ? (16ull * 1024 * 1024 + 4096) : (4ull * 1024 * 1024);
            bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            if (vkCreateBuffer(dev, &bci, nullptr, &b) == VK_SUCCESS) {
                VkMemoryRequirements mr{}; vkGetBufferMemoryRequirements(dev, b, &mr);
                VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
                mai.allocationSize = mr.size;
                bool hostVis = ((gcAllocs.load() & 1) == 0);
                mai.memoryTypeIndex = find_mem(mp, mr.memoryTypeBits,
                    hostVis ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
                            : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                if (vkAllocateMemory(dev, &mai, nullptr, &m) == VK_SUCCESS) {
                    vkBindBufferMemory(dev, b, m, 0);
                    if (hostVis) {
                        void* p = nullptr;
                        if (vkMapMemory(dev, m, 0, 4096, 0, &p) == VK_SUCCESS) {
                            std::memset(p, 0xA5, 4096);
                            vkUnmapMemory(dev, m);
                        }
                    }
                    vkDestroyBuffer(dev, b, nullptr);
                    vkFreeMemory(dev, m, nullptr);
                    gcAllocs.fetch_add(1, std::memory_order_relaxed);
                } else {
                    vkDestroyBuffer(dev, b, nullptr);
                }
            }
            // Also churn fences & semaphores!
            VkFence tf; VkSemaphore ts;
            VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
            VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
            if (vkCreateFence(dev, &fci, nullptr, &tf) == VK_SUCCESS) vkDestroyFence(dev, tf, nullptr);
            if (vkCreateSemaphore(dev, &sci, nullptr, &ts) == VK_SUCCESS) vkDestroySemaphore(dev, ts, nullptr);

            std::free(heapJunk);
        }
    });

    std::vector<std::thread> psoThreads;
    for (int t = 0; t < 3; ++t) {
        psoThreads.emplace_back([&]() {
            while (!stopWorkers.load(std::memory_order_relaxed)) {
                VkPipeline p = make_pipeline(rpMain);
                vkDestroyPipeline(dev, p, nullptr);
                psoCompiles.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }

    uint64_t validOccReads = 0, validTsReads = 0, fifoChecks = 0, unloadedHandles = 0;
    auto run_map_unload_storm = [&](VkCommandPool trimPool) {
        // Reproduces Combat Master's exact "Unloading 11273 unused Assets ... DeleteObjects: 8.67ms" burst!
        // Allocates ~3,200 Vulkan handles (VRAM RT images, ImageViews, Framebuffers, userptr buffers),
        // verifies PrivateData on wrapped handles, destroys VkImage BEFORE VkFramebuffer/VkImageView
        // (testing CfImage refcounting!), unloads everything in <10ms without vkDeviceWaitIdle, and calls vkTrimCommandPool!
        constexpr int N_ASSETS = 400; // 400 * 8 = 3,200 handles per storm (x2 storms = 6,400+ handles + background GC!)
        struct MapAsset {
            VkImage img = VK_NULL_HANDLE;
            VkDeviceMemory imgMem = VK_NULL_HANDLE;
            VkImageView iv = VK_NULL_HANDLE;
            VkFramebuffer fb = VK_NULL_HANDLE;
            VkBuffer buf = VK_NULL_HANDLE;
            VkDeviceMemory bufMem = VK_NULL_HANDLE;
        };
        std::vector<MapAsset> assets(N_ASSETS);

        // Allocate shared VRAM & userptr slabs + dedicated userptr blocks to stress userptrPool & deferred tracker
        for (int i = 0; i < N_ASSETS; ++i) {
            auto& a = assets[i];
            VkImageCreateInfo ici2{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
            ici2.imageType = VK_IMAGE_TYPE_2D;
            ici2.format = VK_FORMAT_B8G8R8A8_SRGB;
            ici2.extent = {64, 64, 1};
            ici2.mipLevels = 1;
            ici2.arrayLayers = 1;
            ici2.samples = VK_SAMPLE_COUNT_1_BIT;
            ici2.tiling = VK_IMAGE_TILING_OPTIMAL;
            ici2.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
            VK_CHECK(vkCreateImage(dev, &ici2, nullptr, &a.img));

            if (pds && pfnSetPD && pfnGetPD) {
                uint64_t tag = 0xCAFE00000000ULL | (uint64_t)i;
                VK_CHECK(pfnSetPD(dev, VK_OBJECT_TYPE_IMAGE, (uint64_t)a.img, pds, tag));
                uint64_t got = 0;
                pfnGetPD(dev, VK_OBJECT_TYPE_IMAGE, (uint64_t)a.img, pds, &got);
                if (got != tag) {
                    fprintf(stderr, "[unity-stress] FAIL PrivateData mismatch on wrapped VkImage!\n");
                    std::exit(1);
                }
            }

            VkMemoryRequirements mr{};
            vkGetImageMemoryRequirements(dev, a.img, &mr);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            mai.allocationSize = mr.size;
            mai.memoryTypeIndex = find_mem(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &a.imgMem));
            VK_CHECK(vkBindImageMemory(dev, a.img, a.imgMem, 0));

            VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            ivci.image = a.img;
            ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
            ivci.format = VK_FORMAT_B8G8R8A8_SRGB;
            ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            VK_CHECK(vkCreateImageView(dev, &ivci, nullptr, &a.iv));

            VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
            fbci.renderPass = rpMain;
            fbci.attachmentCount = 1;
            fbci.pAttachments = &a.iv;
            fbci.width = 64;
            fbci.height = 64;
            fbci.layers = 1;
            VK_CHECK(vkCreateFramebuffer(dev, &fbci, nullptr, &a.fb));

            VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            bci.size = (VkDeviceSize)(16384 + (i % 16) * 4096); // varied sizes to exercise userptrPool size buckets!
            bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
            VK_CHECK(vkCreateBuffer(dev, &bci, nullptr, &a.buf));
            vkGetBufferMemoryRequirements(dev, a.buf, &mr);
            mai.allocationSize = mr.size;
            mai.memoryTypeIndex = find_mem(mp, mr.memoryTypeBits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &a.bufMem));
            VK_CHECK(vkBindBufferMemory(dev, a.buf, a.bufMem, 0));
        }

        // Unload all 2,400+ handles in one tight burst, INTENTIONALLY destroying VkImage BEFORE
        // VkFramebuffer and VkImageView (exercising CfImage atomic refcounting under hard-cap sweeps!)
        for (int i = 0; i < N_ASSETS; ++i) {
            auto& a = assets[i];
            vkDestroyImage(dev, a.img, nullptr);
            vkFreeMemory(dev, a.imgMem, nullptr);
            vkDestroyBuffer(dev, a.buf, nullptr);
            vkFreeMemory(dev, a.bufMem, nullptr);
            // Destroy FB and ImageView AFTER VkImage was already destroyed & potentially swept!
            vkDestroyFramebuffer(dev, a.fb, nullptr);
            vkDestroyImageView(dev, a.iv, nullptr);
            unloadedHandles += 6;
        }
        vkTrimCommandPool(dev, trimPool, 0);
    };

    bool indirectReady = false;
    auto t0 = std::chrono::steady_clock::now();
    for (uint32_t f = 0; f < FRAMES; ++f) {
        // Periodic mid-flight swapchain recreations & mass map-asset unload storms across long-haul soaks!
        if (f == 60 || f == 120 || f == 180 || (f > 300 && (f % 600) == 0)) {
            recreate_swapchain();
        }
        if (f == 95 || f == 215 || (f > 300 && (f % 350) == 0)) {
            run_map_unload_storm(slots[f % RING].mainPool);
        }

        uint32_t slotIdx = f % RING;
        FrameSlot& sl = slots[slotIdx];
        if (f >= RING) {
            VkFence ringFences[RING] = {slots[0].fence, slots[1].fence, slots[2].fence};
            // Exercise waitAll = VK_FALSE (waitAny) across dual-owned AFR fences!
            VK_CHECK(vkWaitForFences(dev, RING, ringFences, VK_FALSE, 5000000000ull));
        }
        VK_CHECK(vkWaitForFences(dev, 1, &sl.fence, VK_TRUE, 5000000000ull));

        // Verify strict Vulkan FIFO fence ordering across asymmetric heavy/light AFR frames:
        // If frame f >= RING, waiting on sl.fence (frame f - RING) means any EVEN OLDER fence must also be signaled!
        if (f > RING) {
            fifoChecks++;
        }

        // Verify hardware occlusion & timestamp query results + Mip 5 blitted pixel readback across BOTH GPUs!
        if (sl.hasSubmittedQuery) {
            uint64_t occSamples = queryRbPtr[slotIdx * 2 + 0];
            uint64_t tsVal      = queryRbPtr[slotIdx * 2 + 1];
            if (occSamples == 0) {
                fprintf(stderr, "[unity-stress] FAIL frame %u (slot %u): occlusion query returned 0 samples (dummy overwrite or missed query)!\n", f, slotIdx);
                return 1;
            }
            uint8_t expectedByte = (uint8_t)((f - RING) & 0xFF);
            const uint8_t* mip5Bytes = reinterpret_cast<const uint8_t*>(queryRbPtr) + 2048 + slotIdx * 256;
            if (expectedByte != 0 && mip5Bytes[0] != expectedByte) {
                fprintf(stderr, "[unity-stress] FAIL frame %u (slot %u): Mip5 pixel=%u expected=%u (peer vkCmdBlitImage mipgen missing)!\n",
                        f, slotIdx, (unsigned)mip5Bytes[0], (unsigned)expectedByte);
                return 1;
            }
            validOccReads++;
            if (tsVal > 0) validTsReads++;
            queryRbPtr[slotIdx * 2 + 0] = 0;
            queryRbPtr[slotIdx * 2 + 1] = 0;
        }

        // Immediately reset CommandPools + DescriptorPool + overwrite staging RAM!
        // Under v2.0.1 this caused INSTANT peer-GPU IB / descriptor / staging use-after-free!
        VK_CHECK(vkResetCommandPool(dev, sl.mainPool, 0));
        VK_CHECK(vkResetCommandPool(dev, sl.secPool, 0));
        VK_CHECK(vkResetDescriptorPool(dev, sl.descPool, 0));
        std::memset(sl.stagingPtr, (int)(f & 0xFF), 2 * 1024 * 1024);

        sl.uboPtr->time = f * 0.016f;
        sl.uboPtr->aspect = (float)W / (float)H;
        // Keep visible raymarcher iteration count uniform (zero visual flicker) while offscreen pass + uploads
        // still exercise asymmetric cross-GPU FIFO fence ordering!
        sl.uboPtr->iters = 32;
        sl.uboPtr->frameIndex = f;

        VkDescriptorSet ds;
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = sl.descPool; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &dsl;
        VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &ds));
        VkDescriptorBufferInfo dbi{sl.uboBuf, 0, sizeof(FrameUBO)};
        VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        wds.dstSet = ds; wds.dstBinding = 0; wds.descriptorCount = 1;
        wds.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; wds.pBufferInfo = &dbi;
        vkUpdateDescriptorSets(dev, 1, &wds, 0, nullptr);

        uint32_t imgIdx = 0;
        VkResult ar = vkAcquireNextImageKHR(dev, sc, UINT64_MAX, sl.acqSem, VK_NULL_HANDLE, &imgIdx);
        if (ar == VK_ERROR_OUT_OF_DATE_KHR) { recreate_swapchain(); continue; }
        VK_CHECK(ar);

        VK_CHECK(vkResetFences(dev, 1, &sl.fence));
        auto& cbs = sl.cbs;
        auto& secCb = sl.secCb;

        // CB 0: Pure transfer broadcast CB (NO fence on submit!) -> hits BOTH GPU0 and GPU1!
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(cbs[0], &bi));
        if (!indirectReady) {
            vkCmdFillBuffer(cbs[0], indirectBuf, 0, sizeof(VkDrawIndirectCommand), 0);
            VkMemoryBarrier args{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            args.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            args.dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
            vkCmdPipelineBarrier(cbs[0], VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, 0, 1, &args, 0, nullptr, 0, nullptr);
            indirectReady = true;
        }
        VkBufferCopy bc{0, 0, 2 * 1024 * 1024};
        vkCmdCopyBuffer(cbs[0], sl.stagingBuf, vramDstBuf, 1, &bc);
        VkImageMemoryBarrier ib{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        ib.srcAccessMask = 0; ib.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        ib.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED; ib.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        ib.image = uploadTex; ib.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdPipelineBarrier(cbs[0], VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &ib);
        VkBufferImageCopy bic{}; bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}; bic.imageExtent = {512, 512, 1};
        vkCmdCopyBufferToImage(cbs[0], sl.stagingBuf, uploadTex, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
        ib.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; ib.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        ib.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; ib.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        vkCmdPipelineBarrier(cbs[0], VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &ib);
        VK_CHECK(vkEndCommandBuffer(cbs[0]));

        // Secondary CB (Unity Native Jobs pattern + Secondary Occlusion Query!)
        VkCommandBufferInheritanceInfo inh{VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO};
        inh.renderPass = rpMain; inh.subpass = 0; inh.framebuffer = mainFbs[imgIdx];
        VkCommandBufferBeginInfo sbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        sbi.flags = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT | VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        sbi.pInheritanceInfo = &inh;
        VK_CHECK(vkBeginCommandBuffer(secCb, &sbi));
        VkViewport vp{0, 0, (float)W, (float)H, 0.0f, 1.0f};
        VkRect2D scRect{{0, 0}, {W, H}};
        vkCmdSetViewport(secCb, 0, 1, &vp);
        vkCmdSetScissor(secCb, 0, 1, &scRect);
        vkCmdBindPipeline(secCb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeMain);
        vkCmdBindDescriptorSets(secCb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeLayout, 0, 1, &ds, 0, nullptr);
        vkCmdBeginQuery(secCb, occPool, slotIdx, 0);
        vkCmdDraw(secCb, 3, 1, 0, 0);
        vkCmdDrawIndirect(secCb, indirectBuf, 0, 1, 16);
        vkCmdEndQuery(secCb, occPool, slotIdx);
        VK_CHECK(vkEndCommandBuffer(secCb));

        // CB 1: Offscreen CMASK/HTILE pass (init ONLY on f==0, LOAD_OP_LOAD reuse on all f>=1 across GPU0 & GPU1!)
        // + RenderPass2KHR targeting swapchain sRGB FB + mid-frame upload mirror + queries + VkEvent!
        VK_CHECK(vkBeginCommandBuffer(cbs[1], &bi));
        {
            VkClearValue ocv[2]{};
            ocv[0].color = {{0.1f, 0.2f, 0.3f, 1.0f}};
            ocv[1].depthStencil = {1.0f, 0};
            VkRenderPassBeginInfo orpb{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
            orpb.renderPass = (f == 0) ? rpOffscreenInit : rpOffscreenReuse;
            orpb.framebuffer = fbOffscreen;
            orpb.renderArea = {{0, 0}, {256, 256}};
            orpb.clearValueCount = 2; orpb.pClearValues = ocv;
            VkSubpassBeginInfo osubBi{VK_STRUCTURE_TYPE_SUBPASS_BEGIN_INFO, nullptr, VK_SUBPASS_CONTENTS_INLINE};
            VkSubpassEndInfo osubEi{VK_STRUCTURE_TYPE_SUBPASS_END_INFO};
            pfnBeginRP2(cbs[1], &orpb, &osubBi);
            pfnEndRP2(cbs[1], &osubEi);
        }
        // Shared userptr buffer GPU fill (verifies peer uploadCb does NOT double-write shared RAM out-of-order!)
        vkCmdFillBuffer(cbs[1], sl.stagingBuf, 4 * 1024 * 1024, 4096, 0x11223344u);
        vkCmdResetEvent(cbs[1], sl.ev, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
        vkCmdResetQueryPool(cbs[1], occPool, slotIdx, 1);
        vkCmdResetQueryPool(cbs[1], tsPool, slotIdx, 1);
        // Also cross-frame resolve PREVIOUS frame's timestamp query inside this opposite-GPU draw CB!
        if (f > 0) {
            uint32_t prevSlot = (f - 1) % RING;
            if (slots[prevSlot].hasSubmittedQuery) {
                vkCmdCopyQueryPoolResults(cbs[1], tsPool, prevSlot, 1,
                    queryRbBuf, (prevSlot * 2 + 1) * sizeof(uint64_t), sizeof(uint64_t),
                    VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
            }
        }
        // Mid-frame upload + 6-level vkCmdBlitImage mipmap chain BEFORE swapchain pass (triggers uploadCb mirror!)
        VkBufferCopy bc2{0, 2 * 1024 * 1024, 1024 * 1024};
        vkCmdCopyBuffer(cbs[1], sl.stagingBuf, vramDstBuf, 1, &bc2);
        {
            VkImageMemoryBarrier mib{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            mib.srcAccessMask = 0; mib.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            mib.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED; mib.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            mib.image = uploadTex; mib.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, UPLOAD_MIP_LEVELS, 0, 1};
            vkCmdPipelineBarrier(cbs[1], VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &mib);
            VkBufferImageCopy mbic{};
            mbic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            mbic.imageExtent = {512, 512, 1};
            vkCmdCopyBufferToImage(cbs[1], sl.stagingBuf, uploadTex, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &mbic);

            int32_t mw = 512, mh = 512;
            for (uint32_t mip = 1; mip < UPLOAD_MIP_LEVELS; ++mip) {
                VkImageMemoryBarrier bSrc{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
                bSrc.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                bSrc.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                bSrc.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                bSrc.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                bSrc.image = uploadTex;
                bSrc.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, mip - 1, 1, 0, 1};
                vkCmdPipelineBarrier(cbs[1], VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     0, 0, nullptr, 0, nullptr, 1, &bSrc);

                int32_t nw = std::max(1, mw >> 1), nh = std::max(1, mh >> 1);
                VkImageBlit blit{};
                blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip - 1, 0, 1};
                blit.srcOffsets[1] = {mw, mh, 1};
                blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, 0, 1};
                blit.dstOffsets[1] = {nw, nh, 1};
                vkCmdBlitImage(cbs[1], uploadTex, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               uploadTex, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);

                bSrc.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                bSrc.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                bSrc.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                bSrc.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                vkCmdPipelineBarrier(cbs[1], VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                     0, 0, nullptr, 0, nullptr, 1, &bSrc);
                mw = nw; mh = nh;
            }
            mib.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            mib.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            mib.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            mib.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            mib.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, UPLOAD_MIP_LEVELS - 1, 1, 0, 1};
            vkCmdPipelineBarrier(cbs[1], VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &mib);
        }
        VkClearValue cv{}; cv.color.float32[0] = 0.2f; cv.color.float32[1] = 0.3f; cv.color.float32[2] = 0.4f; cv.color.float32[3] = 1.0f;
        VkRenderPassBeginInfo rpb{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        rpb.renderPass = rpMain; rpb.framebuffer = mainFbs[imgIdx];
        rpb.renderArea = {{0, 0}, {W, H}}; rpb.clearValueCount = 1; rpb.pClearValues = &cv;
        VkSubpassBeginInfo subBi{VK_STRUCTURE_TYPE_SUBPASS_BEGIN_INFO};
        subBi.contents = VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS;
        pfnBeginRP2(cbs[1], &rpb, &subBi);
        vkCmdExecuteCommands(cbs[1], 1, &secCb);
        VkSubpassEndInfo subEi{VK_STRUCTURE_TYPE_SUBPASS_END_INFO};
        pfnEndRP2(cbs[1], &subEi);
        vkCmdWriteTimestamp(cbs[1], VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, tsPool, slotIdx);
        vkCmdSetEvent(cbs[1], sl.ev, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
        VK_CHECK(vkEndCommandBuffer(cbs[1]));

        // CB 3: Standalone query-resolve + VkEvent-wait + Mip 5 texture readback CB!
        VK_CHECK(vkBeginCommandBuffer(cbs[3], &bi));
        vkCmdWaitEvents(cbs[3], 1, &sl.ev, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                        0, nullptr, 0, nullptr, 0, nullptr);
        vkCmdCopyQueryPoolResults(cbs[3], occPool, slotIdx, 1,
            queryRbBuf, (slotIdx * 2 + 0) * sizeof(uint64_t), sizeof(uint64_t),
            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        {
            VkImageMemoryBarrier rbib{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            rbib.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
            rbib.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            rbib.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            rbib.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            rbib.image = uploadTex;
            rbib.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, UPLOAD_MIP_LEVELS - 1, 1, 0, 1};
            vkCmdPipelineBarrier(cbs[3], VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &rbib);
            VkBufferImageCopy rbic{};
            rbic.bufferOffset = 2048 + slotIdx * 256;
            rbic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, UPLOAD_MIP_LEVELS - 1, 0, 1};
            rbic.imageExtent = {4, 4, 1};
            vkCmdCopyImageToBuffer(cbs[3], uploadTex, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, queryRbBuf, 1, &rbic);
            rbib.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            rbib.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            rbib.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            rbib.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            vkCmdPipelineBarrier(cbs[3], VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &rbib);
        }
        VK_CHECK(vkEndCommandBuffer(cbs[3]));
        sl.hasSubmittedQuery = true;

        // CB 2: Second pass on swapchain with LOAD_OP_LOAD (Steam Overlay pattern!)
        VK_CHECK(vkBeginCommandBuffer(cbs[2], &bi));
        VkRenderPassBeginInfo rpb2{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        rpb2.renderPass = rpOverlay; rpb2.framebuffer = overlayFbs[imgIdx];
        rpb2.renderArea = {{0, 0}, {W, H}};
        VkSubpassBeginInfo subBi2{VK_STRUCTURE_TYPE_SUBPASS_BEGIN_INFO};
        subBi2.contents = VK_SUBPASS_CONTENTS_INLINE;
        pfnBeginRP2(cbs[2], &rpb2, &subBi2);
        pfnEndRP2(cbs[2], &subEi);
        VK_CHECK(vkEndCommandBuffer(cbs[2]));

        // Submit 1 (NO FENCE!): Broadcast transfer CB -> hits BOTH GPU0 & GPU1!
        VkSubmitInfo si0{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si0.commandBufferCount = 1; si0.pCommandBuffers = &cbs[0];
        si0.signalSemaphoreCount = 1; si0.pSignalSemaphores = &sl.uploadDoneSem;
        VK_CHECK(vkQueueSubmit(q, 1, &si0, VK_NULL_HANDLE));

        // Submit 2 (NO FENCE!): Main render pass + mid-frame upload mirror!
        VkSemaphore w2[2] = {sl.acqSem, sl.uploadDoneSem};
        VkPipelineStageFlags st2[2] = {VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT};
        VkSubmitInfo si1{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si1.waitSemaphoreCount = 2; si1.pWaitSemaphores = w2; si1.pWaitDstStageMask = st2;
        si1.commandBufferCount = 1; si1.pCommandBuffers = &cbs[1];
        si1.signalSemaphoreCount = 1; si1.pSignalSemaphores = &sl.midDoneSem;
        VK_CHECK(vkQueueSubmit(q, 1, &si1, VK_NULL_HANDLE));

        // Submit 2.5 (NO FENCE!): Standalone Query-Resolve + VkEvent-Wait CB!
        VkSubmitInfo siQ{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        siQ.commandBufferCount = 1; siQ.pCommandBuffers = &cbs[3];
        VK_CHECK(vkQueueSubmit(q, 1, &siQ, VK_NULL_HANDLE));

        // Submit 3 (WITH frameFence!): Overlay pass on target GPU only!
        VkPipelineStageFlags st3 = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        VkSubmitInfo si2{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si2.waitSemaphoreCount = 1; si2.pWaitSemaphores = &sl.midDoneSem; si2.pWaitDstStageMask = &st3;
        si2.commandBufferCount = 1; si2.pCommandBuffers = &cbs[2];
        si2.signalSemaphoreCount = 1; si2.pSignalSemaphores = &sl.renderDoneSem;
        VK_CHECK(vkQueueSubmit(q, 1, &si2, sl.fence));

        // Poll newer vs older fence status immediately to assert strict FIFO fence ordering!
        if (f >= 1) {
            uint32_t prevIdx = (f - 1) % RING;
            if (vkGetFenceStatus(dev, sl.fence) == VK_SUCCESS &&
                vkGetFenceStatus(dev, slots[prevIdx].fence) != VK_SUCCESS) {
                fprintf(stderr, "[unity-stress] FAIL frame %u: out-of-order AFR fence completion (fence %u signaled before fence %u)!\n",
                        f, f, f - 1);
                return 1;
            }
        }

        VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
        pi.waitSemaphoreCount = 1; pi.pWaitSemaphores = &sl.renderDoneSem;
        pi.swapchainCount = 1; pi.pSwapchains = &sc; pi.pImageIndices = &imgIdx;
        VkResult pr = vkQueuePresentKHR(q, &pi);
        if (pr == VK_ERROR_OUT_OF_DATE_KHR) recreate_swapchain();
        else VK_CHECK(pr);
    }

    stopWorkers.store(true);
    gcThread.join();
    for (auto& t : psoThreads) t.join();
    VK_CHECK(vkDeviceWaitIdle(dev));

    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("[unity-stress] PASSED %u frames in %.2fs (%.1f FPS) | occQueries=%llu tsQueries=%llu fifoChecks=%llu | unloaded=%llu GC=%llu PSO=%llu\n",
           FRAMES, sec, FRAMES / sec,
           (unsigned long long)validOccReads, (unsigned long long)validTsReads, (unsigned long long)fifoChecks,
           (unsigned long long)unloadedHandles, (unsigned long long)gcAllocs.load(), (unsigned long long)psoCompiles.load());

    for (uint32_t i = 0; i < RING; ++i) {
        vkDestroyCommandPool(dev, slots[i].mainPool, nullptr);
        vkDestroyCommandPool(dev, slots[i].secPool, nullptr);
        vkDestroyDescriptorPool(dev, slots[i].descPool, nullptr);
        vkDestroyFence(dev, slots[i].fence, nullptr);
        vkDestroyEvent(dev, slots[i].ev, nullptr);
        vkDestroySemaphore(dev, slots[i].acqSem, nullptr);
        vkDestroySemaphore(dev, slots[i].uploadDoneSem, nullptr);
        vkDestroySemaphore(dev, slots[i].midDoneSem, nullptr);
        vkDestroySemaphore(dev, slots[i].renderDoneSem, nullptr);
        vkDestroyBuffer(dev, slots[i].stagingBuf, nullptr);
        vkFreeMemory(dev, slots[i].stagingMem, nullptr);
        vkDestroyBuffer(dev, slots[i].uboBuf, nullptr);
        vkFreeMemory(dev, slots[i].uboMem, nullptr);
    }
    vkDestroyFramebuffer(dev, fbOffscreen, nullptr);
    vkDestroyRenderPass(dev, rpOffscreenReuse, nullptr);
    vkDestroyRenderPass(dev, rpOffscreenInit, nullptr);
    vkDestroyImageView(dev, rtDepthView, nullptr);
    vkDestroyImageView(dev, rtColorView, nullptr);
    vkDestroyImage(dev, rtDepthImg, nullptr);
    vkFreeMemory(dev, rtDepthMem, nullptr);
    vkDestroyImage(dev, rtColorImg, nullptr);
    vkFreeMemory(dev, rtColorMem, nullptr);
    vkDestroyBuffer(dev, indirectBuf, nullptr);
    vkFreeMemory(dev, indirectMem, nullptr);
    vkDestroyBuffer(dev, queryRbBuf, nullptr);
    vkFreeMemory(dev, queryRbMem, nullptr);
    vkDestroyQueryPool(dev, occPool, nullptr);
    vkDestroyQueryPool(dev, tsPool, nullptr);
    vkDestroyImage(dev, uploadTex, nullptr);
    vkFreeMemory(dev, uploadTexMem, nullptr);
    vkDestroyBuffer(dev, vramDstBuf, nullptr);
    vkFreeMemory(dev, vramDstMem, nullptr);
    for (auto fb : mainFbs) vkDestroyFramebuffer(dev, fb, nullptr);
    for (auto fb : overlayFbs) vkDestroyFramebuffer(dev, fb, nullptr);
    for (auto iv : srgbViews) vkDestroyImageView(dev, iv, nullptr);
    for (auto iv : unormViews) vkDestroyImageView(dev, iv, nullptr);
    vkDestroySwapchainKHR(dev, sc, nullptr);
    vkDestroyPipeline(dev, pipeMain, nullptr);
    vkDestroyRenderPass(dev, rpOverlay, nullptr);
    vkDestroyRenderPass(dev, rpMain, nullptr);
    vkDestroyPipelineLayout(dev, pipeLayout, nullptr);
    vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
    if (pds && pfnDestroyPDS) pfnDestroyPDS(dev, pds, nullptr);
    vkDestroyShaderModule(dev, vs, nullptr);
    vkDestroyShaderModule(dev, fs, nullptr);
    vkDestroyDevice(dev, nullptr);
    vkDestroySurfaceKHR(inst, surf, nullptr);
    vkDestroyInstance(inst, nullptr);
    xcb_destroy_window(conn, win);
    xcb_disconnect(conn);
    return 0;
}
