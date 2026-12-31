#include <vulkan/vulkan.h>
#include <vulkan/vk_icd.h>
#include <dlfcn.h>
#include <unistd.h>
#include <sys/mman.h>
#include <smmintrin.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <fstream>
#include <chrono>
#include <thread>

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

static int run_suite(uint32_t W, uint32_t H, uint32_t ITERS, const char* label) {
    printf("\n================================================================================\n");
    printf("  CLEVER XFER PROBE [%s]: %ux%u BGRA8 (%.2f MB), shader iters=%u\n",
           label, W, H, (W * H * 4.0) / 1e6, ITERS);
    printf("================================================================================\n");

    void* lib = dlopen("/usr/lib/libvulkan_radeon.so", RTLD_NOW | RTLD_LOCAL);
    auto pGipa = (PFN_vkGetInstanceProcAddr)dlsym(lib, "vk_icdGetInstanceProcAddr");
    auto pCreateInst = (PFN_vkCreateInstance)pGipa(VK_NULL_HANDLE, "vkCreateInstance");
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO}; app.apiVersion = VK_API_VERSION_1_3;
    const char* iexts[] = {
        VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME,
        VK_KHR_EXTERNAL_MEMORY_CAPABILITIES_EXTENSION_NAME,
        VK_KHR_EXTERNAL_SEMAPHORE_CAPABILITIES_EXTENSION_NAME
    };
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
        if (pci.pciBus == 6) pds[0] = rawPds[i];
        else if (pci.pciBus == 2) pds[1] = rawPds[i];
    }

    const char* dexts[] = {
        VK_KHR_EXTERNAL_MEMORY_EXTENSION_NAME,
        VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME,
        VK_KHR_EXTERNAL_SEMAPHORE_EXTENSION_NAME,
        VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME,
    };
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = 0; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 4; dci.ppEnabledExtensionNames = dexts;

    VkDevice dev[2]; VkQueue q[2];
    for (int g = 0; g < 2; ++g) {
        VK_CHECK(pCreateDev(pds[g], &dci, nullptr, &dev[g]));
        ((PFN_vkGetDeviceQueue)pGdpa(dev[g], "vkGetDeviceQueue"))(dev[g], 0, 0, &q[g]);
    }
    #define F(n, g) ((PFN_##n)pGdpa(dev[g], #n))

    const size_t RAW_BYTES = (size_t)W * H * 4;
    const size_t BUF_2M = align_up(RAW_BYTES, 2 * 1024 * 1024);

    VkCommandPool pool[2]; VkFence fence[2];
    VkSemaphore sem1[8], sem0[8];
    VkExportSemaphoreCreateInfo esci{VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO};
    esci.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
    VkSemaphoreCreateInfo sci1{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &esci};
    VkSemaphoreCreateInfo sci0{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};

    for (int g = 0; g < 2; ++g) {
        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT; cpci.queueFamilyIndex = 0;
        VK_CHECK(F(vkCreateCommandPool, g)(dev[g], &cpci, nullptr, &pool[g]));
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VK_CHECK(F(vkCreateFence, g)(dev[g], &fci, nullptr, &fence[g]));
    }
    for (int i = 0; i < 8; ++i) {
        VK_CHECK(F(vkCreateSemaphore, 1)(dev[1], &sci1, nullptr, &sem1[i]));
        VK_CHECK(F(vkCreateSemaphore, 0)(dev[0], &sci0, nullptr, &sem0[i]));
    }

    auto alloc_cb = [&](int g) {
        VkCommandBuffer cb = VK_NULL_HANDLE;
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = pool[g]; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
        F(vkAllocateCommandBuffers, g)(dev[g], &cbai, &cb);
        return cb;
    };

    // Quick test: CPU MOVNTDQA speed reading from GPU1 BAR3 (only once, on first suite)
    if (W == 1920 && ITERS == 128) {
        VkBuffer bBar; VkDeviceMemory mBar;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = RAW_BYTES; bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VK_CHECK(F(vkCreateBuffer, 1)(dev[1], &bci, nullptr, &bBar));
        VkMemoryRequirements mr{}; F(vkGetBufferMemoryRequirements, 1)(dev[1], bBar, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size; mai.memoryTypeIndex = 3; // VRAM BAR (WC)
        VK_CHECK(F(vkAllocateMemory, 1)(dev[1], &mai, nullptr, &mBar));
        VK_CHECK(F(vkBindBufferMemory, 1)(dev[1], bBar, mBar, 0));
        void* barPtr = nullptr;
        VK_CHECK(F(vkMapMemory, 1)(dev[1], mBar, 0, RAW_BYTES, 0, &barPtr));
        void* dstRam = nullptr; posix_memalign(&dstRam, 64, RAW_BYTES);
        memset(dstRam, 0, RAW_BYTES);

        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 4; ++it) {
            const __m128i* s = (const __m128i*)barPtr;
            __m128i* d = (__m128i*)dstRam;
            size_t n = RAW_BYTES / 16;
            for (size_t i = 0; i < n; i += 4) {
                __m128i v0 = _mm_stream_load_si128((__m128i*)(s + i + 0));
                __m128i v1 = _mm_stream_load_si128((__m128i*)(s + i + 1));
                __m128i v2 = _mm_stream_load_si128((__m128i*)(s + i + 2));
                __m128i v3 = _mm_stream_load_si128((__m128i*)(s + i + 3));
                _mm_store_si128(d + i + 0, v0); _mm_store_si128(d + i + 1, v1);
                _mm_store_si128(d + i + 2, v2); _mm_store_si128(d + i + 3, v3);
            }
        }
        double bar1t = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 4.0;
        printf("[CPU BAR3 MOVNTDQA 1-thread] %.2f ms (%.2f GB/s)\n", bar1t, RAW_BYTES / (bar1t * 1e6));

        // 4-thread MOVNTDQA from BAR3
        auto t1 = std::chrono::steady_clock::now();
        for (int it = 0; it < 4; ++it) {
            std::thread th[4];
            size_t chunk = (RAW_BYTES / 16) / 4;
            for (int t = 0; t < 4; ++t) {
                th[t] = std::thread([&, t]() {
                    const __m128i* s = (const __m128i*)barPtr + t * chunk;
                    __m128i* d = (__m128i*)dstRam + t * chunk;
                    for (size_t i = 0; i < chunk; i += 4) {
                        __m128i v0 = _mm_stream_load_si128((__m128i*)(s + i + 0));
                        __m128i v1 = _mm_stream_load_si128((__m128i*)(s + i + 1));
                        __m128i v2 = _mm_stream_load_si128((__m128i*)(s + i + 2));
                        __m128i v3 = _mm_stream_load_si128((__m128i*)(s + i + 3));
                        _mm_store_si128(d + i + 0, v0); _mm_store_si128(d + i + 1, v1);
                        _mm_store_si128(d + i + 2, v2); _mm_store_si128(d + i + 3, v3);
                    }
                });
            }
            for (int t = 0; t < 4; ++t) th[t].join();
        }
        double bar4t = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count() / 4.0;
        printf("[CPU BAR3 MOVNTDQA 4-thread] %.2f ms (%.2f GB/s)\n\n", bar4t, RAW_BYTES / (bar4t * 1e6));
        free(dstRam);
    }

    // Build shared UBO + pipeline resources on both GPUs
    auto vspv = read_spv("build/shader.vert.spv");
    auto fspv = read_spv("build/shader.frag.spv");
    void* uboHost = mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    *(FrameUBO*)uboHost = {1.5f, (float)W / (float)H, ITERS, 1};

    VkRenderPass rp[2]; VkPipelineLayout pl[2]; VkDescriptorSet ds[2]; VkPipeline pipe[2];
    VkImage vramImg[2]; VkDeviceMemory vramMem[2]; VkFramebuffer vramFb[2];
    VkCommandBuffer cbVramRender[2];

    for (int g = 0; g < 2; ++g) {
        // UBO userptr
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
        att.format = VK_FORMAT_B8G8R8A8_UNORM; att.samples = VK_SAMPLE_COUNT_1_BIT;
        att.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE; att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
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
        VkPipelineColorBlendAttachmentState cba{}; cba.colorWriteMask = 0xF;
        VkPipelineColorBlendStateCreateInfo cbs{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
        VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        gpci.stageCount = 2; gpci.pStages = st; gpci.pVertexInputState = &vi; gpci.pInputAssemblyState = &ia;
        gpci.pViewportState = &vps; gpci.pRasterizationState = &rs; gpci.pMultisampleState = &ms;
        gpci.pColorBlendState = &cbs; gpci.layout = pl[g]; gpci.renderPass = rp[g];
        VK_CHECK(F(vkCreateGraphicsPipelines, g)(dev[g], VK_NULL_HANDLE, 1, &gpci, nullptr, &pipe[g]));

        // VRAM OPTIMAL image
        VkImageCreateInfo imci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        imci.imageType = VK_IMAGE_TYPE_2D; imci.format = VK_FORMAT_B8G8R8A8_UNORM;
        imci.extent = {W, H, 1}; imci.mipLevels = 1; imci.arrayLayers = 1;
        imci.samples = VK_SAMPLE_COUNT_1_BIT; imci.tiling = VK_IMAGE_TILING_OPTIMAL;
        imci.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        VK_CHECK(F(vkCreateImage, g)(dev[g], &imci, nullptr, &vramImg[g]));
        VkMemoryRequirements mr{}; F(vkGetImageMemoryRequirements, g)(dev[g], vramImg[g], &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; mai.allocationSize = mr.size; mai.memoryTypeIndex = 0;
        VK_CHECK(F(vkAllocateMemory, g)(dev[g], &mai, nullptr, &vramMem[g]));
        VK_CHECK(F(vkBindImageMemory, g)(dev[g], vramImg[g], vramMem[g], 0));

        VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        ivci.image = vramImg[g]; ivci.viewType = VK_IMAGE_VIEW_TYPE_2D; ivci.format = VK_FORMAT_B8G8R8A8_UNORM;
        ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkImageView iv; VK_CHECK(F(vkCreateImageView, g)(dev[g], &ivci, nullptr, &iv));
        VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        fbci.renderPass = rp[g]; fbci.attachmentCount = 1; fbci.pAttachments = &iv;
        fbci.width = W; fbci.height = H; fbci.layers = 1;
        VK_CHECK(F(vkCreateFramebuffer, g)(dev[g], &fbci, nullptr, &vramFb[g]));

        cbVramRender[g] = alloc_cb(g);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        F(vkBeginCommandBuffer, g)(cbVramRender[g], &bi);
        VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        rpbi.renderPass = rp[g]; rpbi.framebuffer = vramFb[g]; rpbi.renderArea = {{0, 0}, {W, H}};
        F(vkCmdBeginRenderPass, g)(cbVramRender[g], &rpbi, VK_SUBPASS_CONTENTS_INLINE);
        F(vkCmdBindPipeline, g)(cbVramRender[g], VK_PIPELINE_BIND_POINT_GRAPHICS, pipe[g]);
        F(vkCmdBindDescriptorSets, g)(cbVramRender[g], VK_PIPELINE_BIND_POINT_GRAPHICS, pl[g], 0, 1, &ds[g], 0, nullptr);
        F(vkCmdDraw, g)(cbVramRender[g], 3, 1, 0, 0);
        F(vkCmdEndRenderPass, g)(cbVramRender[g]);
        F(vkEndCommandBuffer, g)(cbVramRender[g]);
    }

    auto readback_vram0 = [&](std::vector<uint8_t>& out) {
        out.resize(RAW_BYTES);
        VkBuffer b; VkDeviceMemory m;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = RAW_BYTES; bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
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
        F(vkResetFences, 0)(dev[0], 1, &fence[0]);
        F(vkQueueSubmit, 0)(q[0], 1, &si, fence[0]);
        F(vkWaitForFences, 0)(dev[0], 1, &fence[0], VK_TRUE, UINT64_MAX);
        void* p = nullptr; F(vkMapMemory, 0)(dev[0], m, 0, RAW_BYTES, 0, &p);
        memcpy(out.data(), p, RAW_BYTES);
        F(vkUnmapMemory, 0)(dev[0], m);
    };

    // Measure GPU0 single render + capture ground-truth reference pixels!
    double singleGpuMs = 0.0;
    {
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cbVramRender[0];
        for (int i = 0; i < 4; ++i) {
            F(vkResetFences, 0)(dev[0], 1, &fence[0]); F(vkQueueSubmit, 0)(q[0], 1, &si, fence[0]);
            F(vkWaitForFences, 0)(dev[0], 1, &fence[0], VK_TRUE, UINT64_MAX);
        }
        auto t0 = std::chrono::steady_clock::now();
        const int N = 20;
        for (int i = 0; i < N; ++i) {
            F(vkResetFences, 0)(dev[0], 1, &fence[0]); F(vkQueueSubmit, 0)(q[0], 1, &si, fence[0]);
            F(vkWaitForFences, 0)(dev[0], 1, &fence[0], VK_TRUE, UINT64_MAX);
        }
        singleGpuMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / N;
    }
    std::vector<uint8_t> refPx;
    readback_vram0(refPx);
    printf("[0] Single D500 Native VRAM Render:                %6.2f ms/frame (%5.1f FPS)\n", singleGpuMs, 1000.0 / singleGpuMs);

    // =========================================================================
    // TEST 1: Current Driver (VRAM Render + 1-shot CopyImageToBuffer -> userptr -> CopyBufferToImage)
    // =========================================================================
    void* bufHost = nullptr; posix_memalign(&bufHost, 2*1024*1024, BUF_2M);
    madvise(bufHost, BUF_2M, MADV_HUGEPAGE); memset(bufHost, 0, BUF_2M);
    VkBuffer uBuf[2]; VkDeviceMemory uMem[2];
    for (int g = 0; g < 2; ++g) {
        VkExternalMemoryBufferCreateInfo ext{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
        ext.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &ext};
        bci.size = BUF_2M; bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VK_CHECK(F(vkCreateBuffer, g)(dev[g], &bci, nullptr, &uBuf[g]));
        VkImportMemoryHostPointerInfoEXT imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
        imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT; imp.pHostPointer = bufHost;
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &imp}; mai.allocationSize = BUF_2M; mai.memoryTypeIndex = 5;
        VK_CHECK(F(vkAllocateMemory, g)(dev[g], &mai, nullptr, &uMem[g]));
        VK_CHECK(F(vkBindBufferMemory, g)(dev[g], uBuf[g], uMem[g], 0));
    }

    auto make_strip_cbs = [&](int strips, std::vector<VkCommandBuffer>& outCbs, std::vector<VkCommandBuffer>& inCbs) {
        outCbs.resize(strips); inCbs.resize(strips);
        uint32_t sh = (H / strips) & ~1u;
        for (int s = 0; s < strips; ++s) {
            uint32_t y0 = s * sh;
            uint32_t h  = (s == strips - 1) ? (H - y0) : sh;
            outCbs[s] = alloc_cb(1); inCbs[s] = alloc_cb(0);
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            F(vkBeginCommandBuffer, 1)(outCbs[s], &bi);
            if (s == 0) {
                VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
                b.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT; b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                b.oldLayout = VK_IMAGE_LAYOUT_GENERAL; b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                b.image = vramImg[1]; b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                F(vkCmdPipelineBarrier, 1)(outCbs[s], VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
            }
            VkBufferImageCopy bic{};
            bic.bufferOffset = (VkDeviceSize)y0 * W * 4;
            bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            bic.imageOffset = {0, (int32_t)y0, 0}; bic.imageExtent = {W, h, 1};
            F(vkCmdCopyImageToBuffer, 1)(outCbs[s], vramImg[1], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, uBuf[1], 1, &bic);
            if (s == strips - 1) {
                VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
                b.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT; b.dstAccessMask = 0;
                b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL; b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
                b.image = vramImg[1]; b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                F(vkCmdPipelineBarrier, 1)(outCbs[s], VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
            }
            F(vkEndCommandBuffer, 1)(outCbs[s]);

            F(vkBeginCommandBuffer, 0)(inCbs[s], &bi);
            if (s == 0) {
                VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
                b.srcAccessMask = 0; b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED; b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                b.image = vramImg[0]; b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                F(vkCmdPipelineBarrier, 0)(inCbs[s], VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
            }
            F(vkCmdCopyBufferToImage, 0)(inCbs[s], uBuf[0], vramImg[0], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
            if (s == strips - 1) {
                VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
                b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; b.dstAccessMask = 0;
                b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
                b.image = vramImg[0]; b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                F(vkCmdPipelineBarrier, 0)(inCbs[s], VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
            }
            F(vkEndCommandBuffer, 0)(inCbs[s]);
        }
    };

    auto bench_stripped_afr = [&](const char* name, int strips) {
        std::vector<VkCommandBuffer> outCbs, inCbs;
        make_strip_cbs(strips, outCbs, inCbs);
        auto once = [&]() {
            VkSubmitInfo s0{VK_STRUCTURE_TYPE_SUBMIT_INFO}; s0.commandBufferCount = 1; s0.pCommandBuffers = &cbVramRender[0];
            F(vkQueueSubmit, 0)(q[0], 1, &s0, VK_NULL_HANDLE);
            for (int s = 0; s < strips; ++s) {
                VkCommandBuffer cbs1[2] = {cbVramRender[1], outCbs[0]};
                VkSubmitInfo s1{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                if (s == 0) { s1.commandBufferCount = 2; s1.pCommandBuffers = cbs1; }
                else { s1.commandBufferCount = 1; s1.pCommandBuffers = &outCbs[s]; }
                s1.signalSemaphoreCount = 1; s1.pSignalSemaphores = &sem1[s];
                F(vkQueueSubmit, 1)(q[1], 1, &s1, VK_NULL_HANDLE);

                VkSemaphoreGetFdInfoKHR gf{VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR};
                gf.semaphore = sem1[s]; gf.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
                int sfd = -1; F(vkGetSemaphoreFdKHR, 1)(dev[1], &gf, &sfd);
                VkImportSemaphoreFdInfoKHR imp{VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR};
                imp.semaphore = sem0[s]; imp.flags = VK_SEMAPHORE_IMPORT_TEMPORARY_BIT;
                imp.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT; imp.fd = sfd;
                F(vkImportSemaphoreFdKHR, 0)(dev[0], &imp);

                VkPipelineStageFlags ws = VK_PIPELINE_STAGE_TRANSFER_BIT;
                VkSubmitInfo sc0{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                sc0.waitSemaphoreCount = 1; sc0.pWaitSemaphores = &sem0[s]; sc0.pWaitDstStageMask = &ws;
                sc0.commandBufferCount = 1; sc0.pCommandBuffers = &inCbs[s];
                if (s == strips - 1) F(vkResetFences, 0)(dev[0], 1, &fence[0]);
                F(vkQueueSubmit, 0)(q[0], 1, &sc0, (s == strips - 1) ? fence[0] : VK_NULL_HANDLE);
            }
            F(vkWaitForFences, 0)(dev[0], 1, &fence[0], VK_TRUE, UINT64_MAX);
        };
        for (int i = 0; i < 4; ++i) once();
        auto t0 = std::chrono::steady_clock::now();
        const int N = 20;
        for (int i = 0; i < N; ++i) once();
        double msPair = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / N;
        std::vector<uint8_t> got; readback_vram0(got);
        bool exact = (memcmp(refPx.data(), got.data(), RAW_BYTES) == 0);
        printf("%-48s : %6.2f ms/pair -> %5.2f ms/f (%5.1f FPS, %.2fx) exact=%d\n",
               name, msPair, msPair / 2.0, 2000.0 / msPair, singleGpuMs / (msPair / 2.0), exact);
    };

    bench_stripped_afr("[1] Baseline AFR (VRAM + 1-strip userptr)", 1);
    bench_stripped_afr("[2] Pipelined AFR (VRAM + 4-strip userptr)", 4);

    // =========================================================================
    // TEST 3 & 4: DIRECT RENDER INTO USERPTR VkImage (LINEAR AND OPTIMAL!) -> ZERO GPU1 COPY PASS!!
    // =========================================================================
    auto test_direct_render_userptr = [&](const char* name, VkImageTiling tiling) {
        VkExternalMemoryImageCreateInfo extI{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO};
        extI.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        VkImageCreateInfo imci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, &extI};
        imci.imageType = VK_IMAGE_TYPE_2D; imci.format = VK_FORMAT_B8G8R8A8_UNORM;
        imci.extent = {W, H, 1}; imci.mipLevels = 1; imci.arrayLayers = 1;
        imci.samples = VK_SAMPLE_COUNT_1_BIT; imci.tiling = tiling;
        imci.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

        VkImage uImg[2] = {}; VkDeviceMemory uImgMem[2] = {};
        VkMemoryRequirements mr[2]{};
        for (int g = 0; g < 2; ++g) {
            if (F(vkCreateImage, g)(dev[g], &imci, nullptr, &uImg[g]) != VK_SUCCESS) {
                printf("%-48s : FAILED vkCreateImage\n", name); return;
            }
            F(vkGetImageMemoryRequirements, g)(dev[g], uImg[g], &mr[g]);
        }
        size_t allocSz = align_up(std::max(mr[0].size, mr[1].size), 2 * 1024 * 1024);
        void* imgHost = nullptr; posix_memalign(&imgHost, 2 * 1024 * 1024, allocSz);
        madvise(imgHost, allocSz, MADV_HUGEPAGE); memset(imgHost, 0, allocSz);

        for (int g = 0; g < 2; ++g) {
            VkMemoryHostPointerPropertiesEXT hp{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
            F(vkGetMemoryHostPointerPropertiesEXT, g)(dev[g], VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, imgHost, &hp);
            uint32_t bits = mr[g].memoryTypeBits & hp.memoryTypeBits;
            if (!bits) {
                printf("%-48s : NOT SUPPORTED (mrBits=0x%x hpBits=0x%x)\n", name, mr[g].memoryTypeBits, hp.memoryTypeBits);
                free(imgHost); return;
            }
            uint32_t mt = (bits & (1u << 5)) ? 5u : (uint32_t)__builtin_ctz(bits);
            VkImportMemoryHostPointerInfoEXT imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
            imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT; imp.pHostPointer = imgHost;
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &imp};
            mai.allocationSize = allocSz; mai.memoryTypeIndex = mt;
            VkResult r = F(vkAllocateMemory, g)(dev[g], &mai, nullptr, &uImgMem[g]);
            if (r != VK_SUCCESS) {
                printf("%-48s : FAILED vkAllocateMemory (%d)\n", name, (int)r);
                free(imgHost); return;
            }
            r = F(vkBindImageMemory, g)(dev[g], uImg[g], uImgMem[g], 0);
            if (r != VK_SUCCESS) {
                printf("%-48s : FAILED vkBindImageMemory (%d)\n", name, (int)r);
                free(imgHost); return;
            }
        }

        // Render pass on GPU1 targeting uImg[1] directly!
        VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        ivci.image = uImg[1]; ivci.viewType = VK_IMAGE_VIEW_TYPE_2D; ivci.format = VK_FORMAT_B8G8R8A8_UNORM;
        ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkImageView iv1;
        if (F(vkCreateImageView, 1)(dev[1], &ivci, nullptr, &iv1) != VK_SUCCESS) {
            printf("%-48s : FAILED vkCreateImageView\n", name); return;
        }
        VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        fbci.renderPass = rp[1]; fbci.attachmentCount = 1; fbci.pAttachments = &iv1;
        fbci.width = W; fbci.height = H; fbci.layers = 1;
        VkFramebuffer fb1;
        if (F(vkCreateFramebuffer, 1)(dev[1], &fbci, nullptr, &fb1) != VK_SUCCESS) {
            printf("%-48s : FAILED vkCreateFramebuffer\n", name); return;
        }

        // GPU1 CB: ONLY render directly into uImg[1] + flush cache (NO CopyImageToBuffer!)
        VkCommandBuffer cbG1 = alloc_cb(1);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        F(vkBeginCommandBuffer, 1)(cbG1, &bi);
        VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        rpbi.renderPass = rp[1]; rpbi.framebuffer = fb1; rpbi.renderArea = {{0, 0}, {W, H}};
        F(vkCmdBeginRenderPass, 1)(cbG1, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
        F(vkCmdBindPipeline, 1)(cbG1, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe[1]);
        F(vkCmdBindDescriptorSets, 1)(cbG1, VK_PIPELINE_BIND_POINT_GRAPHICS, pl[1], 0, 1, &ds[1], 0, nullptr);
        F(vkCmdDraw, 1)(cbG1, 3, 1, 0, 0);
        F(vkCmdEndRenderPass, 1)(cbG1);
        VkImageMemoryBarrier flush1{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        flush1.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT; flush1.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        flush1.oldLayout = VK_IMAGE_LAYOUT_GENERAL; flush1.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        flush1.image = uImg[1]; flush1.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        F(vkCmdPipelineBarrier, 1)(cbG1, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 0, nullptr, 1, &flush1);
        F(vkEndCommandBuffer, 1)(cbG1);

        // GPU0 CB: 1 single vkCmdCopyImage(uImg[0] -> vramImg[0]) at 8.5 GB/s!
        VkCommandBuffer cbG0 = alloc_cb(0);
        F(vkBeginCommandBuffer, 0)(cbG0, &bi);
        VkImageMemoryBarrier b0[2] = {
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_TRANSFER_READ_BIT,
             VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
             uImg[0], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
             VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
             vramImg[0], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
        };
        F(vkCmdPipelineBarrier, 0)(cbG0, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, b0);
        VkImageCopy ic{};
        ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        ic.extent = {W, H, 1};
        F(vkCmdCopyImage, 0)(cbG0, uImg[0], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, vramImg[0], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ic);
        b0[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL; b0[0].newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b0[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; b0[1].newLayout = VK_IMAGE_LAYOUT_GENERAL;
        F(vkCmdPipelineBarrier, 0)(cbG0, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 2, b0);
        F(vkEndCommandBuffer, 0)(cbG0);

        // Measure GPU1 direct render alone & GPU0 copy alone
        double g1Alone = 0.0, g0CopyAlone = 0.0;
        {
            VkSubmitInfo s1{VK_STRUCTURE_TYPE_SUBMIT_INFO}; s1.commandBufferCount = 1; s1.pCommandBuffers = &cbG1;
            for (int i = 0; i < 4; ++i) { F(vkResetFences, 1)(dev[1], 1, &fence[1]); F(vkQueueSubmit, 1)(q[1], 1, &s1, fence[1]); F(vkWaitForFences, 1)(dev[1], 1, &fence[1], VK_TRUE, UINT64_MAX); }
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 20; ++i) { F(vkResetFences, 1)(dev[1], 1, &fence[1]); F(vkQueueSubmit, 1)(q[1], 1, &s1, fence[1]); F(vkWaitForFences, 1)(dev[1], 1, &fence[1], VK_TRUE, UINT64_MAX); }
            g1Alone = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 20.0;

            VkSubmitInfo s0{VK_STRUCTURE_TYPE_SUBMIT_INFO}; s0.commandBufferCount = 1; s0.pCommandBuffers = &cbG0;
            for (int i = 0; i < 4; ++i) { F(vkResetFences, 0)(dev[0], 1, &fence[0]); F(vkQueueSubmit, 0)(q[0], 1, &s0, fence[0]); F(vkWaitForFences, 0)(dev[0], 1, &fence[0], VK_TRUE, UINT64_MAX); }
            auto t1 = std::chrono::steady_clock::now();
            for (int i = 0; i < 20; ++i) { F(vkResetFences, 0)(dev[0], 1, &fence[0]); F(vkQueueSubmit, 0)(q[0], 1, &s0, fence[0]); F(vkWaitForFences, 0)(dev[0], 1, &fence[0], VK_TRUE, UINT64_MAX); }
            g0CopyAlone = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count() / 20.0;
        }

        // Measure FULL End-to-End AFR!
        auto once = [&]() {
            VkSubmitInfo s0{VK_STRUCTURE_TYPE_SUBMIT_INFO}; s0.commandBufferCount = 1; s0.pCommandBuffers = &cbVramRender[0];
            VkSubmitInfo s1{VK_STRUCTURE_TYPE_SUBMIT_INFO}; s1.commandBufferCount = 1; s1.pCommandBuffers = &cbG1;
            s1.signalSemaphoreCount = 1; s1.pSignalSemaphores = &sem1[0];
            F(vkQueueSubmit, 0)(q[0], 1, &s0, VK_NULL_HANDLE);
            F(vkQueueSubmit, 1)(q[1], 1, &s1, VK_NULL_HANDLE);

            VkSemaphoreGetFdInfoKHR gf{VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR};
            gf.semaphore = sem1[0]; gf.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
            int sfd = -1; F(vkGetSemaphoreFdKHR, 1)(dev[1], &gf, &sfd);
            VkImportSemaphoreFdInfoKHR imp{VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR};
            imp.semaphore = sem0[0]; imp.flags = VK_SEMAPHORE_IMPORT_TEMPORARY_BIT;
            imp.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT; imp.fd = sfd;
            F(vkImportSemaphoreFdKHR, 0)(dev[0], &imp);

            VkPipelineStageFlags ws = VK_PIPELINE_STAGE_TRANSFER_BIT;
            VkSubmitInfo sc0{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            sc0.waitSemaphoreCount = 1; sc0.pWaitSemaphores = &sem0[0]; sc0.pWaitDstStageMask = &ws;
            sc0.commandBufferCount = 1; sc0.pCommandBuffers = &cbG0;
            F(vkResetFences, 0)(dev[0], 1, &fence[0]);
            F(vkQueueSubmit, 0)(q[0], 1, &sc0, fence[0]);
            F(vkWaitForFences, 0)(dev[0], 1, &fence[0], VK_TRUE, UINT64_MAX);
        };
        for (int i = 0; i < 4; ++i) once();
        auto t0 = std::chrono::steady_clock::now();
        const int N = 20;
        for (int i = 0; i < N; ++i) once();
        double msPair = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / N;
        std::vector<uint8_t> got; readback_vram0(got);
        bool exact = (memcmp(refPx.data(), got.data(), RAW_BYTES) == 0);
        printf("%-48s : %6.2f ms/pair -> %5.2f ms/f (%5.1f FPS, %.2fx) [g1=%.2fms g0copy=%.2fms] exact=%d\n",
               name, msPair, msPair / 2.0, 2000.0 / msPair, singleGpuMs / (msPair / 2.0), g1Alone, g0CopyAlone, exact);
    };

    test_direct_render_userptr("[3] DIRECT RENDER -> USERPTR LINEAR VkImage!", VK_IMAGE_TILING_LINEAR);
    test_direct_render_userptr("[4] DIRECT RENDER -> USERPTR OPTIMAL VkImage!", VK_IMAGE_TILING_OPTIMAL);

    return 0;
}

int main() {
    // 1. Heavy 1080p (~30 ms/frame single GPU -> 65+ FPS AFR)
    run_suite(1920, 1080, 128, "1080p Heavy Shader");
    // 2. High-FPS 1080p (~7-8 ms/frame single GPU -> ~130-240 FPS, like Combat Master!)
    run_suite(1920, 1080, 24,  "1080p High-FPS Game (~130->240 FPS)");
    // 3. Heavy 1440p (~27 ms/frame single GPU)
    run_suite(2560, 1440, 64,  "1440p Heavy Shader");
    // 4. High-FPS 1440p (~10 ms/frame single GPU -> ~100->180 FPS, like Combat Master 1440p!)
    run_suite(2560, 1440, 16,  "1440p High-FPS Game (~100->180 FPS)");
    return 0;
}
