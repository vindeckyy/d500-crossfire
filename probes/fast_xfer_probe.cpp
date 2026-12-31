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
#include <string>
#include <algorithm>

#define VK_CHECK(expr) do { \
    VkResult _r = (expr); \
    if (_r != VK_SUCCESS) { fprintf(stderr, "VK_CHECK fail line %d: %s -> %d\n", __LINE__, #expr, (int)_r); return 1; } \
} while(0)

struct FrameUBO { float time; float aspect; uint32_t iters; uint32_t frameIndex; };

static std::vector<uint32_t> read_spv(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { fprintf(stderr, "Failed to open %s\n", path); exit(1); }
    size_t sz = (size_t)f.tellg(); f.seekg(0);
    std::vector<uint32_t> d((sz + 3) / 4);
    f.read((char*)d.data(), sz);
    return d;
}

static size_t align_up(size_t v, size_t a) { return (v + a - 1) & ~(a - 1); }

static uint64_t check_anon_hugepages_kb(void* ptr) {
    FILE* f = fopen("/proc/self/smaps", "r");
    if (!f) return 0;
    uintptr_t addr = (uintptr_t)ptr;
    char line[512];
    bool inVma = false;
    uint64_t kb = 0;
    while (fgets(line, sizeof(line), f)) {
        uintptr_t lo = 0, hi = 0;
        if (sscanf(line, "%lx-%lx ", &lo, &hi) == 2) {
            inVma = (addr >= lo && addr < hi);
        } else if (inVma && strncmp(line, "AnonHugePages:", 14) == 0) {
            sscanf(line + 14, "%lu", &kb);
            break;
        }
    }
    fclose(f);
    return kb;
}

static int run_benchmarks(uint32_t W, uint32_t H, uint32_t ITERS) {
    printf("\n================================================================================\n");
    printf("  FAST CROSS-GPU TRANSFER PROBE: %ux%u BGRA8 (%.2f MB), shader iters=%u\n",
           W, H, (W * H * 4.0) / (1024.0 * 1024.0), ITERS);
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
    auto pGetPDMem = (PFN_vkGetPhysicalDeviceMemoryProperties)pGipa(inst, "vkGetPhysicalDeviceMemoryProperties");
    auto pCreateDev = (PFN_vkCreateDevice)pGipa(inst, "vkCreateDevice");
    auto pGdpa = (PFN_vkGetDeviceProcAddr)pGipa(inst, "vkGetDeviceProcAddr");

    uint32_t cnt = 4; VkPhysicalDevice rawPds[4]; VK_CHECK(pEnumPD(inst, &cnt, rawPds));
    VkPhysicalDevice pds[2] = {rawPds[0], rawPds[1]};
    // Put PCI bus 6 (display) as GPU0, PCI bus 2 as GPU1
    for (uint32_t i = 0; i < cnt; ++i) {
        VkPhysicalDevicePCIBusInfoPropertiesEXT pci{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT};
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &pci};
        pGetPDProps2(rawPds[i], &p2);
        if (pci.pciBus == 6) pds[0] = rawPds[i];
        else if (pci.pciBus == 2) pds[1] = rawPds[i];
    }

    VkPhysicalDeviceMemoryProperties mp[2];
    pGetPDMem(pds[0], &mp[0]); pGetPDMem(pds[1], &mp[1]);

    const char* dexts[] = {
        VK_KHR_EXTERNAL_MEMORY_EXTENSION_NAME,
        VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
        VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME,
        VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME,
        VK_KHR_EXTERNAL_SEMAPHORE_EXTENSION_NAME,
        VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME,
    };
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = 0; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 6; dci.ppEnabledExtensionNames = dexts;

    VkDevice dev[2], xferDev0;
    VkQueue q[2], xferQ0;
    for (int g = 0; g < 2; ++g) {
        VK_CHECK(pCreateDev(pds[g], &dci, nullptr, &dev[g]));
        ((PFN_vkGetDeviceQueue)pGdpa(dev[g], "vkGetDeviceQueue"))(dev[g], 0, 0, &q[g]);
    }
    VK_CHECK(pCreateDev(pds[0], &dci, nullptr, &xferDev0));
    ((PFN_vkGetDeviceQueue)pGdpa(xferDev0, "vkGetDeviceQueue"))(xferDev0, 0, 0, &xferQ0);

    #define F(n, d) ((PFN_##n)pGdpa(d, #n))

    const size_t RAW_BYTES = (size_t)W * H * 4;
    const size_t FB_BYTES_4K = align_up(RAW_BYTES, 4096);
    const size_t FB_BYTES_2M = align_up(RAW_BYTES, 2 * 1024 * 1024);

    // Check which memory types userptr supports!
    {
        void* probePtr = nullptr;
        posix_memalign(&probePtr, 4096, 4096);
        memset(probePtr, 0, 4096);
        VkMemoryHostPointerPropertiesEXT hp{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
        F(vkGetMemoryHostPointerPropertiesEXT, dev[1])(dev[1], VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, probePtr, &hp);
        printf("GPU1 userptr memoryTypeBits = 0x%x:", hp.memoryTypeBits);
        for (uint32_t i = 0; i < mp[1].memoryTypeCount; ++i) {
            if (hp.memoryTypeBits & (1u << i)) {
                printf(" [type %u: flags=0x%x]", i, mp[1].memoryTypes[i].propertyFlags);
            }
        }
        printf("\n");
        free(probePtr);
    }

    // Create pure VRAM images + linear VRAM staging buffers + command pools + fences on GPU0 and GPU1
    VkImage vramImg[2];
    VkDeviceMemory vramImgMem[2];
    VkBuffer linVramBuf[2];
    VkDeviceMemory linVramMem[2];
    VkCommandPool pool[2];
    VkFence fence[2];

    for (int g = 0; g < 2; ++g) {
        VkImageCreateInfo imci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        imci.imageType = VK_IMAGE_TYPE_2D; imci.format = VK_FORMAT_B8G8R8A8_UNORM;
        imci.extent = {W, H, 1}; imci.mipLevels = 1; imci.arrayLayers = 1;
        imci.samples = VK_SAMPLE_COUNT_1_BIT; imci.tiling = VK_IMAGE_TILING_OPTIMAL;
        imci.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                     VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        VK_CHECK(F(vkCreateImage, dev[g])(dev[g], &imci, nullptr, &vramImg[g]));
        VkMemoryRequirements mr{}; F(vkGetImageMemoryRequirements, dev[g])(dev[g], vramImg[g], &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size; mai.memoryTypeIndex = 0; // pure DEVICE_LOCAL VRAM
        VK_CHECK(F(vkAllocateMemory, dev[g])(dev[g], &mai, nullptr, &vramImgMem[g]));
        VK_CHECK(F(vkBindImageMemory, dev[g])(dev[g], vramImg[g], vramImgMem[g], 0));

        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = FB_BYTES_4K;
        bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        VK_CHECK(F(vkCreateBuffer, dev[g])(dev[g], &bci, nullptr, &linVramBuf[g]));
        VkMemoryRequirements bmr{}; F(vkGetBufferMemoryRequirements, dev[g])(dev[g], linVramBuf[g], &bmr);
        mai.allocationSize = bmr.size; mai.memoryTypeIndex = 0;
        VK_CHECK(F(vkAllocateMemory, dev[g])(dev[g], &mai, nullptr, &linVramMem[g]));
        VK_CHECK(F(vkBindBufferMemory, dev[g])(dev[g], linVramBuf[g], linVramMem[g], 0));

        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = 0;
        VK_CHECK(F(vkCreateCommandPool, dev[g])(dev[g], &cpci, nullptr, &pool[g]));
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VK_CHECK(F(vkCreateFence, dev[g])(dev[g], &fci, nullptr, &fence[g]));
    }

    // Build real render pass & raymarcher pipeline on GPU0 and GPU1 so we also measure realistic VRAM image content + parallel AFR!
    auto vspv = read_spv("build/shader.vert.spv");
    auto fspv = read_spv("build/shader.frag.spv");
    VkCommandBuffer cbRender[2];
    void* uboHost = mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    *(FrameUBO*)uboHost = {1.5f, (float)W / (float)H, ITERS, 1};

    auto import_userptr_buf = [&](int g, void* ptr, size_t bytes, uint32_t preferMtype, VkBufferUsageFlags usage,
                                  VkBuffer& outBuf, VkDeviceMemory& outMem, uint32_t* chosenMt = nullptr) -> VkResult {
        VkExternalMemoryBufferCreateInfo ext{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
        ext.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &ext};
        bci.size = bytes; bci.usage = usage;
        VkResult r = F(vkCreateBuffer, dev[g])(dev[g], &bci, nullptr, &outBuf);
        if (r != VK_SUCCESS) return r;
        VkMemoryRequirements mr{}; F(vkGetBufferMemoryRequirements, dev[g])(dev[g], outBuf, &mr);
        VkMemoryHostPointerPropertiesEXT hp{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
        r = F(vkGetMemoryHostPointerPropertiesEXT, dev[g])(dev[g], VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, ptr, &hp);
        if (r != VK_SUCCESS) return r;
        uint32_t bits = mr.memoryTypeBits & hp.memoryTypeBits;
        uint32_t mt = (bits & (1u << preferMtype)) ? preferMtype : (uint32_t)__builtin_ctz(bits);
        if (chosenMt) *chosenMt = mt;
        VkImportMemoryHostPointerInfoEXT imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
        imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        imp.pHostPointer = ptr;
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &imp};
        mai.allocationSize = bytes; mai.memoryTypeIndex = mt;
        r = F(vkAllocateMemory, dev[g])(dev[g], &mai, nullptr, &outMem);
        if (r != VK_SUCCESS) return r;
        return F(vkBindBufferMemory, dev[g])(dev[g], outBuf, outMem, 0);
    };

    for (int g = 0; g < 2; ++g) {
        VkBuffer uboBuf; VkDeviceMemory uboMem;
        VK_CHECK(import_userptr_buf(g, uboHost, 4096, 5, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, uboBuf, uboMem));
        VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        ivci.image = vramImg[g]; ivci.viewType = VK_IMAGE_VIEW_TYPE_2D; ivci.format = VK_FORMAT_B8G8R8A8_UNORM;
        ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkImageView iv; VK_CHECK(F(vkCreateImageView, dev[g])(dev[g], &ivci, nullptr, &iv));
        VkAttachmentDescription att{};
        att.format = VK_FORMAT_B8G8R8A8_UNORM; att.samples = VK_SAMPLE_COUNT_1_BIT;
        att.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE; att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED; att.finalLayout = VK_IMAGE_LAYOUT_GENERAL;
        VkAttachmentReference ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkSubpassDescription sub{}; sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sub.colorAttachmentCount = 1; sub.pColorAttachments = &ref;
        VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
        rpci.attachmentCount = 1; rpci.pAttachments = &att; rpci.subpassCount = 1; rpci.pSubpasses = &sub;
        VkRenderPass rp; VK_CHECK(F(vkCreateRenderPass, dev[g])(dev[g], &rpci, nullptr, &rp));
        VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        fbci.renderPass = rp; fbci.attachmentCount = 1; fbci.pAttachments = &iv;
        fbci.width = W; fbci.height = H; fbci.layers = 1;
        VkFramebuffer fb; VK_CHECK(F(vkCreateFramebuffer, dev[g])(dev[g], &fbci, nullptr, &fb));
        VkDescriptorSetLayoutBinding ub{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dslci.bindingCount = 1; dslci.pBindings = &ub;
        VkDescriptorSetLayout dsl; VK_CHECK(F(vkCreateDescriptorSetLayout, dev[g])(dev[g], &dslci, nullptr, &dsl));
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1; plci.pSetLayouts = &dsl;
        VkPipelineLayout pl; VK_CHECK(F(vkCreatePipelineLayout, dev[g])(dev[g], &plci, nullptr, &pl));
        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = 1; dpci.poolSizeCount = 1; dpci.pPoolSizes = &dps;
        VkDescriptorPool dp; VK_CHECK(F(vkCreateDescriptorPool, dev[g])(dev[g], &dpci, nullptr, &dp));
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = dp; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &dsl;
        VkDescriptorSet ds; VK_CHECK(F(vkAllocateDescriptorSets, dev[g])(dev[g], &dsai, &ds));
        VkDescriptorBufferInfo dbi{uboBuf, 0, sizeof(FrameUBO)};
        VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &dbi, nullptr};
        F(vkUpdateDescriptorSets, dev[g])(dev[g], 1, &wds, 0, nullptr);
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        VkShaderModule vm, fm;
        smci.codeSize = vspv.size() * 4; smci.pCode = vspv.data(); VK_CHECK(F(vkCreateShaderModule, dev[g])(dev[g], &smci, nullptr, &vm));
        smci.codeSize = fspv.size() * 4; smci.pCode = fspv.data(); VK_CHECK(F(vkCreateShaderModule, dev[g])(dev[g], &smci, nullptr, &fm));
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
        gpci.pColorBlendState = &cbs; gpci.layout = pl; gpci.renderPass = rp;
        VkPipeline pipe; VK_CHECK(F(vkCreateGraphicsPipelines, dev[g])(dev[g], VK_NULL_HANDLE, 1, &gpci, nullptr, &pipe));

        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = pool[g]; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
        VK_CHECK(F(vkAllocateCommandBuffers, dev[g])(dev[g], &cbai, &cbRender[g]));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        F(vkBeginCommandBuffer, dev[g])(cbRender[g], &bi);
        VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        rpbi.renderPass = rp; rpbi.framebuffer = fb; rpbi.renderArea = {{0, 0}, {W, H}};
        F(vkCmdBeginRenderPass, dev[g])(cbRender[g], &rpbi, VK_SUBPASS_CONTENTS_INLINE);
        F(vkCmdBindPipeline, dev[g])(cbRender[g], VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        F(vkCmdBindDescriptorSets, dev[g])(cbRender[g], VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &ds, 0, nullptr);
        F(vkCmdDraw, dev[g])(cbRender[g], 3, 1, 0, 0);
        F(vkCmdEndRenderPass, dev[g])(cbRender[g]);
        F(vkEndCommandBuffer, dev[g])(cbRender[g]);
    }

    // Render 1 warmup frame on both GPUs so vramImg[1] holds real non-zero raymarched image
    for (int i = 0; i < 4; ++i) {
        for (int g = 0; g < 2; ++g) {
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cbRender[g];
            F(vkResetFences, dev[g])(dev[g], 1, &fence[g]);
            F(vkQueueSubmit, dev[g])(q[g], 1, &si, fence[g]);
        }
        for (int g = 0; g < 2; ++g) F(vkWaitForFences, dev[g])(dev[g], 1, &fence[g], VK_TRUE, UINT64_MAX);
    }

    // Measure GPU0 and GPU1 pure render time (baseline for parallel AFR comparison)
    double pureRenderMs = 0.0;
    {
        auto t0 = std::chrono::steady_clock::now();
        const int N = 16;
        for (int i = 0; i < N; ++i) {
            for (int g = 0; g < 2; ++g) {
                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cbRender[g];
                F(vkResetFences, dev[g])(dev[g], 1, &fence[g]);
                F(vkQueueSubmit, dev[g])(q[g], 1, &si, fence[g]);
            }
            for (int g = 0; g < 2; ++g) F(vkWaitForFences, dev[g])(dev[g], 1, &fence[g], VK_TRUE, UINT64_MAX);
        }
        pureRenderMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / N;
        printf("[REF] Pure Parallel Render (0 transfer): %.2f ms/pair -> %.2f ms/frame (%.1f FPS)\n\n",
               pureRenderMs, pureRenderMs / 2.0, 2000.0 / pureRenderMs);
    }

    auto alloc_cb = [&](int g) {
        VkCommandBuffer cb = VK_NULL_HANDLE;
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = pool[g]; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
        F(vkAllocateCommandBuffers, dev[g])(dev[g], &cbai, &cb);
        return cb;
    };

    auto time_single_cb = [&](int g, VkCommandBuffer cb, int iters = 30) -> double {
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
        for (int i = 0; i < 4; ++i) {
            F(vkResetFences, dev[g])(dev[g], 1, &fence[g]);
            F(vkQueueSubmit, dev[g])(q[g], 1, &si, fence[g]);
            F(vkWaitForFences, dev[g])(dev[g], 1, &fence[g], VK_TRUE, UINT64_MAX);
        }
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            F(vkResetFences, dev[g])(dev[g], 1, &fence[g]);
            F(vkQueueSubmit, dev[g])(q[g], 1, &si, fence[g]);
            F(vkWaitForFences, dev[g])(dev[g], 1, &fence[g], VK_TRUE, UINT64_MAX);
        }
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
    };

    VkExportSemaphoreCreateInfo esci{VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO};
    esci.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
    VkSemaphoreCreateInfo sci1{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &esci};
    VkSemaphoreCreateInfo sci0{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    VkSemaphore sem1[8], sem0[8];
    for (int i = 0; i < 8; ++i) {
        VK_CHECK(F(vkCreateSemaphore, dev[1])(dev[1], &sci1, nullptr, &sem1[i]));
        VK_CHECK(F(vkCreateSemaphore, dev[0])(dev[0], &sci0, nullptr, &sem0[i]));
    }

    auto time_two_hop_syncfd = [&](VkCommandBuffer cbOut1, VkCommandBuffer cbIn0, int iters = 30) -> double {
        auto run_once = [&]() {
            VkSubmitInfo s1{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            s1.commandBufferCount = 1; s1.pCommandBuffers = &cbOut1;
            s1.signalSemaphoreCount = 1; s1.pSignalSemaphores = &sem1[0];
            F(vkQueueSubmit, dev[1])(q[1], 1, &s1, VK_NULL_HANDLE);
            VkSemaphoreGetFdInfoKHR gf{VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR};
            gf.semaphore = sem1[0]; gf.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
            int sfd = -1; F(vkGetSemaphoreFdKHR, dev[1])(dev[1], &gf, &sfd);
            VkImportSemaphoreFdInfoKHR imp{VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR};
            imp.semaphore = sem0[0]; imp.flags = VK_SEMAPHORE_IMPORT_TEMPORARY_BIT;
            imp.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT; imp.fd = sfd;
            F(vkImportSemaphoreFdKHR, dev[0])(dev[0], &imp);
            VkPipelineStageFlags ws = VK_PIPELINE_STAGE_TRANSFER_BIT;
            VkSubmitInfo s0{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            s0.waitSemaphoreCount = 1; s0.pWaitSemaphores = &sem0[0]; s0.pWaitDstStageMask = &ws;
            s0.commandBufferCount = 1; s0.pCommandBuffers = &cbIn0;
            F(vkResetFences, dev[0])(dev[0], 1, &fence[0]);
            F(vkQueueSubmit, dev[0])(q[0], 1, &s0, fence[0]);
            F(vkWaitForFences, dev[0])(dev[0], 1, &fence[0], VK_TRUE, UINT64_MAX);
        };
        for (int i = 0; i < 4; ++i) run_once();
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) run_once();
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
    };

    // Helper to record standard CopyImageToBuffer / CopyBufferToImage / 2-stage CopyBuffer CBs
    auto record_direct_out = [&](VkCommandBuffer cb, VkBuffer dstBuf, uint32_t yOff, uint32_t h) {
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        F(vkBeginCommandBuffer, dev[1])(cb, &bi);
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT; b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_GENERAL; b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        b.image = vramImg[1]; b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        F(vkCmdPipelineBarrier, dev[1])(cb, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
        VkBufferImageCopy bic{};
        bic.bufferOffset = (VkDeviceSize)yOff * W * 4;
        bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        bic.imageOffset = {0, (int32_t)yOff, 0}; bic.imageExtent = {W, h, 1};
        F(vkCmdCopyImageToBuffer, dev[1])(cb, vramImg[1], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dstBuf, 1, &bic);
        b.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT; b.dstAccessMask = 0;
        b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL; b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        F(vkCmdPipelineBarrier, dev[1])(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
        F(vkEndCommandBuffer, dev[1])(cb);
    };

    auto record_2stage_out = [&](VkCommandBuffer cb, VkBuffer dstBuf, uint32_t yOff, uint32_t h) {
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        F(vkBeginCommandBuffer, dev[1])(cb, &bi);
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT; b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_GENERAL; b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        b.image = vramImg[1]; b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        F(vkCmdPipelineBarrier, dev[1])(cb, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
        VkBufferImageCopy bic{};
        bic.bufferOffset = (VkDeviceSize)yOff * W * 4;
        bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        bic.imageOffset = {0, (int32_t)yOff, 0}; bic.imageExtent = {W, h, 1};
        F(vkCmdCopyImageToBuffer, dev[1])(cb, vramImg[1], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, linVramBuf[1], 1, &bic);

        VkBufferMemoryBarrier bmb{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
        bmb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; bmb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        bmb.buffer = linVramBuf[1]; bmb.offset = (VkDeviceSize)yOff * W * 4; bmb.size = (VkDeviceSize)h * W * 4;
        F(vkCmdPipelineBarrier, dev[1])(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1, &bmb, 0, nullptr);

        VkBufferCopy bc{(VkDeviceSize)yOff * W * 4, (VkDeviceSize)yOff * W * 4, (VkDeviceSize)h * W * 4};
        F(vkCmdCopyBuffer, dev[1])(cb, linVramBuf[1], dstBuf, 1, &bc);

        b.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT; b.dstAccessMask = 0;
        b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL; b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        F(vkCmdPipelineBarrier, dev[1])(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
        F(vkEndCommandBuffer, dev[1])(cb);
    };

    auto record_direct_in = [&](VkCommandBuffer cb, VkBuffer srcBuf, uint32_t yOff, uint32_t h) {
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        F(vkBeginCommandBuffer, dev[0])(cb, &bi);
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.srcAccessMask = 0; b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b.oldLayout = (yOff == 0) ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b.image = vramImg[0]; b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (yOff == 0)
            F(vkCmdPipelineBarrier, dev[0])(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
        VkBufferImageCopy bic{};
        bic.bufferOffset = (VkDeviceSize)yOff * W * 4;
        bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        bic.imageOffset = {0, (int32_t)yOff, 0}; bic.imageExtent = {W, h, 1};
        F(vkCmdCopyBufferToImage, dev[0])(cb, srcBuf, vramImg[0], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
        if (yOff + h >= H) {
            b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; b.dstAccessMask = 0;
            b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            F(vkCmdPipelineBarrier, dev[0])(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
        }
        F(vkEndCommandBuffer, dev[0])(cb);
    };

    auto record_2stage_in = [&](VkCommandBuffer cb, VkBuffer srcBuf) {
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        F(vkBeginCommandBuffer, dev[0])(cb, &bi);
        VkBufferCopy bc{0, 0, RAW_BYTES};
        F(vkCmdCopyBuffer, dev[0])(cb, srcBuf, linVramBuf[0], 1, &bc);
        VkBufferMemoryBarrier bmb{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
        bmb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; bmb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        bmb.buffer = linVramBuf[0]; bmb.offset = 0; bmb.size = RAW_BYTES;
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.srcAccessMask = 0; b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED; b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b.image = vramImg[0]; b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        F(vkCmdPipelineBarrier, dev[0])(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1, &bmb, 1, &b);
        VkBufferImageCopy bic{};
        bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}; bic.imageExtent = {W, H, 1};
        F(vkCmdCopyBufferToImage, dev[0])(cb, linVramBuf[0], vramImg[0], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
        b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; b.dstAccessMask = 0;
        b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        F(vkCmdPipelineBarrier, dev[0])(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
        F(vkEndCommandBuffer, dev[0])(cb);
    };

    // Reference checksum from Path A
    std::vector<uint8_t> refPixels(RAW_BYTES);

    // =========================================================================
    // PATH A: Baseline 4KB userptr (mtype 5 cached) — Direct CopyImageToBuffer + CopyBufferToImage
    // =========================================================================
    void* ptr4k = mmap(nullptr, FB_BYTES_4K, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    memset(ptr4k, 0, FB_BYTES_4K);
    VkBuffer buf4k[2]; VkDeviceMemory mem4k[2]; uint32_t mt4k = 0;
    for (int g = 0; g < 2; ++g)
        VK_CHECK(import_userptr_buf(g, ptr4k, FB_BYTES_4K, 5, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, buf4k[g], mem4k[g], &mt4k));
    VkCommandBuffer cbA_out = alloc_cb(1), cbA_in = alloc_cb(0);
    record_direct_out(cbA_out, buf4k[1], 0, H);
    record_direct_in(cbA_in, buf4k[0], 0, H);
    double aOut = time_single_cb(1, cbA_out);
    memcpy(refPixels.data(), ptr4k, RAW_BYTES);
    double aIn  = time_single_cb(0, cbA_in);
    double aTot = time_two_hop_syncfd(cbA_out, cbA_in);
    printf("[A] Baseline 4KB userptr (mt=%u) DirectImgCopy:   GPU1->RAM=%5.2fms (%5.2f GB/s) | RAM->GPU0=%5.2fms (%5.2f GB/s) | 2-hop=%5.2fms (%4.0f FPS ceil)\n",
           mt4k, aOut, RAW_BYTES / (aOut * 1e6), aIn, RAW_BYTES / (aIn * 1e6), aTot, 1000.0 / aTot);

    // =========================================================================
    // PATH B: 2MB THP Hugepages userptr (mtype 5 cached) — Direct vs 2-Stage CopyBuffer!
    // =========================================================================
    void* ptr2m = nullptr;
    posix_memalign(&ptr2m, 2 * 1024 * 1024, FB_BYTES_2M);
    madvise(ptr2m, FB_BYTES_2M, MADV_HUGEPAGE);
    memset(ptr2m, 0, FB_BYTES_2M);
    uint64_t thpKb = check_anon_hugepages_kb(ptr2m);
    VkBuffer buf2m[2]; VkDeviceMemory mem2m[2]; uint32_t mt2m = 0;
    for (int g = 0; g < 2; ++g)
        VK_CHECK(import_userptr_buf(g, ptr2m, FB_BYTES_2M, 5, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, buf2m[g], mem2m[g], &mt2m));
    VkCommandBuffer cbB_out = alloc_cb(1), cbB_in = alloc_cb(0);
    record_direct_out(cbB_out, buf2m[1], 0, H);
    record_direct_in(cbB_in, buf2m[0], 0, H);
    double bOut = time_single_cb(1, cbB_out);
    bool bExact = (memcmp(refPixels.data(), ptr2m, RAW_BYTES) == 0);
    double bIn  = time_single_cb(0, cbB_in);
    double bTot = time_two_hop_syncfd(cbB_out, cbB_in);
    printf("[B] THP 2MB (%luKB) userptr (mt=%u) DirectImg:  GPU1->RAM=%5.2fms (%5.2f GB/s) | RAM->GPU0=%5.2fms (%5.2f GB/s) | 2-hop=%5.2fms (%4.0f FPS) exact=%d\n",
           (unsigned long)thpKb, mt2m, bOut, RAW_BYTES / (bOut * 1e6), bIn, RAW_BYTES / (bIn * 1e6), bTot, 1000.0 / bTot, bExact);

    // =========================================================================
    // PATH C: 2-Stage Linear VRAM Detile + vkCmdCopyBuffer (4KB AND 2MB THP, mt=5)!
    // =========================================================================
    memset(ptr2m, 0, FB_BYTES_2M);
    VkCommandBuffer cbC_out = alloc_cb(1), cbC_in = alloc_cb(0);
    record_2stage_out(cbC_out, buf2m[1], 0, H);
    record_2stage_in(cbC_in, buf2m[0]);
    double cOut = time_single_cb(1, cbC_out);
    bool cExact = (memcmp(refPixels.data(), ptr2m, RAW_BYTES) == 0);
    double cIn2 = time_single_cb(0, cbC_in);
    double cTotDirectIn = time_two_hop_syncfd(cbC_out, cbB_in);
    double cTot2StageIn = time_two_hop_syncfd(cbC_out, cbC_in);
    printf("[C] THP 2MB 2-Stage CopyBuffer (mt=%u):           GPU1->RAM=%5.2fms (%5.2f GB/s) | RAM->GPU0(2st)=%5.2fms (%5.2f GB/s) | 2-hop(dirIn)=%5.2fms (2stIn=%5.2fms) exact=%d\n",
           mt2m, cOut, RAW_BYTES / (cOut * 1e6), cIn2, RAW_BYTES / (cIn2 * 1e6), cTotDirectIn, cTot2StageIn, cExact);

    // Also test 2-stage on 4KB pages to isolate THP vs 2-stage effect!
    VkCommandBuffer cbC4_out = alloc_cb(1);
    record_2stage_out(cbC4_out, buf4k[1], 0, H);
    double c4Out = time_single_cb(1, cbC4_out);
    printf("[C4k] 4KB pages 2-Stage CopyBuffer (mt=%u):       GPU1->RAM=%5.2fms (%5.2f GB/s)\n",
           mt4k, c4Out, RAW_BYTES / (c4Out * 1e6));

    // =========================================================================
    // PATH D: 2MB THP userptr on mtype 2 (WC uncached, non-snooped!) — Direct & 2-Stage!
    // =========================================================================
    void* ptrWc = nullptr;
    posix_memalign(&ptrWc, 2 * 1024 * 1024, FB_BYTES_2M);
    madvise(ptrWc, FB_BYTES_2M, MADV_HUGEPAGE);
    memset(ptrWc, 0, FB_BYTES_2M);
    VkBuffer bufWc[2]; VkDeviceMemory memWc[2]; uint32_t mtWc = 0;
    for (int g = 0; g < 2; ++g)
        VK_CHECK(import_userptr_buf(g, ptrWc, FB_BYTES_2M, 2, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, bufWc[g], memWc[g], &mtWc));
    VkCommandBuffer cbD_outDir = alloc_cb(1), cbD_out2st = alloc_cb(1), cbD_inDir = alloc_cb(0), cbD_in2st = alloc_cb(0);
    record_direct_out(cbD_outDir, bufWc[1], 0, H);
    record_2stage_out(cbD_out2st, bufWc[1], 0, H);
    record_direct_in(cbD_inDir, bufWc[0], 0, H);
    record_2stage_in(cbD_in2st, bufWc[0]);
    double dOutDir = time_single_cb(1, cbD_outDir);
    double dOut2st = time_single_cb(1, cbD_out2st);
    bool dExact = (memcmp(refPixels.data(), ptrWc, RAW_BYTES) == 0);
    double dInDir  = time_single_cb(0, cbD_inDir);
    double dIn2st  = time_single_cb(0, cbD_in2st);
    double dTot    = time_two_hop_syncfd(cbD_out2st, cbD_inDir);
    printf("[D] THP 2MB userptr (mt=%u WC): DirectOut=%5.2fms | 2StageOut=%5.2fms (%5.2f GB/s) | DirIn=%5.2fms | 2StIn=%5.2fms | 2-hop=%5.2fms exact=%d\n",
           mtWc, dOutDir, dOut2st, RAW_BYTES / (dOut2st * 1e6), dInDir, dIn2st, dTot, dExact);

    // =========================================================================
    // PATH E: 4-Strip Pipelined 2-Stage Transfer over Full-Duplex PCIe!
    // =========================================================================
    {
        const int STRIPS = 4;
        VkCommandBuffer sOut[STRIPS], sIn[STRIPS];
        uint32_t stripH = (H / STRIPS) & ~1u;
        for (int s = 0; s < STRIPS; ++s) {
            uint32_t y0 = s * stripH;
            uint32_t h  = (s == STRIPS - 1) ? (H - y0) : stripH;
            sOut[s] = alloc_cb(1);
            sIn[s]  = alloc_cb(0);
            // Use the faster of mt5 vs mtWc for GPU1->RAM and GPU0<-RAM!
            VkBuffer useOutBuf = (dOut2st < cOut) ? bufWc[1] : buf2m[1];
            VkBuffer useInBuf  = (dOut2st < cOut) ? bufWc[0] : buf2m[0];
            record_2stage_out(sOut[s], useOutBuf, y0, h);
            record_direct_in(sIn[s], useInBuf, y0, h);
        }
        auto run_pipelined = [&]() {
            for (int s = 0; s < STRIPS; ++s) {
                VkSubmitInfo si1{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                si1.commandBufferCount = 1; si1.pCommandBuffers = &sOut[s];
                si1.signalSemaphoreCount = 1; si1.pSignalSemaphores = &sem1[s];
                F(vkQueueSubmit, dev[1])(q[1], 1, &si1, VK_NULL_HANDLE);

                VkSemaphoreGetFdInfoKHR gf{VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR};
                gf.semaphore = sem1[s]; gf.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
                int sfd = -1; F(vkGetSemaphoreFdKHR, dev[1])(dev[1], &gf, &sfd);
                VkImportSemaphoreFdInfoKHR imp{VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR};
                imp.semaphore = sem0[s]; imp.flags = VK_SEMAPHORE_IMPORT_TEMPORARY_BIT;
                imp.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT; imp.fd = sfd;
                F(vkImportSemaphoreFdKHR, dev[0])(dev[0], &imp);

                VkPipelineStageFlags ws = VK_PIPELINE_STAGE_TRANSFER_BIT;
                VkSubmitInfo si0{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                si0.waitSemaphoreCount = 1; si0.pWaitSemaphores = &sem0[s]; si0.pWaitDstStageMask = &ws;
                si0.commandBufferCount = 1; si0.pCommandBuffers = &sIn[s];
                if (s == STRIPS - 1) F(vkResetFences, dev[0])(dev[0], 1, &fence[0]);
                F(vkQueueSubmit, dev[0])(q[0], 1, &si0, (s == STRIPS - 1) ? fence[0] : VK_NULL_HANDLE);
            }
            F(vkWaitForFences, dev[0])(dev[0], 1, &fence[0], VK_TRUE, UINT64_MAX);
        };
        for (int i = 0; i < 4; ++i) run_pipelined();
        auto t0 = std::chrono::steady_clock::now();
        const int N = 30;
        for (int i = 0; i < N; ++i) run_pipelined();
        double eTot = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / N;
        printf("[E] 4-Strip Pipelined 2-Stage THP userptr:        2-hop=%5.2fms (%5.2f GB/s eff, %4.0f FPS ceil)\n",
               eTot, RAW_BYTES / (eTot * 1e6), 1000.0 / eTot);
    }

    // =========================================================================
    // PATH F: Best userptr Full End-to-End Parallel AFR (Render0 || Render1 + Transfer)
    // =========================================================================
    {
        VkCommandBuffer bestOut = (dOut2st < cOut && dOut2st < bOut) ? cbD_out2st : ((cOut < bOut) ? cbC_out : cbB_out);
        VkCommandBuffer bestIn  = (dOut2st < cOut && dOut2st < bOut) ? cbD_inDir : cbB_in;
        auto run_afr = [&](VkCommandBuffer outCb, VkCommandBuffer inCb) -> double {
            auto once = [&]() {
                VkCommandBuffer g1cbs[2] = {cbRender[1], outCb};
                VkSubmitInfo s0{VK_STRUCTURE_TYPE_SUBMIT_INFO}; s0.commandBufferCount = 1; s0.pCommandBuffers = &cbRender[0];
                VkSubmitInfo s1{VK_STRUCTURE_TYPE_SUBMIT_INFO}; s1.commandBufferCount = 2; s1.pCommandBuffers = g1cbs;
                s1.signalSemaphoreCount = 1; s1.pSignalSemaphores = &sem1[0];
                F(vkQueueSubmit, dev[0])(q[0], 1, &s0, VK_NULL_HANDLE);
                F(vkQueueSubmit, dev[1])(q[1], 1, &s1, VK_NULL_HANDLE);

                VkSemaphoreGetFdInfoKHR gf{VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR};
                gf.semaphore = sem1[0]; gf.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
                int sfd = -1; F(vkGetSemaphoreFdKHR, dev[1])(dev[1], &gf, &sfd);
                VkImportSemaphoreFdInfoKHR imp{VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR};
                imp.semaphore = sem0[0]; imp.flags = VK_SEMAPHORE_IMPORT_TEMPORARY_BIT;
                imp.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT; imp.fd = sfd;
                F(vkImportSemaphoreFdKHR, dev[0])(dev[0], &imp);

                VkPipelineStageFlags ws = VK_PIPELINE_STAGE_TRANSFER_BIT;
                VkSubmitInfo sCopy{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                sCopy.waitSemaphoreCount = 1; sCopy.pWaitSemaphores = &sem0[0]; sCopy.pWaitDstStageMask = &ws;
                sCopy.commandBufferCount = 1; sCopy.pCommandBuffers = &inCb;
                F(vkResetFences, dev[0])(dev[0], 1, &fence[0]);
                F(vkQueueSubmit, dev[0])(q[0], 1, &sCopy, fence[0]);
                F(vkWaitForFences, dev[0])(dev[0], 1, &fence[0], VK_TRUE, UINT64_MAX);
            };
            for (int i = 0; i < 4; ++i) once();
            auto t0 = std::chrono::steady_clock::now();
            const int N = 16;
            for (int i = 0; i < N; ++i) once();
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / N;
        };
        double afrOld = run_afr(cbA_out, cbA_in);
        double afrBest = run_afr(bestOut, bestIn);
        printf("[F1] End-to-End AFR (Old Path A):                 %.2f ms/pair -> %.2f ms/frame (%.1f FPS) | overhead=+%.2fms\n",
               afrOld, afrOld / 2.0, 2000.0 / afrOld, afrOld - pureRenderMs);
        printf("[F2] End-to-End AFR (Best Userptr):               %.2f ms/pair -> %.2f ms/frame (%.1f FPS) | overhead=+%.2fms\n",
               afrBest, afrBest / 2.0, 2000.0 / afrBest, afrBest - pureRenderMs);
    }

    // =========================================================================
    // PATH G: Isolated xferDev0 1-Copy PRIME DMA-BUF (NO shared BOs between dev[0] and dev[1]!)
    //   - dev[1] exports peerDmabufImg1 (OPTIMAL VRAM) -> imported ONLY into xferDev0
    //   - dev[0] exports dstDmabufImg0  (OPTIMAL VRAM) -> imported ONLY into xferDev0
    //   - xferDev0 executes 1 single vkCmdCopyImage(peerDmabufImg1 -> dstDmabufImg0)!
    //   Test BOTH pure transfer latency AND full end-to-end parallel AFR!
    // =========================================================================
    {
        VkExternalMemoryImageCreateInfo extI{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO};
        extI.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        VkImageCreateInfo imci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, &extI};
        imci.imageType = VK_IMAGE_TYPE_2D; imci.format = VK_FORMAT_B8G8R8A8_UNORM;
        imci.extent = {W, H, 1}; imci.mipLevels = 1; imci.arrayLayers = 1;
        imci.samples = VK_SAMPLE_COUNT_1_BIT; imci.tiling = VK_IMAGE_TILING_OPTIMAL;
        imci.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

        // 1) Export src DMA-BUF from dev[1] -> xferDev0
        VkImage srcExp1, srcImpX0;
        VK_CHECK(F(vkCreateImage, dev[1])(dev[1], &imci, nullptr, &srcExp1));
        VK_CHECK(F(vkCreateImage, xferDev0)(xferDev0, &imci, nullptr, &srcImpX0));
        VkMemoryRequirements mr1{}, mrx{};
        F(vkGetImageMemoryRequirements, dev[1])(dev[1], srcExp1, &mr1);
        F(vkGetImageMemoryRequirements, xferDev0)(xferDev0, srcImpX0, &mrx);
        VkExportMemoryAllocateInfo expI{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
        expI.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        VkMemoryDedicatedAllocateInfo ded1{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, &expI}; ded1.image = srcExp1;
        VkMemoryAllocateInfo mai1{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &ded1};
        mai1.allocationSize = mr1.size; mai1.memoryTypeIndex = 0;
        VkDeviceMemory srcMem1; VK_CHECK(F(vkAllocateMemory, dev[1])(dev[1], &mai1, nullptr, &srcMem1));
        VK_CHECK(F(vkBindImageMemory, dev[1])(dev[1], srcExp1, srcMem1, 0));

        VkMemoryGetFdInfoKHR mgf{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
        mgf.memory = srcMem1; mgf.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        int fdSrc = -1; VK_CHECK(F(vkGetMemoryFdKHR, dev[1])(dev[1], &mgf, &fdSrc));
        VkMemoryFdPropertiesKHR fdp{VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR};
        VK_CHECK(F(vkGetMemoryFdPropertiesKHR, xferDev0)(xferDev0, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, fdSrc, &fdp));
        VkImportMemoryFdInfoKHR imp1{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR};
        imp1.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT; imp1.fd = fdSrc;
        VkMemoryDedicatedAllocateInfo dedx{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, &imp1}; dedx.image = srcImpX0;
        VkMemoryAllocateInfo maix{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &dedx};
        maix.allocationSize = mrx.size; maix.memoryTypeIndex = __builtin_ctz(fdp.memoryTypeBits & mrx.memoryTypeBits);
        VkDeviceMemory srcMemX0; VK_CHECK(F(vkAllocateMemory, xferDev0)(xferDev0, &maix, nullptr, &srcMemX0));
        VK_CHECK(F(vkBindImageMemory, xferDev0)(xferDev0, srcImpX0, srcMemX0, 0));

        // 2) Export dst DMA-BUF from dev[0] -> xferDev0 (SAME GPU0!)
        VkImage dstExp0, dstImpX0;
        VK_CHECK(F(vkCreateImage, dev[0])(dev[0], &imci, nullptr, &dstExp0));
        VK_CHECK(F(vkCreateImage, xferDev0)(xferDev0, &imci, nullptr, &dstImpX0));
        VkMemoryRequirements mr0{}, mrx0{};
        F(vkGetImageMemoryRequirements, dev[0])(dev[0], dstExp0, &mr0);
        F(vkGetImageMemoryRequirements, xferDev0)(xferDev0, dstImpX0, &mrx0);
        VkMemoryDedicatedAllocateInfo ded0{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, &expI}; ded0.image = dstExp0;
        VkMemoryAllocateInfo mai0{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &ded0};
        mai0.allocationSize = mr0.size; mai0.memoryTypeIndex = 0;
        VkDeviceMemory dstMem0; VK_CHECK(F(vkAllocateMemory, dev[0])(dev[0], &mai0, nullptr, &dstMem0));
        VK_CHECK(F(vkBindImageMemory, dev[0])(dev[0], dstExp0, dstMem0, 0));

        mgf.memory = dstMem0;
        int fdDst = -1; VK_CHECK(F(vkGetMemoryFdKHR, dev[0])(dev[0], &mgf, &fdDst));
        VK_CHECK(F(vkGetMemoryFdPropertiesKHR, xferDev0)(xferDev0, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, fdDst, &fdp));
        VkImportMemoryFdInfoKHR imp0{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR};
        imp0.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT; imp0.fd = fdDst;
        VkMemoryDedicatedAllocateInfo dedx0{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, &imp0}; dedx0.image = dstImpX0;
        VkMemoryAllocateInfo maix0{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &dedx0};
        maix0.allocationSize = mrx0.size; maix0.memoryTypeIndex = __builtin_ctz(fdp.memoryTypeBits & mrx0.memoryTypeBits);
        VkDeviceMemory dstMemX0; VK_CHECK(F(vkAllocateMemory, xferDev0)(xferDev0, &maix0, nullptr, &dstMemX0));
        VK_CHECK(F(vkBindImageMemory, xferDev0)(xferDev0, dstImpX0, dstMemX0, 0));

        // Pre-copy vramImg[1] -> srcExp1 on GPU1, then measure 1-copy xferDev0(srcImpX0 -> dstImpX0)!
        VkCommandPool xPool; VkCommandBuffer xCb; VkFence xFence;
        VkCommandPoolCreateInfo xcpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; xcpci.queueFamilyIndex = 0;
        VK_CHECK(F(vkCreateCommandPool, xferDev0)(xferDev0, &xcpci, nullptr, &xPool));
        VkCommandBufferAllocateInfo xcbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        xcbai.commandPool = xPool; xcbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; xcbai.commandBufferCount = 1;
        VK_CHECK(F(vkAllocateCommandBuffers, xferDev0)(xferDev0, &xcbai, &xCb));
        VkFenceCreateInfo xfci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VK_CHECK(F(vkCreateFence, xferDev0)(xferDev0, &xfci, nullptr, &xFence));

        VkSemaphore xSem0;
        VK_CHECK(F(vkCreateSemaphore, xferDev0)(xferDev0, &sci0, nullptr, &xSem0));

        // Record GPU1 VRAM->srcExp1 internal copy (simulates rendering to srcExp1)
        VkCommandBuffer cbG1Copy = alloc_cb(1);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        F(vkBeginCommandBuffer, dev[1])(cbG1Copy, &bi);
        VkImageMemoryBarrier b1[2] = {
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
             VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
             vramImg[1], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
             VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
             srcExp1, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
        };
        F(vkCmdPipelineBarrier, dev[1])(cbG1Copy, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, b1);
        VkImageCopy ic{};
        ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        ic.extent = {W, H, 1};
        F(vkCmdCopyImage, dev[1])(cbG1Copy, vramImg[1], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, srcExp1, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ic);
        b1[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL; b1[0].newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b1[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; b1[1].newLayout = VK_IMAGE_LAYOUT_GENERAL;
        F(vkCmdPipelineBarrier, dev[1])(cbG1Copy, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 2, b1);
        F(vkEndCommandBuffer, dev[1])(cbG1Copy);

        // Record xferDev0 1-copy: srcImpX0 -> dstImpX0
        F(vkBeginCommandBuffer, xferDev0)(xCb, &bi);
        VkImageMemoryBarrier bx[2] = {
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_TRANSFER_READ_BIT,
             VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
             srcImpX0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
             VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
             dstImpX0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
        };
        F(vkCmdPipelineBarrier, xferDev0)(xCb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, bx);
        F(vkCmdCopyImage, xferDev0)(xCb, srcImpX0, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dstImpX0, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ic);
        bx[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL; bx[0].newLayout = VK_IMAGE_LAYOUT_GENERAL;
        bx[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; bx[1].newLayout = VK_IMAGE_LAYOUT_GENERAL;
        F(vkCmdPipelineBarrier, xferDev0)(xCb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 2, bx);
        F(vkEndCommandBuffer, xferDev0)(xCb);

        // Init srcExp1 once
        time_single_cb(1, cbG1Copy, 1);

        // Measure pure 1-copy xferDev0 time!
        double gCopyMs = 0.0;
        {
            VkSubmitInfo xsi{VK_STRUCTURE_TYPE_SUBMIT_INFO}; xsi.commandBufferCount = 1; xsi.pCommandBuffers = &xCb;
            for (int i = 0; i < 4; ++i) {
                F(vkResetFences, xferDev0)(xferDev0, 1, &xFence);
                F(vkQueueSubmit, xferDev0)(xferQ0, 1, &xsi, xFence);
                F(vkWaitForFences, xferDev0)(xferDev0, 1, &xFence, VK_TRUE, UINT64_MAX);
            }
            auto t0 = std::chrono::steady_clock::now();
            const int N = 30;
            for (int i = 0; i < N; ++i) {
                F(vkResetFences, xferDev0)(xferDev0, 1, &xFence);
                F(vkQueueSubmit, xferDev0)(xferQ0, 1, &xsi, xFence);
                F(vkWaitForFences, xferDev0)(xferDev0, 1, &xFence, VK_TRUE, UINT64_MAX);
            }
            gCopyMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / N;
        }

        // Measure FULL End-to-End AFR with isolated xferDev0 (does dev[0] + dev[1] stay 100% parallel?!)
        double gAfrMs = 0.0;
        {
            auto once = [&]() {
                VkCommandBuffer g1cbs[2] = {cbRender[1], cbG1Copy};
                VkSubmitInfo s0{VK_STRUCTURE_TYPE_SUBMIT_INFO}; s0.commandBufferCount = 1; s0.pCommandBuffers = &cbRender[0];
                VkSubmitInfo s1{VK_STRUCTURE_TYPE_SUBMIT_INFO}; s1.commandBufferCount = 2; s1.pCommandBuffers = g1cbs;
                s1.signalSemaphoreCount = 1; s1.pSignalSemaphores = &sem1[0];
                F(vkQueueSubmit, dev[0])(q[0], 1, &s0, VK_NULL_HANDLE);
                F(vkQueueSubmit, dev[1])(q[1], 1, &s1, VK_NULL_HANDLE);

                VkSemaphoreGetFdInfoKHR gf{VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR};
                gf.semaphore = sem1[0]; gf.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
                int sfd = -1; F(vkGetSemaphoreFdKHR, dev[1])(dev[1], &gf, &sfd);
                VkImportSemaphoreFdInfoKHR imp{VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR};
                imp.semaphore = xSem0; imp.flags = VK_SEMAPHORE_IMPORT_TEMPORARY_BIT;
                imp.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT; imp.fd = sfd;
                F(vkImportSemaphoreFdKHR, xferDev0)(xferDev0, &imp);

                VkPipelineStageFlags ws = VK_PIPELINE_STAGE_TRANSFER_BIT;
                VkSubmitInfo xsi{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                xsi.waitSemaphoreCount = 1; xsi.pWaitSemaphores = &xSem0; xsi.pWaitDstStageMask = &ws;
                xsi.commandBufferCount = 1; xsi.pCommandBuffers = &xCb;
                F(vkResetFences, xferDev0)(xferDev0, 1, &xFence);
                F(vkQueueSubmit, xferDev0)(xferQ0, 1, &xsi, xFence);
                F(vkWaitForFences, xferDev0)(xferDev0, 1, &xFence, VK_TRUE, UINT64_MAX);
                F(vkQueueWaitIdle, dev[0])(q[0]);
            };
            for (int i = 0; i < 4; ++i) once();
            auto t0 = std::chrono::steady_clock::now();
            const int N = 16;
            for (int i = 0; i < N; ++i) once();
            gAfrMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / N;
        }
        printf("[G] Isolated xferDev0 1-Copy DMA-BUF:             1-copy=%5.2fms (%5.2f GB/s) | End-to-End AFR=%.2fms/pair (%.1f FPS, overhead=+%.2fms)\n",
               gCopyMs, RAW_BYTES / (gCopyMs * 1e6), gAfrMs, 2000.0 / gAfrMs, gAfrMs - pureRenderMs);
    }

    return 0;
}

int main() {
    if (run_benchmarks(1920, 1080, 128) != 0) return 1;
    if (run_benchmarks(2560, 1440, 64) != 0) return 1;
    return 0;
}
