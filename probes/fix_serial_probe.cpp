#include <vulkan/vulkan.h>
#include <vulkan/vk_icd.h>
#include <dlfcn.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

int main() {
    void* lib = dlopen("/usr/lib/libvulkan_radeon.so", RTLD_NOW | RTLD_LOCAL);
    auto pGipa = (PFN_vkGetInstanceProcAddr)dlsym(lib, "vk_icdGetInstanceProcAddr");
    auto pCreateInst = (PFN_vkCreateInstance)pGipa(VK_NULL_HANDLE, "vkCreateInstance");
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO}; app.apiVersion = VK_API_VERSION_1_3;
    const char* iexts[] = {VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME, VK_KHR_EXTERNAL_MEMORY_CAPABILITIES_EXTENSION_NAME, VK_KHR_EXTERNAL_SEMAPHORE_CAPABILITIES_EXTENSION_NAME};
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app; ici.enabledExtensionCount = 3; ici.ppEnabledExtensionNames = iexts;
    VkInstance inst; VK_CHECK(pCreateInst(&ici, nullptr, &inst));

    auto pEnumPD = (PFN_vkEnumeratePhysicalDevices)pGipa(inst, "vkEnumeratePhysicalDevices");
    auto pCreateDev = (PFN_vkCreateDevice)pGipa(inst, "vkCreateDevice");
    auto pGdpa = (PFN_vkGetDeviceProcAddr)pGipa(inst, "vkGetDeviceProcAddr");
    uint32_t cnt = 2; VkPhysicalDevice pds[2]; VK_CHECK(pEnumPD(inst, &cnt, pds));

    const char* dexts[] = {
        VK_KHR_EXTERNAL_MEMORY_EXTENSION_NAME, VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
        VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME,
        VK_KHR_EXTERNAL_SEMAPHORE_EXTENSION_NAME, VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME,
    };
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = 0; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 5; dci.ppEnabledExtensionNames = dexts;

    // Create dev[0] (GPU0 render), dev[1] (GPU1 render), AND xferDev0 (GPU0 DMA-BUF importer!)
    VkDevice dev[2], xferDev0; VkQueue q[2], xferQ0;
    for (int g = 0; g < 2; ++g) {
        VK_CHECK(pCreateDev(pds[g], &dci, nullptr, &dev[g]));
        ((PFN_vkGetDeviceQueue)pGdpa(dev[g], "vkGetDeviceQueue"))(dev[g], 0, 0, &q[g]);
    }
    VK_CHECK(pCreateDev(pds[0], &dci, nullptr, &xferDev0));
    ((PFN_vkGetDeviceQueue)pGdpa(xferDev0, "vkGetDeviceQueue"))(xferDev0, 0, 0, &xferQ0);

    #define F(n, d) ((PFN_##n)pGdpa(d, #n))

    const uint32_t W = 1280, H = 720, ITERS = 256;
    auto vspv = read_spv("build/shader.vert.spv");
    auto fspv = read_spv("build/shader.frag.spv");

    // 1. Setup pure VRAM render CBs on dev[0] and dev[1] (ZERO shared BOs between dev[0] and dev[1]!)
    VkImage pureImg[2]; VkCommandBuffer cbPure[2]; VkFence fence[2];
    for (int g = 0; g < 2; ++g) {
        VkImageCreateInfo imci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        imci.imageType = VK_IMAGE_TYPE_2D; imci.format = VK_FORMAT_B8G8R8A8_UNORM;
        imci.extent = {W, H, 1}; imci.mipLevels = 1; imci.arrayLayers = 1;
        imci.samples = VK_SAMPLE_COUNT_1_BIT; imci.tiling = VK_IMAGE_TILING_OPTIMAL;
        imci.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        VK_CHECK(F(vkCreateImage, dev[g])(dev[g], &imci, nullptr, &pureImg[g]));
        VkMemoryRequirements mr{}; F(vkGetImageMemoryRequirements, dev[g])(dev[g], pureImg[g], &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; mai.allocationSize = mr.size; mai.memoryTypeIndex = 0;
        VkDeviceMemory m; VK_CHECK(F(vkAllocateMemory, dev[g])(dev[g], &mai, nullptr, &m));
        VK_CHECK(F(vkBindImageMemory, dev[g])(dev[g], pureImg[g], m, 0));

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

        VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        ivci.image = pureImg[g]; ivci.viewType = VK_IMAGE_VIEW_TYPE_2D; ivci.format = VK_FORMAT_B8G8R8A8_UNORM;
        ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkImageView iv; VK_CHECK(F(vkCreateImageView, dev[g])(dev[g], &ivci, nullptr, &iv));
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

        VkBufferCreateInfo lbci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; lbci.size = sizeof(FrameUBO); lbci.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
        VkBuffer lubo; VK_CHECK(F(vkCreateBuffer, dev[g])(dev[g], &lbci, nullptr, &lubo));
        VkMemoryRequirements lmr{}; F(vkGetBufferMemoryRequirements, dev[g])(dev[g], lubo, &lmr);
        VkMemoryAllocateInfo lmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; lmai.allocationSize = lmr.size; lmai.memoryTypeIndex = 5;
        VkDeviceMemory lmem; VK_CHECK(F(vkAllocateMemory, dev[g])(dev[g], &lmai, nullptr, &lmem));
        VK_CHECK(F(vkBindBufferMemory, dev[g])(dev[g], lubo, lmem, 0));
        FrameUBO* lp = nullptr; VK_CHECK(F(vkMapMemory, dev[g])(dev[g], lmem, 0, sizeof(FrameUBO), 0, (void**)&lp));
        *lp = {1.5f, (float)W / (float)H, ITERS, 1};
        VkDescriptorBufferInfo dbi0{lubo, 0, sizeof(FrameUBO)};
        VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &dbi0, nullptr};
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

        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cpci.queueFamilyIndex = 0;
        VkCommandPool pool; VK_CHECK(F(vkCreateCommandPool, dev[g])(dev[g], &cpci, nullptr, &pool));
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = pool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
        VK_CHECK(F(vkAllocateCommandBuffers, dev[g])(dev[g], &cbai, &cbPure[g]));

        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        F(vkBeginCommandBuffer, dev[g])(cbPure[g], &bi);
        VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        rpbi.renderPass = rp; rpbi.framebuffer = fb; rpbi.renderArea = {{0, 0}, {W, H}};
        F(vkCmdBeginRenderPass, dev[g])(cbPure[g], &rpbi, VK_SUBPASS_CONTENTS_INLINE);
        F(vkCmdBindPipeline, dev[g])(cbPure[g], VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        F(vkCmdBindDescriptorSets, dev[g])(cbPure[g], VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &ds, 0, nullptr);
        F(vkCmdDraw, dev[g])(cbPure[g], 3, 1, 0, 0);
        F(vkCmdEndRenderPass, dev[g])(cbPure[g]);
        F(vkEndCommandBuffer, dev[g])(cbPure[g]);

        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VK_CHECK(F(vkCreateFence, dev[g])(dev[g], &fci, nullptr, &fence[g]));
    }

    auto measure = [&](const char* label) {
        auto t0 = std::chrono::steady_clock::now();
        const int N = 15;
        for (int i = 0; i < N; ++i) {
            VkSubmitInfo s0{VK_STRUCTURE_TYPE_SUBMIT_INFO}; s0.commandBufferCount = 1; s0.pCommandBuffers = &cbPure[0];
            VkSubmitInfo s1{VK_STRUCTURE_TYPE_SUBMIT_INFO}; s1.commandBufferCount = 1; s1.pCommandBuffers = &cbPure[1];
            F(vkResetFences, dev[0])(dev[0], 1, &fence[0]); F(vkResetFences, dev[1])(dev[1], 1, &fence[1]);
            F(vkQueueSubmit, dev[0])(q[0], 1, &s0, fence[0]); F(vkQueueSubmit, dev[1])(q[1], 1, &s1, fence[1]);
            F(vkWaitForFences, dev[0])(dev[0], 1, &fence[0], VK_TRUE, UINT64_MAX);
            F(vkWaitForFences, dev[1])(dev[1], 1, &fence[1], VK_TRUE, UINT64_MAX);
        }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / N;
        printf("[%s] %.2f ms/pair (%.2f ms/frame -> %.2f FPS)\n", label, ms, ms / 2.0, 2000.0 / ms);
    };

    // Warmup
    measure("1. BASELINE (0 shared DMA-BUFs)");

    // Now export 1 DMA-BUF from dev[1] and import into SEPARATE xferDev0 (NOT dev[0]!)
    VkExternalMemoryImageCreateInfo extI{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO};
    extI.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    VkImageCreateInfo imci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, &extI};
    imci.imageType = VK_IMAGE_TYPE_2D; imci.format = VK_FORMAT_B8G8R8A8_UNORM;
    imci.extent = {W, H, 1}; imci.mipLevels = 1; imci.arrayLayers = 1;
    imci.samples = VK_SAMPLE_COUNT_1_BIT; imci.tiling = VK_IMAGE_TILING_OPTIMAL;
    imci.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

    VkImage shImg1, shImgXfer0;
    VK_CHECK(F(vkCreateImage, dev[1])(dev[1], &imci, nullptr, &shImg1));
    VK_CHECK(F(vkCreateImage, xferDev0)(xferDev0, &imci, nullptr, &shImgXfer0));
    VkMemoryRequirements mr1, mr0;
    F(vkGetImageMemoryRequirements, dev[1])(dev[1], shImg1, &mr1);
    F(vkGetImageMemoryRequirements, xferDev0)(xferDev0, shImgXfer0, &mr0);
    VkExportMemoryAllocateInfo expI{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
    expI.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    VkMemoryDedicatedAllocateInfo ded1{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, &expI}; ded1.image = shImg1;
    VkMemoryAllocateInfo mai1{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &ded1}; mai1.allocationSize = mr1.size; mai1.memoryTypeIndex = 0;
    VkDeviceMemory shMem1; VK_CHECK(F(vkAllocateMemory, dev[1])(dev[1], &mai1, nullptr, &shMem1));
    VK_CHECK(F(vkBindImageMemory, dev[1])(dev[1], shImg1, shMem1, 0));

    VkMemoryGetFdInfoKHR gf{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
    gf.memory = shMem1; gf.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    int fd1 = -1; VK_CHECK(F(vkGetMemoryFdKHR, dev[1])(dev[1], &gf, &fd1));
    VkMemoryFdPropertiesKHR fdp{VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR};
    VK_CHECK(F(vkGetMemoryFdPropertiesKHR, xferDev0)(xferDev0, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, fd1, &fdp));
    VkImportMemoryFdInfoKHR imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR};
    imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT; imp.fd = fd1;
    VkMemoryDedicatedAllocateInfo ded0{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, &imp}; ded0.image = shImgXfer0;
    VkMemoryAllocateInfo mai0{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &ded0}; mai0.allocationSize = mr0.size;
    mai0.memoryTypeIndex = __builtin_ctz(fdp.memoryTypeBits & mr0.memoryTypeBits);
    VkDeviceMemory shMemXfer0; VK_CHECK(F(vkAllocateMemory, xferDev0)(xferDev0, &mai0, nullptr, &shMemXfer0));
    VK_CHECK(F(vkBindImageMemory, xferDev0)(xferDev0, shImgXfer0, shMemXfer0, 0));

    measure("2. WITH DMA-BUF ON SEPARATE xferDev0 (NOT dev[0]!)");

    // Now import a DMA-BUF directly into dev[0] and see it immediately break parallelism!
    int fd2 = -1; VK_CHECK(F(vkGetMemoryFdKHR, dev[1])(dev[1], &gf, &fd2));
    VkImage shImgDev0; VK_CHECK(F(vkCreateImage, dev[0])(dev[0], &imci, nullptr, &shImgDev0));
    VkMemoryRequirements mr0b; F(vkGetImageMemoryRequirements, dev[0])(dev[0], shImgDev0, &mr0b);
    VkImportMemoryFdInfoKHR imp2{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR};
    imp2.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT; imp2.fd = fd2;
    VkMemoryDedicatedAllocateInfo ded0b{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, &imp2}; ded0b.image = shImgDev0;
    VkMemoryAllocateInfo mai0b{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &ded0b}; mai0b.allocationSize = mr0b.size;
    mai0b.memoryTypeIndex = __builtin_ctz(fdp.memoryTypeBits & mr0b.memoryTypeBits);
    VkDeviceMemory shMemDev0; VK_CHECK(F(vkAllocateMemory, dev[0])(dev[0], &mai0b, nullptr, &shMemDev0));
    VK_CHECK(F(vkBindImageMemory, dev[0])(dev[0], shImgDev0, shMemDev0, 0));

    measure("3. WITH DMA-BUF IMPORTED DIRECTLY INTO dev[0]");
    return 0;
}
