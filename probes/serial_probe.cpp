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
    VkDevice dev[2]; VkQueue q[2];
    for (int g = 0; g < 2; ++g) {
        VK_CHECK(pCreateDev(pds[g], &dci, nullptr, &dev[g]));
        ((PFN_vkGetDeviceQueue)pGdpa(dev[g], "vkGetDeviceQueue"))(dev[g], 0, 0, &q[g]);
    }
    #define F(n, g) ((PFN_##n)pGdpa(dev[g], #n))

    const uint32_t W = 1280, H = 720, ITERS = 256;
    auto vspv = read_spv("build/shader.vert.spv");
    auto fspv = read_spv("build/shader.frag.spv");

    // Create shared DMA-BUF UBO (exported GPU0 -> imported GPU1)
    VkExternalMemoryBufferCreateInfo extB{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
    extB.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &extB};
    bci.size = sizeof(FrameUBO); bci.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    VkBuffer shUbo[2];
    VK_CHECK(F(vkCreateBuffer, 0)(dev[0], &bci, nullptr, &shUbo[0]));
    VK_CHECK(F(vkCreateBuffer, 1)(dev[1], &bci, nullptr, &shUbo[1]));
    VkMemoryRequirements bmr0, bmr1;
    F(vkGetBufferMemoryRequirements, 0)(dev[0], shUbo[0], &bmr0);
    F(vkGetBufferMemoryRequirements, 1)(dev[1], shUbo[1], &bmr1);
    VkExportMemoryAllocateInfo expB{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
    expB.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    VkMemoryAllocateInfo bmai0{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &expB};
    bmai0.allocationSize = bmr0.size; bmai0.memoryTypeIndex = 5;
    VkDeviceMemory shUboMem0; VK_CHECK(F(vkAllocateMemory, 0)(dev[0], &bmai0, nullptr, &shUboMem0));
    VK_CHECK(F(vkBindBufferMemory, 0)(dev[0], shUbo[0], shUboMem0, 0));
    FrameUBO* up0 = nullptr; VK_CHECK(F(vkMapMemory, 0)(dev[0], shUboMem0, 0, sizeof(FrameUBO), 0, (void**)&up0));
    *up0 = {1.5f, (float)W / (float)H, ITERS, 1};
    VkMemoryGetFdInfoKHR gf{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
    gf.memory = shUboMem0; gf.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    int fd = -1; VK_CHECK(F(vkGetMemoryFdKHR, 0)(dev[0], &gf, &fd));
    VkImportMemoryFdInfoKHR impB{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR};
    impB.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT; impB.fd = fd;
    VkMemoryAllocateInfo bmai1{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &impB};
    bmai1.allocationSize = bmr1.size; bmai1.memoryTypeIndex = 5;
    VkDeviceMemory shUboMem1; VK_CHECK(F(vkAllocateMemory, 1)(dev[1], &bmai1, nullptr, &shUboMem1));
    VK_CHECK(F(vkBindBufferMemory, 1)(dev[1], shUbo[1], shUboMem1, 0));

    // Create DMA-BUF target image on GPU1 + imported on GPU0
    VkExternalMemoryImageCreateInfo extI{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO};
    extI.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    VkImageCreateInfo imci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, &extI};
    imci.imageType = VK_IMAGE_TYPE_2D; imci.format = VK_FORMAT_B8G8R8A8_UNORM;
    imci.extent = {W, H, 1}; imci.mipLevels = 1; imci.arrayLayers = 1;
    imci.samples = VK_SAMPLE_COUNT_1_BIT; imci.tiling = VK_IMAGE_TILING_OPTIMAL;
    imci.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    VkImage shImg[2];
    VK_CHECK(F(vkCreateImage, 1)(dev[1], &imci, nullptr, &shImg[1]));
    VK_CHECK(F(vkCreateImage, 0)(dev[0], &imci, nullptr, &shImg[0]));
    VkMemoryRequirements imr1, imr0;
    F(vkGetImageMemoryRequirements, 1)(dev[1], shImg[1], &imr1);
    F(vkGetImageMemoryRequirements, 0)(dev[0], shImg[0], &imr0);
    VkExportMemoryAllocateInfo expI{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
    expI.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    VkMemoryDedicatedAllocateInfo ded1{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, &expI};
    ded1.image = shImg[1];
    VkMemoryAllocateInfo imai1{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &ded1};
    imai1.allocationSize = imr1.size; imai1.memoryTypeIndex = 0;
    VkDeviceMemory shImgMem1; VK_CHECK(F(vkAllocateMemory, 1)(dev[1], &imai1, nullptr, &shImgMem1));
    VK_CHECK(F(vkBindImageMemory, 1)(dev[1], shImg[1], shImgMem1, 0));
    gf.memory = shImgMem1; int ifd = -1; VK_CHECK(F(vkGetMemoryFdKHR, 1)(dev[1], &gf, &ifd));
    VkMemoryFdPropertiesKHR fdp{VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR};
    VK_CHECK(F(vkGetMemoryFdPropertiesKHR, 0)(dev[0], VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, ifd, &fdp));
    VkImportMemoryFdInfoKHR impI{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR};
    impI.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT; impI.fd = ifd;
    VkMemoryDedicatedAllocateInfo ded0{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, &impI};
    ded0.image = shImg[0];
    VkMemoryAllocateInfo imai0{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &ded0};
    imai0.allocationSize = imr0.size; imai0.memoryTypeIndex = __builtin_ctz(fdp.memoryTypeBits & imr0.memoryTypeBits);
    VkDeviceMemory shImgMem0; VK_CHECK(F(vkAllocateMemory, 0)(dev[0], &imai0, nullptr, &shImgMem0));
    VK_CHECK(F(vkBindImageMemory, 0)(dev[0], shImg[0], shImgMem0, 0));

    // Also pure VRAM image on GPU0 & GPU1
    VkImageCreateInfo pimci = imci; pimci.pNext = nullptr;
    VkImage pureImg[2];
    VkCommandBuffer cbPure[2], cbShUbo[2], cbDmaTarget1;
    VkFence fence[2];

    for (int g = 0; g < 2; ++g) {
        VK_CHECK(F(vkCreateImage, g)(dev[g], &pimci, nullptr, &pureImg[g]));
        VkMemoryRequirements mr{}; F(vkGetImageMemoryRequirements, g)(dev[g], pureImg[g], &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; mai.allocationSize = mr.size; mai.memoryTypeIndex = 0;
        VkDeviceMemory m; VK_CHECK(F(vkAllocateMemory, g)(dev[g], &mai, nullptr, &m));
        VK_CHECK(F(vkBindImageMemory, g)(dev[g], pureImg[g], m, 0));

        VkAttachmentDescription att{};
        att.format = VK_FORMAT_B8G8R8A8_UNORM; att.samples = VK_SAMPLE_COUNT_1_BIT;
        att.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE; att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED; att.finalLayout = VK_IMAGE_LAYOUT_GENERAL;
        VkAttachmentReference ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkSubpassDescription sub{}; sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sub.colorAttachmentCount = 1; sub.pColorAttachments = &ref;
        VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
        rpci.attachmentCount = 1; rpci.pAttachments = &att; rpci.subpassCount = 1; rpci.pSubpasses = &sub;
        VkRenderPass rp; VK_CHECK(F(vkCreateRenderPass, g)(dev[g], &rpci, nullptr, &rp));

        auto make_fb = [&](VkImage im) {
            VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            ivci.image = im; ivci.viewType = VK_IMAGE_VIEW_TYPE_2D; ivci.format = VK_FORMAT_B8G8R8A8_UNORM;
            ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            VkImageView iv; F(vkCreateImageView, g)(dev[g], &ivci, nullptr, &iv);
            VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
            fbci.renderPass = rp; fbci.attachmentCount = 1; fbci.pAttachments = &iv;
            fbci.width = W; fbci.height = H; fbci.layers = 1;
            VkFramebuffer fb; F(vkCreateFramebuffer, g)(dev[g], &fbci, nullptr, &fb);
            return fb;
        };
        VkFramebuffer fbPure = make_fb(pureImg[g]);
        VkFramebuffer fbSh = (g == 1) ? make_fb(shImg[1]) : VK_NULL_HANDLE;

        VkDescriptorSetLayoutBinding ub{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dslci.bindingCount = 1; dslci.pBindings = &ub;
        VkDescriptorSetLayout dsl; VK_CHECK(F(vkCreateDescriptorSetLayout, g)(dev[g], &dslci, nullptr, &dsl));
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1; plci.pSetLayouts = &dsl;
        VkPipelineLayout pl; VK_CHECK(F(vkCreatePipelineLayout, g)(dev[g], &plci, nullptr, &pl));
        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = 2; dpci.poolSizeCount = 1; dpci.pPoolSizes = &dps;
        VkDescriptorPool dp; VK_CHECK(F(vkCreateDescriptorPool, g)(dev[g], &dpci, nullptr, &dp));
        VkDescriptorSetLayout dsls[2] = {dsl, dsl};
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = dp; dsai.descriptorSetCount = 2; dsai.pSetLayouts = dsls;
        VkDescriptorSet ds[2]; VK_CHECK(F(vkAllocateDescriptorSets, g)(dev[g], &dsai, ds));

        // ds[0] = local UBO, ds[1] = shared DMA-BUF UBO
        VkBufferCreateInfo lbci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; lbci.size = sizeof(FrameUBO); lbci.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
        VkBuffer lubo; VK_CHECK(F(vkCreateBuffer, g)(dev[g], &lbci, nullptr, &lubo));
        VkMemoryRequirements lmr{}; F(vkGetBufferMemoryRequirements, g)(dev[g], lubo, &lmr);
        VkMemoryAllocateInfo lmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; lmai.allocationSize = lmr.size; lmai.memoryTypeIndex = 5;
        VkDeviceMemory lmem; VK_CHECK(F(vkAllocateMemory, g)(dev[g], &lmai, nullptr, &lmem));
        VK_CHECK(F(vkBindBufferMemory, g)(dev[g], lubo, lmem, 0));
        FrameUBO* lp = nullptr; VK_CHECK(F(vkMapMemory, g)(dev[g], lmem, 0, sizeof(FrameUBO), 0, (void**)&lp));
        *lp = {1.5f, (float)W / (float)H, ITERS, 1};

        VkDescriptorBufferInfo dbi0{lubo, 0, sizeof(FrameUBO)};
        VkDescriptorBufferInfo dbi1{shUbo[g], 0, sizeof(FrameUBO)};
        VkWriteDescriptorSet wds[2]{};
        wds[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds[0], 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &dbi0, nullptr};
        wds[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds[1], 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &dbi1, nullptr};
        F(vkUpdateDescriptorSets, g)(dev[g], 2, wds, 0, nullptr);

        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        VkShaderModule vm, fm;
        smci.codeSize = vspv.size() * 4; smci.pCode = vspv.data(); VK_CHECK(F(vkCreateShaderModule, g)(dev[g], &smci, nullptr, &vm));
        smci.codeSize = fspv.size() * 4; smci.pCode = fspv.data(); VK_CHECK(F(vkCreateShaderModule, g)(dev[g], &smci, nullptr, &fm));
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
        VkPipeline pipe; VK_CHECK(F(vkCreateGraphicsPipelines, g)(dev[g], VK_NULL_HANDLE, 1, &gpci, nullptr, &pipe));

        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cpci.queueFamilyIndex = 0;
        VkCommandPool pool; VK_CHECK(F(vkCreateCommandPool, g)(dev[g], &cpci, nullptr, &pool));
        VkCommandBuffer cmdBufs[3];
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = pool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 3;
        VK_CHECK(F(vkAllocateCommandBuffers, g)(dev[g], &cbai, cmdBufs));

        auto rec = [&](VkCommandBuffer c, VkFramebuffer fb, VkDescriptorSet dset) {
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            F(vkBeginCommandBuffer, g)(c, &bi);
            VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
            rpbi.renderPass = rp; rpbi.framebuffer = fb; rpbi.renderArea = {{0, 0}, {W, H}};
            F(vkCmdBeginRenderPass, g)(c, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
            F(vkCmdBindPipeline, g)(c, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            F(vkCmdBindDescriptorSets, g)(c, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &dset, 0, nullptr);
            F(vkCmdDraw, g)(c, 3, 1, 0, 0);
            F(vkCmdEndRenderPass, g)(c);
            F(vkEndCommandBuffer, g)(c);
        };
        cbPure[g] = cmdBufs[0]; rec(cbPure[g], fbPure, ds[0]);
        cbShUbo[g] = cmdBufs[1]; rec(cbShUbo[g], fbPure, ds[1]);
        if (g == 1) { cbDmaTarget1 = cmdBufs[2]; rec(cbDmaTarget1, fbSh, ds[0]); }

        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VK_CHECK(F(vkCreateFence, g)(dev[g], &fci, nullptr, &fence[g]));
    }

    auto run_pair = [&](const char* label, VkCommandBuffer c0, VkCommandBuffer c1) {
        for (int i = 0; i < 3; ++i) {
            VkSubmitInfo s0{VK_STRUCTURE_TYPE_SUBMIT_INFO}; s0.commandBufferCount = 1; s0.pCommandBuffers = &c0;
            VkSubmitInfo s1{VK_STRUCTURE_TYPE_SUBMIT_INFO}; s1.commandBufferCount = 1; s1.pCommandBuffers = &c1;
            F(vkResetFences, 0)(dev[0], 1, &fence[0]); F(vkResetFences, 1)(dev[1], 1, &fence[1]);
            F(vkQueueSubmit, 0)(q[0], 1, &s0, fence[0]); F(vkQueueSubmit, 1)(q[1], 1, &s1, fence[1]);
            F(vkWaitForFences, 0)(dev[0], 1, &fence[0], VK_TRUE, UINT64_MAX);
            F(vkWaitForFences, 1)(dev[1], 1, &fence[1], VK_TRUE, UINT64_MAX);
        }
        auto t0 = std::chrono::steady_clock::now();
        const int N = 20;
        for (int i = 0; i < N; ++i) {
            VkSubmitInfo s0{VK_STRUCTURE_TYPE_SUBMIT_INFO}; s0.commandBufferCount = 1; s0.pCommandBuffers = &c0;
            VkSubmitInfo s1{VK_STRUCTURE_TYPE_SUBMIT_INFO}; s1.commandBufferCount = 1; s1.pCommandBuffers = &c1;
            F(vkResetFences, 0)(dev[0], 1, &fence[0]); F(vkResetFences, 1)(dev[1], 1, &fence[1]);
            F(vkQueueSubmit, 0)(q[0], 1, &s0, fence[0]); F(vkQueueSubmit, 1)(q[1], 1, &s1, fence[1]);
            F(vkWaitForFences, 0)(dev[0], 1, &fence[0], VK_TRUE, UINT64_MAX);
            F(vkWaitForFences, 1)(dev[1], 1, &fence[1], VK_TRUE, UINT64_MAX);
        }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / N;
        printf("[%s] %.2f ms/pair (%.2f ms/frame -> %.2f FPS)\n", label, ms, ms / 2.0, 2000.0 / ms);
    };

    run_pair("A: BOTH LOCAL UBO + PURE VRAM", cbPure[0], cbPure[1]);
    run_pair("B: SHARED DMA-BUF UBO + PURE VRAM", cbShUbo[0], cbShUbo[1]);
    run_pair("C: LOCAL UBO + GPU1 DMA-BUF TARGET", cbPure[0], cbDmaTarget1);
    return 0;
}
