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

    VkCommandBuffer cb[2], cbDma[2];
    VkFence fence[2];
    VkImage vramImg[2], dmaImg1 = VK_NULL_HANDLE, impImg0 = VK_NULL_HANDLE;

    for (int g = 0; g < 2; ++g) {
        // Pure local VRAM image
        VkImageCreateInfo imci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        imci.imageType = VK_IMAGE_TYPE_2D; imci.format = VK_FORMAT_B8G8R8A8_UNORM;
        imci.extent = {W, H, 1}; imci.mipLevels = 1; imci.arrayLayers = 1;
        imci.samples = VK_SAMPLE_COUNT_1_BIT; imci.tiling = VK_IMAGE_TILING_OPTIMAL;
        imci.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        VK_CHECK(F(vkCreateImage, g)(dev[g], &imci, nullptr, &vramImg[g]));
        VkMemoryRequirements mr{}; F(vkGetImageMemoryRequirements, g)(dev[g], vramImg[g], &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size; mai.memoryTypeIndex = 0;
        VkDeviceMemory mem; VK_CHECK(F(vkAllocateMemory, g)(dev[g], &mai, nullptr, &mem));
        VK_CHECK(F(vkBindImageMemory, g)(dev[g], vramImg[g], mem, 0));

        VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        ivci.image = vramImg[g]; ivci.viewType = VK_IMAGE_VIEW_TYPE_2D; ivci.format = VK_FORMAT_B8G8R8A8_UNORM;
        ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkImageView iv; VK_CHECK(F(vkCreateImageView, g)(dev[g], &ivci, nullptr, &iv));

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

        VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        fbci.renderPass = rp; fbci.attachmentCount = 1; fbci.pAttachments = &iv;
        fbci.width = W; fbci.height = H; fbci.layers = 1;
        VkFramebuffer fb; VK_CHECK(F(vkCreateFramebuffer, g)(dev[g], &fbci, nullptr, &fb));

        // UBO in local GTT
        VkDescriptorSetLayoutBinding ub{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dslci.bindingCount = 1; dslci.pBindings = &ub;
        VkDescriptorSetLayout dsl; VK_CHECK(F(vkCreateDescriptorSetLayout, g)(dev[g], &dslci, nullptr, &dsl));
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1; plci.pSetLayouts = &dsl;
        VkPipelineLayout pl; VK_CHECK(F(vkCreatePipelineLayout, g)(dev[g], &plci, nullptr, &pl));
        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = 1; dpci.poolSizeCount = 1; dpci.pPoolSizes = &dps;
        VkDescriptorPool dp; VK_CHECK(F(vkCreateDescriptorPool, g)(dev[g], &dpci, nullptr, &dp));
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = dp; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &dsl;
        VkDescriptorSet ds; VK_CHECK(F(vkAllocateDescriptorSets, g)(dev[g], &dsai, &ds));

        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = sizeof(FrameUBO); bci.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
        VkBuffer ubuf; VK_CHECK(F(vkCreateBuffer, g)(dev[g], &bci, nullptr, &ubuf));
        VkMemoryRequirements bmr{}; F(vkGetBufferMemoryRequirements, g)(dev[g], ubuf, &bmr);
        VkMemoryAllocateInfo bmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        bmai.allocationSize = bmr.size; bmai.memoryTypeIndex = 5;
        VkDeviceMemory umem; VK_CHECK(F(vkAllocateMemory, g)(dev[g], &bmai, nullptr, &umem));
        VK_CHECK(F(vkBindBufferMemory, g)(dev[g], ubuf, umem, 0));
        FrameUBO* up = nullptr; VK_CHECK(F(vkMapMemory, g)(dev[g], umem, 0, sizeof(FrameUBO), 0, (void**)&up));
        *up = {1.5f, (float)W / (float)H, ITERS, 1};
        VkDescriptorBufferInfo dbi{ubuf, 0, sizeof(FrameUBO)};
        VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        wds.dstSet = ds; wds.dstBinding = 0; wds.descriptorCount = 1;
        wds.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; wds.pBufferInfo = &dbi;
        F(vkUpdateDescriptorSets, g)(dev[g], 1, &wds, 0, nullptr);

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
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = pool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
        VK_CHECK(F(vkAllocateCommandBuffers, g)(dev[g], &cbai, &cb[g]));

        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK_CHECK(F(vkBeginCommandBuffer, g)(cb[g], &bi));
        VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        rpbi.renderPass = rp; rpbi.framebuffer = fb; rpbi.renderArea = {{0, 0}, {W, H}};
        F(vkCmdBeginRenderPass, g)(cb[g], &rpbi, VK_SUBPASS_CONTENTS_INLINE);
        F(vkCmdBindPipeline, g)(cb[g], VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        F(vkCmdBindDescriptorSets, g)(cb[g], VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &ds, 0, nullptr);
        F(vkCmdDraw, g)(cb[g], 3, 1, 0, 0);
        F(vkCmdEndRenderPass, g)(cb[g]);
        VK_CHECK(F(vkEndCommandBuffer, g)(cb[g]));

        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VK_CHECK(F(vkCreateFence, g)(dev[g], &fci, nullptr, &fence[g]));
    }

    auto bench_single = [&](int g, const char* name) {
        // warmup
        for (int i = 0; i < 5; ++i) {
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb[g];
            F(vkResetFences, g)(dev[g], 1, &fence[g]); F(vkQueueSubmit, g)(q[g], 1, &si, fence[g]);
            F(vkWaitForFences, g)(dev[g], 1, &fence[g], VK_TRUE, UINT64_MAX);
        }
        auto t0 = std::chrono::steady_clock::now();
        const int N = 30;
        for (int i = 0; i < N; ++i) {
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb[g];
            F(vkResetFences, g)(dev[g], 1, &fence[g]); F(vkQueueSubmit, g)(q[g], 1, &si, fence[g]);
            F(vkWaitForFences, g)(dev[g], 1, &fence[g], VK_TRUE, UINT64_MAX);
        }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / N;
        printf("[%s] 1280x720 PURE VRAM: %.2f ms/frame (%.2f FPS)\n", name, ms, 1000.0 / ms);
    };

    bench_single(0, "GPU0 (06:00.0) ALONE");
    bench_single(1, "GPU1 (02:00.0) ALONE");

    // BOTH IN PARALLEL!
    auto t0 = std::chrono::steady_clock::now();
    const int N = 30;
    for (int i = 0; i < N; ++i) {
        VkSubmitInfo si0{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si0.commandBufferCount = 1; si0.pCommandBuffers = &cb[0];
        VkSubmitInfo si1{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si1.commandBufferCount = 1; si1.pCommandBuffers = &cb[1];
        F(vkResetFences, 0)(dev[0], 1, &fence[0]);
        F(vkResetFences, 1)(dev[1], 1, &fence[1]);
        F(vkQueueSubmit, 0)(q[0], 1, &si0, fence[0]);
        F(vkQueueSubmit, 1)(q[1], 1, &si1, fence[1]);
        F(vkWaitForFences, 0)(dev[0], 1, &fence[0], VK_TRUE, UINT64_MAX);
        F(vkWaitForFences, 1)(dev[1], 1, &fence[1], VK_TRUE, UINT64_MAX);
    }
    double totalMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    double msPerPair = totalMs / N;
    double combinedFps = (2.0 * N) / (totalMs / 1000.0);
    printf("[GPU0 + GPU1 PARALLEL PURE VRAM] %.2f ms/pair (%.2f ms/frame -> %.2f COMBINED FPS!!)\n",
           msPerPair, msPerPair / 2.0, combinedFps);
    return 0;
}
