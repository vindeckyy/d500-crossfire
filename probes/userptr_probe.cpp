#include <vulkan/vulkan.h>
#include <vulkan/vk_icd.h>
#include <dlfcn.h>
#include <unistd.h>
#include <sys/mman.h>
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

    // Allocate shared host RAM for UBO (4KB) and 1920x1080 BGRA8 frame buffer (~8.3MB)
    const uint32_t W = 1280, H = 720, ITERS = 256;
    const size_t UBO_BYTES = 4096;
    const size_t FB_BYTES = ((size_t)W * H * 4 + 4095) & ~size_t(4095);
    void* uboHost = mmap(nullptr, UBO_BYTES, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    void* fbHost  = mmap(nullptr, FB_BYTES,  PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    memset(fbHost, 0, FB_BYTES);
    auto* uboPtr = (FrameUBO*)uboHost;
    *uboPtr = {1.5f, (float)W / (float)H, ITERS, 1};

    auto make_userptr_buf = [&](int g, void* ptr, size_t bytes, VkBufferUsageFlags usage, VkBuffer& outBuf, VkDeviceMemory& outMem) -> VkResult {
        VkExternalMemoryBufferCreateInfo ext{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
        ext.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &ext};
        bci.size = bytes; bci.usage = usage;
        VkResult r = F(vkCreateBuffer, g)(dev[g], &bci, nullptr, &outBuf);
        if (r != VK_SUCCESS) return r;
        VkMemoryRequirements mr{}; F(vkGetBufferMemoryRequirements, g)(dev[g], outBuf, &mr);
        VkMemoryHostPointerPropertiesEXT hp{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
        r = F(vkGetMemoryHostPointerPropertiesEXT, g)(dev[g], VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, ptr, &hp);
        if (r != VK_SUCCESS) return r;
        uint32_t bits = mr.memoryTypeBits & hp.memoryTypeBits;
        uint32_t mtype = (bits & (1u << 5)) ? 5u : (uint32_t)__builtin_ctz(bits);
        VkImportMemoryHostPointerInfoEXT imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
        imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        imp.pHostPointer = ptr;
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &imp};
        mai.allocationSize = bytes; mai.memoryTypeIndex = mtype;
        r = F(vkAllocateMemory, g)(dev[g], &mai, nullptr, &outMem);
        if (r != VK_SUCCESS) return r;
        return F(vkBindBufferMemory, g)(dev[g], outBuf, outMem, 0);
    };

    VkBuffer uboBuf[2], fbBuf[2]; VkDeviceMemory uboMem[2], fbMem[2];
    for (int g = 0; g < 2; ++g) {
        VK_CHECK(make_userptr_buf(g, uboHost, UBO_BYTES, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, uboBuf[g], uboMem[g]));
        VK_CHECK(make_userptr_buf(g, fbHost,  FB_BYTES,  VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, fbBuf[g], fbMem[g]));
    }
    printf("[USERPTR] Shared UBO + FrameBuffer imported on BOTH GPUs cleanly!\n");

    auto vspv = read_spv("build/shader.vert.spv");
    auto fspv = read_spv("build/shader.frag.spv");

    VkImage vramImg[2]; VkCommandBuffer cbRender[2], cbCopyOut1, cbCopyIn0; VkFence fence[2];
    VkSemaphore sem1, sem0;
    for (int g = 0; g < 2; ++g) {
        VkImageCreateInfo imci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        imci.imageType = VK_IMAGE_TYPE_2D; imci.format = VK_FORMAT_B8G8R8A8_UNORM;
        imci.extent = {W, H, 1}; imci.mipLevels = 1; imci.arrayLayers = 1;
        imci.samples = VK_SAMPLE_COUNT_1_BIT; imci.tiling = VK_IMAGE_TILING_OPTIMAL;
        imci.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        VK_CHECK(F(vkCreateImage, g)(dev[g], &imci, nullptr, &vramImg[g]));
        VkMemoryRequirements mr{}; F(vkGetImageMemoryRequirements, g)(dev[g], vramImg[g], &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; mai.allocationSize = mr.size; mai.memoryTypeIndex = 0;
        VkDeviceMemory m; VK_CHECK(F(vkAllocateMemory, g)(dev[g], &mai, nullptr, &m));
        VK_CHECK(F(vkBindImageMemory, g)(dev[g], vramImg[g], m, 0));

        VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        ivci.image = vramImg[g]; ivci.viewType = VK_IMAGE_VIEW_TYPE_2D; ivci.format = VK_FORMAT_B8G8R8A8_UNORM;
        ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkImageView iv; VK_CHECK(F(vkCreateImageView, g)(dev[g], &ivci, nullptr, &iv));

        VkAttachmentDescription att{};
        att.format = VK_FORMAT_B8G8R8A8_UNORM; att.samples = VK_SAMPLE_COUNT_1_BIT;
        att.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE; att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED; att.finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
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

        VkDescriptorBufferInfo dbi{uboBuf[g], 0, sizeof(FrameUBO)};
        VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &dbi, nullptr};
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
        VkCommandBuffer cmdBufs[2];
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = pool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 2;
        VK_CHECK(F(vkAllocateCommandBuffers, g)(dev[g], &cbai, cmdBufs));

        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        cbRender[g] = cmdBufs[0];
        F(vkBeginCommandBuffer, g)(cbRender[g], &bi);
        VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        rpbi.renderPass = rp; rpbi.framebuffer = fb; rpbi.renderArea = {{0, 0}, {W, H}};
        F(vkCmdBeginRenderPass, g)(cbRender[g], &rpbi, VK_SUBPASS_CONTENTS_INLINE);
        F(vkCmdBindPipeline, g)(cbRender[g], VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        F(vkCmdBindDescriptorSets, g)(cbRender[g], VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &ds, 0, nullptr);
        F(vkCmdDraw, g)(cbRender[g], 3, 1, 0, 0);
        F(vkCmdEndRenderPass, g)(cbRender[g]);
        F(vkEndCommandBuffer, g)(cbRender[g]);

        VkBufferImageCopy bic{}; bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}; bic.imageExtent = {W, H, 1};
        if (g == 1) {
            cbCopyOut1 = cmdBufs[1];
            F(vkBeginCommandBuffer, 1)(cbCopyOut1, &bi);
            F(vkCmdCopyImageToBuffer, 1)(cbCopyOut1, vramImg[1], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, fbBuf[1], 1, &bic);
            F(vkEndCommandBuffer, 1)(cbCopyOut1);
        } else {
            cbCopyIn0 = cmdBufs[1];
            F(vkBeginCommandBuffer, 0)(cbCopyIn0, &bi);
            VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED; b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            b.image = vramImg[0]; b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            F(vkCmdPipelineBarrier, 0)(cbCopyIn0, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
            F(vkCmdCopyBufferToImage, 0)(cbCopyIn0, fbBuf[0], vramImg[0], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
            F(vkEndCommandBuffer, 0)(cbCopyIn0);
        }

        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VK_CHECK(F(vkCreateFence, g)(dev[g], &fci, nullptr, &fence[g]));
    }

    VkExportSemaphoreCreateInfo esci{VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO};
    esci.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
    VkSemaphoreCreateInfo sci1{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &esci};
    VkSemaphoreCreateInfo sci0{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    VK_CHECK(F(vkCreateSemaphore, 1)(dev[1], &sci1, nullptr, &sem1));
    VK_CHECK(F(vkCreateSemaphore, 0)(dev[0], &sci0, nullptr, &sem0));

    // Warmup
    for (int i = 0; i < 5; ++i) {
        VkSubmitInfo s0{VK_STRUCTURE_TYPE_SUBMIT_INFO}; s0.commandBufferCount = 1; s0.pCommandBuffers = &cbRender[0];
        VkSubmitInfo s1{VK_STRUCTURE_TYPE_SUBMIT_INFO}; s1.commandBufferCount = 1; s1.pCommandBuffers = &cbRender[1];
        F(vkResetFences, 0)(dev[0], 1, &fence[0]); F(vkResetFences, 1)(dev[1], 1, &fence[1]);
        F(vkQueueSubmit, 0)(q[0], 1, &s0, fence[0]); F(vkQueueSubmit, 1)(q[1], 1, &s1, fence[1]);
        F(vkWaitForFences, 0)(dev[0], 1, &fence[0], VK_TRUE, UINT64_MAX);
        F(vkWaitForFences, 1)(dev[1], 1, &fence[1], VK_TRUE, UINT64_MAX);
    }

    // Test 1: Parallel Render with shared userptr UBO + userptr FB allocated!
    {
        auto t0 = std::chrono::steady_clock::now();
        const int N = 20;
        for (int i = 0; i < N; ++i) {
            VkSubmitInfo s0{VK_STRUCTURE_TYPE_SUBMIT_INFO}; s0.commandBufferCount = 1; s0.pCommandBuffers = &cbRender[0];
            VkSubmitInfo s1{VK_STRUCTURE_TYPE_SUBMIT_INFO}; s1.commandBufferCount = 1; s1.pCommandBuffers = &cbRender[1];
            F(vkResetFences, 0)(dev[0], 1, &fence[0]); F(vkResetFences, 1)(dev[1], 1, &fence[1]);
            F(vkQueueSubmit, 0)(q[0], 1, &s0, fence[0]); F(vkQueueSubmit, 1)(q[1], 1, &s1, fence[1]);
            F(vkWaitForFences, 0)(dev[0], 1, &fence[0], VK_TRUE, UINT64_MAX);
            F(vkWaitForFences, 1)(dev[1], 1, &fence[1], VK_TRUE, UINT64_MAX);
        }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / N;
        printf("[TEST 1: PARALLEL RENDER WITH USERPTR UBO+FB] %.2f ms/pair (%.2f ms/frame -> %.2f FPS)\n", ms, ms/2.0, 2000.0/ms);
    }

    // Test 2: Full End-to-End AFR (GPU0 renders F0 + GPU1 renders F1 + GPU1->userptr + SYNC_FD + userptr->GPU0!)
    {
        auto t0 = std::chrono::steady_clock::now();
        const int N = 20;
        for (int i = 0; i < N; ++i) {
            VkCommandBuffer g1cbs[2] = {cbRender[1], cbCopyOut1};
            VkSubmitInfo s0{VK_STRUCTURE_TYPE_SUBMIT_INFO}; s0.commandBufferCount = 1; s0.pCommandBuffers = &cbRender[0];
            VkSubmitInfo s1{VK_STRUCTURE_TYPE_SUBMIT_INFO}; s1.commandBufferCount = 2; s1.pCommandBuffers = g1cbs;
            s1.signalSemaphoreCount = 1; s1.pSignalSemaphores = &sem1;

            F(vkQueueSubmit, 0)(q[0], 1, &s0, VK_NULL_HANDLE);
            F(vkQueueSubmit, 1)(q[1], 1, &s1, VK_NULL_HANDLE);

            VkSemaphoreGetFdInfoKHR gf{VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR};
            gf.semaphore = sem1; gf.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
            int sfd = -1; VK_CHECK(F(vkGetSemaphoreFdKHR, 1)(dev[1], &gf, &sfd));
            VkImportSemaphoreFdInfoKHR imp{VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR};
            imp.semaphore = sem0; imp.flags = VK_SEMAPHORE_IMPORT_TEMPORARY_BIT;
            imp.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT; imp.fd = sfd;
            VK_CHECK(F(vkImportSemaphoreFdKHR, 0)(dev[0], &imp));

            VkPipelineStageFlags ws = VK_PIPELINE_STAGE_TRANSFER_BIT;
            VkSubmitInfo sCopy{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            sCopy.waitSemaphoreCount = 1; sCopy.pWaitSemaphores = &sem0; sCopy.pWaitDstStageMask = &ws;
            sCopy.commandBufferCount = 1; sCopy.pCommandBuffers = &cbCopyIn0;
            F(vkResetFences, 0)(dev[0], 1, &fence[0]);
            F(vkQueueSubmit, 0)(q[0], 1, &sCopy, fence[0]);
            F(vkWaitForFences, 0)(dev[0], 1, &fence[0], VK_TRUE, UINT64_MAX);
        }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / N;
        uint32_t* px = (uint32_t*)fbHost;
        printf("[TEST 2: FULL AFR + USERPTR COPY + SYNC_FD] %.2f ms/pair (%.2f ms/frame -> %.2f FPS) samplePx=0x%08x\n",
               ms, ms/2.0, 2000.0/ms, px[(H/2)*W + W/2]);
    }
    return 0;
}
