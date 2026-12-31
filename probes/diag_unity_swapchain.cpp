#include <vulkan/vulkan.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <sys/mman.h>
#include <unistd.h>

static uint32_t find_mt(const VkPhysicalDeviceMemoryProperties& mp, uint32_t bits,
                        VkMemoryPropertyFlags req, VkMemoryPropertyFlags forbid = 0) {
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & req) == req &&
            (mp.memoryTypes[i].propertyFlags & forbid) == 0)
            return i;
    return UINT32_MAX;
}

static void* mmap_2mb_aligned(size_t sz) {
    const size_t TWO_MB = 2 * 1024 * 1024;
    sz = (sz + TWO_MB - 1) & ~(TWO_MB - 1);
    void* raw = mmap(nullptr, sz + TWO_MB, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) return nullptr;
    uintptr_t addr = (uintptr_t)raw;
    uintptr_t aligned = (addr + TWO_MB - 1) & ~(TWO_MB - 1);
    if (aligned > addr) munmap(raw, aligned - addr);
    size_t tail = (addr + sz + TWO_MB) - (aligned + sz);
    if (tail > 0) munmap((void*)(aligned + sz), tail);
    madvise((void*)aligned, sz, MADV_HUGEPAGE);
    return (void*)aligned;
}

int main() {
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    ai.apiVersion = VK_API_VERSION_1_3;
    const char* iexts[] = {
        VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME,
        VK_KHR_EXTERNAL_MEMORY_CAPABILITIES_EXTENSION_NAME,
        VK_KHR_EXTERNAL_SEMAPHORE_CAPABILITIES_EXTENSION_NAME,
    };
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &ai;
    ici.enabledExtensionCount = 3;
    ici.ppEnabledExtensionNames = iexts;
    VkInstance inst = VK_NULL_HANDLE;
    if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) { printf("inst fail\n"); return 1; }

    uint32_t cnt = 0;
    vkEnumeratePhysicalDevices(inst, &cnt, nullptr);
    std::vector<VkPhysicalDevice> pds(cnt);
    vkEnumeratePhysicalDevices(inst, &cnt, pds.data());
    if (cnt < 2) return 1;

    const char* dexts[] = {
        VK_KHR_EXTERNAL_MEMORY_EXTENSION_NAME,
        VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME,
        VK_KHR_IMAGE_FORMAT_LIST_EXTENSION_NAME,
    };
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = 0; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 3; dci.ppEnabledExtensionNames = dexts;

    VkDevice dev[2];
    VkQueue q[2];
    VkCommandPool cp[2];
    VkPhysicalDeviceMemoryProperties mp[2];
    for (int g = 0; g < 2; ++g) {
        vkGetPhysicalDeviceMemoryProperties(pds[g], &mp[g]);
        vkCreateDevice(pds[g], &dci, nullptr, &dev[g]);
        vkGetDeviceQueue(dev[g], 0, 0, &q[g]);
        VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        vkCreateCommandPool(dev[g], &pci, nullptr, &cp[g]);
    }

    const uint32_t W = 1920, H = 1080;
    VkFormat fmts[2] = { VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_B8G8R8A8_SRGB };
    VkImageFormatListCreateInfo fl{VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO};
    fl.viewFormatCount = 2; fl.pViewFormats = fmts;
    VkExternalMemoryImageCreateInfo extI{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO, &fl};
    extI.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;

    VkImageCreateInfo imci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, &extI};
    imci.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
    imci.imageType = VK_IMAGE_TYPE_2D;
    imci.format = VK_FORMAT_B8G8R8A8_UNORM;
    imci.extent = {W, H, 1};
    imci.mipLevels = 1; imci.arrayLayers = 1;
    imci.samples = VK_SAMPLE_COUNT_1_BIT;
    imci.tiling = VK_IMAGE_TILING_OPTIMAL;
    imci.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                 VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    imci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    imci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VkImage img[2];
    VkMemoryRequirements mr[2];
    for (int g = 0; g < 2; ++g) {
        vkCreateImage(dev[g], &imci, nullptr, &img[g]);
        vkGetImageMemoryRequirements(dev[g], img[g], &mr[g]);
    }
    size_t sz = (mr[0].size + 2*1024*1024 - 1) & ~(2*1024*1024 - 1);
    void* ptr = mmap_2mb_aligned(sz);
    memset(ptr, 0, sz);

    VkDeviceMemory mem[2]{};
    for (int g = 0; g < 2; ++g) {
        auto getHp = (PFN_vkGetMemoryHostPointerPropertiesEXT)vkGetDeviceProcAddr(dev[g], "vkGetMemoryHostPointerPropertiesEXT");
        VkMemoryHostPointerPropertiesEXT hp{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
        getHp(dev[g], VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, ptr, &hp);
        uint32_t mt = find_mt(mp[g], mr[g].memoryTypeBits & hp.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VkImportMemoryHostPointerInfoEXT imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
        imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        imp.pHostPointer = ptr;
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &imp};
        mai.allocationSize = sz; mai.memoryTypeIndex = mt;
        vkAllocateMemory(dev[g], &mai, nullptr, &mem[g]);
        vkBindImageMemory(dev[g], img[g], mem[g], 0);
    }

    // Create SRGB view & render pass on GPU1 with LOAD_OP_CLEAR (triggers CMASK fast-clear on Tahiti!)
    VkImageView iv1;
    VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    ivci.image = img[1]; ivci.viewType = VK_IMAGE_VIEW_TYPE_2D; ivci.format = VK_FORMAT_B8G8R8A8_SRGB;
    ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCreateImageView(dev[1], &ivci, nullptr, &iv1);

    VkAttachmentDescription att{};
    att.format = VK_FORMAT_B8G8R8A8_SRGB;
    att.samples = VK_SAMPLE_COUNT_1_BIT;
    att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att.finalLayout = VK_IMAGE_LAYOUT_GENERAL; // remapped from PRESENT_SRC_KHR!

    VkAttachmentReference ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1; sub.pColorAttachments = &ref;
    VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    rpci.attachmentCount = 1; rpci.pAttachments = &att;
    rpci.subpassCount = 1; rpci.pSubpasses = &sub;
    VkRenderPass rp1;
    vkCreateRenderPass(dev[1], &rpci, nullptr, &rp1);

    VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
    fbci.renderPass = rp1; fbci.attachmentCount = 1; fbci.pAttachments = &iv1;
    fbci.width = W; fbci.height = H; fbci.layers = 1;
    VkFramebuffer fb1;
    vkCreateFramebuffer(dev[1], &fbci, nullptr, &fb1);

    // Destination real VRAM image + readback buffer on GPU0
    VkImageCreateInfo dstCi{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    dstCi.imageType = VK_IMAGE_TYPE_2D; dstCi.format = VK_FORMAT_B8G8R8A8_UNORM;
    dstCi.extent = {W, H, 1}; dstCi.mipLevels = 1; dstCi.arrayLayers = 1;
    dstCi.samples = VK_SAMPLE_COUNT_1_BIT; dstCi.tiling = VK_IMAGE_TILING_OPTIMAL;
    dstCi.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    VkImage dstImg0; vkCreateImage(dev[0], &dstCi, nullptr, &dstImg0);
    VkMemoryRequirements dmr{}; vkGetImageMemoryRequirements(dev[0], dstImg0, &dmr);
    VkMemoryAllocateInfo dmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    dmai.allocationSize = dmr.size;
    dmai.memoryTypeIndex = find_mt(mp[0], dmr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkDeviceMemory dstMem0; vkAllocateMemory(dev[0], &dmai, nullptr, &dstMem0);
    vkBindImageMemory(dev[0], dstImg0, dstMem0, 0);

    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = (VkDeviceSize)W * H * 4; bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkBuffer rbBuf; vkCreateBuffer(dev[0], &bci, nullptr, &rbBuf);
    VkMemoryRequirements bmr{}; vkGetBufferMemoryRequirements(dev[0], rbBuf, &bmr);
    VkMemoryAllocateInfo bmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    bmai.allocationSize = bmr.size;
    bmai.memoryTypeIndex = find_mt(mp[0], bmr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VkDeviceMemory rbMem; vkAllocateMemory(dev[0], &bmai, nullptr, &rbMem);
    vkBindBufferMemory(dev[0], rbBuf, rbMem, 0);

    VkCommandBuffer cb[2];
    for (int g = 0; g < 2; ++g) {
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = cp[g]; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
        vkAllocateCommandBuffers(dev[g], &cbai, &cb[g]);
    }

    // Test 3 different clear colors (including non-0/1 fast-clear colors!)
    float colors[3][4] = {
        {0.5f, 0.25f, 0.75f, 1.0f},
        {0.0f, 1.0f, 0.0f, 1.0f},
        {0.2f, 0.6f, 0.1f, 1.0f},
    };
    auto lin2srgb = [](float c) -> uint8_t {
        float s = (c <= 0.0031308f) ? (c * 12.92f) : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
        int v = (int)std::lround(s * 255.0f);
        return (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v));
    };

    for (int t = 0; t < 3; ++t) {
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        vkResetCommandBuffer(cb[1], 0);
        vkBeginCommandBuffer(cb[1], &bi);
        VkClearValue cv{};
        memcpy(cv.color.float32, colors[t], sizeof(colors[t]));
        VkRenderPassBeginInfo rpb{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        rpb.renderPass = rp1; rpb.framebuffer = fb1;
        rpb.renderArea = {{0, 0}, {W, H}};
        rpb.clearValueCount = 1; rpb.pClearValues = &cv;
        vkCmdBeginRenderPass(cb[1], &rpb, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdEndRenderPass(cb[1]);
        // Same releaseCb1 barrier as swapchain.cpp
        VkImageMemoryBarrier flush1{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        flush1.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        flush1.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        flush1.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        flush1.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        flush1.image = img[1];
        flush1.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdPipelineBarrier(cb[1], VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &flush1);
        vkEndCommandBuffer(cb[1]);
        VkSubmitInfo si1{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si1.commandBufferCount = 1; si1.pCommandBuffers = &cb[1];
        vkQueueSubmit(q[1], 1, &si1, VK_NULL_HANDLE);
        vkQueueWaitIdle(q[1]);

        // Now GPU0 copyCb0 (EXACT same barriers as swapchain.cpp!)
        vkResetCommandBuffer(cb[0], 0);
        vkBeginCommandBuffer(cb[0], &bi);
        VkImageMemoryBarrier b0[2] = {};
        b0[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b0[0].srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
        b0[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        b0[0].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        b0[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        b0[0].image = img[0];
        b0[0].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        b0[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b0[1].srcAccessMask = 0;
        b0[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b0[1].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b0[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b0[1].image = dstImg0;
        b0[1].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdPipelineBarrier(cb[0], VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, b0);

        VkImageCopy ic{};
        ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        ic.extent = {W, H, 1};
        vkCmdCopyImage(cb[0], img[0], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dstImg0, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ic);

        VkImageMemoryBarrier rb{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        rb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; rb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        rb.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; rb.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        rb.image = dstImg0; rb.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdPipelineBarrier(cb[0], VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &rb);
        VkBufferImageCopy bic{}; bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}; bic.imageExtent = {W, H, 1};
        vkCmdCopyImageToBuffer(cb[0], dstImg0, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rbBuf, 1, &bic);
        vkEndCommandBuffer(cb[0]);
        VkSubmitInfo si0{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si0.commandBufferCount = 1; si0.pCommandBuffers = &cb[0];
        vkQueueSubmit(q[0], 1, &si0, VK_NULL_HANDLE);
        vkQueueWaitIdle(q[0]);

        uint8_t* px = nullptr;
        vkMapMemory(dev[0], rbMem, 0, W*H*4, 0, (void**)&px);
        uint8_t expB = lin2srgb(colors[t][2]), expG = lin2srgb(colors[t][1]), expR = lin2srgb(colors[t][0]);
        size_t bad = 0;
        for (size_t i = 0; i < (size_t)W*H; ++i) {
            if (abs((int)px[i*4+0] - expB) > 1 || abs((int)px[i*4+1] - expG) > 1 || abs((int)px[i*4+2] - expR) > 1)
                bad++;
        }
        printf("Test %d (sRGB LOAD_OP_CLEAR): first_px BGRA=(%u,%u,%u,%u) expected=(%u,%u,%u,255) mismatches=%zu/%u\n",
               t, px[0], px[1], px[2], px[3], expB, expG, expR, bad, W*H);
        vkUnmapMemory(dev[0], rbMem);
    }

    vkDestroyFramebuffer(dev[1], fb1, nullptr);
    vkDestroyRenderPass(dev[1], rp1, nullptr);
    vkDestroyImageView(dev[1], iv1, nullptr);
    vkDestroyBuffer(dev[0], rbBuf, nullptr);
    vkFreeMemory(dev[0], rbMem, nullptr);
    vkDestroyImage(dev[0], dstImg0, nullptr);
    vkFreeMemory(dev[0], dstMem0, nullptr);
    for (int g = 0; g < 2; ++g) {
        vkDestroyCommandPool(dev[g], cp[g], nullptr);
        vkDestroyImage(dev[g], img[g], nullptr);
        vkFreeMemory(dev[g], mem[g], nullptr);
        vkDestroyDevice(dev[g], nullptr);
    }
    munmap(ptr, sz);
    vkDestroyInstance(inst, nullptr);
    return 0;
}
