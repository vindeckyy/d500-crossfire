#include <vulkan/vulkan.h>
#include <vulkan/vk_icd.h>
#include <dlfcn.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <chrono>

#define VK_CHECK(expr) do { \
    VkResult _r = (expr); \
    if (_r != VK_SUCCESS) { \
        fprintf(stderr, "VK_CHECK failed at line %d: %s -> %d\n", __LINE__, #expr, (int)_r); \
        return 1; \
    } \
} while(0)

int main() {
    void* lib = dlopen("/usr/lib/libvulkan_radeon.so", RTLD_NOW | RTLD_LOCAL);
    auto pGipa = (PFN_vkGetInstanceProcAddr)dlsym(lib, "vk_icdGetInstanceProcAddr");
    auto pCreateInstance = (PFN_vkCreateInstance)pGipa(VK_NULL_HANDLE, "vkCreateInstance");
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_3;
    const char* instExts[] = {
        VK_KHR_EXTERNAL_MEMORY_CAPABILITIES_EXTENSION_NAME,
        VK_KHR_EXTERNAL_SEMAPHORE_CAPABILITIES_EXTENSION_NAME,
        VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME,
    };
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app; ici.enabledExtensionCount = 3; ici.ppEnabledExtensionNames = instExts;
    VkInstance inst; VK_CHECK(pCreateInstance(&ici, nullptr, &inst));

    auto pEnumPD = (PFN_vkEnumeratePhysicalDevices)pGipa(inst, "vkEnumeratePhysicalDevices");
    auto pCreateDevice = (PFN_vkCreateDevice)pGipa(inst, "vkCreateDevice");
    auto pGdpa = (PFN_vkGetDeviceProcAddr)pGipa(inst, "vkGetDeviceProcAddr");
    uint32_t pdCount = 2; VkPhysicalDevice pds[2];
    VK_CHECK(pEnumPD(inst, &pdCount, pds));

    const char* devExts[] = {
        VK_KHR_EXTERNAL_MEMORY_EXTENSION_NAME, VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
        VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME,
        VK_KHR_EXTERNAL_SEMAPHORE_EXTENSION_NAME, VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME,
    };
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = 0; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 5; dci.ppEnabledExtensionNames = devExts;
    VkDevice dev[2]; VkQueue q[2];
    for (int i = 0; i < 2; i++) {
        VK_CHECK(pCreateDevice(pds[i], &dci, nullptr, &dev[i]));
        ((PFN_vkGetDeviceQueue)pGdpa(dev[i], "vkGetDeviceQueue"))(dev[i], 0, 0, &q[i]);
    }
    #define F(n, i) ((PFN_##n)pGdpa(dev[i], #n))

    const uint32_t W = 1920, H = 1080;
    const VkDeviceSize BYTES = (VkDeviceSize)W * H * 4;

    // Create shared OPTIMAL DMA-BUF image exported from GPU1 (mtype 0 VRAM vs mtype 5 GTT)
    for (int m : {0, 5}) {
        const char* label = (m == 0) ? "OPTIMAL-VRAM-EXPORT" : "OPTIMAL-GTT5-EXPORT";
        VkExternalMemoryImageCreateInfo extI{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO};
        extI.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        VkImageCreateInfo shCi{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, &extI};
        shCi.imageType = VK_IMAGE_TYPE_2D; shCi.format = VK_FORMAT_B8G8R8A8_UNORM;
        shCi.extent = {W, H, 1}; shCi.mipLevels = 1; shCi.arrayLayers = 1;
        shCi.samples = VK_SAMPLE_COUNT_1_BIT; shCi.tiling = VK_IMAGE_TILING_OPTIMAL;
        shCi.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

        VkImage shImg[2];
        VK_CHECK(F(vkCreateImage, 1)(dev[1], &shCi, nullptr, &shImg[1]));
        VK_CHECK(F(vkCreateImage, 0)(dev[0], &shCi, nullptr, &shImg[0]));
        VkMemoryRequirements mr1, mr0;
        F(vkGetImageMemoryRequirements, 1)(dev[1], shImg[1], &mr1);
        F(vkGetImageMemoryRequirements, 0)(dev[0], shImg[0], &mr0);

        VkExportMemoryAllocateInfo exp{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
        exp.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        VkMemoryDedicatedAllocateInfo ded1{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, &exp};
        ded1.image = shImg[1];
        VkMemoryAllocateInfo mai1{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &ded1};
        mai1.allocationSize = mr1.size; mai1.memoryTypeIndex = m;
        VkDeviceMemory mem1; VK_CHECK(F(vkAllocateMemory, 1)(dev[1], &mai1, nullptr, &mem1));
        VK_CHECK(F(vkBindImageMemory, 1)(dev[1], shImg[1], mem1, 0));

        VkMemoryGetFdInfoKHR gf{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
        gf.memory = mem1; gf.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        int fd = -1; VK_CHECK(F(vkGetMemoryFdKHR, 1)(dev[1], &gf, &fd));
        VkMemoryFdPropertiesKHR fdp{VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR};
        VK_CHECK(F(vkGetMemoryFdPropertiesKHR, 0)(dev[0], VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, fd, &fdp));
        VkImportMemoryFdInfoKHR imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR};
        imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT; imp.fd = fd;
        VkMemoryDedicatedAllocateInfo ded0{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, &imp};
        ded0.image = shImg[0];
        VkMemoryAllocateInfo mai0{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &ded0};
        mai0.allocationSize = mr0.size; mai0.memoryTypeIndex = __builtin_ctz(fdp.memoryTypeBits & mr0.memoryTypeBits);
        VkDeviceMemory mem0; VK_CHECK(F(vkAllocateMemory, 0)(dev[0], &mai0, nullptr, &mem0));
        VK_CHECK(F(vkBindImageMemory, 0)(dev[0], shImg[0], mem0, 0));

        // Upload unique pixel pattern on GPU1 -> shImg[1], then read back on GPU0 from shImg[0]!
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = BYTES; bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VkBuffer srcBuf, dstBuf;
        VK_CHECK(F(vkCreateBuffer, 1)(dev[1], &bci, nullptr, &srcBuf));
        VK_CHECK(F(vkCreateBuffer, 0)(dev[0], &bci, nullptr, &dstBuf));
        VkMemoryRequirements bmr1, bmr0;
        F(vkGetBufferMemoryRequirements, 1)(dev[1], srcBuf, &bmr1);
        F(vkGetBufferMemoryRequirements, 0)(dev[0], dstBuf, &bmr0);
        VkMemoryAllocateInfo bmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        bmai.allocationSize = bmr1.size; bmai.memoryTypeIndex = 5;
        VkDeviceMemory srcMem, dstMem;
        VK_CHECK(F(vkAllocateMemory, 1)(dev[1], &bmai, nullptr, &srcMem));
        VK_CHECK(F(vkBindBufferMemory, 1)(dev[1], srcBuf, srcMem, 0));
        bmai.allocationSize = bmr0.size;
        VK_CHECK(F(vkAllocateMemory, 0)(dev[0], &bmai, nullptr, &dstMem));
        VK_CHECK(F(vkBindBufferMemory, 0)(dev[0], dstBuf, dstMem, 0));

        uint32_t* sp = nullptr;
        VK_CHECK(F(vkMapMemory, 1)(dev[1], srcMem, 0, BYTES, 0, (void**)&sp));
        for (uint32_t y = 0; y < H; y++)
            for (uint32_t x = 0; x < W; x++)
                sp[y * W + x] = 0xFF000000u | ((x & 0xFF) << 16) | ((y & 0xFF) << 8) | ((x ^ y) & 0xFF);
        F(vkUnmapMemory, 1)(dev[1], srcMem);

        VkCommandPool pool[2]; VkCommandBuffer cb[2];
        for (int i = 0; i < 2; i++) {
            VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
            pci.queueFamilyIndex = 0;
            VK_CHECK(F(vkCreateCommandPool, i)(dev[i], &pci, nullptr, &pool[i]));
            VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            cbai.commandPool = pool[i]; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
            VK_CHECK(F(vkAllocateCommandBuffers, i)(dev[i], &cbai, &cb[i]));
        }

        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VkBufferImageCopy bic{};
        bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        bic.imageExtent = {W, H, 1};

        // GPU1 writes pattern into shImg[1]
        VK_CHECK(F(vkBeginCommandBuffer, 1)(cb[1], &bi));
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED; b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b.image = shImg[1]; b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        F(vkCmdPipelineBarrier, 1)(cb[1], VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
        F(vkCmdCopyBufferToImage, 1)(cb[1], srcBuf, shImg[1], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
        b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        F(vkCmdPipelineBarrier, 1)(cb[1], VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
        VK_CHECK(F(vkEndCommandBuffer, 1)(cb[1]));

        VkExportSemaphoreCreateInfo esci{VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO};
        esci.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
        VkSemaphoreCreateInfo sci1{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &esci};
        VkSemaphoreCreateInfo sci0{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        VkSemaphore sem1, sem0;
        VK_CHECK(F(vkCreateSemaphore, 1)(dev[1], &sci1, nullptr, &sem1));
        VK_CHECK(F(vkCreateSemaphore, 0)(dev[0], &sci0, nullptr, &sem0));

        VkSubmitInfo si1{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si1.commandBufferCount = 1; si1.pCommandBuffers = &cb[1];
        si1.signalSemaphoreCount = 1; si1.pSignalSemaphores = &sem1;
        VK_CHECK(F(vkQueueSubmit, 1)(q[1], 1, &si1, VK_NULL_HANDLE));

        VkSemaphoreGetFdInfoKHR sgf{VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR};
        sgf.semaphore = sem1; sgf.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
        int sfd = -1; VK_CHECK(F(vkGetSemaphoreFdKHR, 1)(dev[1], &sgf, &sfd));
        VkImportSemaphoreFdInfoKHR isf{VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR};
        isf.semaphore = sem0; isf.flags = VK_SEMAPHORE_IMPORT_TEMPORARY_BIT;
        isf.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT; isf.fd = sfd;
        VK_CHECK(F(vkImportSemaphoreFdKHR, 0)(dev[0], &isf));

        // GPU0 reads shImg[0] -> dstBuf
        VK_CHECK(F(vkBeginCommandBuffer, 0)(cb[0], &bi));
        b.image = shImg[0]; b.oldLayout = VK_IMAGE_LAYOUT_GENERAL; b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        F(vkCmdPipelineBarrier, 0)(cb[0], VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
        F(vkCmdCopyImageToBuffer, 0)(cb[0], shImg[0], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dstBuf, 1, &bic);
        VK_CHECK(F(vkEndCommandBuffer, 0)(cb[0]));

        VkPipelineStageFlags ws = VK_PIPELINE_STAGE_TRANSFER_BIT;
        VkSubmitInfo si0{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si0.waitSemaphoreCount = 1; si0.pWaitSemaphores = &sem0; si0.pWaitDstStageMask = &ws;
        si0.commandBufferCount = 1; si0.pCommandBuffers = &cb[0];
        VK_CHECK(F(vkQueueSubmit, 0)(q[0], 1, &si0, VK_NULL_HANDLE));
        VK_CHECK(F(vkQueueWaitIdle, 0)(q[0]));

        uint32_t* dp = nullptr;
        VK_CHECK(F(vkMapMemory, 0)(dev[0], dstMem, 0, BYTES, 0, (void**)&dp));
        uint64_t mismatches = 0;
        for (uint32_t y = 0; y < H; y++) {
            for (uint32_t x = 0; x < W; x++) {
                uint32_t expPx = 0xFF000000u | ((x & 0xFF) << 16) | ((y & 0xFF) << 8) | ((x ^ y) & 0xFF);
                if (dp[y * W + x] != expPx) mismatches++;
            }
        }
        printf("[%s] Pixel verification across %u pixels: mismatches=%llu -> %s!\n",
               label, W * H, (unsigned long long)mismatches, mismatches == 0 ? "100% BIT-EXACT" : "CORRUPTED");
        F(vkUnmapMemory, 0)(dev[0], dstMem);
    }
    return 0;
}
