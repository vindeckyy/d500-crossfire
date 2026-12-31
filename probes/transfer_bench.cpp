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

    VkCommandPool pool[2]; VkCommandBuffer cb[2];
    for (int i = 0; i < 2; i++) {
        VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT; pci.queueFamilyIndex = 0;
        VK_CHECK(F(vkCreateCommandPool, i)(dev[i], &pci, nullptr, &pool[i]));
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = pool[i]; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
        VK_CHECK(F(vkAllocateCommandBuffers, i)(dev[i], &cbai, &cb[i]));
    }

    // Create VRAM optimal images on GPU0 & GPU1
    VkImageCreateInfo iciImg{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    iciImg.imageType = VK_IMAGE_TYPE_2D; iciImg.format = VK_FORMAT_B8G8R8A8_UNORM;
    iciImg.extent = {W, H, 1}; iciImg.mipLevels = 1; iciImg.arrayLayers = 1;
    iciImg.samples = VK_SAMPLE_COUNT_1_BIT; iciImg.tiling = VK_IMAGE_TILING_OPTIMAL;
    iciImg.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    VkImage vramImg[2]; VkDeviceMemory vramMem[2];
    for (int i = 0; i < 2; i++) {
        VK_CHECK(F(vkCreateImage, i)(dev[i], &iciImg, nullptr, &vramImg[i]));
        VkMemoryRequirements mr; F(vkGetImageMemoryRequirements, i)(dev[i], vramImg[i], &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size; mai.memoryTypeIndex = 0; // DEVICE_LOCAL
        VK_CHECK(F(vkAllocateMemory, i)(dev[i], &mai, nullptr, &vramMem[i]));
        VK_CHECK(F(vkBindImageMemory, i)(dev[i], vramImg[i], vramMem[i], 0));
    }

    // Test Buffer-based DMA-BUF transfer for memoryType 2 (WC GTT) and memoryType 5 (Cached GTT)
    for (uint32_t mtype : {2u, 5u}) {
        VkExternalMemoryBufferCreateInfo extB{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
        extB.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &extB};
        bci.size = BYTES;
        bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VkBuffer buf[2];
        VK_CHECK(F(vkCreateBuffer, 1)(dev[1], &bci, nullptr, &buf[1]));
        VK_CHECK(F(vkCreateBuffer, 0)(dev[0], &bci, nullptr, &buf[0]));
        VkMemoryRequirements mr1, mr0;
        F(vkGetBufferMemoryRequirements, 1)(dev[1], buf[1], &mr1);
        F(vkGetBufferMemoryRequirements, 0)(dev[0], buf[0], &mr0);

        VkExportMemoryAllocateInfo exp{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
        exp.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        VkMemoryAllocateInfo mai1{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &exp};
        mai1.allocationSize = mr1.size; mai1.memoryTypeIndex = mtype;
        VkDeviceMemory mem1;
        VK_CHECK(F(vkAllocateMemory, 1)(dev[1], &mai1, nullptr, &mem1));
        VK_CHECK(F(vkBindBufferMemory, 1)(dev[1], buf[1], mem1, 0));

        VkMemoryGetFdInfoKHR gf{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
        gf.memory = mem1; gf.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        int fd = -1; VK_CHECK(F(vkGetMemoryFdKHR, 1)(dev[1], &gf, &fd));
        VkMemoryFdPropertiesKHR fdp{VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR};
        VK_CHECK(F(vkGetMemoryFdPropertiesKHR, 0)(dev[0], VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, fd, &fdp));
        uint32_t impType = (fdp.memoryTypeBits & (1u << mtype)) ? mtype : __builtin_ctz(fdp.memoryTypeBits & mr0.memoryTypeBits);
        VkImportMemoryFdInfoKHR imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR};
        imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT; imp.fd = fd;
        VkMemoryAllocateInfo mai0{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &imp};
        mai0.allocationSize = mr0.size; mai0.memoryTypeIndex = impType;
        VkDeviceMemory mem0;
        VK_CHECK(F(vkAllocateMemory, 0)(dev[0], &mai0, nullptr, &mem0));
        VK_CHECK(F(vkBindBufferMemory, 0)(dev[0], buf[0], mem0, 0));

        // Pre-record CBs
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VkBufferImageCopy bic{};
        bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        bic.imageExtent = {W, H, 1};

        // Transition vramImg[1] -> TRANSFER_SRC, vramImg[0] -> TRANSFER_DST once
        VK_CHECK(F(vkBeginCommandBuffer, 1)(cb[1], &bi));
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED; b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        b.image = vramImg[1]; b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        F(vkCmdPipelineBarrier, 1)(cb[1], VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
        F(vkCmdCopyImageToBuffer, 1)(cb[1], vramImg[1], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buf[1], 1, &bic);
        VK_CHECK(F(vkEndCommandBuffer, 1)(cb[1]));

        VK_CHECK(F(vkBeginCommandBuffer, 0)(cb[0], &bi));
        b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; b.image = vramImg[0];
        F(vkCmdPipelineBarrier, 0)(cb[0], VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
        F(vkCmdCopyBufferToImage, 0)(cb[0], buf[0], vramImg[0], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
        VK_CHECK(F(vkEndCommandBuffer, 0)(cb[0]));

        VkExportSemaphoreCreateInfo esci{VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO};
        esci.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
        VkSemaphoreCreateInfo sci1{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &esci};
        VkSemaphoreCreateInfo sci0{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        VkSemaphore sem1, sem0;
        VK_CHECK(F(vkCreateSemaphore, 1)(dev[1], &sci1, nullptr, &sem1));
        VK_CHECK(F(vkCreateSemaphore, 0)(dev[0], &sci0, nullptr, &sem0));
        VkFence f1, f0; VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VK_CHECK(F(vkCreateFence, 1)(dev[1], &fci, nullptr, &f1));
        VK_CHECK(F(vkCreateFence, 0)(dev[0], &fci, nullptr, &f0));

        // 1. Measure GPU1->GTT alone
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 50; it++) {
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb[1];
            VK_CHECK(F(vkResetFences, 1)(dev[1], 1, &f1));
            VK_CHECK(F(vkQueueSubmit, 1)(q[1], 1, &si, f1));
            VK_CHECK(F(vkWaitForFences, 1)(dev[1], 1, &f1, VK_TRUE, UINT64_MAX));
        }
        double gpu1Ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 50.0;

        // 2. Measure GTT->GPU0 alone
        t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 50; it++) {
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb[0];
            VK_CHECK(F(vkResetFences, 0)(dev[0], 1, &f0));
            VK_CHECK(F(vkQueueSubmit, 0)(q[0], 1, &si, f0));
            VK_CHECK(F(vkWaitForFences, 0)(dev[0], 1, &f0, VK_TRUE, UINT64_MAX));
        }
        double gpu0Ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 50.0;

        // 3. Measure full GPU1->GTT->SYNC_FD->GPU0
        t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 50; it++) {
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
            VkPipelineStageFlags ws = VK_PIPELINE_STAGE_TRANSFER_BIT;
            VkSubmitInfo si0{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si0.waitSemaphoreCount = 1; si0.pWaitSemaphores = &sem0; si0.pWaitDstStageMask = &ws;
            si0.commandBufferCount = 1; si0.pCommandBuffers = &cb[0];
            VK_CHECK(F(vkResetFences, 0)(dev[0], 1, &f0));
            VK_CHECK(F(vkQueueSubmit, 0)(q[0], 1, &si0, f0));
            VK_CHECK(F(vkWaitForFences, 0)(dev[0], 1, &f0, VK_TRUE, UINT64_MAX));
        }
        double bothMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 50.0;

        printf("[BUF-DMABUF mtype=%u (imp=%u)] GPU1->GTT=%.3f ms (%.2f GB/s) | GTT->GPU0=%.3f ms (%.2f GB/s) | Full+SYNC_FD=%.3f ms (%.2f GB/s, max=%.0f FPS)\n",
               mtype, impType,
               gpu1Ms, (BYTES/1e9)/(gpu1Ms/1e3),
               gpu0Ms, (BYTES/1e9)/(gpu0Ms/1e3),
               bothMs, (BYTES/1e9)/(bothMs/1e3), 1000.0/bothMs);

        // 4. Measure pipelined throughput (50 back-to-back without waiting each iteration)
        t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 50; it++) {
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
            VkPipelineStageFlags ws = VK_PIPELINE_STAGE_TRANSFER_BIT;
            VkSubmitInfo si0{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si0.waitSemaphoreCount = 1; si0.pWaitSemaphores = &sem0; si0.pWaitDstStageMask = &ws;
            si0.commandBufferCount = 1; si0.pCommandBuffers = &cb[0];
            VK_CHECK(F(vkQueueSubmit, 0)(q[0], 1, &si0, (it == 49) ? f0 : VK_NULL_HANDLE));
        }
        VK_CHECK(F(vkWaitForFences, 0)(dev[0], 1, &f0, VK_TRUE, UINT64_MAX));
        double pipeMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 50.0;
        printf("[BUF-DMABUF mtype=%u PIPELINED] avg=%.3f ms/frame (%.2f GB/s, max=%.0f FPS)\n",
               mtype, pipeMs, (BYTES/1e9)/(pipeMs/1e3), 1000.0/pipeMs);
    }

    // Also test DIRECT single-copy: GPU1 renders into Optimal/Linear DMA-BUF image -> GPU0 copies directly to swapchain (ONLY 1 copy!)
    {
        VkExternalMemoryImageCreateInfo extI{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO};
        extI.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        VkImageCreateInfo shCi = iciImg;
        shCi.pNext = &extI;
        shCi.tiling = VK_IMAGE_TILING_OPTIMAL;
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
        mai1.allocationSize = mr1.size; mai1.memoryTypeIndex = 0; // VRAM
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

        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK_CHECK(F(vkBeginCommandBuffer, 0)(cb[0], &bi));
        VkImageMemoryBarrier b[2]{};
        b[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b[0].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED; b[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        b[0].image = shImg[0]; b[0].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        b[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b[1].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED; b[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b[1].image = vramImg[0]; b[1].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        F(vkCmdPipelineBarrier, 0)(cb[0], VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, b);
        VkImageCopy reg{};
        reg.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        reg.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        reg.extent = {W, H, 1};
        F(vkCmdCopyImage, 0)(cb[0], shImg[0], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, vramImg[0], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &reg);
        VK_CHECK(F(vkEndCommandBuffer, 0)(cb[0]));

        VkFence f0; VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VK_CHECK(F(vkCreateFence, 0)(dev[0], &fci, nullptr, &f0));
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 50; it++) {
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb[0];
            VK_CHECK(F(vkQueueSubmit, 0)(q[0], 1, &si, (it == 49) ? f0 : VK_NULL_HANDLE));
        }
        VK_CHECK(F(vkWaitForFences, 0)(dev[0], 1, &f0, VK_TRUE, UINT64_MAX));
        double singleMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 50.0;
        printf("[DIRECT OPTIMAL-DMABUF 1-COPY] avg=%.3f ms/frame (%.2f GB/s, max=%.0f FPS)\n",
               singleMs, (BYTES/1e9)/(singleMs/1e3), 1000.0/singleMs);
    }
    return 0;
}
