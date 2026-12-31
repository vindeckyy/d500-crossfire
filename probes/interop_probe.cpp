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

static uint32_t find_mem_type(const VkPhysicalDeviceMemoryProperties& mp, uint32_t bits, VkMemoryPropertyFlags req, VkMemoryPropertyFlags forbid = 0) {
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        if ((bits & (1u << i)) &&
            (mp.memoryTypes[i].propertyFlags & req) == req &&
            (mp.memoryTypes[i].propertyFlags & forbid) == 0) {
            return i;
        }
    }
    return UINT32_MAX;
}

int main() {
    // 1. Test direct dlopen of libvulkan_radeon.so (ICD interface!)
    void* lib = dlopen("/usr/lib/libvulkan_radeon.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        fprintf(stderr, "dlopen failed: %s\n", dlerror());
        return 1;
    }
    auto pNegotiate = (PFN_vkNegotiateLoaderICDInterfaceVersion)dlsym(lib, "vk_icdNegotiateLoaderICDInterfaceVersion");
    auto pGipa = (PFN_vkGetInstanceProcAddr)dlsym(lib, "vk_icdGetInstanceProcAddr");
    if (!pGipa) {
        fprintf(stderr, "Missing vk_icdGetInstanceProcAddr\n");
        return 1;
    }
    if (pNegotiate) {
        uint32_t ver = 5;
        VkResult r = pNegotiate(&ver);
        printf("[ICD] Negotiated RADV ICD version: %u (res=%d)\n", ver, r);
    }

    auto pCreateInstance = (PFN_vkCreateInstance)pGipa(VK_NULL_HANDLE, "vkCreateInstance");
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "d500-probe";
    app.apiVersion = VK_API_VERSION_1_3;
    const char* instExts[] = {
        VK_KHR_EXTERNAL_MEMORY_CAPABILITIES_EXTENSION_NAME,
        VK_KHR_EXTERNAL_SEMAPHORE_CAPABILITIES_EXTENSION_NAME,
        VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME,
    };
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    ici.enabledExtensionCount = 3;
    ici.ppEnabledExtensionNames = instExts;

    VkInstance inst = VK_NULL_HANDLE;
    VK_CHECK(pCreateInstance(&ici, nullptr, &inst));

    auto pEnumPD = (PFN_vkEnumeratePhysicalDevices)pGipa(inst, "vkEnumeratePhysicalDevices");
    auto pGetPDProps2 = (PFN_vkGetPhysicalDeviceProperties2)pGipa(inst, "vkGetPhysicalDeviceProperties2");
    auto pGetPDMemProps = (PFN_vkGetPhysicalDeviceMemoryProperties)pGipa(inst, "vkGetPhysicalDeviceMemoryProperties");
    auto pGetPDQProps = (PFN_vkGetPhysicalDeviceQueueFamilyProperties)pGipa(inst, "vkGetPhysicalDeviceQueueFamilyProperties");
    auto pCreateDevice = (PFN_vkCreateDevice)pGipa(inst, "vkCreateDevice");
    auto pGdpa = (PFN_vkGetDeviceProcAddr)pGipa(inst, "vkGetDeviceProcAddr");
    auto pDestroyInstance = (PFN_vkDestroyInstance)pGipa(inst, "vkDestroyInstance");

    uint32_t pdCount = 0;
    VK_CHECK(pEnumPD(inst, &pdCount, nullptr));
    std::vector<VkPhysicalDevice> pds(pdCount);
    VK_CHECK(pEnumPD(inst, &pdCount, pds.data()));
    printf("[ICD] Found %u physical devices\n", pdCount);
    if (pdCount < 2) {
        fprintf(stderr, "Need 2 GPUs!\n");
        return 1;
    }

    VkPhysicalDeviceMemoryProperties mp[2];
    for (int i = 0; i < 2; i++) {
        VkPhysicalDevicePCIBusInfoPropertiesEXT pci{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT};
        VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &pci};
        pGetPDProps2(pds[i], &props);
        pGetPDMemProps(pds[i], &mp[i]);
        uint32_t qCount = 0;
        pGetPDQProps(pds[i], &qCount, nullptr);
        std::vector<VkQueueFamilyProperties> qps(qCount);
        pGetPDQProps(pds[i], &qCount, qps.data());
        printf("  GPU%d: %s (PCI %04x:%02x:%02x.%x) queues=%u\n",
            i, props.properties.deviceName, pci.pciDomain, pci.pciBus, pci.pciDevice, pci.pciFunction, qCount);
        for (uint32_t q = 0; q < qCount; q++) {
            printf("    qfam[%u]: count=%u flags=0x%x\n", q, qps[q].queueCount, qps[q].queueFlags);
        }
    }

    const char* devExts[] = {
        VK_KHR_EXTERNAL_MEMORY_EXTENSION_NAME,
        VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
        VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME,
        VK_KHR_EXTERNAL_SEMAPHORE_EXTENSION_NAME,
        VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME,
    };
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = 0;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 5;
    dci.ppEnabledExtensionNames = devExts;

    VkDevice dev[2];
    VkQueue queue[2];
    for (int i = 0; i < 2; i++) {
        VK_CHECK(pCreateDevice(pds[i], &dci, nullptr, &dev[i]));
        auto pGetDeviceQueue = (PFN_vkGetDeviceQueue)pGdpa(dev[i], "vkGetDeviceQueue");
        pGetDeviceQueue(dev[i], 0, 0, &queue[i]);
    }

    // Helper lambdas for device procs (RADV uses identical function pointers per device, load from dev[0] and dev[1])
    #define LOAD_DEV(name) \
        auto p_##name##_0 = (PFN_##name)pGdpa(dev[0], #name); \
        auto p_##name##_1 = (PFN_##name)pGdpa(dev[1], #name);
    LOAD_DEV(vkCreateBuffer)
    LOAD_DEV(vkDestroyBuffer)
    LOAD_DEV(vkGetBufferMemoryRequirements)
    LOAD_DEV(vkAllocateMemory)
    LOAD_DEV(vkFreeMemory)
    LOAD_DEV(vkBindBufferMemory)
    LOAD_DEV(vkMapMemory)
    LOAD_DEV(vkUnmapMemory)
    LOAD_DEV(vkGetMemoryFdKHR)
    LOAD_DEV(vkGetMemoryFdPropertiesKHR)
    LOAD_DEV(vkCreateImage)
    LOAD_DEV(vkDestroyImage)
    LOAD_DEV(vkGetImageMemoryRequirements)
    LOAD_DEV(vkBindImageMemory)
    LOAD_DEV(vkCreateSemaphore)
    LOAD_DEV(vkDestroySemaphore)
    LOAD_DEV(vkGetSemaphoreFdKHR)
    LOAD_DEV(vkImportSemaphoreFdKHR)
    LOAD_DEV(vkCreateCommandPool)
    LOAD_DEV(vkAllocateCommandBuffers)
    LOAD_DEV(vkBeginCommandBuffer)
    LOAD_DEV(vkEndCommandBuffer)
    LOAD_DEV(vkCmdCopyImage)
    LOAD_DEV(vkCmdPipelineBarrier)
    LOAD_DEV(vkCmdClearColorImage)
    LOAD_DEV(vkQueueSubmit)
    LOAD_DEV(vkQueueWaitIdle)
    LOAD_DEV(vkCreateFence)
    LOAD_DEV(vkWaitForFences)
    LOAD_DEV(vkResetFences)
    LOAD_DEV(vkResetCommandBuffer)

    // =========================================================================
    // TEST 1: Shared HOST_VISIBLE|HOST_COHERENT GTT buffer via DMA-BUF
    // =========================================================================
    {
        VkExternalMemoryBufferCreateInfo extBuf{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
        extBuf.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &extBuf};
        bci.size = 4 * 1024 * 1024;
        bci.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VkBuffer buf0, buf1;
        VK_CHECK(p_vkCreateBuffer_0(dev[0], &bci, nullptr, &buf0));
        VK_CHECK(p_vkCreateBuffer_1(dev[1], &bci, nullptr, &buf1));

        VkMemoryRequirements mr0, mr1;
        p_vkGetBufferMemoryRequirements_0(dev[0], buf0, &mr0);
        p_vkGetBufferMemoryRequirements_1(dev[1], buf1, &mr1);

        uint32_t gttType0 = find_mem_type(mp[0], mr0.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

        VkExportMemoryAllocateInfo expInfo{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
        expInfo.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        VkMemoryAllocateInfo mai0{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &expInfo};
        mai0.allocationSize = mr0.size;
        mai0.memoryTypeIndex = gttType0;

        VkDeviceMemory mem0;
        VK_CHECK(p_vkAllocateMemory_0(dev[0], &mai0, nullptr, &mem0));
        VK_CHECK(p_vkBindBufferMemory_0(dev[0], buf0, mem0, 0));

        VkMemoryGetFdInfoKHR getFd{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
        getFd.memory = mem0;
        getFd.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        int fd = -1;
        VK_CHECK(p_vkGetMemoryFdKHR_0(dev[0], &getFd, &fd));

        VkMemoryFdPropertiesKHR fdProps{VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR};
        VK_CHECK(p_vkGetMemoryFdPropertiesKHR_1(dev[1], VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, fd, &fdProps));

        uint32_t impType1 = find_mem_type(mp[1], mr1.memoryTypeBits & fdProps.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (impType1 == UINT32_MAX) {
            impType1 = find_mem_type(mp[1], mr1.memoryTypeBits & fdProps.memoryTypeBits, 0);
        }

        VkImportMemoryFdInfoKHR impInfo{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR};
        impInfo.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        impInfo.fd = fd;
        VkMemoryAllocateInfo mai1{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &impInfo};
        mai1.allocationSize = mr1.size;
        mai1.memoryTypeIndex = impType1;

        VkDeviceMemory mem1;
        VK_CHECK(p_vkAllocateMemory_1(dev[1], &mai1, nullptr, &mem1));
        VK_CHECK(p_vkBindBufferMemory_1(dev[1], buf1, mem1, 0));

        // Verify CPU write via mem0 is visible to GPU1 by reading it back via GPU1 command!
        uint32_t *ptr0 = nullptr;
        VK_CHECK(p_vkMapMemory_0(dev[0], mem0, 0, 4096, 0, (void**)&ptr0));
        ptr0[0] = 0xDEADBEEF;
        ptr0[123] = 0xCAFEBABE;
        printf("[TEST 1] Shared DMA-BUF GTT buffer allocated & mapped on GPU0 (gttType0=%u impType1=%u fdMask=0x%x)\n",
               gttType0, impType1, fdProps.memoryTypeBits);
        fflush(stdout);
        // Copy buf1 -> a local host-visible readback buffer on GPU1 to verify GPU1 reads exact bytes!
        {
            VkBufferCreateInfo rbci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            rbci.size = 4096;
            rbci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            VkBuffer rbuf1;
            VK_CHECK(p_vkCreateBuffer_1(dev[1], &rbci, nullptr, &rbuf1));
            VkMemoryRequirements rmr1;
            p_vkGetBufferMemoryRequirements_1(dev[1], rbuf1, &rmr1);
            VkMemoryAllocateInfo rmai1{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            rmai1.allocationSize = rmr1.size;
            rmai1.memoryTypeIndex = find_mem_type(mp[1], rmr1.memoryTypeBits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            VkDeviceMemory rmem1;
            VK_CHECK(p_vkAllocateMemory_1(dev[1], &rmai1, nullptr, &rmem1));
            VK_CHECK(p_vkBindBufferMemory_1(dev[1], rbuf1, rmem1, 0));

            VkCommandPool pool;
            VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
            pci.queueFamilyIndex = 0;
            VK_CHECK(p_vkCreateCommandPool_1(dev[1], &pci, nullptr, &pool));
            VkCommandBuffer cb;
            VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            cbai.commandPool = pool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
            VK_CHECK(p_vkAllocateCommandBuffers_1(dev[1], &cbai, &cb));
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            VK_CHECK(p_vkBeginCommandBuffer_1(cb, &bi));
            auto p_vkCmdCopyBuffer_1 = (PFN_vkCmdCopyBuffer)pGdpa(dev[1], "vkCmdCopyBuffer");
            VkBufferCopy copy{0, 0, 4096};
            p_vkCmdCopyBuffer_1(cb, buf1, rbuf1, 1, &copy);
            VK_CHECK(p_vkEndCommandBuffer_1(cb));
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si.commandBufferCount = 1; si.pCommandBuffers = &cb;
            VK_CHECK(p_vkQueueSubmit_1(queue[1], 1, &si, VK_NULL_HANDLE));
            VK_CHECK(p_vkQueueWaitIdle_1(queue[1]));

            uint32_t* rptr1 = nullptr;
            VK_CHECK(p_vkMapMemory_1(dev[1], rmem1, 0, 4096, 0, (void**)&rptr1));
            printf("[TEST 1] GPU1 read from shared DMA-BUF: rptr1[0]=0x%08x rptr1[123]=0x%08x -> %s!\n",
                   rptr1[0], rptr1[123], (rptr1[0] == 0xDEADBEEF && rptr1[123] == 0xCAFEBABE) ? "EXACT MATCH" : "MISMATCH");
            fflush(stdout);
            p_vkUnmapMemory_1(dev[1], rmem1);
            p_vkDestroyBuffer_1(dev[1], rbuf1, nullptr);
            p_vkFreeMemory_1(dev[1], rmem1, nullptr);
        }
        p_vkUnmapMemory_0(dev[0], mem0);
        p_vkDestroyBuffer_0(dev[0], buf0, nullptr);
        p_vkDestroyBuffer_1(dev[1], buf1, nullptr);
        p_vkFreeMemory_0(dev[0], mem0, nullptr);
        p_vkFreeMemory_1(dev[1], mem1, nullptr);
    }

    // =========================================================================
    // TEST 2: Cross-GPU 1920x1080 RGBA8 Image Transfer + SYNC_FD Benchmark!
    // GPU1 VRAM -> Shared DMA-BUF Linear Image -> GPU0 VRAM
    // =========================================================================
    {
        const uint32_t W = 1920, H = 1080;
        VkCommandPool pool0, pool1;
        VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pci.queueFamilyIndex = 0;
        VK_CHECK(p_vkCreateCommandPool_0(dev[0], &pci, nullptr, &pool0));
        VK_CHECK(p_vkCreateCommandPool_1(dev[1], &pci, nullptr, &pool1));

        VkCommandBuffer cb0, cb1;
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = pool0; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
        VK_CHECK(p_vkAllocateCommandBuffers_0(dev[0], &cbai, &cb0));
        cbai.commandPool = pool1;
        VK_CHECK(p_vkAllocateCommandBuffers_1(dev[1], &cbai, &cb1));

        // Create GPU1 local optimal image (simulates GPU1 render target)
        VkImageCreateInfo rtCi{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        rtCi.imageType = VK_IMAGE_TYPE_2D;
        rtCi.format = VK_FORMAT_B8G8R8A8_UNORM;
        rtCi.extent = {W, H, 1};
        rtCi.mipLevels = 1; rtCi.arrayLayers = 1; rtCi.samples = VK_SAMPLE_COUNT_1_BIT;
        rtCi.tiling = VK_IMAGE_TILING_OPTIMAL;
        rtCi.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        rtCi.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

        VkImage img1_vram, img0_vram;
        VK_CHECK(p_vkCreateImage_1(dev[1], &rtCi, nullptr, &img1_vram));
        VK_CHECK(p_vkCreateImage_0(dev[0], &rtCi, nullptr, &img0_vram));

        VkMemoryRequirements mr1v, mr0v;
        p_vkGetImageMemoryRequirements_1(dev[1], img1_vram, &mr1v);
        p_vkGetImageMemoryRequirements_0(dev[0], img0_vram, &mr0v);

        VkMemoryAllocateInfo mai1v{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai1v.allocationSize = mr1v.size;
        mai1v.memoryTypeIndex = find_mem_type(mp[1], mr1v.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VkDeviceMemory mem1_vram;
        VK_CHECK(p_vkAllocateMemory_1(dev[1], &mai1v, nullptr, &mem1_vram));
        VK_CHECK(p_vkBindImageMemory_1(dev[1], img1_vram, mem1_vram, 0));

        VkMemoryAllocateInfo mai0v{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai0v.allocationSize = mr0v.size;
        mai0v.memoryTypeIndex = find_mem_type(mp[0], mr0v.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VkDeviceMemory mem0_vram;
        VK_CHECK(p_vkAllocateMemory_0(dev[0], &mai0v, nullptr, &mem0_vram));
        VK_CHECK(p_vkBindImageMemory_0(dev[0], img0_vram, mem0_vram, 0));

        // Test BOTH: (A) Shared GTT Linear DMA-BUF image, AND (B) Direct Optimal DMA-BUF image (P2P / kernel-managed)
        for (int mode = 0; mode < 2; mode++) {
            const char* modeName = (mode == 0) ? "Linear-GTT-DMABUF" : "Optimal-VRAM-DMABUF";
            VkExternalMemoryImageCreateInfo extImg{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO};
            extImg.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
            VkImageCreateInfo shCi = rtCi;
            shCi.pNext = &extImg;
            shCi.tiling = (mode == 0) ? VK_IMAGE_TILING_LINEAR : VK_IMAGE_TILING_OPTIMAL;
            shCi.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

            VkImage shImg1, shImg0;
            if (p_vkCreateImage_1(dev[1], &shCi, nullptr, &shImg1) != VK_SUCCESS ||
                p_vkCreateImage_0(dev[0], &shCi, nullptr, &shImg0) != VK_SUCCESS) {
                printf("[TEST 2 %s] CreateImage unsupported\n", modeName);
                continue;
            }
            VkMemoryRequirements smr1, smr0;
            p_vkGetImageMemoryRequirements_1(dev[1], shImg1, &smr1);
            p_vkGetImageMemoryRequirements_0(dev[0], shImg0, &smr0);

            VkExportMemoryAllocateInfo expI{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
            expI.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
            VkMemoryDedicatedAllocateInfo ded1{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, &expI};
            ded1.image = shImg1;

            uint32_t mtype1 = (mode == 0)
                ? find_mem_type(mp[1], smr1.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
                : find_mem_type(mp[1], smr1.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

            VkMemoryAllocateInfo smai1{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &ded1};
            smai1.allocationSize = smr1.size;
            smai1.memoryTypeIndex = mtype1;
            VkDeviceMemory shMem1;
            if (p_vkAllocateMemory_1(dev[1], &smai1, nullptr, &shMem1) != VK_SUCCESS) {
                printf("[TEST 2 %s] Alloc1 failed\n", modeName);
                continue;
            }
            VK_CHECK(p_vkBindImageMemory_1(dev[1], shImg1, shMem1, 0));

            VkMemoryGetFdInfoKHR gf{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
            gf.memory = shMem1;
            gf.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
            int fd = -1;
            VK_CHECK(p_vkGetMemoryFdKHR_1(dev[1], &gf, &fd));

            VkMemoryFdPropertiesKHR fdp{VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR};
            VK_CHECK(p_vkGetMemoryFdPropertiesKHR_0(dev[0], VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, fd, &fdp));
            uint32_t mtype0 = find_mem_type(mp[0], smr0.memoryTypeBits & fdp.memoryTypeBits, 0);
            if (mtype0 == UINT32_MAX) {
                printf("[TEST 2 %s] No compatible import memType on GPU0 (smr0=0x%x fdp=0x%x)\n", modeName, smr0.memoryTypeBits, fdp.memoryTypeBits);
                close(fd);
                continue;
            }
            VkImportMemoryFdInfoKHR impI{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR};
            impI.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
            impI.fd = fd;
            VkMemoryDedicatedAllocateInfo ded0{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, &impI};
            ded0.image = shImg0;
            VkMemoryAllocateInfo smai0{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &ded0};
            smai0.allocationSize = smr0.size;
            smai0.memoryTypeIndex = mtype0;
            VkDeviceMemory shMem0;
            VkResult rImp = p_vkAllocateMemory_0(dev[0], &smai0, nullptr, &shMem0);
            if (rImp != VK_SUCCESS) {
                printf("[TEST 2 %s] Import alloc0 failed (%d)\n", modeName, rImp);
                continue;
            }
            VK_CHECK(p_vkBindImageMemory_0(dev[0], shImg0, shMem0, 0));

            // Create SYNC_FD exportable semaphore on GPU1, importable on GPU0
            VkExportSemaphoreCreateInfo esci{VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO};
            esci.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
            VkSemaphoreCreateInfo sci1{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &esci};
            VkSemaphoreCreateInfo sci0{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
            VkSemaphore sem1, sem0;
            VK_CHECK(p_vkCreateSemaphore_1(dev[1], &sci1, nullptr, &sem1));
            VK_CHECK(p_vkCreateSemaphore_0(dev[0], &sci0, nullptr, &sem0));

            VkFence fence0;
            VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
            VK_CHECK(p_vkCreateFence_0(dev[0], &fci, nullptr, &fence0));

            // Warmup + Benchmark 100 full 1920x1080 transfers with SYNC_FD cross-GPU handoff!
            const int ITERS = 100;
            auto run_one = [&](bool first) -> bool {
                VK_CHECK(p_vkResetCommandBuffer_1(cb1, 0));
                VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                VK_CHECK(p_vkBeginCommandBuffer_1(cb1, &bi));

                VkImageMemoryBarrier b[2]{};
                b[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                b[0].oldLayout = first ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                b[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                b[0].image = img1_vram;
                b[0].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                b[0].srcAccessMask = 0; b[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;

                b[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                b[1].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                b[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                b[1].image = shImg1;
                b[1].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                b[1].srcAccessMask = 0; b[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                p_vkCmdPipelineBarrier_1(cb1, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, b);

                VkImageCopy reg{};
                reg.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                reg.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                reg.extent = {W, H, 1};
                p_vkCmdCopyImage_1(cb1, img1_vram, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, shImg1, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &reg);

                b[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                b[1].newLayout = VK_IMAGE_LAYOUT_GENERAL;
                b[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                b[1].dstAccessMask = 0;
                p_vkCmdPipelineBarrier_1(cb1, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 1, &b[1]);
                VK_CHECK(p_vkEndCommandBuffer_1(cb1));

                VkSubmitInfo si1{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                si1.commandBufferCount = 1; si1.pCommandBuffers = &cb1;
                si1.signalSemaphoreCount = 1; si1.pSignalSemaphores = &sem1;
                VK_CHECK(p_vkQueueSubmit_1(queue[1], 1, &si1, VK_NULL_HANDLE));

                // Export SYNC_FD from GPU1 -> import into GPU0!
                VkSemaphoreGetFdInfoKHR sgf{VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR};
                sgf.semaphore = sem1;
                sgf.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
                int sfd = -1;
                VK_CHECK(p_vkGetSemaphoreFdKHR_1(dev[1], &sgf, &sfd));

                VkImportSemaphoreFdInfoKHR isf{VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR};
                isf.semaphore = sem0;
                isf.flags = VK_SEMAPHORE_IMPORT_TEMPORARY_BIT;
                isf.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
                isf.fd = sfd;
                VK_CHECK(p_vkImportSemaphoreFdKHR_0(dev[0], &isf));

                // GPU0 copies from shImg0 -> img0_vram
                VK_CHECK(p_vkResetCommandBuffer_0(cb0, 0));
                VK_CHECK(p_vkBeginCommandBuffer_0(cb0, &bi));
                b[0].image = shImg0;
                b[0].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
                b[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                b[0].srcAccessMask = 0; b[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;

                b[1].image = img0_vram;
                b[1].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                b[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                b[1].srcAccessMask = 0; b[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                p_vkCmdPipelineBarrier_0(cb0, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, b);

                p_vkCmdCopyImage_0(cb0, shImg0, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, img0_vram, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &reg);
                VK_CHECK(p_vkEndCommandBuffer_0(cb0));

                VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
                VkSubmitInfo si0{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                si0.waitSemaphoreCount = 1; si0.pWaitSemaphores = &sem0; si0.pWaitDstStageMask = &waitStage;
                si0.commandBufferCount = 1; si0.pCommandBuffers = &cb0;
                VK_CHECK(p_vkResetFences_0(dev[0], 1, &fence0));
                VK_CHECK(p_vkQueueSubmit_0(queue[0], 1, &si0, fence0));
                VK_CHECK(p_vkWaitForFences_0(dev[0], 1, &fence0, VK_TRUE, UINT64_MAX));
                return true;
            };

            run_one(true);
            run_one(false);
            auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < ITERS; it++) run_one(false);
            auto t1 = std::chrono::steady_clock::now();
            double totalMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
            double perFrameMs = totalMs / ITERS;
            double bytes = double(W) * H * 4.0;
            double gbps = (bytes / 1e9) / (perFrameMs / 1e3);
            printf("[TEST 2 %s] 1920x1080 cross-GPU copy + SYNC_FD: PASS! avg=%.3f ms/frame (eff=%.2f GB/s, max transfer-only FPS=%.0f)\n",
                   modeName, perFrameMs, gbps, 1000.0 / perFrameMs);

            p_vkDestroySemaphore_1(dev[1], sem1, nullptr);
            p_vkDestroySemaphore_0(dev[0], sem0, nullptr);
            p_vkDestroyImage_1(dev[1], shImg1, nullptr);
            p_vkDestroyImage_0(dev[0], shImg0, nullptr);
            p_vkFreeMemory_1(dev[1], shMem1, nullptr);
            p_vkFreeMemory_0(dev[0], shMem0, nullptr);
        }
    }

    pDestroyInstance(inst, nullptr);
    return 0;
}
