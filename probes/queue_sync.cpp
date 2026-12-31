// Headless Vulkan smoke test for one-GPU -> broadcast -> one-GPU submissions.
// Run against an AFR ICD. A shared readback has a single writer, while a
// semaphore-only batch is executed on both cards. Recycle both semaphores.
#include <vulkan/vulkan.h>
#include <cstdio>
#include <cstdlib>

#define CHECK(call) do { VkResult result = (call); if (result != VK_SUCCESS) { \
    std::fprintf(stderr, "%s failed with %d at line %d\n", #call, result, __LINE__); \
    return EXIT_FAILURE; \
} } while (0)

int main() {
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance instance;
    CHECK(vkCreateInstance(&ici, nullptr, &instance));
    VkPhysicalDevice pd;
    uint32_t count = 1;
    CHECK(vkEnumeratePhysicalDevices(instance, &count, &pd));
    if (!count) return EXIT_FAILURE;
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(pd, &props);
    std::printf("Testing %s\n", props.deviceName);
    float priority = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueCount = 1;
    qci.pQueuePriorities = &priority;
    VkPhysicalDeviceTimelineSemaphoreFeatures timeline{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES};
    timeline.timelineSemaphore = VK_TRUE;
    VkPhysicalDeviceSynchronization2Features sync2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES, &timeline};
    sync2.synchronization2 = VK_TRUE;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &sync2};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    VkDevice dev;
    CHECK(vkCreateDevice(pd, &dci, nullptr, &dev));
    VkQueue q;
    vkGetDeviceQueue(dev, 0, 0, &q);

    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = 4096;
    bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkBuffer buf;
    CHECK(vkCreateBuffer(dev, &bi, nullptr, &buf));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev, buf, &req);
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    constexpr auto flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t type = 0;
    while (type < mp.memoryTypeCount && (!(req.memoryTypeBits & (1u << type)) ||
           (mp.memoryTypes[type].propertyFlags & flags) != flags)) ++type;
    if (type == mp.memoryTypeCount) return EXIT_FAILURE;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = type;
    VkDeviceMemory mem;
    CHECK(vkAllocateMemory(dev, &ai, nullptr, &mem));
    CHECK(vkBindBufferMemory(dev, buf, mem, 0));
    void* mapping;
    CHECK(vkMapMemory(dev, mem, 0, VK_WHOLE_SIZE, 0, &mapping));
    auto* data = static_cast<uint32_t*>(mapping);

    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    VkCommandPool pool;
    CHECK(vkCreateCommandPool(dev, &pci, nullptr, &pool));
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = pool;
    cai.commandBufferCount = 2;
    VkCommandBuffer cb[2];
    CHECK(vkAllocateCommandBuffers(dev, &cai, cb));
    VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    VkSemaphore sem[2];
    for (auto& s : sem) CHECK(vkCreateSemaphore(dev, &sci, nullptr, &s));
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence;
    CHECK(vkCreateFence(dev, &fci, nullptr, &fence));

    VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    VkSubmitInfo batch[3]{};
    for (int i = 0; i < 3; ++i) {
        batch[i].sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        if (i != 1) {
            batch[i].commandBufferCount = 1;
            batch[i].pCommandBuffers = &cb[i/2];
        }
        if (i < 2) {
            batch[i].signalSemaphoreCount = 1;
            batch[i].pSignalSemaphores = &sem[i];
        }
        if (i > 0) {
            batch[i].waitSemaphoreCount = 1;
            batch[i].pWaitSemaphores = &sem[i-1];
            batch[i].pWaitDstStageMask = &stage;
        }
    }
    for (uint32_t i = 1; i <= 256; ++i) {
        CHECK(vkResetCommandPool(dev, pool, 0));
        for (int k = 0; k < 2; ++k) {
            VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            CHECK(vkBeginCommandBuffer(cb[k], &begin));
            vkCmdFillBuffer(cb[k], buf, 0, VK_WHOLE_SIZE, k ? i : ~i);
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(cb[k], VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                                 0, 1, &mb, 0, nullptr, 0, nullptr);
            CHECK(vkEndCommandBuffer(cb[k]));
        }
        CHECK(vkResetFences(dev, 1, &fence));
        if (i % 2) {
            CHECK(vkQueueSubmit(q, 3, batch, fence));
        } else {
            for (auto& b : batch) CHECK(vkQueueSubmit(q, 1, &b, VK_NULL_HANDLE));
            CHECK(vkQueueSubmit(q, 0, nullptr, fence));
        }
        CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, 2000000000ull));
        for (uint32_t word = 0; word < bi.size / 4; ++word) {
            if (data[word] != i) {
                std::fprintf(stderr, "Round %u, word %u contained %u\n", i, word, data[word]);
                return EXIT_FAILURE;
            }
        }
    }
    // A single writer signals a timeline. Both devices must receive the
    // value, including when the wait list also contains a binary semaphore.
    VkSemaphoreTypeCreateInfo typeInfo{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    typeInfo.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    sci.pNext = &typeInfo;
    VkSemaphore counter;
    CHECK(vkCreateSemaphore(dev, &sci, nullptr, &counter));
    CHECK(vkResetCommandPool(dev, pool, 0));
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    CHECK(vkBeginCommandBuffer(cb[0], &begin));
    vkCmdFillBuffer(cb[0], buf, 0, VK_WHOLE_SIZE, 42);
    CHECK(vkEndCommandBuffer(cb[0]));
    VkCommandBufferSubmitInfo cmd{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    cmd.commandBuffer = cb[0];
    VkSemaphoreSubmitInfo signals[2]{};
    for (auto& s : signals) {
        s.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
        s.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    }
    signals[0].semaphore = sem[0];
    signals[1].semaphore = counter;
    VkSubmitInfo2 submits[2]{};
    submits[0].sType = submits[1].sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
    submits[0].commandBufferInfoCount = 1;
    submits[0].pCommandBufferInfos = &cmd;
    submits[0].signalSemaphoreInfoCount = 2;
    submits[0].pSignalSemaphoreInfos = signals;
    submits[1].waitSemaphoreInfoCount = 2;
    submits[1].pWaitSemaphoreInfos = signals;
    for (uint64_t value = 1; value <= 64; ++value) {
        CHECK(vkResetFences(dev, 1, &fence));
        signals[1].value = value;
        CHECK(vkQueueSubmit2(q, 2, submits, fence));
        CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, 2000000000ull));
        uint64_t actual = 0;
        CHECK(vkGetSemaphoreCounterValue(dev, counter, &actual));
        if (actual != value) return EXIT_FAILURE;
        VkSemaphoreWaitInfo wait{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
        wait.semaphoreCount = 1;
        wait.pSemaphores = &counter;
        wait.pValues = &value;
        CHECK(vkWaitSemaphores(dev, &wait, 0));
    }
    CHECK(vkDeviceWaitIdle(dev));
    vkDestroySemaphore(dev, counter, nullptr);
    vkDestroyFence(dev, fence, nullptr);
    for (auto s : sem) vkDestroySemaphore(dev, s, nullptr);
    vkDestroyCommandPool(dev, pool, nullptr);
    vkUnmapMemory(dev, mem);
    vkDestroyBuffer(dev, buf, nullptr);
    vkFreeMemory(dev, mem, nullptr);
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(instance, nullptr);
    std::puts("Passed 256 readback rounds and 64 mixed timeline/binary rounds");
}
