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

#define VK_CHECK(expr) do { \
    VkResult _r = (expr); \
    if (_r != VK_SUCCESS) { fprintf(stderr, "VK_CHECK fail line %d: %s -> %d\n", __LINE__, #expr, (int)_r); return 1; } \
} while(0)

static std::vector<uint32_t> read_spv(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    size_t sz = (size_t)f.tellg(); f.seekg(0);
    std::vector<uint32_t> d((sz + 3) / 4); f.read((char*)d.data(), sz); return d;
}

int main() {
    const uint32_t W = 1920, H = 1080;
    const size_t RAW = (size_t)W * H * 4; // 8,294,400 bytes
    const size_t ALN = (RAW + 2*1024*1024 - 1) & ~(size_t)(2*1024*1024 - 1);

    void* lib = dlopen("/usr/lib/libvulkan_radeon.so", RTLD_NOW | RTLD_LOCAL);
    auto pGipa = (PFN_vkGetInstanceProcAddr)dlsym(lib, "vk_icdGetInstanceProcAddr");
    auto pCreateInst = (PFN_vkCreateInstance)pGipa(VK_NULL_HANDLE, "vkCreateInstance");
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO}; app.apiVersion = VK_API_VERSION_1_3;
    const char* iexts[] = { VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME, VK_KHR_EXTERNAL_MEMORY_CAPABILITIES_EXTENSION_NAME };
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app; ici.enabledExtensionCount = 2; ici.ppEnabledExtensionNames = iexts;
    VkInstance inst; VK_CHECK(pCreateInst(&ici, nullptr, &inst));

    auto pEnumPD = (PFN_vkEnumeratePhysicalDevices)pGipa(inst, "vkEnumeratePhysicalDevices");
    auto pGetPDProps2 = (PFN_vkGetPhysicalDeviceProperties2)pGipa(inst, "vkGetPhysicalDeviceProperties2");
    auto pCreateDev = (PFN_vkCreateDevice)pGipa(inst, "vkCreateDevice");
    auto pGdpa = (PFN_vkGetDeviceProcAddr)pGipa(inst, "vkGetDeviceProcAddr");

    uint32_t cnt = 4; VkPhysicalDevice rawPds[4]; VK_CHECK(pEnumPD(inst, &cnt, rawPds));
    VkPhysicalDevice pds[2] = {rawPds[0], rawPds[1]};
    for (uint32_t i = 0; i < cnt; ++i) {
        VkPhysicalDevicePCIBusInfoPropertiesEXT pci{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT};
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &pci};
        pGetPDProps2(rawPds[i], &p2);
        if (pci.pciBus == 6) pds[0] = rawPds[i];
        else if (pci.pciBus == 2) pds[1] = rawPds[i];
    }

    const char* dexts[] = { VK_KHR_EXTERNAL_MEMORY_EXTENSION_NAME, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME };
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = 0; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 2; dci.ppEnabledExtensionNames = dexts;

    VkDevice dev[2]; VkQueue q[2];
    for (int g = 0; g < 2; ++g) {
        VK_CHECK(pCreateDev(pds[g], &dci, nullptr, &dev[g]));
        ((PFN_vkGetDeviceQueue)pGdpa(dev[g], "vkGetDeviceQueue"))(dev[g], 0, 0, &q[g]);
    }
    #define F(n, g) ((PFN_##n)pGdpa(dev[g], #n))

    void* uptr = nullptr;
    posix_memalign(&uptr, 2*1024*1024, ALN);
    madvise(uptr, ALN, MADV_HUGEPAGE);
    memset(uptr, 0x55, ALN);

    auto csSpv = read_spv("/tmp/uvec4_copy.spv");
    auto csImgSpv = read_spv("/tmp/img_uvec4_out.spv");
    auto cs565Spv = read_spv("/tmp/img_rgb565_out.spv");

    for (int g = 0; g < 2; ++g) {
        printf("\n=== GPU%d (PCI %s) Bandwidth Matrix (1920x1080 = %.2f MB) ===\n",
               g, g == 0 ? "06:00.0 dpm=high" : "02:00.0 dpm=auto", RAW / 1e6);

        VkCommandPool pool; VkFence fence;
        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT; cpci.queueFamilyIndex = 0;
        VK_CHECK(F(vkCreateCommandPool, g)(dev[g], &cpci, nullptr, &pool));
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VK_CHECK(F(vkCreateFence, g)(dev[g], &fci, nullptr, &fence));

        auto make_buf = [&](uint32_t mtype, VkBuffer& b, VkDeviceMemory& m) {
            VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            bci.size = ALN; bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            VK_CHECK(F(vkCreateBuffer, g)(dev[g], &bci, nullptr, &b));
            VkMemoryRequirements mr{}; F(vkGetBufferMemoryRequirements, g)(dev[g], b, &mr);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            mai.allocationSize = mr.size; mai.memoryTypeIndex = mtype;
            VK_CHECK(F(vkAllocateMemory, g)(dev[g], &mai, nullptr, &m));
            VK_CHECK(F(vkBindBufferMemory, g)(dev[g], b, m, 0));
            return 0;
        };

        VkBuffer bVram, bGtt2, bGtt5, bUser5, bBar3;
        VkDeviceMemory mVram, mGtt2, mGtt5, mUser5, mBar3;
        make_buf(0, bVram, mVram); // pure VRAM
        make_buf(2, bGtt2, mGtt2); // WC GTT (non-snooped!)
        make_buf(5, bGtt5, mGtt5); // Cached GTT (snooped)
        make_buf(3, bBar3, mBar3); // 256MB VRAM BAR

        // userptr buf
        {
            VkExternalMemoryBufferCreateInfo ext{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
            ext.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
            VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &ext};
            bci.size = ALN; bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            VK_CHECK(F(vkCreateBuffer, g)(dev[g], &bci, nullptr, &bUser5));
            VkImportMemoryHostPointerInfoEXT imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
            imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT; imp.pHostPointer = uptr;
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &imp};
            mai.allocationSize = ALN; mai.memoryTypeIndex = 5;
            VK_CHECK(F(vkAllocateMemory, g)(dev[g], &mai, nullptr, &mUser5));
            VK_CHECK(F(vkBindBufferMemory, g)(dev[g], bUser5, mUser5, 0));
        }

        // OPTIMAL VRAM image
        VkImage img; VkDeviceMemory imgMem; VkImageView imgView;
        {
            VkImageCreateInfo imci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
            imci.imageType = VK_IMAGE_TYPE_2D; imci.format = VK_FORMAT_B8G8R8A8_UNORM;
            imci.extent = {W, H, 1}; imci.mipLevels = 1; imci.arrayLayers = 1;
            imci.samples = VK_SAMPLE_COUNT_1_BIT; imci.tiling = VK_IMAGE_TILING_OPTIMAL;
            imci.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
            VK_CHECK(F(vkCreateImage, g)(dev[g], &imci, nullptr, &img));
            VkMemoryRequirements mr{}; F(vkGetImageMemoryRequirements, g)(dev[g], img, &mr);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; mai.allocationSize = mr.size; mai.memoryTypeIndex = 0;
            VK_CHECK(F(vkAllocateMemory, g)(dev[g], &mai, nullptr, &imgMem));
            VK_CHECK(F(vkBindImageMemory, g)(dev[g], img, imgMem, 0));
            VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            ivci.image = img; ivci.viewType = VK_IMAGE_VIEW_TYPE_2D; ivci.format = VK_FORMAT_B8G8R8A8_UNORM;
            ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            VK_CHECK(F(vkCreateImageView, g)(dev[g], &ivci, nullptr, &imgView));
        }

        // Transition img -> GENERAL once
        VkCommandBuffer cb;
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = pool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
        VK_CHECK(F(vkAllocateCommandBuffers, g)(dev[g], &cbai, &cb));
        {
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            F(vkBeginCommandBuffer, g)(cb, &bi);
            VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED; b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            b.image = img; b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            F(vkCmdPipelineBarrier, g)(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
            F(vkEndCommandBuffer, g)(cb);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
            F(vkQueueSubmit, g)(q[g], 1, &si, fence);
            F(vkWaitForFences, g)(dev[g], 1, &fence, VK_TRUE, UINT64_MAX);
        }

        auto bench_copy = [&](const char* name, VkBuffer src, VkBuffer dst) {
            const size_t bytes = RAW;
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            F(vkResetCommandBuffer, g)(cb, 0);
            F(vkBeginCommandBuffer, g)(cb, &bi);
            VkBufferCopy bc{0, 0, bytes};
            F(vkCmdCopyBuffer, g)(cb, src, dst, 1, &bc);
            F(vkEndCommandBuffer, g)(cb);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
            for (int i = 0; i < 4; ++i) {
                F(vkResetFences, g)(dev[g], 1, &fence);
                F(vkQueueSubmit, g)(q[g], 1, &si, fence);
                F(vkWaitForFences, g)(dev[g], 1, &fence, VK_TRUE, UINT64_MAX);
            }
            auto t0 = std::chrono::steady_clock::now();
            const int N = 40;
            for (int i = 0; i < N; ++i) {
                F(vkResetFences, g)(dev[g], 1, &fence);
                F(vkQueueSubmit, g)(q[g], 1, &si, fence);
                F(vkWaitForFences, g)(dev[g], 1, &fence, VK_TRUE, UINT64_MAX);
            }
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / N;
            printf("  %-36s : %6.3f ms (%6.2f GB/s)\n", name, ms, bytes / (ms * 1e6));
        };

        bench_copy("CopyBuf: VRAM -> VRAM",        bVram, bVram); // self-ref? use bBar3
        bench_copy("CopyBuf: VRAM -> BAR3",        bVram, bBar3);
        bench_copy("CopyBuf: VRAM -> GTT mt2(WC)", bVram, bGtt2);
        bench_copy("CopyBuf: VRAM -> GTT mt5(CA)", bVram, bGtt5);
        bench_copy("CopyBuf: VRAM -> USERPTR mt5", bVram, bUser5);
        bench_copy("CopyBuf: GTT mt2(WC) -> VRAM", bGtt2, bVram);
        bench_copy("CopyBuf: GTT mt5(CA) -> VRAM", bGtt5, bVram);
        bench_copy("CopyBuf: USERPTR mt5 -> VRAM", bUser5, bVram);

        // Compute shader uvec4 buffer copy: VRAM -> GTT2, GTT5, USERPTR5
        {
            VkDescriptorSetLayoutBinding bindings[2] = {
                {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            };
            VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
            dslci.bindingCount = 2; dslci.pBindings = bindings;
            VkDescriptorSetLayout dsl; VK_CHECK(F(vkCreateDescriptorSetLayout, g)(dev[g], &dslci, nullptr, &dsl));
            VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            plci.setLayoutCount = 1; plci.pSetLayouts = &dsl;
            VkPipelineLayout pl; VK_CHECK(F(vkCreatePipelineLayout, g)(dev[g], &plci, nullptr, &pl));
            VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            smci.codeSize = csSpv.size()*4; smci.pCode = csSpv.data();
            VkShaderModule sm; VK_CHECK(F(vkCreateShaderModule, g)(dev[g], &smci, nullptr, &sm));
            VkComputePipelineCreateInfo cp{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            cp.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr};
            cp.layout = pl;
            VkPipeline pipe; VK_CHECK(F(vkCreateComputePipelines, g)(dev[g], VK_NULL_HANDLE, 1, &cp, nullptr, &pipe));
            VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 12};
            VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
            dpci.maxSets = 6; dpci.poolSizeCount = 1; dpci.pPoolSizes = &dps;
            VkDescriptorPool dp; VK_CHECK(F(vkCreateDescriptorPool, g)(dev[g], &dpci, nullptr, &dp));

            auto bench_cs = [&](const char* name, VkBuffer src, VkBuffer dst) {
                VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
                dsai.descriptorPool = dp; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &dsl;
                VkDescriptorSet ds; F(vkAllocateDescriptorSets, g)(dev[g], &dsai, &ds);
                VkDescriptorBufferInfo bi0{src, 0, RAW}, bi1{dst, 0, RAW};
                VkWriteDescriptorSet w[2] = {
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi0, nullptr},
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi1, nullptr},
                };
                F(vkUpdateDescriptorSets, g)(dev[g], 2, w, 0, nullptr);
                VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                F(vkResetCommandBuffer, g)(cb, 0);
                F(vkBeginCommandBuffer, g)(cb, &cbi);
                F(vkCmdBindPipeline, g)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                F(vkCmdBindDescriptorSets, g)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
                F(vkCmdDispatch, g)(cb, (RAW / 16 + 63) / 64, 1, 1);
                F(vkEndCommandBuffer, g)(cb);
                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
                for (int i = 0; i < 4; ++i) {
                    F(vkResetFences, g)(dev[g], 1, &fence);
                    F(vkQueueSubmit, g)(q[g], 1, &si, fence);
                    F(vkWaitForFences, g)(dev[g], 1, &fence, VK_TRUE, UINT64_MAX);
                }
                auto t0 = std::chrono::steady_clock::now();
                const int N = 40;
                for (int i = 0; i < N; ++i) {
                    F(vkResetFences, g)(dev[g], 1, &fence);
                    F(vkQueueSubmit, g)(q[g], 1, &si, fence);
                    F(vkWaitForFences, g)(dev[g], 1, &fence, VK_TRUE, UINT64_MAX);
                }
                double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / N;
                printf("  %-36s : %6.3f ms (%6.2f GB/s)\n", name, ms, RAW / (ms * 1e6));
            };
            bench_cs("CS uvec4: VRAM -> GTT mt2(WC)", bVram, bGtt2);
            bench_cs("CS uvec4: VRAM -> GTT mt5(CA)", bVram, bGtt5);
            bench_cs("CS uvec4: VRAM -> USERPTR mt5", bVram, bUser5);
            bench_cs("CS uvec4: USERPTR mt5 -> VRAM", bUser5, bVram);
        }

        // Compute shader OPTIMAL image -> uvec4 USERPTR (BGRA8 full) AND RGB565 half-size!
        {
            VkDescriptorSetLayoutBinding bindings[2] = {
                {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            };
            VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
            dslci.bindingCount = 2; dslci.pBindings = bindings;
            VkDescriptorSetLayout dsl; VK_CHECK(F(vkCreateDescriptorSetLayout, g)(dev[g], &dslci, nullptr, &dsl));
            VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            plci.setLayoutCount = 1; plci.pSetLayouts = &dsl;
            VkPipelineLayout pl; VK_CHECK(F(vkCreatePipelineLayout, g)(dev[g], &plci, nullptr, &pl));

            auto run_img_cs = [&](const char* name, const std::vector<uint32_t>& spv, VkBuffer dst, uint32_t gx, uint32_t gy, size_t bytes) {
                VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
                smci.codeSize = spv.size()*4; smci.pCode = spv.data();
                VkShaderModule sm; VK_CHECK(F(vkCreateShaderModule, g)(dev[g], &smci, nullptr, &sm));
                VkComputePipelineCreateInfo cp{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
                cp.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr};
                cp.layout = pl;
                VkPipeline pipe; VK_CHECK(F(vkCreateComputePipelines, g)(dev[g], VK_NULL_HANDLE, 1, &cp, nullptr, &pipe));
                VkDescriptorPoolSize dps[2] = {
                    {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2}
                };
                VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
                dpci.maxSets = 2; dpci.poolSizeCount = 2; dpci.pPoolSizes = dps;
                VkDescriptorPool dp; VK_CHECK(F(vkCreateDescriptorPool, g)(dev[g], &dpci, nullptr, &dp));
                VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
                dsai.descriptorPool = dp; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &dsl;
                VkDescriptorSet ds; VK_CHECK(F(vkAllocateDescriptorSets, g)(dev[g], &dsai, &ds));
                VkDescriptorImageInfo dii{VK_NULL_HANDLE, imgView, VK_IMAGE_LAYOUT_GENERAL};
                VkDescriptorBufferInfo dbi{dst, 0, bytes};
                VkWriteDescriptorSet w[2] = {
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &dii, nullptr, nullptr},
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbi, nullptr},
                };
                F(vkUpdateDescriptorSets, g)(dev[g], 2, w, 0, nullptr);
                VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                F(vkResetCommandBuffer, g)(cb, 0);
                F(vkBeginCommandBuffer, g)(cb, &cbi);
                F(vkCmdBindPipeline, g)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                F(vkCmdBindDescriptorSets, g)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
                F(vkCmdDispatch, g)(cb, gx, gy, 1);
                F(vkEndCommandBuffer, g)(cb);
                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
                for (int i = 0; i < 4; ++i) {
                    F(vkResetFences, g)(dev[g], 1, &fence);
                    F(vkQueueSubmit, g)(q[g], 1, &si, fence);
                    F(vkWaitForFences, g)(dev[g], 1, &fence, VK_TRUE, UINT64_MAX);
                }
                auto t0 = std::chrono::steady_clock::now();
                const int N = 40;
                for (int i = 0; i < N; ++i) {
                    F(vkResetFences, g)(dev[g], 1, &fence);
                    F(vkQueueSubmit, g)(q[g], 1, &si, fence);
                    F(vkWaitForFences, g)(dev[g], 1, &fence, VK_TRUE, UINT64_MAX);
                }
                double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / N;
                printf("  %-36s : %6.3f ms (%6.2f GB/s)\n", name, ms, bytes / (ms * 1e6));
                return 0;
            };
            run_img_cs("ImgCS uvec4: OPT -> USERPTR5", csImgSpv, bUser5, (W/4 + 15)/16, (H + 3)/4, RAW);
            run_img_cs("ImgCS uvec4: OPT -> GTT2(WC)", csImgSpv, bGtt2,  (W/4 + 15)/16, (H + 3)/4, RAW);
            run_img_cs("ImgCS RGB565: OPT -> USERPTR5 (half)", cs565Spv, bUser5, (W/8 + 15)/16, (H + 3)/4, RAW/2);
        }
    }
    return 0;
}
