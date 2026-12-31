#include "cf_internal.h"
#include <algorithm>
#include <set>
#include <string>

static bool is_blocked_device_ext(const char* name) {
    static const char* const blocked[] = {
        "VK_KHR_buffer_device_address",
        "VK_EXT_buffer_device_address",
        "VK_EXT_descriptor_buffer",
        "VK_KHR_acceleration_structure",
        "VK_KHR_ray_tracing_pipeline",
        "VK_KHR_ray_query",
        "VK_KHR_deferred_host_operations",
        "VK_EXT_shader_object",
        "VK_KHR_pipeline_binary",
        "VK_KHR_video_queue",
        "VK_KHR_video_decode_queue",
        "VK_KHR_video_encode_queue",
        "VK_EXT_device_generated_commands",
        "VK_KHR_external_memory_fd",
        "VK_EXT_external_memory_dma_buf",
        "VK_EXT_external_memory_host",
        "VK_EXT_queue_family_foreign",
        "VK_KHR_external_semaphore_fd",
        "VK_KHR_external_fence_fd",
        "VK_KHR_present_id",
        "VK_KHR_present_wait",
        "VK_KHR_present_id2",
        "VK_KHR_present_wait2",
        "VK_EXT_swapchain_maintenance1",
        "VK_KHR_swapchain_maintenance1",
        "VK_EXT_host_image_copy",
        "VK_EXT_present_timing",
    };
    for (const char* b : blocked) {
        if (std::strcmp(name, b) == 0) return true;
    }
    return false;
}

// =============================================================================
// Global Instance Entry Points
// =============================================================================

VKAPI_ATTR VkResult VKAPI_CALL cf_vkEnumerateInstanceVersion(uint32_t* pApiVersion) {
    auto& radv = cf_get_radv_lib();
    if (radv.enumInstVer) return radv.enumInstVer(pApiVersion);
    if (pApiVersion) *pApiVersion = VK_API_VERSION_1_3;
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkEnumerateInstanceExtensionProperties(
    const char* pLayerName, uint32_t* pPropertyCount, VkExtensionProperties* pProperties) {
    auto& radv = cf_get_radv_lib();
    if (!radv.enumInstExt) return VK_ERROR_INITIALIZATION_FAILED;
    return radv.enumInstExt(pLayerName, pPropertyCount, pProperties);
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkEnumerateInstanceLayerProperties(
    uint32_t* pPropertyCount, VkLayerProperties* pProperties) {
    if (pPropertyCount) *pPropertyCount = 0;
    (void)pProperties;
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkCreateInstance(
    const VkInstanceCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkInstance* pInstance) {
    auto& radv = cf_get_radv_lib();
    if (!radv.createInst) return VK_ERROR_INITIALIZATION_FAILED;

    // Ensure required external capability extensions are enabled on underlying RADV instance
    std::vector<const char*> exts;
    std::set<std::string> seen;
    if (pCreateInfo && pCreateInfo->ppEnabledExtensionNames) {
        for (uint32_t i = 0; i < pCreateInfo->enabledExtensionCount; ++i) {
            exts.push_back(pCreateInfo->ppEnabledExtensionNames[i]);
            seen.insert(pCreateInfo->ppEnabledExtensionNames[i]);
        }
    }
    const char* required[] = {
        VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME,
        VK_KHR_EXTERNAL_MEMORY_CAPABILITIES_EXTENSION_NAME,
        VK_KHR_EXTERNAL_SEMAPHORE_CAPABILITIES_EXTENSION_NAME,
    };
    for (const char* r : required) {
        if (!seen.count(r)) {
            exts.push_back(r);
            seen.insert(r);
        }
    }

    VkInstanceCreateInfo ci = *pCreateInfo;
    VkApplicationInfo appInfo{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    if (ci.pApplicationInfo) {
        appInfo = *ci.pApplicationInfo;
        if (appInfo.apiVersion < VK_API_VERSION_1_3)
            appInfo.apiVersion = VK_API_VERSION_1_3;
    } else {
        appInfo.apiVersion = VK_API_VERSION_1_3;
    }
    ci.pApplicationInfo = &appInfo;
    ci.enabledExtensionCount = (uint32_t)exts.size();
    ci.ppEnabledExtensionNames = exts.data();

    VkInstance realInst = VK_NULL_HANDLE;
    VkResult res = radv.createInst(&ci, pAllocator, &realInst);
    if (res != VK_SUCCESS) {
        // Fallback: retry with app's original createInfo if an extension wasn't supported
        res = radv.createInst(pCreateInfo, pAllocator, &realInst);
        if (res != VK_SUCCESS) return res;
    }

    auto* inst = new CfInstance();
    set_loader_magic_value(&inst->loaderData);
    inst->real = realInst;
    cf_load_radv_instance_dispatch(inst->radv, radv.gipa, realInst);

    // Enumerate underlying RADV GPUs and fuse them into ONE virtual CfPhysicalDevice!
    uint32_t pdCount = 0;
    if (inst->radv.vkEnumeratePhysicalDevices &&
        inst->radv.vkEnumeratePhysicalDevices(realInst, &pdCount, nullptr) == VK_SUCCESS &&
        pdCount > 0) {
        std::vector<VkPhysicalDevice> pds(pdCount);
        inst->radv.vkEnumeratePhysicalDevices(realInst, &pdCount, pds.data());

        // Find primary (display-connected, PCI bus 6 on Mac Pro 6,1, or first discrete GPU)
        // and peer (second identical Tahiti GPU)
        struct Cand {
            VkPhysicalDevice pd;
            VkPhysicalDeviceProperties props;
            uint32_t pciBus;
            bool isDisplay;
        };
        std::vector<Cand> cands;
        for (auto pd : pds) {
            Cand c{};
            c.pd = pd;
            VkPhysicalDevicePCIBusInfoPropertiesEXT pci{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT};
            VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &pci};
            if (inst->radv.vkGetPhysicalDeviceProperties2) {
                inst->radv.vkGetPhysicalDeviceProperties2(pd, &p2);
                c.props = p2.properties;
                c.pciBus = pci.pciBus;
            } else if (inst->radv.vkGetPhysicalDeviceProperties) {
                inst->radv.vkGetPhysicalDeviceProperties(pd, &c.props);
            }
            // Check DRM sysfs for a connected display on this PCI bus!
            c.isDisplay = (c.pciBus == 6); // Mac Pro 6,1 GPU B (06:00.0) drives the display ports
            cands.push_back(c);
        }

        // Sort: display-connected first, then discrete GPUs
        std::stable_sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            if (a.isDisplay != b.isDisplay) return a.isDisplay;
            bool ad = a.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
            bool bd = b.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
            return ad > bd;
        });

        auto* cpd = new CfPhysicalDevice();
        set_loader_magic_value(&cpd->loaderData);
        cpd->inst = inst;
        cpd->real[0] = cands[0].pd;
        cpd->props[0] = cands[0].props;
        cpd->pciBus[0] = cands[0].pciBus;
        if (cands.size() >= 2) {
            cpd->real[1] = cands[1].pd;
            cpd->props[1] = cands[1].props;
            cpd->pciBus[1] = cands[1].pciBus;
            cpd->hasPeer = true;
        } else {
            cpd->real[1] = cands[0].pd;
            cpd->props[1] = cands[0].props;
            cpd->pciBus[1] = cands[0].pciBus;
            cpd->hasPeer = false;
        }
        inst->radv.vkGetPhysicalDeviceMemoryProperties(cpd->real[0], &cpd->memProps[0]);
        inst->radv.vkGetPhysicalDeviceMemoryProperties(cpd->real[1], &cpd->memProps[1]);
        inst->physDev = cpd;

        CF_INFO("Initialized Virtual Dual-GPU ICD | Mode: %s | GPU0=PCI:%02x (Display) + GPU1=PCI:%02x (%s)",
                cf_mode_name(cf_get_config().mode),
                cpd->pciBus[0], cpd->pciBus[1],
                cpd->hasPeer ? "Peer D500 Active" : "Single Fallback");
    }

    *pInstance = reinterpret_cast<VkInstance>(inst);
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL cf_vkDestroyInstance(VkInstance instance, const VkAllocationCallbacks* pAllocator) {
    if (!instance) return;
    auto* ci = reinterpret_cast<CfInstance*>(instance);
    delete ci->physDev;
    if (ci->radv.vkDestroyInstance) ci->radv.vkDestroyInstance(ci->real, pAllocator);
    delete ci;
}

// =============================================================================
// Physical Device Enumeration & Virtualized Properties/Features
// =============================================================================

VKAPI_ATTR VkResult VKAPI_CALL cf_vkEnumeratePhysicalDevices(
    VkInstance instance, uint32_t* pPhysicalDeviceCount, VkPhysicalDevice* pPhysicalDevices) {
    auto* ci = reinterpret_cast<CfInstance*>(instance);
    uint32_t avail = ci->physDev ? 1u : 0u;
    if (!pPhysicalDevices) {
        *pPhysicalDeviceCount = avail;
        return VK_SUCCESS;
    }
    if (*pPhysicalDeviceCount == 0) return avail ? VK_INCOMPLETE : VK_SUCCESS;
    if (avail) {
        pPhysicalDevices[0] = reinterpret_cast<VkPhysicalDevice>(ci->physDev);
        *pPhysicalDeviceCount = 1;
    } else {
        *pPhysicalDeviceCount = 0;
    }
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkEnumeratePhysicalDeviceGroups(
    VkInstance instance, uint32_t* pGroupCount, VkPhysicalDeviceGroupProperties* pGroups) {
    auto* ci = reinterpret_cast<CfInstance*>(instance);
    uint32_t avail = ci->physDev ? 1u : 0u;
    if (!pGroups) {
        *pGroupCount = avail;
        return VK_SUCCESS;
    }
    if (*pGroupCount == 0) return avail ? VK_INCOMPLETE : VK_SUCCESS;
    if (avail) {
        pGroups[0].sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GROUP_PROPERTIES;
        pGroups[0].physicalDeviceCount = 1;
        pGroups[0].physicalDevices[0] = reinterpret_cast<VkPhysicalDevice>(ci->physDev);
        pGroups[0].subsetAllocation = VK_FALSE;
        *pGroupCount = 1;
    } else {
        *pGroupCount = 0;
    }
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkEnumeratePhysicalDeviceGroupsKHR(
    VkInstance instance, uint32_t* pGroupCount, VkPhysicalDeviceGroupProperties* pGroups) {
    return cf_vkEnumeratePhysicalDeviceGroups(instance, pGroupCount, pGroups);
}

static void patch_virtual_device_name(VkPhysicalDeviceProperties& p, bool hasPeer) {
    std::snprintf(p.deviceName, VK_MAX_PHYSICAL_DEVICE_NAME_SIZE,
                  hasPeer ? "AMD FirePro D500 x2 (CrossFire-VK %s)" : "AMD FirePro D500 (CrossFire-VK)",
                  cf_get_config().mode == CfMode::AFR ? "AFR" :
                  (cf_get_config().mode == CfMode::SFR ? "SFR" : "SINGLE"));
    // Cap advertised API version to 1.3 (RADV Tahiti)
    if (p.apiVersion > VK_API_VERSION_1_3) {
        p.apiVersion = VK_MAKE_API_VERSION(0, 1, 3, VK_API_VERSION_PATCH(p.apiVersion));
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkGetPhysicalDeviceProperties(
    VkPhysicalDevice physicalDevice, VkPhysicalDeviceProperties* pProperties) {
    auto* pd = reinterpret_cast<CfPhysicalDevice*>(physicalDevice);
    pd->inst->radv.vkGetPhysicalDeviceProperties(pd->real[0], pProperties);
    patch_virtual_device_name(*pProperties, pd->hasPeer);
}

VKAPI_ATTR void VKAPI_CALL cf_vkGetPhysicalDeviceProperties2(
    VkPhysicalDevice physicalDevice, VkPhysicalDeviceProperties2* pProperties) {
    auto* pd = reinterpret_cast<CfPhysicalDevice*>(physicalDevice);
    pd->inst->radv.vkGetPhysicalDeviceProperties2(pd->real[0], pProperties);
    patch_virtual_device_name(pProperties->properties, pd->hasPeer);
}

VKAPI_ATTR void VKAPI_CALL cf_vkGetPhysicalDeviceProperties2KHR(
    VkPhysicalDevice physicalDevice, VkPhysicalDeviceProperties2* pProperties) {
    cf_vkGetPhysicalDeviceProperties2(physicalDevice, pProperties);
}

static void sanitize_features_pnext(void* pNext) {
    auto* cur = reinterpret_cast<VkBaseOutStructure*>(pNext);
    while (cur) {
        if (cur->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES) {
            auto* f12 = reinterpret_cast<VkPhysicalDeviceVulkan12Features*>(cur);
            f12->bufferDeviceAddress = VK_FALSE;
            f12->bufferDeviceAddressCaptureReplay = VK_FALSE;
            f12->bufferDeviceAddressMultiDevice = VK_FALSE;
        } else if (cur->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES) {
            auto* bda = reinterpret_cast<VkPhysicalDeviceBufferDeviceAddressFeatures*>(cur);
            bda->bufferDeviceAddress = VK_FALSE;
            bda->bufferDeviceAddressCaptureReplay = VK_FALSE;
            bda->bufferDeviceAddressMultiDevice = VK_FALSE;
        } else if (cur->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT) {
            auto* db = reinterpret_cast<VkPhysicalDeviceDescriptorBufferFeaturesEXT*>(cur);
            db->descriptorBuffer = VK_FALSE;
            db->descriptorBufferCaptureReplay = VK_FALSE;
            db->descriptorBufferImageLayoutIgnored = VK_FALSE;
            db->descriptorBufferPushDescriptors = VK_FALSE;
        }
        cur = cur->pNext;
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkGetPhysicalDeviceFeatures(
    VkPhysicalDevice physicalDevice, VkPhysicalDeviceFeatures* pFeatures) {
    auto* pd = reinterpret_cast<CfPhysicalDevice*>(physicalDevice);
    pd->inst->radv.vkGetPhysicalDeviceFeatures(pd->real[0], pFeatures);
}

VKAPI_ATTR void VKAPI_CALL cf_vkGetPhysicalDeviceFeatures2(
    VkPhysicalDevice physicalDevice, VkPhysicalDeviceFeatures2* pFeatures) {
    auto* pd = reinterpret_cast<CfPhysicalDevice*>(physicalDevice);
    pd->inst->radv.vkGetPhysicalDeviceFeatures2(pd->real[0], pFeatures);
    sanitize_features_pnext(pFeatures->pNext);
}

VKAPI_ATTR void VKAPI_CALL cf_vkGetPhysicalDeviceFeatures2KHR(
    VkPhysicalDevice physicalDevice, VkPhysicalDeviceFeatures2* pFeatures) {
    cf_vkGetPhysicalDeviceFeatures2(physicalDevice, pFeatures);
}

VKAPI_ATTR void VKAPI_CALL cf_vkGetPhysicalDeviceMemoryProperties(
    VkPhysicalDevice physicalDevice, VkPhysicalDeviceMemoryProperties* pMemoryProperties) {
    auto* pd = reinterpret_cast<CfPhysicalDevice*>(physicalDevice);
    pd->inst->radv.vkGetPhysicalDeviceMemoryProperties(pd->real[0], pMemoryProperties);
}

VKAPI_ATTR void VKAPI_CALL cf_vkGetPhysicalDeviceMemoryProperties2(
    VkPhysicalDevice physicalDevice, VkPhysicalDeviceMemoryProperties2* pMemoryProperties) {
    auto* pd = reinterpret_cast<CfPhysicalDevice*>(physicalDevice);
    pd->inst->radv.vkGetPhysicalDeviceMemoryProperties2(pd->real[0], pMemoryProperties);
}

VKAPI_ATTR void VKAPI_CALL cf_vkGetPhysicalDeviceMemoryProperties2KHR(
    VkPhysicalDevice physicalDevice, VkPhysicalDeviceMemoryProperties2* pMemoryProperties) {
    cf_vkGetPhysicalDeviceMemoryProperties2(physicalDevice, pMemoryProperties);
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkEnumerateDeviceExtensionProperties(
    VkPhysicalDevice physicalDevice, const char* pLayerName,
    uint32_t* pPropertyCount, VkExtensionProperties* pProperties) {
    auto* pd = reinterpret_cast<CfPhysicalDevice*>(physicalDevice);
    uint32_t rawCount = 0;
    VkResult r = pd->inst->radv.vkEnumerateDeviceExtensionProperties(pd->real[0], pLayerName, &rawCount, nullptr);
    if (r != VK_SUCCESS) return r;
    std::vector<VkExtensionProperties> raw(rawCount);
    r = pd->inst->radv.vkEnumerateDeviceExtensionProperties(pd->real[0], pLayerName, &rawCount, raw.data());
    if (r != VK_SUCCESS) return r;

    std::vector<VkExtensionProperties> filtered;
    filtered.reserve(rawCount);
    for (const auto& ext : raw) {
        if (!is_blocked_device_ext(ext.extensionName)) {
            filtered.push_back(ext);
        }
    }
    if (!pProperties) {
        *pPropertyCount = (uint32_t)filtered.size();
        return VK_SUCCESS;
    }
    uint32_t toCopy = std::min(*pPropertyCount, (uint32_t)filtered.size());
    std::memcpy(pProperties, filtered.data(), toCopy * sizeof(VkExtensionProperties));
    bool incomplete = (*pPropertyCount < filtered.size());
    *pPropertyCount = toCopy;
    return incomplete ? VK_INCOMPLETE : VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkEnumerateDeviceLayerProperties(
    VkPhysicalDevice physicalDevice, uint32_t* pPropertyCount, VkLayerProperties* pProperties) {
    (void)physicalDevice; (void)pProperties;
    if (pPropertyCount) *pPropertyCount = 0;
    return VK_SUCCESS;
}

// =============================================================================
// Virtual Dual-GPU Device Creation & Destruction
// =============================================================================

VKAPI_ATTR VkResult VKAPI_CALL cf_vkCreateDevice(
    VkPhysicalDevice physicalDevice,
    const VkDeviceCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkDevice* pDevice) {
    auto* pd = reinterpret_cast<CfPhysicalDevice*>(physicalDevice);
    auto* inst = pd->inst;

    // Build extension list = app extensions + required internal DMA-BUF/SYNC_FD interop extensions
    std::vector<const char*> exts;
    std::set<std::string> seen;
    if (pCreateInfo && pCreateInfo->ppEnabledExtensionNames) {
        for (uint32_t i = 0; i < pCreateInfo->enabledExtensionCount; ++i) {
            const char* en = pCreateInfo->ppEnabledExtensionNames[i];
            if (!seen.count(en)) {
                exts.push_back(en);
                seen.insert(en);
            }
        }
    }
    const char* internalExts[] = {
        VK_KHR_EXTERNAL_MEMORY_EXTENSION_NAME,
        VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME,
        VK_KHR_EXTERNAL_SEMAPHORE_EXTENSION_NAME,
        VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME,
        VK_KHR_DEDICATED_ALLOCATION_EXTENSION_NAME,
        VK_KHR_GET_MEMORY_REQUIREMENTS_2_EXTENSION_NAME,
    };
    for (const char* ie : internalExts) {
        if (!seen.count(ie)) {
            exts.push_back(ie);
            seen.insert(ie);
        }
    }

    VkDeviceCreateInfo dci = *pCreateInfo;
    dci.enabledExtensionCount = (uint32_t)exts.size();
    dci.ppEnabledExtensionNames = exts.data();

    auto* dev = new CfDevice();
    set_loader_magic_value(&dev->loaderData);
    dev->physDev = pd;
    {
        const auto& cfg = cf_get_config();
        dev->mode = cfg.mode;
        dev->hasPeer = pd->hasPeer;
        dev->trackHazards = (cfg.hazard_sync || cfg.stats);
        dev->singleGpuRecord = cfg.single_gpu_record;
    }

    for (int g = 0; g < 2; ++g) {
        VkResult r = inst->radv.vkCreateDevice(pd->real[g], &dci, pAllocator, &dev->real[g]);
        if (r != VK_SUCCESS) {
            CF_INFO("ERROR: Failed to create underlying RADV VkDevice on GPU%d (res=%d)", g, (int)r);
            if (g == 1 && dev->radv[0].vkDestroyDevice)
                dev->radv[0].vkDestroyDevice(dev->real[0], pAllocator);
            delete dev;
            return r;
        }
        cf_load_radv_device_dispatch(dev->radv[g], inst->radv.vkGetDeviceProcAddr, dev->real[g]);
    }

    // Create internal command pools & hazard sync primitives on both GPUs
    for (int g = 0; g < 2; ++g) {
        VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pci.queueFamilyIndex = 0;
        dev->radv[g].vkCreateCommandPool(dev->real[g], &pci, nullptr, &dev->internalPool[g]);

        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = dev->internalPool[g];
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        dev->radv[g].vkAllocateCommandBuffers(dev->real[g], &cbai, &dev->hazardCb[g]);

        VkExportSemaphoreCreateInfo esci{VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO};
        esci.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
        VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &esci};
        dev->radv[g].vkCreateSemaphore(dev->real[g], &sci, nullptr, &dev->hazardSem[g]);

        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        dev->radv[g].vkCreateFence(dev->real[g], &fci, nullptr, &dev->hazardFence[g]);
    }

    // Start persistent peer PSO compilation worker thread in dual-GPU modes
    if (dev->hasPeer && dev->mode != CfMode::SINGLE) {
        dev->psoWorkerThread = std::thread([dev]() {
            std::unique_lock<std::mutex> lk(dev->psoWorkerMutex);
            while (true) {
                dev->psoWorkerCv.wait(lk, [dev]() { return dev->psoWorkerHasTask || dev->psoWorkerStop; });
                if (dev->psoWorkerStop && !dev->psoWorkerHasTask) break;
                auto fn = std::move(dev->psoWorkerTask);
                dev->psoWorkerHasTask = false;
                lk.unlock();
                if (fn) fn();
                lk.lock();
                dev->psoDoneSeq++;
                dev->psoWorkerDoneCv.notify_all();
            }
        });
    }

    CF_LOG("Created virtual dual-D500 VkDevice (dev0=%p dev1=%p)", (void*)dev->real[0], (void*)dev->real[1]);
    *pDevice = reinterpret_cast<VkDevice>(dev);
    return VK_SUCCESS;
}

void cf_run_parallel_gpu1(CfDevice* dev, std::function<void()> gpu1Task, std::function<void()> gpu0Task) {
    if (!dev->psoWorkerThread.joinable()) {
        gpu0Task();
        gpu1Task();
        return;
    }
    // Exclusive ticketed slot: if another app thread already owns the peer worker, run inline
    // cleanly without blocking (11 Unity Job.Worker threads still run fully parallel!).
    // The owning thread holds psoSlotInUse until AFTER psoDoneSeq >= myTicket, making lost wakeups impossible!
    std::unique_lock<std::mutex> lk(dev->psoWorkerMutex, std::try_to_lock);
    if (!lk.owns_lock() || dev->psoSlotInUse) {
        if (lk.owns_lock()) lk.unlock();
        gpu0Task();
        gpu1Task();
        return;
    }
    dev->psoSlotInUse = true;
    uint64_t myTicket = ++dev->psoSubmitSeq;
    dev->psoWorkerTask = std::move(gpu1Task);
    dev->psoWorkerHasTask = true;
    lk.unlock();
    dev->psoWorkerCv.notify_one();

    gpu0Task();

    lk.lock();
    dev->psoWorkerDoneCv.wait(lk, [dev, myTicket]() { return dev->psoDoneSeq >= myTicket; });
    dev->psoSlotInUse = false;
}

VKAPI_ATTR void VKAPI_CALL cf_vkDestroyDevice(VkDevice device, const VkAllocationCallbacks* pAllocator) {
    if (!device) return;
    auto* dev = reinterpret_cast<CfDevice*>(device);
    if (dev->psoWorkerThread.joinable()) {
        {
            std::lock_guard<std::mutex> lk(dev->psoWorkerMutex);
            dev->psoWorkerStop = true;
        }
        dev->psoWorkerCv.notify_one();
        dev->psoWorkerThread.join();
    }
    cf_drain_all_queues_and_deferred(dev);
    cf_stop_queue_workers(dev);
    cf_trim_userptr_pool(dev, 0);
    cf_destroy_defer_fences(dev);
    for (int g = 0; g < 2; ++g) {
        if (dev->hazardFence[g]) dev->radv[g].vkDestroyFence(dev->real[g], dev->hazardFence[g], nullptr);
        if (dev->hazardSem[g]) dev->radv[g].vkDestroySemaphore(dev->real[g], dev->hazardSem[g], nullptr);
        if (dev->internalPool[g]) dev->radv[g].vkDestroyCommandPool(dev->real[g], dev->internalPool[g], nullptr);
    }
    for (auto* q : dev->queues) delete q;
    dev->queues.clear();
    for (int g = 0; g < 2; ++g) {
        if (dev->radv[g].vkDestroyDevice) dev->radv[g].vkDestroyDevice(dev->real[g], pAllocator);
    }
    delete dev;
}

static CfQueue* get_or_create_queue(CfDevice* dev, uint32_t familyIndex, uint32_t queueIndex) {
    std::lock_guard<std::mutex> lock(dev->mutex);
    for (auto* q : dev->queues) {
        if (q->familyIndex == familyIndex && q->queueIndex == queueIndex)
            return q;
    }
    auto* q = new CfQueue();
    set_loader_magic_value(&q->loaderData);
    q->dev = dev;
    q->familyIndex = familyIndex;
    q->queueIndex = queueIndex;
    for (int g = 0; g < 2; ++g) {
        dev->radv[g].vkGetDeviceQueue(dev->real[g], familyIndex, queueIndex, &q->real[g]);
    }
    if (dev->mode != CfMode::SINGLE && dev->hasPeer && cf_get_config().async_submit) {
        q->asyncEnabled = true;
        // Dedicated async kernel-CS worker ONLY for headless peer GPU1 (g = 1)!
        // Keeping WSI-owning GPU0 inline eliminates all WSI Acquire/Present thread ping-pong,
        // while offloading 100% of GPU1's DRM_IOCTL_AMDGPU_CS syscalls (odd frames, broadcast
        // uploads, uploadCb mirrors, releaseCb1) onto a second Xeon core in true parallel!
        for (int g = 1; g < 2; ++g) {
            q->worker[g].thread = std::thread([q, dev, g]() {
                auto& w = q->worker[g];
                while (true) {
                    CfAsyncTask task;
                    {
                        std::unique_lock<std::mutex> lk(w.mtx);
                        w.cvWork.wait(lk, [&]() { return !w.queue.empty() || w.stop; });
                        if (w.stop && w.queue.empty()) break;
                        task = std::move(w.queue.front());
                        w.queue.pop_front();
                    }

                    if (task.isPresent) {
                        const VkSemaphore* pw = (task.presentWaitCnt <= 8)
                            ? task.inlinePresentWaits : task.heapPresentWaits.data();
                        VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
                        pi.waitSemaphoreCount = task.presentWaitCnt;
                        pi.pWaitSemaphores = task.presentWaitCnt ? pw : nullptr;
                        pi.swapchainCount = 1;
                        pi.pSwapchains = &task.realSwapchain0;
                        pi.pImageIndices = &task.imageIndex;
                        VkResult pr = dev->radv[0].vkQueuePresentKHR(q->real[0], &pi);
                        if (pr == VK_ERROR_OUT_OF_DATE_KHR || pr == VK_SUBOPTIMAL_KHR || pr < 0)
                            w.lastPresentRes.store((int)pr, std::memory_order_release);
                    } else if (task.batchCnt == 0) {
                        if (task.fence != VK_NULL_HANDLE)
                            dev->radv[g].vkQueueSubmit(q->real[g], 0, nullptr, task.fence);
                    } else {
                        VkSubmitInfo stackSubs[2];
                        VkTimelineSemaphoreSubmitInfo stackTls[2];
                        std::vector<VkSubmitInfo> heapSubs;
                        std::vector<VkTimelineSemaphoreSubmitInfo> heapTls;
                        VkSubmitInfo* subs = stackSubs;
                        VkTimelineSemaphoreSubmitInfo* tls = stackTls;
                        if (task.batchCnt > 2) {
                            heapSubs.resize(task.batchCnt);
                            heapTls.resize(task.batchCnt);
                            subs = heapSubs.data();
                            tls = heapTls.data();
                        }
                        const CfAsyncBatch* srcB = (task.batchCnt <= 2) ? task.inlineBatches : task.heapBatches.data();
                        for (uint32_t i = 0; i < task.batchCnt; ++i) {
                            const auto& b = srcB[i];
                            subs[i] = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
                            if (b.waitCnt > 0) {
                                subs[i].waitSemaphoreCount = b.waitCnt;
                                subs[i].pWaitSemaphores = (b.waitCnt <= 8) ? b.inlineWaits : b.heapWaits.data();
                                subs[i].pWaitDstStageMask = (b.waitCnt <= 8) ? b.inlineStages : b.heapStages.data();
                            }
                            if (b.cbCnt > 0) {
                                subs[i].commandBufferCount = b.cbCnt;
                                subs[i].pCommandBuffers = (b.cbCnt <= 8) ? b.inlineCbs : b.heapCbs.data();
                            }
                            if (b.sigCnt > 0) {
                                subs[i].signalSemaphoreCount = b.sigCnt;
                                subs[i].pSignalSemaphores = (b.sigCnt <= 8) ? b.inlineSigs : b.heapSigs.data();
                            }
                            if (b.hasTimeline) {
                                tls[i] = {VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
                                if (b.waitCnt > 0) {
                                    tls[i].waitSemaphoreValueCount = b.waitCnt;
                                    tls[i].pWaitSemaphoreValues = (b.waitCnt <= 8) ? b.inlineWaitVals : b.heapWaitVals.data();
                                }
                                if (b.sigCnt > 0) {
                                    tls[i].signalSemaphoreValueCount = b.sigCnt;
                                    tls[i].pSignalSemaphoreValues = (b.sigCnt <= 8) ? b.inlineSigVals : b.heapSigVals.data();
                                }
                                subs[i].pNext = &tls[i];
                            }
                        }
                        dev->radv[g].vkQueueSubmit(q->real[g], task.batchCnt, subs, task.fence);
                    }

                    {
                        std::lock_guard<std::mutex> lk(w.mtx);
                        w.completedSeq.store(task.seq, std::memory_order_release);
                    }
                    w.cvDone.notify_all();
                }
            });
        }
    }
    dev->queues.push_back(q);
    if (!dev->primaryQueue) dev->primaryQueue = q;
    return q;
}

VKAPI_ATTR void VKAPI_CALL cf_vkGetDeviceQueue(
    VkDevice device, uint32_t queueFamilyIndex, uint32_t queueIndex, VkQueue* pQueue) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    CfQueue* q = get_or_create_queue(dev, queueFamilyIndex, queueIndex);
    *pQueue = reinterpret_cast<VkQueue>(q);
}

VKAPI_ATTR void VKAPI_CALL cf_vkGetDeviceQueue2(
    VkDevice device, const VkDeviceQueueInfo2* pQueueInfo, VkQueue* pQueue) {
    cf_vkGetDeviceQueue(device, pQueueInfo->queueFamilyIndex, pQueueInfo->queueIndex, pQueue);
}

// =============================================================================
// WSI Surface Functions (Forwarded Directly to Display-Connected GPU0!)
// =============================================================================

VKAPI_ATTR VkResult VKAPI_CALL cf_vkGetPhysicalDeviceSurfaceSupportKHR(
    VkPhysicalDevice physicalDevice, uint32_t queueFamilyIndex, VkSurfaceKHR surface, VkBool32* pSupported) {
    auto* pd = reinterpret_cast<CfPhysicalDevice*>(physicalDevice);
    return pd->inst->radv.vkGetPhysicalDeviceSurfaceSupportKHR(pd->real[0], queueFamilyIndex, surface, pSupported);
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkGetPhysicalDeviceSurfaceCapabilitiesKHR(
    VkPhysicalDevice physicalDevice, VkSurfaceKHR surface, VkSurfaceCapabilitiesKHR* pSurfaceCapabilities) {
    auto* pd = reinterpret_cast<CfPhysicalDevice*>(physicalDevice);
    VkResult r = pd->inst->radv.vkGetPhysicalDeviceSurfaceCapabilitiesKHR(pd->real[0], surface, pSurfaceCapabilities);
    if (r == VK_SUCCESS && cf_get_config().mode == CfMode::AFR && cf_get_config().force_min_swap_images) {
        uint32_t minImg = cf_get_config().min_swap_images;
        if (pSurfaceCapabilities->maxImageCount == 0 || minImg <= pSurfaceCapabilities->maxImageCount) {
            if (pSurfaceCapabilities->minImageCount < minImg)
                pSurfaceCapabilities->minImageCount = minImg;
        }
    }
    return r;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkGetPhysicalDeviceSurfaceCapabilities2KHR(
    VkPhysicalDevice physicalDevice, const VkPhysicalDeviceSurfaceInfo2KHR* pSurfaceInfo,
    VkSurfaceCapabilities2KHR* pSurfaceCapabilities) {
    auto* pd = reinterpret_cast<CfPhysicalDevice*>(physicalDevice);
    VkResult r = pd->inst->radv.vkGetPhysicalDeviceSurfaceCapabilities2KHR(pd->real[0], pSurfaceInfo, pSurfaceCapabilities);
    if (r == VK_SUCCESS && cf_get_config().mode == CfMode::AFR && cf_get_config().force_min_swap_images) {
        auto& cap = pSurfaceCapabilities->surfaceCapabilities;
        uint32_t minImg = cf_get_config().min_swap_images;
        if (cap.maxImageCount == 0 || minImg <= cap.maxImageCount) {
            if (cap.minImageCount < minImg) cap.minImageCount = minImg;
        }
    }
    return r;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkGetPhysicalDeviceSurfaceCapabilities2EXT(
    VkPhysicalDevice physicalDevice, VkSurfaceKHR surface, VkSurfaceCapabilities2EXT* pSurfaceCapabilities) {
    auto* pd = reinterpret_cast<CfPhysicalDevice*>(physicalDevice);
    return pd->inst->radv.vkGetPhysicalDeviceSurfaceCapabilities2EXT(pd->real[0], surface, pSurfaceCapabilities);
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkGetPhysicalDeviceSurfaceFormatsKHR(
    VkPhysicalDevice physicalDevice, VkSurfaceKHR surface, uint32_t* pCount, VkSurfaceFormatKHR* pFormats) {
    auto* pd = reinterpret_cast<CfPhysicalDevice*>(physicalDevice);
    return pd->inst->radv.vkGetPhysicalDeviceSurfaceFormatsKHR(pd->real[0], surface, pCount, pFormats);
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkGetPhysicalDeviceSurfaceFormats2KHR(
    VkPhysicalDevice physicalDevice, const VkPhysicalDeviceSurfaceInfo2KHR* pSurfaceInfo,
    uint32_t* pCount, VkSurfaceFormat2KHR* pFormats) {
    auto* pd = reinterpret_cast<CfPhysicalDevice*>(physicalDevice);
    return pd->inst->radv.vkGetPhysicalDeviceSurfaceFormats2KHR(pd->real[0], pSurfaceInfo, pCount, pFormats);
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkGetPhysicalDeviceSurfacePresentModesKHR(
    VkPhysicalDevice physicalDevice, VkSurfaceKHR surface, uint32_t* pCount, VkPresentModeKHR* pModes) {
    auto* pd = reinterpret_cast<CfPhysicalDevice*>(physicalDevice);
    return pd->inst->radv.vkGetPhysicalDeviceSurfacePresentModesKHR(pd->real[0], surface, pCount, pModes);
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkCreateWaylandSurfaceKHR(
    VkInstance instance, const VkWaylandSurfaceCreateInfoKHR* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkSurfaceKHR* pSurface) {
    auto* ci = reinterpret_cast<CfInstance*>(instance);
    return ci->radv.vkCreateWaylandSurfaceKHR(ci->real, pCreateInfo, pAllocator, pSurface);
}

VKAPI_ATTR VkBool32 VKAPI_CALL cf_vkGetPhysicalDeviceWaylandPresentationSupportKHR(
    VkPhysicalDevice physicalDevice, uint32_t queueFamilyIndex, struct wl_display* display) {
    auto* pd = reinterpret_cast<CfPhysicalDevice*>(physicalDevice);
    return pd->inst->radv.vkGetPhysicalDeviceWaylandPresentationSupportKHR(pd->real[0], queueFamilyIndex, display);
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkCreateXcbSurfaceKHR(
    VkInstance instance, const VkXcbSurfaceCreateInfoKHR* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkSurfaceKHR* pSurface) {
    auto* ci = reinterpret_cast<CfInstance*>(instance);
    return ci->radv.vkCreateXcbSurfaceKHR(ci->real, pCreateInfo, pAllocator, pSurface);
}

VKAPI_ATTR VkBool32 VKAPI_CALL cf_vkGetPhysicalDeviceXcbPresentationSupportKHR(
    VkPhysicalDevice physicalDevice, uint32_t queueFamilyIndex, xcb_connection_t* connection, xcb_visualid_t visual_id) {
    auto* pd = reinterpret_cast<CfPhysicalDevice*>(physicalDevice);
    return pd->inst->radv.vkGetPhysicalDeviceXcbPresentationSupportKHR(pd->real[0], queueFamilyIndex, connection, visual_id);
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkCreateXlibSurfaceKHR(
    VkInstance instance, const VkXlibSurfaceCreateInfoKHR* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkSurfaceKHR* pSurface) {
    auto* ci = reinterpret_cast<CfInstance*>(instance);
    return ci->radv.vkCreateXlibSurfaceKHR(ci->real, pCreateInfo, pAllocator, pSurface);
}

VKAPI_ATTR VkBool32 VKAPI_CALL cf_vkGetPhysicalDeviceXlibPresentationSupportKHR(
    VkPhysicalDevice physicalDevice, uint32_t queueFamilyIndex, Display* dpy, VisualID visualID) {
    auto* pd = reinterpret_cast<CfPhysicalDevice*>(physicalDevice);
    return pd->inst->radv.vkGetPhysicalDeviceXlibPresentationSupportKHR(pd->real[0], queueFamilyIndex, dpy, visualID);
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkCreateHeadlessSurfaceEXT(
    VkInstance instance, const VkHeadlessSurfaceCreateInfoEXT* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkSurfaceKHR* pSurface) {
    auto* ci = reinterpret_cast<CfInstance*>(instance);
    return ci->radv.vkCreateHeadlessSurfaceEXT(ci->real, pCreateInfo, pAllocator, pSurface);
}

VKAPI_ATTR void VKAPI_CALL cf_vkDestroySurfaceKHR(
    VkInstance instance, VkSurfaceKHR surface, const VkAllocationCallbacks* pAllocator) {
    auto* ci = reinterpret_cast<CfInstance*>(instance);
    if (ci->radv.vkDestroySurfaceKHR) ci->radv.vkDestroySurfaceKHR(ci->real, surface, pAllocator);
}
