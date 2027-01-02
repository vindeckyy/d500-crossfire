#include "cf_internal.h"
#include <dirent.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <set>
#include <string>

// Detect whether a PCI GPU drives an active connected display connector via Linux DRM sysfs.
// Works on any dual-AMD workstation/desktop across all distros (with Mac Pro 6,1 bus 06 fallback
// when DRM sysfs connectors are hidden inside a container or running headless).
static bool pci_gpu_has_connected_display(uint32_t domain, uint32_t bus, uint32_t dev, uint32_t func,
                                          bool& anyConnectorChecked) {
    char drmDir[160]{};
    std::snprintf(drmDir, sizeof(drmDir), "/sys/bus/pci/devices/%04x:%02x:%02x.%u/drm",
                  domain, bus, dev, func);
    DIR* d1 = opendir(drmDir);
    if (!d1) return false;
    bool connected = false;
    while (struct dirent* e1 = readdir(d1)) {
        if (std::strncmp(e1->d_name, "card", 4) != 0) continue;
        char cardDir[256]{};
        std::snprintf(cardDir, sizeof(cardDir), "%s/%s", drmDir, e1->d_name);
        DIR* d2 = opendir(cardDir);
        if (!d2) continue;
        while (struct dirent* e2 = readdir(d2)) {
            if (std::strncmp(e2->d_name, "card", 4) != 0 || !std::strchr(e2->d_name, '-'))
                continue;
            char stPath[384]{};
            std::snprintf(stPath, sizeof(stPath), "%s/%s/status", cardDir, e2->d_name);
            int fd = open(stPath, O_RDONLY | O_CLOEXEC);
            if (fd < 0) continue;
            anyConnectorChecked = true;
            char buf[32]{};
            ssize_t n = read(fd, buf, sizeof(buf) - 1);
            close(fd);
            if (n >= 9 && std::strncmp(buf, "connected", 9) == 0) {
                connected = true;
                break;
            }
        }
        closedir(d2);
        if (connected) break;
    }
    closedir(d1);
    return connected;
}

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
            uint32_t pciDomain;
            uint32_t pciBus;
            uint32_t pciDevice;
            uint32_t pciFunc;
            bool isDisplay;
        };
        std::vector<Cand> cands;
        bool anySysfsConnector = false;
        bool anySysfsConnected = false;
        for (auto pd : pds) {
            Cand c{};
            c.pd = pd;
            VkPhysicalDevicePCIBusInfoPropertiesEXT pci{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT};
            VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &pci};
            if (inst->radv.vkGetPhysicalDeviceProperties2) {
                inst->radv.vkGetPhysicalDeviceProperties2(pd, &p2);
                c.props = p2.properties;
                c.pciDomain = pci.pciDomain;
                c.pciBus = pci.pciBus;
                c.pciDevice = pci.pciDevice;
                c.pciFunc = pci.pciFunction;
            } else if (inst->radv.vkGetPhysicalDeviceProperties) {
                inst->radv.vkGetPhysicalDeviceProperties(pd, &c.props);
            }
            c.isDisplay = pci_gpu_has_connected_display(c.pciDomain, c.pciBus, c.pciDevice, c.pciFunc, anySysfsConnector);
            if (c.isDisplay) anySysfsConnected = true;
            cands.push_back(c);
        }
        if (!anySysfsConnected) {
            // Container / headless fallback: Mac Pro 6,1 GPU B (PCI bus 06) owns the Thunderbolt/HDMI display routing
            for (auto& c : cands) {
                if (c.pciBus == 6) c.isDisplay = true;
            }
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
        cpd->pciDomain[0] = cands[0].pciDomain;
        cpd->pciBus[0] = cands[0].pciBus;
        cpd->pciDevice[0] = cands[0].pciDevice;
        cpd->pciFunc[0] = cands[0].pciFunc;
        if (cands.size() >= 2) {
            cpd->real[1] = cands[1].pd;
            cpd->props[1] = cands[1].props;
            cpd->pciDomain[1] = cands[1].pciDomain;
            cpd->pciBus[1] = cands[1].pciBus;
            cpd->pciDevice[1] = cands[1].pciDevice;
            cpd->pciFunc[1] = cands[1].pciFunc;
            cpd->hasPeer = true;
        } else {
            cpd->real[1] = cands[0].pd;
            cpd->props[1] = cands[0].props;
            cpd->pciDomain[1] = cands[0].pciDomain;
            cpd->pciBus[1] = cands[0].pciBus;
            cpd->pciDevice[1] = cands[0].pciDevice;
            cpd->pciFunc[1] = cands[0].pciFunc;
            cpd->hasPeer = false;
        }
        inst->radv.vkGetPhysicalDeviceMemoryProperties(cpd->real[0], &cpd->memProps[0]);
        inst->radv.vkGetPhysicalDeviceMemoryProperties(cpd->real[1], &cpd->memProps[1]);
        cpd->isTahiti = (cpd->props[0].vendorID == 0x1002 &&
                         cpd->props[0].deviceID >= 0x6780 &&
                         cpd->props[0].deviceID <= 0x679f);
        for (int g = 0; g < 2; ++g) {
            uint64_t devLocalSum = 0;
            for (uint32_t h = 0; h < cpd->memProps[g].memoryHeapCount; ++h) {
                if (cpd->memProps[g].memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
                    devLocalSum += cpd->memProps[g].memoryHeaps[h].size;
            }
            cpd->vramTotalBytes[g] = devLocalSum;
            std::snprintf(cpd->sysfsVramUsedPath[g], sizeof(cpd->sysfsVramUsedPath[g]),
                          "/sys/bus/pci/devices/%04x:%02x:%02x.%u/mem_info_vram_used",
                          cpd->pciDomain[g], cpd->pciBus[g], cpd->pciDevice[g], cpd->pciFunc[g]);
            std::snprintf(cpd->sysfsGttUsedPath[g], sizeof(cpd->sysfsGttUsedPath[g]),
                          "/sys/bus/pci/devices/%04x:%02x:%02x.%u/mem_info_gtt_used",
                          cpd->pciDomain[g], cpd->pciBus[g], cpd->pciDevice[g], cpd->pciFunc[g]);
        }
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
    const char* modeStr = cf_get_config().mode == CfMode::AFR ? "AFR" :
                         (cf_get_config().mode == CfMode::SFR ? "SFR" : "SINGLE");
    const char* appleFirePro = nullptr;
    if (p.vendorID == 0x1002) {
        if (p.deviceID == 0x679e)      appleFirePro = "AMD FirePro D500";
        else if (p.deviceID == 0x6798) appleFirePro = "AMD FirePro D700";
        else if (p.deviceID == 0x6810) appleFirePro = "AMD FirePro D300";
    }
    if (appleFirePro) {
        if (hasPeer)
            std::snprintf(p.deviceName, VK_MAX_PHYSICAL_DEVICE_NAME_SIZE, "%s x2 (CrossFire-VK %s)", appleFirePro, modeStr);
        else
            std::snprintf(p.deviceName, VK_MAX_PHYSICAL_DEVICE_NAME_SIZE, "%s (CrossFire-VK)", appleFirePro);
    } else {
        std::string base(p.deviceName);
        auto paren = base.find(" (RADV");
        if (paren != std::string::npos) base.erase(paren);
        if (hasPeer)
            std::snprintf(p.deviceName, VK_MAX_PHYSICAL_DEVICE_NAME_SIZE, "%s x2 (CrossFire-VK %s)", base.c_str(), modeStr);
        else
            std::snprintf(p.deviceName, VK_MAX_PHYSICAL_DEVICE_NAME_SIZE, "%s (CrossFire-VK)", base.c_str());
    }
    // Cap advertised API version to 1.3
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
    // bufferDeviceAddress is off by default: the two GPUs have independent
    // address spaces, so a 64-bit address produced on one device need not be
    // valid on the other. D500_CF_BDA=1 leaves RADV's answer intact instead
    // (DXVK requires the feature); captureReplay and multiDevice stay off either
    // way, because this ICD cannot honour either of them.
    // In SINGLE mode every command runs on GPU0, so GPU0's device addresses are
    // the only ones a shader can ever see - BDA is coherent by construction and
    // is advertised automatically. In the dual-GPU modes it stays off (unless
    // forced) because roughly half of mirrored buffers land on different
    // addresses per GPU, which would make a GPU1 shader read the wrong memory.
    const bool allowBda = cf_get_config().bda_enable ||
                          cf_get_config().mode == CfMode::SINGLE;
    while (cur) {
        if (cur->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES) {
            auto* f12 = reinterpret_cast<VkPhysicalDeviceVulkan12Features*>(cur);
            if (!allowBda) f12->bufferDeviceAddress = VK_FALSE;
            f12->bufferDeviceAddressCaptureReplay = VK_FALSE;
            f12->bufferDeviceAddressMultiDevice = VK_FALSE;
        } else if (cur->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES) {
            auto* bda = reinterpret_cast<VkPhysicalDeviceBufferDeviceAddressFeatures*>(cur);
            if (!allowBda) bda->bufferDeviceAddress = VK_FALSE;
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

static constexpr VkDeviceSize kTahitiGartSafeHeapSize = 640ull * 1024ull * 1024ull; // 640 MiB of 1,024 MiB GART
static constexpr VkDeviceSize kTahitiGartSafeBudget   = 512ull * 1024ull * 1024ull; // 512 MiB GTT budget

static void clamp_tahiti_gart_heaps(const CfPhysicalDevice* pd, VkPhysicalDeviceMemoryProperties& mp) {
    if (!pd || !pd->isTahiti || !pd->hasPeer || cf_get_config().mode == CfMode::SINGLE) return;
    // CRITICAL GCN 1.0 TAHITI STABILITY:
    // RADV advertises 50% of system RAM (e.g. 15.65 GiB on 32 GiB hosts) for memoryHeaps[1] (GTT),
    // even though Tahiti's hardware gmc_v6_0 PCIe GART aperture is physically 1,024 MiB and RADV
    // puts every VkDeviceMemory BO into global_bo_list! Clamping non-DEVICE_LOCAL heap size to
    // 640 MiB stops Unity 6 from treating GTT as an infinite 15.65 GiB overflow dump and locking up GART.
    for (uint32_t h = 0; h < mp.memoryHeapCount; ++h) {
        if ((mp.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) == 0 &&
            mp.memoryHeaps[h].size > kTahitiGartSafeHeapSize) {
            mp.memoryHeaps[h].size = kTahitiGartSafeHeapSize;
        }
    }
}

VKAPI_ATTR void VKAPI_CALL cf_vkGetPhysicalDeviceMemoryProperties(
    VkPhysicalDevice physicalDevice, VkPhysicalDeviceMemoryProperties* pMemoryProperties) {
    auto* pd = reinterpret_cast<CfPhysicalDevice*>(physicalDevice);
    pd->inst->radv.vkGetPhysicalDeviceMemoryProperties(pd->real[0], pMemoryProperties);
    if (pMemoryProperties) clamp_tahiti_gart_heaps(pd, *pMemoryProperties);
}

VKAPI_ATTR void VKAPI_CALL cf_vkGetPhysicalDeviceMemoryProperties2(
    VkPhysicalDevice physicalDevice, VkPhysicalDeviceMemoryProperties2* pMemoryProperties) {
    auto* pd = reinterpret_cast<CfPhysicalDevice*>(physicalDevice);
    if (!pMemoryProperties) return;
    const auto& cfg = cf_get_config();
    const bool dualActive = pd->hasPeer && cfg.mode != CfMode::SINGLE;

    VkPhysicalDeviceMemoryBudgetPropertiesEXT* budget0 = nullptr;
    if (dualActive && pMemoryProperties->pNext) {
        for (auto* cur = reinterpret_cast<VkBaseOutStructure*>(pMemoryProperties->pNext); cur; cur = cur->pNext) {
            if (cur->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT) {
                budget0 = reinterpret_cast<VkPhysicalDeviceMemoryBudgetPropertiesEXT*>(cur);
                break;
            }
        }
    }

    // Reclaim already-retired deferred batches and pooled VRAM/USERPTR slabs BEFORE RADV
    // computes heapUsage/heapBudget when VRAM (>65%) or Tahiti GART (>384 MiB) is tight!
    uint64_t curSpill0 = 0;
    if (budget0) {
        std::unique_lock<std::mutex> adLk(pd->activeDevMutex, std::try_to_lock);
        if (adLk.owns_lock()) {
            CfDevice* dev = pd->activeDevice.load(std::memory_order_acquire);
            if (dev && !dev->lost.load()) {
                const uint64_t vram0 = (pd->vramTotalBytes[0] > 0) ? cf_read_sysfs_u64(pd->sysfsVramUsedPath[0]) : 0;
                const uint64_t gtt0  = cf_read_sysfs_u64(pd->sysfsGttUsedPath[0]);
                const uint64_t gtt1  = cf_read_sysfs_u64(pd->sysfsGttUsedPath[1]);
                const bool vramTight = (pd->vramTotalBytes[0] > 0) && (vram0 > (pd->vramTotalBytes[0] * 65ull) / 100ull);
                const bool gttTight  = pd->isTahiti && (std::max(gtt0, gtt1) > 384ull * 1024ull * 1024ull);
                if (vramTight || gttTight) {
                    cf_try_sweep_deferred_nonblocking(dev);
                    if (vramTight) cf_trim_vram_pool(dev, 0);
                    if (gttTight)  cf_trim_userptr_pool(dev, 0);
                }
                curSpill0 = dev->gpu0GttSpillBytes.load(std::memory_order_relaxed);
            }
        }
    }

    pd->inst->radv.vkGetPhysicalDeviceMemoryProperties2(pd->real[0], pMemoryProperties);
    clamp_tahiti_gart_heaps(pd, pMemoryProperties->memoryProperties);
    if (!budget0) return;

    // Reconcile VK_EXT_memory_budget across BOTH GPUs and Tahiti's 1 GiB hardware PCIe GART!
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget1{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
    VkPhysicalDeviceMemoryProperties2 mp1{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, &budget1};
    pd->inst->radv.vkGetPhysicalDeviceMemoryProperties2(pd->real[1], &mp1);

    const uint32_t heapCnt = pMemoryProperties->memoryProperties.memoryHeapCount;
    constexpr VkDeviceSize kVramSafetyMargin = 64ull * 1024ull * 1024ull;
    const uint64_t gtt0Now = cf_read_sysfs_u64(pd->sysfsGttUsedPath[0]);
    const uint64_t nonSpillGtt0 = (gtt0Now > curSpill0) ? (gtt0Now - curSpill0) : 0;
    const uint64_t gartSpillCap = pd->isTahiti ? (736ull * 1024ull * 1024ull) : (2048ull * 1024ull * 1024ull);
    const uint64_t maxGttSpillAllowance = (cfg.asymmetric_gtt_spill && nonSpillGtt0 < gartSpillCap)
        ? std::min<uint64_t>(448ull * 1024ull * 1024ull, gartSpillCap - nonSpillGtt0)
        : 0;

    for (uint32_t h = 0; h < heapCnt; ++h) {
        const auto& heap = pMemoryProperties->memoryProperties.memoryHeaps[h];
        const bool isDevLocal = (heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0;
        const VkDeviceSize b0 = budget0->heapBudget[h];
        const VkDeviceSize u0 = budget0->heapUsage[h];
        const VkDeviceSize b1 = (h < mp1.memoryProperties.memoryHeapCount) ? budget1.heapBudget[h] : b0;
        const VkDeviceSize u1 = (h < mp1.memoryProperties.memoryHeapCount) ? budget1.heapUsage[h] : u0;

        if (isDevLocal && heap.size >= 512ull * 1024ull * 1024ull) {
            const VkDeviceSize safe0 = (b0 > kVramSafetyMargin) ? (b0 - kVramSafetyMargin) : ((b0 * 7) / 8);
            const VkDeviceSize safe1 = (b1 > kVramSafetyMargin) ? (b1 - kVramSafetyMargin) : ((b1 * 7) / 8);
            if (maxGttSpillAllowance > 0 && safe1 > safe0) {
                budget0->heapBudget[h] = std::min(safe1, safe0 + (VkDeviceSize)maxGttSpillAllowance);
            } else {
                budget0->heapBudget[h] = std::min(safe0, safe1);
            }
            budget0->heapUsage[h] = std::max(u0, u1);
        } else {
            budget0->heapBudget[h] = std::min(b0, b1);
            budget0->heapUsage[h]  = std::max(u0, u1);
            if (!isDevLocal && pd->isTahiti && budget0->heapBudget[h] > kTahitiGartSafeBudget) {
                budget0->heapBudget[h] = kTahitiGartSafeBudget;
            }
        }
    }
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

static void stop_queue_peer_worker(CfQueue* q) {
    if (!q || !q->peerWorker.thread.joinable()) return;
    {
        std::lock_guard<std::mutex> lk(q->peerWorker.mtx);
        q->peerWorker.stop = true;
    }
    q->peerWorker.cvWork.notify_one();
    q->peerWorker.thread.join();
}

static void destroy_native_devices(CfDevice* dev, const VkAllocationCallbacks* pAllocator) {
    for (auto* q : dev->queues) {
        cf_stop_queue_async_worker(q);
        stop_queue_peer_worker(q);
    }
    if (dev->sdma) {
        cf_sdma_destroy(dev->sdma);
        dev->sdma = nullptr;
    }
    for (int g = 0; g < 2; ++g) {
        if (dev->hazardFence[g]) dev->radv[g].vkDestroyFence(dev->real[g], dev->hazardFence[g], nullptr);
        if (dev->hazardSem[g]) dev->radv[g].vkDestroySemaphore(dev->real[g], dev->hazardSem[g], nullptr);
        if (dev->internalPool[g]) dev->radv[g].vkDestroyCommandPool(dev->real[g], dev->internalPool[g], nullptr);
    }
    for (auto* q : dev->queues) {
        cf_destroy_bridges(q);
        delete q;
    }
    dev->queues.clear();
    for (int g = 0; g < 2; ++g) {
        if (dev->radv[g].vkDestroyDevice) dev->radv[g].vkDestroyDevice(dev->real[g], pAllocator);
    }
    delete dev;
}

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
        VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
        VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME,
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
        // Telemetry must be observational: enabling STATS used to also force
        // hazard tracking on, which changes the cross-GPU sync path and costs
        // frame time - i.e. measuring the thing perturbed the thing measured.
        dev->trackHazards = cfg.hazard_sync;
        dev->singleGpuRecord = cfg.single_gpu_record;
        dev->sfrScissorCull = cfg.sfr_scissor_cull;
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
    auto fail = [&](VkResult r) {
        destroy_native_devices(dev, pAllocator);
        return r;
    };
    for (int g = 0; g < 2; ++g) {
        VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pci.queueFamilyIndex = 0;
        VkResult r = dev->radv[g].vkCreateCommandPool(dev->real[g], &pci, nullptr, &dev->internalPool[g]);
        if (r != VK_SUCCESS) return fail(r);
        if (!cf_get_config().hazard_sync && cf_get_config().dump_frame < 0) continue;

        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = dev->internalPool[g];
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        r = dev->radv[g].vkAllocateCommandBuffers(dev->real[g], &cbai, &dev->hazardCb[g]);
        if (r != VK_SUCCESS) return fail(r);

        VkExportSemaphoreCreateInfo esci{VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO};
        esci.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
        VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &esci};
        r = dev->radv[g].vkCreateSemaphore(dev->real[g], &sci, nullptr, &dev->hazardSem[g]);
        if (r != VK_SUCCESS) return fail(r);

        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        r = dev->radv[g].vkCreateFence(dev->real[g], &fci, nullptr, &dev->hazardFence[g]);
        if (r != VK_SUCCESS) return fail(r);
    }

    // Initialize dedicated dual-GPU hardware async SDMA engine (GFX6 si_dma) when supported
    dev->sdma = cf_sdma_create(dev);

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

    {
        std::lock_guard<std::mutex> adLk(pd->activeDevMutex);
        pd->activeDevice.store(dev, std::memory_order_release);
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
    if (dev->physDev) {
        std::lock_guard<std::mutex> adLk(dev->physDev->activeDevMutex);
        CfDevice* expected = dev;
        dev->physDev->activeDevice.compare_exchange_strong(expected, nullptr, std::memory_order_acq_rel);
    }
    if (dev->psoWorkerThread.joinable()) {
        {
            std::lock_guard<std::mutex> lk(dev->psoWorkerMutex);
            dev->psoWorkerStop = true;
        }
        dev->psoWorkerCv.notify_one();
        dev->psoWorkerThread.join();
    }
    // Device destruction must also release the deferred handles after device loss.
    if (cf_drain_all_queues_and_deferred(dev) != VK_SUCCESS)
        cf_flush_deferred_destroys(dev, true);
    cf_trim_userptr_pool(dev, 0);
    cf_trim_vram_pool(dev, 0);
    cf_destroy_mega_arenas(dev);
    cf_destroy_defer_fences(dev);
    destroy_native_devices(dev, pAllocator);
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
    // CRITICAL HARDWARE GUARD (GCN 1.0 Tahiti 0x6780..0x679f + Xeon E5 v2):
    // Concurrent dual-GPU DRM_IOCTL_AMDGPU_CS on shared current->mm AMDGPU_GEM_USERPTR
    // pages triggers Apple SMC MSSD=-2 resets in real games. Keep Tahiti sequential unless
    // explicitly forced for lab testing via D500_CF_FORCE_TAHITI_ASYNC_SUBMIT=1.
    bool allowParallel = dev->mode != CfMode::SINGLE && dev->hasPeer && cf_get_config().async_submit;
    if (allowParallel && dev->physDev) {
        uint32_t devId = dev->physDev->props[0].deviceID;
        if (dev->physDev->props[0].vendorID == 0x1002 && devId >= 0x6780 && devId <= 0x679f) {
            const char* forceTahiti = std::getenv("D500_CF_FORCE_TAHITI_ASYNC_SUBMIT");
            if (!forceTahiti || cf_parse_int(forceTahiti) == 0) allowParallel = false;
        }
    }
    q->parallelSubmit = allowParallel;
    if (q->parallelSubmit) {
        q->peerWorker.thread = std::thread([q]() {
            auto& pw = q->peerWorker;
            std::unique_lock<std::mutex> lk(pw.mtx);
            while (true) {
                pw.cvWork.wait(lk, [&]() { return pw.hasTask || pw.stop; });
                if (pw.stop && !pw.hasTask) break;
                auto fn = std::move(pw.task);
                pw.hasTask = false;
                lk.unlock();
                if (fn) fn();
                lk.lock();
                pw.doneSeq++;
                pw.cvDone.notify_one();
            }
        });
    }
    dev->queues.push_back(q);
    if (dev->hasPeer && dev->mode != CfMode::SINGLE && cf_get_config().async_queue && !q->parallelSubmit) {
        cf_start_queue_async_worker(q);
    }
    if (!dev->primaryQueue) {
        dev->primaryQueue = q;
        if (dev->hasPeer && dev->mode != CfMode::SINGLE)
            CF_INFO("Checked dual-GPU queue submission enabled (%s%s)",
                    q->parallelSubmit ? "parallel" : "sequential",
                    q->asyncWorker.active ? " + async-cs-wsi-coalesce" : "");
    }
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
    if (r == VK_SUCCESS && cf_get_config().mode != CfMode::SINGLE && cf_get_config().force_min_swap_images) {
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
    if (r == VK_SUCCESS && cf_get_config().mode != CfMode::SINGLE && cf_get_config().force_min_swap_images) {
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
