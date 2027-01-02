#include "cf_internal.h"
#include <dlfcn.h>
#include <unistd.h>
#include <algorithm>
#include <mutex>

static CfConfig g_config;
static std::once_flag g_cfgOnce;

// Keep background non-game desktop/Steam helpers on lightweight GPU0 pass-through so they
// never contend for dual-GPU queues, PCIe DMA, or GART while a game is running globally.
static bool should_bypass_dual_gpu_for_utility_process() {
    if (const char* fa = std::getenv("D500_CF_FORCE_ALL")) {
        if (cf_parse_int(fa) != 0) return false;
    }
    char exePath[512] = {};
    ssize_t len = readlink("/proc/self/exe", exePath, sizeof(exePath) - 1);
    if (len <= 0) return false;
    exePath[len] = '\0';
    const char* base = std::strrchr(exePath, '/');
    base = base ? (base + 1) : exePath;

    static const char* const kUtilityExact[] = {
        "steam",
        "steamwebhelper",
        "gameoverlayui",
        "fossilize_replay",
        "vulkandriverquery",
        "gldriverquery",
        "steam-runtime-check-requirements",
        "steam-runtime-launcher-service",
        "pressure-vessel-adverb",
        "vulkaninfo",
        "Hyprland",
        "hyprlock",
        "hyprpaper",
        "hypridle",
        "quickshell",
        "Xwayland",
        "chromium",
        "chrome",
        "google-chrome",
        "brave",
        "firefox",
        "Discord",
        "discord",
        "vesktop",
        "electron",
        "code",
        "agy",
        "alacritty",
        "kitty",
        "ghostty",
        "foot",
        "obs",
        "lact",
        "goverlay",
        "mpv",
        "ffplay",
    };
    for (const char* u : kUtilityExact) {
        if (std::strcmp(base, u) == 0) return true;
    }
    if (std::strncmp(base, "xdg-desktop-portal", 18) == 0) return true;
    if (std::strncmp(base, "qt", 2) == 0 && std::strstr(base, "webengine")) return true;
    return false;
}

const CfConfig& cf_get_config() {
    std::call_once(g_cfgOnce, []() {
        if (const char* m = std::getenv("D500_CF_MODE")) {
            if (std::strcmp(m, "sfr") == 0 || std::strcmp(m, "SFR") == 0)
                g_config.mode = CfMode::SFR;
            else if (std::strcmp(m, "single") == 0 || std::strcmp(m, "SINGLE") == 0)
                g_config.mode = CfMode::SINGLE;
            else
                g_config.mode = CfMode::AFR;
        }
        if (const char* sp = std::getenv("D500_CF_SPLIT")) {
            float v = std::strtof(sp, nullptr);
            if (v >= 0.1f && v <= 0.9f) {
                g_config.sfr_split = v;
                g_config.sfr_dynamic = false; // explicit static split disables auto-tuning unless overridden
            }
        }
        if (const char* sd = std::getenv("D500_CF_SFR_DYNAMIC"))
            g_config.sfr_dynamic = (cf_parse_int(sd) != 0);
        if (const char* sc = std::getenv("D500_CF_SFR_CULL"))
            g_config.sfr_scissor_cull = (cf_parse_int(sc) != 0);
        if (const char* aw = std::getenv("D500_CF_AFR_WEIGHT")) {
            float v = std::strtof(aw, nullptr);
            // 0.0 = every frame on GPU1 (GPU1-only renders are not presentable,
            // so 1 is the floor), 1.0 = every frame on GPU0 (stock behaviour).
            if (v >= 0.05f && v <= 1.0f) g_config.afr_gpu0_weight = v;
        }
        if (const char* dp = std::getenv("D500_CF_DIRECT_PEER"))
            g_config.direct_peer_image = (cf_parse_int(dp) != 0);
        if (const char* oc = std::getenv("D500_CF_OVERLAP_COPY"))
            g_config.afr_overlap_copy = (cf_parse_int(oc) != 0);
        if (const char* as = std::getenv("D500_CF_ASYNC_SUBMIT"))
            g_config.async_submit = (cf_parse_int(as) != 0);
        if (const char* aq = std::getenv("D500_CF_ASYNC_QUEUE"))
            g_config.async_queue = (cf_parse_int(aq) != 0);
        if (const char* cs = std::getenv("D500_CF_COALESCE_SUBMIT"))
            g_config.coalesce_submit = (cf_parse_int(cs) != 0);
        if (const char* uh = std::getenv("D500_CF_USERPTR_HOST"))
            g_config.use_userptr_host = (cf_parse_int(uh) != 0);
        if (const char* ma = std::getenv("D500_CF_MEGA_ARENA"))
            g_config.mega_arena = (cf_parse_int(ma) != 0);
        if (const char* as_sp = std::getenv("D500_CF_ASYM_SPILL"))
            g_config.asymmetric_gtt_spill = (cf_parse_int(as_sp) != 0);
        if (const char* fg_sp = std::getenv("D500_CF_FORCE_GTT0_SPILL"))
            g_config.force_gtt0_spill_test = (cf_parse_int(fg_sp) != 0);
        if (const char* thp = std::getenv("D500_CF_THP"))
            g_config.swapchain_thp = (cf_parse_int(thp) != 0);
        if (const char* sr = std::getenv("D500_CF_SINGLE_RECORD"))
            g_config.single_gpu_record = (cf_parse_int(sr) != 0);
        if (const char* hs = std::getenv("D500_CF_HAZARD_SYNC"))
            g_config.hazard_sync = (cf_parse_int(hs) != 0);
        if (const char* st = std::getenv("D500_CF_STATS"))
            g_config.stats = (cf_parse_int(st) != 0);
        if (const char* dbg = std::getenv("D500_CF_DEBUG"))
            g_config.debug = (cf_parse_int(dbg) != 0);
        if (const char* be = std::getenv("D500_CF_BDA"))
            g_config.bda_enable = (cf_parse_int(be) != 0);
        if (const char* bp = std::getenv("D500_CF_BDA_PROBE"))
            g_config.bda_probe = (cf_parse_int(bp) != 0);
        if (const char* dr = std::getenv("D500_CF_DESC_REUSE_WAIT"))
            g_config.desc_reuse_wait = (cf_parse_int(dr) != 0);
        if (const char* xd = std::getenv("D500_CF_XFER_DMABUF"))
            g_config.xfer_dmabuf = (cf_parse_int(xd) != 0);
        if (const char* xu = std::getenv("D500_CF_XFER_UNCACHED"))
            g_config.xfer_uncached = (cf_parse_int(xu) != 0);
        if (const char* sdma = std::getenv("D500_CF_SDMA"))
            g_config.async_sdma = (cf_parse_int(sdma) != 0);
        if (const char* sp = std::getenv("D500_CF_SDMA_PIPELINE"))
            g_config.sdma_pipeline = (cf_parse_int(sp) != 0);
        if (const char* an = std::getenv("D500_CF_MAX_ANISO")) {
            int v = cf_parse_int(an);
            if (v >= 0 && v <= 16) g_config.max_aniso = v;
        }
        if (const char* pf = std::getenv("D500_CF_PACE_FACTOR")) {
            float v = std::strtof(pf, nullptr);
            if (v >= 0.20f && v <= 1.00f) g_config.pace_factor = v;
        }
        if (const char* pc = std::getenv("D500_CF_PACE"))
            g_config.afr_pace = (cf_parse_int(pc) != 0);
        if (const char* pm = std::getenv("D500_CF_PRESENT_MODE")) {
            if (std::strcmp(pm, "immediate") == 0 || std::strcmp(pm, "0") == 0)
                g_config.force_present_mode = (int)VK_PRESENT_MODE_IMMEDIATE_KHR;
            else if (std::strcmp(pm, "mailbox") == 0 || std::strcmp(pm, "1") == 0)
                g_config.force_present_mode = (int)VK_PRESENT_MODE_MAILBOX_KHR;
            else if (std::strcmp(pm, "fifo") == 0 || std::strcmp(pm, "2") == 0)
                g_config.force_present_mode = (int)VK_PRESENT_MODE_FIFO_KHR;
        }
        if (const char* df = std::getenv("D500_CF_DUMP_FRAME"))
            g_config.dump_frame = cf_parse_int(df);
        if (const char* dp = std::getenv("D500_CF_DUMP_PATH"))
            g_config.dump_path = dp;
        if (const char* ms = std::getenv("D500_CF_MIN_IMAGES")) {
            int v = cf_parse_int(ms);
            if (v >= 2 && v <= 8) {
                g_config.min_swap_images = (uint32_t)v;
                g_config.min_swap_images_explicit = true;
            }
        }
        if (g_config.mode != CfMode::SINGLE && should_bypass_dual_gpu_for_utility_process()) {
            g_config.mode = CfMode::SINGLE;
        }
    });
    return g_config;
}

const char* cf_mode_name(CfMode m) {
    switch (m) {
        case CfMode::AFR:    return "AFR (Alternate Frame Rendering)";
        case CfMode::SFR:    return "SFR (Split Frame Rendering)";
        case CfMode::SINGLE: return "SINGLE (GPU0 Baseline)";
    }
    return "UNKNOWN";
}

static RadvLibrary g_radv;
static std::once_flag g_radvOnce;

RadvLibrary& cf_get_radv_lib() {
    std::call_once(g_radvOnce, []() {
        // Ensure kernel amdgpu SDMA zero-clears all newly allocated VRAM BOs on both Tahiti GPUs
        // (AMDGPU_GEM_CREATE_VRAM_CLEARED). Prevents uninitialized 0xFFFFFFFF indirect draw counts
        // or garbage SSBO loop bounds from ever hanging the GCN 1.0 GFX ring!
        const char* curRadvDbg = std::getenv("RADV_DEBUG");
        if (!curRadvDbg || !*curRadvDbg) {
            setenv("RADV_DEBUG", "zerovram", 1);
        } else if (!std::strstr(curRadvDbg, "zerovram")) {
            std::string merged = std::string(curRadvDbg) + ",zerovram";
            setenv("RADV_DEBUG", merged.c_str(), 1);
        }
        // Ensure GPUVM page-table map updates complete synchronously on both Tahiti GPUs before
        // cross-GPU userptr / SYNC_FD submissions execute.
        setenv("radv_wait_for_vm_map_updates", "true", 0);
        // Suppress Xwayland spurious VK_SUBOPTIMAL_KHR notifications when surface extent has not
        // changed (eliminates hundreds of synchronous X11 FetchDPI / swapchain query stalls per match!).
        setenv("vk_x11_ignore_suboptimal", "true", 0);

        const char* paths[] = {
            std::getenv("D500_CF_RADV_PATH"),
            "/overrides/lib/x86_64-linux-gnu/libvulkan_radeon.so",
            "/usr/lib/pressure-vessel/overrides/lib/x86_64-linux-gnu/libvulkan_radeon.so",
            "/usr/lib/x86_64-linux-gnu/GL/default/lib/libvulkan_radeon.so",
            "/usr/lib/x86_64-linux-gnu/libvulkan_radeon.so",
            "/usr/lib/aarch64-linux-gnu/libvulkan_radeon.so",
            "/usr/lib/powerpc64le-linux-gnu/libvulkan_radeon.so",
            "/usr/lib/riscv64-linux-gnu/libvulkan_radeon.so",
            "/usr/lib64/libvulkan_radeon.so",
            "/run/opengl-driver/lib/libvulkan_radeon.so",
            "/run/host/usr/lib64/libvulkan_radeon.so",
            "/run/host/usr/lib/x86_64-linux-gnu/libvulkan_radeon.so",
            "/run/host/usr/lib/libvulkan_radeon.so",
            "/usr/local/lib64/libvulkan_radeon.so",
            "/usr/local/lib/libvulkan_radeon.so",
            "/usr/lib/libvulkan_radeon.so",
            "libvulkan_radeon.so",
        };
        for (const char* p : paths) {
            if (!p || !*p) continue;
            g_radv.handle = dlopen(p, RTLD_NOW | RTLD_LOCAL);
            if (g_radv.handle) {
                CF_LOG("Loaded underlying RADV ICD: %s", p);
                break;
            }
        }
        if (!g_radv.handle) {
            CF_INFO("ERROR: Failed to dlopen libvulkan_radeon.so: %s", dlerror());
            return;
        }
        g_radv.negotiate = (PFN_vkNegotiateLoaderICDInterfaceVersion)dlsym(g_radv.handle, "vk_icdNegotiateLoaderICDInterfaceVersion");
        g_radv.gipa = (PFN_vkGetInstanceProcAddr)dlsym(g_radv.handle, "vk_icdGetInstanceProcAddr");
        g_radv.gpdpa = (PFN_vk_icdGetPhysicalDeviceProcAddr)dlsym(g_radv.handle, "vk_icdGetPhysicalDeviceProcAddr");
        if (g_radv.negotiate) {
            uint32_t ver = 5;
            g_radv.negotiate(&ver);
        }
        if (g_radv.gipa) {
            g_radv.enumInstVer   = (PFN_vkEnumerateInstanceVersion)g_radv.gipa(VK_NULL_HANDLE, "vkEnumerateInstanceVersion");
            g_radv.enumInstExt   = (PFN_vkEnumerateInstanceExtensionProperties)g_radv.gipa(VK_NULL_HANDLE, "vkEnumerateInstanceExtensionProperties");
            g_radv.enumInstLayer = (PFN_vkEnumerateInstanceLayerProperties)g_radv.gipa(VK_NULL_HANDLE, "vkEnumerateInstanceLayerProperties");
            g_radv.createInst    = (PFN_vkCreateInstance)g_radv.gipa(VK_NULL_HANDLE, "vkCreateInstance");
        }
    });
    return g_radv;
}

uint32_t cf_find_mem_type(const VkPhysicalDeviceMemoryProperties& mp, uint32_t bits,
                          VkMemoryPropertyFlags req, VkMemoryPropertyFlags forbid) {
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) &&
            (mp.memoryTypes[i].propertyFlags & req) == req &&
            (mp.memoryTypes[i].propertyFlags & forbid) == 0) {
            return i;
        }
    }
    return UINT32_MAX;
}

// =============================================================================
// Exported Vulkan ICD Entry Points
// =============================================================================

#define CF_EXPORT __attribute__((visibility("default")))

extern "C" {

CF_EXPORT VKAPI_ATTR VkResult VKAPI_CALL vk_icdNegotiateLoaderICDInterfaceVersion(uint32_t* pSupportedVersion) {
    if (!pSupportedVersion) return VK_ERROR_INITIALIZATION_FAILED;
    *pSupportedVersion = std::min(*pSupportedVersion, 5u);
    cf_get_radv_lib();
    return VK_SUCCESS;
}

CF_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vk_icdGetInstanceProcAddr(VkInstance instance, const char* pName) {
    if (!pName) return nullptr;
    if (std::strcmp(pName, "vk_icdNegotiateLoaderICDInterfaceVersion") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(&vk_icdNegotiateLoaderICDInterfaceVersion);
    if (std::strcmp(pName, "vk_icdGetPhysicalDeviceProcAddr") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(&vk_icdGetPhysicalDeviceProcAddr);
    if (std::strcmp(pName, "vk_icdGetInstanceProcAddr") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(&vk_icdGetInstanceProcAddr);

    if (instance == VK_NULL_HANDLE) {
        if (std::strcmp(pName, "vkEnumerateInstanceVersion") == 0 ||
            std::strcmp(pName, "vkEnumerateInstanceExtensionProperties") == 0 ||
            std::strcmp(pName, "vkEnumerateInstanceLayerProperties") == 0 ||
            std::strcmp(pName, "vkCreateInstance") == 0 ||
            std::strcmp(pName, "vkGetInstanceProcAddr") == 0) {
            return cf_lookup_instance_proc(pName);
        }
        return nullptr;
    }

    return cf_lookup_instance_proc(pName);
}

CF_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vk_icdGetPhysicalDeviceProcAddr(VkInstance instance, const char* pName) {
    (void)instance;
    if (!pName) return nullptr;
    return cf_lookup_physdev_proc(pName);
}

} // extern "C"

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL cf_vkGetInstanceProcAddr(VkInstance instance, const char* pName) {
    return vk_icdGetInstanceProcAddr(instance, pName);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL cf_vkGetDeviceProcAddr(VkDevice device, const char* pName) {
    if (!device || !pName) return nullptr;
    return cf_lookup_device_proc(pName);
}
