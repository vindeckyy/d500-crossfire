#include "cf_internal.h"

#ifdef CF_HAVE_AMDGPU_SDMA

#include <libdrm/amdgpu.h>
#include <libdrm/amdgpu_drm.h>
#include <xf86drm.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <climits>
#include <algorithm>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

// =============================================================================
// Dedicated Dual-GPU Hardware Async SDMA Engine (GFX6 Southern Islands si_dma)
// - RADV on GFX6 (Tahiti / FirePro D500) only exposes a single Vulkan GFX queue,
//   so pure-Vulkan cross-GPU image->userptr copies stall all 24 CUs for ~4.2 ms
//   at ~2.1 GB/s.
// - Each Tahiti GPU physically has two dedicated async hardware DMA engines
//   (AMDGPU_HW_IP_DMA / si_dma v1.0) that stream linear VRAM <-> shared host
//   userptr RAM at ~9.9 GB/s (~0.83 ms @ 1080p full, ~0.43 ms @ 1080p SFR half)
//   completely in parallel with 3D shader execution on GFX!
// - Same-GPU linear VRAM bounce BOs use AMDGPU_GEM_CREATE_EXPLICIT_SYNC so
//   RADV's global_bo_list never incurs false implicit dma_resv stalls, while
//   explicit SYNC_FD / drm_syncobj dependencies order:
//     GPU1 GFX 0.16ms detile -> GPU1 SDMA -> GPU0 SDMA -> GPU0 GFX 0.16ms retile.
// =============================================================================

struct CfSdmaEngine {
    int drmFd[2] = {-1, -1};
    amdgpu_device_handle dev[2] = {nullptr, nullptr};
    amdgpu_context_handle ctx[2] = {nullptr, nullptr};
    uint32_t ringsMask[2] = {0, 0};
};

static inline void flush_wc_writes() {
#if defined(__x86_64__) || defined(__i386__)
    _mm_sfence();
#else
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
#endif
}

static size_t align_page_sdma(size_t sz) {
    long ps = sysconf(_SC_PAGESIZE);
    size_t page = (ps > 4096) ? (size_t)ps : 4096u;
    return (sz + page - 1) & ~(page - 1);
}

static int open_render_node_for_pci(uint32_t domain, uint32_t bus, uint32_t device, uint32_t func) {
    char byPath[128];
    std::snprintf(byPath, sizeof(byPath), "/dev/dri/by-path/pci-%04x:%02x:%02x.%u-render",
                  domain, bus, device, func);
    int fd = open(byPath, O_RDWR | O_CLOEXEC);
    if (fd >= 0) return fd;

    // Container / Pressure-Vessel fallback when /dev/dri/by-path is not bind-mounted
    for (int idx = 128; idx < 144; ++idx) {
        char node[64];
        std::snprintf(node, sizeof(node), "/dev/dri/renderD%d", idx);
        int cfd = open(node, O_RDWR | O_CLOEXEC);
        if (cfd < 0) continue;
        drmDevicePtr ddev = nullptr;
        bool match = false;
        if (drmGetDevice2(cfd, 0, &ddev) == 0 && ddev) {
            if ((ddev->available_nodes & (1 << DRM_NODE_RENDER)) &&
                ddev->bustype == DRM_BUS_PCI && ddev->businfo.pci) {
                match = (ddev->businfo.pci->domain == domain &&
                         ddev->businfo.pci->bus == bus &&
                         ddev->businfo.pci->dev == device &&
                         ddev->businfo.pci->func == func);
            }
            drmFreeDevice(&ddev);
        }
        if (match) return cfd;
        close(cfd);
    }
    return -1;
}

static int alloc_mapped_bo(amdgpu_device_handle dev, uint64_t size, uint32_t domain,
                           uint64_t flags, bool mapCpu, CfSdmaBo& out) {
    out = {};
    out.dev = dev;
    out.size = (size + 4095ULL) & ~4095ULL;

    amdgpu_bo_alloc_request req{};
    req.alloc_size = out.size;
    req.phys_alignment = 4096;
    req.preferred_heap = domain;
    req.flags = flags;

    amdgpu_bo_handle bo = nullptr;
    int r = amdgpu_bo_alloc(dev, &req, &bo);
    if (r != 0) return r;
    out.bo = bo;

    amdgpu_va_handle vaH = nullptr;
    uint64_t va = 0;
    r = amdgpu_va_range_alloc(dev, amdgpu_gpu_va_range_general, out.size, 4096, 0, &va, &vaH, 0);
    if (r != 0) {
        amdgpu_bo_free(bo);
        out = {};
        return r;
    }
    out.vaHandle = vaH;
    out.va = va;

    r = amdgpu_bo_va_op(bo, 0, out.size, va, 0, AMDGPU_VA_OP_MAP);
    if (r != 0) {
        amdgpu_va_range_free(vaH);
        amdgpu_bo_free(bo);
        out = {};
        return r;
    }

    if (mapCpu) {
        r = amdgpu_bo_cpu_map(bo, &out.cpuPtr);
        if (r != 0) {
            amdgpu_bo_va_op(bo, 0, out.size, va, 0, AMDGPU_VA_OP_UNMAP);
            amdgpu_va_range_free(vaH);
            amdgpu_bo_free(bo);
            out = {};
            return r;
        }
    }
    return 0;
}

static int import_userptr_bo(amdgpu_device_handle dev, void* hostPtr, uint64_t size, CfSdmaBo& out) {
    out = {};
    out.dev = dev;
    out.size = (size + 4095ULL) & ~4095ULL;

    amdgpu_bo_handle bo = nullptr;
    int r = amdgpu_create_bo_from_user_mem(dev, hostPtr, out.size, &bo);
    if (r != 0) return r;
    out.bo = bo;

    amdgpu_va_handle vaH = nullptr;
    uint64_t va = 0;
    r = amdgpu_va_range_alloc(dev, amdgpu_gpu_va_range_general, out.size, 4096, 0, &va, &vaH, 0);
    if (r != 0) {
        amdgpu_bo_free(bo);
        out = {};
        return r;
    }
    out.vaHandle = vaH;
    out.va = va;

    r = amdgpu_bo_va_op(bo, 0, out.size, va, 0, AMDGPU_VA_OP_MAP);
    if (r != 0) {
        amdgpu_va_range_free(vaH);
        amdgpu_bo_free(bo);
        out = {};
        return r;
    }
    return 0;
}

static void free_mapped_bo(CfSdmaBo& b) {
    if (!b.bo) return;
    auto bo = reinterpret_cast<amdgpu_bo_handle>(b.bo);
    if (b.cpuPtr) {
        amdgpu_bo_cpu_unmap(bo);
        b.cpuPtr = nullptr;
    }
    if (b.vaHandle) {
        amdgpu_bo_va_op(bo, 0, b.size, b.va, 0, AMDGPU_VA_OP_UNMAP);
        amdgpu_va_range_free(reinterpret_cast<amdgpu_va_handle>(b.vaHandle));
        b.vaHandle = nullptr;
    }
    amdgpu_bo_free(bo);
    b = {};
}

// Kernel-verified GFX6 si_dma_emit_copy_buffer + si_dma_ring_pad_ib encoding:
//   dw[0] = DMA_PACKET(DMA_PACKET_COPY=3, sub_cmd=4 [byte-linear], count) = 0x34000000 | count
//   dw[1] = lower_32_bits(dst_va)
//   dw[2] = lower_32_bits(src_va)
//   dw[3] = upper_32_bits(dst_va) & 0xff
//   dw[4] = upper_32_bits(src_va) & 0xff
//   pad with 0xf0000000 (DMA_PACKET_NOP) to 8-dword boundary.
static uint32_t encode_si_dma_linear_copy(uint32_t* ib, uint64_t srcVa, uint64_t dstVa, size_t totalBytes) {
    constexpr size_t kMaxChunk = 0x0ff000; // 1,044,480B (<= 0x0ffff8 hardware max, 4KB-aligned)
    uint32_t dw = 0;
    size_t rem = totalBytes;
    while (rem > 0) {
        uint32_t chunk = (uint32_t)std::min(rem, kMaxChunk);
        ib[dw++] = 0x34000000u | (chunk & 0x000fffffu);
        ib[dw++] = (uint32_t)(dstVa & 0xFFFFFFFFu);
        ib[dw++] = (uint32_t)(srcVa & 0xFFFFFFFFu);
        ib[dw++] = (uint32_t)((dstVa >> 32) & 0xFFu);
        ib[dw++] = (uint32_t)((srcVa >> 32) & 0xFFu);
        srcVa += chunk;
        dstVa += chunk;
        rem -= chunk;
    }
    while ((dw & 7u) != 0) {
        ib[dw++] = 0xf0000000u;
    }
    return dw;
}

static int submit_sdma_raw(amdgpu_device_handle dev, amdgpu_context_handle ctx, uint32_t ring,
                           uint32_t boList, uint64_t ibVa, uint32_t ibDwords,
                           uint32_t waitSyncobj, uint32_t signalSyncobj) {
    drm_amdgpu_cs_chunk chunks[3]{};
    int nChunks = 0;

    drm_amdgpu_cs_chunk_ib ibInfo{};
    ibInfo.va_start = ibVa;
    ibInfo.ib_bytes = ibDwords * 4;
    ibInfo.ip_type = AMDGPU_HW_IP_DMA;
    ibInfo.ip_instance = 0;
    ibInfo.ring = ring;

    chunks[nChunks].chunk_id = AMDGPU_CHUNK_ID_IB;
    chunks[nChunks].length_dw = sizeof(ibInfo) / 4;
    chunks[nChunks].chunk_data = (uintptr_t)&ibInfo;
    nChunks++;

    drm_amdgpu_cs_chunk_sem waitSem{waitSyncobj};
    if (waitSyncobj != 0) {
        chunks[nChunks].chunk_id = AMDGPU_CHUNK_ID_SYNCOBJ_IN;
        chunks[nChunks].length_dw = sizeof(waitSem) / 4;
        chunks[nChunks].chunk_data = (uintptr_t)&waitSem;
        nChunks++;
    }

    drm_amdgpu_cs_chunk_sem sigSem{signalSyncobj};
    if (signalSyncobj != 0) {
        chunks[nChunks].chunk_id = AMDGPU_CHUNK_ID_SYNCOBJ_OUT;
        chunks[nChunks].length_dw = sizeof(sigSem) / 4;
        chunks[nChunks].chunk_data = (uintptr_t)&sigSem;
        nChunks++;
    }

    uint64_t seq = 0;
    return amdgpu_cs_submit_raw2(dev, ctx, boList, nChunks, chunks, &seq);
}

CfSdmaEngine* cf_sdma_create(CfDevice* dev) {
    if (!dev || !dev->hasPeer || dev->mode == CfMode::SINGLE || !dev->physDev) return nullptr;
    if (!cf_get_config().async_sdma) return nullptr;
    if (dev->physDev->props[0].vendorID != 0x1002 || dev->physDev->props[1].vendorID != 0x1002)
        return nullptr;
    if (!dev->radv[0].vkGetMemoryFdPropertiesKHR || !dev->radv[1].vkGetMemoryFdPropertiesKHR)
        return nullptr;

    auto* eng = new CfSdmaEngine();
    uint32_t verMaj = 0, verMin = 0;
    for (int g = 0; g < 2; ++g) {
        eng->drmFd[g] = open_render_node_for_pci(dev->physDev->pciDomain[g], dev->physDev->pciBus[g],
                                                 dev->physDev->pciDevice[g], dev->physDev->pciFunc[g]);
        if (eng->drmFd[g] < 0) {
            CF_LOG("Async SDMA unavailable: failed to open render node for GPU%d (PCI %04x:%02x:%02x.%u)",
                   g, dev->physDev->pciDomain[g], dev->physDev->pciBus[g],
                   dev->physDev->pciDevice[g], dev->physDev->pciFunc[g]);
            cf_sdma_destroy(eng);
            return nullptr;
        }
        uint32_t drmMaj = 0, drmMin = 0;
        if (amdgpu_device_initialize2(eng->drmFd[g], /*deduplicate_device=*/false,
                                      &drmMaj, &drmMin, &eng->dev[g]) != 0) {
            cf_sdma_destroy(eng);
            return nullptr;
        }
        drm_amdgpu_info_hw_ip dmaIp{};
        if (amdgpu_query_hw_ip_info(eng->dev[g], AMDGPU_HW_IP_DMA, 0, &dmaIp) != 0 ||
            dmaIp.available_rings == 0) {
            cf_sdma_destroy(eng);
            return nullptr;
        }
        // Packet encoder above is specifically for GFX6 Southern Islands si_dma (DMA IP v1.x)
        if (dmaIp.hw_ip_version_major != 1) {
            CF_LOG("Async SDMA skipped: GPU%d DMA IP v%u.%u is not GFX6 si_dma v1.x",
                   g, dmaIp.hw_ip_version_major, dmaIp.hw_ip_version_minor);
            cf_sdma_destroy(eng);
            return nullptr;
        }
        verMaj = dmaIp.hw_ip_version_major;
        verMin = dmaIp.hw_ip_version_minor;
        eng->ringsMask[g] = dmaIp.available_rings;
        if (amdgpu_cs_ctx_create(eng->dev[g], &eng->ctx[g]) != 0) {
            cf_sdma_destroy(eng);
            return nullptr;
        }
    }

    CF_INFO("Enabled Dual-GPU Hardware Async SDMA Engine (si_dma v%u.%u, rings=0x%x/0x%x)",
            verMaj, verMin, eng->ringsMask[0], eng->ringsMask[1]);
    return eng;
}

void cf_sdma_destroy(CfSdmaEngine* eng) {
    if (!eng) return;
    for (int g = 0; g < 2; ++g) {
        if (eng->ctx[g]) {
            amdgpu_cs_ctx_free(eng->ctx[g]);
            eng->ctx[g] = nullptr;
        }
        if (eng->dev[g]) {
            amdgpu_device_deinitialize(eng->dev[g]);
            eng->dev[g] = nullptr;
        }
        if (eng->drmFd[g] >= 0) {
            close(eng->drmFd[g]);
            eng->drmFd[g] = -1;
        }
    }
    delete eng;
}

bool cf_sdma_init_slot(CfDevice* dev, CfSwapchainSlot& slot, size_t rawBytes) {
    if (!dev || !dev->sdma || rawBytes == 0) return false;
    auto* eng = dev->sdma;
    auto& ss = slot.sdma;

    size_t alignedBytes = align_page_sdma(std::max<size_t>(rawBytes, 4096));
    void* hostPtr = mmap(nullptr, alignedBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (hostPtr == MAP_FAILED) return false;
    madvise(hostPtr, alignedBytes, MADV_DONTFORK);
    std::memset(hostPtr, 0, alignedBytes);

    slot.xferHostPtr = hostPtr;
    slot.xferHostBytes = alignedBytes;
    slot.xferHostIsMalloc = false;

    auto fail = [&]() -> bool {
        for (int g = 0; g < 2; ++g) {
            if (slot.xferBuf[g]) {
                dev->radv[g].vkDestroyBuffer(dev->real[g], slot.xferBuf[g], nullptr);
                slot.xferBuf[g] = VK_NULL_HANDLE;
            }
            if (slot.xferMem[g]) {
                dev->radv[g].vkFreeMemory(dev->real[g], slot.xferMem[g], nullptr);
                slot.xferMem[g] = VK_NULL_HANDLE;
            }
        }
        cf_sdma_destroy_slot(dev, slot);
        if (slot.xferHostPtr) {
            munmap(slot.xferHostPtr, slot.xferHostBytes);
            slot.xferHostPtr = nullptr;
            slot.xferHostBytes = 0;
        }
        return false;
    };

    for (int g = 0; g < 2; ++g) {
        if (alloc_mapped_bo(eng->dev[g], 8192, AMDGPU_GEM_DOMAIN_GTT,
                            AMDGPU_GEM_CREATE_CPU_GTT_USWC, true, ss.ib[g]) != 0)
            return fail();
        if (alloc_mapped_bo(eng->dev[g], alignedBytes, AMDGPU_GEM_DOMAIN_VRAM,
                            AMDGPU_GEM_CREATE_NO_CPU_ACCESS | AMDGPU_GEM_CREATE_EXPLICIT_SYNC,
                            false, ss.vram[g]) != 0)
            return fail();
        if (import_userptr_bo(eng->dev[g], hostPtr, alignedBytes, ss.uptr[g]) != 0)
            return fail();

        drm_amdgpu_bo_list_entry entries[3]{};
        amdgpu_bo_handle bos[3] = {
            reinterpret_cast<amdgpu_bo_handle>(ss.ib[g].bo),
            reinterpret_cast<amdgpu_bo_handle>(ss.vram[g].bo),
            reinterpret_cast<amdgpu_bo_handle>(ss.uptr[g].bo),
        };
        for (int i = 0; i < 3; ++i) {
            uint32_t kms = 0;
            if (amdgpu_bo_export(bos[i], amdgpu_bo_handle_type_kms, &kms) != 0)
                return fail();
            entries[i].bo_handle = kms;
            entries[i].bo_priority = 0;
        }
        if (amdgpu_bo_list_create_raw(eng->dev[g], 3, entries, &ss.boList[g]) != 0)
            return fail();
        if (amdgpu_cs_create_syncobj(eng->dev[g], &ss.soWait[g]) != 0 ||
            amdgpu_cs_create_syncobj(eng->dev[g], &ss.soDone[g]) != 0)
            return fail();
        for (uint32_t s = 0; s + 1 < CfSdmaSlot::kMaxStages; ++s) {
            if (amdgpu_cs_create_syncobj(eng->dev[g], &ss.soStage[g][s]) != 0)
                return fail();
        }

        // Export same-GPU explicit-sync VRAM bounce BO into RADV dev[g] as slot.xferBuf[g]
        uint32_t dmabufFd = 0;
        if (amdgpu_bo_export(reinterpret_cast<amdgpu_bo_handle>(ss.vram[g].bo),
                             amdgpu_bo_handle_type_dma_buf_fd, &dmabufFd) != 0)
            return fail();

        VkExternalMemoryBufferCreateInfo extB{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
        extB.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &extB};
        bci.size = alignedBytes;
        bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if (dev->radv[g].vkCreateBuffer(dev->real[g], &bci, nullptr, &slot.xferBuf[g]) != VK_SUCCESS) {
            close((int)dmabufFd);
            return fail();
        }
        VkMemoryRequirements mr{};
        dev->radv[g].vkGetBufferMemoryRequirements(dev->real[g], slot.xferBuf[g], &mr);
        VkMemoryFdPropertiesKHR fdp{VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR};
        if (dev->radv[g].vkGetMemoryFdPropertiesKHR(
                dev->real[g], VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, (int)dmabufFd, &fdp) != VK_SUCCESS) {
            close((int)dmabufFd);
            return fail();
        }
        uint32_t mt = cf_find_mem_type(dev->physDev->memProps[g], mr.memoryTypeBits & fdp.memoryTypeBits,
                                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mt == UINT32_MAX)
            mt = cf_find_mem_type(dev->physDev->memProps[g], mr.memoryTypeBits & fdp.memoryTypeBits, 0);
        if (mt == UINT32_MAX) {
            close((int)dmabufFd);
            return fail();
        }

        VkImportMemoryFdInfoKHR imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR};
        imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        imp.fd = (int)dmabufFd;
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &imp};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = mt;
        // On VK_SUCCESS, Vulkan takes ownership of dmabufFd; only close on error.
        if (dev->radv[g].vkAllocateMemory(dev->real[g], &mai, nullptr, &slot.xferMem[g]) != VK_SUCCESS) {
            close((int)dmabufFd);
            return fail();
        }
        if (dev->radv[g].vkBindBufferMemory(dev->real[g], slot.xferBuf[g], slot.xferMem[g], 0) != VK_SUCCESS)
            return fail();
    }

    ss.active = true;
    cf_sdma_update_slot_bytes(dev, slot, rawBytes);
    return true;
}

void cf_sdma_update_slot_bytes(CfDevice* dev, CfSwapchainSlot& slot, size_t copyBytes) {
    (void)dev;
    auto& ss = slot.sdma;
    if (!ss.active) return;
    size_t alignedCopy = std::min(slot.xferHostBytes, (std::max<size_t>(copyBytes, 256) + 255u) & ~size_t(255u));
    if (alignedCopy == ss.encodedBytes && ss.stageIbDwords[0][0] > 0 && ss.stageIbDwords[1][0] > 0) return;

    uint32_t stages = (cf_get_config().sdma_pipeline && alignedCopy >= (1u << 20)) ? 2u : 1u;

    size_t rawStageBytes = (stages > 1) ? (((alignedCopy / stages) + 4095u) & ~size_t(4095u)) : alignedCopy;
    if (rawStageBytes == 0 || rawStageBytes >= alignedCopy) {
        stages = 1;
        rawStageBytes = alignedCopy;
    }

    uint32_t curDw[2] = {0, 0};
    size_t byteOff = 0;
    uint32_t actualStages = 0;
    for (uint32_t s = 0; s < stages && byteOff < alignedCopy; ++s) {
        size_t chunk = (s + 1 == stages) ? (alignedCopy - byteOff)
                                         : std::min(rawStageBytes, alignedCopy - byteOff);
        // Align each sub-IB start on a 64-dword (256-byte) boundary (si_dma requires >= 32-byte alignment).
        curDw[1] = (curDw[1] + 63u) & ~63u;
        curDw[0] = (curDw[0] + 63u) & ~63u;
        ss.stageIbByteOff[1][s] = curDw[1] * 4u;
        ss.stageIbByteOff[0][s] = curDw[0] * 4u;
        ss.stageIbDwords[1][s] = encode_si_dma_linear_copy(
            reinterpret_cast<uint32_t*>(ss.ib[1].cpuPtr) + curDw[1],
            ss.vram[1].va + byteOff, ss.uptr[1].va + byteOff, chunk);
        ss.stageIbDwords[0][s] = encode_si_dma_linear_copy(
            reinterpret_cast<uint32_t*>(ss.ib[0].cpuPtr) + curDw[0],
            ss.uptr[0].va + byteOff, ss.vram[0].va + byteOff, chunk);
        curDw[1] += ss.stageIbDwords[1][s];
        curDw[0] += ss.stageIbDwords[0][s];
        byteOff += chunk;
        actualStages++;
    }
    ss.numStages = std::max(1u, actualStages);
    ss.encodedBytes = alignedCopy;
    flush_wc_writes();
}

VkResult cf_sdma_submit_handoff(CfDevice* dev, CfQueue* q, CfSwapchainSlot& slot) {
    auto* eng = dev->sdma;
    auto& ss = slot.sdma;
    const uint32_t K = std::max(1u, ss.numStages);

    // 1. Export GPU1 GFX detile completion SYNC_FD -> GPU1 SDMA wait syncobj
    VkSemaphoreGetFdInfoKHR gf1{VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR};
    gf1.semaphore = slot.handoffSem1;
    gf1.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
    int fdDetile = -1;
    VkResult r = dev->radv[1].vkGetSemaphoreFdKHR(dev->real[1], &gf1, &fdDetile);
    if (r != VK_SUCCESS) return cf_device_lost(dev, "export sdma detile semaphore", 1, r);

    uint32_t wait1 = 0;
    if (fdDetile >= 0) {
        int ir = amdgpu_cs_syncobj_import_sync_file(eng->dev[1], ss.soWait[1], fdDetile);
        close(fdDetile);
        if (ir != 0) return cf_device_lost(dev, "import sdma1 sync_file", 1, VK_ERROR_DEVICE_LOST);
        wait1 = ss.soWait[1];
    }

    // 2. Submit all K pipelined stages to GPU1 SDMA ring 0 (VRAM bounce -> shared host userptr).
    //    Stage 0 waits on GPU1 GFX detile; stages 1..K-1 execute strictly FIFO on the same ring/entity.
    for (uint32_t s = 0; s < K; ++s) {
        const bool isFinal = (s + 1 == K);
        uint32_t sig1 = isFinal ? ss.soDone[1] : ss.soStage[1][s];
        amdgpu_cs_syncobj_reset(eng->dev[1], &sig1, 1);
        if (submit_sdma_raw(eng->dev[1], eng->ctx[1], 0, ss.boList[1],
                            ss.ib[1].va + ss.stageIbByteOff[1][s], ss.stageIbDwords[1][s],
                            (s == 0) ? wait1 : 0u, sig1) != 0) {
            return cf_device_lost(dev, "submit gpu1 sdma", 1, VK_ERROR_DEVICE_LOST);
        }
    }
    ss.everSubmitted = true;

    // 3. Full-duplex PCIe Gen3 x16 pipeline: as each GPU1 stage s finishes writing to host RAM,
    //    GPU0 SDMA ring 0 immediately begins reading stage s into GPU0 VRAM in parallel with GPU1 stage s+1!
    amdgpu_cs_syncobj_reset(eng->dev[0], &ss.soDone[0], 1);
    for (uint32_t s = 0; s < K; ++s) {
        const bool isFinal = (s + 1 == K);
        uint32_t srcSig1 = isFinal ? ss.soDone[1] : ss.soStage[1][s];
        uint32_t dstWait0 = isFinal ? ss.soWait[0] : ss.soStage[0][s];

        int fdStage = -1;
        if (amdgpu_cs_syncobj_export_sync_file(eng->dev[1], srcSig1, &fdStage) != 0)
            return cf_device_lost(dev, "export sdma1 sync_file", 1, VK_ERROR_DEVICE_LOST);

        uint32_t wait0 = 0;
        if (fdStage >= 0) {
            int ir = amdgpu_cs_syncobj_import_sync_file(eng->dev[0], dstWait0, fdStage);
            close(fdStage);
            if (ir != 0) return cf_device_lost(dev, "import sdma0 sync_file", 0, VK_ERROR_DEVICE_LOST);
            wait0 = dstWait0;
        }

        if (submit_sdma_raw(eng->dev[0], eng->ctx[0], 0, ss.boList[0],
                            ss.ib[0].va + ss.stageIbByteOff[0][s], ss.stageIbDwords[0][s],
                            wait0, isFinal ? ss.soDone[0] : 0u) != 0) {
            return cf_device_lost(dev, "submit gpu0 sdma", 0, VK_ERROR_DEVICE_LOST);
        }
    }

    // 5. Export GPU0 SDMA completion SYNC_FD -> import into RADV GPU0 slot.handoffSem0
    int fdSdma0 = -1;
    if (amdgpu_cs_syncobj_export_sync_file(eng->dev[0], ss.soDone[0], &fdSdma0) != 0)
        return cf_device_lost(dev, "export sdma0 sync_file", 0, VK_ERROR_DEVICE_LOST);

    VkImportSemaphoreFdInfoKHR imp0{VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR};
    imp0.semaphore = slot.handoffSem0;
    imp0.flags = VK_SEMAPHORE_IMPORT_TEMPORARY_BIT;
    imp0.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
    imp0.fd = fdSdma0;
    r = dev->radv[0].vkImportSemaphoreFdKHR(dev->real[0], &imp0);
    if (r != VK_SUCCESS) {
        if (fdSdma0 >= 0) close(fdSdma0);
        uint32_t first = 0;
        amdgpu_cs_syncobj_wait(eng->dev[0], &ss.soDone[0], 1, INT64_MAX, 0, &first);
        (void)q;
        VkImportSemaphoreFdInfoKHR retry{VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR};
        retry.semaphore = slot.handoffSem0;
        retry.flags = VK_SEMAPHORE_IMPORT_TEMPORARY_BIT;
        retry.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
        retry.fd = -1;
        r = dev->radv[0].vkImportSemaphoreFdKHR(dev->real[0], &retry);
        if (r != VK_SUCCESS)
            return cf_device_lost(dev, "import sdma0 semaphore fallback", 0, r);
    }
    return VK_SUCCESS;
}

bool cf_sdma_is_handoff_ready(CfDevice* dev, const CfSwapchainSlot& slot) {
    auto* eng = dev ? dev->sdma : nullptr;
    const auto& ss = slot.sdma;
    if (!eng || !ss.active || !ss.everSubmitted || !ss.soDone[0]) return true;
    uint32_t first = 0;
    return amdgpu_cs_syncobj_wait(eng->dev[0], const_cast<uint32_t*>(&ss.soDone[0]),
                                  1, /*timeout_nsec=*/0, 0, &first) == 0;
}

void cf_sdma_destroy_slot(CfDevice* dev, CfSwapchainSlot& slot) {
    auto* eng = dev ? dev->sdma : nullptr;
    auto& ss = slot.sdma;
    if (eng && ss.everSubmitted) {
        uint32_t first = 0;
        if (ss.soDone[1]) amdgpu_cs_syncobj_wait(eng->dev[1], &ss.soDone[1], 1, INT64_MAX, 0, &first);
        if (ss.soDone[0]) amdgpu_cs_syncobj_wait(eng->dev[0], &ss.soDone[0], 1, INT64_MAX, 0, &first);
        ss.everSubmitted = false;
    }
    for (int g = 0; g < 2; ++g) {
        if (eng && eng->dev[g]) {
            for (uint32_t s = 0; s + 1 < CfSdmaSlot::kMaxStages; ++s) {
                if (ss.soStage[g][s]) {
                    amdgpu_cs_destroy_syncobj(eng->dev[g], ss.soStage[g][s]);
                    ss.soStage[g][s] = 0;
                }
            }
            if (ss.soWait[g]) { amdgpu_cs_destroy_syncobj(eng->dev[g], ss.soWait[g]); ss.soWait[g] = 0; }
            if (ss.soDone[g]) { amdgpu_cs_destroy_syncobj(eng->dev[g], ss.soDone[g]); ss.soDone[g] = 0; }
            if (ss.boList[g]) { amdgpu_bo_list_destroy_raw(eng->dev[g], ss.boList[g]); ss.boList[g] = 0; }
        }
        free_mapped_bo(ss.ib[g]);
        free_mapped_bo(ss.vram[g]);
        free_mapped_bo(ss.uptr[g]);
    }
    ss = {};
}

#else // !CF_HAVE_AMDGPU_SDMA

CfSdmaEngine* cf_sdma_create(CfDevice*) { return nullptr; }
void cf_sdma_destroy(CfSdmaEngine*) {}
bool cf_sdma_init_slot(CfDevice*, CfSwapchainSlot&, size_t) { return false; }
void cf_sdma_update_slot_bytes(CfDevice*, CfSwapchainSlot&, size_t) {}
VkResult cf_sdma_submit_handoff(CfDevice*, CfQueue*, CfSwapchainSlot&) { return VK_ERROR_FEATURE_NOT_PRESENT; }
bool cf_sdma_is_handoff_ready(CfDevice*, const CfSwapchainSlot&) { return true; }
void cf_sdma_destroy_slot(CfDevice*, CfSwapchainSlot&) {}

#endif
