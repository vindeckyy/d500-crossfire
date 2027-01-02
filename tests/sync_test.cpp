// No GPU or display required. Model a binary semaphore as a single consumable
// signal. In particular, exporting a SYNC_FD consumes the original payload.
#include "cf_internal.h"

#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <unistd.h>

namespace {
int failures = 0;
#define CHECK(condition) do { if (!(condition)) { \
    fprintf(stderr, "%s:%d: %s\n", __func__, __LINE__, #condition); \
    ++failures; \
} } while (0)

#define ICD(name) reinterpret_cast<PFN_##name>(cf_lookup_device_proc(#name))

struct Signal {
    bool ready = false;
    VkSemaphore handle() { return reinterpret_cast<VkSemaphore>(this); }
    static Signal& from(VkSemaphore s) { return *reinterpret_cast<Signal*>(s); }
    void consume() { CHECK(ready); ready = false; }
    void signal() { CHECK(!ready); ready = true; }
};

struct Binary {
    CfSemaphore sem;
    Signal signals[2];

    Binary() {
        for (int g = 0; g != 2; ++g) sem.real[g] = signals[g].handle();
    }
    VkSemaphore handle() { return reinterpret_cast<VkSemaphore>(&sem); }
    void checkConsumed() {
        CHECK(!signals[0].ready && !signals[1].ready);
        CHECK(sem.ownerGpu == -2);
    }
};

struct Fence {
    CfFence fence;
    bool ready[2]{};
    Fence() {
        fence.ownerGpu = -1;
        for (int g = 0; g != 2; ++g) fence.real[g] = reinterpret_cast<VkFence>(&ready[g]);
    }
    VkFence handle() { return reinterpret_cast<VkFence>(&fence); }
    static bool& value(VkFence f) { return *reinterpret_cast<bool*>(f); }
};

struct Gpu {
    VkResult submitResult = VK_SUCCESS;
    VkResult idleResult = VK_SUCCESS;
    uint32_t submissions = 0;
    uint32_t waits = 0;
    uint32_t releasedSwapchains = 0;
    VkCommandBuffer executed = VK_NULL_HANDLE;
    static Gpu& from(VkQueue q) { return *reinterpret_cast<Gpu*>(q); }
};

VkResult submit(VkQueue queue, uint32_t n, const VkSubmitInfo* submits, VkFence fence) {
    auto& gpu = Gpu::from(queue);
    ++gpu.submissions;
    if (gpu.submitResult != VK_SUCCESS) return gpu.submitResult;
    for (uint32_t i = 0; i < n; ++i) {
        auto& s = submits[i];
        if (s.commandBufferCount) gpu.executed = s.pCommandBuffers[0];
        for (uint32_t j = 0; j < s.waitSemaphoreCount; ++j) {
            Signal::from(s.pWaitSemaphores[j]).consume();
            ++gpu.waits;
        }
        for (uint32_t j = 0; j < s.signalSemaphoreCount; ++j)
            Signal::from(s.pSignalSemaphores[j]).signal();
    }
    if (fence) Fence::value(fence) = true;
    return VK_SUCCESS;
}

struct Fixture {
    CfDevice dev;
    CfQueue q;
    Gpu gpus[2];
    CfCommandBuffer draw;
    VkDevice device = reinterpret_cast<VkDevice>(&dev);
    VkQueue queue = reinterpret_cast<VkQueue>(&q);
    VkCommandBuffer cb = reinterpret_cast<VkCommandBuffer>(&draw);

    Fixture() {
        dev.hasPeer = true;
        q.dev = &dev;
        draw.dev = &dev;
        draw.hasDrawOrDispatch = true;
        draw.recordedForGpu = 0;
        for (int g = 0; g != 2; ++g) {
            auto& r = dev.radv[g];
            dev.real[g] = reinterpret_cast<VkDevice>(&gpus[g]);
            q.real[g] = reinterpret_cast<VkQueue>(&gpus[g]);
            draw.real[g] = reinterpret_cast<VkCommandBuffer>(&gpus[g]);
            r.vkQueueSubmit = submit;
            r.vkQueueWaitIdle = [](VkQueue q) { return Gpu::from(q).idleResult; };
            r.vkDeviceWaitIdle = [](VkDevice d) { return reinterpret_cast<Gpu*>(d)->idleResult; };
            r.vkCreateSemaphore = [](VkDevice, const VkSemaphoreCreateInfo*, const VkAllocationCallbacks*, VkSemaphore* out) {
                *out = (new Signal)->handle();
                return VK_SUCCESS;
            };
            r.vkDestroySemaphore = [](VkDevice, VkSemaphore s, const VkAllocationCallbacks*) {
                delete &Signal::from(s);
            };
            r.vkCreateFence = [](VkDevice, const VkFenceCreateInfo*, const VkAllocationCallbacks*, VkFence* out) {
                *out = reinterpret_cast<VkFence>(new bool(false));
                return VK_SUCCESS;
            };
            r.vkResetFences = [](VkDevice, uint32_t n, const VkFence* fences) {
                for (uint32_t i = 0; i < n; ++i) Fence::value(fences[i]) = false;
                return VK_SUCCESS;
            };
            r.vkDestroyFence = [](VkDevice, VkFence f, const VkAllocationCallbacks*) {
                delete &Fence::value(f);
            };
            r.vkGetFenceStatus = [](VkDevice, VkFence f) {
                return Fence::value(f) ? VK_SUCCESS : VK_NOT_READY;
            };
            r.vkWaitForFences = [](VkDevice, uint32_t count, const VkFence* fs, VkBool32 all, uint64_t) {
                uint32_t done = 0;
                for (uint32_t i = 0; i < count; ++i) done += Fence::value(fs[i]);
                return (all ? done == count : done > 0) ? VK_SUCCESS : VK_TIMEOUT;
            };
            r.vkGetSemaphoreFdKHR = [](VkDevice, const VkSemaphoreGetFdInfoKHR* info, int* fd) {
                Signal::from(info->semaphore).consume();
                *fd = -1; // A valid SYNC_FD for an already-signaled payload.
                return VK_SUCCESS;
            };
            r.vkImportSemaphoreFdKHR = [](VkDevice, const VkImportSemaphoreFdInfoKHR* info) {
                CHECK(info->fd == -1);
                Signal::from(info->semaphore).signal();
                return VK_SUCCESS;
            };
        }
    }

    ~Fixture() {
        cf_destroy_bridges(&q);
        cf_flush_deferred_destroys(&dev, true);
        cf_destroy_defer_fences(&dev);
    }

    VkSubmitInfo batch(bool broadcast, const VkSemaphore* wait, const VkSemaphore* signal) {
        static const VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        VkSubmitInfo s{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        s.waitSemaphoreCount = wait ? 1 : 0;
        s.pWaitSemaphores = wait;
        s.pWaitDstStageMask = &stage;
        s.signalSemaphoreCount = signal ? 1 : 0;
        s.pSignalSemaphores = signal;
        s.commandBufferCount = broadcast ? 0 : 1;
        s.pCommandBuffers = broadcast ? nullptr : &cb;
        return s;
    }
};

void waitAny() {
    Fixture x;
    Fence a, b;
    VkFence list[] = {a.handle(), b.handle()};
    a.ready[0] = true;
    b.ready[1] = true;
    CHECK(ICD(vkWaitForFences)(x.device, 2, list, VK_FALSE, 0) == VK_TIMEOUT);
    b.ready[0] = true;
    CHECK(ICD(vkWaitForFences)(x.device, 2, list, VK_FALSE, 0) == VK_SUCCESS);
    CHECK(ICD(vkWaitForFences)(x.device, 2, list, VK_TRUE, 0) == VK_TIMEOUT);
}

void singleToBroadcast(bool batched, int gpu) {
    Fixture x;
    x.draw.recordedForGpu = gpu;
    Binary sem;
    VkSemaphore h = sem.handle();
    VkSubmitInfo batches[] = {x.batch(false, nullptr, &h), x.batch(true, &h, nullptr)};
    Fence fence;
    if (batched) {
        CHECK(ICD(vkQueueSubmit)(x.queue, 2, batches, fence.handle()) == VK_SUCCESS);
    } else {
        CHECK(ICD(vkQueueSubmit)(x.queue, 1, batches, nullptr) == VK_SUCCESS);
        CHECK(ICD(vkQueueSubmit)(x.queue, 1, batches + 1, fence.handle()) == VK_SUCCESS);
    }
    sem.checkConsumed();
    CHECK(ICD(vkGetFenceStatus)(x.device, fence.handle()) == VK_SUCCESS);
}

void broadcastToSingle(int gpu, bool mirror) {
    Fixture x;
    x.draw.recordedForGpu = gpu;
    if (mirror) {
        x.draw.hasUploadCommands = true;
        x.draw.uploadCbHasCmds[1-gpu] = true;
        x.draw.uploadCb[1-gpu] = x.draw.real[1-gpu];
    }
    Binary sem;
    VkSemaphore h = sem.handle();
    VkSubmitInfo batches[] = {x.batch(true, nullptr, &h), x.batch(false, &h, nullptr)};
    for (int i = 0; i < 2; ++i) {
        CHECK(ICD(vkQueueSubmit)(x.queue, 2, batches, nullptr) == VK_SUCCESS);
        sem.checkConsumed();
    }
}

void failedSubmit(bool parallel) {
    Fixture x;
    x.q.parallelSubmit = parallel;
    x.gpus[1].submitResult = VK_ERROR_DEVICE_LOST;
    Fence f;
    auto both = x.batch(true, nullptr, nullptr);
    CHECK(ICD(vkQueueSubmit)(x.queue, 1, &both, f.handle()) == VK_ERROR_DEVICE_LOST);
    CHECK(ICD(vkGetFenceStatus)(x.device, f.handle()) == VK_ERROR_DEVICE_LOST);
    CHECK(x.q.completedSerial[1] == 0);
}

void retirementFailure() {
    bool released = false;
    {
        Fixture x;
        x.gpus[1].submitResult = VK_ERROR_DEVICE_LOST;
        cf_defer_destroy(&x.dev, [&] { released = true; }, 128u << 20);
        std::lock_guard lock(x.q.submitMutex);
        cf_seal_and_sweep_deferred(&x.dev, &x.q, false);
        CHECK(!released);
        CHECK(x.dev.lost);
    }
    CHECK(released);
}

void failedReuse() {
    Fixture x;
    x.gpus[1].idleResult = VK_ERROR_DEVICE_LOST;
    x.q.submitSerial[1] = 8;
    Fence f;
    f.fence.lastQueue = &x.q;
    f.fence.signaledSerial[1] = 8;
    f.ready[0] = true;
    VkFence h = f.handle();
    CHECK(ICD(vkResetFences)(x.device, 1, &h) == VK_ERROR_DEVICE_LOST);
    CHECK(f.ready[0]);
    CHECK(x.q.completedSerial[1] == 0);
}

// Secondary buffers can signal an event without a render pass. The parent
// is single-GPU, but a later wait-only buffer can run on both devices.
void secondaryEvent() {
    Fixture x;
    CfCommandPool pool;
    CfCommandBuffer secondary;
    secondary.dev = &x.dev;
    secondary.pool = &pool;
    secondary.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
    VkCommandBuffer h = reinterpret_cast<VkCommandBuffer>(&secondary);
    CfDualHandle event;
    int eventState[2][2]{};
    int calls[2][2]{};
    x.draw.activeRecordGpu = 0;
    x.draw.pool = &pool;
    for (int g = 0; g != 2; ++g) {
        auto& r = x.dev.radv[g];
        secondary.real[g] = reinterpret_cast<VkCommandBuffer>(&eventState[g][0]);
        pool.real[g] = reinterpret_cast<VkCommandPool>(&eventState[g][1]);
        event.real[g] = reinterpret_cast<uint64_t>(&calls[g]);
        r.vkAllocateCommandBuffers = [](VkDevice, const VkCommandBufferAllocateInfo* ai, VkCommandBuffer* out) {
            *out = reinterpret_cast<VkCommandBuffer>(ai->commandPool);
            return VK_SUCCESS;
        };
        r.vkBeginCommandBuffer = [](VkCommandBuffer, const VkCommandBufferBeginInfo*) { return VK_SUCCESS; };
        r.vkEndCommandBuffer = [](VkCommandBuffer) { return VK_SUCCESS; };
        r.vkCmdSetEvent = [](VkCommandBuffer cb, VkEvent, VkPipelineStageFlags) {
            *reinterpret_cast<int*>(cb) = 1;
        };
        r.vkCmdExecuteCommands = [](VkCommandBuffer, uint32_t n, const VkCommandBuffer* bufs) {
            CHECK(n == 1 && *reinterpret_cast<int*>(bufs[0]) == 1);
        };
    }
    ICD(vkCmdSetEvent)(h, reinterpret_cast<VkEvent>(&event), VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
    CHECK(ICD(vkEndCommandBuffer)(h) == VK_SUCCESS);
    ICD(vkCmdExecuteCommands)(x.cb, 1, &h);
    CHECK(ICD(vkEndCommandBuffer)(x.cb) == VK_SUCCESS);
    auto batch = x.batch(false, nullptr, nullptr);
    CHECK(ICD(vkQueueSubmit)(x.queue, 1, &batch, nullptr) == VK_SUCCESS);
    CHECK(x.gpus[1].submissions == 1);
    CHECK(secondary.lastSubmitSerial[0] != 0);
    CHECK(secondary.lastSubmitSerial[1] != 0);
}

void swapchainFailure() {
    Fixture x;
    CfPhysicalDevice pd;
    x.dev.physDev = &pd;
    auto& r = x.dev.radv[0];
    r.vkCreateSwapchainKHR = [](VkDevice dev, const VkSwapchainCreateInfoKHR*, const VkAllocationCallbacks*, VkSwapchainKHR* out) {
        *out = reinterpret_cast<VkSwapchainKHR>(dev);
        return VK_SUCCESS;
    };
    r.vkGetSwapchainImagesKHR = [](VkDevice dev, VkSwapchainKHR, uint32_t* count, VkImage* images) {
        *count = 1;
        if (images) images[0] = reinterpret_cast<VkImage>(dev);
        return VK_SUCCESS;
    };
    r.vkDestroySwapchainKHR = [](VkDevice dev, VkSwapchainKHR, const VkAllocationCallbacks*) {
        ++reinterpret_cast<Gpu*>(dev)->releasedSwapchains;
    };
    x.dev.radv[1].vkCreateImage = [](VkDevice, const VkImageCreateInfo*, const VkAllocationCallbacks*, VkImage*) {
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    };
    VkSwapchainCreateInfoKHR ci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    ci.imageExtent = {1920, 1080};
    ci.imageFormat = VK_FORMAT_B8G8R8A8_UNORM;
    VkSwapchainKHR sc = VK_NULL_HANDLE;
    CHECK(ICD(vkCreateSwapchainKHR)(x.device, &ci, nullptr, &sc) == VK_ERROR_OUT_OF_DEVICE_MEMORY);
    CHECK(!sc);
    CHECK(x.gpus[0].releasedSwapchains == 1);
    CHECK(x.dev.swapchainCount == 0);
}

void deferredPresent() {
    Fixture x;
    CfSwapchain sc;
    sc.slots.resize(1);
    sc.pendingOddQueue = &x.q;
    x.q.pendingPresent = &sc;
    auto& slot = sc.slots[0];
    Signal handoff, done;
    handoff.signal();
    slot.handoffSem0 = handoff.handle();
    slot.copyDoneSem0 = done.handle();
    Fence fence;
    slot.copyDoneFence0 = fence.fence.real[0];
    x.dev.radv[0].vkQueuePresentKHR = [](VkQueue, const VkPresentInfoKHR* pi) {
        CHECK(pi->waitSemaphoreCount == 1);
        Signal::from(pi->pWaitSemaphores[0]).consume();
        return VK_ERROR_OUT_OF_DATE_KHR;
    };
    x.draw.touchesSwapchain = true;
    x.draw.swapchainImageIndex = 0;
    x.draw.targetSwapchain = &sc;
    auto batch = x.batch(false, nullptr, nullptr);
    // vkQueueSubmit must NOT flush pendingPresent mid-frame (prevents X11/Xwayland WSI contention);
    // pendingPresent flushes cleanly at the start of the next vkQueuePresentKHR (or blocking acquire)!
    CHECK(ICD(vkQueueSubmit)(x.queue, 1, &batch, nullptr) == VK_SUCCESS);
    CHECK(x.q.pendingPresent == &sc && sc.pendingOddQueue == &x.q);
    VkSwapchainKHR scH = reinterpret_cast<VkSwapchainKHR>(&sc);
    uint32_t idx = 0;
    VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    pi.swapchainCount = 1;
    pi.pSwapchains = &scH;
    pi.pImageIndices = &idx;
    CHECK(ICD(vkQueuePresentKHR)(x.queue, &pi) == VK_ERROR_OUT_OF_DATE_KHR);
    CHECK(!x.q.pendingPresent && !sc.pendingOddQueue);
    CHECK(!handoff.ready && !done.ready && fence.ready[0]);
    CHECK(sc.pendingResult == VK_SUCCESS);
}

void mixedTransfer(int gpu) {
    Fixture x;
    x.dev.currentAfrGpu = gpu;
    x.draw.recordedForGpu = -1;
    x.draw.hasDrawOrDispatch = false;
    x.draw.hasSharedHostWrite = true;
    x.draw.hasDeviceLocalTransfer = true;
    x.draw.hasUploadCommands = true;
    x.draw.uploadCbHasCmds[1-gpu] = true;
    x.draw.uploadCb[1-gpu] = reinterpret_cast<VkCommandBuffer>(&x.q);
    auto batch = x.batch(false, nullptr, nullptr);
    Fence fence;
    CHECK(ICD(vkQueueSubmit)(x.queue, 1, &batch, fence.handle()) == VK_SUCCESS);
    CHECK(x.gpus[gpu].executed == x.draw.real[gpu]);
    CHECK(x.gpus[1-gpu].executed == x.draw.uploadCb[1-gpu]);
    CHECK(fence.ready[0] && fence.ready[1]);
}

void reuseBridge(int gpu) {
    Fixture x;
    Binary sem;
    VkSemaphore h = sem.handle();
    auto release = x.batch(false, nullptr, &h);
    auto acquire = x.batch(false, &h, nullptr);
    auto cross = [&]() {
        x.draw.recordedForGpu = gpu;
        CHECK(ICD(vkQueueSubmit)(x.queue, 1, &release, nullptr) == VK_SUCCESS);
        x.draw.recordedForGpu = 1-gpu;
        CHECK(ICD(vkQueueSubmit)(x.queue, 1, &acquire, nullptr) == VK_SUCCESS);
        sem.checkConsumed();
    };
    auto& bridges = x.q.bridges[gpu];
    cross();
    CHECK(bridges.size() == 1);
    if (bridges.empty()) return;
    // An earlier import is still in use. The next bridge must not replace it.
    Fence::value(bridges[0].consumed) = false;
    cross();
    CHECK(bridges.size() == 2);
    CHECK(!Fence::value(bridges[0].consumed));
    Fence::value(bridges[0].consumed) = true;
    cross();
    CHECK(bridges.size() == 2);
}

void importFailure() {
    Fixture x;
    Signal from, to;
    int fd = open("/dev/null", O_RDONLY | O_CLOEXEC);
    CHECK(fd >= 0);
    x.dev.radv[0].vkGetSemaphoreFdKHR = [](VkDevice d, const VkSemaphoreGetFdInfoKHR*, int* out) {
        *out = static_cast<int>(reinterpret_cast<Gpu*>(d)->waits);
        return VK_SUCCESS;
    };
    x.gpus[0].waits = fd;
    x.dev.radv[1].vkImportSemaphoreFdKHR = [](VkDevice, const VkImportSemaphoreFdInfoKHR*) {
        return VK_ERROR_INVALID_EXTERNAL_HANDLE;
    };
    CHECK(cf_transfer_signal(&x.dev, &x.q, 0, from.handle(), to.handle()) == VK_ERROR_DEVICE_LOST);
    CHECK(fcntl(fd, F_GETFD) == -1);
    CHECK(x.dev.lost);
}

// A refused import must degrade to a host drain, not latch DEVICE_LOST. Once
// RADV rejects the payload we re-import an already-signalled SYNC_FD (-1),
// which carries the same ordering as the payload we just dropped.
void importFallbackRecovers() {
    Fixture x;
    Signal from, to;
    x.dev.radv[0].vkGetSemaphoreFdKHR = [](VkDevice, const VkSemaphoreGetFdInfoKHR*, int* out) {
        *out = -1;
        return VK_SUCCESS;
    };
    x.dev.radv[1].vkImportSemaphoreFdKHR = [](VkDevice, const VkImportSemaphoreFdInfoKHR* info) {
        static bool rejected = false;
        if (!rejected) { rejected = true; return VK_ERROR_INVALID_EXTERNAL_HANDLE; }
        CHECK(info->fd == -1); // the drained, already-signalled retry
        Signal::from(info->semaphore).signal();
        return VK_SUCCESS;
    };
    CHECK(cf_transfer_signal(&x.dev, &x.q, 0, from.handle(), to.handle()) == VK_SUCCESS);
    CHECK(!x.dev.lost);
}

void wsiAcquires() {
    Fixture x;
    for (int g = 0; g < 2; ++g) {
        Binary sem;
        VkSemaphore h = sem.handle();
        sem.sem.ownerGpu = g;
        sem.sem.isWsiAcquire = g == 0;
        sem.sem.pendingNoWait = g == 1;
        if (!g) sem.signals[0].signal();
        auto both = x.batch(true, &h, nullptr);
        CHECK(ICD(vkQueueSubmit)(x.queue, 1, &both, nullptr) == VK_SUCCESS);
        sem.checkConsumed();
        CHECK(!sem.sem.isWsiAcquire && !sem.sem.pendingNoWait);
    }
    CHECK(x.gpus[0].waits == 1 && x.gpus[1].waits == 0);
}

void uploadAllocationFailure() {
    Fixture x;
    CfCommandPool cp;
    x.draw.pool = &cp;
    x.draw.activeRecordGpu = 0;
    x.dev.radv[0].vkCmdSetEvent = [](VkCommandBuffer, VkEvent, VkPipelineStageFlags) {};
    for (auto& r : x.dev.radv) {
        r.vkEndCommandBuffer = [](VkCommandBuffer) { return VK_SUCCESS; };
        r.vkAllocateCommandBuffers = [](VkDevice, const VkCommandBufferAllocateInfo*, VkCommandBuffer*) {
            return VK_ERROR_OUT_OF_DEVICE_MEMORY;
        };
    }
    CfDualHandle ev;
    ICD(vkCmdSetEvent)(x.cb, reinterpret_cast<VkEvent>(&ev), VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
    CHECK(ICD(vkEndCommandBuffer)(x.cb) == VK_ERROR_OUT_OF_DEVICE_MEMORY);
}

void queryRecording() {
    Fixture x;
    CfQueryPool qp;
    qp.queryCount = 1;
    qp.ownerGpu = std::make_unique<std::atomic<int8_t>[]>(1);
    qp.ownerGpu[0] = 1;
    qp.copyHint = std::make_unique<std::atomic<int8_t>[]>(1);
    x.draw.activeRecordGpu = 0;
    x.draw.uploadCb[1] = x.draw.real[1];
    for (auto& r : x.dev.radv) {
        r.vkBeginCommandBuffer = [](VkCommandBuffer, const VkCommandBufferBeginInfo*) { return VK_SUCCESS; };
        r.vkEndCommandBuffer = [](VkCommandBuffer) { return VK_SUCCESS; };
        r.vkCmdResetQueryPool = [](VkCommandBuffer, VkQueryPool, uint32_t, uint32_t) {};
        r.vkCmdWriteTimestamp = [](VkCommandBuffer, VkPipelineStageFlagBits, VkQueryPool, uint32_t) {};
    }
    auto pool = reinterpret_cast<VkQueryPool>(&qp);
    ICD(vkCmdResetQueryPool)(x.cb, pool, 0, 1);
    ICD(vkCmdWriteTimestamp)(x.cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, pool, 0);
    CHECK(ICD(vkEndCommandBuffer)(x.cb) == VK_SUCCESS);
    CHECK(qp.ownerGpu[0] == 1);
    auto batch = x.batch(false, nullptr, nullptr);
    CHECK(ICD(vkQueueSubmit)(x.queue, 1, &batch, nullptr) == VK_SUCCESS);
    CHECK(qp.ownerGpu[0] == 0);
}

void propagateFailure() {
    Fixture x;
    x.gpus[1].idleResult = VK_ERROR_DEVICE_LOST;
    x.q.submitSerial[1] = 4;
    CHECK(ICD(vkQueueWaitIdle)(x.queue) == VK_ERROR_DEVICE_LOST);
    CHECK(x.q.completedSerial[1].load() == 0);
    CHECK(ICD(vkDeviceWaitIdle)(x.device) == VK_ERROR_DEVICE_LOST);
}

void renderPassSecondaryCompanion() {
    Fixture x;
    CfCommandPool pool;
    CfCommandBuffer sec;
    sec.dev = &x.dev;
    sec.pool = &pool;
    sec.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
    sec.beginFlags = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT | VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VkCommandBuffer secH = reinterpret_cast<VkCommandBuffer>(&sec);

    CfQueryPool qp;
    qp.queryType = VK_QUERY_TYPE_OCCLUSION;
    qp.queryCount = 2;
    qp.ownerGpu = std::make_unique<std::atomic<int8_t>[]>(2);
    qp.copyHint = std::make_unique<std::atomic<int8_t>[]>(2);
    CfDualHandle ev;

    int primaryUpSetEv[2]{}, primaryUpOcc[2]{}, secAllocCount[2]{};
    VkCommandBuffer sentinelUp[2] = {reinterpret_cast<VkCommandBuffer>(&primaryUpSetEv[0]),
                                     reinterpret_cast<VkCommandBuffer>(&primaryUpSetEv[1])};
    x.draw.activeRecordGpu = 0;
    x.draw.recordedForGpu = 0;
    x.draw.pool = &pool;
    x.draw.uploadCb[0] = sentinelUp[0];
    x.draw.uploadCb[1] = sentinelUp[1];

    for (int g = 0; g < 2; ++g) {
        auto& r = x.dev.radv[g];
        r.vkAllocateCommandBuffers = [](VkDevice, const VkCommandBufferAllocateInfo*, VkCommandBuffer* out) {
            *out = nullptr;
            return VK_ERROR_OUT_OF_DEVICE_MEMORY; // Must NEVER allocate a secondary uploadCb!
        };
        (void)secAllocCount;
        r.vkBeginCommandBuffer = [](VkCommandBuffer, const VkCommandBufferBeginInfo*) { return VK_SUCCESS; };
        r.vkEndCommandBuffer = [](VkCommandBuffer) { return VK_SUCCESS; };
        r.vkCmdBeginQuery = [](VkCommandBuffer cb, VkQueryPool, uint32_t, VkQueryControlFlags) {
            if (cb) ++(*reinterpret_cast<int*>(cb));
        };
        r.vkCmdEndQuery = [](VkCommandBuffer, VkQueryPool, uint32_t) {};
        r.vkCmdSetEvent = [](VkCommandBuffer cb, VkEvent, VkPipelineStageFlags) {
            if (cb) *reinterpret_cast<int*>(cb) += 10;
        };
        r.vkCmdExecuteCommands = [](VkCommandBuffer, uint32_t, const VkCommandBuffer*) {};
    }
    (void)primaryUpOcc;

    ICD(vkCmdBeginQuery)(secH, reinterpret_cast<VkQueryPool>(&qp), 0, 0);
    ICD(vkCmdEndQuery)(secH, reinterpret_cast<VkQueryPool>(&qp), 0);
    ICD(vkCmdSetEvent)(secH, reinterpret_cast<VkEvent>(&ev), VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
    CHECK(sec.uploadCb[0] == VK_NULL_HANDLE && sec.uploadCb[1] == VK_NULL_HANDLE);
    CHECK(ICD(vkEndCommandBuffer)(secH) == VK_SUCCESS);

    ICD(vkCmdExecuteCommands)(x.cb, 1, &secH);
    CHECK(ICD(vkEndCommandBuffer)(x.cb) == VK_SUCCESS);
    // Peer GPU1's primary uploadCb[1] must have replayed BOTH dummy BeginQuery (+1) and SetEvent (+10)!
    CHECK(primaryUpSetEv[1] == 11);
    CHECK(primaryUpSetEv[0] == 0);
}

void mipgenUploadMirror() {
    Fixture x;
    CfCommandPool pool;
    x.draw.pool = &pool;
    x.draw.activeRecordGpu = 0;
    x.draw.recordedForGpu = 0;

    static int upCopies[2]{}, upBlits[2]{}, upBarriers[2]{};
    upCopies[0] = upCopies[1] = upBlits[0] = upBlits[1] = upBarriers[0] = upBarriers[1] = 0;
    static VkCommandBuffer upHandle[2];
    upHandle[0] = reinterpret_cast<VkCommandBuffer>(&upCopies[0]);
    upHandle[1] = reinterpret_cast<VkCommandBuffer>(&upCopies[1]);
    x.draw.uploadCb[0] = upHandle[0];
    x.draw.uploadCb[1] = upHandle[1];

    CfBuffer staging;
    CfImage streamedMipTex;
    streamedMipTex.dev = &x.dev;
    streamedMipTex.isRenderTarget = false; // Non-RT texture mipmap blit chain (all barriers mirrored!)
    streamedMipTex.initGpuMask.store(0x3u);

    CfImage pureOffscreenRt;
    pureOffscreenRt.dev = &x.dev;
    pureOffscreenRt.isRenderTarget = true;
    pureOffscreenRt.initGpuMask.store(0x3u);

    for (int g = 0; g < 2; ++g) {
        auto& r = x.dev.radv[g];
        staging.real[g] = reinterpret_cast<VkBuffer>(uintptr_t(g + 1));
        streamedMipTex.real[g] = reinterpret_cast<VkImage>(uintptr_t(g + 10));
        pureOffscreenRt.real[g] = reinterpret_cast<VkImage>(uintptr_t(g + 20));
        r.vkBeginCommandBuffer = [](VkCommandBuffer, const VkCommandBufferBeginInfo*) { return VK_SUCCESS; };
        r.vkEndCommandBuffer = [](VkCommandBuffer) { return VK_SUCCESS; };
        r.vkCmdCopyBufferToImage = [](VkCommandBuffer cb, VkBuffer, VkImage, VkImageLayout, uint32_t, const VkBufferImageCopy*) {
            if (cb == upHandle[1]) ++upCopies[1];
        };
        r.vkCmdBlitImage = [](VkCommandBuffer cb, VkImage, VkImageLayout, VkImage, VkImageLayout, uint32_t, const VkImageBlit*, VkFilter) {
            if (cb == upHandle[1]) ++upBlits[1];
        };
        r.vkCmdPipelineBarrier = [](VkCommandBuffer cb, VkPipelineStageFlags, VkPipelineStageFlags, VkDependencyFlags,
                                    uint32_t, const VkMemoryBarrier*, uint32_t, const VkBufferMemoryBarrier*,
                                    uint32_t imgCnt, const VkImageMemoryBarrier*) {
            if (cb == upHandle[1]) upBarriers[1] += (int)imgCnt;
        };
    }

    VkBufferImageCopy bic{};
    ICD(vkCmdCopyBufferToImage)(x.cb, reinterpret_cast<VkBuffer>(&staging),
                                reinterpret_cast<VkImage>(&streamedMipTex),
                                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);

    VkImageMemoryBarrier barriers[2]{};
    barriers[0].sType = barriers[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barriers[0].image = reinterpret_cast<VkImage>(&streamedMipTex);
    barriers[1].image = reinterpret_cast<VkImage>(&pureOffscreenRt);
    ICD(vkCmdPipelineBarrier)(x.cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                              0, 0, nullptr, 0, nullptr, 2, barriers);

    VkImageBlit blit{};
    ICD(vkCmdBlitImage)(x.cb, reinterpret_cast<VkImage>(&streamedMipTex), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        reinterpret_cast<VkImage>(&streamedMipTex), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        1, &blit, VK_FILTER_LINEAR);
    // Pure RT-to-RT post-process blit must NOT be mirrored to uploadCb[1]!
    ICD(vkCmdBlitImage)(x.cb, reinterpret_cast<VkImage>(&pureOffscreenRt), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        reinterpret_cast<VkImage>(&pureOffscreenRt), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        1, &blit, VK_FILTER_LINEAR);
    CHECK(ICD(vkEndCommandBuffer)(x.cb) == VK_SUCCESS);
    CHECK(upCopies[1] == 1);
    CHECK(upBarriers[1] == 1); // streamedMipTex barrier mirrored; pureOffscreenRt barrier filtered out!
    CHECK(upBlits[1] == 1);    // mipgen blit mirrored; pureOffscreenRt blit filtered out!
}

void eventHostStatus() {
    Fixture x;
    CfDualHandle ev;
    static VkResult st[2] = {VK_EVENT_SET, VK_EVENT_RESET};
    ev.real[0] = reinterpret_cast<uint64_t>(&st[0]);
    ev.real[1] = reinterpret_cast<uint64_t>(&st[1]);
    for (int g = 0; g < 2; ++g) {
        x.dev.radv[g].vkGetEventStatus = [](VkDevice, VkEvent e) {
            return *reinterpret_cast<VkResult*>(e);
        };
    }
    st[0] = VK_EVENT_SET; st[1] = VK_EVENT_RESET;
    CHECK(ICD(vkGetEventStatus)(x.device, reinterpret_cast<VkEvent>(&ev)) == VK_EVENT_RESET);
    st[1] = VK_EVENT_SET;
    CHECK(ICD(vkGetEventStatus)(x.device, reinterpret_cast<VkEvent>(&ev)) == VK_EVENT_SET);
}

void sfrScissorCulling() {
    Fixture x;
    x.dev.mode = CfMode::SFR;
    x.dev.sfrScissorCull = true;
    x.draw.activeRecordGpu = -1;
    x.draw.recordedForGpu = -1;

    CfSwapchain sc;
    sc.extent = {1920, 1080};
    sc.sfrSplitY = 540;
    sc.slots.resize(1);
    sc.slots[0].frameSplitY = 540;

    CfRenderPass rp;
    CfFramebuffer fb;
    fb.width = 1920;
    fb.height = 1080;
    fb.isSwapchain = true;
    fb.swapchain = &sc;
    fb.swapchainImageIndex = 0;

    CfPipeline cullablePipe;
    cullablePipe.isGraphics = true;
    cullablePipe.canCullEmptySfrScissor = true;

    CfPipeline nonCullPipe;
    nonCullPipe.isGraphics = true;
    nonCullPipe.canCullEmptySfrScissor = false;

    static int draws[2]{}, scissors[2]{};
    static VkRect2D lastScissor[2]{};
    draws[0] = draws[1] = scissors[0] = scissors[1] = 0;
    for (int g = 0; g < 2; ++g) {
        auto& r = x.dev.radv[g];
        x.draw.real[g] = reinterpret_cast<VkCommandBuffer>(uintptr_t(g + 1));
        rp.real[g] = reinterpret_cast<VkRenderPass>(uintptr_t(g + 1));
        fb.real[g] = reinterpret_cast<VkFramebuffer>(uintptr_t(g + 1));
        cullablePipe.real[g] = reinterpret_cast<VkPipeline>(uintptr_t(g + 10));
        nonCullPipe.real[g] = reinterpret_cast<VkPipeline>(uintptr_t(g + 20));
        r.vkCmdBeginRenderPass = [](VkCommandBuffer, const VkRenderPassBeginInfo*, VkSubpassContents) {};
        r.vkCmdEndRenderPass = [](VkCommandBuffer) {};
        r.vkCmdBindPipeline = [](VkCommandBuffer, VkPipelineBindPoint, VkPipeline) {};
        r.vkCmdSetScissor = [](VkCommandBuffer cb, uint32_t, uint32_t, const VkRect2D* pRects) {
            int gIdx = (int)(reinterpret_cast<uintptr_t>(cb) - 1);
            ++scissors[gIdx];
            lastScissor[gIdx] = pRects[0];
        };
        r.vkCmdDraw = [](VkCommandBuffer cb, uint32_t, uint32_t, uint32_t, uint32_t) {
            int gIdx = (int)(reinterpret_cast<uintptr_t>(cb) - 1);
            ++draws[gIdx];
        };
    }

    VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    rpbi.renderPass = reinterpret_cast<VkRenderPass>(&rp);
    rpbi.framebuffer = reinterpret_cast<VkFramebuffer>(&fb);
    rpbi.renderArea = {{0, 0}, {1920, 1080}};
    ICD(vkCmdBeginRenderPass)(x.cb, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
    ICD(vkCmdBindPipeline)(x.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, reinterpret_cast<VkPipeline>(&cullablePipe));

    // 1. Top-half draw (y=10..50 < 540): executes ONLY on GPU0!
    VkRect2D topRect{{0, 10}, {100, 40}};
    ICD(vkCmdSetScissor)(x.cb, 0, 1, &topRect);
    ICD(vkCmdDraw)(x.cb, 3, 1, 0, 0);
    CHECK(draws[0] == 1 && draws[1] == 0);
    CHECK(scissors[0] == 1 && scissors[1] == 0);

    // 2. Bottom-half draw (y=600..700 >= 540): executes ONLY on GPU1!
    VkRect2D botRect{{0, 600}, {100, 100}};
    ICD(vkCmdSetScissor)(x.cb, 0, 1, &botRect);
    ICD(vkCmdDraw)(x.cb, 3, 1, 0, 0);
    CHECK(draws[0] == 1 && draws[1] == 1);
    CHECK(scissors[0] == 1 && scissors[1] == 1);

    // 3. Binding a non-cullable pipeline (e.g. pre-raster storage write) while GPU0's empty scissor
    //    is deferred must lazily flush GPU0's 0-height scissor BEFORE executing the unculled draw!
    ICD(vkCmdBindPipeline)(x.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, reinterpret_cast<VkPipeline>(&nonCullPipe));
    ICD(vkCmdDraw)(x.cb, 3, 1, 0, 0);
    CHECK(draws[0] == 2 && draws[1] == 2);
    CHECK(scissors[0] == 2 && lastScissor[0].extent.height == 0);

    ICD(vkCmdEndRenderPass)(x.cb);
}

void vramPoolRecycle() {
    Fixture x;
    CfPhysicalDevice pd{};
    pd.memProps[0].memoryTypeCount = 1;
    pd.memProps[0].memoryTypes[0].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    pd.memProps[1] = pd.memProps[0];
    x.dev.physDev = &pd;
    x.dev.mode = CfMode::AFR;

    static int nativeAllocs[2]{}, nativeFrees[2]{};
    nativeAllocs[0] = nativeAllocs[1] = nativeFrees[0] = nativeFrees[1] = 0;
    for (int g = 0; g < 2; ++g) {
        x.dev.radv[g].vkAllocateMemory = [](VkDevice d, const VkMemoryAllocateInfo*, const VkAllocationCallbacks*, VkDeviceMemory* out) {
            int gIdx = (d == reinterpret_cast<VkDevice>(uintptr_t(1))) ? 0 : 1;
            (void)gIdx;
            static uintptr_t nextId = 0x1000;
            *out = reinterpret_cast<VkDeviceMemory>(nextId++);
            ++nativeAllocs[0];
            return VK_SUCCESS;
        };
        x.dev.radv[g].vkFreeMemory = [](VkDevice, VkDeviceMemory, const VkAllocationCallbacks*) {
            ++nativeFrees[0];
        };
    }

    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = 1024 * 1024;
    mai.memoryTypeIndex = 0;
    VkDeviceMemory m1 = VK_NULL_HANDLE, m2 = VK_NULL_HANDLE;
    CHECK(ICD(vkAllocateMemory)(x.device, &mai, nullptr, &m1) == VK_SUCCESS);
    CHECK(nativeAllocs[0] == 2); // 1 per GPU

    // Free m1 -> deferred -> drain retires it into vramPool without calling native vkFreeMemory!
    ICD(vkFreeMemory)(x.device, m1, nullptr);
    cf_flush_deferred_destroys(&x.dev, true);
    CHECK(nativeFrees[0] == 0);
    CHECK(x.dev.vramPool.size() == 1);

    // Re-allocate same size class -> 0 native allocations (hits vramPool)!
    CHECK(ICD(vkAllocateMemory)(x.device, &mai, nullptr, &m2) == VK_SUCCESS);
    CHECK(nativeAllocs[0] == 2);
    CHECK(x.dev.vramPool.empty());

    ICD(vkFreeMemory)(x.device, m2, nullptr);
    cf_flush_deferred_destroys(&x.dev, true);
    cf_trim_vram_pool(&x.dev, 0);
    CHECK(nativeFrees[0] == 2);
}

// Regression test for Combat Master progressive FPS decay (181 -> 96 FPS):
// When two descriptor sets DS_0 (used on GPU0 in Frame 0) and DS_1 (used on GPU1 in Frame 1)
// share the same VkDescriptorPool, updating DS_0 after Frame 0's fence completes while Frame 1
// is STILL running on GPU1 must NOT call vkQueueWaitIdle on GPU1 — whereas updating the still
// in-flight DS_1 MUST wait on GPU1 before rewriting its descriptor memory!
void sharedDescriptorPoolNoFalseStall() {
    Fixture x;
    x.dev.mode = CfMode::AFR;

    static Gpu* gpu0Ptr = nullptr;
    gpu0Ptr = &x.gpus[0];
    static int waitIdles[2]{}, updates[2]{};
    waitIdles[0] = waitIdles[1] = updates[0] = updates[1] = 0;
    for (int g = 0; g < 2; ++g) {
        x.dev.radv[g].vkQueueWaitIdle = [](VkQueue q) {
            int gIdx = (&Gpu::from(q) == gpu0Ptr) ? 0 : 1;
            ++waitIdles[gIdx];
            return VK_SUCCESS;
        };
        x.dev.radv[g].vkCmdBindDescriptorSets = [](VkCommandBuffer, VkPipelineBindPoint, VkPipelineLayout,
                                                   uint32_t, uint32_t, const VkDescriptorSet*, uint32_t, const uint32_t*) {};
        x.dev.radv[g].vkUpdateDescriptorSets = [](VkDevice, uint32_t, const VkWriteDescriptorSet*,
                                                  uint32_t, const VkCopyDescriptorSet*) {
            ++updates[0];
        };
    }

    CfDescriptorPool pool{};
    pool.real[0] = reinterpret_cast<VkDescriptorPool>(uintptr_t(10));
    pool.real[1] = reinterpret_cast<VkDescriptorPool>(uintptr_t(20));
    CfDescriptorSet ds0{}, ds1{};
    ds0.real[0] = reinterpret_cast<VkDescriptorSet>(uintptr_t(101));
    ds0.real[1] = reinterpret_cast<VkDescriptorSet>(uintptr_t(201));
    ds0.pool = &pool;
    ds1.real[0] = reinterpret_cast<VkDescriptorSet>(uintptr_t(102));
    ds1.real[1] = reinterpret_cast<VkDescriptorSet>(uintptr_t(202));
    ds1.pool = &pool;
    CfPipelineLayout pl{};
    pl.real[0] = reinterpret_cast<VkPipelineLayout>(uintptr_t(301));
    pl.real[1] = reinterpret_cast<VkPipelineLayout>(uintptr_t(302));
    CfBuffer buf{};
    buf.real[0] = reinterpret_cast<VkBuffer>(uintptr_t(401));
    buf.real[1] = reinterpret_cast<VkBuffer>(uintptr_t(402));

    // Frame 0 (Even -> GPU0): binds ds0, submits with fence0
    CfCommandBuffer cb0{};
    cb0.dev = &x.dev;
    cb0.real[0] = x.draw.real[0];
    cb0.real[1] = x.draw.real[1];
    cb0.hasDrawOrDispatch = true;
    cb0.recordedForGpu = 0;
    cb0.activeRecordGpu = 0;
    cb0.recordEpoch = 1;
    VkDescriptorSet hDs0 = reinterpret_cast<VkDescriptorSet>(&ds0);
    ICD(vkCmdBindDescriptorSets)(reinterpret_cast<VkCommandBuffer>(&cb0), VK_PIPELINE_BIND_POINT_GRAPHICS,
                                 reinterpret_cast<VkPipelineLayout>(&pl), 0, 1, &hDs0, 0, nullptr);
    Fence fence0;
    VkCommandBuffer hCb0 = reinterpret_cast<VkCommandBuffer>(&cb0);
    VkSubmitInfo si0{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si0.commandBufferCount = 1;
    si0.pCommandBuffers = &hCb0;
    CHECK(ICD(vkQueueSubmit)(x.queue, 1, &si0, fence0.handle()) == VK_SUCCESS);

    // Frame 1 (Odd -> GPU1): binds ds1 from the SAME pool, submits with fence1 (left in-flight!)
    CfCommandBuffer cb1{};
    cb1.dev = &x.dev;
    cb1.real[0] = x.draw.real[0];
    cb1.real[1] = x.draw.real[1];
    cb1.hasDrawOrDispatch = true;
    cb1.recordedForGpu = 1;
    cb1.activeRecordGpu = 1;
    cb1.recordEpoch = 1;
    VkDescriptorSet hDs1 = reinterpret_cast<VkDescriptorSet>(&ds1);
    ICD(vkCmdBindDescriptorSets)(reinterpret_cast<VkCommandBuffer>(&cb1), VK_PIPELINE_BIND_POINT_GRAPHICS,
                                 reinterpret_cast<VkPipelineLayout>(&pl), 0, 1, &hDs1, 0, nullptr);
    Fence fence1;
    VkCommandBuffer hCb1 = reinterpret_cast<VkCommandBuffer>(&cb1);
    VkSubmitInfo si1{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si1.commandBufferCount = 1;
    si1.pCommandBuffers = &hCb1;
    CHECK(ICD(vkQueueSubmit)(x.queue, 1, &si1, fence1.handle()) == VK_SUCCESS);

    // Frame 0 finishes on GPU0; Frame 1 is STILL in-flight on GPU1!
    VkFence hf0 = fence0.handle();
    CHECK(ICD(vkWaitForFences)(x.device, 1, &hf0, VK_TRUE, UINT64_MAX) == VK_SUCCESS);

    VkDescriptorBufferInfo dbi{reinterpret_cast<VkBuffer>(&buf), 0, 64};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = hDs0;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    write.pBufferInfo = &dbi;

    // Updating ds0 MUST NOT stall GPU1 (0 vkQueueWaitIdle calls)!
    ICD(vkUpdateDescriptorSets)(x.device, 1, &write, 0, nullptr);
    CHECK(waitIdles[0] == 0 && waitIdles[1] == 0);
    CHECK(updates[0] == 2);

    // Updating ds1 (genuinely still in flight on GPU1!) MUST wait on GPU1 (and ONLY GPU1)!
    write.dstSet = hDs1;
    ICD(vkUpdateDescriptorSets)(x.device, 1, &write, 0, nullptr);
    CHECK(waitIdles[0] == 0 && waitIdles[1] == 1);
    CHECK(updates[0] == 4);
}

void poolIdleExpiryTrim() {
    Fixture x;
    CfPhysicalDevice pd{};
    pd.memProps[0].memoryTypeCount = 1;
    pd.memProps[0].memoryTypes[0].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    pd.memProps[1] = pd.memProps[0];
    x.dev.physDev = &pd;
    x.dev.mode = CfMode::AFR;

    static int frees = 0;
    frees = 0;
    for (int g = 0; g < 2; ++g) {
        x.dev.radv[g].vkAllocateMemory = [](VkDevice, const VkMemoryAllocateInfo*, const VkAllocationCallbacks*, VkDeviceMemory* out) {
            static uintptr_t nextId = 0x5000;
            *out = reinterpret_cast<VkDeviceMemory>(nextId++);
            return VK_SUCCESS;
        };
        x.dev.radv[g].vkFreeMemory = [](VkDevice, VkDeviceMemory, const VkAllocationCallbacks*) {
            ++frees;
        };
    }

    x.dev.frameCounter.store(100);
    VkMemoryPriorityAllocateInfoEXT prio{VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT, nullptr, 0.5f};
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &prio};
    mai.allocationSize = 2 * 1024 * 1024;
    mai.memoryTypeIndex = 0;
    VkDeviceMemory m = VK_NULL_HANDLE;
    CHECK(ICD(vkAllocateMemory)(x.device, &mai, nullptr, &m) == VK_SUCCESS);
    ICD(vkFreeMemory)(x.device, m, nullptr);
    cf_flush_deferred_destroys(&x.dev, true);
    CHECK(x.dev.vramPool.size() == 1);

    // 50 frames later: active streaming slab stays warm in vramPool
    x.dev.frameCounter.store(150);
    cf_maintenance_trim_pools(&x.dev, false);
    CHECK(x.dev.vramPool.size() == 1 && frees == 0);

    // 400 frames later (>120 idle frame TTL): dead match slab automatically expires back to RADV!
    x.dev.frameCounter.store(500);
    cf_maintenance_trim_pools(&x.dev, false);
    CHECK(x.dev.vramPool.empty() && frees == 2);
}

void asymmetricGpu0WcGttOverflow() {
    Fixture x;
    CfInstance inst{};
    CfPhysicalDevice pd{};
    pd.inst = &inst;
    pd.hasPeer = true;
    pd.isTahiti = true;
    pd.vramTotalBytes[0] = 3072ull * 1024ull * 1024ull;
    pd.vramTotalBytes[1] = 3072ull * 1024ull * 1024ull;

    // Type 0: DEVICE_LOCAL (heap 0), Type 1: HOST_VISIBLE|COHERENT WC-GTT (heap 1), Type 2: HOST_CACHED GTT
    for (int g = 0; g < 2; ++g) {
        pd.memProps[g].memoryHeapCount = 2;
        pd.memProps[g].memoryHeaps[0] = {2816ull * 1024ull * 1024ull, VK_MEMORY_HEAP_DEVICE_LOCAL_BIT};
        pd.memProps[g].memoryHeaps[1] = {16384ull * 1024ull * 1024ull, 0};
        pd.memProps[g].memoryTypeCount = 3;
        pd.memProps[g].memoryTypes[0] = {VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0};
        pd.memProps[g].memoryTypes[1] = {VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 1};
        pd.memProps[g].memoryTypes[2] = {VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                         VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 1};
    }

    char vram0Path[] = "/tmp/cf_test_vram0_XXXXXX";
    char gtt0Path[]  = "/tmp/cf_test_gtt0_XXXXXX";
    int fdV0 = mkstemp(vram0Path);
    int fdG0 = mkstemp(gtt0Path);
    CHECK(fdV0 >= 0 && fdG0 >= 0);
    if (fdV0 < 0 || fdG0 < 0) return;

    auto write_u64_file = [](int fd, uint64_t val) {
        char buf[32];
        int len = std::snprintf(buf, sizeof(buf), "%llu\n", (unsigned long long)val);
        (void)ftruncate(fd, 0);
        (void)pwrite(fd, buf, (size_t)len, 0);
    };
    // Simulate GPU0 at 2,950 MiB / 3,072 MiB VRAM (only 122 MiB left < 176 MiB reserve) and 200 MiB GTT
    write_u64_file(fdV0, 2950ull * 1024ull * 1024ull);
    write_u64_file(fdG0, 200ull * 1024ull * 1024ull);
    std::snprintf(pd.sysfsVramUsedPath[0], sizeof(pd.sysfsVramUsedPath[0]), "%s", vram0Path);
    std::snprintf(pd.sysfsGttUsedPath[0],  sizeof(pd.sysfsGttUsedPath[0]),  "%s", gtt0Path);

    x.dev.physDev = &pd;
    x.dev.mode = CfMode::AFR;
    pd.activeDevice.store(&x.dev, std::memory_order_release);

    static uint32_t lastChosenType[2] = {UINT32_MAX, UINT32_MAX};
    x.dev.radv[0].vkAllocateMemory = [](VkDevice, const VkMemoryAllocateInfo* ai, const VkAllocationCallbacks*, VkDeviceMemory* out) {
        static uintptr_t nextId = 0x7000;
        lastChosenType[0] = ai->memoryTypeIndex;
        *out = reinterpret_cast<VkDeviceMemory>(nextId++);
        return VK_SUCCESS;
    };
    x.dev.radv[1].vkAllocateMemory = [](VkDevice, const VkMemoryAllocateInfo* ai, const VkAllocationCallbacks*, VkDeviceMemory* out) {
        static uintptr_t nextId = 0x8000;
        lastChosenType[1] = ai->memoryTypeIndex;
        *out = reinterpret_cast<VkDeviceMemory>(nextId++);
        return VK_SUCCESS;
    };
    for (int g = 0; g < 2; ++g) {
        x.dev.radv[g].vkFreeMemory = [](VkDevice, VkDeviceMemory, const VkAllocationCallbacks*) {};
    }

    // 1. Non-RT 4 MiB DEVICE_LOCAL slab -> GPU0 spills to WC-GTT (type 1), GPU1 stays GDDR5 (type 0)!
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = 4ull * 1024ull * 1024ull;
    mai.memoryTypeIndex = 0;
    VkDeviceMemory spilledMem = VK_NULL_HANDLE;
    CHECK(ICD(vkAllocateMemory)(x.device, &mai, nullptr, &spilledMem) == VK_SUCCESS);
    CHECK(lastChosenType[0] == 1 && lastChosenType[1] == 0);
    CHECK(x.dev.gpu0GttSpillBytes.load() == mai.allocationSize);

    // 2. Dedicated RenderTarget image -> stays DEVICE_LOCAL (type 0) on BOTH GPU0 and GPU1!
    CfImage rtImg{};
    rtImg.real[0] = reinterpret_cast<VkImage>(uintptr_t(0x9100));
    rtImg.real[1] = reinterpret_cast<VkImage>(uintptr_t(0x9200));
    rtImg.tiling = VK_IMAGE_TILING_OPTIMAL;
    rtImg.isRenderTarget = true;
    VkMemoryDedicatedAllocateInfo ded{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
    ded.image = reinterpret_cast<VkImage>(&rtImg);
    mai.pNext = &ded;
    VkDeviceMemory rtMem = VK_NULL_HANDLE;
    CHECK(ICD(vkAllocateMemory)(x.device, &mai, nullptr, &rtMem) == VK_SUCCESS);
    CHECK(lastChosenType[0] == 0 && lastChosenType[1] == 0);

    // 3. Freeing spilled slab bypasses vramPool and decrements gpu0GttSpillBytes cleanly to 0!
    ICD(vkFreeMemory)(x.device, spilledMem, nullptr);
    ICD(vkFreeMemory)(x.device, rtMem, nullptr);
    cf_flush_deferred_destroys(&x.dev, true);
    CHECK(x.dev.gpu0GttSpillBytes.load() == 0);
    CHECK(x.dev.vramPool.empty());

    // 4. Verify VK_EXT_memory_budget grants bounded asymmetric allowance when GTT0 is low,
    //    and clamps allowance to 0 when GTT0 hits Tahiti's 800 MiB GART cap!
    static CfPhysicalDevice* s_pdRef = nullptr;
    s_pdRef = &pd;
    inst.radv.vkGetPhysicalDeviceMemoryProperties2 = [](VkPhysicalDevice realPd, VkPhysicalDeviceMemoryProperties2* out) {
        out->memoryProperties = s_pdRef->memProps[0];
        for (auto* c = reinterpret_cast<VkBaseOutStructure*>(out->pNext); c; c = c->pNext) {
            if (c->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT) {
                auto* b = reinterpret_cast<VkPhysicalDeviceMemoryBudgetPropertiesEXT*>(c);
                const bool isGpu0 = (realPd == s_pdRef->real[0]);
                // GPU0 has 1,984 MiB left (desktop tax); GPU1 has 2,800 MiB left
                b->heapBudget[0] = (isGpu0 ? 1984ull : 2800ull) * 1024ull * 1024ull;
                b->heapUsage[0]  = (isGpu0 ? 500ull  : 564ull)  * 1024ull * 1024ull;
                b->heapBudget[1] = 15000ull * 1024ull * 1024ull;
                b->heapUsage[1]  = (isGpu0 ? 264ull  : 200ull)  * 1024ull * 1024ull;
            }
        }
    };
    pd.real[0] = reinterpret_cast<VkPhysicalDevice>(uintptr_t(0xA0));
    pd.real[1] = reinterpret_cast<VkPhysicalDevice>(uintptr_t(0xA1));

    auto getMemProps2 = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties2>(
        cf_lookup_instance_proc("vkGetPhysicalDeviceMemoryProperties2"));
    CHECK(getMemProps2 != nullptr);
    if (!getMemProps2) return;

    VkPhysicalDeviceMemoryBudgetPropertiesEXT bud{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
    VkPhysicalDeviceMemoryProperties2 mp2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, &bud};
    getMemProps2(reinterpret_cast<VkPhysicalDevice>(&pd), &mp2);
    // Tahiti 1 GiB GART clamp: non-DEVICE_LOCAL heap size clamped to 640 MiB, budget to 512 MiB!
    CHECK(mp2.memoryProperties.memoryHeaps[1].size == 640ull * 1024ull * 1024ull);
    // safe0 = 1984 - 64 = 1920 MiB; GTT0 = 200 MiB -> +448 MiB allowance -> 2368 MiB!
    CHECK(bud.heapBudget[0] == (1920ull + 448ull) * 1024ull * 1024ull);
    CHECK(bud.heapUsage[0]  == 564ull * 1024ull * 1024ull);
    CHECK(bud.heapBudget[1] == 512ull * 1024ull * 1024ull);

    // Raise GTT0 to 810 MiB (> 736 MiB cap) -> allowance shrinks to 0 (1920 MiB)!
    write_u64_file(fdG0, 810ull * 1024ull * 1024ull);
    getMemProps2(reinterpret_cast<VkPhysicalDevice>(&pd), &mp2);
    CHECK(bud.heapBudget[0] == 1920ull * 1024ull * 1024ull);

    pd.activeDevice.store(nullptr, std::memory_order_release);
    close(fdV0);
    close(fdG0);
    unlink(vram0Path);
    unlink(gtt0Path);
}

void descSetAssociativeSeenNoThrash() {
    Fixture x;
    x.dev.mode = CfMode::AFR;
    CfPipelineLayout pl{};
    pl.real[0] = reinterpret_cast<VkPipelineLayout>(uintptr_t(0x310));
    pl.real[1] = reinterpret_cast<VkPipelineLayout>(uintptr_t(0x320));
    for (int g = 0; g < 2; ++g) {
        x.dev.radv[g].vkCmdBindDescriptorSets = [](VkCommandBuffer, VkPipelineBindPoint, VkPipelineLayout,
                                                   uint32_t, uint32_t, const VkDescriptorSet*, uint32_t, const uint32_t*) {};
    }

    // Search for two CfDescriptorSet addresses that collide on the exact same 256-set hash index!
    std::vector<CfDescriptorSet> pool(1024);
    auto set_idx = [](const CfDescriptorSet* ds) -> uint32_t {
        uintptr_t v = reinterpret_cast<uintptr_t>(ds);
        return (uint32_t)((v >> 5) ^ (v >> 14) ^ (v >> 23)) & (CfCommandBuffer::kDescSetSeenSets - 1u);
    };
    CfDescriptorSet* dsA = &pool[0];
    CfDescriptorSet* dsB = nullptr;
    for (size_t i = 1; i < pool.size(); ++i) {
        if (set_idx(&pool[i]) == set_idx(dsA)) {
            dsB = &pool[i];
            break;
        }
    }
    CHECK(dsB != nullptr);
    if (!dsB) return;

    CfCommandBuffer cb{};
    cb.dev = &x.dev;
    cb.real[0] = x.draw.real[0];
    cb.real[1] = x.draw.real[1];
    cb.activeRecordGpu = 0;
    cb.recordedForGpu = 0;
    cb.recordEpoch = 1;

    VkDescriptorSet hA = reinterpret_cast<VkDescriptorSet>(dsA);
    VkDescriptorSet hB = reinterpret_cast<VkDescriptorSet>(dsB);
    for (int i = 0; i < 300; ++i) {
        VkDescriptorSet cur = (i & 1) ? hB : hA;
        ICD(vkCmdBindDescriptorSets)(reinterpret_cast<VkCommandBuffer>(&cb), VK_PIPELINE_BIND_POINT_GRAPHICS,
                                     reinterpret_cast<VkPipelineLayout>(&pl), 1, 1, &cur, 0, nullptr);
    }
    // 2-way set-associative filter holds BOTH colliding sets without pushing 300 duplicates!
    CHECK(cb.usedDescSets.size() == 2);
}

void megaArenaSuballocation() {
    Fixture x;
    CfPhysicalDevice pd{};
    pd.hasPeer = true;
    pd.vramTotalBytes[0] = 3072ull * 1024ull * 1024ull;
    pd.vramTotalBytes[1] = 3072ull * 1024ull * 1024ull;
    pd.memProps[0].memoryHeapCount = 2;
    pd.memProps[0].memoryHeaps[0].size = 3072ull * 1024ull * 1024ull;
    pd.memProps[0].memoryHeaps[0].flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT;
    pd.memProps[0].memoryHeaps[1].size = 4096ull * 1024ull * 1024ull;
    pd.memProps[0].memoryHeaps[1].flags = 0;
    pd.memProps[0].memoryTypeCount = 2;
    pd.memProps[0].memoryTypes[0] = {VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0};
    pd.memProps[0].memoryTypes[1] = {
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
            VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
        1};
    pd.memProps[1] = pd.memProps[0];
    x.dev.physDev = &pd;
    x.dev.mode = CfMode::AFR;

    static int nativeVramAllocs[2]{}, nativeUptrAllocs[2]{}, priorityCalls = 0;
    static VkDeviceSize lastBoundOffset[2]{};
    nativeVramAllocs[0] = nativeVramAllocs[1] = nativeUptrAllocs[0] = nativeUptrAllocs[1] = 0;
    priorityCalls = 0;
    lastBoundOffset[0] = lastBoundOffset[1] = 0;

    for (int g = 0; g < 2; ++g) {
        x.dev.real[g] = reinterpret_cast<VkDevice>(uintptr_t(g + 1));
        x.dev.radv[g].vkGetMemoryHostPointerPropertiesEXT =
            [](VkDevice, VkExternalMemoryHandleTypeFlagBits, const void*,
               VkMemoryHostPointerPropertiesEXT* pProps) {
                pProps->memoryTypeBits = (1u << 1);
                return VK_SUCCESS;
            };
        x.dev.radv[g].vkAllocateMemory =
            [](VkDevice d, const VkMemoryAllocateInfo* info, const VkAllocationCallbacks*, VkDeviceMemory* out) {
                int gIdx = (d == reinterpret_cast<VkDevice>(uintptr_t(1))) ? 0 : 1;
                if (info->memoryTypeIndex == 0) ++nativeVramAllocs[gIdx];
                else                            ++nativeUptrAllocs[gIdx];
                static uintptr_t nextH = 0x5000;
                *out = reinterpret_cast<VkDeviceMemory>(nextH++);
                return VK_SUCCESS;
            };
        x.dev.radv[g].vkFreeMemory = [](VkDevice, VkDeviceMemory, const VkAllocationCallbacks*) {};
        x.dev.radv[g].vkBindBufferMemory =
            [](VkDevice d, VkBuffer, VkDeviceMemory, VkDeviceSize off) {
                int gIdx = (d == reinterpret_cast<VkDevice>(uintptr_t(1))) ? 0 : 1;
                lastBoundOffset[gIdx] = off;
                return VK_SUCCESS;
            };
        x.dev.radv[g].vkSetDeviceMemoryPriorityEXT = [](VkDevice, VkDeviceMemory, float) {
            ++priorityCalls;
        };
    }

    // 1. Two 64 KiB HOST_VISIBLE userptr allocations share ONE 32 MiB mega-userptr chunk per GPU
    VkMemoryAllocateInfo uMai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    uMai.allocationSize = 64 * 1024;
    uMai.memoryTypeIndex = 1;
    VkDeviceMemory u0 = VK_NULL_HANDLE, u1 = VK_NULL_HANDLE;
    CHECK(ICD(vkAllocateMemory)(x.device, &uMai, nullptr, &u0) == VK_SUCCESS);
    CHECK(ICD(vkAllocateMemory)(x.device, &uMai, nullptr, &u1) == VK_SUCCESS);
    CHECK(nativeUptrAllocs[0] == 1 && nativeUptrAllocs[1] == 1);

    void *p0 = nullptr, *p1 = nullptr;
    CHECK(ICD(vkMapMemory)(x.device, u0, 0, 64 * 1024, 0, &p0) == VK_SUCCESS);
    CHECK(ICD(vkMapMemory)(x.device, u1, 0, 64 * 1024, 0, &p1) == VK_SUCCESS);
    CHECK(p0 != nullptr && p1 != nullptr);
    CHECK(std::abs(reinterpret_cast<intptr_t>(p1) - reinterpret_cast<intptr_t>(p0)) >= 64 * 1024);
    ICD(vkUnmapMemory)(x.device, u0);
    ICD(vkUnmapMemory)(x.device, u1);

    // 2. Two 64 KiB DEVICE_LOCAL allocations share ONE 64 MiB mega-VRAM chunk per GPU
    VkMemoryAllocateInfo vMai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    vMai.allocationSize = 64 * 1024;
    vMai.memoryTypeIndex = 0;
    VkDeviceMemory v0 = VK_NULL_HANDLE, v1 = VK_NULL_HANDLE;
    CHECK(ICD(vkAllocateMemory)(x.device, &vMai, nullptr, &v0) == VK_SUCCESS);
    CHECK(ICD(vkAllocateMemory)(x.device, &vMai, nullptr, &v1) == VK_SUCCESS);
    CHECK(nativeVramAllocs[0] == 1 && nativeVramAllocs[1] == 1);

    auto* cmV1 = reinterpret_cast<CfDeviceMemory*>(v1);
    CHECK(cmV1->arenaOffset == 64 * 1024);

    // Priority mutations on a sub-allocation must not overwrite the shared 64 MiB chunk's RADV priority!
    ICD(vkSetDeviceMemoryPriorityEXT)(x.device, v1, 0.25f);
    CHECK(priorityCalls == 0);

    // BindBufferMemory forwards arenaOffset + local offset
    CfBuffer buf{};
    buf.real[0] = reinterpret_cast<VkBuffer>(uintptr_t(0x901));
    buf.real[1] = reinterpret_cast<VkBuffer>(uintptr_t(0x902));
    buf.size = 4096;
    CHECK(ICD(vkBindBufferMemory)(x.device, reinterpret_cast<VkBuffer>(&buf), v1, 4096) == VK_SUCCESS);
    CHECK(lastBoundOffset[0] == cmV1->arenaOffset + 4096);
    CHECK(lastBoundOffset[1] == cmV1->arenaOffset + 4096);

    // Freeing v1 and flushing deferred destroys releases its bitmap block for zero-alloc reuse
    ICD(vkFreeMemory)(x.device, v1, nullptr);
    cf_flush_deferred_destroys(&x.dev, true);
    VkDeviceMemory v2 = VK_NULL_HANDLE;
    CHECK(ICD(vkAllocateMemory)(x.device, &vMai, nullptr, &v2) == VK_SUCCESS);
    CHECK(nativeVramAllocs[0] == 1 && nativeVramAllocs[1] == 1);
    CHECK(reinterpret_cast<CfDeviceMemory*>(v2)->arenaOffset == 64 * 1024);

    ICD(vkFreeMemory)(x.device, v0, nullptr);
    ICD(vkFreeMemory)(x.device, v2, nullptr);
    ICD(vkFreeMemory)(x.device, u0, nullptr);
    ICD(vkFreeMemory)(x.device, u1, nullptr);
    cf_flush_deferred_destroys(&x.dev, true);
    cf_destroy_mega_arenas(&x.dev);
}

void predictiveSecondarySingleGpuAndSelfHeal() {
    Fixture x;
    x.dev.mode = CfMode::AFR;
    x.dev.singleGpuRecord = true;
    x.dev.swapchainCount.store(1, std::memory_order_relaxed);
    x.dev.currentAfrGpu.store(0, std::memory_order_relaxed);
    x.dev.presentThreadTid.store(cf_current_tid(), std::memory_order_relaxed);

    static int secBegins[2]{}, secEnds[2]{}, secDraws[2]{}, secVps[2]{}, secVis[2]{}, secBias[2]{}, execCalls[2]{};
    secBegins[0] = secBegins[1] = secEnds[0] = secEnds[1] = 0;
    secDraws[0] = secDraws[1] = secVps[0] = secVps[1] = secVis[0] = secVis[1] = secBias[0] = secBias[1] = 0;
    execCalls[0] = execCalls[1] = 0;

    for (int g = 0; g < 2; ++g) {
        auto& r = x.dev.radv[g];
        r.vkBeginCommandBuffer = [](VkCommandBuffer cb, const VkCommandBufferBeginInfo*) {
            int gIdx = (reinterpret_cast<uintptr_t>(cb) >= 0x200) ? 1 : 0;
            ++secBegins[gIdx];
            return VK_SUCCESS;
        };
        r.vkEndCommandBuffer = [](VkCommandBuffer cb) {
            int gIdx = (reinterpret_cast<uintptr_t>(cb) >= 0x200) ? 1 : 0;
            ++secEnds[gIdx];
            return VK_SUCCESS;
        };
        r.vkResetCommandBuffer = [](VkCommandBuffer, VkCommandBufferResetFlags) { return VK_SUCCESS; };
        r.vkCmdBindPipeline = [](VkCommandBuffer, VkPipelineBindPoint, VkPipeline) {};
        r.vkCmdSetViewport = [](VkCommandBuffer cb, uint32_t, uint32_t, const VkViewport*) {
            int gIdx = (reinterpret_cast<uintptr_t>(cb) >= 0x200) ? 1 : 0;
            ++secVps[gIdx];
        };
        r.vkCmdSetVertexInputEXT = [](VkCommandBuffer cb, uint32_t, const VkVertexInputBindingDescription2EXT*,
                                      uint32_t, const VkVertexInputAttributeDescription2EXT*) {
            int gIdx = (reinterpret_cast<uintptr_t>(cb) >= 0x200) ? 1 : 0;
            ++secVis[gIdx];
        };
        r.vkCmdSetDepthBounds = [](VkCommandBuffer cb, float, float) {
            int gIdx = (reinterpret_cast<uintptr_t>(cb) >= 0x200) ? 1 : 0;
            ++secBias[gIdx];
        };
        r.vkCmdDraw = [](VkCommandBuffer cb, uint32_t, uint32_t, uint32_t, uint32_t) {
            int gIdx = (reinterpret_cast<uintptr_t>(cb) >= 0x200) ? 1 : 0;
            ++secDraws[gIdx];
        };
        r.vkCmdExecuteCommands = [](VkCommandBuffer pcb, uint32_t, const VkCommandBuffer*) {
            int gIdx = (reinterpret_cast<uintptr_t>(pcb) >= 0x200) ? 1 : 0;
            ++execCalls[gIdx];
        };
    }

    CfRenderPass rp{};
    rp.real[0] = reinterpret_cast<VkRenderPass>(uintptr_t(0x11));
    rp.real[1] = reinterpret_cast<VkRenderPass>(uintptr_t(0x12));
    CfFramebuffer fb{};
    fb.real[0] = reinterpret_cast<VkFramebuffer>(uintptr_t(0x21));
    fb.real[1] = reinterpret_cast<VkFramebuffer>(uintptr_t(0x22));
    fb.width = 1920;
    fb.height = 1080;
    CfPipeline pipe{};
    pipe.isGraphics = true;
    pipe.real[0] = reinterpret_cast<VkPipeline>(uintptr_t(0x31));
    pipe.real[1] = reinterpret_cast<VkPipeline>(uintptr_t(0x32));

    CfCommandBuffer sec{};
    sec.dev = &x.dev;
    sec.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
    sec.real[0] = reinterpret_cast<VkCommandBuffer>(uintptr_t(0x101));
    sec.real[1] = reinterpret_cast<VkCommandBuffer>(uintptr_t(0x201));
    VkCommandBuffer secH = reinterpret_cast<VkCommandBuffer>(&sec);

    VkCommandBufferInheritanceInfo inh{VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO};
    inh.renderPass = reinterpret_cast<VkRenderPass>(&rp);
    inh.framebuffer = reinterpret_cast<VkFramebuffer>(&fb);
    VkCommandBufferBeginInfo sbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    sbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT | VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT;
    sbi.pInheritanceInfo = &inh;

    // 1. Predicted GPU0 recording: skips GPU1 completely AND deduplicates repeated Viewport + Dynamic VI!
    CHECK(ICD(vkBeginCommandBuffer)(secH, &sbi) == VK_SUCCESS);
    ICD(vkCmdBindPipeline)(secH, VK_PIPELINE_BIND_POINT_GRAPHICS, reinterpret_cast<VkPipeline>(&pipe));
    VkViewport vp{0.0f, 0.0f, 1920.0f, 1080.0f, 0.0f, 1.0f};
    ICD(vkCmdSetViewport)(secH, 0, 1, &vp);
    ICD(vkCmdSetViewport)(secH, 0, 1, &vp); // redundant -> deduplicated!
    VkVertexInputBindingDescription2EXT vib{VK_STRUCTURE_TYPE_VERTEX_INPUT_BINDING_DESCRIPTION_2_EXT};
    vib.binding = 0; vib.stride = 32; vib.inputRate = VK_VERTEX_INPUT_RATE_VERTEX; vib.divisor = 1;
    VkVertexInputAttributeDescription2EXT via{VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT};
    via.location = 0; via.binding = 0; via.format = VK_FORMAT_R32G32B32_SFLOAT; via.offset = 0;
    ICD(vkCmdSetVertexInputEXT)(secH, 1, &vib, 1, &via);
    ICD(vkCmdSetVertexInputEXT)(secH, 1, &vib, 1, &via); // redundant -> deduplicated!
    ICD(vkCmdDraw)(secH, 6, 1, 0, 0);
    CHECK(ICD(vkEndCommandBuffer)(secH) == VK_SUCCESS);

    CHECK(secBegins[0] == 1 && secBegins[1] == 0);
    CHECK(secVps[0] == 1 && secVps[1] == 0);
    CHECK(secVis[0] == 1 && secVis[1] == 0);
    CHECK(secDraws[0] == 1 && secDraws[1] == 0);
    CHECK(secEnds[0] == 1 && secEnds[1] == 0);

    // 2. Misprediction self-healing: execute secH inside a primary CB locked to GPU1!
    CfCommandBuffer prim1{};
    prim1.dev = &x.dev;
    prim1.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    prim1.real[0] = reinterpret_cast<VkCommandBuffer>(uintptr_t(0x102));
    prim1.real[1] = reinterpret_cast<VkCommandBuffer>(uintptr_t(0x202));
    prim1.activeRecordGpu = 1;
    prim1.recordedForGpu = 1;
    prim1.inRenderPass = true;
    ICD(vkCmdExecuteCommands)(reinterpret_cast<VkCommandBuffer>(&prim1), 1, &secH);

    CHECK(secBegins[1] == 1 && secEnds[1] == 1);
    CHECK(secVps[1] == 1 && secVis[1] == 1 && secDraws[1] == 1);
    CHECK(execCalls[1] == 1 && execCalls[0] == 0);

    // 3. Mid-recording untaped command fallback (vkCmdSetDepthBounds) materializes peer live!
    CHECK(ICD(vkResetCommandBuffer)(secH, 0) == VK_SUCCESS);
    CHECK(ICD(vkBeginCommandBuffer)(secH, &sbi) == VK_SUCCESS);
    ICD(vkCmdBindPipeline)(secH, VK_PIPELINE_BIND_POINT_GRAPHICS, reinterpret_cast<VkPipeline>(&pipe));
    ICD(vkCmdDraw)(secH, 3, 1, 0, 0);
    CHECK(secDraws[0] == 2 && secDraws[1] == 1);
    ICD(vkCmdSetDepthBounds)(secH, 0.0f, 1.0f);
    CHECK(secDraws[1] == 2); // prior taped draw replayed onto GPU1!
    CHECK(secBias[0] == 1 && secBias[1] == 1); // untaped command mirrored to both!
    CHECK(ICD(vkEndCommandBuffer)(secH) == VK_SUCCESS);
}

void asyncQueueWorkerSubmitAndFenceSync() {
    Fixture x;
    x.dev.mode = CfMode::AFR;
    cf_start_queue_async_worker(&x.q);
    CHECK(x.q.asyncWorker.active);

    CfCommandBuffer cbA{}, cbB{};
    cbA.dev = &x.dev; cbB.dev = &x.dev;
    cbA.hasDrawOrDispatch = true; cbB.hasDrawOrDispatch = true;
    cbA.recordedForGpu = 0; cbB.recordedForGpu = 0;
    for (int g = 0; g < 2; ++g) {
        cbA.real[g] = x.draw.real[g];
        cbB.real[g] = x.draw.real[g];
    }
    VkCommandBuffer hA = reinterpret_cast<VkCommandBuffer>(&cbA);
    VkCommandBuffer hB = reinterpret_cast<VkCommandBuffer>(&cbB);

    VkSubmitInfo subs[2]{};
    subs[0] = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
    subs[0].commandBufferCount = 1;
    subs[0].pCommandBuffers = &hA;
    subs[1] = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
    subs[1].commandBufferCount = 1;
    subs[1].pCommandBuffers = &hB;

    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence vf = VK_NULL_HANDLE;
    CHECK(ICD(vkCreateFence)(x.device, &fci, nullptr, &vf) == VK_SUCCESS);

    CHECK(ICD(vkQueueSubmit)(x.queue, 2, subs, vf) == VK_SUCCESS);
    CHECK(ICD(vkWaitForFences)(x.device, 1, &vf, VK_TRUE, UINT64_MAX) == VK_SUCCESS);
    CHECK(ICD(vkGetFenceStatus)(x.device, vf) == VK_SUCCESS);
    // Intra-submit 0-wait coalescing merges subs[0] and subs[1] into ONE native GPU0 vkQueueSubmit!
    CHECK(x.gpus[0].submissions == 1);
    CHECK(x.gpus[1].submissions == 0);

    CHECK(ICD(vkResetFences)(x.device, 1, &vf) == VK_SUCCESS);
    CHECK(ICD(vkGetFenceStatus)(x.device, vf) == VK_NOT_READY);
    CHECK(ICD(vkQueueWaitIdle)(x.queue) == VK_SUCCESS);

    cf_stop_queue_async_worker(&x.q);
    CHECK(!x.q.asyncWorker.active);
    ICD(vkDestroyFence)(x.device, vf, nullptr);
}

void tahitiGartCircuitBreakerAndOptimalImageMask() {
    Fixture x;
    CfPhysicalDevice pd{};
    pd.hasPeer = true;
    pd.isTahiti = true;
    pd.vramTotalBytes[0] = pd.vramTotalBytes[1] = 3072ull * 1024ull * 1024ull;
    pd.memProps[0].memoryHeapCount = 2;
    pd.memProps[0].memoryHeaps[0] = {3072ull * 1024ull * 1024ull, VK_MEMORY_HEAP_DEVICE_LOCAL_BIT};
    pd.memProps[0].memoryHeaps[1] = {16384ull * 1024ull * 1024ull, 0};
    pd.memProps[0].memoryTypeCount = 3;
    pd.memProps[0].memoryTypes[0] = {VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0};
    pd.memProps[0].memoryTypes[1] = {VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0};
    pd.memProps[0].memoryTypes[2] = {VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 1};
    pd.memProps[1] = pd.memProps[0];
    x.dev.physDev = &pd;
    x.dev.mode = CfMode::AFR;

    // 1. OPTIMAL tiled images mask out HOST_VISIBLE types (types 1 & 2), keeping pure DEVICE_LOCAL (type 0)!
    for (int g = 0; g < 2; ++g) {
        x.dev.radv[g].vkGetImageMemoryRequirements = [](VkDevice, VkImage, VkMemoryRequirements* mr) {
            mr->size = 1048576;
            mr->alignment = 4096;
            mr->memoryTypeBits = 0x7u; // types 0, 1, 2
        };
        x.dev.radv[g].vkGetMemoryHostPointerPropertiesEXT =
            [](VkDevice, VkExternalMemoryHandleTypeFlagBits, const void*,
               VkMemoryHostPointerPropertiesEXT* pProps) {
                pProps->memoryTypeBits = (1u << 2);
                return VK_SUCCESS;
            };
    }

    CfImage optImg{};
    optImg.real[0] = reinterpret_cast<VkImage>(uintptr_t(0x11));
    optImg.real[1] = reinterpret_cast<VkImage>(uintptr_t(0x12));
    optImg.tiling = VK_IMAGE_TILING_OPTIMAL;
    VkMemoryRequirements mrOpt{};
    ICD(vkGetImageMemoryRequirements)(x.device, reinterpret_cast<VkImage>(&optImg), &mrOpt);
    CHECK(mrOpt.memoryTypeBits == 0x1u); // strictly pure DEVICE_LOCAL!

    CfImage linImg{};
    linImg.real[0] = optImg.real[0];
    linImg.real[1] = optImg.real[1];
    linImg.tiling = VK_IMAGE_TILING_LINEAR;
    VkMemoryRequirements mrLin{};
    ICD(vkGetImageMemoryRequirements)(x.device, reinterpret_cast<VkImage>(&linImg), &mrLin);
    CHECK(mrLin.memoryTypeBits == 0x7u); // LINEAR staging images keep HOST_VISIBLE!

    // 2. Hard Tahiti 1 GiB GART circuit-breaker rejects HOST_VISIBLE allocations above 768 MiB GPU1 GTT!
    char gtt0Path[] = "/tmp/cf_gtt0_cb_XXXXXX";
    char gtt1Path[] = "/tmp/cf_gtt1_cb_XXXXXX";
    int fd0 = mkstemp(gtt0Path);
    int fd1 = mkstemp(gtt1Path);
    CHECK(fd0 >= 0 && fd1 >= 0);
    if (fd0 >= 0 && fd1 >= 0) {
        auto write_val = [](int fd, uint64_t val) {
            char buf[32];
            int n = std::snprintf(buf, sizeof(buf), "%llu\n", (unsigned long long)val);
            lseek(fd, 0, SEEK_SET);
            (void)ftruncate(fd, 0);
            (void)write(fd, buf, (size_t)n);
        };
        write_val(fd0, 820ull * 1024ull * 1024ull);
        write_val(fd1, 770ull * 1024ull * 1024ull);
        std::snprintf(pd.sysfsGttUsedPath[0], sizeof(pd.sysfsGttUsedPath[0]), "%s", gtt0Path);
        std::snprintf(pd.sysfsGttUsedPath[1], sizeof(pd.sysfsGttUsedPath[1]), "%s", gtt1Path);

        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = 16ull * 1024ull * 1024ull;
        mai.memoryTypeIndex = 2;
        VkDeviceMemory outMem = VK_NULL_HANDLE;
        CHECK(ICD(vkAllocateMemory)(x.device, &mai, nullptr, &outMem) == VK_ERROR_OUT_OF_DEVICE_MEMORY);
        CHECK(outMem == VK_NULL_HANDLE);
    }
    if (fd0 >= 0) { close(fd0); unlink(gtt0Path); }
    if (fd1 >= 0) { close(fd1); unlink(gtt1Path); }
}
}

int main() {
    waitAny();
    for (int g = 0; g != 2; ++g) {
        singleToBroadcast(false, g);
        singleToBroadcast(true, g);
        broadcastToSingle(g, false);
        broadcastToSingle(g, true);
        mixedTransfer(g);
        reuseBridge(g);
    }
    failedSubmit(false);
    failedSubmit(true);
    wsiAcquires();
    uploadAllocationFailure();
    queryRecording();
    importFailure();
    importFallbackRecovers();
    failedReuse();
    secondaryEvent();
    swapchainFailure();
    deferredPresent();
    retirementFailure();
    propagateFailure();
    renderPassSecondaryCompanion();
    mipgenUploadMirror();
    eventHostStatus();
    sfrScissorCulling();
    vramPoolRecycle();
    sharedDescriptorPoolNoFalseStall();
    poolIdleExpiryTrim();
    asymmetricGpu0WcGttOverflow();
    descSetAssociativeSeenNoThrash();
    megaArenaSuballocation();
    predictiveSecondarySingleGpuAndSelfHeal();
    asyncQueueWorkerSubmitAndFenceSync();
    tahitiGartCircuitBreakerAndOptimalImageMask();
    printf("Queue synchronization: %d failed checks\n", failures);
    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
