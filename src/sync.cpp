#include "cf_internal.h"
#include "cf_unwrap_gen.h"
#include <sys/mman.h>
#include <sys/prctl.h>
#include <unistd.h>
#include <algorithm>

void cf_set_low_timerslack_once() {
    thread_local bool tl_set = false;
    if (!tl_set) {
        tl_set = true;
        // Drop Linux default 50,000 ns hrtimer coalescing slack to 1 ns on active render & worker
        // threads (eliminates ~0.33 ms sleep overshoot in game frame limiters & T/2 AFR pacing!).
        (void)prctl(PR_SET_TIMERSLACK, 1UL, 0UL, 0UL, 0UL);
    }
}

void cf_wait_async_ticket(CfQueue* q, uint64_t ticket) {
    if (!q || !q->asyncWorker.active || ticket == 0) return;
    auto& aw = q->asyncWorker;
    if (aw.doneTicket.load(std::memory_order_acquire) >= ticket) return;
    std::unique_lock<std::mutex> lk(aw.mtx);
    if (aw.doneTicket.load(std::memory_order_relaxed) >= ticket) return;
    aw.flushRequested = true;
    aw.waiters++;
    aw.cvWork.notify_one();
    aw.cvDone.wait(lk, [&]() {
        return aw.doneTicket.load(std::memory_order_relaxed) >= ticket || aw.stop;
    });
    aw.waiters--;
}

void cf_drain_async_queue(CfQueue* q, bool flushPendingOdd) {
    if (!q || !q->asyncWorker.active) return;
    auto& aw = q->asyncWorker;
    std::unique_lock<std::mutex> lk(aw.mtx);
    const uint64_t target = aw.submitTicket.load(std::memory_order_relaxed);
    const bool needOdd = flushPendingOdd && aw.hasPendingPresentDeadline;
    if (aw.doneTicket.load(std::memory_order_relaxed) >= target && !needOdd) return;
    aw.flushRequested = true;
    if (flushPendingOdd) aw.flushPendingOddReq = true;
    aw.waiters++;
    aw.cvWork.notify_one();
    aw.cvDone.wait(lk, [&]() {
        const bool ticketsDone = aw.doneTicket.load(std::memory_order_relaxed) >= target;
        const bool oddDone = !flushPendingOdd || (!aw.flushPendingOddReq && !aw.hasPendingPresentDeadline);
        return (ticketsDone && oddDone) || aw.stop;
    });
    aw.waiters--;
}

// =============================================================================
// Events & Fences (Per-GPU Ownership Tracking — Zero Heap Allocations!)
// =============================================================================

VKAPI_ATTR VkResult VKAPI_CALL cf_vkGetEventStatus(VkDevice device, VkEvent event) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    if (dev->lost.load()) return VK_ERROR_DEVICE_LOST;
    VkResult r0 = dev->radv[0].vkGetEventStatus(dev->real[0], cf_unwrap_handle(event, 0));
    if (r0 < 0 || !dev->hasPeer || dev->mode == CfMode::SINGLE) return r0;
    VkResult r1 = dev->radv[1].vkGetEventStatus(dev->real[1], cf_unwrap_handle(event, 1));
    if (r1 < 0) return r1;
    return (r0 == VK_EVENT_SET && r1 == VK_EVENT_SET) ? VK_EVENT_SET : VK_EVENT_RESET;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkCreateFence(
    VkDevice device, const VkFenceCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkFence* pFence) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    auto* f = new CfFence();
    bool signaled = (pCreateInfo->flags & VK_FENCE_CREATE_SIGNALED_BIT) != 0;
    f->ownerGpu = signaled ? -1 : -2;
    f->virtualSignaled = false;
    for (int g = 0; g < 2; ++g) {
        VkResult r = dev->radv[g].vkCreateFence(dev->real[g], pCreateInfo, pAllocator, &f->real[g]);
        if (r != VK_SUCCESS) {
            if (g == 1) dev->radv[0].vkDestroyFence(dev->real[0], f->real[0], pAllocator);
            delete f;
            return r;
        }
    }
    *pFence = reinterpret_cast<VkFence>(f);
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL cf_vkDestroyFence(
    VkDevice device, VkFence fence, const VkAllocationCallbacks* pAllocator) {
    if (!fence) return;
    auto* dev = reinterpret_cast<CfDevice*>(device);
    auto* f = reinterpret_cast<CfFence*>(fence);
    if (dev->mode != CfMode::SINGLE && dev->hasPeer && !pAllocator) {
        cf_defer_destroy(dev, [dev, f]() {
            for (int g = 0; g < 2; ++g)
                if (f->real[g]) dev->radv[g].vkDestroyFence(dev->real[g], f->real[g], nullptr);
            delete f;
        });
        return;
    }
    for (int g = 0; g < 2; ++g) {
        if (f->real[g]) dev->radv[g].vkDestroyFence(dev->real[g], f->real[g], pAllocator);
    }
    delete f;
}

static inline void mark_fence_completed(CfFence* f, int g) {
    CfQueue* q = f->lastQueue.load(std::memory_order_acquire);
    if (!q) return;
    if (g == 0 || g == -1)
        cf_advance_queue_completed_serial(q, 0, f->signaledSerial[0].load(std::memory_order_acquire));
    if (g == 1 || g == -1)
        cf_advance_queue_completed_serial(q, 1, f->signaledSerial[1].load(std::memory_order_acquire));
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkResetFences(
    VkDevice device, uint32_t fenceCount, const VkFence* pFences) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    if (dev->lost.load()) return VK_ERROR_DEVICE_LOST;
    if (fenceCount == 1) {
        auto* f = reinterpret_cast<CfFence*>(pFences[0]);
        cf_wait_obj_async_ticket(f);
        CfQueue* fq = f->lastQueue.load(std::memory_order_acquire);
        if (f->ownerGpu.load(std::memory_order_acquire) != -2) {
            if (!cf_wait_queue_serial_done(dev, fq,
                                           f->signaledSerial[0].load(std::memory_order_acquire),
                                           f->signaledSerial[1].load(std::memory_order_acquire)))
                return VK_ERROR_DEVICE_LOST;
        }
        f->ownerGpu.store(-2, std::memory_order_release);
        f->virtualSignaled.store(false, std::memory_order_release);
        f->signaledSerial[0].store(0, std::memory_order_release);
        f->signaledSerial[1].store(0, std::memory_order_release);
        f->pendingAsyncTicket.store(0, std::memory_order_release);
        VkResult r0 = dev->radv[0].vkResetFences(dev->real[0], 1, &f->real[0]);
        VkResult r1 = (dev->mode == CfMode::SINGLE) ? VK_SUCCESS : dev->radv[1].vkResetFences(dev->real[1], 1, &f->real[1]);
        return (r0 != VK_SUCCESS) ? r0 : r1;
    }

    VkFence f0Stack[16], f1Stack[16];
    CfArena arena;
    VkFence* f0 = (fenceCount <= 16) ? f0Stack : arena.alloc<VkFence>(fenceCount);
    VkFence* f1 = (fenceCount <= 16) ? f1Stack : arena.alloc<VkFence>(fenceCount);
    for (uint32_t i = 0; i < fenceCount; ++i) {
        auto* f = reinterpret_cast<CfFence*>(pFences[i]);
        cf_wait_obj_async_ticket(f);
        CfQueue* fq = f->lastQueue.load(std::memory_order_acquire);
        if (f->ownerGpu.load(std::memory_order_acquire) != -2) {
            if (!cf_wait_queue_serial_done(dev, fq,
                                           f->signaledSerial[0].load(std::memory_order_acquire),
                                           f->signaledSerial[1].load(std::memory_order_acquire)))
                return VK_ERROR_DEVICE_LOST;
        }
        f->ownerGpu.store(-2, std::memory_order_release);
        f->virtualSignaled.store(false, std::memory_order_release);
        f->signaledSerial[0].store(0, std::memory_order_release);
        f->signaledSerial[1].store(0, std::memory_order_release);
        f->pendingAsyncTicket.store(0, std::memory_order_release);
        f0[i] = f->real[0];
        f1[i] = f->real[1];
    }
    VkResult r0 = dev->radv[0].vkResetFences(dev->real[0], fenceCount, f0);
    VkResult r1 = (dev->mode == CfMode::SINGLE) ? VK_SUCCESS : dev->radv[1].vkResetFences(dev->real[1], fenceCount, f1);
    return (r0 != VK_SUCCESS) ? r0 : r1;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkGetFenceStatus(VkDevice device, VkFence fence) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    if (dev->lost.load()) return VK_ERROR_DEVICE_LOST;
    auto* f = reinterpret_cast<CfFence*>(fence);
    const uint64_t asyncTick = f->pendingAsyncTicket.load(std::memory_order_acquire);
    if (asyncTick != 0) {
        CfQueue* aq = f->pendingAsyncQueue.load(std::memory_order_acquire);
        if (aq && aq->asyncWorker.doneTicket.load(std::memory_order_acquire) < asyncTick) {
            aq->asyncWorker.cvWork.notify_one();
            return VK_NOT_READY;
        }
    }
    if (f->virtualSignaled.load()) return VK_SUCCESS;
    const int owner = f->ownerGpu.load();
    if (owner == -2) return VK_NOT_READY;
    for (int g = 0; g < 2; ++g) {
        if (owner != -1 && owner != g) continue;
        VkResult result = dev->radv[g].vkGetFenceStatus(dev->real[g], f->real[g]);
        if (result != VK_SUCCESS) return result;
        mark_fence_completed(f, g);
    }
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkWaitForFences(
    VkDevice device, uint32_t fenceCount, const VkFence* pFences, VkBool32 waitAll, uint64_t timeout) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    if (dev->lost.load()) return VK_ERROR_DEVICE_LOST;
    if (dev->hasPeer && dev->mode != CfMode::SINGLE) cf_set_low_timerslack_once();
    for (uint32_t i = 0; i < fenceCount; ++i) {
        auto* f = reinterpret_cast<CfFence*>(pFences[i]);
        const uint64_t t = f->pendingAsyncTicket.load(std::memory_order_acquire);
        if (t != 0) {
            CfQueue* aq = f->pendingAsyncQueue.load(std::memory_order_acquire);
            if (aq) {
                // Also retire the immediately following Present ticket if already queued!
                const uint64_t subT = aq->asyncWorker.submitTicket.load(std::memory_order_acquire);
                cf_wait_async_ticket(aq, std::min(subT, t + 1));
            }
        }
    }
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    auto remaining = [&]() -> uint64_t {
        if (timeout == UINT64_MAX || !timeout) return timeout;
        const uint64_t elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
        return elapsed < timeout ? timeout - elapsed : 0;
    };

    if (!waitAll && fenceCount > 1) {
        // Wait-any applies to complete virtual fences. A signaled half of
        // fence A and a signaled half of fence B do not satisfy this wait.
        for (;;) {
            for (uint32_t i = 0; i < fenceCount; ++i) {
                VkResult result = cf_vkGetFenceStatus(device, pFences[i]);
                if (result != VK_NOT_READY) return result;
            }
            uint64_t left = remaining();
            if (!left) return VK_TIMEOUT;
            std::this_thread::sleep_for(std::chrono::nanoseconds(std::min<uint64_t>(left, 50000)));
        }
    }

    // Charge all waits, including both halves of an AFR fence, to one timeout.
    for (uint32_t i = 0; i < fenceCount; ++i) {
        auto* f = reinterpret_cast<CfFence*>(pFences[i]);
        if (f->virtualSignaled.load()) continue;
        int owner = f->ownerGpu.load();
        if (owner == -2) owner = 0;
        for (int g = 0; g < 2; ++g) {
            if (owner != -1 && owner != g) continue;
            VkResult result = dev->radv[g].vkWaitForFences(dev->real[g], 1, &f->real[g], VK_TRUE, remaining());
            if (result != VK_SUCCESS) return result;
            mark_fence_completed(f, g);
        }
    }
    return VK_SUCCESS;
}

// =============================================================================
// Semaphores (Exportable SYNC_FD for Zero-Stall Cross-GPU Bridging + Timeline!)
// =============================================================================

VKAPI_ATTR VkResult VKAPI_CALL cf_vkCreateSemaphore(
    VkDevice device, const VkSemaphoreCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkSemaphore* pSemaphore) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    auto* s = new CfSemaphore();

    for (auto* p = reinterpret_cast<const VkBaseInStructure*>(pCreateInfo->pNext); p; p = p->pNext) {
        if (p->sType == VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO) {
            auto* st = reinterpret_cast<const VkSemaphoreTypeCreateInfo*>(p);
            if (st->semaphoreType == VK_SEMAPHORE_TYPE_TIMELINE) {
                s->isTimeline = true;
            }
        }
    }

    for (int g = 0; g < 2; ++g) {
        VkResult r = dev->radv[g].vkCreateSemaphore(dev->real[g], pCreateInfo, pAllocator, &s->real[g]);
        if (r != VK_SUCCESS) {
            if (g == 1) dev->radv[0].vkDestroySemaphore(dev->real[0], s->real[0], pAllocator);
            delete s;
            return r;
        }
    }
    *pSemaphore = reinterpret_cast<VkSemaphore>(s);
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL cf_vkDestroySemaphore(
    VkDevice device, VkSemaphore semaphore, const VkAllocationCallbacks* pAllocator) {
    if (!semaphore) return;
    auto* dev = reinterpret_cast<CfDevice*>(device);
    auto* s = reinterpret_cast<CfSemaphore*>(semaphore);
    if (dev->mode != CfMode::SINGLE && dev->hasPeer && !pAllocator) {
        cf_defer_destroy(dev, [dev, s]() {
            for (int g = 0; g < 2; ++g)
                if (s->real[g]) dev->radv[g].vkDestroySemaphore(dev->real[g], s->real[g], nullptr);
            delete s;
        });
        return;
    }
    for (int g = 0; g < 2; ++g) {
        if (s->real[g]) dev->radv[g].vkDestroySemaphore(dev->real[g], s->real[g], pAllocator);
    }
    delete s;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkGetSemaphoreCounterValue(
    VkDevice device, VkSemaphore semaphore, uint64_t* pValue) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    if (dev->lost.load()) return VK_ERROR_DEVICE_LOST;
    auto* s = reinterpret_cast<CfSemaphore*>(semaphore);
    cf_wait_obj_async_ticket(s);
    VkResult r = dev->radv[0].vkGetSemaphoreCounterValue(dev->real[0], s->real[0], pValue);
    if (r != VK_SUCCESS || !dev->hasPeer || dev->mode == CfMode::SINGLE) return r;
    uint64_t peer = 0;
    r = dev->radv[1].vkGetSemaphoreCounterValue(dev->real[1], s->real[1], &peer);
    if (r == VK_SUCCESS) *pValue = std::min(*pValue, peer);
    return r;
}
VKAPI_ATTR VkResult VKAPI_CALL cf_vkGetSemaphoreCounterValueKHR(VkDevice d, VkSemaphore s, uint64_t* v) {
    return cf_vkGetSemaphoreCounterValue(d, s, v);
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkWaitSemaphores(
    VkDevice device, const VkSemaphoreWaitInfo* pWaitInfo, uint64_t timeout) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    if (dev->lost.load()) return VK_ERROR_DEVICE_LOST;
    const uint32_t count = pWaitInfo->semaphoreCount;
    for (uint32_t i = 0; i < count; ++i)
        cf_wait_obj_async_ticket(reinterpret_cast<CfSemaphore*>(pWaitInfo->pSemaphores[i]));
    const bool dual = dev->hasPeer && dev->mode != CfMode::SINGLE;
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    auto remaining = [&]() -> uint64_t {
        if (timeout == UINT64_MAX || !timeout) return timeout;
        const uint64_t elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
        return elapsed < timeout ? timeout - elapsed : 0;
    };
    if (dual && count > 1 && (pWaitInfo->flags & VK_SEMAPHORE_WAIT_ANY_BIT)) {
        for (;;) {
            for (uint32_t i = 0; i < count; ++i) {
                uint64_t value;
                VkResult r = cf_vkGetSemaphoreCounterValue(device, pWaitInfo->pSemaphores[i], &value);
                if (r != VK_SUCCESS || value >= pWaitInfo->pValues[i]) return r;
            }
            uint64_t left = remaining();
            if (!left) return VK_TIMEOUT;
            std::this_thread::sleep_for(std::chrono::nanoseconds(std::min<uint64_t>(left, 50000)));
        }
    }

    CfArena arena;
    for (int g = 0; g < (dual ? 2 : 1); ++g) {
        VkSemaphoreWaitInfo wi = *pWaitInfo;
        wi.pSemaphores = cf_unwrap_handle_array(arena, pWaitInfo->pSemaphores, count, g);
        VkResult r = dev->radv[g].vkWaitSemaphores(dev->real[g], &wi, remaining());
        if (r != VK_SUCCESS) return r;
    }
    return VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL cf_vkWaitSemaphoresKHR(VkDevice d, const VkSemaphoreWaitInfo* wi, uint64_t t) {
    return cf_vkWaitSemaphores(d, wi, t);
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkSignalSemaphore(VkDevice device, const VkSemaphoreSignalInfo* pSignalInfo) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    auto* s = reinterpret_cast<CfSemaphore*>(pSignalInfo->semaphore);
    if (dev->lost.load()) return VK_ERROR_DEVICE_LOST;
    cf_wait_obj_async_ticket(s);
    const bool dual = dev->hasPeer && dev->mode != CfMode::SINGLE;
    for (int g = 0; g < (dual ? 2 : 1); ++g) {
        VkSemaphoreSignalInfo si = *pSignalInfo;
        si.semaphore = s->real[g];
        VkResult r = dev->radv[g].vkSignalSemaphore(dev->real[g], &si);
        if (r != VK_SUCCESS) return cf_device_lost(dev, "host timeline signal", g, r);
    }
    return VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL cf_vkSignalSemaphoreKHR(VkDevice d, const VkSemaphoreSignalInfo* si) {
    return cf_vkSignalSemaphore(d, si);
}

// =============================================================================
// Cross-GPU SYNC_FD Semaphore Bridge Helper
// =============================================================================

// Exporting SYNC_FD consumes the release payload, including when fd == -1.
// Never export a WSI acquire or import over a semaphore still in use.
VkResult cf_transfer_signal(CfDevice* dev, CfQueue* q, int src, VkSemaphore release, VkSemaphore acquire) {
    int dst = 1 - src;
    VkSemaphoreGetFdInfoKHR gf{VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR};
    gf.semaphore = release;
    gf.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
    int fd = -1;
    VkResult r = dev->radv[src].vkGetSemaphoreFdKHR(dev->real[src], &gf, &fd);
    if (r != VK_SUCCESS) return cf_device_lost(dev, "export semaphore", src, r);

    VkImportSemaphoreFdInfoKHR imp{VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR};
    imp.semaphore = acquire;
    imp.flags = VK_SEMAPHORE_IMPORT_TEMPORARY_BIT;
    imp.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
    imp.fd = fd;
    r = dev->radv[dst].vkImportSemaphoreFdKHR(dev->real[dst], &imp);
    if (r != VK_SUCCESS) {
        if (fd >= 0) close(fd);
        // The payload was refused. Never latch DEVICE_LOST here: that is what
        // turned a recoverable import failure into a permanently frozen frame
        // (and, via the flip that follows, a dead screen with an empty journal).
        // A host-side drain of the source queue guarantees the release has
        // already completed, so an already-signalled SYNC_FD (-1) carries the
        // identical ordering. Costs one stall, keeps the frame correct.
        VkResult idle = dev->radv[src].vkQueueWaitIdle(q->real[src]);
        if (idle != VK_SUCCESS)
            return cf_device_lost(dev, "drain before import fallback", src, idle);
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true))
            CF_INFO("SYNC_FD import rejected on GPU%d (VkResult %d); drained GPU%d instead "
                    "- bridge semaphore was not created importable",
                    dst, static_cast<int>(r), src);
        VkImportSemaphoreFdInfoKHR retry{VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR};
        retry.semaphore = acquire;
        retry.flags = VK_SEMAPHORE_IMPORT_TEMPORARY_BIT;
        retry.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
        retry.fd = -1;
        r = dev->radv[dst].vkImportSemaphoreFdKHR(dev->real[dst], &retry);
        if (r != VK_SUCCESS)
            return cf_device_lost(dev, "import semaphore fallback", dst, r);
    }
    return VK_SUCCESS;
}

void cf_destroy_bridges(CfQueue* q) {
    auto* dev = q->dev;
    for (int src = 0; src < 2; ++src) {
        int dst = 1 - src;
        for (auto& b : q->bridges[src]) {
            if (b.release) dev->radv[src].vkDestroySemaphore(dev->real[src], b.release, nullptr);
            if (b.acquire) dev->radv[dst].vkDestroySemaphore(dev->real[dst], b.acquire, nullptr);
            if (b.consumed) dev->radv[dst].vkDestroyFence(dev->real[dst], b.consumed, nullptr);
        }
        q->bridges[src].clear();
    }
}

// An ALL_COMMANDS wait also orders subsequent batches on that queue. Consume
// the application's signal once on its original queue, then relay the dependency
// through a private semaphore. Both queues can continue without a host GPU wait.
static VkResult bridge_wait(CfQueue* q, int src, VkSemaphore signal) {
    auto* dev = q->dev;
    int dst = 1 - src;
    auto& pool = q->bridges[src];
    CfQueue::Bridge* bridge = nullptr;
    for (auto& b : pool) {
        VkResult r = dev->radv[dst].vkGetFenceStatus(dev->real[dst], b.consumed);
        if (r == VK_NOT_READY) continue;
        if (r != VK_SUCCESS) return cf_device_lost(dev, "check bridge fence", dst, r);
        r = dev->radv[dst].vkResetFences(dev->real[dst], 1, &b.consumed);
        if (r != VK_SUCCESS) return cf_device_lost(dev, "reset bridge fence", dst, r);
        bridge = &b;
        break;
    }
    if (!bridge) {
        bridge = &pool.emplace_back();
        // BOTH ends of the SYNC_FD bridge need VkExternalSemaphoreCreateInfo.
        // The export side obviously does, but the import target needs it too:
        // per spec, vkImportSemaphoreFdKHR returns
        // VK_ERROR_INVALID_EXTERNAL_HANDLE (-1000072003) if the semaphore was
        // not created with a matching handleType. Historically this cleared
        // pNext for the acquire semaphore, so every cross-GPU bridge import
        // failed, cf_transfer_signal latched DEVICE_LOST on GPU1 and the frame
        // parked forever with no kernel-side trace.
        VkExportSemaphoreCreateInfo ex{VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO};
        ex.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
        VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &ex};
        VkResult r = dev->radv[src].vkCreateSemaphore(dev->real[src], &sci, nullptr, &bridge->release);
        if (r != VK_SUCCESS) return cf_device_lost(dev, "create release semaphore", src, r);
        r = dev->radv[dst].vkCreateSemaphore(dev->real[dst], &sci, nullptr, &bridge->acquire);
        if (r != VK_SUCCESS) return cf_device_lost(dev, "create acquire semaphore", dst, r);
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        r = dev->radv[dst].vkCreateFence(dev->real[dst], &fci, nullptr, &bridge->consumed);
        if (r != VK_SUCCESS) return cf_device_lost(dev, "create bridge fence", dst, r);
    }

    VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.waitSemaphoreCount = signal ? 1 : 0;
    si.pWaitSemaphores = signal ? &signal : nullptr;
    si.pWaitDstStageMask = &stage;
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores = &bridge->release;
    VkResult r = dev->radv[src].vkQueueSubmit(q->real[src], 1, &si, VK_NULL_HANDLE);
    if (r != VK_SUCCESS) return cf_device_lost(dev, "submit bridge release", src, r);
    r = cf_transfer_signal(dev, q, src, bridge->release, bridge->acquire);
    if (r != VK_SUCCESS) return r;
    si.waitSemaphoreCount = 1;
    si.pWaitSemaphores = &bridge->acquire;
    si.signalSemaphoreCount = 0;
    si.pSignalSemaphores = nullptr;
    r = dev->radv[dst].vkQueueSubmit(q->real[dst], 1, &si, bridge->consumed);
    if (r != VK_SUCCESS) return cf_device_lost(dev, "submit bridge acquire", dst, r);
    dev->telemetry.crossGpuSemBridges.fetch_add(1, std::memory_order_relaxed);
    return VK_SUCCESS;
}

// target == -1 means both devices participate. Return only the native waits
// still needed in the caller's submit/present after any crossing has run.
VkResult cf_route_binary_wait(CfQueue* q, CfSemaphore* sem, int target, unsigned& waitMask) {
    const int owner = sem->ownerGpu;
    waitMask = 0;
    if (!sem->pendingNoWait) {
        if (owner == -1) {
            if (target != -1) {
                // A broadcast produced TWO signals. Consume the other one
                // before the app recycles this binary semaphore.
                VkResult r = bridge_wait(q, 1 - target, sem->real[1 - target]);
                if (r != VK_SUCCESS) return r;
            }
            waitMask = target == -1 ? 3u : (1u << target);
        } else if (owner == 0 || owner == 1) {
            if (owner == target || (sem->isWsiAcquire && target == -1)) {
                // Only the display GPU accesses the acquired WSI image.
                waitMask = 1u << owner;
            } else {
                VkResult r = bridge_wait(q, owner, sem->real[owner]);
                if (r != VK_SUCCESS) return r;
            }
        } else {
            return cf_device_lost(q->dev, "missing binary semaphore signal", target, VK_NOT_READY);
        }
    }
    sem->ownerGpu = -2;
    sem->isWsiAcquire = false;
    sem->pendingNoWait = false;
    return VK_SUCCESS;
}

// =============================================================================
// Optional Inter-Frame Render Target Hazard Sync (Userptr Staging Bounce)
// =============================================================================

bool cf_sync_image_hazard(CfDevice* dev, CfQueue* q, CfImage* img, int srcGpu, int dstGpu) {
    if (!img || img->isSwapchain || srcGpu == dstGpu) return false;
    if (!img->syncBuf[0]) {
        size_t ps = (size_t)sysconf(_SC_PAGESIZE);
        if (ps < 4096) ps = 4096;
        size_t bytes = (size_t)img->extent.width * img->extent.height * 8;
        img->syncHostSize = (bytes + ps - 1) & ~(ps - 1);
        img->syncHostPtr = mmap(nullptr, img->syncHostSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (img->syncHostPtr == MAP_FAILED) { img->syncHostPtr = nullptr; return false; }
        madvise(img->syncHostPtr, img->syncHostSize, MADV_DONTFORK);
        for (int g = 0; g < 2; ++g) {
            VkExternalMemoryBufferCreateInfo extB{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
            extB.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
            VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &extB};
            bci.size = img->syncHostSize;
            bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            if (dev->radv[g].vkCreateBuffer(dev->real[g], &bci, nullptr, &img->syncBuf[g]) != VK_SUCCESS) return false;
            VkMemoryRequirements mr{}; dev->radv[g].vkGetBufferMemoryRequirements(dev->real[g], img->syncBuf[g], &mr);
            VkMemoryHostPointerPropertiesEXT hp{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
            if (dev->radv[g].vkGetMemoryHostPointerPropertiesEXT(dev->real[g],
                    VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, img->syncHostPtr, &hp) != VK_SUCCESS) return false;
            uint32_t mt = cf_find_mem_type(dev->physDev->memProps[g], mr.memoryTypeBits & hp.memoryTypeBits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            if (mt == UINT32_MAX) mt = cf_find_mem_type(dev->physDev->memProps[g], mr.memoryTypeBits & hp.memoryTypeBits, 0);
            VkImportMemoryHostPointerInfoEXT imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
            imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT; imp.pHostPointer = img->syncHostPtr;
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &imp};
            mai.allocationSize = img->syncHostSize; mai.memoryTypeIndex = mt;
            if (dev->radv[g].vkAllocateMemory(dev->real[g], &mai, nullptr, &img->syncMem[g]) != VK_SUCCESS) return false;
            dev->radv[g].vkBindBufferMemory(dev->real[g], img->syncBuf[g], img->syncMem[g], 0);
        }
    }

    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VkBufferImageCopy bic{};
    bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    bic.imageExtent = img->extent;

    dev->radv[srcGpu].vkResetCommandBuffer(dev->hazardCb[srcGpu], 0);
    dev->radv[srcGpu].vkBeginCommandBuffer(dev->hazardCb[srcGpu], &bi);
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    b.image = img->real[srcGpu];
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    dev->radv[srcGpu].vkCmdPipelineBarrier(dev->hazardCb[srcGpu], VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
    dev->radv[srcGpu].vkCmdCopyImageToBuffer(dev->hazardCb[srcGpu], img->real[srcGpu],
        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, img->syncBuf[srcGpu], 1, &bic);
    b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL; b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    dev->radv[srcGpu].vkCmdPipelineBarrier(dev->hazardCb[srcGpu], VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
    dev->radv[srcGpu].vkEndCommandBuffer(dev->hazardCb[srcGpu]);

    VkSubmitInfo siSrc{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    siSrc.commandBufferCount = 1; siSrc.pCommandBuffers = &dev->hazardCb[srcGpu];
    siSrc.signalSemaphoreCount = 1; siSrc.pSignalSemaphores = &dev->hazardSem[srcGpu];
    dev->radv[srcGpu].vkQueueSubmit(q->real[srcGpu], 1, &siSrc, VK_NULL_HANDLE);

    VkSemaphoreGetFdInfoKHR sgf{VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR};
    sgf.semaphore = dev->hazardSem[srcGpu];
    sgf.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
    int sfd = -1;
    if (dev->radv[srcGpu].vkGetSemaphoreFdKHR(dev->real[srcGpu], &sgf, &sfd) != VK_SUCCESS) return false;
    VkImportSemaphoreFdInfoKHR isf{VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR};
    isf.semaphore = dev->hazardSem[dstGpu];
    isf.flags = VK_SEMAPHORE_IMPORT_TEMPORARY_BIT;
    isf.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
    isf.fd = sfd;
    dev->radv[dstGpu].vkImportSemaphoreFdKHR(dev->real[dstGpu], &isf);

    dev->radv[dstGpu].vkResetCommandBuffer(dev->hazardCb[dstGpu], 0);
    dev->radv[dstGpu].vkBeginCommandBuffer(dev->hazardCb[dstGpu], &bi);
    b.image = img->real[dstGpu]; b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED; b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    dev->radv[dstGpu].vkCmdPipelineBarrier(dev->hazardCb[dstGpu], VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
    dev->radv[dstGpu].vkCmdCopyBufferToImage(dev->hazardCb[dstGpu], img->syncBuf[dstGpu], img->real[dstGpu],
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
    b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    dev->radv[dstGpu].vkCmdPipelineBarrier(dev->hazardCb[dstGpu], VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
    dev->radv[dstGpu].vkEndCommandBuffer(dev->hazardCb[dstGpu]);

    VkPipelineStageFlags ws = VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkSubmitInfo siDst{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    siDst.waitSemaphoreCount = 1; siDst.pWaitSemaphores = &dev->hazardSem[dstGpu]; siDst.pWaitDstStageMask = &ws;
    siDst.commandBufferCount = 1; siDst.pCommandBuffers = &dev->hazardCb[dstGpu];
    dev->radv[dstGpu].vkQueueSubmit(q->real[dstGpu], 1, &siDst, VK_NULL_HANDLE);

    img->lastWriterGpu = -1;
    dev->telemetry.hazardSyncs.fetch_add(1, std::memory_order_relaxed);
    return true;
}

// =============================================================================
// Zero-Alloc Queue Submission Router (AFR / SFR / Single-GPU Recorded CBs!)
// =============================================================================

static inline void decide_batch_routing(CfDevice* dev, const VkSubmitInfo& si,
                                        bool& broadcastBoth, int& targetGpu,
                                        bool& hasMidFrameUploads, bool& touchesSwapOut,
                                        bool& mixedTransfer) {
    bool anyDraw = false;
    bool anySwap = false;
    bool anyUpload = false;
    bool anySharedHostWrite = false;
    bool anyDeviceLocalTransfer = false;
    bool anyQueryResolve = false;
    CfQueryPool* resolvePool = nullptr;
    uint32_t resolveQuery = 0;
    int swapOwner = -1;
    int forcedGpu = -1;

    for (uint32_t i = 0; i < si.commandBufferCount; ++i) {
        auto* cb = reinterpret_cast<CfCommandBuffer*>(si.pCommandBuffers[i]);
        if (cb->recordedForGpu >= 0) forcedGpu = cb->recordedForGpu;
        if (cb->hasDrawOrDispatch) anyDraw = true;
        if (cb->hasUploadCommands) anyUpload = true;
        if (cb->hasSharedHostWrite) anySharedHostWrite = true;
        if (cb->hasDeviceLocalTransfer) anyDeviceLocalTransfer = true;
        if (cb->hasQueryResolve && cb->lastResolvePool) {
            anyQueryResolve = true;
            resolvePool = cb->lastResolvePool;
            resolveQuery = cb->lastResolveQuery;
        }
        if (cb->touchesSwapchain && cb->targetSwapchain && cb->swapchainImageIndex >= 0 &&
            cb->swapchainImageIndex < (int)cb->targetSwapchain->slots.size()) {
            anySwap = true;
            swapOwner = cb->targetSwapchain->slots[cb->swapchainImageIndex].ownerGpu;
        }
    }

    hasMidFrameUploads = anyUpload;
    touchesSwapOut = anySwap;
    mixedTransfer = dev->hasPeer && dev->mode == CfMode::AFR && !anyDraw && !anySwap &&
                    anySharedHostWrite && anyDeviceLocalTransfer;
    if (mixedTransfer) hasMidFrameUploads = true;

    if (!dev->hasPeer || dev->mode == CfMode::SINGLE) {
        broadcastBoth = false;
        targetGpu = 0;
        hasMidFrameUploads = false;
        return;
    }

    // If a CB was single-GPU-recorded in AFR, it MUST route strictly to that recorded GPU!
    if (forcedGpu >= 0) {
        broadcastBoth = false;
        targetGpu = forcedGpu;
        return;
    }

    // Standalone query-resolve CB in AFR -> route strictly to the GPU that executed the query!
    if (!anyDraw && !anySwap && anyQueryResolve && dev->mode == CfMode::AFR && resolvePool &&
        resolveQuery < resolvePool->queryCount) {
        int8_t qog = resolvePool->ownerGpu[resolveQuery].load(std::memory_order_acquire);
        if (qog == 0 || qog == 1) {
            broadcastBoth = false;
            targetGpu = (int)qog;
            return;
        }
    }

    // Readback memory is physically shared. Never let a lagging GPU DMA
    // over it a second time, even when uploads share the same batch.
    if (!anyDraw && !anySwap) {
        if (dev->mode == CfMode::AFR && anySharedHostWrite) {
            broadcastBoth = false;
            targetGpu = dev->currentAfrGpu.load(std::memory_order_relaxed);
            return;
        }
        broadcastBoth = true;
        targetGpu = -1;
        return;
    }

    // Pre-swapchain startup compute/init bakes (e.g. LUT / table initialization before first swapchain):
    // broadcast to BOTH GPUs so both VRAM heaps start with identical precomputed state!
    if (!anySwap && dev->swapchainCount.load() == 0 && !anySharedHostWrite) {
        broadcastBoth = true;
        targetGpu = -1;
        return;
    }

    if (dev->mode == CfMode::SFR) {
        broadcastBoth = true;
        targetGpu = -1;
        return;
    }

    // AFR mode!
    broadcastBoth = false;
    if (anySwap && (swapOwner == 0 || swapOwner == 1)) {
        targetGpu = swapOwner;
    } else {
        targetGpu = dev->currentAfrGpu.load(std::memory_order_relaxed);
    }
}

// Submit the two halves concurrently when possible, but finish both RADV
// calls before exposing the result. The GPU work itself stays asynchronous.
// In particular, no worker can retain a caller-owned pNext or queue a failed
// fence after returning success to the application.
static VkResult dispatch_batch(CfQueue* q, const VkSubmitInfo* batches[2], CfFence* fence) {
    auto* dev = q->dev;
    bool issue[2]{};
    uint64_t serial[2]{};
    for (int g = 0; g < 2; ++g) {
        serial[g] = q->submitSerial[g].load() + (batches[g] != nullptr);
        // An empty submit with a fence must cover prior unfenced peer work,
        // including companion uploads from earlier batches of this call.
        issue[g] = batches[g] || (fence && (serial[g] > q->completedSerial[g].load() ||
                                            (g == 0 && !batches[1])));
    }
    VkResult results[2] = {VK_SUCCESS, VK_SUCCESS};
    auto submit = [&](int g) {
        if (!issue[g]) return;
        results[g] = dev->radv[g].vkQueueSubmit(q->real[g], batches[g] ? 1 : 0, batches[g],
                                                 fence ? fence->real[g] : VK_NULL_HANDLE);
    };
    if (q->parallelSubmit && issue[0] && issue[1]) {
        if (q->peerWorker.thread.joinable()) {
            auto& pw = q->peerWorker;
            uint64_t ticket = 0;
            {
                std::lock_guard<std::mutex> lk(pw.mtx);
                ticket = ++pw.submitSeq;
                pw.task = [&] { submit(1); };
                pw.hasTask = true;
            }
            pw.cvWork.notify_one();
            submit(0);
            std::unique_lock<std::mutex> lk(pw.mtx);
            pw.cvDone.wait(lk, [&]() { return pw.doneSeq >= ticket; });
        } else {
            cf_run_parallel_gpu1(dev, [&] { submit(1); }, [&] { submit(0); });
        }
    } else {
        submit(0);
        submit(1);
    }
    for (int g = 0; g < 2; ++g) {
        if (results[g] != VK_SUCCESS)
            return cf_device_lost(dev, "queue submit", g, results[g]);
    }
    for (int g = 0; g < 2; ++g) {
        if (batches[g]) q->submitSerial[g].store(serial[g]);
        if (fence) fence->signaledSerial[g].store(issue[g] ? serial[g] : 0);
    }
    if (fence) {
        fence->virtualSignaled.store(false);
        fence->lastQueue.store(q);
        fence->ownerGpu.store(issue[0] && issue[1] ? -1 : (issue[0] ? 0 : 1));
    }
    return VK_SUCCESS;
}

// Rebuild only the affected portion of the caller's immutable pNext chain.
static const void* filter_wait_chain(CfArena& arena, const void* chain, const unsigned* masks,
                                     int g, uint32_t count) {
    if (!chain) return nullptr;
    auto* p = static_cast<const VkBaseInStructure*>(chain);
    auto* next = filter_wait_chain(arena, p->pNext, masks, g, count);
    auto clone = [&]<typename T>() {
        auto* dst = arena.alloc<T>(1);
        *dst = *static_cast<const T*>(chain);
        dst->pNext = next;
        return dst;
    };
    auto filter = [&]<typename T>(const T* in, uint32_t n) {
        auto* values = arena.alloc<T>(count);
        uint32_t j = 0;
        for (uint32_t i = 0; i < n; ++i)
            if (masks[i] & (1u << g)) values[j++] = in[i];
        return values;
    };
    if (p->sType == VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO) {
        auto* tl = clone.template operator()<VkTimelineSemaphoreSubmitInfo>();
        if (tl->waitSemaphoreValueCount) {
            tl->pWaitSemaphoreValues = filter(tl->pWaitSemaphoreValues, tl->waitSemaphoreValueCount);
            tl->waitSemaphoreValueCount = count;
        }
        return tl;
    }
    if (p->sType == VK_STRUCTURE_TYPE_DEVICE_GROUP_SUBMIT_INFO) {
        auto* group = clone.template operator()<VkDeviceGroupSubmitInfo>();
        if (group->waitSemaphoreCount) {
            group->pWaitSemaphoreDeviceIndices = filter(group->pWaitSemaphoreDeviceIndices, group->waitSemaphoreCount);
            group->waitSemaphoreCount = count;
        }
        return group;
    }
    if (next == p->pNext) return chain;
    switch (p->sType) {
        case VK_STRUCTURE_TYPE_PROTECTED_SUBMIT_INFO:
            return clone.template operator()<VkProtectedSubmitInfo>();
        case VK_STRUCTURE_TYPE_PERFORMANCE_QUERY_SUBMIT_INFO_KHR:
            return clone.template operator()<VkPerformanceQuerySubmitInfoKHR>();
        case VK_STRUCTURE_TYPE_FRAME_BOUNDARY_EXT:
            return clone.template operator()<VkFrameBoundaryEXT>();
        default: return chain;
    }
}

static VkResult submit_locked(CfQueue* q, const VkSubmitInfo& si, CfFence* fence) {
    auto* dev = q->dev;
    bool broadcastBoth, hasMidFrameUploads, touchesSwap, mixedTransfer;
    int targetGpu;
    decide_batch_routing(dev, si, broadcastBoth, targetGpu, hasMidFrameUploads, touchesSwap, mixedTransfer);
    (void)touchesSwap;
    if (broadcastBoth) dev->telemetry.broadcastSubmits.fetch_add(1, std::memory_order_relaxed);

    if (!broadcastBoth && dev->trackHazards) {
        int g = targetGpu;
        int peer = 1 - g;
        std::lock_guard<std::mutex> imgLock(dev->liveImgMutex);
        for (uint32_t c = 0; c < si.commandBufferCount; ++c) {
            auto* cb = reinterpret_cast<CfCommandBuffer*>(si.pCommandBuffers[c]);
            for (auto* img : cb->readImages) {
                if (!dev->liveRtImages.count(img)) continue;
                if (img->lastWriterGpu == peer) {
                    dev->telemetry.hazardDetections.fetch_add(1, std::memory_order_relaxed);
                    if (cf_get_config().hazard_sync)
                        cf_sync_image_hazard(dev, q, img, peer, g);
                }
            }
            for (auto* img : cb->writtenImages) {
                if (!dev->liveRtImages.count(img)) continue;
                img->lastWriterGpu = g;
            }
        }
    }

    // Pre-compute next hardware submit serials per GPU so CB/Pool/DescPool stamps stay exact!
    uint64_t nextSer[2] = {
        q->submitSerial[0].load(std::memory_order_acquire) + 1,
        q->submitSerial[1].load(std::memory_order_acquire) + 1
    };
    auto stamp_cb_usage = [&](CfCommandBuffer* cb, int g, bool fullBuffer) {
        cb->lastQueue.store(q, std::memory_order_release);
        cb->lastSubmitSerial[g].store(nextSer[g], std::memory_order_release);
        if (cb->pool) {
            cb->pool->lastQueue.store(q, std::memory_order_release);
            cb->pool->lastSubmitSerial[g].store(nextSer[g], std::memory_order_release);
        }
        for (auto* sec : cb->secondaries) {
            // Resetting a secondary individually also has to wait for the GPU
            // executing its companion, even when the pool isn't reset.
            if (!fullBuffer && !sec->uploadCbHasCmds[g]) continue;
            sec->lastQueue.store(q, std::memory_order_release);
            sec->lastSubmitSerial[g].store(nextSer[g], std::memory_order_release);
            sec->pool->lastQueue.store(q, std::memory_order_release);
            sec->pool->lastSubmitSerial[g].store(nextSer[g], std::memory_order_release);
            if (fullBuffer) {
                for (auto* ds : sec->usedDescSets) {
                    ds->lastQueue.store(q, std::memory_order_release);
                    ds->lastSubmitSerial[g].store(nextSer[g], std::memory_order_release);
                }
            }
        }
        for (auto* dp : cb->usedDescPools) {
            dp->lastQueue.store(q, std::memory_order_release);
            dp->lastSubmitSerial[g].store(nextSer[g], std::memory_order_release);
        }
        if (fullBuffer) {
            for (auto* ds : cb->usedDescSets) {
                ds->lastQueue.store(q, std::memory_order_release);
                ds->lastSubmitSerial[g].store(nextSer[g], std::memory_order_release);
            }
        }
    };

    CfArena arena;
    VkSubmitInfo native[2]{};
    const VkSubmitInfo* batches[2]{};
    for (int g = 0; g < 2; ++g) {
        const bool primary = broadcastBoth || g == targetGpu;
        if (!primary && !hasMidFrameUploads) continue;
        auto& dst = native[g];
        dst.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        auto* cbs = arena.alloc<VkCommandBuffer>(si.commandBufferCount);
        for (uint32_t i = 0; i < si.commandBufferCount; ++i) {
            auto* cb = reinterpret_cast<CfCommandBuffer*>(si.pCommandBuffers[i]);
            // Other transfer buffers in a mixed batch may still need their
            // complete private updates on both cards.
            bool fullBuffer = primary || (mixedTransfer && !cb->hasSharedHostWrite && !cb->hasQueryResolve);
            if (!fullBuffer && !(cb->uploadCbHasCmds[g] && cb->uploadCb[g])) continue;
            cbs[dst.commandBufferCount++] = fullBuffer ? cb->real[g] : cb->uploadCb[g];
            stamp_cb_usage(cb, g, fullBuffer);
        }
        dst.pCommandBuffers = cbs;
        if (primary) {
            dst.pNext = cf_unwrap_pnext(arena, si.pNext, g);
            auto* signals = arena.alloc<VkSemaphore>(si.signalSemaphoreCount);
            for (uint32_t k = 0; k < si.signalSemaphoreCount; ++k)
                signals[k] = reinterpret_cast<CfSemaphore*>(si.pSignalSemaphores[k])->real[g];
            dst.signalSemaphoreCount = si.signalSemaphoreCount;
            dst.pSignalSemaphores = signals;
        } else {
            if (!dst.commandBufferCount) continue;
            dev->telemetry.uploadMirrors.fetch_add(1, std::memory_order_relaxed);
        }
        batches[g] = &dst;
    }

    // A mirrored upload consumes the peer's wait as well. Never submit a wait
    // for an odd-frame virtual acquire or a payload already exported as SYNC_FD.
    const bool both = batches[0] && batches[1];
    const VkTimelineSemaphoreSubmitInfo* timeline = nullptr;
    for (auto* p = static_cast<const VkBaseInStructure*>(si.pNext); p; p = p->pNext) {
        if (p->sType == VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO) {
            timeline = reinterpret_cast<const VkTimelineSemaphoreSubmitInfo*>(p);
            break;
        }
    }
    auto* masks = arena.alloc<unsigned>(si.waitSemaphoreCount);
    for (uint32_t i = 0; i < si.waitSemaphoreCount; ++i) {
        auto* sem = reinterpret_cast<CfSemaphore*>(si.pWaitSemaphores[i]);
        if (sem->isTimeline) {
            masks[i] = both ? 3u : (1u << targetGpu);
        } else {
            VkResult r = cf_route_binary_wait(q, sem, both ? -1 : targetGpu, masks[i]);
            if (r != VK_SUCCESS) return r;
        }
    }
    for (int g = 0; g < 2; ++g) {
        if (!batches[g] || !si.waitSemaphoreCount) continue;
        auto& dst = native[g];
        auto* waits = arena.alloc<VkSemaphore>(si.waitSemaphoreCount);
        auto* stages = arena.alloc<VkPipelineStageFlags>(si.waitSemaphoreCount);
        for (uint32_t i = 0; i < si.waitSemaphoreCount; ++i) {
            if (!(masks[i] & (1u << g))) continue;
            uint32_t w = dst.waitSemaphoreCount++;
            waits[w] = reinterpret_cast<CfSemaphore*>(si.pWaitSemaphores[i])->real[g];
            stages[w] = (!broadcastBoth && g != targetGpu)
                ? VkPipelineStageFlags(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT) : si.pWaitDstStageMask[i];
        }
        dst.pWaitSemaphores = waits;
        dst.pWaitDstStageMask = stages;

        // Align values after virtual acquires and bridged binary waits
        // have been removed. Companions have no application signals.
        if (timeline && timeline->waitSemaphoreValueCount && !broadcastBoth && g != targetGpu) {
            auto* copy = arena.alloc<VkTimelineSemaphoreSubmitInfo>(1);
            *copy = *timeline;
            copy->pNext = nullptr;
            copy->signalSemaphoreValueCount = 0;
            copy->pSignalSemaphoreValues = nullptr;
            dst.pNext = copy;
        }
        if (dst.waitSemaphoreCount != si.waitSemaphoreCount)
            dst.pNext = filter_wait_chain(arena, dst.pNext, masks, g, dst.waitSemaphoreCount);
    }

    // Timeline values are persistent. A later wait may run on either GPU
    // or on both, even if this batch rendered on just one card.
    VkTimelineSemaphoreSubmitInfo peerValues{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
    VkSubmitInfo peerSignal{VK_STRUCTURE_TYPE_SUBMIT_INFO, &peerValues};
    if (timeline && !broadcastBoth && dev->mode == CfMode::AFR && dev->hasPeer) {
        auto* signals = arena.alloc<VkSemaphore>(si.signalSemaphoreCount);
        auto* values = arena.alloc<uint64_t>(si.signalSemaphoreCount);
        for (uint32_t k = 0; k < si.signalSemaphoreCount; ++k) {
            auto* sem = reinterpret_cast<CfSemaphore*>(si.pSignalSemaphores[k]);
            if (!sem->isTimeline) continue;
            signals[peerSignal.signalSemaphoreCount++] = sem->real[1 - targetGpu];
            values[peerValues.signalSemaphoreValueCount++] = timeline->pSignalSemaphoreValues[k];
        }
        peerSignal.pSignalSemaphores = signals;
        peerValues.pSignalSemaphoreValues = values;
    }
    if (mixedTransfer && both) {
        // The peer may read bytes just written into the shared staging buffer.
        // Order that DMA on the GPU without waiting for a host-side idle.
        const VkSubmitInfo* first[2]{};
        first[targetGpu] = batches[targetGpu];
        VkResult r = dispatch_batch(q, first, nullptr);
        if (r != VK_SUCCESS) return r;
        r = bridge_wait(q, targetGpu, VK_NULL_HANDLE);
        if (r != VK_SUCCESS) return r;
        batches[targetGpu] = nullptr;
    }
    VkResult r = dispatch_batch(q, batches, peerSignal.signalSemaphoreCount ? nullptr : fence);
    if (r != VK_SUCCESS) return r;
    if (peerSignal.signalSemaphoreCount) {
        r = bridge_wait(q, targetGpu, VK_NULL_HANDLE);
        if (r != VK_SUCCESS) return r;
        const VkSubmitInfo* signals[2]{};
        signals[1 - targetGpu] = &peerSignal;
        r = dispatch_batch(q, signals, fence);
        if (r != VK_SUCCESS) return r;
    }
    // A recording thread may be preparing the next use of a query while
    // the host is fetching its previous result. Publish only submitted writes.
    for (uint32_t c = 0; c < si.commandBufferCount; ++c) {
        auto* cb = reinterpret_cast<CfCommandBuffer*>(si.pCommandBuffers[c]);
        for (const auto& op : cb->writtenQueries) {
            int8_t owner = op.reset ? -1 : targetGpu;
            for (uint32_t i = 0; i < op.count && op.first + i < op.pool->queryCount; ++i) {
                op.pool->ownerGpu[op.first+i].store(owner, std::memory_order_release);
                op.pool->copyHint[op.first+i].store(owner, std::memory_order_release);
            }
        }
    }
    for (uint32_t i = 0; i < si.signalSemaphoreCount; ++i) {
        auto* sem = reinterpret_cast<CfSemaphore*>(si.pSignalSemaphores[i]);
        if (sem->isTimeline) continue;
        sem->ownerGpu = targetGpu;
        sem->pendingNoWait = false;
        sem->isWsiAcquire = false;
    }
    return VK_SUCCESS;
}

// =============================================================================
// Same-GPU Unfenced VkSubmitInfo Coalescer + Sequential Async CS/WSI Worker!
// =============================================================================

namespace {

struct CfCoalesceState {
    bool active = false;
    int targetGpu = -1;
    uint64_t maxStagedTicket = 0;
    std::vector<CfCommandBuffer*> wrappedCbs;
    std::vector<VkCommandBuffer> nativeCbs;
    std::vector<VkSemaphore> nativeWaits;
    std::vector<VkPipelineStageFlags> nativeStages;

    void clear() {
        active = false;
        targetGpu = -1;
        maxStagedTicket = 0;
        wrappedCbs.clear();
        nativeCbs.clear();
        nativeWaits.clear();
        nativeStages.clear();
    }
};

static bool can_coalesce_batch(CfDevice* dev, const VkSubmitInfo& si, int& outTargetGpu) {
    if (!cf_get_config().coalesce_submit || si.pNext != nullptr || dev->trackHazards || si.commandBufferCount == 0)
        return false;
    for (uint32_t i = 0; i < si.waitSemaphoreCount; ++i) {
        if (reinterpret_cast<CfSemaphore*>(si.pWaitSemaphores[i])->isTimeline) return false;
    }
    for (uint32_t i = 0; i < si.signalSemaphoreCount; ++i) {
        if (reinterpret_cast<CfSemaphore*>(si.pSignalSemaphores[i])->isTimeline) return false;
    }
    bool broadcastBoth = false, hasMidFrameUploads = false, touchesSwap = false, mixedTransfer = false;
    int targetGpu = -1;
    decide_batch_routing(dev, si, broadcastBoth, targetGpu, hasMidFrameUploads, touchesSwap, mixedTransfer);
    if (broadcastBoth || hasMidFrameUploads || mixedTransfer || (targetGpu != 0 && targetGpu != 1))
        return false;
    outTargetGpu = targetGpu;
    return true;
}

static void stamp_coalesced_cb_usage(CfQueue* q, CfCommandBuffer* cb, int g, uint64_t ser) {
    cb->lastQueue.store(q, std::memory_order_release);
    cb->lastSubmitSerial[g].store(ser, std::memory_order_release);
    if (cb->pool) {
        cb->pool->lastQueue.store(q, std::memory_order_release);
        cb->pool->lastSubmitSerial[g].store(ser, std::memory_order_release);
    }
    for (auto* sec : cb->secondaries) {
        sec->lastQueue.store(q, std::memory_order_release);
        sec->lastSubmitSerial[g].store(ser, std::memory_order_release);
        if (sec->pool) {
            sec->pool->lastQueue.store(q, std::memory_order_release);
            sec->pool->lastSubmitSerial[g].store(ser, std::memory_order_release);
        }
        for (auto* ds : sec->usedDescSets) {
            ds->lastQueue.store(q, std::memory_order_release);
            ds->lastSubmitSerial[g].store(ser, std::memory_order_release);
        }
    }
    for (auto* dp : cb->usedDescPools) {
        dp->lastQueue.store(q, std::memory_order_release);
        dp->lastSubmitSerial[g].store(ser, std::memory_order_release);
    }
    for (auto* ds : cb->usedDescSets) {
        ds->lastQueue.store(q, std::memory_order_release);
        ds->lastSubmitSerial[g].store(ser, std::memory_order_release);
    }
}

static VkResult flush_coalesced_locked(CfQueue* q, CfCoalesceState& coal,
                                       CfFence* fence, const VkSemaphore* wrappedSignals, uint32_t sigCount) {
    if (!coal.active) return VK_SUCCESS;
    const int g = coal.targetGpu;
    const uint64_t nextSer = q->submitSerial[g].load(std::memory_order_acquire) + 1;
    for (auto* cb : coal.wrappedCbs) {
        stamp_coalesced_cb_usage(q, cb, g, nextSer);
    }

    VkSemaphore sigStack[16];
    std::vector<VkSemaphore> sigHeap;
    VkSemaphore* nativeSigs = sigStack;
    if (sigCount > 16) {
        sigHeap.resize(sigCount);
        nativeSigs = sigHeap.data();
    }
    for (uint32_t i = 0; i < sigCount; ++i) {
        nativeSigs[i] = reinterpret_cast<CfSemaphore*>(wrappedSignals[i])->real[g];
    }

    VkSubmitInfo dst{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    dst.waitSemaphoreCount = (uint32_t)coal.nativeWaits.size();
    dst.pWaitSemaphores = dst.waitSemaphoreCount ? coal.nativeWaits.data() : nullptr;
    dst.pWaitDstStageMask = dst.waitSemaphoreCount ? coal.nativeStages.data() : nullptr;
    dst.commandBufferCount = (uint32_t)coal.nativeCbs.size();
    dst.pCommandBuffers = coal.nativeCbs.data();
    dst.signalSemaphoreCount = sigCount;
    dst.pSignalSemaphores = sigCount ? nativeSigs : nullptr;

    const VkSubmitInfo* batches[2]{};
    batches[g] = &dst;
    VkResult r = dispatch_batch(q, batches, fence);
    if (r != VK_SUCCESS) {
        coal.clear();
        return r;
    }

    for (auto* cb : coal.wrappedCbs) {
        for (const auto& op : cb->writtenQueries) {
            int8_t owner = op.reset ? -1 : (int8_t)g;
            for (uint32_t i = 0; i < op.count && op.first + i < op.pool->queryCount; ++i) {
                op.pool->ownerGpu[op.first + i].store(owner, std::memory_order_release);
                op.pool->copyHint[op.first + i].store(owner, std::memory_order_release);
            }
        }
    }
    for (uint32_t i = 0; i < sigCount; ++i) {
        auto* sem = reinterpret_cast<CfSemaphore*>(wrappedSignals[i]);
        sem->ownerGpu = g;
        sem->pendingNoWait = false;
        sem->isWsiAcquire = false;
    }
    coal.clear();
    return VK_SUCCESS;
}

static VkResult process_submit_with_coalesce_locked(CfQueue* q, CfCoalesceState& coal,
                                                    const VkSubmitInfo& si, CfFence* fence,
                                                    uint64_t ticket, bool allowHoldOpen) {
    int targetGpu = -1;
    if (can_coalesce_batch(q->dev, si, targetGpu)) {
        if (coal.active && coal.targetGpu != targetGpu) {
            VkResult fr = flush_coalesced_locked(q, coal, nullptr, nullptr, 0);
            if (fr != VK_SUCCESS) return fr;
        }
        VkSemaphore batchWaits[16];
        VkPipelineStageFlags batchStages[16];
        std::vector<VkSemaphore> heapWaits;
        std::vector<VkPipelineStageFlags> heapStages;
        VkSemaphore* wOut = batchWaits;
        VkPipelineStageFlags* sOut = batchStages;
        if (si.waitSemaphoreCount > 16) {
            heapWaits.resize(si.waitSemaphoreCount);
            heapStages.resize(si.waitSemaphoreCount);
            wOut = heapWaits.data();
            sOut = heapStages.data();
        }
        uint32_t nativeWaitCnt = 0;
        for (uint32_t i = 0; i < si.waitSemaphoreCount; ++i) {
            auto* sem = reinterpret_cast<CfSemaphore*>(si.pWaitSemaphores[i]);
            unsigned mask = 0;
            VkResult wr = cf_route_binary_wait(q, sem, targetGpu, mask);
            if (wr != VK_SUCCESS) return wr;
            if (mask & (1u << targetGpu)) {
                wOut[nativeWaitCnt] = sem->real[targetGpu];
                sOut[nativeWaitCnt] = si.pWaitDstStageMask[i];
                nativeWaitCnt++;
            }
        }
        // CRITICAL DRM_SCHED OPTIMIZATION:
        // Never merge a batch with real native waits (e.g. GPU0's WSI acqSem on the final swapchain
        // pass!) backwards onto earlier 0-wait offscreen passes (Shadow / 1080p HDR)! Otherwise kernel
        // drm_sched holds ALL offscreen passes back from GPU0's GFX ring until Xwayland signals acqSem!
        // Note: on Odd Frames (GPU1), acqSem is virtual (nativeWaitCnt == 0), so all 3 batches coalesce!
        if (coal.active && nativeWaitCnt > 0) {
            VkResult fr = flush_coalesced_locked(q, coal, nullptr, nullptr, 0);
            if (fr != VK_SUCCESS) return fr;
        }
        for (uint32_t i = 0; i < nativeWaitCnt; ++i) {
            coal.nativeWaits.push_back(wOut[i]);
            coal.nativeStages.push_back(sOut[i]);
        }
        for (uint32_t c = 0; c < si.commandBufferCount; ++c) {
            auto* cb = reinterpret_cast<CfCommandBuffer*>(si.pCommandBuffers[c]);
            coal.wrappedCbs.push_back(cb);
            coal.nativeCbs.push_back(cb->real[targetGpu]);
        }
        coal.active = true;
        coal.targetGpu = targetGpu;
        if (ticket > coal.maxStagedTicket) coal.maxStagedTicket = ticket;

        if (allowHoldOpen && fence == nullptr && si.signalSemaphoreCount == 0 && nativeWaitCnt == 0) {
            return VK_SUCCESS;
        }
        return flush_coalesced_locked(q, coal, fence, si.pSignalSemaphores, si.signalSemaphoreCount);
    }

    if (coal.active) {
        VkResult fr = flush_coalesced_locked(q, coal, nullptr, nullptr, 0);
        if (fr != VK_SUCCESS) return fr;
    }
    return submit_locked(q, si, fence);
}

static bool is_async_safe_submit_pnext(const void* pNext, const VkTimelineSemaphoreSubmitInfo** outTl) {
    *outTl = nullptr;
    if (!pNext) return true;
    const auto* base = static_cast<const VkBaseInStructure*>(pNext);
    if (base->sType == VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO && base->pNext == nullptr) {
        *outTl = reinterpret_cast<const VkTimelineSemaphoreSubmitInfo*>(pNext);
        return true;
    }
    return false;
}

} // namespace

void cf_start_queue_async_worker(CfQueue* q) {
    if (!q || q->asyncWorker.active) return;
    auto& aw = q->asyncWorker;
    aw.stop = false;
    aw.headTicket = 0;
    aw.submitTicket.store(0, std::memory_order_relaxed);
    aw.doneTicket.store(0, std::memory_order_relaxed);
    aw.active = true;

    aw.thread = std::thread([q]() {
        cf_set_low_timerslack_once();
        auto* dev = q->dev;
        auto& aw = q->asyncWorker;
        CfCoalesceState coal;

        auto publish_done = [&](uint64_t doneT) {
            if (doneT == 0) return;
            uint64_t cur = aw.doneTicket.load(std::memory_order_relaxed);
            if (doneT > cur) {
                std::lock_guard<std::mutex> lk(aw.mtx);
                if (doneT > aw.doneTicket.load(std::memory_order_relaxed))
                    aw.doneTicket.store(doneT, std::memory_order_release);
                aw.cvDone.notify_all();
            }
        };

        while (true) {
            bool doPop = false;
            bool doFlushCoal = false;
            bool doFlushPendingOdd = false;
            bool forcedOddFlush = false;
            uint64_t nextT = 0;

            {
                std::unique_lock<std::mutex> lk(aw.mtx);
                while (true) {
                    const uint64_t subT = aw.submitTicket.load(std::memory_order_relaxed);
                    if (aw.headTicket < subT) {
                        nextT = ++aw.headTicket;
                        doPop = true;
                        break;
                    }
                    if (coal.active) {
                        doFlushCoal = true;
                        aw.flushRequested = false;
                        break;
                    }
                    if (aw.flushRequested) {
                        aw.flushRequested = false;
                    }
                    if (aw.flushPendingOddReq) {
                        aw.flushPendingOddReq = false;
                        aw.hasPendingPresentDeadline = false;
                        aw.oddAwaitingGpu0Submit = false;
                        doFlushPendingOdd = true;
                        forcedOddFlush = true;
                        break;
                    }
                    if (aw.hasPendingPresentDeadline) {
                        auto now = std::chrono::steady_clock::now();
                        if (now >= aw.pendingPresentDeadline || aw.stop) {
                            aw.hasPendingPresentDeadline = false;
                            aw.oddAwaitingGpu0Submit = false;
                            doFlushPendingOdd = true;
                            forcedOddFlush = (aw.stop || now >= aw.pendingPresentFallbackDeadline);
                            break;
                        }
                        aw.cvWork.wait_until(lk, aw.pendingPresentDeadline);
                        continue;
                    }
                    if (aw.stop) {
                        aw.cvDone.notify_all();
                        return;
                    }
                    aw.cvWork.wait(lk);
                }
            }

            if (doFlushCoal) {
                uint64_t stagedT = coal.maxStagedTicket;
                {
                    std::lock_guard<std::mutex> slk(q->submitMutex);
                    if (!dev->lost.load()) {
                        flush_coalesced_locked(q, coal, nullptr, nullptr, 0);
                        if (dev->hasDeferredItems.load(std::memory_order_relaxed))
                            cf_seal_and_sweep_deferred(dev, q, false);
                    } else {
                        coal.clear();
                    }
                }
                publish_done(stagedT);
                continue;
            }

            if (doFlushPendingOdd) {
                bool flushed = true;
                {
                    std::lock_guard<std::mutex> slk(q->submitMutex);
                    if (!dev->lost.load()) {
                        if (forcedOddFlush || cf_is_pending_present_ready(dev, q)) {
                            cf_flush_pending_present(dev, q);
                        } else {
                            flushed = false;
                        }
                    }
                }
                std::lock_guard<std::mutex> lk(aw.mtx);
                if (!flushed) {
                    auto now2 = std::chrono::steady_clock::now();
                    aw.hasPendingPresentDeadline = true;
                    aw.pendingPresentDeadline = std::min(aw.pendingPresentFallbackDeadline,
                                                         now2 + std::chrono::microseconds(300));
                }
                aw.cvDone.notify_all();
                continue;
            }

            if (doPop) {
                auto& slotCmd = aw.ring[(nextT - 1) % CfQueue::AsyncWorker::kRingSize];
                if (slotCmd.kind == CfQueue::AsyncCmdKind::Submit) {
                    uint64_t completedThrough = 0;
                    {
                        std::lock_guard<std::mutex> slk(q->submitMutex);
                        if (dev->lost.load()) {
                            coal.clear();
                            completedThrough = slotCmd.ticket;
                        } else if (slotCmd.submits.empty()) {
                            cf_sync_all_shadow_memories(dev);
                            if (coal.active) flush_coalesced_locked(q, coal, nullptr, nullptr, 0);
                            const VkSubmitInfo* empty[2]{};
                            dispatch_batch(q, empty, slotCmd.fence);
                            if (dev->hasDeferredItems.load(std::memory_order_relaxed))
                                cf_seal_and_sweep_deferred(dev, q, false);
                            completedThrough = slotCmd.ticket;
                        } else {
                            cf_sync_all_shadow_memories(dev);
                            const size_t n = slotCmd.submits.size();
                            for (size_t i = 0; i < n; ++i) {
                                const auto& b = slotCmd.submits[i];
                                VkTimelineSemaphoreSubmitInfo tl{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
                                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                                si.waitSemaphoreCount = (uint32_t)b.waitSems.size();
                                si.pWaitSemaphores = si.waitSemaphoreCount ? b.waitSems.data() : nullptr;
                                si.pWaitDstStageMask = si.waitSemaphoreCount ? b.waitStages.data() : nullptr;
                                si.commandBufferCount = (uint32_t)b.cmdBufs.size();
                                si.pCommandBuffers = si.commandBufferCount ? b.cmdBufs.data() : nullptr;
                                si.signalSemaphoreCount = (uint32_t)b.sigSems.size();
                                si.pSignalSemaphores = si.signalSemaphoreCount ? b.sigSems.data() : nullptr;
                                if (b.hasTimeline) {
                                    tl.waitSemaphoreValueCount = (uint32_t)b.waitValues.size();
                                    tl.pWaitSemaphoreValues = tl.waitSemaphoreValueCount ? b.waitValues.data() : nullptr;
                                    tl.signalSemaphoreValueCount = (uint32_t)b.sigValues.size();
                                    tl.pSignalSemaphoreValues = tl.signalSemaphoreValueCount ? b.sigValues.data() : nullptr;
                                    si.pNext = &tl;
                                }
                                CfFence* batchFence = (i + 1 == n) ? slotCmd.fence : nullptr;
                                const bool isLast = (i + 1 == n);
                                process_submit_with_coalesce_locked(
                                    q, coal, si, batchFence, slotCmd.ticket, /*allowHoldOpen=*/!isLast);
                                if (dev->lost.load()) {
                                    coal.clear();
                                    break;
                                }
                            }
                            if (!coal.active) {
                                if (dev->hasDeferredItems.load(std::memory_order_relaxed))
                                    cf_seal_and_sweep_deferred(dev, q, false);
                                completedThrough = slotCmd.ticket;
                            }
                        }
                    }
                    if (completedThrough > 0) publish_done(completedThrough);
                } else {
                    // Present command: flush any open coalesced submits first!
                    std::chrono::steady_clock::time_point paceDl{};
                    {
                        std::lock_guard<std::mutex> slk(q->submitMutex);
                        if (!dev->lost.load()) {
                            if (coal.active) {
                                flush_coalesced_locked(q, coal, nullptr, nullptr, 0);
                            }
                            // Clear any earlier timer deadline since cf_present_locked flushes old pendingPresent
                            cf_present_locked(dev, q, slotCmd.sc, slotCmd.imgIdx, slotCmd.slotOwnerGpu,
                                              (uint32_t)slotCmd.presentWaits.size(),
                                              slotCmd.presentWaits.empty() ? nullptr : slotCmd.presentWaits.data(),
                                              /*asyncPacedMode=*/true, &paceDl);
                        } else {
                            coal.clear();
                        }
                    }
                    {
                        std::lock_guard<std::mutex> lk(aw.mtx);
                        if (paceDl != std::chrono::steady_clock::time_point{}) {
                            aw.hasPendingPresentDeadline = true;
                            aw.pendingPresentDeadline = paceDl;
                        } else {
                            aw.hasPendingPresentDeadline = false;
                            aw.oddAwaitingGpu0Submit = false;
                        }
                        if (slotCmd.ticket > aw.doneTicket.load(std::memory_order_relaxed))
                            aw.doneTicket.store(slotCmd.ticket, std::memory_order_release);
                        aw.cvDone.notify_all();
                    }
                }
            }
        }
    });
}

void cf_stop_queue_async_worker(CfQueue* q) {
    if (!q || !q->asyncWorker.active) return;
    cf_drain_async_queue(q, true);
    auto& aw = q->asyncWorker;
    {
        std::lock_guard<std::mutex> lk(aw.mtx);
        aw.stop = true;
    }
    aw.cvWork.notify_all();
    if (aw.thread.joinable()) aw.thread.join();
    aw.active = false;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkQueueSubmit(
    VkQueue queue, uint32_t submitCount, const VkSubmitInfo* pSubmits, VkFence fence) {
    auto* q = reinterpret_cast<CfQueue*>(queue);
    auto* dev = q->dev;
    auto* cfFence = reinterpret_cast<CfFence*>(fence);
    if (dev->lost.load()) return VK_ERROR_DEVICE_LOST;

    // Fast Async Queue Producer Path (zero kernel CS ioctl blocking on Unity's GfxDeviceWorker!)
    if (q->asyncWorker.active && cf_get_config().use_userptr_host) {
        bool allSafePnext = true;
        for (uint32_t i = 0; i < submitCount; ++i) {
            const VkTimelineSemaphoreSubmitInfo* tl = nullptr;
            if (!is_async_safe_submit_pnext(pSubmits[i].pNext, &tl)) {
                allSafePnext = false;
                break;
            }
        }
        if (allSafePnext) {
            auto& aw = q->asyncWorker;
            uint64_t ticket = 0;
            {
                std::unique_lock<std::mutex> alk(aw.mtx);
                aw.cvDone.wait(alk, [&]() {
                    return (aw.submitTicket.load(std::memory_order_relaxed) -
                            aw.doneTicket.load(std::memory_order_relaxed)) < CfQueue::AsyncWorker::kRingSize;
                });
                ticket = aw.submitTicket.load(std::memory_order_relaxed) + 1;
                auto& cmd = aw.ring[(ticket - 1) % CfQueue::AsyncWorker::kRingSize];
                cmd.kind = CfQueue::AsyncCmdKind::Submit;
                cmd.ticket = ticket;
                cmd.fence = cfFence;
                cmd.submits.resize(submitCount);
                for (uint32_t i = 0; i < submitCount; ++i) {
                    const auto& src = pSubmits[i];
                    auto& dst = cmd.submits[i];
                    const VkTimelineSemaphoreSubmitInfo* tl = nullptr;
                    (void)is_async_safe_submit_pnext(src.pNext, &tl);
                    dst.waitSems.assign(src.pWaitSemaphores, src.pWaitSemaphores + src.waitSemaphoreCount);
                    dst.waitStages.assign(src.pWaitDstStageMask, src.pWaitDstStageMask + src.waitSemaphoreCount);
                    dst.cmdBufs.assign(src.pCommandBuffers, src.pCommandBuffers + src.commandBufferCount);
                    dst.sigSems.assign(src.pSignalSemaphores, src.pSignalSemaphores + src.signalSemaphoreCount);
                    dst.hasTimeline = (tl != nullptr);
                    if (tl) {
                        dst.waitValues.assign(tl->pWaitSemaphoreValues,
                                              tl->pWaitSemaphoreValues + tl->waitSemaphoreValueCount);
                        dst.sigValues.assign(tl->pSignalSemaphoreValues,
                                             tl->pSignalSemaphoreValues + tl->signalSemaphoreValueCount);
                    } else {
                        dst.waitValues.clear();
                        dst.sigValues.clear();
                    }

                    for (uint32_t w = 0; w < src.waitSemaphoreCount; ++w)
                        cf_stamp_async_ticket(reinterpret_cast<CfSemaphore*>(src.pWaitSemaphores[w]), q, ticket);
                    for (uint32_t k = 0; k < src.signalSemaphoreCount; ++k)
                        cf_stamp_async_ticket(reinterpret_cast<CfSemaphore*>(src.pSignalSemaphores[k]), q, ticket);
                    for (uint32_t c = 0; c < src.commandBufferCount; ++c) {
                        auto* cb = reinterpret_cast<CfCommandBuffer*>(src.pCommandBuffers[c]);
                        if (!cb) continue;
                        cf_stamp_async_ticket(cb, q, ticket);
                        if (cb->pool) cf_stamp_async_ticket(cb->pool, q, ticket);
                        for (auto* sec : cb->secondaries) {
                            cf_stamp_async_ticket(sec, q, ticket);
                            if (sec->pool) cf_stamp_async_ticket(sec->pool, q, ticket);
                            for (auto* ds : sec->usedDescSets) cf_stamp_async_ticket(ds, q, ticket);
                        }
                        for (auto* dp : cb->usedDescPools) cf_stamp_async_ticket(dp, q, ticket);
                        for (auto* ds : cb->usedDescSets) cf_stamp_async_ticket(ds, q, ticket);
                    }
                }
                if (cfFence) cf_stamp_async_ticket(cfFence, q, ticket);
                aw.submitTicket.store(ticket, std::memory_order_release);
            }
            aw.cvWork.notify_one();
            return dev->lost.load() ? VK_ERROR_DEVICE_LOST : VK_SUCCESS;
        }
    }

    cf_drain_async_queue(q, false);
    std::lock_guard<std::mutex> lock(q->submitMutex);
    if (dev->lost.load()) return VK_ERROR_DEVICE_LOST;
    cf_sync_all_shadow_memories(dev);
    if (submitCount == 0) {
        const VkSubmitInfo* empty[2]{};
        return dispatch_batch(q, empty, cfFence);
    }
    CfCoalesceState syncCoal;
    for (uint32_t i = 0; i < submitCount; ++i) {
        const bool isLast = (i + 1 == submitCount);
        VkResult r = process_submit_with_coalesce_locked(
            q, syncCoal, pSubmits[i], isLast ? cfFence : nullptr, 0, /*allowHoldOpen=*/!isLast);
        if (r != VK_SUCCESS) return r;
    }
    if (syncCoal.active) {
        VkResult r = flush_coalesced_locked(q, syncCoal, nullptr, nullptr, 0);
        if (r != VK_SUCCESS) return r;
    }
    if (dev->hasDeferredItems.load(std::memory_order_relaxed))
        cf_seal_and_sweep_deferred(dev, q, false);
    return dev->lost.load() ? VK_ERROR_DEVICE_LOST : VK_SUCCESS;
}

// =============================================================================
// vkQueueSubmit2 (Synchronization2 — translates cleanly through our router!)
// =============================================================================

VKAPI_ATTR VkResult VKAPI_CALL cf_vkQueueSubmit2(
    VkQueue queue, uint32_t submitCount, const VkSubmitInfo2* pSubmits, VkFence fence) {
    CfArena arena;
    if (submitCount == 0) return cf_vkQueueSubmit(queue, 0, nullptr, fence);

    auto* subs = arena.alloc<VkSubmitInfo>(submitCount);
    for (uint32_t i = 0; i < submitCount; ++i) {
        const auto& s2 = pSubmits[i];
        subs[i] = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
        bool hasTimeline = false;

        if (s2.waitSemaphoreInfoCount > 0) {
            auto* ws = arena.alloc<VkSemaphore>(s2.waitSemaphoreInfoCount);
            auto* wm = arena.alloc<VkPipelineStageFlags>(s2.waitSemaphoreInfoCount);
            for (uint32_t w = 0; w < s2.waitSemaphoreInfoCount; ++w) {
                ws[w] = s2.pWaitSemaphoreInfos[w].semaphore;
                VkPipelineStageFlags2 st = s2.pWaitSemaphoreInfos[w].stageMask;
                wm[w] = st && !(st & ~VkPipelineStageFlags2(0x1FFFFu))
                    ? VkPipelineStageFlags(st) : VkPipelineStageFlags(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
                if (reinterpret_cast<CfSemaphore*>(ws[w])->isTimeline) hasTimeline = true;
            }
            subs[i].waitSemaphoreCount = s2.waitSemaphoreInfoCount;
            subs[i].pWaitSemaphores = ws;
            subs[i].pWaitDstStageMask = wm;
        }
        if (s2.commandBufferInfoCount > 0) {
            auto* cbs = arena.alloc<VkCommandBuffer>(s2.commandBufferInfoCount);
            for (uint32_t c = 0; c < s2.commandBufferInfoCount; ++c)
                cbs[c] = s2.pCommandBufferInfos[c].commandBuffer;
            subs[i].commandBufferCount = s2.commandBufferInfoCount;
            subs[i].pCommandBuffers = cbs;
        }
        if (s2.signalSemaphoreInfoCount > 0) {
            auto* ss = arena.alloc<VkSemaphore>(s2.signalSemaphoreInfoCount);
            for (uint32_t k = 0; k < s2.signalSemaphoreInfoCount; ++k) {
                ss[k] = s2.pSignalSemaphoreInfos[k].semaphore;
                if (reinterpret_cast<CfSemaphore*>(ss[k])->isTimeline) hasTimeline = true;
            }
            subs[i].signalSemaphoreCount = s2.signalSemaphoreInfoCount;
            subs[i].pSignalSemaphores = ss;
        }
        if (hasTimeline) {
            auto* tl = arena.alloc<VkTimelineSemaphoreSubmitInfo>(1);
            *tl = {VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
            if (s2.waitSemaphoreInfoCount > 0) {
                auto* wv = arena.alloc<uint64_t>(s2.waitSemaphoreInfoCount);
                for (uint32_t w = 0; w < s2.waitSemaphoreInfoCount; ++w) wv[w] = s2.pWaitSemaphoreInfos[w].value;
                tl->waitSemaphoreValueCount = s2.waitSemaphoreInfoCount;
                tl->pWaitSemaphoreValues = wv;
            }
            if (s2.signalSemaphoreInfoCount > 0) {
                auto* sv = arena.alloc<uint64_t>(s2.signalSemaphoreInfoCount);
                for (uint32_t k = 0; k < s2.signalSemaphoreInfoCount; ++k) sv[k] = s2.pSignalSemaphoreInfos[k].value;
                tl->signalSemaphoreValueCount = s2.signalSemaphoreInfoCount;
                tl->pSignalSemaphoreValues = sv;
            }
            subs[i].pNext = tl;
        }
    }
    return cf_vkQueueSubmit(queue, submitCount, subs, fence);
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkQueueSubmit2KHR(
    VkQueue queue, uint32_t submitCount, const VkSubmitInfo2* pSubmits, VkFence fence) {
    return cf_vkQueueSubmit2(queue, submitCount, pSubmits, fence);
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkQueueWaitIdle(VkQueue queue) {
    auto* q = reinterpret_cast<CfQueue*>(queue);
    cf_drain_async_queue(q, true);
    std::lock_guard<std::mutex> lock(q->submitMutex);
    if (q->dev->lost.load()) return VK_ERROR_DEVICE_LOST;
    VkResult pending = cf_flush_pending_present(q->dev, q);
    if (pending == VK_ERROR_DEVICE_LOST) return pending;
    for (int g = 0; g < 2; ++g) {
        VkResult r = q->dev->radv[g].vkQueueWaitIdle(q->real[g]);
        if (r != VK_SUCCESS) return cf_device_lost(q->dev, "queue wait idle", g, r);
        cf_advance_queue_completed_serial(q, g, q->submitSerial[g].load());
    }
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkDeviceWaitIdle(VkDevice device) {
    return cf_drain_all_queues_and_deferred(reinterpret_cast<CfDevice*>(device));
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkQueueBindSparse(
    VkQueue queue, uint32_t bindInfoCount, const VkBindSparseInfo* pBindInfo, VkFence fence) {
    auto* q = reinterpret_cast<CfQueue*>(queue);
    auto* dev = q->dev;
    auto* cfFence = reinterpret_cast<CfFence*>(fence);
    cf_drain_async_queue(q, false);
    std::lock_guard<std::mutex> lock(q->submitMutex);
    CfArena arena;
    VkResult res = VK_SUCCESS;
    for (int g = 0; g < 2; ++g) {
        auto* arr = arena.alloc<VkBindSparseInfo>(bindInfoCount);
        for (uint32_t i = 0; i < bindInfoCount; ++i)
            arr[i] = *cf_unwrap_VkBindSparseInfo(arena, &pBindInfo[i], g);
        VkResult r = dev->radv[g].vkQueueBindSparse(q->real[g], bindInfoCount, arr, cfFence ? cfFence->real[g] : VK_NULL_HANDLE);
        if (r != VK_SUCCESS && res == VK_SUCCESS) res = r;
    }
    if (cfFence) cfFence->ownerGpu = -1;
    return res;
}
