#include "cf_internal.h"
#include "cf_unwrap_gen.h"
#include <sys/mman.h>
#include <unistd.h>
#include <algorithm>

// =============================================================================
// Async Per-GPU DRM_IOCTL_AMDGPU_CS & Present Worker Helpers
// =============================================================================

uint64_t cf_enqueue_async_submit(CfQueue* q, int g, uint32_t submitCount,
                                 const VkSubmitInfo* pSubmits, VkFence fence) {
    auto& w = q->worker[g];
    CfAsyncTask task;
    task.isPresent = false;
    task.batchCnt = submitCount;
    task.fence = fence;
    if (submitCount > 2) task.heapBatches.resize(submitCount);
    CfAsyncBatch* dstArr = (submitCount <= 2) ? task.inlineBatches : task.heapBatches.data();

    for (uint32_t i = 0; i < submitCount; ++i) {
        const auto& s = pSubmits[i];
        auto& b = dstArr[i];
        b.waitCnt = s.waitSemaphoreCount;
        if (b.waitCnt > 0) {
            if (b.waitCnt <= 8) {
                std::memcpy(b.inlineWaits, s.pWaitSemaphores, b.waitCnt * sizeof(VkSemaphore));
                std::memcpy(b.inlineStages, s.pWaitDstStageMask, b.waitCnt * sizeof(VkPipelineStageFlags));
            } else {
                b.heapWaits.assign(s.pWaitSemaphores, s.pWaitSemaphores + b.waitCnt);
                b.heapStages.assign(s.pWaitDstStageMask, s.pWaitDstStageMask + b.waitCnt);
            }
        }
        b.cbCnt = s.commandBufferCount;
        if (b.cbCnt > 0) {
            if (b.cbCnt <= 8) {
                std::memcpy(b.inlineCbs, s.pCommandBuffers, b.cbCnt * sizeof(VkCommandBuffer));
            } else {
                b.heapCbs.assign(s.pCommandBuffers, s.pCommandBuffers + b.cbCnt);
            }
        }
        b.sigCnt = s.signalSemaphoreCount;
        if (b.sigCnt > 0) {
            if (b.sigCnt <= 8) {
                std::memcpy(b.inlineSigs, s.pSignalSemaphores, b.sigCnt * sizeof(VkSemaphore));
            } else {
                b.heapSigs.assign(s.pSignalSemaphores, s.pSignalSemaphores + b.sigCnt);
            }
        }
        for (auto* pn = reinterpret_cast<const VkBaseInStructure*>(s.pNext); pn; pn = pn->pNext) {
            if (pn->sType == VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO) {
                auto* tl = reinterpret_cast<const VkTimelineSemaphoreSubmitInfo*>(pn);
                b.hasTimeline = true;
                if (b.waitCnt > 0 && tl->pWaitSemaphoreValues) {
                    uint32_t n = std::min(b.waitCnt, tl->waitSemaphoreValueCount);
                    if (b.waitCnt <= 8) {
                        std::memset(b.inlineWaitVals, 0, sizeof(b.inlineWaitVals));
                        std::memcpy(b.inlineWaitVals, tl->pWaitSemaphoreValues, n * sizeof(uint64_t));
                    } else {
                        b.heapWaitVals.assign(b.waitCnt, 0);
                        std::memcpy(b.heapWaitVals.data(), tl->pWaitSemaphoreValues, n * sizeof(uint64_t));
                    }
                }
                if (b.sigCnt > 0 && tl->pSignalSemaphoreValues) {
                    uint32_t n = std::min(b.sigCnt, tl->signalSemaphoreValueCount);
                    if (b.sigCnt <= 8) {
                        std::memset(b.inlineSigVals, 0, sizeof(b.inlineSigVals));
                        std::memcpy(b.inlineSigVals, tl->pSignalSemaphoreValues, n * sizeof(uint64_t));
                    } else {
                        b.heapSigVals.assign(b.sigCnt, 0);
                        std::memcpy(b.heapSigVals.data(), tl->pSignalSemaphoreValues, n * sizeof(uint64_t));
                    }
                }
                break;
            }
        }
    }

    uint64_t seq = 0;
    {
        std::lock_guard<std::mutex> lk(w.mtx);
        seq = ++w.nextSeq;
        task.seq = seq;
        w.queue.push_back(std::move(task));
    }
    w.cvWork.notify_one();
    return seq;
}

uint64_t cf_enqueue_async_present0(CfQueue* q, VkSwapchainKHR realSc0, uint32_t imgIdx,
                                   uint32_t waitCnt, const VkSemaphore* waits) {
    auto& w = q->worker[0];
    CfAsyncTask task;
    task.isPresent = true;
    task.realSwapchain0 = realSc0;
    task.imageIndex = imgIdx;
    task.presentWaitCnt = waitCnt;
    if (waitCnt > 0) {
        if (waitCnt <= 8) {
            std::memcpy(task.inlinePresentWaits, waits, waitCnt * sizeof(VkSemaphore));
        } else {
            task.heapPresentWaits.assign(waits, waits + waitCnt);
        }
    }
    uint64_t seq = 0;
    {
        std::lock_guard<std::mutex> lk(w.mtx);
        seq = ++w.nextSeq;
        task.seq = seq;
        w.queue.push_back(std::move(task));
    }
    w.cvWork.notify_one();
    return seq;
}

void cf_wait_async_dispatched(CfQueue* q, int g, uint64_t targetSeq) {
    if (!q || !q->asyncEnabled || g != 1 || targetSeq == 0) return;
    auto& w = q->worker[1];
    if (w.completedSeq.load(std::memory_order_acquire) >= targetSeq) return;
    std::unique_lock<std::mutex> lk(w.mtx);
    w.cvDone.wait(lk, [&]() { return w.completedSeq.load(std::memory_order_acquire) >= targetSeq; });
}

void cf_drain_async_worker(CfQueue* q, int g) {
    if (!q || !q->asyncEnabled || g != 1) return;
    auto& w = q->worker[1];
    uint64_t target = 0;
    {
        std::lock_guard<std::mutex> lk(w.mtx);
        target = w.nextSeq;
    }
    if (target == 0 || w.completedSeq.load(std::memory_order_acquire) >= target) return;
    std::unique_lock<std::mutex> lk(w.mtx);
    w.cvDone.wait(lk, [&]() { return w.completedSeq.load(std::memory_order_acquire) >= target; });
}

void cf_stop_queue_workers(CfDevice* dev) {
    if (!dev) return;
    for (auto* q : dev->queues) {
        if (!q->asyncEnabled) continue;
        for (int g = 0; g < 2; ++g) {
            auto& w = q->worker[g];
            if (w.thread.joinable()) {
                {
                    std::lock_guard<std::mutex> lk(w.mtx);
                    w.stop = true;
                }
                w.cvWork.notify_all();
                w.thread.join();
            }
        }
        q->asyncEnabled = false;
    }
}

// =============================================================================
// Fences (Per-GPU Ownership Tracking — Zero Heap Allocations!)
// =============================================================================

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
    if (fenceCount == 1) {
        auto* f = reinterpret_cast<CfFence*>(pFences[0]);
        CfQueue* fq = f->lastQueue.load(std::memory_order_acquire);
        if (fq && fq->asyncEnabled) {
            cf_wait_async_dispatched(fq, 0, f->dispatchedSeq[0].load(std::memory_order_acquire));
            cf_wait_async_dispatched(fq, 1, f->dispatchedSeq[1].load(std::memory_order_acquire));
        }
        if (f->ownerGpu.load(std::memory_order_acquire) != -2) {
            cf_wait_queue_serial_done(dev, fq,
                                      f->signaledSerial[0].load(std::memory_order_acquire),
                                      f->signaledSerial[1].load(std::memory_order_acquire));
        }
        f->ownerGpu.store(-2, std::memory_order_release);
        f->virtualSignaled.store(false, std::memory_order_release);
        f->signaledSerial[0].store(0, std::memory_order_release);
        f->signaledSerial[1].store(0, std::memory_order_release);
        f->dispatchedSeq[0].store(0, std::memory_order_release);
        f->dispatchedSeq[1].store(0, std::memory_order_release);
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
        CfQueue* fq = f->lastQueue.load(std::memory_order_acquire);
        if (fq && fq->asyncEnabled) {
            cf_wait_async_dispatched(fq, 0, f->dispatchedSeq[0].load(std::memory_order_acquire));
            cf_wait_async_dispatched(fq, 1, f->dispatchedSeq[1].load(std::memory_order_acquire));
        }
        if (f->ownerGpu.load(std::memory_order_acquire) != -2) {
            cf_wait_queue_serial_done(dev, fq,
                                      f->signaledSerial[0].load(std::memory_order_acquire),
                                      f->signaledSerial[1].load(std::memory_order_acquire));
        }
        f->ownerGpu.store(-2, std::memory_order_release);
        f->virtualSignaled.store(false, std::memory_order_release);
        f->signaledSerial[0].store(0, std::memory_order_release);
        f->signaledSerial[1].store(0, std::memory_order_release);
        f->dispatchedSeq[0].store(0, std::memory_order_release);
        f->dispatchedSeq[1].store(0, std::memory_order_release);
        f0[i] = f->real[0];
        f1[i] = f->real[1];
    }
    VkResult r0 = dev->radv[0].vkResetFences(dev->real[0], fenceCount, f0);
    VkResult r1 = (dev->mode == CfMode::SINGLE) ? VK_SUCCESS : dev->radv[1].vkResetFences(dev->real[1], fenceCount, f1);
    return (r0 != VK_SUCCESS) ? r0 : r1;
}

static inline bool is_fence_dispatched_on_gpu(const CfFence* f, int g) {
    CfQueue* fq = f->lastQueue.load(std::memory_order_acquire);
    uint64_t dseq = f->dispatchedSeq[g].load(std::memory_order_acquire);
    if (fq && fq->asyncEnabled && dseq > 0 &&
        fq->worker[g].completedSeq.load(std::memory_order_acquire) < dseq) {
        return false;
    }
    return true;
}

static inline void ensure_fence_dispatched_on_gpu(const CfFence* f, int g) {
    CfQueue* fq = f->lastQueue.load(std::memory_order_acquire);
    if (fq && fq->asyncEnabled) {
        cf_wait_async_dispatched(fq, g, f->dispatchedSeq[g].load(std::memory_order_acquire));
    }
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkGetFenceStatus(VkDevice device, VkFence fence) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    auto* f = reinterpret_cast<CfFence*>(fence);
    if (f->virtualSignaled.load(std::memory_order_acquire)) return VK_SUCCESS;
    int og = f->ownerGpu.load(std::memory_order_acquire);
    if (og == 0) {
        if (!is_fence_dispatched_on_gpu(f, 0)) return VK_NOT_READY;
        VkResult r = dev->radv[0].vkGetFenceStatus(dev->real[0], f->real[0]);
        if (r == VK_SUCCESS) mark_fence_completed(f, 0);
        return r;
    }
    if (og == 1) {
        if (!is_fence_dispatched_on_gpu(f, 1)) return VK_NOT_READY;
        VkResult r = dev->radv[1].vkGetFenceStatus(dev->real[1], f->real[1]);
        if (r == VK_SUCCESS) mark_fence_completed(f, 1);
        return r;
    }
    if (og == -1) {
        if (!is_fence_dispatched_on_gpu(f, 0) || !is_fence_dispatched_on_gpu(f, 1))
            return VK_NOT_READY;
        VkResult r0 = dev->radv[0].vkGetFenceStatus(dev->real[0], f->real[0]);
        if (r0 == VK_SUCCESS) mark_fence_completed(f, 0);
        if (r0 != VK_SUCCESS) return r0;
        VkResult r1 = dev->radv[1].vkGetFenceStatus(dev->real[1], f->real[1]);
        if (r1 == VK_SUCCESS) mark_fence_completed(f, 1);
        return r1;
    }
    return VK_NOT_READY;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkWaitForFences(
    VkDevice device, uint32_t fenceCount, const VkFence* pFences, VkBool32 waitAll, uint64_t timeout) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    if (fenceCount == 1) {
        auto* f = reinterpret_cast<CfFence*>(pFences[0]);
        if (f->virtualSignaled.load(std::memory_order_acquire)) return VK_SUCCESS;
        int og = f->ownerGpu.load(std::memory_order_acquire);
        if (og == 0 || og == -2) {
            ensure_fence_dispatched_on_gpu(f, 0);
            VkResult r = dev->radv[0].vkWaitForFences(dev->real[0], 1, &f->real[0], VK_TRUE, timeout);
            if (r == VK_SUCCESS) mark_fence_completed(f, 0);
            return r;
        }
        if (og == 1) {
            ensure_fence_dispatched_on_gpu(f, 1);
            VkResult r = dev->radv[1].vkWaitForFences(dev->real[1], 1, &f->real[1], VK_TRUE, timeout);
            if (r == VK_SUCCESS) mark_fence_completed(f, 1);
            return r;
        }
        ensure_fence_dispatched_on_gpu(f, 0);
        ensure_fence_dispatched_on_gpu(f, 1);
        VkResult r0 = dev->radv[0].vkWaitForFences(dev->real[0], 1, &f->real[0], VK_TRUE, timeout);
        if (r0 != VK_SUCCESS) return r0;
        mark_fence_completed(f, 0);
        VkResult r1 = dev->radv[1].vkWaitForFences(dev->real[1], 1, &f->real[1], VK_TRUE, timeout);
        if (r1 == VK_SUCCESS) mark_fence_completed(f, 1);
        return r1;
    }

    VkFence f0Stack[16], f1Stack[16];
    CfFence* w0Stack[16];
    CfFence* w1Stack[16];
    CfArena arena;
    VkFence* f0 = (fenceCount <= 16) ? f0Stack : arena.alloc<VkFence>(fenceCount);
    VkFence* f1 = (fenceCount <= 16) ? f1Stack : arena.alloc<VkFence>(fenceCount);
    CfFence** w0 = (fenceCount <= 16) ? w0Stack : arena.alloc<CfFence*>(fenceCount);
    CfFence** w1 = (fenceCount <= 16) ? w1Stack : arena.alloc<CfFence*>(fenceCount);
    uint32_t c0 = 0, c1 = 0;

    for (uint32_t i = 0; i < fenceCount; ++i) {
        auto* f = reinterpret_cast<CfFence*>(pFences[i]);
        if (f->virtualSignaled.load(std::memory_order_acquire)) {
            if (!waitAll) return VK_SUCCESS;
            continue;
        }
        int og = f->ownerGpu.load(std::memory_order_acquire);
        if (og == 0) { ensure_fence_dispatched_on_gpu(f, 0); f0[c0] = f->real[0]; w0[c0++] = f; }
        else if (og == 1) { ensure_fence_dispatched_on_gpu(f, 1); f1[c1] = f->real[1]; w1[c1++] = f; }
        else if (og == -1) {
            ensure_fence_dispatched_on_gpu(f, 0);
            ensure_fence_dispatched_on_gpu(f, 1);
            f0[c0] = f->real[0]; w0[c0++] = f; f1[c1] = f->real[1]; w1[c1++] = f;
        }
        else { ensure_fence_dispatched_on_gpu(f, 0); f0[c0] = f->real[0]; w0[c0++] = f; }
    }
    if (c0 == 0 && c1 == 0) return VK_SUCCESS;

    if (waitAll) {
        if (c0 > 0) {
            VkResult r = dev->radv[0].vkWaitForFences(dev->real[0], c0, f0, VK_TRUE, timeout);
            if (r != VK_SUCCESS) return r;
            for (uint32_t i = 0; i < c0; ++i) mark_fence_completed(w0[i], 0);
        }
        if (c1 > 0) {
            VkResult r = dev->radv[1].vkWaitForFences(dev->real[1], c1, f1, VK_TRUE, timeout);
            if (r != VK_SUCCESS) return r;
            for (uint32_t i = 0; i < c1; ++i) mark_fence_completed(w1[i], 1);
        }
        return VK_SUCCESS;
    } else {
        auto mark_signaled_subsets = [&]() {
            for (uint32_t i = 0; i < c0; ++i) {
                if (dev->radv[0].vkGetFenceStatus(dev->real[0], f0[i]) == VK_SUCCESS)
                    mark_fence_completed(w0[i], 0);
            }
            for (uint32_t i = 0; i < c1; ++i) {
                if (dev->radv[1].vkGetFenceStatus(dev->real[1], f1[i]) == VK_SUCCESS)
                    mark_fence_completed(w1[i], 1);
            }
        };
        if (c0 > 0 && c1 == 0) {
            VkResult r = dev->radv[0].vkWaitForFences(dev->real[0], c0, f0, VK_FALSE, timeout);
            if (r == VK_SUCCESS) mark_signaled_subsets();
            return r;
        }
        if (c0 == 0 && c1 > 0) {
            VkResult r = dev->radv[1].vkWaitForFences(dev->real[1], c1, f1, VK_FALSE, timeout);
            if (r == VK_SUCCESS) mark_signaled_subsets();
            return r;
        }
        // Mixed GPU0 + GPU1 waitAll==VK_FALSE: poll both fairly in 250us slices so neither GPU can starve the wait!
        if (dev->radv[0].vkWaitForFences(dev->real[0], c0, f0, VK_FALSE, 0) == VK_SUCCESS ||
            dev->radv[1].vkWaitForFences(dev->real[1], c1, f1, VK_FALSE, 0) == VK_SUCCESS) {
            mark_signaled_subsets();
            return VK_SUCCESS;
        }
        if (timeout == 0) return VK_TIMEOUT;
        auto start = std::chrono::steady_clock::now();
        constexpr uint64_t kSliceNs = 250000ULL;
        while (true) {
            uint64_t elapsedNs = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - start).count();
            if (timeout != UINT64_MAX && elapsedNs >= timeout) return VK_TIMEOUT;
            uint64_t rem = (timeout == UINT64_MAX) ? kSliceNs : std::min<uint64_t>(timeout - elapsedNs, kSliceNs);
            if (dev->radv[0].vkWaitForFences(dev->real[0], c0, f0, VK_FALSE, rem) == VK_SUCCESS ||
                dev->radv[1].vkWaitForFences(dev->real[1], c1, f1, VK_FALSE, rem) == VK_SUCCESS) {
                mark_signaled_subsets();
                return VK_SUCCESS;
            }
        }
    }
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
                s->lastTimelineValue = st->initialValue;
            }
        }
    }

    VkExportSemaphoreCreateInfo esci{VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO};
    esci.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
    esci.pNext = pCreateInfo->pNext;

    VkSemaphoreCreateInfo sci = *pCreateInfo;
    if (!s->isTimeline) {
        sci.pNext = &esci;
        s->exportableSyncFd = true;
    }

    for (int g = 0; g < 2; ++g) {
        VkResult r = dev->radv[g].vkCreateSemaphore(dev->real[g], &sci, pAllocator, &s->real[g]);
        if (r != VK_SUCCESS && s->exportableSyncFd) {
            s->exportableSyncFd = false;
            r = dev->radv[g].vkCreateSemaphore(dev->real[g], pCreateInfo, pAllocator, &s->real[g]);
        }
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
    auto* s = reinterpret_cast<CfSemaphore*>(semaphore);
    uint64_t v0 = 0, v1 = 0;
    VkResult r0 = dev->radv[0].vkGetSemaphoreCounterValue(dev->real[0], s->real[0], &v0);
    VkResult r1 = dev->radv[1].vkGetSemaphoreCounterValue(dev->real[1], s->real[1], &v1);
    if (s->ownerGpu == 0) *pValue = v0;
    else if (s->ownerGpu == 1) *pValue = v1;
    else *pValue = std::max(v0, v1);
    return (r0 != VK_SUCCESS) ? r0 : r1;
}
VKAPI_ATTR VkResult VKAPI_CALL cf_vkGetSemaphoreCounterValueKHR(VkDevice d, VkSemaphore s, uint64_t* v) {
    return cf_vkGetSemaphoreCounterValue(d, s, v);
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkWaitSemaphores(
    VkDevice device, const VkSemaphoreWaitInfo* pWaitInfo, uint64_t timeout) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    CfArena arena;
    uint32_t cnt = pWaitInfo->semaphoreCount;
    auto* s0 = arena.alloc<VkSemaphore>(cnt);
    auto* s1 = arena.alloc<VkSemaphore>(cnt);
    auto* v0 = arena.alloc<uint64_t>(cnt);
    auto* v1 = arena.alloc<uint64_t>(cnt);
    uint32_t c0 = 0, c1 = 0;
    for (uint32_t i = 0; i < cnt; ++i) {
        auto* s = reinterpret_cast<CfSemaphore*>(pWaitInfo->pSemaphores[i]);
        if (s->ownerGpu == 1) { s1[c1] = s->real[1]; v1[c1++] = pWaitInfo->pValues[i]; }
        else if (s->ownerGpu == 0) { s0[c0] = s->real[0]; v0[c0++] = pWaitInfo->pValues[i]; }
        else {
            s0[c0] = s->real[0]; v0[c0++] = pWaitInfo->pValues[i];
            s1[c1] = s->real[1]; v1[c1++] = pWaitInfo->pValues[i];
        }
    }
    if (c0 > 0) {
        VkSemaphoreWaitInfo wi = *pWaitInfo;
        wi.semaphoreCount = c0; wi.pSemaphores = s0; wi.pValues = v0;
        VkResult r = dev->radv[0].vkWaitSemaphores(dev->real[0], &wi, timeout);
        if (r != VK_SUCCESS) return r;
    }
    if (c1 > 0) {
        VkSemaphoreWaitInfo wi = *pWaitInfo;
        wi.semaphoreCount = c1; wi.pSemaphores = s1; wi.pValues = v1;
        VkResult r = dev->radv[1].vkWaitSemaphores(dev->real[1], &wi, timeout);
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
    s->ownerGpu = -1;
    s->lastTimelineValue = pSignalInfo->value;
    VkResult res = VK_SUCCESS;
    for (int g = 0; g < 2; ++g) {
        VkSemaphoreSignalInfo si = *pSignalInfo;
        si.semaphore = s->real[g];
        VkResult r = dev->radv[g].vkSignalSemaphore(dev->real[g], &si);
        if (r != VK_SUCCESS && res == VK_SUCCESS) res = r;
    }
    return res;
}
VKAPI_ATTR VkResult VKAPI_CALL cf_vkSignalSemaphoreKHR(VkDevice d, const VkSemaphoreSignalInfo* si) {
    return cf_vkSignalSemaphore(d, si);
}

// =============================================================================
// Cross-GPU SYNC_FD Semaphore Bridge Helper
// =============================================================================

bool cf_bridge_semaphore_to_gpu(CfDevice* dev, CfSemaphore* s, int dstGpu) {
    int srcGpu = 1 - dstGpu;
    if (!s->exportableSyncFd || s->isTimeline) return false;
    VkSemaphoreGetFdInfoKHR gf{VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR};
    gf.semaphore = s->real[srcGpu];
    gf.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
    int sfd = -1;
    if (dev->radv[srcGpu].vkGetSemaphoreFdKHR(dev->real[srcGpu], &gf, &sfd) != VK_SUCCESS)
        return false;

    VkImportSemaphoreFdInfoKHR imp{VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR};
    imp.semaphore = s->real[dstGpu];
    imp.flags = VK_SEMAPHORE_IMPORT_TEMPORARY_BIT;
    imp.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
    imp.fd = sfd;
    if (dev->radv[dstGpu].vkImportSemaphoreFdKHR(dev->real[dstGpu], &imp) != VK_SUCCESS) {
        if (sfd >= 0) close(sfd);
        return false;
    }
    s->ownerGpu = dstGpu;
    dev->telemetry.crossGpuSemBridges.fetch_add(1, std::memory_order_relaxed);
    return true;
}

// =============================================================================
// Optional Inter-Frame Render Target Hazard Sync (Userptr Staging Bounce)
// =============================================================================

bool cf_sync_image_hazard(CfDevice* dev, CfQueue* q, CfImage* img, int srcGpu, int dstGpu) {
    if (!img || img->isSwapchain || srcGpu == dstGpu) return false;
    cf_drain_async_worker(q, 0);
    cf_drain_async_worker(q, 1);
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
                                        bool& hasMidFrameUploads, bool& touchesSwapOut) {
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

    // Pure transfer / setup CB (no draws, no dispatches, doesn't target swapchain):
    // - If it writes ONLY to shared userptr RAM (and no DEVICE_LOCAL buffers/images), run on ONE GPU
    //   so lagging peer GPU never DMA-overwrites shared RAM pages out-of-order!
    // - Otherwise broadcast to BOTH GPUs so static/streamed VRAM assets land on both!
    if (!anyDraw && !anySwap) {
        if (dev->mode == CfMode::AFR && anySharedHostWrite && !anyDeviceLocalTransfer) {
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
    if (!anySwap && !dev->activeSwapchain && !anySharedHostWrite) {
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

VKAPI_ATTR VkResult VKAPI_CALL cf_vkQueueSubmit(
    VkQueue queue, uint32_t submitCount, const VkSubmitInfo* pSubmits, VkFence fence) {
    auto* q = reinterpret_cast<CfQueue*>(queue);
    auto* dev = q->dev;
    auto* cfFence = reinterpret_cast<CfFence*>(fence);

    std::lock_guard<std::mutex> lock(q->submitMutex);

    // Sync any non-userptr shadow fallback host memory under submitMutex before GPU execution (fast skip if empty)
    cf_sync_all_shadow_memories(dev);

    if (submitCount == 0) {
        if (cfFence) {
            bool attach1 = (dev->mode != CfMode::SINGLE && dev->hasPeer &&
                            (q->hasUnfencedWork[1] || q->submitSerial[1].load(std::memory_order_acquire) > q->completedSerial[1].load(std::memory_order_acquire)));
            cfFence->virtualSignaled.store(false, std::memory_order_release);
            cfFence->lastQueue.store(q, std::memory_order_release);
            cfFence->ownerGpu.store(attach1 ? -1 : 0, std::memory_order_release);
            cfFence->signaledSerial[0].store(q->submitSerial[0].load(std::memory_order_acquire), std::memory_order_release);
            cfFence->signaledSerial[1].store(attach1 ? q->submitSerial[1].load(std::memory_order_acquire) : 0, std::memory_order_release);
            q->hasUnfencedWork[0] = false;
            if (q->asyncEnabled) {
                cfFence->dispatchedSeq[0].store(0, std::memory_order_release);
                if (attach1) {
                    q->hasUnfencedWork[1] = false;
                    uint64_t s1 = cf_enqueue_async_submit(q, 1, 0, nullptr, cfFence->real[1]);
                    cfFence->dispatchedSeq[1].store(s1, std::memory_order_release);
                } else {
                    cfFence->dispatchedSeq[1].store(0, std::memory_order_release);
                }
                VkResult r0 = dev->radv[0].vkQueueSubmit(q->real[0], 0, nullptr, cfFence->real[0]);
                return r0;
            }
            cfFence->dispatchedSeq[0].store(0, std::memory_order_release);
            cfFence->dispatchedSeq[1].store(0, std::memory_order_release);
            VkResult r0 = dev->radv[0].vkQueueSubmit(q->real[0], 0, nullptr, cfFence->real[0]);
            VkResult r1 = VK_SUCCESS;
            if (attach1) {
                q->hasUnfencedWork[1] = false;
                r1 = dev->radv[1].vkQueueSubmit(q->real[1], 0, nullptr, cfFence->real[1]);
            }
            return (r0 != VK_SUCCESS) ? r0 : r1;
        }
        return VK_SUCCESS;
    }

    // Pre-compute next hardware submit serials per GPU so CB/Pool/DescPool stamps stay exact!
    uint64_t nextSer[2] = {
        q->submitSerial[0].load(std::memory_order_acquire) + 1,
        q->submitSerial[1].load(std::memory_order_acquire) + 1
    };
    auto stamp_cb_usage = [&](CfCommandBuffer* cb, int g, bool isPrimaryExec, int8_t queryOwnerTag) {
        cb->lastQueue.store(q, std::memory_order_release);
        cb->lastSubmitSerial[g].store(nextSer[g], std::memory_order_release);
        if (cb->pool) {
            cb->pool->lastQueue.store(q, std::memory_order_release);
            cb->pool->lastSubmitSerial[g].store(nextSer[g], std::memory_order_release);
        }
        for (auto* secPool : cb->usedCmdPools) {
            secPool->lastQueue.store(q, std::memory_order_release);
            secPool->lastSubmitSerial[g].store(nextSer[g], std::memory_order_release);
        }
        for (auto* dp : cb->usedDescPools) {
            dp->lastQueue.store(q, std::memory_order_release);
            dp->lastSubmitSerial[g].store(nextSer[g], std::memory_order_release);
        }
        if (isPrimaryExec) {
            for (const auto& wq : cb->writtenQueries) {
                if (!wq.pool) continue;
                for (uint32_t i = 0; i < wq.count && (wq.first + i) < wq.pool->queryCount; ++i) {
                    wq.pool->ownerGpu[wq.first + i].store(queryOwnerTag, std::memory_order_release);
                }
            }
        }
    };

    // Zero-heap-alloc CfArena-backed submit builder (stack fast-path for up to 4KB!)
    CfArena arena;
    // Max possible batches per GPU is 2 * submitCount (e.g. primary submit + peer upload mirror)
    VkSubmitInfo* vkSubs[2] = {
        arena.alloc<VkSubmitInfo>(submitCount * 2),
        arena.alloc<VkSubmitInfo>(submitCount * 2),
    };
    uint32_t vkSubCnt[2] = {0, 0};

    for (uint32_t sIdx = 0; sIdx < submitCount; ++sIdx) {
        const VkSubmitInfo& si = pSubmits[sIdx];
        bool broadcastBoth = false;
        int targetGpu = 0;
        bool hasMidFrameUploads = false;
        bool touchesSwap = false;
        decide_batch_routing(dev, si, broadcastBoth, targetGpu, hasMidFrameUploads, touchesSwap);

        // SMOOTH AFR OVERLAP PACING:
        // Flush pending odd Frame N right BEFORE even Frame N+1's swapchain pass (AFTER all of
        // Frame N+1's offscreen 3D/shadow/HDR submits are already queued on q->real[0]!).
        // Prevents Frame N and Frame N+1 from presenting 10us apart back-to-back (eliminating visual stutter)
        // while preserving full dual-GPU overlap across all offscreen 3D passes!
        if (touchesSwap && !broadcastBoth && targetGpu == 0 &&
            dev->activeSwapchain && dev->activeSwapchain->hasPendingOddPresent) {
            if (vkSubCnt[0] > 0) {
                dev->radv[0].vkQueueSubmit(q->real[0], vkSubCnt[0], vkSubs[0], VK_NULL_HANDLE);
                vkSubCnt[0] = 0;
            }
            cf_flush_pending_present(dev, q);
        }

        if (broadcastBoth) {
            dev->telemetry.broadcastSubmits.fetch_add(1, std::memory_order_relaxed);
            // Pre-bridge any non-WSI single-GPU queue wait semaphores via SYNC_FD so BOTH GPUs wait properly!
            // IMPORTANT: WSI acquire semaphores (sem->isWsiAcquire) MUST NOT call vkGetSemaphoreFdKHR
            // (X11/Wayland WSI acquire semaphores have no kernel fence until submitted to GPU0, and in SFR
            // GPU1 renders into peerSwapImage1 guarded by copyDoneFence0, so only GPU0 waits on WSI acquire!).
            if (si.waitSemaphoreCount > 0) {
                for (uint32_t w = 0; w < si.waitSemaphoreCount; ++w) {
                    auto* sem = reinterpret_cast<CfSemaphore*>(si.pWaitSemaphores[w]);
                    if (sem->pendingNoWait || sem->isWsiAcquire) continue;
                    if (sem->ownerGpu == 0 || sem->ownerGpu == 1) {
                        int srcG = sem->ownerGpu;
                        int dstG = 1 - srcG;
                        cf_drain_async_worker(q, srcG);
                        if (cf_bridge_semaphore_to_gpu(dev, sem, dstG)) {
                            sem->ownerGpu = -1; // valid on BOTH GPUs!
                        } else {
                            dev->radv[srcG].vkQueueWaitIdle(q->real[srcG]);
                        }
                    }
                }
            }
            for (int g = 0; g < 2; ++g) {
                VkSubmitInfo& dst = vkSubs[g][vkSubCnt[g]++];
                dst = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
                dst.pNext = si.pNext ? cf_unwrap_pnext(arena, si.pNext, g) : nullptr;

                if (si.waitSemaphoreCount > 0) {
                    auto* ws = arena.alloc<VkSemaphore>(si.waitSemaphoreCount);
                    auto* st = arena.alloc<VkPipelineStageFlags>(si.waitSemaphoreCount);
                    uint32_t wc = 0;
                    for (uint32_t w = 0; w < si.waitSemaphoreCount; ++w) {
                        auto* sem = reinterpret_cast<CfSemaphore*>(si.pWaitSemaphores[w]);
                        if (sem->pendingNoWait) {
                            if (g == 1) sem->pendingNoWait = false;
                            continue;
                        }
                        if (sem->ownerGpu == g || sem->ownerGpu == -1) {
                            ws[wc] = sem->real[g];
                            st[wc] = si.pWaitDstStageMask[w];
                            wc++;
                        }
                        if (g == 1) {
                            sem->isWsiAcquire = false;
                            if (!sem->isTimeline) sem->ownerGpu = -2;
                        }
                    }
                    dst.waitSemaphoreCount = wc;
                    dst.pWaitSemaphores = wc ? ws : nullptr;
                    dst.pWaitDstStageMask = wc ? st : nullptr;
                }
                if (si.commandBufferCount > 0) {
                    auto* cbs = arena.alloc<VkCommandBuffer>(si.commandBufferCount);
                    for (uint32_t c = 0; c < si.commandBufferCount; ++c) {
                        auto* cb = reinterpret_cast<CfCommandBuffer*>(si.pCommandBuffers[c]);
                        cbs[c] = cb->real[g];
                        stamp_cb_usage(cb, g, g == 0, -1);
                    }
                    dst.commandBufferCount = si.commandBufferCount;
                    dst.pCommandBuffers = cbs;
                }
                if (si.signalSemaphoreCount > 0) {
                    auto* ss = arena.alloc<VkSemaphore>(si.signalSemaphoreCount);
                    for (uint32_t k = 0; k < si.signalSemaphoreCount; ++k)
                        ss[k] = reinterpret_cast<CfSemaphore*>(si.pSignalSemaphores[k])->real[g];
                    dst.signalSemaphoreCount = si.signalSemaphoreCount;
                    dst.pSignalSemaphores = ss;
                }
            }
            for (uint32_t k = 0; k < si.signalSemaphoreCount; ++k) {
                auto* sem = reinterpret_cast<CfSemaphore*>(si.pSignalSemaphores[k]);
                sem->ownerGpu = -1;
                sem->pendingNoWait = false;
                sem->isWsiAcquire = false;
            }
        } else {
            int g = targetGpu;
            int peer = 1 - g;

            if (dev->trackHazards) {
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

            VkSubmitInfo& dst = vkSubs[g][vkSubCnt[g]++];
            dst = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
            dst.pNext = si.pNext ? cf_unwrap_pnext(arena, si.pNext, g) : nullptr;

            if (si.waitSemaphoreCount > 0) {
                auto* ws = arena.alloc<VkSemaphore>(si.waitSemaphoreCount);
                auto* st = arena.alloc<VkPipelineStageFlags>(si.waitSemaphoreCount);
                uint32_t wc = 0;
                for (uint32_t w = 0; w < si.waitSemaphoreCount; ++w) {
                    auto* sem = reinterpret_cast<CfSemaphore*>(si.pWaitSemaphores[w]);
                    if (sem->pendingNoWait) {
                        sem->pendingNoWait = false;
                        continue;
                    }
                    if (sem->ownerGpu == peer) {
                        cf_drain_async_worker(q, peer);
                        if (sem->isWsiAcquire && peer == 0) {
                            // Convert GPU0 WSI acquire wait into an exportable kernel fence via 0-CB submit!
                            VkPipelineStageFlags wStage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
                            VkSubmitInfo wsiFlush{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                            wsiFlush.waitSemaphoreCount = 1;
                            wsiFlush.pWaitSemaphores = &sem->real[0];
                            wsiFlush.pWaitDstStageMask = &wStage;
                            wsiFlush.signalSemaphoreCount = 1;
                            wsiFlush.pSignalSemaphores = &dev->hazardSem[0];
                            sem->isWsiAcquire = false;
                            if (dev->radv[0].vkQueueSubmit(q->real[0], 1, &wsiFlush, VK_NULL_HANDLE) == VK_SUCCESS) {
                                VkSemaphoreGetFdInfoKHR gf{VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR};
                                gf.semaphore = dev->hazardSem[0];
                                gf.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
                                int sfd = -1;
                                if (dev->radv[0].vkGetSemaphoreFdKHR(dev->real[0], &gf, &sfd) == VK_SUCCESS) {
                                    VkImportSemaphoreFdInfoKHR imp{VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR};
                                    imp.semaphore = sem->real[1];
                                    imp.flags = VK_SEMAPHORE_IMPORT_TEMPORARY_BIT;
                                    imp.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
                                    imp.fd = sfd;
                                    if (dev->radv[1].vkImportSemaphoreFdKHR(dev->real[1], &imp) == VK_SUCCESS) {
                                        sem->ownerGpu = 1;
                                    } else {
                                        if (sfd >= 0) close(sfd);
                                        dev->radv[0].vkQueueWaitIdle(q->real[0]);
                                        continue;
                                    }
                                } else {
                                    dev->radv[0].vkQueueWaitIdle(q->real[0]);
                                    continue;
                                }
                            } else {
                                continue;
                            }
                        } else if (!cf_bridge_semaphore_to_gpu(dev, sem, g)) {
                            dev->radv[peer].vkQueueWaitIdle(q->real[peer]);
                            continue;
                        }
                    }
                    sem->isWsiAcquire = false;
                    if (!sem->isTimeline) sem->ownerGpu = -2;
                    ws[wc] = sem->real[g];
                    st[wc] = si.pWaitDstStageMask[w];
                    wc++;
                }
                dst.waitSemaphoreCount = wc;
                dst.pWaitSemaphores = wc ? ws : nullptr;
                dst.pWaitDstStageMask = wc ? st : nullptr;
            }
            if (si.commandBufferCount > 0) {
                auto* cbs = arena.alloc<VkCommandBuffer>(si.commandBufferCount);
                for (uint32_t c = 0; c < si.commandBufferCount; ++c) {
                    auto* cb = reinterpret_cast<CfCommandBuffer*>(si.pCommandBuffers[c]);
                    cbs[c] = cb->real[g];
                    stamp_cb_usage(cb, g, true, (int8_t)g);
                }
                dst.commandBufferCount = si.commandBufferCount;
                dst.pCommandBuffers = cbs;
            }
            if (si.signalSemaphoreCount > 0) {
                auto* ss = arena.alloc<VkSemaphore>(si.signalSemaphoreCount);
                for (uint32_t k = 0; k < si.signalSemaphoreCount; ++k) {
                    auto* sem = reinterpret_cast<CfSemaphore*>(si.pSignalSemaphores[k]);
                    ss[k] = sem->real[g];
                    sem->ownerGpu = g;
                    sem->pendingNoWait = false;
                    sem->isWsiAcquire = false;
                }
                dst.signalSemaphoreCount = si.signalSemaphoreCount;
                dst.pSignalSemaphores = ss;
            }

            // Mirror lazy mid-frame asset uploads & non-RT texture barriers onto peer GPU!
            // Strictly checks uploadCbHasCmds[peer] (reset every vkBeginCommandBuffer) so stale CBs NEVER run!
            if (hasMidFrameUploads && si.commandBufferCount > 0) {
                auto* upCbs = arena.alloc<VkCommandBuffer>(si.commandBufferCount);
                uint32_t upCnt = 0;
                for (uint32_t c = 0; c < si.commandBufferCount; ++c) {
                    auto* cb = reinterpret_cast<CfCommandBuffer*>(si.pCommandBuffers[c]);
                    if (cb->uploadCbHasCmds[peer] && cb->uploadCb[peer]) {
                        upCbs[upCnt++] = cb->uploadCb[peer];
                        stamp_cb_usage(cb, peer, false, (int8_t)g);
                    }
                }
                if (upCnt > 0) {
                    dev->telemetry.uploadMirrors.fetch_add(1, std::memory_order_relaxed);
                    VkSubmitInfo& upDst = vkSubs[peer][vkSubCnt[peer]++];
                    upDst = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
                    upDst.commandBufferCount = upCnt;
                    upDst.pCommandBuffers = upCbs;
                }
            }
        }
    }

    // Advance submitSerial for GPUs that actually receive batches
    uint64_t finalSer[2] = {
        q->submitSerial[0].load(std::memory_order_acquire),
        q->submitSerial[1].load(std::memory_order_acquire)
    };
    for (int g = 0; g < 2; ++g) {
        if (vkSubCnt[g] > 0) {
            finalSer[g] = nextSer[g];
            q->submitSerial[g].store(finalSer[g], std::memory_order_release);
        }
    }

    // CRITICAL AFR HARDWARE SAFETY:
    // If a prior submit in this frame (with fence == NULL) broadcast work or mirrored uploadCb
    // onto GPU `peer`, then `q->hasUnfencedWork[peer]` is true! When the app later attaches a
    // frameFence to its render submit on `targetGpu`, we MUST ALSO attach `cfFence->real[peer]`
    // via a 0-submit fence signal on `q->real[peer]`! Otherwise vkWaitForFences returns before
    // `peer` finishes the frame's CommandPool/DescriptorPool/StagingBuffer, causing instant
    // GCN 1.0 IB corruption / VM fault storm on vkResetCommandPool!
    VkFence realFence[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    bool needEmptyFence[2] = {false, false};
    if (cfFence) {
        cfFence->virtualSignaled.store(false, std::memory_order_release);
        cfFence->lastQueue.store(q, std::memory_order_release);
        bool attach[2] = { vkSubCnt[0] > 0, vkSubCnt[1] > 0 };
        if (dev->mode != CfMode::SINGLE && dev->hasPeer) {
            for (int g = 0; g < 2; ++g) {
                bool peerInFlight = (finalSer[g] > q->completedSerial[g].load(std::memory_order_acquire));
                if (!attach[g] && (q->hasUnfencedWork[g] || peerInFlight)) {
                    attach[g] = true;
                    needEmptyFence[g] = true;
                }
            }
        }
        if (attach[0] && attach[1]) {
            cfFence->ownerGpu.store(-1, std::memory_order_release);
            realFence[0] = cfFence->real[0];
            realFence[1] = cfFence->real[1];
            cfFence->signaledSerial[0].store(finalSer[0], std::memory_order_release);
            cfFence->signaledSerial[1].store(finalSer[1], std::memory_order_release);
            q->hasUnfencedWork[0] = false;
            q->hasUnfencedWork[1] = false;
        } else if (attach[0]) {
            cfFence->ownerGpu.store(0, std::memory_order_release);
            realFence[0] = cfFence->real[0];
            cfFence->signaledSerial[0].store(finalSer[0], std::memory_order_release);
            cfFence->signaledSerial[1].store(0, std::memory_order_release);
            q->hasUnfencedWork[0] = false;
        } else if (attach[1]) {
            cfFence->ownerGpu.store(1, std::memory_order_release);
            realFence[1] = cfFence->real[1];
            cfFence->signaledSerial[0].store(0, std::memory_order_release);
            cfFence->signaledSerial[1].store(finalSer[1], std::memory_order_release);
            q->hasUnfencedWork[1] = false;
        } else {
            cfFence->ownerGpu.store(-2, std::memory_order_release);
            cfFence->virtualSignaled.store(true, std::memory_order_release);
            cfFence->signaledSerial[0].store(0, std::memory_order_release);
            cfFence->signaledSerial[1].store(0, std::memory_order_release);
        }
    } else {
        for (int g = 0; g < 2; ++g) {
            if (vkSubCnt[g] > 0) q->hasUnfencedWork[g] = true;
        }
    }

    if (q->asyncEnabled) {
        if (cfFence) {
            cfFence->dispatchedSeq[0].store(0, std::memory_order_release);
            cfFence->dispatchedSeq[1].store(0, std::memory_order_release);
        }
        // Kick GPU1 async worker FIRST so GPU1's DRM_IOCTL_AMDGPU_CS runs on Core B simultaneously
        // while this thread executes GPU0's DRM_IOCTL_AMDGPU_CS on Core A!
        if (vkSubCnt[1] > 0) {
            uint64_t seq1 = cf_enqueue_async_submit(q, 1, vkSubCnt[1], vkSubs[1], realFence[1]);
            if (cfFence && realFence[1]) cfFence->dispatchedSeq[1].store(seq1, std::memory_order_release);
        } else if (needEmptyFence[1]) {
            uint64_t seq1 = cf_enqueue_async_submit(q, 1, 0, nullptr, realFence[1]);
            if (cfFence && realFence[1]) cfFence->dispatchedSeq[1].store(seq1, std::memory_order_release);
        }
        VkResult r0 = VK_SUCCESS;
        if (vkSubCnt[0] > 0) {
            r0 = dev->radv[0].vkQueueSubmit(q->real[0], vkSubCnt[0], vkSubs[0], realFence[0]);
        } else if (needEmptyFence[0]) {
            r0 = dev->radv[0].vkQueueSubmit(q->real[0], 0, nullptr, realFence[0]);
        }
        if (dev->hasDeferredItems.load(std::memory_order_relaxed)) {
            cf_seal_and_sweep_deferred(dev, q, false);
        }
        return r0;
    }

    if (cfFence) {
        cfFence->dispatchedSeq[0].store(0, std::memory_order_release);
        cfFence->dispatchedSeq[1].store(0, std::memory_order_release);
    }
    VkResult res = VK_SUCCESS;
    for (int g = 0; g < 2; ++g) {
        if (vkSubCnt[g] > 0) {
            VkResult r = dev->radv[g].vkQueueSubmit(q->real[g], vkSubCnt[g], vkSubs[g], realFence[g]);
            if (r != VK_SUCCESS && res == VK_SUCCESS) res = r;
        } else if (needEmptyFence[g]) {
            VkResult r = dev->radv[g].vkQueueSubmit(q->real[g], 0, nullptr, realFence[g]);
            if (r != VK_SUCCESS && res == VK_SUCCESS) res = r;
        }
    }
    if (dev->hasDeferredItems.load(std::memory_order_relaxed)) {
        cf_seal_and_sweep_deferred(dev, q, false);
    }
    return res;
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
                wm[w] = st ? (VkPipelineStageFlags)(st & 0x1FFFFu) : (VkPipelineStageFlags)VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
                if (wm[w] == 0) wm[w] = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
                if (s2.pWaitSemaphoreInfos[w].value != 0) hasTimeline = true;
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
                if (s2.pSignalSemaphoreInfos[k].value != 0) hasTimeline = true;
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
    std::lock_guard<std::mutex> lock(q->submitMutex);
    cf_flush_pending_present(q->dev, q);
    cf_drain_async_worker(q, 0);
    cf_drain_async_worker(q, 1);
    uint64_t s0 = q->submitSerial[0].load(std::memory_order_acquire);
    uint64_t s1 = q->submitSerial[1].load(std::memory_order_acquire);
    VkResult r0 = q->dev->radv[0].vkQueueWaitIdle(q->real[0]);
    VkResult r1 = q->dev->radv[1].vkQueueWaitIdle(q->real[1]);
    cf_advance_queue_completed_serial(q, 0, s0);
    cf_advance_queue_completed_serial(q, 1, s1);
    q->hasUnfencedWork[0] = false;
    q->hasUnfencedWork[1] = false;
    return (r0 != VK_SUCCESS) ? r0 : r1;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkDeviceWaitIdle(VkDevice device) {
    auto* dev = reinterpret_cast<CfDevice*>(device);
    cf_drain_all_queues_and_deferred(dev);
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL cf_vkQueueBindSparse(
    VkQueue queue, uint32_t bindInfoCount, const VkBindSparseInfo* pBindInfo, VkFence fence) {
    auto* q = reinterpret_cast<CfQueue*>(queue);
    auto* dev = q->dev;
    auto* cfFence = reinterpret_cast<CfFence*>(fence);
    std::lock_guard<std::mutex> lock(q->submitMutex);
    cf_drain_async_worker(q, 0);
    cf_drain_async_worker(q, 1);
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
