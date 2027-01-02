#pragma once

#include <vulkan/vulkan.h>
#include <cstddef>
#include <cstdint>

struct CfDevice;
struct CfQueue;
struct CfSwapchainSlot;
struct CfSdmaEngine;

struct CfSdmaBo {
    void* dev = nullptr;
    void* bo = nullptr;
    void* vaHandle = nullptr;
    uint64_t va = 0;
    uint64_t size = 0;
    void* cpuPtr = nullptr;
};

struct CfSdmaSlot {
    static constexpr uint32_t kMaxStages = 3;
    bool active = false;
    bool everSubmitted = false;
    CfSdmaBo ib[2]{};
    CfSdmaBo vram[2]{};
    CfSdmaBo uptr[2]{};
    uint32_t boList[2] = {0, 0};
    uint32_t soWait[2] = {0, 0};
    uint32_t soStage[2][kMaxStages - 1] = {};
    uint32_t soDone[2] = {0, 0};
    uint32_t numStages = 1;
    uint32_t stageIbByteOff[2][kMaxStages] = {};
    uint32_t stageIbDwords[2][kMaxStages] = {};
    size_t encodedBytes = 0;
};

CfSdmaEngine* cf_sdma_create(CfDevice* dev);
void cf_sdma_destroy(CfSdmaEngine* eng);

bool cf_sdma_init_slot(CfDevice* dev, CfSwapchainSlot& slot, size_t rawBytes);
void cf_sdma_update_slot_bytes(CfDevice* dev, CfSwapchainSlot& slot, size_t copyBytes);
VkResult cf_sdma_submit_handoff(CfDevice* dev, CfQueue* q, CfSwapchainSlot& slot);
bool cf_sdma_is_handoff_ready(CfDevice* dev, const CfSwapchainSlot& slot);
void cf_sdma_destroy_slot(CfDevice* dev, CfSwapchainSlot& slot);
