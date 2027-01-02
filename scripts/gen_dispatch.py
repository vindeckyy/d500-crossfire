#!/usr/bin/env python3
"""
Code generator for d500-crossfire Virtual Dual-GPU Vulkan ICD.
Parses Khronos vk.xml and generates:
  1. cf_radv_dispatch.h  - RADV instance/device dispatch tables & loaders
  2. cf_unwrap_gen.h     - Fast CfArena struct & pNext handle unwrappers
  3. cf_mirror_gen.cpp   - Exhaustive mirrored Vulkan wrappers & proc lookup tables
"""

import os
import sys
import xml.etree.ElementTree as ET
from collections import OrderedDict

# Platform defines we compile with on Linux
ENABLED_PLATFORMS = {"", None, "xlib", "xcb", "wayland"}

# Extensions / features we support in our generated tables (core 1.0-1.3 + Linux WSI + common KHR/EXT)
BLOCKED_EXTS = {
    "VK_KHR_buffer_device_address",
    "VK_EXT_buffer_device_address",
    "VK_EXT_descriptor_buffer",
    "VK_KHR_acceleration_structure",
    "VK_KHR_ray_tracing_pipeline",
    "VK_KHR_ray_query",
    "VK_KHR_deferred_host_operations",
    "VK_NV_ray_tracing",
    "VK_KHR_video_queue",
    "VK_KHR_video_decode_queue",
    "VK_KHR_video_encode_queue",
    "VK_KHR_video_decode_h264",
    "VK_KHR_video_decode_h265",
    "VK_KHR_video_decode_av1",
    "VK_KHR_video_encode_h264",
    "VK_KHR_video_encode_h265",
    "VK_KHR_video_encode_av1",
    "VK_EXT_opacity_micromap",
    "VK_EXT_device_generated_commands",
    "VK_NV_device_generated_commands",
    "VK_KHR_pipeline_binary",
    "VK_KHR_cooperative_matrix",
    "VK_ARM_tensors",
    "VK_NV_optical_flow",
    "VK_EXT_shader_object",
}

# Handle types that are NOT wrapped (passed through directly to GPU0 / RADV)
PASSTHROUGH_HANDLES = {
    "VkSurfaceKHR",
    "VkDisplayKHR",
    "VkDisplayModeKHR",
    "VkDebugReportCallbackEXT",
    "VkDebugUtilsMessengerEXT",
    "VkPerformanceConfigurationINTEL",
}

DISPATCHABLE_HANDLES = {
    "VkInstance",
    "VkPhysicalDevice",
    "VkDevice",
    "VkQueue",
    "VkCommandBuffer",
}

# Functions implemented by hand in src/*.cpp (generator declares them and routes lookup tables to them!)
HAND_WRITTEN = {
    # Global / Instance
    "vkEnumerateInstanceVersion",
    "vkEnumerateInstanceExtensionProperties",
    "vkEnumerateInstanceLayerProperties",
    "vkCreateInstance",
    "vkDestroyInstance",
    "vkGetInstanceProcAddr",
    "vkGetDeviceProcAddr",
    "vkEnumeratePhysicalDevices",
    "vkEnumeratePhysicalDeviceGroups",
    "vkEnumeratePhysicalDeviceGroupsKHR",
    "vkGetPhysicalDeviceProperties",
    "vkGetPhysicalDeviceProperties2",
    "vkGetPhysicalDeviceProperties2KHR",
    "vkGetPhysicalDeviceFeatures",
    "vkGetPhysicalDeviceFeatures2",
    "vkGetPhysicalDeviceFeatures2KHR",
    "vkGetPhysicalDeviceMemoryProperties",
    "vkGetPhysicalDeviceMemoryProperties2",
    "vkGetPhysicalDeviceMemoryProperties2KHR",
    "vkEnumerateDeviceExtensionProperties",
    "vkEnumerateDeviceLayerProperties",
    "vkCreateDevice",
    "vkDestroyDevice",
    "vkGetDeviceQueue",
    "vkGetDeviceQueue2",
    # WSI Surface
    "vkGetPhysicalDeviceSurfaceSupportKHR",
    "vkGetPhysicalDeviceSurfaceCapabilitiesKHR",
    "vkGetPhysicalDeviceSurfaceCapabilities2KHR",
    "vkGetPhysicalDeviceSurfaceCapabilities2EXT",
    "vkGetPhysicalDeviceSurfaceFormatsKHR",
    "vkGetPhysicalDeviceSurfaceFormats2KHR",
    "vkGetPhysicalDeviceSurfacePresentModesKHR",
    "vkCreateWaylandSurfaceKHR",
    "vkGetPhysicalDeviceWaylandPresentationSupportKHR",
    "vkCreateXcbSurfaceKHR",
    "vkGetPhysicalDeviceXcbPresentationSupportKHR",
    "vkCreateXlibSurfaceKHR",
    "vkGetPhysicalDeviceXlibPresentationSupportKHR",
    "vkCreateHeadlessSurfaceEXT",
    "vkDestroySurfaceKHR",
    # Memory
    "vkAllocateMemory",
    "vkFreeMemory",
    "vkSetDeviceMemoryPriorityEXT",
    "vkMapMemory",
    "vkMapMemory2",
    "vkMapMemory2KHR",
    "vkUnmapMemory",
    "vkUnmapMemory2",
    "vkUnmapMemory2KHR",
    "vkFlushMappedMemoryRanges",
    "vkInvalidateMappedMemoryRanges",
    "vkGetDeviceMemoryCommitment",
    # Swapchain
    "vkCreateSwapchainKHR",
    "vkDestroySwapchainKHR",
    "vkGetSwapchainImagesKHR",
    "vkAcquireNextImageKHR",
    "vkAcquireNextImage2KHR",
    "vkQueuePresentKHR",
    "vkGetDeviceGroupPresentCapabilitiesKHR",
    "vkGetDeviceGroupSurfacePresentModesKHR",
    "vkGetPhysicalDevicePresentRectanglesKHR",
    # Sync & Queue
    "vkGetEventStatus",
    "vkCreateFence",
    "vkDestroyFence",
    "vkResetFences",
    "vkGetFenceStatus",
    "vkWaitForFences",
    "vkCreateSemaphore",
    "vkDestroySemaphore",
    "vkGetSemaphoreCounterValue",
    "vkGetSemaphoreCounterValueKHR",
    "vkWaitSemaphores",
    "vkWaitSemaphoresKHR",
    "vkSignalSemaphore",
    "vkSignalSemaphoreKHR",
    "vkQueueSubmit",
    "vkQueueSubmit2",
    "vkQueueSubmit2KHR",
    "vkQueueWaitIdle",
    "vkDeviceWaitIdle",
    "vkQueueBindSparse",
    # Resources with metadata / special handling
    "vkCreateSampler",
    "vkCreateBuffer",
    "vkDestroyBuffer",
    "vkCreateImage",
    "vkDestroyImage",
    "vkCreateImageView",
    "vkDestroyImageView",
    "vkCreateFramebuffer",
    "vkDestroyFramebuffer",
    "vkCreateRenderPass",
    "vkCreateRenderPass2",
    "vkCreateRenderPass2KHR",
    "vkDestroyRenderPass",
    "vkCreateGraphicsPipelines",
    "vkCreateComputePipelines",
    "vkDestroyPipeline",
    "vkCreateDescriptorSetLayout",
    "vkDestroyDescriptorSetLayout",
    "vkCreatePipelineLayout",
    "vkDestroyPipelineLayout",
    "vkCreateDescriptorPool",
    "vkDestroyDescriptorPool",
    "vkResetDescriptorPool",
    "vkAllocateDescriptorSets",
    "vkFreeDescriptorSets",
    "vkUpdateDescriptorSets",
    "vkCreateDescriptorUpdateTemplate",
    "vkCreateDescriptorUpdateTemplateKHR",
    "vkDestroyDescriptorUpdateTemplate",
    "vkDestroyDescriptorUpdateTemplateKHR",
    "vkUpdateDescriptorSetWithTemplate",
    "vkUpdateDescriptorSetWithTemplateKHR",
    "vkBindBufferMemory",
    "vkBindBufferMemory2",
    "vkBindBufferMemory2KHR",
    "vkBindImageMemory",
    "vkBindImageMemory2",
    "vkBindImageMemory2KHR",
    "vkGetBufferMemoryRequirements",
    "vkGetBufferMemoryRequirements2",
    "vkGetBufferMemoryRequirements2KHR",
    "vkGetImageMemoryRequirements",
    "vkGetImageMemoryRequirements2",
    "vkGetImageMemoryRequirements2KHR",
    "vkGetDeviceBufferMemoryRequirements",
    "vkGetDeviceBufferMemoryRequirementsKHR",
    "vkGetDeviceImageMemoryRequirements",
    "vkGetDeviceImageMemoryRequirementsKHR",
    "vkCreateQueryPool",
    "vkDestroyQueryPool",
    "vkResetQueryPool",
    "vkResetQueryPoolEXT",
    "vkGetQueryPoolResults",
    "vkCmdResetQueryPool",
    "vkCmdBeginQuery",
    "vkCmdEndQuery",
    "vkCmdCopyQueryPoolResults",
    "vkCmdWriteTimestamp",
    "vkCmdWriteTimestamp2",
    "vkCmdWriteTimestamp2KHR",
    "vkCmdSetEvent",
    "vkCmdSetEvent2",
    "vkCmdSetEvent2KHR",
    "vkCmdResetEvent",
    "vkCmdResetEvent2",
    "vkCmdResetEvent2KHR",
    "vkCmdWaitEvents",
    "vkCmdWaitEvents2",
    "vkCmdWaitEvents2KHR",
    "vkGetPipelineCacheData",
    "vkMergePipelineCaches",
    # Command pools & buffers
    "vkCreateCommandPool",
    "vkDestroyCommandPool",
    "vkResetCommandPool",
    "vkTrimCommandPool",
    "vkTrimCommandPoolKHR",
    "vkAllocateCommandBuffers",
    "vkFreeCommandBuffers",
    "vkResetCommandBuffer",
    "vkBeginCommandBuffer",
    "vkEndCommandBuffer",
    # Special Command Buffer hooks (AFR upload splitter + SFR scissor clamping + hazards)
    "vkCmdBeginRenderPass",
    "vkCmdBeginRenderPass2",
    "vkCmdBeginRenderPass2KHR",
    "vkCmdEndRenderPass",
    "vkCmdEndRenderPass2",
    "vkCmdEndRenderPass2KHR",
    "vkCmdNextSubpass",
    "vkCmdNextSubpass2",
    "vkCmdNextSubpass2KHR",
    "vkCmdBeginRendering",
    "vkCmdBeginRenderingKHR",
    "vkCmdEndRendering",
    "vkCmdEndRenderingKHR",
    "vkCmdSetScissor",
    "vkCmdSetScissorWithCount",
    "vkCmdSetScissorWithCountEXT",
    "vkCmdSetViewport",
    "vkCmdSetStencilReference",
    "vkCmdSetStencilCompareMask",
    "vkCmdSetStencilWriteMask",
    "vkCmdSetDepthBias",
    "vkCmdSetBlendConstants",
    "vkCmdSetLineWidth",
    "vkCmdSetVertexInputEXT",
    "vkCmdClearAttachments",
    "vkCmdBindPipeline",
    "vkCmdBindVertexBuffers",
    "vkCmdBindIndexBuffer",
    "vkCmdPushConstants",
    "vkCmdBeginTransformFeedbackEXT",
    "vkCmdEndTransformFeedbackEXT",
    "vkCmdBindDescriptorSets",
    "vkCmdBindDescriptorSets2",
    "vkCmdBindDescriptorSets2KHR",
    "vkCmdPushDescriptorSet",
    "vkCmdPushDescriptorSetKHR",
    "vkCmdPushDescriptorSetWithTemplate",
    "vkCmdPushDescriptorSetWithTemplateKHR",
    "vkCmdDraw",
    "vkCmdDrawIndexed",
    "vkCmdDrawIndirect",
    "vkCmdDrawIndexedIndirect",
    "vkCmdDrawIndirectCount",
    "vkCmdDrawIndirectCountKHR",
    "vkCmdDrawIndirectCountAMD",
    "vkCmdDrawIndexedIndirectCount",
    "vkCmdDrawIndexedIndirectCountKHR",
    "vkCmdDrawIndexedIndirectCountAMD",
    "vkCmdDrawMultiEXT",
    "vkCmdDrawMultiIndexedEXT",
    "vkCmdDispatch",
    "vkCmdDispatchIndirect",
    "vkCmdDispatchBase",
    "vkCmdDispatchBaseKHR",
    "vkCmdCopyBuffer",
    "vkCmdCopyBuffer2",
    "vkCmdCopyBuffer2KHR",
    "vkCmdCopyImage",
    "vkCmdCopyImage2",
    "vkCmdCopyImage2KHR",
    "vkCmdBlitImage",
    "vkCmdBlitImage2",
    "vkCmdBlitImage2KHR",
    "vkCmdCopyBufferToImage",
    "vkCmdCopyBufferToImage2",
    "vkCmdCopyBufferToImage2KHR",
    "vkCmdCopyImageToBuffer",
    "vkCmdCopyImageToBuffer2",
    "vkCmdCopyImageToBuffer2KHR",
    "vkCmdUpdateBuffer",
    "vkCmdFillBuffer",
    "vkCmdClearColorImage",
    "vkCmdClearDepthStencilImage",
    "vkCmdResolveImage",
    "vkCmdResolveImage2",
    "vkCmdResolveImage2KHR",
    "vkCmdPipelineBarrier",
    "vkCmdPipelineBarrier2",
    "vkCmdPipelineBarrier2KHR",
    "vkCmdExecuteCommands",
    # Debug utils / markers (GPU0 pass-through or mirror)
    "vkSetDebugUtilsObjectNameEXT",
    "vkSetDebugUtilsObjectTagEXT",
    "vkDebugMarkerSetObjectNameEXT",
    "vkDebugMarkerSetObjectTagEXT",
    # Private data (safe wrapper-keyed slot map; never pass Cf* ptrs into RADV vk_object_base!)
    "vkCreatePrivateDataSlot",
    "vkCreatePrivateDataSlotEXT",
    "vkDestroyPrivateDataSlot",
    "vkDestroyPrivateDataSlotEXT",
    "vkSetPrivateData",
    "vkSetPrivateDataEXT",
    "vkGetPrivateData",
    "vkGetPrivateDataEXT",
}


def parse_type_text(elem):
    """Extract full C parameter declaration, base type name, pointer depth, constness."""
    type_el = elem.find("type")
    name_el = elem.find("name")
    base_type = type_el.text.strip() if type_el is not None else ""
    var_name = name_el.text.strip() if name_el is not None else ""
    # Reconstruct full text skipping comment tags
    parts = []
    if elem.text:
        parts.append(elem.text)
    for child in elem:
        if child.tag == "comment":
            if child.tail:
                parts.append(child.tail)
            continue
        parts.append("".join(child.itertext()))
        if child.tail:
            parts.append(child.tail)
    full = " ".join("".join(parts).split())
    # Count '*' between type and name
    before_name = full.rsplit(var_name, 1)[0] if var_name else full
    ptr_depth = before_name.count("*")
    is_const = "const" in before_name
    is_array = "[" in full and "]" in full
    array_size = None
    if is_array:
        array_size = full[full.index("[") + 1 : full.index("]")].strip()
    return {
        "full": full,
        "type": base_type,
        "name": var_name,
        "ptr": ptr_depth,
        "const": is_const,
        "is_array": is_array,
        "array_size": array_size,
        "len": elem.attrib.get("len", ""),
        "optional": elem.attrib.get("optional", ""),
        "values": elem.attrib.get("values", ""),
    }


def main():
    if len(sys.argv) < 3:
        print("Usage: gen_dispatch.py <path/to/vk.xml> <out_dir>")
        sys.exit(1)
    vk_xml_path = sys.argv[1]
    out_dir = sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)

    tree = ET.parse(vk_xml_path)
    root = tree.getroot()

    # 1. Collect all handle types
    all_handles = set()
    handle_aliases = {}
    for t in root.findall("./types/type"):
        if t.attrib.get("category") == "handle":
            if "alias" in t.attrib:
                name = t.attrib["name"]
                all_handles.add(name)
                handle_aliases[name] = t.attrib["alias"]
            else:
                name_el = t.find("name")
                if name_el is not None:
                    all_handles.add(name_el.text.strip())

    wrapped_handles = all_handles - PASSTHROUGH_HANDLES - DISPATCHABLE_HANDLES

    # 2. Collect all structs (only vulkan API, enabled platforms)
    structs = OrderedDict()
    struct_aliases = {}
    for t in root.findall("./types/type"):
        if t.attrib.get("category") != "struct":
            continue
        api = t.attrib.get("api", "vulkan")
        if "vulkan" not in api.split(","):
            continue
        name = t.attrib["name"]
        if "alias" in t.attrib:
            struct_aliases[name] = t.attrib["alias"]
            continue
        members = []
        stype_val = None
        for m in t.findall("member"):
            mapi = m.attrib.get("api", "vulkan")
            if "vulkan" not in mapi.split(","):
                continue
            info = parse_type_text(m)
            if info["name"] == "sType" and info["values"]:
                stype_val = info["values"]
            members.append(info)
        structs[name] = {
            "name": name,
            "members": members,
            "stype": stype_val,
            "structextends": t.attrib.get("structextends", ""),
        }

    # 3. Collect enabled commands & structs from features (1.0 - 1.3) and Linux/core extensions
    enabled_cmds = OrderedDict()
    enabled_types = set()

    for feat in root.findall("./feature"):
        api = feat.attrib.get("api", "vulkan")
        if "vulkan" not in api.split(","):
            continue
        num = float(feat.attrib.get("number", "1.0"))
        if num > 1.35:  # RADV Tahiti exposes Vulkan 1.3; we also include 1.4 KHR/core promos via exts
            pass
        for req in feat.findall("require"):
            rapi = req.attrib.get("api", "vulkan")
            if "vulkan" not in rapi.split(","):
                continue
            for c in req.findall("command"):
                enabled_cmds[c.attrib["name"]] = ("core", feat.attrib["name"])
            for ty in req.findall("type"):
                enabled_types.add(ty.attrib["name"])

    ext_platforms = {}
    for ext in root.findall("./extensions/extension"):
        ename = ext.attrib["name"]
        supported = ext.attrib.get("supported", "")
        if "vulkan" not in supported.split(","):
            continue
        if ename in BLOCKED_EXTS:
            continue
        plat = ext.attrib.get("platform", None)
        if plat not in ENABLED_PLATFORMS:
            continue
        # Skip vendor-specific non-AMD/non-standard extensions that RADV doesn't implement (NV, QCOM, ARM, HUAWEI, etc.)
        prefix = ename.split("_")[1] if "_" in ename else ""
        if prefix not in ("KHR", "EXT", "AMD", "VALVE", "MESA", "GOOGLE"):
            continue
        ext_platforms[ename] = plat
        for req in ext.findall("require"):
            rapi = req.attrib.get("api", "vulkan")
            if "vulkan" not in rapi.split(","):
                continue
            for c in req.findall("command"):
                enabled_cmds.setdefault(c.attrib["name"], ("ext", ename))
            for ty in req.findall("type"):
                enabled_types.add(ty.attrib["name"])

    # 4. Parse all commands & aliases
    commands = OrderedDict()
    cmd_aliases = {}
    for c in root.findall("./commands/command"):
        api = c.attrib.get("api", "vulkan")
        if "vulkan" not in api.split(","):
            continue
        if "alias" in c.attrib:
            cname = c.attrib["name"]
            cmd_aliases[cname] = c.attrib["alias"]
            continue
        proto = c.find("proto")
        if proto is None:
            continue
        cname = proto.find("name").text.strip()
        ret_type = proto.find("type").text.strip()
        params = []
        for p in c.findall("param"):
            papi = p.attrib.get("api", "vulkan")
            if "vulkan" not in papi.split(","):
                continue
            params.append(parse_type_text(p))
        commands[cname] = {
            "name": cname,
            "ret": ret_type,
            "params": params,
        }

    # Resolve aliases for enabled commands
    resolved_cmds = OrderedDict()
    for cname in enabled_cmds:
        target = cname
        while target in cmd_aliases:
            target = cmd_aliases[target]
        if target in commands:
            resolved_cmds[cname] = {
                "name": cname,
                "canonical": target,
                "ret": commands[target]["ret"],
                "params": commands[target]["params"],
                "origin": enabled_cmds[cname],
            }

    # Classify commands: global, instance, physdev, device
    global_cmds = {"vkCreateInstance", "vkEnumerateInstanceExtensionProperties",
                   "vkEnumerateInstanceLayerProperties", "vkEnumerateInstanceVersion"}
    inst_cmds = OrderedDict()
    physdev_cmds = OrderedDict()
    dev_cmds = OrderedDict()

    for cname, info in resolved_cmds.items():
        if cname in global_cmds:
            continue
        if not info["params"]:
            continue
        p0 = info["params"][0]["type"]
        if p0 == "VkInstance":
            inst_cmds[cname] = info
        elif p0 == "VkPhysicalDevice":
            physdev_cmds[cname] = info
        elif p0 in ("VkDevice", "VkQueue", "VkCommandBuffer"):
            dev_cmds[cname] = info

    # 5. Compute transitive handle-containing structs (fixed-point)
    def resolve_struct(sname):
        while sname in struct_aliases:
            sname = struct_aliases[sname]
        return sname

    # Only include structs that are in enabled_types or referenced by enabled commands
    needed_structs = set()
    def mark_type(tname):
        tname = resolve_struct(tname)
        if tname in needed_structs or tname not in structs:
            return
        needed_structs.add(tname)
        for m in structs[tname]["members"]:
            mark_type(m["type"])

    for info in list(dev_cmds.values()) + list(inst_cmds.values()) + list(physdev_cmds.values()):
        for p in info["params"]:
            mark_type(p["type"])
    for tname in list(enabled_types):
        rt = resolve_struct(tname)
        if rt in structs:
            # Include pNext structs that extend needed structs too
            if structs[rt]["structextends"]:
                mark_type(rt)

    # Check which structs contain wrapped handles (directly or transitively)
    # Note: we do NOT unwrap pure pNext structs unless they contain handles directly/transitively!
    has_handle = {}
    for sname in needed_structs:
        has_handle[sname] = False

    def is_wrapped_handle_type(t):
        return t in wrapped_handles or t in ("VkCommandBuffer", "VkQueue", "VkDevice")

    changed = True
    while changed:
        changed = False
        for sname in needed_structs:
            if has_handle[sname]:
                continue
            for m in structs[sname]["members"]:
                mt = resolve_struct(m["type"])
                if is_wrapped_handle_type(mt) or (mt in has_handle and has_handle[mt]):
                    has_handle[sname] = True
                    changed = True
                    break

    # Also track which structs have a pNext member that could carry a handle-containing extension struct
    pnext_handle_structs = []
    for sname in sorted(needed_structs):
        s = structs[sname]
        if has_handle[sname] and s["stype"] and s["structextends"]:
            # Ensure it's not a weird platform-guarded or unsupported struct
            if any(bad in sname for bad in ("Win32", "Android", "Metal", "IOS", "MacOS", "Fuchsia", "DirectFB", "Screen", "GGP", "Vi", "NV", "QCOM", "ARM", "HUAWEI", "OHOS", "Sci", "Video", "OpticalFlow", "Tensor", "CuFunction", "CuModule", "Cuda", "Micromap", "AccelerationStructure", "RayTracing", "IndirectCommands", "DescriptorBuffer", "ShaderCreate", "PipelineBinary")):
                continue
            pnext_handle_structs.append(sname)

    # Filter structs we generate unwrappers for: avoid platform/unsupported structs
    def is_safe_struct(sname):
        if sname not in structs:
            return False
        if sname == "VkDescriptorBufferInfo":
            return True
        if sname in ("VkBaseInStructure", "VkBaseOutStructure"):
            return False
        if any(bad in sname for bad in ("Win32", "Android", "Metal", "IOS", "MacOS", "Fuchsia", "DirectFB", "ScreenSurface", "GGP", "ViSurface", "NV", "QCOM", "ARM", "HUAWEI", "OHOS", "SciSync", "SciBuf", "Video", "OpticalFlow", "Tensor", "CuFunction", "CuModule", "Cuda", "Micromap", "AccelerationStructure", "RayTracing", "IndirectCommands", "DescriptorBuffer", "ShaderCreate", "PipelineBinary", "DataGraph", "Partitioned", "Cluster", "Gpa")):
            return False
        return True

    def is_safe_cmd(cname, info):
        if any(bad in cname for bad in ("Win32", "Android", "Metal", "IOS", "MacOS", "Fuchsia", "DirectFB", "ScreenSurface", "GGP", "ViSurface", "NV", "QCOM", "ARM", "HUAWEI", "OHOS", "SciSync", "SciBuf", "Video", "OpticalFlow", "Tensor", "CuFunction", "CuModule", "Cuda", "Micromap", "AccelerationStructure", "RayTracing", "IndirectCommands", "DescriptorBuffer", "ShaderEXT", "ShadersEXT", "PipelineBinary", "DataGraph", "Partitioned", "Cluster", "TileMemory", "ExternalComputeQueue", "AntiLag", "Gpa", "XlibDisplay", "RandROutput")):
            return False
        for p in info["params"]:
            rt = resolve_struct(p["type"])
            if rt in structs and not is_safe_struct(rt):
                return False
        return True

    inst_cmds = OrderedDict((k, v) for k, v in inst_cmds.items() if is_safe_cmd(k, v))
    physdev_cmds = OrderedDict((k, v) for k, v in physdev_cmds.items() if is_safe_cmd(k, v))
    dev_cmds = OrderedDict((k, v) for k, v in dev_cmds.items() if is_safe_cmd(k, v))

    # =========================================================================
    # FILE 1: cf_radv_dispatch.h
    # =========================================================================
    with open(os.path.join(out_dir, "cf_radv_dispatch.h"), "w") as f:
        f.write("// AUTO-GENERATED by scripts/gen_dispatch.py from vk.xml — DO NOT EDIT\n")
        f.write("#pragma once\n")
        f.write("#define VK_USE_PLATFORM_WAYLAND_KHR\n")
        f.write("#define VK_USE_PLATFORM_XCB_KHR\n")
        f.write("#define VK_USE_PLATFORM_XLIB_KHR\n")
        f.write("#include <vulkan/vulkan.h>\n")
        f.write("#include <vulkan/vk_icd.h>\n\n")

        # Instance + PhysDev dispatch table
        f.write("struct RadvInstanceDispatch {\n")
        all_inst_like = OrderedDict()
        for k in list(inst_cmds.keys()) + list(physdev_cmds.keys()):
            all_inst_like[k] = True
        for extra in [
            "vkGetDeviceProcAddr",
            "vkGetPhysicalDeviceExternalBufferProperties",
            "vkGetPhysicalDeviceExternalSemaphoreProperties",
            "vkGetPhysicalDeviceImageFormatProperties2",
        ]:
            all_inst_like[extra] = True
        for cname in all_inst_like:
            f.write(f"    PFN_{cname} {cname} = nullptr;\n")
        f.write("};\n\n")

        f.write("inline void cf_load_radv_instance_dispatch(RadvInstanceDispatch& d, PFN_vkGetInstanceProcAddr gipa, VkInstance inst) {\n")
        for cname in all_inst_like:
            f.write(f'    d.{cname} = (PFN_{cname})gipa(inst, "{cname}");\n')
        for cname, target in cmd_aliases.items():
            if cname in all_inst_like and target in all_inst_like:
                f.write(f'    if (!d.{cname} && d.{target}) d.{cname} = d.{target};\n')
                f.write(f'    if (!d.{target} && d.{cname}) d.{target} = d.{cname};\n')
        f.write("}\n\n")

        # Device dispatch table
        f.write("struct RadvDeviceDispatch {\n")
        all_dev_like = OrderedDict()
        for k in dev_cmds.keys():
            all_dev_like[k] = True
        for extra in [
            "vkGetMemoryFdKHR",
            "vkGetMemoryFdPropertiesKHR",
            "vkGetSemaphoreFdKHR",
            "vkImportSemaphoreFdKHR",
        ]:
            all_dev_like[extra] = True
        for cname in all_dev_like:
            f.write(f"    PFN_{cname} {cname} = nullptr;\n")
        f.write("};\n\n")

        f.write("inline void cf_load_radv_device_dispatch(RadvDeviceDispatch& d, PFN_vkGetDeviceProcAddr gdpa, VkDevice dev) {\n")
        for cname in all_dev_like:
            f.write(f'    d.{cname} = (PFN_{cname})gdpa(dev, "{cname}");\n')
        for cname, target in cmd_aliases.items():
            if cname in all_dev_like and target in all_dev_like:
                f.write(f'    if (!d.{cname} && d.{target}) d.{cname} = d.{target};\n')
                f.write(f'    if (!d.{target} && d.{cname}) d.{target} = d.{cname};\n')
        f.write("}\n")

    # =========================================================================
    # FILE 2: cf_unwrap_gen.h
    # =========================================================================
    unwrap_structs = [s for s in needed_structs if is_safe_struct(s) and (has_handle[s] or any(m["name"] == "pNext" for m in structs[s]["members"]))]
    # Topologically sort unwrap_structs by member dependencies
    visited = set()
    ordered_structs = []
    def topo(s):
        if s in visited:
            return
        visited.add(s)
        for m in structs[s]["members"]:
            mt = resolve_struct(m["type"])
            if mt in structs and is_safe_struct(mt) and (has_handle.get(mt, False) or any(mm["name"] == "pNext" for mm in structs[mt]["members"])):
                topo(mt)
        ordered_structs.append(s)
    for s in unwrap_structs:
        topo(s)

    def unwrap_handle_expr(tname, expr, gpu_expr):
        if tname == "VkDevice":
            return f"cf_unwrap_device({expr}, {gpu_expr})"
        if tname == "VkQueue":
            return f"cf_unwrap_queue({expr}, {gpu_expr})"
        if tname == "VkCommandBuffer":
            return f"cf_unwrap_cb({expr}, {gpu_expr})"
        return f"cf_unwrap_handle({expr}, {gpu_expr})"

    def member_needs_unwrap(m):
        mt = resolve_struct(m["type"])
        if m["name"] == "pNext":
            return True
        if is_wrapped_handle_type(mt):
            return True
        if mt in has_handle and has_handle[mt] and is_safe_struct(mt):
            return True
        return False

    # Refine which structs actually need cloning
    # (A struct with ONLY pNext and no direct handle still needs cloning ONLY if src->pNext != nullptr)
    with open(os.path.join(out_dir, "cf_unwrap_gen.h"), "w") as f:
        f.write("// AUTO-GENERATED by scripts/gen_dispatch.py from vk.xml — DO NOT EDIT\n")
        f.write("#pragma once\n")
        f.write('#include "cf_internal.h"\n\n')
        f.write("inline const void* cf_unwrap_pnext(CfArena& arena, const void* pNext, int gpu);\n\n")

        # Forward declarations
        for sname in ordered_structs:
            f.write(f"inline const {sname}* cf_unwrap_{sname}(CfArena& arena, const {sname}* src, int gpu);\n")
        f.write("\n")

        # Helper to unwrap handle arrays
        f.write("template <typename T>\n")
        f.write("inline const T* cf_unwrap_handle_array(CfArena& arena, const T* src, size_t count, int gpu) {\n")
        f.write("    if (!src || count == 0) return src;\n")
        f.write("    T* dst = arena.alloc<T>(count);\n")
        f.write("    for (size_t i = 0; i < count; ++i) dst[i] = cf_unwrap_handle(src[i], gpu);\n")
        f.write("    return dst;\n")
        f.write("}\n")
        f.write("inline const VkCommandBuffer* cf_unwrap_cb_array(CfArena& arena, const VkCommandBuffer* src, size_t count, int gpu) {\n")
        f.write("    if (!src || count == 0) return src;\n")
        f.write("    VkCommandBuffer* dst = arena.alloc<VkCommandBuffer>(count);\n")
        f.write("    for (size_t i = 0; i < count; ++i) dst[i] = cf_unwrap_cb(src[i], gpu);\n")
        f.write("    return dst;\n")
        f.write("}\n\n")

        # Implementations
        for sname in ordered_structs:
            s = structs[sname]
            members = s["members"]
            has_direct = has_handle.get(sname, False)
            pnext_m = next((m for m in members if m["name"] == "pNext"), None)
            has_pnext = pnext_m is not None
            pnext_assign = "next" if (pnext_m and pnext_m["const"]) else "const_cast<void*>(next)"
            f.write(f"inline const {sname}* cf_unwrap_{sname}(CfArena& arena, const {sname}* src, int gpu) {{\n")
            f.write("    if (!src) return nullptr;\n")
            if not has_direct and has_pnext:
                f.write("    const void* next = cf_unwrap_pnext(arena, src->pNext, gpu);\n")
                f.write("    if (next == src->pNext) return src;\n")
                f.write(f"    {sname}* dst = arena.alloc<{sname}>(1);\n")
                f.write("    *dst = *src;\n")
                f.write(f"    dst->pNext = {pnext_assign};\n")
                f.write("    return dst;\n")
                f.write("}\n\n")
                continue

            f.write(f"    {sname}* dst = arena.alloc<{sname}>(1);\n")
            f.write("    *dst = *src;\n")
            for m in members:
                mn = m["name"]
                mt = resolve_struct(m["type"])
                if mn == "pNext":
                    if m["const"]:
                        f.write("    dst->pNext = cf_unwrap_pnext(arena, src->pNext, gpu);\n")
                    else:
                        f.write("    dst->pNext = const_cast<void*>(cf_unwrap_pnext(arena, src->pNext, gpu));\n")
                    continue
                if not member_needs_unwrap(m):
                    continue
                if is_wrapped_handle_type(mt):
                    if m["ptr"] == 0 and not m["is_array"]:
                        f.write(f"    dst->{mn} = {unwrap_handle_expr(mt, f'src->{mn}', 'gpu')};\n")
                    elif m["is_array"]:
                        f.write(f"    for (size_t i = 0; i < {m['array_size']}; ++i) dst->{mn}[i] = {unwrap_handle_expr(mt, f'src->{mn}[i]', 'gpu')};\n")
                    elif m["ptr"] == 1:
                        len_expr = m["len"].split(",")[0].strip() if m["len"] else ""
                        if len_expr and len_expr != "null-terminated" and not len_expr.startswith("latexmath"):
                            cnt = f"src->{len_expr}"
                        else:
                            cnt = "1"
                        if mt == "VkCommandBuffer":
                            f.write(f"    if (src->{mn}) dst->{mn} = cf_unwrap_cb_array(arena, src->{mn}, {cnt}, gpu);\n")
                        else:
                            f.write(f"    if (src->{mn}) dst->{mn} = cf_unwrap_handle_array(arena, src->{mn}, {cnt}, gpu);\n")
                elif mt in ordered_structs:
                    if m["ptr"] == 0 and not m["is_array"]:
                        f.write(f"    dst->{mn} = *cf_unwrap_{mt}(arena, &src->{mn}, gpu);\n")
                    elif m["is_array"]:
                        f.write(f"    for (size_t i = 0; i < {m['array_size']}; ++i) dst->{mn}[i] = *cf_unwrap_{mt}(arena, &src->{mn}[i], gpu);\n")
                    elif m["ptr"] == 1:
                        len_expr = m["len"].split(",")[0].strip() if m["len"] else ""
                        if len_expr and len_expr != "null-terminated" and not len_expr.startswith("latexmath") and "::" not in len_expr and "->" not in len_expr and "/" not in len_expr:
                            f.write(f"    if (src->{mn} && src->{len_expr} > 0) {{\n")
                            f.write(f"        {mt}* arr = arena.alloc<{mt}>(src->{len_expr});\n")
                            f.write(f"        for (size_t i = 0; i < (size_t)src->{len_expr}; ++i) arr[i] = *cf_unwrap_{mt}(arena, &src->{mn}[i], gpu);\n")
                            f.write(f"        dst->{mn} = arr;\n")
                            f.write(f"    }}\n")
                        else:
                            f.write(f"    if (src->{mn}) dst->{mn} = cf_unwrap_{mt}(arena, src->{mn}, gpu);\n")
            f.write("    return dst;\n")
            f.write("}\n\n")

        # pNext dispatcher
        f.write("inline const void* cf_unwrap_pnext(CfArena& arena, const void* pNext, int gpu) {\n")
        f.write("    if (!pNext) return nullptr;\n")
        f.write("    const auto* base = reinterpret_cast<const VkBaseInStructure*>(pNext);\n")
        f.write("    switch (base->sType) {\n")
        seen_stypes = set()
        for sname in pnext_handle_structs:
            if sname not in ordered_structs:
                continue
            st = structs[sname]["stype"]
            if st in seen_stypes:
                continue
            seen_stypes.add(st)
            f.write(f"        case {st}: return cf_unwrap_{sname}(arena, reinterpret_cast<const {sname}*>(pNext), gpu);\n")
        f.write("        default: {\n")
        f.write("            // Walk chain: only clone this unknown node if a deeper node in pNext actually changes\n")
        f.write("            const void* nextUnwrapped = cf_unwrap_pnext(arena, base->pNext, gpu);\n")
        f.write("            (void)nextUnwrapped;\n")
        f.write("            return pNext;\n")
        f.write("        }\n")
        f.write("    }\n")
        f.write("}\n")

    # =========================================================================
    # FILE 3: cf_mirror_gen.cpp
    # =========================================================================
    auto_inst = []
    auto_physdev = []
    auto_dev = []

    with open(os.path.join(out_dir, "cf_mirror_gen.cpp"), "w") as f:
        f.write("// AUTO-GENERATED by scripts/gen_dispatch.py from vk.xml — DO NOT EDIT\n")
        f.write('#include "cf_internal.h"\n')
        f.write('#include "cf_unwrap_gen.h"\n')
        f.write("#include <algorithm>\n")
        f.write("#include <cstring>\n\n")

        # Forward-declare hand-written functions
        f.write("// Hand-written entry points\n")
        for cname in sorted(HAND_WRITTEN):
            if cname in resolved_cmds:
                info = resolved_cmds[cname]
                plist = ", ".join(p["full"] for p in info["params"])
                f.write(f"extern VKAPI_ATTR {info['ret']} VKAPI_CALL cf_{cname}({plist});\n")
        f.write("\n")

        # 1. Auto-generated VkPhysicalDevice functions -> forward straight to GPU0 (radv_pd[0])!
        for cname, info in physdev_cmds.items():
            if cname in HAND_WRITTEN:
                continue
            auto_physdev.append(cname)
            plist = ", ".join(p["full"] for p in info["params"])
            args = ["pd->real[0]"] + [p["name"] for p in info["params"][1:]]
            f.write(f"static VKAPI_ATTR {info['ret']} VKAPI_CALL cf_{cname}({plist}) {{\n")
            f.write(f"    auto* pd = reinterpret_cast<CfPhysicalDevice*>({info['params'][0]['name']});\n")
            f.write(f"    auto fn = pd->inst->radv.{cname};\n")
            if info["ret"] == "void":
                f.write(f"    if (fn) fn({', '.join(args)});\n")
            elif info["ret"] == "VkResult":
                f.write(f"    if (!fn) return VK_ERROR_EXTENSION_NOT_PRESENT;\n")
                f.write(f"    return fn({', '.join(args)});\n")
            else:
                f.write(f"    if (!fn) return ({info['ret']})0;\n")
                f.write(f"    return fn({', '.join(args)});\n")
            f.write("}\n\n")

        # 2. Auto-generated VkInstance functions -> forward to radv_inst
        for cname, info in inst_cmds.items():
            if cname in HAND_WRITTEN:
                continue
            auto_inst.append(cname)
            plist = ", ".join(p["full"] for p in info["params"])
            args = ["ci->real"] + [p["name"] for p in info["params"][1:]]
            f.write(f"static VKAPI_ATTR {info['ret']} VKAPI_CALL cf_{cname}({plist}) {{\n")
            f.write(f"    auto* ci = reinterpret_cast<CfInstance*>({info['params'][0]['name']});\n")
            f.write(f"    auto fn = ci->radv.{cname};\n")
            if info["ret"] == "void":
                f.write(f"    if (fn) fn({', '.join(args)});\n")
            elif info["ret"] == "VkResult":
                f.write(f"    if (!fn) return VK_ERROR_EXTENSION_NOT_PRESENT;\n")
                f.write(f"    return fn({', '.join(args)});\n")
            else:
                f.write(f"    if (!fn) return ({info['ret']})0;\n")
                f.write(f"    return fn({', '.join(args)});\n")
            f.write("}\n\n")

        # 3. Auto-generated Device / Queue / CommandBuffer functions!
        def emit_unwrap_arg(p, gpu_var):
            pt = resolve_struct(p["type"])
            pn = p["name"]
            if is_wrapped_handle_type(pt):
                if p["ptr"] == 0:
                    return unwrap_handle_expr(pt, pn, gpu_var)
                elif p["ptr"] == 1 and p["const"]:
                    cnt = p["len"].split(",")[0].strip() if p["len"] else "1"
                    if pt == "VkCommandBuffer":
                        return f"cf_unwrap_cb_array(arena, {pn}, {cnt}, {gpu_var})"
                    return f"cf_unwrap_handle_array(arena, {pn}, {cnt}, {gpu_var})"
            elif pt in ordered_structs and p["ptr"] == 1 and p["const"]:
                cnt = p["len"].split(",")[0].strip() if p["len"] else ""
                if cnt and cnt != "null-terminated" and not cnt.startswith("latexmath") and "::" not in cnt:
                    return f"([&]() -> const {pt}* {{ if (!{pn} || {cnt} == 0) return {pn}; {pt}* a = arena.alloc<{pt}>({cnt}); for (size_t _i=0; _i<(size_t){cnt}; ++_i) a[_i] = *cf_unwrap_{pt}(arena, &{pn}[_i], {gpu_var}); return a; }})()"
                return f"cf_unwrap_{pt}(arena, {pn}, {gpu_var})"
            return pn

        for cname, info in dev_cmds.items():
            if cname in HAND_WRITTEN:
                continue
            params = info["params"]
            p0_type = params[0]["type"]
            p0_name = params[0]["name"]

            # Case A: vkCmd* -> single-GPU fast path when cb->activeRecordGpu >= 0, zero CfArena on POD commands!
            if p0_type == "VkCommandBuffer":
                auto_dev.append(cname)
                plist = ", ".join(p["full"] for p in params)
                args = ["cb->real[g]"] + [emit_unwrap_arg(p, "g") for p in params[1:]]
                needs_arena = any("arena" in a for a in args)
                f.write(f"static VKAPI_ATTR {info['ret']} VKAPI_CALL cf_{cname}({plist}) {{\n")
                f.write(f"    auto* cb = reinterpret_cast<CfCommandBuffer*>({p0_name});\n")
                f.write(f"    if (cb->secSingleTaped) cf_materialize_sec_peer_during_recording(cb);\n")
                if needs_arena:
                    f.write(f"    CfArena arena;\n")
                f.write(f"    const int ag = cb->activeRecordGpu;\n")
                f.write(f"    if (ag >= 0) {{\n")
                f.write(f"        const int g = ag;\n")
                f.write(f"        auto fn = cb->dev->radv[g].{cname};\n")
                if info["ret"] == "VkResult":
                    f.write(f"        return fn ? fn({', '.join(args)}) : VK_SUCCESS;\n")
                else:
                    f.write(f"        if (fn) fn({', '.join(args)});\n")
                    f.write(f"        return;\n")
                f.write(f"    }}\n")
                if info["ret"] == "VkResult":
                    f.write(f"    VkResult res = VK_SUCCESS;\n")
                f.write(f"    for (int g = 0; g < 2; ++g) {{\n")
                f.write(f"        auto fn = cb->dev->radv[g].{cname};\n")
                f.write(f"        if (!fn) continue;\n")
                if info["ret"] == "VkResult":
                    f.write(f"        VkResult r = fn({', '.join(args)});\n")
                    f.write(f"        if (r != VK_SUCCESS && res == VK_SUCCESS) res = r;\n")
                else:
                    f.write(f"        fn({', '.join(args)});\n")
                f.write(f"    }}\n")
                if info["ret"] == "VkResult":
                    f.write(f"    return res;\n")
                f.write("}\n\n")
                continue

            # Case B: vkCreate<Obj>(device, ..., pObj) where last param is non-const ptr to single wrapped handle!
            last = params[-1]
            if (p0_type == "VkDevice" and cname.startswith("vkCreate") and info["ret"] == "VkResult"
                and last["ptr"] == 1 and not last["const"] and last["type"] in wrapped_handles and not last["len"]):
                auto_dev.append(cname)
                plist = ", ".join(p["full"] for p in params)
                args = ["d->real[g]"] + [emit_unwrap_arg(p, "g") for p in params[1:-1]] + ["&outH"]
                needs_arena = any("arena" in a for a in args)
                f.write(f"static VKAPI_ATTR VkResult VKAPI_CALL cf_{cname}({plist}) {{\n")
                f.write(f"    auto* d = reinterpret_cast<CfDevice*>({p0_name});\n")
                f.write(f"    auto* h = new CfDualHandle{{}};\n")
                if needs_arena:
                    f.write(f"    CfArena arena;\n")
                f.write(f"    for (int g = 0; g < 2; ++g) {{\n")
                f.write(f"        auto fn = d->radv[g].{cname};\n")
                f.write(f"        if (!fn) {{ delete h; return VK_ERROR_EXTENSION_NOT_PRESENT; }}\n")
                f.write(f"        {last['type']} outH = VK_NULL_HANDLE;\n")
                f.write(f"        VkResult r = fn({', '.join(args)});\n")
                f.write(f"        if (r != VK_SUCCESS) {{ delete h; return r; }}\n")
                f.write(f"        h->real[g] = reinterpret_cast<uint64_t>(outH);\n")
                f.write(f"    }}\n")
                f.write(f"    *{last['name']} = reinterpret_cast<{last['type']}>(h);\n")
                f.write(f"    return VK_SUCCESS;\n")
                f.write("}\n\n")
                continue

            # Case C: vkDestroy<Obj>(device, obj, pAllocator) -> fence-tracked deferred in AFR/SFR!
            if (p0_type == "VkDevice" and cname.startswith("vkDestroy") and info["ret"] == "void"
                and len(params) == 3 and params[1]["type"] in wrapped_handles and params[1]["ptr"] == 0):
                auto_dev.append(cname)
                plist = ", ".join(p["full"] for p in params)
                obj_p = params[1]["name"]
                obj_t = params[1]["type"]
                alloc_p = params[2]["name"]
                f.write(f"static VKAPI_ATTR void VKAPI_CALL cf_{cname}({plist}) {{\n")
                f.write(f"    if ({obj_p} == VK_NULL_HANDLE) return;\n")
                f.write(f"    auto* d = reinterpret_cast<CfDevice*>({p0_name});\n")
                f.write(f"    auto* h = reinterpret_cast<CfDualHandle*>({obj_p});\n")
                f.write(f"    if (d->mode != CfMode::SINGLE && d->hasPeer && !{alloc_p}) {{\n")
                f.write(f"        cf_defer_destroy(d, [d, h]() {{\n")
                f.write(f"            for (int g = 0; g < 2; ++g)\n")
                f.write(f"                if (d->radv[g].{cname} && h->real[g])\n")
                f.write(f"                    d->radv[g].{cname}(d->real[g], reinterpret_cast<{obj_t}>(h->real[g]), nullptr);\n")
                f.write(f"            delete h;\n")
                f.write(f"        }});\n")
                f.write(f"        return;\n")
                f.write(f"    }}\n")
                f.write(f"    for (int g = 0; g < 2; ++g) {{\n")
                f.write(f"        if (d->radv[g].{cname} && h->real[g])\n")
                f.write(f"            d->radv[g].{cname}(d->real[g], reinterpret_cast<{obj_t}>(h->real[g]), {alloc_p});\n")
                f.write(f"    }}\n")
                f.write(f"    delete h;\n")
                f.write("}\n\n")
                continue

            # Case D: Query/Get functions on VkDevice -> run on GPU0 only (read-only metadata)
            if p0_type == "VkDevice" and (cname.startswith("vkGet") or cname.startswith("vkEnumerate")):
                auto_dev.append(cname)
                plist = ", ".join(p["full"] for p in params)
                args = ["d->real[0]"] + [emit_unwrap_arg(p, "0") for p in params[1:]]
                needs_arena = any("arena" in a for a in args)
                f.write(f"static VKAPI_ATTR {info['ret']} VKAPI_CALL cf_{cname}({plist}) {{\n")
                f.write(f"    auto* d = reinterpret_cast<CfDevice*>({p0_name});\n")
                f.write(f"    auto fn = d->radv[0].{cname};\n")
                if needs_arena:
                    f.write(f"    CfArena arena;\n")
                if info["ret"] == "void":
                    f.write(f"    if (fn) fn({', '.join(args)});\n")
                elif info["ret"] == "VkResult":
                    f.write(f"    if (!fn) return VK_ERROR_EXTENSION_NOT_PRESENT;\n")
                    f.write(f"    return fn({', '.join(args)});\n")
                else:
                    f.write(f"    if (!fn) return ({info['ret']})0;\n")
                    f.write(f"    return fn({', '.join(args)});\n")
                f.write("}\n\n")
                continue

            # Case E: Mutating VkDevice / VkQueue functions (Set/Reset/Trim/Release/Copy/Transition) -> mirror to both GPUs!
            if p0_type in ("VkDevice", "VkQueue") and not any(p["ptr"] == 1 and not p["const"] and p["type"] in wrapped_handles for p in params):
                auto_dev.append(cname)
                plist = ", ".join(p["full"] for p in params)
                first_arg = "d->real[g]" if p0_type == "VkDevice" else "q->real[g]"
                args = [first_arg] + [emit_unwrap_arg(p, "g") for p in params[1:]]
                needs_arena = any("arena" in a for a in args)
                f.write(f"static VKAPI_ATTR {info['ret']} VKAPI_CALL cf_{cname}({plist}) {{\n")
                if p0_type == "VkDevice":
                    f.write(f"    auto* d = reinterpret_cast<CfDevice*>({p0_name});\n")
                else:
                    f.write(f"    auto* q = reinterpret_cast<CfQueue*>({p0_name});\n")
                    f.write(f"    auto* d = q->dev;\n")
                if needs_arena:
                    f.write(f"    CfArena arena;\n")
                if info["ret"] == "VkResult":
                    f.write(f"    VkResult res = VK_SUCCESS;\n")
                elif info["ret"] != "void":
                    f.write(f"    {info['ret']} res = ({info['ret']})0;\n")
                f.write(f"    for (int g = 0; g < 2; ++g) {{\n")
                f.write(f"        auto fn = d->radv[g].{cname};\n")
                f.write(f"        if (!fn) continue;\n")
                if info["ret"] == "void":
                    f.write(f"        fn({', '.join(args)});\n")
                elif info["ret"] == "VkResult":
                    f.write(f"        VkResult r = fn({', '.join(args)});\n")
                    f.write(f"        if (r != VK_SUCCESS && res == VK_SUCCESS) res = r;\n")
                else:
                    f.write(f"        if (g == 0) res = fn({', '.join(args)});\n")
                    f.write(f"        else (void)fn({', '.join(args)});\n")
                f.write(f"    }}\n")
                if info["ret"] != "void":
                    f.write(f"    return res;\n")
                f.write("}\n\n")
                continue

        # Emit O(log N) Binary-Search Proc Lookup Tables!
        all_inst_exported = sorted(set(list(inst_cmds.keys()) + list(physdev_cmds.keys()) + list(global_cmds)) & (set(HAND_WRITTEN) | set(auto_inst) | set(auto_physdev) | set(global_cmds)))
        all_physdev_exported = sorted(set(physdev_cmds.keys()) & (set(HAND_WRITTEN) | set(auto_physdev)))
        all_dev_exported = sorted(set(dev_cmds.keys()) & (set(HAND_WRITTEN) | set(auto_dev)))

        f.write("struct CfProcEntry { const char* name; PFN_vkVoidFunction fn; };\n")
        f.write("static PFN_vkVoidFunction cf_bsearch_proc(const CfProcEntry* tbl, size_t n, const char* name) {\n")
        f.write("    size_t lo = 0, hi = n;\n")
        f.write("    while (lo < hi) {\n")
        f.write("        size_t mid = lo + ((hi - lo) >> 1);\n")
        f.write("        int cmp = std::strcmp(tbl[mid].name, name);\n")
        f.write("        if (cmp == 0) return tbl[mid].fn;\n")
        f.write("        if (cmp < 0) lo = mid + 1; else hi = mid;\n")
        f.write("    }\n")
        f.write("    return nullptr;\n")
        f.write("}\n\n")

        f.write("PFN_vkVoidFunction cf_lookup_device_proc(const char* name) {\n")
        f.write("    static const CfProcEntry kDevProcs[] = {\n")
        for cname in all_dev_exported:
            f.write(f'        {{"{cname}", reinterpret_cast<PFN_vkVoidFunction>(&cf_{cname})}},\n')
        f.write("    };\n")
        f.write("    return cf_bsearch_proc(kDevProcs, sizeof(kDevProcs) / sizeof(kDevProcs[0]), name);\n}\n\n")

        f.write("PFN_vkVoidFunction cf_lookup_physdev_proc(const char* name) {\n")
        f.write("    static const CfProcEntry kPdProcs[] = {\n")
        for cname in all_physdev_exported:
            f.write(f'        {{"{cname}", reinterpret_cast<PFN_vkVoidFunction>(&cf_{cname})}},\n')
        f.write("    };\n")
        f.write("    return cf_bsearch_proc(kPdProcs, sizeof(kPdProcs) / sizeof(kPdProcs[0]), name);\n}\n\n")

        f.write("PFN_vkVoidFunction cf_lookup_instance_proc(const char* name) {\n")
        f.write("    static const CfProcEntry kInstProcs[] = {\n")
        for cname in all_inst_exported:
            f.write(f'        {{"{cname}", reinterpret_cast<PFN_vkVoidFunction>(&cf_{cname})}},\n')
        f.write("    };\n")
        f.write("    if (auto fn = cf_bsearch_proc(kInstProcs, sizeof(kInstProcs) / sizeof(kInstProcs[0]), name)) return fn;\n")
        f.write("    return cf_lookup_device_proc(name);\n}\n")

    print(f"[gen_dispatch] Generated: {len(all_inst_exported)} inst/pd procs, {len(all_dev_exported)} device procs ({len(auto_dev)} auto-mirrored), {len(ordered_structs)} struct unwrappers")


if __name__ == "__main__":
    main()
