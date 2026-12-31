cmake_minimum_required(VERSION 3.16)
project(d500-crossfire LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(BUILD_BENCH "Build the cf-bench multi-GPU raymarcher benchmark" ON)

# Locate Vulkan headers + vk.xml (use user-supplied path, system install, or auto-fetch Khronos Vulkan-Headers)
set(VK_HEADERS_DIR "" CACHE PATH "Path to Vulkan-Headers include directory")
set(VK_XML_PATH "" CACHE FILEPATH "Path to Khronos vk.xml registry file")

if(NOT VK_HEADERS_DIR OR NOT VK_XML_PATH)
    if(EXISTS "/usr/include/vulkan/vk_icd.h" AND EXISTS "/usr/share/vulkan/registry/vk.xml")
        set(VK_HEADERS_DIR "/usr/include")
        set(VK_XML_PATH "/usr/share/vulkan/registry/vk.xml")
    else()
        include(FetchContent)
        message(STATUS "System Vulkan-Headers + vk.xml not found; fetching Khronos Vulkan-Headers...")
        FetchContent_Declare(
            vulkan_headers
            GIT_REPOSITORY https://github.com/KhronosGroup/Vulkan-Headers.git
            GIT_TAG        v1.4.304
            GIT_SHALLOW    TRUE
        )
        FetchContent_MakeAvailable(vulkan_headers)
        set(VK_HEADERS_DIR "${vulkan_headers_SOURCE_DIR}/include")
        set(VK_XML_PATH "${vulkan_headers_SOURCE_DIR}/registry/vk.xml")
    endif()
endif()

find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
    pkg_check_modules(LIBDRM_AMDGPU QUIET libdrm_amdgpu)
    pkg_check_modules(LIBDRM QUIET libdrm)
endif()
if(NOT LIBDRM_AMDGPU_FOUND)
    find_library(DRM_AMDGPU_LIB NAMES drm_amdgpu)
    find_library(DRM_LIB NAMES drm)
    find_path(DRM_INCLUDE_DIR NAMES amdgpu.h PATH_SUFFIXES libdrm)
    if(DRM_AMDGPU_LIB AND DRM_LIB AND DRM_INCLUDE_DIR)
        set(LIBDRM_AMDGPU_FOUND TRUE)
        set(LIBDRM_AMDGPU_LIBRARIES "${DRM_AMDGPU_LIB}" "${DRM_LIB}")
        set(LIBDRM_AMDGPU_INCLUDE_DIRS "${DRM_INCLUDE_DIR}")
    endif()
endif()

# Regenerate Vulkan dispatch/unwrap tables whenever vk.xml or gen_dispatch.py changes
set(GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/gen")
file(MAKE_DIRECTORY "${GEN_DIR}")
add_custom_command(
    OUTPUT "${GEN_DIR}/cf_radv_dispatch.h" "${GEN_DIR}/cf_unwrap_gen.h" "${GEN_DIR}/cf_mirror_gen.cpp"
    COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/scripts/gen_dispatch.py" "${VK_XML_PATH}" "${GEN_DIR}"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/scripts/gen_dispatch.py" "${VK_XML_PATH}"
    COMMENT "Generating Vulkan ICD dispatch & handle unwrappers from vk.xml"
)

add_library(vulkan_d500_crossfire SHARED
    src/icd_entry.cpp
    src/instance.cpp
    src/memory.cpp
    src/resources.cpp
    src/cmdbuf.cpp
    src/sync.cpp
    src/sdma.cpp
    src/swapchain.cpp
    "${GEN_DIR}/cf_mirror_gen.cpp"
)

target_include_directories(vulkan_d500_crossfire PRIVATE
    "${VK_HEADERS_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${GEN_DIR}"
    ${LIBDRM_AMDGPU_INCLUDE_DIRS}
    ${LIBDRM_INCLUDE_DIRS}
)

if(LIBDRM_AMDGPU_FOUND)
    target_compile_definitions(vulkan_d500_crossfire PRIVATE CF_HAVE_AMDGPU_SDMA=1)
    set(CF_SDMA_LIBS ${LIBDRM_AMDGPU_LIBRARIES} ${LIBDRM_LIBRARIES})
else()
    set(CF_SDMA_LIBS "")
endif()

target_compile_options(vulkan_d500_crossfire PRIVATE
    -O3
    -DNDEBUG
    -fno-plt
    -flto=auto
    -mtune=ivybridge
    -Wall
    -Wextra
    -Wno-unused-parameter
    -Wno-missing-field-initializers
    -fvisibility=hidden
)

# Export ONLY the standard Vulkan ICD loader entry points!
set_target_properties(vulkan_d500_crossfire PROPERTIES
    LINK_FLAGS "-flto=auto -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/src/icd.map"
)

# Find libvulkan_radeon.so and link with --no-as-needed so Steam Pressure Vessel
# (capsule-capture-libs) automatically captures RADV + Mesa/LLVM deps into containers.
find_library(RADV_ICD_LIB NAMES vulkan_radeon HINTS /usr/lib /usr/lib64 /usr/lib/x86_64-linux-gnu)
if(RADV_ICD_LIB)
    target_link_libraries(vulkan_d500_crossfire PRIVATE
        -Wl,--no-as-needed "${RADV_ICD_LIB}" -Wl,--as-needed
        ${CF_SDMA_LIBS}
        dl pthread
    )
else()
    message(WARNING "libvulkan_radeon.so not found at configure time; relying on runtime dlopen")
    target_link_libraries(vulkan_d500_crossfire PRIVATE ${CF_SDMA_LIBS} dl pthread)
endif()

# Generate local ICD manifest pointing to the built .so (in build dir; keep source-tree copy only for in-tree build/)
set(CF_ICD_LIBRARY_PATH "${CMAKE_CURRENT_BINARY_DIR}/libvulkan_d500_crossfire.so")
configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/d500_crossfire_icd.json.in"
    "${CMAKE_CURRENT_BINARY_DIR}/d500_crossfire_icd.json"
    @ONLY
)
if("${CMAKE_CURRENT_BINARY_DIR}" STREQUAL "${CMAKE_CURRENT_SOURCE_DIR}/build")
    configure_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/d500_crossfire_icd.json.in"
        "${CMAKE_CURRENT_SOURCE_DIR}/d500_crossfire_icd.json"
        @ONLY
    )
endif()

# Optional heavy GPU scaling benchmark (cf-bench)
if(BUILD_BENCH)
    find_program(GLSLC_EXE glslc)
    find_package(PkgConfig QUIET)
    if(PkgConfig_FOUND)
        pkg_check_modules(XCB QUIET xcb)
        pkg_check_modules(VULKAN_LOADER QUIET vulkan)
    endif()
    if(GLSLC_EXE AND XCB_FOUND AND VULKAN_LOADER_FOUND)
        add_custom_command(
            OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/shader.vert.spv"
            COMMAND "${GLSLC_EXE}" "${CMAKE_CURRENT_SOURCE_DIR}/bench/shader.vert" -o "${CMAKE_CURRENT_BINARY_DIR}/shader.vert.spv"
            DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/bench/shader.vert"
        )
        add_custom_command(
            OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/shader.frag.spv"
            COMMAND "${GLSLC_EXE}" "${CMAKE_CURRENT_SOURCE_DIR}/bench/shader.frag" -o "${CMAKE_CURRENT_BINARY_DIR}/shader.frag.spv"
            DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/bench/shader.frag"
        )
        add_custom_target(cf_bench_shaders ALL DEPENDS
            "${CMAKE_CURRENT_BINARY_DIR}/shader.vert.spv"
            "${CMAKE_CURRENT_BINARY_DIR}/shader.frag.spv"
        )
        add_executable(cf-bench bench/cf_bench.cpp)
        add_dependencies(cf-bench cf_bench_shaders)
        target_include_directories(cf-bench PRIVATE "${VK_HEADERS_DIR}" ${XCB_INCLUDE_DIRS})
        target_compile_definitions(cf-bench PRIVATE CF_BENCH_SPV_DIR="${CMAKE_CURRENT_BINARY_DIR}")
        target_link_libraries(cf-bench PRIVATE ${VULKAN_LOADER_LIBRARIES} ${XCB_LIBRARIES})
    endif()
endif()

include(CTest)
if(BUILD_TESTING)
    # Run the actual ICD entry points against a deterministic pair of fake queues.
    # The shared library only exports loader symbols, so link its objects directly.
    add_executable(cf-sync-test tests/sync_test.cpp $<TARGET_OBJECTS:vulkan_d500_crossfire>)
    add_dependencies(cf-sync-test vulkan_d500_crossfire)
    target_compile_options(cf-sync-test PRIVATE -O3 -flto=auto)
    set_target_properties(cf-sync-test PROPERTIES LINK_FLAGS "-flto=auto")
    target_include_directories(cf-sync-test PRIVATE "${VK_HEADERS_DIR}" src "${GEN_DIR}" ${LIBDRM_AMDGPU_INCLUDE_DIRS} ${LIBDRM_INCLUDE_DIRS})
    target_link_libraries(cf-sync-test PRIVATE ${CF_SDMA_LIBS} dl pthread)
    add_test(NAME cf-sync COMMAND cf-sync-test)
    set_tests_properties(cf-sync PROPERTIES TIMEOUT 10)

    # Hardware probes are opt-in and never run as part of ctest.
    find_library(CF_VULKAN_LOADER NAMES vulkan)
    if(CF_VULKAN_LOADER)
        add_executable(cf-queue-sync EXCLUDE_FROM_ALL probes/queue_sync.cpp)
        target_include_directories(cf-queue-sync PRIVATE "${VK_HEADERS_DIR}")
        target_link_libraries(cf-queue-sync PRIVATE "${CF_VULKAN_LOADER}")
        if(TARGET cf_bench_shaders)
            add_executable(cf-unity-stress EXCLUDE_FROM_ALL probes/unity_stress_test.cpp)
            add_dependencies(cf-unity-stress cf_bench_shaders)
            target_include_directories(cf-unity-stress PRIVATE "${VK_HEADERS_DIR}" ${XCB_INCLUDE_DIRS})
            target_compile_definitions(cf-unity-stress PRIVATE CF_BENCH_SPV_DIR="${CMAKE_CURRENT_BINARY_DIR}")
            target_link_libraries(cf-unity-stress PRIVATE "${CF_VULKAN_LOADER}" ${XCB_LIBRARIES} pthread)
        endif()
    endif()
endif()
