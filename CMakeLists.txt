cmake_minimum_required(VERSION 3.16)
project(d500-crossfire VERSION 2.3.1 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(BUILD_BENCH "Build the cf-bench multi-GPU raymarcher benchmark" ON)
option(CF_PORTABLE_BINARY "Build portable distributable binary (baseline ISA, static libstdc++/libgcc)" OFF)

include(CheckCXXCompilerFlag)
include(CheckCXXSourceCompiles)
find_package(Python3 REQUIRED COMPONENTS Interpreter)

# Locate Vulkan headers + vk.xml across standard distro / SDK / NixOS prefixes, or auto-fetch Khronos Vulkan-Headers
set(VK_HEADERS_DIR "" CACHE PATH "Path to Vulkan-Headers include directory")
set(VK_XML_PATH "" CACHE FILEPATH "Path to Khronos vk.xml registry file")

if(NOT VK_HEADERS_DIR OR NOT VK_XML_PATH)
    find_path(CF_SYS_VK_HEADERS NAMES vulkan/vk_icd.h
        HINTS ENV VULKAN_SDK /usr/include /usr/local/include
        PATH_SUFFIXES include)
    find_file(CF_SYS_VK_XML NAMES vk.xml
        HINTS ENV VULKAN_SDK /usr/share/vulkan/registry /usr/local/share/vulkan/registry
        PATH_SUFFIXES share/vulkan/registry vulkan/registry)
    set(CF_SYS_VK_14 FALSE)
    if(CF_SYS_VK_HEADERS AND EXISTS "${CF_SYS_VK_HEADERS}/vulkan/vulkan_core.h")
        file(STRINGS "${CF_SYS_VK_HEADERS}/vulkan/vulkan_core.h" _cf_vk14_hit
            REGEX "define[ \t]+VK_VERSION_1_4" LIMIT_COUNT 1)
        if(_cf_vk14_hit)
            set(CF_SYS_VK_14 TRUE)
        endif()
    endif()
    if(CF_SYS_VK_HEADERS AND CF_SYS_VK_XML AND CF_SYS_VK_14)
        set(VK_HEADERS_DIR "${CF_SYS_VK_HEADERS}")
        set(VK_XML_PATH "${CF_SYS_VK_XML}")
    else()
        include(FetchContent)
        message(STATUS "System Vulkan 1.4+ headers + vk.xml not found; fetching Khronos Vulkan-Headers v1.4.304...")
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

find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
    pkg_check_modules(LIBDRM_AMDGPU QUIET libdrm_amdgpu)
    pkg_check_modules(LIBDRM QUIET libdrm)
endif()
if(NOT LIBDRM_AMDGPU_FOUND)
    find_library(DRM_AMDGPU_LIB NAMES drm_amdgpu
        HINTS /usr/lib/x86_64-linux-gnu /usr/lib/aarch64-linux-gnu /usr/lib64 /usr/local/lib64 /usr/local/lib /usr/lib)
    find_library(DRM_LIB NAMES drm
        HINTS /usr/lib/x86_64-linux-gnu /usr/lib/aarch64-linux-gnu /usr/lib64 /usr/local/lib64 /usr/local/lib /usr/lib)
    find_path(DRM_INCLUDE_DIR NAMES amdgpu.h
        HINTS /usr/include /usr/local/include
        PATH_SUFFIXES libdrm drm)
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

set(CF_PORTABLE_SRCS "")
if(CF_PORTABLE_BINARY)
    list(APPEND CF_PORTABLE_SRCS src/portable_abi.cpp)
endif()

add_library(vulkan_d500_crossfire SHARED
    src/icd_entry.cpp
    src/instance.cpp
    src/memory.cpp
    src/resources.cpp
    src/cmdbuf.cpp
    src/sync.cpp
    src/sdma.cpp
    src/swapchain.cpp
    ${CF_PORTABLE_SRCS}
    "${GEN_DIR}/cf_mirror_gen.cpp"
)

target_include_directories(vulkan_d500_crossfire BEFORE PRIVATE "${VK_HEADERS_DIR}")
target_include_directories(vulkan_d500_crossfire PRIVATE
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

set(CF_EXTRA_COMPILE_OPTS "")
set(CF_LTO_FLAG "")
check_cxx_compiler_flag("-fno-plt" CF_HAS_FNO_PLT)
if(CF_HAS_FNO_PLT)
    list(APPEND CF_EXTRA_COMPILE_OPTS "-fno-plt")
endif()
check_cxx_compiler_flag("-flto=auto" CF_HAS_FLTO_AUTO)
if(CF_HAS_FLTO_AUTO)
    set(CF_LTO_FLAG "-flto=auto")
else()
    check_cxx_compiler_flag("-flto" CF_HAS_FLTO)
    if(CF_HAS_FLTO)
        set(CF_LTO_FLAG "-flto")
    endif()
endif()
if(CF_LTO_FLAG)
    list(APPEND CF_EXTRA_COMPILE_OPTS "${CF_LTO_FLAG}")
endif()
if(CF_PORTABLE_BINARY)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
        check_cxx_compiler_flag("-march=x86-64" CF_HAS_MARCH_X86_64)
        if(CF_HAS_MARCH_X86_64)
            list(APPEND CF_EXTRA_COMPILE_OPTS "-march=x86-64")
        endif()
    endif()
    set(_cf_saved_req_flags "${CMAKE_REQUIRED_FLAGS}")
    set(_cf_saved_req_link "${CMAKE_REQUIRED_LINK_OPTIONS}")
    set(CMAKE_REQUIRED_FLAGS "-fPIC")
    set(CMAKE_REQUIRED_LINK_OPTIONS "-shared;-static-libstdc++;-static-libgcc")
    check_cxx_source_compiles(
        "#include <string>\n#include <mutex>\nint main() { std::mutex m; std::lock_guard<std::mutex> g(m); return (int)std::string(\"cf\").size(); }"
        CF_HAS_STATIC_STDLIB_PIC
    )
    set(CMAKE_REQUIRED_FLAGS "${_cf_saved_req_flags}")
    set(CMAKE_REQUIRED_LINK_OPTIONS "${_cf_saved_req_link}")
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
    check_cxx_compiler_flag("-mtune=native" CF_HAS_MTUNE_NATIVE)
    if(CF_HAS_MTUNE_NATIVE)
        list(APPEND CF_EXTRA_COMPILE_OPTS "-mtune=native")
    endif()
endif()

target_compile_options(vulkan_d500_crossfire PRIVATE
    -O3
    -DNDEBUG
    ${CF_EXTRA_COMPILE_OPTS}
    -Wall
    -Wextra
    -Wno-unused-parameter
    -Wno-missing-field-initializers
    -fvisibility=hidden
)

# Export ONLY the standard Vulkan ICD loader entry points!
set(CF_ICD_LINK_FLAGS "${CF_LTO_FLAG} -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/src/icd.map")
if(CF_PORTABLE_BINARY)
    set(CF_ICD_LINK_FLAGS "${CF_ICD_LINK_FLAGS} -Wl,--enable-new-dtags,-rpath,/run/opengl-driver/lib -Wl,--wrap=arc4random -Wl,--wrap=__isoc23_strtoul")
    if(CF_HAS_STATIC_STDLIB_PIC)
        set(CF_ICD_LINK_FLAGS "${CF_ICD_LINK_FLAGS} -static-libstdc++ -static-libgcc")
    endif()
endif()
set_target_properties(vulkan_d500_crossfire PROPERTIES
    LINK_FLAGS "${CF_ICD_LINK_FLAGS}"
)

# Locate 64-bit libvulkan_radeon.so across multiarch/lib64/NixOS/Arch layouts (verifying ELFCLASS64 so
# multilib distros where /usr/lib/libvulkan_radeon.so is 32-bit never pick the wrong ABI!) and link
# with --no-as-needed so Steam Pressure Vessel (capsule-capture-libs) captures RADV + Mesa deps.
execute_process(
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/scripts/detect_radv_icd.py" --bits 64
    OUTPUT_VARIABLE CF_DETECTED_RADV64
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE CF_RADV64_RC
)
if(CF_RADV64_RC EQUAL 0 AND EXISTS "${CF_DETECTED_RADV64}")
    set(RADV_ICD_LIB "${CF_DETECTED_RADV64}")
else()
    find_library(RADV_ICD_LIB NAMES vulkan_radeon
        HINTS /usr/lib/x86_64-linux-gnu /usr/lib/aarch64-linux-gnu /usr/lib64 /run/opengl-driver/lib /usr/local/lib64 /usr/local/lib /usr/lib)
endif()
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

# Generate local 64-bit & 32-bit fallback ICD manifests matching this distro's paths
set(CF_ICD_LIBRARY_PATH "${CMAKE_CURRENT_BINARY_DIR}/libvulkan_d500_crossfire.so")
configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/d500_crossfire_icd.json.in"
    "${CMAKE_CURRENT_BINARY_DIR}/d500_crossfire_icd.json"
    @ONLY
)
set(CF_32_MANIFEST_OUTS "${CMAKE_CURRENT_BINARY_DIR}/radeon_icd_i386.json")
if("${CMAKE_CURRENT_BINARY_DIR}" STREQUAL "${CMAKE_CURRENT_SOURCE_DIR}/build")
    configure_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/d500_crossfire_icd.json.in"
        "${CMAKE_CURRENT_SOURCE_DIR}/d500_crossfire_icd.json"
        @ONLY
    )
endif()
execute_process(
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/scripts/detect_radv_icd.py" --write-32 ${CF_32_MANIFEST_OUTS}
)

# Optional heavy GPU scaling benchmark (cf-bench) — supports either shaderc (glslc) or glslangValidator!
if(BUILD_BENCH)
    find_program(GLSLC_EXE glslc)
    find_program(GLSLANG_EXE glslangValidator)
    find_package(PkgConfig QUIET)
    if(PkgConfig_FOUND)
        pkg_check_modules(XCB QUIET xcb)
        pkg_check_modules(VULKAN_LOADER QUIET vulkan)
    endif()
    if(NOT XCB_FOUND)
        find_library(XCB_LIB_FALLBACK NAMES xcb)
        find_path(XCB_INC_FALLBACK NAMES xcb/xcb.h)
        if(XCB_LIB_FALLBACK AND XCB_INC_FALLBACK)
            set(XCB_FOUND TRUE)
            set(XCB_LIBRARIES "${XCB_LIB_FALLBACK}")
            set(XCB_INCLUDE_DIRS "${XCB_INC_FALLBACK}")
        endif()
    endif()
    if(NOT VULKAN_LOADER_FOUND)
        find_library(VK_LOADER_FALLBACK NAMES vulkan)
        if(VK_LOADER_FALLBACK)
            set(VULKAN_LOADER_FOUND TRUE)
            set(VULKAN_LOADER_LIBRARIES "${VK_LOADER_FALLBACK}")
        endif()
    endif()
    if((GLSLC_EXE OR GLSLANG_EXE) AND XCB_FOUND AND VULKAN_LOADER_FOUND)
        if(GLSLC_EXE)
            set(CF_SPV_COMPILE_VERT "${GLSLC_EXE}" "${CMAKE_CURRENT_SOURCE_DIR}/bench/shader.vert" -o "${CMAKE_CURRENT_BINARY_DIR}/shader.vert.spv")
            set(CF_SPV_COMPILE_FRAG "${GLSLC_EXE}" "${CMAKE_CURRENT_SOURCE_DIR}/bench/shader.frag" -o "${CMAKE_CURRENT_BINARY_DIR}/shader.frag.spv")
        else()
            set(CF_SPV_COMPILE_VERT "${GLSLANG_EXE}" -V "${CMAKE_CURRENT_SOURCE_DIR}/bench/shader.vert" -o "${CMAKE_CURRENT_BINARY_DIR}/shader.vert.spv")
            set(CF_SPV_COMPILE_FRAG "${GLSLANG_EXE}" -V "${CMAKE_CURRENT_SOURCE_DIR}/bench/shader.frag" -o "${CMAKE_CURRENT_BINARY_DIR}/shader.frag.spv")
        endif()
        add_custom_command(
            OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/shader.vert.spv"
            COMMAND ${CF_SPV_COMPILE_VERT}
            DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/bench/shader.vert"
        )
        add_custom_command(
            OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/shader.frag.spv"
            COMMAND ${CF_SPV_COMPILE_FRAG}
            DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/bench/shader.frag"
        )
        add_custom_target(cf_bench_shaders ALL DEPENDS
            "${CMAKE_CURRENT_BINARY_DIR}/shader.vert.spv"
            "${CMAKE_CURRENT_BINARY_DIR}/shader.frag.spv"
        )
        add_executable(cf-bench bench/cf_bench.cpp ${CF_PORTABLE_SRCS})
        add_dependencies(cf-bench cf_bench_shaders)
        target_include_directories(cf-bench BEFORE PRIVATE "${VK_HEADERS_DIR}")
        target_include_directories(cf-bench PRIVATE ${XCB_INCLUDE_DIRS})
        target_compile_definitions(cf-bench PRIVATE CF_BENCH_SPV_DIR="${CMAKE_CURRENT_BINARY_DIR}")
        if(CF_PORTABLE_BINARY)
            target_link_options(cf-bench PRIVATE -Wl,--wrap=arc4random -Wl,--wrap=__isoc23_strtoul)
            if(CF_HAS_STATIC_STDLIB_PIC)
                target_link_options(cf-bench PRIVATE -static-libstdc++ -static-libgcc)
            endif()
        endif()
        target_link_libraries(cf-bench PRIVATE ${VULKAN_LOADER_LIBRARIES} ${XCB_LIBRARIES})
    endif()
endif()

# Install / Staging layout for user-prefix & prebuilt release bundles
install(TARGETS vulkan_d500_crossfire LIBRARY DESTINATION lib)
install(FILES
    "${CMAKE_CURRENT_SOURCE_DIR}/d500_crossfire_icd.json.in"
    "${CMAKE_CURRENT_SOURCE_DIR}/README.md"
    "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE"
    DESTINATION share/d500-crossfire
)
if(TARGET cf-bench)
    install(TARGETS cf-bench RUNTIME DESTINATION bin)
    install(FILES
        "${CMAKE_CURRENT_BINARY_DIR}/shader.vert.spv"
        "${CMAKE_CURRENT_BINARY_DIR}/shader.frag.spv"
        DESTINATION share/d500-crossfire
    )
endif()

include(CTest)
if(BUILD_TESTING)
    # Run the actual ICD entry points against a deterministic pair of fake queues.
    # The shared library only exports loader symbols, so link its objects directly.
    add_executable(cf-sync-test tests/sync_test.cpp $<TARGET_OBJECTS:vulkan_d500_crossfire>)
    add_dependencies(cf-sync-test vulkan_d500_crossfire)
    target_compile_options(cf-sync-test PRIVATE -O3 ${CF_LTO_FLAG})
    set(CF_TEST_LINK_FLAGS "${CF_LTO_FLAG}")
    if(CF_PORTABLE_BINARY)
        set(CF_TEST_LINK_FLAGS "${CF_TEST_LINK_FLAGS} -Wl,--wrap=arc4random -Wl,--wrap=__isoc23_strtoul")
    endif()
    if(CF_TEST_LINK_FLAGS)
        set_target_properties(cf-sync-test PROPERTIES LINK_FLAGS "${CF_TEST_LINK_FLAGS}")
    endif()
    target_include_directories(cf-sync-test BEFORE PRIVATE "${VK_HEADERS_DIR}")
    target_include_directories(cf-sync-test PRIVATE src "${GEN_DIR}" ${LIBDRM_AMDGPU_INCLUDE_DIRS} ${LIBDRM_INCLUDE_DIRS})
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
        if(XCB_FOUND)
            add_executable(cf-cm-sim EXCLUDE_FROM_ALL probes/cm_sim_bench.cpp)
            target_compile_options(cf-cm-sim PRIVATE -O3)
            target_include_directories(cf-cm-sim PRIVATE "${VK_HEADERS_DIR}" ${XCB_INCLUDE_DIRS})
            target_link_libraries(cf-cm-sim PRIVATE "${CF_VULKAN_LOADER}" ${XCB_LIBRARIES} pthread)
        endif()
    endif()
endif()
