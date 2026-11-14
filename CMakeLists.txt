cmake_minimum_required(VERSION 3.21)

# Keep generated files away from the sources, even when invoked by an IDE.
file(REAL_PATH "${CMAKE_CURRENT_SOURCE_DIR}" intellect_source_dir)
file(REAL_PATH "${CMAKE_CURRENT_BINARY_DIR}" intellect_binary_dir)
if(intellect_source_dir STREQUAL intellect_binary_dir)
    message(FATAL_ERROR "Use an out-of-source build: cmake -S . -B build/debug")
endif()
foreach(directory src tools tests cmake examples .git)
    set(protected_dir "${intellect_source_dir}/${directory}")
    cmake_path(IS_PREFIX protected_dir "${intellect_binary_dir}" NORMALIZE is_protected)
    if(is_protected)
        message(FATAL_ERROR "The build directory must not be inside ${directory}/")
    endif()
endforeach()

project(intellect VERSION 0.4.0 LANGUAGES CXX)

set(INTELLECT_ENABLE_CUDA AUTO CACHE STRING "CUDA runtime support: AUTO, ON, or OFF")
set_property(CACHE INTELLECT_ENABLE_CUDA PROPERTY TYPE STRING)
set_property(CACHE INTELLECT_ENABLE_CUDA PROPERTY STRINGS AUTO ON OFF)
option(INTELLECT_REQUIRE_CUDA_TESTS "Fail CUDA hardware tests when prerequisites are unavailable" OFF)
include(cmake/CUDA.cmake)
if(INTELLECT_REQUIRE_CUDA_TESTS AND NOT INTELLECT_ENABLE_CUDA)
    message(FATAL_ERROR "INTELLECT_REQUIRE_CUDA_TESTS requires CUDA support: ${intellect_cuda_reason}")
endif()

# Otherwise MinGW executables load whichever libstdc++-6.dll comes first on
# PATH, and the copy shipped with Git for Windows is incompatible.
if(MINGW)
    add_link_options(-static)
endif()

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Debug CACHE STRING "Build configuration" FORCE)
endif()

add_library(intellect_core STATIC
    src/frontend/tensor.cpp
    src/frontend/autograd.cpp
    src/frontend/nn.cpp
    src/frontend/resident_training.cpp
    src/frontend/state_dict.cpp
    src/frontend/module.cpp
    src/compiler/graph.cpp
    src/compiler/loop_nest.cpp
    src/compiler/schedule.cpp
    src/compiler/recipe.cpp
    src/compiler/moves.cpp
    src/compiler/linearize.cpp
    src/compiler/kernel.cpp
    src/compiler/program_plan.cpp
    src/render/asm.cpp
    src/render/cstyle.cpp
    src/render/llvm.cpp
    src/render/validation.cpp
    src/runtime/cpu_pool.cpp
    src/runtime/jit.cpp
    src/runtime/module_cache.cpp
    src/runtime/execution.cpp
    src/runtime/function.cpp
    src/runtime/program.cpp
    src/runtime/schedule_search.cpp
    src/backends/cuda/device.cpp
    src/backends/cuda/access.cpp
    src/backends/cuda/scratch_plan.cpp
    src/backends/cuda/semantic_key.cpp
    src/backends/cuda/tune_cache.cpp
    src/backends/cuda/jit.cpp
    src/backends/cuda/program.cpp
    src/backends/cuda/render.cpp
    src/backends/webgpu/device.cpp
    src/backends/webgpu/dispatch.cpp
    src/backends/webgpu/export.cpp
    src/backends/webgpu/jit.cpp
    src/backends/webgpu/program.cpp
    src/backends/webgpu/render.cpp
    src/viz/viz.cpp
    src/viz/server.cpp
    src/viz/system.cpp
    src/support/cache_directory.cpp
    src/support/json.cpp
    src/support/sha256.cpp
)
add_library(intellect::intellect ALIAS intellect_core)
target_include_directories(intellect_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")

# The VIZ=1 viewer is one HTML page compiled into the library.
set(viz_viewer_header "${CMAKE_CURRENT_BINARY_DIR}/generated/viz_viewer.hpp")
add_custom_command(OUTPUT "${viz_viewer_header}"
    COMMAND "${CMAKE_COMMAND}" "-DINPUT=${CMAKE_CURRENT_SOURCE_DIR}/src/viz/viewer.html"
        "-DOUTPUT=${viz_viewer_header}" -DNAME=intellect_viz_viewer
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/EmbedFile.cmake"
    DEPENDS src/viz/viewer.html cmake/EmbedFile.cmake
    COMMENT "Embedding the viz viewer"
    VERBATIM)
set(webgpu_runtime_header "${CMAKE_CURRENT_BINARY_DIR}/generated/webgpu_runtime_js.hpp")
add_custom_command(OUTPUT "${webgpu_runtime_header}"
    COMMAND "${CMAKE_COMMAND}" "-DINPUT=${CMAKE_CURRENT_SOURCE_DIR}/src/backends/webgpu/intellect-webgpu.js"
        "-DOUTPUT=${webgpu_runtime_header}" -DNAME=intellect_webgpu_js
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/EmbedFile.cmake"
    DEPENDS src/backends/webgpu/intellect-webgpu.js cmake/EmbedFile.cmake
    COMMENT "Embedding the WebGPU browser runtime"
    VERBATIM)
target_sources(intellect_core PRIVATE "${viz_viewer_header}" "${webgpu_runtime_header}")
target_include_directories(intellect_core PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
if(WIN32)
    target_link_libraries(intellect_core PUBLIC ws2_32) # the viewer's local server
endif()
target_compile_features(intellect_core PUBLIC cxx_std_20)
find_package(Threads REQUIRED) # the CPU kernel worker pool
target_link_libraries(intellect_core PUBLIC ${CMAKE_DL_LIBS} Threads::Threads)
target_compile_definitions(intellect_core PUBLIC INTELLECT_ENABLE_CUDA=$<BOOL:${INTELLECT_ENABLE_CUDA}>)
if(INTELLECT_ENABLE_CUDA)
    target_link_libraries(intellect_core PUBLIC CUDA::nvrtc CUDA::cuda_driver)
endif()
set_target_properties(intellect_core PROPERTIES CXX_EXTENSIONS OFF)
# An enum switch without a default must name every enumerator; adding a default
# disables the check. MSVC's C4062 is off by default.
set(intellect_exhaustive_switch $<IF:$<CXX_COMPILER_ID:MSVC>,/we4062,-Werror=switch>)
target_compile_options(intellect_core PRIVATE ${intellect_exhaustive_switch})

include(cmake/Sanitizers.cmake)
intellect_enable_sanitizers(intellect_core)

set_property(SOURCE src/runtime/jit.cpp src/runtime/schedule_search.cpp src/viz/viz.cpp APPEND PROPERTY
    COMPILE_DEFINITIONS "INTELLECT_VERSION=\"${PROJECT_VERSION}\"")

# Default compilers for JitKernel when JitOptions::compiler is empty. They are
# baked into the library, independent of BUILD_TESTING. Set one to OFF to
# leave it unconfigured, so the JIT searches PATH at run time instead.
include(cmake/Compilers.cmake)
foreach(variable INTELLECT_JIT_CC INTELLECT_JIT_CLANG)
    if(${variable})
        file(TO_CMAKE_PATH "${${variable}}" jit_compiler)
        set_property(SOURCE src/runtime/jit.cpp APPEND PROPERTY
            COMPILE_DEFINITIONS "${variable}=\"${jit_compiler}\"")
        message(STATUS "JIT default ${variable}: ${jit_compiler}")
    else()
        message(STATUS "JIT default ${variable}: not configured (searched on PATH at run time)")
    endif()
endforeach()

# The command-line tool, with the libraries it links into the C++ files it runs.
# Projects that add intellect with add_subdirectory() get only the library.
option(INTELLECT_BUILD_CLI "Build the intellect command-line tool" ${PROJECT_IS_TOP_LEVEL})
if(INTELLECT_BUILD_CLI)
    add_library(intellect_cli_kernel STATIC src/cli/kernel.cpp)
    target_link_libraries(intellect_cli_kernel PUBLIC intellect::intellect)
    add_library(intellect_kernel_driver STATIC src/cli/kernel_driver.cpp)
    target_link_libraries(intellect_kernel_driver PUBLIC intellect_cli_kernel)
    add_library(intellect_source_capture STATIC src/cli/source_capture.cpp src/cli/report.cpp)
    target_link_libraries(intellect_source_capture PUBLIC intellect::intellect)
    target_link_libraries(intellect_cli_kernel PUBLIC intellect_source_capture)

    add_executable(intellect src/cli/main.cpp src/cli/list.cpp src/cli/source_runner.cpp
        src/cli/object.cpp src/cli/process.cpp)
    target_link_libraries(intellect PRIVATE intellect::intellect intellect_cli_kernel)
    target_compile_definitions(intellect PRIVATE "INTELLECT_VERSION=\"${PROJECT_VERSION}\"")
    # It compiles user files against these, so building the CLI builds them.
    add_dependencies(intellect intellect_kernel_driver intellect_source_capture)
    # UTF-8 arguments and file names, and long paths where Windows enables them.
    if(MINGW)
        enable_language(RC)
        target_sources(intellect PRIVATE src/cli/intellect.rc)
    elseif(WIN32)
        target_sources(intellect PRIVATE src/cli/intellect.manifest)
    endif()
    include(cmake/SourceRunner.cmake)
    intellect_configure_cuda_target(intellect)
    set_target_properties(intellect PROPERTIES CXX_EXTENSIONS OFF)
endif()

option(INTELLECT_BUILD_EXAMPLES "Build the benchmark programs in examples/benchmarks and test the examples" ${PROJECT_IS_TOP_LEVEL})
include(cmake/Testing.cmake)
include(CTest)
# The tests drive the CLI.
if(BUILD_TESTING AND INTELLECT_BUILD_CLI)
    target_compile_definitions(intellect_core PRIVATE INTELLECT_CUDA_TEST_HOOKS=1)
    add_subdirectory(tests)
endif()

include(cmake/CudaTuneFingerprint.cmake)

if(INTELLECT_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()
