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

project(intellect LANGUAGES CXX)

option(INTELLECT_ENABLE_CUDA "Enable the NVRTC and CUDA Driver runtime" OFF)
option(INTELLECT_REQUIRE_CUDA_TESTS "Fail CUDA hardware tests when prerequisites are unavailable" OFF)
if(INTELLECT_REQUIRE_CUDA_TESTS AND NOT INTELLECT_ENABLE_CUDA)
    message(FATAL_ERROR "INTELLECT_REQUIRE_CUDA_TESTS requires INTELLECT_ENABLE_CUDA")
endif()
if(INTELLECT_ENABLE_CUDA)
    find_package(CUDAToolkit REQUIRED)
endif()
include(cmake/CUDA.cmake)

# Otherwise MinGW executables load whichever libstdc++-6.dll comes first on
# PATH, and the copy shipped with Git for Windows is incompatible.
if(MINGW)
    add_link_options(-static)
endif()

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Debug CACHE STRING "Build configuration" FORCE)
endif()

add_library(intellect_core STATIC
    src/graph.cpp
    src/tensor.cpp
    src/autograd.cpp
    src/nn.cpp
    src/schedule.cpp
    src/linearize.cpp
    src/kernel.cpp
    src/render/asm.cpp
    src/render/cstyle.cpp
    src/render/llvm.cpp
    src/render/validation.cpp
    src/jit.cpp
    src/execution.cpp
    src/function.cpp
    src/program_plan.cpp
    src/program.cpp
    src/resident_training.cpp
    src/backends/cuda/device.cpp
    src/backends/cuda/access.cpp
    src/backends/cuda/scratch_plan.cpp
    src/backends/cuda/semantic_key.cpp
    src/backends/cuda/tune_cache.cpp
    src/backends/cuda/jit.cpp
    src/backends/cuda/program.cpp
    src/backends/cuda/render.cpp
    src/viz/viz.cpp
    src/viz/server.cpp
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
target_sources(intellect_core PRIVATE "${viz_viewer_header}")
target_include_directories(intellect_core PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
if(WIN32)
    target_link_libraries(intellect_core PUBLIC ws2_32) # the viewer's local server
endif()
target_compile_features(intellect_core PUBLIC cxx_std_20)
target_link_libraries(intellect_core PUBLIC ${CMAKE_DL_LIBS})
target_compile_definitions(intellect_core PUBLIC INTELLECT_ENABLE_CUDA=$<BOOL:${INTELLECT_ENABLE_CUDA}>)
if(INTELLECT_ENABLE_CUDA)
    target_link_libraries(intellect_core PUBLIC CUDA::nvrtc CUDA::cuda_driver)
endif()
set_target_properties(intellect_core PROPERTIES CXX_EXTENSIONS OFF)

include(cmake/Sanitizers.cmake)
intellect_enable_sanitizers(intellect_core)

# Default compilers for JitKernel when JitOptions::compiler is empty. They are
# baked into the library, independent of BUILD_TESTING. Set one to OFF to
# leave it unconfigured, so the JIT searches PATH at run time instead.
find_program(INTELLECT_JIT_CC NAMES gcc clang cc
    DOC "Default GCC-compatible compiler for JIT C and assembly kernels")
find_program(INTELLECT_JIT_CLANG NAMES clang
    HINTS "$ENV{LOCALAPPDATA}/Programs/LLVM/bin" "$ENV{ProgramFiles}/LLVM/bin"
    DOC "Default clang for JIT LLVM IR kernels")
foreach(variable INTELLECT_JIT_CC INTELLECT_JIT_CLANG)
    if(${variable})
        file(TO_CMAKE_PATH "${${variable}}" jit_compiler)
        set_property(SOURCE src/jit.cpp APPEND PROPERTY
            COMPILE_DEFINITIONS "${variable}=\"${jit_compiler}\"")
        message(STATUS "JIT default ${variable}: ${jit_compiler}")
    else()
        message(STATUS "JIT default ${variable}: not configured (searched on PATH at run time)")
    endif()
endforeach()

add_library(intellect_cli_kernel STATIC src/cli_kernel.cpp)
target_link_libraries(intellect_cli_kernel PUBLIC intellect::intellect)
add_library(intellect_kernel_driver STATIC src/kernel_driver.cpp)
target_link_libraries(intellect_kernel_driver PUBLIC intellect_cli_kernel)
add_library(intellect_source_capture STATIC src/source_capture.cpp)
target_link_libraries(intellect_source_capture PUBLIC intellect::intellect)

add_executable(intellect src/main.cpp)
target_link_libraries(intellect PRIVATE intellect::intellect)
target_link_libraries(intellect PRIVATE intellect_cli_kernel)
add_dependencies(intellect intellect_kernel_driver intellect_source_capture)
include(cmake/Tasks.cmake)
include(cmake/SourceRunner.cmake)
intellect_configure_cuda_target(intellect)
set_target_properties(intellect PROPERTIES CXX_EXTENSIONS OFF)

option(INTELLECT_BUILD_EXAMPLES "Build the programs in examples/" ${PROJECT_IS_TOP_LEVEL})
include(cmake/Testing.cmake)
include(CTest)
if(BUILD_TESTING)
    target_compile_definitions(intellect_core PRIVATE INTELLECT_CUDA_TEST_HOOKS=1)
    add_subdirectory(tests)
endif()

include(cmake/CudaTuneFingerprint.cmake)

if(INTELLECT_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()
