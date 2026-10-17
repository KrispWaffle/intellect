cmake_minimum_required(VERSION 3.21)

# Keep generated files away from the sources, even when invoked by an IDE.
file(REAL_PATH "${CMAKE_CURRENT_SOURCE_DIR}" intellect_source_dir)
file(REAL_PATH "${CMAKE_CURRENT_BINARY_DIR}" intellect_binary_dir)
if(intellect_source_dir STREQUAL intellect_binary_dir)
    message(FATAL_ERROR "Use an out-of-source build: cmake -S . -B build/debug")
endif()
foreach(directory src tools cmake examples .git)
    set(protected_dir "${intellect_source_dir}/${directory}")
    cmake_path(IS_PREFIX protected_dir "${intellect_binary_dir}" NORMALIZE is_protected)
    if(is_protected)
        message(FATAL_ERROR "The build directory must not be inside ${directory}/")
    endif()
endforeach()

project(intellect LANGUAGES CXX)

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
    src/linearize.cpp
    src/kernel.cpp
    src/render/asm.cpp
    src/render/cstyle.cpp
    src/render/llvm.cpp
    src/render/validation.cpp
)
add_library(intellect::intellect ALIAS intellect_core)
target_include_directories(intellect_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_features(intellect_core PUBLIC cxx_std_20)
set_target_properties(intellect_core PROPERTIES CXX_EXTENSIONS OFF)

add_executable(intellect src/main.cpp)
target_link_libraries(intellect PRIVATE intellect::intellect)
set_target_properties(intellect PROPERTIES CXX_EXTENSIONS OFF)

include(CTest)
if(BUILD_TESTING)
    include(cmake/Tests.cmake)
endif()

option(INTELLECT_BUILD_EXAMPLES "Build the programs in examples/" ${PROJECT_IS_TOP_LEVEL})
if(INTELLECT_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()
