if(NOT INTELLECT_ENABLE_CUDA)
    return()
endif()

file(GLOB_RECURSE fingerprint_inputs CONFIGURE_DEPENDS
    "${PROJECT_SOURCE_DIR}/src/*.cpp" "${PROJECT_SOURCE_DIR}/src/*.hpp")
file(GLOB fingerprint_cmake_inputs CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/cmake/*.cmake")
list(APPEND fingerprint_inputs ${fingerprint_cmake_inputs})
list(APPEND fingerprint_inputs "${PROJECT_SOURCE_DIR}/CMakeLists.txt")
list(SORT fingerprint_inputs)
set(fingerprint_sources_list "${PROJECT_BINARY_DIR}/cuda-fingerprint/sources.txt")
set(fingerprint_sources_cpp "${PROJECT_BINARY_DIR}/cuda-fingerprint/cuda_source_fingerprint.cpp")
string(JOIN "\n" fingerprint_sources_content ${fingerprint_inputs})
file(CONFIGURE OUTPUT "${fingerprint_sources_list}" CONTENT "${fingerprint_sources_content}\n" @ONLY)
add_custom_command(OUTPUT "${fingerprint_sources_cpp}"
    COMMAND "${CMAKE_COMMAND}" "-DLIST=${fingerprint_sources_list}" "-DROOT=${PROJECT_SOURCE_DIR}"
        "-DOUTPUT=${fingerprint_sources_cpp}" -P "${PROJECT_SOURCE_DIR}/cmake/CudaCacheSources.cmake"
    DEPENDS ${fingerprint_inputs} "${fingerprint_sources_list}"
    COMMENT "Fingerprinting the sources for the CUDA caches"
    VERBATIM)
target_sources(intellect_core PRIVATE "${fingerprint_sources_cpp}")

set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CXX_COMPILER}")
set(fingerprint_build_record "${CMAKE_CXX_COMPILER_ID};${CMAKE_CXX_COMPILER_VERSION};${CMAKE_CXX_COMPILER};${CMAKE_CXX_COMPILER_TARGET};${CMAKE_GENERATOR};${CMAKE_GENERATOR_PLATFORM};${CMAKE_GENERATOR_TOOLSET};${CMAKE_SIZEOF_VOID_P};${CMAKE_CXX_STANDARD};${CMAKE_CXX_FLAGS};${CMAKE_INTERPROCEDURAL_OPTIMIZATION};${CMAKE_MSVC_RUNTIME_LIBRARY}")
file(SHA256 "${CMAKE_CXX_COMPILER}" fingerprint_compiler_hash)
string(APPEND fingerprint_build_record ";${fingerprint_compiler_hash}")
# nvrtcVersion reports only major/minor. Include the selected toolkit's actual
# compiler/builtins bytes so a patch upgrade invalidates persistent PTX after
# reconfiguration.
set(fingerprint_nvrtc_inputs ${cuda_runtime_dlls})
foreach(target CUDA::nvrtc CUDA::nvrtc_builtins)
    if(TARGET ${target})
        get_target_property(fingerprint_nvrtc_location ${target} IMPORTED_LOCATION)
        if(fingerprint_nvrtc_location AND EXISTS "${fingerprint_nvrtc_location}")
            list(APPEND fingerprint_nvrtc_inputs "${fingerprint_nvrtc_location}")
            get_filename_component(fingerprint_nvrtc_directory "${fingerprint_nvrtc_location}" DIRECTORY)
            file(GLOB fingerprint_nvrtc_builtins CONFIGURE_DEPENDS
                "${fingerprint_nvrtc_directory}/libnvrtc-builtins.so*"
                "${fingerprint_nvrtc_directory}/libnvrtc-builtins*.dylib")
            list(APPEND fingerprint_nvrtc_inputs ${fingerprint_nvrtc_builtins})
        endif()
    endif()
endforeach()
if(NOT fingerprint_nvrtc_inputs)
    message(FATAL_ERROR "Cannot fingerprint the selected NVRTC compiler for the persistent cache")
endif()
list(REMOVE_DUPLICATES fingerprint_nvrtc_inputs)
list(SORT fingerprint_nvrtc_inputs)
string(APPEND fingerprint_build_record ";CUDAToolkit_VERSION=${CUDAToolkit_VERSION}")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${fingerprint_nvrtc_inputs})
foreach(input IN LISTS fingerprint_nvrtc_inputs)
    file(SHA256 "${input}" input_hash)
    string(APPEND fingerprint_build_record ";nvrtc=${input}:${input_hash}")
endforeach()
get_cmake_property(fingerprint_build_variables VARIABLES)
foreach(variable IN LISTS fingerprint_build_variables)
    if(variable MATCHES "^CMAKE_CXX_FLAGS")
        string(APPEND fingerprint_build_record ";${variable}=${${variable}}")
    endif()
endforeach()
string(SHA256 fingerprint_build_hash "${fingerprint_build_record}")
file(GENERATE OUTPUT "${PROJECT_BINARY_DIR}/cuda-fingerprint/$<CONFIG>/cuda_build_fingerprint.hpp"
    CONTENT "#pragma once\ninline constexpr char cuda_host_build_fingerprint[] = R\"fingerprint(${fingerprint_build_hash};$<CONFIG>;$<JOIN:$<TARGET_PROPERTY:intellect_core,COMPILE_OPTIONS>,;>;$<JOIN:$<TARGET_PROPERTY:intellect_core,COMPILE_DEFINITIONS>,;>)fingerprint\";\nextern const char cuda_source_fingerprint[];\n")
target_include_directories(intellect_core PRIVATE "${PROJECT_BINARY_DIR}/cuda-fingerprint/$<CONFIG>")
