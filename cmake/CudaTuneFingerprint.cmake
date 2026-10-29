file(GLOB tune_build_inputs CONFIGURE_DEPENDS
    "${PROJECT_SOURCE_DIR}/src/*.cpp" "${PROJECT_SOURCE_DIR}/src/*.hpp"
    "${PROJECT_SOURCE_DIR}/src/render/*.cpp" "${PROJECT_SOURCE_DIR}/src/render/*.hpp"
    "${PROJECT_SOURCE_DIR}/src/backends/cuda/*.cpp" "${PROJECT_SOURCE_DIR}/src/backends/cuda/*.hpp"
    "${PROJECT_SOURCE_DIR}/cmake/*.cmake")
list(APPEND tune_build_inputs "${PROJECT_SOURCE_DIR}/CMakeLists.txt")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    ${tune_build_inputs} "${CMAKE_CXX_COMPILER}")
list(SORT tune_build_inputs)
set(tune_build_record "${CMAKE_CXX_COMPILER_ID};${CMAKE_CXX_COMPILER_VERSION};${CMAKE_CXX_COMPILER};${CMAKE_CXX_COMPILER_TARGET};${CMAKE_GENERATOR};${CMAKE_GENERATOR_PLATFORM};${CMAKE_GENERATOR_TOOLSET};${CMAKE_SIZEOF_VOID_P};${CMAKE_CXX_STANDARD};${CMAKE_CXX_FLAGS};${CMAKE_INTERPROCEDURAL_OPTIMIZATION};${CMAKE_MSVC_RUNTIME_LIBRARY}")
file(SHA256 "${CMAKE_CXX_COMPILER}" tune_compiler_hash)
string(APPEND tune_build_record ";${tune_compiler_hash}")
# nvrtcVersion reports only major/minor. Include the selected toolkit's actual
# compiler/builtins bytes so a patch upgrade invalidates persistent PTX after
# reconfiguration. A runtime replaced after building still requires a rebuild.
if(INTELLECT_ENABLE_CUDA)
    set(tune_nvrtc_inputs ${cuda_runtime_dlls})
    foreach(target CUDA::nvrtc CUDA::nvrtc_builtins)
        if(TARGET ${target})
            get_target_property(tune_nvrtc_location ${target} IMPORTED_LOCATION)
            if(tune_nvrtc_location AND EXISTS "${tune_nvrtc_location}")
                list(APPEND tune_nvrtc_inputs "${tune_nvrtc_location}")
                get_filename_component(tune_nvrtc_directory "${tune_nvrtc_location}" DIRECTORY)
                file(GLOB tune_nvrtc_builtins CONFIGURE_DEPENDS
                    "${tune_nvrtc_directory}/libnvrtc-builtins.so*"
                    "${tune_nvrtc_directory}/libnvrtc-builtins*.dylib")
                list(APPEND tune_nvrtc_inputs ${tune_nvrtc_builtins})
            endif()
        endif()
    endforeach()
    if(NOT tune_nvrtc_inputs)
        message(FATAL_ERROR "Cannot fingerprint the selected NVRTC compiler for the persistent cache")
    endif()
    list(REMOVE_DUPLICATES tune_nvrtc_inputs)
    list(SORT tune_nvrtc_inputs)
    string(APPEND tune_build_record ";CUDAToolkit_VERSION=${CUDAToolkit_VERSION}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${tune_nvrtc_inputs})
    foreach(input IN LISTS tune_nvrtc_inputs)
        file(SHA256 "${input}" input_hash)
        string(APPEND tune_build_record ";nvrtc=${input}:${input_hash}")
    endforeach()
endif()
get_cmake_property(tune_build_variables VARIABLES)
foreach(variable IN LISTS tune_build_variables)
    if(variable MATCHES "^CMAKE_CXX_FLAGS")
        string(APPEND tune_build_record ";${variable}=${${variable}}")
    endif()
endforeach()
foreach(input IN LISTS tune_build_inputs)
    file(SHA256 "${input}" input_hash)
    file(RELATIVE_PATH input_name "${PROJECT_SOURCE_DIR}" "${input}")
    string(APPEND tune_build_record ";${input_name}=${input_hash}")
endforeach()
string(SHA256 tune_build_hash "${tune_build_record}")
file(GENERATE OUTPUT "${PROJECT_BINARY_DIR}/cuda-tune/$<CONFIG>/cuda_tune_build.hpp"
    CONTENT "#pragma once\ninline constexpr char cuda_tune_host_build[] = R\"tune(${tune_build_hash};$<CONFIG>;$<JOIN:$<TARGET_PROPERTY:intellect_core,COMPILE_OPTIONS>,;>;$<JOIN:$<TARGET_PROPERTY:intellect_core,COMPILE_DEFINITIONS>,;>)tune\";\n")
target_include_directories(intellect_core PRIVATE "${PROJECT_BINARY_DIR}/cuda-tune/$<CONFIG>")
