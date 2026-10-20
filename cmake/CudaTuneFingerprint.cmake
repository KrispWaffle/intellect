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
