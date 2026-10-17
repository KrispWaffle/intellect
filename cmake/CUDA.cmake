include_guard(GLOBAL)

function(intellect_configure_cuda_target target)
    if(INTELLECT_ENABLE_CUDA AND WIN32)
        file(GLOB cuda_runtime_dlls
            "${CUDAToolkit_BIN_DIR}/nvrtc64_*.dll"
            "${CUDAToolkit_BIN_DIR}/nvrtc-builtins64_*.dll")
        list(FILTER cuda_runtime_dlls EXCLUDE REGEX "\\.alt\\.dll$")
        if(NOT cuda_runtime_dlls)
            message(FATAL_ERROR "Cannot locate NVRTC runtime DLLs in ${CUDAToolkit_BIN_DIR}")
        endif()
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different ${cuda_runtime_dlls}
                "$<TARGET_FILE_DIR:${target}>"
            COMMAND_EXPAND_LISTS VERBATIM)
    endif()
endfunction()

# COMPILE_ONLY omits both the driver preflight and the --require argument.
function(intellect_add_cuda_test name target)
    cmake_parse_arguments(cuda "COMPILE_ONLY" "" "ARGS" ${ARGN})
    set(mode)
    set(required)
    if(NOT cuda_COMPILE_ONLY)
        list(APPEND mode --hardware)
        if(INTELLECT_REQUIRE_CUDA_TESTS)
            list(APPEND mode --require)
            list(APPEND required --require)
        endif()
    endif()
    add_test(NAME "${name}" COMMAND Python3::Interpreter
        "${PROJECT_SOURCE_DIR}/tools/run_cuda_test.py"
        --bin-dir "${CUDAToolkit_BIN_DIR}"
        --cache "${PROJECT_BINARY_DIR}/cuda-cache/$<CONFIG>"
        ${mode} -- "$<TARGET_FILE:${target}>" ${required} ${cuda_ARGS})
    if(NOT cuda_COMPILE_ONLY)
        set_tests_properties("${name}" PROPERTIES SKIP_RETURN_CODE 77)
    endif()
endfunction()
