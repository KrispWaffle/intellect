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
