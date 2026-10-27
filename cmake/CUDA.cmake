include_guard(GLOBAL)

function(intellect_find_cuda_runtime bin_dir output_dir output_dlls)
    # Search only the selected toolkit, never PATH or another CUDA installation.
    # CUDA 13.1+ uses bin/x64; earlier Windows toolkits use bin.
    foreach(directory "${bin_dir}/x64" "${bin_dir}")
        file(GLOB nvrtc "${directory}/nvrtc64_*.dll")
        file(GLOB builtins "${directory}/nvrtc-builtins64_*.dll")
        list(FILTER nvrtc EXCLUDE REGEX "\\.alt\\.dll$")
        list(FILTER builtins EXCLUDE REGEX "\\.alt\\.dll$")
        if(nvrtc AND builtins)
            set(${output_dir} "${directory}" PARENT_SCOPE)
            set(${output_dlls} ${nvrtc} ${builtins} PARENT_SCOPE)
            return()
        endif()
    endforeach()
    message(FATAL_ERROR "Cannot locate both NVRTC and NVRTC builtins DLLs in "
        "${bin_dir}/x64 or ${bin_dir}. Install the selected toolkit's NVRTC runtime.")
endfunction()

if(INTELLECT_ENABLE_CUDA)
    set(cuda_runtime_dir "${CUDAToolkit_BIN_DIR}")
    if(WIN32)
        intellect_find_cuda_runtime("${CUDAToolkit_BIN_DIR}" cuda_runtime_dir cuda_runtime_dlls)
    endif()
    # Keep CUDAToolkit_BIN_DIR unchanged: it also identifies headers/tooling.
    set(INTELLECT_CUDA_RUNTIME_DIR "${cuda_runtime_dir}" CACHE INTERNAL "CUDA runtime directory" FORCE)
    message(STATUS "CUDA runtime directory: ${INTELLECT_CUDA_RUNTIME_DIR}")
endif()

function(intellect_configure_cuda_target target)
    if(INTELLECT_ENABLE_CUDA AND WIN32)
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different ${cuda_runtime_dlls}
                "$<TARGET_FILE_DIR:${target}>"
            COMMAND_EXPAND_LISTS VERBATIM)
    endif()
endfunction()
