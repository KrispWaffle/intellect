set(intellect_llvm_paths)
if(WIN32)
    list(APPEND intellect_llvm_paths
        "$ENV{LOCALAPPDATA}/Programs/LLVM/bin" "$ENV{ProgramFiles}/LLVM/bin")
endif()
find_program(INTELLECT_JIT_CLANG NAMES clang
    HINTS ${intellect_llvm_paths}
    DOC "Default clang for JIT C, assembly and LLVM IR kernels")
# A name such as clang-18 given on the command line names a program on PATH,
# and the JIT and the tests take its full path.
if(INTELLECT_JIT_CLANG AND NOT IS_ABSOLUTE "${INTELLECT_JIT_CLANG}")
    find_program(intellect_jit_clang_path NAMES "${INTELLECT_JIT_CLANG}" HINTS ${intellect_llvm_paths} NO_CACHE)
    if(intellect_jit_clang_path)
        set(INTELLECT_JIT_CLANG "${intellect_jit_clang_path}")
        if(DEFINED CACHE{INTELLECT_JIT_CLANG})
            set_property(CACHE INTELLECT_JIT_CLANG PROPERTY VALUE "${intellect_jit_clang_path}")
        endif()
    endif()
endif()
