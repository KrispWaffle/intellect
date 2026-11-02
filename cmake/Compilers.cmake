set(intellect_llvm_paths)
if(WIN32)
    list(APPEND intellect_llvm_paths
        "$ENV{LOCALAPPDATA}/Programs/LLVM/bin" "$ENV{ProgramFiles}/LLVM/bin")
endif()
find_program(INTELLECT_JIT_CC NAMES gcc clang cc
    HINTS ${intellect_llvm_paths}
    DOC "Default GCC-compatible compiler for JIT C and assembly kernels")
find_program(INTELLECT_JIT_CLANG NAMES clang
    HINTS ${intellect_llvm_paths}
    DOC "Default clang for JIT LLVM IR kernels")
