include_guard(GLOBAL)
# INTELLECT_ENABLE_SANITIZERS builds the library, the CLI, and every test and
# example that links intellect::intellect with AddressSanitizer and
# UndefinedBehaviorSanitizer. Any report stops the process with a failing exit
# code. Code the JIT generates and compiles at run time is not instrumented.
option(INTELLECT_ENABLE_SANITIZERS
    "Build with AddressSanitizer and UndefinedBehaviorSanitizer (GCC/Clang, not Windows)" OFF)

# intellect_enable_sanitizers(<target>) adds the flags as PUBLIC usage
# requirements, so consumers compile and link with the same runtime. It does
# nothing while the option is OFF.
function(intellect_enable_sanitizers target)
    if(NOT INTELLECT_ENABLE_SANITIZERS)
        return()
    endif()
    if(WIN32 OR NOT CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
        message(FATAL_ERROR
            "INTELLECT_ENABLE_SANITIZERS needs GCC or Clang on Linux or macOS; this is "
            "${CMAKE_CXX_COMPILER_ID} on ${CMAKE_SYSTEM_NAME}. Configure with "
            "-DINTELLECT_ENABLE_SANITIZERS=OFF.")
    endif()
    # Without -fno-sanitize-recover, UBSan prints a report and carries on, and
    # the test still passes.
    set(flags -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer)
    include(CheckCXXSourceCompiles)
    string(REPLACE ";" " " CMAKE_REQUIRED_FLAGS "${flags}")
    set(CMAKE_REQUIRED_LINK_OPTIONS ${flags})
    unset(INTELLECT_SANITIZERS_LINK CACHE) # recheck after a runtime is installed
    check_cxx_source_compiles("int main() { return 0; }" INTELLECT_SANITIZERS_LINK)
    if(NOT INTELLECT_SANITIZERS_LINK)
        message(FATAL_ERROR
            "${CMAKE_CXX_COMPILER} cannot link with ${flags}. Install the compiler's "
            "sanitizer runtime (for example libclang-rt-<version>-dev on Ubuntu) or "
            "configure with -DINTELLECT_ENABLE_SANITIZERS=OFF.")
    endif()
    target_compile_options(${target} PUBLIC ${flags})
    target_link_options(${target} PUBLIC ${flags})
    message(STATUS "Sanitizers on ${target}: ${flags}")
endfunction()
