# Test suite entry point: toolchains, labels and arguments shared by every
# area, and the `check` target. Each area directory below registers its own
# programs and CTest entries. See docs/testing.md.
find_package(Python3 3.9 REQUIRED COMPONENTS Interpreter)
find_package(Threads REQUIRED)

# Generated assembly drivers use GNU inline assembly and ABI attributes.
# This compiler is independent of the C++ compiler, which can also be MSVC.
find_program(INTELLECT_TEST_CC NAMES gcc clang
    HINTS ${intellect_llvm_paths}
    DOC "GCC-compatible C compiler for generated C and assembly tests")
if(NOT INTELLECT_TEST_CC)
    message(FATAL_ERROR
        "Tests need gcc or clang. Set INTELLECT_TEST_CC to its full path, "
        "or configure with -DBUILD_TESTING=OFF.")
endif()

option(INTELLECT_REQUIRE_LLVM "Fail configuration if LLVM tests cannot find clang" OFF)
find_program(INTELLECT_CLANG NAMES clang
    HINTS ${intellect_llvm_paths}
    DOC "Clang 15+ executable for compiling generated LLVM IR")
if(INTELLECT_REQUIRE_LLVM AND NOT INTELLECT_CLANG)
    message(FATAL_ERROR
        "LLVM tests are required. Install clang or set INTELLECT_CLANG to its full path.")
endif()
message(STATUS "Generated C/assembly test compiler: ${INTELLECT_TEST_CC}")
if(INTELLECT_CLANG)
    message(STATUS "LLVM test compiler: ${INTELLECT_CLANG}")
else()
    message(STATUS "LLVM execution test will be skipped (clang not found)")
endif()

find_program(INTELLECT_TEST_NODE NAMES node nodejs
    DOC "Optional Node.js runtime for viewer layout tests")

# Every test carries one suite label naming the area that owns it, plus any
# number of the other labels. intellect_add_test() rejects unlisted labels.
set(INTELLECT_TEST_SUITES codegen jit nn viz schedule execution cuda webgpu tools examples)
set(INTELLECT_TEST_LABELS ${INTELLECT_TEST_SUITES}
    unit        # in-process checks and the fixture setups that generate artifacts
    deep        # one deep-graph case per process
    fuzz        # bounded, seeded graph generation and numerical comparisons
    backend c asm asm-windows asm-sysv llvm   # generated code compiled and run natively
    cli         # the intellect executable
    source      # CUDA and WGSL source and metadata checks that need no toolkit or Dawn
    compile     # NVRTC compilation without a GPU
    hardware    # needs a CUDA device or WebGPU adapter; added by GPU and GPU_EXCLUSIVE
    residency tuning)

# Arguments shared by several areas.
set(intellect_llvm_args)
if(INTELLECT_CLANG)
    list(APPEND intellect_llvm_args --clang "${INTELLECT_CLANG}")
endif()
if(INTELLECT_REQUIRE_LLVM)
    list(APPEND intellect_llvm_args --require-llvm)
endif()
# Programs that also check JitKernel's configured default compilers.
set(intellect_default_compiler_args)
if(INTELLECT_JIT_CC)
    list(APPEND intellect_default_compiler_args --default-cc)
endif()
if(INTELLECT_JIT_CLANG)
    list(APPEND intellect_default_compiler_args --default-clang)
endif()
set(intellect_kernel_runner "${PROJECT_SOURCE_DIR}/tools/run_tests.py")

# intellect_add_kernel_tests(<prefix> <program> <fixture> <artifacts> <labels>...)
# <prefix>unit runs <program>'s in-process checks and writes every numeric case
# as kernels plus a C driver into <artifacts>. It is the setup of <fixture>, so
# CTest runs it before any selected <prefix>c, asm-windows, asm-sysv or llvm
# group, which compile and run those files. Unsupported assembly targets and a
# missing optional clang skip with 77.
function(intellect_add_kernel_tests prefix program fixture artifacts)
    intellect_add_test("${prefix}unit" TIMEOUT 300 LABELS ${ARGN} unit
        COMMAND Python3::Interpreter "${intellect_kernel_runner}" unit
            --tests "$<TARGET_FILE:${program}>" --artifacts "${artifacts}"
        PROPERTIES FIXTURES_SETUP ${fixture})
    foreach(group c asm-windows asm-sysv llvm)
        intellect_add_test("${prefix}${group}" TIMEOUT 300 LABELS ${ARGN} backend ${group}
            COMMAND Python3::Interpreter "${intellect_kernel_runner}" ${group}
                --artifacts "${artifacts}" --cc "${INTELLECT_TEST_CC}" ${intellect_llvm_args}
            PROPERTIES FIXTURES_REQUIRED ${fixture} SKIP_RETURN_CODE 77)
    endforeach()
endfunction()

# CTest reads this spec from the build tree, so any `ctest` run, `check`
# included, gives GPU tests two slots on one device (see intellect_add_test).
set(CTEST_RESOURCE_SPEC_FILE "${CMAKE_CURRENT_SOURCE_DIR}/gpu_resources.json")
cmake_host_system_information(RESULT intellect_check_jobs QUERY NUMBER_OF_PHYSICAL_CORES)
add_custom_target(check
    COMMAND "${CMAKE_CTEST_COMMAND}" --output-on-failure --no-tests=error
        --parallel ${intellect_check_jobs} -C "$<CONFIG>"
    WORKING_DIRECTORY "${PROJECT_BINARY_DIR}"
    USES_TERMINAL
    COMMENT "Running the test suite"
)
add_dependencies(check intellect)

add_subdirectory(support)
add_subdirectory(codegen)
add_subdirectory(jit)
add_subdirectory(nn)
add_subdirectory(viz)
add_subdirectory(schedule)
add_subdirectory(execution)
add_subdirectory(cuda)
add_subdirectory(webgpu)
add_subdirectory(tools)
if(INTELLECT_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()
