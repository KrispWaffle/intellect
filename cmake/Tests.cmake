find_package(Python3 3.9 REQUIRED COMPONENTS Interpreter)

# Generated assembly drivers use GNU inline assembly and ABI attributes.
# This compiler is independent of the C++ compiler, which can also be MSVC.
find_program(INTELLECT_TEST_CC NAMES gcc clang
    DOC "GCC-compatible C compiler for generated C and assembly tests")
if(NOT INTELLECT_TEST_CC)
    message(FATAL_ERROR
        "Tests need gcc or clang. Set INTELLECT_TEST_CC to its full path, "
        "or configure with -DBUILD_TESTING=OFF.")
endif()

option(INTELLECT_REQUIRE_LLVM "Fail configuration if LLVM tests cannot find clang" OFF)
find_program(INTELLECT_CLANG NAMES clang
    HINTS "$ENV{LOCALAPPDATA}/Programs/LLVM/bin" "$ENV{ProgramFiles}/LLVM/bin"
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

add_executable(intellect_tests src/tests/tests.cpp src/tests/numeric_cases.cpp)
target_link_libraries(intellect_tests PRIVATE intellect::intellect)
set_target_properties(intellect_tests PROPERTIES CXX_EXTENSIONS OFF)

set(test_runner "${PROJECT_SOURCE_DIR}/tools/run_tests.py")
# Debug and Release must never overwrite each other's generated test files.
set(test_artifacts "${PROJECT_BINARY_DIR}/test-artifacts/$<CONFIG>")
add_test(NAME unit COMMAND Python3::Interpreter "${test_runner}" unit
    --tests "$<TARGET_FILE:intellect_tests>" --artifacts "${test_artifacts}")
set_tests_properties(unit PROPERTIES
    FIXTURES_SETUP kernels TIMEOUT 300 LABELS "unit")

function(intellect_deep_test name depth)
    add_test(NAME "deep.${name}" COMMAND intellect_tests --deep "${name}" "${depth}")
    set_tests_properties("deep.${name}" PROPERTIES TIMEOUT 300 LABELS "deep")
endfunction()
intellect_deep_test(array_chain 20000)
intellect_deep_test(scalar_chain 20000)
intellect_deep_test(shared_dag 20000)
intellect_deep_test(tensor_teardown 200000)
intellect_deep_test(iop_teardown 200000)

set(llvm_args)
if(INTELLECT_CLANG)
    list(APPEND llvm_args --clang "${INTELLECT_CLANG}")
endif()
if(INTELLECT_REQUIRE_LLVM)
    list(APPEND llvm_args --require-llvm)
endif()
foreach(group c asm-windows asm-sysv llvm)
    add_test(NAME "${group}" COMMAND Python3::Interpreter "${test_runner}" "${group}"
        --artifacts "${test_artifacts}" --cc "${INTELLECT_TEST_CC}" ${llvm_args})
    set_tests_properties("${group}" PROPERTIES
        FIXTURES_REQUIRED kernels SKIP_RETURN_CODE 77 TIMEOUT 300 LABELS "backend;${group}")
endforeach()

add_test(NAME cli COMMAND Python3::Interpreter "${test_runner}" cli
    --cli "$<TARGET_FILE:intellect>" --artifacts "${test_artifacts}"
    --cc "${INTELLECT_TEST_CC}" ${llvm_args})
# The setup owns the artifact directory. Start CLI work only after it finishes.
set_tests_properties(cli PROPERTIES FIXTURES_REQUIRED kernels TIMEOUT 120 LABELS "cli")

# Native JIT execution. The sleeper stands in for a compiler that never exits.
add_executable(intellect_jit_tests src/tests/tests_jit.cpp)
target_link_libraries(intellect_jit_tests PRIVATE intellect::intellect)
add_executable(intellect_jit_sleeper src/tests/sleeper.cpp)
set_target_properties(intellect_jit_tests intellect_jit_sleeper PROPERTIES
    CXX_EXTENSIONS OFF)
set(jit_args --work-root "${PROJECT_BINARY_DIR}/jit-work/$<CONFIG>"
    --cc "${INTELLECT_TEST_CC}" --sleeper "$<TARGET_FILE:intellect_jit_sleeper>"
    ${llvm_args})
if(INTELLECT_JIT_CC)
    list(APPEND jit_args --default-cc)
endif()
if(INTELLECT_JIT_CLANG)
    list(APPEND jit_args --default-clang)
endif()
add_test(NAME jit COMMAND intellect_jit_tests ${jit_args})
set_tests_properties(jit PROPERTIES TIMEOUT 600 LABELS "jit")

# New ops, autograd and nn through the native JIT (C, plus LLVM with clang).
add_executable(intellect_nn_tests src/tests/tests_nn.cpp)
target_link_libraries(intellect_nn_tests PRIVATE intellect::intellect)
set_target_properties(intellect_nn_tests PROPERTIES CXX_EXTENSIONS OFF)
set(nn_args --work-root "${PROJECT_BINARY_DIR}/nn-work/$<CONFIG>" --cc "${INTELLECT_TEST_CC}")
if(INTELLECT_CLANG)
    list(APPEND nn_args --clang "${INTELLECT_CLANG}")
endif()
add_test(NAME nn COMMAND intellect_nn_tests ${nn_args})
set_tests_properties(nn PROPERTIES TIMEOUT 300 LABELS "jit;nn")

# VIZ traces: in-process checks, then test_viz.py validates the files written.
# VIZ=0 so a VIZ=1 shell cannot turn tracing on behind the test's back.
add_executable(intellect_viz_tests src/tests/tests_viz.cpp)
target_link_libraries(intellect_viz_tests PRIVATE intellect::intellect)
set_target_properties(intellect_viz_tests PROPERTIES CXX_EXTENSIONS OFF)
intellect_configure_cuda_target(intellect_viz_tests)
add_test(NAME viz COMMAND Python3::Interpreter "${PROJECT_SOURCE_DIR}/src/tests/test_viz.py"
    --exe "$<TARGET_FILE:intellect_viz_tests>" --out "${PROJECT_BINARY_DIR}/viz-test/$<CONFIG>"
    --cc "${INTELLECT_TEST_CC}")
set_tests_properties(viz PROPERTIES TIMEOUT 300 LABELS "viz;jit" ENVIRONMENT "VIZ=0")

find_program(INTELLECT_TEST_NODE NAMES node nodejs
    DOC "Optional Node.js runtime for viewer layout tests")
if(INTELLECT_TEST_NODE)
    add_test(NAME viz.layout COMMAND "${INTELLECT_TEST_NODE}"
        "${PROJECT_SOURCE_DIR}/src/tests/test_viz_layout.cjs")
    set_tests_properties(viz.layout PROPERTIES TIMEOUT 60 LABELS "viz;unit")
endif()

foreach(suite build runner cuda_runner)
    add_test(NAME "tools.${suite}" COMMAND Python3::Interpreter
        "${PROJECT_SOURCE_DIR}/tools/test_${suite}.py"
        "${PROJECT_BINARY_DIR}/tool-tests/$<CONFIG>/${suite}")
    set_tests_properties("tools.${suite}" PROPERTIES TIMEOUT 60 LABELS "tools")
endforeach()

add_executable(intellect_schedule_tests src/tests/tests_schedule.cpp src/tests/numeric_cases.cpp)
target_link_libraries(intellect_schedule_tests PRIVATE intellect::intellect)
add_test(NAME schedule.plan COMMAND intellect_schedule_tests)
set_tests_properties(schedule.plan PROPERTIES TIMEOUT 300 LABELS "schedule;unit")
# Forced CPU blocks through the native JIT: input rebinding and source mutants.
add_test(NAME schedule.native COMMAND intellect_schedule_tests --native
    --work-root "${PROJECT_BINARY_DIR}/schedule-native/$<CONFIG>"
    --cc "${INTELLECT_TEST_CC}" ${llvm_args})
set_tests_properties(schedule.native PROPERTIES TIMEOUT 600 LABELS "schedule;jit")

add_executable(intellect_schedule_numeric_tests src/tests/tests.cpp src/tests/numeric_cases.cpp)
target_link_libraries(intellect_schedule_numeric_tests PRIVATE intellect::intellect)
target_compile_definitions(intellect_schedule_numeric_tests PRIVATE INTELLECT_TEST_SCHEDULE_DEFAULT=1)
set_target_properties(intellect_schedule_tests intellect_schedule_numeric_tests PROPERTIES CXX_EXTENSIONS OFF)
set(schedule_artifacts "${PROJECT_BINARY_DIR}/schedule-test-artifacts/$<CONFIG>")
add_test(NAME schedule.unit COMMAND Python3::Interpreter "${test_runner}" unit
    --tests "$<TARGET_FILE:intellect_schedule_numeric_tests>" --artifacts "${schedule_artifacts}")
set_tests_properties(schedule.unit PROPERTIES FIXTURES_SETUP schedule_kernels TIMEOUT 300 LABELS "schedule;unit")
foreach(group c asm-windows asm-sysv llvm)
    add_test(NAME "schedule.${group}" COMMAND Python3::Interpreter "${test_runner}" "${group}"
        --artifacts "${schedule_artifacts}" --cc "${INTELLECT_TEST_CC}" ${llvm_args})
    set_tests_properties("schedule.${group}" PROPERTIES FIXTURES_REQUIRED schedule_kernels
        SKIP_RETURN_CODE 77 TIMEOUT 300 LABELS "schedule;backend;${group}")
endforeach()

add_custom_target(check
    COMMAND "${CMAKE_CTEST_COMMAND}" --output-on-failure --no-tests=error -C "$<CONFIG>"
    DEPENDS intellect intellect_tests intellect_jit_tests intellect_jit_sleeper intellect_nn_tests
        intellect_viz_tests intellect_schedule_tests intellect_schedule_numeric_tests
    WORKING_DIRECTORY "${PROJECT_BINARY_DIR}"
    USES_TERMINAL
    COMMENT "Running the test suite"
)

add_executable(intellect_cuda_source_tests src/tests/tests_cuda_source.cpp)
target_link_libraries(intellect_cuda_source_tests PRIVATE intellect::intellect)
add_test(NAME cuda.source COMMAND intellect_cuda_source_tests)
set_tests_properties(cuda.source PROPERTIES TIMEOUT 120 LABELS "cuda;source")
add_dependencies(check intellect_cuda_source_tests)

add_executable(intellect_cuda_access_tests src/tests/tests_cuda_access.cpp)
target_link_libraries(intellect_cuda_access_tests PRIVATE intellect::intellect)
target_compile_definitions(intellect_cuda_access_tests PRIVATE INTELLECT_CUDA_TEST_HOOKS=1)
set_target_properties(intellect_cuda_access_tests PROPERTIES CXX_EXTENSIONS OFF)
add_test(NAME cuda.access COMMAND intellect_cuda_access_tests)
set_tests_properties(cuda.access PROPERTIES TIMEOUT 300 LABELS "cuda;source;unit")
add_dependencies(check intellect_cuda_access_tests)
foreach(target intellect_tests intellect_jit_tests intellect_cuda_source_tests intellect_cuda_access_tests
        intellect_schedule_tests intellect_schedule_numeric_tests)
    intellect_configure_cuda_target(${target})
endforeach()

add_executable(intellect_cuda_tuning_source_tests src/tests/tests_cuda_tuning_source.cpp)
target_link_libraries(intellect_cuda_tuning_source_tests PRIVATE intellect::intellect)
target_compile_definitions(intellect_cuda_tuning_source_tests PRIVATE INTELLECT_CUDA_TEST_HOOKS=1)
set_target_properties(intellect_cuda_tuning_source_tests PROPERTIES CXX_EXTENSIONS OFF)
intellect_configure_cuda_target(intellect_cuda_tuning_source_tests)
add_test(NAME cuda.tuning.source COMMAND intellect_cuda_tuning_source_tests)
set_tests_properties(cuda.tuning.source PROPERTIES TIMEOUT 120 LABELS "cuda;source;unit")
add_dependencies(check intellect_cuda_tuning_source_tests)

# Device-first Kernel wrapper. The configured unit proves execution.hpp stands
# alone and keeps CUDA SDK headers out of its interface.
file(CONFIGURE OUTPUT "${PROJECT_BINARY_DIR}/execution_header.cpp" CONTENT [[
#include "execution.hpp"
#if defined(CUDA_VERSION) || defined(__cuda_cuda_h__) || defined(__NVRTC_H__)
#error "execution.hpp must not include CUDA SDK headers"
#endif
]])
add_executable(intellect_execution_tests src/tests/tests_execution.cpp
    "${PROJECT_BINARY_DIR}/execution_header.cpp")
target_link_libraries(intellect_execution_tests PRIVATE intellect::intellect)
set_target_properties(intellect_execution_tests PROPERTIES CXX_EXTENSIONS OFF)
if(MSVC)
    target_compile_options(intellect_execution_tests PRIVATE /fp:strict)
else()
    target_compile_options(intellect_execution_tests PRIVATE -fno-fast-math -ffp-contract=off)
endif()
intellect_configure_cuda_target(intellect_execution_tests)
# The test moves into its work root, so omitted native options stay in the build tree.
set(execution_args --work-root "${PROJECT_BINARY_DIR}/execution-work/$<CONFIG>"
    --cc "${INTELLECT_TEST_CC}" --sleeper "$<TARGET_FILE:intellect_jit_sleeper>" ${llvm_args})
if(INTELLECT_JIT_CC)
    list(APPEND execution_args --default-cc)
endif()
if(INTELLECT_JIT_CLANG)
    list(APPEND execution_args --default-clang)
endif()
add_test(NAME execution COMMAND intellect_execution_tests ${execution_args})
set_tests_properties(execution PROPERTIES TIMEOUT 600 LABELS "execution;jit")
set(execution_cli_args --cli "$<TARGET_FILE:intellect>" --cc "${INTELLECT_TEST_CC}"
    --scratch "${PROJECT_BINARY_DIR}/execution-cli/$<CONFIG>" --cuda "$<BOOL:${INTELLECT_ENABLE_CUDA}>")
if(INTELLECT_JIT_CC)
    list(APPEND execution_cli_args --default-cc)
endif()
add_test(NAME execution.cli COMMAND Python3::Interpreter
    "${PROJECT_SOURCE_DIR}/src/tests/test_execution_cli.py" ${execution_cli_args})
set_tests_properties(execution.cli PROPERTIES TIMEOUT 120 LABELS "execution;cli")
add_dependencies(check intellect_execution_tests)

find_package(Threads REQUIRED)
add_executable(intellect_cuda_tune_key_tests src/tests/tests_cuda_tune_key.cpp)
target_link_libraries(intellect_cuda_tune_key_tests PRIVATE intellect::intellect Threads::Threads)
target_compile_definitions(intellect_cuda_tune_key_tests PRIVATE INTELLECT_CUDA_TEST_HOOKS=1)
set_target_properties(intellect_cuda_tune_key_tests PROPERTIES CXX_EXTENSIONS OFF)
intellect_configure_cuda_target(intellect_cuda_tune_key_tests)
add_test(NAME cuda.tune.key COMMAND intellect_cuda_tune_key_tests)
set_tests_properties(cuda.tune.key PROPERTIES TIMEOUT 120 LABELS "cuda;source;unit")
add_dependencies(check intellect_cuda_tune_key_tests)

if(INTELLECT_ENABLE_CUDA)
    add_executable(intellect_cuda_smoke src/tests/cuda_smoke.cpp)
    target_compile_features(intellect_cuda_smoke PRIVATE cxx_std_20)
    target_link_libraries(intellect_cuda_smoke PRIVATE CUDA::nvrtc CUDA::cuda_driver)
    add_executable(intellect_cuda_tests src/tests/tests_cuda.cpp src/tests/numeric_cases.cpp)
    target_link_libraries(intellect_cuda_tests PRIVATE intellect::intellect)
    add_executable(intellect_cuda_compile_tests src/tests/tests_cuda_compile.cpp src/tests/numeric_cases.cpp)
    target_link_libraries(intellect_cuda_compile_tests PRIVATE intellect::intellect)
    add_executable(intellect_cuda_tuning_tests src/tests/tests_cuda_tuning.cpp src/tests/numeric_cases.cpp)
    target_link_libraries(intellect_cuda_tuning_tests PRIVATE intellect::intellect)
    target_compile_definitions(intellect_cuda_tuning_tests PRIVATE INTELLECT_CUDA_TEST_HOOKS=1)
    set_target_properties(intellect_cuda_tuning_tests PROPERTIES CXX_EXTENSIONS OFF)
    if(MSVC)
        target_compile_options(intellect_cuda_tuning_tests PRIVATE /fp:strict)
    else()
        target_compile_options(intellect_cuda_tuning_tests PRIVATE -fno-fast-math -ffp-contract=off)
    endif()
    intellect_configure_cuda_target(intellect_cuda_tuning_tests)
    intellect_add_cuda_test(cuda.tuning intellect_cuda_tuning_tests)
    set_tests_properties(cuda.tuning PROPERTIES FIXTURES_REQUIRED cuda_driver
        TIMEOUT 600 LABELS "cuda;hardware;tuning" SKIP_RETURN_CODE 77 RESOURCE_LOCK intellect_gpu)
    add_dependencies(check intellect_cuda_tuning_tests)
    add_executable(intellect_cuda_residency_tests src/tests/tests_cuda_residency.cpp src/tests/numeric_cases.cpp)
    target_link_libraries(intellect_cuda_residency_tests PRIVATE intellect::intellect)
    target_compile_definitions(intellect_cuda_residency_tests PRIVATE INTELLECT_CUDA_TEST_HOOKS=1)
    set_target_properties(intellect_cuda_residency_tests PROPERTIES CXX_EXTENSIONS OFF)
    if(MSVC)
        target_compile_options(intellect_cuda_residency_tests PRIVATE /fp:strict)
    else()
        target_compile_options(intellect_cuda_residency_tests PRIVATE -fno-fast-math -ffp-contract=off)
    endif()
    foreach(target intellect_cuda_smoke intellect_cuda_tests intellect_cuda_compile_tests intellect_cuda_residency_tests)
        intellect_configure_cuda_target(${target})
    endforeach()
    intellect_add_cuda_test(cuda.smoke intellect_cuda_smoke)
    intellect_add_cuda_test(cuda.compile intellect_cuda_compile_tests COMPILE_ONLY ARGS --compile-only)
    intellect_add_cuda_test(cuda.hardware intellect_cuda_tests)
    intellect_add_cuda_test(cuda.residency intellect_cuda_residency_tests)
    set_tests_properties(cuda.residency PROPERTIES FIXTURES_REQUIRED cuda_driver
        TIMEOUT 600 LABELS "cuda;hardware;residency" SKIP_RETURN_CODE 77 RESOURCE_LOCK intellect_gpu)
    intellect_add_cuda_test(cuda.schedule.compile intellect_cuda_compile_tests
        COMPILE_ONLY ARGS --compile-only --schedule-only)
    intellect_add_cuda_test(cuda.schedule.hardware intellect_cuda_tests ARGS --schedule-only)
    set_tests_properties(cuda.schedule.compile PROPERTIES TIMEOUT 300 LABELS "cuda;compile;schedule")
    set_tests_properties(cuda.schedule.hardware PROPERTIES FIXTURES_REQUIRED cuda_driver
        TIMEOUT 600 LABELS "cuda;hardware;schedule" SKIP_RETURN_CODE 77 RESOURCE_LOCK intellect_gpu)
    set_tests_properties(cuda.smoke PROPERTIES
        FIXTURES_SETUP cuda_driver TIMEOUT 120 LABELS "cuda;hardware" SKIP_RETURN_CODE 77 RESOURCE_LOCK intellect_gpu)
    set_tests_properties(cuda.hardware PROPERTIES
        FIXTURES_REQUIRED cuda_driver TIMEOUT 600 LABELS "cuda;hardware" SKIP_RETURN_CODE 77 RESOURCE_LOCK intellect_gpu)
    set_tests_properties(cuda.compile PROPERTIES TIMEOUT 300 LABELS "cuda;compile")
    add_dependencies(check intellect_cuda_smoke intellect_cuda_tests intellect_cuda_compile_tests intellect_cuda_residency_tests)

    add_executable(intellect_execution_cuda_tests src/tests/tests_execution_cuda.cpp)
    target_link_libraries(intellect_execution_cuda_tests PRIVATE intellect::intellect)
    target_compile_definitions(intellect_execution_cuda_tests PRIVATE INTELLECT_CUDA_TEST_HOOKS=1)
    set_target_properties(intellect_execution_cuda_tests PROPERTIES CXX_EXTENSIONS OFF)
    if(MSVC)
        target_compile_options(intellect_execution_cuda_tests PRIVATE /fp:strict)
    else()
        target_compile_options(intellect_execution_cuda_tests PRIVATE -fno-fast-math -ffp-contract=off)
    endif()
    intellect_configure_cuda_target(intellect_execution_cuda_tests)
    intellect_add_cuda_test(execution.cuda intellect_execution_cuda_tests)
    set_tests_properties(execution.cuda PROPERTIES FIXTURES_REQUIRED cuda_driver
        TIMEOUT 600 LABELS "execution;cuda;hardware" SKIP_RETURN_CODE 77 RESOURCE_LOCK intellect_gpu)
    add_dependencies(check intellect_execution_cuda_tests)
endif()
