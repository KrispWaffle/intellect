file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/execution_header.cpp" CONTENT [[
#include "runtime/execution.hpp"
#include "frontend/resident_training.hpp"
#if defined(CUDA_VERSION) || defined(__cuda_cuda_h__) || defined(__NVRTC_H__)
#error "execution.hpp must not include CUDA SDK headers"
#endif
]])
intellect_add_test_program(intellect_execution_tests STRICT_FP
    SOURCES execution_tests.cpp "${CMAKE_CURRENT_BINARY_DIR}/execution_header.cpp")
intellect_test_work_dir(work execution-work)
intellect_add_test(execution TIMEOUT 600 LABELS execution jit
    COMMAND intellect_execution_tests --work-root "${work}" --cc "${INTELLECT_JIT_CLANG}"
        --sleeper "$<TARGET_FILE:intellect_jit_sleeper>"
        ${intellect_llvm_args})

intellect_add_test_program(intellect_function_tests STRICT_FP SOURCES function_tests.cpp)
intellect_test_work_dir(function_work function-work)
intellect_add_test(execution.function TIMEOUT 300 LABELS execution jit
    COMMAND intellect_function_tests --work-root "${function_work}" --cc "${INTELLECT_JIT_CLANG}")

intellect_add_test_program(intellect_storage_tests STRICT_FP SOURCES storage_tests.cpp)
intellect_test_work_dir(storage_work storage-work)
intellect_add_test(execution.storage TIMEOUT 300 LABELS execution jit
    COMMAND intellect_storage_tests --work-root "${storage_work}" --cc "${INTELLECT_JIT_CLANG}"
        ${intellect_llvm_args})
set(storage_webgpu_required)
if(INTELLECT_REQUIRE_WEBGPU_TESTS)
    set(storage_webgpu_required --require)
endif()
intellect_test_work_dir(storage_webgpu_work storage-webgpu-work)
intellect_add_test(execution.storage_webgpu GPU TIMEOUT 600 LABELS execution webgpu
    COMMAND intellect_storage_tests --webgpu ${storage_webgpu_required} --work-root "${storage_webgpu_work}"
    PROPERTIES SKIP_RETURN_CODE 77)

intellect_add_test_program(intellect_placement_tests STRICT_FP SOURCES placement_tests.cpp)
intellect_test_work_dir(placement_work placement-work)
intellect_add_test(execution.placement TIMEOUT 300 LABELS execution jit
    COMMAND intellect_placement_tests --work-root "${placement_work}" --cc "${INTELLECT_JIT_CLANG}")
intellect_test_work_dir(placement_webgpu_work placement-webgpu-work)
intellect_add_test(execution.placement_webgpu GPU TIMEOUT 600 LABELS execution webgpu
    COMMAND intellect_placement_tests --webgpu ${storage_webgpu_required} --work-root "${placement_webgpu_work}"
    PROPERTIES SKIP_RETURN_CODE 77)

intellect_add_test_program(intellect_program_forest_tests STRICT_FP SOURCES program_forest_tests.cpp)
intellect_add_test(execution.program_forest TIMEOUT 120 LABELS execution
    COMMAND intellect_program_forest_tests)

intellect_add_test_program(intellect_program_plan_tests STRICT_FP SOURCES program_plan_tests.cpp)
intellect_test_work_dir(program_plan_work program-plan-work)
intellect_add_test(execution.program_plan TIMEOUT 300 LABELS execution jit
    COMMAND intellect_program_plan_tests --work-root "${program_plan_work}" --cc "${INTELLECT_JIT_CLANG}")

intellect_add_test_program(intellect_program_tests STRICT_FP SOURCES program_tests.cpp)
intellect_test_work_dir(program_work program-work)
intellect_add_test(execution.program TIMEOUT 300 LABELS execution jit
    COMMAND intellect_program_tests --work-root "${program_work}/modules" --cc "${INTELLECT_JIT_CLANG}"
        --hog "$<TARGET_FILE:intellect_jit_hog>")

intellect_add_test_program(intellect_program_storage_tests SOURCES program_storage_tests.cpp)
intellect_add_test(execution.program_storage TIMEOUT 120 LABELS execution unit
    COMMAND intellect_program_storage_tests)

intellect_add_test_program(intellect_program_numerical_tests STRICT_FP SOURCES program_numerical_tests.cpp)
intellect_test_work_dir(program_numerical_work program-numerical-work)
intellect_add_test(execution.program_numerical TIMEOUT 300 LABELS execution jit
    COMMAND intellect_program_numerical_tests --work-root "${program_numerical_work}" --cc "${INTELLECT_JIT_CLANG}")

intellect_test_work_dir(commands_work cli-commands)
intellect_add_test(execution.commands TIMEOUT 180 LABELS execution cli
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_cli_commands.py"
        --cli "$<TARGET_FILE:intellect>" --cc "${INTELLECT_JIT_CLANG}" --scratch "${commands_work}"
        --version "${PROJECT_VERSION}")
intellect_test_work_dir(source_runner_work source-runner)
intellect_test_work_dir(list_work list-contents)
intellect_add_test(execution.list_files TIMEOUT 120 LABELS execution cli
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_list_files.py"
        --cli "$<TARGET_FILE:intellect>" --config "$<TARGET_FILE_DIR:intellect>/intellect.toml"
        --scratch "${list_work}/files")
intellect_add_test(execution.list_devices TIMEOUT 180 LABELS execution cli jit
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_list_devices.py"
        --cli "$<TARGET_FILE:intellect>" --scratch "${list_work}/devices"
    PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1;INTELLECT_DAWN=${list_work}/no-dawn")
intellect_add_test(execution.source_runner TIMEOUT 600 LABELS execution cli
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_source_runner.py"
        --cli "$<TARGET_FILE:intellect>" --config "$<TARGET_FILE_DIR:intellect>/intellect.toml"
        --cc "${INTELLECT_JIT_CLANG}" --scratch "${source_runner_work}"
        --shim "$<TARGET_FILE:intellect_compiler_shim>" --hog "$<TARGET_FILE:intellect_jit_hog>")
if(NOT WIN32)
    intellect_test_work_dir(bench_suite_work bench-suite)
    intellect_add_test(execution.bench_suite TIMEOUT 600 LABELS execution cli
        COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_bench_suite.py"
            --cli "$<TARGET_FILE:intellect>" --config "$<TARGET_FILE_DIR:intellect>/intellect.toml"
            --suite "${CMAKE_CURRENT_SOURCE_DIR}/bench_suite" --scratch "${bench_suite_work}")
endif()
intellect_test_work_dir(install_work install)
intellect_add_test(execution.install TIMEOUT 600 LABELS execution cli
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_install.py"
        --cmake "${CMAKE_COMMAND}" --build-dir "${PROJECT_BINARY_DIR}" --config "$<CONFIG>"
        --scratch "${install_work}")
intellect_test_work_dir(cli_tools_work cli-tools)
intellect_add_test(execution.cli_tools TIMEOUT 600 LABELS execution cli
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_cli_tools.py"
        --cli "$<TARGET_FILE:intellect>" --config "$<TARGET_FILE_DIR:intellect>/intellect.toml"
        --cc "${INTELLECT_JIT_CLANG}" --scratch "${cli_tools_work}")
intellect_test_work_dir(scratch execution-cli)
intellect_add_test(execution.cli TIMEOUT 120 LABELS execution cli
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_execution_cli.py"
        --cli "$<TARGET_FILE:intellect>" --cc "${INTELLECT_JIT_CLANG}" --scratch "${scratch}"
        --cuda "$<BOOL:${INTELLECT_ENABLE_CUDA}>")

if(INTELLECT_ENABLE_CUDA)
    intellect_test_work_dir(capture_cuda_work source-capture-cuda)
    set(cuda_required)
    if(INTELLECT_REQUIRE_CUDA_TESTS)
        list(APPEND cuda_required --require)
    endif()
    intellect_add_test(execution.source_capture_cuda GPU_EXCLUSIVE TIMEOUT 600 LABELS execution cuda cli
        COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_source_capture_cuda.py"
            --cli "$<TARGET_FILE:intellect>" --config "$<TARGET_FILE_DIR:intellect>/intellect.toml"
            --scratch "${capture_cuda_work}" ${cuda_required}
        PROPERTIES FIXTURES_REQUIRED cuda_driver SKIP_RETURN_CODE 77)
    intellect_add_test(execution.list_devices.cuda GPU TIMEOUT 180 LABELS execution cuda cli
        COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_list_devices.py"
            --cli "$<TARGET_FILE:intellect>" --scratch "${list_work}/devices-cuda" --cuda ${cuda_required}
        PROPERTIES FIXTURES_REQUIRED cuda_driver SKIP_RETURN_CODE 77)
    intellect_add_test_program(intellect_program_cuda_tests STRICT_FP
        SOURCES program_cuda_tests.cpp)
    intellect_add_cuda_test(execution.program_cuda intellect_program_cuda_tests
        TIMEOUT 600 LABELS execution cuda residency PROPERTIES FIXTURES_REQUIRED cuda_driver)
    intellect_add_test_program(intellect_execution_cuda_tests STRICT_FP
        SOURCES execution_cuda_tests.cpp)
    intellect_test_work_dir(execution_cuda_work execution-cuda-work)
    intellect_add_cuda_test(execution.cuda intellect_execution_cuda_tests GPU_EXCLUSIVE
        ARGS --work-root "${execution_cuda_work}"
        TIMEOUT 600 LABELS execution cuda PROPERTIES FIXTURES_REQUIRED cuda_driver)
    intellect_test_work_dir(storage_cuda_work storage-cuda-work)
    intellect_add_cuda_test(execution.storage_cuda intellect_storage_tests ARGS --cuda --work-root "${storage_cuda_work}"
        TIMEOUT 600 LABELS execution cuda PROPERTIES FIXTURES_REQUIRED cuda_driver)
    intellect_test_work_dir(placement_cuda_work placement-cuda-work)
    intellect_add_cuda_test(execution.placement_cuda intellect_placement_tests
        ARGS --cuda --work-root "${placement_cuda_work}"
        TIMEOUT 600 LABELS execution cuda PROPERTIES FIXTURES_REQUIRED cuda_driver)
    intellect_add_test_program(intellect_row_cuda_tests STRICT_FP SOURCES row_cuda_tests.cpp)
    intellect_add_cuda_test(execution.row_cuda intellect_row_cuda_tests
        TIMEOUT 600 LABELS execution cuda schedule PROPERTIES FIXTURES_REQUIRED cuda_driver)
endif()

set(c_export_cxx)
if(CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
    set(c_export_cxx --cxx "${CMAKE_CXX_COMPILER}")
endif()
intellect_test_work_dir(c_export_work c-export)
intellect_add_test(execution.c_export TIMEOUT 600 LABELS execution cli
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_c_export.py"
        --cli "$<TARGET_FILE:intellect>" --config "$<TARGET_FILE_DIR:intellect>/intellect.toml"
        --scratch "${c_export_work}" --cc "${INTELLECT_JIT_CLANG}" ${c_export_cxx})
