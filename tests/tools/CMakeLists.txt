intellect_test_work_dir(scratch tool-tests)
set(tool_suites runner cuda_runner cli_harness)
# The sweep needs systemd-run, and its test fcntl and /proc.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    list(APPEND tool_suites fuzz_sweep)
endif()
foreach(suite ${tool_suites})
    intellect_add_test(tools.${suite} TIMEOUT 60 LABELS tools
        COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_${suite}.py"
            "${scratch}/${suite}")
endforeach()

intellect_add_test(tools.cmake_helpers TIMEOUT 120 LABELS tools
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_cmake_helpers.py"
        --cmake "${CMAKE_COMMAND}" --ctest "${CMAKE_CTEST_COMMAND}" "${scratch}/cmake_helpers")
intellect_add_test(tools.build_detection TIMEOUT 120 LABELS tools
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_build_detection.py"
        --cmake "${CMAKE_COMMAND}" "${scratch}/build_detection")

string(REPLACE ";" "," suites "${INTELLECT_TEST_SUITES}")
string(REPLACE ";" "," labels "${INTELLECT_TEST_LABELS}")
intellect_add_test(tools.suite_policy TIMEOUT 60 LABELS tools
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/suite_policy.py"
        --ctest "${CMAKE_CTEST_COMMAND}" --build-dir "${PROJECT_BINARY_DIR}" --config "$<CONFIG>"
        --suites "${suites}" --doc "${PROJECT_SOURCE_DIR}/docs/testing.md"
        --verify "${PROJECT_SOURCE_DIR}/scripts/verify.py"
        --labels "${labels}" --source-dir "${PROJECT_SOURCE_DIR}"
        --cmake "${CMAKE_COMMAND}" --work-dir "${scratch}/suite_policy")
intellect_add_test(tools.suite_policy_rules TIMEOUT 60 LABELS tools
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_suite_policy.py")
intellect_add_test(tools.verify TIMEOUT 60 LABELS tools
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_verify.py")

intellect_add_test(tools.ci_groups TIMEOUT 60 LABELS tools
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_ci_groups.py")

intellect_add_test(tools.classify_ci_changes TIMEOUT 60 LABELS tools
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_classify_ci_changes.py")

intellect_add_test(tools.clean_actions_caches TIMEOUT 60 LABELS tools
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_clean_actions_caches.py")

intellect_add_test(tools.benchmark_validator TIMEOUT 120 LABELS tools unit
    COMMAND Python3::Interpreter "${PROJECT_SOURCE_DIR}/tests/examples/test_cuda_bench.py"
        --unit-tests --work-dir "${scratch}/benchmark_validator")
