intellect_test_work_dir(scratch tool-tests)
foreach(suite runner cuda_runner record_performance cli_harness)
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
        --skill "${PROJECT_SOURCE_DIR}/.claude/skills/verify/SKILL.md"
        --labels "${labels}" --source-dir "${PROJECT_SOURCE_DIR}")
intellect_add_test(tools.suite_policy_rules TIMEOUT 60 LABELS tools
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_suite_policy.py")

intellect_add_test(tools.ci_groups TIMEOUT 60 LABELS tools
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_ci_groups.py")

intellect_add_test(tools.benchmark_report TIMEOUT 60 LABELS tools
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_benchmark_report.py")

foreach(suite benchmark_stopping adaptive_bench benchmark_calibration aa_noise_advisory aa_runner)
    intellect_add_test(tools.${suite} TIMEOUT 120 LABELS tools unit
        COMMAND Python3::Interpreter "${PROJECT_SOURCE_DIR}/tests/examples/test_${suite}.py")
endforeach()
intellect_add_test(tools.benchmark_validator TIMEOUT 120 LABELS tools unit
    COMMAND Python3::Interpreter "${PROJECT_SOURCE_DIR}/tests/examples/test_cuda_bench.py"
        --unit-tests --work-dir "${scratch}/benchmark_validator")
