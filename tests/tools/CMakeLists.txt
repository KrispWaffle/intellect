# Python checks of tools/ (the build wrapper, the CTest runners and their CLI
# harnesses' sanitizer-report rejection), of the
# benchmark capture's source fingerprint in scripts/record_performance.py, of
# the registration helpers in cmake/Testing.cmake, and of the registered suite
# itself: labels, timeouts, fixtures, GPU requests and paths.
intellect_test_work_dir(scratch tool-tests)
foreach(suite build runner cuda_runner record_performance cli_harness)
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
intellect_add_test(tools.suite_policy TIMEOUT 60 LABELS tools
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/suite_policy.py"
        --ctest "${CMAKE_CTEST_COMMAND}" --build-dir "${PROJECT_BINARY_DIR}" --config "$<CONFIG>"
        --suites "${suites}")
intellect_add_test(tools.suite_policy_rules TIMEOUT 60 LABELS tools
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_suite_policy.py")

intellect_add_test(tools.ci_groups TIMEOUT 60 LABELS tools
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_ci_groups.py")

intellect_add_test(tools.benchmark_report TIMEOUT 60 LABELS tools
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_benchmark_report.py")

# Adaptive inference and process isolation use synthetic observations only;
# advisory-data checks import existing measurements without collecting timings.
# Register even when INTELLECT_BUILD_EXAMPLES and CUDA are disabled.
foreach(suite benchmark_stopping adaptive_bench benchmark_calibration cuda_noise_advisory aa_noise_advisory aa_runner)
    intellect_add_test(tools.${suite} TIMEOUT 120 LABELS tools unit
        COMMAND Python3::Interpreter "${PROJECT_SOURCE_DIR}/tests/examples/test_${suite}.py")
endforeach()
# The benchmark artifact validator's rejection cases, on synthetic captures.
intellect_add_test(tools.benchmark_validator TIMEOUT 120 LABELS tools unit
    COMMAND Python3::Interpreter "${PROJECT_SOURCE_DIR}/tests/examples/test_cuda_bench.py"
        --unit-tests --work-dir "${scratch}/benchmark_validator")
