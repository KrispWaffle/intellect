# WGSL source checks need no Dawn. The hardware test runs the numeric corpus
# through Dawn and skips with 77 when Dawn or an adapter is missing.
intellect_add_test_program(intellect_webgpu_source_tests NUMERIC_CASES SOURCES source_tests.cpp)
intellect_add_test(webgpu.source TIMEOUT 120 LABELS webgpu source unit
    COMMAND intellect_webgpu_source_tests)
intellect_add_test_program(intellect_webgpu_tests NUMERIC_CASES SOURCES hardware_tests.cpp)
intellect_add_test(webgpu.hardware GPU TIMEOUT 600 LABELS webgpu
    COMMAND intellect_webgpu_tests PROPERTIES SKIP_RETURN_CODE 77)
