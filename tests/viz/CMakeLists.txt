# VIZ traces: in-process checks, then test_viz.py validates the files written.
# VIZ=0 so a VIZ=1 shell cannot turn tracing on behind the test's back.
intellect_add_test_program(intellect_viz_tests SOURCES viz_tests.cpp)
intellect_test_work_dir(out viz-test)
intellect_add_test(viz TIMEOUT 300 LABELS viz jit
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_viz.py"
        --exe "$<TARGET_FILE:intellect_viz_tests>" --out "${out}" --cc "${INTELLECT_TEST_CC}"
    PROPERTIES ENVIRONMENT "VIZ=0" FIXTURES_SETUP viz_trace)
intellect_add_test(viz.relay TIMEOUT 120 LABELS viz
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_relay.py"
        --cli "$<TARGET_FILE:intellect>" --exe "$<TARGET_FILE:intellect_viz_tests>")

# The viewer page's JavaScript, when Node.js is available.
if(INTELLECT_TEST_NODE)
    intellect_add_test(viz.layout TIMEOUT 60 LABELS viz unit
        COMMAND "${INTELLECT_TEST_NODE}" "${CMAKE_CURRENT_SOURCE_DIR}/test_viewer_layout.cjs")
    intellect_add_test(viz.profile TIMEOUT 60 LABELS viz unit
        COMMAND "${INTELLECT_TEST_NODE}" "${CMAKE_CURRENT_SOURCE_DIR}/test_viewer_profile.cjs")
    intellect_add_test(viz.download TIMEOUT 60 LABELS viz unit
        COMMAND "${INTELLECT_TEST_NODE}" "${CMAKE_CURRENT_SOURCE_DIR}/test_viewer_download.cjs")
    intellect_add_test(viz.stages TIMEOUT 60 LABELS viz unit
        COMMAND "${INTELLECT_TEST_NODE}" "${CMAKE_CURRENT_SOURCE_DIR}/test_viewer_stages.cjs" "${out}/trace.json"
        PROPERTIES FIXTURES_REQUIRED viz_trace)
endif()
