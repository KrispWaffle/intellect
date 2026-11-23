intellect_add_test_program(intellect_viz_tests SOURCES viz_tests.cpp)
intellect_test_work_dir(out viz-test)
intellect_add_test(viz TIMEOUT 300 LABELS viz jit
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_viz.py"
        --exe "$<TARGET_FILE:intellect_viz_tests>" --out "${out}" --cc "${INTELLECT_JIT_CLANG}"
    PROPERTIES ENVIRONMENT "VIZ=0" FIXTURES_SETUP viz_trace)
intellect_add_test(viz.relay TIMEOUT 120 LABELS viz
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_relay.py"
        --cli "$<TARGET_FILE:intellect>" --exe "$<TARGET_FILE:intellect_viz_tests>"
    PROPERTIES SKIP_RETURN_CODE 77)

if(INTELLECT_TEST_NODE)
    set(viz_chromium)
    if(INTELLECT_CHROMIUM)
        set(viz_chromium --chromium "${INTELLECT_CHROMIUM}")
    endif()
    intellect_add_test(viz.layout TIMEOUT 300 LABELS viz unit
        COMMAND "${INTELLECT_TEST_NODE}" "${CMAKE_CURRENT_SOURCE_DIR}/test_viewer_layout.cjs" ${viz_chromium}
        PROPERTIES SKIP_RETURN_CODE 77)
    intellect_add_test(viz.profile TIMEOUT 60 LABELS viz unit
        COMMAND "${INTELLECT_TEST_NODE}" "${CMAKE_CURRENT_SOURCE_DIR}/test_viewer_profile.cjs")
    intellect_add_test(viz.download TIMEOUT 60 LABELS viz unit
        COMMAND "${INTELLECT_TEST_NODE}" "${CMAKE_CURRENT_SOURCE_DIR}/test_viewer_download.cjs")
    intellect_add_test(viz.stages TIMEOUT 60 LABELS viz unit
        COMMAND "${INTELLECT_TEST_NODE}" "${CMAKE_CURRENT_SOURCE_DIR}/test_viewer_stages.cjs" "${out}/trace.json"
        PROPERTIES FIXTURES_REQUIRED viz_trace)
endif()
