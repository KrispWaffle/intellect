intellect_add_test_program(intellect_webgpu_source_tests NUMERIC_CASES SOURCES source_tests.cpp)
intellect_add_test(webgpu.source TIMEOUT 120 LABELS webgpu source unit
    COMMAND intellect_webgpu_source_tests)
option(INTELLECT_REQUIRE_WEBGPU_TESTS "Fail WebGPU hardware tests when Dawn or an adapter is unavailable" OFF)
set(webgpu_required)
if(INTELLECT_REQUIRE_WEBGPU_TESTS)
    set(webgpu_required --require)
endif()
intellect_add_test(webgpu.wgsl TIMEOUT 300 LABELS webgpu source
    COMMAND intellect_webgpu_source_tests --dawn ${webgpu_required} PROPERTIES SKIP_RETURN_CODE 77)
intellect_add_test_program(intellect_webgpu_tests NUMERIC_CASES SOURCES hardware_tests.cpp)
intellect_add_test(webgpu.hardware GPU TIMEOUT 600 LABELS webgpu
    COMMAND intellect_webgpu_tests ${webgpu_required} PROPERTIES SKIP_RETURN_CODE 77)
intellect_add_test_program(intellect_webgpu_thread_tests SOURCES thread_tests.cpp)
intellect_add_test(webgpu.threads GPU TIMEOUT 120 LABELS webgpu
    COMMAND intellect_webgpu_thread_tests ${webgpu_required} PROPERTIES SKIP_RETURN_CODE 77)
intellect_add_test_program(intellect_smollm_cache_tests SOURCES smollm_cache_tests.cpp)
target_include_directories(intellect_smollm_cache_tests PRIVATE "${PROJECT_SOURCE_DIR}/examples/webgpu")
intellect_add_test(webgpu.smollm_cache GPU TIMEOUT 300 LABELS webgpu
    COMMAND intellect_smollm_cache_tests ${webgpu_required} PROPERTIES SKIP_RETURN_CODE 77)
if(INTELLECT_ENABLE_CUDA)
    intellect_add_cuda_test(cuda.smollm_cache intellect_smollm_cache_tests ARGS --cuda
        TIMEOUT 300 LABELS cuda webgpu PROPERTIES FIXTURES_REQUIRED cuda_driver)
endif()
intellect_add_test_program(intellect_webgpu_export_tests SOURCES export_tests.cpp)
intellect_test_work_dir(webgpu_export_tests_work webgpu-export-tests)
intellect_add_test(webgpu.export TIMEOUT 120 LABELS webgpu source unit
    COMMAND intellect_webgpu_export_tests "${webgpu_export_tests_work}")
intellect_test_work_dir(webgpu_export_work webgpu-export)
intellect_add_test(webgpu.export_cli TIMEOUT 600 LABELS webgpu cli
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_export_cli.py"
        --cli "$<TARGET_FILE:intellect>" --config "$<TARGET_FILE_DIR:intellect>/intellect.toml"
        --scratch "${webgpu_export_work}")
intellect_test_work_dir(webgpu_dawn_work webgpu-dawn)
intellect_add_test(webgpu.dawn_release GPU TIMEOUT 300 LABELS webgpu cli
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_dawn_release.py"
        --cli "$<TARGET_FILE:intellect>" --config "$<TARGET_FILE_DIR:intellect>/intellect.toml"
        --scratch "${webgpu_dawn_work}" ${webgpu_required}
    PROPERTIES SKIP_RETURN_CODE 77)
if(INTELLECT_TEST_NODE)
    intellect_add_test(webgpu.loader TIMEOUT 60 LABELS webgpu unit
        COMMAND "${INTELLECT_TEST_NODE}" "${CMAKE_CURRENT_SOURCE_DIR}/test_loader.cjs"
            "${PROJECT_SOURCE_DIR}/src/backends/webgpu/intellect-webgpu.js")
endif()
set(INTELLECT_CHROMIUM "" CACHE FILEPATH "Chromium or Chrome binary for webgpu.browser")
set(webgpu_chromium)
if(INTELLECT_CHROMIUM)
    set(webgpu_chromium --chromium "${INTELLECT_CHROMIUM}")
endif()
intellect_test_work_dir(webgpu_pages_work webgpu-pages)
intellect_add_test(webgpu.pages TIMEOUT 300 LABELS webgpu cli
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_pages.py"
        --examples "${PROJECT_SOURCE_DIR}/examples/webgpu"
        --runtime "${PROJECT_SOURCE_DIR}/src/backends/webgpu/intellect-webgpu.js"
        --scratch "${webgpu_pages_work}" ${webgpu_chromium} ${webgpu_required}
    PROPERTIES SKIP_RETURN_CODE 77)
intellect_test_work_dir(webgpu_browser_work webgpu-browser)
intellect_add_test(webgpu.browser GPU TIMEOUT 300 LABELS webgpu cli
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_browser.py"
        --cli "$<TARGET_FILE:intellect>" --config "$<TARGET_FILE_DIR:intellect>/intellect.toml"
        --scratch "${webgpu_browser_work}" ${webgpu_chromium} ${webgpu_required}
    PROPERTIES SKIP_RETURN_CODE 77)
