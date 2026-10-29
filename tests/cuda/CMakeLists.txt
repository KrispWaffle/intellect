# CUDA source, metadata, tuning keys and caches: no toolkit or GPU needed.
intellect_add_test_program(intellect_cuda_nvrtc_cache_tests
    SOURCES nvrtc_cache_tests.cpp LIBRARIES Threads::Threads)
intellect_test_work_dir(nvrtc_cache_dir cuda-nvrtc-cache)
intellect_add_test(cuda.nvrtc.cache TIMEOUT 60 LABELS cuda source unit
    COMMAND intellect_cuda_nvrtc_cache_tests "${nvrtc_cache_dir}")
intellect_add_test_program(intellect_cuda_source_tests SOURCES source_tests.cpp)
intellect_add_test(cuda.source TIMEOUT 120 LABELS cuda source COMMAND intellect_cuda_source_tests)
intellect_add_test_program(intellect_cuda_access_tests CUDA_TEST_HOOKS SOURCES access_tests.cpp)
intellect_add_test(cuda.access TIMEOUT 300 LABELS cuda source unit COMMAND intellect_cuda_access_tests)
intellect_add_test_program(intellect_cuda_tuning_source_tests CUDA_TEST_HOOKS
    SOURCES tuning_source_tests.cpp)
intellect_add_test(cuda.tuning.source TIMEOUT 120 LABELS cuda source unit
    COMMAND intellect_cuda_tuning_source_tests)
intellect_add_test_program(intellect_cuda_tune_key_tests CUDA_TEST_HOOKS
    SOURCES tune_key_tests.cpp LIBRARIES Threads::Threads)
intellect_add_test(cuda.tune.key TIMEOUT 120 LABELS cuda source unit
    COMMAND intellect_cuda_tune_key_tests)
intellect_add_test_program(intellect_cuda_program_storage_tests
    SOURCES program_storage_tests.cpp)
intellect_add_test(cuda.program.storage TIMEOUT 120 LABELS cuda source unit
    COMMAND intellect_cuda_program_storage_tests)

if(NOT INTELLECT_ENABLE_CUDA)
    return()
endif()

# NVRTC compilation without a GPU.
intellect_add_test_program(intellect_cuda_compile_tests NUMERIC_CASES SOURCES compile_tests.cpp)
intellect_add_cuda_test(cuda.compile intellect_cuda_compile_tests COMPILE_ONLY ARGS --compile-only
    TIMEOUT 300 LABELS cuda compile)
intellect_add_cuda_test(cuda.schedule.compile intellect_cuda_compile_tests COMPILE_ONLY
    ARGS --compile-only --schedule-only TIMEOUT 300 LABELS cuda compile schedule)

# Hardware. cuda.smoke checks NVRTC and the driver without the library, and is
# the setup for the other hardware tests.
intellect_add_test_program(intellect_cuda_smoke STANDALONE SOURCES smoke.cpp
    LIBRARIES CUDA::nvrtc CUDA::cuda_driver)
target_include_directories(intellect_cuda_smoke PRIVATE "${PROJECT_SOURCE_DIR}/src")
intellect_add_cuda_test(cuda.smoke intellect_cuda_smoke TIMEOUT 120 LABELS cuda
    PROPERTIES FIXTURES_SETUP cuda_driver)
intellect_add_test_program(intellect_cuda_tests NUMERIC_CASES SOURCES hardware_tests.cpp)
intellect_add_cuda_test(cuda.hardware intellect_cuda_tests TIMEOUT 600 LABELS cuda
    PROPERTIES FIXTURES_REQUIRED cuda_driver)
intellect_add_cuda_test(cuda.schedule.hardware intellect_cuda_tests ARGS --schedule-only
    TIMEOUT 600 LABELS cuda schedule PROPERTIES FIXTURES_REQUIRED cuda_driver)
intellect_add_test_program(intellect_cuda_residency_tests NUMERIC_CASES STRICT_FP CUDA_TEST_HOOKS
    SOURCES residency_tests.cpp)
intellect_add_cuda_test(cuda.residency intellect_cuda_residency_tests TIMEOUT 600
    LABELS cuda residency PROPERTIES FIXTURES_REQUIRED cuda_driver)
intellect_add_test_program(intellect_cuda_tuning_tests NUMERIC_CASES STRICT_FP CUDA_TEST_HOOKS
    SOURCES tuning_tests.cpp)
intellect_add_cuda_test(cuda.tuning intellect_cuda_tuning_tests TIMEOUT 600 LABELS cuda tuning
    PROPERTIES FIXTURES_REQUIRED cuda_driver)
