intellect_add_test_program(intellect_cuda_nvrtc_cache_tests SOURCES nvrtc_cache_tests.cpp)
intellect_add_test(cuda.nvrtc.cache TIMEOUT 60 LABELS cuda source unit
    COMMAND intellect_cuda_nvrtc_cache_tests)
intellect_add_test_program(intellect_cuda_driver_version_tests SOURCES driver_version_tests.cpp)
intellect_add_test(cuda.driver_version TIMEOUT 60 LABELS cuda source unit
    COMMAND intellect_cuda_driver_version_tests)
intellect_add_test_program(intellect_cuda_source_tests SOURCES source_tests.cpp)
intellect_add_test(cuda.source TIMEOUT 120 LABELS cuda source COMMAND intellect_cuda_source_tests)
intellect_add_test_program(intellect_cuda_access_tests SOURCES access_tests.cpp)
intellect_add_test(cuda.access TIMEOUT 300 LABELS cuda source unit COMMAND intellect_cuda_access_tests)
intellect_add_test_program(intellect_cuda_tuning_source_tests SOURCES tuning_source_tests.cpp)
intellect_add_test(cuda.tuning.source TIMEOUT 120 LABELS cuda source unit
    COMMAND intellect_cuda_tuning_source_tests)
intellect_add_test_program(intellect_cuda_tune_key_tests
    SOURCES tune_key_tests.cpp LIBRARIES Threads::Threads)
intellect_add_test(cuda.tune.key TIMEOUT 120 LABELS cuda source unit
    COMMAND intellect_cuda_tune_key_tests)

if(NOT INTELLECT_ENABLE_CUDA)
    return()
endif()

intellect_add_test_program(intellect_cuda_compile_tests NUMERIC_CASES SOURCES compile_tests.cpp)
intellect_add_cuda_test(cuda.compile intellect_cuda_compile_tests COMPILE_ONLY ARGS --compile-only
    TIMEOUT 300 LABELS cuda compile)

intellect_add_test_program(intellect_cuda_smoke STANDALONE SOURCES smoke.cpp
    LIBRARIES CUDA::nvrtc CUDA::cuda_driver)
target_include_directories(intellect_cuda_smoke PRIVATE "${PROJECT_SOURCE_DIR}/src")
intellect_add_cuda_test(cuda.smoke intellect_cuda_smoke TIMEOUT 120 LABELS cuda
    PROPERTIES FIXTURES_SETUP cuda_driver)
intellect_add_test_program(intellect_cuda_tests NUMERIC_CASES SOURCES hardware_tests.cpp)
intellect_test_work_dir(hardware_nvrtc_cache cuda-hardware-nvrtc)
intellect_add_cuda_test(cuda.hardware intellect_cuda_tests ARGS --nvrtc-cache "${hardware_nvrtc_cache}"
    TIMEOUT 1200 LABELS cuda PROPERTIES FIXTURES_REQUIRED cuda_driver)
intellect_add_test_program(intellect_cuda_residency_tests NUMERIC_CASES STRICT_FP
    SOURCES residency_tests.cpp)
target_compile_options(intellect_cuda_residency_tests PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wno-self-move>)
intellect_test_work_dir(residency_nvrtc_cache cuda-residency-nvrtc)
intellect_add_cuda_test(cuda.residency intellect_cuda_residency_tests ARGS --nvrtc-cache "${residency_nvrtc_cache}"
    TIMEOUT 600 LABELS cuda residency PROPERTIES FIXTURES_REQUIRED cuda_driver)
intellect_add_test_program(intellect_cuda_op_tests SOURCES op_tests.cpp)
intellect_test_work_dir(op_nvrtc_cache cuda-op-nvrtc)
intellect_add_cuda_test(cuda.op intellect_cuda_op_tests ARGS --nvrtc-cache "${op_nvrtc_cache}"
    TIMEOUT 600 LABELS cuda PROPERTIES FIXTURES_REQUIRED cuda_driver)
intellect_add_test_program(intellect_cuda_tuning_tests NUMERIC_CASES STRICT_FP
    SOURCES tuning_tests.cpp)
intellect_add_cuda_test(cuda.tuning intellect_cuda_tuning_tests GPU_EXCLUSIVE TIMEOUT 600 LABELS cuda tuning
    PROPERTIES FIXTURES_REQUIRED cuda_driver)
