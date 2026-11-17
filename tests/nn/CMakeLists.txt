intellect_add_test_program(intellect_nn_tests SOURCES nn_tests.cpp)
intellect_test_work_dir(work nn-work)
set(nn_clang)
if(INTELLECT_CLANG)
    set(nn_clang --clang "${INTELLECT_CLANG}")
endif()
intellect_add_test(nn TIMEOUT 300 LABELS nn jit
    COMMAND intellect_nn_tests --work-root "${work}" --cc "${INTELLECT_TEST_CC}" ${nn_clang})

set(INTELLECT_TORCH_PYTHON "${Python3_EXECUTABLE}" CACHE FILEPATH
    "Python interpreter with PyTorch for the nn.pytorch* cross-checks")
option(INTELLECT_REQUIRE_TORCH "Fail the nn.pytorch* CPU tests when they would skip" OFF)
set(torch_skip SKIP_RETURN_CODE 77)
if(INTELLECT_REQUIRE_TORCH)
    set(torch_skip)
endif()
intellect_add_test_program(intellect_pytorch_cases SOURCES pytorch_cases.cpp)
intellect_test_work_dir(pytorch_work pytorch-work)
intellect_add_test(nn.pytorch TIMEOUT 300 LABELS nn jit
    COMMAND "${INTELLECT_TORCH_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/test_pytorch_ops.py"
        --cases "$<TARGET_FILE:intellect_pytorch_cases>" --work-root "${pytorch_work}"
        --cc "${INTELLECT_TEST_CC}"
    PROPERTIES ${torch_skip})

intellect_add_test_program(intellect_detach_tests STRICT_FP SOURCES detach_tests.cpp)
intellect_test_work_dir(detach_work detach-work)
intellect_add_test(nn.detach TIMEOUT 300 LABELS nn jit schedule
    COMMAND intellect_detach_tests --work-root "${detach_work}" --cc "${INTELLECT_TEST_CC}" ${nn_clang})

intellect_add_test_program(intellect_optimizer_state_tests STRICT_FP SOURCES optimizer_state_tests.cpp)
intellect_test_work_dir(optimizer_state_work optimizer-state-work)
intellect_add_test(nn.optimizer_state TIMEOUT 300 LABELS nn jit
    COMMAND intellect_optimizer_state_tests --work-root "${optimizer_state_work}" --cc "${INTELLECT_TEST_CC}"
        ${nn_clang})

intellect_add_test_program(intellect_learning_rate_tests STRICT_FP SOURCES learning_rate_tests.cpp)
intellect_test_work_dir(learning_rate_work learning-rate-work)
intellect_add_test(nn.learning_rate TIMEOUT 600 LABELS nn jit residency
    COMMAND intellect_learning_rate_tests --work-root "${learning_rate_work}" --cc "${INTELLECT_TEST_CC}")

intellect_add_test_program(intellect_module_tests STRICT_FP SOURCES module_tests.cpp)
intellect_test_work_dir(module_work module-work)
intellect_add_test(nn.module TIMEOUT 600 LABELS nn jit
    COMMAND intellect_module_tests --work-root "${module_work}" --cc "${INTELLECT_TEST_CC}")
intellect_test_work_dir(pytorch_state_work pytorch-state-work)
intellect_add_test(nn.pytorch_state TIMEOUT 600 LABELS nn jit
    COMMAND "${INTELLECT_TORCH_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/test_pytorch_state.py"
        --exe "$<TARGET_FILE:intellect_module_tests>" --work-dir "${pytorch_state_work}"
        --cc "${INTELLECT_TEST_CC}"
    PROPERTIES ${torch_skip})
intellect_test_work_dir(pytorch_modules_work pytorch-modules-work)
intellect_add_test(nn.pytorch_modules TIMEOUT 600 LABELS nn jit
    COMMAND "${INTELLECT_TORCH_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/test_pytorch_modules.py"
        --exe "$<TARGET_FILE:intellect_module_tests>" --work-dir "${pytorch_modules_work}"
        --cc "${INTELLECT_TEST_CC}"
    PROPERTIES ${torch_skip})

intellect_test_work_dir(pytorch_dropout_work pytorch-dropout-work)
intellect_add_test(nn.pytorch_dropout TIMEOUT 600 LABELS nn jit
    COMMAND "${INTELLECT_TORCH_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/test_pytorch_dropout.py"
        --exe "$<TARGET_FILE:intellect_module_tests>" --work-dir "${pytorch_dropout_work}"
        --cc "${INTELLECT_TEST_CC}"
    PROPERTIES ${torch_skip})

intellect_add_test_program(intellect_resident_training_tests STRICT_FP SOURCES resident_training_tests.cpp)
intellect_test_work_dir(resident_training_work resident-training-work)
intellect_add_test(nn.resident_training TIMEOUT 300 LABELS nn jit residency
    COMMAND intellect_resident_training_tests --work-root "${resident_training_work}" --cc "${INTELLECT_TEST_CC}")
intellect_add_test_program(intellect_optimizer_trajectory_tests STRICT_FP
    SOURCES optimizer_trajectory_tests.cpp)
intellect_test_work_dir(optimizer_trajectory_work optimizer-trajectory-work)
# CTest starts higher-COST tests first. Without cost data from an earlier run, as
# in a fresh CI build, it would start this test, the longest in the CI codegen
# group, late in registration order, and it would finish last.
intellect_add_test(nn.optimizer_exact TIMEOUT 1200 LABELS nn jit residency
    COMMAND intellect_optimizer_trajectory_tests --work-root "${optimizer_trajectory_work}"
        --cc "${INTELLECT_TEST_CC}"
    PROPERTIES COST 300)
intellect_test_work_dir(pytorch_optimizers_work pytorch-optimizers-work)
set(pytorch_optimizers "${CMAKE_CURRENT_SOURCE_DIR}/test_pytorch_optimizers.py"
    --exe "$<TARGET_FILE:intellect_optimizer_trajectory_tests>")
intellect_add_test(nn.pytorch_optimizers TIMEOUT 900 LABELS nn jit residency
    COMMAND "${INTELLECT_TORCH_PYTHON}" ${pytorch_optimizers} --work-dir "${pytorch_optimizers_work}/cpu"
        --cc "${INTELLECT_TEST_CC}"
    PROPERTIES ${torch_skip})
if(INTELLECT_ENABLE_CUDA)
    intellect_add_cuda_test(nn.cuda intellect_nn_tests
        ARGS --cuda TIMEOUT 600 LABELS nn cuda PROPERTIES FIXTURES_REQUIRED cuda_driver)
    intellect_test_work_dir(optimizer_trajectory_cuda_work optimizer-trajectory-cuda-work)
    intellect_add_cuda_test(nn.optimizer_exact.cuda intellect_optimizer_trajectory_tests
        ARGS --cuda --work-root "${optimizer_trajectory_cuda_work}"
        TIMEOUT 1200 LABELS nn cuda residency PROPERTIES FIXTURES_REQUIRED cuda_driver)
    set(pytorch_optimizers_required)
    if(INTELLECT_REQUIRE_CUDA_TESTS)
        set(pytorch_optimizers_required --require)
    endif()
    intellect_test_work_dir(pytorch_optimizers_cache cuda-cache)
    intellect_add_test(nn.pytorch_optimizers.cuda GPU TIMEOUT 900 LABELS nn cuda residency
        COMMAND Python3::Interpreter "${PROJECT_SOURCE_DIR}/tools/run_cuda_test.py"
            --bin-dir "${INTELLECT_CUDA_RUNTIME_DIR}" --cache "${pytorch_optimizers_cache}" --hardware
            -- "${INTELLECT_TORCH_PYTHON}" ${pytorch_optimizers} --work-dir "${pytorch_optimizers_work}/cuda"
            --cuda ${pytorch_optimizers_required}
        PROPERTIES SKIP_RETURN_CODE 77 FIXTURES_REQUIRED cuda_driver)
    intellect_add_cuda_test(nn.detach.cuda intellect_detach_tests
        ARGS --cuda TIMEOUT 600 LABELS nn cuda PROPERTIES FIXTURES_REQUIRED cuda_driver)
    intellect_add_cuda_test(nn.learning_rate.cuda intellect_learning_rate_tests
        ARGS --cuda TIMEOUT 600 LABELS nn cuda residency PROPERTIES FIXTURES_REQUIRED cuda_driver)
    intellect_add_cuda_test(nn.learning_rate.graphs intellect_learning_rate_tests
        ARGS --cuda --graphs TIMEOUT 600 LABELS nn cuda residency PROPERTIES FIXTURES_REQUIRED cuda_driver)
    intellect_add_cuda_test(nn.resident_training.cuda intellect_resident_training_tests
        ARGS --cuda TIMEOUT 600 LABELS nn cuda residency PROPERTIES FIXTURES_REQUIRED cuda_driver)
    intellect_add_cuda_test(nn.resident_training.graphs intellect_resident_training_tests
        ARGS --cuda --graphs TIMEOUT 600 LABELS nn cuda residency PROPERTIES FIXTURES_REQUIRED cuda_driver)
    intellect_add_cuda_test(nn.resident_training.timing intellect_resident_training_tests
        ARGS --cuda --stage-timing TIMEOUT 600 LABELS nn cuda residency PROPERTIES FIXTURES_REQUIRED cuda_driver)
endif()
if(INTELLECT_ENABLE_NERVE)
    set(resident_nerve_required)
    if(INTELLECT_REQUIRE_NERVE_TESTS)
        set(resident_nerve_required --require)
    endif()
    intellect_add_test(nn.resident_training.nerve GPU TIMEOUT 600 LABELS nn cuda nerve residency
        COMMAND intellect_resident_training_tests --nerve ${resident_nerve_required} PROPERTIES SKIP_RETURN_CODE 77)
endif()
