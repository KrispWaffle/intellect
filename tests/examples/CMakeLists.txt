# Runs the programs in examples/ and checks their output. The examples build
# without tests; this file only registers them, from the examples' build directory.
set(example_dir "${PROJECT_BINARY_DIR}/examples")
add_dependencies(check example_simple example_basic example_basic_jit example_backends example_ir
    example_emit_program example_jit example_matmul_bench example_matmul_bench_aot example_execution
    example_linear_regression example_mnist example_spiral example_viz example_cpu_schedule_bench
    example_cuda example_cuda_bench example_cuda_matmul_bench example_cuda_residency_bench
    example_cuda_tuning example_schedule example_function_jit example_kernel_analysis example_pytorch_bench
    example_transformer)

# Source and IR printers.
intellect_add_test(example.basic TIMEOUT 60 LABELS examples WORKING_DIRECTORY "${example_dir}"
    COMMAND example_basic
    EXPECT_OUTPUT "arg3: out \\(output, 6 floats, 24 bytes\\)")
intellect_add_test(example.backends TIMEOUT 60 LABELS examples WORKING_DIRECTORY "${example_dir}"
    COMMAND example_backends
    EXPECT_OUTPUT "x86-64 assembly \\(Windows\\), optimized")
intellect_add_test(example.ir TIMEOUT 60 LABELS examples schedule WORKING_DIRECTORY "${example_dir}"
    COMMAND example_ir
    EXPECT_OUTPUT "Stage plan, optimized, CUDA, Default")
intellect_test_work_dir(emit_dir examples/emit_program-test)
intellect_add_test(example.emit_program TIMEOUT 60 LABELS examples WORKING_DIRECTORY "${example_dir}"
    COMMAND "${CMAKE_COMMAND}" "-DGENERATOR=$<TARGET_FILE:example_emit_program>"
        "-DCC=${INTELLECT_TEST_CC}" "-DWORK_DIR=${emit_dir}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/run_emit_program.cmake"
    EXPECT_OUTPUT "^-2 -2 10 4 10\n$")

# Native JIT and training. These examples use CUDA when it is available, so
# hide the GPU to keep the native JIT covered; the .cuda tests cover the GPU.
set(cpu_only ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1")
intellect_test_work_dir(execution_dir examples/execution-test)
intellect_add_test(example.execution TIMEOUT 90 LABELS examples execution jit
    WORKING_DIRECTORY "${example_dir}"
    COMMAND example_execution --compiler "${INTELLECT_TEST_CC}" --work-root "${execution_dir}/c"
    EXPECT_OUTPUT "19 21 23")
if(INTELLECT_CLANG)
    intellect_add_test(example.execution.llvm TIMEOUT 90 LABELS examples execution jit llvm
        WORKING_DIRECTORY "${example_dir}"
        COMMAND example_execution --backend llvm --compiler "${INTELLECT_CLANG}"
            --work-root "${execution_dir}/llvm"
        EXPECT_OUTPUT "19 21 23")
endif()
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    intellect_add_test(example.execution.asm TIMEOUT 90 LABELS examples execution jit asm
        WORKING_DIRECTORY "${example_dir}"
        COMMAND example_execution --backend asm --compiler "${INTELLECT_TEST_CC}"
            --work-root "${execution_dir}/asm"
        EXPECT_OUTPUT "19 21 23")
endif()
intellect_add_test(example.simple TIMEOUT 90 LABELS examples jit WORKING_DIRECTORY "${example_dir}"
    COMMAND example_simple EXPECT_OUTPUT "11 22 33" PROPERTIES ${cpu_only})
intellect_add_test(example.basic_jit TIMEOUT 90 LABELS examples jit WORKING_DIRECTORY "${example_dir}"
    COMMAND example_basic_jit EXPECT_OUTPUT "10 40 90" PROPERTIES ${cpu_only})
intellect_add_test(example.function_jit TIMEOUT 90 LABELS examples execution jit
    WORKING_DIRECTORY "${example_dir}"
    COMMAND example_function_jit
    EXPECT_OUTPUT "cpu  traces 2, specializations 2" PROPERTIES ${cpu_only})
intellect_add_test(example.linear_regression TIMEOUT 90 LABELS examples jit
    WORKING_DIRECTORY "${example_dir}"
    COMMAND example_linear_regression
    EXPECT_OUTPUT "Recovered the true weights" PROPERTIES ${cpu_only})
# Random-data mode only: training on MNIST needs the dataset.
intellect_add_test(example.mnist TIMEOUT 120 LABELS examples jit WORKING_DIRECTORY "${example_dir}"
    COMMAND example_mnist EXPECT_OUTPUT "Loss decreased" PROPERTIES ${cpu_only})
intellect_add_test(example.spiral TIMEOUT 120 LABELS examples jit WORKING_DIRECTORY "${example_dir}"
    COMMAND example_spiral
    EXPECT_OUTPUT "The MLP separated the spiral" PROPERTIES ${cpu_only})
intellect_add_test(example.viz TIMEOUT 120 LABELS examples jit viz WORKING_DIRECTORY "${example_dir}"
    COMMAND example_viz example-viz.html
    EXPECT_OUTPUT "Wrote example-viz.html" PROPERTIES ${cpu_only})
intellect_add_test(example.transformer TIMEOUT 120 LABELS examples jit WORKING_DIRECTORY "${example_dir}"
    COMMAND example_transformer --steps 20 --layers 1
    EXPECT_OUTPUT "Mean training loss" PROPERTIES ${cpu_only})
intellect_test_work_dir(jit_dir examples/jit-test)
intellect_add_test(example.jit TIMEOUT 90 LABELS examples jit WORKING_DIRECTORY "${example_dir}"
    COMMAND example_jit "${jit_dir}" "${INTELLECT_TEST_CC}"
    EXPECT_OUTPUT "55 118" PROPERTIES ${cpu_only})

# CPU benchmarks, at smoke sizes. EXPECT_OUTPUT names the line printed after the
# timed outputs are checked.
intellect_test_work_dir(matmul_dir examples/matmul-bench-test)
intellect_add_test(example.matmul_bench TIMEOUT 90 LABELS examples jit WORKING_DIRECTORY "${example_dir}"
    COMMAND example_matmul_bench --size 16 --reports 1 --threads 2
        --work-root "${matmul_dir}" --compiler "${INTELLECT_TEST_CC}"
    EXPECT_OUTPUT "GFLOP/s.*Timed results verified")
intellect_test_work_dir(matmul_split_dir examples/matmul-bench-split-test)
intellect_add_test(example.matmul_bench_split TIMEOUT 90 LABELS examples jit WORKING_DIRECTORY "${example_dir}"
    COMMAND example_matmul_bench --size 64 --reports 1 --threads 1 --kernel-threads 4
        --work-root "${matmul_split_dir}" --compiler "${INTELLECT_TEST_CC}"
    EXPECT_OUTPUT "4 kernel threads.*GFLOP/s.*Timed results verified")
intellect_add_test(example.matmul_bench_aot TIMEOUT 90 LABELS examples WORKING_DIRECTORY "${example_dir}"
    COMMAND example_matmul_bench_aot --reports 1 --threads 2
    EXPECT_OUTPUT "GFLOP/s.*Timed results verified")
set(cpu_bench_clang)
if(INTELLECT_CLANG)
    list(APPEND cpu_bench_clang --clang "${INTELLECT_CLANG}")
endif()
intellect_test_work_dir(cpu_bench_dir examples/cpu-schedule-bench-test)
intellect_add_test(example.cpu_schedule_bench TIMEOUT 600 LABELS examples jit schedule
    WORKING_DIRECTORY "${example_dir}"
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_cuda_bench.py"
        --cpu-exe "$<TARGET_FILE:example_cpu_schedule_bench>" --work-dir "${cpu_bench_dir}"
        --cc "${INTELLECT_TEST_CC}" ${cpu_bench_clang})

intellect_add_test(example.kernel_analysis TIMEOUT 120 LABELS examples jit WORKING_DIRECTORY "${example_dir}"
    COMMAND example_kernel_analysis --size 8 --samples 3
    EXPECT_OUTPUT "All reference checks passed")

# Native worker checks use only Python's standard library, never PyTorch.
intellect_test_work_dir(pytorch_bench_dir examples/pytorch-bench-test)
intellect_add_test(example.pytorch_bench TIMEOUT 120 LABELS examples jit
    WORKING_DIRECTORY "${example_dir}"
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_pytorch_bench.py"
        --exe "$<TARGET_FILE:example_pytorch_bench>" --work-dir "${pytorch_bench_dir}"
        --compiler "${INTELLECT_TEST_CC}")
intellect_add_test(example.pytorch_driver TIMEOUT 60 LABELS examples
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_pytorch_driver.py")

# CUDA benchmark and tuning command lines, without a GPU.
intellect_add_test(example.cuda_bench_cli TIMEOUT 60 LABELS examples cuda WORKING_DIRECTORY "${example_dir}"
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_cuda_bench.py"
        --exe "$<TARGET_FILE:example_cuda_bench>" --cli-only)
intellect_add_test(example.cuda_residency_bench_cli TIMEOUT 60 LABELS examples cuda source
    WORKING_DIRECTORY "${example_dir}"
    COMMAND example_cuda_residency_bench --self-test --smoke)

# CUDA examples on a GPU. These five are also registered without
# INTELLECT_ENABLE_CUDA; tools/run_cuda_test.py skips them without a CUDA runtime.
intellect_add_cuda_test(example.cuda example_cuda TIMEOUT 90 LABELS examples cuda
    WORKING_DIRECTORY "${example_dir}")
intellect_add_cuda_test(example.cuda_matmul_bench example_cuda_matmul_bench ARGS --size 16 --reports 1
    TIMEOUT 90 LABELS examples cuda WORKING_DIRECTORY "${example_dir}")
intellect_add_cuda_test(example.schedule example_schedule TIMEOUT 60 LABELS examples cuda schedule
    WORKING_DIRECTORY "${example_dir}" EXPECT_OUTPUT "Both schedules passed")
intellect_add_cuda_test(example.cuda_residency_bench example_cuda_residency_bench
    ARGS --smoke --warmups 0 --samples 1 TIMEOUT 180 LABELS examples cuda WORKING_DIRECTORY "${example_dir}")
intellect_add_cuda_test(example.cuda_tuning example_cuda_tuning TIMEOUT 180 LABELS examples cuda
    WORKING_DIRECTORY "${example_dir}")
if(INTELLECT_ENABLE_CUDA)
    intellect_add_cuda_test(example.execution.cuda example_execution ARGS --cuda --device 0
        TIMEOUT 180 LABELS examples execution cuda WORKING_DIRECTORY "${example_dir}"
        EXPECT_OUTPUT "19 21 23" PROPERTIES FIXTURES_REQUIRED cuda_driver)
    intellect_add_cuda_test(example.kernel_analysis.cuda example_kernel_analysis ARGS --cuda
        --size 16 --samples 3 TIMEOUT 180 LABELS examples cuda WORKING_DIRECTORY "${example_dir}"
        EXPECT_OUTPUT "Per-stage GPU ms.*All reference checks passed"
        PROPERTIES FIXTURES_REQUIRED cuda_driver)
    intellect_add_cuda_test(example.function_jit.cuda example_function_jit ARGS --cuda --device 0
        --iterations 50 TIMEOUT 180 LABELS examples execution cuda WORKING_DIRECTORY "${example_dir}"
        EXPECT_OUTPUT "launches per call: direct" PROPERTIES FIXTURES_REQUIRED cuda_driver)

    # The benchmark smoke runs through test_cuda_bench.py, which validates its artifacts.
    set(bench_required)
    if(INTELLECT_REQUIRE_CUDA_TESTS)
        list(APPEND bench_required --require)
    endif()
    intellect_test_work_dir(cache cuda-cache)
    intellect_test_work_dir(cuda_bench_dir examples/cuda-bench-test)
    intellect_add_test(example.cuda_bench GPU TIMEOUT 1860 LABELS examples cuda
        WORKING_DIRECTORY "${example_dir}"
        COMMAND Python3::Interpreter "${PROJECT_SOURCE_DIR}/tools/run_cuda_test.py"
            --bin-dir "${INTELLECT_CUDA_RUNTIME_DIR}" --cache "${cache}" --hardware ${bench_required}
            -- "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/test_cuda_bench.py"
            --exe "$<TARGET_FILE:example_cuda_bench>" --work-dir "${cuda_bench_dir}" ${bench_required}
        PROPERTIES SKIP_RETURN_CODE 77)
endif()
