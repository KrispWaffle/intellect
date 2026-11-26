set(example_dir "${PROJECT_BINARY_DIR}/examples")
set(examples "${PROJECT_SOURCE_DIR}/examples")
intellect_test_work_dir(example_cache examples/program-cache)
set(run_example "$<TARGET_FILE:intellect>" --cache-dir "${example_cache}")
add_dependencies(check example_matmul_bench example_matmul_bench_aot example_cpu_schedule_bench
    example_cuda_bench example_cuda_matmul_bench example_cuda_residency_bench example_kernel_analysis
    example_pytorch_bench)

intellect_add_test(example.basic TIMEOUT 60 LABELS examples WORKING_DIRECTORY "${example_dir}"
    COMMAND ${run_example} "${examples}/basics/basic.cpp"
    EXPECT_OUTPUT "arg3: out \\(output, 6 floats, 24 bytes\\)")
intellect_add_test(example.backends TIMEOUT 60 LABELS examples WORKING_DIRECTORY "${example_dir}"
    COMMAND ${run_example} "${examples}/codegen/backends.cpp"
    EXPECT_OUTPUT "x86-64 assembly \\(Windows\\), optimized")
intellect_add_test(example.ir TIMEOUT 60 LABELS examples schedule WORKING_DIRECTORY "${example_dir}"
    COMMAND ${run_example} "${examples}/codegen/ir.cpp"
    EXPECT_OUTPUT "Stage plan, optimized, CUDA, Default")
intellect_test_work_dir(emit_dir examples/emit_program-test)
intellect_add_test(example.emit_program TIMEOUT 60 LABELS examples WORKING_DIRECTORY "${example_dir}"
    COMMAND "${CMAKE_COMMAND}" "-DINTELLECT=$<TARGET_FILE:intellect>" "-DCACHE=${example_cache}"
        "-DEXAMPLE=${examples}/codegen/emit_program.cpp" "-DMAIN=${examples}/codegen/emit_program_main.c"
        "-DCC=${INTELLECT_JIT_CLANG}" "-DWORK_DIR=${emit_dir}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/run_emit_program.cmake"
    EXPECT_OUTPUT "^-2 -2 10 4 10\n$")

set(cpu_only ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1")
intellect_test_work_dir(execution_dir examples/execution-test)
intellect_add_test(example.execution TIMEOUT 90 LABELS examples execution jit
    WORKING_DIRECTORY "${example_dir}"
    COMMAND ${run_example} "${examples}/basics/execution.cpp"
        --compiler "${INTELLECT_JIT_CLANG}" --work-root "${execution_dir}/c"
    EXPECT_OUTPUT "19 21 23")
intellect_add_test(example.execution.llvm TIMEOUT 90 LABELS examples execution jit llvm
    WORKING_DIRECTORY "${example_dir}"
    COMMAND ${run_example} "${examples}/basics/execution.cpp"
        --backend llvm --compiler "${INTELLECT_JIT_CLANG}"
        --work-root "${execution_dir}/llvm"
    EXPECT_OUTPUT "19 21 23")
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    intellect_add_test(example.execution.asm TIMEOUT 90 LABELS examples execution jit asm
        WORKING_DIRECTORY "${example_dir}"
        COMMAND ${run_example} "${examples}/basics/execution.cpp"
            --backend asm --compiler "${INTELLECT_JIT_CLANG}"
            --work-root "${execution_dir}/asm"
        EXPECT_OUTPUT "19 21 23")
endif()
intellect_add_test(example.simple TIMEOUT 90 LABELS examples jit WORKING_DIRECTORY "${example_dir}"
    COMMAND ${run_example} "${examples}/basics/simple.cpp"
    EXPECT_OUTPUT "11 22 33" PROPERTIES ${cpu_only})
intellect_test_work_dir(schedule_search_dir examples/schedule-search-test)
intellect_add_test(example.schedule_search TIMEOUT 120 LABELS examples jit schedule
    WORKING_DIRECTORY "${example_dir}"
    COMMAND ${run_example} "${examples}/basics/schedule_search.cpp" "${schedule_search_dir}"
    EXPECT_OUTPUT "Schedule search kept all 256 outputs")
intellect_add_test(example.basic_jit TIMEOUT 90 LABELS examples jit WORKING_DIRECTORY "${example_dir}"
    COMMAND ${run_example} "${examples}/basics/basic_jit.cpp"
    EXPECT_OUTPUT "10 40 90" PROPERTIES ${cpu_only})
intellect_add_test(example.function_jit TIMEOUT 90 LABELS examples execution jit
    WORKING_DIRECTORY "${example_dir}"
    COMMAND ${run_example} "${examples}/basics/function_jit.cpp"
    EXPECT_OUTPUT "cpu  traces 2, specializations 2" PROPERTIES ${cpu_only})
intellect_add_test(example.linear_regression TIMEOUT 90 LABELS examples jit
    WORKING_DIRECTORY "${example_dir}"
    COMMAND ${run_example} "${examples}/training/linear_regression.cpp"
    EXPECT_OUTPUT "Recovered the true weights" PROPERTIES ${cpu_only})
intellect_add_test(example.mnist TIMEOUT 120 LABELS examples jit WORKING_DIRECTORY "${example_dir}"
    COMMAND ${run_example} "${examples}/training/mnist.cpp"
    EXPECT_OUTPUT "Loss decreased" PROPERTIES ${cpu_only})
intellect_test_work_dir(mnist_idx_dir examples/mnist-idx-test)
intellect_add_test(example.mnist_idx TIMEOUT 300 LABELS examples jit WORKING_DIRECTORY "${example_dir}"
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_mnist_idx.py" --cli "$<TARGET_FILE:intellect>"
        --cache-dir "${example_cache}" --example "${examples}/training/mnist.cpp" --scratch "${mnist_idx_dir}"
    PROPERTIES ${cpu_only})
intellect_add_test(example.spiral TIMEOUT 120 LABELS examples jit WORKING_DIRECTORY "${example_dir}"
    COMMAND ${run_example} "${examples}/training/spiral.cpp"
    EXPECT_OUTPUT "The MLP separated the spiral" PROPERTIES ${cpu_only})
intellect_add_test(example.emeans TIMEOUT 120 LABELS examples jit WORKING_DIRECTORY "${example_dir}"
    COMMAND ${run_example} "${examples}/training/emeans.cpp" --points 32768 --dims 16 --clusters 256
    EXPECT_OUTPUT "e-means reached Lloyd's 25-epoch mse" PROPERTIES ${cpu_only})
intellect_add_test(example.viz TIMEOUT 120 LABELS examples jit viz WORKING_DIRECTORY "${example_dir}"
    COMMAND ${run_example} "${examples}/basics/viz.cpp" example-viz.html
    EXPECT_OUTPUT "Wrote example-viz.html" PROPERTIES ${cpu_only})
intellect_add_test(example.transformer TIMEOUT 120 LABELS examples jit WORKING_DIRECTORY "${example_dir}"
    COMMAND ${run_example} "${examples}/training/transformer.cpp" --steps 20 --layers 1
    EXPECT_OUTPUT "Mean training loss" PROPERTIES ${cpu_only})

if(NOT WIN32)
    intellect_test_work_dir(bench_suite_dir examples/bench-suite-test)
    intellect_add_test(example.bench_suite TIMEOUT 900 LABELS examples jit cli
        COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_bench_suite.py"
            --cli "$<TARGET_FILE:intellect>" --config "$<TARGET_FILE_DIR:intellect>/intellect.toml"
            --suite "${PROJECT_SOURCE_DIR}/benchmarks/suite" --scratch "${bench_suite_dir}" --device cpu
        PROPERTIES ${cpu_only})
    if(INTELLECT_ENABLE_NERVE)
        set(bench_suite_nerve_required)
        if(INTELLECT_REQUIRE_NERVE_TESTS)
            set(bench_suite_nerve_required --require)
        endif()
        intellect_test_work_dir(bench_suite_nerve_dir examples/bench-suite-nerve-test)
        intellect_add_test(example.bench_suite.nerve GPU TIMEOUT 900 LABELS examples cuda nerve cli
            COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_bench_suite.py"
                --cli "$<TARGET_FILE:intellect>" --config "$<TARGET_FILE_DIR:intellect>/intellect.toml"
                --suite "${PROJECT_SOURCE_DIR}/benchmarks/suite" --scratch "${bench_suite_nerve_dir}"
                --device nerve ${bench_suite_nerve_required}
            PROPERTIES SKIP_RETURN_CODE 77)
    endif()
    set(bench_suite_webgpu_required)
    if(INTELLECT_REQUIRE_WEBGPU_TESTS)
        set(bench_suite_webgpu_required --require)
    endif()
    intellect_test_work_dir(bench_suite_webgpu_dir examples/bench-suite-webgpu-test)
    intellect_add_test(example.bench_suite.webgpu GPU TIMEOUT 900 LABELS examples webgpu cli
        COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_bench_suite.py"
            --cli "$<TARGET_FILE:intellect>" --config "$<TARGET_FILE_DIR:intellect>/intellect.toml"
            --suite "${PROJECT_SOURCE_DIR}/benchmarks/suite" --scratch "${bench_suite_webgpu_dir}"
            --device webgpu ${bench_suite_webgpu_required}
        PROPERTIES SKIP_RETURN_CODE 77)
endif()

intellect_test_work_dir(matmul_dir examples/matmul-bench-test)
intellect_add_test(example.matmul_bench TIMEOUT 90 LABELS examples jit WORKING_DIRECTORY "${example_dir}"
    COMMAND example_matmul_bench --size 16 --reports 1 --threads 2 --kernel-threads 2
        --work-root "${matmul_dir}" --compiler "${INTELLECT_JIT_CLANG}"
    EXPECT_OUTPUT "Each call may use (2 kernel threads|1 kernel threads, every CPU).*GFLOP/s.*Timed results verified")
intellect_add_test(example.matmul_bench_aot TIMEOUT 90 LABELS examples WORKING_DIRECTORY "${example_dir}"
    COMMAND example_matmul_bench_aot --reports 1 --threads 2
    EXPECT_OUTPUT "GFLOP/s.*Timed results verified")
set(cpu_bench_clang)
set(cpu_bench_clang --clang "${INTELLECT_JIT_CLANG}")
intellect_test_work_dir(cpu_bench_dir examples/cpu-schedule-bench-test)
intellect_add_test(example.cpu_schedule_bench TIMEOUT 600 LABELS examples jit schedule
    WORKING_DIRECTORY "${example_dir}"
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_cuda_bench.py"
        --cpu-exe "$<TARGET_FILE:example_cpu_schedule_bench>" --work-dir "${cpu_bench_dir}"
        --cc "${INTELLECT_JIT_CLANG}" ${cpu_bench_clang})
intellect_test_work_dir(cpu_corpus_dir examples/cpu-schedule-bench-corpus-test)
intellect_add_test(example.cpu_schedule_bench.corpus TIMEOUT 600 LABELS examples jit schedule
    WORKING_DIRECTORY "${example_dir}"
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_cuda_bench.py"
        --cpu-exe "$<TARGET_FILE:example_cpu_schedule_bench>" --work-dir "${cpu_corpus_dir}"
        --cc "${INTELLECT_JIT_CLANG}" ${cpu_bench_clang} --verify-corpus)

intellect_add_test(example.kernel_analysis TIMEOUT 120 LABELS examples jit WORKING_DIRECTORY "${example_dir}"
    COMMAND example_kernel_analysis --size 8 --samples 3
    EXPECT_OUTPUT "schedule=[a-z]+[(].*All reference checks passed")

intellect_test_work_dir(pytorch_bench_dir examples/pytorch-bench-test)
intellect_add_test(example.pytorch_bench TIMEOUT 120 LABELS examples jit
    WORKING_DIRECTORY "${example_dir}"
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_pytorch_bench.py"
        --exe "$<TARGET_FILE:example_pytorch_bench>" --work-dir "${pytorch_bench_dir}"
        --compiler "${INTELLECT_JIT_CLANG}")
intellect_add_test(example.pytorch_driver TIMEOUT 60 LABELS examples
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_pytorch_driver.py")

intellect_add_test(example.cuda_bench_cli TIMEOUT 60 LABELS examples cuda WORKING_DIRECTORY "${example_dir}"
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_cuda_bench.py"
        --exe "$<TARGET_FILE:example_cuda_bench>" --cli-only)
intellect_add_test(example.cuda_residency_bench_cli TIMEOUT 60 LABELS examples cuda source
    WORKING_DIRECTORY "${example_dir}"
    COMMAND example_cuda_residency_bench --self-test --smoke)

# examples/inkling on the miniature checkpoint inkling_tiny.py writes, against
# what transformers and tokenizers gave for it (inkling_tiny_reference.txt).
# The GPU tests run in another CI group than the CPU test, and a fixture may
# not cross groups, so they get a checkpoint of their own.
intellect_add_test_program(intellect_inkling_tests SOURCES inkling_tests.cpp)
target_include_directories(intellect_inkling_tests PRIVATE "${examples}/inkling")
set(inkling_reference "${CMAKE_CURRENT_SOURCE_DIR}/inkling_tiny_reference.txt")
intellect_test_work_dir(inkling_tiny examples/inkling-tiny)
intellect_test_work_dir(inkling_tiny_gpu examples/inkling-tiny-gpu)
intellect_add_test(example.inkling.checkpoint TIMEOUT 60 LABELS examples
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/inkling_tiny.py" "${inkling_tiny}"
    PROPERTIES FIXTURES_SETUP inkling_tiny)
intellect_add_test(example.inkling.checkpoint.gpu TIMEOUT 60 LABELS examples webgpu
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/inkling_tiny.py" "${inkling_tiny_gpu}"
    PROPERTIES FIXTURES_SETUP inkling_tiny_gpu)
intellect_add_test(example.inkling TIMEOUT 300 LABELS examples jit
    COMMAND intellect_inkling_tests "${inkling_tiny}" "${inkling_reference}"
    PROPERTIES FIXTURES_REQUIRED inkling_tiny)
set(inkling_webgpu_required)
if(INTELLECT_REQUIRE_WEBGPU_TESTS)
    set(inkling_webgpu_required --require)
endif()
intellect_add_test(example.inkling.webgpu GPU TIMEOUT 300 LABELS examples webgpu
    COMMAND intellect_inkling_tests "${inkling_tiny_gpu}" "${inkling_reference}" --webgpu ${inkling_webgpu_required}
    PROPERTIES SKIP_RETURN_CODE 77 FIXTURES_REQUIRED inkling_tiny_gpu)

if(INTELLECT_ENABLE_CUDA)
    intellect_add_cuda_test(example.inkling.cuda intellect_inkling_tests
        ARGS "${inkling_tiny_gpu}" "${inkling_reference}" --cuda
        TIMEOUT 300 LABELS examples cuda PROPERTIES FIXTURES_REQUIRED cuda_driver)
    set_property(TEST example.inkling.cuda APPEND PROPERTY FIXTURES_REQUIRED inkling_tiny_gpu)
    intellect_add_cuda_test(example.cuda intellect
        ARGS --cache-dir "${example_cache}" "${examples}/basics/cuda.cpp"
        TIMEOUT 90 LABELS examples cuda WORKING_DIRECTORY "${example_dir}"
        PROPERTIES FIXTURES_REQUIRED cuda_driver)
    intellect_add_cuda_test(example.cuda_source intellect
        ARGS --cache-dir "${example_cache}" "${examples}/basics/cuda_source.cpp"
        EXPECT_OUTPUT "^12 24 36 48 60 72 84 96\n$"
        TIMEOUT 90 LABELS examples cuda WORKING_DIRECTORY "${example_dir}"
        PROPERTIES FIXTURES_REQUIRED cuda_driver)
    intellect_add_cuda_test(example.cuda_op intellect
        ARGS --cache-dir "${example_cache}" "${examples}/basics/cuda_op.cpp"
        EXPECT_OUTPUT "^12 28 48 72 100 132 168 208\n$"
        TIMEOUT 90 LABELS examples cuda WORKING_DIRECTORY "${example_dir}"
        PROPERTIES FIXTURES_REQUIRED cuda_driver)
    intellect_add_cuda_test(example.cuda_matmul_bench example_cuda_matmul_bench ARGS --size 16 --reports 1
        TIMEOUT 90 LABELS examples cuda WORKING_DIRECTORY "${example_dir}"
        PROPERTIES FIXTURES_REQUIRED cuda_driver)
    intellect_add_cuda_test(example.schedule intellect
        ARGS --cache-dir "${example_cache}" "${examples}/basics/schedule.cpp"
        TIMEOUT 60 LABELS examples cuda schedule WORKING_DIRECTORY "${example_dir}"
        EXPECT_OUTPUT "Both schedules passed" PROPERTIES FIXTURES_REQUIRED cuda_driver)
    intellect_test_work_dir(residency_bench_dir examples/cuda-residency-bench-test)
    intellect_add_test(example.cuda_residency_bench.clean TIMEOUT 30 LABELS examples cuda
        COMMAND "${CMAKE_COMMAND}" -E rm -rf "${residency_bench_dir}"
        PROPERTIES FIXTURES_SETUP cuda_residency_bench_dir)
    intellect_add_cuda_test(example.cuda_residency_bench example_cuda_residency_bench
        ARGS --smoke --warmups 0 --samples 1 --output-dir "${residency_bench_dir}"
        TIMEOUT 180 LABELS examples cuda WORKING_DIRECTORY "${example_dir}"
        PROPERTIES FIXTURES_REQUIRED cuda_driver)
    set_property(TEST example.cuda_residency_bench APPEND PROPERTY FIXTURES_REQUIRED cuda_residency_bench_dir)
    intellect_add_cuda_test(example.cuda_tuning intellect
        ARGS --cache-dir "${example_cache}" "${examples}/basics/cuda_tuning.cpp"
        GPU_EXCLUSIVE TIMEOUT 180 LABELS examples cuda WORKING_DIRECTORY "${example_dir}"
        PROPERTIES FIXTURES_REQUIRED cuda_driver)
    intellect_add_cuda_test(example.execution.cuda intellect
        ARGS --cache-dir "${example_cache}" "${examples}/basics/execution.cpp" --cuda --device 0
        TIMEOUT 180 LABELS examples execution cuda WORKING_DIRECTORY "${example_dir}"
        EXPECT_OUTPUT "19 21 23" PROPERTIES FIXTURES_REQUIRED cuda_driver)
    intellect_add_cuda_test(example.kernel_analysis.cuda example_kernel_analysis ARGS --cuda
        --size 16 --samples 3 TIMEOUT 180 LABELS examples cuda WORKING_DIRECTORY "${example_dir}"
        EXPECT_OUTPUT "Per-stage GPU ms.*All reference checks passed"
        PROPERTIES FIXTURES_REQUIRED cuda_driver)
    intellect_add_cuda_test(example.function_jit.cuda intellect
        ARGS --cache-dir "${example_cache}" "${examples}/basics/function_jit.cpp" --cuda --device 0
        --iterations 50 TIMEOUT 180 LABELS examples execution cuda WORKING_DIRECTORY "${example_dir}"
        EXPECT_OUTPUT "launches per call: direct" PROPERTIES FIXTURES_REQUIRED cuda_driver)

    set(bench_required)
    if(INTELLECT_REQUIRE_CUDA_TESTS)
        list(APPEND bench_required --require)
    endif()
    intellect_test_work_dir(cache cuda-cache)
    intellect_test_work_dir(cuda_bench_dir examples/cuda-bench-test)
    intellect_add_test(example.cuda_bench GPU_EXCLUSIVE TIMEOUT 1860 LABELS examples cuda
        WORKING_DIRECTORY "${example_dir}"
        COMMAND Python3::Interpreter "${PROJECT_SOURCE_DIR}/tools/run_cuda_test.py"
            --bin-dir "${INTELLECT_CUDA_RUNTIME_DIR}" --cache "${cache}" --hardware ${bench_required}
            -- "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/test_cuda_bench.py"
            --exe "$<TARGET_FILE:example_cuda_bench>" --work-dir "${cuda_bench_dir}" ${bench_required}
        PROPERTIES SKIP_RETURN_CODE 77)
    if(NOT WIN32)
        intellect_test_work_dir(bench_suite_cuda_dir examples/bench-suite-cuda-test)
        intellect_add_test(example.bench_suite.cuda GPU TIMEOUT 900 LABELS examples cuda cli
            COMMAND Python3::Interpreter "${PROJECT_SOURCE_DIR}/tools/run_cuda_test.py"
                --bin-dir "${INTELLECT_CUDA_RUNTIME_DIR}" --cache "${cache}" --hardware ${bench_required}
                -- "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/test_bench_suite.py"
                --cli "$<TARGET_FILE:intellect>" --config "$<TARGET_FILE_DIR:intellect>/intellect.toml"
                --suite "${PROJECT_SOURCE_DIR}/benchmarks/suite" --scratch "${bench_suite_cuda_dir}" --device cuda
            PROPERTIES FIXTURES_REQUIRED cuda_driver SKIP_RETURN_CODE 77)
    endif()
endif()
