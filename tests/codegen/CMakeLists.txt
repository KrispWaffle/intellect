intellect_add_test_program(intellect_tests NUMERIC_CASES SOURCES codegen_tests.cpp)
target_compile_options(intellect_tests PRIVATE ${intellect_exhaustive_switch})
intellect_test_work_dir(artifacts test-artifacts)
intellect_add_kernel_tests("" intellect_tests kernels "${artifacts}" codegen)

intellect_add_test(cli TIMEOUT 120 LABELS codegen cli
    COMMAND Python3::Interpreter "${intellect_kernel_runner}" cli
        --cli "$<TARGET_FILE:intellect>" --artifacts "${artifacts}"
        --cc "${INTELLECT_JIT_CLANG}" ${intellect_llvm_args}
    PROPERTIES FIXTURES_REQUIRED kernels)

foreach(case array_chain:20000 scalar_chain:20000 shared_dag:20000
        remap_chain:20000 shared_remap:2000
        tensor_teardown:200000 iop_teardown:200000)
    string(REPLACE ":" ";" case "${case}")
    list(GET case 0 name)
    list(GET case 1 depth)
    intellect_add_test(deep.${name} TIMEOUT 300 LABELS codegen deep
        COMMAND intellect_tests --deep ${name} ${depth})
endforeach()

intellect_add_test_program(intellect_math_tests STRICT_FP SOURCES math_tests.cpp)
intellect_test_work_dir(math_work math-work)
intellect_add_test(codegen.math TIMEOUT 300 LABELS codegen unit
    COMMAND intellect_math_tests --work-root "${math_work}" --cc "${INTELLECT_JIT_CLANG}")

set(INTELLECT_FUZZ_CASES 16 CACHE STRING "Number of deterministic graph fuzz cases (1..128)")
set(INTELLECT_FUZZ_STEPS 8 CACHE STRING "Graph fuzz operation steps per case (1..16)")
foreach(option INTELLECT_FUZZ_CASES INTELLECT_FUZZ_STEPS)
    if(NOT "${${option}}" MATCHES "^[1-9][0-9]*$")
        message(FATAL_ERROR "${option} must be a positive integer")
    endif()
endforeach()
if(INTELLECT_FUZZ_CASES GREATER 128 OR INTELLECT_FUZZ_STEPS GREATER 16)
    message(FATAL_ERROR "Graph fuzz bounds: INTELLECT_FUZZ_CASES <= 128, INTELLECT_FUZZ_STEPS <= 16")
endif()
intellect_add_test_program(intellect_graph_fuzz_tests STRICT_FP SOURCES graph_fuzz_tests.cpp)
intellect_test_work_dir(fuzz_work fuzz-work)
intellect_add_test(codegen.fuzz TIMEOUT 600 LABELS codegen fuzz
    COMMAND intellect_graph_fuzz_tests --work-root "${fuzz_work}" --cc "${INTELLECT_JIT_CLANG}"
        --seed 20261023 --cases "${INTELLECT_FUZZ_CASES}" --steps "${INTELLECT_FUZZ_STEPS}" --require-families
        ${intellect_llvm_args})

intellect_add_test_program(intellect_graph_fuzz_gpu_tests STRICT_FP SOURCES graph_fuzz_gpu_tests.cpp)
intellect_test_work_dir(fuzz_gpu_work fuzz-gpu-work)
if(INTELLECT_ENABLE_CUDA)
    intellect_add_cuda_test(codegen.fuzz.cuda intellect_graph_fuzz_gpu_tests TIMEOUT 300 LABELS codegen fuzz cuda
        ARGS --backend cuda --work-root "${fuzz_gpu_work}/cuda" --seed 20261023 --cases 64 --steps 16
            --require-families)
endif()
if(INTELLECT_ENABLE_NERVE)
    set(fuzz_nerve_required)
    if(INTELLECT_REQUIRE_NERVE_TESTS)
        set(fuzz_nerve_required --require)
    endif()
    intellect_add_test(codegen.fuzz.nerve GPU TIMEOUT 300 LABELS codegen fuzz cuda nerve
        COMMAND intellect_graph_fuzz_gpu_tests --backend nerve --work-root "${fuzz_gpu_work}/nerve"
            --seed 20261023 --cases 64 --steps 16 --require-families ${fuzz_nerve_required}
        PROPERTIES SKIP_RETURN_CODE 77)
endif()
set(fuzz_webgpu_required)
if(INTELLECT_REQUIRE_WEBGPU_TESTS)
    set(fuzz_webgpu_required --require)
endif()
intellect_add_test(codegen.fuzz.webgpu GPU TIMEOUT 300 LABELS codegen fuzz webgpu
    COMMAND intellect_graph_fuzz_gpu_tests --backend webgpu --work-root "${fuzz_gpu_work}/webgpu"
        --seed 20261023 --cases 128 --steps 8 --require-families ${fuzz_webgpu_required}
    PROPERTIES SKIP_RETURN_CODE 77)
