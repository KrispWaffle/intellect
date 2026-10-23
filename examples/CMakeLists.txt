find_package(Threads REQUIRED)
foreach(example simple basic basic_jit backends ir emit_program emit_matmul jit matmul_bench cuda cuda_bench cuda_matmul_bench schedule)
    add_executable(example_${example} ${example}.cpp)
    target_link_libraries(example_${example} PRIVATE intellect::intellect)
    set_target_properties(example_${example} PROPERTIES
        OUTPUT_NAME ${example} CXX_EXTENSIONS OFF)
endforeach()
target_link_libraries(example_matmul_bench PRIVATE Threads::Threads)
intellect_configure_cuda_target(example_cuda)
intellect_configure_cuda_target(example_cuda_bench)
intellect_configure_cuda_target(example_cuda_matmul_bench)
intellect_configure_cuda_target(example_schedule)
target_sources(example_cuda_bench PRIVATE "${PROJECT_SOURCE_DIR}/src/tests/numeric_cases.cpp")
if(MSVC)
    target_compile_options(example_cuda_bench PRIVATE /fp:strict)
else()
    target_compile_options(example_cuda_bench PRIVATE -fno-fast-math -ffp-contract=off)
endif()

# Native CPU schedule benchmark; its host reference needs the same strict flags.
add_executable(example_cpu_schedule_bench cpu_schedule_bench.cpp
    "${PROJECT_SOURCE_DIR}/src/tests/numeric_cases.cpp")
target_link_libraries(example_cpu_schedule_bench PRIVATE intellect::intellect)
set_target_properties(example_cpu_schedule_bench PROPERTIES
    OUTPUT_NAME cpu_schedule_bench CXX_EXTENSIONS OFF)
intellect_configure_cuda_target(example_cpu_schedule_bench)
if(MSVC)
    target_compile_options(example_cpu_schedule_bench PRIVATE /fp:strict)
else()
    target_compile_options(example_cpu_schedule_bench PRIVATE -fno-fast-math -ffp-contract=off)
endif()

add_executable(example_cuda_residency_bench cuda_residency_bench.cpp)
target_link_libraries(example_cuda_residency_bench PRIVATE intellect::intellect)
set_target_properties(example_cuda_residency_bench PROPERTIES
    OUTPUT_NAME cuda_residency_bench CXX_EXTENSIONS OFF)
intellect_configure_cuda_target(example_cuda_residency_bench)
if(MSVC)
    target_compile_options(example_cuda_residency_bench PRIVATE /fp:strict)
else()
    target_compile_options(example_cuda_residency_bench PRIVATE -fno-fast-math -ffp-contract=off)
endif()

add_executable(example_cuda_tuning cuda_tuning.cpp)
target_link_libraries(example_cuda_tuning PRIVATE intellect::intellect)
set_target_properties(example_cuda_tuning PROPERTIES
    OUTPUT_NAME cuda_tuning CXX_EXTENSIONS OFF)
intellect_configure_cuda_target(example_cuda_tuning)
if(MSVC)
    target_compile_options(example_cuda_tuning PRIVATE /fp:strict)
else()
    target_compile_options(example_cuda_tuning PRIVATE -fno-fast-math -ffp-contract=off)
endif()

add_executable(example_execution execution.cpp)
target_link_libraries(example_execution PRIVATE intellect::intellect)
set_target_properties(example_execution PROPERTIES
    OUTPUT_NAME execution CXX_EXTENSIONS OFF)
intellect_configure_cuda_target(example_execution)

add_executable(example_linear_regression linear_regression.cpp)
target_link_libraries(example_linear_regression PRIVATE intellect::intellect)
set_target_properties(example_linear_regression PROPERTIES
    OUTPUT_NAME linear_regression CXX_EXTENSIONS OFF)

add_executable(example_mnist mnist.cpp)
target_link_libraries(example_mnist PRIVATE intellect::intellect)
set_target_properties(example_mnist PROPERTIES
    OUTPUT_NAME mnist CXX_EXTENSIONS OFF)

add_executable(example_spiral spiral.cpp)
target_link_libraries(example_spiral PRIVATE intellect::intellect)
set_target_properties(example_spiral PROPERTIES
    OUTPUT_NAME spiral CXX_EXTENSIONS OFF)

add_executable(example_viz viz.cpp)
target_link_libraries(example_viz PRIVATE intellect::intellect)
set_target_properties(example_viz PROPERTIES
    OUTPUT_NAME viz CXX_EXTENSIONS OFF)
intellect_configure_cuda_target(example_viz)

# Generate C using intellect at build time, then link it directly into the driver.
enable_language(C)
set(INTELLECT_MATMUL_BENCH_SIZE 256 CACHE STRING "Square matrix size for the AOT benchmark")
if(NOT INTELLECT_MATMUL_BENCH_SIZE MATCHES "^[1-9][0-9]*$" OR
   INTELLECT_MATMUL_BENCH_SIZE GREATER 46340)
    message(FATAL_ERROR "INTELLECT_MATMUL_BENCH_SIZE must be between 1 and 46340")
endif()
set(matmul_source "${CMAKE_CURRENT_BINARY_DIR}/matmul-${INTELLECT_MATMUL_BENCH_SIZE}-$<CONFIG>.c")
add_custom_command(OUTPUT "${matmul_source}"
    COMMAND example_emit_matmul "${INTELLECT_MATMUL_BENCH_SIZE}" "${matmul_source}"
    DEPENDS example_emit_matmul
    VERBATIM)
add_executable(example_matmul_bench_aot matmul_bench.cpp "${matmul_source}")
set_target_properties(example_matmul_bench_aot PROPERTIES
    OUTPUT_NAME matmul_bench_aot CXX_EXTENSIONS OFF
    C_STANDARD 11 C_STANDARD_REQUIRED ON INTERPROCEDURAL_OPTIMIZATION OFF)
target_compile_features(example_matmul_bench_aot PRIVATE cxx_std_20)
target_compile_definitions(example_matmul_bench_aot PRIVATE
    MATMUL_BENCH_AOT_SIZE=${INTELLECT_MATMUL_BENCH_SIZE})
target_link_libraries(example_matmul_bench_aot PRIVATE Threads::Threads)
if(MSVC)
    set_source_files_properties("${matmul_source}" PROPERTIES COMPILE_OPTIONS "/O2;/fp:strict")
else()
    set_source_files_properties("${matmul_source}" PROPERTIES
        COMPILE_OPTIONS "-O2;-fno-fast-math;-ffp-contract=off")
endif()

if(BUILD_TESTING)
    add_test(NAME example.execution COMMAND example_execution
        --compiler "${INTELLECT_TEST_CC}"
        --work-root "${CMAKE_CURRENT_BINARY_DIR}/execution-test/$<CONFIG>/c")
    set_tests_properties(example.execution PROPERTIES
        PASS_REGULAR_EXPRESSION "19 21 23" TIMEOUT 90 LABELS "examples;execution;jit"
        WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
    if(INTELLECT_CLANG)
        add_test(NAME example.execution.llvm COMMAND example_execution
            --backend llvm --compiler "${INTELLECT_CLANG}"
            --work-root "${CMAKE_CURRENT_BINARY_DIR}/execution-test/$<CONFIG>/llvm")
        set_tests_properties(example.execution.llvm PROPERTIES
            PASS_REGULAR_EXPRESSION "19 21 23" TIMEOUT 90 LABELS "examples;execution;jit;llvm"
            WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
    endif()
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
        add_test(NAME example.execution.asm COMMAND example_execution
            --backend asm --compiler "${INTELLECT_TEST_CC}"
            --work-root "${CMAKE_CURRENT_BINARY_DIR}/execution-test/$<CONFIG>/asm")
        set_tests_properties(example.execution.asm PROPERTIES
            PASS_REGULAR_EXPRESSION "19 21 23" TIMEOUT 90 LABELS "examples;execution;jit;asm"
            WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
    endif()
    if(INTELLECT_ENABLE_CUDA)
        intellect_add_cuda_test(example.execution.cuda example_execution ARGS --cuda --device 0)
        set_tests_properties(example.execution.cuda PROPERTIES
            PASS_REGULAR_EXPRESSION "19 21 23" TIMEOUT 180 LABELS "examples;execution;cuda;hardware"
            FIXTURES_REQUIRED cuda_driver RESOURCE_LOCK intellect_gpu SKIP_RETURN_CODE 77
            WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
    endif()
    add_dependencies(check example_execution)

    add_test(NAME example.linear_regression COMMAND example_linear_regression)
    set_tests_properties(example.linear_regression PROPERTIES
        PASS_REGULAR_EXPRESSION "Recovered the true weights" TIMEOUT 90 LABELS "examples;jit"
        WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
    add_dependencies(check example_linear_regression)

    # Random-data mode only: training on MNIST needs the dataset.
    add_test(NAME example.mnist COMMAND example_mnist)
    set_tests_properties(example.mnist PROPERTIES
        PASS_REGULAR_EXPRESSION "Loss decreased" TIMEOUT 120 LABELS "examples;jit"
        WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
    add_dependencies(check example_mnist)

    add_test(NAME example.spiral COMMAND example_spiral)
    set_tests_properties(example.spiral PROPERTIES
        PASS_REGULAR_EXPRESSION "The MLP separated the spiral" TIMEOUT 120 LABELS "examples;jit"
        WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
    add_dependencies(check example_spiral)

    add_test(NAME example.viz COMMAND example_viz example-viz.html)
    set_tests_properties(example.viz PROPERTIES
        PASS_REGULAR_EXPRESSION "Wrote example-viz.html" TIMEOUT 120 LABELS "examples;jit;viz"
        WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
    add_dependencies(check example_viz)

    add_test(NAME example.simple COMMAND example_simple)
    set_tests_properties(example.simple PROPERTIES
        PASS_REGULAR_EXPRESSION "11 22 33" TIMEOUT 90 LABELS "examples;jit"
        WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
    add_dependencies(check example_simple)

    add_test(NAME example.basic_jit COMMAND example_basic_jit)
    set_tests_properties(example.basic_jit PROPERTIES
        PASS_REGULAR_EXPRESSION "10 40 90" TIMEOUT 90 LABELS "examples;jit"
        WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
    add_dependencies(check example_basic_jit)

    add_test(NAME example.basic COMMAND example_basic)
    set_tests_properties(example.basic PROPERTIES
        PASS_REGULAR_EXPRESSION "arg3: out \\(output, 6 floats, 24 bytes\\)"
        TIMEOUT 60 LABELS "examples")

    add_test(NAME example.backends COMMAND example_backends)
    set_tests_properties(example.backends PROPERTIES
        PASS_REGULAR_EXPRESSION "x86-64 assembly \\(Windows\\), optimized"
        TIMEOUT 60 LABELS "examples")

    add_test(NAME example.ir COMMAND example_ir)
    set_tests_properties(example.ir PROPERTIES
        PASS_REGULAR_EXPRESSION "Stage plan, optimized, CUDA, Default"
        TIMEOUT 60 LABELS "examples;schedule")
    add_dependencies(check example_ir)

    add_test(NAME example.emit_program COMMAND "${CMAKE_COMMAND}"
        "-DGENERATOR=$<TARGET_FILE:example_emit_program>"
        "-DCC=${INTELLECT_TEST_CC}"
        "-DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/emit_program-test/$<CONFIG>"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/run_emit_program.cmake")
    set_tests_properties(example.emit_program PROPERTIES
        PASS_REGULAR_EXPRESSION "^-2 -2 10 4 10\n$"
        TIMEOUT 60 LABELS "examples")

    add_test(NAME example.jit COMMAND example_jit
        "${CMAKE_CURRENT_BINARY_DIR}/jit-test/$<CONFIG>" "${INTELLECT_TEST_CC}")
    set_tests_properties(example.jit PROPERTIES
        PASS_REGULAR_EXPRESSION "55 118" TIMEOUT 90 LABELS "examples;jit")

    add_test(NAME example.matmul_bench COMMAND example_matmul_bench
        --size 16 --reports 1 --threads 2
        --work-root "${CMAKE_CURRENT_BINARY_DIR}/matmul-bench-test/$<CONFIG>"
        --compiler "${INTELLECT_TEST_CC}")
    set_tests_properties(example.matmul_bench PROPERTIES
        PASS_REGULAR_EXPRESSION "GFLOP/s" TIMEOUT 90 LABELS "examples;jit")

    add_test(NAME example.matmul_bench_aot COMMAND example_matmul_bench_aot
        --reports 1 --threads 2)
    set_tests_properties(example.matmul_bench_aot PROPERTIES
        PASS_REGULAR_EXPRESSION "GFLOP/s" TIMEOUT 90 LABELS "examples")

    add_test(NAME example.cuda_bench_cli COMMAND Python3::Interpreter
        "${CMAKE_CURRENT_SOURCE_DIR}/test_cuda_bench.py"
        --exe "$<TARGET_FILE:example_cuda_bench>" --cli-only)
    set_tests_properties(example.cuda_bench_cli PROPERTIES TIMEOUT 30 LABELS "examples;cuda")

    set(cpu_bench_clang)
    if(INTELLECT_CLANG)
        list(APPEND cpu_bench_clang --clang "${INTELLECT_CLANG}")
    endif()
    add_test(NAME example.cpu_schedule_bench COMMAND Python3::Interpreter
        "${CMAKE_CURRENT_SOURCE_DIR}/test_cuda_bench.py"
        --cpu-exe "$<TARGET_FILE:example_cpu_schedule_bench>"
        --work-dir "${CMAKE_CURRENT_BINARY_DIR}/cpu-schedule-bench-test/$<CONFIG>"
        --cc "${INTELLECT_TEST_CC}" ${cpu_bench_clang})
    set_tests_properties(example.cpu_schedule_bench PROPERTIES TIMEOUT 600
        LABELS "examples;jit;schedule")
    add_dependencies(check example_cpu_schedule_bench)

    if(INTELLECT_ENABLE_CUDA)
        set(bench_required)
        if(INTELLECT_REQUIRE_CUDA_TESTS)
            list(APPEND bench_required --require)
        endif()
        add_test(NAME example.cuda_bench COMMAND Python3::Interpreter
            "${PROJECT_SOURCE_DIR}/tools/run_cuda_test.py"
            --bin-dir "${CUDAToolkit_BIN_DIR}"
            --cache "${PROJECT_BINARY_DIR}/cuda-cache/$<CONFIG>" --hardware ${bench_required}
            -- "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/test_cuda_bench.py"
            --exe "$<TARGET_FILE:example_cuda_bench>"
            --work-dir "${CMAKE_CURRENT_BINARY_DIR}/cuda-bench-test/$<CONFIG>" ${bench_required})
        set_tests_properties(example.cuda_bench PROPERTIES TIMEOUT 120 LABELS "examples;cuda"
            SKIP_RETURN_CODE 77 RESOURCE_LOCK intellect_gpu)
    endif()

    add_test(NAME example.cuda_residency_bench_cli COMMAND example_cuda_residency_bench --self-test --smoke)
    set_tests_properties(example.cuda_residency_bench_cli PROPERTIES
        TIMEOUT 60 LABELS "examples;cuda;source")
    intellect_add_cuda_test(example.cuda_residency_bench example_cuda_residency_bench
        ARGS --smoke --warmups 0 --samples 1)
    set_tests_properties(example.cuda_residency_bench PROPERTIES
        TIMEOUT 180 LABELS "examples;cuda;hardware" RESOURCE_LOCK intellect_gpu)
    add_dependencies(check example_cuda_residency_bench)

    intellect_add_cuda_test(example.cuda_tuning example_cuda_tuning)
    set_tests_properties(example.cuda_tuning PROPERTIES
        TIMEOUT 180 LABELS "examples;cuda;hardware" RESOURCE_LOCK intellect_gpu)
    add_dependencies(check example_cuda_tuning)

    intellect_add_cuda_test(example.cuda example_cuda)
    set_tests_properties(example.cuda PROPERTIES TIMEOUT 90 LABELS "examples;cuda"
        RESOURCE_LOCK intellect_gpu)

    intellect_add_cuda_test(example.cuda_matmul_bench example_cuda_matmul_bench
        ARGS --size 16 --reports 1)
    set_tests_properties(example.cuda_matmul_bench PROPERTIES TIMEOUT 90
        LABELS "examples;cuda" RESOURCE_LOCK intellect_gpu)

    intellect_add_cuda_test(example.schedule example_schedule)
    set_tests_properties(example.schedule PROPERTIES TIMEOUT 60
        PASS_REGULAR_EXPRESSION "Both schedules passed"
        LABELS "examples;cuda;schedule" RESOURCE_LOCK intellect_gpu)

    add_dependencies(check example_cuda example_cuda_bench example_cuda_matmul_bench example_schedule example_basic example_backends example_emit_program example_jit
        example_matmul_bench example_matmul_bench_aot)
endif()
