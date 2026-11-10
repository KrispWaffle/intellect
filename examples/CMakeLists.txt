find_package(Threads REQUIRED)
foreach(example simple basic basic_jit backends ir emit_program emit_matmul jit matmul_bench cuda cuda_bench cuda_matmul_bench schedule transformer)
    add_executable(example_${example} ${example}.cpp)
    target_link_libraries(example_${example} PRIVATE intellect::intellect)
    set_target_properties(example_${example} PROPERTIES
        OUTPUT_NAME ${example} CXX_EXTENSIONS OFF)
endforeach()
foreach(example gpt2 gpt2_chat stable_diffusion)
    add_executable(example_${example} webgpu/${example}.cpp)
    target_link_libraries(example_${example} PRIVATE intellect::intellect)
    set_target_properties(example_${example} PROPERTIES
        OUTPUT_NAME ${example} CXX_EXTENSIONS OFF)
endforeach()
target_link_libraries(example_matmul_bench PRIVATE Threads::Threads)
intellect_configure_cuda_target(example_cuda)
intellect_configure_cuda_target(example_cuda_bench)
intellect_configure_cuda_target(example_cuda_matmul_bench)
intellect_configure_cuda_target(example_schedule)
intellect_use_numeric_cases(example_cuda_bench)
if(MSVC)
    target_compile_options(example_cuda_bench PRIVATE /fp:strict)
else()
    target_compile_options(example_cuda_bench PRIVATE -fno-fast-math -ffp-contract=off)
endif()

# Native CPU schedule benchmark; its host reference needs the same strict flags.
add_executable(example_cpu_schedule_bench cpu_schedule_bench.cpp)
target_link_libraries(example_cpu_schedule_bench PRIVATE intellect::intellect)
intellect_use_numeric_cases(example_cpu_schedule_bench)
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
# Host references only; numeric_cases.cpp is not needed.
target_include_directories(example_cuda_residency_bench PRIVATE "${PROJECT_SOURCE_DIR}/tests")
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

add_executable(example_function_jit function_jit.cpp)
target_link_libraries(example_function_jit PRIVATE intellect::intellect)
set_target_properties(example_function_jit PROPERTIES
    OUTPUT_NAME function_jit CXX_EXTENSIONS OFF)
intellect_configure_cuda_target(example_function_jit)

add_executable(example_kernel_analysis kernel_analysis.cpp)
target_link_libraries(example_kernel_analysis PRIVATE intellect::intellect)
set_target_properties(example_kernel_analysis PROPERTIES
    OUTPUT_NAME kernel_analysis CXX_EXTENSIONS OFF)
intellect_configure_cuda_target(example_kernel_analysis)

# Optional Python/PyTorch comparison driver talks to this native-only worker.
add_executable(example_pytorch_bench pytorch_bench.cpp)
target_link_libraries(example_pytorch_bench PRIVATE intellect::intellect)
set_target_properties(example_pytorch_bench PROPERTIES
    OUTPUT_NAME pytorch_bench CXX_EXTENSIONS OFF)
intellect_configure_cuda_target(example_pytorch_bench)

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
        COMPILE_OPTIONS "-O2;-fno-fast-math;-ffp-contract=off;-fno-math-errno")
endif()

# Tests for these programs are registered in tests/examples/.
