# Run the examples with the CLI: `intellect examples/basics/simple.cpp`. Only the
# benchmark workers build here, because their drivers, build-provenance checks
# and the build-time generated matmul need real targets. They build into
# build/<preset>/examples. Tests for every example are in tests/examples/.
find_package(Threads REQUIRED)

# Adds example_NAME, built from benchmarks/NAME.cpp, as the executable NAME.
function(intellect_add_benchmark name)
    add_executable(example_${name} benchmarks/${name}.cpp)
    target_link_libraries(example_${name} PRIVATE intellect::intellect)
    set_target_properties(example_${name} PROPERTIES
        OUTPUT_NAME ${name} CXX_EXTENSIONS OFF)
endfunction()

# Host references need strict floating point.
function(intellect_strict_float_math target)
    if(MSVC)
        target_compile_options(${target} PRIVATE /fp:strict)
    else()
        target_compile_options(${target} PRIVATE -fno-fast-math -ffp-contract=off)
    endif()
endfunction()

foreach(name matmul_bench emit_matmul cuda_matmul_bench kernel_analysis pytorch_bench)
    intellect_add_benchmark(${name})
endforeach()
target_link_libraries(example_matmul_bench PRIVATE Threads::Threads)
intellect_configure_cuda_target(example_cuda_matmul_bench)
intellect_configure_cuda_target(example_kernel_analysis)
# benchmarks/compare_pytorch.py talks to this native-only worker.
intellect_configure_cuda_target(example_pytorch_bench)

foreach(name cuda_bench cpu_schedule_bench)
    intellect_add_benchmark(${name})
    intellect_use_numeric_cases(example_${name})
    intellect_configure_cuda_target(example_${name})
    intellect_strict_float_math(example_${name})
endforeach()

intellect_add_benchmark(cuda_residency_bench)
# Host references only; numeric_cases.cpp is not needed.
target_include_directories(example_cuda_residency_bench PRIVATE "${PROJECT_SOURCE_DIR}/tests")
intellect_configure_cuda_target(example_cuda_residency_bench)
intellect_strict_float_math(example_cuda_residency_bench)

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
add_executable(example_matmul_bench_aot benchmarks/matmul_bench.cpp "${matmul_source}")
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
