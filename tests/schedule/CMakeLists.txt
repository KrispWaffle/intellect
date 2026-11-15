intellect_add_test_program(intellect_schedule_tests NUMERIC_CASES SOURCES schedule_tests.cpp)
intellect_add_test(schedule.plan TIMEOUT 600 LABELS schedule unit COMMAND intellect_schedule_tests)
intellect_test_work_dir(native schedule-native)
intellect_add_test(schedule.native TIMEOUT 600 LABELS schedule jit
    COMMAND intellect_schedule_tests --native --work-root "${native}"
        --cc "${INTELLECT_TEST_CC}" ${intellect_llvm_args})

intellect_add_test_program(intellect_schedule_numeric_tests NUMERIC_CASES
    SOURCES ../codegen/codegen_tests.cpp)
target_compile_definitions(intellect_schedule_numeric_tests PRIVATE INTELLECT_TEST_SCHEDULE_DEFAULT=1)
intellect_test_work_dir(artifacts schedule-test-artifacts)
intellect_add_kernel_tests(schedule. intellect_schedule_numeric_tests schedule_kernels
    "${artifacts}" schedule)

intellect_add_test_program(intellect_schedule_search_tests NUMERIC_CASES STRICT_FP
    SOURCES schedule_search_tests.cpp)
intellect_add_test(schedule.search.plan TIMEOUT 300 LABELS schedule unit source
    COMMAND intellect_schedule_search_tests)
intellect_test_work_dir(search_work schedule-search-work)
intellect_add_test(schedule.search.native TIMEOUT 600 LABELS schedule jit
    COMMAND intellect_schedule_search_tests --native --work-root "${search_work}"
        --cc "${INTELLECT_TEST_CC}" ${intellect_llvm_args})
if(INTELLECT_ENABLE_CUDA)
    intellect_add_cuda_test(schedule.search.cuda intellect_schedule_search_tests GPU_EXCLUSIVE
        ARGS --cuda --work-root "${search_work}/cuda" TIMEOUT 600 LABELS schedule cuda
        PROPERTIES FIXTURES_REQUIRED cuda_driver)
endif()

intellect_add_test_program(intellect_compile_search_tests SOURCES compile_search_tests.cpp)
intellect_test_work_dir(compile_search_work compile-search-work)
intellect_add_test(schedule.compile_search.plan TIMEOUT 120 LABELS schedule unit
    COMMAND intellect_compile_search_tests --work-root "${compile_search_work}/plan")
intellect_add_test(schedule.compile_search.native TIMEOUT 900 LABELS schedule jit
    COMMAND intellect_compile_search_tests --native --work-root "${compile_search_work}"
        --cc "${INTELLECT_TEST_CC}" ${intellect_llvm_args})
if(INTELLECT_ENABLE_CUDA)
    intellect_add_cuda_test(schedule.compile_search.cuda intellect_compile_search_tests GPU_EXCLUSIVE
        ARGS --cuda --work-root "${compile_search_work}/cuda" TIMEOUT 900 LABELS schedule cuda
        PROPERTIES FIXTURES_REQUIRED cuda_driver)
endif()

intellect_add_test_program(intellect_compiler_structure_tests SOURCES compiler_structure_tests.cpp)
intellect_add_test(schedule.structure TIMEOUT 120 LABELS schedule unit source
    COMMAND intellect_compiler_structure_tests)

intellect_add_test_program(intellect_prologue_tests NUMERIC_CASES STRICT_FP CUDA_TEST_HOOKS SOURCES prologue_tests.cpp)
intellect_add_test(schedule.prologue.plan TIMEOUT 120 LABELS schedule unit source
    COMMAND intellect_prologue_tests)
intellect_test_work_dir(prologue_work schedule-prologue-work)
intellect_add_test(schedule.prologue.native TIMEOUT 600 LABELS schedule jit
    COMMAND intellect_prologue_tests --native --work-root "${prologue_work}"
        --cc "${INTELLECT_TEST_CC}" ${intellect_llvm_args})
if(INTELLECT_ENABLE_CUDA)
    intellect_add_cuda_test(schedule.prologue.cuda intellect_prologue_tests ARGS --cuda
        TIMEOUT 600 LABELS schedule cuda PROPERTIES FIXTURES_REQUIRED cuda_driver)
endif()
