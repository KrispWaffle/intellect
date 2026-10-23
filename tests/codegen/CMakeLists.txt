# Code generation: in-process checks of the API, IR and renderers, deep-graph
# cases, and every numeric case compiled and run natively per backend group.
intellect_add_test_program(intellect_tests NUMERIC_CASES SOURCES codegen_tests.cpp)
intellect_test_work_dir(artifacts test-artifacts)
intellect_add_kernel_tests("" intellect_tests kernels "${artifacts}" codegen)

# The setup owns the artifact directory, so CLI work starts after it finishes.
intellect_add_test(cli TIMEOUT 120 LABELS codegen cli
    COMMAND Python3::Interpreter "${intellect_kernel_runner}" cli
        --cli "$<TARGET_FILE:intellect>" --artifacts "${artifacts}"
        --cc "${INTELLECT_TEST_CC}" ${intellect_llvm_args}
    PROPERTIES FIXTURES_REQUIRED kernels)

# One process per case, so a stack overflow fails only that case.
foreach(case array_chain:20000 scalar_chain:20000 shared_dag:20000
        tensor_teardown:200000 iop_teardown:200000)
    string(REPLACE ":" ";" case "${case}")
    list(GET case 0 name)
    list(GET case 1 depth)
    intellect_add_test(deep.${name} TIMEOUT 300 LABELS codegen deep
        COMMAND intellect_tests --deep ${name} ${depth})
endforeach()
