# Native JIT: compile, load and run kernels. The sleeper is a compiler that hangs.
intellect_add_test_program(intellect_jit_tests SOURCES jit_tests.cpp)
intellect_test_work_dir(work jit-work)
intellect_add_test(jit TIMEOUT 600 LABELS jit
    COMMAND intellect_jit_tests --work-root "${work}" --cc "${INTELLECT_TEST_CC}"
        --sleeper "$<TARGET_FILE:intellect_jit_sleeper>"
        ${intellect_llvm_args} ${intellect_default_compiler_args})
