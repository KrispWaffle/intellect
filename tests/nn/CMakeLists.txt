# Math and shape ops, autograd and nn modules through the native JIT
# (C, plus LLVM when clang is found).
intellect_add_test_program(intellect_nn_tests SOURCES nn_tests.cpp)
intellect_test_work_dir(work nn-work)
set(nn_clang)
if(INTELLECT_CLANG)
    set(nn_clang --clang "${INTELLECT_CLANG}")
endif()
intellect_add_test(nn TIMEOUT 300 LABELS nn jit
    COMMAND intellect_nn_tests --work-root "${work}" --cc "${INTELLECT_TEST_CC}" ${nn_clang})
