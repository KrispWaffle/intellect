intellect_add_test_program(intellect_jit_tests SOURCES jit_tests.cpp)
intellect_test_work_dir(work jit-work)
intellect_add_test(jit TIMEOUT 600 LABELS jit
    COMMAND intellect_jit_tests --work-root "${work}" --cc "${INTELLECT_TEST_CC}"
        --sleeper "$<TARGET_FILE:intellect_jit_sleeper>" --hog "$<TARGET_FILE:intellect_jit_hog>"
        ${intellect_llvm_args} ${intellect_default_compiler_args})
intellect_add_test_program(intellect_thread_limit_tests SOURCES thread_limit_tests.cpp)
intellect_test_work_dir(thread_limit_work thread-limit-work)
intellect_add_test(jit.thread_limit TIMEOUT 120 LABELS jit
    COMMAND intellect_thread_limit_tests --work-root "${thread_limit_work}" --cc "${INTELLECT_TEST_CC}"
    PROPERTIES SKIP_RETURN_CODE 77)
intellect_add_test_program(intellect_cpu_affinity_tests SOURCES cpu_affinity_tests.cpp)
intellect_test_work_dir(cpu_affinity_work cpu-affinity-work)
intellect_add_test(jit.cpu_affinity TIMEOUT 120 LABELS jit
    COMMAND intellect_cpu_affinity_tests --work-root "${cpu_affinity_work}" --cc "${INTELLECT_TEST_CC}"
    PROPERTIES SKIP_RETURN_CODE 77)
intellect_add_test_program(intellect_fork_tests SOURCES fork_tests.cpp)
intellect_test_work_dir(fork_work fork-work)
intellect_add_test(jit.fork TIMEOUT 120 LABELS jit
    COMMAND intellect_fork_tests --work-root "${fork_work}" --cc "${INTELLECT_TEST_CC}"
    PROPERTIES SKIP_RETURN_CODE 77)
intellect_add_test_program(intellect_host_symbol_tests SOURCES host_symbol_tests.cpp)
set_target_properties(intellect_host_symbol_tests PROPERTIES ENABLE_EXPORTS ON)
intellect_test_work_dir(host_symbol_work host-symbol-work)
intellect_add_test(jit.host_symbols TIMEOUT 120 LABELS jit
    COMMAND intellect_host_symbol_tests --work-root "${host_symbol_work}" --cc "${INTELLECT_TEST_CC}"
        ${intellect_llvm_args})
intellect_add_test_program(intellect_elf_loader_tests SOURCES elf_loader_tests.cpp)
intellect_test_work_dir(elf_loader_work elf-loader-work)
intellect_add_test(jit.elf_loader TIMEOUT 120 LABELS jit
    COMMAND intellect_elf_loader_tests --work-root "${elf_loader_work}" --cc "${INTELLECT_TEST_CC}"
        ${intellect_llvm_args}
    PROPERTIES SKIP_RETURN_CODE 77)
