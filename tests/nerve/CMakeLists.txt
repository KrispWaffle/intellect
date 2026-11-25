if(NOT INTELLECT_ENABLE_NERVE)
    return()
endif()

intellect_add_test_program(intellect_nerve_unit_tests SOURCES unit_tests.cpp)
intellect_add_test(nerve.unit TIMEOUT 120 LABELS cuda nerve unit COMMAND intellect_nerve_unit_tests
    PROPERTIES SKIP_RETURN_CODE 77)

option(INTELLECT_REQUIRE_NERVE_TESTS "Fail Nerve hardware tests when the kernel module, driver branch or GPU is not a verified one" OFF)
set(nerve_required)
if(INTELLECT_REQUIRE_NERVE_TESTS)
    set(nerve_required --require)
endif()
intellect_add_test_program(intellect_nerve_tests NUMERIC_CASES SOURCES hardware_tests.cpp)
intellect_test_work_dir(nerve_hardware_work nerve-hardware)
intellect_add_test(nerve.hardware GPU TIMEOUT 900 LABELS cuda nerve
    COMMAND intellect_nerve_tests ${nerve_required} --work-root "${nerve_hardware_work}"
    PROPERTIES SKIP_RETURN_CODE 77)
intellect_test_work_dir(nerve_storage_work nerve-storage-work)
intellect_add_test(nerve.storage GPU TIMEOUT 600 LABELS cuda nerve
    COMMAND intellect_storage_tests --nerve ${nerve_required} --work-root "${nerve_storage_work}"
    PROPERTIES SKIP_RETURN_CODE 77)
intellect_test_work_dir(nerve_placement_work nerve-placement-work)
intellect_add_test(nerve.placement GPU TIMEOUT 600 LABELS cuda nerve
    COMMAND intellect_placement_tests --nerve ${nerve_required} --work-root "${nerve_placement_work}"
    PROPERTIES SKIP_RETURN_CODE 77)
