foreach(example basic backends emit_program)
    add_executable(example_${example} ${example}.cpp)
    target_link_libraries(example_${example} PRIVATE intellect::intellect)
    set_target_properties(example_${example} PROPERTIES
        OUTPUT_NAME ${example} CXX_EXTENSIONS OFF)
endforeach()

if(BUILD_TESTING)
    add_test(NAME example.basic COMMAND example_basic)
    set_tests_properties(example.basic PROPERTIES
        PASS_REGULAR_EXPRESSION "arg3: out \\(output, 6 floats, 24 bytes\\)"
        TIMEOUT 60 LABELS "examples")

    add_test(NAME example.backends COMMAND example_backends)
    set_tests_properties(example.backends PROPERTIES
        PASS_REGULAR_EXPRESSION "x86-64 assembly \\(Windows\\), optimized"
        TIMEOUT 60 LABELS "examples")

    add_test(NAME example.emit_program COMMAND "${CMAKE_COMMAND}"
        "-DGENERATOR=$<TARGET_FILE:example_emit_program>"
        "-DCC=${INTELLECT_TEST_CC}"
        "-DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/emit_program-test/$<CONFIG>"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/run_emit_program.cmake")
    set_tests_properties(example.emit_program PROPERTIES
        PASS_REGULAR_EXPRESSION "^-2 -2 10 4 10\n$"
        TIMEOUT 60 LABELS "examples")

    add_dependencies(check example_basic example_backends example_emit_program)
endif()
