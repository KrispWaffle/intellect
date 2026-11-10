include_guard(GLOBAL)
# Helpers for tests/ and the benchmark examples. Defining them configures nothing.

# tests/support/numeric_cases.cpp is shared with benchmark examples. Each target
# compiles it itself, so the host references follow that target's float flags.
function(intellect_use_numeric_cases target)
    target_sources(${target} PRIVATE "${PROJECT_SOURCE_DIR}/tests/support/numeric_cases.cpp")
    target_include_directories(${target} PRIVATE "${PROJECT_SOURCE_DIR}/tests")
    target_compile_definitions(${target} PRIVATE
        INTELLECT_NUMERIC_CASE_NAMES="${PROJECT_SOURCE_DIR}/tests/support/numeric_case_names.txt")
endfunction()

# Sets <var> to a per-configuration directory under the build tree, so Debug and
# Release never overwrite each other's generated files.
function(intellect_test_work_dir var relative)
    set(${var} "${PROJECT_BINARY_DIR}/${relative}/$<CONFIG>" PARENT_SCOPE)
endfunction()

# intellect_add_test_program(<target> SOURCES <files>... [NUMERIC_CASES] [STRICT_FP]
#     [CUDA_TEST_HOOKS] [STANDALONE] [LIBRARIES <libs>...])
# Builds a test executable that includes from tests/ and is a dependency of
# `check`. STANDALONE skips linking intellect_core.
function(intellect_add_test_program target)
    cmake_parse_arguments(PARSE_ARGV 1 program
        "NUMERIC_CASES;STRICT_FP;CUDA_TEST_HOOKS;STANDALONE" "" "SOURCES;LIBRARIES")
    if(program_UNPARSED_ARGUMENTS OR NOT program_SOURCES)
        message(FATAL_ERROR "intellect_add_test_program(${target}): bad arguments "
            "'${program_UNPARSED_ARGUMENTS}' or no SOURCES")
    endif()
    add_executable(${target} ${program_SOURCES})
    target_include_directories(${target} PRIVATE "${PROJECT_SOURCE_DIR}/tests")
    target_compile_features(${target} PRIVATE cxx_std_20)
    set_target_properties(${target} PROPERTIES CXX_EXTENSIONS OFF)
    if(NOT program_STANDALONE)
        target_link_libraries(${target} PRIVATE intellect::intellect)
    endif()
    target_link_libraries(${target} PRIVATE ${program_LIBRARIES})
    if(program_NUMERIC_CASES)
        intellect_use_numeric_cases(${target})
    endif()
    if(program_CUDA_TEST_HOOKS)
        target_compile_definitions(${target} PRIVATE INTELLECT_CUDA_TEST_HOOKS=1)
    endif()
    if(program_STRICT_FP)
        if(MSVC)
            target_compile_options(${target} PRIVATE /fp:strict)
        else()
            target_compile_options(${target} PRIVATE -fno-fast-math -ffp-contract=off)
        endif()
    endif()
    intellect_configure_cuda_target(${target})
    add_dependencies(check ${target})
endfunction()

# intellect_add_test(<name> COMMAND <command>... TIMEOUT <seconds> LABELS <labels>...
#     [GPU | GPU_EXCLUSIVE] [WORKING_DIRECTORY <dir>] [EXPECT_OUTPUT <regex>]
#     [PROPERTIES <property> <value>...])
# Every test states its timeout and labels; labels must be listed in
# INTELLECT_TEST_LABELS and include one of INTELLECT_TEST_SUITES. GPU and
# GPU_EXCLUSIVE add the `hardware` label. tests/gpu_resources.json gives the
# GPU two slots. A GPU test takes one, so it may share the device with another
# GPU test. GPU_EXCLUSIVE takes both and has the device alone; use it when a
# check can fail because of GPU timing. Tests run from the build directory
# unless WORKING_DIRECTORY says otherwise. EXPECT_OUTPUT passes only when the
# command exits 0 and its output matches the Python regex; PASS_REGULAR_EXPRESSION
# is rejected because CTest then ignores the exit code.
function(intellect_add_test name)
    cmake_parse_arguments(PARSE_ARGV 1 test "GPU;GPU_EXCLUSIVE" "TIMEOUT;WORKING_DIRECTORY;EXPECT_OUTPUT"
        "COMMAND;LABELS;PROPERTIES")
    if(test_UNPARSED_ARGUMENTS OR NOT test_COMMAND)
        message(FATAL_ERROR "intellect_add_test(${name}): bad arguments "
            "'${test_UNPARSED_ARGUMENTS}' or no COMMAND")
    endif()
    # add_test() would silently drop an empty argument and shift the rest.
    list(FIND test_COMMAND "" empty)
    if(NOT empty EQUAL -1)
        message(FATAL_ERROR "intellect_add_test(${name}): COMMAND argument ${empty} is empty")
    endif()
    if("PASS_REGULAR_EXPRESSION" IN_LIST test_PROPERTIES)
        message(FATAL_ERROR "intellect_add_test(${name}): PASS_REGULAR_EXPRESSION ignores the "
            "exit code; use EXPECT_OUTPUT")
    endif()
    if("EXPECT_OUTPUT" IN_LIST test_KEYWORDS_MISSING_VALUES)
        message(FATAL_ERROR "intellect_add_test(${name}): EXPECT_OUTPUT needs a pattern")
    endif()
    if(DEFINED test_EXPECT_OUTPUT)
        # add_test() resolves a target name only in the first position. The target
        # may be defined later (examples/ follows tests/), so resolve any bare name
        # at generate time; one that is not a target fails generation.
        list(GET test_COMMAND 0 program)
        if(NOT IS_ABSOLUTE "${program}" AND NOT program MATCHES "^\\$<")
            list(REMOVE_AT test_COMMAND 0)
            list(PREPEND test_COMMAND "$<TARGET_FILE:${program}>")
        endif()
        cmake_path(SET wrapper NORMALIZE "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../tools/expect_output.py")
        list(PREPEND test_COMMAND Python3::Interpreter "${wrapper}"
            "${test_EXPECT_OUTPUT}" --)
    endif()
    if(NOT test_TIMEOUT MATCHES "^[1-9][0-9]*$")
        message(FATAL_ERROR "intellect_add_test(${name}): TIMEOUT must be a positive number of seconds")
    endif()
    if(test_GPU_EXCLUSIVE)
        list(APPEND test_LABELS hardware)
        list(APPEND test_PROPERTIES RESOURCE_GROUPS gpu:2)
    elseif(test_GPU)
        list(APPEND test_LABELS hardware)
        list(APPEND test_PROPERTIES RESOURCE_GROUPS gpu:1)
    endif()
    list(REMOVE_DUPLICATES test_LABELS)
    set(suite_found FALSE)
    foreach(label IN LISTS test_LABELS)
        if(NOT label IN_LIST INTELLECT_TEST_LABELS)
            message(FATAL_ERROR "intellect_add_test(${name}): unknown label '${label}'; "
                "add it to INTELLECT_TEST_LABELS in tests/CMakeLists.txt")
        endif()
        if(label IN_LIST INTELLECT_TEST_SUITES)
            set(suite_found TRUE)
        endif()
    endforeach()
    if(NOT suite_found)
        message(FATAL_ERROR "intellect_add_test(${name}): LABELS need one of: ${INTELLECT_TEST_SUITES}")
    endif()
    if(NOT test_WORKING_DIRECTORY)
        set(test_WORKING_DIRECTORY "${PROJECT_BINARY_DIR}")
    endif()
    add_test(NAME "${name}" COMMAND ${test_COMMAND} WORKING_DIRECTORY "${test_WORKING_DIRECTORY}")
    set_tests_properties("${name}" PROPERTIES
        TIMEOUT "${test_TIMEOUT}" LABELS "${test_LABELS}" ${test_PROPERTIES})
endfunction()

# intellect_add_cuda_test(<name> <target> [COMPILE_ONLY | GPU_EXCLUSIVE] [ARGS <args>...]
#     <intellect_add_test options>)
# Runs <target> through tools/run_cuda_test.py, which puts the toolkit's DLLs
# on PATH and checks prerequisites first. Unless COMPILE_ONLY, the test is a GPU
# test (GPU_EXCLUSIVE passes through): it skips with 77 when the driver is
# missing, and with INTELLECT_REQUIRE_CUDA_TESTS fails instead (--require is
# passed to both, after ARGS so that an `intellect` run passes it to the program).
function(intellect_add_cuda_test name target)
    cmake_parse_arguments(PARSE_ARGV 2 cuda "COMPILE_ONLY;GPU_EXCLUSIVE" "TIMEOUT;WORKING_DIRECTORY;EXPECT_OUTPUT"
        "ARGS;LABELS;PROPERTIES")
    if(cuda_UNPARSED_ARGUMENTS)
        message(FATAL_ERROR "intellect_add_cuda_test(${name}): bad arguments '${cuda_UNPARSED_ARGUMENTS}'")
    endif()
    if(cuda_COMPILE_ONLY AND cuda_GPU_EXCLUSIVE)
        message(FATAL_ERROR "intellect_add_cuda_test(${name}): COMPILE_ONLY tests do not use the GPU, "
            "so GPU_EXCLUSIVE does not apply")
    endif()
    set(expect)
    if(DEFINED cuda_EXPECT_OUTPUT)
        set(expect EXPECT_OUTPUT "${cuda_EXPECT_OUTPUT}")
    endif()
    set(mode)
    set(required)
    set(gpu)
    if(NOT cuda_COMPILE_ONLY)
        set(gpu GPU)
        if(cuda_GPU_EXCLUSIVE)
            set(gpu GPU_EXCLUSIVE)
        endif()
        list(APPEND mode --hardware)
        list(APPEND cuda_PROPERTIES SKIP_RETURN_CODE 77)
        if(INTELLECT_REQUIRE_CUDA_TESTS)
            list(APPEND mode --require)
            list(APPEND required --require)
        endif()
    endif()
    set(directory)
    if(cuda_WORKING_DIRECTORY)
        set(directory WORKING_DIRECTORY "${cuda_WORKING_DIRECTORY}")
    endif()
    set(bin_dir "${INTELLECT_CUDA_RUNTIME_DIR}")
    if(NOT bin_dir)
        set(bin_dir "${CUDAToolkit_BIN_DIR}")
    endif()
    if(NOT bin_dir)
        set(bin_dir "${PROJECT_BINARY_DIR}")
    endif()
    intellect_test_work_dir(cache cuda-cache)
    intellect_add_test("${name}" ${gpu} TIMEOUT "${cuda_TIMEOUT}" LABELS ${cuda_LABELS} ${directory} ${expect}
        COMMAND Python3::Interpreter "${PROJECT_SOURCE_DIR}/tools/run_cuda_test.py"
            --bin-dir "${bin_dir}" --cache "${cache}"
            ${mode} -- "$<TARGET_FILE:${target}>" ${cuda_ARGS} ${required}
        PROPERTIES ${cuda_PROPERTIES})
endfunction()
