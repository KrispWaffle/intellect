# Generates the emit_program example's C program, compiles it and runs it.
# Its stdout becomes this script's stdout for CTest to check.
file(MAKE_DIRECTORY "${WORK_DIR}")
set(source "${WORK_DIR}/program.c")
set(program "${WORK_DIR}/program")
if(CMAKE_HOST_WIN32)
    string(APPEND program ".exe")
endif()

execute_process(COMMAND "${GENERATOR}" "${source}" RESULT_VARIABLE result)
if(NOT result EQUAL 0)
    message(FATAL_ERROR "emit_program failed: ${result}")
endif()
execute_process(COMMAND "${CC}" -std=c11 "${source}" -o "${program}"
    RESULT_VARIABLE result)
if(NOT result EQUAL 0)
    message(FATAL_ERROR "compiling ${source} failed: ${result}")
endif()
execute_process(COMMAND "${program}" OUTPUT_VARIABLE output RESULT_VARIABLE result)
if(NOT result EQUAL 0)
    message(FATAL_ERROR "${program} failed: ${result}")
endif()
execute_process(COMMAND "${CMAKE_COMMAND}" -E echo_append "${output}")
