# Writes INPUT as a C++ byte array named NAME into the header OUTPUT.
# Usage: cmake -DINPUT=file -DOUTPUT=header.hpp -DNAME=symbol -P EmbedFile.cmake
# A byte array rather than a string literal, because MSVC limits literal size.
foreach(variable INPUT OUTPUT NAME)
    if(NOT DEFINED ${variable})
        message(FATAL_ERROR "EmbedFile.cmake needs -D${variable}=...")
    endif()
endforeach()

file(READ "${INPUT}" content HEX)
string(LENGTH "${content}" hex_length)
if(hex_length EQUAL 0)
    message(FATAL_ERROR "${INPUT} is empty")
endif()
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," bytes "${content}")
string(REGEX REPLACE "((0x[0-9a-f][0-9a-f],){24})" "\\1\n" bytes "${bytes}")
cmake_path(GET INPUT FILENAME input_name)

set(header "// Generated from ${input_name} by cmake/EmbedFile.cmake; do not edit.\n")
string(APPEND header "#pragma once\n\nstatic const unsigned char ${NAME}[] = {\n${bytes}\n};\n")
# Only touch OUTPUT when it changes, so dependents do not rebuild needlessly.
file(WRITE "${OUTPUT}.tmp" "${header}")
file(COPY_FILE "${OUTPUT}.tmp" "${OUTPUT}" ONLY_IF_DIFFERENT)
file(REMOVE "${OUTPUT}.tmp")
