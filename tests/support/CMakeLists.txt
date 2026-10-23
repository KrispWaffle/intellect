# Shared by the C++ test programs (#include "support/..."):
#   check.hpp           fail-fast check()/rejects() and the `checks` counter
#   reference.hpp       host reference implementations
#   numeric_cases.*     the numeric corpus, also used by benchmark examples
#   schedule_cases.hpp  the schedule corpus and plan helpers
# The sleeper stands in for a compiler that never exits.
intellect_add_test_program(intellect_jit_sleeper STANDALONE SOURCES sleeper.cpp)
