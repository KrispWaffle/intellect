#ifndef RENDER_MATH_HPP
#define RENDER_MATH_HPP

#include "compiler/graph.hpp"
#include <string>
#include <vector>

const char *math_function_name(Op op);

std::string c_math_source(const std::vector<Op> &ops);

bool defined_by_generated_c(const std::string &name);

#endif
