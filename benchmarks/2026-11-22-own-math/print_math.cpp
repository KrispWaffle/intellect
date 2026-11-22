//   intellect print_math.cpp > intellect_math.h
#include "intellect.hpp"
#include "render/math.hpp"
#include <iostream>

int main() {
  std::cout << c_math_source({Op::EXP, Op::LOG, Op::TANH, Op::ERF, Op::POW, Op::SIN, Op::COS});
  return 0;
}
