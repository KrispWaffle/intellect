#include "intellect.hpp"
#include <cmath>
#include <exception>
#include <iostream>
#include <limits>

int main(int argc, char **) {
  const float expected = argc > 1 ? std::numeric_limits<float>::quiet_NaN() : 7;
  auto generated = generate(tensor({1}, {expected}));
  if (argc < 3)
    generated.source.insert(generated.source.find('{') + 1,
                            "\nstatic int calls = 0; if (calls++) return;\n");
  auto kernel = JitKernel::compile(generated);
  std::vector<float> output(1, std::isnan(expected) ? 0 : std::numeric_limits<float>::quiet_NaN());
  try { kernel.run_into(output); }
  catch (const std::exception &) { return 0; }
  if (std::isnan(expected) ? !std::isnan(output[0]) : output[0] != expected) return 1;
  std::cout << "first write verified\n";
}
