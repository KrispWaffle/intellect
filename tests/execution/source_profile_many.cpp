#include "intellect.hpp"
#include <iostream>
#include <limits>
#include <stdexcept>

int main() {
  auto generated = generate(tensor({1}, {1}) + tensor(1.f));
  // Counts calls of the kernel's one stage function, which ends at the first
  // top-level brace and, with one output, runs once per execution.
  generated.source.insert(generated.source.find("\n}\n") + 1,
      "static unsigned calls = 0; output[0] = (float)++calls;\n");
  auto kernel = JitKernel::compile(std::move(generated));
  std::vector<float> output(1);
  for (unsigned call = 1; call <= 250007; ++call) {
    output[0] = std::numeric_limits<float>::quiet_NaN();
    kernel.run_into(output);
    if (output[0] != static_cast<float>(call))
      throw std::runtime_error("profile repeated or skipped an execution");
  }
  std::cout << "250007 executions verified\n";
}
