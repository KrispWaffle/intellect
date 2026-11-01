#include "intellect.hpp"
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>

int main() {
  auto input = tensor({1}, {3});
  auto generated = generate(input * tensor(2.0f));
  generated.source.insert(generated.source.find('{') + 1,
                          "\nfputs(\"native-call\\n\", stderr);\n");
  generated.source.insert(0, "#include <stdio.h>\n");
  std::optional<JitKernel> slot;
  for (int index = 0; index < 3; ++index) {
    slot.emplace(JitKernel::compile(generated));
    bool rejected = false;
    try { slot->run_into({}); }
    catch (const std::invalid_argument &) { rejected = true; }
    if (!rejected) throw std::runtime_error("invalid first call succeeded");
    std::vector<float> output(1, std::numeric_limits<float>::quiet_NaN());
    slot->run_into(output);
    if (output[0] != 6) throw std::runtime_error("first output");
    std::vector<float> replacement{5};
    for (const auto &binding : slot->generated().bindings)
      if (binding.input == input) slot->bind_input(binding.argument_index, replacement);
    output[0] = std::numeric_limits<float>::quiet_NaN();
    slot->run_into(output);
    if (output[0] != 10) throw std::runtime_error("rebound output");
    if (index == 0) {
      auto moved = std::move(*slot);
      slot.reset();
      replacement[0] = 7;
      output[0] = std::numeric_limits<float>::quiet_NaN();
      moved.run_into(output);
      if (output[0] != 14) throw std::runtime_error("moved output");
    }
    slot.reset();
  }
  auto unused = JitKernel::compile(generated);
  std::cout << "capture lifecycle ok\n";
}
