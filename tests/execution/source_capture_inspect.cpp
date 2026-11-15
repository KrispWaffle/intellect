#include "intellect.hpp"
#include <cstdlib>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <utility>

using TensorPtr = std::shared_ptr<Tensor>;

GeneratedKernel recorded(const TensorPtr &expression, const std::string &name) {
  GenerateOptions options;
  options.kernel_name = name;
  auto generated = generate(expression, options);
  generated.source.insert(generated.source.find('{') + 1,
                          "\nfputs(\"" + name + " call\\n\", stderr);\n");
  generated.source.insert(0, "#include <stdio.h>\n");
  return generated;
}

int main(int argc, char **argv) {
  auto input = tensor({2}, {1, 2});
  auto broken = generate(input + tensor(1.f));
  broken.source = "invalid C source";
  broken.cpu_stages.clear();
  bool compile_failed = false;
  try { JitKernel::compile(std::move(broken)); }
  catch (const std::runtime_error &) { compile_failed = true; }
  if (!compile_failed) throw std::runtime_error("invalid source compiled");
  auto first = JitKernel::compile(recorded(input * tensor(2.0f), "first"));
  auto unused = JitKernel::compile(recorded(input + tensor(1.0f), "unused"));
  auto generated = recorded(input * tensor(3.0f), "second");
  auto second = JitKernel::compile(generated);
  auto duplicate = JitKernel::compile(generated);
  bool rejected = false;
  try { first.run_into({}); }
  catch (const std::invalid_argument &) { rejected = true; }
  if (!rejected) throw std::runtime_error("invalid call succeeded");
  if (argc > 1 && std::string_view(argv[1]) == "fail-only") return 0;
  auto check = [](const JitKernel &kernel, const std::vector<float> &expected) {
    std::vector<float> output(2, std::numeric_limits<float>::quiet_NaN());
    kernel.run_into(output);
    if (output != expected) throw std::runtime_error("wrong kernel output");
  };
  check(second, {3, 6});
  check(first, {2, 4});
  std::vector<float> replacement{4, 5};
  for (const auto &binding : first.generated().bindings)
    if (binding.input == input) first.bind_input(binding.argument_index, replacement);
  check(first, {8, 10});
  auto moved = std::move(second);
  input->values()[0] = 5;
  input->values()[1] = 6;
  check(moved, {15, 18});
  check(duplicate, {15, 18});
  if (argc > 1 && std::string_view(argv[1]) == "thread") {
    std::optional<JitKernel> threaded;
    std::thread worker([&] {
      threaded.emplace(JitKernel::compile(recorded(input * tensor(4.f), "worker")));
    });
    worker.join();
    check(*threaded, {20, 24});
  }
  std::cout << "inspection program verified\n";
  if (argc > 1) {
    std::cout << argv[1] << '\n';
    if (std::string_view(argv[1]) == "fail") return 23;
    if (std::string_view(argv[1]) == "exit") std::exit(0);
  }
}
