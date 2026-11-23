// First run of a kernel over 16 inputs of 64 MB (1 GiB); prints VmHWM before
// and after it, and how long it took.
#include "intellect.hpp"
#include <chrono>
#include <cstdio>
#include <fstream>
#include <string>
static long hwm_mb() {
  std::ifstream f("/proc/self/status");
  for (std::string line; std::getline(f, line);)
    if (line.rfind("VmHWM:", 0) == 0) return std::stol(line.substr(6)) / 1024;
  return -1;
}
int main() {
  std::vector<std::shared_ptr<Tensor>> parts;
  for (int i = 0; i < 16; ++i) parts.push_back(full({16 << 20}, float(i)));
  auto total = parts[0];
  for (int i = 1; i < 16; ++i) total = total + parts[i];
  const auto kernel = Kernel::compile(sum(total), Device::webgpu());
  const long before = hwm_mb();
  const auto start = std::chrono::steady_clock::now();
  const auto out = kernel.run();
  const double first = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  std::printf("before=%ldMB after=%ldMB first=%.1fms out=%g\n", before, hwm_mb(), first, out[0]);
}
