#ifndef INTELLECT_TESTS_POISON_HPP
#define INTELLECT_TESTS_POISON_HPP

#include <bit>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

inline constexpr uint32_t first_poison = 0x7fc0deadu, second_poison = 0xdeadbeefu;

template <class RunInto>
std::vector<float> poisoned(size_t numel, const std::string &what, RunInto run_into,
                            const std::vector<bool> &may_keep = {}) {
  std::vector<float> first(numel, std::bit_cast<float>(first_poison));
  std::vector<float> second(numel, std::bit_cast<float>(second_poison));
  run_into(std::span<float>(first));
  run_into(std::span<float>(second));
  for (size_t i = 0; i < numel; ++i)
    if (std::bit_cast<uint32_t>(first[i]) != std::bit_cast<uint32_t>(second[i]) &&
        !(i < may_keep.size() && may_keep[i] && std::bit_cast<uint32_t>(first[i]) == first_poison &&
          std::bit_cast<uint32_t>(second[i]) == second_poison))
      throw std::runtime_error(what + ": output " + std::to_string(i) + " not written");
  return first;
}

template <class Kernel>
std::vector<float> run_poisoned(const Kernel &kernel, const std::string &what, const std::vector<bool> &may_keep = {}) {
  return poisoned(kernel.generated().bindings.back().numel, what,
                  [&](std::span<float> out) { kernel.run_into(out); }, may_keep);
}

#endif
