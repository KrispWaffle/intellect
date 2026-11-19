#ifndef WHERE_SELECT_NERVE_POISONED_HPP
#define WHERE_SELECT_NERVE_POISONED_HPP

#include "intellect.hpp"
#include "../../tests/support/poison.hpp"
#include <span>
#include <string>
#include <vector>

// A host span's poison never reaches Nerve's device output, so each run goes
// through device buffers whose output is uploaded holding that run's poison.
inline std::vector<float> nerve_poisoned(const NerveKernel &kernel, const std::string &what) {
  const NerveContext context = kernel.context();
  const auto &bindings = kernel.generated().bindings;
  std::vector<NerveDeviceBuffer> buffers;
  buffers.reserve(bindings.size());
  std::vector<NerveDeviceInput> inputs;
  for (const auto &b : bindings)
    if (b.role == BufferRole::Input) {
      buffers.push_back(context.allocate(b.shape));
      buffers.back().upload(b.input->values());
      inputs.push_back({b.argument_index, &buffers.back()});
    }
  NerveDeviceBuffer output = context.allocate(bindings.back().shape);
  return poisoned(bindings.back().numel, what, [&](std::span<float> out) {
    output.upload(out);
    kernel.run_device(inputs, output);
    output.download(out);
  });
}

#endif
