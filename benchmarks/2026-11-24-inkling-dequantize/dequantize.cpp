#include "intellect.hpp"
#include <bit>
#include <cstdio>
#include <iostream>
#include <optional>

namespace {
struct Difference {
  size_t index;
  std::uint32_t got, want;
};

// Runs result on device and counts the values whose bits differ from
// reference's, apart from the accepted difference, which it reports.
size_t compare(const std::string &name, const TensorPtr &result, const TensorPtr &reference, const Device &device,
               std::optional<Difference> accepted = std::nullopt) {
  const auto got = Kernel::compile(result, device).run();
  const auto want = reference->values();
  if (got.size() != want.size())
    throw std::runtime_error(name + ": " + std::to_string(got.size()) + " values, reference has " +
                             std::to_string(want.size()));
  size_t differ = 0;
  std::string notes;
  for (size_t i = 0; i < got.size(); ++i) {
    const auto g = std::bit_cast<std::uint32_t>(got[i]), w = std::bit_cast<std::uint32_t>(want[i]);
    if (g == w)
      continue;
    char note[96];
    std::snprintf(note, sizeof note, "; at %zu 0x%08x where the reference has 0x%08x", i, g, w);
    if (accepted && accepted->index == i && accepted->got == g && accepted->want == w) {
      notes += note + std::string(", as expected");
      continue;
    }
    if (++differ <= 5)
      notes += note;
  }
  std::printf("%s %s: %zu values, %zu differ%s\n", name.c_str(), shape_to_str(result->shape).c_str(), got.size(), differ,
              notes.c_str());
  return differ;
}
} // namespace

int main(int argc, char **argv) {
  try {
    const char *usage = "usage: dequantize DIR --cpu|--cuda|--nerve|--webgpu";
    if (argc != 3)
      throw std::runtime_error(usage);
    const std::filesystem::path dir = argv[1];
    const std::string flag = argv[2];
    Device device = Device::cpu();
    if (flag == "--cuda")
      device = Device::cuda();
    else if (flag == "--nerve")
      device = Device::nerve();
    else if (flag == "--webgpu") {
      device = Device::webgpu();
      const auto adapter = webgpu_adapters().at(0);
      std::printf("WebGPU adapter: %s (%s, %s)\n", adapter.name.c_str(), adapter.backend.c_str(), adapter.type.c_str());
    }
    else if (flag != "--cpu")
      throw std::runtime_error(usage);

    // The file does not say which U8 tensors hold e2m1 codes and which e8m0
    // scales; in Inkling, NVFP4's codes are the U8 weights and MXFP8's scales
    // the U8 weight scales.
    const auto expert = nn::load(dir / "expert.safetensors", nn::HalfFloats::Keep, nn::Float32s::Keep,
                                 [](const std::string &name) {
                                   if (name.ends_with("_weight"))
                                     return StorageType::E2M1;
                                   if (name.ends_with("_weight_scale"))
                                     return StorageType::E8M0;
                                   return StorageType::F32;
                                 });
    const auto codes = nn::load(dir / "codes.safetensors", nn::HalfFloats::Keep, nn::Float32s::Keep,
                                [](const std::string &name) {
                                  return name == "e2m1" ? StorageType::E2M1 : StorageType::E8M0;
                                });
    const auto reference = nn::load(dir / "reference.safetensors");
    size_t kept = 0, widened = 0;
    for (const auto &[name, t] : expert) {
      std::printf("%s: %s %s, %zu bytes\n", name.c_str(), storage_name(t->storage_type()), shape_to_str(t->shape).c_str(),
                  t->bytes().size());
      kept += t->bytes().size();
      widened += static_cast<size_t>(t->numel()) * 4;
    }
    std::printf("loaded %zu bytes, %zu as float32\n", kept, widened);

    size_t differ = 0;
    for (const auto &[name, weight] : expert) {
      if (!name.ends_with("_weight"))
        continue;
      const auto &scale = expert.at(name + "_scale");
      const auto amax = expert.find(name + "_amax");
      // NVFP4: e2m1 codes times one e4m3 scale per 16, times the expert's
      // amax / denominator. MXFP8: e4m3 values times one e8m0 scale per 32.
      const auto result =
          amax == expert.end()
              ? nn::dequantize(weight, scale, nullptr, 32)
              : nn::dequantize(weight, scale, nullptr, 16) *
                    reshape(amax->second / expert.at(name + "_outer_scale_denominator"),
                            {static_cast<int>(amax->second->numel()), 1, 1});
      differ += compare(name, result, reference.at(name), device);
    }
    for (const auto &[name, code] : codes)
      differ += compare("codes." + name, code, reference.at("codes." + name), device,
                        name == "e8m0" ? std::optional<Difference>{{255, 0x7FC00000u, 0x7F800001u}} : std::nullopt);
    std::printf("%s: %zu values differ\n", flag.c_str() + 2, differ);
    return differ == 0 ? 0 : 1;
  } catch (const std::exception &e) {
    std::cerr << "dequantize: " << e.what() << '\n';
    return 1;
  }
}
