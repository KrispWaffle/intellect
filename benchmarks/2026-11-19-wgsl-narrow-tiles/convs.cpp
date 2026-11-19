#include "intellect.hpp"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <random>

namespace
{
  std::uint16_t round_bits(float value, StorageType type)
  {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    if (type == StorageType::BF16)
      return std::uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
    const std::uint32_t sign = (bits >> 16) & 0x8000u, magnitude = bits & 0x7fffffffu;
    if (magnitude < 0x38800000u)
      return std::uint16_t(sign | std::uint32_t(std::nearbyint(std::bit_cast<float>(magnitude) * 0x1p24f)));
    const std::uint32_t rebased = magnitude - (112u << 23);
    return std::uint16_t(sign | ((rebased + 0x0fffu + ((rebased >> 13) & 1u)) >> 13));
  }

  std::shared_ptr<Tensor> weights(std::vector<int> shape, StorageType type, std::mt19937 &random, float scale)
  {
    std::normal_distribution<float> normal(0.0f, scale);
    std::vector<float> values(size_t(checked_numel(shape)));
    for (float &v : values)
      v = normal(random);
    if (type == StorageType::F32)
      return tensor(std::move(shape), std::move(values));
    std::vector<std::uint16_t> bits(values.size());
    std::transform(values.begin(), values.end(), bits.begin(), [&](float v) { return round_bits(v, type); });
    return tensor(std::move(shape), type, std::move(bits));
  }
}

int main(int argc, char **argv)
{
  try
  {
    if (argc < 4)
      throw std::runtime_error("usage: convs f32|f16|bf16 CHANNELS SIDE [ROUNDS]");
    const std::string kind = argv[1];
    const int channels = std::stoi(argv[2]), side = std::stoi(argv[3]), rounds = argc > 4 ? std::stoi(argv[4]) : 15;
    const StorageType type = kind == "f16" ? StorageType::F16 : kind == "bf16" ? StorageType::BF16 : StorageType::F32;
    std::mt19937 random(1);
    auto y = weights({2, channels, side, side}, StorageType::F32, random, 1.0f);
    for (int layer = 0; layer < 8; ++layer)
      y = nn::conv2d(y, weights({channels, channels, 3, 3}, type, random, 0.02f),
                     weights({channels}, type, random, 0.02f), 1, 1);
    auto kernel = Kernel::compile(y, Device::webgpu());
    auto out = kernel.run();
    std::vector<double> ms;
    for (int r = 0; r < rounds; ++r)
    {
      const auto start = std::chrono::steady_clock::now();
      kernel.run_into(out);
      ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    }
    std::sort(ms.begin(), ms.end());
    std::uint64_t hash = 0xcbf29ce484222325ull;
    for (float v : out)
      hash = (hash ^ std::bit_cast<std::uint32_t>(v)) * 0x100000001b3ull;
    std::printf("%s %d channels %dx%d: median %.3f ms, fastest %.3f ms, %d rounds, hash %016llx\n", kind.c_str(),
                channels, side, side, ms[ms.size() / 2], ms.front(), rounds, (unsigned long long)hash);
    return 0;
  }
  catch (const std::exception &e)
  {
    std::cerr << "convs: " << e.what() << '\n';
    return 1;
  }
}
