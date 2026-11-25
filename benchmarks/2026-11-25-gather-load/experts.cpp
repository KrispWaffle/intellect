// Times a mixture of experts' mat-vec, sum(W[ids] * x, {2}), where W is a
// table of quantized expert matrices and ids picks a few of them.
// usage: experts [--cpu|--cuda] [--format nvfp4|mxfp8|bf16|f32] [--experts N]
//                [--rows N] [--columns N] [--picked N] [--calls N] [--rounds N]
// Each round times --calls calls, every call with other ids, and the first
// call of the run is checked against sums the host adds in double.
#include "intellect.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <limits>
#include <random>

namespace
{
  using T = std::shared_ptr<Tensor>;

  std::vector<std::uint8_t> random_bytes(size_t count, std::mt19937 &rng, std::uint8_t mask, std::uint8_t set)
  {
    std::vector<std::uint8_t> bytes(count);
    for (auto &b : bytes)
      b = std::uint8_t((rng() & mask) | set);
    return bytes;
  }

  struct Experts
  {
    T values, scales;
    int group = 0;
  };

  // Codes whose scales stay near 1, so the sums neither overflow nor vanish.
  Experts make(const std::string &format, int experts, int rows, int columns, std::mt19937 &rng)
  {
    const std::vector<int> shape{experts, rows, columns};
    const size_t count = size_t(experts) * rows * columns;
    if (format == "nvfp4")
      return {packed(shape, StorageType::E2M1, random_bytes(count / 2, rng, 0xff, 0)),
              packed({experts, rows, columns / 16}, StorageType::E4M3, random_bytes(count / 16, rng, 0x07, 0x30)), 16};
    if (format == "mxfp8")
      return {packed(shape, StorageType::E4M3, random_bytes(count, rng, 0x87, 0x30)),
              packed({experts, rows, columns / 32}, StorageType::E8M0, random_bytes(count / 32, rng, 0x03, 0x7c)), 32};
    std::uniform_real_distribution<float> uniform(-1, 1);
    std::vector<float> floats(count);
    for (auto &f : floats)
      f = uniform(rng);
    if (format == "f32")
      return {tensor(shape, std::move(floats)), nullptr, 0};
    if (format != "bf16")
      throw std::runtime_error("--format is nvfp4, mxfp8, bf16 or f32");
    std::vector<std::uint16_t> halves(count);
    for (size_t i = 0; i < count; ++i)
      halves[i] = std::uint16_t(std::bit_cast<std::uint32_t>(floats[i]) >> 16);
    return {tensor(shape, StorageType::BF16, std::move(halves)), nullptr, 0};
  }
}

int main(int argc, char **argv)
{
  try
  {
    const char *usage = "usage: experts [--cpu|--cuda] [--format nvfp4|mxfp8|bf16|f32] [--experts N] [--rows N] "
                        "[--columns N] [--picked N] [--calls N] [--rounds N]";
    Device device = Device::cpu();
    std::string format = "nvfp4";
    int experts = 128, rows = 2304, columns = 2304, picked = 8, calls = 20, rounds = 5;
    for (int i = 1; i < argc; ++i)
    {
      const std::string arg = argv[i];
      auto number = [&](int &value)
      {
        if (i + 1 >= argc)
          throw std::runtime_error(usage);
        value = std::stoi(argv[++i]);
      };
      if (arg == "--cpu")
        device = Device::cpu();
      else if (arg == "--cuda")
        device = Device::cuda();
      else if (arg == "--format" && i + 1 < argc)
        format = argv[++i];
      else if (arg == "--experts")
        number(experts);
      else if (arg == "--rows")
        number(rows);
      else if (arg == "--columns")
        number(columns);
      else if (arg == "--picked")
        number(picked);
      else if (arg == "--calls")
        number(calls);
      else if (arg == "--rounds")
        number(rounds);
      else
        throw std::runtime_error(usage);
    }
    if (experts < 1 || rows < 1 || columns < 32 || columns % 32 || picked < 1 || calls < 1 || rounds < 1)
      throw std::runtime_error(usage);

    std::mt19937 rng(20261125);
    const Experts table = make(format, experts, rows, columns, rng);
    std::vector<float> x_values(columns);
    std::uniform_real_distribution<float> uniform(-1, 1);
    for (auto &v : x_values)
      v = uniform(rng);

    FunctionOptions options = CompileOptions{device};
    options.resident = true;
    auto step = jit(
        [&](const TensorList &in)
        {
          auto w = gather(table.values, in[0]);
          if (table.scales)
            w = nn::dequantize(w, gather(table.scales, in[0]), nullptr, table.group);
          return TensorList{sum(w * in[1], {2})};
        },
        options);
    step.compile({{picked}, {columns}});

    const auto x = tensor({columns}, x_values);
    const auto out = zeros({picked, rows});
    auto ids_of = [&](int call)
    {
      std::vector<float> ids(picked);
      for (int p = 0; p < picked; ++p)
        ids[p] = float((call * 37 + p * 11) % experts);
      return ids;
    };

    // The first call against the host: every output must be written and
    // within the rounding of a float32 sum of its terms.
    {
      const auto ids = ids_of(0);
      std::fill(out->values().begin(), out->values().end(), std::numeric_limits<float>::quiet_NaN());
      step.call_into({tensor({picked}, ids), x}, {out});
      const auto w = widen(table.values);
      const auto s = table.scales ? widen(table.scales) : nullptr;
      const auto wv = std::as_const(*w).values();
      const auto got = std::as_const(*out).values();
      size_t checked = 0;
      for (int p = 0; p < picked; ++p)
        for (int r = 0; r < rows; ++r, ++checked)
        {
          const size_t row = (size_t(ids[p]) * rows + r) * columns;
          double sum = 0, magnitude = 0;
          for (int c = 0; c < columns; ++c)
          {
            double term = double(wv[row + c]) * x_values[c];
            if (s)
              term *= std::as_const(*s).values()[row / table.group + c / table.group];
            sum += term, magnitude += std::fabs(term);
          }
          const float value = got[size_t(p) * rows + r];
          if (!(std::fabs(value - sum) <= 4 * columns * 0x1p-24 * magnitude + 1e-30))
            throw std::runtime_error("expert " + std::to_string(p) + " row " + std::to_string(r) + " is " +
                                     std::to_string(value) + ", the host adds " + std::to_string(sum));
        }
      if (checked != size_t(picked) * rows)
        throw std::runtime_error("checked fewer outputs than the call writes");
    }

    std::vector<double> ms;
    for (int round = 0; round < rounds; ++round)
    {
      const auto start = std::chrono::steady_clock::now();
      for (int call = 0; call < calls; ++call)
        step.call_into({tensor({picked}, ids_of(round * calls + call + 1)), x}, {out});
      const float last = std::as_const(*out).values().back();
      if (!std::isfinite(last))
        throw std::runtime_error("a timed call left an output that is not finite");
      ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / calls);
    }
    std::sort(ms.begin(), ms.end());
    std::printf("%s %s [%d of %d, %d, %d]: %.3f ms per call, median of %d rounds of %d (%.3f to %.3f)\n",
                device == Device::cpu() ? "cpu" : "cuda", format.c_str(), picked, experts, rows, columns,
                ms[ms.size() / 2], rounds, calls, ms.front(), ms.back());
    return 0;
  }
  catch (const std::exception &e)
  {
    std::cerr << "experts: " << e.what() << '\n';
    return 1;
  }
}
