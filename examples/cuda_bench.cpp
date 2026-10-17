#include "intellect.hpp"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

struct Case {
  const char *name;
  std::shared_ptr<Tensor> output;
  std::vector<float> expected;
};

static std::vector<float> values(size_t n) {
  std::vector<float> result(n);
  for (size_t i = 0; i < n; ++i)
    result[i] = static_cast<float>(static_cast<int>(i % 17) - 8) / 8.0f;
  return result;
}

static Case elementwise(int n, const char *name) {
  auto a = values(n), b = values(n + 1);
  b.resize(n);
  auto x = std::make_shared<Tensor>(std::vector<int>{n}, a);
  auto y = std::make_shared<Tensor>(std::vector<int>{n}, b);
  std::vector<float> expected(n);
  for (int i = 0; i < n; ++i) {
    volatile float product = a[i] * b[i];
    expected[i] = product + a[i];
  }
  return {name, x * y + x, std::move(expected)};
}

static Case reduction() {
  constexpr int rows = 1024, columns = 1024;
  auto a = values(rows * columns);
  std::vector<float> expected(rows);
  for (int i = 0; i < rows; ++i) {
    float acc = 0;
    for (int j = 0; j < columns; ++j)
      acc = acc + a[i * columns + j];
    expected[i] = acc;
  }
  auto x = std::make_shared<Tensor>(std::vector<int>{rows, columns}, a);
  return {"row-sum-1024x1024", sum(x, std::vector<int>{1}), std::move(expected)};
}

static Case matrix() {
  constexpr int n = 128;
  auto a = values(n * n), b = values(n * n);
  std::vector<float> expected(n * n);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) {
      float acc = 0;
      for (int k = 0; k < n; ++k) {
        volatile float product = a[i * n + k] * b[k * n + j];
        acc = acc + product;
      }
      expected[i * n + j] = acc;
    }
  auto x = std::make_shared<Tensor>(std::vector<int>{n, n}, a);
  auto y = std::make_shared<Tensor>(std::vector<int>{n, n}, b);
  return {"matmul-128x128x128", matmul(x, y), std::move(expected)};
}

static void check(const std::vector<float> &actual,
                  const std::vector<float> &expected) {
  if (actual.size() != expected.size())
    throw std::runtime_error("incorrect output size");
  for (size_t i = 0; i < actual.size(); ++i)
    if (!(std::isnan(actual[i]) && std::isnan(expected[i])) &&
        std::bit_cast<std::uint32_t>(actual[i]) !=
            std::bit_cast<std::uint32_t>(expected[i]))
      throw std::runtime_error("bitwise mismatch at " + std::to_string(i));
}

static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

static void measure(const Case &c, const GeneratedKernel &generated, bool reuse,
                    int device) {
  CudaJitOptions options;
  options.device = device;
  options.reuse_device_buffers = reuse;
  auto kernel = CudaJitKernel::compile(generated, options);
  const double nvrtc = kernel.timings().nvrtc_ms;
  const double module = kernel.timings().module_load_ms;
  std::vector<float> output(c.expected.size());
  for (int i = 0; i < 3; ++i) {
    kernel.run_into(output);
    check(output, c.expected);
  }
  std::vector<double> allocation, upload, execution, download, wall;
  for (int i = 0; i < 15; ++i) {
    auto start = std::chrono::steady_clock::now();
    kernel.run_into(output);
    wall.push_back(std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count());
    auto t = kernel.timings();
    allocation.push_back(t.allocation_ms);
    upload.push_back(t.upload_ms);
    execution.push_back(t.execution_ms);
    download.push_back(t.download_ms);
    check(output, c.expected);
  }
  std::cout << c.name << ',' << (reuse ? "reuse" : "baseline") << ','
            << nvrtc << ',' << module << ',' << median(allocation) << ','
            << median(upload) << ',' << median(execution) << ','
            << median(download) << ',' << median(wall) << '\n';
}

int main(int argc, char **argv) {
  try {
    bool required = argc == 2 && std::string(argv[1]) == "--require";
    if (argc != 1 && !required) {
      std::cerr << "usage: cuda_bench [--require]\n";
      return 2;
    }
    auto available = CudaJitKernel::availability();
    if (!available.available) {
      std::cout << "CUDA unavailable: " << available.reason << '\n';
      return required ? 1 : 77;
    }
    std::vector<Case> cases;
    cases.push_back(elementwise(256, "elementwise-256"));
    cases.push_back(elementwise(1048576, "elementwise-1048576"));
    cases.push_back(reduction());
    cases.push_back(matrix());
    std::cout << "3 warmups, 15 samples; medians in ms; bitwise checked\n"
              << "case,mode,nvrtc,module_load,allocation,upload,gpu_execution,download,wall\n"
              << std::fixed << std::setprecision(6);
    for (const auto &c : cases) {
      auto generated = generate(c.output, {genType::CUDA});
      measure(c, generated, false, 0);
      measure(c, generated, true, 0);
    }
  } catch (const std::exception &e) {
    std::cerr << "cuda_bench: " << e.what() << '\n';
    return 1;
  }
}
