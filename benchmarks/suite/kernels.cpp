#include "bench.hpp"
#include <array>

namespace {
using TensorPtr = std::shared_ptr<Tensor>;

HostTensor host(const TensorPtr &t) {
  const auto values = t->values();
  return {t->shape, {values.begin(), values.end()}};
}

double matmul_1024(bench::Run &run) {
  auto operands = [](int n) { return std::array{nn::uniform({n, n}, -1, 1), nn::uniform({n, n}, -1, 1)}; };
  {
    const auto [a, b] = operands(64);
    const auto kernel = Kernel::compile(matmul(a, b), run.device());
    run.check("matmul-64", [&](std::span<float> out) { kernel.run_into(out); }, host_matmul(host(a), host(b)).values,
              1e-4f);
  }
  constexpr int n = 1024;
  const auto [a, b] = operands(n);
  const auto kernel = Kernel::compile(matmul(a, b), run.device());
  return 2.0 * n * n * n / run.kernel_seconds(kernel) / 1e9;
}

// GB/s of input read. The 256 MB input is larger than any desktop last-level
// cache, so every machine measures memory, not cache, bandwidth.
double sum_8192(bench::Run &run) {
  {
    constexpr int rows = 64, cols = 128;
    const auto x = nn::uniform({rows, cols}, -1, 1);
    std::vector<float> want(rows);
    for (int i = 0; i < rows; ++i) {
      double total = 0;
      for (int j = 0; j < cols; ++j) total += x->values()[size_t(i) * cols + j];
      want[i] = float(total);
    }
    const auto kernel = Kernel::compile(sum(x, {1}), run.device());
    run.check("sum-64x128", [&](std::span<float> out) { kernel.run_into(out); }, want, 1e-4f);
  }
  constexpr int n = 8192;
  const auto kernel = Kernel::compile(sum(nn::uniform({n, n}, -1, 1), {1}), run.device());
  return double(n) * n * sizeof(float) / run.kernel_seconds(kernel) / 1e9;
}

TensorPtr attention(const TensorPtr &q, const TensorPtr &k, const TensorPtr &v, int heads) {
  const int n = q->shape[0], d = n / heads;
  auto split = [&](const TensorPtr &t) { return permute(reshape(t, {n, heads, d}), {1, 0, 2}); };
  auto mask = where(less(reshape(arange(n), {n, 1}), arange(n)), tensor(-1e9f), tensor(0.0f));
  auto scores = matmul(split(q), transpose(split(k))) / tensor(std::sqrt(float(d))) + mask;
  return reshape(permute(matmul(nn::softmax(scores), split(v)), {1, 0, 2}), {n, n});
}

std::vector<float> host_attention(const TensorPtr &q, const TensorPtr &k, const TensorPtr &v, int heads) {
  const int n = q->shape[0], d = n / heads;
  const auto Q = q->values(), K = k->values(), V = v->values();
  std::vector<float> out(size_t(n) * n);
  for (int h = 0; h < heads; ++h)
    for (int i = 0; i < n; ++i) {
      std::vector<double> w(i + 1, 0.0);
      double top = -INFINITY, total = 0;
      for (int j = 0; j <= i; ++j) {
        for (int c = h * d; c < (h + 1) * d; ++c) w[j] += double(Q[i * n + c]) * K[j * n + c];
        top = std::max(top, w[j] /= std::sqrt(double(d)));
      }
      for (double &x : w) total += x = std::exp(x - top);
      for (int c = h * d; c < (h + 1) * d; ++c) {
        double value = 0;
        for (int j = 0; j <= i; ++j) value += w[j] / total * V[j * n + c];
        out[i * n + c] = float(value);
      }
    }
  return out;
}

double attention_1024(bench::Run &run) {
  auto qkv = [](int n) {
    return std::array{nn::uniform({n, n}, -0.5, 0.5), nn::uniform({n, n}, -0.5, 0.5), nn::uniform({n, n}, -0.5, 0.5)};
  };
  {
    const auto [q, k, v] = qkv(32);
    const auto kernel = Kernel::compile(attention(q, k, v, 2), run.device());
    run.check("attention-32x2", [&](std::span<float> out) { kernel.run_into(out); }, host_attention(q, k, v, 2),
              2e-4f);
  }
  constexpr int n = 1024;
  const auto [q, k, v] = qkv(n);
  const auto kernel = Kernel::compile(attention(q, k, v, 8), run.device());
  return 1e3 * run.kernel_seconds(kernel);
}

constexpr bench::Workload workloads[]{
    {"matmul-1024", "GFLOP/s", bench::Better::higher, matmul_1024},
    {"sum-8192x8192-axis1", "GB/s", bench::Better::higher, sum_8192},
    {"attention-1024x8", "ms", bench::Better::lower, attention_1024},
};
}

int main(int argc, char **argv) { return bench::main("kernels", workloads, argc, argv); }
