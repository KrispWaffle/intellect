// A/A of the search's timing: copies of one compiled kernel timed the way
// Bench times a batch (repeat until a sample lasts 2 ms, 3 rotated rounds,
// median). Per kernel and trial: a batch of the requested copy and 6 other
// copies; the fastest other copy is what the search would select. Reports
// how often it beats the requested copy by 2%, how often a fresh batch of the
// two confirms that, and the spread of the requested copy's own samples.
#include "intellect.hpp"
#include <algorithm>
#include <chrono>
#include <iostream>
using Clock = std::chrono::steady_clock;
double once(const Kernel &k, std::vector<float> &out) {
  auto s = Clock::now(); k.run_into(out);
  return std::chrono::duration<double, std::milli>(Clock::now() - s).count();
}
std::vector<std::vector<double>> batch(const std::vector<const Kernel *> &ks, std::vector<float> &out) {
  std::vector<size_t> reps;
  for (auto *k : ks) reps.push_back(std::clamp<size_t>(size_t(2.0 / std::max(once(*k, out), 1e-6)), 1, 10000));
  std::vector<std::vector<double>> samples(ks.size());
  for (int r = 0; r < 3; ++r)
    for (size_t p = 0; p < ks.size(); ++p) {
      size_t i = (p + r) % ks.size(); double t = 0;
      for (size_t j = 0; j < reps[i]; ++j) t += once(*ks[i], out);
      samples[i].push_back(t / reps[i]);
    }
  return samples;
}
double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[1]; }
int main() {
  nn::manual_seed(5);
  auto u = [](std::vector<int> s) { return nn::uniform(s, -1.f, 1.f); };
  std::vector<std::pair<std::string, std::shared_ptr<Tensor>>> cases = {
      {"matmul 16x32x32", matmul(u({16, 32}), u({32, 32}))},
      {"matmul 16x32x128", matmul(u({16, 32}), u({32, 128}))},
      {"sum rows 16x32", sum(u({16, 32}), {1})},
      {"exp 16x24", exp(u({16, 24}))},
      {"matmul 64x128x128", matmul(u({64, 128}), u({128, 128}))},
      {"matmul 256x256x256", matmul(u({256, 256}), u({256, 256}))}};
  std::cout << "case,ms,spread_pct,select_pct,confirm_pct,confirm_disjoint_pct\n";
  for (auto &[name, e] : cases) {
    std::vector<Kernel> ks;
    for (int i = 0; i < 7; ++i) ks.push_back(Kernel::compile(e));
    std::vector<float> out(ks[0].generated().bindings.back().numel);
    const int trials = 100;
    int select = 0, confirm = 0, disjoint = 0; double spread = 0, ms = 0;
    for (int t = 0; t < trials; ++t) {
      std::vector<const Kernel *> all; for (auto &k : ks) all.push_back(&k);
      auto s = batch(all, out);
      double req = median(s[0]); ms += req;
      spread += (*std::max_element(s[0].begin(), s[0].end()) / *std::min_element(s[0].begin(), s[0].end()) - 1) * 100;
      size_t best = 1; for (size_t i = 2; i < s.size(); ++i) if (median(s[i]) < median(s[best])) best = i;
      if (median(s[best]) > 0.98 * req) continue;
      ++select;
      auto c = batch({all[0], all[best]}, out);
      if (median(c[1]) <= 0.98 * median(c[0])) {
        ++confirm;
        if (*std::max_element(c[1].begin(), c[1].end()) < *std::min_element(c[0].begin(), c[0].end())) ++disjoint;
      }
    }
    std::cout << name << ',' << ms / trials << ',' << spread / trials << ',' << 100.0 * select / trials << ','
              << 100.0 * confirm / trials << ',' << 100.0 * disjoint / trials << std::endl;
  }
}
