//   intellect exhaustive.cpp exp|log|tanh|erf|sin|cos c [BEGIN END]
#include "intellect.hpp"
#include "render/math_functions.hpp"
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

namespace {

double ulps(float got, double ref) {
  if (std::isnan(ref)) return std::isnan(got) ? 0 : INFINITY;
  if (std::fabs(ref) > std::numeric_limits<float>::max())
    return (std::isinf(got) || std::fabs(got) == std::numeric_limits<float>::max()) &&
                   std::signbit(got) == std::signbit(ref)
               ? 0
               : INFINITY;
  if (std::isnan(got) || std::isinf(got)) return INFINITY;
  const int e = ref == 0 ? -126 : std::max(std::ilogb(ref), -126);
  return std::fabs(static_cast<double>(got) - ref) / std::ldexp(1.0, e - 23);
}

struct Function {
  const char *name;
  TensorPtr (*op)(const TensorPtr &);
  double (*reference)(double);
  float (*library)(float);
  float (*intellect)(float);
};

const Function functions[] = {
    {"exp", exp, [](double x) { return std::exp(x); }, [](float x) { return std::exp(x); }, intellect_math::Host::expf},
    {"log", log, [](double x) { return std::log(x); }, [](float x) { return std::log(x); }, intellect_math::Host::logf},
    {"tanh", tanh, [](double x) { return std::tanh(x); }, [](float x) { return std::tanh(x); }, intellect_math::Host::tanhf},
    {"erf", erf, [](double x) { return std::erf(x); }, [](float x) { return std::erf(x); }, intellect_math::Host::erff},
    {"sin", sin, [](double x) { return std::sin(x); }, [](float x) { return std::sin(x); }, intellect_math::Host::sinf},
    {"cos", cos, [](double x) { return std::cos(x); }, [](float x) { return std::cos(x); }, intellect_math::Host::cosf},
};

}

int main(int argc, char **argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: exhaustive.cpp exp|log|tanh|erf|sin|cos c|llvm [BEGIN END]\n");
    return 2;
  }
  const std::string name = argv[1], backend = argv[2];
  const std::uint64_t begin = argc > 3 ? std::strtoull(argv[3], nullptr, 0) : 0;
  const std::uint64_t end = argc > 4 ? std::strtoull(argv[4], nullptr, 0) : 1ull << 32;
  const Function *f = nullptr;
  for (const auto &candidate : functions)
    if (name == candidate.name) f = &candidate;
  if (!f || backend != "c") return 2;
  set_cpu_threads(4);
  constexpr int chunk = 1 << 22;
  std::vector<float> in(chunk), out(chunk);
  auto kernel = JitKernel::compile(f->op(tensor({chunk}, in)),
                                   {Backend::C, "exhaustive"});
  double worst = 0, library_worst = 0;
  std::uint32_t worst_at = 0, library_worst_at = 0;
  std::uint64_t not_intellect = 0, differs_from_library = 0;
  for (std::uint64_t at = begin; at < end; at += chunk) {
    const std::uint64_t n = std::min<std::uint64_t>(chunk, end - at);
    for (std::uint64_t i = 0; i < chunk; i++)
      in[i] = std::bit_cast<float>(static_cast<std::uint32_t>(at + (i < n ? i : 0)));
    kernel.bind_input(0, in);
    kernel.run_into(out);
    for (std::uint64_t i = 0; i < n; i++) {
      const float x = in[i], library = f->library(x), intellect = f->intellect(x);
      const double ref = f->reference(x), e = ulps(out[i], ref), el = ulps(library, ref);
      if (e > worst) worst = e, worst_at = std::bit_cast<std::uint32_t>(x);
      if (el > library_worst) library_worst = el, library_worst_at = std::bit_cast<std::uint32_t>(x);
      const bool both_nan = std::isnan(out[i]) && std::isnan(intellect);
      not_intellect += !both_nan && std::bit_cast<std::uint32_t>(out[i]) != std::bit_cast<std::uint32_t>(intellect);
      differs_from_library += !(std::isnan(out[i]) && std::isnan(library)) &&
                              std::bit_cast<std::uint32_t>(out[i]) != std::bit_cast<std::uint32_t>(library);
    }
  }
  std::printf("%s %s [0x%09llx, 0x%09llx): worst %.4f ulp at 0x%08x, C library worst %.4f ulp at 0x%08x, "
              "%llu differ from the C library, %llu differ from the host template\n",
              f->name, backend.c_str(), static_cast<unsigned long long>(begin), static_cast<unsigned long long>(end),
              worst, worst_at, library_worst, library_worst_at, static_cast<unsigned long long>(differs_from_library),
              static_cast<unsigned long long>(not_intellect));
  return not_intellect ? 1 : 0;
}
