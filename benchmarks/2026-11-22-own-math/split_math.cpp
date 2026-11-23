//   intellect split_math.cpp --compiler PATH --backend c|llvm --label NAME
#include "intellect.hpp"
#include "render/math_functions.hpp"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

GeneratedKernel forced(GeneratedKernel g, int p) {
  int changed = 0;
  for (auto &s : g.plan.stages)
    if (s.compute && s.compute->op == Op::REDUCE) {
      s.schedule = {};
      if (p) s.schedule = group_sum(s, p);
      ++changed;
    }
  if (changed != 1) throw std::runtime_error("expected exactly one reduction stage");
  if (g.backend == genType::C) {
    auto code = generate_c(g.plan, g.kernel_name);
    g.source = std::move(code.source);
    g.cpu_stages = std::move(code.stages);
  } else {
    g.source = generate_llvm(g.plan, g.kernel_name);
  }
  return g;
}

struct Function {
  const char *name;
  TensorPtr (*op)(const TensorPtr &);
  float (*intellect)(float), (*library)(float);
};

const Function functions[] = {
    {"exp", exp, intellect_math::Host::expf, [](float x) { return std::exp(x); }},
    {"tanh", tanh, intellect_math::Host::tanhf, [](float x) { return std::tanh(x); }},
    {"erf", erf, intellect_math::Host::erff, [](float x) { return std::erf(x); }},
    {"sin", sin, intellect_math::Host::sinf, [](float x) { return std::sin(x); }},
};

}

int main(int argc, char **argv) {
  try {
    std::string compiler, backend, label;
    for (int i = 1; i + 1 < argc; i += 2) {
      const std::string flag = argv[i], value = argv[i + 1];
      if (flag == "--compiler") compiler = value;
      else if (flag == "--backend") backend = value;
      else if (flag == "--label") label = value;
      else throw std::runtime_error("unknown flag " + flag);
    }
    if (compiler.empty() || label.empty() || (backend != "c" && backend != "llvm"))
      throw std::runtime_error("usage: see the header");
    set_cpu_threads(1);
    JitOptions jit;
    jit.compiler = compiler;
    jit.compile_cache_directory.clear();
    std::cout << "label,backend,function,rows,terms,partials,us\n";
    for (const auto &f : functions)
      for (int terms : {64, 1024, 4096}) {
        const int rows = (1 << 20) / terms;
        std::vector<float> x(static_cast<size_t>(rows) * terms);
        for (size_t i = 0; i < x.size(); i++) x[i] = -4.0f + 8.0f * static_cast<float>((i * 7919) % 65536) / 65536.0f;
        std::vector<float> sequential(rows);
        std::vector<double> magnitude(rows);
        for (int r = 0; r < rows; r++) {
          float s = 0;
          for (int k = 0; k < terms; k++) {
            const float in = x[static_cast<size_t>(r) * terms + k];
            const float v = backend == "llvm" ? f.library(in) : f.intellect(in);
            s += v;
            magnitude[r] += std::fabs(v);
          }
          sequential[r] = s;
        }
        GenerateOptions go;
        go.backend = backend == "llvm" ? Backend::LLVM : Backend::C;
        go.schedule = ScheduleMode::Baseline;
        const auto base = generate(sum(f.op(tensor({rows, terms}, x)), {1}), go);
        for (int p : {0, 8, 16, 32}) {
          auto kernel = JitKernel::compile(forced(base, p), jit);
          std::vector<float> out(rows, std::nanf(""));
          kernel.run_into(out);
          for (int r = 0; r < rows; r++) {
            const bool ok = p ? std::fabs(out[r] - sequential[r]) <= 2.0 * terms * 0x1p-24 * magnitude[r]
                              : std::bit_cast<std::uint32_t>(out[r]) == std::bit_cast<std::uint32_t>(sequential[r]);
            if (!ok)
              throw std::runtime_error(std::string(f.name) + " " + std::to_string(terms) + " terms, " +
                                       std::to_string(p) + " partials: row " + std::to_string(r) + " is " +
                                       std::to_string(out[r]) + ", sequentially " + std::to_string(sequential[r]));
          }
          std::vector<double> t;
          for (int i = 0; i < 16; i++) {
            const auto start = Clock::now();
            kernel.run_into(out);
            t.push_back(std::chrono::duration<double, std::micro>(Clock::now() - start).count());
          }
          t.erase(t.begin());
          std::nth_element(t.begin(), t.begin() + 7, t.end());
          std::cout << label << ',' << backend << ',' << f.name << ',' << rows << ',' << terms << ',' << p << ','
                    << t[7] << std::endl;
        }
      }
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "split_math: " << e.what() << '\n';
    return 1;
  }
}
