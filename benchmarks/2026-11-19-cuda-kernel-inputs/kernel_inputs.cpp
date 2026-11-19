// What a CUDA run pays to keep its inputs current (#159), in three cases:
//
// kernel: a Kernel::compile kernel over --layers float32 weights of
// --width x --width (16 x 4096 x 4096 is 1 GiB), run like a decode step: each
// run writes its [1, width] input through values() and reads every weight.
// span: the same kernel with layer 0's weight bound as a borrowed span, which
// has no version, so every run uploads it.
// call: a jit() function called with the same [--rows, width] input on every
// call, and the same function with that tensor captured instead of passed.
// memcmp compares that many bytes with a heap copy, standing in for the
// comparison with a pinned snapshot that each call did before #255.
//
// Rows are medians of --rounds rounds of --runs runs; ms is wall time per run,
// upload and execute are CudaTimings of the run, averaged. Before each round,
// every case changes one input (the span itself in the span case), checks a
// poisoned output against a kernel compiled without retained device buffers,
// which uploads every input on every run, and exits 1 on a mismatch or an
// output that the change did not reach. Each change negates one element, so
// values stay bounded and a change always reaches the output.
//
//   intellect kernel_inputs.cpp [--layers 16] [--width 4096] [--rows 16384]
//                               [--rounds 9] [--runs 16] [--case kernel|span|call|all]
#include "intellect.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

static double ms_since(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

static std::shared_ptr<Tensor> filled(std::vector<int> shape, unsigned seed, float scale) {
  auto t = zeros(std::move(shape));
  auto v = t->values();
  unsigned s = seed;
  for (float &x : v) {
    s = s * 1664525u + 1013904223u;
    x = scale * (float(s >> 8) / float(1 << 24) - 0.5f);
  }
  return t;
}

static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

struct Row {
  std::vector<double> ms, upload, execute;
  void print(const char *name, double megabytes) const {
    std::printf("%-14s %10.1f MB  ms %8.3f (%.3f to %.3f)  upload %8.3f  execute %8.3f\n", name, megabytes,
                median(ms), *std::min_element(ms.begin(), ms.end()), *std::max_element(ms.begin(), ms.end()),
                median(upload), median(execute));
  }
};

static void require_same(const std::vector<float> &got, const std::vector<float> &expected, const char *what) {
  if (got.size() != expected.size() ||
      std::memcmp(got.data(), expected.data(), got.size() * sizeof(float)))
    throw std::runtime_error(std::string(what) + ": output differs from a run that uploads every input");
}

int main(int argc, char **argv) {
  try {
    int layers = 16, width = 4096, rows = 16384, rounds = 9, runs = 16;
    std::string which = "all";
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      if (i + 1 >= argc) throw std::runtime_error(arg + " needs a value");
      if (arg == "--case") { which = argv[++i]; continue; }
      const int value = std::stoi(argv[++i]);
      if (arg == "--layers") layers = value;
      else if (arg == "--width") width = value;
      else if (arg == "--rows") rows = value;
      else if (arg == "--rounds") rounds = value;
      else if (arg == "--runs") runs = value;
      else throw std::runtime_error("unknown argument " + arg);
    }
    const bool all = which == "all";
    if (!all && which != "kernel" && which != "span" && which != "call")
      throw std::runtime_error("unknown case " + which);
    CompileOptions retained{Device::cuda()}, fresh{Device::cuda()};
    fresh.cuda.reuse_device_buffers = false;

    if (all || which == "kernel" || which == "span") {
      auto x = filled({1, width}, 1, 1.0f);
      std::vector<std::shared_ptr<Tensor>> w;
      auto y = x;
      for (int l = 0; l < layers; ++l) {
        w.push_back(filled({width, width}, 100 + l, 2.0f / std::sqrt(float(width))));
        y = tanh(matmul(y, w.back()));
      }
      auto kernel = Kernel::compile(y, retained);
      auto reference = Kernel::compile(y, fresh);
      const double weight_mb = double(layers) * width * width * sizeof(float) / 1e6;
      size_t w0 = 0;
      for (const auto &b : kernel.generated().bindings)
        if (b.input == w[0]) w0 = b.argument_index;
      std::vector<float> span_weight(w[0]->values().begin(), w[0]->values().end());
      std::vector<float> output(static_cast<size_t>(width)), previous;
      for (const char *name : {"kernel", "span"}) {
        if (!all && which != name) continue;
        const bool span = std::string(name) == "span";
        if (span) {
          kernel.bind_input(w0, std::span<const float>(span_weight));
          reference.bind_input(w0, std::span<const float>(span_weight));
        }
        kernel.run_into(output);
        Row row;
        for (int r = 0; r < rounds; ++r) {
          previous = output;
          float &changed = span ? span_weight[size_t(r) % span_weight.size()]
                                : x->values()[size_t(r) % size_t(width)];
          changed = -changed;
          std::fill(output.begin(), output.end(), std::nanf(""));
          kernel.run_into(output);
          if (output == previous) throw std::runtime_error(std::string(name) + ": the input change did not reach the output");
          require_same(output, reference.run(), name);
          double ms = 0, upload = 0, execute = 0;
          for (int i = 0; i < runs; ++i) {
            const auto start = Clock::now();
            float &changed = x->values()[size_t(i) % size_t(width)];
            changed = -changed;
            kernel.run_into(output);
            ms += ms_since(start);
            upload += kernel.cuda().timings().upload_ms;
            execute += kernel.cuda().timings().execution_ms;
          }
          row.ms.push_back(ms / runs); row.upload.push_back(upload / runs); row.execute.push_back(execute / runs);
        }
        row.print(name, weight_mb);
        kernel.reset_inputs();
        reference.reset_inputs();
      }
    }

    if (all || which == "call") {
      auto input = filled({rows, width}, 7, 1.0f);
      auto v = filled({width, 1}, 8, 1.0f);
      const double input_mb = double(rows) * width * sizeof(float) / 1e6;
      auto passed = jit([&](const TensorList &in) -> TensorList { return {matmul(in.at(0), v)}; }, Device::cuda());
      auto captured = jit([&](const TensorList &) -> TensorList { return {matmul(input, v)}; }, Device::cuda());
      auto reference = Kernel::compile(matmul(input, v), fresh);
      auto out = zeros({rows, 1});
      std::vector<float> previous;
      for (int pass = 0; pass < 2; ++pass) {
        auto &f = pass ? captured : passed;
        const TensorList args = pass ? TensorList{} : TensorList{input};
        const std::vector<std::vector<int>> shapes = pass ? std::vector<std::vector<int>>{}
                                                          : std::vector<std::vector<int>>{{rows, width}};
        f.call_into(args, {out});
        Row row;
        for (int r = 0; r < rounds; ++r) {
          previous.assign(out->values().begin(), out->values().end());
          float &changed = input->values()[size_t(r) % (size_t(rows) * size_t(width))];
          changed = -changed;
          std::fill(out->values().begin(), out->values().end(), std::nanf(""));
          f.call_into(args, {out});
          std::vector<float> got(out->values().begin(), out->values().end());
          if (got == previous) throw std::runtime_error("call: the input change did not reach the output");
          require_same(got, reference.run(), pass ? "captured" : "call");
          double ms = 0, upload = 0, execute = 0;
          for (int i = 0; i < runs; ++i) {
            const auto start = Clock::now();
            f.call_into(args, {out});
            ms += ms_since(start);
            upload += f.cuda_timings(shapes)->upload_ms;
            execute += f.cuda_timings(shapes)->execution_ms;
          }
          row.ms.push_back(ms / runs); row.upload.push_back(upload / runs); row.execute.push_back(execute / runs);
        }
        row.print(pass ? "captured" : "call", input_mb);
      }
      std::vector<float> copy(input->values().begin(), input->values().end());
      Row row;
      for (int r = 0; r < rounds; ++r) {
        int differ = 0;
        const auto start = Clock::now();
        for (int i = 0; i < runs; ++i)
          differ += std::memcmp(copy.data(), input->values().data(), copy.size() * sizeof(float)) != 0;
        row.ms.push_back(ms_since(start) / runs); row.upload.push_back(0); row.execute.push_back(0);
        if (differ) throw std::runtime_error("memcmp: the copy differs");
      }
      row.print("memcmp", input_mb);
    }
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "kernel_inputs: " << e.what() << '\n';
    return 1;
  }
}
