#include "intellect.hpp"
// Every public header is included a second time on purpose: a missing include
// guard is a redefinition error here.
#include "graph.hpp"
#include "intellect.hpp"
#include "kernel.hpp"
#include "linearize.hpp"
#include "render/asm.hpp"
#include "render/codegen.hpp"
#include "render/cstyle.hpp"
#include "render/llvm.hpp"
#include "tensor.hpp"
#include "reference.hpp"

#include <bit>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <vector>

// Usage: intellect_tests [--artifacts DIR]
//        intellect_tests --deep CASE DEPTH
// Runs in-process assertions. With --artifacts, also writes every numeric
// case as generated kernels plus a self-checking C driver per backend group
// into DIR/<group>/; tools/run_tests.py compiles and runs those. --deep runs one
// deep-graph case alone (see deep_cases).

static int checks = 0;
static int failures = 0;

static void check(bool ok, const std::string &what) {
  checks++;
  if (!ok) {
    failures++;
    std::cout << "FAIL " << what << "\n";
  }
}

template <class F> static void expect_throw(F &&f, const std::string &what) {
  checks++;
  try {
    f();
  } catch (const std::exception &e) {
    if (std::strlen(e.what()) == 0) {
      failures++;
      std::cout << "FAIL " << what << ": exception has an empty message\n";
    }
    return;
  }
  failures++;
  std::cout << "FAIL " << what << ": no exception thrown\n";
}

using TensorPtr = std::shared_ptr<Tensor>;
using Tensors = std::vector<TensorPtr>;

static TensorPtr array(std::vector<int> shape, std::vector<float> values) {
  return std::make_shared<Tensor>(std::move(shape), std::move(values));
}

static float bits_to_float(uint32_t bits) { return std::bit_cast<float>(bits); }
static uint32_t bits_of(float value) { return std::bit_cast<uint32_t>(value); }

static size_t count_of(const std::vector<int> &shape) {
  size_t n = 1;
  for (int d : shape)
    n *= static_cast<size_t>(d);
  return n;
}

static std::string backend_name(genType backend) {
  switch (backend) {
  case genType::C:
    return "c";
  case genType::LLVM:
    return "llvm";
  case genType::ASM:
    return "asm";
  }
  return "?";
}

static bool contains(const std::string &text, const std::string &needle) {
  return text.find(needle) != std::string::npos;
}

static std::string lower_case(std::string text) {
  for (auto &c : text)
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return text;
}

static GenerateOptions options_for(genType backend, const std::string &name,
                                   bool optimize = true,
                                   X86ABI abi = native_x86_abi) {
  GenerateOptions options;
  options.backend = backend;
  options.kernel_name = name;
  options.optimize = optimize;
  options.x86_abi = abi;
  return options;
}

// ---------------------------------------------------------------------------
// Numeric cases: each is compiled per backend group, optimized and not, and
// checked bit-exactly (any NaN matches NaN) against a host reference from
// reference.hpp. The unit group also interprets every case's IR.

using Hosts = std::vector<HostTensor>;

struct NumericCase {
  std::string name;
  Hosts inputs; // one array input each, passed to build in this order
  std::function<TensorPtr(const Tensors &)> build;
  std::function<HostTensor(const Hosts &)> ref;
};

// Every input and the output share shape; ref maps one element of each input
// to the output element.
struct ElementwiseCase {
  std::string name;
  std::vector<int> shape;
  std::vector<std::vector<float>> inputs;
  std::function<TensorPtr(const Tensors &)> build;
  std::function<float(const float *)> ref;
};

static NumericCase elementwise_case(ElementwiseCase c) {
  NumericCase out{c.name, {}, c.build, nullptr};
  for (auto &values : c.inputs)
    out.inputs.push_back({c.shape, values});
  out.ref = [shape = c.shape, ref = c.ref](const Hosts &in) {
    HostTensor r{shape, std::vector<float>(host_count(shape))};
    std::vector<float> x(in.size());
    for (size_t i = 0; i < r.values.size(); i++) {
      for (size_t j = 0; j < in.size(); j++)
        x[j] = in[j].values[i];
      r.values[i] = ref(x.data());
    }
    return r;
  };
  return out;
}

static std::vector<float> ramp(size_t n, float start, float step) {
  std::vector<float> v(n);
  for (size_t i = 0; i < n; i++)
    v[i] = start + step * static_cast<float>(i % 17) +
           0.125f * static_cast<float>(i % 5);
  return v;
}

static void broadcast_cases(std::vector<NumericCase> &cases);
static void reduction_cases(std::vector<NumericCase> &cases);
static void matmul_cases(std::vector<NumericCase> &cases);
static void composed_cases(std::vector<NumericCase> &cases);
static void random_cases(std::vector<NumericCase> &cases);

static std::vector<NumericCase> numeric_cases() {
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  std::vector<NumericCase> cases;
  auto add = [&](ElementwiseCase c) {
    cases.push_back(elementwise_case(std::move(c)));
  };

  add({"neuron", {3},
       {{1.5f, 2.0f, 3.5f}, {0.5f, 0.1f, -0.5f}, {0.1f, 0.1f, 0.1f}},
       [](const Tensors &t) { return t[0] * t[1] + t[2]; },
       [](const float *x) { return x[0] * x[1] + x[2]; }});

  std::vector<float> a6 = {1.5f, -2.25f, 3.0f, 0.1f, -7.0f, 1e-3f};
  std::vector<float> b6 = {0.5f, 4.0f, -3.0f, 0.2f, 2.5f, 3e3f};
  add({"add_2x3", {2, 3}, {a6, b6},
       [](const Tensors &t) { return t[0] + t[1]; },
       [](const float *x) { return x[0] + x[1]; }});
  add({"sub_2x3", {2, 3}, {a6, b6},
       [](const Tensors &t) { return t[0] - t[1]; },
       [](const float *x) { return x[0] - x[1]; }});
  add({"mul_2x3", {2, 3}, {a6, b6},
       [](const Tensors &t) { return t[0] * t[1]; },
       [](const float *x) { return x[0] * x[1]; }});
  add({"div_2x3", {2, 3}, {a6, b6},
       [](const Tensors &t) { return t[0] / t[1]; },
       [](const float *x) { return x[0] / x[1]; }});
  add({"mixed_2x3x4", {2, 3, 4},
       {ramp(24, -3.0f, 0.5f), ramp(24, 1.0f, 0.25f), ramp(24, 2.0f, -0.75f),
        ramp(24, 0.5f, 0.375f)},
       [](const Tensors &t) { return (t[0] - t[1]) * t[2] / t[3] + t[0]; },
       [](const float *x) { return (x[0] - x[1]) * x[2] / x[3] + x[0]; }});
  add({"rank4_2x1x3x2", {2, 1, 3, 2},
       {ramp(12, -1.0f, 0.3f), ramp(12, 2.0f, -0.2f), ramp(12, 0.0f, 1.1f)},
       [](const Tensors &t) { return t[0] * t[1] - t[2]; },
       [](const float *x) { return x[0] * x[1] - x[2]; }});
  add({"large_1000", {1000},
       {ramp(1000, -4.0f, 0.5f), ramp(1000, 0.25f, 0.125f),
        ramp(1000, 3.0f, -0.0625f)},
       [](const Tensors &t) { return t[0] * t[1] + t[2]; },
       [](const float *x) { return x[0] * x[1] + x[2]; }});

  std::vector<float> s5 = {1.0f, -2.0f, 0.3f, 8.0f, -0.0f};
  add({"scalar_lhs_add", {5}, {s5},
       [](const Tensors &t) { return tensor(2.5f) + t[0]; },
       [](const float *x) { return 2.5f + x[0]; }});
  add({"scalar_rhs_add", {5}, {s5},
       [](const Tensors &t) { return t[0] + tensor(2.5f); },
       [](const float *x) { return x[0] + 2.5f; }});
  add({"scalar_lhs_sub", {5}, {s5},
       [](const Tensors &t) { return tensor(10.0f) - t[0]; },
       [](const float *x) { return 10.0f - x[0]; }});
  add({"scalar_rhs_sub", {5}, {s5},
       [](const Tensors &t) { return t[0] - tensor(0.75f); },
       [](const float *x) { return x[0] - 0.75f; }});
  add({"scalar_lhs_mul", {5}, {s5},
       [](const Tensors &t) { return tensor(3.0f) * t[0]; },
       [](const float *x) { return 3.0f * x[0]; }});
  add({"scalar_rhs_div", {5}, {s5},
       [](const Tensors &t) { return t[0] / tensor(4.0f); },
       [](const float *x) { return x[0] / 4.0f; }});
  add({"scalar_lhs_div", {5}, {s5},
       [](const Tensors &t) { return tensor(3.0f) / t[0]; },
       [](const float *x) { return 3.0f / x[0]; }});
  add({"reciprocal", {3}, {{2.0f, 4.0f, 8.0f}},
       [](const Tensors &t) { return tensor(1.0f) / t[0]; },
       [](const float *x) { return 1.0f / x[0]; }});
  add({"scalar_both_sides", {5}, {s5},
       [](const Tensors &t) {
         return tensor(3.0f) * t[0] * tensor(0.5f) - tensor(1.0f);
       },
       [](const float *x) { return 3.0f * x[0] * 0.5f - 1.0f; }});
  add({"const_expr_broadcast", {5}, {s5},
       [](const Tensors &t) { return (tensor(2.0f) * tensor(0.1f)) + t[0]; },
       [](const float *x) {
         volatile float two = 2.0f;
         return (two * 0.1f) + x[0];
       }});

  add({"scalar_add", {}, {},
       [](const Tensors &) { return tensor(2.0f) + tensor(3.0f); },
       [](const float *) { return 5.0f; }});
  add({"scalar_expr", {}, {},
       [](const Tensors &) {
         return (tensor(1.5f) * tensor(-2.0f)) / tensor(3.0f) - tensor(0.25f);
       },
       [](const float *) {
         volatile float a = 1.5f;
         return (a * -2.0f) / 3.0f - 0.25f;
       }});
  add({"scalar_inexact", {}, {},
       [](const Tensors &) { return tensor(0.1f) + tensor(0.2f); },
       [](const float *) {
         volatile float a = 0.1f;
         return a + 0.2f;
       }});
  add({"one_element", {1}, {{4.0f}, {-2.5f}},
       [](const Tensors &t) { return t[0] * t[1]; },
       [](const float *x) { return x[0] * x[1]; }});
  add({"rank0_arrays", {}, {{5.0f}, {-0.5f}},
       [](const Tensors &t) { return t[0] / t[1]; },
       [](const float *x) { return x[0] / x[1]; }});

  add({"empty_1d", {0}, {{}, {}},
       [](const Tensors &t) { return t[0] + t[1]; },
       [](const float *x) { return x[0] + x[1]; }});
  add({"empty_3d", {2, 0, 3}, {{}},
       [](const Tensors &t) { return t[0] * tensor(2.0f); },
       [](const float *x) { return x[0] * 2.0f; }});

  // Constants: emitted alone (scalar output) and inside the loop.
  const std::vector<uint32_t> constant_bits = {
      0x3f800001, 0x3dd9cb81, 0x5d68bcf0, 0x4b800000, 0x4b189680, 0x3dcccccd,
      0x00000001, 0x007fffff, 0x7f7fffff, 0x7f800000, 0xff800000, 0x7fc00000,
      0x80000000, 0x00000000, 0xbf800000, 0x4f000000, 0xcf000000, 0x5f800000};
  for (uint32_t bits : constant_bits) {
    char name[32];
    std::snprintf(name, sizeof name, "const_%08x", static_cast<unsigned>(bits));
    float c = bits_to_float(bits);
    add({name, {}, {},
         [c](const Tensors &) { return tensor(c); },
         [c](const float *) { return c; }});
  }
  for (uint32_t bits : {0x3f800001u, 0x3dd9cb81u, 0x7f800000u, 0x7fc00000u,
                        0x80000000u, 0x00000001u}) {
    char name[32];
    std::snprintf(name, sizeof name, "loop_const_%08x",
                  static_cast<unsigned>(bits));
    float c = bits_to_float(bits);
    add({name, {4}, {{1.0f, -1.0f, 0.0f, -0.0f}},
         [c](const Tensors &t) { return t[0] * tensor(c); },
         [c](const float *x) { return x[0] * c; }});
  }

  // Division by zero, folded and at run time.
  add({"one_div_zero", {}, {},
       [](const Tensors &) { return tensor(1.0f) / tensor(0.0f); },
       [inf](const float *) { return inf; }});
  add({"neg_one_div_zero", {}, {},
       [](const Tensors &) { return tensor(-1.0f) / tensor(0.0f); },
       [inf](const float *) { return -inf; }});
  add({"one_div_neg_zero", {}, {},
       [](const Tensors &) { return tensor(1.0f) / tensor(-0.0f); },
       [inf](const float *) { return -inf; }});
  add({"zero_div_zero", {}, {},
       [](const Tensors &) { return tensor(0.0f) / tensor(0.0f); },
       [nan](const float *) { return nan; }});
  add({"array_div_zero", {6}, {{1.0f, -1.0f, 0.0f, -0.0f, inf, nan}},
       [](const Tensors &t) { return t[0] / tensor(0.0f); },
       [](const float *x) {
         volatile float zero = 0.0f;
         return x[0] / zero;
       }});
  add({"div_special", {6},
       {{1.0f, -1.0f, 0.0f, inf, 1.0f, 3.0f},
        {0.0f, -0.0f, 0.0f, inf, inf, 7.0f}},
       [](const Tensors &t) { return t[0] / t[1]; },
       [](const float *x) { return x[0] / x[1]; }});

  // Identities that are wrong under IEEE for NaN, infinities or -0 must not
  // be applied; the safe ones must not change any value.
  std::vector<float> sp = {inf,   -inf, nan,     -0.0f,
                           0.0f, 1.5f, FLT_MAX, bits_to_float(0x80000001)};
  using Binary = std::function<TensorPtr(const TensorPtr &)>;
  using Ref = std::function<float(float)>;
  auto special = [&](const char *name, Binary build, Ref ref) {
    add({name, {8}, {sp},
         [build](const Tensors &t) { return build(t[0]); },
         [ref](const float *x) { return ref(x[0]); }});
  };
  // volatile keeps the host compiler from applying the same identities.
  static volatile float zero = 0.0f, negzero = -0.0f, one = 1.0f, two = 2.0f,
                        negone = -1.0f;
  special("ident_mul_zero", [](auto &a) { return a * tensor(0.0f); },
          [](float x) { return x * zero; });
  special("ident_zero_mul", [](auto &a) { return tensor(0.0f) * a; },
          [](float x) { return zero * x; });
  special("ident_mul_neg_zero", [](auto &a) { return a * tensor(-0.0f); },
          [](float x) { return x * negzero; });
  special("ident_self_sub", [](auto &a) { return a - a; },
          [](float x) {
            volatile float y = x;
            return x - y;
          });
  special("ident_add_zero", [](auto &a) { return a + tensor(0.0f); },
          [](float x) { return x + zero; });
  special("ident_zero_add", [](auto &a) { return tensor(0.0f) + a; },
          [](float x) { return zero + x; });
  special("ident_add_neg_zero", [](auto &a) { return a + tensor(-0.0f); },
          [](float x) { return x + negzero; });
  special("ident_sub_zero", [](auto &a) { return a - tensor(0.0f); },
          [](float x) { return x - zero; });
  special("ident_sub_neg_zero", [](auto &a) { return a - tensor(-0.0f); },
          [](float x) { return x - negzero; });
  special("ident_zero_sub", [](auto &a) { return tensor(0.0f) - a; },
          [](float x) { return zero - x; });
  special("ident_mul_one", [](auto &a) { return a * tensor(1.0f); },
          [](float x) { return x * one; });
  special("ident_one_mul", [](auto &a) { return tensor(1.0f) * a; },
          [](float x) { return one * x; });
  special("ident_div_one", [](auto &a) { return a / tensor(1.0f); },
          [](float x) { return x / one; });
  special("ident_one_div", [](auto &a) { return tensor(1.0f) / a; },
          [](float x) { return one / x; });
  special("ident_mul_two", [](auto &a) { return a * tensor(2.0f); },
          [](float x) { return x * two; });
  special("ident_two_mul", [](auto &a) { return tensor(2.0f) * a; },
          [](float x) { return two * x; });
  special("ident_mul_neg_one", [](auto &a) { return a * tensor(-1.0f); },
          [](float x) { return x * negone; });
  special("ident_self_div", [](auto &a) { return a / a; },
          [](float x) {
            volatile float y = x;
            return x / y;
          });
  special("ident_self_add", [](auto &a) { return a + a; },
          [](float x) {
            volatile float y = x;
            return x + y;
          });
  add({"shape_kept_after_folding", {2}, {{1.0f, 2.0f}},
       [](const Tensors &t) { return t[0] * tensor(0.0f) + tensor(0.0f); },
       [](const float *x) { return x[0] * zero + zero; }});

  // Shared and duplicated subexpressions.
  std::vector<float> p4 = {1.0f, -2.0f, 0.5f, 3.0f};
  std::vector<float> q4 = {2.0f, 0.25f, -1.5f, 4.0f};
  add({"shared_square", {4}, {p4, q4},
       [](const Tensors &t) {
         auto s = t[0] + t[1];
         return s * s;
       },
       [](const float *x) {
         float s = x[0] + x[1];
         return s * s;
       }});
  add({"duplicate_square", {4}, {p4, q4},
       [](const Tensors &t) { return (t[0] + t[1]) * (t[0] + t[1]); },
       [](const float *x) { return (x[0] + x[1]) * (x[0] + x[1]); }});
  add({"shared_deep", {4}, {p4, q4},
       [](const Tensors &t) {
         auto s = t[0] * t[1];
         auto u = s + s;
         return u * s - s;
       },
       [](const float *x) {
         float s = x[0] * x[1];
         float u = s + s;
         return u * s - s;
       }});

  // Argument counts around both ABIs' register limits.
  for (int n : {4, 5, 6, 7, 9, 12}) {
    std::vector<std::vector<float>> inputs;
    for (int k = 0; k < n; k++)
      inputs.push_back(ramp(3, 1.0f + static_cast<float>(k), 0.5f));
    auto chain_op = [](int k) { return k % 4; };
    add({"inputs_" + std::to_string(n), {3}, inputs,
         [n, chain_op](const Tensors &t) {
           auto acc = t[0];
           for (int k = 1; k < n; k++) {
             switch (chain_op(k)) {
             case 0: acc = acc + t[k]; break;
             case 1: acc = acc * t[k]; break;
             case 2: acc = acc - t[k]; break;
             default: acc = acc / t[k]; break;
             }
           }
           return acc;
         },
         [n, chain_op](const float *x) {
           float acc = x[0];
           for (int k = 1; k < n; k++) {
             switch (chain_op(k)) {
             case 0: acc = acc + x[k]; break;
             case 1: acc = acc * x[k]; break;
             case 2: acc = acc - x[k]; break;
             default: acc = acc / x[k]; break;
             }
           }
           return acc;
         }});
  }

  // Register pressure: more simultaneously live values than xmm registers.
  add({"pressure_chain", {2}, {{1.0f, 1.0f}, {2.0f, 2.0f}},
       [](const Tensors &t) {
         auto common = t[0] + t[1];
         auto expr = common;
         for (int i = 0; i < 20; i++)
           expr = expr + t[0];
         return expr + common;
       },
       [](const float *x) {
         float common = x[0] + x[1];
         float expr = common;
         for (int i = 0; i < 20; i++)
           expr = expr + x[0];
         return expr + common;
       }});
  add({"pressure_live20", {3}, {{1.0f, -0.5f, 2.0f}, {0.25f, 3.0f, -1.0f}},
       [](const Tensors &t) {
         Tensors v{t[0] + t[1]};
         for (int i = 1; i < 20; i++)
           v.push_back(v.back() * tensor(0.5f + static_cast<float>(i)) + t[0]);
         TensorPtr sum = v[19];
         for (int i = 18; i >= 0; i--)
           sum = v[i] + sum;
         return sum;
       },
       [](const float *x) {
         float v[20];
         v[0] = x[0] + x[1];
         for (int i = 1; i < 20; i++)
           v[i] = v[i - 1] * (0.5f + static_cast<float>(i)) + x[0];
         float sum = v[19];
         for (int i = 18; i >= 0; i--)
           sum = v[i] + sum;
         return sum;
       }});
  add({"pressure_constants", {2}, {{1.5f, -2.0f}},
       [](const Tensors &t) {
         TensorPtr sum = tensor(24.0f);
         for (int i = 23; i >= 0; i--)
           sum = tensor(static_cast<float>(i) + 0.25f) + sum;
         return sum * t[0];
       },
       [](const float *x) {
         volatile float start = 24.0f;
         float sum = start;
         for (int i = 23; i >= 0; i--)
           sum = (static_cast<float>(i) + 0.25f) + sum;
         return sum * x[0];
       }});

  broadcast_cases(cases);
  reduction_cases(cases);
  matmul_cases(cases);
  composed_cases(cases);
  random_cases(cases);
  return cases;
}

static HostTensor ramp_tensor(std::vector<int> shape, float start, float step) {
  size_t n = host_count(shape);
  return {std::move(shape), ramp(n, start, step)};
}

static TensorPtr apply_binary(char op, const TensorPtr &a, const TensorPtr &b) {
  switch (op) {
  case '+': return a + b;
  case '-': return a - b;
  case '*': return a * b;
  default: return a / b;
  }
}

static std::string kind_name(ReduceKind kind) {
  switch (kind) {
  case ReduceKind::Sum: return "sum";
  case ReduceKind::Mean: return "mean";
  case ReduceKind::Min: return "min";
  case ReduceKind::Max: return "max";
  }
  return "?";
}

static const ReduceKind all_kinds[] = {ReduceKind::Sum, ReduceKind::Mean,
                                       ReduceKind::Min, ReduceKind::Max};

static void broadcast_cases(std::vector<NumericCase> &cases) {
  auto binary = [&](const std::string &name, char op, std::vector<int> a,
                    std::vector<int> b) {
    cases.push_back({"bcast_" + name,
                     {ramp_tensor(a, -1.5f, 0.75f), ramp_tensor(b, 2.0f, -0.375f)},
                     [op](const Tensors &t) { return apply_binary(op, t[0], t[1]); },
                     [op](const Hosts &h) { return host_binary(op, h[0], h[1]); }});
  };
  binary("rank0_lhs", '+', {}, {3});
  binary("rank0_rhs", '*', {2, 3}, {});
  binary("row", '+', {2, 3}, {3});
  binary("col_row", '*', {2, 1}, {1, 3});
  binary("singleton_lhs", '/', {1}, {4});
  binary("singleton_rhs", '-', {4}, {1});
  binary("multi_axes", '-', {2, 1, 4}, {3, 1});
  binary("rank4", '+', {2, 1, 3, 1}, {1, 4, 1, 2});
  binary("lower_rank_middle", '/', {3, 1}, {2, 3, 4});
  binary("zero_rows", '+', {0, 3}, {1, 3});
  binary("zero_with_one", '*', {2, 0}, {2, 1});
  binary("zero_with_rank0", '-', {0}, {});

  cases.push_back({"bcast_with_constant",
                   {ramp_tensor({2, 1}, 1.0f, 0.5f), ramp_tensor({3}, -1.0f, 0.25f)},
                   [](const Tensors &t) { return (t[0] + tensor(1.0f)) * t[1]; },
                   [](const Hosts &h) {
                     return host_binary('*', host_binary('+', h[0], host_scalar(1.0f)),
                                        h[1]);
                   }});
  cases.push_back({"bcast_chain",
                   {ramp_tensor({2, 1, 3}, 0.5f, 0.5f), ramp_tensor({4, 1}, -2.0f, 1.0f),
                    ramp_tensor({3}, 3.0f, -0.5f)},
                   [](const Tensors &t) { return t[0] * t[1] - t[2] / t[1]; },
                   [](const Hosts &h) {
                     return host_binary('-', host_binary('*', h[0], h[1]),
                                        host_binary('/', h[2], h[1]));
                   }});
  // One input read with two different index maps in the same stage.
  cases.push_back({"bcast_self_transposed", {ramp_tensor({3, 1}, 1.0f, 1.0f),
                                                {{1, 3}, {1.0f, 1.0f, 1.0f}}},
                   [](const Tensors &t) {
                     auto row = t[0] * t[1];
                     return t[0] - row;
                   },
                   [](const Hosts &h) {
                     return host_binary('-', h[0], host_binary('*', h[0], h[1]));
                   }});
}

static void reduction_cases(std::vector<NumericCase> &cases) {
  HostRandom rng(7);
  using Axes = std::optional<std::vector<int>>;
  for (ReduceKind kind : all_kinds) {
    std::string k = kind_name(kind);
    bool extremum = kind == ReduceKind::Min || kind == ReduceKind::Max;
    auto add = [&](const std::string &name, std::vector<int> shape, Axes axes,
                   bool keepdims, std::vector<int> normalized) {
      cases.push_back({"reduce_" + k + "_" + name, {host_random(rng, shape)},
                       [=](const Tensors &t) { return reduce(t[0], kind, axes, keepdims); },
                       [=](const Hosts &h) {
                         return host_reduce(h[0], kind, normalized, keepdims);
                       }});
    };
    add("all", {2, 3, 4}, std::nullopt, false, {0, 1, 2});
    add("all_keepdims", {2, 3, 4}, std::nullopt, true, {0, 1, 2});
    add("last_negative", {2, 3, 4}, std::vector<int>{-1}, false, {2});
    add("first", {2, 3, 4}, std::vector<int>{0}, false, {0});
    add("outer_unsorted_keepdims", {2, 3, 4}, std::vector<int>{2, 0}, true, {0, 2});
    add("negative_pair", {2, 3, 4}, std::vector<int>{-3, -2}, false, {0, 1});
    add("middle_rank4", {2, 3, 2, 2}, std::vector<int>{1, 2}, false, {1, 2});
    add("empty_axes_identity", {2, 3}, std::vector<int>{}, false, {});
    add("empty_axes_keepdims", {2, 3}, std::vector<int>{}, true, {});
    add("rank0", {}, std::nullopt, false, {});
    add("rank0_keepdims", {}, std::nullopt, true, {});
    cases.push_back({"reduce_" + k + "_negative_zero_identity", {{{}, {-0.0f}}},
                     [kind](const Tensors &t) { return reduce(t[0], kind, std::nullopt); },
                     [](const Hosts &h) { return h[0]; }});
    add("one_element", {1}, std::nullopt, false, {0});
    add("long_rows", {3, 50}, std::vector<int>{1}, false, {1});
    add("empty_output", {0, 3}, std::vector<int>{1}, false, {1});
    if (!extremum) {
      // R == 0: Sum gives +0 and Mean gives NaN, without reading the input.
      add("empty_domain", {0, 3}, std::vector<int>{0}, false, {0});
      add("empty_domain_all", {2, 0}, std::nullopt, true, {0, 1});
    }

    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    HostTensor specials{{7, 3},
                        {nan, 1.0f, 2.0f, 1.0f, nan, 2.0f, 1.0f, 2.0f, nan,
                         0.0f, -0.0f, -0.0f, -0.0f, 0.0f, 0.0f, inf, -inf, 3.0f,
                         -0.0f, -0.0f, -0.0f}};
    // Rows: NaN first, middle, last; +0 -0 -0; -0 +0 +0; inf -inf 3; -0 -0 -0.
    HostTensor zeros_and_infs{{2, 3}, {0.0f, -0.0f, -0.0f, inf, -inf, 3.0f}};
    cases.push_back({"reduce_" + k + "_specials", {specials},
                     [kind](const Tensors &t) { return reduce(t[0], kind, std::vector<int>{1}); },
                     [kind](const Hosts &h) { return host_reduce(h[0], kind, {1}, false); }});
    cases.push_back({"reduce_" + k + "_signed_zero_columns", {zeros_and_infs},
                     [kind](const Tensors &t) { return reduce(t[0], kind, std::vector<int>{0}); },
                     [kind](const Hosts &h) { return host_reduce(h[0], kind, {0}, false); }});
  }

  // The convenience spellings build the same reductions.
  auto x = host_random(rng, {2, 3});
  cases.push_back({"reduce_sugar_free", {x},
                   [](const Tensors &t) {
                     return sum(t[0]) + mean(t[0], {1}) * (min)(t[0], {-1}) -
                            (max)(t[0], {1}, false) + (max)(t[0]) / (min)(t[0]);
                   },
                   [](const Hosts &h) {
                     auto r = [&](ReduceKind k, std::vector<int> axes) {
                       return host_reduce(h[0], k, axes, false);
                     };
                     using K = ReduceKind;
                     return host_binary(
                         '+',
                         host_binary('-',
                                     host_binary('+', r(K::Sum, {0, 1}),
                                                 host_binary('*', r(K::Mean, {1}),
                                                             r(K::Min, {1}))),
                                     r(K::Max, {1})),
                         host_binary('/', r(K::Max, {0, 1}), r(K::Min, {0, 1})));
                   }});
  cases.push_back({"reduce_sugar_member", {x},
                   [](const Tensors &t) {
                     return t[0]->sum({0}, true) + t[0]->mean() - (t[0]->min)({1}, true) *
                                                                      (t[0]->max)() +
                            t[0]->reduce(ReduceKind::Mean, std::nullopt, true);
                   },
                   [](const Hosts &h) {
                     using K = ReduceKind;
                     auto r = [&](K k, std::vector<int> axes, bool keep) {
                       return host_reduce(h[0], k, axes, keep);
                     };
                     auto left = host_binary('+', r(K::Sum, {0}, true), r(K::Mean, {0, 1}, false));
                     auto right = host_binary('*', r(K::Min, {1}, true), r(K::Max, {0, 1}, false));
                     return host_binary('+', host_binary('-', left, right),
                                        r(K::Mean, {0, 1}, true));
                   }});
}

static void matmul_cases(std::vector<NumericCase> &cases) {
  HostRandom rng(11);
  auto mm = [&](const std::string &name, std::vector<int> a, std::vector<int> b) {
    cases.push_back({"matmul_" + name, {host_random(rng, a), host_random(rng, b)},
                     [](const Tensors &t) { return matmul(t[0], t[1]); },
                     [](const Hosts &h) { return host_matmul(h[0], h[1]); }});
  };
  mm("vec_vec", {3}, {3});
  mm("vec_mat", {3}, {3, 2});
  mm("mat_vec", {2, 3}, {3});
  mm("mat_mat", {2, 3}, {3, 4});
  mm("outer_k1", {3, 1}, {1, 4});
  mm("one_by_one", {1, 1}, {1, 1});
  mm("batch_lhs", {2, 2, 3}, {3, 2});
  mm("batch_rhs", {2, 3}, {2, 3, 2});
  mm("batch_both", {2, 2, 3}, {2, 3, 2});
  mm("batch_broadcast", {2, 1, 2, 3}, {3, 3, 2});
  mm("batch_broadcast_ones", {1, 2, 2, 3}, {3, 1, 3, 2});
  mm("vec_batch", {3}, {2, 3, 4});
  mm("batch_vec", {2, 4, 3}, {3});
  mm("long_k", {2, 40}, {40, 3});
  // K == 0 gives +0 without reading either input (the driver passes NULL).
  mm("k0", {2, 0}, {0, 3});
  mm("k0_vec_vec", {0}, {0});
  mm("k0_batch", {2, 1, 0}, {0, 2});
  mm("m0", {0, 3}, {3, 2});
  mm("n0", {2, 3}, {3, 0});
  mm("batch0", {0, 2, 3}, {3, 2});

  cases.push_back({"matmul_member", {host_random(rng, {2, 3}), host_random(rng, {3, 2})},
                   [](const Tensors &t) { return t[0]->matmul(t[1]); },
                   [](const Hosts &h) { return host_matmul(h[0], h[1]); }});
  // Products that round: a fused multiply-add would change the last bits.
  HostTensor a{{1, 3}, {1.0f / 3.0f, 1.0f / 7.0f, 1.0f / 11.0f}};
  HostTensor b{{3, 1}, {3.0f, 7.0f, -11.0f}};
  cases.push_back({"matmul_no_fma", {a, b},
                   [](const Tensors &t) { return matmul(t[0], t[1]); },
                   [](const Hosts &h) { return host_matmul(h[0], h[1]); }});
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  HostTensor sa{{2, 2}, {-0.0f, -0.0f, inf, 1.0f}};
  HostTensor sb{{2, 2}, {0.0f, nan, 0.0f, 1.0f}};
  cases.push_back({"matmul_specials", {sa, sb},
                   [](const Tensors &t) { return matmul(t[0], t[1]); },
                   [](const Hosts &h) { return host_matmul(h[0], h[1]); }});
}

static void composed_cases(std::vector<NumericCase> &cases) {
  HostRandom rng(13);
  auto r = [&](std::vector<int> shape) { return host_random(rng, std::move(shape)); };
  using K = ReduceKind;
  auto add = [&](std::string name, Hosts inputs, std::function<TensorPtr(const Tensors &)> build,
                 std::function<HostTensor(const Hosts &)> ref) {
    cases.push_back({"composed_" + name, std::move(inputs), std::move(build), std::move(ref)});
  };

  add("linear_bias_sum", {r({3, 4}), r({4, 2}), r({2})},
      [](const Tensors &t) { return sum(matmul(t[0], t[1]) + t[2], {-1}); },
      [](const Hosts &h) {
        return host_reduce(host_binary('+', host_matmul(h[0], h[1]), h[2]), K::Sum, {1}, false);
      });
  add("center_rows", {r({2, 5})},
      [](const Tensors &t) { return t[0] - mean(t[0], {-1}, true); },
      [](const Hosts &h) {
        return host_binary('-', h[0], host_reduce(h[0], K::Mean, {1}, true));
      });
  add("shared_matmul", {r({3, 4}), r({4, 2})},
      [](const Tensors &t) {
        auto h = matmul(t[0], t[1]);
        return sum(h, {1}) + (max)(h, {1});
      },
      [](const Hosts &h) {
        auto m = host_matmul(h[0], h[1]);
        return host_binary('+', host_reduce(m, K::Sum, {1}, false),
                           host_reduce(m, K::Max, {1}, false));
      });
  add("shared_elementwise", {r({2, 3}), r({2, 3})},
      [](const Tensors &t) {
        auto s = t[0] * t[1] + t[0];
        return s - sum(s, {0}) * (min)(s);
      },
      [](const Hosts &h) {
        auto s = host_binary('+', host_binary('*', h[0], h[1]), h[0]);
        return host_binary('-', s,
                           host_binary('*', host_reduce(s, K::Sum, {0}, false),
                                       host_reduce_all(s, K::Min)));
      });
  add("nested_reduce", {r({2, 3, 4})},
      [](const Tensors &t) { return sum((max)(t[0], {2}), {0}); },
      [](const Hosts &h) {
        return host_reduce(host_reduce(h[0], K::Max, {2}, false), K::Sum, {0}, false);
      });
  add("matmul_chain", {r({2, 3}), r({3, 4}), r({4, 2})},
      [](const Tensors &t) { return matmul(matmul(t[0], t[1]), t[2]); },
      [](const Hosts &h) { return host_matmul(host_matmul(h[0], h[1]), h[2]); });
  add("reduce_feeds_matmul", {r({3, 4}), r({4, 2})},
      [](const Tensors &t) { return matmul(mean(t[0], {0}), t[1]); },
      [](const Hosts &h) { return host_matmul(host_reduce(h[0], K::Mean, {0}, false), h[1]); });
  add("expression_operands", {r({2, 3}), r({2, 3}), r({3, 2})},
      [](const Tensors &t) { return matmul(t[0] + t[1], t[2] * tensor(0.5f)); },
      [](const Hosts &h) {
        return host_matmul(host_binary('+', h[0], h[1]),
                           host_binary('*', h[2], host_scalar(0.5f)));
      });
  add("same_input_both_sides", {r({3, 3})},
      [](const Tensors &t) { return matmul(t[0], t[0]) - t[0]; },
      [](const Hosts &h) { return host_binary('-', host_matmul(h[0], h[0]), h[0]); });
  add("intern_axes", {r({2, 2})},
      [](const Tensors &t) { return sum(t[0], {0}) - sum(t[0], {1}); },
      [](const Hosts &h) {
        return host_binary('-', host_reduce(h[0], K::Sum, {0}, false),
                           host_reduce(h[0], K::Sum, {1}, false));
      });
  add("intern_kinds", {r({2, 3})},
      [](const Tensors &t) {
        return sum(t[0], {1}) + (max)(t[0], {1}) - (min)(t[0], {1}) * mean(t[0], {1});
      },
      [](const Hosts &h) {
        auto red = [&](K k) { return host_reduce(h[0], k, {1}, false); };
        return host_binary('-', host_binary('+', red(K::Sum), red(K::Max)),
                           host_binary('*', red(K::Min), red(K::Mean)));
      });
  add("intern_keepdims", {r({2, 3})},
      [](const Tensors &t) { return sum(t[0], {1}, true) + sum(t[0], {1}); },
      [](const Hosts &h) {
        return host_binary('+', host_reduce(h[0], K::Sum, {1}, true),
                           host_reduce(h[0], K::Sum, {1}, false));
      });
  add("normalize_rows", {r({3, 4})},
      [](const Tensors &t) { return (t[0] - (max)(t[0], {1}, true)) / sum(t[0], {1}, true); },
      [](const Hosts &h) {
        return host_binary('/', host_binary('-', h[0], host_reduce(h[0], K::Max, {1}, true)),
                           host_reduce(h[0], K::Sum, {1}, true));
      });
  add("reduce_of_broadcast", {r({2, 1}), r({3})},
      [](const Tensors &t) { return sum(t[0] * t[1], {0}); },
      [](const Hosts &h) { return host_reduce(host_binary('*', h[0], h[1]), K::Sum, {0}, false); });
  add("scalar_results", {r({4}), r({2, 2})},
      [](const Tensors &t) { return mean(t[0]) * tensor(2.0f) + sum(t[1]) - (min)(t[0]); },
      [](const Hosts &h) {
        return host_binary('-',
                           host_binary('+', host_binary('*', host_reduce_all(h[0], K::Mean),
                                                        host_scalar(2.0f)),
                                       host_reduce_all(h[1], K::Sum)),
                           host_reduce_all(h[0], K::Min));
      });
  add("batched_attention_like", {r({2, 3, 4}), r({2, 4, 3}), r({3})},
      [](const Tensors &t) {
        auto scores = matmul(t[0], t[1]) - t[2];
        return matmul(scores / sum(scores, {-1}, true), t[0]);
      },
      [](const Hosts &h) {
        auto scores = host_binary('-', host_matmul(h[0], h[1]), h[2]);
        return host_matmul(host_binary('/', scores, host_reduce(scores, K::Sum, {2}, true)),
                           h[0]);
      });
  add("empty_stage_feeds_output", {r({0, 3}), r({3})},
      [](const Tensors &t) { return sum(t[0], {0}) + t[1]; },
      [](const Hosts &h) {
        return host_binary('+', host_reduce(h[0], K::Sum, {0}, false), h[1]);
      });
}

// Deterministic random graphs over small shapes, checked against the host
// reference like every other case.
static void random_cases(std::vector<NumericCase> &cases) {
  HostRandom rng(20261017);
  auto dims = [&](int rank, int lo, int hi) {
    std::vector<int> s(static_cast<size_t>(rank));
    for (int &d : s)
      d = lo + rng.below(hi - lo + 1);
    return s;
  };
  // A shape that broadcasts to target: leading dims dropped, others set to 1.
  auto broadcastable = [&](const std::vector<int> &target) {
    size_t drop = static_cast<size_t>(rng.below(static_cast<int>(target.size()) + 1));
    std::vector<int> s(target.begin() + static_cast<long>(drop), target.end());
    for (int &d : s)
      if (rng.below(3) == 0)
        d = 1;
    return s;
  };
  const char ops[] = {'+', '-', '*', '/'};
  for (int i = 0; i < 32; i++) {
    std::string name = "random_" + std::to_string(i);
    switch (i % 4) {
    case 0: {
      auto out = dims(rng.below(4), 1, 3);
      auto a = broadcastable(out), b = broadcastable(out);
      char op = ops[rng.below(4)];
      cases.push_back({name + "_broadcast", {host_random(rng, a), host_random(rng, b)},
                       [op](const Tensors &t) { return apply_binary(op, t[0], t[1]); },
                       [op](const Hosts &h) { return host_binary(op, h[0], h[1]); }});
      break;
    }
    case 1: {
      int rank = 1 + rng.below(3);
      auto shape = dims(rank, 1, 4);
      std::vector<int> axes, normalized;
      for (int axis = 0; axis < rank; axis++)
        if (rng.below(2)) {
          normalized.push_back(axis);
          axes.push_back(rng.below(2) ? axis - rank : axis);
        }
      if (rng.below(2))
        std::reverse(axes.begin(), axes.end());
      bool keepdims = rng.below(2) == 0;
      ReduceKind kind = all_kinds[rng.below(4)];
      cases.push_back({name + "_reduce_" + kind_name(kind), {host_random(rng, shape)},
                       [=](const Tensors &t) { return reduce(t[0], kind, axes, keepdims); },
                       [=](const Hosts &h) {
                         return host_reduce(h[0], kind, normalized, keepdims);
                       }});
      break;
    }
    case 2: {
      auto batch = dims(rng.below(3), 1, 3);
      int m = 1 + rng.below(3), k = rng.below(4), n = 1 + rng.below(3);
      std::vector<int> a = broadcastable(batch), b = broadcastable(batch);
      if (rng.below(4) == 0) {
        a = {k};
      } else {
        a.push_back(m);
        a.push_back(k);
      }
      if (rng.below(4) == 0) {
        b = {k};
      } else {
        b.push_back(k);
        b.push_back(n);
      }
      cases.push_back({name + "_matmul", {host_random(rng, a), host_random(rng, b)},
                       [](const Tensors &t) { return matmul(t[0], t[1]); },
                       [](const Hosts &h) { return host_matmul(h[0], h[1]); }});
      break;
    }
    default: {
      int m = 1 + rng.below(3), k = 1 + rng.below(3), n = 1 + rng.below(3);
      ReduceKind kind = all_kinds[rng.below(4)];
      int axis = rng.below(2) ? -1 : 0;
      int normalized = axis < 0 ? 1 : 0;
      char op = ops[rng.below(3)];
      cases.push_back({name + "_composed_" + kind_name(kind),
                       {host_random(rng, {m, k}), host_random(rng, {k, n}),
                        host_random(rng, {n})},
                       [=](const Tensors &t) {
                         return reduce(apply_binary(op, matmul(t[0], t[1]), t[2]), kind,
                                       std::vector<int>{axis});
                       },
                       [=](const Hosts &h) {
                         return host_reduce(host_binary(op, host_matmul(h[0], h[1]), h[2]),
                                            kind, {normalized}, false);
                       }});
      break;
    }
    }
  }
}

// ---------------------------------------------------------------------------
// Driver generation. Each group gets one C driver that calls its kernels in
// the order given by GeneratedKernel::bindings.

struct Group {
  std::string dir;
  genType backend;
  X86ABI abi;
  std::string ext;
  std::ostringstream decls;
  std::ostringstream body;
  std::set<size_t> harness_arities;
  int kernels = 0;
};

static const uint32_t guard_bits = 0xdeadbeef;

static std::string hex_list(const std::vector<float> &values) {
  if (values.empty())
    return "{0}";
  std::ostringstream s;
  s << "{";
  for (size_t i = 0; i < values.size(); i++) {
    if (i > 0)
      s << (i % 8 == 0 ? ",\n      " : ", ");
    char buf[16];
    std::snprintf(buf, sizeof buf, "0x%08xu",
                  static_cast<unsigned>(bits_of(values[i])));
    s << buf;
  }
  s << "}";
  return s.str();
}

static bool is_asm(const Group &g) { return g.backend == genType::ASM; }

// Always explicit: the driver's compiler may target a different ABI than the
// host that built this generator.
static const char *abi_attribute(X86ABI abi) {
  return abi == X86ABI::SystemV ? "__attribute__((sysv_abi)) "
                                : "__attribute__((ms_abi)) ";
}

static std::vector<std::string> callee_saved(X86ABI abi) {
  if (abi == X86ABI::Windows)
    return {"rbx", "rbp", "rdi", "rsi", "r12", "r13", "r14", "r15"};
  return {"rbx", "rbp", "r12", "r13", "r14", "r15"};
}

// Calls ih_k with ih_a[0..nargs) using the raw target ABI, after seeding every
// callee-saved register with a known value, then records what came back.
static std::string harness_function(X86ABI abi, size_t nargs) {
  bool win = abi == X86ABI::Windows;
  std::vector<std::string> arg_regs =
      win ? std::vector<std::string>{"rcx", "rdx", "r8", "r9"}
          : std::vector<std::string>{"rdi", "rsi", "rdx", "rcx", "r8", "r9"};
  std::vector<std::string> all = {"rbx", "rbp", "rdi", "rsi",
                                  "r12", "r13", "r14", "r15"};
  auto saved = callee_saved(abi);
  size_t shadow = win ? 32 : 0;
  size_t nreg = std::min(nargs, arg_regs.size());
  size_t frame = (shadow + 8 * (nargs - nreg) + 15) / 16 * 16;

  std::ostringstream s;
  auto line = [&](const std::string &text) {
    s << "    \"" << text << "\\n\\t\"\n";
  };
  auto n = [](size_t v) { return std::to_string(v); };
  s << "static void harness_" << nargs << "(void) {\n  __asm__ volatile(\n";
  for (size_t j = 0; j < all.size(); j++)
    line("movq %%" + all[j] + ", ih_save+" + n(8 * j) + "(%%rip)");
  line("movq %%rsp, ih_save+64(%%rip)");
  for (size_t j = 0; j < 10; j++)
    line("movdqu %%xmm" + n(6 + j) + ", ih_xsave+" + n(16 * j) + "(%%rip)");
  line("subq $128, %%rsp"); // stay clear of a SysV red zone
  line("andq $-16, %%rsp");
  if (frame)
    line("subq $" + n(frame) + ", %%rsp");
  for (size_t i = nreg; i < nargs; i++) {
    line("movq ih_a+" + n(8 * i) + "(%%rip), %%rax");
    line("movq %%rax, " + n(shadow + 8 * (i - nreg)) + "(%%rsp)");
  }
  for (size_t j = 0; j < saved.size(); j++)
    line("movq ih_gin+" + n(8 * j) + "(%%rip), %%" + saved[j]);
  if (win)
    for (size_t j = 0; j < 10; j++)
      line("movq ih_xin+" + n(8 * j) + "(%%rip), %%xmm" + n(6 + j));
  for (size_t i = 0; i < nreg; i++)
    line("movq ih_a+" + n(8 * i) + "(%%rip), %%" + arg_regs[i]);
  line("movq %%rsp, ih_rsp(%%rip)");
  line("movq ih_k(%%rip), %%rax");
  line("call *%%rax");
  line("movq %%rsp, ih_rsp+8(%%rip)");
  for (size_t j = 0; j < saved.size(); j++)
    line("movq %%" + saved[j] + ", ih_gout+" + n(8 * j) + "(%%rip)");
  if (win)
    for (size_t j = 0; j < 10; j++)
      line("movq %%xmm" + n(6 + j) + ", ih_xout+" + n(8 * j) + "(%%rip)");
  line("movq ih_save+64(%%rip), %%rsp");
  for (size_t j = 0; j < all.size(); j++)
    line("movq ih_save+" + n(8 * j) + "(%%rip), %%" + all[j]);
  for (size_t j = 0; j < 10; j++)
    line("movdqu ih_xsave+" + n(16 * j) + "(%%rip), %%xmm" + n(6 + j));
  s << "    ::: \"rax\", \"rcx\", \"rdx\", \"r8\", \"r9\", \"r10\", \"r11\",\n"
       "        \"xmm0\", \"xmm1\", \"xmm2\", \"xmm3\", \"xmm4\", \"xmm5\",\n"
       "        \"xmm6\", \"xmm7\", \"xmm8\", \"xmm9\", \"xmm10\", \"xmm11\",\n"
       "        \"xmm12\", \"xmm13\", \"xmm14\", \"xmm15\", \"memory\", \"cc\");\n"
       "}\n";
  return s.str();
}

static const char *driver_prelude = R"(#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define GUARD 0xdeadbeefu
static int passed, failed;

static int same_bits(uint32_t got, uint32_t want) {
  int want_nan = (want & 0x7f800000u) == 0x7f800000u && (want & 0x007fffffu);
  int got_nan = (got & 0x7f800000u) == 0x7f800000u && (got & 0x007fffffu);
  return want_nan ? got_nan : got == want;
}

static void prepare(float **storage, const uint32_t **bits, const unsigned long *sizes, int nargs) {
  int j; unsigned long i; uint32_t g = GUARD;
  for (j = 0; j < nargs; j++) {
    for (i = 0; i < sizes[j] + 2; i++) memcpy(storage[j] + i, &g, 4);
    if (bits[j] && sizes[j]) memcpy(storage[j] + 1, bits[j], sizes[j] * 4);
  }
}

static int verify(const char *name, float **storage, const uint32_t **bits,
                  const unsigned long *sizes, int nargs, const uint32_t *expect) {
  int bad = 0, j; unsigned long i; uint32_t u;
  for (j = 0; j < nargs; j++) {
    memcpy(&u, storage[j], 4);
    if (u != GUARD) { printf("FAIL %s: before buffer %d\n", name, j); bad++; }
    memcpy(&u, storage[j] + sizes[j] + 1, 4);
    if (u != GUARD) { printf("FAIL %s: past buffer %d\n", name, j); bad++; }
    if (bits[j] && sizes[j] && memcmp(storage[j]+1, bits[j], sizes[j]*4)) {
      printf("FAIL %s: input %d modified\n", name, j); bad++;
    }
  }
  j = nargs - 1;
  for (i = 0; i < sizes[j]; i++) {
    memcpy(&u, storage[j] + i + 1, 4);
    if (!same_bits(u, expect[i])) {
      if (bad < 4) printf("FAIL %s: out[%lu] = 0x%08x expected 0x%08x\n", name, i, (unsigned)u, (unsigned)expect[i]);
      bad++;
    }
  }
  return bad;
}

static void record(const char *name, int bad) {
  if (bad) {
    failed++;
  } else {
    passed++;
    printf("ok %s\n", name);
  }
  fflush(stdout);
}
)";

static const char *harness_prelude = R"(
void *ih_k;
float *ih_a[16];
uint64_t ih_save[9], ih_rsp[2], ih_gin[8], ih_gout[8], ih_xin[10], ih_xout[10];
unsigned char ih_xsave[160];

static void seed_harness(void) {
  int j;
  for (j = 0; j < 8; j++) ih_gin[j] = 0x5a5a000000000000ull + 0x0101010101ull * (uint64_t)(j + 1);
  for (j = 0; j < 10; j++) ih_xin[j] = 0x3ff0000000000000ull + 0x1111ull * (uint64_t)(j + 1);
}

static int verify_abi(const char *name, const char *const *regs, int ngpr, int nxmm) {
  int bad = 0, j;
  for (j = 0; j < ngpr; j++)
    if (ih_gout[j] != ih_gin[j]) { printf("FAIL %s: callee-saved %%%s clobbered\n", name, regs[j]); bad++; }
  for (j = 0; j < nxmm; j++)
    if (ih_xout[j] != ih_xin[j]) { printf("FAIL %s: callee-saved %%xmm%d clobbered\n", name, j + 6); bad++; }
  if (ih_rsp[0] != ih_rsp[1]) { printf("FAIL %s: stack pointer not restored\n", name); bad++; }
  return bad;
}
)";

static bool write_text(const std::filesystem::path &path, const std::string &text) {
  std::ofstream file(path, std::ios::binary);
  file << text;
  file.close();
  if (!file) {
    std::cout << "FAIL cannot write " << path.string() << "\n";
    failures++;
    return false;
  }
  return true;
}

// Returns false when the bindings cannot drive a call (wrong count, or an
// input that is not one of the case's tensors).
static bool check_bindings(const NumericCase &c, const Tensors &inputs,
                           const GeneratedKernel &k, const std::string &tag) {
  int before = failures;
  auto expected = c.ref(c.inputs);
  check(k.bindings.size() >= inputs.size() + 1, tag + ": missing bindings");
  std::vector<int> seen(inputs.size(), 0);
  for (size_t i = 0; i < k.bindings.size(); i++) {
    const auto &b = k.bindings[i];
    bool last = i + 1 == k.bindings.size();
    check(b.argument_index == i, tag + ": argument indices are not contiguous");
    check(last ? b.role == BufferRole::Output : b.role != BufferRole::Output,
          tag + ": output must be last");
    check(b.dtype == Dtype::FLOAT, tag + ": dtype");
    size_t numel = host_count(b.shape);
    check(b.numel == numel && b.byte_size == numel * sizeof(float), tag + ": size metadata");
    if (b.role != BufferRole::Input) {
      check(!b.input, tag + ": scratch/output has input owner");
      if (last) check(b.shape == expected.shape, tag + ": output shape");
      continue;
    }
    bool found = false;
    for (size_t j = 0; j < inputs.size(); j++) {
      if (b.input.get() == inputs[j].get()) {
        seen[j]++;
        check(b.shape == c.inputs[j].shape, tag + ": input shape");
        found = true;
      }
    }
    check(found, tag + ": binding " + std::to_string(i) +
                     " is not one of the case inputs");
  }
  for (size_t j = 0; j < inputs.size(); j++)
    check(seen[j] == 1, tag + ": input " + std::to_string(j) + " bound " +
                            std::to_string(seen[j]) + " times");
  check(contains(k.source, k.kernel_name), tag + ": source lacks kernel name");
  return failures == before;
}

static void emit_case(Group &g, const NumericCase &c, bool optimize,
                      const std::filesystem::path &root) {
  std::string name = c.name + (optimize ? "_opt" : "_noopt");
  std::string tag = g.dir + "/" + name;
  Tensors inputs;
  for (const auto &input : c.inputs)
    inputs.push_back(array(input.shape, input.values));
  GeneratedKernel k;
  try {
    k = generate(c.build(inputs), options_for(g.backend, name, optimize, g.abi));
  } catch (const std::exception &e) {
    check(false, tag + ": generate threw: " + e.what());
    return;
  }
  check(k.kernel_name == name && k.backend == g.backend,
        tag + ": kernel name/backend metadata");
  if (g.backend == genType::ASM)
    check(k.x86_abi == g.abi, tag + ": x86_abi metadata");
  check(k.bindings.size() <= 16, tag + ": fixture supports at most 16 arguments");
  if (!check_bindings(c, inputs, k, tag) || k.bindings.size() > 16)
    return;
  if (!write_text(root / g.dir / (name + g.ext), k.source))
    return;
  g.kernels++;

  auto expected = c.ref(c.inputs);
  auto &expect = expected.values;
  size_t nargs = k.bindings.size();
  std::string attr = is_asm(g) ? abi_attribute(g.abi) : "";
  g.decls << attr << "void " << name << "(";
  for (size_t i = 0; i < nargs; i++)
    g.decls << (i ? ", " : "") << "float *";
  g.decls << ");\n";

  auto &b = g.body;
  b << "  {\n";
  b << "    static const uint32_t e[] = " << hex_list(expect) << ";\n";
  std::vector<std::string> bit_names;
  for (size_t i = 0; i < nargs; i++) {
    const auto &binding = k.bindings[i];
    std::string bit = "0";
    if (binding.role == BufferRole::Input) {
      size_t j = 0;
      while (binding.input.get() != inputs[j].get()) j++;
      bit = "i" + std::to_string(i);
      b << "    static const uint32_t " << bit << "[] = " << hex_list(c.inputs[j].values) << ";\n";
    }
    bit_names.push_back(bit);
    b << "    static float b" << i << "[" << binding.numel + 2 << "];\n";
  }
  b << "    float *storage[] = {";
  for (size_t i = 0; i < nargs; i++) b << (i ? ", " : "") << "b" << i;
  b << "};\n    float *args[] = {";
  for (size_t i = 0; i < nargs; i++)
    b << (i ? ", " : "") << (k.bindings[i].numel ? "b" + std::to_string(i) + "+1" : "NULL");
  b << "};\n    const uint32_t *bits[] = {";
  for (size_t i = 0; i < nargs; i++) b << (i ? ", " : "") << bit_names[i];
  b << "};\n    const unsigned long sizes[] = {";
  for (size_t i = 0; i < nargs; i++) b << (i ? ", " : "") << k.bindings[i].numel << "ul";
  b << "};\n";
  std::string verify_call = "verify(\"" + name + "\", storage, bits, sizes, " + std::to_string(nargs) + ", e)";
  b << "    prepare(storage, bits, sizes, " << nargs << ");\n";
  b << "    " << name << "(";
  for (size_t i = 0; i < nargs; i++)
    b << (i ? ", " : "") << "args[" << i << "]";
  b << ");\n";
  b << "    record(\"" << name << "\", " << verify_call << ");\n";
  b << "    prepare(storage, bits, sizes, " << nargs << ");\n";
  b << "    " << name << "(";
  for (size_t i = 0; i < nargs; i++)
    b << (i ? ", " : "") << "args[" << i << "]";
  b << ");\n";
  b << "    record(\"" << name << "[repeat]\", " << verify_call << ");\n";
  if (is_asm(g)) {
    g.harness_arities.insert(nargs);
    auto regs = callee_saved(g.abi);
    b << "    prepare(storage, bits, sizes, " << nargs << ");\n";
    b << "    ih_k = (void *)" << name << ";\n";
    for (size_t i = 0; i < nargs; i++)
      b << "    ih_a[" << i << "] = args[" << i << "];\n";
    b << "    harness_" << nargs << "();\n";
    b << "    record(\"" << name << "[abi]\", " << verify_call
      << " + verify_abi(\"" << name << "\", saved_regs, " << regs.size() << ", "
      << (g.abi == X86ABI::Windows ? 10 : 0) << "));\n";
  }
  b << "  }\n";
}

static void write_driver(Group &g, const std::filesystem::path &root) {
  std::ostringstream d;
  d << driver_prelude;
  if (is_asm(g)) {
    d << harness_prelude;
    auto regs = callee_saved(g.abi);
    d << "static const char *const saved_regs[] = {";
    for (size_t i = 0; i < regs.size(); i++)
      d << (i ? ", " : "") << "\"" << regs[i] << "\"";
    d << "};\n";
    for (size_t n : g.harness_arities)
      d << harness_function(g.abi, n);
  }
  d << "\n" << g.decls.str() << "\nint main(void) {\n";
  if (is_asm(g))
    d << "  seed_harness();\n";
  d << g.body.str();
  d << "  printf(\"%d passed, %d failed\\n\", passed, failed);\n"
       "  return failed != 0;\n}\n";
  write_text(root / g.dir / "driver.c", d.str());
}

static void write_artifacts(const std::filesystem::path &root) {
  std::vector<Group> groups(4);
  groups[0].dir = "c";
  groups[0].backend = genType::C;
  groups[0].ext = ".c";
  groups[1].dir = "asm-windows";
  groups[1].backend = genType::ASM;
  groups[1].abi = X86ABI::Windows;
  groups[1].ext = ".s";
  groups[2].dir = "asm-sysv";
  groups[2].backend = genType::ASM;
  groups[2].abi = X86ABI::SystemV;
  groups[2].ext = ".s";
  groups[3].dir = "llvm";
  groups[3].backend = genType::LLVM;
  groups[3].ext = ".ll";
  for (auto &g : groups) {
    if (g.backend != genType::ASM)
      g.abi = native_x86_abi;
    std::filesystem::remove_all(root / g.dir);
    std::filesystem::create_directories(root / g.dir);
  }
  auto cases = numeric_cases();
  for (const auto &c : cases)
    for (bool optimize : {true, false})
      for (auto &g : groups)
        emit_case(g, c, optimize, root);
  for (auto &g : groups) {
    write_driver(g, root);
    std::cout << "artifacts " << g.dir << ": " << g.kernels << " kernels\n";
  }
}

// ---------------------------------------------------------------------------
// In-process tests.

static void test_binding_metadata() {
  auto a = tensor({2, 3}, {1, 2, 3, 4, 5, 6});
  auto b = tensor({2, 3}, {6, 5, 4, 3, 2, 1});
  auto c = tensor({2, 3}, {0, 1, 0, 1, 0, 1});
  for (genType backend : {genType::C, genType::LLVM, genType::ASM}) {
    for (bool optimize : {true, false}) {
      std::string tag = "metadata " + backend_name(backend) +
                        (optimize ? " opt" : " noopt");
      auto k = generate(a * b + c, options_for(backend, "meta", optimize));
      check(k.bindings.size() == 4, tag + ": binding count");
      if (k.bindings.size() != 4)
        continue;
      std::set<const Tensor *> bound;
      for (size_t i = 0; i < 3; i++)
        bound.insert(k.bindings[i].input.get());
      check(bound == std::set<const Tensor *>{a.get(), b.get(), c.get()},
            tag + ": inputs are a, b, c");
      const auto &out = k.bindings[3];
      check(out.role == BufferRole::Output && out.argument_index == 3 &&
                out.input == nullptr && out.shape == std::vector<int>{2, 3} &&
                out.numel == 6 && out.byte_size == 24,
            tag + ": output binding");
    }
  }
}

static void test_binding_ownership() {
  std::weak_ptr<Tensor> weak_a, weak_out;
  GeneratedKernel k;
  {
    auto a = tensor({3}, {1.5f, 2.5f, 3.5f});
    auto out = a * tensor(2.0f);
    weak_a = a;
    weak_out = out;
    k = generate(out);
  }
  check(!weak_a.expired(), "ownership: binding keeps its input Tensor alive");
  check(weak_out.expired(), "ownership: output expression is not retained");
  if (!k.bindings.empty() && k.bindings[0].input) {
    auto data = std::get<float *>(k.bindings[0].input->data);
    check(data && data[2] == 3.5f, "ownership: input data readable");
  }
  k = GeneratedKernel{};
  check(weak_a.expired(), "ownership: input released with the kernel "
                          "(no hidden cache keeps it)");
}

static void test_no_unsafe_elimination() {
  auto a = tensor({3}, {1, 2, 3});
  auto b = tensor({3}, {4, 5, 6});
  struct Expect {
    std::string name;
    TensorPtr expr;
    size_t inputs;
  };
  std::vector<Expect> expectations = {
      {"a*0", a * tensor(0.0f), 1},  {"0*a", tensor(0.0f) * a, 1},
      {"a-a", a - a, 1},             {"a/a", a / a, 1},
      {"a+0", a + tensor(0.0f), 1},  {"a+a", a + a, 1},
      {"(a+b)*(a+b)", (a + b) * (a + b), 2},
      {"b*0+a", b * tensor(0.0f) + a, 2},
  };
  for (const auto &e : expectations) {
    for (bool optimize : {true, false}) {
      auto k = generate(e.expr, options_for(genType::C, "k", optimize));
      check(k.bindings.size() == e.inputs + 1,
            "elimination: " + e.name + (optimize ? " opt" : " noopt") +
                " keeps " + std::to_string(e.inputs) + " input(s), got " +
                std::to_string(k.bindings.size() - 1));
    }
  }
}

static Linearizer linearize_tensor(const TensorPtr &t, bool optimize = true) {
  ComputationGraph cg;
  auto root = cg.lower(t);
  if (optimize)
    cg.optimize(root);
  Linearizer lin;
  lin.linearize(root);
  return lin;
}

static void test_generator_reuse() {
  auto a = tensor({4}, {1, 2, 3, 4});
  auto b = tensor({4}, {5, 6, 7, 8});
  auto out = (a * b) + a;
  for (genType backend : {genType::C, genType::LLVM, genType::ASM}) {
    std::string tag = "reuse " + backend_name(backend);
    auto first = generate(out, options_for(backend, "k"));
    generate(a - b, options_for(backend, "other"));
    auto second = generate(out, options_for(backend, "k"));
    check(first.source == second.source, tag + ": repeated generate is stable");
    bool same_bindings = first.bindings.size() == second.bindings.size();
    for (size_t i = 0; same_bindings && i < first.bindings.size(); i++)
      same_bindings = first.bindings[i].input == second.bindings[i].input;
    check(same_bindings, tag + ": repeated generate binds the same inputs");
  }
  auto unopt_before = generate(out, options_for(genType::C, "k", false));
  generate(out, options_for(genType::C, "k", true));
  auto unopt_after = generate(out, options_for(genType::C, "k", false));
  check(unopt_before.source == unopt_after.source,
        "reuse: optimizing does not mutate the Tensor graph");

  auto lin_a = linearize_tensor(out);
  auto lin_b = linearize_tensor(a / b - tensor(3.0f));
  CodegenC c;
  CodegenLLVM llvm;
  CodegenX86 x86;
  std::string c1 = c.generate(lin_a, "ka"), l1 = llvm.generate(lin_a, "ka"),
              x1 = x86.generate(lin_a, "ka");
  c.generate(lin_b, "kb");
  llvm.generate(lin_b, "kb");
  x86.generate(lin_b, "kb");
  check(c.generate(lin_a, "ka") == c1, "reuse: CodegenC object reusable");
  check(llvm.generate(lin_a, "ka") == l1, "reuse: CodegenLLVM object reusable");
  check(x86.generate(lin_a, "ka") == x1, "reuse: CodegenX86 object reusable");
  check(CodegenC().generate(lin_a, "ka") == c1,
        "reuse: reused CodegenC matches a fresh one");
}

static void test_kernel_names() {
  auto a = tensor({2}, {1, 2});
  for (genType backend : {genType::C, genType::LLVM, genType::ASM}) {
    // main: the generated void function cannot be a hosted C entry point.
    for (const char *bad : {"", "1abc", "a-b", "a b", "a;b", "k()", "a.b",
                            "x\n", "caf\xc3\xa9", "main"}) {
      expect_throw([&] { generate(a + a, options_for(backend, bad)); },
                   "names: " + backend_name(backend) + " rejects '" + bad + "'");
    }
    // Names that match renderer-internal identifiers are still valid C.
    for (const char *good : {"_k1", "forward_pass", "K", "output", "tmp0", "i5"}) {
      try {
        auto k = generate(a + a, options_for(backend, good));
        check(k.kernel_name == good && contains(k.source, good),
              "names: " + backend_name(backend) + " uses '" + good + "'");
      } catch (const std::exception &e) {
        check(false, "names: " + backend_name(backend) + " rejected '" + good +
                         "': " + e.what());
      }
    }
  }
}

static void test_unsupported_options() {
  auto a = tensor({2}, {1, 2});
  expect_throw([&] { generate(a + a, options_for(static_cast<genType>(99), "k")); },
               "options: unknown backend");
  expect_throw(
      [&] {
        generate(a + a, options_for(genType::ASM, "k", true,
                                    static_cast<X86ABI>(7)));
      },
      "options: unknown x86 ABI");
  expect_throw([&] { generate(nullptr); }, "options: null output tensor");
}

static void test_invalid_shapes() {
  using Make = std::function<TensorPtr()>;
  std::vector<std::pair<std::string, Make>> bad = {
      {"[3]+[2]", [] { return tensor({3}, {1, 2, 3}) + tensor({2}, {1, 2}); }},
      {"[2,3]+[3,2]",
       [] {
         return array({2, 3}, std::vector<float>(6, 1)) +
                array({3, 2}, std::vector<float>(6, 1));
       }},
      {"negative dims [-1,-1]", [] { return tensor({-1, -1}, {7}); }},
      {"negative dim [-1]", [] { return tensor({-1}, {}); }},
      {"data size mismatch", [] { return tensor({2}, {1}); }},
      // A 32-bit product of 65536*65536 wraps to 0 and would accept no data.
      {"count overflow [65536,65536]", [] { return tensor({65536, 65536}, {}); }},
      // A 64-bit product wraps to 0 here.
      {"count overflow [65536]*4",
       [] { return tensor({65536, 65536, 65536, 65536}, {}); }},
      {"count overflow with zero dim [0,65536,65536]",
       [] { return tensor({0, 65536, 65536}, {}); }},
  };
  for (auto &[name, make] : bad)
    expect_throw([&] { generate(make()); }, "shapes: rejects " + name);
}

static void test_feature_validation() {
  auto a = tensor({2, 3}, {1, 2, 3, 4, 5, 6});
  for (auto axes : {std::vector<int>{2}, std::vector<int>{-3},
                    std::vector<int>{0, 0}, std::vector<int>{1, -1}})
    expect_throw([&] { generate(sum(a, axes)); }, "reduce invalid axes");
  expect_throw([&] { generate(reduce(a, static_cast<ReduceKind>(99))); },
               "reduce invalid kind");
  for (ReduceKind kind : {ReduceKind::Min, ReduceKind::Max})
    expect_throw([&] { generate(reduce(tensor({0, 3}, {}), kind, std::vector<int>{0})); },
                 "reduce empty min/max domain");
  expect_throw([&] { generate(matmul(tensor(2.0f), a)); }, "matmul scalar lhs");
  expect_throw([&] { generate(matmul(a, tensor(2.0f))); }, "matmul scalar rhs");
  expect_throw([&] { generate(matmul(a, a)); }, "matmul K mismatch");
  expect_throw([&] {
    generate(matmul(array({2, 2, 3}, std::vector<float>(12)),
                    array({3, 3, 2}, std::vector<float>(18))));
  }, "matmul incompatible batch");
  expect_throw([&] { generate(tensor({0}, {}) + tensor({2}, {1, 2})); },
               "broadcast zero versus non-one");
  for (bool optimize : {false, true}) {
    auto r = sum(a, {1});
    r->reduction.axes = {2};
    expect_throw([&] { generate(r, options_for(genType::C, "mutated", optimize)); },
                 "reduce mutated axes validated");
    auto m = matmul(a, tensor({3, 2}, {1, 2, 3, 4, 5, 6}));
    m->shape = {6};
    expect_throw([&] { generate(m, options_for(genType::C, "mutated", optimize)); },
                 "matmul mutated output shape validated");
  }
}

static void test_unsupported_tensor_graphs() {
  expect_throw(
      [] {
        auto t = tensor(42.0f);
        t->op = Op::DEFINE_ACC;
        generate(t);
      },
      "graph: unsupported Tensor op");
  expect_throw(
      [] {
        auto a = tensor({3}, {1, 2, 3});
        a->op = Op::LOAD;
        generate(a);
      },
      "graph: ARRAY relabelled as LOAD");
  expect_throw(
      [] {
        auto a = tensor({3}, {1, 2, 3});
        a->shape = {4};
        generate(a + a);
      },
      "graph: ARRAY whose shape no longer matches its data");
  expect_throw(
      [] {
        auto a = tensor({2, 2}, {1, 2, 3, 4});
        a->strides = {1, 2};
        generate(a + a);
      },
      "graph: non-contiguous ARRAY strides");
  expect_throw(
      [] {
        auto a = tensor({2}, {1, 2});
        auto e = a + a;
        e->src.pop_back();
        generate(e);
      },
      "graph: binary op with one source");
  expect_throw(
      [] {
        auto a = tensor({2}, {1, 2});
        auto e = a + a;
        e->src[1] = nullptr;
        generate(e);
      },
      "graph: null source");
  {
    auto a = tensor({2}, {1, 2});
    auto e = a + a;
    e->src[0] = e;
    expect_throw([&] { generate(e); }, "graph: cyclic Tensor graph");
    e->src.clear();
  }
}

// The single-loop program for a + b over shape [4], freshly built so each
// mutation starts from valid IR.
static Linearizer valid_program() {
  return linearize_tensor(tensor({4}, {1, 2, 3, 4}) + tensor({4}, {5, 6, 7, 8}),
                          false);
}

static void renumber(Linearizer &lin) {
  for (size_t i = 0; i < lin.iops.size(); i++)
    lin.iops[i]->id = static_cast<int>(i);
}

static IOpPtr find_op(Linearizer &lin, Op op, int skip = 0) {
  for (auto &u : lin.iops)
    if (u->op == op && skip-- == 0)
      return u;
  return nullptr;
}

static size_t index_of(Linearizer &lin, Op op) {
  for (size_t i = 0; i < lin.iops.size(); i++)
    if (lin.iops[i]->op == op)
      return i;
  return lin.iops.size();
}

static void test_ir_validation() {
  {
    auto lin = valid_program();
    check(find_op(lin, Op::LOOP) && find_op(lin, Op::ENDLOOP) &&
              find_op(lin, Op::ADD) && find_op(lin, Op::STORE),
          "ir: reference program has LOOP/ADD/STORE/ENDLOOP");
    if (auto loop = find_op(lin, Op::LOOP))
      check(loop->dtype == Dtype::INT, "ir: LOOP index dtype is INT");
    for (auto &u : lin.iops)
      if (u->op == Op::LOAD || u->op == Op::ADD || u->op == Op::STORE)
        check(u->dtype == Dtype::FLOAT, "ir: values are FLOAT");
    try {
      CodegenC().generate(lin, "k");
      CodegenLLVM().generate(lin, "k");
      CodegenX86().generate(lin, "k");
      CodegenX86(X86ABI::SystemV).generate(lin, "k");
      check(true, "ir: renderers accept the linearizer's program");
    } catch (const std::exception &e) {
      check(false, std::string("ir: valid program rejected: ") + e.what());
      return;
    }
  }

  using Mutation = std::function<void(Linearizer &)>;
  std::vector<std::pair<std::string, Mutation>> mutations = {
      {"unsupported op",
       [](Linearizer &l) {
         auto u = std::make_shared<IOp>();
         u->op = Op::DEFINE_ACC;
         u->dtype = Dtype::FLOAT;
         u->arg = 0.0f;
         l.iops.insert(l.iops.begin() + index_of(l, Op::STORE), u);
         renumber(l);
       }},
      {"nested loop",
       [](Linearizer &l) {
         size_t at = index_of(l, Op::LOOP) + 1;
         auto bound = std::make_shared<IOp>();
         bound->op = Op::CONST;
         bound->dtype = Dtype::INT;
         bound->arg = 2;
         auto inner = std::make_shared<IOp>();
         inner->op = Op::LOOP;
         inner->dtype = Dtype::INT;
         inner->arg = 0;
         inner->src = {bound};
         auto end = std::make_shared<IOp>();
         end->op = Op::ENDLOOP;
         end->dtype = Dtype::FLOAT;
         l.iops.insert(l.iops.begin() + at, {bound, inner});
         l.iops.insert(l.iops.begin() + index_of(l, Op::ENDLOOP), end);
         renumber(l);
       }},
      {"undefined operand",
       [](Linearizer &l) {
         auto ghost = std::make_shared<IOp>();
         ghost->op = Op::CONST;
         ghost->dtype = Dtype::FLOAT;
         ghost->arg = 1.0f;
         ghost->id = 1000;
         find_op(l, Op::ADD)->src[1] = ghost;
       }},
      {"operand used before definition",
       [](Linearizer &l) {
         size_t add = index_of(l, Op::ADD);
         std::swap(l.iops[add], l.iops[add - 1]);
         renumber(l);
       }},
      {"missing ENDLOOP",
       [](Linearizer &l) {
         l.iops.erase(l.iops.begin() + index_of(l, Op::ENDLOOP));
         renumber(l);
       }},
      {"unmatched ENDLOOP",
       [](Linearizer &l) {
         auto end = std::make_shared<IOp>();
         end->op = Op::ENDLOOP;
         end->dtype = Dtype::FLOAT;
         l.iops.push_back(end);
         renumber(l);
       }},
      {"ADD with one source",
       [](Linearizer &l) { find_op(l, Op::ADD)->src.pop_back(); }},
      {"null source", [](Linearizer &l) { find_op(l, Op::ADD)->src[0] = nullptr; }},
      {"sparse global index",
       [](Linearizer &l) { find_op(l, Op::DEFINE_GLOBAL, 2)->arg = 7; }},
      {"duplicate ids",
       [](Linearizer &l) { find_op(l, Op::ADD)->id = find_op(l, Op::LOAD)->id; }},
      {"FLOAT loop bound",
       [](Linearizer &l) {
         auto bound = find_op(l, Op::LOOP)->src[0];
         bound->dtype = Dtype::FLOAT;
         bound->arg = 4.0f;
       }},
      {"CONST FLOAT holding int",
       [](Linearizer &l) {
         auto c = std::make_shared<IOp>();
         c->op = Op::CONST;
         c->dtype = Dtype::FLOAT;
         c->arg = 3;
         auto add = find_op(l, Op::ADD);
         l.iops.insert(l.iops.begin() + index_of(l, Op::ADD), c);
         add->src[1] = c;
         renumber(l);
       }},
      {"storing the INT loop index",
       [](Linearizer &l) {
         auto store = find_op(l, Op::STORE);
         store->src[2] = find_op(l, Op::LOOP);
       }},
      {"no globals", [](Linearizer &l) { l.iops.clear(); }},
  };
  for (auto &[name, mutate] : mutations) {
    std::vector<std::pair<std::string, std::function<void(const Linearizer &)>>>
        renderers = {
            {"c", [](const Linearizer &l) { CodegenC().generate(l, "k"); }},
            {"llvm", [](const Linearizer &l) { CodegenLLVM().generate(l, "k"); }},
            {"asm", [](const Linearizer &l) { CodegenX86().generate(l, "k"); }},
        };
    for (auto &[rname, render] : renderers) {
      auto lin = valid_program();
      mutate(lin);
      expect_throw([&] { render(lin); }, "ir: " + rname + " rejects " + name);
    }
  }
}

static void test_lowering_lifetime() {
  {
    ComputationGraph cg;
    auto s = tensor(3.0f);
    auto first = cg.lower(s);
    check(std::get<float>(first->arg) == 3.0f, "lifetime: lowered constant");
    s->data = 4.0f;
    cg.clear();
    auto fresh = cg.lower(s);
    check(std::holds_alternative<float>(fresh->arg) &&
              std::get<float>(fresh->arg) == 4.0f,
          "lifetime: clear() forgets lowered Tensors");
    check(cg.lowered.size() == 1, "lifetime: only the re-lowered Tensor cached");
  }
  {
    std::weak_ptr<IOp> retained;
    {
      ComputationGraph temp;
      retained = temp.lower(tensor(123.0f));
    }
    check(retained.expired(), "lifetime: lowered IR freed with its graph");
  }
  {
    auto a = tensor({2}, {1, 2});
    auto c = tensor(3.0f);
    auto out = a * c;
    auto before = generate(out).source;
    c->data = 5.0f;
    auto after = generate(out).source;
    check(before != after, "lifetime: generate sees mutated constants");
  }
}

// Each Tensor below dies before the next is made, so the allocator hands its
// address to the next one. A lowering cache keyed by address alone returns
// the dead Tensor's IR.
static void test_lowering_address_reuse() {
  ComputationGraph cg;
  for (int i = 0; i < 10000; i++) {
    auto r = cg.lower(tensor(static_cast<float>(i)));
    if (!std::holds_alternative<float>(r->arg) ||
        std::get<float>(r->arg) != static_cast<float>(i)) {
      check(false, "address reuse: lower(tensor(" + std::to_string(i) +
                       ".0f)) returned a different constant");
      break;
    }
  }
  auto a = tensor({2}, {1, 2});
  for (int i = 0; i < 10000; i++) {
    auto r = cg.lower(a * tensor(static_cast<float>(i)));
    bool ok = r->op == Op::MUL && r->src.size() == 2 && r->src[1] &&
              std::holds_alternative<float>(r->src[1]->arg) &&
              std::get<float>(r->src[1]->arg) == static_cast<float>(i);
    if (!ok) {
      check(false, "address reuse: lower(a * tensor(" + std::to_string(i) +
                       ".0f)) returned another expression's IR");
      break;
    }
  }
  check(true, "address reuse: 20000 lowerings on one graph");
}

static std::vector<float> interpret(const Linearizer &lin, size_t numel);

// Tensor::src is public, so whether a scalar broadcasts must follow its
// current sources, not the ones it was built from.
static void test_rewired_constness() {
  for (bool left : {true, false}) {
    std::string tag = std::string("rewire ") + (left ? "s+x" : "x+s") + ": ";
    auto x = tensor({2}, {4.0f, 5.0f});
    auto bcast = [&](const TensorPtr &s) { return left ? s + x : x + s; };

    auto s = tensor({}, {1.0f}) + tensor(2.0f);
    check(bcast(s)->shape == x->shape, tag + "scalar ARRAY broadcasts");
    s->src[0] = tensor(1.0f);
    TensorPtr out;
    try {
      out = bcast(s);
    } catch (const std::exception &e) {
      check(false, tag + "rewired constant rejected: " + e.what());
    }
    if (out) {
      auto k = generate(out);
      check(k.bindings.size() == 2 && k.bindings[0].input == x &&
                k.bindings.back().shape == std::vector<int>{2},
            tag + "rewired constant broadcasts over x");
      for (bool optimize : {true, false}) {
        auto got = interpret(linearize_tensor(out, optimize), 2);
        check(got == std::vector<float>{7.0f, 8.0f},
              tag + "rewired constant value" + (optimize ? "" : " noopt"));
      }
    }

    auto c = tensor(1.0f) + tensor(2.0f);
    auto built = bcast(c);
    check(generate(built).bindings.size() == 2, tag + "constant broadcasts");
    c->src[0] = tensor({}, {1.0f});
    check(generate(built).bindings.size() == 3, tag + "rewired ARRAY retained");
    c->src[0] = tensor({3}, {1, 2, 3});
    expect_throw([&] { generate(built); }, tag + "incompatible mutated shape rejected");
  }
}

static void set_noopt(const char *value) {
#ifdef _WIN32
  _putenv_s("NOOPT", value ? value : "");
#else
  if (value)
    setenv("NOOPT", value, 1);
  else
    unsetenv("NOOPT");
#endif
}

static std::string capture_render(const TensorPtr &t, genType backend) {
  std::ostringstream captured;
  auto *old = std::cout.rdbuf(captured.rdbuf());
  try {
    t->render(backend);
  } catch (...) {
    std::cout.rdbuf(old);
    throw;
  }
  std::cout.rdbuf(old);
  return captured.str();
}

static void test_render_compat() {
  auto a = tensor({3}, {1, 2, 3});
  auto out = a * tensor(1.0f);
  auto opt = generate(out).source;
  auto noopt = generate(out, options_for(genType::C, "kernel", false)).source;
  check(opt != noopt, "render: optimization changes a*1 (test is meaningful)");

  set_noopt(nullptr);
  check(capture_render(out, genType::C) == opt, "render: prints generate() source");
  set_noopt("TRUE");
  check(capture_render(out, genType::C) == noopt,
        "render: NOOPT=TRUE prints the unoptimized kernel");
  check(generate(out).source == opt, "render: generate() ignores NOOPT");
  set_noopt(nullptr);
}

static void test_source_hygiene() {
  auto a = tensor({3}, {1, 2, 3});
  auto b = tensor({3}, {4, 5, 6});
  for (genType backend : {genType::C, genType::LLVM, genType::ASM}) {
    for (bool optimize : {true, false}) {
      auto src = lower_case(
          generate(a * b - a / tensor(3.0f), options_for(backend, "hyg", optimize))
              .source);
      for (const char *word : {"unknown", "%unk", "unhandled", "todo", "debug"})
        check(!contains(src, word), "hygiene: " + backend_name(backend) +
                                        " source contains '" + word + "'");
    }
  }

  float precise = bits_to_float(0x3f800001);
  auto llvm = lower_case(generate(tensor(precise) * a,
                                  options_for(genType::LLVM, "precise"))
                             .source);
  check(contains(llvm, "define void @precise("), "llvm: defines @precise");
  check(contains(llvm, "0x3ff0000020000000") ||
            contains(llvm, "1.00000011920928955078125"),
        "llvm: 0x3f800001 emitted exactly");
  for (float special : {std::numeric_limits<float>::infinity(),
                        std::numeric_limits<float>::quiet_NaN()}) {
    auto src = lower_case(generate(tensor(special) + a,
                                   options_for(genType::LLVM, "special"))
                              .source);
    check(!contains(src, " inf") && !contains(src, " nan") &&
              !contains(src, "-inf"),
          "llvm: nonfinite constants use hex encoding");
  }

  auto empty = tensor({0}, {});
  auto c_empty = generate(empty + empty, options_for(genType::C, "empty")).source;
  check(!contains(c_empty, "["), "empty: C kernel performs no indexing");
  auto ll_empty =
      generate(empty + empty, options_for(genType::LLVM, "empty")).source;
  check(!contains(ll_empty, "load ") && !contains(ll_empty, "store "),
        "empty: LLVM kernel has no loads or stores");
  auto asm_empty =
      generate(empty + empty, options_for(genType::ASM, "empty")).source;
  check(!contains(asm_empty, "movss"), "empty: asm kernel has no float moves");
}

// ---------------------------------------------------------------------------
// Deep graphs. CTest runs each case in its own process (--deep CASE DEPTH):
// a recursive walk or teardown overflows the stack and kills the process,
// which must not take the other suites with it. Results are checked by
// interpreting the linearized IR; the numeric suite already compiles every
// backend, so the 10k-operation sources are not compiled here.

// Executes lexical loops, index arithmetic, mutable accumulators and staged
// buffers. Bounds checks and poison initialization make missing scratch writes
// visible even when the final result happens to be zero.
static std::vector<float> interpret(const Linearizer &lin, size_t numel) {
  std::unordered_map<const IOp *, size_t> slot;
  std::vector<size_t> end(lin.iops.size()), stack;
  for (size_t i = 0; i < lin.iops.size(); i++) {
    slot[lin.iops[i].get()] = i;
    if (lin.iops[i]->op == Op::LOOP) stack.push_back(i);
    if (lin.iops[i]->op == Op::ENDLOOP) {
      if (stack.empty()) throw std::runtime_error("interpret: unmatched end");
      end[stack.back()] = i; stack.pop_back();
    }
  }
  std::vector<std::vector<float>> buffers;
  std::vector<std::vector<bool>> written;
  for (auto &spec : lin.buffer_specs) {
    size_t n = host_count(spec.shape);
    buffers.emplace_back(n, std::numeric_limits<float>::quiet_NaN());
    written.emplace_back(n, spec.role == BufferRole::Input);
    if (spec.role == BufferRole::Input && n) {
      auto t = spec.source->tensor;
      auto data = std::get<float *>(t->data);
      std::copy(data, data+n, buffers.back().begin());
    }
  }
  if (buffers.empty()) throw std::runtime_error("interpret: descriptors required");
  std::vector<float> f(lin.iops.size());
  std::vector<int64_t> v(lin.iops.size());
  for (size_t pc = 0; pc < lin.iops.size(); pc++) {
    const IOp &u = *lin.iops[pc];
    auto id = [&](size_t k) { return slot.at(u.src.at(k).get()); };
    auto in = [&](size_t k) { return f[id(k)]; };
    auto iv = [&](size_t k) { return v[id(k)]; };
    switch (u.op) {
    case Op::DEFINE_GLOBAL: v[pc] = std::get<int>(u.arg); break;
    case Op::CONST:
      if (u.dtype == Dtype::INT) v[pc] = std::get<int>(u.arg);
      else f[pc] = std::get<float>(u.arg);
      break;
    case Op::LOOP:
      v[pc] = std::get<int>(u.arg);
      if (v[pc] >= iv(0)) pc = end[pc];
      break;
    case Op::ENDLOOP: {
      size_t loop = id(0);
      if (++v[loop] < v[slot.at(lin.iops[loop]->src[0].get())]) pc = loop;
      break;
    }
    case Op::IADD: v[pc] = iv(0)+iv(1); break;
    case Op::IMUL: v[pc] = iv(0)*iv(1); break;
    case Op::IDIV: v[pc] = iv(0)/iv(1); break;
    case Op::IREM: v[pc] = iv(0)%iv(1); break;
    case Op::DEFINE_ACC: f[pc] = in(0); break;
    case Op::READ_ACC: f[pc] = in(0); break;
    case Op::WRITE_ACC: f[id(0)] = in(1); break;
    case Op::LOAD: {
      size_t b = static_cast<size_t>(iv(0)), x = static_cast<size_t>(iv(1));
      if (!written.at(b).at(x)) throw std::runtime_error("interpret: uninitialized scratch read");
      f[pc] = buffers.at(b).at(x); break;
    }
    case Op::STORE: {
      size_t b = static_cast<size_t>(iv(0)), x = static_cast<size_t>(iv(1));
      if (lin.buffer_specs.at(b).role == BufferRole::Input) throw std::runtime_error("interpret: input store");
      buffers.at(b).at(x) = in(2); written.at(b).at(x) = true; break;
    }
    case Op::ADD: f[pc] = in(0)+in(1); break;
    case Op::SUB: f[pc] = in(0)-in(1); break;
    case Op::MUL: f[pc] = in(0)*in(1); break;
    case Op::DIV: f[pc] = in(0)/in(1); break;
    case Op::MINIMUM: f[pc] = host_min(in(0),in(1)); break;
    case Op::MAXIMUM: f[pc] = host_max(in(0),in(1)); break;
    default: throw std::runtime_error("interpret: unexpected " + op_to_str(u.op));
    }
  }
  if (buffers.back().size() != numel) throw std::runtime_error("interpret: output size");
  for (bool w : written.back()) if (!w) throw std::runtime_error("interpret: output not written");
  return buffers.back();
}

static bool same_float(float got, float want) {
  return std::isnan(want) ? std::isnan(got) : bits_of(got) == bits_of(want);
}

static void test_numeric_ir() {
  for (const auto &c : numeric_cases()) {
    auto expected = c.ref(c.inputs);
    Tensors inputs;
    for (auto &h : c.inputs) inputs.push_back(array(h.shape, h.values));
    for (bool opt : {false, true}) {
      std::string tag = "IR/" + c.name + (opt ? "/opt" : "/noopt");
      auto out = c.build(inputs);
      check(out->shape == expected.shape, tag + ": shape");
      auto got = interpret(linearize_tensor(out, opt), expected.values.size());
      for (size_t i = 0; i < got.size(); i++)
        check(same_float(got[i], expected.values[i]), tag + ": value " + std::to_string(i));
    }
  }
}

static size_t arithmetic_ops(const Linearizer &lin) {
  size_t n = 0;
  for (auto &u : lin.iops)
    n += u->op == Op::ADD || u->op == Op::SUB || u->op == Op::MUL ||
         u->op == Op::DIV;
  return n;
}

// One chain step: + 0.5, * 0.75, - 0.25, / 1.25 in turn. No optimizer rule
// applies to these constants, and the values stay finite.
static TensorPtr chain_step(const TensorPtr &t, int i) {
  static const float c[] = {0.5f, 0.75f, 0.25f, 1.25f};
  switch (i % 4) {
  case 0: return t + tensor(c[0]);
  case 1: return t * tensor(c[1]);
  case 2: return t - tensor(c[2]);
  default: return t / tensor(c[3]);
  }
}

static float chain_step(float x, int i) {
  switch (i % 4) {
  case 0: return x + 0.5f;
  case 1: return x * 0.75f;
  case 2: return x - 0.25f;
  default: return x / 1.25f;
  }
}

static void deep_progress(const std::string &what) {
  std::cout << "deep: " << what << std::endl;
}

static void check_deep(const std::string &tag, const TensorPtr &out,
                       size_t inputs, bool optimize, size_t arithmetic,
                       const std::vector<float> &expect) {
  std::string mode = optimize ? " opt" : " noopt";
  {
    auto lin = linearize_tensor(out, optimize);
    check(arithmetic_ops(lin) == arithmetic,
          tag + mode + ": " + std::to_string(arithmetic_ops(lin)) +
              " arithmetic ops, expected " + std::to_string(arithmetic));
    check(lin.buffers.size() == inputs, tag + mode + ": input count");
    auto got = interpret(lin, expect.size());
    for (size_t e = 0; e < expect.size(); e++)
      check(same_float(got[e], expect[e]),
            tag + mode + ": element " + std::to_string(e) + " is " +
                std::to_string(got[e]) + ", expected " +
                std::to_string(expect[e]));
  }
  deep_progress(tag + mode + " linearized and interpreted");
  for (genType backend : {genType::C, genType::LLVM, genType::ASM}) {
    auto k = generate(out, options_for(backend, "deep", optimize));
    check(k.bindings.size() == inputs + 1 &&
              k.bindings.back().shape == out->shape &&
              contains(k.source, "deep"),
          tag + mode + ": " + backend_name(backend) + " kernel metadata");
    if (backend == genType::C) {
      // One "float tmpN = a OP b;" line per arithmetic op.
      size_t lines = 0;
      std::istringstream src(k.source);
      for (std::string line; std::getline(src, line);)
        lines += contains(line, "float tmp") &&
                 (contains(line, " + ") || contains(line, " - ") ||
                  contains(line, " * ") || contains(line, " / "));
      check(lines == arithmetic, tag + mode + ": C source has " +
                                     std::to_string(lines) +
                                     " arithmetic statements");
    }
    deep_progress(tag + mode + " generated " + backend_name(backend));
  }
}

static void deep_array_chain(int depth) {
  std::vector<float> x = {1.5f, -2.0f, 0.25f, 3000.0f};
  std::vector<float> expect = x;
  for (int i = 0; i < depth; i++)
    for (auto &v : expect)
      v = chain_step(v, i);
  std::weak_ptr<Tensor> leaf;
  {
    auto in = array({4}, x);
    leaf = in;
    TensorPtr y = in;
    for (int i = 0; i < depth; i++)
      y = chain_step(y, i);
    in.reset();
    deep_progress("built");
    check_deep("array_chain", y, 1, true, depth, expect);
    check_deep("array_chain", y, 1, false, depth, expect);
  }
  check(leaf.expired(), "array_chain: Tensor chain freed");
  deep_progress("destroyed");
}

static void deep_scalar_chain(int depth) {
  float expect = 1.0f;
  for (int i = 0; i < depth; i++)
    expect = chain_step(expect, i);
  {
    TensorPtr s = tensor(1.0f);
    for (int i = 0; i < depth; i++)
      s = chain_step(s, i);
    deep_progress("built");
    // Optimized, the whole chain folds to one constant.
    check_deep("scalar_chain", s, 0, true, 0, {expect});
    check_deep("scalar_chain", s, 0, false, depth, {expect});
  }
  deep_progress("destroyed");
}

// Every node uses the two before it (b_{n+1} = b_n - b_{n-1}), so a walk
// without memoization visits exponentially many paths.
static TensorPtr fibonacci_dag(const TensorPtr &p, const TensorPtr &q,
                               int depth) {
  TensorPtr a = p, b = q;
  for (int i = 0; i < depth; i++) {
    auto c = b - a;
    a = b;
    b = c;
  }
  return b;
}

static void deep_shared_dag(int depth) {
  std::vector<float> p = {1.5f, -0.1f, 7.0f}, q = {0.3f, 2.0f, -3.25f};
  std::vector<float> expect(3);
  for (size_t e = 0; e < 3; e++) {
    float a = p[e], b = q[e];
    for (int i = 0; i < depth; i++) {
      float c = b - a;
      a = b;
      b = c;
    }
    expect[e] = b;
  }
  std::weak_ptr<Tensor> leaf;
  {
    auto pt = array({3}, p), qt = array({3}, q);
    leaf = pt;
    auto out = fibonacci_dag(pt, qt, depth);
    pt.reset();
    qt.reset();
    deep_progress("built");
    check_deep("shared_dag", out, 2, true, depth, expect);
  }
  check(leaf.expired(), "shared_dag: Tensor DAG freed");
  deep_progress("destroyed");
}

// Builds and drops graphs that were never generated.
static void deep_tensor_teardown(int depth) {
  std::weak_ptr<Tensor> leaf;
  {
    auto in = tensor({2}, {1, 2});
    leaf = in;
    TensorPtr y = in;
    in.reset();
    for (int i = 0; i < depth; i++)
      y = chain_step(y, i);
    deep_progress("built array chain");
  }
  check(leaf.expired(), "tensor_teardown: array chain freed");
  deep_progress("destroyed array chain");
  {
    TensorPtr s = tensor(1.0f);
    leaf = s;
    for (int i = 0; i < depth; i++)
      s = chain_step(s, i);
    deep_progress("built scalar chain");
  }
  check(leaf.expired(), "tensor_teardown: scalar chain freed");
  deep_progress("destroyed scalar chain");
  {
    auto p = tensor({2}, {1, 2});
    leaf = p;
    auto out = fibonacci_dag(p, tensor({2}, {3, 4}), depth);
    p.reset();
    deep_progress("built shared DAG");
  }
  check(leaf.expired(), "tensor_teardown: shared DAG freed");
  deep_progress("destroyed shared DAG");
}

static IOpPtr raw_iop(Op op, std::vector<IOpPtr> src = {}) {
  auto u = std::make_shared<IOp>();
  u->op = op;
  u->dtype = Dtype::FLOAT;
  u->arg = op == Op::CONST ? Args{1.0f} : Args{0};
  u->src = std::move(src);
  return u;
}

// IOp graphs built by hand, the shapes lowering and linearizing produce.
static void deep_iop_teardown(int depth) {
  std::weak_ptr<IOp> leaf;
  {
    IOpPtr c = raw_iop(Op::CONST), cur = c;
    leaf = c;
    c.reset();
    for (int i = 0; i < depth; i++)
      cur = raw_iop(Op::ADD, {cur, cur});
    deep_progress("built chain");
  }
  check(leaf.expired(), "iop_teardown: chain freed");
  deep_progress("destroyed chain");
  {
    // A flat program: the vector releases its elements first to last, so
    // the last op's operands are the only owners left of everything before.
    std::vector<IOpPtr> program{raw_iop(Op::CONST)};
    leaf = program[0];
    for (int i = 0; i < depth; i++)
      program.push_back(raw_iop(Op::MUL, {program.back(), program[0]}));
    deep_progress("built flat program");
  }
  check(leaf.expired(), "iop_teardown: flat program freed");
  deep_progress("destroyed flat program");
}

struct DeepCase {
  const char *name;
  void (*fn)(int depth);
};

static const DeepCase deep_cases[] = {
    {"array_chain", deep_array_chain},
    {"scalar_chain", deep_scalar_chain},
    {"shared_dag", deep_shared_dag},
    {"tensor_teardown", deep_tensor_teardown},
    {"iop_teardown", deep_iop_teardown},
};

static int run_deep(const std::string &name, int depth) {
  std::cout << std::unitbuf;
  for (const auto &c : deep_cases) {
    if (name != c.name)
      continue;
    deep_progress(name + " depth " + std::to_string(depth));
    try {
      c.fn(depth);
    } catch (const std::exception &e) {
      check(false, name + ": unexpected exception: " + e.what());
    }
    std::cout << checks - failures << " checks passed, " << failures
              << " failed\n";
    return failures != 0;
  }
  std::cerr << "intellect_tests: unknown deep case '" << name << "'\n";
  return 2;
}

struct TestCase {
  const char *name;
  void (*fn)();
};

int main(int argc, char **argv) {
  std::string artifacts;
  if (argc == 4 && std::string(argv[1]) == "--deep") {
    int depth = std::atoi(argv[3]);
    if (depth > 0)
      return run_deep(argv[2], depth);
  }
  for (int i = 1; i < argc; i++) {
    std::string arg = argv[i];
    if (arg == "--artifacts" && i + 1 < argc) {
      artifacts = argv[++i];
    } else {
      std::cerr << "usage: intellect_tests [--artifacts DIR]\n"
                   "       intellect_tests --deep CASE DEPTH\n";
      return 2;
    }
  }

  const TestCase tests[] = {
      {"binding_metadata", test_binding_metadata},
      {"binding_ownership", test_binding_ownership},
      {"no_unsafe_elimination", test_no_unsafe_elimination},
      {"generator_reuse", test_generator_reuse},
      {"kernel_names", test_kernel_names},
      {"unsupported_options", test_unsupported_options},
      {"invalid_shapes", test_invalid_shapes},
      {"numeric_ir", test_numeric_ir},
      {"feature_validation", test_feature_validation},
      {"unsupported_tensor_graphs", test_unsupported_tensor_graphs},
      {"ir_validation", test_ir_validation},
      {"lowering_lifetime", test_lowering_lifetime},
      {"lowering_address_reuse", test_lowering_address_reuse},
      {"rewired_constness", test_rewired_constness},
      {"render_compat", test_render_compat},
      {"source_hygiene", test_source_hygiene},
  };
  for (const auto &t : tests) {
    int before = failures;
    try {
      t.fn();
    } catch (const std::exception &e) {
      check(false, std::string(t.name) + ": unexpected exception: " + e.what());
    }
    std::cout << (failures == before ? "ok   " : "FAIL ") << t.name << "\n";
  }

  if (!artifacts.empty()) {
    try {
      write_artifacts(artifacts);
    } catch (const std::exception &e) {
      check(false, std::string("artifacts: unexpected exception: ") + e.what());
    }
  }

  std::cout << checks - failures << " checks passed, " << failures
            << " failed\n";
  return failures != 0;
}
