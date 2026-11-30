#ifndef INTELLECT_TESTS_SCHEDULE_CASES_HPP
#define INTELLECT_TESTS_SCHEDULE_CASES_HPP

#include "numeric_cases.hpp"
#include "poison.hpp"
#include "compiler/recipe.hpp"
#include "compiler/schedule_internal.hpp"
#include "render/cstyle.hpp"
#include "backends/cuda/render.hpp"
#include "render/llvm.hpp"
#include <algorithm>
#include <bit>
#include <limits>
#include <set>
#include <span>
#include <stdexcept>
#include <unordered_set>

struct ScheduleCase {
  NumericCase numeric;
  size_t tiled_stages;
  bool fewer_stages = false;
};

inline std::vector<ScheduleCase> schedule_cases() {
  HostRandom rng(20261018);
  std::vector<ScheduleCase> cases;
  auto random = [&](std::vector<int> shape) { return host_random(rng, std::move(shape)); };
  auto mm = [&](std::string name, std::vector<int> a, std::vector<int> b,
                size_t tiled = 1) {
    cases.push_back({{"schedule_" + name, {random(a), random(b)},
                     [](const Tensors &t) { return matmul(t[0], t[1]); },
                     [](const Hosts &h) { return host_matmul(h[0], h[1]); }}, tiled});
  };
  for (int d : {15, 16, 17, 31, 33})
    mm("tile_" + std::to_string(d), {d, d}, {d, d});
  for (auto dims : {std::vector<int>{15, 33, 17}, {33, 15, 31}, {17, 31, 15},
                    {31, 17, 33}, {16, 33, 31}, {33, 16, 17}}) {
    std::string name = "rectangle";
    for (int d : dims) name += "_" + std::to_string(d);
    mm(name, {dims[0], dims[1]}, {dims[1], dims[2]});
  }
  mm("batch_lhs", {2, 17, 31}, {31, 33});
  mm("batch_rhs", {17, 31}, {2, 31, 33});
  mm("batch_broadcast", {2, 1, 17, 31}, {1, 3, 31, 33});
  mm("batch_broadcast_ones", {1, 2, 16, 17}, {3, 1, 17, 31});
  mm("k0", {17, 0}, {0, 33}, 0);
  mm("m0", {0, 31}, {31, 33}, 0);
  mm("n0", {17, 31}, {31, 0}, 0);
  mm("batch0", {0, 17, 31}, {31, 33}, 0);
  mm("vector_lhs", {31}, {31, 33}, 0);
  mm("vector_rhs", {17, 31}, {31}, 0);

  for (bool left : {false, true}) {
    int index = 0;
    for (auto shape : {std::vector<int>{}, {33}, {1, 33}, {17, 33}, {17, 1}}) {
      cases.push_back({{"schedule_bias_" + std::to_string(index++) + (left ? "_left" : "_right"),
                       {random({17, 31}), random({31, 33}), random(shape)},
                       [left](const Tensors &t) {
                         auto m = matmul(t[0], t[1]);
                         return left ? t[2] + m : m + t[2];
                       },
                       [left](const Hosts &h) {
                         auto m = host_matmul(h[0], h[1]);
                         return left ? host_binary('+', h[2], m) : host_binary('+', m, h[2]);
                       }}, 1, true});
    }
  }
  for (bool left : {false, true}) {
    cases.push_back({{"schedule_batch_bias_" + std::string(left ? "left" : "right"),
                     {random({2, 1, 17, 31}), random({1, 3, 31, 33}), random({1, 3, 1, 33})},
                     [left](const Tensors &t) {
                       auto m = matmul(t[0], t[1]);
                       return left ? t[2] + m : m + t[2];
                     },
                     [left](const Hosts &h) {
                       auto m = host_matmul(h[0], h[1]);
                       return left ? host_binary('+', h[2], m) : host_binary('+', m, h[2]);
                     }}, 1, true});
    cases.push_back({{"schedule_k0_bias_" + std::string(left ? "left" : "right"),
                     {random({17, 0}), random({0, 33}), random({33})},
                     [left](const Tensors &t) {
                       auto m = matmul(t[0], t[1]);
                       return left ? t[2] + m : m + t[2];
                     },
                     [left](const Hosts &h) {
                       auto m = host_matmul(h[0], h[1]);
                       return left ? host_binary('+', h[2], m) : host_binary('+', m, h[2]);
                     }}, 0, true});
  }
  auto bias_case = [&](std::string name, HostTensor a, HostTensor b, HostTensor bias) {
    cases.push_back({{"schedule_" + name, {std::move(a), std::move(b), std::move(bias)},
                     [](const Tensors &t) { return matmul(t[0], t[1]) + t[2]; },
                     [](const Hosts &h) { return host_binary('+', host_matmul(h[0], h[1]), h[2]); }},
                     1, true});
  };
  HostTensor cancel{{17, 17}, std::vector<float>(17 * 17)};
  HostTensor ones{{17, 17}, std::vector<float>(17 * 17, 1.0f)};
  for (size_t i = 0; i < cancel.values.size(); ++i) {
    size_t k = i % 17;
    cancel.values[i] = k == 0 ? 16777216.0f : k == 1 ? 1.0f : k == 2 ? -16777216.0f : 0.0f;
  }
  bias_case("cancellation", cancel, ones, {{17}, std::vector<float>(17, -0.0f)});
  HostTensor fa{{17, 17}, std::vector<float>(17 * 17)};
  HostTensor fb{{17, 17}, std::vector<float>(17 * 17)};
  for (int i = 0; i < 17; ++i) {
    fa.values[i * 17] = -1.0f;
    fa.values[i * 17 + 1] = std::bit_cast<float>(0x3f800001u);
    for (int j = 0; j < 17; ++j) {
      fb.values[j] = 1.0f;
      fb.values[17 + j] = std::bit_cast<float>(0x3f7ffffeu);
    }
  }
  bias_case("no_fma", fa, fb, {{17}, std::vector<float>(17, -0.0f)});
  HostTensor tiny{{17, 15}, std::vector<float>(17 * 15)};
  for (size_t i = 0; i < tiny.values.size(); ++i)
    tiny.values[i] = std::bit_cast<float>(i % 2 ? 0x80000003u : 0x00000003u);
  bias_case("subnormal", tiny, {{15, 33}, std::vector<float>(15 * 33, 0.5f)},
            {{33}, std::vector<float>(33, std::bit_cast<float>(0x00000001u))});
  HostTensor special{{17, 15}, std::vector<float>(17 * 15, 1.0f)};
  special.values[0] = std::numeric_limits<float>::infinity();
  special.values[15] = -std::numeric_limits<float>::infinity();
  special.values[30 + 14] = std::numeric_limits<float>::quiet_NaN();
  bias_case("nonfinite", special, {{15, 33}, std::vector<float>(15 * 33, 1.0f)},
            {{33}, std::vector<float>(33, -0.0f)});
  for (bool left : {false, true}) {
    struct Shapes { const char *name; std::vector<int> a, b, bias; };
    for (const auto &s : {Shapes{"vector_lhs", {31}, {31, 33}, {33}},
                          Shapes{"vector_rhs", {17, 31}, {31}, {17}},
                          Shapes{"dot", {31}, {31}, {}},
                          Shapes{"batched_vector_lhs", {31}, {2, 31, 33}, {33}},
                          Shapes{"batched_vector_rhs", {2, 17, 31}, {31}, {17}}}) {
      cases.push_back({{"schedule_" + std::string(s.name) + "_bias_" + (left ? "left" : "right"),
                       {random(s.a), random(s.b), random(s.bias)},
                       [left](const Tensors &t) {
                         auto m = matmul(t[0], t[1]);
                         return left ? t[2] + m : m + t[2];
                       },
                       [left](const Hosts &h) {
                         auto m = host_matmul(h[0], h[1]);
                         return left ? host_binary('+', h[2], m) : host_binary('+', m, h[2]);
                       }}, 0, true});
    }
  }
  cases.push_back({{"schedule_signed_zero", {random({17, 15}), random({15, 33})},
                   [](const Tensors &t) { return matmul(t[0], t[1]) * tensor(-0.0f); },
                   [](const Hosts &h) {
                     return host_binary('*', host_matmul(h[0], h[1]), host_scalar(-0.0f));
                   }}, 1, true});
  HostTensor specials = random({33});
  const float special_values[] = {-0.0f, 0.0f, std::bit_cast<float>(0x00000001u),
                                  std::numeric_limits<float>::infinity(),
                                  -std::numeric_limits<float>::infinity(),
                                  std::numeric_limits<float>::quiet_NaN()};
  for (size_t i = 0; i < std::size(special_values); ++i) specials.values[i * 5] = special_values[i];
  cases.push_back({{"schedule_relu_bias", {random({17, 31}), random({31, 33}), specials},
                   [](const Tensors &t) { return relu(matmul(t[0], t[1]) + t[2]); },
                   [](const Hosts &h) {
                     return host_binary('M', host_binary('+', host_matmul(h[0], h[1]), h[2]),
                                        host_scalar(0.0f));
                   }}, 1, true});
  cases.push_back({{"schedule_relu_signed_zero", {random({17, 15}), random({15, 33})},
                   [](const Tensors &t) { return relu(matmul(t[0], t[1]) * tensor(-0.0f)); },
                   [](const Hosts &h) {
                     return host_binary('M', host_binary('*', host_matmul(h[0], h[1]), host_scalar(-0.0f)),
                                        host_scalar(0.0f));
                   }}, 1, true});
  cases.push_back({{"schedule_leaky_relu", {random({17, 31}), random({31, 33}), random({33})},
                   [](const Tensors &t) {
                     auto x = matmul(t[0], t[1]) + t[2];
                     return x * where(less(tensor(0.0f), x), tensor(1.0f), tensor(0.125f));
                   },
                   [](const Hosts &h) {
                     auto x = host_binary('+', host_matmul(h[0], h[1]), h[2]);
                     return host_binary('*', x, host_where(host_binary('<', host_scalar(0.0f), x),
                                                           host_scalar(1.0f), host_scalar(0.125f)));
                   }}, 1, true});
  cases.push_back({{"schedule_backward_mask", {random({17, 31}), random({33, 31}), random({17, 33})},
                   [](const Tensors &t) {
                     return matmul(t[0], transpose(t[1])) * less(tensor(0.0f), t[2]);
                   },
                   [](const Hosts &h) {
                     return host_binary('*', host_matmul(h[0], host_permute(h[1], {1, 0})),
                                        host_binary('<', host_scalar(0.0f), h[2]));
                   }}, 1, true});
  HostTensor rows{{33}, {}}, columns{{33}, {}};
  for (int i = 0; i < 33; ++i) rows.values.push_back(static_cast<float>(i));
  columns.values = rows.values;
  cases.push_back({{"schedule_attention_mask", {random({33, 16}), random({33, 16}), rows, columns},
                   [](const Tensors &t) {
                     return matmul(t[0], transpose(t[1])) / tensor(4.0f) +
                            where(less(reshape(t[2], {33, 1}), t[3]), tensor(-1e9f), tensor(0.0f));
                   },
                   [](const Hosts &h) {
                     auto causal = host_binary('<', HostTensor{{33, 1}, h[2].values}, h[3]);
                     return host_binary('+', host_binary('/', host_matmul(h[0], host_permute(h[1], {1, 0})),
                                                         host_scalar(4.0f)),
                                        host_where(causal, host_scalar(-1e9f), host_scalar(0.0f)));
                   }}, 1, true});
  cases.push_back({{"schedule_shared_side",
                   {random({17, 31}), random({31, 33}), random({33}), random({33}), random({2, 17, 33})},
                   [](const Tensors &t) {
                     auto p = t[2] * t[3];
                     return (matmul(t[0], t[1]) + p) + p * t[4];
                   },
                   [](const Hosts &h) {
                     auto p = host_binary('*', h[2], h[3]);
                     return host_binary('+', host_binary('+', host_matmul(h[0], h[1]), p),
                                        host_binary('*', p, h[4]));
                   }}, 1});
  cases.push_back({{"schedule_nested", {random({17, 15}), random({15, 31}), random({31, 33}), random({33})},
                   [](const Tensors &t) { return matmul(matmul(t[0], t[1]), t[2]) + t[3]; },
                   [](const Hosts &h) {
                     return host_binary('+', host_matmul(host_matmul(h[0], h[1]), h[2]), h[3]);
                   }}, 2, true});
  cases.push_back({{"schedule_expression_operands",
                   {random({17, 31}), random({17, 31}), random({31, 33}), random({33})},
                   [](const Tensors &t) { return matmul(t[0] + t[1], t[2] * tensor(0.5f)) + t[3]; },
                   [](const Hosts &h) {
                     return host_binary('+', host_matmul(host_binary('+', h[0], h[1]),
                         host_binary('*', h[2], host_scalar(0.5f))), h[3]);
                   }}, 1, true});
  cases.push_back({{"schedule_expression_bias", {random({17, 31}), random({31, 33}), random({33}), random({33})},
                   [](const Tensors &t) { return matmul(t[0], t[1]) + t[2] * t[3]; },
                   [](const Hosts &h) {
                     return host_binary('+', host_matmul(h[0], h[1]), host_binary('*', h[2], h[3]));
                   }}, 1, true});
  cases.push_back({{"schedule_reduction_bias", {random({17, 31}), random({31, 33}), random({3, 33})},
                   [](const Tensors &t) { return sum(t[2], {0}) + matmul(t[0], t[1]); },
                   [](const Hosts &h) {
                     return host_binary('+', host_reduce(h[2], ReduceKind::Sum, {0}, false),
                                        host_matmul(h[0], h[1]));
                   }}, 1, true});
  cases.push_back({{"schedule_matmul_bias", {random({17, 31}), random({31, 33}), random({17, 15}), random({15, 33})},
                   [](const Tensors &t) { return matmul(t[0], t[1]) + matmul(t[2], t[3]); },
                   [](const Hosts &h) {
                     return host_binary('+', host_matmul(h[0], h[1]), host_matmul(h[2], h[3]));
                   }}, 2, true});
  for (bool left : {false, true}) {
    const std::string side = left ? "left" : "right";
    cases.push_back({{"schedule_dot_plus_matmul_" + side, {random({17, 31}), random({31, 33}), random({15})},
                     [left](const Tensors &t) {
                       auto m = matmul(t[0], t[1]), dot = matmul(t[2], t[2]);
                       return left ? dot + m : m + dot;
                     },
                     [left](const Hosts &h) {
                       auto m = host_matmul(h[0], h[1]), dot = host_matmul(h[2], h[2]);
                       return left ? host_binary('+', dot, m) : host_binary('+', m, dot);
                     }}, 1, true});
    cases.push_back({{"schedule_shared_plus_matmul_" + side,
                     {random({17, 31}), random({31, 17}), random({17, 15}), random({15, 17})},
                     [left](const Tensors &t) {
                       auto shared = matmul(t[0], t[1]), m = matmul(t[2], t[3]);
                       return matmul(left ? shared + m : m + shared, shared);
                     },
                     [left](const Hosts &h) {
                       auto shared = host_matmul(h[0], h[1]), m = host_matmul(h[2], h[3]);
                       return host_matmul(left ? host_binary('+', shared, m) : host_binary('+', m, shared),
                                          shared);
                     }}, 3, true});
  }
  cases.push_back({{"schedule_shared_matmul", {random({17, 31}), random({31, 33}), random({33})},
                   [](const Tensors &t) {
                     auto m = matmul(t[0], t[1]);
                     return (m + t[2]) + (m - t[2]);
                   },
                   [](const Hosts &h) {
                     auto m = host_matmul(h[0], h[1]);
                     return host_binary('+', host_binary('+', m, h[2]), host_binary('-', m, h[2]));
                   }}, 1, true});
  cases.push_back({{"schedule_shape_change", {random({17, 31}), random({31, 1}), random({17, 33})},
                   [](const Tensors &t) { return matmul(t[0], t[1]) + t[2]; },
                   [](const Hosts &h) { return host_binary('+', host_matmul(h[0], h[1]), h[2]); }}, 0});
  cases.push_back({{"schedule_epilogue_order", {random({17, 31}), random({31, 33}), random({33})},
                   [](const Tensors &t) { return t[2] - matmul(t[0], t[1]) / tensor(3.0f); },
                   [](const Hosts &h) {
                     return host_binary('-', h[2], host_binary('/', host_matmul(h[0], h[1]), host_scalar(3.0f)));
                   }}, 1, true});

  auto view = [&](std::string name, Hosts inputs, std::function<TensorPtr(const Tensors &)> build,
                  std::function<HostTensor(const Hosts &)> ref, size_t tiled, bool fewer = false) {
    cases.push_back({{"schedule_view_" + name, std::move(inputs), std::move(build), std::move(ref)},
                     tiled, fewer});
  };
  auto t = [](const HostTensor &h) { return host_permute(h, {1, 0}); };
  view("rhs_transpose", {random({17, 31}), random({33, 31})},
       [](const Tensors &x) { return matmul(x[0], transpose(x[1])); },
       [=](const Hosts &h) { return host_matmul(h[0], t(h[1])); }, 1);
  view("lhs_transpose", {random({31, 17}), random({31, 33})},
       [](const Tensors &x) { return matmul(transpose(x[0]), x[1]); },
       [=](const Hosts &h) { return host_matmul(t(h[0]), h[1]); }, 1);
  view("both_transpose", {random({31, 17}), random({33, 31})},
       [](const Tensors &x) { return matmul(transpose(x[0]), transpose(x[1])); },
       [=](const Hosts &h) { return host_matmul(t(h[0]), t(h[1])); }, 1);
  view("reshape", {random({17, 1, 31}), random({31 * 33})},
       [](const Tensors &x) { return matmul(reshape(x[0], {17, 31}), reshape(x[1], {31, 33})); },
       [](const Hosts &h) {
         return host_matmul({{17, 31}, h[0].values}, {{31, 33}, h[1].values});
       }, 1);
  view("batch_permute", {random({31, 2, 17}), random({31, 33})},
       [](const Tensors &x) { return matmul(permute(x[0], {1, 2, 0}), x[1]); },
       [](const Hosts &h) { return host_matmul(host_permute(h[0], {1, 2, 0}), h[1]); }, 1);
  view("of_matmul", {random({17, 31}), random({33, 15}), random({15, 31})},
       [](const Tensors &x) { return matmul(x[0], transpose(matmul(x[1], x[2]))); },
       [=](const Hosts &h) { return host_matmul(h[0], t(host_matmul(h[1], h[2]))); }, 2);
  view("bias", {random({17, 31}), random({33, 31}), random({33})},
       [](const Tensors &x) { return matmul(x[0], transpose(x[1])) + x[2]; },
       [=](const Hosts &h) { return host_binary('+', host_matmul(h[0], t(h[1])), h[2]); }, 1, true);
  view("vector_lhs", {random({1, 31}), random({33, 31})},
       [](const Tensors &x) { return matmul(reshape(x[0], {31}), transpose(x[1])); },
       [=](const Hosts &h) { return host_matmul({{31}, h[0].values}, t(h[1])); }, 0);
  view("shared", {random({17, 31}), random({33, 31}), random({17, 31})},
       [](const Tensors &x) {
         auto keys = transpose(x[1]);
         return matmul(x[0], keys) + matmul(x[2], keys);
       },
       [=](const Hosts &h) {
         return host_binary('+', host_matmul(h[0], t(h[1])), host_matmul(h[2], t(h[1])));
       }, 2, true);
  view("expression", {random({17, 31}), random({33, 31})},
       [](const Tensors &x) { return matmul(x[0], transpose(x[1] * tensor(2.0f))); },
       [=](const Hosts &h) {
         return host_matmul(h[0], t(host_binary('*', h[1], host_scalar(2.0f))));
       }, 1);
  return cases;
}

inline KernelPlan in_place_views(KernelPlan plan) {
  size_t inputs = 0;
  for (const auto &b : plan.buffer_specs)
    inputs += b.role == BufferRole::Input;
  for (size_t i = 0; i < plan.stages.size();) {
    const auto &value = plan.stages[i].value;
    bool feeds_matmul = false;
    for (const auto &s : plan.stages)
      if (s.compute && s.compute->op == Op::MATMUL)
        for (const auto &operand : s.compute->src)
          feeds_matmul = feeds_matmul || operand == value;
    const auto view = strided_view(value);
    size_t source = plan.buffer_specs.size();
    for (size_t b = 0; view && b < plan.buffer_specs.size(); ++b)
      if (plan.buffer_specs[b].source == view->source)
        source = b;
    if (!feeds_matmul || (value->op != Op::RESHAPE && value->op != Op::PERMUTE) ||
        source == plan.buffer_specs.size()) {
      ++i;
      continue;
    }
    const size_t dropped = inputs + i;
    auto candidate = plan;
    candidate.stages.erase(candidate.stages.begin() + static_cast<std::ptrdiff_t>(i));
    candidate.buffer_specs.erase(candidate.buffer_specs.begin() + static_cast<std::ptrdiff_t>(dropped));
    for (auto &s : candidate.stages) {
      if (s.destination_buffer > dropped)
        --s.destination_buffer;
      for (auto &r : s.read_buffers)
        r = r == dropped ? source : r > dropped ? r - 1 : r;
      std::sort(s.read_buffers.begin(), s.read_buffers.end());
      s.read_buffers.erase(std::unique(s.read_buffers.begin(), s.read_buffers.end()),
                           s.read_buffers.end());
    }
    try {
      validate_plan(candidate, genType::CUDA);
      plan = std::move(candidate);
    } catch (const std::invalid_argument &) {
      ++i;
    }
  }
  return plan;
}

inline std::vector<size_t> test_stage_reads(const KernelPlan &plan, const StagePlan &stage) {
  if (checked_numel(stage.value->shape) == 0)
    return {};
  std::set<size_t> reads;
  std::set<const IOp *> seen;
  std::vector<IOpPtr> stack{stage.value};
  while (!stack.empty()) {
    auto node = std::move(stack.back());
    stack.pop_back();
    if (!seen.insert(node.get()).second || node->op == Op::CONST)
      continue;
    auto buffer = std::find_if(plan.buffer_specs.begin(), plan.buffer_specs.end(),
                               [&](const auto &b) { return b.source == node; });
    if (node != stage.value && buffer != plan.buffer_specs.end()) {
      reads.insert(static_cast<size_t>(buffer - plan.buffer_specs.begin()));
      continue;
    }
    if (node->op == Op::REDUCE && reduction_size(node->src[0]->shape, node->reduction.axes) == 0)
      continue;
    for (const auto &s : node->src)
      stack.push_back(s);
  }
  return {reads.begin(), reads.end()};
}

// The gathers a reduction's operand reads through, which a plan that stores
// the operand stores too.
inline std::vector<IOpPtr> test_gather_loads(const KernelPlan &plan, const IOpPtr &operand) {
  std::vector<IOpPtr> result, pending{operand};
  std::unordered_set<const IOp *> seen;
  while (!pending.empty()) {
    const auto node = pending.back();
    pending.pop_back();
    if (node->op == Op::ARRAY || node->op == Op::CONST || !seen.insert(node.get()).second ||
        std::any_of(plan.buffer_specs.begin(), plan.buffer_specs.end(),
                    [&](const auto &b) { return b.source == node; }))
      continue;
    if (node->op == Op::GATHER)
      result.push_back(node);
    else if (node->op != Op::MATMUL && (node->op != Op::REDUCE || node->reduction.axes.empty()))
      pending.insert(pending.end(), node->src.begin(), node->src.end());
  }
  return result;
}

inline KernelPlan unfused(KernelPlan plan, genType backend) {
  size_t inputs = 0;
  for (const auto &b : plan.buffer_specs)
    inputs += b.role == BufferRole::Input;
  const auto order = schedule_detail::validate_forest({&plan.root, 1});
  const auto position = [&](const IOpPtr &node) { return std::find(order.begin(), order.end(), node) - order.begin(); };
  const auto store = [&](const IOpPtr &value) {
    size_t i = 0;
    while (position(plan.stages[i].value) < position(value))
      ++i;
    const size_t at = inputs + i;
    for (auto &s : plan.stages)
      s.destination_buffer += s.destination_buffer >= at;
    plan.buffer_specs.insert(plan.buffer_specs.begin() + static_cast<std::ptrdiff_t>(at),
                             {BufferRole::Scratch, value->shape, value});
    plan.stages.insert(plan.stages.begin() + static_cast<std::ptrdiff_t>(i),
                       {value, value->op == Op::GATHER ? value : nullptr, at, {}, {}, "test-stored prologue operand"});
  };
  for (size_t i = 0; i < plan.stages.size(); ++i) {
    const auto compute = plan.stages[i].compute;
    if (!compute || compute->op != Op::REDUCE || compute->src[0]->op == Op::CONST ||
        std::any_of(plan.buffer_specs.begin(), plan.buffer_specs.end(),
                    [&](const auto &b) { return b.source == compute->src[0]; }))
      continue;
    auto values = test_gather_loads(plan, compute->src[0]);
    if (compute->src[0]->op != Op::GATHER)
      values.push_back(compute->src[0]);
    for (const auto &value : values)
      store(value);
    i += values.size();
  }
  for (auto &stage : plan.stages)
    stage.read_buffers = test_stage_reads(plan, stage);
  validate_plan(plan, backend);
  return plan;
}

inline bool test_tile_legal(const StagePlan &stage) {
  const auto &m = stage.compute;
  return m && m->op == Op::MATMUL && m->src[0]->shape.size() >= 2 && m->src[1]->shape.size() >= 2 &&
         m->src[0]->shape.back() > 0 && checked_numel(m->shape) > 0 && m->shape[m->shape.size() - 2] >= 2 &&
         m->shape.back() >= 2;
}
inline bool tiled_schedule(const StageSchedule &s) {
  const auto count = [&](TransformKind kind) {
    return std::count_if(s.transforms.begin(), s.transforms.end(),
                         [&](const Transform &t) { return t.kind == kind; });
  };
  return count(TransformKind::Local) == 2 && count(TransformKind::Share) == 1;
}
inline GeneratedKernel force_test_tiles(GeneratedKernel generated, int tile = 16) {
  for (auto &stage : generated.plan.stages) {
    if (test_tile_legal(stage)) {
      stage.schedule = {};
      stage.schedule = shared_tile(stage, tile / 16);
      stage.reason = "test-selected strict tile";
    }
  }
  auto code = generate_cuda(generated.plan, generated.kernel_name);
  generated.source = std::move(code.source);
  generated.launches = std::move(code.launches);
  return generated;
}

struct StrictCase {
  NumericCase numeric;
  size_t cpu_blocks;
  size_t cuda_tiles;
};

inline std::vector<std::vector<float>> strict_special_rows() {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  const float tiny = std::bit_cast<float>(0x00000001u);
  std::vector<std::vector<float>> rows(10, std::vector<float>(37));
  for (int r = 0; r < 37; ++r) {
    float filler = static_cast<float>(r % 7 - 3) / 7.0f;
    rows[0][r] = 1.0f;
    rows[1][r] = -0.0f;
    rows[2][r] = r % 2 ? -0.0f : 0.0f;
    rows[3][r] = rows[4][r] = rows[5][r] = rows[6][r] = rows[8][r] = filler;
    rows[7][r] = r % 2 ? 0.0f : -0.0f;
    rows[9][r] = r % 5 ? tiny : 2 * tiny;
  }
  rows[0][0] = 16777216.0f;
  rows[0][36] = -16777216.0f;
  rows[2][36] = -0.0f;
  rows[3][0] = rows[4][31] = rows[5][32] = rows[6][36] = nan;
  rows[7][36] = 0.0f;
  rows[8][5] = inf;
  rows[8][33] = -inf;
  return rows;
}

inline std::vector<StrictCase> strict_schedule_cases() {
  HostRandom rng(20261019);
  std::vector<StrictCase> cases;
  auto random = [&](std::vector<int> shape) { return host_random(rng, std::move(shape)); };
  auto add = [&](std::string name, Hosts inputs, std::function<TensorPtr(const Tensors &)> build,
                 std::function<HostTensor(const Hosts &)> ref, size_t cpu, size_t tiles) {
    cases.push_back({{"strict_" + name, std::move(inputs), std::move(build), std::move(ref)},
                     cpu, tiles});
  };
  auto reduction = [&](std::string name, ReduceKind kind, HostTensor x, std::vector<int> axes,
                       bool keepdims, size_t cpu, size_t tiles) {
    add(std::move(name), {std::move(x)},
        [=](const Tensors &t) { return reduce(t[0], kind, axes, keepdims); },
        [=](const Hosts &h) { return host_reduce(h[0], kind, axes, keepdims); }, cpu, tiles);
  };
  using K = ReduceKind;
  const std::pair<K, const char *> kinds[] = {{K::Sum, "sum"}, {K::Mean, "mean"}, {K::Min, "min"}, {K::Max, "max"}};
  const auto rows = strict_special_rows();
  HostTensor suffix{{10, 37}, std::vector<float>(370)}, prefix{{37, 10}, std::vector<float>(370)};
  HostTensor middle{{2, 37, 5}, std::vector<float>(370)};
  for (size_t o = 0; o < 10; ++o)
    for (size_t r = 0; r < 37; ++r) {
      suffix.values[o * 37 + r] = prefix.values[r * 10 + o] = rows[o][r];
      middle.values[((o / 5) * 37 + r) * 5 + o % 5] = rows[o][r];
    }
  for (const auto &[kind, name] : kinds) {
    std::string k = name;
    reduction(k + "_specials_suffix", kind, suffix, {1}, false, 0, 1);
    reduction(k + "_specials_prefix", kind, prefix, {0}, false, 0, 0);
    reduction(k + "_specials_middle_keepdims", kind, middle, {1}, true, 0, 0);
  }

  reduction("sum_suffix_tail", K::Sum, random({17, 33}), {1}, false, 0, 1);
  reduction("mean_suffix_keepdims", K::Mean, random({37, 37}), {1}, true, 0, 1);
  reduction("sum_prefix", K::Sum, random({37, 37}), {0}, false, 0, 0);
  reduction("max_prefix_pair", K::Max, random({37, 3, 4}), {0, 1}, false, 0, 0);
  reduction("sum_middle", K::Sum, random({5, 37, 9}), {1}, false, 0, 0);
  reduction("mean_middle_keepdims", K::Mean, random({5, 37, 9}), {1}, true, 0, 0);
  reduction("min_middle_pair", K::Min, random({3, 5, 7, 9}), {1, 2}, false, 0, 0);
  reduction("sum_suffix_pair", K::Sum, random({3, 4, 37}), {1, 2}, false, 0, 1);
  reduction("max_suffix_pair_keepdims", K::Max, random({3, 4, 37}), {1, 2}, true, 0, 1);
  reduction("sum_all", K::Sum, random({37, 5}), {0, 1}, false, 0, 1);
  reduction("mean_all_keepdims", K::Mean, random({7, 9}), {0, 1}, true, 0, 1);
  reduction("sum_r1", K::Sum, random({9, 1}), {1}, false, 0, 1);
  reduction("min_r1_middle", K::Min, random({4, 1, 9}), {1}, false, 0, 0);
  reduction("sum_two_chunks_tail", K::Sum, random({33, 65}), {1}, false, 0, 1);
  reduction("mean_three_chunks", K::Mean, random({40, 96}), {1}, false, 0, 1);
  reduction("max_three_ctas", K::Max, random({70, 40}), {1}, false, 0, 1);
  reduction("sum_three_ctas_prefix", K::Sum, random({40, 70}), {0}, false, 0, 0);
  reduction("sum_suffix_trailing_one", K::Sum, random({5, 37, 1}), {1}, false, 0, 1);
  reduction("min_nonadjacent_trailing_one", K::Min, random({5, 3, 37, 1}), {0, 2}, true, 0, 0);
  reduction("sum_nonadjacent", K::Sum, random({3, 4, 5}), {0, 2}, false, 0, 0);
  reduction("max_nonadjacent_keepdims", K::Max, random({6, 5, 7, 3}), {1, 3}, true, 0, 0);
  reduction("sum_empty_output", K::Sum, random({0, 37}), {1}, false, 0, 0);
  reduction("min_empty_output", K::Min, random({0, 37}), {1}, false, 0, 0);
  reduction("sum_empty_domain", K::Sum, random({37, 0}), {1}, false, 0, 0);
  reduction("mean_empty_domain", K::Mean, random({37, 0}), {1}, false, 0, 0);
  reduction("mean_empty_domain_prefix_keepdims", K::Mean, random({0, 9}), {0}, true, 0, 0);

  auto matmul_case = [&](std::string name, HostTensor a, HostTensor b) {
    add("matmul_" + name, {std::move(a), std::move(b)},
        [](const Tensors &t) { return matmul(t[0], t[1]); },
        [](const Hosts &h) { return host_matmul(h[0], h[1]); }, 1, 0);
  };
  // Draws a before b, which two arguments of one call would not promise.
  auto random_matmul = [&](std::string name, std::vector<int> a_shape, std::vector<int> b_shape) {
    HostTensor a = random(std::move(a_shape));
    HostTensor b = random(std::move(b_shape));
    matmul_case(std::move(name), std::move(a), std::move(b));
  };
  random_matmul("n4", {5, 7}, {7, 4});
  random_matmul("n8", {3, 9}, {9, 8});
  random_matmul("n1_tall", {37, 5}, {5, 1});
  random_matmul("m1_wide", {1, 33}, {33, 37});
  random_matmul("k1", {4, 1}, {1, 9});
  random_matmul("odd", {13, 37}, {37, 11});
  random_matmul("batched_odd", {3, 5, 9}, {3, 9, 7});
  random_matmul("broadcast_both", {2, 1, 5, 9}, {1, 3, 9, 6});
  random_matmul("broadcast_lhs", {5, 9}, {3, 9, 8});
  random_matmul("broadcast_rhs", {3, 5, 9}, {9, 16});
  random_matmul("batched_m1", {5, 1, 9}, {5, 9, 8});
  random_matmul("batched_n1", {3, 7, 9}, {3, 9, 1});
  add("matmul_batched_reshape", {random({10, 9}), random({2, 9, 7})},
      [](const Tensors &t) { return matmul(reshape(t[0], {2, 5, 9}), t[1]); },
      [](const Hosts &h) { return host_matmul({{2, 5, 9}, h[0].values}, h[1]); }, 1, 0);
  HostTensor ordered{{4, 37}, {}};
  for (size_t row : {0u, 2u, 8u, 1u})
    ordered.values.insert(ordered.values.end(), rows[row].begin(), rows[row].end());
  matmul_case("order_specials", ordered, {{37, 9}, std::vector<float>(37 * 9, 1.0f)});
  matmul_case("subnormal", {{5, 9}, std::vector<float>(45, std::bit_cast<float>(0x00000001u))},
              {{9, 6}, std::vector<float>(54, 3.0f)});

  add("mixed_matmul_reductions", {random({9, 33}), random({33, 13}), random({9, 37})},
      [](const Tensors &t) { return sum(matmul(t[0], t[1]), {1}) + mean(t[2], {1}); },
      [](const Hosts &h) {
        return host_binary('+', host_reduce(host_matmul(h[0], h[1]), K::Sum, {1}, false),
                           host_reduce(h[2], K::Mean, {1}, false));
      }, 1, 2);
  add("mixed_nonadjacent", {random({4, 5, 6})},
      [](const Tensors &t) { return (max)(t[0], {0, 2}, true) * sum(t[0], {1}, true); },
      [](const Hosts &h) {
        return host_binary('*', host_reduce(h[0], K::Max, {0, 2}, true),
                           host_reduce(h[0], K::Sum, {1}, true));
      }, 0, 0);
  add("reduce_of_reduce", {random({6, 7, 37})},
      [](const Tensors &t) { return sum((max)(t[0], {2}), {0}); },
      [](const Hosts &h) {
        return host_reduce(host_reduce(h[0], K::Max, {2}, false), K::Sum, {0}, false);
      }, 0, 1);
  add("reduce_of_expression", {random({11, 37}), random({11, 37}), random({11, 37})},
      [](const Tensors &t) { return sum(t[0] * t[1] + t[2], {1}); },
      [](const Hosts &h) {
        return host_reduce(host_binary('+', host_binary('*', h[0], h[1]), h[2]), K::Sum, {1}, false);
      }, 0, 1);
  add("empty_and_live", {random({0, 5}), random({5, 37})},
      [](const Tensors &t) { return sum(t[0], {0}) + sum(t[1], {1}); },
      [](const Hosts &h) {
        return host_binary('+', host_reduce(h[0], K::Sum, {0}, false),
                           host_reduce(h[1], K::Sum, {1}, false));
      }, 0, 1);
  add("vector_matmul_fallback", {random({37, 9}), random({9, 5})},
      [](const Tensors &t) { return matmul(mean(t[0], {0}), t[1]); },
      [](const Hosts &h) { return host_matmul(host_reduce(h[0], K::Mean, {0}, false), h[1]); },
      0, 0);
  add("batched_matmul", {random({2, 9, 33}), random({33, 7})},
      [](const Tensors &t) { return sum(matmul(t[0], t[1]), {2}); },
      [](const Hosts &h) { return host_reduce(host_matmul(h[0], h[1]), K::Sum, {2}, false); },
      1, 1);
  return cases;
}

struct LaneCase {
  NumericCase numeric;
  size_t lanes4, lanes8;
};

inline std::vector<LaneCase> lane_cases() {
  using K = ReduceKind;
  const auto rows = strict_special_rows();
  const size_t picked[] = {0, 1, 2, 3, 5, 7, 8, 9, 4, 6, 1, 0};
  auto columns = [&](int n) {
    HostTensor x{{37, n}, std::vector<float>(37 * size_t(n))};
    for (int o = 0; o < n; ++o)
      for (int r = 0; r < 37; ++r) x.values[size_t(r) * n + o] = rows[picked[o]][r];
    return x;
  };
  auto middle = [&](int n) {
    HostTensor x{{n, 37, 2}, std::vector<float>(size_t(n) * 74)};
    for (int o = 0; o < n; ++o)
      for (int r = 0; r < 37; ++r)
        for (int j = 0; j < 2; ++j) x.values[(size_t(o) * 37 + r) * 2 + j] = rows[picked[(o + j) % n]][r];
    return x;
  };
  HostTensor factor{{37, 1}, std::vector<float>(37)};
  for (int r = 0; r < 37; ++r)
    factor.values[r] = r == 11   ? -0.0f
                       : r == 29 ? std::numeric_limits<float>::infinity()
                                 : float(1 << (r % 3));
  std::vector<LaneCase> cases;
  auto add = [&](std::string name, Hosts inputs, std::function<TensorPtr(const Tensors &)> build,
                 std::function<HostTensor(const Hosts &)> ref, size_t lanes4, size_t lanes8) {
    cases.push_back({{"lanes_" + name, std::move(inputs), std::move(build), std::move(ref)}, lanes4, lanes8});
  };
  const std::pair<K, const char *> kinds[] = {{K::Sum, "sum"}, {K::Mean, "mean"}, {K::Min, "min"}, {K::Max, "max"}};
  for (const auto &[kind, name] : kinds) {
    add(std::string(name) + "_specials_columns", {columns(8)},
        [kind](const Tensors &t) { return reduce(t[0], kind, std::vector<int>{0}); },
        [kind](const Hosts &h) { return host_reduce(h[0], kind, {0}, false); }, 1, 1);
    add(std::string(name) + "_specials_middle", {middle(8)},
        [kind](const Tensors &t) { return reduce(t[0], kind, std::vector<int>{1}); },
        [kind](const Hosts &h) { return host_reduce(h[0], kind, {1}, false); }, 1, 1);
  }
  for (int n : {8, 12, 6})
    add("sum_product_" + std::to_string(n), {columns(n), factor},
        [](const Tensors &t) { return sum(t[0] * t[1], {0}); },
        [](const Hosts &h) { return host_reduce(host_binary('*', h[0], h[1]), K::Sum, {0}, false); },
        n % 4 == 0, n % 8 == 0);
  HostTensor bias{{8}, {0.5f, -0.0f, 0.0f, -1.0f, 2.0f, -0.0f, 3.0f, -4.0f}};
  add("mean_product_bias", {middle(8), {{37, 1}, factor.values}, bias},
      [](const Tensors &t) { return mean(t[0] * t[1], {1}) + reshape(t[2], {8, 1}); },
      [](const Hosts &h) {
        HostTensor b{{8, 1}, h[2].values};
        return host_binary('+', host_reduce(host_binary('*', h[0], h[1]), K::Mean, {1}, false), b);
      }, 1, 1);
  return cases;
}

inline int cuda_tile_of(const StagePlan &stage) {
  if (!block_local(stage.schedule) || !stage.compute || stage.compute->op != Op::MATMUL)
    return 0;
  StagePlan scalar = stage;
  scalar.schedule = {};
  for (int lanes : {1, 2, 4}) {
    try {
      if (stage.schedule == shared_tile(scalar, lanes))
        return 16 * lanes;
    } catch (const std::invalid_argument &) {
    }
  }
  return 0;
}

inline StageSchedule cpu_block_schedule(int width) {
  return {ScheduleKind::Scalar, 0, {{TransformKind::Unroll, 0, width}}};
}
// Lanes along the flat output, alone or, as Default gives a C matmul, in two
// rows: unroll(0,w), unroll(0,w)+unroll(0,2) where the lanes are the whole row,
// or unroll(0,w)+split(0,n/w)+unroll(0,2).
inline bool is_cpu_block(const StageSchedule &s, int width = 0) {
  const auto &t = s.transforms;
  const bool split_rows = t.size() == 3 && t[1].kind == TransformKind::Split && t[1].axis == 0;
  const bool two_rows = (t.size() == 2 || split_rows) && t.back().kind == TransformKind::Unroll &&
                        t.back().axis == 0 && t.back().amount == 2;
  return s.kind == ScheduleKind::Scalar && (t.size() == 1 || two_rows) &&
         t[0].kind == TransformKind::Unroll && t[0].axis == 0 &&
         (width ? t[0].amount == width : t[0].amount >= 2) && !s.row_threads;
}
// Default's schedule for a C or LLVM matmul stage that takes `width` lanes
// (0 for none): on C, where they are 8 or more and fewer than the output's
// columns, 2 divides its rows and cpu_two_matmul_rows holds for its K and N on
// this host, two rows of them.
inline StageSchedule cpu_matmul_lanes(const StagePlan &stage, genType backend, int width) {
  if (!width)
    return {};
  StagePlan laned = stage;
  laned.schedule = unroll_flat(width);
  const auto &shape = stage.value->shape;
  const int rank = static_cast<int>(shape.size());
  const auto k = std::uint64_t(stage.compute->src[0]->shape.back()), n = std::uint64_t(shape.back());
  if (backend == genType::C && width >= 8 && width < shape.back() && rank >= 2 && shape[rank - 2] % 2 == 0 &&
      cpu_two_matmul_rows(k, n, cpu_32_vector_registers()))
    return unroll_axis(laned, rank - 2, 2);
  return laned.schedule;
}
inline StageSchedule cuda_tile_transforms(int outputs) {
  StageSchedule s;
  if (outputs % 64)
    s.transforms.push_back({TransformKind::Pad, 0, 64});
  s.transforms.push_back({TransformKind::Local, 0, 64});
  s.transforms.push_back({TransformKind::Share, outputs <= 64 ? 1 : 2, 32});
  return s;
}
struct TestSchedule {
  StageSchedule fixed;
  int lanes[2] = {1, 1}, axes[2] = {0, 0};
  bool tile = false;
  TestSchedule(const StageSchedule &s) : fixed(s) {}
  TestSchedule(int m, int axis_m, int n, int axis_n) : lanes{m, n}, axes{axis_m, axis_n} {}
  bool unrolls() const { return lanes[0] != 1 || lanes[1] != 1; }
  bool fits(const StagePlan &stage) const {
    const auto &shape = stage.value->shape;
    if (unrolls() && checked_numel(shape) == 0)
      return false;
    for (int q : {0, 1})
      if (lanes[q] != 1 && (lanes[q] < 2 || axes[q] < 0 || axes[q] >= static_cast<int>(shape.size()) ||
                            shape[axes[q]] % lanes[q]))
        return false;
    return true;
  }
  StageSchedule of(const StagePlan &stage) const {
    if (tile)
      return cuda_tile_transforms(checked_numel(stage.value->shape));
    if (!unrolls())
      return fixed;
    const auto &shape = stage.value->shape;
    StageSchedule s;
    int loop = 0, extent = checked_numel(shape);
    for (int q : {0, 1}) {
      if (lanes[q] == 1)
        continue;
      int stride = 1;
      for (size_t d = static_cast<size_t>(axes[q]) + 1; d < shape.size(); d++)
        stride *= shape[d];
      if (stride > 1)
        s.transforms.push_back({TransformKind::Split, loop, stride});
      s.transforms.push_back({TransformKind::Unroll, loop, lanes[q]});
      loop += lanes[q] == extent / stride ? 1 : 2;
      extent = stride;
    }
    return s;
  }
};
inline TestSchedule cpu_lanes_schedule(int width, int axis) { return {width, axis, 1, 0}; }
inline TestSchedule wgsl_block_schedule(int m, int n, int axis_m, int axis_n) {
  return {m, axis_m, n, axis_n};
}
inline TestSchedule cuda_reduction_tile() {
  TestSchedule s{StageSchedule{}};
  s.tile = true;
  return s;
}
struct ReductionGeometry {
  std::uint32_t block_x, shared_bytes;
  std::uint64_t grid_x;
};
inline ReductionGeometry expected_reduction_geometry(std::uint64_t outputs) {
  return {64, 64 * 32 * 4, (outputs + 63) / 64};
}
inline StageSchedule cuda_thread_blocks() {
  return {ScheduleKind::Scalar, 0, {{TransformKind::Local, 0, 32}}};
}

struct OneOutputCase {
  NumericCase numeric;
  bool tree;
  double reorder;
};
inline std::vector<OneOutputCase> one_output_cases() {
  HostRandom rng(20261106);
  std::vector<OneOutputCase> cases;
  using K = ReduceKind;
  auto random = [&](std::vector<int> shape) { return host_random(rng, std::move(shape)); };
  auto filler = [](int n) {
    HostTensor x{{n}, std::vector<float>(static_cast<size_t>(n))};
    for (int i = 0; i < n; ++i) x.values[i] = static_cast<float>(i % 7 - 3) / 7.0f;
    return x;
  };
  auto filled = [](int n, float value) {
    return HostTensor{{n}, std::vector<float>(static_cast<size_t>(n), value)};
  };
  auto reorder = [](const HostTensor &terms) {
    double magnitude = 0;
    for (float v : terms.values) magnitude += std::fabs(static_cast<double>(v));
    return 2.0 * static_cast<double>(terms.values.size()) * 0x1p-24 * magnitude;
  };
  auto reduction = [&](std::string name, K kind, HostTensor x, std::vector<int> axes = {0},
                       bool keepdims = false) {
    const size_t terms = x.values.size();
    const double moved = kind == K::Sum    ? reorder(x)
                         : kind == K::Mean ? reorder(x) / static_cast<double>(terms)
                                           : 0.0;
    cases.push_back({{"one_" + name, {std::move(x)},
                      [=](const Tensors &t) { return reduce(t[0], kind, axes, keepdims); },
                      [=](const Hosts &h) { return host_reduce(h[0], kind, axes, keepdims); }},
                     terms >= 16, moved});
  };
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  for (int n : {1, 7, 4095, 4096, 4097}) reduction("sum_" + std::to_string(n), K::Sum, random({n}));
  auto order = filled(8193, 1.0f);
  order.values.front() = 16777216.0f;
  order.values.back() = -16777216.0f;
  reduction("sum_order", K::Sum, order);
  auto tail = filler(3 * 4096 + 37);
  tail.values.back() = nan;
  reduction("sum_nan_tail", K::Sum, tail);
  auto infinities = filler(8193);
  infinities.values[4095] = inf;
  infinities.values[4096] = -inf;
  reduction("sum_infinities_boundary", K::Sum, infinities);
  reduction("sum_signed_zero", K::Sum, filled(4097, -0.0f));
  reduction("mean_signed_zero", K::Mean, filled(4097, -0.0f));
  reduction("sum_subnormal", K::Sum, filled(4097, std::bit_cast<float>(0x00000001u)));
  reduction("mean_odd", K::Mean, random({4099}));
  reduction("mean_pow2_keepdims", K::Mean, random({8, 4096}), {0, 1}, true);
  reduction("sum_nonadjacent_keepdims", K::Sum, random({3, 1, 4099}), {0, 2}, true);
  reduction("min_1", K::Min, random({1}));
  auto min_tie = filled(4097, 1.0f);
  min_tie.values[4095] = -0.0f;
  min_tie.values[4096] = 0.0f;
  reduction("min_tie_boundary", K::Min, min_tie);
  auto max_tie = filled(4097, -1.0f);
  max_tie.values[4095] = 0.0f;
  max_tie.values[4096] = -0.0f;
  reduction("max_tie_boundary", K::Max, max_tie);
  auto max_nan = filler(8193);
  max_nan.values[4096] = nan;
  reduction("max_nan_boundary", K::Max, max_nan);

  auto positive = random({4099});
  for (float &v : positive.values) v = std::fabs(v) + 0.25f;
  const double positive_moved = reorder(positive) / 4099.0;
  cases.push_back({{"one_mean_sqrt_epilogue", {std::move(positive)},
                    [](const Tensors &t) { return sqrt(mean(t[0]) + tensor(0.25f)); },
                    [](const Hosts &h) {
                      auto result = host_reduce(h[0], K::Mean, {0}, false);
                      result.values[0] = std::sqrt(result.values[0] + 0.25f);
                      return result;
                    }},
                   true, positive_moved});
  {
    auto offset = random({1}), terms = random({4099});
    const double e = reorder(terms);
    const double d = std::fabs(static_cast<double>(offset.values[0]) -
                               host_reduce(terms, K::Sum, {0}, true).values[0]);
    if (d <= 2 * e)
      throw std::logic_error("one_sum_noncommutative_epilogue: the divisor is within its own rounding");
    cases.push_back({{"one_sum_noncommutative_epilogue", {std::move(offset), std::move(terms)},
                      [](const Tensors &t) { return tensor(3.0f) / (t[0] - sum(t[1], {0}, true)); },
                      [](const Hosts &h) {
                        return host_binary('/', host_scalar(3.0f),
                                           host_binary('-', h[0], host_reduce(h[1], K::Sum, {0}, true)));
                      }},
                     true, 3.0 * e / ((d - e) * (d - e))});
  }
  auto permuted = random({65, 129});
  const double permuted_moved = reorder(permuted);
  cases.push_back({{"one_sum_permuted", {std::move(permuted)},
                    [](const Tensors &t) { return sum(transpose(t[0])); },
                    [](const Hosts &h) { return host_reduce_all(host_permute(h[0], {1, 0}), K::Sum); }},
                   true, permuted_moved});
  auto scaled = random({8193});
  const double scaled_moved = reorder(host_binary('*', host_uniform(7.0f, 5, {8193}), scaled));
  cases.push_back({{"one_sum_random_terms", {HostTensor{{}, {7.0f}}, std::move(scaled)},
                    [](const Tensors &t) { return sum(stateless_uniform(t[0], {8193}, 5) * t[1]); },
                    [](const Hosts &h) {
                      return host_reduce_all(
                          host_binary('*', host_uniform(h[0].values[0], 5, {8193}), h[1]), K::Sum);
                    }},
                   true, scaled_moved});
  {
    auto a = random({100}), b = random({100});
    const auto d = host_binary('-', a, b);
    const double moved = reorder(host_binary('*', d, d)) / 100.0;
    cases.push_back({{"one_mean_fused_short", {std::move(a), std::move(b)},
                      [](const Tensors &t) { return mean((t[0] - t[1]) * (t[0] - t[1])); },
                      [](const Hosts &h) {
                        const auto d = host_binary('-', h[0], h[1]);
                        return host_reduce_all(host_binary('*', d, d), K::Mean);
                      }},
                     true, moved});
  }
  auto squared = random({3, 1, 4099});
  const double squared_moved = reorder(host_binary('*', squared, squared));
  cases.push_back({{"one_sum_fused_nonadjacent", {std::move(squared)},
                    [](const Tensors &t) { return sum(t[0] * t[0], {0, 2}, true); },
                    [](const Hosts &h) {
                      return host_reduce(host_binary('*', h[0], h[0]), K::Sum, {0, 2}, true);
                    }},
                   true, squared_moved});
  return cases;
}

inline bool strict_schedule_legal(const StagePlan &stage, genType backend,
                                  const TestSchedule &choice, const KernelPlan *plan = nullptr) {
  const StageSchedule &s = choice.fixed;
  const auto &c = stage.compute;
  const bool block = is_cpu_block(s);
  const bool lanes = choice.unrolls() || block;
  if (s == cuda_thread_blocks()) {
    const int outputs = checked_numel(stage.value->shape);
    return backend == genType::CUDA && outputs > 0 && outputs % 32 == 0;
  }
  if (!c || (c != stage.value && !lanes) || checked_numel(c->shape) == 0) return false;
  const auto &in = c->src[0]->shape;
  bool reduction = c->op == Op::REDUCE && reduction_size(in, c->reduction.axes) > 0;
  const auto &axes = c->reduction.axes;
  bool adjacent = reduction && axes.back() - axes.front() + 1 == static_cast<int>(axes.size());
  if (plan && reduction && !groups_steps(s) && !lanes &&
      c->src[0]->op != Op::CONST &&
      std::none_of(plan->buffer_specs.begin(), plan->buffer_specs.end(),
                   [&](const auto &buffer) { return buffer.source == c->src[0]; }))
    return false;
  if (lanes) {
    const bool matmul = c->op == Op::MATMUL && in.back() > 0;
    const bool cpu = backend == genType::C || backend == genType::LLVM;
    if ((!cpu && backend != genType::CUDA) || (!reduction && !matmul))
      return false;
    if (!block)
      return choice.fits(stage);
    const int outputs = checked_numel(stage.value->shape), width = s.transforms[0].amount;
    return width <= outputs && (cpu || outputs % width == 0);
  }
  if (groups_steps(s))
    return backend == genType::CUDA && reduction_size(in, axes) > 1 &&
           checked_numel(c->shape) <= 65536 / cuda_tree(s)->blocks;
  const bool tile = choice.tile || s == cuda_tile_transforms(checked_numel(stage.value->shape));
  if (!tile || backend != genType::CUDA || !reduction) return false;
  int inner = 1;
  for (size_t d = static_cast<size_t>(axes.back()) + 1; d < in.size(); ++d) inner *= in[d];
  return adjacent && inner == 1;
}

inline void render_test_plan(GeneratedKernel &generated) {
  switch (generated.backend) {
  case genType::CUDA: {
    auto code = generate_cuda(generated.plan, generated.kernel_name);
    generated.source = std::move(code.source);
    generated.launches = std::move(code.launches);
    break;
  }
  case genType::C: {
    auto code = generate_c(generated.plan, generated.kernel_name);
    generated.source = std::move(code.source);
    generated.cpu_stages = std::move(code.stages);
    break;
  }
  case genType::LLVM:
    generated.source = generate_llvm(generated.plan, generated.kernel_name);
    break;
  default:
    throw std::invalid_argument("no plan-aware renderer for this backend");
  }
}

inline size_t force_test_lanes(GeneratedKernel &generated, int width) {
  size_t forced = 0;
  for (auto &stage : generated.plan.stages)
    for (int axis = 0; stage.value && axis < static_cast<int>(stage.value->shape.size()); ++axis)
      if (strict_schedule_legal(stage, generated.backend, cpu_lanes_schedule(width, axis),
                                &generated.plan)) {
        stage.schedule = cpu_lanes_schedule(width, axis).of(stage);
        stage.reason = "test-selected lanes";
        ++forced;
        break;
      }
  if (forced) render_test_plan(generated);
  return forced;
}

inline size_t force_test_blocks(GeneratedKernel &generated, int width) {
  size_t forced = 0;
  for (auto &stage : generated.plan.stages) {
    const auto &c = stage.compute;
    if (!c || c->op != Op::MATMUL || c->src[0]->shape.size() < 2 || c->src[1]->shape.size() < 2 ||
        !strict_schedule_legal(stage, generated.backend, cpu_block_schedule(width), &generated.plan))
      continue;
    stage.schedule = cpu_block_schedule(width);
    stage.reason = "test-selected block";
    ++forced;
  }
  if (forced) render_test_plan(generated);
  return forced;
}

inline size_t force_test_schedule(GeneratedKernel &generated, const TestSchedule &s) {
  size_t forced = 0;
  for (auto &stage : generated.plan.stages)
    if (strict_schedule_legal(stage, generated.backend, s, &generated.plan)) {
      stage.schedule = s.of(stage);
      stage.reason = "test-selected " + schedule_text(stage.schedule);
      ++forced;
    }
  if (forced) render_test_plan(generated);
  return forced;
}

inline bool automatic_reduction_allowed(const StagePlan &stage, genType backend, ScheduleMode mode) {
  const auto &c = stage.compute;
  if (mode == ScheduleMode::Baseline || !c || c->op != Op::REDUCE)
    return false;
  auto kind = c->reduction.kind;
  const bool cpu = backend == genType::C || backend == genType::LLVM;
  const bool sum = kind == ReduceKind::Sum || kind == ReduceKind::Mean;
  if (cpu)
    for (int partials : {cpu_split_sum_lanes, 16})
      if (stage.schedule == StageSchedule{ScheduleKind::Scalar, 0, {{TransformKind::Group, 1, partials}}})
        return sum;
  if (backend == genType::CUDA && groups_steps(stage.schedule))
    return true;
  if (stage.schedule == cuda_thread_blocks()) {
    const int outputs = checked_numel(stage.value->shape);
    return backend == genType::CUDA && sum && outputs > 0 && outputs <= 4096 && outputs % 32 == 0;
  }
  if (!stage.schedule.transforms.empty()) {
    for (int width : {4, 8})
      for (int axis = 0; axis < static_cast<int>(stage.value->shape.size()); ++axis)
        if (strict_schedule_legal(stage, backend, cpu_lanes_schedule(width, axis)) &&
            stage.schedule == cpu_lanes_schedule(width, axis).of(stage))
          return sum;
    return false;
  }
  return false;
}

inline void scalar_reductions(GeneratedKernel &generated) {
  bool changed = false;
  for (auto &stage : generated.plan.stages)
    if (groups_steps(stage.schedule) || stage.schedule == cuda_thread_blocks()) {
      stage.schedule = {};
      changed = true;
    }
  if (changed) render_test_plan(generated);
}

inline Tensors host_inputs(const NumericCase &c) {
  Tensors inputs;
  for (const auto &h : c.inputs) inputs.push_back(std::make_shared<Tensor>(h.shape, h.values));
  return inputs;
}

template<class Kernel, class Equal, class Check>
void exercise_inputs(Kernel &kernel, const NumericCase &c, const Tensors &inputs,
                     Equal equal, Check check) {
  auto expected = c.ref(c.inputs).values;
  equal(run_poisoned(kernel, c.name), expected, c.name);
  equal(kernel.run(), expected, c.name + " repeat");
  Hosts rebound = c.inputs;
  for (size_t j = 0; j < rebound.size(); ++j) {
    for (size_t i = 0; i < rebound[j].values.size(); ++i)
      rebound[j].values[i] = static_cast<float>(static_cast<int>((i + j) % 11) - 5) / 7.0f;
    bool found = false;
    for (const auto &binding : kernel.generated().bindings) if (binding.input == inputs[j]) {
      kernel.bind_input(binding.argument_index, std::span<const float>(rebound[j].values));
      found = true;
    }
    check(found, c.name + " rebound input found");
  }
  equal(kernel.run(), c.ref(rebound).values, c.name + " borrowed inputs");
  if (!rebound[0].values.empty()) rebound[0].values[0] += 1.0f;
  equal(kernel.run(), c.ref(rebound).values, c.name + " fresh uploads");
  for (size_t j = 0; j < rebound.size(); ++j)
    for (const auto &binding : kernel.generated().bindings) if (binding.input == inputs[j])
      kernel.bind_input(binding.argument_index,
          std::make_shared<Tensor>(rebound[j].shape, rebound[j].values));
  equal(kernel.run(), c.ref(rebound).values, c.name + " owned inputs");
  kernel.reset_inputs();
  equal(kernel.run(), expected, c.name + " reset inputs");
}

#endif
