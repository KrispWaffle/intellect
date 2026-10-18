#ifndef INTELLECT_TESTS_SCHEDULE_HPP
#define INTELLECT_TESTS_SCHEDULE_HPP

#include "numeric_cases.hpp"
#include "render/cuda.hpp"
#include <bit>
#include <limits>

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
  cases.push_back({{"schedule_signed_zero", {random({17, 15}), random({15, 33})},
                   [](const Tensors &t) { return matmul(t[0], t[1]) * tensor(-0.0f); },
                   [](const Hosts &h) {
                     return host_binary('*', host_matmul(h[0], h[1]), host_scalar(-0.0f));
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
                   }}, 1});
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
  cases.push_back({{"schedule_shared_matmul", {random({17, 31}), random({31, 33}), random({33})},
                   [](const Tensors &t) {
                     auto m = matmul(t[0], t[1]);
                     return (m + t[2]) + (m - t[2]);
                   },
                   [](const Hosts &h) {
                     auto m = host_matmul(h[0], h[1]);
                     return host_binary('+', host_binary('+', m, h[2]), host_binary('-', m, h[2]));
                   }}, 1});
  cases.push_back({{"schedule_shape_change", {random({17, 31}), random({31, 1}), random({17, 33})},
                   [](const Tensors &t) { return matmul(t[0], t[1]) + t[2]; },
                   [](const Hosts &h) { return host_binary('+', host_matmul(h[0], h[1]), h[2]); }}, 1});
  cases.push_back({{"schedule_epilogue_order", {random({17, 31}), random({31, 33}), random({33})},
                   [](const Tensors &t) { return t[2] - matmul(t[0], t[1]) / tensor(3.0f); },
                   [](const Hosts &h) {
                     return host_binary('-', h[2], host_binary('/', host_matmul(h[0], h[1]), host_scalar(3.0f)));
                   }}, 1});
  return cases;
}

// Exercise legal small and batched tiles without changing the measured auto policy.
inline GeneratedKernel force_test_tiles(GeneratedKernel generated) {
  for (auto &stage : generated.plan.stages) {
    const auto &m = stage.compute;
    if (m && m->op == Op::MATMUL && m->src[0]->shape.size() >= 2 &&
        m->src[1]->shape.size() >= 2 && m->src[0]->shape.back() > 0 &&
        checked_numel(m->shape) > 0) {
      stage.schedule = {ScheduleKind::CudaMatmul, 16, 16, 16};
      stage.reason = "test-selected strict tile";
    }
  }
  auto code = generate_cuda(generated.plan, generated.kernel_name);
  generated.source = std::move(code.source);
  generated.launches = std::move(code.launches);
  return generated;
}

#endif
