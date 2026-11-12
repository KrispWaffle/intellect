#ifndef INTELLECT_TESTS_CUDA_DIVISION_CASES_HPP
#define INTELLECT_TESTS_CUDA_DIVISION_CASES_HPP

#include "support/check.hpp"
#include "support/schedule_cases.hpp"
#include <bit>
#include <cstdint>

class CudaDivisionCases {
public:
  struct Divisor {
    const char *name;
    uint32_t bits;
    bool multiply;
  };

  static std::vector<Divisor> divisors() {
    return {
      {"one", 0x3f800000u, true}, {"minus_one", 0xbf800000u, true},
      {"two", 0x40000000u, true}, {"minus_two", 0xc0000000u, true},
      {"half", 0x3f000000u, true}, {"minus_half", 0xbf000000u, true},
      {"eight", 0x41000000u, true},
      {"largest_eligible", 0x7e800000u, true},
      {"minus_largest_eligible", 0xfe800000u, true},
      {"smallest_normal", 0x00800000u, true},
      {"eligible_subnormal", 0x00400000u, true},
      {"minus_eligible_subnormal", 0x80400000u, true},
      {"subnormal_reciprocal", 0x7f000000u, false},
      {"minus_subnormal_reciprocal", 0xff000000u, false},
      {"infinite_reciprocal", 0x00200000u, false},
      {"smallest_subnormal", 0x00000001u, false},
      {"three", 0x40400000u, false}, {"ten", 0x41200000u, false},
      {"minus_three", 0xc0400000u, false},
      {"above_two", 0x40000001u, false},
      {"below_two", 0x3fffffffu, false},
      {"zero", 0x00000000u, false}, {"minus_zero", 0x80000000u, false},
      {"infinity", 0x7f800000u, false}, {"minus_infinity", 0xff800000u, false},
      {"nan", 0x7fc12345u, false},
      {"canonical_nan", 0x7fc00000u, false},
      {"payload_nan", 0x7fc54321u, false},
      {"negative_nan", 0xffc12345u, false}
    };
  }

  static std::vector<float> values() {
    std::vector<float> result;
    for (uint32_t bits : {
        0x00000000u, 0x80000000u, 0x3f800000u, 0xbf800000u,
        0x3f800001u, 0xbf800001u, 0x3f7fffffu, 0xbf7fffffu,
        0x00000001u, 0x80000001u, 0x00000003u, 0x80000003u,
        0x007fffffu, 0x807fffffu, 0x00800000u, 0x80800000u,
        0x00800001u, 0x80800001u, 0x7f7fffffu, 0xff7fffffu,
        0x7f800000u, 0xff800000u, 0x7fc00000u, 0x7fc12345u,
        0xffc12345u, 0x7f812345u, 0xff812345u, 0x3eaaaaabu,
        0xbeaaaaabu, 0x4b800001u, 0xcb800001u, 0x40000000u,
        0xc0000000u, 0x3f000000u, 0xbf000000u})
      result.push_back(std::bit_cast<float>(bits));
    return result;
  }

  static GeneratedKernel division(const Divisor &divisor, bool optimize,
                                  ScheduleMode mode, bool reference = false) {
    auto data = values();
    auto input = tensor({static_cast<int>(data.size())}, data);
    float value = std::bit_cast<float>(divisor.bits);
    // An ARRAY divisor cannot be rewritten or folded. Baseline therefore
    // supplies an independent scalar division reference, even after codegen changes.
    auto denominator = reference ? tensor({1}, {value}) : tensor(value);
    GenerateOptions options{genType::CUDA};
    options.optimize = optimize;
    options.schedule = reference ? ScheduleMode::Baseline : mode;
    return generate(input / denominator, options);
  }

  static std::vector<StageSchedule> schedules() {
    return {StageSchedule{}, cuda_reduction_schedule(0), cuda_reduction_schedule(32),
            cuda_staged_schedule(), tree_reduction_schedule(32), tree_reduction_schedule(64),
            tree_reduction_schedule(64, 4)};
  }

  static GeneratedKernel mean(int columns, const StageSchedule &schedule,
                              bool optimize, bool epilogue = false,
                              bool reference = false) {
    auto data = values();
    std::vector<float> rows(data.size() * columns, 0.0f);
    // One nonzero term per row makes the sum independent of tree association.
    // 35 rows exercise the final partial CTA of the staged reduction.
    for (size_t row = 0; row < data.size(); ++row)
      if (columns) rows[row * columns + row % columns] = data[row];
    auto input = tensor({static_cast<int>(data.size()), columns}, rows);
    auto result = reference ? sum(input, {1}) / tensor({1}, {static_cast<float>(columns)})
                            : ::mean(input, {1});
    if (epilogue)
      result = result / (reference ? tensor({1}, {2.0f}) : tensor(2.0f));
    GenerateOptions options{genType::CUDA};
    options.optimize = optimize;
    options.schedule = epilogue && !reference ? ScheduleMode::Default : ScheduleMode::Baseline;
    auto generated = generate(result, options);
    if (!reference && schedule != StageSchedule{}) {
      if (epilogue) {
        // force_test_schedule intentionally accepts only unfused reductions.
        check(groups_steps(schedule) &&
              generated.plan.stages.size() == 1 &&
              generated.plan.stages[0].compute->op == Op::REDUCE &&
              generated.plan.stages[0].value != generated.plan.stages[0].compute,
              "constant mean fused tree fixture");
        generated.plan.stages[0].schedule = schedule;
        render_test_plan(generated);
      } else {
        check(force_test_schedule(generated, schedule) == 1,
              "constant mean " + std::to_string(columns) + " forced " + schedule_text(schedule));
      }
      check(std::count_if(generated.plan.stages.begin(), generated.plan.stages.end(),
                          [&](const StagePlan &stage) { return stage.schedule == schedule; }) == 1,
            "constant mean " + std::to_string(columns) + " runs " + schedule_text(schedule));
    }
    return generated;
  }
};

#endif
