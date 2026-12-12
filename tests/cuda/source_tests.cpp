#include "intellect.hpp"
#include "backends/cuda/jit.hpp"
#include "backends/cuda/access.hpp"
#include "backends/cuda/render.hpp"
#include "compiler/program_plan.hpp"
#include "compiler/schedule_internal.hpp"
#include "render/asm.hpp"
#include "render/cstyle.hpp"
#include "render/llvm.hpp"
#include "support/check.hpp"
#include "support/cuda_division_cases.hpp"
#include "support/cuda_ops.hpp"
#include "support/schedule_cases.hpp"
#include <bit>
#include <cfenv>
#include <climits>
#include <functional>
#include <iostream>
#include <set>
#include <stdexcept>
#include <tuple>

class ConstantDivisionSourceTests {
  static void arithmetic(const std::string &source, bool multiply, const std::string &name) {
    check((source.find("__fmul_rn(") != std::string::npos) == multiply,
          name + " rounded multiplication presence");
    check((source.find("__fdiv_rn(") != std::string::npos) == !multiply,
          name + " rounded division presence");
  }
public:
  static void run() {
    for (bool optimize : {false, true}) {
      for (const auto &divisor : CudaDivisionCases::divisors()) {
        for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
          auto generated = CudaDivisionCases::division(divisor, optimize, mode);
          arithmetic(generated.source, divisor.multiply, divisor.name);
        }
        auto reference = CudaDivisionCases::division(divisor, optimize, ScheduleMode::Baseline, true);
        arithmetic(reference.source, false, std::string(divisor.name) + " scalar reference");
      }
      for (int columns : {3, 10, 32, 64}) {
        for (const auto &schedule : CudaDivisionCases::schedules()) {
          auto generated = CudaDivisionCases::mean(columns, schedule, optimize);
          arithmetic(generated.source, columns == 32 || columns == 64,
                     "mean " + std::to_string(columns) + " " + schedule_text(schedule));
        }
        auto fused = CudaDivisionCases::mean(columns, tree_reduction_schedule(64), optimize, true);
        check(fused.plan.stages.size() == 1 &&
              fused.plan.stages[0].value != fused.plan.stages[0].compute,
              "constant division remains in fused mean epilogue");
        check(fused.source.find("__fmul_rn(") != std::string::npos,
              "fused division by two uses multiplication");
        check((fused.source.find("__fdiv_rn(") != std::string::npos) == (columns == 3 || columns == 10),
              "fused mean retains non-power-of-two division");
      }
    }
  }
};

static Linearizer stages() {
  auto x = tensor({2, 3}, {1,2,3,4,5,6});
  auto graph = sum(x, {1}, true) + mean(x, {1}, true);
  ComputationGraph cg; Linearizer lin; lin.linearize(cg.lower(graph)); return lin;
}
static void input_qualifiers(const std::string &source, const KernelInfo &info) {
  size_t entries = 0;
  for (auto at = source.find("extern \"C\" __global__ void "); at != std::string::npos;
       at = source.find("extern \"C\" __global__ void ", at + 1)) {
    ++entries;
    auto begin = source.find('(', at), end = source.find(')', begin);
    auto signature = source.substr(begin + 1, end - begin - 1);
    std::string expected;
    for (size_t i = 0; i < info.num_globals; ++i) {
      if (i) expected += ", ";
      expected += info.roles[i] != BufferRole::Input        ? "float *"
                  : info.storage[i] == StorageType::F32 ? "const float *__restrict__ "
                                                        : "const unsigned short *__restrict__ ";
      expected += param_name(info, i);
    }
    check(signature == expected, "only input bindings are const restrict in every entry");
  }
  check(entries != 0, "qualifier test has emitted entries");
}
static void input_qualifiers(const GeneratedKernel &g) {
  if (g.launches.empty()) return;
  KernelInfo info;
  info.num_globals = g.bindings.size();
  for (const auto &b : g.bindings) {
    info.roles.push_back(b.role);
    info.storage.push_back(b.storage);
  }
  input_qualifiers(g.source, info);
}
static void scratch_reuse_qualifiers() {
  auto x = std::make_shared<Tensor>(std::vector<int>{4,37},std::vector<float>(148,1.0f));
  auto v = sum(x,{1},true);
  for (int i = 0; i < 3; ++i) v = sum(v,{1},true);
  GenerateOptions options{genType::CUDA}; options.optimize = false;
  auto g = generate(v,options);
  auto access = cuda_detail::prepare_cuda_access(g,{.reuse_scratch = true});
  check(access->verified_access() && access->physical_bytes() < access->logical_bytes(),
        "qualifier fixture actually shares scratch slots");
  input_qualifiers(g);
  check(force_test_schedule(g,cuda_reduction_tile()) > 0,
        "scratch qualifier fixture uses tiled reductions");
  input_qualifiers(g);
}
static void constant_tie_sources() {
  auto shielded = [](const std::string &source) {
    check(source.find("__dadd_rn(") == std::string::npos && source.find("__dsub_rn(") == std::string::npos,
          "constant arithmetic stays float32");
    check(source.find("blockIdx.x >= gridDim.x") == std::string::npos,
          "shield does not depend on blockIdx.x");
    return source.find("blockIdx.y >= gridDim.y") != std::string::npos;
  };
  auto x = tensor({2, 3}, {1, 2, 3, 4, 5, 6}), y = tensor({2, 3}, {6, 5, 4, 3, 2, 1});
  const auto a = tensor(std::bit_cast<float>(0x3fd6e74au)), b = tensor(std::bit_cast<float>(0xbf0f3c25u));
  const auto u8 = packed({4}, StorageType::U8, {0, 1, 100, 255});
  const auto e8m0 = packed({2, 3}, StorageType::E8M0, {0, 1, 127, 128, 254, 255});
  const auto mask = tensor({2, 3}, {1, 0, 1, 0, 1, 0});
  const auto zeros_1024 = tensor({1024}, std::vector<float>(1024, 0.0f));
  std::vector<float> square(17 * 17);
  for (size_t i = 0; i < square.size(); i++)
    square[i] = static_cast<float>(i % 7);
  const auto m = tensor({17, 17}, square);
  for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
    GenerateOptions cuda{genType::CUDA};
    cuda.schedule = mode;
    for (const auto &[name, root, intrinsic] :
         {std::tuple{"x + y", x + y, "__fadd_rn("},
          {"x + 1", x + tensor(1.0f), "__fadd_rn("},
          {"x - y", x - y, "__fsub_rn("},
          {"sum(x) + 1", sum(x, {1}) + tensor(1.0f), "__fadd_rn("},
          {"x - row sums", x - sum(x, {1}, true), "__fsub_rn("},
          {"sum(where(mask, x, y))", sum(where(mask, x, y)), "__fadd_rn("}}) {
      const auto source = generate(root, cuda).source;
      check(source.find(intrinsic) != std::string::npos && !shielded(source),
            std::string(name) + " keeps plain float32 arithmetic");
    }
    for (const auto &[name, root] :
         {std::pair{"maximum(a, a) + b", maximum(a, a) + b},
          {"rows + maximum(a, a) + b", (x - sum(x, {1}, true)) + (maximum(a, a) + b)},
          {"constant scatter_add", scatter_add(expand(a, {2, 2}), expand(tensor(0.0f), {1}), expand(b, {1, 2}))},
          {"minimum(u8, b) + a", minimum(u8, b) + a},
          {"pow(x, x < x) * a + b", pow(x, less(x, x)) * a + b},
          {"walked scatter_add", scatter_add(expand(a, {8192, 8}), expand(tensor(0.0f), {4}), expand(b, {4, 8}))},
          {"where(e8m0, a, x) + b", where(e8m0, a, x) + b},
          {"where(mask, a, where(mask, x, a)) + b", where(mask, a, where(mask, x, a)) + b},
          {"one-output tree min", min((maximum(a, a) + b) + zeros_1024)},
          {"where equality arm add", sum(where(equal(x, a), x + b, x), {1})},
          {"where equality non-arm sink", sum(where(equal(x, a), x + b, y), {1})}})
      check(shielded(generate(root, cuda).source), std::string(name) + " shields its add");
  }
  {
    const auto table = tensor({8, 64}, std::vector<float>(8 * 64, 1.0f));
    const auto vals = tensor({4, 64}, std::vector<float>(4 * 64, 2.0f));
    const auto ids = tensor({4}, {0.0f, 1.0f, 2.0f, 3.0f});
    GenerateOptions def{genType::CUDA};
    def.schedule = ScheduleMode::Default;
    const auto scattered = generate(scatter_add(table, ids, vals), def);
    check(scattered.launches.at(0).schedule.kind == ScheduleKind::CudaScatter &&
              scattered.source.find("__fadd_rn(") != std::string::npos && !shielded(scattered.source),
          "CudaScatter of arrays keeps plain float32 arithmetic");
  }
  const auto tiled = force_test_tiles(generate(matmul(m, m), {genType::CUDA})).source;
  check(tiled.find("__syncthreads();") != std::string::npos && tiled.find("__fadd_rn(") != std::string::npos &&
            !shielded(tiled),
        "a padded tiled matmul keeps plain float32 arithmetic");
  GenerateOptions unoptimized{genType::CUDA};
  unoptimized.optimize = false;
  check(shielded(generate(a + b, unoptimized).source), "unoptimized a + b shields its add");
  auto v = sum(x, {1}, true) + (a + b);
  for (int i = 0; i < 3; ++i)
    v = sum(v, {1}, true) - (maximum(a, a) - b);
  const auto chain = generate(v, unoptimized);
  check(shielded(chain.source), "the stage chain shields constant arithmetic");
  check(cuda_detail::prepare_cuda_access(chain, {.reuse_scratch = true})->verified_access(),
        "shielded constant arithmetic keeps verified buffer access");
}
static void nan_and_signed_zero_sources() {
  const auto x = tensor({2, 3}, {1, 2, 3, 4, 5, 6}), y = tensor({2, 3}, {6, 5, 4, 3, 2, 1});
  const auto mask = tensor({2, 3}, {1, 0, 1, 0, 1, 0});
  const auto u8 = packed({4}, StorageType::U8, {0, 1, 100, 255});
  const auto rows = tensor({2, 64}, std::vector<float>(128, 1.0f));
  const auto img = tensor({1, 2, 8, 8}, std::vector<float>(128, 0.5f));
  const auto scatter_ids = tensor({4}, {0, 1, 2, 3});
  const auto scatter_vals = tensor({4, 8}, std::vector<float>(32, 1.0f));
  const auto a = tensor(std::bit_cast<float>(0x3fd6e74au));
  const auto k1 = maximum(tensor(1.0f), tensor(1.0f));
  const auto doubled = minimum(x, tensor(1.0f)) * tensor(2.0f);
  const auto halved = minimum(x, tensor(1.0f)) / tensor(2.0f);

#ifdef FE_INVALID
  const auto with_snan = maximum(x, tensor(std::bit_cast<float>(0x7f800001u)));
  std::feclearexcept(FE_INVALID);
  const auto snan_source = generate(with_snan, {genType::CUDA}).source;
  check(std::fetestexcept(FE_INVALID) == 0, "generating maximum(x, sNaN) must not raise FE_INVALID");
  check(snan_source.find("0x7f800001u") != std::string::npos, "maximum preserves the signaling NaN literal");
#endif

  for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
    GenerateOptions cuda{genType::CUDA};
    cuda.schedule = mode;
    for (const auto &[name, root] :
         {std::pair{"minimum(-a, abs(x))", minimum(-a, abs(x))},
          {"less(-a, abs(x))", less(-a, abs(x))},
          {"row stage abs", (rows - sum(rows, {1}, true)) + minimum(-a, abs(rows))}}) {
      const auto gen = generate(root, cuda);
      check(gen.source.find("fabsf(") == std::string::npos &&
                gen.source.find("intellect_abs(") != std::string::npos,
            std::string(name) + " avoids PTX abs.f32");
      check(gen.source.find("intellect_select(") == std::string::npos,
            std::string(name) + " keeps direct select for non-zero constants");
      check(cuda_detail::prepare_cuda_access(gen, {.reuse_scratch = true})->verified_access(),
            std::string(name) + " keeps verified buffer access");
    }
    for (const auto &[name, root] :
         {std::pair{"x + y", x + y},
          {"relu(x)", relu(x)},
          {"clamp(x, 0, 1)", minimum(maximum(x, tensor(0.0f)), tensor(1.0f))},
          {"minimum(x, y)", minimum(x, y)},
          {"where(mask, x, y)", where(mask, x, y)},
          {"leaky_relu(x)", nn::leaky_relu(x)},
          {"pad(x, +0)", pad(x, {{1, 1}, {0, 0}}, 0.0f)},
          {"pad(x, -0)", pad(x, {{1, 1}, {0, 0}}, -0.0f)},
          {"concat(x, y)", concat({x, y}, 0)},
          {"cumsum(x)", cumsum(x, 0)},
          {"max_pool2d(3,1,0)", nn::max_pool2d(img, 3, 1, 0)},
          {"max_pool2d(3,1,1)", nn::max_pool2d(img, 3, 1, 1)},
          {"max_pool2d(relu)", nn::max_pool2d(relu(img), 3, 1, 1)},
          {"relu(max_pool2d)", relu(nn::max_pool2d(img, 3, 1, 1))},
          {"relu(pad(x, +0))", relu(pad(x, {{1, 1}, {0, 0}}, 0.0f))},
          {"argmax", argmax(rows, 1)},
          {"walked scatter_add",
           scatter_add(expand(tensor(0.0f), {8192, 8}), scatter_ids, scatter_vals)}}) {
      const auto source = generate(root, cuda).source;
      check(source.find("intellect_abs(") == std::string::npos &&
                source.find("intellect_select(") == std::string::npos,
            std::string(name) + " emits neither abs nor bitwise select helper");
    }
    auto deep_lt = less(x, tensor(0.0f));
    for (int i = 0; i < 8; ++i)
      deep_lt = equal(deep_lt, tensor(0.0f));
    for (const auto &[name, root] :
         {std::pair{"maximum(u8, -0)", maximum(u8, tensor(-0.0f))},
          {"where(x, 1, -0)", where(x, tensor(1.0f), tensor(-0.0f))},
          {"where(less(x, +0), x, +0)", where(less(x, tensor(0.0f)), x, tensor(0.0f))},
          {"where after minimum * 2", where(less(doubled, tensor(0.0f)), doubled, tensor(0.0f))},
          {"where after minimum / 2", where(less(halved, tensor(0.0f)), halved, tensor(0.0f))},
          {"where(less(x, -0), x, +0)", where(less(x, tensor(-0.0f)), x, tensor(0.0f))},
          {"where(!!less(x, +0), x, +0)",
           where(equal(equal(less(x, tensor(0.0f)), tensor(0.0f)), tensor(0.0f)), x, tensor(0.0f))},
          {"where(equal^8(less(x, +0), +0), x, +0)", where(deep_lt, x, tensor(0.0f))},
          {"where(minimum(less(x, +0), 2), x, +0)",
           where(minimum(less(x, tensor(0.0f)), tensor(2.0f)), x, tensor(0.0f))},
          {"where(where(1, less(x, +0), +0), x, +0)",
           where(where(tensor(1.0f), less(x, tensor(0.0f)), tensor(0.0f)), x, tensor(0.0f))},
          {"where(pow(less(x, +0), 2), x, +0)",
           where(pow(less(x, tensor(0.0f)), tensor(2.0f)), x, tensor(0.0f))},
          {"where(less(2.5, where(less(x, +0), 3, 2)), x, +0)",
           where(less(tensor(2.5f), where(less(x, tensor(0.0f)), tensor(3.0f), tensor(2.0f))), x,
                 tensor(0.0f))},
          {"where(less(x, less(x, x)), x, +0)", where(less(x, less(x, x)), x, tensor(0.0f))},
          {"where(less(x, relu(x)), x, +0)", where(less(x, relu(x)), x, tensor(0.0f))},
          {"where(less(u8, minimum(+0, u8)), u8, -0)",
           where(less(u8, minimum(tensor(0.0f), u8)), u8, tensor(-0.0f))},
          {"where(equal(u8, 2), u8 * -0.5, -0)",
           where(equal(u8, tensor(2.0f)), u8 * tensor(-0.5f), tensor(-0.0f))},
          {"where(less(0.5, equal(u8, 1)), -u8, -0)",
           where(less(tensor(0.5f), equal(u8, tensor(1.0f))), -u8, tensor(-0.0f))},
          {"minimum(where(x<0, -0, 5), 1)",
           minimum(where(less(x, tensor(0.0f)), tensor(-0.0f), tensor(5.0f)), tensor(1.0f))},
          {"row stage where(x, 1, -0)",
           (rows - sum(rows, {1}, true)) + where(rows, tensor(1.0f), tensor(-0.0f))},
          {"inlined where loop arm",
           max(tensor(1.0f) / where(less(rows, tensor(0.0f)), k1 * tensor(-0.0f), k1), {1})}}) {
      const auto gen = generate(root, cuda);
      check(gen.source.find("intellect_select(") != std::string::npos,
            std::string(name) + " uses bitwise select");
      check(cuda_detail::prepare_cuda_access(gen, {.reuse_scratch = true})->verified_access(),
            std::string(name) + " keeps verified buffer access");
    }
    if (mode == ScheduleMode::Default) {
      const auto ids8 = tensor({8}, {0, 2, 4, 6, 8, 10, 12, 14});
      for (const auto &[name, table_v, val_v] :
           {std::tuple{"scatter(-0, -1)", -0.0f, -1.0f}, {"scatter(-1, -0)", -1.0f, -0.0f}}) {
        const auto gen = generate(
            scatter(expand(tensor(table_v), {64, 64}), ids8, expand(tensor(val_v), {8, 64})), cuda);
        check(gen.launches.at(0).schedule.kind == ScheduleKind::CudaScatter &&
                  gen.source.find("gridDim.y") != std::string::npos,
              std::string(name) + " shields -0 constant in scatter stage");
      }
      const auto plain_scatter = generate(
          scatter(expand(tensor(0.0f), {64, 64}), ids8, expand(tensor(1.0f), {8, 64})), cuda);
      check(plain_scatter.launches.at(0).schedule.kind == ScheduleKind::CudaScatter &&
                plain_scatter.source.find("gridDim.y") == std::string::npos &&
                plain_scatter.source.find("intellect_select(") == std::string::npos,
            "scatter(+0, 1) emits no shield or bitwise select");
    }
    GenerateOptions unopt = cuda;
    unopt.optimize = false;
    const auto inlined = generate(
        max(where(rows, tensor(1.0f), tensor(1.0f) * tensor(-0.0f)), {1}), unopt);
    check(inlined.source.find("intellect_select(") != std::string::npos &&
              inlined.source.find("!= 0.0f) ?") == std::string::npos,
          "unoptimized inlined where loop arm keeps bitwise select");
    const auto neg_mask = generate(
        where(tensor(1.0f) * tensor(-1.0f), -less(x, tensor(0.0f)), tensor(0.0f) * tensor(-1.0f)),
        unopt);
    check(neg_mask.source.find("__fmul_rn(__uint_as_float(__float_as_uint(") != std::string::npos,
          "negated comparison mask shields negative multiply");
    const auto empty = generate(minimum(-a, abs(zeros({0}))), cuda);
    check(empty.launches.empty() && empty.source.empty(), "empty minimum(-a, abs(empty)) emits no launches");
  }
}
static void scheduled_sources() {
  for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default})
    for (bool optimize : {false, true}) for (const auto &c : schedule_cases()) {
      Tensors inputs;
      for (const auto &h : c.numeric.inputs)
        inputs.push_back(std::make_shared<Tensor>(h.shape, h.values));
      GenerateOptions options{genType::CUDA};
      options.optimize = optimize; options.schedule = mode;
      auto generated = force_test_tiles(generate(c.numeric.build(inputs), options));
      input_qualifiers(generated);
      size_t tiles = 0;
      for (const auto &launch : generated.launches) {
        if (!tiled_schedule(launch.schedule)) continue;
        ++tiles;
        check(launch.block_x == 256 && launch.shared_bytes == 2 * 16 * 16 * sizeof(float),
              c.numeric.name + " tile resources");
      }
      check(tiles == c.tiled_stages, c.numeric.name + " expected tiled path");
      if (tiles) check(generated.source.find("__syncthreads") != std::string::npos,
                       c.numeric.name + " shared tile barriers");
      check(generated.source.find("__fmul_rn") != std::string::npos ||
            generated.launches.empty() || c.tiled_stages == 0, c.numeric.name + " strict multiplication");
    }
  auto a = std::make_shared<Tensor>(std::vector<int>{17, 31}, std::vector<float>(17 * 31, 1.0f));
  auto b = std::make_shared<Tensor>(std::vector<int>{31, 33}, std::vector<float>(31 * 33, 1.0f));
  GenerateOptions baseline{genType::CUDA};
  baseline.schedule = ScheduleMode::Baseline;
  auto scalar = generate(matmul(a, b), baseline).source;
  check(scalar.find("__syncthreads") == std::string::npos, "Baseline matmul stays scalar");
  check(scalar.find("__fmul_rn") != std::string::npos, "Baseline matmul strict multiply");
}
static std::string entry_body(const std::string &source, const std::string &entry) {
  auto begin = source.find("void " + entry + "(");
  check(begin != std::string::npos, entry + " entry");
  auto end = source.find("extern \"C\"", begin);
  return source.substr(begin, end == std::string::npos ? std::string::npos : end - begin);
}
static size_t occurrences(const std::string &text, const std::string &needle) {
  size_t n = 0;
  for (auto at = text.find(needle); at != std::string::npos; at = text.find(needle, at + 1)) ++n;
  return n;
}
static void reduction_sources() {
  size_t tiled = 0;
  const auto tile = cuda_reduction_tile();
  for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default})
    for (bool optimize : {false, true}) for (const auto &c : strict_schedule_cases()) {
      const auto &name = c.numeric.name;
      auto inputs = host_inputs(c.numeric);
      GenerateOptions options{genType::CUDA};
      options.optimize = optimize; options.schedule = mode; options.kernel_name = "r";
      auto base = generate(c.numeric.build(inputs), options);
      scalar_reductions(base);
      auto g = base;
      size_t forced = force_test_schedule(g, tile);
      input_qualifiers(g);
      size_t expected = c.cuda_tiles;
      for (const auto &actual : base.plan.stages)
        if (actual.compute && actual.compute->op == Op::REDUCE) {
          auto stage = actual;
          stage.value = stage.compute;
          if (strict_schedule_legal(stage, genType::CUDA, tile) &&
              !strict_schedule_legal(actual, genType::CUDA, tile, &base.plan)) {
            check(expected > 0, name + " fused reduction is in the Baseline inventory");
            --expected;
          }
        }
      check(forced == expected, name + " forced CUDA reductions");
      check(g.launches.size() == base.launches.size(), name + " launch count");
      size_t seen = 0;
      std::vector<const StagePlan *> launched;
      for (const auto &stage : g.plan.stages)
        if (checked_numel(stage.value->shape)) launched.push_back(&stage);
      check(launched.size() == g.launches.size(), name + " one launch per nonempty stage");
      for (size_t i = 0; i < g.launches.size(); ++i) {
        const auto &l = g.launches[i], &old = base.launches[i];
        check(l.entry_name == old.entry_name && l.output_numel == old.output_numel &&
              l.destination_buffer == old.destination_buffer && l.read_buffers == old.read_buffers,
              name + " launch identity");
        if (l.schedule != cuda_tile_transforms(static_cast<int>(l.output_numel))) {
          check(l.schedule == old.schedule && l.grid_x == old.grid_x &&
                l.block_x == old.block_x && l.shared_bytes == old.shared_bytes, name + " other launches");
          continue;
        }
        ++seen;
        const auto geometry = expected_reduction_geometry(l.output_numel);
        check(l.block_x == geometry.block_x && l.shared_bytes == geometry.shared_bytes &&
              l.grid_x == geometry.grid_x, name + " reduction geometry");
        auto body = entry_body(g.source, l.entry_name);
        check(body.find("fma") == std::string::npos && body.find("atomic") == std::string::npos &&
              body.find("__shfl") == std::string::npos, name + " no fused or reassociated arithmetic");
        ++tiled;
        check(body.find("extern __shared__ float shared[]") != std::string::npos, name + " dynamic tile");
        const auto &reduce = *launched[i]->compute;
        const int terms = reduction_size(reduce.src[0]->shape, reduce.reduction.axes);
        check(occurrences(body, "__syncthreads();") == 2u * ((terms >= 32) + (terms % 32 != 0)),
              name + " load and reuse barriers");
        check(body.find("return") == std::string::npos, name + " no early exit around barriers");
      }
      check(seen == forced, name + " one launch per forced stage");
    }
  check(tiled > 50, "reduction sources exercised");
}
static void row_sources() {
  auto ramp = [](std::vector<int> shape) {
    std::vector<float> values(checked_numel(shape));
    for (size_t i = 0; i < values.size(); ++i) values[i] = static_cast<float>(i % 7);
    return tensor(std::move(shape), std::move(values));
  };
  for (int columns : {32, 33, 64}) {
    auto x = ramp({3, columns});
    auto centered = x - mean(x, {1}, true);
    auto norm = centered / sqrt(mean(centered * centered, {1}, true) + tensor(1e-5f));
    const std::string c = std::to_string(columns);
    const size_t threads = columns == 32 ? 32 : 64;
    for (const auto &[label, root, sums, selections] :
         {std::tuple{std::string("norm"), norm, size_t{2}, size_t{0}},
          {"softmax", nn::softmax(x), 1, 1},
          {"max_rows", x - (max)(x, {1}, true), 0, 1},
          {"min_max_rows", x - (min)(x, {1}, true) + (max)(x, {1}, true), 0, 2}}) {
      const auto name = label + " " + c;
      auto g = generate(root, {genType::CUDA});
      check(g.launches.size() == 1 && g.launches[0].schedule.kind == ScheduleKind::CudaTreeRow &&
            g.launches[0].block_x == threads, name + " one row launch");
      input_qualifiers(g);
      const auto body = entry_body(g.source, g.launches[0].entry_name);
      check(body.find("__shared__ float row_terms[" + c + "];") != std::string::npos &&
            body.find("__shared__ float row_stats[" + std::to_string(sums + selections) + "];") !=
                std::string::npos, name + " static row buffers");
      const size_t block_folds = sums + selections;
      check(occurrences(body, "__syncthreads();") ==
                2 * (sums + selections) + (threads > 32 ? block_folds : 0), name + " barriers");
      check(occurrences(body, "__shared__ float tree_value[") == (threads > 32 ? block_folds : 0),
            name + " each block fold owns its shared partials");
      check(occurrences(body, "if (threadIdx.x == 0u)") == 0, name + " no thread sums a row alone");
      check(occurrences(body, "for (int j = (int)lane; j < " + c + "; j += (int)blockDim.x)") == sums,
            name + " sums stride the block");
      check(occurrences(body, "for (int j = 1 + (int)lane; j < " + c + "; j += (int)blockDim.x) {") ==
                selections, name + " each thread folds its strided columns after term 0");
      check(body.find("__shfl_down_sync") != std::string::npos, name + " folds combine across threads");
      check(body.find("return") == std::string::npos, name + " no early exit around barriers");
      check(body.find("fma") == std::string::npos && body.find("atomic") == std::string::npos,
            name + " no fused arithmetic or atomics");
      check(occurrences(body, "acc = __fadd_rn(acc, row_terms[j]);") == sums &&
            occurrences(body, "float acc = __uint_as_float(0u);") == sums, name + " sums from +0");
      if (label == "norm") {
        const char *division = columns == 32   ? "__fmul_rn(acc, __uint_as_float(0x3d000000u))"
                               : columns == 64 ? "__fmul_rn(acc, __uint_as_float(0x3c800000u))"
                                               : "__fdiv_rn(acc, __uint_as_float(0x42040000u))";
        check(occurrences(body, division) == 2, name + " mean division");
      } else {
        check(body.find("if (!(acc > term || acc != acc)) {") != std::string::npos &&
              occurrences(body, "float acc = row_terms[0];") == selections,
              name + " max seeds with term 0 and keeps NaN");
      }
    }
  }
}
static void row_elementwise_ops() {
  auto node = [](Op op, std::vector<IOpPtr> sources, std::vector<int> shape) {
    auto n = std::make_shared<IOp>();
    n->op = op;
    n->dtype = Dtype::FLOAT;
    n->src = std::move(sources);
    n->shape = std::move(shape);
    return n;
  };
  auto x = node(Op::ARRAY, {}, {3, 40});
  auto row_sum = node(Op::REDUCE, {x}, {3, 1});
  row_sum->reduction = {ReduceKind::Sum, {1}, true};
  std::set<Op> grouped;
  for (int value = 0; value < 256; ++value)
    if (schedule_detail::row_group(node(static_cast<Op>(value), {row_sum, x, x}, {3, 40}), {}))
      grouped.insert(static_cast<Op>(value));

  auto ramp = [](float offset) {
    std::vector<float> values(120);
    for (size_t i = 0; i < values.size(); ++i) values[i] = offset + static_cast<float>(i % 7);
    return tensor({3, 40}, std::move(values));
  };
  auto a = ramp(0.5f), b = ramp(1.25f);
  auto t = a + sum(a, {1}, true);
  t = (t - b) * b / b / tensor(4.0f);
  t = minimum(maximum(t, b), a);
  t = where(less(t, b), t, b) + equal(t, a);
  auto root = cos(sin(pow(erf(tanh(abs(sqrt(log(exp(t)))))), b))) *
              stateless_uniform(tensor(2.0f), {3, 40}, 1);
  for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
    GenerateOptions options{genType::CUDA};
    options.schedule = mode;
    options.optimize = false;
    auto g = generate(root, options);
    input_qualifiers(g);
    if (mode == ScheduleMode::Baseline) continue;
    check(g.launches.size() == 1 && g.launches[0].schedule.kind == ScheduleKind::CudaTreeRow,
          "every elementwise op in one row launch");
    std::set<Op> present;
    std::vector<IOpPtr> pending{g.plan.root};
    while (!pending.empty()) {
      auto n = pending.back();
      pending.pop_back();
      if (n->op != Op::ARRAY && n->op != Op::CONST && n->op != Op::REDUCE) present.insert(n->op);
      pending.insert(pending.end(), n->src.begin(), n->src.end());
    }
    check(present == grouped, "the row group renders every op row_group accepts");
  }
}
static size_t count(const std::string &text, const std::string &part) {
  size_t n = 0;
  for (auto at = text.find(part); at != std::string::npos; at = text.find(part, at + 1)) ++n;
  return n;
}
static void narrow_sources() {
  for (StorageType type : {StorageType::F16, StorageType::BF16}) {
    const std::string widen = type == StorageType::F16 ? "intellect_f16" : "intellect_bf16",
                      other = type == StorageType::F16 ? "intellect_bf16" : "intellect_f16";
    auto narrow = [&](std::vector<int> shape) {
      return tensor(shape, type, std::vector<std::uint16_t>(checked_numel(shape), 0x3c00));
    };
    auto w = narrow({64, 256}), table = narrow({100, 16});
    auto x = tensor({256}, std::vector<float>(256, 1)), rows = tensor({8, 256}, std::vector<float>(2048, 1));
    auto ids = tensor({3}, {3, 0, 99}), values = tensor({3, 16}, std::vector<float>(48, 2));
    const std::vector<std::pair<std::string, std::shared_ptr<Tensor>>> graphs = {
        {"elementwise", w * x},
        {"row sum", sum(w * x, {1})},
        {"transposed matmul", matmul(rows, transpose(w))},
        {"row softmax", nn::softmax(w * x)},
        {"gather", gather(table, ids)},
        {"scatter", scatter(table, ids, values)},
        {"two narrow inputs", w * narrow({64, 256})}};
    for (const auto &[name, graph] : graphs)
      for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
        GenerateOptions options{genType::CUDA};
        options.schedule = mode;
        const auto g = generate(graph, options);
        const std::string what = name + " " + storage_name(type) + (mode == ScheduleMode::Baseline ? " Baseline" : " Default");
        input_qualifiers(g);
        size_t narrow_inputs = 0;
        for (const auto &b : g.bindings) {
          if (b.storage == StorageType::F32) continue;
          ++narrow_inputs;
          const std::string read = "buf" + std::to_string(b.argument_index) + "[";
          check(count(g.source, read) > 0 && count(g.source, read) == count(g.source, widen + "(" + read),
                what + ": every read of " + read + "] widens it");
        }
        check(narrow_inputs == (name == "two narrow inputs" ? 2u : 1u), what + ": narrow bindings");
        check(count(g.source, "float " + widen + "(") == 1 && g.source.find(other) == std::string::npos,
              what + ": defines the one widening it calls");
        check(cuda_detail::prepare_cuda_access(g, {.reuse_scratch = true})->verified_access(),
              what + ": the runtime verifies its access plan");
      }
  }
  auto f32 = generate(tensor({2}, {1, 2}) * tensor({2}, {3, 4}), {genType::CUDA}).source;
  check(f32.find("intellect_") == std::string::npos, "a float32 kernel defines no widening");
}
static void source_descriptions() {
  const CudaSourceKernel scale{
      "extern \"C\" __global__ void scale(const float *x, float *out) {\n"
      "  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;\n"
      "  if (i < 6) out[i] = 2.0f * x[i];\n}\n",
      "scale", {{2,3}}, {6}, 1, 32, 0};
  using Mutation = std::function<void(CudaSourceKernel &)>;
  const std::vector<std::tuple<std::string, Mutation, std::string>> rejected = {
    {"empty source", [](auto &k) { k.source.clear(); }, "source is empty"},
    {"entry starting with a digit", [](auto &k) { k.entry = "2scale"; }, "entry '2scale' is not a valid kernel name"},
    {"keyword entry", [](auto &k) { k.entry = "float"; }, "entry 'float' is not a valid kernel name"},
    {"empty entry", [](auto &k) { k.entry.clear(); }, "entry '' is not a valid kernel name"},
    {"entry the source only contains", [](auto &k) { k.entry = "scal"; }, "source never names entry 'scal'"},
    {"entry inside another name", [](auto &k) { k.entry = "cale"; }, "source never names entry 'cale'"},
    {"entry the source never names", [](auto &k) { k.entry = "missing"; }, "source never names entry 'missing'"},
    {"entry only in comments", [](auto &k) { k.source += "// doubled\n/* doubled */\n"; k.entry = "doubled"; },
     "source never names entry 'doubled'"},
    {"NUL inside the source", [](auto &k) { k.source += std::string(1, '\0'); },
     "source contains a NUL character"},
    {"entry only in a string", [](auto &k) { k.source += "const char *name = \"doubled\";\n"; k.entry = "doubled"; },
     "source never names entry 'doubled'"},
    {"zero input dimension", [](auto &k) { k.inputs[0] = {2,0}; }, "input 0 has shape [2,0]; every dimension must be at least 1"},
    {"negative input dimension", [](auto &k) { k.inputs[0] = {-6}; }, "input 0 has shape [-6]"},
    {"zero second input", [](auto &k) { k.inputs.push_back({0}); }, "input 1 has shape [0]"},
    {"zero output dimension", [](auto &k) { k.output = {6,0}; }, "output has shape [6,0]"},
    {"negative output dimension", [](auto &k) { k.output = {-1}; }, "output has shape [-1]"},
    {"input above INT_MAX elements", [](auto &k) { k.inputs[0] = {65536,32768}; },
     "input 0 has shape [65536,32768] with more than INT_MAX elements"},
    {"output above INT_MAX elements", [](auto &k) { k.output = {INT_MAX,2}; }, "output has shape"},
    {"zero grid", [](auto &k) { k.grid = 0; }, "grid must be between 1 and 2147483647 blocks, got 0"},
    {"grid above 2^31-1", [](auto &k) { k.grid = 1u << 31; }, "got 2147483648"},
    {"zero block", [](auto &k) { k.block = 0; }, "block must be between 1 and 1024 threads, got 0"},
    {"block above 1024", [](auto &k) { k.block = 1025; }, "got 1025"},
    {"shared bytes above 48 KiB", [](auto &k) { k.shared_bytes = 48 * 1024 + 1; },
     "shared_bytes must be at most 49152, got 49153"},
  };
  for (const auto &[name, mutate, expected] : rejected) {
    auto bad = scale; mutate(bad);
    auto message = rejects_exactly<std::invalid_argument>([&] { CudaJitKernel::compile_source(bad); }, name,
                                                          "cuda jit: ");
    check(message.find(expected) != std::string::npos, name + ": expected '" + expected + "', got: " + message);
    auto nerve = rejects_exactly<std::invalid_argument>([&] { NerveKernel::compile_source(bad); }, "Nerve: " + name,
                                                        "nerve: ");
    check(nerve.find(expected) != std::string::npos, "Nerve: " + name + ": expected '" + expected + "', got: " + nerve);
  }
  auto edge = scale;
  edge.source.replace(edge.source.find("scale("),6,"scale\n  (");
  edge.grid = INT_MAX; edge.block = 1024; edge.shared_bytes = 48 * 1024; edge.output = {}; edge.inputs = {};
  auto k = cuda_detail::source_kernel(edge, "cuda jit");
  check(k.launches.size() == 1 && k.launches[0].grid_x == static_cast<uint32_t>(INT_MAX) &&
        k.launches[0].block_x == 1024 && k.launches[0].shared_bytes == 48 * 1024 &&
        k.bindings.size() == 1 && k.bindings[0].numel == 1, "limits, a scalar output and no inputs are accepted");
  auto macro = scale;
  macro.source = "#define KERNEL(name) extern \"C\" __global__ void name /* entry */ (float *out)\n"
                 "KERNEL(made) { out[threadIdx.x] = 1.0f; }\n";
  macro.entry = "made"; macro.inputs = {};
  check(cuda_detail::source_kernel(macro, "cuda jit").launches[0].entry_name == "made", "an entry defined through a macro is accepted");
  auto quoted = scale;
  quoted.source = "// the kernel's \"input\"\n__device__ const char quote = '\"';\n" + scale.source;
  check(cuda_detail::source_kernel(quoted, "cuda jit").launches[0].entry_name == "scale",
        "an entry after comments and literals that hold quotes is found");
#if !INTELLECT_ENABLE_CUDA
  rejects_exactly<std::runtime_error>([&] { CudaJitKernel::compile_source(scale); }, "disabled source compile",
                                      "cuda jit: CUDA runtime disabled");
#endif
#if !INTELLECT_ENABLE_NERVE
  rejects_exactly<std::runtime_error>([&] { NerveKernel::compile_source(scale); }, "disabled Nerve source compile",
                                      "nerve: built without Nerve support");
#endif
}
static void cuda_op_descriptions() {
  auto x = tensor({8}, {1, 2, 3, 4, 5, 6, 7, 8});
  const CudaOp scale = cuda_ops::elementwise("scale", {"x"}, "__fmul_rn(x[i], 2.0f)", 8);
  using Mutation = std::function<void(CudaOp &)>;
  const std::vector<std::tuple<std::string, Mutation, std::string>> launches = {
    {"empty source", [](auto &op) { op.source.clear(); }, "cuda_op: source is empty"},
    {"keyword entry", [](auto &op) { op.entry = "float"; }, "cuda_op: entry 'float' is not a valid kernel name"},
    {"zero grid", [](auto &op) { op.grid = 0; }, "cuda_op: grid must be between 1 and 2147483647 blocks, got 0"},
    {"block above 1024", [](auto &op) { op.block = 1025; }, "cuda_op: block must be between 1 and 1024 threads, got 1025"},
    {"shared bytes above 48 KiB", [](auto &op) { op.shared_bytes = 49153; },
     "cuda_op: shared_bytes must be at most 49152, got 49153"},
  };
  for (const auto &[name, mutate, expected] : launches) {
    auto bad = scale; mutate(bad);
    rejects_exactly<std::invalid_argument>([&] { cuda_op(bad, {x}, {8}); }, name, expected);
  }
  rejects_exactly<std::invalid_argument>([&] { cuda_op(scale, {x, nullptr}, {8}); }, "a null input",
                                         "cuda_op scale: input 1 is null");
  rejects_exactly<std::invalid_argument>([&] { cuda_op(scale, {zeros({2, 0})}, {8}); }, "an empty input",
                                         "cuda_op scale: input 0 [2,0] holds no elements");
  rejects_exactly<std::invalid_argument>([&] { cuda_op(scale, {x}, {8, 0}); }, "an empty output",
                                         "cuda_op scale: output shape [8,0] needs every dimension to be at least 1");
  rejects_exactly<std::overflow_error>([&] { cuda_op(scale, {x}, {INT_MAX, 2}); }, "an output past INT_MAX",
                                       "element count");
  auto op = cuda_op(scale, {x}, {2, 4});
  check(op->op == Op::CUDA_OP && op->shape == std::vector<int>({2, 4}) && op->src.size() == 1 &&
        op->cuda_op && op->cuda_op->entry == "scale", "cuda_op() builds a CUDA_OP node over its inputs");
  check(cuda_op(cuda_ops::elementwise("iota", {}, "(float)i", 8), {}, {8})->src.empty(),
        "an operation may have no inputs");
}

static void cuda_op_sources() {
  using cuda_ops::elementwise;
  GenerateOptions cuda{genType::CUDA};
  auto x = tensor({8}, {1, 2, 3, 4, 5, 6, 7, 8}), y = tensor({8}, {8, 7, 6, 5, 4, 3, 2, 1});
  const CudaOp scale = elementwise("scale", {"x"}, "__fmul_rn(x[i], 2.0f)", 8);
  const CudaOp plus = elementwise("scale", {"x"}, "__fadd_rn(x[i], 1.0f)", 8);
  const auto three = generate(cuda_op(scale, {x}, {8}) + cuda_op(scale, {y}, {8}) + cuda_op(plus, {y}, {8}), cuda);
  const auto &text = three.source;
  check(count(text, "namespace intellect_op_0 {\n" + scale.source + "\n}\n") == 1 &&
        count(text, "namespace intellect_op_1 {\n" + plus.source + "\n}\n") == 1 &&
        count(text, "namespace intellect_op_") == 2 && text.find("intellect_op_0 {") < text.find("intellect_op_1 {"),
        "each distinct source is in the module once, in first-use order, in a namespace of its own");
  check(count(text, "intellect_op_0::scale)(") == 2 && count(text, "intellect_op_1::scale)(") == 1,
        "two operations with one entry name and different bodies each call their own");
  check(three.launches.size() == 4 && three.launches[0].grid_x == 1 && three.launches[0].block_x == 64 &&
        three.launches[0].shared_bytes == 0 && three.launches[0].schedule.kind == ScheduleKind::CudaOp,
        "an operation's launch is its grid, block and shared bytes");
  check(text.find("// scale runs with grid 1, block 64 and 0 bytes of dynamic shared memory.\n"
                  "extern \"C\" __global__ void __launch_bounds__(64) kernel_stage_0(") != std::string::npos,
        "the wrapper names the launch and bounds its block");

  const CudaOp pair = elementwise("pair", {"p", "q"}, "__fsub_rn(p[i], q[i])", 8);
  const auto mixed = generate(x + cuda_op(pair, {y, x}, {8}) + cuda_op(pair, {x, x}, {8}), cuda);
  check(mixed.bindings[0].input == x && mixed.bindings[1].input == y, "inputs bind in first-use order");
  check(mixed.source.find("intellect_op_0::pair)((const float *)buf1, (const float *)buf0, scratch2);") != std::string::npos &&
        mixed.source.find("intellect_op_0::pair)((const float *)buf0, (const float *)buf0, scratch3);") != std::string::npos,
        "the call passes the operation's inputs in its order, repeats kept, then its destination");
  const auto staged = generate(cuda_op(scale, {exp(x)}, {8}), cuda);
  check(staged.launches.size() == 2 && staged.launches[1].read_buffers == std::vector<size_t>{1} &&
        staged.source.find("intellect_op_0::scale)((const float *)scratch1, output);") != std::string::npos,
        "a computed input is stored first and passed as const");

  auto source_with = [&](const std::function<void(CudaOp &)> &mutate) {
    auto op = scale; mutate(op);
    return generate(cuda_op(op, {x}, {8}), cuda).source;
  };
  const auto base = source_with([](CudaOp &) {});
  check(source_with([](CudaOp &op) { op.grid = 2; }) != base &&
        source_with([](CudaOp &op) { op.block = 32; }) != base &&
        source_with([](CudaOp &op) { op.shared_bytes = 4; }) != base,
        "the grid, block and shared bytes each change the module text that cache keys hash");

  const std::string refused = "cuda_op scale needs the CUDA backend; ";
  for (auto [backend, name] : {std::pair{genType::C, "C"}, {genType::LLVM, "LLVM"}, {genType::ASM, "assembly"},
                               {genType::WGSL, "WGSL"}})
    rejects_exactly<std::invalid_argument>([&] { generate(cuda_op(scale, {x}, {8}) + y, {backend}); },
                                           std::string("generate() on ") + name,
                                           refused + name + " cannot run hand-written CUDA source");
  for (auto [backend, name] : {std::pair{genType::C, "C"}, {genType::LLVM, "LLVM"}, {genType::WGSL, "WGSL"}})
    rejects_exactly<std::invalid_argument>(
        [&] { program_detail::plan_program({cuda_op(scale, {x}, {8}) + y}, {backend}); },
        std::string("a program on ") + name, refused + name + " cannot run hand-written CUDA source");
  program_detail::plan_program({cuda_op(scale, {x}, {8}) + y}, {genType::CUDA});

  const std::string constant = "cuda_op scale input 0 is a constant, which has no buffer; pass a one-element tensor instead";
  rejects_exactly<std::invalid_argument>([&] { generate(cuda_op(scale, {tensor(2.0f)}, {8}), cuda); },
                                         "a constant input", constant);
  rejects_exactly<std::invalid_argument>([&] { generate(cuda_op(scale, {tensor(1.0f) + tensor(2.0f)}, {8}), cuda); },
                                         "an input that folds to a constant", constant);
  GenerateOptions unoptimized = cuda; unoptimized.optimize = false;
  generate(cuda_op(scale, {tensor(1.0f) + tensor(2.0f)}, {8}), unoptimized);
  auto half = tensor({8}, StorageType::F16, std::vector<std::uint16_t>(8, 0x3c00));
  for (const auto &[name, input] : {std::pair{"an f16 input", half}, {"an f16 input behind a reshape", reshape(half, {8})},
                                    {"an f16 input behind detach", detach(half)}})
    rejects_exactly<std::invalid_argument>([&] { generate(cuda_op(scale, {input}, {8}), cuda); }, name,
                                           "cuda_op scale input 0 is stored as f16; widen() it to float32 first");
  generate(cuda_op(scale, {widen(half)}, {8}), cuda);
  generate(cuda_op(scale, {half * tensor(1.0f)}, {8}), cuda);
}

static void cuda_op_protections() {
  GenerateOptions cuda{genType::CUDA};
  auto x = tensor({8}, {1, 2, 3, 4, 5, 6, 7, 8});
  const auto k = generate(exp(cuda_ops::twice(x)), cuda);
  cuda_detail::prepare_cuda_access(k, {});
  using Mutation = std::function<void(KernelLaunch &)>;
  for (const auto &[name, mutate] : std::vector<std::pair<std::string, Mutation>>{
           {"grid", [](auto &l) { ++l.grid_x; }}, {"block", [](auto &l) { l.block_x = 32; }},
           {"shared bytes", [](auto &l) { l.shared_bytes = 4; }}}) {
    auto bad = k; mutate(bad.launches[0]);
    rejects_exactly<std::invalid_argument>([&] { cuda_detail::prepare_cuda_access(bad, {}); },
                                           "an operation's launch with another " + name,
                                           "cuda jit: plan and launch metadata disagree");
  }

  std::vector<float> values(64 * 64);
  for (size_t i = 0; i < values.size(); ++i) values[i] = static_cast<float>(i % 17) - 8.0f;
  auto m = tensor({64, 64}, values), w = tensor({64, 64}, values);
  auto e = exp(tensor({64}, std::vector<float>(values.begin(), values.begin() + 64)));
  const auto chain = generate(
      (cuda_ops::sequential_reverse(cuda_ops::sequential_reverse(e)) + tensor(1.0f)) * tensor(2.0f), cuda);
  const auto shared = cuda_detail::prepare_cuda_access(chain, {true});
  check(shared->verified_access() && shared->physical_bytes() < shared->logical_bytes(),
        "a kernel with hand-written stages shares scratch");
  const auto &slots = shared->allocation().binding_slots;
  size_t hand_written = 0;
  for (const auto &l : chain.launches) {
    if (l.schedule.kind != ScheduleKind::CudaOp) continue;
    ++hand_written;
    check(!l.read_buffers.empty(), "an operation reads its input");
    for (size_t r : l.read_buffers)
      check(slots[r] != slots[l.destination_buffer], "an operation's output never shares memory with a buffer it reads");
  }
  check(hand_written == 2, "both operations are checked");

  Linearizer lin;
  lin.linearize(chain.plan, genType::CUDA);
  validate_stages(lin, "k");
  size_t h = 0;
  while (!lin.stage_specs[h].hand_written) ++h;
  check(h == 1 && lin.stage_specs[h].loops.empty() &&
        lin.stage_specs[h].instruction_begin == lin.stage_specs[h - 1].instruction_end,
        "a hand-written stage has no IR and sits where it runs");
  for (const auto &[name, render] : std::vector<std::pair<std::string, std::function<void()>>>{
           {"C", [&] { CodegenC().generate(lin, "k"); }},
           {"LLVM", [&] { CodegenLLVM().generate(lin, "k"); }},
           {"x86", [&] { CodegenX86().generate(lin, "k"); }}})
    rejects_exactly<std::invalid_argument>(render, name + " renders a hand-written stage",
                                           name + ": stage 1 runs hand-written CUDA source");
  using Forgery = std::function<void(StageDescriptor &, const Linearizer &)>;
  for (const auto &[name, forge] : std::vector<std::pair<std::string, Forgery>>{
           {"iterations", [](auto &s, auto &) { s.iterations = 1; }},
           {"a read of its destination", [](auto &s, auto &) { s.read_buffers.push_back(s.destination_buffer); }},
           {"a read of a later stage's scratch", [](auto &s, auto &) { s.read_buffers = {s.destination_buffer + 1}; }},
           {"a place before the program", [](auto &s, auto &) { s.instruction_begin = s.instruction_end = 0; }},
           {"a place inside the stage before it",
            [h](auto &s, auto &l) { s.instruction_begin = s.instruction_end = l.stage_specs[h - 1].instruction_begin + 1; }},
           {"a place after the stage that reads it",
            [h](auto &s, auto &l) { s.instruction_begin = s.instruction_end = l.stage_specs[h + 2].instruction_end; }},
           {"no hand-written flag", [](auto &s, auto &) { s.hand_written = false; }}}) {
    auto bad = lin;
    forge(bad.stage_specs[h], lin);
    rejects([&] { validate_stages(bad, "k"); }, "a hand-written stage with " + name);
  }
}

static void cuda_op_gradients() {
  auto x = tensor({8}, {1, 2, 3, 4, 5, 6, 7, 8}), w = tensor({8}, {8, 7, 6, 5, 4, 3, 2, 1});
  const std::string refused = "gradients: cuda_op twice has no gradient; pass one to cuda_op() to differentiate through it";
  rejects_exactly<std::invalid_argument>([&] { gradients(sum(cuda_ops::twice(w)), {w}); },
                                         "a parameter below an operation without a gradient", refused);
  rejects_exactly<std::invalid_argument>([&] { gradients(sum(cuda_ops::twice(w * x)), {x}); },
                                         "a parameter two steps below", refused);
  check(gradients(sum(cuda_ops::twice(x) * w), {w}).size() == 1, "an operation above no parameter needs no gradient");
  const auto scalar = cuda_op(cuda_ops::elementwise("twice", {"x"}, "__fmul_rn(x[i], 2.0f)", 1), {sum(x)}, {});
  check(gradients(scalar, {w}).size() == 1, "an output that is an operation above no parameter needs no gradient");

  std::vector<TensorPtr> seen_inputs;
  TensorPtr seen_output, seen_upstream;
  auto ab = [&](CustomGradient gradient) {
    auto op = cuda_op(cuda_ops::elementwise("times", {"a", "b"}, "__fmul_rn(a[i], b[i])", 8), {x, w}, {8},
                      std::move(gradient));
    return std::pair{op, sum(op)};
  };
  auto mark = tensor({8}, std::vector<float>(8, 3.0f));
  auto [op, loss] = ab([&](const auto &inputs, const auto &output, const auto &upstream) {
    seen_inputs = inputs; seen_output = output; seen_upstream = upstream;
    return std::vector<TensorPtr>{mark, nullptr};
  });
  const auto grads = gradients(loss, {x, w});
  check(seen_inputs == op->src && seen_output == op && seen_upstream && seen_upstream->shape == op->shape,
        "the gradient gets the operation's inputs, the operation and an upstream gradient of its shape");
  check(grads[0] == mark, "an input's gradient is the one the operation's gradient returns");
  check(gradients(loss, {w})[0]->shape == w->shape, "an input given nullptr gets the zero gradient of its shape");
  rejects_exactly<std::invalid_argument>(
      [&] { gradients(ab([](const auto &, const auto &, const auto &upstream) { return TensorList{upstream}; }).second, {x}); },
      "a gradient of one tensor for two inputs", "gradients: cuda_op times's gradient returned 1 tensors for 2 inputs");
  rejects_exactly<std::invalid_argument>(
      [&] { gradients(ab([](const auto &, const auto &, const auto &) { return TensorList{tensor(1.0f), nullptr}; }).second, {x}); },
      "a gradient of another shape", "gradients: cuda_op times's gradient 0 has shape [], its input [8]");

  const std::string plain = "jvp: " + refused;
  auto by_hand = [](const auto &, const auto &, const auto &upstream) { return TensorList{cuda_ops::twice(upstream)}; };
  const auto doubled = cuda_op(cuda_ops::elementwise("doubled", {"a"}, "__fmul_rn(a[i], 2.0f)", 8), {x}, {8}, by_hand);
  rejects_exactly<std::invalid_argument>([&] { jvp(sum(doubled), {x}, {w}); },
                                         "jvp through a cuda_op whose gradient has no gradient", plain);
  rejects_exactly<std::invalid_argument>([&] { jvp(sum(custom_gradient(x * w, {x}, by_hand)), {x}, {w}); },
                                         "jvp through a custom_gradient rule that uses a cuda_op without a gradient", plain);
  const auto smooth = cuda_op(cuda_ops::elementwise("smooth", {"a"}, "__fmul_rn(a[i], 2.0f)", 8), {x}, {8},
                              [](const auto &, const auto &, const auto &upstream) {
                                return TensorList{upstream * tensor(2.0f)};
                              });
  check(jvp(sum(smooth), {x}, {w})->shape.empty(), "jvp through a cuda_op whose gradient has a gradient");
}

int main() {
  try {
    source_descriptions();
    cuda_op_descriptions();
    cuda_op_gradients();
    cuda_op_sources();
    cuda_op_protections();
    ConstantDivisionSourceTests::run();
    auto lin = stages();
    validate_stages(lin, "test");
    check(lin.stage_specs.size() >= 3, "dependent stages");
    bool reused = false;
    for (size_t i = 1; i < lin.stage_specs.size(); ++i)
      for (auto &dep : lin.stage_specs[i].external_dependencies)
        if (dep->op == Op::CONST)
          for (auto &earlier : lin.stage_specs[0].external_dependencies)
            reused |= earlier == dep;
    check(reused, "shared external cached constants");
    { auto bad=stages(); bad.stage_specs.back().external_dependencies.pop_back();
      rejects([&]{ validate_stages(bad,"test"); },"missing dependency"); }
    { auto bad=stages(); bad.stage_specs.back().instruction_begin++;
      rejects([&]{ validate_stages(bad,"test"); },"forged interval"); }
    { auto bad=stages(); bad.stage_specs.back().output_numel++;
      rejects([&]{ validate_stages(bad,"test"); },"forged bound"); }
    { auto bad=stages(); bad.stage_specs.back().read_buffers.clear();
      rejects([&]{ validate_stages(bad,"test"); },"missing read buffer"); }
    { auto bad=stages(); bad.stage_specs.clear();
      rejects([&]{ validate_stages(bad,"test"); },"missing stages"); }
    { auto bad=stages(); bad.buffer_specs[0].role=BufferRole::Scratch;
      rejects([&]{ validate_stages(bad,"test"); },"scratch before producer"); }
    { auto bad=stages(); IOpPtr future;
      for (const auto &u:bad.iops)
        if (u->op==Op::DEFINE_GLOBAL && bad.buffer_specs[static_cast<size_t>(std::get<int>(u->arg))].role==BufferRole::Scratch)
          future=u;
      check(static_cast<bool>(future),"future scratch exists");
      for (const auto &u:bad.iops) if (u->op==Op::LOAD) { u->src[0]=future; break; }
      rejects([&]{ validate_stages(bad,"test"); },"forward scratch producer"); }
    { auto bad=stages(); bad.stage_specs.back().external_dependencies.push_back(bad.iops.front());
      rejects([&]{ validate_stages(bad,"test"); },"extra dependency"); }
    { auto bad=stages(); bad.stage_specs[0].loops[0]=std::make_shared<IOp>(*bad.stage_specs[0].loops[0]);
      rejects([&]{ validate_stages(bad,"test"); },"forged loop identity"); }
    GenerateOptions options{genType::CUDA};
    GenerateOptions baseline=options; baseline.schedule=ScheduleMode::Baseline;
    auto x=tensor({2,3},{1,2,3,4,5,6});
    input_qualifiers(generate(sum(x,{1},true)+mean(x,{1},true),baseline));
    auto generated=generate(tensor(2.0f),options);
    check(generated.backend==genType::CUDA && generated.launches.size()==1,"CUDA selection");
    auto huge=generate(expand(tensor(1.0f),{INT_MAX}),baseline);
    check(huge.launches.size()==1 && huge.launches[0].output_numel==static_cast<size_t>(INT_MAX),"INT_MAX stage count");
    auto source=huge.source;
    check(source.find("(unsigned long long)blockIdx.x * blockDim.x")!=std::string::npos,"wide thread arithmetic");
    auto guard=source.find("if (tid >= 2147483647ull) return;");
    auto narrow=source.find("= (int)tid;");
    check(guard!=std::string::npos && narrow!=std::string::npos && guard<narrow,"bounds check before narrowing");
    GenerateOptions huge_options{genType::CUDA}; huge_options.optimize=false; huge_options.schedule=ScheduleMode::Baseline;
    auto huge_kernel=generate(expand(tensor(1.0f),{INT_MAX})+tensor(1.0f),huge_options);
    check(huge_kernel.launches.size()==1,"INT_MAX elementwise launch");
    const auto &huge_launch=huge_kernel.launches[0];
    check(static_cast<uint64_t>(huge_launch.grid_x)*huge_launch.block_x>=static_cast<uint64_t>(INT_MAX) &&
          static_cast<uint64_t>(huge_launch.grid_x-1)*huge_launch.block_x<static_cast<uint64_t>(INT_MAX),
          "INT_MAX grid covers every element with one partial block");
#if !INTELLECT_ENABLE_CUDA
    auto availability=CudaJitKernel::availability();
    check(!availability.available && !availability.reason.empty(),"disabled availability");
    rejects([&]{ CudaJitKernel::compile(generated); },"disabled compile");
    rejects([&]{ CudaJitKernel::compile(tensor(1.0f)); },"disabled Tensor compile");
#endif
    scratch_reuse_qualifiers();
    constant_tie_sources();
    nan_and_signed_zero_sources();
    scheduled_sources();
    reduction_sources();
    row_sources();
    row_elementwise_ops();
    narrow_sources();
    std::cout << "CUDA source: " << checks << " checks passed\n"; return 0;
  } catch(const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
