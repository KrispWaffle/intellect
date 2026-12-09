#include "runtime/program.hpp"
#include "runtime/function.hpp"
#include "runtime/cpu_pool.hpp"
#include "runtime/program_storage.hpp"
#include "backends/cuda/access.hpp"
#include "backends/cuda/program_internal.hpp"
#include "frontend/autograd.hpp"
#include "frontend/nn.hpp"
#include "support/check.hpp"
#include "support/stage_log.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#if defined(__GLIBC__)
#include <malloc.h>
#endif
#include <type_traits>

using namespace program_detail;
namespace fs = std::filesystem;
namespace {
CompileOptions options;

ValueId input_id(const ProgramPlan &plan, const std::shared_ptr<Tensor> &input) {
  for (ValueId id = 0; id < plan.values.size(); ++id)
    if (plan.values[id].input == input) return id;
  throw std::logic_error("missing program input");
}
void upload(ProgramExecutor &program, ValueId id, std::span<const float> data) {
  const ProgramUpload one{id, std::as_bytes(data)};
  program.upload_inputs(std::span(&one, 1));
}
void download(const ProgramExecutor &program, ValueId id, std::span<float> data) {
  const ProgramDownload one{id, data};
  program.download(std::span(&one, 1));
}
void upload_inputs(ProgramExecutor &program) {
  std::vector<ProgramUpload> inputs;
  for (ValueId id = 0; id < program.plan().values.size(); ++id)
    if (auto input = program.plan().values[id].input)
      inputs.push_back({id, input->bytes()});
  program.upload_inputs(inputs);
}
std::vector<float> read(const ProgramExecutor &program, ValueId id) {
  std::vector<float> result(checked_numel(program.plan().values.at(id).shape));
  download(program, id, result);
  return result;
}
void same(const std::vector<float> &actual, const std::vector<float> &expected,
          const std::string &name) {
  check(actual.size() == expected.size(), name + " size");
  for (size_t i = 0; i < actual.size(); ++i)
    check((std::isnan(actual[i]) && std::isnan(expected[i])) ||
          std::bit_cast<uint32_t>(actual[i]) == std::bit_cast<uint32_t>(expected[i]),
          name + " element " + std::to_string(i));
}
void differential() {
  const float tiny = std::numeric_limits<float>::denorm_min();
  const float inf = std::numeric_limits<float>::infinity();
  auto x = tensor({2, 4}, {std::bit_cast<float>(uint32_t{0x3f800001}), -0.0f,
                          1e20f, -1e20f, tiny, -tiny, inf, -inf});
  auto b = tensor({2, 4}, {std::bit_cast<float>(uint32_t{0x3f7ffffe}), 1, 1, 1,
                          0.5f, 0.5f, 1, 1});
  auto c = tensor({2, 4}, {-1, -0.0f, 0, 0, 0, 0, 0, 0});
  auto y = x * b + c;
  std::vector<std::shared_ptr<Tensor>> roots{sum(y), y, y * y, sum(y * y),
                                           transpose(y), y, x, tensor(2.0f)};
  for (bool optimize : {false, true}) {
    auto opts = options;
    opts.graph = GraphCompileOptions{};
    opts.graph->optimize = optimize;
    ProgramExecutor program(plan_program(roots, generate_options(opts)), opts);
    std::vector<Kernel> baseline;
    for (const auto &root : roots) baseline.push_back(Kernel::compile(root, opts));
    rejects<std::logic_error>([&] { program.run(); }, "unuploaded inputs");
    rejects<std::logic_error>([&] { read(program, program.plan().results[0]); },
                              "uninitialized output");
    for (int iteration = 0; iteration < 2; ++iteration) {
      upload_inputs(program);
      program.run();
      for (size_t i = 0; i < roots.size(); ++i)
        same(read(program, program.plan().results[i]), baseline[i].run(),
             "strict differential " + std::to_string(i));
      x->values()[2] = 3.0f;
      b->values()[3] = -2.0f;
    }
    check(std::signbit(read(program, program.plan().results[1])[1]),
          "shared materialization preserves signed zero");
    check(x->op == Op::ARRAY && y->src[0]->op == Op::MUL,
          "caller graphs remain unchanged");
  }
  auto a = tensor({2, 3}, {0.25f, 0.5f, 0.75f, -1, 2, -3});
  auto w = tensor({3, 2}, {1, 2, 3, 4, 5, 6});
  auto z = matmul(a, w);
  roots = {sum(z), z, z + tensor(1.0f), mean(z, {0})};
  ProgramExecutor matrix(plan_program(roots, generate_options(options)), options);
  upload_inputs(matrix); matrix.run();
  for (size_t i = 0; i < roots.size(); ++i)
    same(read(matrix, matrix.plan().results[i]), Kernel::compile(roots[i], options).run(),
         "matrix differential");
}
void transaction() {
  auto p = tensor({2}, {1, 2}), q = tensor({2}, {10, 20});
  auto plan = plan_program({p + q, p - q, sum(p)}, generate_options(options));
  auto p_id = input_id(plan, p), q_id = input_id(plan, q);
  const auto results = plan.results;
  ProgramExecutor program(std::move(plan), options,
                          {{p_id, results[0]}, {q_id, results[1]}});
  upload_inputs(program);
  program.commit();
  same(read(program, p_id), {1, 2}, "premature commit no-op");
  program.run();
  same(read(program, p_id), {1, 2}, "run does not publish current parameter");
  same(read(program, results[0]), {11, 22}, "first candidate");
  program.commit(); program.commit();
  same(read(program, p_id), {11, 22}, "one publication");
  same(read(program, q_id), {-9, -18}, "transaction uses old state for every update");
  program.run(); program.commit();
  same(read(program, p_id), {2, 4}, "second parity");
  same(read(program, q_id), {20, 40}, "second state parity");
  program.run();
  const std::vector<float> replacement{9, 10};
  const std::array<ProgramUpload, 2> duplicate_uploads{{
      {p_id, std::as_bytes(std::span(replacement))}, {p_id, std::as_bytes(std::span(replacement))}}};
  rejects<std::invalid_argument>([&] { program.upload_inputs(duplicate_uploads); },
                                 "duplicate upload batch rejected");
  program.commit();
  same(read(program, p_id), {2, 4}, "invalid batch copies nothing and disarms publication");
  same(read(program, q_id), {20, 40}, "invalid batch preserves every state value");
  program.run();
  rejects<std::invalid_argument>([&] { upload(program, p_id, std::vector<float>{3}); },
                                 "bad upload clears publication readiness");
  program.commit();
  same(read(program, p_id), {2, 4}, "failed refresh leaves current state");
  upload(program, p_id, std::vector<float>{3, 4});
  program.run(); program.commit();
  same(read(program, p_id), {23, 44}, "recovery");
  same({p->values().begin(), p->values().end()}, {1, 2}, "host parameter untouched");
  auto moved = std::move(program);
  rejects<std::logic_error>([&] { program.run(); }, "moved-from program");
  moved.run(); moved.commit();
  same(read(moved, p_id), {6, 8}, "moved program preserves parity");
}
void edges() {
  auto x = zeros({0, 3});
  auto empty_plan = plan_program({exp(x), sum(exp(x)), x}, generate_options(options));
  const auto x_id = input_id(empty_plan, x);
  const auto results = empty_plan.results;
  ProgramExecutor empty(std::move(empty_plan), options, {}, InputStorage::Borrowed);
  std::vector<float> nothing, total(1, std::bit_cast<float>(0xdeadbeefu));
  const std::array<ProgramUpload, 1> inputs{{{x_id, std::as_bytes(std::span(nothing))}}};
  const std::array<ProgramDownload, 2> spans{{{results[0], nothing}, {results[1], total}}};
  empty.run(inputs, spans);
  same(total, {0}, "empty reduction");
  auto bad = options; bad.backend = Backend::ASM;
  rejects<std::invalid_argument>([&] { generate_options(bad); }, "unsupported program backend");
  bad = options; bad.cuda.stage_timing = true;
  rejects<std::invalid_argument>([&] { generate_options(bad); }, "CPU rejects CUDA controls");
  bad = options; bad.graph = GraphCompileOptions{}; bad.graph->schedule = static_cast<ScheduleMode>(-1);
  rejects<std::invalid_argument>([&] { generate_options(bad); }, "unsupported schedule");
  bad = CompileOptions{Device::cuda()};
  generate_options(bad);
  bad.native.compile_cache_directory = options.native.work_root / "cache";
  rejects<std::invalid_argument>([&] { generate_options(bad); }, "CUDA rejects the native compile cache");
  auto p = tensor({1}, {2});
  auto plan = plan_program({p + tensor(1.0f)}, generate_options(options));
  const auto id = input_id(plan, p), output = plan.results[0];
  rejects<std::invalid_argument>([&] { ProgramExecutor invalid(plan, options, {{id, id}}); },
                                 "self swap rejected");
  rejects<std::invalid_argument>([&] { ProgramExecutor invalid(plan, options, {{id, output}, {id, output}}); },
                                 "overlapping swaps rejected");
  ProgramExecutor program(std::move(plan), options);
  rejects<std::invalid_argument>([&] { upload(program, id, {static_cast<const float *>(nullptr), 1}); },
                                 "null nonempty input rejected");
  rejects<std::invalid_argument>([&] { download(program, id, {static_cast<float *>(nullptr), 1}); },
                                 "null nonempty output rejected");
  rejects<std::invalid_argument>([&] { upload(program, output, std::vector<float>{2}); },
                                 "cannot upload produced value");
  rejects<std::logic_error>([&] { program.cuda_timings(); }, "CPU timing query");
}
void borrowed_inputs() {
  auto p = tensor({2}, {1, 2}), q = tensor({2}, {10, 20});
  auto plan = plan_program({p * q, sum(p)}, generate_options(options));
  const auto p_id = input_id(plan, p), q_id = input_id(plan, q);
  const auto results = plan.results;
  ProgramExecutor program(std::move(plan), options, {}, InputStorage::Borrowed);
  std::vector<float> first{3, 4}, second{5, 6};
  const std::array<ProgramUpload, 2> inputs{{{p_id, std::as_bytes(std::span(first))}, {q_id, std::as_bytes(std::span(second))}}};
  program.run(inputs, {});
  same(read(program, results[0]), {15, 24}, "a run reads the caller's spans");
  first[0] = -1;
  program.run(inputs, {});
  same(read(program, results[1]), {3}, "the next run reads them again");
  rejects<std::invalid_argument>([&] { program.run(); }, "a borrowing run without inputs");
  rejects<std::logic_error>([&] { program.run(std::span(inputs).first(1), {}); }, "a missing input");
  const std::array<ProgramUpload, 2> duplicate{{{p_id, std::as_bytes(std::span(first))}, {p_id, std::as_bytes(std::span(first))}}};
  rejects<std::invalid_argument>([&] { program.run(duplicate, {}); }, "a duplicate input");
  rejects<std::invalid_argument>([&] { upload(program, p_id, first); }, "an upload");
  rejects<std::invalid_argument>([&] { read(program, p_id); }, "an input download");
  std::vector<float> product{-7, -7}, total{-7}, input{-7, -7};
  const std::array<ProgramDownload, 2> valid{{{results[0], product}, {results[1], total}}};
  program.run(inputs, {});
  program.download(valid);
  same(product, {-5, 24}, "a batch download");
  same(total, {3}, "a batch download's second value");
  product = {-7, -7};
  const std::array<ProgramDownload, 2> batch{{{results[0], product}, {p_id, input}}};
  rejects<std::invalid_argument>([&] { program.download(batch); }, "a batch with an input");
  same(product, {-7, -7}, "a rejected batch writes no destination");
  auto owned_plan = plan_program({p * q}, generate_options(options));
  const std::array<ProgramUpload, 2> owned_inputs{
      {{input_id(owned_plan, p), std::as_bytes(std::span(first))},
       {input_id(owned_plan, q), std::as_bytes(std::span(second))}}};
  const auto owned_result = owned_plan.results[0];
  ProgramExecutor owned(std::move(owned_plan), options);
  owned.upload_inputs(owned_inputs);
  owned.run();
  first[0] = 100;
  same(read(owned, owned_result), {-5, 24}, "owned inputs are copied before the run");
  same(read(owned, owned_inputs[0].value), {-1, 4}, "an owned input download");
  const std::array<ProgramDownload, 1> owned_results{{{owned_result, product}}};
  rejects<std::invalid_argument>([&] { owned.run(owned_inputs, owned_results); },
                                 "owned inputs write no caller results");
}
void borrowed_state() {
  auto p = tensor({2}, {1, 2}), q = tensor({2}, {10, 20}), r = tensor({1}, {7});
  auto plan = plan_program({p * q, sum(p) + r}, generate_options(options));
  const auto p_id = input_id(plan, p), q_id = input_id(plan, q), r_id = input_id(plan, r);
  const auto next = plan.results[0], total = plan.results[1];
  const std::array<ValueId, 1> kept{r_id}, produced{next};
  rejects<std::invalid_argument>([&] { ProgramExecutor bad(plan, options, {}, InputStorage::Owned, kept); },
                                 "owned inputs need a borrowing program");
  rejects<std::invalid_argument>([&] { ProgramExecutor bad(plan, options, {}, InputStorage::Borrowed, produced); },
                                 "an owned produced value");
  ProgramExecutor program(std::move(plan), options, {{p_id, next}}, InputStorage::Borrowed, kept);
  std::vector<float> state{1, 2}, scale{3, 4}, offset{7}, sum_out(1);
  upload(program, p_id, state);
  upload(program, r_id, offset);
  state[0] = offset[0] = 100;
  const std::array<ProgramUpload, 1> inputs{{{q_id, std::as_bytes(std::span(scale))}}};
  const std::array<ProgramDownload, 1> results{{{total, sum_out}}};
  program.run(inputs, results);
  same(sum_out, {10}, "a run reads the uploaded state and owned input, not the caller's later writes");
  program.commit();
  scale[1] = 5;
  program.run(inputs, results);
  same(sum_out, {18}, "the committed state");
  same(read(program, next), {9, 40}, "a run reads a borrowed input in place");
  program.commit();
  same(read(program, p_id), {9, 40}, "commit swaps the owned state");
  const std::array<ProgramUpload, 1> state_input{{{p_id, std::as_bytes(std::span(state))}}};
  rejects<std::invalid_argument>([&] { program.run(state_input, results); }, "a state input passed to run");
  rejects<std::invalid_argument>([&] { upload(program, q_id, scale); }, "a borrowed input upload");
  rejects<std::invalid_argument>([&] { read(program, q_id); }, "a borrowed input download");
  std::vector<float> stray(2);
  const std::array<ProgramDownload, 1> swapped{{{next, stray}}};
  rejects<std::invalid_argument>([&] { program.run(inputs, swapped); }, "a swapped state value as a run result");
  same(read(program, p_id), {9, 40}, "a rejected run keeps the state");
  const std::array<ProgramUpload, 2> mixed{{{p_id, std::as_bytes(std::span(state))}, {q_id, std::as_bytes(std::span(scale))}}};
  rejects<std::invalid_argument>([&] { program.upload_inputs(mixed); }, "a batch with a borrowed input");
  same(read(program, p_id), {9, 40}, "a rejected batch copies nothing");
}
void in_place_state() {
  auto cache = tensor({4, 2}, {1, 2, 3, 4, 5, 6, 7, 8}), at = tensor({1}, {2}), row = tensor({1, 2}, {-1, -2});
  auto next = scatter(cache, at, row);
  auto plan = plan_program({next + next, next}, generate_options(options));
  const auto state = input_id(plan, cache), at_id = input_id(plan, at), doubled = plan.results[0],
             written = plan.results[1];
  plan.results.resize(1);
  const std::vector<std::pair<ValueId, ValueId>> swap{{state, written}};
  scatter_states_in_place(plan, swap);
  size_t updating = 0;
  for (const auto &stage : plan.stages) updating += stage.updates == state;
  check(updating == 1, "one stage updates the state in place");
  rejects<std::invalid_argument>([&] { ProgramExecutor bad(plan, options); },
                                 "an in-place stage without its state swap");
  ProgramExecutor program(std::move(plan), options, swap);
  upload_inputs(program);
  program.run();
  same(read(program, doubled), {2, 4, 6, 8, -2, -4, 14, 16}, "a later stage reads the state the stage rewrote");
  program.commit();
  same(read(program, state), {1, 2, 3, 4, -1, -2, 7, 8}, "the state holds the written row");
  upload(program, at_id, std::vector<float>{0});
  program.run(); program.commit();
  same(read(program, state), {-1, -2, 3, 4, -1, -2, 7, 8}, "the next run rewrites the same storage");
  same({cache->values().begin(), cache->values().end()}, {1, 2, 3, 4, 5, 6, 7, 8}, "host state untouched");
}
void borrowed_results() {
  auto p = tensor({2}, {1, 2}), q = tensor({2}, {10, 20});
  auto y = p * q;
  auto plan = plan_program({y, sum(y)}, generate_options(options));
  const auto p_id = input_id(plan, p), q_id = input_id(plan, q);
  const auto results = plan.results;
  check(plan.stages.size() == 2, "the sum reads the materialized product");
  ProgramExecutor program(std::move(plan), options, {}, InputStorage::Borrowed);
  std::vector<float> first{3, 4}, second{5, 6};
  const std::array<ProgramUpload, 2> inputs{{{p_id, std::as_bytes(std::span(first))}, {q_id, std::as_bytes(std::span(second))}}};
  const float poison = std::bit_cast<float>(0x7fc0deadu);
  std::vector<float> product(2, poison), total(1, poison);
  const std::array<ProgramDownload, 2> spans{{{results[0], product}, {results[1], total}}};
  program.run(inputs, spans);
  same(product, {15, 24}, "a result is written to its span");
  same(total, {39}, "a later stage reads a result from its span");
  rejects_exactly<std::logic_error>([&] { read(program, results[0]); },
                                    "a written result cannot be downloaded", "program:");

  std::vector<float> extra(2, poison), wrong(3, poison);
  const std::array<ProgramDownload, 1> input_result{{{p_id, extra}}};
  rejects<std::invalid_argument>([&] { program.run(inputs, input_result); }, "an input result");
  const std::array<ProgramDownload, 1> sized{{{results[0], wrong}}};
  rejects<std::invalid_argument>([&] { program.run(inputs, sized); }, "a result of the wrong size");
  const std::array<ProgramDownload, 2> duplicate{{{results[0], product}, {results[0], extra}}};
  product.assign(2, poison);
  rejects<std::invalid_argument>([&] { program.run(inputs, duplicate); }, "a duplicate result");
  same(product, {poison, poison}, "a rejected run writes no result");
  same(extra, {poison, poison}, "a rejected run writes no later result");

  first[0] = -1;
  program.run(inputs, {});
  same(product, {poison, poison}, "a run without results leaves earlier spans alone");
  same(total, {39}, "a run without results leaves the earlier total alone");
  same(read(program, results[0]), {-5, 24}, "a run without results keeps them in storage");
  same(read(program, results[1]), {19}, "and reads them from storage");
}
std::optional<size_t> allocated_bytes() {
#if defined(__GLIBC__)
  const auto info = mallinfo2();
  return info.uordblks + info.hblkhd;
#else
  return std::nullopt;
#endif
}
void recycled_storage() {
  constexpr int rows = 256, columns = 4096;
  auto x = tensor({rows, columns}, pattern(rows * columns, 13));
  auto y = x;
  for (int i = 0; i < 8; ++i) y = y - mean(y, {1}, true) * tensor(0.5f) + tensor(0.25f);
  auto w = tensor({16, 8}, pattern(16 * 8, 3)), v = tensor({8, 4}, pattern(8 * 4, 5));
  auto a = tensor({6, 16}, pattern(6 * 16, 7));
  auto loss = mean(pow(matmul(relu(matmul(a, w)), v), 2.0f));
  const auto grads = gradients(loss, {w, v});
  const std::vector<std::shared_ptr<Tensor>> roots{y, loss, w - grads[0], v - grads[1]};
  auto plan = plan_program(roots, generate_options(options));
  const auto storage = plan_program_storage(plan);
  check(storage.slot_bytes.size() < plan.values.size(), "the program recycles storage");
  size_t produced = 0;
  for (const auto &value : plan.values)
    if (!value.input) produced += checked_numel(value.shape) * sizeof(float);
  std::vector<std::vector<float>> expected;
  for (const auto &root : roots) expected.push_back(Kernel::compile(root, options).run());

  ProgramExecutor owned(plan, options);
  upload_inputs(owned);
  owned.run();
  for (size_t i = 0; i < roots.size(); ++i)
    same(read(owned, plan.results[i]), expected[i], "recycled result " + std::to_string(i));
  for (ValueId id = 0; id < plan.values.size(); ++id)
    if (!storage.readable[id])
      rejects<std::logic_error>([&] { read(owned, id); }, "a recycled intermediate download");

  std::vector<ProgramUpload> inputs;
  for (ValueId id = 0; id < plan.values.size(); ++id)
    if (auto input = plan.values[id].input) inputs.push_back({id, input->bytes()});
  size_t intermediates = 0;
  for (size_t slot = 0; slot < storage.slot_bytes.size(); ++slot) {
    bool external = false;
    for (ValueId id = 0; id < plan.values.size(); ++id)
      external |= storage.value_slots[id] == slot &&
                  (plan.values[id].input || std::ranges::count(plan.results, id));
    if (!external) intermediates += storage.slot_bytes[slot];
  }
  check(intermediates < produced / 2, "recycled intermediates need less than half the storage");
  std::array<std::vector<std::vector<float>>, 2> runs;
  const std::array<uint32_t, 2> poisons{0x7fc0deadu, 0xdeadbeefu};
  for (size_t run = 0; run < runs.size(); ++run)
    for (const auto &values : expected)
      runs[run].emplace_back(values.size(), std::bit_cast<float>(poisons[run]));
  const auto before = allocated_bytes();
  ProgramExecutor borrowed(plan, options, {}, InputStorage::Borrowed);
  for (auto &outputs : runs) {
    std::vector<ProgramDownload> results;
    for (size_t i = 0; i < roots.size(); ++i) results.push_back({plan.results[i], outputs[i]});
    borrowed.run(inputs, results);
  }
  const auto after = allocated_bytes();
  for (size_t run = 0; run < runs.size(); ++run)
    for (size_t i = 0; i < roots.size(); ++i)
      same(runs[run][i], expected[i], "borrowed run " + std::to_string(run) + " result " +
                                          std::to_string(i));
  if (before && after)
    check(*after - *before < intermediates + (1 << 20),
          "a borrowed program allocates only its intermediates' slots");
}
void traced_placeholders() {
  constexpr int n = 1 << 22;
  auto x = tensor({n}, pattern(n, 17));
  auto fn = [](const TensorList &in) -> TensorList {
    return {exp(in.at(0)) * tensor(2.0f) + tensor(1.0f)};
  };
  const auto expected = Kernel::compile(fn({x})[0], options).run();
  auto out = tensor({n}, std::vector<float>(n, std::bit_cast<float>(0x7fc0deadu)));
  const auto before = allocated_bytes();
  auto f = jit(fn, options);
  f.call_into({x}, {out});
  const auto after = allocated_bytes();
  const auto result = out->values();
  same({result.begin(), result.end()}, expected, "jit() result");
  if (before && after)
    check(*after < *before + (1 << 20), "a jit() plan keeps no storage for its traced input");
}
void stage_names() {
  auto a = tensor({2, 3}, {1, 2, 3, 4, 5, 6});
  auto b = tensor({3, 4}, {1, 0, -1, 2, 0, 1, 1, -2, 3, -1, 0, 1});
  auto x = tensor({2, 3}, {0.5f, -1, 2, 0, 1, -0.25f});
  std::vector<std::shared_ptr<Tensor>> roots{matmul(a, b), sum(x, {1}, true), exp(x), sum(x)};
  auto named = generate_options(options);
  named.kernel_name = "step";
  auto plan = plan_program(roots, named);
  const auto copy = append_program_copy(plan, plan.results[2], named);
  const std::vector<std::string> expected{
      "step_stage_0_matmul_2x4", "step_stage_1_reduce_sum_2x1", "step_stage_2_exp_2x3",
      "step_stage_3_reduce_sum_scalar", "step_stage_4_copy_2x3"};
  check(plan.stages.size() == expected.size(), "one stage per root and the copy");
  for (size_t k = 0; k < plan.stages.size(); ++k) {
    const auto &kernel = plan.stages[k].kernel;
    check(plan.stages[k].label == expected[k], "stage " + std::to_string(k) + " label is " +
                                                   expected[k] + ", not " + plan.stages[k].label);
    check(kernel.kernel_name == expected[k], "stage " + std::to_string(k) + " is named " +
                                                 expected[k] + ", not " + kernel.kernel_name);
    validate_kernel_name(kernel.kernel_name);
    check(kernel.source.find("void " + kernel.kernel_name + "(") != std::string::npos,
          kernel.kernel_name + " source defines its entry");
  }
  ProgramExecutor program(std::move(plan), options);
  upload_inputs(program);
  program.run();
  for (size_t i = 0; i < roots.size(); ++i)
    same(read(program, program.plan().results[i]), Kernel::compile(roots[i], options).run(),
         expected[i]);
  same(read(program, copy), Kernel::compile(roots[2], options).run(), expected[4]);

  auto rows = named;
  rows.kernel_name = "row";
  rows.backend = genType::CUDA;
  rows.schedule = ScheduleMode::Default;
  auto y = tensor({2, 64}, pattern(128, 3));
  for (const auto &[root, kind] : {std::pair{sum(y - mean(y, {1}, true), {1}, true), "sum"},
                                   std::pair{(max)(y - mean(y, {1}, true), {1}, true), "max"}}) {
    const auto row = plan_program({root}, rows);
    const auto &stage = row.stages.back();
    const auto &last = stage.kernel;
    check(last.plan.stages[0].schedule.kind == ScheduleKind::CudaTreeRow, std::string(kind) + " runs as a CUDA row stage");
    const auto expected_label = "row_stage_" + std::to_string(row.stages.size() - 1) + "_reduce_" + kind + "_2x1";
    const auto expected_kernel = std::string("row_reduce_") + kind + "_2x1";
    check(stage.label == expected_label, "a CUDA row stage label is " + expected_label + ", not " + stage.label);
    check(last.kernel_name == expected_kernel, "a CUDA row stage kernel is named " + expected_kernel + ", not " + last.kernel_name);
    check(last.launches.size() == 1 && last.launches[0].entry_name == stage_name(expected_kernel, 0),
          "a CUDA row stage entry uses the canonical kernel name");
    (void)cuda_detail::prepare_cuda_access(last, {false});
  }
}

void cuda_stage_deduplication() {
  GenerateOptions cuda;
  cuda.backend = genType::CUDA;
  cuda.kernel_name = "step";
  cuda.schedule = ScheduleMode::Default;

  auto build_layers = [&](int layers) {
    auto x = tensor({4, 16}, pattern(64, 5));
    auto y = x;
    for (int l = 0; l < layers; ++l) {
      auto w = tensor({16, 16}, pattern(256, l + 1));
      auto b = tensor({16}, pattern(16, l + 10));
      y = relu(matmul(y, w) + b);
      y = y - mean(y, {1}, true);
    }
    auto plan = plan_program({y}, cuda);
    append_program_copy(plan, plan.results[0], cuda);
    append_program_copy(plan, plan.results[0], cuda);
    return plan;
  };

  const auto two = build_layers(2);
  const auto four = build_layers(4);
  check(four.stages.size() > two.stages.size(), "4 layers produce more stages than 2 layers");

  auto kernels_of = [](const ProgramPlan &plan) {
    std::vector<GeneratedKernel> out;
    out.reserve(plan.stages.size());
    for (const auto &stage : plan.stages) out.push_back(stage.kernel);
    return out;
  };
  for (size_t i = 0; i < four.stages.size(); ++i) {
    const auto &stage = four.stages[i];
    const std::string prefix = "step_stage_" + std::to_string(i) + "_";
    check(stage.label.rfind(prefix, 0) == 0, "CUDA stage " + std::to_string(i) + " keeps its stage-indexed label");
    check(stage.kernel.kernel_name.find("step_stage_") == std::string::npos,
          "CUDA stage kernel_name does not embed stage index: " + stage.kernel.kernel_name);
    check(stage.kernel.source.find("step_stage_") == std::string::npos,
          "CUDA stage source does not embed stage index");
    (void)cuda_detail::prepare_cuda_access(stage.kernel, {false});
  }

  const auto merged_two = cuda_detail::merge_program_sources(kernels_of(two));
  const auto merged_four = cuda_detail::merge_program_sources(kernels_of(four));
  check(merged_two.unique_kernels < two.stages.size(),
        "2-layer CUDA program deduplicates repeated stages");
  check(merged_four.unique_kernels == merged_two.unique_kernels,
        "doubling identical layers keeps unique CUDA kernel count constant (" +
            std::to_string(merged_two.unique_kernels) + " vs " + std::to_string(merged_four.unique_kernels) + ")");
  check(merged_four.source == merged_two.source,
        "doubling identical layers produces identical merged NVRTC source");
  check(merged_four.stage_entries.size() == four.stages.size(), "stage_entries matches stage count");
  check(merged_four.stage_entries[four.stages.size() - 1] == merged_four.stage_entries[four.stages.size() - 2],
        "duplicate copy stages resolve to the same exported entry symbol");

  // Two distinct kernels with the same stage_summary (matmul_4x16) must get
  // distinct namespaces and distinct exported entry symbols.
  auto a1 = tensor({4, 8}, pattern(32, 1)), b1 = tensor({8, 16}, pattern(128, 2));
  auto a2 = tensor({4, 12}, pattern(48, 3)), b2 = tensor({12, 16}, pattern(192, 4));
  const auto same_summary = plan_program({matmul(a1, b1), matmul(a2, b2)}, cuda);
  check(same_summary.stages.size() == 2, "two independent matmuls plan as two stages");
  check(same_summary.stages[0].kernel.kernel_name == same_summary.stages[1].kernel.kernel_name,
        "distinct matmuls with matching output shape share the same canonical kernel_name");
  check(same_summary.stages[0].kernel.source != same_summary.stages[1].kernel.source,
        "distinct K dimensions produce distinct CUDA source");
  const auto merged_same = cuda_detail::merge_program_sources(kernels_of(same_summary));
  check(merged_same.unique_kernels == 2, "distinct sources with the same summary are not merged");
  check(merged_same.stage_entries[0][0] != merged_same.stage_entries[1][0],
        "distinct sources with the same summary get distinct exported entry symbols");

  // CudaOp stages are excluded from merged translation units so each keeps its own module.
  const CudaOp op{"__device__ void id(const float *x, float *out) { if (threadIdx.x < 4) out[threadIdx.x] = x[threadIdx.x]; }",
                  "id", 1, 4};
  auto v = tensor({4}, {1, 2, 3, 4});
  const auto with_op = plan_program({cuda_op(op, {v}, {4}) + tensor(1.0f)}, cuda);
  const auto merged_op = cuda_detail::merge_program_sources(kernels_of(with_op));
  size_t excluded = 0;
  for (size_t i = 0; i < with_op.stages.size(); ++i)
    if (with_op.stages[i].kernel.plan.stages[0].schedule.kind == ScheduleKind::CudaOp) {
      check(merged_op.stage_entries[i].empty(), "CudaOp stage stays excluded from merged TU");
      ++excluded;
    }
  check(excluded == 1, "found one CudaOp stage excluded from merging");

  // Standalone generate() keeps its existing naming untouched.
  const auto standalone = generate(v * tensor(2.0f), cuda);
  check(standalone.kernel_name == "step" && standalone.launches.size() == 1 &&
            standalone.launches[0].entry_name == "step_stage_0",
        "standalone generate() keeps its existing naming");
}
// A program splits between its kernels only while every kernel's source is
// the renderer's, since one kernel may read what another declares.
void split_program() {
  std::vector<float> values(64 * 64);
  for (size_t i = 0; i < values.size(); ++i) values[i] = 0.01f * static_cast<float>(i % 97);
  auto x = tensor({64, 64}, values);
  const auto plan = plan_program({sum(x * x, {1}), exp(x) + x, sqrt(x * x + tensor(1.0f)), relu(x - tensor(1.0f))},
                                 generate_options(options));
  check(plan.stages.size() >= 4, "split program fixture has several kernels");
  auto kept = options;
  kept.native.keep_artifacts = true;
  kept.native.compile_cache_directory.clear();
  auto results = [&](const ProgramPlan &p, const std::string &what) {
    for (const auto &entry : fs::directory_iterator(options.native.work_root)) fs::remove_all(entry.path());
    ProgramExecutor program(p, kept);
    upload_inputs(program);
    program.run();
    std::vector<std::vector<float>> out;
    for (auto id : p.results) out.push_back(read(program, id));
    const auto dir = fs::directory_iterator(options.native.work_root)->path();
    check(fs::exists(dir / "program.c") != fs::exists(dir / "program-0.c"), what + " writes one layout");
    return std::pair(out, fs::exists(dir / "program-0.c"));
  };
  const auto [plain, split] = results(plan, "the renderer's program");
  check(split || cpu_detail::available_cpus() == 1, "the renderer's program compiles as several files");
  auto edited = plan;
  edited.stages[0].kernel.source = "static const float shared_by_kernels = 2.0f;\n" + edited.stages[0].kernel.source;
  edited.stages[1].kernel.source =
      "static const float *const reads_shared = &shared_by_kernels;\n" + edited.stages[1].kernel.source;
  const auto [shared, edited_split] = results(edited, "an edited program");
  check(!edited_split, "a program with an edited kernel compiles as one file");
  for (size_t i = 0; i < plain.size(); ++i) same(shared[i], plain[i], "an edited program's result");
  for (const auto &entry : fs::directory_iterator(options.native.work_root)) fs::remove_all(entry.path());
}

void combined_module() {
  auto x = tensor({2}, {2, 3});
  auto shared = x * x;
  auto plan = plan_program({sum(shared), shared + x, exp(shared), sqrt(shared)},
                          generate_options(options));
  check(plan.stages.size() >= 4, "multi-stage compile fixture");
  {
    auto kept = options;
    kept.native.keep_artifacts = true;
    ProgramExecutor program(plan, kept);
    std::vector<fs::path> directories;
    for (const auto &entry : fs::directory_iterator(options.native.work_root))
      if (entry.is_directory()) directories.push_back(entry.path());
    check(directories.size() == 1, "all program stages share one JIT module directory");
    std::string source;
    for (const auto &entry : fs::directory_iterator(directories.front()))
      if (entry.path().extension() == ".c" && entry.path().stem().string().starts_with("program")) {
        std::ifstream file(entry.path(), std::ios::binary);
        source.append(std::istreambuf_iterator<char>(file), {});
      }
    for (const auto &stage : plan.stages)
      check(source.find("void " + stage.kernel.kernel_name + "(") != std::string::npos,
            "the program's C files define every stage");
    upload_inputs(program);
    program.run();
    same(read(program, plan.results[0]), {13}, "combined module reduction");
    same(read(program, plan.results[1]), {6, 12}, "combined module shared producer");
    same(read(program, plan.results[3]), {2, 3}, "combined module math declarations");
    x->values()[0] = 4;
    upload_inputs(program); program.run();
    same(read(program, plan.results[0]), {25}, "combined module reuses code with new inputs");
  }
  for (const auto &entry : fs::directory_iterator(options.native.work_root))
    fs::remove_all(entry.path());
  {
    ProgramExecutor program(plan, options);
#ifndef _WIN32
    check(fs::is_empty(options.native.work_root), "a loaded program module leaves no directory");
#endif
  }
  check(fs::is_empty(options.native.work_root), "shared module unload cleans its directory");
  auto rename = [](GeneratedKernel &kernel, const std::string &name) {
    check(kernel.source.find("void " + kernel.kernel_name + "(") != std::string::npos,
          "renamed fixture locates stage definition");
    for (size_t at = 0; (at = kernel.source.find(kernel.kernel_name, at)) != std::string::npos;
         at += name.size())
      kernel.source.replace(at, kernel.kernel_name.size(), name);
    kernel.kernel_name = name;
  };
  {
    auto named = plan;
    rename(named.stages[1].kernel, "end");
    named.stages[1].kernel.cpu_stages.clear();
    ProgramExecutor program(named, options);
    upload_inputs(program); program.run();
    same(read(program, plan.results[1]), {20, 12}, "program stage named end");
  }
  auto duplicate = plan;
  rename(duplicate.stages[1].kernel, duplicate.stages[0].kernel.kernel_name);
  {
    ProgramExecutor program(duplicate, options);
    upload_inputs(program); program.run();
    same(read(program, plan.results[0]), {25}, "duplicate stage names retain separate definitions");
    same(read(program, plan.results[1]), {20, 12}, "duplicate stage names preserve producer mapping");
  }
  for (auto &stage : duplicate.stages) stage.kernel.cpu_stages.clear();
  {
    ProgramExecutor program(duplicate, options);
    upload_inputs(program); program.run();
    same(read(program, plan.results[0]), {25}, "duplicate names without cpu_stages keep their code");
    same(read(program, plan.results[1]), {20, 12}, "duplicate names without cpu_stages keep their mapping");
  }
  for (bool listed : {false, true}) {
    auto rejected = [&](const ProgramPlan &bad, const std::string &what) {
      if (listed)
        rejects<std::invalid_argument>([&] { ProgramExecutor program(bad, options); }, what);
      else
        rejects<std::runtime_error>([&] { ProgramExecutor program(bad, options); }, what);
    };
    auto mismatched = plan;
    mismatched.stages[1].kernel.kernel_name = mismatched.stages[0].kernel.kernel_name;
    if (!listed) mismatched.stages[1].kernel.cpu_stages.clear();
    rejected(mismatched, "metadata-only duplicate name cannot dispatch another stage's code");
    mismatched = plan;
    std::swap(mismatched.stages[0].kernel.kernel_name, mismatched.stages[1].kernel.kernel_name);
    if (!listed)
      for (auto &stage : mismatched.stages) stage.kernel.cpu_stages.clear();
    rejected(mismatched, "metadata-only swapped names cannot dispatch another stage's code");
  }
  {
    auto edited = plan;
    auto &kernel = edited.stages[1].kernel;
    kernel.source.insert(kernel.source.rfind('}'), "  output[0] = 99.0f;\n");
    rejects_exactly<std::invalid_argument>([&] { ProgramExecutor program(edited, options); },
                                           "an edited program entry with cpu_stages", "jit:");
  }
  for (int mutation = 0; mutation < 2; ++mutation) {
    auto bad = plan;
    auto &stages = bad.stages[1].kernel.cpu_stages;
    if (mutation == 0) stages.push_back(stages[0]);
    if (mutation == 1) stages[0].work = std::numeric_limits<double>::quiet_NaN();
    rejects_exactly<std::invalid_argument>([&] { ProgramExecutor program(bad, options); },
                                           "malformed program CPU stages " + std::to_string(mutation),
                                           "jit:");
  }
  check(fs::is_empty(options.native.work_root), "stage-name failures clean their artifacts");
  plan.stages.back().kernel.source += "\n#error injected_last_stage_compile_failure\n";
  const auto error = rejects<std::runtime_error>([&] { ProgramExecutor bad(plan, options); },
                                                "last stage compiler failure");
  check(error.find("injected_last_stage_compile_failure") != std::string::npos,
        "combined compiler diagnostics are preserved");
  check(fs::is_empty(options.native.work_root), "failed combined compilation cleans its directory");

  auto no_compiler = options;
  no_compiler.native.compiler = options.native.work_root / "does-not-exist";
  ProgramExecutor empty(plan_program({}, generate_options(options)), no_compiler);
  empty.run(); empty.commit();
  ProgramExecutor input_only(plan_program({x}, generate_options(options)), no_compiler);
  upload_inputs(input_only); input_only.run();
  same(read(input_only, input_only.plan().results[0]), {4, 3},
       "program with no stages needs no compiler");
}
void memory_limit(const fs::path &hog, bool shared_library) {
  auto x = tensor({2}, {2, 3});
  const auto plan = plan_program({sum(x * x), exp(x)}, generate_options(options));
  auto limited = options;
  limited.native.shared_library = shared_library;
  limited.native.compiler = hog;
  limited.native.compile_memory_limit = std::uint64_t{256} << 20;
  const auto error = rejects<std::runtime_error>([&] { ProgramExecutor program(plan, limited); },
                                                 "a program compile over its memory limit");
  check(error.find("used more than its 256 MiB memory limit; raise JitOptions::compile_memory_limit") !=
            std::string::npos,
        "the error names the memory limit and the option that raises it: " + error);
#ifndef _WIN32
  const auto &last = plan.stages.back().kernel;
  const auto stage = "compiling stage " + std::to_string(last.cpu_stages.size() - 1) + " of kernel " +
                     std::to_string(plan.stages.size() - 1) + " ('" + last.kernel_name + "') in the C program with";
  check(error.find(stage) != std::string::npos, "the error names the stage the compiler reported: " + error);
#endif
  limited.native.compile_memory_limit = 0;
  rejects_exactly<std::invalid_argument>([&] { ProgramExecutor program(plan, limited); },
                                         "a zero compile memory limit", "jit:");
  check(fs::is_empty(options.native.work_root), "a stopped program compile leaves no directory");
}
void cached_module() {
  auto cached = options;
  const auto root = fs::absolute(options.native.work_root).parent_path();
  cached.native.work_root = root / "program-cache-work";
  cached.native.compile_cache_directory = root / "program-cache";
  cached.native.keep_artifacts = true;
  fs::remove_all(cached.native.work_root);
  fs::remove_all(cached.native.compile_cache_directory);
  auto x = tensor({2}, {2, 3});
  auto plan = plan_program({sum(x * x), x * x + x}, generate_options(cached));
  for (int build = 0; build < 2; ++build) {
    ProgramExecutor program(plan, cached);
    upload_inputs(program);
    program.run();
    same(read(program, plan.results[0]), {13}, "cached program reduction");
    same(read(program, plan.results[1]), {6, 12}, "cached program elementwise stage");
  }
  size_t builds = 0, compiled = 0;
  for (const auto &entry : fs::directory_iterator(cached.native.work_root)) {
    ++builds;
    compiled += std::any_of(fs::directory_iterator(entry.path()), fs::directory_iterator(),
                            [](const fs::directory_entry &file) { return file.path().extension() == ".log"; });
    check(std::any_of(fs::directory_iterator(entry.path()), fs::directory_iterator(),
                      [](const fs::directory_entry &file) {
                        return file.path().extension() == ".c" && file.path().stem().string().starts_with("program");
                      }),
          "every build writes its program source");
  }
  check(builds == 2 && compiled == 1, "the second build of a program is a cache hit");
  check(std::distance(fs::directory_iterator(cached.native.compile_cache_directory),
                      fs::directory_iterator{}) == 1,
        "one program stores one record");
  fs::remove_all(cached.native.work_root);
  fs::remove_all(cached.native.compile_cache_directory);
}
void parallel_stages() {
  auto x = tensor({128, 300}, pattern(128 * 300, 3));
  auto a = tensor({90, 70}, pattern(90 * 70, 5)), b = tensor({70, 80}, pattern(70 * 80, 7));
  auto plan = plan_program({nn::softmax(x, 1), matmul(a, b) + tensor({80}, pattern(80, 11)),
                            sum(x)},
                           generate_options(options));
  const auto log = fs::absolute(options.native.work_root).parent_path() / "program-stage-log.txt";
  auto logged = plan;
  std::vector<std::pair<std::string, size_t>> names;
  for (auto &stage : logged.stages) {
    log_stages(stage.kernel, log);
    for (auto &name : stage_names(stage.kernel)) names.push_back(std::move(name));
  }
  auto results = [&](const ProgramPlan &p, unsigned threads) {
    set_cpu_threads(threads);
    ProgramExecutor program(p, options);
    upload_inputs(program);
    fs::remove(log);
    program.run();
    std::vector<std::vector<float>> values;
    for (auto id : p.results) values.push_back(read(program, id));
    return values;
  };
  const auto serial = results(plan, 1);
  for (const auto &[p, threads] : {std::pair{&plan, 8u}, {&logged, 8u}, {&logged, 1u}}) {
    const auto values = results(*p, threads);
    for (size_t r = 0; r < values.size(); ++r)
      same(values[r], serial[r], "program result " + std::to_string(r) + " on " +
                                     std::to_string(threads) + " threads");
  }
  check(check_stage_log(read_stage_log(log), names, "one thread").ranges == 1,
        "one thread runs each program stage whole");
  results(logged, 8);
  check(check_stage_log(read_stage_log(log), names, "eight threads").ranges >= 2 || cpu_threads() == 1,
        "a large program stage runs as several ranges");
  fs::remove(log);
  set_cpu_threads(0);
}
}
int main(int argc, char **argv) {
  try {
    fs::path hog;
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      if (i + 1 < argc && arg == "--work-root") options.native.work_root = argv[++i];
      else if (i + 1 < argc && arg == "--cc") options.native.compiler = argv[++i];
      else if (i + 1 < argc && arg == "--hog") hog = argv[++i];
      else throw std::invalid_argument("unknown argument " + arg);
    }
    check(!options.native.work_root.empty() && !options.native.compiler.empty() && !hog.empty(), "test arguments");
    fs::remove_all(options.native.work_root);
    fs::create_directories(options.native.work_root);
    differential(); transaction(); edges(); borrowed_inputs(); borrowed_state(); in_place_state(); borrowed_results(); recycled_storage(); traced_placeholders(); stage_names(); cuda_stage_deduplication(); split_program(); combined_module();
    memory_limit(hog, false);
    memory_limit(hog, true);
    cached_module(); parallel_stages();
    check(fs::is_empty(options.native.work_root), "program JIT artifacts cleaned up");
    std::cout << "Program execution: " << checks << " checks passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Program execution failure after " << checks << " checks: " << e.what() << '\n';
    return 1;
  }
}
