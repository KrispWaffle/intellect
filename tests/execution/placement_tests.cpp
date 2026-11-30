#include "intellect.hpp"
#include "backends/cuda/runtime_test.hpp"
#include "runtime/capture_hooks.hpp"
#include "runtime/placement.hpp"
#include "runtime/program.hpp"
#include "support/check.hpp"
#include "support/poison.hpp"
#include "support/resident_pages.hpp"
#include "support/state_scatter_cases.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {
using T = std::shared_ptr<Tensor>;
using placement_detail::split_by_device;

struct Config {
  fs::path root;
  std::string cc;
  std::optional<Device> gpu;
  bool required = false;
} config;

CompileOptions on_cpu() {
  CompileOptions options{Device::cpu()};
  if (!config.cc.empty()) options.native.compiler = config.cc;
  if (!config.root.empty()) options.native.work_root = config.root;
  return options;
}

std::vector<float> values(const T &t) {
  const auto v = std::as_const(*t).values();
  return {v.begin(), v.end()};
}

std::vector<float> evaluate(const T &t) {
  return t->op == Op::ARRAY ? values(t) : Kernel::compile(t, on_cpu()).run();
}

std::vector<std::vector<float>> run_on_cpu(const placement_detail::Split &split) {
  for (const auto &part : split.parts)
    for (size_t i = 0; i < part.values.size(); ++i) {
      const auto computed = evaluate(part.values[i]);
      std::copy(computed.begin(), computed.end(), part.handoff[i]->values().begin());
    }
  std::vector<std::vector<float>> results;
  for (const auto &result : split.results) results.push_back(evaluate(result));
  return results;
}

std::vector<Device> devices(const placement_detail::Split &split) {
  std::vector<Device> result;
  for (const auto &part : split.parts) result.push_back(part.device);
  return result;
}

void same_bits(const TensorList &results, const placement_detail::Split &split, const std::string &what) {
  const auto computed = run_on_cpu(split);
  check(computed.size() == results.size(), what + ": a result per output");
  for (size_t i = 0; i < results.size(); ++i) {
    const auto expected = evaluate(results[i]);
    check(computed[i].size() == expected.size(), what + ": result " + std::to_string(i) + " size");
    for (size_t at = 0; at < expected.size(); ++at)
      check(std::bit_cast<std::uint32_t>(computed[i][at]) == std::bit_cast<std::uint32_t>(expected[at]),
            what + ": result " + std::to_string(i) + " element " + std::to_string(at) + " is " +
                std::to_string(computed[i][at]) + ", expected " + std::to_string(expected[at]));
  }
}

T ramp(std::vector<int> shape, float first, float step) {
  std::vector<float> v(static_cast<size_t>(checked_numel(shape)));
  for (size_t i = 0; i < v.size(); ++i) v[i] = first + step * static_cast<float>(i);
  return tensor(std::move(shape), std::move(v));
}

const Device cpu = Device::cpu(), gpu0 = Device::cuda(0), gpu1 = Device::cuda(1);


void nothing_placed_elsewhere() {
  auto w = ramp({4}, 2, 0.5f);
  const int from = tensor_detail::next_id();
  auto x = ramp({4}, 1, 1);
  const TensorList results{x * w + w};
  auto split = split_by_device(results, from, cpu);
  check(split.parts.empty() && split.results == results, "unplaced tensors leave the graph whole");
  place(w, cpu);
  split = split_by_device(results, from, cpu);
  check(split.parts.empty() && split.results == results, "tensors on the function's device leave the graph whole");
  rejects<std::invalid_argument>([&] { place(x * w, gpu0); }, "placing an expression");
}

void chain() {
  auto own = ramp({4}, 2, 0.5f), far = place(ramp({4}, -1, 0.25f), gpu0);
  const int from = tensor_detail::next_id();
  auto x = ramp({4}, 1, 1);
  auto h = x * own;
  const TensorList results{h * far + h, h};
  const auto split = split_by_device(results, from, cpu);
  check(devices(split) == std::vector<Device>{cpu, gpu0}, "a part per device, the CPU first");
  check(split.parts[0].handoff.size() == 1, "a value two readers share is handed over once");
  check(split.results[0] == split.parts[1].handoff[0] && split.results[1] == split.parts[0].handoff[0],
        "each result is the handoff of the part that computes it");
  const auto &sum = split.parts[1].values[0];
  check(sum->src[1] == split.parts[0].handoff[0] && sum->src[0]->src[0] == split.parts[0].handoff[0],
        "the far part reads the handoff where the graph read the CPU's value");
  check(results[0]->src[1] == h, "the caller's graph keeps its sources");
  same_bits(results, split, "chain");
}

void stream_follows_the_layers() {
  auto w0 = ramp({2, 3}, 2, 0.5f), w1 = place(ramp({3, 3}, -1, 0.25f), gpu0), w2 = ramp({2, 3}, 0.5f, 0.125f);
  const int from = tensor_detail::next_id();
  auto x = ramp({2, 3}, 1, 1);
  auto h0 = x * w0;
  auto h1 = h0 + matmul(h0, w1);
  auto h2 = h1 + h1 * w2;
  const TensorList results{h2, sum(h1)};
  const auto split = split_by_device(results, from, cpu);
  check(devices(split) == std::vector<Device>{cpu, gpu0, cpu},
        "a sum of two devices' values runs where the later one was computed");
  same_bits(results, split, "residual stream");
}

void ties_and_free_values() {
  auto own = ramp({4}, 2, 0.5f), far = place(ramp({4}, -1, 0.25f), gpu0);
  const int from = tensor_detail::next_id();
  auto x = ramp({4}, 1, 1);
  auto shifted = x + tensor(1.0f);
  auto a = shifted * own, b = shifted * far;
  const TensorList results{a + b, b + a, shifted};
  const auto split = split_by_device(results, from, cpu);
  check(devices(split) == std::vector<Device>{cpu, gpu0, cpu}, "a tie runs on the function's device");
  check(split.results[2] == shifted, "a value of inputs and constants alone belongs to no part");
  check(split.parts[1].values[0]->src[0] == shifted, "each part that reads such a value computes it itself");
  same_bits(results, split, "tie");

  place(own, cpu);
  const auto on_gpu = split_by_device(results, from, gpu0);
  check(devices(on_gpu) == std::vector<Device>{cpu, gpu0, gpu0}, "a function for the GPU takes ties itself");
  same_bits(results, on_gpu, "tie in a function for the GPU");
}

// A linear layer reads transpose(weight), as nn::Linear does. The matmul must
// run with the weight, so that the layer's input crosses and the weight does
// not.
void weights_through_views() {
  auto w0 = ramp({2, 3}, 2, 0.5f), far = place(ramp({4, 3}, -1, 0.25f), gpu0), back = ramp({5, 4}, 0.5f, 0.125f);
  const int from = tensor_detail::next_id();
  auto x = ramp({2, 3}, 1, 1);
  auto h = x * w0;
  auto turned = transpose(far);
  auto wide = matmul(h, turned);
  auto last = matmul(wide, transpose(back) * expand(tensor(2.0f), {4, 5}));
  const TensorList results{last};
  const auto split = split_by_device(results, from, cpu);
  check(devices(split) == std::vector<Device>{cpu, gpu0, cpu}, "each matmul runs with its weight");
  const auto &product = split.parts[1].values[0];
  check(product->src.size() == 2 && product->src[1] == turned, "the part reads the weight's view, not a handoff of it");
  for (const auto &part : split.parts)
    for (const auto &handoff : part.handoff)
      check(handoff->numel() < 12, "only a layer's input and output cross, " + std::to_string(handoff->numel()) + " values");
  same_bits(results, split, "linear layers");

  auto elsewhere = place(ramp({3, 4}, 1, 0.5f), gpu1);
  rejects<std::invalid_argument>([&] { split_by_device({turned * reshape(elsewhere, {3, 4})}, from, cpu); },
                                 "views of weights on two devices in one operation");
}

// A value of two captured tensors is an ordinary value, which may cross.
void captured_data_crosses() {
  auto data = ramp({2, 3}, 1, 1), near = ramp({3, 4}, 2, 0.5f), far = place(ramp({4, 2}, -1, 0.25f), gpu0);
  const int from = tensor_detail::next_id();
  const TensorList results{matmul(matmul(data, near), far)};
  const auto split = split_by_device(results, from, cpu);
  check(devices(split) == std::vector<Device>{cpu, gpu0}, "the CPU's product crosses to the GPU's weight");
  same_bits(results, split, "captured data");
}

void returned_views_run_on_their_device() {
  auto far = place(ramp({4, 3}, -1, 0.25f), gpu0);
  const int from = tensor_detail::next_id();
  const TensorList results{sum(far), transpose(far) * tensor(3.0f), far};
  const auto split = split_by_device(results, from, cpu);
  check(devices(split) == std::vector<Device>{gpu0}, "views the function returns are one GPU part");
  check(split.parts[0].handoff.size() == 2 && split.results[0] == split.parts[0].handoff[0] &&
            split.results[1] == split.parts[0].handoff[1] && split.results[2] == far,
        "each returned view is handed over, and the tensor itself is returned as it is");
  same_bits(results, split, "returned views");

  auto near = ramp({4, 3}, 2, 0.5f), alone = ramp({4, 3}, 3, 0.5f);
  const int traced = tensor_detail::next_id();
  auto x = ramp({4, 3}, 1, 1);
  const TensorList joined{sum((x * near) * far), far + tensor(1.0f), sum(near), sum(alone)};
  const auto with_reader = split_by_device(joined, traced, cpu);
  check(devices(with_reader) == std::vector<Device>{cpu, gpu0} && with_reader.parts[1].values.size() == 2 &&
            with_reader.parts[0].values.size() == 2,
        "a returned view joins the one part that reads its tensor");
  check(with_reader.results[3] == joined[3],
        "a view of a tensor that only the function's device holds is left to the function");
  same_bits(joined, with_reader, "views beside their readers");

  auto cache = ramp({4, 3}, 5, 0.5f);
  const int resident = tensor_detail::next_id();
  auto input = ramp({4, 3}, 1, 1);
  auto next = input * near;
  const TensorList state{sum(cache), sum(next * far), next};
  const auto replaced = split_by_device(state, resident, cpu, {{cache.get(), next.get()}});
  check(devices(replaced) == std::vector<Device>{cpu, gpu0} && replaced.parts[0].values.size() == 2,
        "a view of resident state joins the part that computes its replacement");
  same_bits(state, replaced, "a view of resident state");
  check(split_by_device(state, resident, cpu).results[0] == state[0],
        "without a replacement the view is left to the function");

  // Two tensors that each become a view of the other, one of them read after
  // a hand-over: whichever order the updates come in, one part holds both.
  auto other = place(ramp({4, 3}, 3, 0.25f), gpu0);
  const int swapped = tensor_detail::next_id();
  auto in = ramp({4, 3}, 1, 1);
  auto read = sum((in * near) * far), next_far = other + tensor(1.0f), next_other = far + tensor(1.0f);
  for (const bool reversed : {false, true}) {
    const TensorList both = reversed ? TensorList{read, next_other, next_far} : TensorList{read, next_far, next_other};
    const placement_detail::Updates pairs =
        reversed ? placement_detail::Updates{{other.get(), next_other.get()}, {far.get(), next_far.get()}}
                 : placement_detail::Updates{{far.get(), next_far.get()}, {other.get(), next_other.get()}};
    const auto one = split_by_device(both, swapped, cpu, pairs);
    check(devices(one) == std::vector<Device>{cpu, gpu0} && one.parts[1].values.size() == 3,
          std::string("one GPU part reads and replaces both tensors, updates ") + (reversed ? "reversed" : "in order"));
    same_bits(both, one, "tensors that replace each other");
  }
}

void null_sources_are_left_to_lowering() {
  auto far = place(ramp({4}, 1, 1), gpu0);
  const int from = tensor_detail::next_id();
  auto broken = far * ramp({4}, 1, 1);
  broken->src[1] = nullptr;
  split_by_device({broken}, from, cpu);
  check(true, "a null source does not stop the split");
}

void one_operation_two_devices() {
  auto a = place(ramp({4}, 1, 1), gpu0), b = place(ramp({4}, 2, 1), gpu1);
  const auto message = rejects<std::invalid_argument>(
      [&] { split_by_device({a * b}, tensor_detail::next_id(), cpu); }, "an operation over tensors on two devices");
  check(message.find("CUDA device 0") != std::string::npos && message.find("CUDA device 1") != std::string::npos,
        "the error names both devices: " + message);
  auto unplaced = ramp({4}, 3, 1);
  const int from = tensor_detail::next_id();
  rejects<std::invalid_argument>([&] { split_by_device({a + unplaced}, from, cpu); },
                                 "an unplaced tensor the function captures lives on its device");
  auto constant = ramp({4}, 3, 1);
  const auto split = split_by_device({a + constant}, from, cpu);
  check(devices(split) == std::vector<Device>{gpu0}, "a constant the function makes lives on no device");
}

void every_operation_survives_the_cut() {
  auto own = ramp({2, 3, 4}, 0.25f, 0.125f);
  auto table = place(ramp({5, 4}, 1, 0.5f), gpu0), far = place(ramp({4, 3, 2}, -2, 0.375f), gpu0);
  const int from = tensor_detail::next_id();
  auto x = ramp({2, 3, 4}, -3, 0.5f);
  auto h = x * own;
  auto turned = permute(h, {2, 1, 0}) * far;
  auto ids = tensor({3}, {4, 0, 2});
  auto rows = gather(table, ids);
  const TensorList results{
      sum(turned, {1}),
      mean(turned, {0, 2}, true),
      slice(turned, 0, 1, 3) + tensor(2.0f),
      reshape(turned, {6, 4}),
      concat({turned, turned * tensor(-1.0f)}, 2),
      scatter(table, ids, rows * tensor(3.0f), 0),
      nn::softmax(turned),
      matmul(reshape(turned, {4, 6}), reshape(h, {6, 4})),
  };
  const auto split = split_by_device(results, from, cpu);
  check(devices(split) == std::vector<Device>{cpu, gpu0, gpu0}, "the table's rows, then what follows the cut");
  same_bits(results, split, "operations past the cut");
}

void close(const std::vector<float> &actual, const std::vector<float> &expected, const std::string &what) {
  check(actual.size() == expected.size(), what + ": size");
  for (size_t i = 0; i < expected.size(); ++i)
    check(std::isfinite(actual[i]) && std::fabs(actual[i] - expected[i]) <= 1e-5f + 1e-5f * std::fabs(expected[i]),
          what + ": element " + std::to_string(i) + " is " + std::to_string(actual[i]) + ", expected " +
              std::to_string(expected[i]));
}

std::vector<std::vector<float>> call_poisoned(CompiledFunction &f, const TensorList &inputs,
                                     const std::vector<std::vector<int>> &shapes) {
  TensorList outputs;
  for (const auto &shape : shapes)
    outputs.push_back(full(shape, std::bit_cast<float>(first_poison)));
  f.call_into(inputs, outputs);
  std::vector<std::vector<float>> result;
  for (const auto &output : outputs) result.push_back(values(output));
  return result;
}

std::vector<genType> backends(const CompiledFunction &f, const std::vector<std::vector<int>> &shapes) {
  std::vector<genType> result;
  for (const auto *plan : FunctionAccess::parts(f, shapes)) {
    check(!plan->stages.empty(), "a part has stages");
    for (const auto &stage : plan->stages)
      check(stage.kernel.backend == plan->stages[0].kernel.backend, "a part's stages share a backend");
    result.push_back(plan->stages[0].kernel.backend);
  }
  return result;
}

struct Layers {
  T w0 = ramp({2, 3}, 2, 0.5f), w1 = ramp({3, 3}, -1, 0.25f), w2 = ramp({2, 3}, 0.5f, 0.125f);
  TensorList forward(const T &x) const {
    auto h0 = x * w0;
    auto h1 = h0 + matmul(h0, w1);
    auto h2 = h1 + h1 * w2;
    return {h2, sum(h1)};
  }
};

void forward(Device gpu, genType far, const FunctionOptions &own, const std::string &what,
             genType near = genType::C) {
  const Layers whole, placed;
  place(placed.w1, gpu);
  auto reference = jit([&](const TensorList &in) { return whole.forward(in[0]); }, on_cpu());
  auto f = jit([&](const TensorList &in) { return placed.forward(in[0]); }, own);
  for (const float first : {1.0f, -2.5f}) {
    const TensorList inputs{ramp({2, 3}, first, 0.75f)};
    const auto expected = reference(inputs);
    const auto computed = call_poisoned(f, inputs, {{2, 3}, {}});
    close(computed[0], values(expected[0]), what + ", the stream");
    close(computed[1], values(expected[1]), what + ", the sum");
  }
  check(backends(f, {{2, 3}}) == std::vector<genType>{near, far, near},
        what + ": the middle layer's program runs on the GPU between two CPU programs");
  check(f.traces() == 1 && f.specializations() == 1, what + ": later calls replay one plan");
}

void function_on_the_gpu(Device gpu, genType far) {
  const Layers whole, placed;
  place(placed.w0, cpu);
  place(placed.w2, cpu);
  auto reference = jit([&](const TensorList &in) { return whole.forward(in[0]); }, on_cpu());
  auto f = jit([&](const TensorList &in) { return placed.forward(in[0]); }, gpu);
  const TensorList inputs{ramp({2, 3}, 1, 0.75f)};
  const auto expected = reference(inputs);
  const auto computed = call_poisoned(f, inputs, {{2, 3}, {}});
  close(computed[0], values(expected[0]), "GPU function, the stream");
  close(computed[1], values(expected[1]), "GPU function, the sum");
  check(backends(f, {{2, 3}}) == std::vector<genType>{genType::C, far, genType::C},
        "weights placed on the CPU run there in a function for the GPU");
}

void state(Device gpu, genType far, bool resident) {
  const std::string what = resident ? "resident state" : "written-back state";
  auto w = place(ramp({4}, 0.5f, 0.25f), gpu), scale = ramp({4}, 1, 1);
  auto total = place(zeros({4}), gpu);
  FunctionOptions options = on_cpu();
  options.write_back = {total};
  options.resident = resident;
  auto step = jit([&](const TensorList &in) -> TensorList {
    auto next = total + in[0] * w;
    return {sum(next * scale), next};
  }, options);
  std::vector<float> expected(4, 0.0f);
  for (int call = 0; call < 3; ++call) {
    const auto x = ramp({4}, static_cast<float>(call + 1), 0.5f);
    float out = 0;
    for (size_t i = 0; i < 4; ++i) {
      expected[i] += values(x)[i] * values(w)[i];
      out += expected[i] * values(scale)[i];
    }
    close(call_poisoned(step, {x}, {{}})[0], {out}, what + ", call " + std::to_string(call));
    if (resident)
      close(values(total), std::vector<float>(4, 0.0f), what + ": calls leave the host tensor alone");
    else
      close(values(total), expected, what + ": each call writes the host tensor");
  }
  check(backends(step, {{4}}) == std::vector<genType>{far, genType::C},
        what + ": the state's program runs on the GPU, before the CPU's");
  if (!resident) return;
  step.download_state();
  close(values(total), expected, "download_state() brings the state from the GPU");
  std::fill(total->values().begin(), total->values().end(), 1.0f);
  step.upload_state();
  const auto x = ramp({4}, 2, 0);
  float out = 0;
  for (size_t i = 0; i < 4; ++i) out += (1.0f + 2.0f * values(w)[i]) * values(scale)[i];
  close(values(step({x})[0]), {out}, "upload_state() replaces the state on the GPU");
}

void state_read_elsewhere(Device gpu) {
  auto w = ramp({4}, 0.5f, 0.25f);
  auto total = place(zeros({4}), gpu);
  FunctionOptions options = on_cpu();
  options.write_back = {total};
  options.resident = true;
  auto step = jit([&](const TensorList &in) -> TensorList {
    return {sum(total), in[0] * w};
  }, options);
  const auto message = rejects<std::invalid_argument>([&] { step({ramp({4}, 1, 1)}); },
                                                      "resident state read on one device and computed on another");
  check(message.find("another device") != std::string::npos, "the error says why: " + message);
}

void training_step(Device gpu, genType far) {
  auto step_of = [](const T &w, const T &bias, const FunctionOptions &base) {
    FunctionOptions options = base;
    options.write_back = {w, bias};
    return jit([w, bias](const TensorList &in) -> TensorList {
      auto error = matmul(in[0], w) + bias - in[1];
      auto loss = mean(error * error);
      const auto grads = gradients(loss, {w, bias});
      return {loss, w - tensor(0.1f) * grads[0], bias - tensor(0.1f) * grads[1]};
    }, options);
  };
  auto w = ramp({3, 2}, -0.5f, 0.25f), bias = ramp({2}, 0.1f, 0.2f);
  auto placed_w = place(ramp({3, 2}, -0.5f, 0.25f), gpu), placed_bias = ramp({2}, 0.1f, 0.2f);
  auto reference = step_of(w, bias, on_cpu()), step = step_of(placed_w, placed_bias, on_cpu());
  const TensorList batch{ramp({4, 3}, 1, 0.5f), ramp({4, 2}, -1, 0.75f)};
  for (int i = 0; i < 3; ++i) {
    close(call_poisoned(step, batch, {{}})[0], values(reference(batch)[0]), "loss of step " + std::to_string(i));
    close(values(placed_w), values(w), "the placed weight after step " + std::to_string(i));
    close(values(placed_bias), values(bias), "the bias after step " + std::to_string(i));
  }
  const auto ran = backends(step, {{4, 3}, {4, 2}});
  check(std::find(ran.begin(), ran.end(), far) != ran.end() && std::find(ran.begin(), ran.end(), genType::C) != ran.end(),
        "the step runs on both devices");
}

void unchanged_state(Device gpu, genType far) {
  auto w = place(ramp({4}, 0.5f, 0.25f), gpu);
  auto kept = place(ramp({4}, 1, 1), gpu);
  FunctionOptions options = on_cpu();
  options.write_back = {kept};
  options.resident = true;
  auto read = jit([&](const TensorList &in) -> TensorList { return {sum(kept * w * in[0]), kept}; }, options);
  float expected = 0;
  for (size_t i = 0; i < 4; ++i) expected += values(kept)[i] * values(w)[i] * 2.0f;
  for (int call = 0; call < 2; ++call)
    close(call_poisoned(read, {ramp({4}, 2, 0)}, {{}})[0], {expected}, "a resident tensor the function leaves unchanged");
  check(backends(read, {{4}}) == std::vector<genType>{far}, "the tensor stays with the one program that reads it");
  read.download_state();
  close(values(kept), {1, 2, 3, 4}, "download_state() of an unchanged tensor");
}

void updated_weight(Device gpu, genType far) {
  auto w = place(ramp({4}, 0.5f, 0.25f), gpu);
  const auto start = values(w);
  FunctionOptions options = on_cpu();
  options.write_back = {w};
  options.resident = true;
  auto step = jit([&](const TensorList &in) -> TensorList { return {sum(w * in[0]), w + tensor(1.0f)}; }, options);
  for (int call = 0; call < 2; ++call) {
    float expected = 0;
    for (size_t i = 0; i < 4; ++i) expected += (start[i] + static_cast<float>(call)) * 2.0f;
    close(call_poisoned(step, {ramp({4}, 2, 0)}, {{}})[0], {expected}, "a weight the step adds to, call " + std::to_string(call));
  }
  check(backends(step, {{4}}) == std::vector<genType>{far}, "the update runs with the weight");
  step.download_state();
  for (size_t i = 0; i < 4; ++i) check(values(w)[i] == start[i] + 2.0f, "the weight after two steps");
}

// A resident update that is a view must share a program with the operation
// that reads the tensor after a hand-over, and a view of state the function's
// own program holds must stay in that program.
void state_views(Device gpu, genType far) {
  auto near_weight = ramp({4}, 2, 0.5f);
  auto w = place(ramp({4}, 0.5f, 0.25f), gpu);
  const auto start = values(w);
  FunctionOptions options = on_cpu();
  options.write_back = {w};
  options.resident = true;
  auto step = jit([&](const TensorList &in) -> TensorList {
    return {sum((in[0] * near_weight) * w), w + tensor(1.0f)};
  }, options);
  for (int call = 0; call < 2; ++call) {
    float expected = 0;
    for (size_t i = 0; i < 4; ++i) expected += 2.0f * values(near_weight)[i] * (start[i] + static_cast<float>(call));
    close(call_poisoned(step, {ramp({4}, 2, 0)}, {{}})[0], {expected}, "a weight read after a hand-over, call " + std::to_string(call));
  }
  check(backends(step, {{4}}) == std::vector<genType>{genType::C, far}, "one GPU program reads and updates the weight");

  auto gpu_weight = place(ramp({4}, 0.5f, 0.25f), gpu);
  auto kept = ramp({4}, 1, 1);
  FunctionOptions own = on_cpu();
  own.write_back = {kept};
  own.resident = true;
  auto replace = jit([&](const TensorList &in) -> TensorList {
    return {sum(kept), sum(in[0] * gpu_weight), in[0]};
  }, own);
  const auto first = call_poisoned(replace, {ramp({4}, 3, 1)}, {{}, {}});
  close(first[0], {10}, "a view of state the function's own program holds");
  close(call_poisoned(replace, {ramp({4}, 0, 0)}, {{}, {}})[0], {18}, "that state after the call replaced it");

  auto cache = ramp({4}, 1, 1);
  FunctionOptions cached = on_cpu();
  cached.write_back = {cache};
  cached.resident = true;
  auto refill = jit([&](const TensorList &in) -> TensorList {
    auto next = in[0] * near_weight;
    return {sum(cache), sum(next * gpu_weight), next};
  }, cached);
  close(call_poisoned(refill, {ramp({4}, 1, 0)}, {{}, {}})[0], {10}, "a view of state a CPU part replaces");
  float refilled = 0;
  for (const float v : values(near_weight)) refilled += v;
  close(call_poisoned(refill, {ramp({4}, 0, 0)}, {{}, {}})[0], {refilled}, "that state after the part replaced it");

  auto a = place(ramp({4}, 1, 1), gpu), b = place(ramp({4}, 10, 1), gpu);
  FunctionOptions two = on_cpu();
  two.write_back = {a, b};
  two.resident = true;
  auto exchange = jit([&](const TensorList &in) -> TensorList {
    return {sum((in[0] * near_weight) * a), b + tensor(1.0f), a + tensor(1.0f)};
  }, two);
  float with_a = 0, with_b = 0;
  for (size_t i = 0; i < 4; ++i) {
    with_a += values(near_weight)[i] * (1.0f + static_cast<float>(i));
    with_b += values(near_weight)[i] * (11.0f + static_cast<float>(i));
  }
  close(call_poisoned(exchange, {ramp({4}, 1, 0)}, {{}})[0], {with_a}, "two resident tensors that replace each other");
  close(call_poisoned(exchange, {ramp({4}, 1, 0)}, {{}})[0], {with_b}, "after they replaced each other once");
  check(backends(exchange, {{4}}) == std::vector<genType>{genType::C, far}, "one GPU program holds both tensors");
}

// State on the CPU and on the GPU. A download that fails on the second device
// must leave the first device's host tensor as it was.
void failed_state_download(Device gpu) {
  auto w = place(ramp({4}, 0.5f, 0.25f), gpu);
  auto near = zeros({4}), far = place(zeros({4}), gpu);
  FunctionOptions options = on_cpu();
  options.write_back = {near, far};
  options.resident = true;
  auto step = jit([&](const TensorList &in) -> TensorList {
    auto next_near = near + in[0];
    return {sum(next_near), next_near, far + next_near * w};
  }, options);
  step({ramp({4}, 1, 1)});
  {
    cuda_detail::test::ScopedDriverProbe probe;
    probe.fail_on(cuda_detail::test::FaultPoint::ProgramDownload);
    rejects<std::runtime_error>([&] { step.download_state(); }, "a state download that fails on the GPU");
    check(probe.counters().injected_failures == 1, "the download fault was injected");
  }
  close(values(near), std::vector<float>(4, 0.0f), "the CPU's state is not published when the GPU's download fails");
  close(values(far), std::vector<float>(4, 0.0f), "nor the GPU's");
  step.download_state();
  close(values(near), {1, 2, 3, 4}, "the CPU's state after a download that succeeds");
  close(values(far), {0.5f, 1.5f, 3.0f, 5.0f}, "the GPU's state after a download that succeeds");
}

// Each cache a step updates in place takes one device allocation; with the
// copy, its new value takes a second.
void allocations_per_cache(const FunctionOptions &base, unsigned long expected) {
  auto allocations = [&](int caches) {
    TensorList states;
    for (int i = 0; i < caches; ++i) states.push_back(ramp({3, 8, 4}, static_cast<float>(i), 1));
    FunctionOptions options = base;
    options.write_back = states;
    options.resident = true;
    auto step = jit([states](const TensorList &in) -> TensorList {
      TensorList result{in[1] + in[1]};
      for (const T &state : states) result.push_back(scatter(state, in[0], in[1], 1));
      return result;
    }, options);
    cuda_detail::test::ScopedDriverProbe probe;
    step({ramp({1}, 5, 0), ramp({3, 1, 4}, 1, 1)});
    return probe.counters().calls[static_cast<size_t>(cuda_detail::test::DriverCall::Allocate)];
  };
  const auto two = allocations(2), four = allocations(4);
  check(four == two + 2 * expected, "two more caches take " + std::to_string(2 * expected) +
                                        " more device allocations, not " + std::to_string(four - two));
}

// The state scatter cases with the function on the GPU and with a CPU
// function's states placed on it: under the backend's default, which keeps
// the copy on CUDA and Nerve, and with in-place states asked for.
void state_scatters(Device gpu) {
  const bool by_default = gpu.kind() == Device::Kind::WebGPU;
  FunctionOptions asked = gpu, placed_asked = on_cpu();
  asked.in_place_states = placed_asked.in_place_states = true;
  state_scatter::run_all(FunctionOptions(gpu), by_default);
  state_scatter::run_all(asked, true);
  state_scatter::run_all(on_cpu(), by_default, gpu);
  state_scatter::run_all(placed_asked, true, gpu);
  if (gpu.kind() != Device::Kind::CUDA) return;
  allocations_per_cache(gpu, 2);
  allocations_per_cache(asked, 1);
  asked.compile.cuda.graphs = true;
  state_scatter::run_all(asked, true);
}

// A call rejected for its outputs runs no program, so a state that the GPU's
// program would update in place keeps its rows. The captured tensor the
// function returns is read by its last program, after the GPU's.
void rejected_call_writes_no_state(Device gpu) {
  auto cache = place(ramp({4, 3}, 1, 1), gpu), captured = ramp({1, 3}, 2, 0.5f);
  FunctionOptions options = on_cpu();
  options.write_back = {cache};
  options.resident = true;
  options.in_place_states = true;
  auto step = jit([&](const TensorList &in) -> TensorList {
    return {captured, scatter(cache, in[0], in[1], 0)};
  }, options);
  const auto row = ramp({1}, 2, 0);
  step.call_into({row, ramp({1, 3}, 100, 1)}, {zeros({1, 3})});
  step.download_state();
  const auto written = values(cache);
  check(written[6] == 100.0f, "the step wrote row 2");
  rejects<std::invalid_argument>([&] { step.call_into({row, ramp({1, 3}, 20, 1)}, {captured}); },
                                 "an output that is the tensor the function returns");
  step.download_state();
  check(values(cache) == written, "the rejected call left the GPU's state as it was");
}

void rejected_kernels_call_runs_no_part(Device gpu) {
  static int part_runs = 0;
  const auto previous_compile = source_capture::on_compile;
  const auto previous_profile = source_capture::on_profile;
  source_capture::on_compile = [](const GeneratedKernel &) -> std::uint64_t { return 1; };
  source_capture::on_profile = [](source_capture::Kind kind, std::uint64_t, std::uint64_t, double, bool) noexcept {
    part_runs += kind == source_capture::Kind::Function;
  };
  auto w = place(ramp({4}, 0.5f, 0.25f), cpu);
  auto f = jit([&](const TensorList &in) -> TensorList { return {w * w, in[0] * tensor(2.0f)}; }, gpu);
  const auto x = ramp({4}, 1, 1);
  const auto computed = call_poisoned(f, {x}, {{4}, {4}});
  close(computed[0], {0.25f, 0.5625f, 1.0f, 1.5625f}, "the CPU part's square");
  close(computed[1], {2, 4, 6, 8}, "the GPU's double");
  check(f.kernels({{4}}) != nullptr, "a non-resident WebGPU function runs kernels, not a program");
  const int runs = part_runs;
  check(runs > 0, "the call ran the CPU's part");
  rejects<std::invalid_argument>([&] { f.call_into({x}, {zeros({4}), x}); }, "an output that is the input the GPU reads");
  check(part_runs == runs, "the rejected call ran no part, ran " + std::to_string(part_runs - runs));
  source_capture::on_compile = previous_compile;
  source_capture::on_profile = previous_profile;
}

using ScaledSums = std::function<std::vector<float>(float)>;
struct Runner {
  std::string name;
  bool keeps_its_copy;
  std::function<ScaledSums(const TensorList &)> make;
};

void loaded_weights_leave_the_host(Device gpu) {
  const int count = 1 << 18;
  std::vector<float> fresh_values(count), written_values(count);
  std::vector<std::uint16_t> half_bits(count);
  std::vector<std::uint8_t> code_bytes(count / 2);
  std::vector<float> sums(4, 0.0f);
  for (int i = 0; i < count; ++i) {
    sums[0] += fresh_values[i] = static_cast<float>(i % 4);
    sums[1] += written_values[i] = static_cast<float>(i % 3);
    half_bits[i] = i % 2 ? 0x3F80 : 0;
    sums[2] += static_cast<float>(i % 2);
    code_bytes[i / 2] = static_cast<std::uint8_t>(code_bytes[i / 2] | (i % 5) << (i % 2 * 4));
    sums[3] += static_cast<float>(i % 5);
  }
  fs::create_directories(config.root);
  const auto path = config.root / "loaded.safetensors";
  nn::save({{"fresh", tensor({count}, fresh_values)},
            {"written", tensor({count}, written_values)},
            {"half", tensor({count}, StorageType::BF16, half_bits)},
            {"codes", packed({count}, StorageType::U4, code_bytes)}},
           path);

  const auto function = [](const TensorList &weights, const FunctionOptions &options) -> ScaledSums {
    auto f = std::make_shared<CompiledFunction>(jit(
        [weights](const TensorList &in) {
          return TensorList{sum(weights[0]) * in[0], sum(weights[1]) * in[0], sum(weights[2]) * in[0],
                            sum(weights[3]) * in[0]};
        },
        options));
    return [f](float x) {
      const auto computed = call_poisoned(*f, {tensor({}, {x})}, {{}, {}, {}, {}});
      return std::vector<float>{computed[0][0], computed[1][0], computed[2][0], computed[3][0]};
    };
  };
  const auto kernels = [](const TensorList &weights, const CompileOptions &options) -> ScaledSums {
    const auto x = tensor({}, {0.0f});
    auto compiled = std::make_shared<std::vector<Kernel>>();
    for (const auto &weight : weights) compiled->push_back(Kernel::compile(sum(weight) * x, options));
    return [x, compiled](float value) {
      x->values()[0] = value;
      std::vector<float> result;
      for (const auto &kernel : *compiled) result.push_back(run_poisoned(kernel, "a kernel of a loaded tensor")[0]);
      return result;
    };
  };
  FunctionOptions resident = gpu;
  resident.resident = true;
  std::vector<Runner> runners{
      {"tensors placed on the GPU in a CPU function", true,
       [&](const TensorList &weights) {
         for (const auto &weight : weights) place(weight, gpu);
         return function(weights, on_cpu());
       }},
      {"a function for the GPU", true, [&](const TensorList &weights) { return function(weights, gpu); }},
      {"a resident function for the GPU", true,
       [&](const TensorList &weights) { return function(weights, resident); }},
      {"kernels on the GPU", true, [&](const TensorList &weights) { return kernels(weights, gpu); }}};
  if (gpu.kind() == Device::Kind::CUDA) {
    CompileOptions fresh_buffers = gpu;
    fresh_buffers.cuda.reuse_device_buffers = false;
    runners.push_back({"CUDA kernels that upload on every run", false,
                       [=](const TensorList &weights) { return kernels(weights, fresh_buffers); }});
  }

  const auto pages = [](const T &t) { return *pages_in_memory(t->bytes()); };
  const auto in_memory = [&](const T &t) { return pages(t).resident == pages(t).whole; };
  const auto mostly_gone = [&](const T &t) { return 2 * pages(t).resident < pages(t).whole; };
  const auto times = [](std::vector<float> values, float x) {
    for (float &value : values) value *= x;
    return values;
  };
  for (const auto &runner : runners) {
    const auto loaded =
        nn::load(path, nn::HalfFloats::Keep, nn::Float32s::Keep, [](const std::string &) { return StorageType::U4; });
    const T fresh = loaded.at("fresh"), written = loaded.at("written"), half = loaded.at("half"),
            codes = loaded.at("codes");
    const bool paged = std::endian::native == std::endian::little && pages_in_memory(fresh->bytes()).has_value();
    if (!paged) std::cout << "host page checks skipped (they need Linux's page map and a host that maps files)\n";
    const int middle = count / 2;
    written->values()[middle] = 5;
    auto expected = sums, changed = written_values;
    expected[1] += 5 - changed[middle];
    changed[middle] = 5;
    const auto same_codes = [&] { return std::ranges::equal(codes->bytes(), std::as_bytes(std::span(code_bytes))); };
    check(values(fresh) == fresh_values && half->bytes().size() == 2 * size_t(count) &&
              std::memcmp(half->bytes().data(), half_bits.data(), half->bytes().size()) == 0 &&
              codes->storage_type() == StorageType::U4 && same_codes(),
          runner.name + ": the loaded tensors hold the file's values");
    if (paged)
      check(pages(fresh).whole >= 4 && in_memory(fresh) && pages(half).whole >= 4 && in_memory(half) &&
                pages(codes).whole >= 4 && in_memory(codes),
            runner.name + ": reading the loaded tensors pages them in");

    const auto run = runner.make({fresh, written, half, codes});
    check(run(2) == times(expected, 2), runner.name + ": the first run");
    if (paged) {
      const bool gone = mostly_gone(fresh) && mostly_gone(half) && mostly_gone(codes);
      check(runner.keeps_its_copy ? gone : in_memory(fresh) && in_memory(half) && in_memory(codes),
            runner.name + ": unwritten loaded tensors give their host pages back only to a GPU that keeps its copy");
      check(in_memory(written), runner.name + ": a tensor written before its upload keeps its pages");
    }
    check(values(written) == changed, runner.name + ": a tensor written before its upload keeps what was written");
    check(run(-3) == times(expected, -3), runner.name + ": a second run");
    if (paged && runner.keeps_its_copy)
      check(mostly_gone(fresh) && mostly_gone(half) && mostly_gone(codes),
            runner.name + ": a later run does not read an uploaded tensor from the host");
    check(same_codes(), runner.name + ": u4 codes read on the host after their upload");

    fresh->values()[middle] = 9;
    expected[0] += 9 - fresh_values[middle];
    auto rewritten = fresh_values;
    rewritten[middle] = 9;
    check(run(1) == expected, runner.name + ": a run after a write to an uploaded tensor");
    check(values(fresh) == rewritten, runner.name + ": a write to an uploaded tensor lands among the file's values");
    check(run(4) == times(expected, 4), runner.name + ": a run after that");
    if (paged)
      check(in_memory(fresh), runner.name + ": a tensor written after its upload keeps its pages");
    check(values(fresh) == rewritten, runner.name + ": a tensor written after its upload keeps what was written");
  }
}

void assembly_function_is_refused(Device gpu) {
  const Layers placed;
  place(placed.w1, gpu);
  CompileOptions assembly = on_cpu();
  assembly.backend = Backend::ASM;
  auto f = jit([&](const TensorList &in) { return placed.forward(in[0]); }, assembly);
  const auto message = rejects<std::invalid_argument>([&] { f({ramp({2, 3}, 1, 0.75f)}); },
                                                      "an assembly function over tensors placed on a GPU");
  check(message.find("C or LLVM on the CPU") != std::string::npos,
        "the error names what the CPU programs need: " + message);
  auto returned = jit([&](const TensorList &) -> TensorList { return {placed.w1}; }, assembly);
  rejects<std::invalid_argument>([&] { returned({}); }, "an assembly function that returns a tensor placed on a GPU");
}
}

int main(int argc, char **argv) {
  try {
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      if (a == "--cuda") config.gpu = Device::cuda();
      else if (a == "--nerve") config.gpu = Device::nerve();
      else if (a == "--webgpu") config.gpu = Device::webgpu();
      else if (a == "--require") config.required = true;
      else if (i + 1 < argc && a == "--work-root") config.root = fs::absolute(argv[++i]);
      else if (i + 1 < argc && a == "--cc") config.cc = argv[++i];
      else throw std::runtime_error("unknown/incomplete argument: " + a);
    }
    if (!config.gpu) {
      nothing_placed_elsewhere();
      chain();
      stream_follows_the_layers();
      ties_and_free_values();
      one_operation_two_devices();
      weights_through_views();
      captured_data_crosses();
      returned_views_run_on_their_device();
      null_sources_are_left_to_lowering();
      every_operation_survives_the_cut();
      std::cout << "Placement: " << checks << " checks passed\n";
      return 0;
    }
    const Device gpu = *config.gpu;
    std::string unavailable;
    if (gpu.kind() == Device::Kind::WebGPU) {
      if (const auto available = webgpu_availability(); !available.available) unavailable = available.reason;
    } else if (gpu.kind() == Device::Kind::Nerve) {
      if (const auto available = nerve_availability(); !available.available) unavailable = available.reason;
    } else if (const auto available = CudaJitKernel::availability(); !available.available) {
      unavailable = available.reason;
    }
    if (!unavailable.empty()) {
      std::cout << unavailable << '\n';
      return config.required ? 1 : 77;
    }
    const genType far = default_backend(gpu);
    forward(gpu, far, on_cpu(), "CPU function");
    CompileOptions llvm = on_cpu();
    llvm.backend = Backend::LLVM;
    forward(gpu, far, llvm, "LLVM function", genType::LLVM);
    function_on_the_gpu(gpu, far);
    state(gpu, far, true);
    state(gpu, far, false);
    state_read_elsewhere(gpu);
    training_step(gpu, far);
    unchanged_state(gpu, far);
    updated_weight(gpu, far);
    state_views(gpu, far);
    state_scatters(gpu);
    rejected_call_writes_no_state(gpu);
    if (gpu.kind() == Device::Kind::WebGPU) rejected_kernels_call_runs_no_part(gpu);
    if (gpu.kind() == Device::Kind::CUDA) failed_state_download(gpu);
    assembly_function_is_refused(gpu);
    loaded_weights_leave_the_host(gpu);
    std::cout << "Placement on " << (gpu.kind() == Device::Kind::WebGPU ? "WebGPU" : gpu.kind() == Device::Kind::Nerve ? "Nerve" : "CUDA")
              << ": " << checks << " checks passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
  }
}
