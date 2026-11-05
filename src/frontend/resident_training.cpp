#include "frontend/resident_training.hpp"
#include "runtime/program.hpp"
#include "cli/source_capture.hpp"
#include "viz/viz.hpp"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace nn {
namespace {
using program_detail::ValueId;

[[noreturn]] void invalid(const std::string &message) {
  throw std::invalid_argument("resident training: " + message);
}

std::span<float> storage(const Tensor &tensor, const std::vector<int> &shape) {
  const int count = checked_numel(shape);
  if (tensor.op != Op::ARRAY || tensor.shape != shape || tensor.numel != count ||
      tensor.strides != contiguous_strides(shape) ||
      !std::holds_alternative<float *>(tensor.data))
    invalid("host ARRAY metadata changed after compilation");
  float *data = std::get<float *>(tensor.data);
  if (!data && count)
    invalid("host ARRAY has no storage");
  return {data, static_cast<size_t>(count)};
}

bool overlaps(std::span<const float> a, std::span<const float> b) {
  if (a.empty() || b.empty())
    return false;
  const auto x = reinterpret_cast<std::uintptr_t>(a.data());
  const auto y = reinterpret_cast<std::uintptr_t>(b.data());
  // Subtraction avoids overflowing an address when validating public metadata.
  return x <= y ? y - x < a.size_bytes() : x - y < b.size_bytes();
}

struct ResidentLease {
  std::shared_ptr<detail::StepState> state;
  explicit ResidentLease(std::shared_ptr<detail::StepState> value)
      : state(std::move(value)) {
    state->acquire_resident();
  }
  ~ResidentLease() noexcept { state->release_resident(); }
};
} // namespace

struct ResidentTrainStep::Impl {
  struct StateBinding {
    TensorPtr target;
    ValueId value;
    std::vector<int> shape;
  };
  detail::TrainingRecipe recipe;
  ResidentLease lease;
  std::unique_ptr<program_detail::ProgramExecutor> executor;
  std::vector<StateBinding> state_bindings;
  std::unordered_set<ValueId> state_values;
  Device selected_device;
  ResidentProgramInfo summary;
  bool initialized = false;
  std::uint64_t first_id = 0, last_id = 0;

  Impl(detail::TrainingRecipe prepared, const CompileOptions &options,
       const GenerateOptions &generate)
      : recipe(std::move(prepared)), lease(recipe.state),
        selected_device(options.device.value_or(Device::cpu())) {
    std::vector<TensorPtr> roots{recipe.loss};
    roots.insert(roots.end(), recipe.gradients.begin(), recipe.gradients.end());
    for (const auto &update : recipe.updates)
      roots.push_back(update.value);
    auto plan = program_detail::plan_program(roots, generate);
    std::unordered_map<const Tensor *, ValueId> input_ids;
    for (ValueId id = 0; id < plan.values.size(); ++id)
      if (plan.values[id].input)
        input_ids.emplace(plan.values[id].input.get(), id);
    std::vector<std::pair<ValueId, ValueId>> swaps;
    std::unordered_set<ValueId> next_values;
    std::unordered_set<const Tensor *> targets;
    const size_t update_begin = 1 + recipe.gradients.size();
    for (size_t index = 0; index < recipe.updates.size(); ++index) {
      const auto &target = recipe.updates[index].target;
      if (!target || !targets.insert(target.get()).second)
        invalid("optimizer assigns a target more than once");
      const size_t bytes = static_cast<size_t>(checked_numel(target->shape)) *
                           sizeof(float);
      if (summary.state_bytes > std::numeric_limits<size_t>::max() - bytes)
        invalid("optimizer state byte count overflows");
      summary.state_bytes += bytes;
      auto found = input_ids.find(target.get());
      ValueId current;
      if (found == input_ids.end()) {
        current = plan.values.size();
        plan.values.push_back({target->shape, target});
        input_ids.emplace(target.get(), current);
      } else {
        current = found->second;
      }
      state_bindings.push_back({target, current, target->shape});
      state_values.insert(current);
      ValueId next = plan.results.at(update_begin + index);
      // An optimized identity assignment needs no storage swap. Every other
      // target gets a distinct produced destination, including shared results.
      if (next == current)
        continue;
      if (plan.values[next].input || next_values.contains(next))
        next = program_detail::append_program_copy(plan, next, generate);
      next_values.insert(next);
      swaps.emplace_back(current, next);
    }
    summary.stages = plan.stages.size();
    summary.values = plan.values.size();
    summary.outputs = plan.results.size();
    summary.state_tensors = state_bindings.size();
    // Only loss is read after execution. Swap destinations retain their own
    // storage; gradients can be recycled after their final update consumer.
    plan.results.resize(1);
    const auto before = source_capture::last_id;
    executor = std::make_unique<program_detail::ProgramExecutor>(
        std::move(plan), options, std::move(swaps));
    first_id = before + 1;
    last_id = source_capture::last_id;
    upload_state();
  }

  // Validate every public Tensor before a step or state transfer. Assignment
  // targets must not overlap. Other inputs are copied by ARRAY identity and
  // retain their explicit host-snapshot semantics even if host storage aliases.
  std::vector<std::span<float>> host_storage() const {
    lease.state->check_resident();
    const auto &values = executor->plan().values;
    std::vector<std::span<float>> spans(values.size());
    for (ValueId id = 0; id < values.size(); ++id)
      if (values[id].input)
        spans[id] = storage(*values[id].input, values[id].shape);
    for (size_t index = 0; index < state_bindings.size(); ++index) {
      const auto &binding = state_bindings[index];
      const auto target = storage(*binding.target, binding.shape);
      for (size_t other = 0; other < index; ++other)
        if (overlaps(target, spans[state_bindings[other].value]))
          invalid("optimizer assignment targets overlap");
    }
    return spans;
  }

  void require_initialized() const {
    lease.state->check_resident();
    if (!initialized)
      throw std::logic_error(
          "resident training: retry upload_state() before execution/readback");
  }

  void upload_state() {
    const auto spans = host_storage();
    lease.state->restore_host_checkpoint();
    initialized = false;
    std::vector<program_detail::ProgramUpload> uploads;
    uploads.reserve(state_bindings.size());
    for (const auto &binding : state_bindings)
      uploads.push_back({binding.value, spans[binding.value]});
    executor->upload_inputs(uploads);
    initialized = true;
  }

  void download_state() {
    require_initialized();
    const auto spans = host_storage();
    std::vector<std::vector<float>> downloaded;
    downloaded.reserve(state_bindings.size());
    for (const auto &binding : state_bindings) {
      downloaded.emplace_back(spans[binding.value].size());
      executor->download(binding.value, downloaded.back());
    }
    // No operation below can fail: publish all arrays and matching scalar
    // metadata only after every backend readback has succeeded.
    for (size_t index = 0; index < state_bindings.size(); ++index)
      std::copy(downloaded[index].begin(), downloaded[index].end(),
                spans[state_bindings[index].value].begin());
    lease.state->mark_host_current();
  }

  float run() {
    source_capture::Profile profile(source_capture::Kind::Resident, first_id, last_id);
    require_initialized();
    const auto spans = host_storage();
    viz::Scope scope("resident train step");
    lease.state->prepare_resident();
    try {
      for (const auto &array : recipe.resampled)
        array->resample(array->values());
      const auto &plan = executor->plan();
      std::vector<program_detail::ProgramUpload> uploads;
      for (ValueId id = 0; id < plan.values.size(); ++id)
        if (plan.values[id].input && !state_values.contains(id))
          uploads.push_back({id, spans[id]});
      executor->upload_inputs(uploads, true);
      executor->run();
      float loss = 0;
      executor->download(plan.results.front(), std::span<float>(&loss, 1));
      executor->commit();
      lease.state->commit();
      return loss;
    } catch (...) {
      lease.state->rollback();
      throw;
    }
  }
};

ResidentTrainStep::ResidentTrainStep(std::unique_ptr<Impl> value)
    : impl(std::move(value)) {}
ResidentTrainStep::~ResidentTrainStep() noexcept = default;
ResidentTrainStep::ResidentTrainStep(ResidentTrainStep &&) noexcept = default;
ResidentTrainStep &ResidentTrainStep::operator=(ResidentTrainStep &&) noexcept =
    default;

ResidentTrainStep::Impl &ResidentTrainStep::checked() {
  if (!impl)
    throw std::logic_error("resident training: session was moved from");
  return *impl;
}
const ResidentTrainStep::Impl &ResidentTrainStep::checked() const {
  if (!impl)
    throw std::logic_error("resident training: session was moved from");
  return *impl;
}
float ResidentTrainStep::operator()() { return checked().run(); }
void ResidentTrainStep::upload_state() { checked().upload_state(); }
void ResidentTrainStep::download_state() { checked().download_state(); }
Device ResidentTrainStep::device() const { return checked().selected_device; }
const ResidentProgramInfo &ResidentTrainStep::info() const {
  return checked().summary;
}
const CudaTimings &ResidentTrainStep::cuda_timings() const {
  return checked().executor->cuda_timings();
}
const CudaGraphInfo &ResidentTrainStep::cuda_graphs() const {
  return checked().executor->cuda_graphs();
}

ResidentTrainStep compile_resident(Optimizer &optimizer, const TensorPtr &loss,
                                   const CompileOptions &options, std::source_location where) {
  source_capture::Site site(where);
  const auto generate = program_detail::generate_options(options);
  auto recipe = detail::prepare_recipe(optimizer, loss, false);
  if (!recipe.owns_optimizer_state)
    invalid("only exact SGD, Adam and AdamW optimizers own resident-compatible state");
  viz::Scope scope("resident optimizer compile");
  auto impl = std::make_unique<ResidentTrainStep::Impl>(std::move(recipe), options, generate);
  detail::recipe_compiled(impl->recipe);
  return ResidentTrainStep(std::move(impl));
}
} // namespace nn
