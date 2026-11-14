#include "frontend/resident_training.hpp"
#include "runtime/program.hpp"
#include "cli/source_capture.hpp"
#include "viz/trace.hpp"
#include "viz/viz.hpp"
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>

namespace nn {
namespace {
[[noreturn]] void invalid(const std::string &message) {
  throw std::invalid_argument("resident training: " + message);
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

// A resident jit() of the step, plus the optimizer metadata that must match
// the state it holds.
struct ResidentTrainStep::Impl {
  detail::TrainingRecipe recipe;
  ResidentLease lease;
  CompiledFunction function;
  TensorPtr loss = zeros({});
  Device selected_device;
  ResidentProgramInfo summary;
  std::uint64_t first_id = 0, last_id = 0;
  // The viz metric the loss is recorded under, named at the first traced call.
  std::string loss_series;

  Impl(detail::TrainingRecipe prepared, const CompileOptions &options)
      : recipe(std::move(prepared)), lease(recipe.state),
        function(detail::step_function(recipe, options, true)),
        selected_device(options.device.value_or(Device::cpu())) {
    for (const auto &update : recipe.updates) {
      const size_t bytes =
          static_cast<size_t>(checked_numel(update.target->shape)) * sizeof(float);
      if (summary.state_bytes > std::numeric_limits<size_t>::max() - bytes)
        invalid("optimizer state byte count overflows");
      summary.state_bytes += bytes;
    }
    // Compiles and uploads the host checkpoint now, as the session's contract
    // promises, rather than on the first step.
    const auto before = source_capture::last_id;
    function.compile({});
    first_id = before + 1;
    last_id = source_capture::last_id;
    const auto &plan = *FunctionAccess::plan(function, {});
    summary.stages = plan.stages.size();
    summary.values = plan.values.size();
    summary.outputs = 1 + recipe.updates.size();
    summary.state_tensors = recipe.updates.size();
  }

  void upload_state() {
    lease.state->check_resident();
    function.upload_state();
    // Only after the upload: the metadata must describe the state it holds.
    lease.state->restore_host_checkpoint();
  }

  void download_state() {
    lease.state->check_resident();
    function.download_state();
    lease.state->mark_host_current();
  }

  float run() {
    source_capture::Profile profile(source_capture::Kind::Resident, first_id, last_id);
    viz::Scope scope("resident train step");
    lease.state->prepare_resident();
    try {
      for (const auto &array : recipe.resampled)
        array->resample(array->values());
      function.call_into({}, {loss});
      lease.state->commit();
      const float value = loss->values()[0];
      viz::loss(loss_series, value);
      return value;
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
  return *checked().function.cuda_timings({});
}
const CudaGraphInfo &ResidentTrainStep::cuda_graphs() const {
  return *checked().function.cuda_graphs({});
}

ResidentTrainStep compile_resident(Optimizer &optimizer, const TensorPtr &loss,
                                   const CompileOptions &options, std::source_location where) {
  source_capture::Site site(where);
  // Reject unusable options before building the gradient graph.
  program_detail::generate_options(options);
  if (options.device && options.device->kind() == Device::Kind::WebGPU)
    invalid("resident training needs C on the CPU or CUDA");
  auto recipe = detail::prepare_recipe(optimizer, loss, false);
  if (!recipe.owns_optimizer_state)
    invalid("only exact SGD, Adam, AdamW and RMSprop optimizers own resident-compatible state");
  viz::Scope scope("resident optimizer compile");
  auto impl = std::make_unique<ResidentTrainStep::Impl>(std::move(recipe), options);
  detail::recipe_compiled(impl->recipe);
  return ResidentTrainStep(std::move(impl));
}
} // namespace nn
