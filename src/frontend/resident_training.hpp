#ifndef INTELLECT_RESIDENT_TRAINING_HPP
#define INTELLECT_RESIDENT_TRAINING_HPP

#include "frontend/nn.hpp"
#include <cstddef>
#include <memory>
#include <source_location>

namespace nn {
struct ResidentProgramInfo {
  size_t stages = 0;
  size_t values = 0;
  // The loss and one new value per state tensor.
  size_t outputs = 0;
  size_t state_tensors = 0;
  size_t state_bytes = 0;
};

// A resident jit() of the step (FunctionOptions::resident) whose state is the
// optimizer's targets, plus the optimizer metadata that must match that state.
// Calls are not concurrent. Supports exact SGD/Adam/AdamW/RMSprop instances with C
// or CUDA.
// Baseline is the default schedule; Default and Fast are explicit choices.
// Existing Tensor::values() continues to expose host data.
//
// Construction uploads the host checkpoint. Each call reads fresh batch inputs
// and returns the pre-update loss, then commits every parameter/state update
// together. Host parameters remain unchanged until download_state(). A live
// session excludes other host/resident steps using the same optimizer state.
// Inputs are identified by exact Tensor identity; a distinct input sharing a
// parameter's host address still reads its host snapshot. Assignment targets
// may not overlap one another.
//
// download_state() checkpoints all parameters, optimizer arrays and step count.
// upload_state() discards unexported updates and uploads the current host arrays
// using the last checkpoint's step count. A failed upload must be retried before
// execution. Destruction does no readback: unexported updates are discarded and
// optimizer metadata is restored to the last host checkpoint. The optimizer
// object itself need not outlive this session.
class ResidentTrainStep {
public:
  ~ResidentTrainStep() noexcept;
  ResidentTrainStep(ResidentTrainStep &&) noexcept;
  ResidentTrainStep &operator=(ResidentTrainStep &&) noexcept;
  ResidentTrainStep(const ResidentTrainStep &) = delete;
  ResidentTrainStep &operator=(const ResidentTrainStep &) = delete;

  float operator()();
  void upload_state();
  void download_state();
  Device device() const;
  const ResidentProgramInfo &info() const;
  // CUDA only; throws for CPU sessions. References remain owned by the session.
  const CudaTimings &cuda_timings() const;
  const CudaGraphInfo &cuda_graphs() const;

private:
  friend ResidentTrainStep compile_resident(Optimizer &, const TensorPtr &,
                                            const CompileOptions &, std::source_location);
  struct Impl;
  std::unique_ptr<Impl> impl;
  explicit ResidentTrainStep(std::unique_ptr<Impl>);
  Impl &checked();
  const Impl &checked() const;
};

ResidentTrainStep compile_resident(
    Optimizer &, const TensorPtr &loss,
    const CompileOptions &options = Device::cpu(),
    std::source_location where = std::source_location::current());
} // namespace nn

#endif
