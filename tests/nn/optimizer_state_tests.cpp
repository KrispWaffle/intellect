#include "intellect.hpp"
#include "support/check.hpp"
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <string>
#include <type_traits>
#include <unordered_set>
#ifdef __linux__
#include <unistd.h>
#endif

namespace fs = std::filesystem;
using nn::TensorPtr;

static_assert(!std::is_copy_constructible_v<nn::TrainStep>);
static_assert(std::is_nothrow_move_constructible_v<nn::TrainStep> &&
              std::is_nothrow_move_assignable_v<nn::TrainStep>);

namespace {
CompileOptions options;

std::vector<float> values(const TensorPtr &tensor) {
  const auto span = tensor->values();
  return {span.begin(), span.end()};
}

void equal_bits(const std::vector<float> &a, const std::vector<float> &b,
                const std::string &what) {
  check(a.size() == b.size(), what + " size");
  for (size_t i = 0; i < a.size(); ++i)
    check((std::isnan(a[i]) && std::isnan(b[i])) ||
              std::bit_cast<uint32_t>(a[i]) == std::bit_cast<uint32_t>(b[i]),
          what + " element " + std::to_string(i));
}

TensorPtr objective(const TensorPtr &p) { return sum(p * p); }

bool contains(const TensorPtr &root, const TensorPtr &needle) {
  std::vector<TensorPtr> pending{root};
  std::unordered_set<const Tensor *> seen;
  while (!pending.empty()) {
    auto node = std::move(pending.back());
    pending.pop_back();
    if (node == needle) return true;
    if (!seen.insert(node.get()).second) continue;
    pending.insert(pending.end(), node->src.begin(), node->src.end());
  }
  return false;
}

void retained_builtins() {
  auto p = tensor({2}, {1, -2});
  auto sgd = [&] {
    nn::SGD owner({p}, 0.125f);
    return owner.compile(objective(p), options);
  }();
  equal_bits({sgd()}, {5}, "SGD survives stack optimizer destruction");
  equal_bits(values(p), {0.75f, -1.5f}, "retained SGD updates parameters");
  auto moved = std::move(sgd);
  rejects_exactly<std::logic_error>([&] { sgd(); }, "moved-from step", "Optimizer:");
  equal_bits({moved()}, {2.8125f}, "moved retained step runs");

  auto q = tensor({2}, {0.5f, -1.25f});
  auto reference = tensor({2}, {0.5f, -1.25f});
  nn::Adam reference_owner({reference}, 0.05f);
  auto reference_step = reference_owner.compile(objective(reference), options);
  auto adam = [&] {
    nn::Adam owner({q}, 0.05f);
    return owner.compile(objective(q), options);
  }();
  for (int i = 0; i < 3; ++i) {
    equal_bits({adam()}, {reference_step()}, "retained Adam loss");
    equal_bits(values(q), values(reference), "retained Adam state");
  }
  moved = std::move(adam);
  rejects_exactly<std::logic_error>([&] { adam(); }, "move-assigned source", "Optimizer:");
  equal_bits({moved()}, {reference_step()}, "move assignment retains Adam state");
  equal_bits(values(q), values(reference), "move assignment updates correct targets");
}

void shared_recipes_and_steps() {
  auto p = tensor({2}, {0.5f, -1.25f}), q = tensor({2}, {0.5f, -1.25f});
  nn::Adam owner({p}, 0.05f), reference({q}, 0.05f);
  auto loss = objective(p);
  auto symbolic = nn::detail::prepare_recipe(owner, loss, false);
  auto materialized = nn::detail::prepare_recipe(owner, loss, true);
  check(symbolic.owns_optimizer_state && symbolic.state == materialized.state,
        "recipes share authoritative built-in state");
  check(symbolic.loss == loss && symbolic.parameters == std::vector<TensorPtr>{p},
        "recipe retains loss and parameters");
  check(symbolic.gradients.size() == 1 && symbolic.materialized.empty() &&
        materialized.materialized.size() == 1, "gradient modes");
  check(symbolic.updates.size() == 3 && symbolic.updates[2].target == p &&
        symbolic.step_inputs.size() == 3, "Adam recipe contains moments, parameter, corrections and rate");
  check(contains(symbolic.updates[0].value, symbolic.gradients[0]),
        "symbolic update shares gradient node");
  check(contains(materialized.updates[0].value, materialized.materialized[0].target) &&
        !contains(materialized.updates[0].value, materialized.gradients[0]),
        "legacy update consumes materialized gradient");
  auto first = owner.compile(loss, options), second = owner.compile(loss, options);
  auto expected = reference.compile(objective(q), options);
  for (int i = 0; i < 4; ++i) {
    equal_bits({i % 2 ? second() : first()}, {expected()}, "alternating compiled Adam losses");
    equal_bits(values(p), values(q), "alternating compiled Adam state");
    check(owner.steps() == i + 1, "compiled steps share Adam counter");
  }
  auto recompiled = owner.compile(loss, options);
  equal_bits({recompiled()}, {expected()}, "recompile continues optimizer history");
  equal_bits(values(p), values(q), "recompile preserves moments");
  check(owner.steps() == 5, "recompile does not reset counter");
}

// Every array is checked before prepare(), so a changed correction or
// parameter is rejected before the corrections advance or any kernel runs.
// Changing an array cannot reach a failure between update kernels, so this
// checks the rejection, not the rollback after one.
void transactional_failure(const CompileOptions &selected) {
  auto p = tensor({2}, {0.5f, -1.25f}), q = tensor({2}, {0.5f, -1.25f});
  nn::Adam owner({p}, 0.05f), reference({q}, 0.05f);
  auto recipe = nn::detail::prepare_recipe(owner, objective(p), false);
  auto step = owner.compile(objective(p), selected);
  auto expected = reference.compile(objective(q), selected);
  equal_bits({step()}, {expected()}, "transaction fixture first step");
  std::vector<std::vector<float>> targets;
  for (const auto &update : recipe.updates) targets.push_back(values(update.target));
  const auto correction1 = values(recipe.step_inputs[0]);
  const auto correction2 = values(recipe.step_inputs[1]);

  // Only the parameter update reads the first correction.
  recipe.step_inputs[0]->shape = {1};
  recipe.step_inputs[0]->strides = {1};
  rejects_exactly<std::invalid_argument>([&] { step(); }, "changed Adam correction", "Optimizer:");
  recipe.step_inputs[0]->shape.clear();
  recipe.step_inputs[0]->strides.clear();
  check(owner.steps() == 1, "a rejected step does not advance the Adam counter");
  equal_bits(values(recipe.step_inputs[0]), correction1, "first correction unchanged");
  equal_bits(values(recipe.step_inputs[1]), correction2, "second correction unchanged");
  for (size_t i = 0; i < targets.size(); ++i)
    equal_bits(values(recipe.updates[i].target), targets[i], "a rejected step writes no target");
  equal_bits({step()}, {expected()}, "Adam continues after a rejected step");
  equal_bits(values(p), values(q), "the retry uses the unchanged Adam history");

  p->shape = {1, 2}; p->strides = {2, 1};
  rejects_exactly<std::invalid_argument>([&] { step(); }, "changed target metadata", "Optimizer:");
  p->shape = {2}; p->strides = {1};
  check(owner.steps() == 2, "target rejection does not advance counter");
  equal_bits(values(p), values(q), "target rejection does not write parameters");
  rejects_exactly<std::invalid_argument>([&] { owner.compile(p * p, selected); },
                                        "compile rejects a nonscalar loss", "gradients:");
  check(owner.steps() == 2, "failed compile preserves optimizer history");
}

void empty_target_storage() {
  auto p = zeros({0});
  nn::SGD owner({p});
  auto step = owner.compile(objective(p), options);
  struct Restore {
    Tensor &tensor;
    float *allocation;
    ~Restore() { tensor.data = allocation; }
  } restore{*p, std::get<float *>(p->data)};
  p->data = static_cast<float *>(nullptr);
  equal_bits({step()}, {0}, "zero-size targets do not require a storage pointer");
}

// Resident memory now, in bytes, or -1 without /proc/self/statm.
long long resident_bytes() {
#ifdef __linux__
  std::ifstream statm("/proc/self/statm");
  long long pages = 0, resident = 0;
  if (statm >> pages >> resident)
    return resident * sysconf(_SC_PAGESIZE);
#endif
  return -1;
}

// A CPU/C step reads its inputs in place, so gathering two rows of a large
// table must not copy the table.
void inputs_read_in_place() {
  if (resident_bytes() < 0) {
    std::cout << "in-place input check skipped (no /proc/self/statm)\n";
    return;
  }
  const int rows = 1 << 23;
  const long long table_bytes = 16LL * rows;
  auto table = zeros({rows, 4});
  std::fill(table->values().begin(), table->values().end(), 0.5f);
  auto w = tensor({4}, {1, 2, 3, 4});
  nn::SGD owner({w}, 0.125f);
  const long long before = resident_bytes();
  auto step = owner.compile(sum(gather(table, tensor({2}, {3, rows - 1.0f})) * w), options);
  equal_bits({step()}, {10}, "the step reads the gathered rows");
  equal_bits(values(w), {0.875f, 1.875f, 2.875f, 3.875f}, "and updates from them");
  const long long grown = resident_bytes() - before;
  check(grown < table_bytes / 4, "a step over a " + std::to_string(table_bytes >> 20) +
                                     " MiB input grew resident memory by " + std::to_string(grown >> 20) + " MiB");
}

class HookedSGD : public nn::SGD {
public:
  HookedSGD(std::vector<TensorPtr> parameters, std::function<void()> hook)
      : SGD(std::move(parameters), 0.125f), hook(std::move(hook)) {}
protected:
  void before_update() override { hook(); }
private:
  std::function<void()> hook;
};

class HookedAdam : public nn::Adam {
public:
  HookedAdam(std::vector<TensorPtr> parameters, int &calls)
      : Adam(std::move(parameters), 0.05f), calls(calls) {}
protected:
  void before_update() override { ++calls; Adam::before_update(); }
private:
  int &calls;
};

void legacy_hooks() {
  auto p = tensor({1}, {1});
  int calls = 0;
  auto owner = std::make_unique<HookedSGD>(std::vector<TensorPtr>{p}, [&] { ++calls; });
  auto recipe = nn::detail::prepare_recipe(*owner, objective(p), false);
  check(!recipe.owns_optimizer_state, "custom built-in subclass uses guarded legacy hook");
  rejects_exactly<std::logic_error>([&] { recipe.state->acquire_resident(); },
                                   "legacy subclass cannot acquire residency", "Optimizer:");
  auto step = owner->compile(objective(p), options);
  step();
  check(calls == 1, "SGD subclass hook still executes");
  equal_bits(values(p), {0.75f}, "SGD subclass update");
  owner->lr = 0.25f;
  step();
  equal_bits(values(p), {0.375f}, "SGD override without base hook refreshes rate");
  owner.reset();
  rejects_exactly<std::logic_error>([&] { step(); }, "expired custom optimizer", "Optimizer:");
  equal_bits(values(p), {0.375f}, "expired owner rejected before work");
  check(calls == 2, "expired owner hook is not called");

  auto scheduled_p = tensor({1}, {1});
  HookedSGD scheduled({scheduled_p}, [&] { scheduled.lr = 0.25f; });
  auto scheduled_step = scheduled.compile(objective(scheduled_p), options);
  scheduled_step();
  equal_bits(values(scheduled_p), {0.5f}, "SGD hook changes rate for the current step");

  auto a = tensor({1}, {1}), b = tensor({1}, {2});
  bool invalidate = true;
  HookedSGD invalidating({a, b}, [&] { if (invalidate) { b->shape = {}; b->strides = {}; } });
  auto invalid_step = invalidating.compile(objective(a) + objective(b), options);
  rejects_exactly<std::invalid_argument>([&] { invalid_step(); },
                                        "hook invalidates a later target", "Optimizer:");
  b->shape = {1}; b->strides = {1}; invalidate = false;
  equal_bits(values(a), {1}, "all target validation precedes first commit");
  equal_bits(values(b), {2}, "later target unchanged on rejection");
  invalid_step();
  equal_bits(values(a), {0.75f}, "legacy retry first target");
  equal_bits(values(b), {1.5f}, "legacy retry second target");

  auto q = tensor({1}, {1});
  int adam_calls = 0;
  HookedAdam derived_adam({q}, adam_calls);
  auto adam_step = derived_adam.compile(objective(q), options);
  adam_step();
  check(adam_calls == 1 && derived_adam.steps() == 1,
        "Adam subclass hook and explicit base hook retain their behavior");
  derived_adam.lr = 0.0f;
  const auto previous = values(q);
  adam_step();
  equal_bits(values(q), previous, "Adam subclass refreshes rate");
  check(adam_calls == 2 && derived_adam.steps() == 2,
        "zero rate still advances legacy Adam history");

  struct DerivedRMSprop : nn::RMSprop {
    using RMSprop::RMSprop;
  };
  auto r = tensor({1}, {1});
  DerivedRMSprop derived_rmsprop(std::vector<TensorPtr>{r});
  auto rmsprop_step = derived_rmsprop.compile(objective(r), options);
  rmsprop_step();
  rmsprop_step();
  equal_bits(values(derived_rmsprop.state_dict().at("state.0.step")), {2},
             "an RMSprop subclass counts its updates");
}

// Adam's before_update() advances the step count and both corrections, so a
// step rejected for a changed input must not have run it.
void rejected_input_runs_no_hook(const CompileOptions &selected) {
  auto p = tensor({2}, {0.5f, -1.25f}), x = tensor({2}, {1, 2});
  auto q = tensor({2}, {0.5f, -1.25f}), y = tensor({2}, {1, 2});
  int calls = 0, reference_calls = 0;
  HookedAdam owner({p}, calls), reference({q}, reference_calls);
  auto step = owner.compile(sum(p * p * x), selected);
  auto expected = reference.compile(sum(q * q * y), selected);
  equal_bits({step()}, {expected()}, "hooked Adam first step");
  x->shape = {1, 2};
  x->strides = {2, 1};
  rejects_exactly<std::invalid_argument>([&] { step(); }, "changed input shape", "Optimizer:");
  x->shape = {2};
  x->strides = {1};
  check(calls == 1 && owner.steps() == 1, "a rejected input runs no hook and keeps the step count");
  equal_bits({step()}, {expected()}, "retry after a rejected input");
  equal_bits(values(p), values(q), "the retry uses the corrections of step 2");
}

// A refused nested call must not roll back the outer update, or a second
// nested call would run a whole step inside it.
void reentrant_hook() {
  auto p = tensor({1}, {1});
  nn::TrainStep *self = nullptr;
  bool nested = false;
  int refused = 0;
  HookedSGD owner({p}, [&] {
    if (nested) return;
    nested = true;
    for (int i = 0; i < 2; ++i)
      try { (*self)(); } catch (const std::logic_error &) { ++refused; }
    nested = false;
  });
  auto step = owner.compile(objective(p), options);
  self = &step;
  equal_bits({step()}, {1}, "the outer call returns the loss before its update");
  check(refused == 2, "every nested call is refused while the outer update is pending");
  equal_bits(values(p), {0.75f}, "only the outer update is applied");
}

// Device work is exercised by the resident tests. These checks isolate shared
// metadata ownership and the checkpoint protocol used by both executors.
void resident_checkpoint_protocol() {
  auto p = tensor({1}, {1});
  nn::Adam owner({p});
  auto recipe = nn::detail::prepare_recipe(owner, objective(p), false);
  auto host = owner.compile(objective(p), options);
  auto &state = *recipe.state;
  const auto initial1 = values(recipe.step_inputs[0]);
  const auto initial2 = values(recipe.step_inputs[1]);
  state.acquire_resident();
  rejects_exactly<std::logic_error>([&] { state.acquire_resident(); }, "exclusive lease", "Optimizer:");
  rejects_exactly<std::logic_error>([&] { host(); }, "host step during lease", "Optimizer:");
  equal_bits(values(p), {1}, "lease rejection precedes host writes");
  state.prepare_resident();
  check(owner.steps() == 0, "resident prepare does not commit counter");
  state.rollback();
  equal_bits(values(recipe.step_inputs[0]), initial1, "resident prepare rollback");
  state.prepare_resident(); state.commit();
  check(owner.steps() == 1 && !state.host_current(), "resident commit marks host checkpoint older");
  state.release_resident();
  check(owner.steps() == 0 && state.host_current(), "release discards unexported metadata");
  equal_bits(values(recipe.step_inputs[0]), initial1, "release restores first correction");
  equal_bits(values(recipe.step_inputs[1]), initial2, "release restores second correction");

  state.acquire_resident();
  state.prepare_resident(); state.commit();
  state.mark_host_current();
  const auto exported1 = values(recipe.step_inputs[0]);
  owner.lr = 0.25f;
  state.prepare_resident(); state.commit();
  check(owner.steps() == 2, "resident advances after checkpoint");
  equal_bits(values(recipe.step_inputs[2]), {0.25f}, "resident preparation refreshes learning rate");
  state.restore_host_checkpoint();
  check(owner.steps() == 1 && state.host_current(), "upload restores last host checkpoint metadata");
  equal_bits(values(recipe.step_inputs[0]), exported1, "upload restores checkpoint correction");
  equal_bits(values(recipe.step_inputs[2]), {0.25f}, "checkpoint restore keeps current learning rate");
  owner.lr = 0.125f;
  state.prepare_resident();
  equal_bits(values(recipe.step_inputs[2]), {0.125f}, "next preparation uses public learning rate");
  rejects_exactly<std::logic_error>([&] { state.restore_host_checkpoint(); },
                                   "checkpoint restore during update", "Optimizer:");
  state.release_resident();
  check(owner.steps() == 1, "release rolls back pending update");
  state.check();
  rejects_exactly<std::logic_error>([&] { state.prepare_resident(); }, "resident preparation without lease", "Optimizer:");
}
} // namespace

int main(int argc, char **argv) {
  try {
    fs::path root;
    std::string compiler, clang;
    for (int i = 1; i < argc; ++i) {
      std::string arg = argv[i];
      if (i + 1 < argc && arg == "--work-root") root = argv[++i];
      else if (i + 1 < argc && arg == "--cc") compiler = argv[++i];
      else if (i + 1 < argc && arg == "--clang") clang = argv[++i];
      else throw std::invalid_argument("unknown/incomplete argument: " + arg);
    }
    check(!root.empty() && !compiler.empty(), "required test arguments");
    root = fs::absolute(root);
    fs::create_directories(root);
    check(fs::is_empty(root), "test work root starts empty");
    options = CompileOptions{Device::cpu()};
    options.native.compiler = compiler;
    options.native.work_root = root;
    retained_builtins();
    shared_recipes_and_steps();
    transactional_failure(options);
    empty_target_storage();
    inputs_read_in_place();
    legacy_hooks();
    rejected_input_runs_no_hook(options);
    reentrant_hook();
    resident_checkpoint_protocol();
    // LLVM host steps run a kernel per output instead of one program.
    if (!clang.empty()) {
      CompileOptions llvm = options;
      llvm.backend = Backend::LLVM;
      llvm.native.compiler = clang;
      transactional_failure(llvm);
      rejected_input_runs_no_hook(llvm);
    } else {
      std::cout << "LLVM kernel-path checks skipped (no --clang)\n";
    }
    check(fs::is_empty(root), "optimizer kernels clean up artifacts");
    fs::remove(root);
    std::cout << "Optimizer state: " << checks << " checks passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Optimizer state failure after " << checks << " checks: " << e.what() << '\n';
    return 1;
  }
}
