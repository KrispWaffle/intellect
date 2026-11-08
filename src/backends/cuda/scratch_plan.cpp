#include "backends/cuda/scratch_plan.hpp"
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace cuda_detail {
namespace {
[[noreturn]] void reject(const std::string &s) {
  throw std::invalid_argument("cuda scratch: " + s);
}
size_t add_bytes(size_t total, size_t bytes) {
  if (bytes > std::numeric_limits<size_t>::max() - total)
    reject("byte total overflows size_t");
  return total + bytes;
}
size_t check_bindings(std::span<const BufferBinding> bindings) {
  if (bindings.empty()) reject("empty bindings");
  int order = 0;
  size_t logical = 0;
  for (size_t i = 0; i < bindings.size(); ++i) {
    const auto &b = bindings[i];
    int role = b.role == BufferRole::Input ? 0 :
               b.role == BufferRole::Scratch ? 1 :
               b.role == BufferRole::Output ? 2 : -1;
    if (role < order || role < 0 || b.argument_index != i ||
        (role == 2) != (i + 1 == bindings.size()))
      reject("invalid binding order or argument index");
    order = role;
    auto count = static_cast<size_t>(checked_numel(b.shape));
    if (b.dtype != Dtype::FLOAT || count != b.numel ||
        count > std::numeric_limits<size_t>::max() / sizeof(float) ||
        b.byte_size != count * sizeof(float))
      reject("invalid binding dtype, shape or capacity");
    if (role != 0 && b.input)
      reject("non-input binding retains a Tensor");
    if (b.role == BufferRole::Scratch)
      logical = add_bytes(logical, b.byte_size);
  }
  return logical;
}
struct ScratchLifetime {
  size_t argument_index;
  size_t producer;
  size_t last_read;
  size_t byte_size;
};
std::vector<ScratchLifetime>
lifetimes(std::span<const BufferBinding> bindings,
          std::span<const ScratchAccess> accesses) {
  std::vector<bool> produced(bindings.size());
  std::vector<std::optional<size_t>> lifetime_index(bindings.size());
  std::vector<ScratchLifetime> result;
  for (size_t i = 0; i < accesses.size(); ++i) {
    const auto &access = accesses[i];
    auto d = access.destination_buffer;
    if (d >= bindings.size() || bindings[d].role == BufferRole::Input ||
        produced[d] || !access.output_numel ||
        access.output_numel != bindings[d].numel)
      reject("invalid producer or destination capacity");
    size_t last = 0;
    bool first = true;
    for (auto r : access.read_buffers) {
      if (r >= bindings.size() || (!first && r <= last) ||
          bindings[r].role == BufferRole::Output ||
          (bindings[r].role == BufferRole::Scratch && !produced[r]))
        reject("invalid read order or missing scratch producer");
      first = false;
      last = r;
      if (bindings[r].role == BufferRole::Scratch)
        result[*lifetime_index[r]].last_read = i;
    }
    produced[d] = true;
    if (bindings[d].role == BufferRole::Scratch) {
      lifetime_index[d] = result.size();
      result.push_back({d, i, i, bindings[d].byte_size});
    }
  }
  for (size_t i = 0; i < bindings.size(); ++i)
    if (bindings[i].role == BufferRole::Scratch && bindings[i].numel &&
        !produced[i])
      reject("nonempty scratch has no producer");
  return result;
}
} // namespace

ScratchAllocationPlan plan_scratch(std::span<const BufferBinding> bindings,
                                   ScratchAccesses accesses) {
  check_bindings(bindings);
  ScratchAllocationPlan plan;
  plan.binding_slots.resize(bindings.size());
  if (!accesses) {
    for (size_t i = 0; i < bindings.size(); ++i) {
      const auto &b = bindings[i];
      if (b.role == BufferRole::Scratch && b.byte_size) {
        plan.binding_slots[i] = plan.slot_bytes.size();
        plan.slot_bytes.push_back(b.byte_size);
      }
    }
  } else {
    std::vector<size_t> last_reads;
    for (const auto &life : lifetimes(bindings, *accesses)) {
      // Best fit: the smallest free slot that already holds the buffer, else
      // the largest free slot, which grows least. First fit grew every early
      // slot to the largest buffer it ever held.
      size_t slot = last_reads.size();
      for (size_t s = 0; s < last_reads.size(); ++s) {
        if (!(last_reads[s] < life.producer)) continue;
        const bool fits = plan.slot_bytes[s] >= life.byte_size;
        if (slot == last_reads.size()) { slot = s; continue; }
        const bool best_fits = plan.slot_bytes[slot] >= life.byte_size;
        if (fits ? !best_fits || plan.slot_bytes[s] < plan.slot_bytes[slot]
                 : !best_fits && plan.slot_bytes[s] > plan.slot_bytes[slot])
          slot = s;
      }
      if (slot == last_reads.size()) {
        last_reads.push_back(life.last_read);
        plan.slot_bytes.push_back(life.byte_size);
      } else {
        last_reads[slot] = life.last_read;
        plan.slot_bytes[slot] = std::max(plan.slot_bytes[slot], life.byte_size);
      }
      plan.binding_slots[life.argument_index] = slot;
    }
  }
  size_t total = 0;
  for (auto bytes : plan.slot_bytes) total = add_bytes(total, bytes);
  return plan;
}

void validate_scratch_plan(std::span<const BufferBinding> bindings,
                           ScratchAccesses accesses,
                           const ScratchAllocationPlan &plan) {
  check_bindings(bindings);
  if (plan.binding_slots.size() != bindings.size())
    reject("allocation mapping does not cover the bindings");
  size_t total = 0;
  for (auto bytes : plan.slot_bytes) {
    if (!bytes) reject("zero-capacity ownership slot");
    total = add_bytes(total, bytes);
  }
  std::vector<bool> used(plan.slot_bytes.size());
  for (size_t i = 0; i < bindings.size(); ++i) {
    const auto &b = bindings[i];
    const auto &slot = plan.binding_slots[i];
    if (b.role != BufferRole::Scratch || !b.byte_size) {
      if (slot) reject("non-scratch or empty binding owns a scratch slot");
      continue;
    }
    if (!slot || *slot >= plan.slot_bytes.size() ||
        plan.slot_bytes[*slot] < b.byte_size)
      reject("missing, invalid or undersized scratch slot");
    if (!accesses && used[*slot])
      reject("unverified scratch allocation must be distinct");
    used[*slot] = true;
  }
  for (bool slot : used)
    if (!slot) reject("unused ownership slot");
  if (accesses) {
    std::vector<std::vector<ScratchLifetime>> slots(plan.slot_bytes.size());
    for (const auto &life : lifetimes(bindings, *accesses))
      slots[*plan.binding_slots[life.argument_index]].push_back(life);
    for (auto &slot : slots) {
      std::sort(slot.begin(), slot.end(), [](const auto &a, const auto &b) {
        return a.producer < b.producer;
      });
      for (size_t i = 1; i < slot.size(); ++i)
        if (slot[i - 1].last_read >= slot[i].producer)
          reject("closed scratch lifetimes overlap");
    }
  }
}
} // namespace cuda_detail
