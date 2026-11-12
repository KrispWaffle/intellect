#include "backends/cuda/tune_cache.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace cuda_detail {
namespace {
constexpr size_t entry_limit = 64;
constexpr size_t byte_limit = 1024 * 1024;
constexpr size_t key_limit = 64 * 1024;
uint64_t key_hash(const CudaSemanticKey &key) {
  uint64_t h = UINT64_C(14695981039346656037);
  for (uint8_t c : key.bytes) { h ^= c; h *= UINT64_C(1099511628211); }
  return h;
}
bool valid_decision(const CudaTuneDecision &d) {
  const auto &s = d.eligible_schedule;
  bool scalar = d.candidate == CudaTuneCandidate::Scalar;
  if (!scalar && d.candidate != CudaTuneCandidate::Tile16) return false;
  return d.numerical_version == cuda_key_numerical_version &&
      std::isfinite(d.scalar_ms) && d.scalar_ms >= 0 &&
      std::isfinite(d.tile16_ms) && d.tile16_ms >= 0 &&
      s.kind == (scalar ? ScheduleKind::Scalar : ScheduleKind::CudaMatmul) &&
      s.tile_m == (scalar ? 0 : 16) && s.tile_n == (scalar ? 0 : 16) &&
      s.tile_k == (scalar ? 0 : 16) && !s.output_block && !s.reduction_chunk &&
      s.transforms.empty();
}
}
struct CudaTuneLease::Impl {
  CudaTuneCache::Impl *owner;
  size_t slot;
  uint64_t token;
  static void dispose(std::unique_ptr<Impl> &) noexcept;
};
struct CudaTuneCache::Impl {
  struct Entry {
    std::unique_ptr<uint8_t[]> key;
    size_t size = 0;
    uint64_t hash = 0, stamp = 0;
    CudaTuneDecision decision{};
  };
  struct Reservation {
    std::unique_ptr<uint8_t[]> key;
    size_t size = 0;
    uint64_t hash = 0, token = 0;
    CudaDeviceIdentity device{};
  };
  std::mutex mutex;
  std::array<Entry, entry_limit> entries;
  std::array<Reservation, entry_limit> reservations;
  uint64_t clock = 0, next_token = 0;
  bool constant_hash = false;

  // Fixed arrays include all slots and bookkeeping. Keys own exact-size arrays;
  // each active reservation also charges its separate lease Impl allocation.
  size_t bytes() const {
    size_t n = sizeof(CudaTuneCache) + sizeof(Impl);
    for (const auto &e : entries) n += e.size;
    for (const auto &r : reservations)
      if (r.key) n += r.size + sizeof(CudaTuneLease::Impl);
    return n;
  }
  uint64_t hash(const CudaSemanticKey &k) const {
    return constant_hash ? 0 : key_hash(k);
  }
  template<class T> static bool equal(const T &e, const CudaSemanticKey &k,
                                     uint64_t h) {
    return e.key && e.hash == h && e.size == k.bytes.size() &&
           std::equal(k.bytes.begin(), k.bytes.end(), e.key.get());
  }
  uint64_t tick() {
    if (clock == std::numeric_limits<uint64_t>::max()) {
      std::array<Entry *, entry_limit> sorted{};
      size_t n = 0;
      for (auto &e : entries) if (e.key) sorted[n++] = &e;
      std::sort(sorted.begin(), sorted.begin() + n,
                [](auto *a, auto *b) { return a->stamp < b->stamp; });
      for (size_t j = 0; j < n; ++j) sorted[j]->stamp = j + 1;
      clock = n;
    }
    return ++clock;
  }
  bool evict_one() {
    Entry *oldest = nullptr;
    for (auto &e : entries)
      if (e.key && (!oldest || e.stamp < oldest->stamp)) oldest = &e;
    if (!oldest) return false;
    *oldest = Entry{};
    return true;
  }
};
void CudaTuneLease::Impl::dispose(std::unique_ptr<Impl> &lease) noexcept {
  if (!lease) return;
  auto *owner = lease->owner;
  std::lock_guard lock(owner->mutex);
  auto &r = owner->reservations[lease->slot];
  if (r.key && r.token == lease->token) r = CudaTuneCache::Impl::Reservation{};
  // Delete before unlocking so another reservation cannot spend its charge.
  lease.reset();
}
CudaTuneLease::CudaTuneLease(std::unique_ptr<Impl> p) : impl(std::move(p)) {}
CudaTuneLease::~CudaTuneLease() noexcept { Impl::dispose(impl); }
CudaTuneLease::CudaTuneLease(CudaTuneLease &&) noexcept = default;
CudaTuneLease &CudaTuneLease::operator=(CudaTuneLease &&other) noexcept {
  if (this != &other) {
    Impl::dispose(impl);
    impl = std::move(other.impl);
  }
  return *this;
}
CudaTuneCache::CudaTuneCache() : impl(std::make_unique<Impl>()) {}
#ifdef INTELLECT_CUDA_TEST_HOOKS
CudaTuneCache::CudaTuneCache(bool constant_hash) : CudaTuneCache() {
  impl->constant_hash = constant_hash;
}
#endif
CudaTuneCache::~CudaTuneCache() = default;
std::optional<CudaTuneDecision> CudaTuneCache::find(const CudaSemanticKey &k) {
  if (k.bytes.empty() || k.bytes.size() > key_limit) return std::nullopt;
  auto h = impl->hash(k);
  std::lock_guard lock(impl->mutex);
  for (auto &e : impl->entries) if (Impl::equal(e,k,h)) {
    e.stamp = impl->tick(); return e.decision;
  }
  return std::nullopt;
}
void CudaTuneCache::erase(const CudaSemanticKey &k) {
  if (k.bytes.empty() || k.bytes.size() > key_limit) return;
  auto h = impl->hash(k);
  std::lock_guard lock(impl->mutex);
  for (auto &e : impl->entries) if (Impl::equal(e,k,h)) {
    e = Impl::Entry{}; return;
  }
}
std::optional<CudaTuneLease> CudaTuneCache::try_begin(
    const CudaSemanticKey &k, const CudaDeviceIdentity &device) {
  if (k.bytes.empty() || k.bytes.size() > key_limit) return std::nullopt;
  auto h = impl->hash(k);
  std::lock_guard lock(impl->mutex);
  for (const auto &e : impl->entries)
    if (Impl::equal(e,k,h)) return std::nullopt;
  size_t free = entry_limit;
  for (size_t n = 0; n < entry_limit; ++n) {
    const auto &r = impl->reservations[n];
    if (!r.key) free = n;
    else if (r.device == device || Impl::equal(r,k,h)) return std::nullopt;
  }
  if (free == entry_limit) return std::nullopt;
  size_t cost = k.bytes.size() + sizeof(CudaTuneLease::Impl);
  while (cost > byte_limit - impl->bytes())
    if (!impl->evict_one()) return std::nullopt;
  if (impl->next_token == std::numeric_limits<uint64_t>::max())
    throw std::overflow_error("cuda tune cache reservation token exhausted");
  auto key = std::make_unique<uint8_t[]>(k.bytes.size());
  std::copy(k.bytes.begin(), k.bytes.end(), key.get());
  auto lease = std::make_unique<CudaTuneLease::Impl>();
  lease->owner = impl.get(); lease->slot = free; lease->token = ++impl->next_token;
  auto &r = impl->reservations[free];
  r.key = std::move(key); r.size = k.bytes.size(); r.hash = h;
  r.token = lease->token; r.device = device;
  return CudaTuneLease(std::move(lease));
}
void CudaTuneCache::publish(CudaTuneLease &lease, const CudaTuneDecision &d) {
  if (!lease.impl || lease.impl->owner != impl.get())
    throw std::invalid_argument("cuda tune cache inactive or wrong-cache lease");
  if (!valid_decision(d)) {
    CudaTuneLease::Impl::dispose(lease.impl);
    throw std::invalid_argument("cuda tune cache invalid decision");
  }
  {
    std::lock_guard lock(impl->mutex);
    auto &r = impl->reservations[lease.impl->slot];
    if (!r.key || r.token != lease.impl->token)
      throw std::invalid_argument("cuda tune cache inactive reservation");
    Impl::Entry *free = nullptr;
    for (auto &e : impl->entries) if (!e.key) { free = &e; break; }
    if (!free) {
      impl->evict_one();
      for (auto &e : impl->entries) if (!e.key) { free = &e; break; }
    }
    free->key = std::move(r.key); free->size = r.size; free->hash = r.hash;
    free->stamp = impl->tick(); free->decision = d;
    r = Impl::Reservation{};
    lease.impl.reset();
  }
}
CudaTuneCache &cuda_tune_cache() {
  static CudaTuneCache cache;
  return cache;
}
}
