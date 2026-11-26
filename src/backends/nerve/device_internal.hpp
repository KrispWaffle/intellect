#ifndef NERVE_DEVICE_INTERNAL_HPP
#define NERVE_DEVICE_INTERNAL_HPP

#include "backends/nerve/device.hpp"
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace nvidia_abi::qmd { struct Format; }

namespace nerve_detail {
struct DriverParameters {
  std::uint32_t words;
  std::uint32_t block_dim_word, grid_dim_word;
  std::uint32_t windows_word;
  std::uint32_t stack_top_word;
};
struct Generation {
  const char *name;
  std::uint32_t compute, channel, copy, doorbell;
  std::uint32_t sm_version;
  const char *target;
  const nvidia_abi::qmd::Format *descriptor;
  DriverParameters parameters;
  bool verified;
};

class Ranges {
public:
  Ranges() = default;
  Ranges(std::uint64_t base, std::uint64_t bytes) { free[base] = bytes; }
  std::optional<std::uint64_t> take(std::uint64_t bytes, std::uint64_t alignment);
  void give(std::uint64_t at, std::uint64_t bytes);
  bool whole(std::uint64_t base, std::uint64_t bytes) const;

private:
  std::map<std::uint64_t, std::uint64_t> free;
};

struct Memory {
  std::uint32_t handle = 0;
  std::uint64_t address = 0, bytes = 0;
  std::uint8_t *host = nullptr;
  int map_fd = -1;
  bool pinned = false;
};
struct Control {
  std::uint8_t *host = nullptr;
  std::uint64_t address = 0, bytes = 0;
  size_t slab = 0;
};

struct Commands;

// What a submission runs: the kernel or program and its launches' stages, in
// launch order. Each queued submission keeps one, so a GPU error met by a
// later wait can name what faulted whatever was freed since.
struct Work {
  struct Stage {
    std::string name;
    // Where its code is in GPU memory, to place the instruction that raised a warp error.
    std::uint64_t code = 0, code_bytes = 0;
  };
  std::string what;
  std::vector<Stage> stages;
};

struct Gpu {
  explicit Gpu(int ordinal, bool identify_only = false);
  ~Gpu() noexcept;
  Gpu(const Gpu &) = delete;
  Gpu &operator=(const Gpu &) = delete;

  const int ordinal;
  std::string name, driver;
  const Generation *generation = nullptr;
  std::mutex mutex;
  std::uint32_t sass_version = 0;
  std::uint32_t stack_bytes = 0;
  std::uint64_t compute_submissions = 0, copy_submissions = 0;
  // Set when the host writes code, launch descriptors or constant buffers,
  // which the GPU may hold in its caches; the next launch drops them first.
  // Those writes go through write-combined mappings, and a fence empties only
  // its own CPU's buffers. A writer that does not launch next, under the same
  // lock, fences before setting it, since the launch may come from another
  // thread; a launch's own submission fences the writes before it.
  bool caches_stale = true;

  void throw_if_poisoned() const;
  Memory allocate(std::uint64_t bytes);
  Memory allocate_pinned(std::uint64_t bytes);
  void release(Memory &) noexcept;
  Control take_control(std::uint64_t bytes, std::uint64_t alignment);
  void give_control(Control &) noexcept;
  void upload(std::uint64_t address, const void *data, std::uint64_t bytes);
  void download(void *data, std::uint64_t address, std::uint64_t bytes);
  void need_stack(std::uint32_t bytes_per_thread);
  static constexpr std::uint32_t start_stamp_payload = 1;
  void launch(std::uint64_t descriptor, const std::shared_ptr<const Work> &work, std::uint64_t start_stamp = 0);
  void drain();
  // Probe only, never merged.
  void probe_trap_handler(std::uint64_t address);
  // What the SMs' error state says about the last error, as a GPU error's
  // message names it; empty when no SM holds one. nerve.hardware also reads it
  // after a run that reported nothing.
  std::string warp_error(const Work &running, size_t stage);
  std::uint64_t finished_stages_signal() const;
  static constexpr std::uint64_t shared_window = 0x729400000000ull, stack_window = 0x729300000000ull;

private:
  struct Channel {
    std::uint32_t handle = 0, object = 0, token = 0, put = 0;
    Memory notifier;
    Control ring, userd, commands;
    bool bound = false;
  };
  struct Slab {
    Memory memory;
    Ranges free;
  };
  int ctl = -1, uvm = -1, uvm_mm = -1, dev = -1, registers_fd = -1;
  unsigned minor = 0;
  int branch = 0;
  std::uint32_t root = 0, device = 0, subdevice = 0, vaspace = 0, group = 0, share = 0, debugger = 0;
  std::uint32_t next_pinned_handle = 0x1000;
  std::uint8_t uuid[16] = {};
  volatile std::uint32_t *registers = nullptr;
  std::uint32_t gpcs = 0, tpcs_per_gpc = 0, sms_per_tpc = 0, warps_per_sm = 0;
  Ranges addresses;
  std::vector<Slab> slabs;
  Channel compute, copy;
  Memory signal, staging, stack;
  bool poisoned = false;
  std::string poison;
  static constexpr std::uint32_t command_slots = 64;
  std::uint32_t submitted = 0, finished = 0, copies = 0;
  std::shared_ptr<const Work> submissions[command_slots];

  void identify();
  void bring_up();
  void close() noexcept;
  int device_fd();
  std::uint32_t rm_alloc(std::uint32_t parent, std::uint32_t object_class, void *params, const char *what);
  void rm_free(std::uint32_t handle) noexcept;
  template <class T> void rm_control(std::uint32_t object, std::uint32_t command, T &params, const char *what);
  Memory allocate_video(std::uint64_t bytes, bool contiguous);
  Memory allocate_notifier();
  void map_host(Memory &, std::uint32_t flags, bool system);
  void map_gpu(Memory &);
  void add_slab(std::uint64_t bytes);
  void unmap_gpu(std::uint64_t address, std::uint64_t bytes) noexcept;
  void open_channel(Channel &, std::uint32_t engine_class, std::uint32_t slots);
  void submit(Channel &, std::uint64_t address, std::uint32_t words);
  void queue(const Commands &, const std::shared_ptr<const Work> &);
  void finish(std::uint32_t sequence);
  void drain_before_free() noexcept;
  void wait(unsigned slot, std::uint32_t sequence);
  void copy_bytes(std::uint64_t to, std::uint64_t from, std::uint32_t bytes);
};

struct Unavailable : std::runtime_error {
  using std::runtime_error::runtime_error;
};

const Generation &generation_of(const std::string &gpu, std::span<const std::uint32_t> classes, std::uint32_t sm_version);
}

struct NerveDeviceBuffer::Impl {
  std::shared_ptr<nerve_detail::Gpu> state;
  std::vector<int> shape;
  size_t count = 0, bytes = 0;
  bool ready = false;
  nerve_detail::Memory memory;
  ~Impl() noexcept;
};

#endif
