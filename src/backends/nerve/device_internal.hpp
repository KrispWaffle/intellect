#ifndef NERVE_DEVICE_INTERNAL_HPP
#define NERVE_DEVICE_INTERNAL_HPP

#include "backends/nerve/device.hpp"
#include <cstdint>
#include <map>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace nvidia_abi::qmd { struct Format; }

namespace nerve_detail {
// Where compiled code reads what the driver puts at the start of constant
// buffer 0, in 32 bit words. libcuda writes these; the rest of the block
// stays zero.
struct DriverParameters {
  std::uint32_t words;              // before the kernel's arguments
  std::uint32_t block_dim, grid_dim; // three words each
  std::uint32_t windows;            // where shared, then stack memory is: two 64 bit addresses
  std::uint32_t stack_top;
};
// What this backend needs to know of a GPU generation. device.cpp lists the
// generations it knows.
struct Generation {
  const char *name;
  std::uint32_t compute, channel, copy, doorbell; // classes
  std::uint32_t sm_version;                       // what the GPU reports
  const char *target;                             // what NVRTC compiles for
  const nvidia_abi::qmd::Format *descriptor;
  DriverParameters parameters;
  bool verified;                                  // nerve.hardware passed on it
};

// Free ranges of an address interval: first fit, merged again on return.
class Ranges {
public:
  Ranges() = default;
  Ranges(std::uint64_t base, std::uint64_t bytes) { free[base] = bytes; }
  // The start of `bytes` aligned to `alignment`, or none when nothing fits.
  bool take(std::uint64_t bytes, std::uint64_t alignment, std::uint64_t &at);
  void give(std::uint64_t at, std::uint64_t bytes);
  bool whole(std::uint64_t base, std::uint64_t bytes) const;

private:
  std::map<std::uint64_t, std::uint64_t> free; // start -> bytes
};

// Memory the GPU addresses at `address`. `host` is set when this process has
// it mapped too.
struct Memory {
  std::uint32_t handle = 0;
  std::uint64_t address = 0, bytes = 0;
  std::uint8_t *host = nullptr;
  int map_fd = -1;
  bool pinned = false; // this process's pages, rather than the module's
};
// A piece of control memory: video memory the host writes through `host`.
struct Control {
  std::uint8_t *host = nullptr;
  std::uint64_t address = 0, bytes = 0;
  size_t slab = 0;
};

// One client of the kernel module. Every member function except the
// constructor and destructor requires `mutex` to be held.
struct Device {
  // Identifying alone opens the client and checks the driver and GPU, without
  // channels or memory.
  explicit Device(int ordinal, bool identify_only = false);
  ~Device() noexcept;
  Device(const Device &) = delete;
  Device &operator=(const Device &) = delete;

  const int ordinal;
  std::string name, driver;
  const Generation *generation = nullptr;
  std::mutex mutex;
  std::uint32_t sass_version = 0;
  std::uint32_t stack_bytes = 0; // per thread, what the stack memory is sized for

  // Throws when an earlier GPU error made the client unusable.
  void healthy() const;
  Memory allocate(std::uint64_t bytes);
  void release(Memory &) noexcept;
  Control take_control(std::uint64_t bytes, std::uint64_t alignment);
  void give_control(Control &) noexcept;
  void upload(std::uint64_t address, const void *data, std::uint64_t bytes);
  void download(void *data, std::uint64_t address, std::uint64_t bytes);
  // Grows the per-thread stack every later launch can use.
  void need_stack(std::uint32_t bytes_per_thread);
  // Runs `words` command words at `address` on the compute channel and
  // returns once a launch descriptor among them released compute_signal().
  void run(std::uint64_t address, std::uint32_t words, const std::string &what);
  std::uint64_t compute_signal() const { return signal.address; }
  // Where launches find shared and stack memory; every launch's constant
  // buffer 0 names them.
  static constexpr std::uint64_t shared_window = 0x729400000000ull, stack_window = 0x729300000000ull;

private:
  struct Channel {
    std::uint32_t handle = 0, token = 0, put = 0;
    Memory notifier;
    Control ring, userd, commands;
    bool bound = false; // its engine object is on the subchannel
  };
  struct Slab {
    Memory memory;
    Ranges free;
  };
  int ctl = -1, uvm = -1, uvm_mm = -1, dev = -1, registers_fd = -1;
  unsigned minor = 0;
  int branch = 0; // the driver's
  std::uint32_t root = 0, device = 0, subdevice = 0, vaspace = 0, group = 0, share = 0;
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

  void identify();
  void bring_up();
  void close() noexcept;
  int device_fd();
  std::uint32_t rm_alloc(std::uint32_t parent, std::uint32_t object_class, void *params, const char *what);
  void rm_free(std::uint32_t handle) noexcept;
  template <class T> void rm_control(std::uint32_t object, std::uint32_t command, T &params, const char *what);
  Memory allocate_video(std::uint64_t bytes, bool contiguous);
  Memory allocate_notifier();
  Memory allocate_pinned(std::uint64_t bytes);
  void map_host(Memory &, std::uint32_t flags, bool system);
  void map_gpu(Memory &);
  void unmap_gpu(std::uint64_t address, std::uint64_t bytes) noexcept;
  void open_channel(Channel &, std::uint32_t engine_class);
  void submit(Channel &, std::uint64_t address, std::uint32_t words);
  void wait(unsigned slot, const std::string &what);
  void copy_bytes(std::uint64_t to, std::uint64_t from, std::uint32_t bytes);
};

// A prerequisite Nerve lacks here: no kernel module, an unverified driver
// branch or GPU, or no such GPU. Anything else that fails is an error.
struct Unavailable : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// The generation of a GPU named `gpu` that lists `classes` and reports
// `sm_version`. Throws Unavailable when Nerve was not verified on it.
const Generation &generation_of(const std::string &gpu, std::span<const std::uint32_t> classes, std::uint32_t sm_version);
}

struct NerveDeviceBuffer::Impl {
  std::shared_ptr<nerve_detail::Device> state;
  std::vector<int> shape;
  size_t count = 0, bytes = 0;
  bool ready = false;
  nerve_detail::Memory memory;
  ~Impl() noexcept;
};

#endif
