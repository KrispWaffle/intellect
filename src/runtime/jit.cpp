#include "runtime/jit.hpp"
#include "compiler/kernel_internal.hpp"
#include "compiler/recipe.hpp"
#include "viz/trace.hpp"
#include "runtime/capture_hooks.hpp"
#include "runtime/cpu_pool.hpp"
#include "runtime/elf_loader.hpp"
#include "runtime/jit_internal.hpp"
#include "runtime/module_cache.hpp"
#include "render/codegen.hpp"
#include "render/cstyle.hpp"
#include "support/cache_directory.hpp"
#include "support/memory.hpp"
#include "support/private_directory.hpp"
#include "support/process.hpp"
#include "support/sha256.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <future>
#include <iterator>
#include <mutex>
#include <optional>
#include <random>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <unordered_set>
#include <variant>

#ifdef _WIN32
// tensor.hpp declares min/max functions.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#undef CONST // would rewrite Op::CONST
#else
#include <dlfcn.h>
#include <pthread.h>
#include <sched.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#elif defined(__x86_64__)
#include <cpuid.h>
#endif

namespace fs = std::filesystem;

using cpu_detail::LoadedStage;
using cpu_detail::RangeEntry;

[[noreturn]] static void fail(const std::string &msg) {
  throw std::runtime_error("jit: " + msg);
}

[[noreturn]] static void reject(const std::string &msg) {
  throw std::invalid_argument("jit: " + msg);
}

static constexpr const char *install_clang =
    "install clang (the clang package on Linux, Xcode's command line tools on macOS, the LLVM "
    "installer on Windows), and set JitOptions::compiler or INTELLECT_JIT_CLANG to it if it is not "
    "on PATH";

static std::string backend_name(genType backend) {
  switch (backend) {
  case genType::C:
    return "C";
  case genType::LLVM:
    return "LLVM";
  case genType::ASM:
    return "ASM";
  case genType::CUDA:
    return "CUDA";
  case genType::WGSL:
    return "WGSL";
  }
  return "genType(" + std::to_string(static_cast<int>(backend)) + ")";
}

static std::string role_name(BufferRole role) {
  switch (role) {
  case BufferRole::Input:
    return "input";
  case BufferRole::Scratch:
    return "scratch";
  case BufferRole::Output:
    return "output";
  }
  return "BufferRole(" + std::to_string(static_cast<int>(role)) + ")";
}

static std::string binding_name(const BufferBinding &b) {
  return role_name(b.role) + " binding " + std::to_string(b.argument_index);
}

std::string jit_detail::random_hex() {
  static std::atomic<unsigned long long> counter{0};
  std::random_device rd;
  unsigned long long value =
      (static_cast<unsigned long long>(rd()) << 32) ^ rd() ^
      (counter.fetch_add(1) * 0x9e3779b97f4a7c15ull) ^
      static_cast<unsigned long long>(
          std::chrono::steady_clock::now().time_since_epoch().count());
  std::ostringstream out;
  out << std::hex << value;
  return out.str();
}

static void validate_kernel(const GeneratedKernel &k) {
  if (k.backend == genType::CUDA)
    reject("CUDA kernels require CudaJitKernel");
  if (k.backend == genType::WGSL)
    reject("WGSL kernels require WebGpuKernel");
  try {
    validate_kernel_name(k.kernel_name);
  } catch (const std::runtime_error &e) {
    reject(e.what());
  }
  if (k.backend != genType::C && k.backend != genType::LLVM &&
      k.backend != genType::ASM)
    reject("unsupported backend " + backend_name(k.backend));
  if (k.backend == genType::ASM) {
    if (k.x86_abi != X86ABI::SystemV && k.x86_abi != X86ABI::Windows)
      reject("unsupported x86 ABI X86ABI(" +
             std::to_string(static_cast<int>(k.x86_abi)) + ")");
#if !(defined(__x86_64__) || defined(_M_X64)) || defined(__APPLE__)
    reject("ASM kernels can only run on x86-64 Windows or ELF hosts");
#endif
    if (k.x86_abi != native_x86_abi)
      reject(std::string("ASM kernel targets the ") +
             (k.x86_abi == X86ABI::Windows ? "Windows" : "SystemV") +
             " ABI, which is not this host's native x86-64 ABI");
  }
  if (k.source.empty())
    reject("kernel source is empty");
  if (k.bindings.empty())
    reject("kernel has no bindings");
  int stage = 0;
  for (size_t i = 0; i < k.bindings.size(); i++) {
    const BufferBinding &b = k.bindings[i];
    if (b.argument_index != i)
      reject("binding " + std::to_string(i) + " has argument_index " +
             std::to_string(b.argument_index));
    std::string name = binding_name(b);
    int order;
    switch (b.role) {
    case BufferRole::Input:
      order = 0;
      break;
    case BufferRole::Scratch:
      order = 1;
      break;
    case BufferRole::Output:
      order = 2;
      break;
    default:
      reject("binding " + std::to_string(i) + " has unknown " +
             role_name(b.role));
    }
    if (order < stage || (stage == 2 && order == 2))
      reject(name + " is out of order: bindings must be inputs, then "
                    "scratch, then exactly one output");
    stage = order;
    if ((order == 2) != (i + 1 == k.bindings.size()))
      reject("the output must be the last binding, " + name + " is not");
    kernel_detail::check_binding_layout(b, "jit");
    if (order == 0)
      kernel_detail::input_bytes(b, b.input, "jit", "retained input");
    else if (b.input)
      reject(name + " must not carry an input Tensor");
  }
}

fs::path jit_detail::compiler_path(const JitOptions &options, genType backend) {
  if (!options.compiler.empty()) {
    const fs::path &c = options.compiler;
    if (!c.has_parent_path()) {
      if (auto found = process::find_program(c))
        return found->make_preferred();
      fail("compiler '" + c.string() + "' was not found on PATH");
    }
    fs::path p = fs::absolute(c).make_preferred();
    if (!process::is_program(p))
      fail("compiler '" + p.string() + "' is not an executable file");
    return p;
  }
#ifdef INTELLECT_JIT_CLANG
  const fs::path configured = INTELLECT_JIT_CLANG;
  if (configured.is_absolute() && process::is_program(configured))
    return fs::path(configured).make_preferred();
  if (!configured.has_parent_path())
    if (auto found = process::find_program(configured))
      return found->make_preferred();
  const std::string tried = "'" + configured.string() + "', then 'clang' on PATH";
#else
  const std::string tried = "'clang' on PATH";
#endif
  if (auto found = process::find_program("clang"))
    return found->make_preferred();
  fail("no clang for the " + backend_name(backend) + " backend (tried " + tried + "); " + install_clang);
}

#ifndef _WIN32
// Whoever can rename entries in the root could swap a work directory, and the
// module in it, for their own before it is loaded. A group-writable root is
// accepted, because many systems give each user a group of their own.
static void check_root(const fs::path &root) {
  struct stat info {};
  if (stat(root.c_str(), &info) != 0)
    throw std::system_error(errno, std::generic_category(),
                            "jit: cannot inspect work root '" + root.string() + "'");
  const bool owned = info.st_uid == geteuid() || info.st_uid == 0;
  if (!owned || ((info.st_mode & S_IWOTH) && !(info.st_mode & S_ISVTX)))
    reject("work root '" + root.string() + "' lets other users replace its entries; use a "
           "directory that only you can write, or one with the sticky bit such as /tmp");
}
#endif

class WorkDir {
public:
  WorkDir() = default;
  WorkDir(const WorkDir &) = delete;
  WorkDir &operator=(const WorkDir &) = delete;
  ~WorkDir() { remove(); }

  void create(const fs::path &root, bool keep_) {
    keep = keep_;
    fs::create_directories(root);
    if (!fs::is_directory(root))
      fail("work root '" + root.string() + "' is not a directory");
#ifndef _WIN32
    check_root(root);
#endif
    path = make_private_directory(root, "jit-");
  }

  void remove() noexcept {
    if (path.empty() || keep)
      return;
    // Antivirus and indexers can hold a just-written file for a moment.
    for (int attempt = 0; attempt < 20; attempt++) {
      std::error_code ec;
      fs::remove_all(path, ec);
      if (!ec && !fs::exists(path, ec))
        break;
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    path.clear();
  }

  fs::path path;
  bool keep = false;
};

class NativeModule {
public:
  NativeModule() = default;
  NativeModule(const NativeModule &) = delete;
  NativeModule &operator=(const NativeModule &) = delete;
  ~NativeModule() { unload(); }

  void load(const fs::path &file) {
#ifdef _WIN32
    // Dependencies resolve from the module's directory and System32 only,
    // never the current directory or PATH.
    handle = LoadLibraryExW(file.wstring().c_str(), nullptr,
                            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR |
                                LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!handle)
      throw std::system_error(static_cast<int>(GetLastError()),
                              std::system_category(),
                              "jit: cannot load '" + file.string() + "'");
#else
    handle = dlopen(file.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
      const char *err = dlerror();
      fail("cannot load '" + file.string() + "': " + (err ? err : "unknown"));
    }
#endif
  }

  RangeEntry symbol(const std::string &name) const {
#ifdef _WIN32
    FARPROC proc = GetProcAddress(handle, name.c_str());
    if (!proc)
      throw std::system_error(static_cast<int>(GetLastError()),
                              std::system_category(),
                              "jit: module does not export " + name);
    return std::bit_cast<RangeEntry>(proc);
#else
    dlerror();
    void *sym = dlsym(handle, name.c_str());
    if (!sym)
      fail("module does not export " + name);
    return std::bit_cast<RangeEntry>(sym);
#endif
  }

  void unload() noexcept {
    if (!handle)
      return;
#ifdef _WIN32
    FreeLibrary(handle);
#else
    dlclose(handle);
#endif
    handle = nullptr;
  }

private:
#ifdef _WIN32
  HMODULE handle = nullptr;
#else
  void *handle = nullptr;
#endif
};

static std::string read_log(const fs::path &log) {
  constexpr size_t limit = 32 * 1024;
  std::ifstream in(log, std::ios::binary);
  std::string text(limit + 1, '\0');
  in.read(text.data(), static_cast<std::streamsize>(text.size()));
  text.resize(static_cast<size_t>(in.gcount()));
  if (text.size() > limit) {
    text.resize(limit);
    text += "\n[diagnostics truncated]";
  }
  return text;
}

namespace {
struct StageCall {
  std::string callee;
  bool ranged;
  size_t iterations;
  double work;
  std::vector<size_t> buffers;
};
}

static std::vector<StageCall> stage_calls(const GeneratedKernel &k) {
  if (k.cpu_stages.empty()) {
    StageCall whole{k.kernel_name, false, 1, 0, {}};
    for (size_t b = 0; b < k.bindings.size(); b++)
      whole.buffers.push_back(b);
    return {whole};
  }
  if (k.backend != genType::C)
    reject(backend_name(k.backend) + " kernels have no CPU stages");
  const auto outputs = cpu_stage_outputs(k.bindings);
  if (k.cpu_stages.size() != outputs.size())
    reject("kernel lists " + std::to_string(k.cpu_stages.size()) +
           " CPU stages, but its bindings have " + std::to_string(outputs.size()) +
           " nonempty scratch or output buffers");
  std::vector<size_t> destinations;
  for (size_t b = 0; b < k.bindings.size(); b++)
    if (k.bindings[b].role != BufferRole::Input && k.bindings[b].numel)
      destinations.push_back(b);
  std::vector<StageCall> calls;
  for (size_t s = 0; s < outputs.size(); s++) {
    const auto &stage = k.cpu_stages[s];
    if (!(std::isfinite(stage.work) && stage.work >= 0))
      reject("CPU stage " + std::to_string(s) + " has work " + std::to_string(stage.work) +
             ", not a finite nonnegative estimate");
    if (!stage.iterations || stage.iterations > outputs[s])
      reject("CPU stage " + std::to_string(s) + " runs " + std::to_string(stage.iterations) +
             " iterations for its " + std::to_string(outputs[s]) + " outputs");
    const auto &buffers = stage.buffers;
    if (buffers.empty() || buffers.back() != destinations[s] ||
        std::adjacent_find(buffers.begin(), buffers.end(), std::greater_equal<size_t>()) !=
            buffers.end())
      reject("CPU stage " + std::to_string(s) + " must take ascending binding indices ending at "
             "the binding it writes, " + std::to_string(destinations[s]));
    calls.push_back(
        {stage_name(k.kernel_name, s), true, stage.iterations, stage.work, buffers});
  }
  std::vector<BufferRole> roles;
  std::vector<StorageType> storage;
  for (const auto &b : k.bindings) {
    roles.push_back(b.role);
    storage.push_back(b.storage);
  }
  if (k.source.find(c_entry_source(k.kernel_name, roles, storage, k.cpu_stages)) == std::string::npos)
    reject("C kernel '" + k.kernel_name +
           "' lists cpu_stages, so the JIT calls its stage functions and not its entry, "
           "but the source does not contain the generated entry; clear cpu_stages to run "
           "a custom entry");
  return calls;
}

static size_t source_stages(const GeneratedKernel &k) {
  return k.backend == genType::C ? cpu_stage_outputs(k.bindings).size() : 0;
}

static void insert_symbols(const GeneratedKernel &k, std::unordered_set<std::string> &symbols) {
  symbols.insert(k.kernel_name);
  for (size_t s = 0; s < source_stages(k); s++)
    symbols.insert(stage_name(k.kernel_name, s));
}

static std::string declaration(const GeneratedKernel &k, const StageCall &call) {
  std::string pointers;
  for (size_t i = 0; i < call.buffers.size(); i++)
    pointers += std::string(i ? ", " : "") + c_pointer_type(k.bindings[call.buffers[i]].storage);
  return "void " + call.callee + "(" + pointers + (call.ranged ? ", int, int" : "") + ");\n";
}

static std::string entry_source(const GeneratedKernel &k, const std::vector<StageCall> &calls,
                                const std::vector<std::string> &entries) {
  std::unordered_set<std::string> defined;
  insert_symbols(k, defined);
  auto local = [&](std::string name) {
    while (defined.count(name))
      name += '_';
    return name;
  };
  const auto args = local("args"), begin = local("begin"), end = local("end");
  std::ostringstream out;
  for (size_t s = 0; s < calls.size(); s++) {
    const auto &call = calls[s];
    std::string arguments;
    for (size_t i = 0; i < call.buffers.size(); i++) {
      const StorageType storage = k.bindings[call.buffers[i]].storage;
      const std::string cast = storage == StorageType::F32 ? "" : "(" + c_pointer_type(storage) + ")";
      arguments += std::string(i ? ", " : "") + cast + args + "[" + std::to_string(call.buffers[i]) + "]";
    }
    out << declaration(k, call)
        << "#if defined(_WIN32)\n"
           "__declspec(dllexport)\n"
           "#elif defined(__GNUC__)\n"
           "__attribute__((visibility(\"default\")))\n"
           "#endif\n"
        << "void " << entries[s] << "(float **" << args << ", int " << begin << ", int " << end
        << ") {\n  " << call.callee << "(" << arguments;
    if (call.ranged)
      out << ", " << begin << ", " << end << ");\n";
    else
      out << ");\n  (void)" << begin << ";\n  (void)" << end << ";\n";
    out << "}\n";
  }
  return out.str();
}

static std::string unique_symbol(std::string name, std::unordered_set<std::string> &symbols) {
  while (!symbols.insert(name).second)
    name += '_';
  return name;
}

// clang adds library calls the source never names, such as memcpy for a copy
// loop and exp2f for powf(2, x), and those bind to a same-named definition in
// the module.
static std::string module_source(const GeneratedKernel &k, const std::string &internal) {
  const std::string &name = k.kernel_name;
  if (k.backend == genType::C)
    return "#define " + name + " " + internal + "\n" + k.source;
  if (k.backend == genType::ASM)
    return k.source + "\n.globl " + internal + "\n.set " + internal + ", " + name + "\n";
  const auto llvm_name_char = [](char c) {
    return std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '$' || c == '.' || c == '_';
  };
  const std::string global = "@" + name;
  std::string out;
  size_t from = 0;
  for (size_t at; (at = k.source.find(global, from)) != std::string::npos; from = at + global.size()) {
    const size_t end = at + global.size();
    out.append(k.source, from, at - from);
    out += end < k.source.size() && llvm_name_char(k.source[end]) ? global : "@" + internal;
  }
  return out.append(k.source, from);
}

static void write_file(const fs::path &file, const std::string &text) {
  std::ofstream out(file, std::ios::binary);
  out.write(text.data(), static_cast<std::streamsize>(text.size()));
  out.close();
  if (!out)
    fail("cannot write '" + file.string() + "'");
}

static fs::path module_file(const fs::path &dir) {
#if defined(_WIN32)
  return dir / "module.dll";
#elif defined(__APPLE__)
  return dir / "module.dylib";
#else
  return dir / "module.so";
#endif
}

struct SourceFile {
  std::string name;
  std::string text;
};
using ModuleSources = std::vector<SourceFile>;
using StageNames = std::vector<std::pair<std::string, std::string>>;

// clang spends a compile in -O2's passes over the whole file, so files on
// several cores finish sooner (benchmarks/2026-11-22-clang-compile-time).
// The text splits only when every kernel's source is what the renderer
// writes for its plan: an edited source may declare something at file scope
// that its own stages or another kernel read, which a split would copy into
// every file or leave out of some.
class SplitC {
public:
  // `text` holds `k`, renamed by `header`; `tail` follows its last stage,
  // and `footer` closes it.
  void add(std::string header, std::string text, const GeneratedKernel &k, std::vector<StageCall> calls,
           std::string tail, std::string footer) {
    groups.push_back(
        {std::move(header), std::move(text), std::move(tail), std::move(footer), &k, std::move(calls)});
  }

  std::string whole() const {
    std::string out;
    for (const auto &g : groups)
      out += g.header + g.text + g.tail + g.footer;
    return out;
  }

  // At most one file per CPU, of about equal size and each at least about
  // 2 KB, which compiles in about the 13 ms clang takes to start.
  ModuleSources files(const std::string &stem) const {
    constexpr size_t smallest = 2048;
    if (!std::all_of(groups.begin(), groups.end(), [](const Group &g) { return rendered(*g.kernel); }))
      return {{stem + ".c", whole()}};
    std::vector<std::string> headers;
    std::vector<std::pair<size_t, std::string>> pieces;
    for (size_t g = 0; g < groups.size(); g++) {
      const auto &group = groups[g];
      auto starts = group.kernel->cpu_stages.empty() ? std::vector<size_t>{}
                                                     : stage_definitions(group.text, group.calls);
      if (starts.empty()) {
        headers.push_back(group.header);
        pieces.emplace_back(g, group.text + group.tail);
        continue;
      }
      headers.push_back(group.header + group.text.substr(0, starts[0]));
      std::string prototypes;
      for (const auto &call : group.calls)
        prototypes += declaration(*group.kernel, call);
      starts.push_back(group.text.size());
      for (size_t s = 0; s + 1 < starts.size(); s++) {
        const bool last = s + 2 == starts.size();
        pieces.emplace_back(g, (last ? prototypes : "") +
                                   group.text.substr(starts[s], starts[s + 1] - starts[s]) +
                                   (last ? group.tail : ""));
      }
    }
    size_t total = 0;
    for (const auto &piece : pieces)
      total += piece.second.size();
    const size_t parts = std::min({size_t{cpu_detail::available_cpus()}, pieces.size(),
                                   std::max<size_t>(1, total / smallest)});
    if (parts == 1)
      return {{stem + ".c", whole()}};
    std::vector<std::string> texts(1);
    size_t open = groups.size(), done = 0;
    for (const auto &[group, text] : pieces) {
      if (group != open) {
        if (open != groups.size())
          texts.back() += groups[open].footer;
        texts.back() += headers[group];
        open = group;
      }
      texts.back() += text;
      done += text.size();
      if (texts.size() < parts && done * parts >= total * texts.size() && texts.back().size() >= smallest &&
          total - done >= smallest) {
        texts.back() += groups[open].footer;
        texts.emplace_back();
        open = groups.size();
      }
    }
    if (open != groups.size())
      texts.back() += groups[open].footer;
    if (texts.back().empty())
      texts.pop_back();
    ModuleSources files;
    for (auto &text : texts)
      files.push_back({texts.size() == 1 ? stem + ".c" : stem + "-" + std::to_string(files.size()) + ".c",
                       std::move(text)});
    return files;
  }

private:
  static bool rendered(const GeneratedKernel &k) {
    if (k.backend != genType::C || !k.plan.root)
      return false;
    try {
      return generate_c(k.plan, k.kernel_name).source == k.source;
    } catch (const std::exception &) {
      return false;
    }
  }

  // Where each stage's definition starts, in stage order; empty when one is
  // missing.
  static std::vector<size_t> stage_definitions(const std::string &text, const std::vector<StageCall> &calls) {
    std::vector<size_t> starts;
    for (const auto &call : calls) {
      const std::string definition = "void " + call.callee + "(";
      const auto at = starts.empty() && text.starts_with(definition)
                          ? 0
                          : text.find("\n" + definition, starts.empty() ? 0 : starts.back());
      if (at == std::string::npos)
        return {};
      starts.push_back(at ? at + 1 : 0);
    }
    return starts;
  }

  struct Group {
    std::string header, text, tail, footer;
    const GeneratedKernel *kernel;
    std::vector<StageCall> calls;
  };
  std::vector<Group> groups;
};

// What every CPU this process may use reports, scanned once.
static const std::optional<std::string> &scanned_cpu() {
  static const auto cpu = jit_detail::host_cpu();
  return cpu;
}

// C only: LLVM IR ran up to 3 times as long with -march=native and keeps the
// base ISA (benchmarks/2026-11-22-march-native). clang resolves native on the
// one core it runs on, so where cores differ in what it reads, C keeps the
// base ISA too: a pool thread on another core could lack an instruction.
// Without AVX-512, C tunes generically: on an i7-12700, clang 18's Alder Lake
// tuning ran the two-row 256^3 matmul at 0.93 of the base ISA's time on 16
// threads, where x86-64-v3, tuned generically, ran it at 0.56. With AVX-512,
// generic tuning ran a Ryzen 7 7800X3D's 512^3 and 1024^3 matmuls 4 to 8%
// slower, so native tuning stays there (benchmarks/2026-11-23-two-rows-vs-main).
//
// With its horizontal reductions on, clang's SLP vectorizer starts at the
// pairwise additions that combine a split sum's partial sums and vectorizes
// the whole loop two floats wide. Off, it starts at the partial sums and
// takes them all in one register (benchmarks/2026-11-25-split-sum-width).
std::vector<fs::path> jit_detail::c_target_args(bool cores_agree, bool vector_registers_32) {
  std::vector<fs::path> args;
#if defined(__x86_64__) || defined(_M_X64)
  if (cores_agree)
    args.emplace_back("-march=native");
  if (cores_agree && !vector_registers_32)
    args.emplace_back("-mtune=generic");
#endif
  (void)cores_agree, (void)vector_registers_32;
  args.insert(args.end(), {"-fno-unroll-loops", "-mllvm", "-slp-vectorize-hor=false"});
  return args;
}

static std::vector<fs::path> common_args(const SourceFile &source) {
  // Generated code never reads errno. Without -fno-math-errno, clang keeps
  // sqrtf a call that may set it, so its loops do not vectorize.
  std::vector<fs::path> args{"-std=c11", "-O2", "-fno-fast-math", "-ffp-contract=off",
                             "-fno-math-errno"};
  const auto extension = fs::path(source.name).extension();
  if (extension == ".c") {
    static const auto tuned = jit_detail::c_target_args(scanned_cpu().has_value(), cpu_32_vector_registers());
    args.insert(args.end(), tuned.begin(), tuned.end());
  }
#ifndef _WIN32
  args.emplace_back("-fPIC");
  if (extension == ".s")
    args.emplace_back("-Wa,--noexecstack"); // else dlopen may refuse it
#endif
  return args;
}

static fs::path object_file(const fs::path &dir, const SourceFile &source) {
  return dir / fs::path(source.name).replace_extension(".o");
}

static fs::path log_file(const fs::path &dir, const SourceFile &source) {
  return dir / fs::path(source.name).replace_extension(".log");
}

// One compiler per source, because the driver writes several objects only
// into its working directory.
static std::vector<fs::path> object_args(const SourceFile &source, const fs::path &dir) {
  auto args = common_args(source);
  args.insert(args.end(), {"-c", dir / source.name, "-o", object_file(dir, source)});
  return args;
}

static std::vector<fs::path> all_object_args(const ModuleSources &sources) {
  std::vector<fs::path> all;
  for (const auto &source : sources) {
    const auto args = object_args(source, {});
    all.insert(all.end(), args.begin(), args.end());
  }
  return all;
}

static std::vector<fs::path> link_args(const ModuleSources &sources, const fs::path &dir) {
  std::vector<fs::path> args{"-shared"};
#if !defined(_WIN32) && !defined(__APPLE__)
  // On ELF a host that exports a function named like the kernel or one of its
  // stages would otherwise receive the module's own calls to it.
  args.emplace_back("-Wl,-Bsymbolic");
#endif
  for (const auto &source : sources)
    args.push_back(object_file(dir, source));
  args.insert(args.end(), {"-o", module_file(dir)});
#ifndef _WIN32
  args.emplace_back("-lm");
#endif
  return args;
}

fs::path default_jit_cache_directory() {
  const auto root = user_cache_directory();
  return root.empty() ? root : root / "jit";
}

// A universal compiler builds for the architecture of the process that runs it.
static constexpr std::string_view host_architecture =
#if defined(__x86_64__) || defined(_M_X64)
    "x86_64";
#elif defined(__aarch64__) || defined(_M_ARM64)
    "arm64";
#elif defined(__i386__) || defined(_M_IX86)
    "x86";
#elif defined(__arm__) || defined(_M_ARM)
    "arm";
#else
    "unknown";
#endif

namespace {
constexpr unsigned bits(std::initializer_list<int> positions) {
  unsigned mask = 0;
  for (int at : positions)
    mask |= 1u << at;
  return mask;
}

// The CPUID bits that can change the code clang's -march=native generates
// from intellect's C, which holds no intrinsics or assembly: the vendor,
// family and model that pick the tuning, and the instruction sets clang emits
// on its own (llvm/lib/TargetParser/Host.cpp, LLVM 18 to 22). Left out:
// instructions only an intrinsic or assembly emits, such as WBNOINVD, which an
// Intel Core Ultra 9 285H's low-power cores lack, PTWRITE, AES, SHA, AMX and
// XSAVE, and data that is not a feature, such as the APIC ID or leaf 0x14
// ECX, which differ between a hybrid CPU's cores. Instruction sets a later
// clang reads must be added here.
struct CpuidField {
  unsigned leaf, subleaf, reg, mask;
};
constexpr unsigned eax = 0, ebx = 1, ecx = 2, edx = 3;
constexpr CpuidField native_fields[] = {
    {0, 0, ebx, ~0u},
    {0, 0, ecx, ~0u},
    {0, 0, edx, ~0u},
    {1, 0, eax, 0x0fff0ff0}, // family, model and their extensions; not stepping
    {1, 0, ecx, bits({0, 1, 9, 12, 13, 19, 20, 22, 23, 27, 28, 29})},
    {1, 0, edx, bits({8, 15, 23, 25, 26})},
    {7, 0, ebx, bits({3, 5, 8, 16, 17, 19, 21, 26, 27, 28, 30, 31})},
    {7, 0, ecx, bits({0, 1, 6, 8, 9, 10, 11, 12, 14})},
    {7, 0, edx, bits({2, 3, 8, 23})},
    {7, 1, eax, bits({4, 5, 23})},
    {7, 1, edx, bits({4, 5, 10, 19, 21})},
    {0x24, 0, ebx, 0xff | bits({18})},
    {0x24, 1, ecx, bits({3})},
    {0x80000001, 0, ecx, bits({0, 5, 6, 8, 11, 16, 21})},
    {0x80000001, 0, edx, bits({29})},
    {0x80000021, 0, eax, bits({23})},
};
constexpr std::uint64_t native_xcr0 = 0x800e6; // SSE, AVX, AVX-512 and APX state
}

std::string jit_detail::this_cpu_key() {
#if defined(__x86_64__) || defined(_M_X64)
  const jit_detail::Cpuid cpuid = [](unsigned leaf, unsigned subleaf) {
    std::array<unsigned, 4> r{};
#ifdef _MSC_VER
    int out[4];
    __cpuidex(out, static_cast<int>(leaf), static_cast<int>(subleaf));
    for (int i = 0; i < 4; i++)
      r[i] = static_cast<unsigned>(out[i]);
#else
    __cpuid_count(leaf, subleaf, r[0], r[1], r[2], r[3]);
#endif
    return r;
  };
  std::uint64_t xcr0 = 0;
  if (cpuid(1, 0)[ecx] & (1u << 27)) {
#ifdef _MSC_VER
    xcr0 = _xgetbv(0);
#else
    unsigned low, high;
    __asm__("xgetbv" : "=a"(low), "=d"(high) : "c"(0));
    xcr0 = (std::uint64_t(high) << 32) | low;
#endif
  }
  return cpu_key(cpuid, xcr0);
#else
  return {};
#endif
}

std::string jit_detail::cpu_key(const Cpuid &cpuid, std::uint64_t xcr0) {
  const unsigned basic = cpuid(0, 0)[eax], extended = cpuid(0x80000000, 0)[eax];
  const auto present = [&](unsigned leaf, unsigned subleaf) {
    if (leaf >= 0x80000000)
      return leaf <= extended;
    // Leaves 7 and 0x24, the ones with a subleaf above 0, give their last
    // subleaf in subleaf 0's EAX.
    return leaf <= basic && (subleaf == 0 || cpuid(leaf, 0)[eax] >= subleaf);
  };
  std::string out;
  for (const auto &f : native_fields)
    out += std::to_string(present(f.leaf, f.subleaf) ? cpuid(f.leaf, f.subleaf)[f.reg] & f.mask : 0) + ",";
  const bool osxsave = basic >= 1 && (cpuid(1, 0)[ecx] & (1u << 27));
  out += std::to_string(osxsave ? xcr0 & native_xcr0 : 0);
  return out;
}

std::optional<std::string> jit_detail::host_cpu() {
#if defined(__x86_64__) || defined(_M_X64)
  // One thread visits every CPU any thread of this process could be moved
  // to, including the compiler's and the pool's, so the calling thread keeps
  // its affinity. A CPU it cannot visit makes the answer unknown.
  std::vector<std::string> keys;
  bool covered = true;
  std::thread([&] {
#ifdef __linux__
    const long configured = sysconf(_SC_NPROCESSORS_CONF);
    for (int cpu = 0; cpu < std::min<long>(configured, CPU_SETSIZE); ++cpu) {
      cpu_set_t one;
      CPU_ZERO(&one);
      CPU_SET(cpu, &one);
      // EINVAL: the CPU is offline or outside the process's cpuset.
      if (const int error = pthread_setaffinity_np(pthread_self(), sizeof one, &one); error == 0)
        keys.push_back(jit_detail::this_cpu_key());
      else if (error != EINVAL)
        covered = false;
    }
#elif defined(_WIN32)
    for (WORD group = 0; group < GetActiveProcessorGroupCount(); ++group)
      for (DWORD cpu = 0; cpu < GetActiveProcessorCount(group); ++cpu) {
        GROUP_AFFINITY one{};
        one.Group = group;
        one.Mask = KAFFINITY(1) << cpu;
        if (SetThreadGroupAffinity(GetCurrentThread(), &one, nullptr))
          keys.push_back(jit_detail::this_cpu_key());
        else
          covered = false;
      }
#else
    keys.push_back(jit_detail::this_cpu_key());
#endif
  }).join();
  if (!covered || keys.empty())
    return std::nullopt;
  for (const auto &key : keys)
    if (key != keys.front())
      return std::nullopt;
  return keys.front();
#else
  return std::string{};
#endif
}

static bool reads_other_files(std::string_view text) {
  auto word_char = [](char c) { return std::isalnum(static_cast<unsigned char>(c)) || c == '_'; };
  for (size_t at = 0; at < text.size();) {
    if (!word_char(text[at])) {
      ++at;
      continue;
    }
    const size_t end = std::find_if_not(text.begin() + at, text.end(), word_char) - text.begin();
    const auto word = text.substr(at, end - at);
    for (std::string_view directive : {"include", "include_next", "import", "embed", "incbin"})
      if (word == directive)
        return true;
    at = end;
  }
  return false;
}

static std::optional<std::string> cache_key(const fs::path &compiler, const ModuleSources &sources,
                                            const std::vector<fs::path> &args) {
  for (const auto &[name, text] : sources)
    if (reads_other_files(text))
      return std::nullopt;
  std::error_code ec;
  const auto file = fs::canonical(compiler, ec);
  const auto size = ec ? 0 : fs::file_size(file, ec);
  const auto modified = ec ? fs::file_time_type{} : fs::last_write_time(file, ec);
  if (ec)
    return std::nullopt;
  sha256::Sha256 digest;
  auto field = [&](const void *data, size_t bytes) {
    digest.update(std::to_string(bytes) + ":");
    digest.update(data, bytes);
  };
  auto text = [&](std::string_view s) { field(s.data(), s.size()); };
  auto path = [&](const fs::path &p) {
    field(p.native().data(), p.native().size() * sizeof(fs::path::value_type));
  };
  text("intellect-jit-2");
  text(INTELLECT_VERSION);
  text(host_architecture);
  text(scanned_cpu().value_or("cores differ"));
  // Links such as clang++ or ccache's clang resolve to one file but compile differently.
  path(compiler);
  path(file);
  text(std::to_string(size));
  // libc++ counts file time in __int128, which std::to_string does not accept.
  text(std::to_string(static_cast<long long>(modified.time_since_epoch().count())));
  for (const auto &arg : args)
    path(arg);
  for (const auto &[name, source] : sources) {
    text(name);
    text(source);
  }
  return digest.hex();
}

static std::string utf8(const fs::path &p) {
  const auto text = p.u8string();
  return {text.begin(), text.end()};
}

// clang, stopped by SIGABRT, ends its log with the function it was compiling.
static const std::string *stopped_stage(const fs::path &log, const StageNames &stages) {
  std::ifstream in(log, std::ios::binary);
  const std::string text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  auto word_char = [](char c) { return std::isalnum(static_cast<unsigned char>(c)) || c == '_'; };
  const std::string *found = nullptr;
  size_t found_at = 0;
  for (const auto &[symbol, description] : stages)
    for (size_t at = text.rfind(symbol); at != std::string::npos;
         at = at ? text.rfind(symbol, at - 1) : std::string::npos) {
      const size_t end = at + symbol.size();
      if ((at && word_char(text[at - 1])) || (end < text.size() && word_char(text[end])))
        continue;
      if (!found || at > found_at) {
        found = &description;
        found_at = at;
      }
      break;
    }
  return found;
}

static std::unique_ptr<process::Child> start_compiler(const fs::path &compiler,
                                                      const std::vector<fs::path> &args,
                                                      const fs::path &log, const JitOptions &options) {
  process::Request request{{utf8(compiler)}, process::Output::File, log};
  for (const auto &arg : args)
    request.argv.push_back(utf8(arg));
  request.timeout = options.compile_timeout;
  request.memory_limit = options.compile_memory_limit;
  request.report_grace = std::chrono::seconds(1);
#ifdef _WIN32
  request.directory = log.parent_path();
#else
  // The driver's temporary files and clang's crash reproducer then go with
  // the work directory, even when the compiler is killed.
  auto environment = process::current_environment();
  environment["TMPDIR"] = utf8(log.parent_path());
  request.environment = &environment;
#endif
  return std::make_unique<process::Child>(request);
}

static void finish_compiler(process::Child &child, const fs::path &output, const fs::path &log,
                            const fs::path &compiler, const std::string &what, const StageNames &stages) {
  const auto exit = child.wait();
  const bool status_allows_module = exit.success() || exit.kind == process::Exit::Kind::Unknown;
  if (!status_allows_module || !fs::is_regular_file(output)) {
    // A stopped compiler's log ends in its answer to SIGABRT, an internal
    // compiler error that is not one to report, so it stays out.
    if (exit.kind == process::Exit::Kind::TimedOut || exit.kind == process::Exit::Kind::MemoryLimit) {
      const auto *stage = stopped_stage(log, stages);
      fail("compiling " + (stage ? *stage : what) + " with '" + compiler.string() + "' " + exit.describe() +
           (exit.kind == process::Exit::Kind::MemoryLimit ? "; raise JitOptions::compile_memory_limit" : ""));
    }
    const auto diagnostics = read_log(log);
    fail("compiling " + what + " with '" + compiler.string() + "' " +
         (status_allows_module ? "produced no " + output.filename().string() : exit.describe()) +
         (diagnostics.empty() ? "" : ":\n" + diagnostics));
  }
}

// A child's wait is what enforces its timeout and memory limit.
static void wait_all(std::vector<std::unique_ptr<process::Child>> &children) {
  std::vector<std::future<process::Exit>> waits;
  for (auto &child : children)
    waits.push_back(std::async(std::launch::async, [&child] { return child->wait(); }));
  for (auto &wait : waits)
    wait.get();
}

// A compiler killed while it runs leaves its temporary files behind, so all
// have ended before any failure is reported.
static void compile_objects(const fs::path &compiler, const ModuleSources &sources, const fs::path &dir,
                            const JitOptions &options, const std::string &what, const StageNames &stages) {
  for (const auto &[name, text] : sources)
    write_file(dir / name, text);
  std::vector<std::unique_ptr<process::Child>> children;
  for (const auto &source : sources)
    children.push_back(start_compiler(compiler, object_args(source, dir), log_file(dir, source), options));
  wait_all(children);
  // C sources first: only they hold the clang guard, and a compiler that is
  // not clang may write no object for the others without saying why.
  for (bool c : {true, false})
    for (size_t i = 0; i < sources.size(); i++)
      if ((fs::path(sources[i].name).extension() == ".c") == c)
        finish_compiler(*children[i], object_file(dir, sources[i]), log_file(dir, sources[i]), compiler, what,
                        stages);
}

// The cache key names `sources`; a miss compiles `files()`, the same sources
// as one or more files.
using Files = std::function<ModuleSources()>;

static fs::path build_module(const fs::path &compiler, const ModuleSources &sources, const Files &files,
                             const fs::path &dir, const JitOptions &options,
                             const std::string &what, const StageNames &stages) {
  const auto module = module_file(dir);
  const auto &cache = options.compile_cache_directory;
  auto args = all_object_args(sources);
  const auto link = link_args(sources, {});
  args.insert(args.end(), link.begin(), link.end());
  const auto key = cache.empty() ? std::nullopt : cache_key(compiler, sources, args);
  if (key)
    if (const auto bytes = module_cache::load(cache, *key)) {
      write_file(module, *bytes);
      if (options.keep_artifacts)
        for (const auto &[name, text] : sources)
          write_file(dir / name, text);
      return module;
    }
  const auto compiled = files();
  compile_objects(compiler, compiled, dir, options, what, stages);
  const auto log = dir / "compiler.log";
  finish_compiler(*start_compiler(compiler, link_args(compiled, dir), log, options), module, log,
                  compiler, what, {});
  if (key)
    module_cache::store(cache, *key, module);
  return module;
}

// The object count, then each object's size and bytes.
static std::string pack(const std::vector<std::string> &objects) {
  std::string record = std::to_string(objects.size()) + "\n";
  for (const auto &object : objects)
    record += std::to_string(object.size()) + "\n" + object;
  return record;
}

static std::optional<std::uint64_t> number(std::string_view &record) {
  const auto newline = record.find('\n');
  if (newline == record.npos || newline == 0 || newline > 19 ||
      record.substr(0, newline).find_first_not_of("0123456789") != record.npos)
    return std::nullopt;
  const auto value = std::stoull(std::string(record.substr(0, newline)));
  record.remove_prefix(newline + 1);
  return value;
}

static std::optional<std::vector<std::string>> unpack(std::string_view record) {
  const auto count = number(record);
  if (!count || !*count)
    return std::nullopt;
  std::vector<std::string> objects;
  while (objects.size() < *count) {
    const auto size = number(record);
    if (!size)
      return std::nullopt;
    if (*size > record.size())
      return std::nullopt;
    objects.emplace_back(record.substr(0, *size));
    record.remove_prefix(*size);
  }
  if (!record.empty())
    return std::nullopt;
  return objects;
}

static std::unique_ptr<elf_loader::Image> link_in_memory(const std::vector<std::string> &names,
                                                         const std::vector<std::string> &objects) {
  std::vector<elf_loader::Object> named;
  for (size_t i = 0; i < objects.size(); i++)
    named.push_back({names[i], objects[i]});
  return std::make_unique<elf_loader::Image>(named);
}

static std::unique_ptr<elf_loader::Image> load_objects(const fs::path &compiler,
                                                       const ModuleSources &sources, const Files &files,
                                                       const fs::path &dir, const JitOptions &options,
                                                       const std::string &what, const StageNames &stages) {
  const auto &cache = options.compile_cache_directory;
  const auto key = cache.empty() ? std::nullopt : cache_key(compiler, sources, all_object_args(sources));
  if (key)
    if (const auto record = module_cache::load(cache, *key))
      if (const auto objects = unpack(*record)) {
        try {
          std::vector<std::string> names;
          for (size_t i = 0; i < objects->size(); i++)
            names.push_back(objects->size() == sources.size() ? object_file({}, sources[i]).string()
                                                              : "object-" + std::to_string(i) + ".o");
          auto image = link_in_memory(names, *objects);
          if (options.keep_artifacts) {
            for (const auto &[name, text] : sources)
              write_file(dir / name, text);
            for (size_t i = 0; i < objects->size(); i++)
              write_file(dir / names[i], (*objects)[i]);
          }
          return image;
        } catch (const elf_loader::Rejected &) {
        }
      }
  const auto compiled = files();
  compile_objects(compiler, compiled, dir, options, what, stages);
  std::vector<std::string> names, objects;
  for (const auto &source : compiled) {
    const auto object = object_file(dir, source);
    names.push_back(source.name);
    std::ifstream in(object, std::ios::binary);
    objects.emplace_back(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    if (!in)
      fail("cannot read '" + object.string() + "'");
  }
  auto image = link_in_memory(names, objects);
  if (key)
    module_cache::store_bytes(cache, *key, pack(objects));
  return image;
}

static std::mutex fallback_mutex;
static size_t fallbacks = 0;

size_t jit_detail::loader_fallbacks() {
  std::lock_guard lock(fallback_mutex);
  return fallbacks;
}

static ModuleSources clang_only(ModuleSources sources) {
  for (auto &[name, text] : sources)
    if (fs::path(name).extension() == ".c")
      text = std::string("#ifndef __clang__\n#error \"intellect's CPU JIT compiles with clang: ") +
             install_clang + "\"\n#endif\n" + text;
  return sources;
}

class CompiledModule {
public:
  CompiledModule(genType backend, const ModuleSources &unchecked, const Files &unchecked_files,
                 const JitOptions &options, const std::string &what, const StageNames &stages) {
    const auto sources = clang_only(unchecked);
    const Files files = [&] { return clang_only(unchecked_files()); };
    const auto compiler = jit_detail::compiler_path(options, backend);
    viz::run_detail("compilers", backend_name(backend), compiler.string());
    auto root = fs::absolute(options.work_root.empty() ? fs::temp_directory_path() : options.work_root);
    root.make_preferred();
    dir.create(root, options.keep_artifacts);
    std::string loader = "shared library";
    if (elf_loader::supported && !options.shared_library) {
      try {
        image = load_objects(compiler, sources, files, dir.path, options, what, stages);
        loader = "in memory";
      } catch (const elf_loader::Rejected &e) {
        std::lock_guard lock(fallback_mutex);
        viz::run_detail("loaders", "fallbacks",
                        std::to_string(++fallbacks) + ", the latest for " + backend_name(backend) + ": " + e.what());
      }
    }
    viz::run_detail("loaders", backend_name(backend), loader);
    if (!image)
      module.load(build_module(compiler, sources, files, dir.path, options, what, stages));
#ifndef _WIN32
    // The loaded module no longer needs its file, so a process that dies
    // before unloading it leaves nothing behind. Windows keeps a loaded DLL's
    // file locked.
    dir.remove();
#endif
  }

  RangeEntry symbol(const std::string &name) const {
    if (!image)
      return module.symbol(name);
    void *found = image->symbol(name);
    if (!found)
      fail("module does not export " + name);
    return std::bit_cast<RangeEntry>(found);
  }

private:
  WorkDir dir;
  std::unique_ptr<elf_loader::Image> image;
  NativeModule module;
};

// The IR intellect renders names nothing global but its kernel and the math
// functions it declares, so stages concatenate into one file when each
// declaration appears once in it. A program's stages share at most a file per
// CPU, as SplitC's C does, so its compilers and link line stay that few.
static ModuleSources llvm_files(const ModuleSources &stages) {
  size_t total = 0;
  for (const auto &stage : stages)
    total += stage.text.size();
  const size_t parts = std::min<size_t>(cpu_detail::available_cpus(), stages.size());
  ModuleSources files;
  std::unordered_set<std::string> declared;
  size_t done = 0;
  for (const auto &stage : stages) {
    if (files.empty() || (files.size() < parts && done * parts >= total * files.size())) {
      files.push_back({"program-" + std::to_string(files.size()) + ".ll", {}});
      declared.clear();
    }
    std::istringstream lines(stage.text);
    for (std::string line; std::getline(lines, line);)
      if (!line.starts_with("declare ") || declared.insert(line).second)
        files.back().text += line + '\n';
    done += stage.text.size();
  }
  return files;
}

struct jit_detail::ProgramModule::Impl {
  std::optional<CompiledModule> module;
  std::vector<std::vector<LoadedStage>> stages;
  std::vector<std::uint64_t> capture_ids;
};

jit_detail::ProgramModule::ProgramModule(
    std::span<const GeneratedKernel *const> kernels, const JitOptions &options)
    : impl(std::make_unique<Impl>()) {
  if (source_capture::on_unsupported) source_capture::on_unsupported("Program execution");
  if (options.compile_timeout.count() <= 0)
    reject("compile_timeout must be positive");
  if (!options.compile_memory_limit)
    reject("compile_memory_limit must be positive");
  if (kernels.empty())
    return;
  const genType backend = kernels[0] ? kernels[0]->backend : genType::C;
  std::unordered_set<std::string> symbols;
  std::vector<std::vector<StageCall>> calls;
  for (const auto *kernel : kernels) {
    if (!kernel || (kernel->backend != genType::C && kernel->backend != genType::LLVM) ||
        kernel->backend != backend || kernel->source.empty())
      reject("program stages require nonempty C source, or nonempty LLVM IR in every stage");
    insert_symbols(*kernel, symbols);
    calls.push_back(stage_calls(*kernel));
  }
  if (backend == genType::LLVM) {
    // IR cannot be renamed by the preprocessor, so each stage's kernel is
    // renamed as a single LLVM kernel's is, and one C file holds every entry.
    ModuleSources sources;
    std::string entries_text;
    std::vector<std::string> entries;
    StageNames stages;
    for (size_t k = 0; k < kernels.size(); k++) {
      const auto &kernel = *kernels[k];
      const auto base = "intellect_program_" + std::to_string(k);
      calls[k][0].callee = unique_symbol(base + "_kernel", symbols);
      entries.push_back(unique_symbol(base + "_entry_0", symbols));
      stages.emplace_back(calls[k][0].callee,
                          "kernel " + std::to_string(k) + " ('" + kernel.kernel_name + "') in the LLVM program");
      sources.push_back({base + ".ll", module_source(kernel, calls[k][0].callee)});
      entries_text += entry_source(kernel, calls[k], {entries.back()});
    }
    const SourceFile entries_file{"entries.c", entries_text};
    const Files files = [&, stage_ir = sources] {
      auto grouped = llvm_files(stage_ir);
      grouped.push_back(entries_file);
      return grouped;
    };
    sources.push_back(entries_file);
    impl->module.emplace(genType::LLVM, sources, files, options, "the LLVM program", stages);
    for (size_t k = 0; k < kernels.size(); k++)
      impl->stages.push_back({{impl->module->symbol(entries[k]), calls[k][0].iterations, calls[k][0].work}});
    for (const auto *kernel : kernels)
      impl->capture_ids.push_back(source_capture::compiled(*kernel));
    return;
  }
  SplitC program;
  std::vector<std::vector<std::string>> entries;
  StageNames stages;
  for (size_t k = 0; k < kernels.size(); k++) {
    const auto &kernel = *kernels[k];
    const auto base = "intellect_program_" + std::to_string(k);
    std::vector<std::pair<std::string, std::string>> renames{
        {kernel.kernel_name, unique_symbol(base + "_kernel", symbols)}};
    for (size_t s = 0; s < source_stages(kernel); s++)
      renames.emplace_back(stage_name(kernel.kernel_name, s),
                           unique_symbol(stage_name(base, s), symbols));
    const auto described = [&](size_t s) {
      return "stage " + std::to_string(s) + " of kernel " + std::to_string(k) + " ('" + kernel.kernel_name +
             "') in the C program";
    };
    for (size_t s = 0; s < source_stages(kernel); s++)
      stages.emplace_back(renames[s + 1].second, described(s));
    auto &stage_entries = entries.emplace_back();
    for (size_t s = 0; s < calls[k].size(); s++) {
      stage_entries.push_back(unique_symbol(base + "_entry_" + std::to_string(s), symbols));
      // clang inlines a stage into its entry, its only caller, and then names
      // the entry when stopped.
      if (calls[k][s].ranged)
        stages.emplace_back(stage_entries.back(), described(s));
    }
    std::string defines, undefines;
    for (const auto &[from, to] : renames) {
      defines += "#define " + from + " " + to + "\n";
      undefines += "#undef " + from + "\n";
    }
    program.add(defines, kernel.source, kernel, calls[k], "\n" + entry_source(kernel, calls[k], stage_entries),
                undefines + "\n");
  }
  impl->module.emplace(genType::C, ModuleSources{{"program.c", program.whole()}},
                       [&] { return program.files("program"); }, options, "the C program", stages);
  for (size_t k = 0; k < kernels.size(); k++) {
    auto &loaded = impl->stages.emplace_back();
    for (size_t s = 0; s < calls[k].size(); s++)
      loaded.push_back({impl->module->symbol(entries[k][s]), calls[k][s].iterations, calls[k][s].work});
  }
  for (const auto *kernel : kernels)
    impl->capture_ids.push_back(source_capture::compiled(*kernel));
}

jit_detail::ProgramModule::~ProgramModule() noexcept = default;

void jit_detail::ProgramModule::run(size_t stage, float **arguments) const {
  const auto &loaded = impl->stages.at(stage);
  const auto id = impl->capture_ids[stage];
  source_capture::Profile profile(source_capture::Kind::Stage, id, id);
  for (const auto &range : loaded)
    cpu_detail::run(range, arguments);
}

struct JitKernel::Impl {
  Impl(genType backend, const ModuleSources &sources, const Files &files, const JitOptions &options,
       const std::string &what, const StageNames &stages)
      : module(backend, sources, files, options, what, stages) {}

  CompiledModule module;
  GeneratedKernel kernel;
  std::vector<LoadedStage> stages;
  mutable source_capture::Token capture;
  using Replacement =
      std::variant<std::span<const float>, std::shared_ptr<const Tensor>>;
  std::vector<std::optional<Replacement>> replacements;
  mutable std::vector<std::vector<float>> scratch;
  mutable std::vector<float *> arguments;

  const void *input_data(size_t i) const {
    const BufferBinding &b = kernel.bindings[i];
    const auto &r = replacements[i];
    if (!r)
      return kernel_detail::input_bytes(b, b.input, "jit", "retained input").data();
    if (auto *values = std::get_if<std::span<const float>>(&*r))
      return values->data();
    return kernel_detail::input_bytes(b, std::get<std::shared_ptr<const Tensor>>(*r), "jit",
                                      "replacement input")
        .data();
  }
};

JitKernel::JitKernel(std::unique_ptr<Impl> impl) : impl(std::move(impl)) {}
JitKernel::~JitKernel() noexcept = default;
JitKernel::JitKernel(JitKernel &&) noexcept = default;
JitKernel &JitKernel::operator=(JitKernel &&) noexcept = default;

const JitKernel::Impl &JitKernel::checked() const {
  if (!impl)
    throw std::logic_error("jit: JitKernel was moved from");
  return *impl;
}

JitKernel JitKernel::compile(const std::shared_ptr<Tensor> &output,
                             const GenerateOptions &generate_options,
                             const JitOptions &options, std::source_location where) {
  source_capture::Site site(where);
  return compile(generate(output, generate_options), options);
}

JitKernel JitKernel::compile(GeneratedKernel kernel, const JitOptions &options,
                             std::source_location where) {
  source_capture::Site site(where);
  validate_kernel(kernel);
  auto calls = stage_calls(kernel);
  if (options.compile_timeout.count() <= 0)
    reject("compile_timeout must be positive");
  if (!options.compile_memory_limit)
    reject("compile_memory_limit must be positive");
  std::unordered_set<std::string> symbols;
  insert_symbols(kernel, symbols);
  const auto internal = unique_symbol("intellect_jit_kernel", symbols);
  if (kernel.cpu_stages.empty())
    calls[0].callee = internal;
  std::vector<std::string> entries;
  for (size_t s = 0; s < calls.size(); s++)
    entries.push_back(unique_symbol("intellect_jit_entry_" + std::to_string(s), symbols));
  StageNames stages;
  for (size_t s = 0; s < source_stages(kernel); s++)
    stages.emplace_back(stage_name(kernel.kernel_name, s), "stage " + std::to_string(s) +
                                                               " of the C kernel '" + kernel.kernel_name + "'");
  const char *extension = kernel.backend == genType::C      ? ".c"
                          : kernel.backend == genType::LLVM ? ".ll"
                                                            : ".s";
  const SourceFile entry{"entry.c", entry_source(kernel, calls, entries)};
  const ModuleSources sources{{std::string("kernel") + extension, module_source(kernel, internal)}, entry};
  SplitC split;
  split.add({}, sources[0].text, kernel, calls, {}, {});
  const Files files = [&] {
    if (kernel.backend != genType::C)
      return sources;
    auto parts = split.files("kernel");
    parts.push_back(entry);
    return parts;
  };
  auto impl = std::make_unique<Impl>(kernel.backend, sources, files, options,
                                     "the " + backend_name(kernel.backend) + " kernel '" + kernel.kernel_name + "'",
                                     stages);
  for (size_t s = 0; s < calls.size(); s++)
    impl->stages.push_back({impl->module.symbol(entries[s]), calls[s].iterations, calls[s].work});
  impl->replacements.resize(kernel.bindings.size());
  impl->scratch.resize(kernel.bindings.size());
  impl->arguments.resize(kernel.bindings.size());
  for (const auto &b : kernel.bindings)
    if (b.role == BufferRole::Scratch && b.numel) {
      auto &buffer = impl->scratch[b.argument_index];
      buffer.resize(b.numel);
      impl->arguments[b.argument_index] = buffer.data();
    }
  impl->capture.id = source_capture::compiled(kernel);
  impl->kernel = std::move(kernel);
  return JitKernel(std::move(impl));
}

const GeneratedKernel &JitKernel::generated() const { return checked().kernel; }

static const BufferBinding &input_binding(const GeneratedKernel &k,
                                          size_t argument_index) {
  if (argument_index >= k.bindings.size())
    reject("argument index " + std::to_string(argument_index) +
           " is out of range for " + std::to_string(k.bindings.size()) +
           " bindings");
  const BufferBinding &b = k.bindings[argument_index];
  if (b.role != BufferRole::Input)
    reject("argument " + std::to_string(argument_index) + " is the " +
           binding_name(b) + ", only inputs can be bound");
  return b;
}

void JitKernel::bind_input(size_t argument_index,
                           std::span<const float> values) {
  checked();
  const BufferBinding &b = input_binding(impl->kernel, argument_index);
  if (b.storage != StorageType::F32)
    reject(binding_name(b) + " is stored as " + storage_name(b.storage) +
           ", so it takes a Tensor of that storage, not float values");
  if (values.size() != b.numel)
    reject("replacement for " + binding_name(b) + " has " +
           std::to_string(values.size()) + " elements, expected " +
           std::to_string(b.numel));
  if (!values.data() && b.numel)
    reject("replacement for " + binding_name(b) + " has no storage");
  impl->replacements[argument_index] = values;
}

void JitKernel::bind_input(size_t argument_index,
                           std::shared_ptr<const Tensor> input) {
  checked();
  const BufferBinding &b = input_binding(impl->kernel, argument_index);
  kernel_detail::input_bytes(b, input, "jit", "replacement input");
  impl->replacements[argument_index] = std::move(input);
}

void JitKernel::reset_inputs() {
  checked();
  for (auto &r : impl->replacements)
    r.reset();
}

void JitKernel::run_into(std::span<float> output) const {
  const Impl &k = checked();
  if (source_capture::on_run && !k.capture.sampled) {
    source_capture::on_run(k.capture, this, [](const void *object, std::span<float> values) {
      static_cast<const JitKernel *>(object)->run_into(values);
    }, output);
    return;
  }
  source_capture::Profile profile(source_capture::Kind::Kernel, k.capture.id, k.capture.id);
  const auto &bindings = k.kernel.bindings;
  const BufferBinding &out = bindings.back();
  if (output.size() != out.numel)
    reject("output span has " + std::to_string(output.size()) +
           " elements, expected " + std::to_string(out.numel));
  if (!output.data() && out.numel)
    reject("output span has no storage");

  auto &args = k.arguments;
  for (size_t i = 0; i + 1 < bindings.size(); i++) {
    const BufferBinding &b = bindings[i];
    if (b.role != BufferRole::Input)
      continue;
    const void *data = k.input_data(i);
    if (bytes_overlap(data, b.byte_size, output.data(), out.byte_size))
      reject("output span overlaps " + binding_name(b));
    args[i] = b.numel ? static_cast<float *>(const_cast<void *>(data)) : nullptr;
  }
  args.back() = out.numel ? output.data() : nullptr;
  for (const auto &stage : k.stages)
    cpu_detail::run(stage, args.data());
}

std::vector<float> JitKernel::run() const {
  std::vector<float> output(checked().kernel.bindings.back().numel);
  run_into(output);
  return output;
}
