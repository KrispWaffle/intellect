#include "runtime/cpu_pool.hpp"
#include "runtime/elf_loader.hpp"
#include "runtime/jit.hpp"
#include "runtime/jit_internal.hpp"
#include "runtime/module_cache.hpp"
#include "support/check.hpp"
#include "support/poison.hpp"
#include "support/reference.hpp"
#include "support/stage_log.hpp"
#include "support/sha256.hpp"
#include "frontend/nn.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <bit>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#ifndef _WIN32
#include <atomic>
#include <cerrno>
#include <csignal>
#include <sys/wait.h>
#include <unistd.h>
#endif
#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#endif

namespace fs = std::filesystem;
namespace {
void equal(const std::vector<float> &a, const std::vector<float> &b) {
  check(a.size() == b.size(), "result size");
  for (size_t i = 0; i < a.size(); ++i)
    check((std::isnan(a[i]) && std::isnan(b[i])) ||
          (a[i] == b[i] && (a[i] != 0 || std::signbit(a[i]) == std::signbit(b[i]))),
          "numeric mismatch at " + std::to_string(i));
}
size_t entries(const fs::path &p) {
  return fs::exists(p) ? static_cast<size_t>(std::distance(fs::directory_iterator(p), fs::directory_iterator{})) : 0;
}
size_t input_index(const GeneratedKernel &g, const std::shared_ptr<Tensor> &t) {
  for (const auto &b : g.bindings) if (b.input == t) return b.argument_index;
  throw std::runtime_error("missing input binding");
}
void backend(genType type, const JitOptions &opts) {
  GenerateOptions go; go.backend = type;
  auto a = tensor({2, 1}, {2, 5});
  auto b = tensor({1, 3}, {1, 3, 7});
  auto graph = a + b;
  auto kernel = JitKernel::compile(graph, go, opts);
#ifdef _WIN32
  check(entries(opts.work_root) == 1, "a loaded DLL keeps its work directory");
#else
  check(entries(opts.work_root) == 0, "a loaded module leaves no work directory");
#endif
  equal(kernel.run(), {3,5,9,6,8,12});
  equal(kernel.run(), {3,5,9,6,8,12});
  auto x = tensor({2,3}, {1,2,3,4,5,6});
  auto y = tensor({3,2}, {2,1,3,2,4,3});
  auto composed = sum(matmul(x + tensor(1.0f), y), {1}) + tensor(2.0f);
  auto mixed = JitKernel::compile(composed, go, opts);
  check(std::any_of(mixed.generated().bindings.begin(), mixed.generated().bindings.end(),
        [](const auto &v) { return v.role == BufferRole::Scratch; }), "mixed graph requires scratch");
  auto ref = host_binary('+', host_reduce(host_matmul(
      host_binary('+', {{2,3},{1,2,3,4,5,6}}, host_scalar(1)),
      {{3,2},{2,1,3,2,4,3}}), ReduceKind::Sum, {1}, false), host_scalar(2));
  equal(mixed.run(), ref.values);
  std::vector<float> other{-3, 0.5f, 8, 2, -7, 1};
  auto other_ref = host_binary('+', host_reduce(host_matmul(
      host_binary('+', {{2,3},other}, host_scalar(1)),
      {{3,2},{2,1,3,2,4,3}}), ReduceKind::Sum, {1}, false), host_scalar(2));
  mixed.bind_input(input_index(mixed.generated(), x), std::span<const float>(other));
  equal(run_poisoned(mixed, "mixed with other input"), other_ref.values);
  mixed.reset_inputs();
  equal(run_poisoned(mixed, "mixed after reset"), ref.values);
  for (const auto &binding : mixed.generated().bindings)
    if (binding.role==BufferRole::Scratch) {
      std::vector<float> replacement(binding.numel);
      rejects([&]{ mixed.bind_input(binding.argument_index, std::span<const float>(replacement)); },
              "scratch binding is not an input");
    }
  auto scalar = JitKernel::compile(sum(a), go, opts);
  equal(scalar.run(), {7});
  auto empty = JitKernel::compile(tensor({0,3}, {}) + b, go, opts);
  equal(empty.run(), {}); empty.run_into({});
  auto dot = JitKernel::compile(matmul(tensor({0}, {}), tensor({0}, {})), go, opts);
  equal(run_poisoned(dot, "empty dot"), {0});
  auto nan = JitKernel::compile(mean(tensor({0}, {})), go, opts);
  check(std::isnan(nan.run().at(0)), "empty mean NaN");
  std::shared_ptr<Tensor> many = tensor({2}, {1,2});
  std::vector<float> expected{1,2};
  for (int i=2; i<=9; ++i) {
    many = many + tensor({2}, {float(i),float(i+1)});
    expected[0] += float(i); expected[1] += float(i+1);
  }
  auto wide = JitKernel::compile(many, go, opts);
  check(wide.generated().bindings.size() > 7, "pointer-table arity");
  equal(wide.run(), expected);
}

struct ParallelCase {
  std::string name;
  std::shared_ptr<Tensor> graph;
  std::optional<HostTensor> reference;
  float tolerance = 0;
  bool splits = true;
};

std::vector<ParallelCase> parallel_cases() {
  std::vector<ParallelCase> cases;
  auto matmul_case = [&](std::string name, int m, int k, int n) {
    HostTensor a{{m, k}, pattern(size_t(m) * k, 3)}, b{{k, n}, pattern(size_t(k) * n, 5)};
    cases.push_back({name, matmul(tensor(a.shape, a.values), tensor(b.shape, b.values)),
                     host_matmul(a, b)});
  };
  matmul_case("matmul", 96, 80, 72);
  matmul_case("matmul below block thresholds", 100, 30, 90);
  matmul_case("matmul in 4-output blocks", 70, 64, 37);
  matmul_case("matmul in 8-output blocks", 41, 256, 520);
  {
    HostTensor x{{64, 96}, pattern(64 * 96, 11)}, w{{96, 80}, pattern(96 * 80, 13)},
        bias{{80}, pattern(80, 17)};
    auto ref = host_binary('+', host_matmul(x, w), bias);
    for (auto &v : ref.values) v = v > 0 ? v : 0.0f;
    cases.push_back({"bias and relu", relu(matmul(tensor(x.shape, x.values), tensor(w.shape, w.values)) +
                                           tensor(bias.shape, bias.values)),
                     ref});
  }
  {
    HostTensor x{{256, 512}, pattern(256 * 512, 19)};
    cases.push_back({"softmax", nn::softmax(tensor(x.shape, x.values), 1), host_softmax(x, 1, false),
                     1e-6f});
  }
  cases.push_back({"layer norm",
                   nn::layer_norm(tensor({256, 384}, pattern(256 * 384, 23)), {384},
                                  tensor({384}, pattern(384, 29)), tensor({384}, pattern(384, 31))),
                   std::nullopt});
  {
    HostTensor x{{200000}, pattern(200000, 37)};
    cases.push_back({"sum to one output", sum(tensor(x.shape, x.values)),
                     host_reduce_all(x, ReduceKind::Sum), 0, false});
  }
  {
    HostTensor table{{2000, 48}, pattern(2000 * 48, 41)}, ids{{700}, {}};
    for (int i = 0; i < 700; ++i)
      ids.values.push_back(i % 97 == 5 ? -1.0f : i % 89 == 3 ? 2000.5f : float((i * 53) % 2000));
    cases.push_back({"gather", gather(tensor(table.shape, table.values), tensor(ids.shape, ids.values)),
                     host_gather(table, ids, 0)});
  }
  {
    HostTensor table{{16, 300, 32}, pattern(16 * 300 * 32, 61)}, ids{{400}, {}},
        values{{16, 400, 32}, pattern(16 * 400 * 32, 43)};
    for (int i = 0; i < 400; ++i) ids.values.push_back(float((i * 7) % 300));
    cases.push_back({"scatter_add",
                     scatter_add(tensor(table.shape, table.values), tensor(ids.shape, ids.values),
                                 tensor(values.shape, values.values), 1),
                     host_scatter(table, ids, values, 1, true)});
  }
  {
    HostTensor a{{8, 96, 64, 1}, pattern(8 * 96 * 64, 53)}, b{{8, 1, 64, 72}, pattern(8 * 64 * 72, 59)};
    cases.push_back({"sum of products in output lanes",
                     sum(tensor(a.shape, a.values) * tensor(b.shape, b.values), {2}),
                     host_reduce(host_binary('*', a, b), ReduceKind::Sum, {2}, false)});
  }
  {
    HostTensor x{{300, 400}, pattern(300 * 400, 47)};
    cases.push_back({"random draws", tensor(x.shape, x.values) +
                                         stateless_uniform(tensor({1}, {0.625f}), x.shape, 3),
                     host_binary('+', x, host_uniform(0.625f, 3, x.shape))});
  }
  return cases;
}

void parallel_kernels(const JitOptions &opts, const fs::path &root) {
  const auto log = root / "stage-log.txt";
  const unsigned default_threads = cpu_threads();
  const auto cases = parallel_cases();
  const auto split_cases = [] {
    HostSplitSums split;
    return parallel_cases();
  }();
  for (size_t n = 0; n < cases.size(); ++n) {
    const auto &c = cases[n];
    for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
      GenerateOptions go;
      go.schedule = mode;
      const auto g = generate(c.graph, go);
      const std::string tag = c.name + "/" + std::to_string(static_cast<int>(mode));
      auto k = JitKernel::compile(g, opts);
      set_cpu_threads(1);
      const auto serial = run_poisoned(k, tag + " on one thread");
      set_cpu_threads(8);
      equal(run_poisoned(k, tag + " on eight threads"), serial);
      const bool split = std::any_of(g.plan.stages.begin(), g.plan.stages.end(), [](const auto &s) {
        return loop_nest(s).partials() > 1;
      });
      if (c.name == "sum of products in output lanes")
        check((mode != ScheduleMode::Baseline) ==
                  (loop_nest(g.plan.stages.back()).lanes() == 8 &&
                   g.cpu_stages.back().iterations == 8 * 96 * 72 / 8),
              tag + ": lanes outside Baseline");
      if (const auto &reference = split ? split_cases[n].reference : c.reference) {
        check(reference->values.size() == serial.size(), tag + ": reference size");
        for (size_t i = 0; i < serial.size(); ++i)
          check(host_matches(serial[i], reference->values[i], c.tolerance),
                tag + ": host reference at " + std::to_string(i));
      }
      if (mode != ScheduleMode::Default) continue;
      auto logged = g;
      log_stages(logged, log);
      auto observed = JitKernel::compile(logged, opts);
      for (unsigned threads : {8u, 1u}) {
        set_cpu_threads(threads);
        fs::remove(log);
        equal(observed.run(), serial);
        auto split = check_stage_log(read_stage_log(log), stage_names(g), tag);
        if (cpu_threads() == 1 || !c.splits)
          check(split.ranges == 1 && split.threads == 1, tag + ": runs whole on one thread");
        else
          check(split.ranges >= 2, tag + ": a large stage runs as several ranges");
      }
    }
  }
  set_cpu_threads(0);
  check(cpu_threads() == default_threads, "0 restores the default thread count");

  auto big = generate(matmul(tensor({192, 192}, pattern(192 * 192, 3)),
                             tensor({192, 192}, pattern(192 * 192, 5))));
  log_stages(big, log, 60);
  auto k = JitKernel::compile(big, opts);
  set_cpu_threads(4);
  fs::remove(log);
  k.run();
  const auto calls = read_stage_log(log);
  check(check_stage_log(calls, stage_names(big), "large stage").threads >= 2 || cpu_threads() == 1,
        "a large stage runs on several threads");
#ifndef _WIN32
  if (const pid_t child = fork(); child == 0) {
    bool several = false;
    try {
      fs::remove(log);
      k.run();
      several = check_stage_log(read_stage_log(log), stage_names(big), "forked child").threads >= 2 ||
                cpu_threads() == 1;
    } catch (...) {
    }
    std::_Exit(several ? 0 : 1);
  } else {
    int status = 0;
    check(child > 0 && waitpid(child, &status, 0) == child && WIFEXITED(status) &&
              WEXITSTATUS(status) == 0,
          "a forked child runs a large stage on several threads");
  }
#endif
  set_cpu_threads(std::numeric_limits<unsigned>::max());
  fs::remove(log);
  k.run();
  check(check_stage_log(read_stage_log(log), stage_names(big), "-1 threads").threads <= default_threads,
        "set_cpu_threads(-1) runs a stage on at most every CPU");
  check(cpu_threads() == default_threads, "set_cpu_threads(-1) means every CPU");
  {
    auto plain = generate(matmul(tensor({192, 192}, pattern(192 * 192, 3)),
                                 tensor({192, 192}, pattern(192 * 192, 5))));
    std::vector<JitKernel> kernels;
    for (int i = 0; i < 4; ++i) kernels.push_back(JitKernel::compile(plain, opts));
    set_cpu_threads(1);
    const auto expected = kernels[0].run();
    set_cpu_threads(8);
    std::vector<std::vector<float>> results(kernels.size());
    {
      std::vector<std::jthread> callers;
      for (size_t i = 0; i < kernels.size(); ++i)
        callers.emplace_back([&, i] {
          for (int run = 0; run < 10; ++run) results[i] = kernels[i].run();
        });
    }
    for (const auto &r : results) equal(r, expected);
  }
  auto missing = calls;
  missing.pop_back();
  rejects([&] { check_stage_log(missing, stage_names(big), "missing range"); }, "missing range");
  auto two = stage_names(big);
  two.emplace_back("second", calls.size());
  auto overlapping = calls;
  for (int i = 0; i < static_cast<int>(calls.size()); ++i)
    overlapping.push_back({"second", i, i + 1, 1, 0, 1});
  rejects([&] { check_stage_log(overlapping, two, "overlap"); }, "stage overlapping the previous one");
  set_cpu_threads(0);
  fs::remove(log);
}

std::vector<fs::path> records(const fs::path &cache) {
  std::vector<fs::path> found;
  for (const auto &e : fs::directory_iterator(cache))
    if (e.is_regular_file() && e.path().filename().string().size() == 64) found.push_back(e.path());
  return found;
}
std::string read_bytes(const fs::path &p) {
  std::ifstream in(p, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), {}};
}
void write_bytes(const fs::path &p, const std::string &bytes) {
  std::ofstream(p, std::ios::binary) << bytes;
}
bool ran_compiler(const fs::path &dir) {
  for (const auto &e : fs::directory_iterator(dir))
    if (e.path().extension() == ".log") return true;
  return false;
}
bool has_file(const fs::path &dir, const std::string &stem) {
  for (const auto &e : fs::directory_iterator(dir))
    if (e.path().stem() == stem) return true;
  return false;
}
fs::path only_directory(const fs::path &root) {
  check(entries(root) == 1, "one kept work directory");
  return fs::directory_iterator(root)->path();
}

#ifndef _WIN32
std::atomic<int> reaped{0};
void reap_children(int) {
  const int saved = errno;
  while (waitpid(-1, nullptr, WNOHANG) > 0) ++reaped;
  errno = saved;
}

// A host that ignores SIGCHLD, or reaps every child in a handler, takes the
// compiler's exit status before the JIT asks for it. Compiling must still
// work, and a failed compile must still say why.
void reaped_compiler(const JitOptions &opts, const fs::path &clang) {
  auto plus = generate(tensor({3}, {1, 2, 3}) + tensor(2.0f));
  auto bad = plus;
  bad.source = "this is not valid C !!!";
  bad.cpu_stages.clear();
  struct sigaction ignore{}, reap{}, old{};
  ignore.sa_handler = SIG_IGN;
  sigemptyset(&ignore.sa_mask);
  reap.sa_handler = reap_children;
  sigemptyset(&reap.sa_mask);
  reap.sa_flags = SA_RESTART;
  check(sigaction(SIGCHLD, &ignore, &old) == 0, "ignore SIGCHLD");
  struct Restore {
    struct sigaction old;
    ~Restore() { sigaction(SIGCHLD, &old, nullptr); }
  } restore{old};
  equal(run_poisoned(JitKernel::compile(plus, opts), "compiled with SIGCHLD ignored"), {3, 4, 5});
  auto message = rejects([&] { JitKernel::compile(bad, opts); }, "bad source with SIGCHLD ignored");
  check(message.find("error") != std::string::npos, "compiler diagnostic with SIGCHLD ignored: " + message);
  // clang waits for its own subprograms, which an inherited SIG_IGN prevents.
  if (!clang.empty()) {
    auto with_clang = opts;
    with_clang.compiler = clang;
    equal(run_poisoned(JitKernel::compile(plus, with_clang), "clang with SIGCHLD ignored"), {3, 4, 5});
  }

  check(sigaction(SIGCHLD, &reap, nullptr) == 0, "reap children in a SIGCHLD handler");
  // The JIT blocks in waitpid on its compiler, so the handler reaps it only
  // when the handler runs first: a few percent of compiles on a busy machine.
  reaped = 0;
  for (int attempt = 0; attempt < 200 && reaped == 0; ++attempt)
    equal(run_poisoned(JitKernel::compile(plus, opts), "compiled beside a reaping handler"), {3, 4, 5});
  check(reaped > 0, "the handler reaped a compiler");
  reaped = 0;
  message = rejects([&] { JitKernel::compile(bad, opts); }, "bad source beside a reaping handler");
  check(message.find("error") != std::string::npos, "compiler diagnostic beside a reaping handler: " + message);
}
#endif

#if defined(__GLIBC__) && (__GLIBC__ > 2 || __GLIBC_MINOR__ >= 34)
void inherited_descriptors(JitOptions opts, const fs::path &root) {
  struct Pipe {
    int fds[2]{-1, -1};
    ~Pipe() {
      for (int fd : fds)
        if (fd >= 0) close(fd);
    }
  } inheritable;
  check(pipe(inheritable.fds) == 0, "an inheritable pipe");
  const auto probe = root / "descriptor probe cc";
  std::ofstream(probe) << "#!/bin/sh\nif [ -e /proc/self/fd/" << inheritable.fds[1]
                       << " ]; then echo inherited descriptor >&2; exit 1; fi\nexec '"
                       << fs::absolute(opts.compiler).string() << "' \"$@\"\n";
  fs::permissions(probe, fs::perms::owner_all);
  check(std::system(("'" + probe.string() + "' --version >/dev/null 2>&1").c_str()) != 0,
        "the probe sees a descriptor that a shell inherits");
  opts.compiler = probe;
  auto plus = generate(tensor({3}, {1, 2, 3}) + tensor(2.0f));
  equal(run_poisoned(JitKernel::compile(plus, opts), "compiled without inherited descriptors"), {3, 4, 5});
  fs::remove(probe);
}
#endif

#ifndef _WIN32
void work_directories(JitOptions opts, const fs::path &root) {
  auto plus = generate(tensor({3}, {1, 2, 3}) + tensor(2.0f));
  auto kept = opts;
  kept.keep_artifacts = true;
  kept.work_root = root / "kept";
  fs::remove_all(kept.work_root);
  equal(run_poisoned(JitKernel::compile(plus, kept), "kept artifacts"), {3, 4, 5});
  check(entries(kept.work_root) == 1, "one kept work directory");
  const auto perms = fs::directory_iterator(kept.work_root)->status().permissions();
  check((perms & fs::perms::all) == fs::perms::owner_all, "a work directory only its owner can enter");
  fs::remove_all(kept.work_root);

  opts.work_root = root / "shared";
  fs::create_directories(opts.work_root);
  fs::permissions(opts.work_root, fs::perms::all);
  const auto message = rejects<std::invalid_argument>([&] { JitKernel::compile(plus, opts); },
                                                      "a root anyone may rename entries in");
  check(message.find("lets other users replace its entries") != std::string::npos, "shared root diagnostic: " + message);
  check(entries(opts.work_root) == 0, "a refused root gets no work directory");
  fs::permissions(opts.work_root, fs::perms::all | fs::perms::sticky_bit);
  equal(run_poisoned(JitKernel::compile(plus, opts), "a sticky shared root"), {3, 4, 5});
  fs::remove_all(opts.work_root);
}
#endif

#if !defined(_WIN32) && !defined(__APPLE__)
void default_cache_directory() {
  auto saved = [](const char *name) -> std::optional<std::string> {
    const char *value = std::getenv(name);
    return value ? std::optional<std::string>(value) : std::nullopt;
  };
  const auto xdg = saved("XDG_CACHE_HOME"), home = saved("HOME");
  setenv("HOME", "/home/someone", 1);
  setenv("XDG_CACHE_HOME", "/var/cache/someone", 1);
  check(JitOptions{}.compile_cache_directory == "/var/cache/someone/intellect/jit",
        "the default cache follows an absolute XDG_CACHE_HOME");
  setenv("XDG_CACHE_HOME", "relative", 1);
  check(default_jit_cache_directory() == "/home/someone/.cache/intellect/jit",
        "a relative XDG_CACHE_HOME falls back to HOME");
  unsetenv("XDG_CACHE_HOME");
  unsetenv("HOME");
  check(JitOptions{}.compile_cache_directory.empty(), "no cache directory disables the default cache");
  if (xdg) setenv("XDG_CACHE_HOME", xdg->c_str(), 1);
  if (home) setenv("HOME", home->c_str(), 1);
}
#endif

// A performance core of an Intel Core i7-12700, and an efficiency core that
// differs where hybrid CPUs' cores do: Processor Trace's ECX bit 31 (the
// i7-12700), WBNOINVD (a Core Ultra 9 285H's low-power cores), the hybrid
// core type, the APIC ID and the cache and topology leaves.
using Leaves = std::map<std::pair<unsigned, unsigned>, std::array<unsigned, 4>>;
const Leaves p_core{
    {{0, 0}, {0x20, 0x756e6547, 0x6c65746e, 0x49656e69}},
    {{1, 0}, {0x90672, 0x00800800, 0x7ffafbff, 0xbfebfbff}},
    {{4, 0}, {0x1c004121, 0x01c0003f, 0x3f, 0}},
    {{7, 0}, {2, 0x239c27eb, 0x98c027ac, 0xfc1cc410}},
    {{7, 1}, {0x00400810, 0, 0, 0}},
    {{0xB, 0}, {1, 2, 0x100, 0x08}},
    {{0xD, 1}, {0xf, 0x670, 0x1900, 0}},
    {{0x14, 0}, {1, 0x5f, 7, 0}},
    {{0x19, 0}, {7, 0x14, 3, 0}},
    {{0x1A, 0}, {0x40000001, 0, 0, 0}},
    {{0x1F, 0}, {1, 2, 0x100, 0x08}},
    {{0x80000000, 0}, {0x80000008, 0, 0, 0}},
    {{0x80000001, 0}, {0, 0, 0x121, 0x2c100800}},
    {{0x80000008, 0}, {0x3027, 1u << 9, 0, 0}},
};

jit_detail::Cpuid cpuid_of(const Leaves &leaves) {
  return [leaves](unsigned leaf, unsigned subleaf) {
    const auto at = leaves.find({leaf, subleaf});
    return at == leaves.end() ? std::array<unsigned, 4>{} : at->second;
  };
}

void cpu_key_bits() {
  constexpr std::uint64_t avx_state = 0x207;
  const auto key = jit_detail::cpu_key(cpuid_of(p_core), avx_state);
  auto e_core = p_core;
  e_core[{1, 0}][1] = 0x20800800;
  e_core[{4, 0}] = {0x1c004121, 0x01c0003f, 0x7f, 0};
  e_core[{0xB, 0}][3] = 0x20;
  e_core[{0x14, 0}][2] |= 1u << 31;
  e_core[{0x1A, 0}][0] = 0x20000001;
  e_core[{0x1F, 0}][3] = 0x20;
  e_core[{0x80000008, 0}][1] = 0;
  check(jit_detail::cpu_key(cpuid_of(e_core), avx_state) == key,
        "cores that differ outside what -march=native reads give one key");
  auto stepping = p_core;
  stepping[{1, 0}][0] = 0x90675;
  check(jit_detail::cpu_key(cpuid_of(stepping), avx_state) == key, "the stepping is not in the key");
  auto no_avx2 = p_core;
  no_avx2[{7, 0}][1] &= ~(1u << 5);
  check(jit_detail::cpu_key(cpuid_of(no_avx2), avx_state) != key, "a core without AVX2 gives another key");
  auto avx512 = p_core;
  avx512[{7, 0}][1] |= 1u << 16;
  check(jit_detail::cpu_key(cpuid_of(avx512), avx_state | 0xe0) != jit_detail::cpu_key(cpuid_of(p_core), avx_state | 0xe0),
        "a core with AVX-512 gives another key");
  check(jit_detail::cpu_key(cpuid_of(p_core), 0x3) != key, "an OS that saves no AVX state gives another key");
  auto beyond = p_core;
  beyond[{0x24, 0}] = {0, 2, 0, 0};
  check(jit_detail::cpu_key(cpuid_of(beyond), avx_state) == key, "a leaf above the last one is not read");
  const auto passes = [](bool agree, bool registers_32, const char *flag) {
    const auto args = jit_detail::c_target_args(agree, registers_32);
    return std::find(args.begin(), args.end(), flag) != args.end();
  };
  check(!passes(false, true, "-march=native") && !passes(false, false, "-march=native") &&
            !passes(false, false, "-mtune=generic"),
        "C compiles for the base ISA when cores differ");
  for (const bool agree : {false, true})
    for (const bool registers_32 : {false, true})
      check(passes(agree, registers_32, "-fno-unroll-loops") && passes(agree, registers_32, "-mllvm") &&
                passes(agree, registers_32, "-slp-vectorize-hor=false"),
            "C compiles without loop unrolling and without SLP horizontal reductions");
#if defined(__x86_64__) || defined(_M_X64)
  check(passes(true, true, "-march=native") && !passes(true, true, "-mtune=generic"),
        "C compiles with -march=native and its tuning on an AVX-512 host whose cores agree");
  check(passes(true, false, "-march=native") && passes(true, false, "-mtune=generic"),
        "C compiles with -march=native -mtune=generic without AVX-512");
#endif
}

void host_cpu_key() {
  const auto here = jit_detail::host_cpu();
#if defined(__x86_64__) && defined(__linux__)
  // What every CPU reports, read here one CPU at a time, decides the answer:
  // one key, or none where two CPUs differ.
  cpu_set_t allowed;
  check(sched_getaffinity(0, sizeof allowed, &allowed) == 0, "read the CPUs the process may use");
  std::set<std::string> seen;
  for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu)
    if (CPU_ISSET(cpu, &allowed))
      std::thread([&] {
        cpu_set_t one;
        CPU_ZERO(&one);
        CPU_SET(cpu, &one);
        check(pthread_setaffinity_np(pthread_self(), sizeof one, &one) == 0, "pin a thread to one CPU");
        seen.insert(jit_detail::this_cpu_key());
      }).join();
  check(!seen.empty(), "the process may use a CPU");
  std::cout << "JIT: " << (here ? "one CPU key on every core" : "cores differ, C compiles without -march=native")
            << "\n";
  if (seen.size() == 1)
    check(here == *seen.begin(), "every CPU reports the CPU the cache key records");
  else
    check(!here, "CPUs that differ in what -march=native reads give no key");
#elif defined(__x86_64__) || defined(_M_X64)
  check(here && !here->empty(), "the cache key records an x86-64 CPU");
#endif
}

void sha256_digests() {
  check(sha256::text("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "SHA-256 of nothing");
  sha256::Sha256 split;
  split.update(std::string_view("ab"));
  split.update(std::string_view());
  split.update(std::string_view("c"));
  check(split.hex() == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        "SHA-256 of abc across updates, one of them empty");
}

void compile_cache(JitOptions opts, const fs::path &root, const fs::path &sleeper) {
  opts.compile_cache_directory = root / "compile cache & ; $()";
  const auto &cache = opts.compile_cache_directory;
  fs::remove_all(cache);
  auto keep = opts; keep.keep_artifacts = true;
  auto plus = generate(tensor({3}, {1, 2, 3}) + tensor(2.0f));
  plus.cpu_stages.clear();
  auto minus = plus;
  minus.source = "void " + minus.kernel_name +
                 "(float *a, float *out) { for (int i = 0; i < 3; ++i) out[i] = a[i] - 2.0f; }";

  equal(run_poisoned(JitKernel::compile(plus, opts), "plus on a miss"), {3, 4, 5});
  auto stored = records(cache);
  check(stored.size() == 1, "a miss stores one record");
  const auto plus_record = stored[0];
  equal(run_poisoned(JitKernel::compile(minus, opts), "minus on a miss"), {-1, 0, 1});
  stored = records(cache);
  check(stored.size() == 2, "another source stores another record");
  const auto minus_record = stored[0] == plus_record ? stored[1] : stored[0];

  fs::copy_file(minus_record, plus_record, fs::copy_options::overwrite_existing);
  equal(run_poisoned(JitKernel::compile(plus, keep), "plus from minus's record"), {-1, 0, 1});
  const auto kept = only_directory(opts.work_root);
  const auto kept_source = read_bytes(kept / "kernel.c");
  check(kept_source.starts_with("#ifndef __clang__\n") &&
            kept_source.ends_with("#endif\n#define kernel intellect_jit_kernel\n" + plus.source),
        "a hit writes the kernel source, which the module defines under its internal name");
  check(fs::exists(kept / "entry.c") &&
            (elf_loader::supported ? fs::exists(kept / "kernel.o") && fs::exists(kept / "entry.o")
                                   : has_file(kept, "module")),
        "a hit writes the entry and what it loads");
  check(!ran_compiler(kept), "a hit starts no compiler");
  fs::remove_all(kept);
  equal(run_poisoned(JitKernel::compile(plus, opts), "plus hit without keep_artifacts"), {-1, 0, 1});
  check(entries(opts.work_root) == 0, "a hit's work directory is removed on unload");

  fs::remove(plus_record);
  equal(run_poisoned(JitKernel::compile(plus, opts), "plus rebuilt"), {3, 4, 5});
  const auto good = read_bytes(plus_record);
  const auto header = good.find('\n', good.find('\n') + 1) + 1;
  const auto other = read_bytes(minus_record);
  const std::pair<const char *, std::string> damaged[] = {
      {"a truncated record", good.substr(0, good.size() / 2)},
      {"an empty record", ""},
      {"a record whose digest does not match", good.substr(0, header) + other.substr(header)},
  };
  for (const auto &[what, damage] : damaged) {
    write_bytes(plus_record, damage);
    equal(run_poisoned(JitKernel::compile(plus, opts), what), {3, 4, 5});
    check(fs::exists(plus_record) && read_bytes(plus_record) != damage, std::string(what) + " is replaced");
  }
  fs::remove(plus_record);
  fs::create_directories(plus_record / "occupied");
  equal(run_poisoned(JitKernel::compile(plus, opts), "a directory at the record"), {3, 4, 5});
  for (const auto &e : fs::directory_iterator(cache))
    check(!e.path().filename().string().starts_with(".tmp-"), "a dropped store leaves no temporary file");
  fs::remove_all(plus_record);
  equal(run_poisoned(JitKernel::compile(plus, opts), "plus stored again"), {3, 4, 5});

  auto slow = opts;
  slow.compiler = root / ("cache " + sleeper.filename().string());
  fs::copy_file(sleeper, slow.compiler, fs::copy_options::overwrite_existing);
  slow.compile_timeout = std::chrono::milliseconds(200);
  rejects([&] { JitKernel::compile(plus, slow); }, "another compiler misses the record");
  fs::remove(slow.compiler);
#ifndef _WIN32
  auto alias = opts;
  alias.compiler = root / "cache compiler alias";
  fs::remove(alias.compiler);
  fs::create_symlink(fs::canonical(opts.compiler), alias.compiler);
  const auto before = records(cache).size();
  equal(run_poisoned(JitKernel::compile(plus, alias), "plus through a compiler alias"), {3, 4, 5});
  check(records(cache).size() == before + 1, "a compiler alias has its own record");
  fs::remove(alias.compiler);
#endif

  const auto coefficient_h = root / "cache coefficient.h";
  auto included = plus;
  included.source = "#include \"" + coefficient_h.generic_string() + "\"\nvoid " + included.kernel_name +
                    "(float *a, float *out) { for (int i = 0; i < 3; ++i) out[i] = a[i] + COEFFICIENT; }";
  const auto stored_before = records(cache).size();
  for (const auto &[coefficient, expected] :
       {std::pair<const char *, std::vector<float>>{"2.0f", {3, 4, 5}}, {"5.0f", {6, 7, 8}}}) {
    write_bytes(coefficient_h, std::string("#define COEFFICIENT ") + coefficient + "\n");
    equal(run_poisoned(JitKernel::compile(included, opts), "a source that includes a header"), expected);
  }
  check(records(cache).size() == stored_before, "a source that includes a file is not cached");
  fs::remove(coefficient_h);
  for (const char *name : {"embedding_lookup", "included_bias", "imported", "incbins"}) {
    GenerateOptions named;
    named.kernel_name = name;
    auto lookup = generate(tensor({3}, {1, 2, 3}) + tensor(2.0f), named);
    lookup.cpu_stages.clear();
    const auto before = records(cache).size();
    equal(run_poisoned(JitKernel::compile(lookup, opts), name), {3, 4, 5});
    check(records(cache).size() == before + 1, std::string(name) + " names no directive and is cached");
  }

  auto off = keep; off.compile_cache_directory.clear();
  for (int build = 0; build < 2; ++build) {
    equal(run_poisoned(JitKernel::compile(plus, off), "plus without the cache"), {3, 4, 5});
    const auto compiled = only_directory(opts.work_root);
    check(ran_compiler(compiled), "an empty compile_cache_directory always compiles");
    fs::remove_all(compiled);
  }

  auto times = generate(tensor({3}, {1, 2, 3}) * tensor(3.0f));
  auto shared = opts; shared.compile_cache_directory = root / "shared compile cache";
  fs::remove_all(shared.compile_cache_directory);
  std::vector<std::vector<float>> results(8);
  std::vector<std::exception_ptr> errors(8);
  {
    std::vector<std::jthread> builders;
    for (size_t i = 0; i < results.size(); ++i)
      builders.emplace_back([&, i] {
        try { results[i] = JitKernel::compile(times, shared).run(); }
        catch (...) { errors[i] = std::current_exception(); }
      });
  }
  for (size_t i = 0; i < results.size(); ++i) {
    if (errors[i]) std::rethrow_exception(errors[i]);
    equal(results[i], {3, 6, 9});
  }
  check(records(shared.compile_cache_directory).size() == 1, "concurrent builds of one source store one record");
  check(entries(shared.compile_cache_directory) == 1, "concurrent stores leave no temporary file");
  fs::remove_all(shared.compile_cache_directory);

#ifndef _WIN32
  auto trimmed = opts; trimmed.compile_cache_directory = root / "trimmed compile cache";
  const auto &dir = trimmed.compile_cache_directory;
  fs::remove_all(dir);
  fs::create_directories(dir);
  const auto now = fs::file_time_type::clock::now();
  auto old_file = [&](const fs::path &p, std::uintmax_t size, int hours) {
    write_bytes(p, "");
    fs::resize_file(p, size);
    fs::last_write_time(p, now - std::chrono::hours(hours));
  };
  std::vector<fs::path> big;
  for (int i = 0; i < 5; ++i) {
    big.push_back(dir / (std::string(63, '0') + char('a' + i)));
    old_file(big.back(), std::uintmax_t{150} << 20, 5 - i);
  }
  old_file(dir / "unrelated.bin", std::uintmax_t{600} << 20, 9);
  old_file(dir / ".tmp-crashed", 0, 2);
  old_file(dir / ".tmp-writing", 0, 0);
  old_file(dir / "0123456789abcdef.ptx-cache", 64, 0);
  old_file(dir / "notes.ptx-cache", 64, 9);
  fs::create_directory(dir / ".tmp-1f-2b3c-4");
  old_file(dir / ".tmp-1f-2b3c-4" / "entry", 64, 2);
  fs::last_write_time(dir / ".tmp-1f-2b3c-4", now - std::chrono::hours(2));
  fs::create_directory(dir / ".tmp-unrelated");
  old_file(dir / ".tmp-unrelated" / "entry", 64, 2);
  fs::last_write_time(dir / ".tmp-unrelated", now - std::chrono::hours(2));
  fs::copy_file(plus_record, dir / plus_record.filename());
  fs::last_write_time(dir / plus_record.filename(), now - std::chrono::hours(10));
  equal(run_poisoned(JitKernel::compile(plus, trimmed), "plus hit before trimming"), {3, 4, 5});
  equal(run_poisoned(JitKernel::compile(times, trimmed), "a store that trims"), {3, 6, 9});
  check(!fs::exists(big[0]) && !fs::exists(big[1]), "trimming removes the least recently used records");
  check(fs::exists(big[2]) && fs::exists(big[3]) && fs::exists(big[4]), "trimming stops within the limit");
  check(fs::exists(dir / plus_record.filename()), "a hit marks its record used");
  std::uintmax_t total = 0;
  for (const auto &r : records(dir)) total += fs::file_size(r);
  check(records(dir).size() == 5 && total <= std::uintmax_t{512} << 20, "records total at most 512 MiB");
  check(fs::exists(dir / "unrelated.bin"), "trimming keeps files that are not records");
  check(!fs::exists(dir / ".tmp-crashed") && fs::exists(dir / ".tmp-writing"),
        "trimming removes only stale temporary files");
  check(!fs::exists(dir / "0123456789abcdef.ptx-cache") && !fs::exists(dir / ".tmp-1f-2b3c-4"),
        "trimming removes the old PTX cache's entries and stale temporary directories");
  check(fs::exists(dir / "notes.ptx-cache"), "trimming keeps other .ptx-cache names");
  check(fs::exists(dir / ".tmp-unrelated" / "entry"),
        "trimming deletes an entry only from the old PTX cache's temporary directories");
  fs::remove_all(dir);
#endif
  fs::remove_all(cache);
}
void same_bits(const std::vector<float> &a, const std::vector<float> &b, const std::string &what) {
  check(a.size() == b.size(), what + " size");
  for (size_t i = 0; i < a.size(); ++i)
    check(std::bit_cast<std::uint32_t>(a[i]) == std::bit_cast<std::uint32_t>(b[i]),
          what + " differs at " + std::to_string(i));
}

void loaders_agree(const JitOptions &opts, const fs::path &clang) {
  std::vector<float> values{0.0f, -0.0f, 1e-40f, 1e-30f, 0.5f, 88.5f, -100.0f, 1e30f,
                            std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                            std::numeric_limits<float>::quiet_NaN()};
  for (int i = 0; i < 64; ++i) values.push_back(-6.0f + 0.1875f * static_cast<float>(i));
  std::vector<float> exponents(values.size());
  for (size_t i = 0; i < values.size(); ++i) exponents[i] = -3.0f + 0.25f * static_cast<float>(i % 25);
  const int n = static_cast<int>(values.size());
  const auto x = tensor({n}, values), y = tensor({n}, exponents);
  const std::pair<const char *, std::shared_ptr<Tensor>> calls[] = {
      {"intellect_expf", exp(x)},  {"intellect_logf", log(x)},     {"sqrtf", sqrt(x)},
      {"fabsf", abs(x)},           {"intellect_tanhf", tanh(x)},   {"intellect_erff", erf(x)},
      {"powf", pow(x, y)}, {"intellect_sinf", sin(x)}, {"intellect_cosf", cos(x)}};
  std::vector<std::pair<genType, JitOptions>> backends{{genType::C, opts}};
#if defined(__x86_64__) && !defined(__APPLE__) && !defined(_WIN32)
  backends.push_back({genType::ASM, opts});
#endif
  if (!clang.empty()) {
    auto with_clang = opts;
    with_clang.compiler = clang;
    backends.push_back({genType::LLVM, with_clang});
  }
  for (const auto &[type, options] : backends)
    for (const auto &[name, graph] : calls) {
      GenerateOptions go;
      go.backend = type;
      const bool assembly_renders = std::string_view(name) == "fabsf" || std::string_view(name) == "sqrtf";
      if (type == genType::ASM && !assembly_renders)
        continue;
      const auto kernel = generate(graph, go);
      const std::string what = std::string(name) + " in a " +
                               (type == genType::C ? "C" : type == genType::ASM ? "assembly" : "LLVM") + " kernel";
      if (type == genType::C)
        check(kernel.source.find(name) != std::string::npos, what + " calls " + name);
      auto linked = options;
      linked.shared_library = true;
      same_bits(run_poisoned(JitKernel::compile(kernel, options), what),
                run_poisoned(JitKernel::compile(kernel, linked), what + " from a shared library"), what);
    }
}

void in_memory_loading(const JitOptions &opts, const fs::path &root) {
  const auto plus = generate(tensor({3}, {1, 2, 3}) + tensor(2.0f));
  auto keep = opts;
  keep.keep_artifacts = true;
  auto files = [&] {
    const auto dir = only_directory(opts.work_root);
    std::set<std::string> names;
    for (const auto &e : fs::directory_iterator(dir)) names.insert(e.path().filename().string());
    fs::remove_all(dir);
    return names;
  };
  equal(run_poisoned(JitKernel::compile(plus, keep), "a kept in-memory build"), {3, 4, 5});
  check(files() == std::set<std::string>{"entry.c", "entry.log", "entry.o", "kernel.c", "kernel.log", "kernel.o"},
        "an in-memory build compiles an object per source and links no module");
  auto linked = keep;
  linked.shared_library = true;
  equal(run_poisoned(JitKernel::compile(plus, linked), "a kept shared library"), {3, 4, 5});
  check(files() == std::set<std::string>{"compiler.log", "entry.c", "entry.log", "entry.o", "kernel.c",
                                         "kernel.log", "kernel.o", "module.so"},
        "shared_library links the objects into a module in the work directory");

  const auto fallbacks = jit_detail::loader_fallbacks();
  GenerateOptions assembly;
  assembly.backend = genType::ASM;
  auto unknown_relocation = generate(tensor({3}, {1, 2, 3}) + tensor(2.0f), assembly);
  unknown_relocation.source += "\n.section .data.rel.ro,\"aw\"\n.p2align 3\n.reloc ., R_X86_64_SIZE64, " +
                    unknown_relocation.kernel_name + "\n.quad 0\n";
  equal(run_poisoned(JitKernel::compile(unknown_relocation, keep), "a kernel with an unknown relocation"), {3, 4, 5});
  check(jit_detail::loader_fallbacks() == fallbacks + 1, "an unknown relocation falls back to the system loader");
  const auto fell_back = files();
  check(fell_back.count("module.so") && fell_back.count("kernel.o"),
        "the fallback links a module after the loader refuses the object");

  auto cached = opts;
  cached.compile_cache_directory = root / "object cache";
  const auto &cache = cached.compile_cache_directory;
  fs::remove_all(cache);
  auto cached_keep = cached;
  cached_keep.keep_artifacts = true;
  auto shared = cached_keep;
  shared.shared_library = true;
  equal(run_poisoned(JitKernel::compile(plus, shared), "a shared library on a miss"), {3, 4, 5});
  files();
  equal(run_poisoned(JitKernel::compile(plus, cached_keep), "objects beside a shared library's record"), {3, 4, 5});
  check(files().count("kernel.log") && records(cache).size() == 2,
        "a shared library's record is never loaded as objects");
  equal(run_poisoned(JitKernel::compile(plus, cached_keep), "objects on a hit"), {3, 4, 5});
  check(!files().count("kernel.log"), "objects come from their record on a hit");

  fs::remove_all(cache);
  equal(run_poisoned(JitKernel::compile(plus, cached), "objects stored"), {3, 4, 5});
  const auto key = records(cache).at(0).filename().string();
  const auto good = module_cache::load(cache, key).value();
  const auto count = good.find('\n') + 1;
  const auto first = good.find('\n', count) + 1;
  const auto one_object = good.substr(0, first + std::stoull(good.substr(count, first - count)));
  auto wrong_machine = good;
  wrong_machine[first + 18] = 3;
  for (const auto &[what, damage] : {std::pair<std::string, std::string>{"a record that holds no objects", "garbage"},
                                     {"a record of one object", one_object},
                                     {"a record whose object is for another machine", wrong_machine}}) {
    module_cache::store_bytes(cache, key, damage);
    equal(run_poisoned(JitKernel::compile(plus, cached_keep), what), {3, 4, 5});
    check(files().count("kernel.log"), what + " is compiled again");
    check(module_cache::load(cache, key) == good, what + " is replaced");
  }
  check(jit_detail::loader_fallbacks() == fallbacks + 1, "a damaged record never falls back to the system loader");
  fs::remove_all(cache);
}
}

void split_kernel(const JitOptions &opts) {
  nn::manual_seed(29);
  auto x = nn::uniform({16, 64}), w = nn::uniform({64, 48});
  const auto staged = generate(nn::softmax(relu(matmul(x, w)), 1) + mean(x, {1}, true));
  check(staged.cpu_stages.size() >= 4, "the kernel has several stages");
  for (bool shared : {false, true}) {
    auto kept = opts;
    kept.keep_artifacts = true;
    kept.shared_library = shared;
    const std::string what = shared ? "a split kernel's shared library" : "a split kernel";
    const auto split = run_poisoned(JitKernel::compile(staged, kept), what);
    size_t files = 0;
    const auto dir = only_directory(opts.work_root);
    for (const auto &entry : fs::directory_iterator(dir))
      files += entry.path().stem().string().starts_with("kernel-") && entry.path().extension() == ".c";
    fs::remove_all(dir);
    check(cpu_detail::available_cpus() == 1 ? files == 0 : files >= 2, what + " compiles as several files");
    auto whole = staged;
    whole.cpu_stages.clear();
    same_bits(split, run_poisoned(JitKernel::compile(whole, opts), "the kernel compiled whole"),
              what + " gives the bits of the kernel compiled whole");
  }
  for (const char *state : {"static float shared_by_stages;\n", "  static int shared_by_stages = 5;\n",
                            "static int shared_by_stages __attribute__((used));\n"}) {
    auto stateful = staged;
    stateful.source = state + stateful.source;
    auto kept = opts;
    kept.keep_artifacts = true;
    same_bits(run_poisoned(JitKernel::compile(stateful, kept), "a kernel with file-scope state"),
              run_poisoned(JitKernel::compile(staged, opts), "the kernel without it"),
              "a kernel with file-scope state runs as generated");
    const auto dir = only_directory(opts.work_root);
    check(fs::exists(dir / "kernel.c") && !fs::exists(dir / "kernel-0.c"),
          std::string("a kernel with file-scope state compiles as one file: ") + state);
    fs::remove_all(dir);
  }
}

void memory_limit(JitOptions opts, const fs::path &hog) {
  using namespace std::chrono_literals;
  check(JitOptions{}.compile_memory_limit == default_compile_memory_limit() &&
            default_compile_memory_limit() > 0 && default_compile_memory_limit() <= std::uint64_t{16} << 30,
        "the default compile memory limit is positive and at most 16 GiB");
  const auto cc = opts.compiler;
  opts.compiler = hog;
  const auto staged = generate(nn::softmax(tensor({2, 3}, {1, 2, 3, 4, 5, 6}), 1));
  check(staged.cpu_stages.size() >= 2, "the kernel has several stages");
  const auto names_stage = [&](const std::string &message) {
    return message.starts_with("jit: compiling stage ") &&
           message.find(" of the C kernel '" + staged.kernel_name + "' with") != std::string::npos;
  };
  auto limited = opts;
  limited.compile_memory_limit = std::uint64_t{256} << 20;
  auto message = rejects<std::runtime_error>([&] { JitKernel::compile(staged, limited); },
                                             "a compile over its memory limit");
  check(message.find("used more than its 256 MiB memory limit; raise JitOptions::compile_memory_limit") !=
                std::string::npos && message.find("timed out") == std::string::npos,
        "the error names the memory limit and the option that raises it: " + message);
  check(message.find("Running pass") == std::string::npos, "a stopped compiler's report stays out: " + message);
#ifndef _WIN32
  check(names_stage(message), "the error names the stage the compiler reported: " + message);
#endif
  message = rejects<std::runtime_error>([&] { JitKernel::compile(staged, opts); }, "the hog under the default limit");
  const bool in_memory = elf_loader::supported && !opts.shared_library;
  check(message.find("produced no kernel") != std::string::npos, "the default limit leaves 384 MiB: " + message);
  auto slow = opts;
  slow.compile_timeout = 700ms;
  message = rejects<std::runtime_error>([&] { JitKernel::compile(staged, slow); }, "a compile past its timeout");
  check(message.find("timed out after 700 ms") != std::string::npos && message.find("used more than") == std::string::npos,
        "the timeout error says it timed out: " + message);
#ifndef _WIN32
  check(names_stage(message), "the timeout error names the stage: " + message);
#endif
  auto zero = opts;
  zero.compile_memory_limit = 0;
  rejects_exactly<std::invalid_argument>([&] { JitKernel::compile(staged, zero); }, "a zero compile memory limit",
                                         "jit:");
  check(entries(opts.work_root) == 0, "stopped compiles leave no work directory");
#ifndef _WIN32
  if (in_memory) {
    const auto split = opts.work_root.parent_path() / "entry hog cc";
    std::ofstream(split) << "#!/bin/sh\ncase \"$*\" in *entry.c*) exec '" << hog.string() << "' \"$@\";; esac\n"
                         << "sleep 3\nexec '" << fs::absolute(cc).string() << "' \"$@\"\n";
    fs::permissions(split, fs::perms::owner_all);
    auto entry_only = limited;
    entry_only.compiler = split;
    message = rejects<std::runtime_error>([&] { JitKernel::compile(staged, entry_only); },
                                          "an entry compile over its limit beside a slower kernel compile");
    check(message.find("used more than its 256 MiB memory limit") != std::string::npos,
          "the entry's compiler is held to the limit while the kernel's still runs: " + message);
    fs::remove(split);
    check(entries(opts.work_root) == 0, "a stopped entry compile leaves no work directory");
  }
#endif
}

int main(int argc, char **argv) {
  static_assert(!std::is_copy_constructible_v<JitKernel>);
  static_assert(std::is_nothrow_move_constructible_v<JitKernel>);
  try {
    fs::path root, cc, clang, sleeper, hog;
    bool required=false;
    for (int i=1;i<argc;++i) {
      std::string a=argv[i];
      if (a=="--require-llvm") required=true;
      else if (i+1<argc && a=="--work-root") root=argv[++i];
      else if (i+1<argc && a=="--cc") cc=argv[++i];
      else if (i+1<argc && a=="--clang") clang=argv[++i];
      else if (i+1<argc && a=="--sleeper") sleeper=argv[++i];
      else if (i+1<argc && a=="--hog") hog=argv[++i];
      else throw std::runtime_error("unknown/incomplete argument: " + a);
    }
    check(!root.empty() && !cc.empty() && !sleeper.empty() && !hog.empty(), "required test arguments");
    root=fs::absolute(root); fs::remove_all(root); fs::create_directories(root);
    JitOptions opts; opts.compiler=cc; opts.work_root=root / "native tests & shell ; $()";
    opts.compile_cache_directory.clear();
    fs::create_directories(opts.work_root);
    backend(genType::C, opts);
    backend(genType::ASM, opts);
    parallel_kernels(opts, root);
    // The stage log's _Thread_local needs the system loader's thread-local storage.
    const auto stage_logs = jit_detail::loader_fallbacks();
    check((stage_logs > 0) == elf_loader::supported, "stage-logged kernels fall back to a shared library");
#ifndef _WIN32
    reaped_compiler(opts, clang);
#endif
#if defined(__GLIBC__) && (__GLIBC__ > 2 || __GLIBC_MINOR__ >= 34)
    inherited_descriptors(opts, root);
#endif
#ifndef _WIN32
    work_directories(opts, root);
#endif
    if (!clang.empty()) { auto llvm=opts; llvm.compiler=clang; backend(genType::LLVM,llvm); }
    else check(!required, "required LLVM compiler absent");
    {
      auto graph=tensor({3},{1,2,3})+tensor(2.0f);
      for (const char *name : {"args", "end"}) {
        GenerateOptions named; named.kernel_name=name;
        auto whole=generate(graph,named);
        whole.cpu_stages.clear();
        equal(run_poisoned(JitKernel::compile(std::move(whole),opts),
                           std::string("C kernel named ")+name),{3,4,5});
      }
      if (!clang.empty()) {
        auto llvm=opts; llvm.compiler=clang;
        GenerateOptions named; named.backend=genType::LLVM; named.kernel_name="begin";
        equal(run_poisoned(JitKernel::compile(graph,named,llvm),"LLVM kernel named begin"),{3,4,5});
      }
    }
    check(entries(opts.work_root)==0, "backend module unload cleanup");
    {
      auto noop = generate(matmul(tensor({0}, {}), tensor({0}, {})));
      std::string params;
      for (size_t i = 0; i < noop.bindings.size(); ++i) params += (i ? ", float *a" : "float *a") + std::to_string(i);
      noop.source = "void " + noop.kernel_name + "(" + params + ") {}\n";
      noop.cpu_stages.clear();
      auto k = JitKernel::compile(std::move(noop), opts);
      equal(k.run(), {0});
      rejects([&] { run_poisoned(k, "no-op kernel"); }, "no-op kernel output poison");
    }
    {
      auto whole = generate(tensor({3}, {1, 2, 3}) + tensor(2.0f));
      check(whole.bindings.size() == 2, "whole-entry kernel has one input");
      whole.cpu_stages.clear();
      whole.source = "void " + whole.kernel_name +
                     "(float *a, float *out) { for (int i = 0; i < 3; ++i) out[i] = a[i] * 10.0f; }";
      auto k = JitKernel::compile(std::move(whole), opts);
      equal(run_poisoned(k, "C kernel without cpu_stages"), {10, 20, 30});
    }
    auto a=tensor({3}, {1,2,3});
    auto graph=a+tensor(2.0f);
    GenerateOptions go;
    {
      auto k=JitKernel::compile(graph,go,opts);
      auto idx=input_index(k.generated(),a);
      std::vector<float> values{7,8,9};
      k.bind_input(idx,std::span<const float>(values));
      equal(k.run(),{9,10,11}); values[1]=20; equal(k.run(),{9,22,11});
      rejects([&]{ k.run_into(std::span<float>(values)); },"borrowed overlap");
      rejects([&]{ k.run_into(std::span<float>(values.data()+1,2)); },"short output");
      rejects([&]{ k.bind_input(idx,std::span<const float>(values.data(),2)); },"short input");
      rejects([&]{ k.bind_input(k.generated().bindings.size(),std::span<const float>(values)); },"invalid index");
      rejects([&]{ k.bind_input(k.generated().bindings.back().argument_index,std::span<const float>(values)); },"output binding");
      rejects([&]{ k.bind_input(idx,tensor({1,3},{1,2,3})); },"wrong shape");
      rejects([&]{ k.bind_input(idx,std::shared_ptr<const Tensor>{}); },"null Tensor binding");
      std::vector<float> overlapping{1,2,3,4};
      k.bind_input(idx,std::span<const float>(overlapping.data(),3));
      rejects([&]{ k.run_into(std::span<float>(overlapping.data()+1,3)); },"partial output overlap");
      k.reset_inputs();
      auto replacement=tensor({3},{4,5,6}); std::weak_ptr<Tensor> weak=replacement;
      k.bind_input(idx,replacement); replacement.reset(); check(!weak.expired(),"replacement retained");
      equal(k.run(),{6,7,8});
      { auto retained=weak.lock(); retained->shape={1,3};
        rejects([&]{ k.run(); },"replacement owner mutation"); retained->shape={3}; }
      k.reset_inputs(); check(weak.expired(),"replacement released");
      equal(k.run(),{3,4,5});
      rejects([&]{ k.run_into(a->values()); },"original overlap");
      a->shape={1,3}; rejects([&]{ k.run(); },"owner shape mutation"); a->shape={3};
      auto moved=std::move(k); equal(moved.run(),{3,4,5});
      rejects([&]{ k.run(); },"moved run"); rejects([&]{ k.generated(); },"moved generated");
      rejects([&]{ k.reset_inputs(); },"moved reset");
      rejects([&]{ k.bind_input(idx,std::span<const float>(values)); },"moved bind");
      rejects([&]{ k.run_into(values); },"moved run_into");
      auto other=JitKernel::compile(graph,go,opts); other=std::move(moved); equal(other.run(),{3,4,5});
    }
    check(entries(opts.work_root)==0,"move unload cleanup");
    { auto d=opts; d.compiler.clear(); auto k=JitKernel::compile(graph,go,d); equal(k.run(),{3,4,5}); }
#ifndef _WIN32
    {
      const auto not_clang=opts.work_root.parent_path()/"not clang";
      // Like GCC, it writes no object for LLVM IR and exits 0.
      std::ofstream(not_clang) << "#!/bin/sh\ncase \"$*\" in *.ll*) exit 0;; esac\nexec '"
                               << fs::absolute(cc).string() << "' -U__clang__ \"$@\"\n";
      fs::permissions(not_clang,fs::perms::owner_all);
      auto d=opts; d.compiler=not_clang;
      for (auto backend : {genType::C, genType::LLVM}) {
        auto g=go; g.backend=backend;
        const auto message=rejects<std::runtime_error>([&]{ JitKernel::compile(graph,g,d); },"a compiler that is not clang");
        check(message.find("intellect's CPU JIT compiles with clang: install clang")!=std::string::npos,
              "the error says to install clang: "+message);
      }
      fs::remove(not_clang);
    }
#endif
    { auto d=opts; d.compiler.clear(); auto lg=go; lg.backend=genType::LLVM; auto k=JitKernel::compile(graph,lg,d); equal(k.run(),{3,4,5}); }
    auto generated=generate(graph);
    auto mutant=generated;
    mutant.source="void " + mutant.kernel_name + "(float *a, float *out) { for(int i=0;i<3;++i) out[i]=a[i]-2.0f; }";
    mutant.cpu_stages.clear();
    { auto wrong=JitKernel::compile(mutant,opts);
      rejects([&]{ equal(wrong.run(),{3,4,5}); },"numeric negative control"); }
    {
      auto edited=generated;
      edited.source.insert(edited.source.rfind('}'), "  output[0] = 99.0f;\n");
      auto message=rejects_exactly<std::invalid_argument>([&]{ JitKernel::compile(edited,opts); },
                                                          "an edited entry with cpu_stages", "jit:");
      check(message.find("clear cpu_stages") != std::string::npos, "edited entry diagnostic says how to run it");
      edited.cpu_stages.clear();
      equal(run_poisoned(JitKernel::compile(edited,opts),"edited entry without cpu_stages"),{99,4,5});
    }
    auto bad=generated; bad.source="this is not valid C !!!"; bad.cpu_stages.clear();
    auto diagnostic=rejects([&]{ JitKernel::compile(bad,opts); },"bad source");
    check(diagnostic.size()>20,"compiler diagnostic detail");
    auto missing=opts; missing.compiler=root/"nonexistent compiler &.exe";
    rejects([&]{ JitKernel::compile(generated,missing); },"missing compiler");
    auto foreign=go; foreign.backend=genType::ASM;
    foreign.x86_abi=native_x86_abi==X86ABI::Windows ? X86ABI::SystemV : X86ABI::Windows;
    rejects([&]{ JitKernel::compile(graph,foreign,opts); },"foreign ASM ABI");
    check(generated.cpu_stages.size()==1 && generated.cpu_stages[0].iterations==3,"one stage of 3 iterations");
    for (int mutation=0;mutation<16;++mutation) {
      auto g=generated;
      if (mutation==0) g.bindings[0].numel++;
      if (mutation==1) g.bindings[0].byte_size++;
      if (mutation==2) g.bindings[0].argument_index++;
      if (mutation==3) g.bindings[0].shape={1,3};
      if (mutation==4) g.bindings.back().role=BufferRole::Input;
      if (mutation==5) g.cpu_stages.push_back(g.cpu_stages[0]);
      if (mutation==6) g.cpu_stages[0].work=std::numeric_limits<double>::quiet_NaN();
      if (mutation==7) g.backend=genType::LLVM;
      if (mutation==8) g.cpu_stages[0].work=std::numeric_limits<double>::infinity();
      if (mutation==9) g.cpu_stages[0].work=-1;
      if (mutation==10) g.cpu_stages[0].iterations=0;
      if (mutation==11) g.cpu_stages[0].iterations=2;
      if (mutation==12) g.cpu_stages[0].iterations=1;
      if (mutation==13) g.cpu_stages[0].buffers={1};
      if (mutation==14) g.cpu_stages[0].buffers={0,0,1};
      if (mutation==15) g.cpu_stages[0].buffers={0};
      rejects_exactly<std::invalid_argument>([&]{ JitKernel::compile(g,opts); },
                                             "malformed metadata " + std::to_string(mutation), "jit:");
    }
    {
      auto staged=generate(nn::softmax(tensor({2,3},{1,2,3,4,5,6}),1));
      check(staged.cpu_stages.size()>=2,"softmax has several CPU stages");
      staged.cpu_stages.pop_back();
      rejects_exactly<std::invalid_argument>([&]{ JitKernel::compile(staged,opts); },
                                             "a kernel listing too few CPU stages", "jit:");
    }
    auto sleeper_dir=root/"compiler path & ; $()";
    fs::create_directories(sleeper_dir);
    auto copied_sleeper=sleeper_dir/sleeper.filename();
    fs::copy_file(sleeper,copied_sleeper,fs::copy_options::overwrite_existing);
    auto timeout=opts; timeout.compiler=copied_sleeper; timeout.compile_timeout=std::chrono::milliseconds(200);
    auto start=std::chrono::steady_clock::now();
    auto timeout_message=rejects([&]{ JitKernel::compile(generated,timeout); },"compiler timeout");
    check(std::chrono::steady_clock::now()-start<std::chrono::seconds(15),"timeout bounded including descendants");
    check(timeout_message.find("time")!=std::string::npos,"timeout diagnostic");
    fs::remove_all(sleeper_dir);
    check(entries(opts.work_root)==0,"failure cleanup");
    for (bool shared : {false, true}) {
      auto loaded = opts;
      loaded.shared_library = shared;
      memory_limit(loaded, hog);
    }
    { auto lifetime_input=tensor({2},{8,9});
      auto lifetime_graph=lifetime_input+tensor(1.0f);
      auto k=JitKernel::compile(lifetime_graph,go,opts);
      std::weak_ptr<Tensor> weak=lifetime_input;
      lifetime_graph.reset(); lifetime_input.reset();
      check(!weak.expired(),"original input retained after caller release");
      equal(k.run(),{9,10}); }
    auto keep=opts; keep.keep_artifacts=true;
    { auto k=JitKernel::compile(graph,go,keep); equal(k.run(),{3,4,5}); }
    check(entries(opts.work_root)==1,"keep successful artifacts");
    rejects([&]{ JitKernel::compile(bad,keep); },"keep failed compilation");
    check(entries(opts.work_root)==2,"keep failure artifacts");
    fs::remove_all(opts.work_root);
    fs::create_directories(opts.work_root);
#if !defined(_WIN32) && !defined(__APPLE__)
    default_cache_directory();
#endif
    sha256_digests();
    cpu_key_bits();
    host_cpu_key();
    split_kernel(opts);
    compile_cache(opts, root, sleeper);
    if (elf_loader::supported) {
      loaders_agree(opts, clang);
      in_memory_loading(opts, root);
    }
    check(jit_detail::loader_fallbacks() == stage_logs + (elf_loader::supported ? 1 : 0),
          "the in-memory loader takes every other module but the one with an unknown relocation");
    fs::remove_all(opts.work_root);
    std::cout << "JIT: " << checks << " checks passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "JIT failure after " << checks << " checks: " << e.what() << '\n';
    return 1;
  }
}
