#include "intellect.hpp"
#include "compiler/graph.hpp"
#include "intellect.hpp"
#include "compiler/kernel.hpp"
#include "compiler/linearize.hpp"
#include "compiler/moves.hpp"
#include "compiler/schedule_internal.hpp"
#include "backends/webgpu/render.hpp"
#include "backends/cuda/render.hpp"
#include "render/asm.hpp"
#include "render/codegen.hpp"
#include "render/cstyle.hpp"
#include "render/llvm.hpp"
#include "frontend/tensor.hpp"
#include "support/reference.hpp"
#include "support/numeric_cases.hpp"
#include "support/schedule_cases.hpp"
#include "support/grouping_locale.hpp"

#include <bit>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

static int checks = 0;
static int failures = 0;

static void check(bool ok, const std::string &what) {
  checks++;
  if (!ok) {
    failures++;
    std::cout << "FAIL " << what << "\n";
  }
}

template <class F> static void expect_throw(F &&f, const std::string &what) {
  checks++;
  try {
    f();
  } catch (const std::exception &e) {
    if (std::strlen(e.what()) == 0) {
      failures++;
      std::cout << "FAIL " << what << ": exception has an empty message\n";
    }
    return;
  }
  failures++;
  std::cout << "FAIL " << what << ": no exception thrown\n";
}

static TensorPtr array(std::vector<int> shape, std::vector<float> values) {
  return std::make_shared<Tensor>(std::move(shape), std::move(values));
}

static float bits_to_float(uint32_t bits) { return std::bit_cast<float>(bits); }
static uint32_t bits_of(float value) { return std::bit_cast<uint32_t>(value); }

static std::string backend_name(genType backend) {
  switch (backend) {
  case genType::C:
    return "c";
  case genType::LLVM:
    return "llvm";
  case genType::ASM:
    return "asm";
  case genType::CUDA:
    return "cuda";
  case genType::WGSL:
    return "wgsl";
  }
  return "?";
}

static bool contains(const std::string &text, const std::string &needle) {
  return text.find(needle) != std::string::npos;
}

static std::string lower_case(std::string text) {
  for (auto &c : text)
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return text;
}

#if INTELLECT_TEST_SCHEDULE_DEFAULT
static constexpr ScheduleMode test_schedule = ScheduleMode::Default;
#else
static constexpr ScheduleMode test_schedule = ScheduleMode::Baseline;
#endif

static std::vector<NumericCase> all_numeric_cases() {
  auto cases = numeric_cases();
  for (auto &c : schedule_cases()) cases.push_back(std::move(c.numeric));
  for (auto &c : strict_schedule_cases()) cases.push_back(std::move(c.numeric));
  for (auto &c : lane_cases()) cases.push_back(std::move(c.numeric));
  return cases;
}

static bool has_split_sum(const KernelPlan &plan) {
  return std::any_of(plan.stages.begin(), plan.stages.end(), [](const StagePlan &stage) {
    return loop_nest(stage).partials() > 1;
  });
}

struct References {
  HostTensor sequential, split;
  const HostTensor &of(const KernelPlan &plan) const {
    return has_split_sum(plan) ? split : sequential;
  }
};

static References case_references(const NumericCase &c) {
  References result{c.ref(c.inputs), {}};
  if (test_schedule != ScheduleMode::Baseline) {
    HostSplitSums split;
    result.split = c.ref(c.inputs);
  }
  return result;
}

static GenerateOptions options_for(genType backend, const std::string &name,
                                   bool optimize = true,
                                   X86ABI abi = native_x86_abi) {
  GenerateOptions options;
  options.backend = backend;
  options.kernel_name = name;
  options.optimize = optimize;
  options.x86_abi = abi;
  options.schedule = test_schedule;
  return options;
}

struct Group {
  std::string dir;
  genType backend;
  X86ABI abi;
  std::string ext;
  std::ostringstream decls;
  std::ostringstream body;
  std::set<size_t> harness_arities;
  int kernels = 0;
  int records = 0;
};

static constexpr size_t max_kernel_args = 64;

static std::string hex_list(const std::vector<float> &values) {
  if (values.empty())
    return "{0}";
  std::ostringstream s;
  s << "{";
  for (size_t i = 0; i < values.size(); i++) {
    if (i > 0)
      s << (i % 8 == 0 ? ",\n      " : ", ");
    char buf[16];
    std::snprintf(buf, sizeof buf, "0x%08xu",
                  static_cast<unsigned>(bits_of(values[i])));
    s << buf;
  }
  s << "}";
  return s.str();
}

static bool is_asm(const Group &g) { return g.backend == genType::ASM; }

// Always explicit: the driver's compiler may target a different ABI than the
// host that built this generator.
static const char *abi_attribute(X86ABI abi) {
  return abi == X86ABI::SystemV ? "__attribute__((sysv_abi)) "
                                : "__attribute__((ms_abi)) ";
}

static std::vector<std::string> callee_saved(X86ABI abi) {
  if (abi == X86ABI::Windows)
    return {"rbx", "rbp", "rdi", "rsi", "r12", "r13", "r14", "r15"};
  return {"rbx", "rbp", "r12", "r13", "r14", "r15"};
}

static std::string harness_function(X86ABI abi, size_t nargs) {
  bool win = abi == X86ABI::Windows;
  std::vector<std::string> arg_regs =
      win ? std::vector<std::string>{"rcx", "rdx", "r8", "r9"}
          : std::vector<std::string>{"rdi", "rsi", "rdx", "rcx", "r8", "r9"};
  std::vector<std::string> all = {"rbx", "rbp", "rdi", "rsi",
                                  "r12", "r13", "r14", "r15"};
  auto saved = callee_saved(abi);
  size_t shadow = win ? 32 : 0;
  size_t nreg = std::min(nargs, arg_regs.size());
  size_t frame = (shadow + 8 * (nargs - nreg) + 15) / 16 * 16;

  std::ostringstream s;
  auto line = [&](const std::string &text) {
    s << "    \"" << text << "\\n\\t\"\n";
  };
  auto n = [](size_t v) { return std::to_string(v); };
  s << "static void harness_" << nargs << "(void) {\n  __asm__ volatile(\n";
  for (size_t j = 0; j < all.size(); j++)
    line("movq %%" + all[j] + ", ih_save+" + n(8 * j) + "(%%rip)");
  line("movq %%rsp, ih_save+64(%%rip)");
  for (size_t j = 0; j < 10; j++)
    line("movdqu %%xmm" + n(6 + j) + ", ih_xsave+" + n(16 * j) + "(%%rip)");
  line("subq $128, %%rsp"); // stay clear of a SysV red zone
  line("andq $-16, %%rsp");
  if (frame)
    line("subq $" + n(frame) + ", %%rsp");
  for (size_t i = nreg; i < nargs; i++) {
    line("movq ih_a+" + n(8 * i) + "(%%rip), %%rax");
    line("movq %%rax, " + n(shadow + 8 * (i - nreg)) + "(%%rsp)");
  }
  for (size_t j = 0; j < saved.size(); j++)
    line("movq ih_gin+" + n(8 * j) + "(%%rip), %%" + saved[j]);
  if (win)
    for (size_t j = 0; j < 10; j++)
      line("movq ih_xin+" + n(8 * j) + "(%%rip), %%xmm" + n(6 + j));
  for (size_t i = 0; i < nreg; i++)
    line("movq ih_a+" + n(8 * i) + "(%%rip), %%" + arg_regs[i]);
  line("movq %%rsp, ih_rsp(%%rip)");
  line("movq ih_k(%%rip), %%rax");
  line("call *%%rax");
  line("movq %%rsp, ih_rsp+8(%%rip)");
  for (size_t j = 0; j < saved.size(); j++)
    line("movq %%" + saved[j] + ", ih_gout+" + n(8 * j) + "(%%rip)");
  if (win)
    for (size_t j = 0; j < 10; j++)
      line("movq %%xmm" + n(6 + j) + ", ih_xout+" + n(8 * j) + "(%%rip)");
  line("movq ih_save+64(%%rip), %%rsp");
  for (size_t j = 0; j < all.size(); j++)
    line("movq ih_save+" + n(8 * j) + "(%%rip), %%" + all[j]);
  for (size_t j = 0; j < 10; j++)
    line("movdqu ih_xsave+" + n(16 * j) + "(%%rip), %%xmm" + n(6 + j));
  s << "    ::: \"rax\", \"rcx\", \"rdx\", \"r8\", \"r9\", \"r10\", \"r11\",\n"
       "        \"xmm0\", \"xmm1\", \"xmm2\", \"xmm3\", \"xmm4\", \"xmm5\",\n"
       "        \"xmm6\", \"xmm7\", \"xmm8\", \"xmm9\", \"xmm10\", \"xmm11\",\n"
       "        \"xmm12\", \"xmm13\", \"xmm14\", \"xmm15\", \"memory\", \"cc\");\n"
       "}\n";
  return s.str();
}

static const char *driver_prelude = R"(#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define GUARD 0xdeadbeefu
static int passed, failed;

static int same_bits(uint32_t got, uint32_t want) {
  int want_nan = (want & 0x7f800000u) == 0x7f800000u && (want & 0x007fffffu);
  int got_nan = (got & 0x7f800000u) == 0x7f800000u && (got & 0x007fffffu);
  return want_nan ? got_nan : got == want;
}

static int host_matches(uint32_t got, uint32_t want, double tolerance) {
  float g, w; double difference, scale;
  if (tolerance == 0 || (want & 0x7f800000u) == 0x7f800000u) return same_bits(got, want);
  memcpy(&g, &got, 4); memcpy(&w, &want, 4);
  difference = (double)g - (double)w;
  scale = w < 0 ? -(double)w : (double)w;
  return (difference < 0 ? -difference : difference) <= tolerance * (scale > 1 ? scale : 1);
}

static void prepare(float **storage, const uint32_t **bits, const unsigned long *sizes, int nargs) {
  int j; unsigned long i; uint32_t g = GUARD;
  for (j = 0; j < nargs; j++) {
    for (i = 0; i < sizes[j] + 2; i++) memcpy(storage[j] + i, &g, 4);
    if (bits[j] && sizes[j]) memcpy(storage[j] + 1, bits[j], sizes[j] * 4);
  }
}

static int verify(const char *name, float **storage, const uint32_t **bits,
                  const unsigned long *sizes, int nargs, const uint32_t *expect,
                  double tolerance) {
  int bad = 0, j; unsigned long i; uint32_t u;
  for (j = 0; j < nargs; j++) {
    memcpy(&u, storage[j], 4);
    if (u != GUARD) { printf("FAIL %s: before buffer %d\n", name, j); bad++; }
    memcpy(&u, storage[j] + sizes[j] + 1, 4);
    if (u != GUARD) { printf("FAIL %s: past buffer %d\n", name, j); bad++; }
    if (bits[j] && sizes[j] && memcmp(storage[j]+1, bits[j], sizes[j]*4)) {
      printf("FAIL %s: input %d modified\n", name, j); bad++;
    }
  }
  j = nargs - 1;
  for (i = 0; i < sizes[j]; i++) {
    memcpy(&u, storage[j] + i + 1, 4);
    if (!host_matches(u, expect[i], tolerance)) {
      if (bad < 4) printf("FAIL %s: out[%lu] = 0x%08x expected 0x%08x\n", name, i, (unsigned)u, (unsigned)expect[i]);
      bad++;
    }
  }
  return bad;
}

static int same_output(const char *name, float **storage, const unsigned long *sizes,
                       int nargs, const float *full) {
  int j = nargs - 1; unsigned long i; uint32_t got, want;
  for (i = 0; i < sizes[j]; i++) {
    memcpy(&got, storage[j] + i + 1, 4); memcpy(&want, full + i, 4);
    if (!same_bits(got, want)) {
      printf("FAIL %s: out[%lu] = 0x%08x, whole-kernel call wrote 0x%08x\n", name, i,
             (unsigned)got, (unsigned)want);
      return 1;
    }
  }
  return 0;
}

static void record(const char *name, int bad) {
  if (bad) {
    failed++;
  } else {
    passed++;
    printf("ok %s\n", name);
  }
  fflush(stdout);
}
)";

static const char *harness_prelude = R"(
void *ih_k;
uint64_t ih_save[9], ih_rsp[2], ih_gin[8], ih_gout[8], ih_xin[10], ih_xout[10];
unsigned char ih_xsave[160];

static void seed_harness(void) {
  int j;
  for (j = 0; j < 8; j++) ih_gin[j] = 0x5a5a000000000000ull + 0x0101010101ull * (uint64_t)(j + 1);
  for (j = 0; j < 10; j++) ih_xin[j] = 0x3ff0000000000000ull + 0x1111ull * (uint64_t)(j + 1);
}

static int verify_abi(const char *name, const char *const *regs, int ngpr, int nxmm) {
  int bad = 0, j;
  for (j = 0; j < ngpr; j++)
    if (ih_gout[j] != ih_gin[j]) { printf("FAIL %s: callee-saved %%%s clobbered\n", name, regs[j]); bad++; }
  for (j = 0; j < nxmm; j++)
    if (ih_xout[j] != ih_xin[j]) { printf("FAIL %s: callee-saved %%xmm%d clobbered\n", name, j + 6); bad++; }
  if (ih_rsp[0] != ih_rsp[1]) { printf("FAIL %s: stack pointer not restored\n", name); bad++; }
  return bad;
}
)";

static bool write_text(const std::filesystem::path &path, const std::string &text) {
  std::ofstream file(path, std::ios::binary);
  file << text;
  file.close();
  if (!file) {
    std::cout << "FAIL cannot write " << path.string() << "\n";
    failures++;
    return false;
  }
  return true;
}

static bool check_bindings(const NumericCase &c, const HostTensor &expected,
                           const Tensors &inputs, const Tensors &built,
                           const GeneratedKernel &k, const std::string &tag) {
  int before = failures;
  check(k.bindings.size() >= inputs.size() + 1, tag + ": missing bindings");
  std::vector<int> seen(inputs.size(), 0), seen_built(built.size(), 0);
  for (size_t i = 0; i < k.bindings.size(); i++) {
    const auto &b = k.bindings[i];
    bool last = i + 1 == k.bindings.size();
    check(b.argument_index == i, tag + ": argument indices are not contiguous");
    check(last ? b.role == BufferRole::Output : b.role != BufferRole::Output,
          tag + ": output must be last");
    check(b.dtype == Dtype::FLOAT, tag + ": dtype");
    size_t numel = host_count(b.shape);
    check(b.numel == numel && b.byte_size == numel * sizeof(float), tag + ": size metadata");
    if (b.role != BufferRole::Input) {
      check(!b.input, tag + ": scratch/output has input owner");
      if (last) check(b.shape == expected.shape, tag + ": output shape");
      continue;
    }
    bool found = false;
    for (size_t j = 0; j < inputs.size(); j++) {
      if (b.input.get() == inputs[j].get()) {
        seen[j]++;
        check(b.shape == c.inputs[j].shape, tag + ": input shape");
        found = true;
      }
    }
    for (size_t j = 0; j < built.size(); j++) {
      if (b.input.get() == built[j].get()) {
        seen_built[j]++;
        check(b.shape == built[j]->shape, tag + ": built array shape");
        found = true;
      }
    }
    check(found, tag + ": binding " + std::to_string(i) +
                     " is neither a case input nor an array the case builds");
  }
  for (size_t j = 0; j < inputs.size(); j++)
    check(seen[j] == 1, tag + ": input " + std::to_string(j) + " bound " +
                            std::to_string(seen[j]) + " times");
  for (size_t j = 0; j < built.size(); j++)
    check(seen_built[j] <= 1, tag + ": built array " + std::to_string(j) + " bound " +
                                  std::to_string(seen_built[j]) + " times");
  check(contains(k.source, k.kernel_name), tag + ": source lacks kernel name");
  return failures == before;
}

static void check_assembly_rejects_math(const NumericCase &c, const Tensors &inputs,
                                 const GenerateOptions &options, const std::string &tag) {
  try {
    generate(c.build(inputs), options);
    check(false, tag + ": the assembly backend accepted a math-library op");
  } catch (const std::exception &e) {
    check(contains(e.what(), "use the C or LLVM backend"),
          tag + ": the rejection names the C and LLVM backends, got: " + e.what());
  }
}

static Tensors built_arrays(const TensorPtr &root, const Tensors &inputs) {
  std::unordered_set<const Tensor *> seen;
  for (const auto &input : inputs)
    seen.insert(input.get());
  Tensors found;
  std::vector<TensorPtr> pending{root};
  while (!pending.empty()) {
    TensorPtr t = std::move(pending.back());
    pending.pop_back();
    if (!seen.insert(t.get()).second)
      continue;
    if (t->op == Op::ARRAY)
      found.push_back(t);
    for (const auto &source : t->src)
      pending.push_back(source);
  }
  return found;
}

static void emit_kernel(Group &g, const NumericCase &c, const References &references,
                        bool optimize, const std::filesystem::path &root, int width,
                        bool lanes = false) {
  std::string name = c.name + (optimize ? "_opt" : "_noopt");
  if (width) name += (lanes ? "_l" : "_b") + std::to_string(width);
  std::string tag = g.dir + "/" + name;
  Tensors inputs;
  for (const auto &input : c.inputs)
    inputs.push_back(array(input.shape, input.values));
  if (is_asm(g) && c.calls_math_library) {
    check_assembly_rejects_math(c, inputs, options_for(g.backend, name, optimize, g.abi), tag);
    return;
  }
  GeneratedKernel k;
  Tensors built;
  try {
    auto root = c.build(inputs);
    built = built_arrays(root, inputs);
    k = generate(root, options_for(g.backend, name, optimize, g.abi));
    if (width && !(lanes ? force_test_lanes(k, width)
                         : force_test_blocks(k, width)))
      return;
  } catch (const std::exception &e) {
    check(false, tag + ": generate threw: " + e.what());
    return;
  }
  const HostTensor &expected = references.of(k.plan);
  check(k.kernel_name == name && k.backend == g.backend,
        tag + ": kernel name/backend metadata");
  if (g.backend == genType::ASM)
    check(k.x86_abi == g.abi, tag + ": x86_abi metadata");
  check(k.bindings.size() <= max_kernel_args,
        tag + ": fixture supports at most " + std::to_string(max_kernel_args) + " arguments");
  if (!check_bindings(c, expected, inputs, built, k, tag) || k.bindings.size() > max_kernel_args)
    return;
  if (!write_text(root / g.dir / (name + g.ext), k.source))
    return;
  g.kernels++;

  auto &expect = expected.values;
  size_t nargs = k.bindings.size();
  std::string attr = is_asm(g) ? abi_attribute(g.abi) : "";
  g.decls << attr << "void " << name << "(";
  for (size_t i = 0; i < nargs; i++)
    g.decls << (i ? ", " : "") << "float *";
  g.decls << ");\n";

  auto &b = g.body;
  b << "  {\n";
  b << "    static const uint32_t e[] = " << hex_list(expect) << ";\n";
  std::vector<std::string> bit_names;
  for (size_t i = 0; i < nargs; i++) {
    const auto &binding = k.bindings[i];
    std::string bit = "0";
    if (binding.role == BufferRole::Input) {
      std::vector<float> values;
      bool case_input = false;
      for (size_t j = 0; j < inputs.size(); j++)
        if (binding.input.get() == inputs[j].get()) {
          values = c.inputs[j].values;
          case_input = true;
        }
      if (!case_input) {
        const auto data = binding.input->values();
        values.assign(data.begin(), data.end());
      }
      bit = "i" + std::to_string(i);
      b << "    static const uint32_t " << bit << "[] = " << hex_list(values) << ";\n";
    }
    bit_names.push_back(bit);
    b << "    static float b" << i << "[" << binding.numel + 2 << "];\n";
  }
  b << "    float *storage[] = {";
  for (size_t i = 0; i < nargs; i++) b << (i ? ", " : "") << "b" << i;
  b << "};\n    float *args[] = {";
  for (size_t i = 0; i < nargs; i++)
    b << (i ? ", " : "") << (k.bindings[i].numel ? "b" + std::to_string(i) + "+1" : "NULL");
  b << "};\n    const uint32_t *bits[] = {";
  for (size_t i = 0; i < nargs; i++) b << (i ? ", " : "") << bit_names[i];
  b << "};\n    const unsigned long sizes[] = {";
  for (size_t i = 0; i < nargs; i++) b << (i ? ", " : "") << k.bindings[i].numel << "ul";
  b << "};\n";
  char tolerance[32];
  std::snprintf(tolerance, sizeof tolerance, "%.9g", c.tolerance());
  std::string verify_call = "verify(\"" + name + "\", storage, bits, sizes, " +
                            std::to_string(nargs) + ", e, " + tolerance + ")";
  b << "    prepare(storage, bits, sizes, " << nargs << ");\n";
  b << "    " << name << "(";
  for (size_t i = 0; i < nargs; i++)
    b << (i ? ", " : "") << "args[" << i << "]";
  b << ");\n";
  b << "    record(\"" << name << "\", " << verify_call << ");\n";
  g.records++;
  b << "    prepare(storage, bits, sizes, " << nargs << ");\n";
  b << "    " << name << "(";
  for (size_t i = 0; i < nargs; i++)
    b << (i ? ", " : "") << "args[" << i << "]";
  b << ");\n";
  b << "    record(\"" << name << "[repeat]\", " << verify_call << ");\n";
  g.records++;
  if (g.backend == genType::C) {
    const auto &out = k.bindings.back();
    b << "    static float full[" << out.numel + 1 << "];\n";
    b << "    memcpy(full, storage[" << nargs - 1 << "] + 1, " << out.numel << "ul * 4);\n";
    b << "    prepare(storage, bits, sizes, " << nargs << ");\n";
    for (size_t j = 0; j < k.cpu_stages.size(); j++) {
      const std::string stage = stage_name(name, j);
      const auto &buffers = k.cpu_stages[j].buffers;
      g.decls << "void " << stage << "(";
      for (size_t i = 0; i < buffers.size(); i++) g.decls << "float *, ";
      g.decls << "int, int);\n";
      const size_t n = k.cpu_stages[j].iterations;
      const size_t cuts[] = {0, n / 3, n - n / 5, n};
      for (size_t piece = 3; piece-- > 0;) {
        b << "    " << stage << "(";
        for (size_t i : buffers) b << "args[" << i << "], ";
        b << cuts[piece] << ", " << cuts[piece + 1] << ");\n";
      }
    }
    b << "    record(\"" << name << "[ranges]\", " << verify_call << " + same_output(\"" << name
      << "[ranges]\", storage, sizes, " << nargs << ", full));\n";
    g.records++;
    b << "    prepare(storage, bits, sizes, " << nargs << ");\n";
    for (size_t j = 0; j < k.cpu_stages.size(); j++) {
      const size_t n = k.cpu_stages[j].iterations;
      b << "    for (int at = 0; at < " << n << "; at += 7)\n      " << stage_name(name, j) << "(";
      for (size_t i : k.cpu_stages[j].buffers) b << "args[" << i << "], ";
      b << "at, at + 7 < " << n << " ? at + 7 : " << n << ");\n";
    }
    b << "    record(\"" << name << "[chunks]\", " << verify_call << " + same_output(\"" << name
      << "[chunks]\", storage, sizes, " << nargs << ", full));\n";
    g.records++;
  }
  if (is_asm(g)) {
    g.harness_arities.insert(nargs);
    auto regs = callee_saved(g.abi);
    b << "    prepare(storage, bits, sizes, " << nargs << ");\n";
    b << "    ih_k = (void *)" << name << ";\n";
    for (size_t i = 0; i < nargs; i++)
      b << "    ih_a[" << i << "] = args[" << i << "];\n";
    b << "    harness_" << nargs << "();\n";
    b << "    record(\"" << name << "[abi]\", " << verify_call
      << " + verify_abi(\"" << name << "\", saved_regs, " << regs.size() << ", "
      << (g.abi == X86ABI::Windows ? 10 : 0) << "));\n";
    g.records++;
  }
  b << "  }\n";
}

static void emit_case(Group &g, const NumericCase &c, const References &references,
                      bool optimize, const std::filesystem::path &root) {
  emit_kernel(g, c, references, optimize, root, 0);
  if (g.backend == genType::C || g.backend == genType::LLVM)
    for (int width : {4, 8})
      for (bool lanes : {false, true})
        emit_kernel(g, c, references, optimize, root, width, lanes);
}

static void write_driver(Group &g, const std::filesystem::path &root) {
  std::ostringstream d;
  d << driver_prelude;
  if (is_asm(g)) {
    d << harness_prelude << "float *ih_a[" << max_kernel_args << "];\n";
    auto regs = callee_saved(g.abi);
    d << "static const char *const saved_regs[] = {";
    for (size_t i = 0; i < regs.size(); i++)
      d << (i ? ", " : "") << "\"" << regs[i] << "\"";
    d << "};\n";
    for (size_t n : g.harness_arities)
      d << harness_function(g.abi, n);
  }
  d << "\n" << g.decls.str() << "\nint main(void) {\n";
  if (is_asm(g))
    d << "  seed_harness();\n";
  d << g.body.str();
  d << "  printf(\"%d passed, %d failed\\n\", passed, failed);\n"
       "  return failed != 0;\n}\n";
  write_text(root / g.dir / "driver.c", d.str());
  write_text(root / g.dir / "driver-checks.txt", std::to_string(g.records) + "\n");
}

static void write_artifacts(const std::filesystem::path &root) {
  std::vector<Group> groups(4);
  groups[0].dir = "c";
  groups[0].backend = genType::C;
  groups[0].ext = ".c";
  groups[1].dir = "asm-windows";
  groups[1].backend = genType::ASM;
  groups[1].abi = X86ABI::Windows;
  groups[1].ext = ".s";
  groups[2].dir = "asm-sysv";
  groups[2].backend = genType::ASM;
  groups[2].abi = X86ABI::SystemV;
  groups[2].ext = ".s";
  groups[3].dir = "llvm";
  groups[3].backend = genType::LLVM;
  groups[3].ext = ".ll";
  for (auto &g : groups) {
    if (g.backend != genType::ASM)
      g.abi = native_x86_abi;
    std::filesystem::remove_all(root / g.dir);
    std::filesystem::create_directories(root / g.dir);
  }
  auto cases = all_numeric_cases();
  for (const auto &c : cases) {
    const auto expected = case_references(c);
    for (bool optimize : {true, false})
      for (auto &g : groups)
        emit_case(g, c, expected, optimize, root);
  }
  for (auto &g : groups) {
    write_driver(g, root);
    std::cout << "artifacts " << g.dir << ": " << g.kernels << " kernels\n";
  }
}

static void test_binding_metadata() {
  auto a = tensor({2, 3}, {1, 2, 3, 4, 5, 6});
  auto b = tensor({2, 3}, {6, 5, 4, 3, 2, 1});
  auto c = tensor({2, 3}, {0, 1, 0, 1, 0, 1});
  for (genType backend : {genType::C, genType::LLVM, genType::ASM}) {
    for (bool optimize : {true, false}) {
      std::string tag = "metadata " + backend_name(backend) +
                        (optimize ? " opt" : " noopt");
      auto k = generate(a * b + c, options_for(backend, "meta", optimize));
      check(k.bindings.size() == 4, tag + ": binding count");
      if (k.bindings.size() != 4)
        continue;
      std::set<const Tensor *> bound;
      for (size_t i = 0; i < 3; i++)
        bound.insert(k.bindings[i].input.get());
      check(bound == std::set<const Tensor *>{a.get(), b.get(), c.get()},
            tag + ": inputs are a, b, c");
      const auto &out = k.bindings[3];
      check(out.role == BufferRole::Output && out.argument_index == 3 &&
                out.input == nullptr && out.shape == std::vector<int>{2, 3} &&
                out.numel == 6 && out.byte_size == 24,
            tag + ": output binding");
    }
  }
}

static void test_stage_buffers() {
  auto chain = [](int layers) {
    auto h = tensor({2, 4}, std::vector<float>(8, 0.5f));
    for (int i = 0; i < layers; i++) {
      const float v = 1.0f / static_cast<float>(i + 2);
      h = tanh(matmul(h, tensor({4, 4}, std::vector<float>(16, v))) +
               tensor({4}, std::vector<float>(4, v)));
    }
    return generate(h);
  };
  const auto small = chain(32), large = chain(64);
  check(large.cpu_stages.size() == 2 * small.cpu_stages.size(), "stage buffers: stages double");
  for (const auto &stage : large.cpu_stages)
    check(stage.buffers.size() <= 4, "stage buffers: a layer reads h, w and b");
  check(static_cast<double>(large.source.size()) < 2.2 * static_cast<double>(small.source.size()),
        "stage buffers: source grows linearly with stages");
}

// restrict lets GCC vectorize an elementwise stage at -O2. A stage that calls
// powf omits it: GCC vectorizes powf(x, 0.5f) as a sqrt, which the c suite's
// pow_half cases reject. The C renderer writes pow(x, 0.5f) as a square root.
static void test_stage_restrict() {
  auto a = tensor({4}, {1, 2, 3, 4}), b = tensor({4}, {4, 3, 2, 1});
  check(contains(generate(a + b).source,
                 "void kernel_stage_0(float *restrict buf0, float *restrict buf1, "
                 "float *restrict output, int begin, int end)"),
        "stage restrict: elementwise stage pointers");
  check(!contains(generate(pow(a, b) + b).source, "restrict"),
        "stage restrict: a powf stage keeps plain pointers");
  check(contains(generate(pow(a, 0.5f) + b).source, "float *restrict buf0"),
        "stage restrict: a square root keeps restrict pointers");
}

static void test_lane_loop_vectorizer() {
  GenerateOptions options{genType::C};
  options.schedule = ScheduleMode::Default;
  auto filled = [](std::vector<int> shape) {
    return tensor(shape, std::vector<float>(static_cast<size_t>(shape[0] * shape[1]), 0.5f));
  };
  // An odd row count keeps a C matmul's lanes in one row, so every lane reads
  // the row's left operand.
  const auto a = filled({32, 32}), b = filled({32, 32}), rows = filled({31, 32}), x = filled({4, 1024});
  check(contains(generate(matmul(rows, b), options).source,
                 "#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ < 15\n"
                 "__attribute__((optimize(\"no-tree-loop-vectorize\")))\n#endif\n"
                 "void kernel_stage_0("),
        "lane loop vectorizer: a matmul's lanes turn it off");
  check(!contains(generate(sum(x, {1}), options).source, "optimize"),
        "lane loop vectorizer: a split sum keeps it");
  check(!contains(generate(a + b, options).source, "optimize"),
        "lane loop vectorizer: an elementwise stage keeps it");
}

static void test_extremum_vrp() {
  const auto a = tensor({4}, {1, 2, 3, 4}), b = tensor({4}, {4, 3, 2, 1});
  check(contains(generate(relu(a) - b).source,
                 "#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ == 13\n"
                 "__attribute__((optimize(\"no-tree-vrp\")))\n#endif\n"
                 "void kernel_stage_0("),
        "extremum VRP: a maximum turns it off on GCC 13");
  check(!contains(generate(a - b).source, "optimize"),
        "extremum VRP: an elementwise stage keeps it");
  GenerateOptions options{genType::C};
  options.schedule = ScheduleMode::Default;
  const auto m = tensor({32, 32}, std::vector<float>(32 * 32, 0.5f));
  const auto rows = tensor({31, 32}, std::vector<float>(31 * 32, 0.5f));
  check(contains(generate(relu(matmul(rows, m)), options).source,
                 "#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ == 13\n"
                 "__attribute__((optimize(\"no-tree-loop-vectorize\", \"no-tree-vrp\")))\n"
                 "#elif defined(__GNUC__) && !defined(__clang__) && __GNUC__ < 15\n"
                 "__attribute__((optimize(\"no-tree-loop-vectorize\")))\n#endif\n"
                 "void kernel_stage_0("),
        "extremum VRP: one attribute keeps a matmul's lanes off the vectorizer too");
}

static void test_binding_ownership() {
  std::weak_ptr<Tensor> weak_a, weak_out;
  GeneratedKernel k;
  {
    auto a = tensor({3}, {1.5f, 2.5f, 3.5f});
    auto out = a * tensor(2.0f);
    weak_a = a;
    weak_out = out;
    k = generate(out);
  }
  check(!weak_a.expired(), "ownership: binding keeps its input Tensor alive");
  check(weak_out.expired(), "ownership: output expression is not retained");
  if (!k.bindings.empty() && k.bindings[0].input) {
    check(k.bindings[0].input->values()[2] == 3.5f, "ownership: input data readable");
  }
  k = GeneratedKernel{};
  check(weak_a.expired(), "ownership: input released with the kernel "
                          "(no hidden cache keeps it)");
}

static Linearizer linearize_tensor(const TensorPtr &t, bool optimize = true,
                                   bool loop_nests = false, KernelPlan *plan = nullptr) {
  ComputationGraph cg;
  auto root = cg.lower(t);
  if (optimize)
    cg.optimize(root);
  Linearizer lin;
  auto planned = plan_stages(root, genType::C, test_schedule);
  lin.linearize(planned, genType::C, loop_nests);
  if (plan)
    *plan = std::move(planned);
  return lin;
}

static void test_generator_reuse() {
  auto a = tensor({4}, {1, 2, 3, 4});
  auto b = tensor({4}, {5, 6, 7, 8});
  auto out = (a * b) + a;
  for (genType backend : {genType::C, genType::LLVM, genType::ASM}) {
    std::string tag = "reuse " + backend_name(backend);
    auto first = generate(out, options_for(backend, "k"));
    generate(a - b, options_for(backend, "other"));
    auto second = generate(out, options_for(backend, "k"));
    check(first.source == second.source, tag + ": repeated generate is stable");
    bool same_bindings = first.bindings.size() == second.bindings.size();
    for (size_t i = 0; same_bindings && i < first.bindings.size(); i++)
      same_bindings = first.bindings[i].input == second.bindings[i].input;
    check(same_bindings, tag + ": repeated generate binds the same inputs");
  }
  auto unopt_before = generate(out, options_for(genType::C, "k", false));
  generate(out, options_for(genType::C, "k", true));
  auto unopt_after = generate(out, options_for(genType::C, "k", false));
  check(unopt_before.source == unopt_after.source,
        "reuse: optimizing does not mutate the Tensor graph");

  auto lin_a = linearize_tensor(out);
  auto lin_b = linearize_tensor(a / b - tensor(3.0f));
  CodegenC c;
  CodegenLLVM llvm;
  CodegenX86 x86;
  std::string c1 = c.generate(lin_a, "ka"), l1 = llvm.generate(lin_a, "ka"),
              x1 = x86.generate(lin_a, "ka");
  c.generate(lin_b, "kb");
  llvm.generate(lin_b, "kb");
  x86.generate(lin_b, "kb");
  check(c.generate(lin_a, "ka") == c1, "reuse: CodegenC object reusable");
  check(llvm.generate(lin_a, "ka") == l1, "reuse: CodegenLLVM object reusable");
  check(x86.generate(lin_a, "ka") == x1, "reuse: CodegenX86 object reusable");
  check(CodegenC().generate(lin_a, "ka") == c1,
        "reuse: reused CodegenC matches a fresh one");
}

static void test_kernel_names() {
  auto a = tensor({2}, {1, 2});
  for (genType backend : {genType::C, genType::LLVM, genType::ASM}) {
    // main: the generated void function cannot be a hosted C entry point.
    for (const char *bad : {"", "1abc", "_k1", "_", "_cdecl", "_int64", "_inline", "_asm", "__x", "_X",
                            "a-b", "a b", "a;b", "k()", "a.b",
                            "x\n", "caf\xc3\xa9", "main", "expf", "fabsf", "tanhf", "erff",
                            "powf", "sinf", "cosf", "sincosf", "intellect_expf", "intellect_bf16",
                            "intellect_rempi_table", "intellect_inline"}) {
      expect_throw([&] { generate(a + a, options_for(backend, bad)); },
                   "names: " + backend_name(backend) + " rejects '" + bad + "'");
    }
    for (const char *good : {"k_1", "forward_pass", "K", "output", "tmp0", "i5", "intellect",
                             "intellect_stage_0", "INTELLECT_MATH"}) {
      try {
        auto k = generate(a + a, options_for(backend, good));
        check(k.kernel_name == good && contains(k.source, good),
              "names: " + backend_name(backend) + " uses '" + good + "'");
      } catch (const std::exception &e) {
        check(false, "names: " + backend_name(backend) + " rejected '" + good +
                         "': " + e.what());
      }
    }
  }
}

static void test_unsupported_options() {
  auto a = tensor({2}, {1, 2});
  expect_throw([&] { generate(a + a, options_for(static_cast<genType>(99), "k")); },
               "options: unknown backend");
  expect_throw(
      [&] {
        generate(a + a, options_for(genType::ASM, "k", true,
                                    static_cast<X86ABI>(7)));
      },
      "options: unknown x86 ABI");
  expect_throw([&] { generate(nullptr); }, "options: null output tensor");
}

static void test_invalid_shapes() {
  using Make = std::function<TensorPtr()>;
  std::vector<std::pair<std::string, Make>> bad = {
      {"[3]+[2]", [] { return tensor({3}, {1, 2, 3}) + tensor({2}, {1, 2}); }},
      {"[2,3]+[3,2]",
       [] {
         return array({2, 3}, std::vector<float>(6, 1)) +
                array({3, 2}, std::vector<float>(6, 1));
       }},
      {"negative dims [-1,-1]", [] { return tensor({-1, -1}, {7}); }},
      {"negative dim [-1]", [] { return tensor({-1}, {}); }},
      {"data size mismatch", [] { return tensor({2}, {1}); }},
      {"count overflow [65536,65536]", [] { return tensor({65536, 65536}, {}); }},
      {"count overflow [65536]*4",
       [] { return tensor({65536, 65536, 65536, 65536}, {}); }},
      {"count overflow with zero dim [0,65536,65536]",
       [] { return tensor({0, 65536, 65536}, {}); }},
  };
  for (auto &[name, make] : bad)
    expect_throw([&] { generate(make()); }, "shapes: rejects " + name);
}

static bool holds(const TensorPtr &t, const std::vector<int> &shape,
                  const std::vector<float> &want) {
  if (t->op != Op::ARRAY || t->shape != shape || t->values().size() != want.size())
    return false;
  for (size_t i = 0; i < want.size(); i++)
    if (bits_of(t->values()[i]) != bits_of(want[i])) return false;
  return true;
}

template <class E, class F>
static void expect_error(F &&f, const std::string &what) {
  checks++;
  try {
    f();
  } catch (const E &) {
    return;
  } catch (const std::exception &e) {
    failures++;
    std::cout << "FAIL " << what << ": wrong exception type: " << e.what() << "\n";
    return;
  }
  failures++;
  std::cout << "FAIL " << what << ": no exception thrown\n";
}

static void test_constructors() {
  const float inf = std::numeric_limits<float>::infinity();
  const float payload_nan = bits_to_float(0x7fc12345u);
  check(holds(ones({2, 3}), {2, 3}, std::vector<float>(6, 1.0f)), "ones fills 1");
  check(holds(ones({}), {}, {1.0f}), "ones of rank 0 has one element");
  check(holds(ones({0, 3}), {0, 3}, {}), "ones of an empty shape");
  for (float value : {-0.0f, inf, -inf, payload_nan})
    check(holds(full({2}, value), {2}, {value, value}), "full keeps the bits of its value");
  check(holds(zeros({2}), {2}, {0.0f, 0.0f}), "zeros is +0");

  check(holds(arange(4), {4}, {0, 1, 2, 3}), "arange(stop)");
  check(holds(arange(0), {0}, {}), "arange(0) is empty");
  check(holds(arange(2, 2), {0}, {}), "arange(start, start) is empty");
  check(holds(arange(-1, 1, 0.5), {4}, {-1, -0.5f, 0, 0.5f}), "arange with a fractional step");
  check(holds(arange(3, 0, -1), {3}, {3, 2, 1}), "arange counts down");
  check(holds(arange(0, 1, 0.1), {10},
              {0, 0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f, 0.9f}),
        "arange(0, 1, 0.1) rounds start + i * step once, so element 9 is 0.9f");
  check(arange(0, 0.3, 0.1)->shape == std::vector<int>{3},
        "arange(0, 0.3, 0.1) has torch's length 3");
  check(holds(arange(1, 1.3, 0.1), {4}, {1, 1.1f, 1.2f, 1.3f}),
        "arange(1, 1.3, 0.1) has torch's length 4, as 0.3 / 0.1 rounds above 3");
  check(arange(0, 0.3f, 0.1f)->shape == std::vector<int>{4},
        "float32 arguments are exact doubles, so (0.3f - 0) / 0.1f is above 3");

  using std::invalid_argument, std::overflow_error;
  for (double bad : {double(inf), -double(inf), std::nan("")}) {
    expect_error<invalid_argument>([&] { arange(bad); }, "arange rejects a nonfinite stop");
    expect_error<invalid_argument>([&] { arange(bad, 1); }, "arange rejects a nonfinite start");
    expect_error<invalid_argument>([&] { arange(0, 1, bad); }, "arange rejects a nonfinite step");
  }
  expect_error<invalid_argument>([] { arange(0, 1, 0); }, "arange rejects step 0");
  expect_error<invalid_argument>([] { arange(-1); }, "arange rejects a negative stop");
  expect_error<invalid_argument>([] { arange(0, -0.5, 1); },
                                 "arange rejects a step pointing away from stop");
  expect_error<invalid_argument>([] { arange(0, 1, -1); }, "arange rejects a negative step upward");
  expect_error<overflow_error>([] { arange(2147483648.0); }, "arange rejects INT_MAX + 1 elements");
  expect_error<overflow_error>([] { arange(-1e308, 1e308); }, "arange rejects an overflowing range");
  expect_error<overflow_error>([] { arange(0, 1e300, 1e299); },
                               "arange rejects an element beyond float32's range");
  expect_error<overflow_error>([] { arange(-1e39, 0, 1e38); },
                               "arange rejects a start beyond float32's range");
  check(holds(arange(0, 3.4e38, 1e38), {4}, {0, 1e38f, 2e38f, 3e38f}),
        "arange keeps elements up to FLT_MAX");

  check(holds(eye(2), {2, 2}, {1, 0, 0, 1}), "eye(2)");
  check(holds(eye(2, 3), {2, 3}, {1, 0, 0, 0, 1, 0}), "eye(2, 3)");
  check(holds(eye(3, 1), {3, 1}, {1, 0, 0}), "eye(3, 1)");
  check(holds(eye(0, 4), {0, 4}, {}), "eye(0, 4) is empty");
  expect_error<invalid_argument>([] { eye(-1); }, "eye rejects a negative size");
  expect_error<invalid_argument>([] { eye(2, -3); }, "eye rejects a negative column count");
  expect_error<invalid_argument>([] { full({2, -1}, 1); }, "full rejects a negative dimension");
}

static void test_element_limits() {
  using std::overflow_error;
  auto wide = expand(tensor({1}, {1.0f}), {65536, 65536});
  check(wide->numel() == std::int64_t{1} << 32, "an unstored expand counts 2^32 elements");
  for (auto backend : {genType::C, genType::CUDA}) {
    expect_error<overflow_error>([&] { generate(wide, options_for(backend, "k")); },
                                 "a stored value of 2^32 elements");
    expect_error<overflow_error>([&] { generate(sum(wide), options_for(backend, "k")); },
                                 "a sum of 2^32 terms");
  }
  expect_error<overflow_error>([&] { expand(wide, {65536, 65536, 65536, 65536}); },
                               "2^64 elements");
  expect_error<overflow_error>([&] { flatten(wide); }, "flatten into a dimension past INT_MAX");
  expect_error<std::invalid_argument>([&] { reshape(wide, {-1}); },
                                      "reshape infers a dimension past INT_MAX");
  expect_error<overflow_error>([&] { reshape(wide, {INT_MAX, INT_MAX, INT_MAX, -1}); },
                               "reshape's known dimensions past INT64_MAX");
  auto input = std::make_shared<IOp>();
  input->op = Op::ARRAY;
  input->shape = {65536, 65536};
  auto rows = std::make_shared<IOp>();
  rows->op = Op::REDUCE;
  rows->shape = {65536};
  rows->reduction = {ReduceKind::Sum, {1}, false};
  rows->src = {input};
  input->dtype = rows->dtype = Dtype::FLOAT;
  expect_error<overflow_error>([&] { plan_stages(rows, genType::C, ScheduleMode::Default); },
                               "an input of 2^32 elements");
}

static void test_feature_validation() {
  auto a = tensor({2, 3}, {1, 2, 3, 4, 5, 6});
  for (auto axes : {std::vector<int>{2}, std::vector<int>{-3},
                    std::vector<int>{0, 0}, std::vector<int>{1, -1}})
    expect_throw([&] { generate(sum(a, axes)); }, "reduce invalid axes");
  expect_throw([&] { generate(reduce(a, static_cast<ReduceKind>(99))); },
               "reduce invalid kind");
  for (ReduceKind kind : {ReduceKind::Min, ReduceKind::Max})
    expect_throw([&] { generate(reduce(tensor({0, 3}, {}), kind, std::vector<int>{0})); },
                 "reduce empty min/max domain");
  expect_throw([&] { generate(matmul(tensor(2.0f), a)); }, "matmul scalar lhs");
  expect_throw([&] { generate(matmul(a, tensor(2.0f))); }, "matmul scalar rhs");
  expect_throw([&] { generate(matmul(a, a)); }, "matmul K mismatch");
  expect_throw([&] {
    generate(matmul(array({2, 2, 3}, std::vector<float>(12)),
                    array({3, 3, 2}, std::vector<float>(18))));
  }, "matmul incompatible batch");
  expect_throw([&] { generate(tensor({0}, {}) + tensor({2}, {1, 2})); },
               "broadcast zero versus non-one");
  for (bool optimize : {false, true}) {
    auto r = sum(a, {1});
    r->reduction.axes = {2};
    expect_throw([&] { generate(r, options_for(genType::C, "mutated", optimize)); },
                 "reduce mutated axes validated");
    auto m = matmul(a, tensor({3, 2}, {1, 2, 3, 4, 5, 6}));
    m->shape = {6};
    expect_throw([&] { generate(m, options_for(genType::C, "mutated", optimize)); },
                 "matmul mutated output shape validated");
  }
}

static void test_unsupported_tensor_graphs() {
  expect_throw(
      [] {
        auto t = tensor(42.0f);
        t->op = Op::DEFINE_ACC;
        generate(t);
      },
      "graph: unsupported Tensor op");
  expect_throw(
      [] {
        auto a = tensor({3}, {1, 2, 3});
        a->op = Op::LOAD;
        generate(a);
      },
      "graph: ARRAY relabelled as LOAD");
  expect_throw(
      [] {
        auto a = tensor({3}, {1, 2, 3});
        a->shape = {4};
        generate(a + a);
      },
      "graph: ARRAY whose shape no longer matches its data");
  expect_throw(
      [] {
        auto a = std::make_shared<Tensor>(Op::ARRAY, std::vector<int>{2, 2});
        generate(a + a);
      },
      "graph: ARRAY placeholder without storage");
  expect_throw(
      [] {
        auto a = tensor({2}, {1, 2});
        auto e = a + a;
        e->src.pop_back();
        generate(e);
      },
      "graph: binary op with one source");
  expect_throw(
      [] {
        auto a = tensor({2}, {1, 2});
        auto e = a + a;
        e->src[1] = nullptr;
        generate(e);
      },
      "graph: null source");
  {
    auto a = tensor({2}, {1, 2});
    auto e = a + a;
    e->src[0] = e;
    expect_throw([&] { generate(e); }, "graph: cyclic Tensor graph");
    e->src.clear();
  }
}

static Linearizer valid_program() {
  return linearize_tensor(tensor({4}, {1, 2, 3, 4}) + tensor({4}, {5, 6, 7, 8}),
                          false);
}

static void renumber(Linearizer &lin) {
  for (size_t i = 0; i < lin.iops.size(); i++)
    lin.iops[i]->id = static_cast<int>(i);
}

static IOpPtr find_op(Linearizer &lin, Op op, int skip = 0) {
  for (auto &u : lin.iops)
    if (u->op == op && skip-- == 0)
      return u;
  return nullptr;
}

static size_t index_of(Linearizer &lin, Op op) {
  for (size_t i = 0; i < lin.iops.size(); i++)
    if (lin.iops[i]->op == op)
      return i;
  return lin.iops.size();
}

static Linearizer indexed_program(int bound, bool of_ints = false) {
  auto lin = valid_program();
  auto a = find_op(lin, Op::LOAD), b = find_op(lin, Op::LOAD, 1);
  auto row = std::make_shared<IOp>();
  row->op = Op::INDEX;
  row->dtype = Dtype::INT;
  row->arg = bound;
  row->src = {a};
  size_t at = index_of(lin, Op::LOAD) + 1;
  if (of_ints) {
    auto start = std::make_shared<IOp>();
    start->op = Op::CONST;
    start->dtype = Dtype::INT;
    start->arg = 1;
    row->src = {find_op(lin, Op::LOOP), start};
    lin.iops.insert(lin.iops.begin() + at++, start);
    lin.stage_specs.at(0).instruction_end++;
  }
  lin.iops.insert(lin.iops.begin() + at, row);
  lin.stage_specs.at(0).instruction_end++;
  b->src[1] = row;
  renumber(lin);
  return lin;
}

static void test_ir_validation() {
  for (bool of_ints : {false, true})
    for (int bound : {1, 4}) {
      auto lin = indexed_program(bound, of_ints);
      const std::string what = std::string(of_ints ? "INDEX of ints" : "INDEX") +
                               " bound " + std::to_string(bound);
      try {
        CodegenC().generate(lin, "k");
        CodegenLLVM().generate(lin, "k");
        CodegenX86().generate(lin, "k");
        check(true, "ir: renderers accept a load at " + what);
      } catch (const std::exception &e) {
        check(false, "ir: load at " + what + " rejected: " + e.what());
      }
    }
  {
    auto lin = valid_program();
    check(find_op(lin, Op::LOOP) && find_op(lin, Op::ENDLOOP) &&
              find_op(lin, Op::ADD) && find_op(lin, Op::STORE),
          "ir: reference program has LOOP/ADD/STORE/ENDLOOP");
    if (auto loop = find_op(lin, Op::LOOP))
      check(loop->dtype == Dtype::INT, "ir: LOOP index dtype is INT");
    for (auto &u : lin.iops)
      if (u->op == Op::LOAD || u->op == Op::ADD || u->op == Op::STORE)
        check(u->dtype == Dtype::FLOAT, "ir: values are FLOAT");
    try {
      CodegenC().generate(lin, "k");
      CodegenLLVM().generate(lin, "k");
      CodegenX86().generate(lin, "k");
      CodegenX86(X86ABI::SystemV).generate(lin, "k");
      check(true, "ir: renderers accept the linearizer's program");
    } catch (const std::exception &e) {
      check(false, std::string("ir: valid program rejected: ") + e.what());
      return;
    }
  }

  using Mutation = std::function<void(Linearizer &)>;
  std::vector<std::pair<std::string, Mutation>> mutations = {
      {"unsupported op",
       [](Linearizer &l) {
         auto u = std::make_shared<IOp>();
         u->op = Op::DEFINE_ACC;
         u->dtype = Dtype::FLOAT;
         u->arg = 0.0f;
         l.iops.insert(l.iops.begin() + index_of(l, Op::STORE), u);
         renumber(l);
       }},
      {"nested loop",
       [](Linearizer &l) {
         size_t at = index_of(l, Op::LOOP) + 1;
         auto bound = std::make_shared<IOp>();
         bound->op = Op::CONST;
         bound->dtype = Dtype::INT;
         bound->arg = 2;
         auto inner = std::make_shared<IOp>();
         inner->op = Op::LOOP;
         inner->dtype = Dtype::INT;
         inner->arg = 0;
         inner->src = {bound};
         auto end = std::make_shared<IOp>();
         end->op = Op::ENDLOOP;
         end->dtype = Dtype::FLOAT;
         l.iops.insert(l.iops.begin() + at, {bound, inner});
         l.iops.insert(l.iops.begin() + index_of(l, Op::ENDLOOP), end);
         renumber(l);
       }},
      {"undefined operand",
       [](Linearizer &l) {
         auto ghost = std::make_shared<IOp>();
         ghost->op = Op::CONST;
         ghost->dtype = Dtype::FLOAT;
         ghost->arg = 1.0f;
         ghost->id = 1000;
         find_op(l, Op::ADD)->src[1] = ghost;
       }},
      {"operand used before definition",
       [](Linearizer &l) {
         size_t add = index_of(l, Op::ADD);
         std::swap(l.iops[add], l.iops[add - 1]);
         renumber(l);
       }},
      {"missing ENDLOOP",
       [](Linearizer &l) {
         l.iops.erase(l.iops.begin() + index_of(l, Op::ENDLOOP));
         renumber(l);
       }},
      {"unmatched ENDLOOP",
       [](Linearizer &l) {
         auto end = std::make_shared<IOp>();
         end->op = Op::ENDLOOP;
         end->dtype = Dtype::FLOAT;
         l.iops.push_back(end);
         renumber(l);
       }},
      {"ADD with one source",
       [](Linearizer &l) { find_op(l, Op::ADD)->src.pop_back(); }},
      {"null source", [](Linearizer &l) { find_op(l, Op::ADD)->src[0] = nullptr; }},
      {"sparse global index",
       [](Linearizer &l) { find_op(l, Op::DEFINE_GLOBAL, 2)->arg = 7; }},
      {"duplicate ids",
       [](Linearizer &l) { find_op(l, Op::ADD)->id = find_op(l, Op::LOAD)->id; }},
      {"FLOAT loop bound",
       [](Linearizer &l) {
         auto bound = find_op(l, Op::LOOP)->src[0];
         bound->dtype = Dtype::FLOAT;
         bound->arg = 4.0f;
       }},
      {"CONST FLOAT holding int",
       [](Linearizer &l) {
         auto c = std::make_shared<IOp>();
         c->op = Op::CONST;
         c->dtype = Dtype::FLOAT;
         c->arg = 3;
         auto add = find_op(l, Op::ADD);
         l.iops.insert(l.iops.begin() + index_of(l, Op::ADD), c);
         add->src[1] = c;
         renumber(l);
       }},
      {"storing the INT loop index",
       [](Linearizer &l) {
         auto store = find_op(l, Op::STORE);
         store->src[2] = find_op(l, Op::LOOP);
       }},
      {"no globals", [](Linearizer &l) { l.iops.clear(); }},
      {"INDEX bound past the buffer it indexes",
       [](Linearizer &l) { l = indexed_program(5); }},
      {"INDEX without a positive bound",
       [](Linearizer &l) { l = indexed_program(0); }},
      {"INDEX bound past 2^24",
       [](Linearizer &l) {
         l = indexed_program(4);
         find_op(l, Op::INDEX)->arg = max_gather_rows + 1;
       }},
      {"INDEX of an int",
       [](Linearizer &l) {
         l = indexed_program(4);
         find_op(l, Op::INDEX)->src[0] = find_op(l, Op::LOOP);
       }},
      {"INDEX with dtype float",
       [](Linearizer &l) {
         l = indexed_program(4);
         find_op(l, Op::INDEX)->dtype = Dtype::FLOAT;
       }},
      {"ITOF of a float",
       [](Linearizer &l) {
         auto add = find_op(l, Op::ADD);
         add->op = Op::ITOF;
         add->src.pop_back();
       }},
      {"stored INDEX",
       [](Linearizer &l) {
         l = indexed_program(4);
         find_op(l, Op::STORE)->src[2] = find_op(l, Op::INDEX);
       }},
      {"INDEX of ints bound past the buffer it indexes",
       [](Linearizer &l) { l = indexed_program(5, true); }},
      {"INDEX of an int and a float",
       [](Linearizer &l) {
         l = indexed_program(4, true);
         find_op(l, Op::INDEX)->src[1] = find_op(l, Op::LOAD);
       }},
      {"INDEX of ints with a negative start",
       [](Linearizer &l) {
         l = indexed_program(4, true);
         find_op(l, Op::INDEX)->src[1]->arg = -1;
       }},
      {"CMPEQ of an int and a float",
       [](Linearizer &l) {
         auto add = find_op(l, Op::ADD);
         add->op = Op::CMPEQ;
         add->src[0] = find_op(l, Op::LOOP);
       }},
  };
  for (auto &[name, mutate] : mutations) {
    std::vector<std::pair<std::string, std::function<void(const Linearizer &)>>>
        renderers = {
            {"verifier", [](const Linearizer &l) { validate_kernel(l, "k"); }},
            {"c", [](const Linearizer &l) { CodegenC().generate(l, "k"); }},
            {"llvm", [](const Linearizer &l) { CodegenLLVM().generate(l, "k"); }},
            {"asm", [](const Linearizer &l) { CodegenX86().generate(l, "k"); }},
        };
    for (auto &[rname, render] : renderers) {
      auto lin = valid_program();
      mutate(lin);
      expect_throw([&] { render(lin); }, "ir: " + rname + " rejects " + name);
    }
  }
}

static std::optional<size_t> value_arity(Op op) {
  switch (op) {
  case Op::EXP:
  case Op::LOG:
  case Op::SQRT:
  case Op::ABS:
  case Op::TANH:
  case Op::ERF:
  case Op::SIN:
  case Op::COS:
    return 1;
  case Op::ADD:
  case Op::SUB:
  case Op::MUL:
  case Op::DIV:
  case Op::MINIMUM:
  case Op::MAXIMUM:
  case Op::CMPLT:
  case Op::CMPEQ:
  case Op::POW:
    return 2;
  case Op::WHERE:
    return 3;
  case Op::CONST:
  case Op::STORE:
  case Op::ARRAY:
  case Op::DEFINE_GLOBAL:
  case Op::LOAD:
  case Op::LOOP:
  case Op::ENDLOOP:
  case Op::DEFINE_ACC:
  case Op::REDUCE:
  case Op::MATMUL:
  case Op::IADD:
  case Op::IMUL:
  case Op::IDIV:
  case Op::IREM:
  case Op::READ_ACC:
  case Op::WRITE_ACC:
  case Op::DEFINE_SHARED:
  case Op::BARRIER:
  case Op::RESHAPE:
  case Op::PERMUTE:
  case Op::EXPAND:
  case Op::DETACH:
  case Op::GATHER:
  case Op::SCATTER:
  case Op::SCATTER_ADD:
  case Op::INDEX:
  case Op::ITOF:
  case Op::SLICE:
  case Op::PAD:
  case Op::RAND:
  case Op::CUDA_OP:
    return 0;
  }
  return std::nullopt;
}

static void test_renderer_op_coverage() {
  struct Renderer {
    std::string name;
    std::function<std::string(const Linearizer &)> render;
    const char *division;
    bool x86;
  };
  const Renderer renderers[] = {
      {"c", [](const Linearizer &l) { return CodegenC().generate(l, "k"); }, " / ",
       false},
      {"llvm", [](const Linearizer &l) { return CodegenLLVM().generate(l, "k"); },
       "fdiv", false},
      {"asm-sysv",
       [](const Linearizer &l) { return CodegenX86(X86ABI::SystemV).generate(l, "k"); },
       "divss", true},
      {"asm-windows",
       [](const Linearizer &l) { return CodegenX86(X86ABI::Windows).generate(l, "k"); },
       "divss", true},
  };
  auto add_replaced_by = [](Op op, size_t arity) {
    auto lin = valid_program();
    auto u = find_op(lin, Op::ADD);
    auto loads = u->src;
    u->op = op;
    u->src.clear();
    for (size_t i = 0; i < arity; i++)
      u->src.push_back(loads[i % loads.size()]);
    return lin;
  };
  for (const auto &r : renderers) {
    const std::string division = r.render(add_replaced_by(Op::DIV, 2));
    check(contains(division, r.division),
          "coverage: " + r.name + " renders DIV as " + r.division);
    for (int i = 0; auto arity = value_arity(static_cast<Op>(i)); i++) {
      Op op = static_cast<Op>(i);
      bool needs_math = r.x86 && (op == Op::EXP || op == Op::LOG || op == Op::TANH ||
                                  op == Op::ERF || op == Op::POW || op == Op::SIN ||
                                  op == Op::COS);
      for (size_t n = 1; n <= 3; n++) {
        std::string what = "coverage: " + r.name + " " + op_to_str(op) + " with " +
                           std::to_string(n) + " operand(s)";
        bool renders = n == *arity && !needs_math;
        try {
          std::string source = r.render(add_replaced_by(op, n));
          check(renders, what + " is rejected");
          check(op == Op::DIV || source != division, what + " is not rendered as DIV");
        } catch (const std::exception &e) {
          check(!renders, what + " renders, got: " + e.what());
          if (needs_math && n == *arity)
            check(contains(e.what(), "use the C or LLVM backend"),
                  what + " names the C and LLVM backends");
        }
      }
    }
    auto converted = indexed_program(4);
    auto add = find_op(converted, Op::ADD);
    add->op = Op::ITOF;
    add->src = {find_op(converted, Op::INDEX)};
    try {
      std::string source = r.render(converted);
      check(source != division && !contains(source, r.division),
            "coverage: " + r.name + " INDEX and ITOF are not rendered as DIV");
    } catch (const std::exception &e) {
      check(false, "coverage: " + r.name + " INDEX and ITOF render, got: " + e.what());
    }
  }
}

static void test_lowering_lifetime() {
  {
    ComputationGraph cg;
    auto s = tensor(3.0f);
    auto first = cg.lower(s);
    check(std::get<float>(first->arg) == 3.0f, "lifetime: lowered constant");
    s->const_value = 4.0f;
    cg.clear();
    auto fresh = cg.lower(s);
    check(std::holds_alternative<float>(fresh->arg) &&
              std::get<float>(fresh->arg) == 4.0f,
          "lifetime: clear() forgets lowered Tensors");
    check(cg.lowered.size() == 1, "lifetime: only the re-lowered Tensor cached");
  }
  {
    std::weak_ptr<IOp> retained;
    {
      ComputationGraph temp;
      retained = temp.lower(tensor(123.0f));
    }
    check(retained.expired(), "lifetime: lowered IR freed with its graph");
  }
  {
    auto a = tensor({2}, {1, 2});
    auto c = tensor(3.0f);
    auto out = a * c;
    auto before = generate(out).source;
    c->const_value = 5.0f;
    auto after = generate(out).source;
    check(before != after, "lifetime: generate sees mutated constants");
  }
}

static void test_lowering_address_reuse() {
  ComputationGraph cg;
  for (int i = 0; i < 10000; i++) {
    auto r = cg.lower(tensor(static_cast<float>(i)));
    if (!std::holds_alternative<float>(r->arg) ||
        std::get<float>(r->arg) != static_cast<float>(i)) {
      check(false, "address reuse: lower(tensor(" + std::to_string(i) +
                       ".0f)) returned a different constant");
      break;
    }
  }
  auto a = tensor({2}, {1, 2});
  for (int i = 0; i < 10000; i++) {
    auto r = cg.lower(a * tensor(static_cast<float>(i)));
    bool ok = r->op == Op::MUL && r->src.size() == 2 && r->src[1] &&
              std::holds_alternative<float>(r->src[1]->arg) &&
              std::get<float>(r->src[1]->arg) == static_cast<float>(i);
    if (!ok) {
      check(false, "address reuse: lower(a * tensor(" + std::to_string(i) +
                       ".0f)) returned another expression's IR");
      break;
    }
  }
  check(true, "address reuse: 20000 lowerings on one graph");
}

// held is what the output buffer holds before the program runs, for an in-place stage.
static std::vector<float> interpret(const Linearizer &lin, size_t numel, const std::vector<float> *held = nullptr);

static void test_rewired_constness() {
  for (bool left : {true, false}) {
    std::string tag = std::string("rewire ") + (left ? "s+x" : "x+s") + ": ";
    auto x = tensor({2}, {4.0f, 5.0f});
    auto bcast = [&](const TensorPtr &s) { return left ? s + x : x + s; };

    auto s = tensor({}, {1.0f}) + tensor(2.0f);
    check(bcast(s)->shape == x->shape, tag + "scalar ARRAY broadcasts");
    s->src[0] = tensor(1.0f);
    TensorPtr out;
    try {
      out = bcast(s);
    } catch (const std::exception &e) {
      check(false, tag + "rewired constant rejected: " + e.what());
    }
    if (out) {
      auto k = generate(out);
      check(k.bindings.size() == 2 && k.bindings[0].input == x &&
                k.bindings.back().shape == std::vector<int>{2},
            tag + "rewired constant broadcasts over x");
      for (bool optimize : {true, false}) {
        auto got = interpret(linearize_tensor(out, optimize), 2);
        check(got == std::vector<float>{7.0f, 8.0f},
              tag + "rewired constant value" + (optimize ? "" : " noopt"));
      }
    }

    auto c = tensor(1.0f) + tensor(2.0f);
    auto built = bcast(c);
    check(generate(built).bindings.size() == 2, tag + "constant broadcasts");
    c->src[0] = tensor({}, {1.0f});
    check(generate(built).bindings.size() == 3, tag + "rewired ARRAY retained");
    c->src[0] = tensor({3}, {1, 2, 3});
    expect_throw([&] { generate(built); }, tag + "incompatible mutated shape rejected");
  }
}

static void set_noopt(const char *value) {
#ifdef _WIN32
  _putenv_s("NOOPT", value ? value : "");
#else
  if (value)
    setenv("NOOPT", value, 1);
  else
    unsetenv("NOOPT");
#endif
}

static std::string capture_render(const TensorPtr &t, genType backend) {
  std::ostringstream captured;
  auto *old = std::cout.rdbuf(captured.rdbuf());
  try {
    t->render(backend);
  } catch (...) {
    std::cout.rdbuf(old);
    throw;
  }
  std::cout.rdbuf(old);
  return captured.str();
}

static void test_render_compat() {
  auto a = tensor({3}, {1, 2, 3});
  auto out = a * (tensor(1.0f) + tensor(1.0f));
  auto opt = generate(out).source;
  auto noopt = generate(out, options_for(genType::C, "kernel", false)).source;
  check(opt != noopt, "render: optimization folds 1 + 1 (test is meaningful)");

  set_noopt(nullptr);
  check(capture_render(out, genType::C) == opt, "render: prints generate() source");
  set_noopt("TRUE");
  check(capture_render(out, genType::C) == noopt,
        "render: NOOPT=TRUE prints the unoptimized kernel");
  check(generate(out).source == opt, "render: generate() ignores NOOPT");
  set_noopt(nullptr);
}

static void test_source_hygiene() {
  auto a = tensor({3}, {1, 2, 3});
  auto b = tensor({3}, {4, 5, 6});
  for (genType backend : {genType::C, genType::LLVM, genType::ASM}) {
    for (bool optimize : {true, false}) {
      auto src = lower_case(
          generate(a * b - a / tensor(3.0f), options_for(backend, "hyg", optimize))
              .source);
      for (const char *word : {"unknown", "%unk", "unhandled", "todo", "debug"})
        check(!contains(src, word), "hygiene: " + backend_name(backend) +
                                        " source contains '" + word + "'");
    }
  }

  float precise = bits_to_float(0x3f800001);
  auto llvm = lower_case(generate(tensor(precise) * a,
                                  options_for(genType::LLVM, "precise"))
                             .source);
  check(contains(llvm, "define void @precise("), "llvm: defines @precise");
  check(contains(llvm, "0x3ff0000020000000") ||
            contains(llvm, "1.00000011920928955078125"),
        "llvm: 0x3f800001 emitted exactly");
  for (float special : {std::numeric_limits<float>::infinity(),
                        std::numeric_limits<float>::quiet_NaN()}) {
    auto src = lower_case(generate(tensor(special) + a,
                                   options_for(genType::LLVM, "special"))
                              .source);
    check(!contains(src, " inf") && !contains(src, " nan") &&
              !contains(src, "-inf"),
          "llvm: nonfinite constants use hex encoding");
  }

  auto empty = tensor({0}, {});
  auto c_empty = generate(empty + empty, options_for(genType::C, "empty")).source;
  check(!contains(c_empty, "["), "empty: C kernel performs no indexing");
  auto ll_empty =
      generate(empty + empty, options_for(genType::LLVM, "empty")).source;
  check(!contains(ll_empty, "load ") && !contains(ll_empty, "store "),
        "empty: LLVM kernel has no loads or stores");
  auto asm_empty =
      generate(empty + empty, options_for(genType::ASM, "empty")).source;
  check(!contains(asm_empty, "movss"), "empty: asm kernel has no float moves");
}

static std::vector<float> interpret(const Linearizer &lin, size_t numel, const std::vector<float> *held) {
  std::unordered_map<const IOp *, size_t> slot;
  std::vector<size_t> end(lin.iops.size()), stack;
  for (size_t i = 0; i < lin.iops.size(); i++) {
    slot[lin.iops[i].get()] = i;
    if (lin.iops[i]->op == Op::LOOP) stack.push_back(i);
    if (lin.iops[i]->op == Op::ENDLOOP) {
      if (stack.empty()) throw std::runtime_error("interpret: unmatched end");
      end[stack.back()] = i; stack.pop_back();
    }
  }
  std::vector<std::vector<float>> buffers;
  std::vector<std::vector<bool>> written;
  for (auto &spec : lin.buffer_specs) {
    size_t n = host_count(spec.shape);
    buffers.emplace_back(n, std::numeric_limits<float>::quiet_NaN());
    written.emplace_back(n, spec.role == BufferRole::Input);
    if (spec.role == BufferRole::Input && n) {
      auto t = spec.source->tensor;
      const auto data = t->values();
      std::copy(data.begin(), data.end(), buffers.back().begin());
    }
  }
  if (buffers.empty()) throw std::runtime_error("interpret: descriptors required");
  if (held) {
    buffers.back() = *held;
    written.back().assign(held->size(), true);
  }
  std::vector<float> f(lin.iops.size());
  std::vector<int64_t> v(lin.iops.size());
  for (size_t pc = 0; pc < lin.iops.size(); pc++) {
    const IOp &u = *lin.iops[pc];
    auto id = [&](size_t k) { return slot.at(u.src.at(k).get()); };
    auto in = [&](size_t k) { return f[id(k)]; };
    auto iv = [&](size_t k) { return v[id(k)]; };
    switch (u.op) {
    case Op::DEFINE_GLOBAL: v[pc] = std::get<int>(u.arg); break;
    case Op::CONST:
      if (u.dtype == Dtype::INT) v[pc] = std::get<int>(u.arg);
      else f[pc] = std::get<float>(u.arg);
      break;
    case Op::LOOP:
      v[pc] = std::get<int>(u.arg);
      if (v[pc] >= iv(0)) pc = end[pc];
      break;
    case Op::ENDLOOP: {
      size_t loop = id(0);
      if (++v[loop] < v[slot.at(lin.iops[loop]->src[0].get())]) pc = loop;
      break;
    }
    case Op::IADD: v[pc] = iv(0)+iv(1); break;
    case Op::IMUL: v[pc] = iv(0)*iv(1); break;
    case Op::IDIV: v[pc] = iv(0)/iv(1); break;
    case Op::IREM: v[pc] = iv(0)%iv(1); break;
    case Op::DEFINE_ACC: f[pc] = in(0); break;
    case Op::READ_ACC: f[pc] = in(0); break;
    case Op::WRITE_ACC: f[id(0)] = in(1); break;
    case Op::LOAD: {
      size_t b = static_cast<size_t>(iv(0)), x = static_cast<size_t>(iv(1));
      if (!written.at(b).at(x)) throw std::runtime_error("interpret: uninitialized scratch read");
      f[pc] = buffers.at(b).at(x); break;
    }
    case Op::STORE: {
      size_t b = static_cast<size_t>(iv(0)), x = static_cast<size_t>(iv(1));
      bool masked = false;
      for (size_t k = 3; k < u.src.size(); k++) {
        const IOp &select = *u.src[k];
        const int64_t d = v[slot.at(select.src[0].get())] - v[slot.at(select.src[1].get())];
        masked = masked || d < 0 || d >= std::get<int>(select.arg);
      }
      if (masked) break;
      if (lin.buffer_specs.at(b).role == BufferRole::Input) throw std::runtime_error("interpret: input store");
      buffers.at(b).at(x) = in(2); written.at(b).at(x) = true; break;
    }
    case Op::ADD: f[pc] = in(0)+in(1); break;
    case Op::SUB: f[pc] = in(0)-in(1); break;
    case Op::MUL: f[pc] = in(0)*in(1); break;
    case Op::DIV: f[pc] = in(0)/in(1); break;
    case Op::EXP: f[pc] = std::exp(in(0)); break;
    case Op::LOG: f[pc] = std::log(in(0)); break;
    case Op::SQRT: f[pc] = std::sqrt(in(0)); break;
    case Op::TANH: f[pc] = std::tanh(in(0)); break;
    case Op::ERF: f[pc] = std::erf(in(0)); break;
    case Op::POW: f[pc] = std::pow(in(0), in(1)); break;
    case Op::SIN: f[pc] = std::sin(in(0)); break;
    case Op::COS: f[pc] = std::cos(in(0)); break;
    case Op::ABS: f[pc] = std::fabs(in(0)); break;
    case Op::MINIMUM: f[pc] = host_min(in(0),in(1)); break;
    case Op::MAXIMUM: f[pc] = host_max(in(0),in(1)); break;
    case Op::WHERE: f[pc] = in(0) != 0.0f ? in(1) : in(2); break;
    case Op::CMPLT: f[pc] = in(0) < in(1) ? 1.0f : 0.0f; break;
    case Op::CMPEQ:
      f[pc] = (u.src[0]->dtype == Dtype::INT ? iv(0) == iv(1) : in(0) == in(1)) ? 1.0f : 0.0f;
      break;
    case Op::INDEX: {
      const int64_t bound = std::get<int>(u.arg);
      if (u.src.size() == 2) {
        const int64_t d = iv(0) - iv(1);
        v[pc] = d >= 0 && d < bound ? d : 0;
        break;
      }
      float x = in(0);
      v[pc] = x >= 0.0f && x < static_cast<float>(bound) ? static_cast<int64_t>(x) : 0;
      break;
    }
    case Op::ITOF: f[pc] = static_cast<float>(iv(0)); break;
    case Op::RAND:
      f[pc] = host_uniform_at(in(0), static_cast<uint32_t>(std::get<int>(u.arg)), static_cast<uint32_t>(iv(1)));
      break;
    default: throw std::runtime_error("interpret: unexpected " + op_to_str(u.op));
    }
  }
  if (buffers.back().size() != numel) throw std::runtime_error("interpret: output size");
  for (bool w : written.back()) if (!w) throw std::runtime_error("interpret: output not written");
  return buffers.back();
}

static bool same_float(float got, float want) {
  return std::isnan(want) ? std::isnan(got) : bits_of(got) == bits_of(want);
}

static void test_numeric_case_inventory() {
  std::ifstream file(INTELLECT_NUMERIC_CASE_NAMES);
  check(file.good(), "inventory: cannot read " INTELLECT_NUMERIC_CASE_NAMES);
  std::set<std::string> listed, built;
  for (std::string name; file >> name;)
    check(listed.insert(name).second, "inventory: duplicate " + name);
  for (const auto &c : numeric_cases())
    check(built.insert(c.name).second, "inventory: numeric_cases() repeats " + c.name);
  for (const auto &name : built)
    check(listed.count(name), "inventory: add " + name + " to tests/support/numeric_case_names.txt");
  for (const auto &name : listed)
    check(built.count(name), "inventory: remove " + name + " from tests/support/numeric_case_names.txt");
}

static void test_numeric_ir() {
  size_t split = 0;
  for (const auto &c : all_numeric_cases()) {
    const auto references = case_references(c);
    Tensors inputs;
    for (auto &h : c.inputs) inputs.push_back(array(h.shape, h.values));
    for (bool opt : {false, true})
      for (bool nests : {false, true}) {
        std::string tag = "IR/" + c.name + (opt ? "/opt" : "/noopt") + (nests ? "/nests" : "");
        auto out = c.build(inputs);
        KernelPlan plan;
        auto lin = linearize_tensor(out, opt, nests, &plan);
        const auto &expected = references.of(plan);
        split += !nests && has_split_sum(plan);
        check(out->shape == expected.shape, tag + ": shape");
        auto got = interpret(lin, expected.values.size());
        for (size_t i = 0; i < got.size(); i++)
          check(host_matches(got[i], expected.values[i], c.tolerance()),
                tag + ": value " + std::to_string(i));
      }
  }
  const size_t expected_split = test_schedule == ScheduleMode::Default ? 40 : 0;
  check(split == expected_split, "IR: " + std::to_string(split) +
        " plans split a sum, expected " + std::to_string(expected_split));
}

static void test_loop_nests() {
  auto x3 = zeros({3, 3, 10}), x4 = zeros({3, 2, 3, 5}), bias = zeros({10});
  auto heads = permute(reshape(x3, {3, 3, 2, 5}), {0, 2, 1, 3});
  struct Case {
    std::string name;
    TensorPtr out;
    size_t depth;
  };
  const Case cases[] = {
      {"split_heads", heads * tensor(0.5f), 4},
      {"merge_heads", reshape(permute(x4, {0, 2, 1, 3}), {3, 3, 10}) + bias, 4},
      {"bias", x3 + bias, 2},
      {"round_trip", reshape(permute(heads, {0, 2, 1, 3}), {3, 3, 10}) * tensor(0.5f), 1},
  };
  auto divisions = [](const Linearizer &lin) {
    return std::count_if(lin.iops.begin(), lin.iops.end(), [](const IOpPtr &u) {
      return u->op == Op::IDIV || u->op == Op::IREM;
    });
  };
  for (const auto &c : cases) {
    const std::string tag = "loop nests/" + c.name;
    auto nested = linearize_tensor(c.out, true, true);
    auto flat = linearize_tensor(c.out, true, false);
    check(nested.stage_specs.size() == 1 && nested.stage_specs[0].loops.size() == c.depth,
          tag + ": one loop per divided stride");
    check(divisions(nested) == 0, tag + ": nested index math divides");
    check((divisions(flat) == 0) == (c.depth == 1), tag + ": flat index math divides");
    auto llvm = generate(c.out, options_for(genType::LLVM, "nests"));
    check(!contains(llvm.source, "udiv") && !contains(llvm.source, "urem"),
          tag + ": LLVM divides an index");
    auto x86 = generate(c.out, options_for(genType::ASM, "nests"));
    check(!contains(x86.source, "divq"), tag + ": assembly divides an index");
  }

  const auto numeric = numeric_cases();
  auto build = [&](const std::string &name) {
    const auto c = std::find_if(numeric.begin(), numeric.end(),
                                [&](const NumericCase &n) { return n.name == name; });
    if (c == numeric.end())
      throw std::logic_error("no numeric case " + name);
    Tensors inputs;
    for (const auto &h : c->inputs)
      inputs.push_back(array(h.shape, h.values));
    return std::make_pair(c->build(inputs), c->ref(c->inputs));
  };
  auto fused = [&](const std::string &name, bool nests) {
    const auto [out, expected] = build(name);
    ComputationGraph cg;
    auto root = cg.lower(out);
    cg.optimize(root);
    Linearizer lin;
    lin.linearize(plan_stages(root, genType::C, ScheduleMode::Default), genType::C, nests);
    auto got = interpret(lin, expected.values.size());
    for (size_t i = 0; i < got.size(); i++)
      check(host_matches(got[i], expected.values[i], 0.0f),
            "loop nests/" + name + (nests ? "" : "/flat") + ": value " + std::to_string(i));
    return lin;
  };
  auto inner_loops = [](const Linearizer &lin, const StageDescriptor &stage) {
    size_t loops = 0;
    for (size_t i = stage.instruction_begin; i < stage.instruction_end; i++)
      loops += lin.iops[i]->op == Op::LOOP;
    return loops - stage.loops.size();
  };

  check(divisions(fused("movement_regrouped_transpose", true)) > 0,
        "loop nests/regrouped: a cut that no loop serves divides");

  auto pool = fused("conv2d_pool_view", true);
  const auto &sum_stage = pool.stage_specs.at(1);
  check(sum_stage.loops.size() == 4 && inner_loops(pool, sum_stage) == 3,
        "loop nests/pool_view: one loop per output and per reduced coordinate");
  check(divisions(pool) == 0, "loop nests/pool_view: nested index math divides");
  auto pool_flat = fused("conv2d_pool_view", false);
  check(inner_loops(pool_flat, pool_flat.stage_specs.at(1)) == 1,
        "loop nests/pool_view: the flat lowering runs one step loop");
  auto pool_out = build("conv2d_pool_view").first;
  auto pool_options = [](genType backend) {
    auto options = options_for(backend, "pool");
    options.schedule = ScheduleMode::Default;
    return options;
  };
  auto pool_llvm = generate(pool_out, pool_options(genType::LLVM));
  check(!contains(pool_llvm.source, "udiv") && !contains(pool_llvm.source, "urem"),
        "loop nests/pool_view: LLVM divides an index");
  check(!contains(generate(pool_out, pool_options(genType::ASM)).source, "divq"),
        "loop nests/pool_view: assembly divides an index");

  auto lin = linearize_tensor(cases[0].out, true, true);
  auto &loops = lin.stage_specs[0].loops;
  auto store = find_op(lin, Op::STORE);
  const auto position = store->src[1];
  store->src[1] = loops.back();
  expect_throw([&] { validate_kernel(lin, "k"); },
               "loop nests: verifier rejects a STORE at the innermost loop index");
  store->src[1] = position;
  std::swap(loops[1], loops[2]);
  expect_throw([&] { CodegenC().generate(lin, "k"); },
               "loop nests: C rejects stage_specs naming another nest");
  std::swap(loops[1], loops[2]);
  loops.back()->arg = 1;
  expect_throw([&] { validate_kernel(lin, "k"); },
               "loop nests: verifier rejects a nest loop that starts past 0");
  loops.back()->arg = 0;
  CodegenC().generate(lin, "k");
}

static void test_output_lanes() {
  HostRandom rng(31);
  auto host_x = host_random(rng, {8, 5, 3}), host_w = host_random(rng, {1, 5, 1});
  auto out = sum(array(host_x.shape, host_x.values) * array(host_w.shape, host_w.values), {1});
  auto expected = host_reduce(host_binary('*', host_x, host_w), ReduceKind::Sum, {1}, false);
  ComputationGraph cg;
  auto root = cg.lower(out);
  cg.optimize(root);
  auto plan = plan_stages(root, genType::C, ScheduleMode::Default);
  check(plan.stages.size() == 1 &&
            plan.stages[0].schedule == cpu_lanes_schedule(8, 0).of(plan.stages[0]),
        "lanes: Default takes 8 lanes along the axis the factor is broadcast along");
  auto unlaned = plan;
  unlaned.stages[0].schedule = {};
  Linearizer scalar;
  scalar.linearize(unlaned, genType::C, true);
  plan.stages[0].schedule = cpu_lanes_schedule(4, 0).of(plan.stages[0]);
  Linearizer lin;
  lin.linearize(plan, genType::C, true);
  const auto &stage = lin.stage_specs.at(0);
  check(stage.iterations == 6 && stage.output_numel == 24, "lanes: 24 outputs in 6 iterations");
  check(std::count_if(lin.iops.begin(), lin.iops.end(), [](const IOpPtr &u) { return u->op == Op::STORE; }) == 4 &&
            std::count_if(lin.iops.begin(), lin.iops.end(),
                          [](const IOpPtr &u) { return u->op == Op::DEFINE_ACC; }) == 4,
        "lanes: one accumulator and one store per lane");
  const auto got = interpret(lin, expected.values.size());
  for (size_t i = 0; i < got.size(); i++)
    check(host_matches(got[i], expected.values[i], 0.0f), "lanes: value " + std::to_string(i));
  check(got == interpret(scalar, expected.values.size()), "lanes: the unlaned stage's values");
  validate_stages(lin, "k");
  CodegenC().generate(lin, "k");
  CodegenLLVM().generate(lin, "k");

  using Mutation = std::function<void(Linearizer &)>;
  const std::pair<const char *, Mutation> mutations[] = {
    {"a missing lane store", [](Linearizer &l) {
       l.iops.erase(std::find(l.iops.begin(), l.iops.end(), find_op(l, Op::STORE, 3)));
     }},
    {"two lanes at one position", [](Linearizer &l) { find_op(l, Op::STORE, 2)->src[1] = find_op(l, Op::STORE, 1)->src[1]; }},
    {"lanes out of order", [](Linearizer &l) {
       std::swap(find_op(l, Op::STORE, 1)->src[1], find_op(l, Op::STORE, 2)->src[1]);
     }},
    {"a lane at the unlaned position", [](Linearizer &l) {
       find_op(l, Op::STORE, 0)->src[1] = l.stage_specs[0].loops.back();
     }},
  };
  for (const auto &[name, mutate] : mutations) {
    Linearizer bad;
    bad.linearize(plan, genType::C, true);
    mutate(bad);
    expect_throw([&] { validate_kernel(bad, "k"); }, std::string("lanes: verifier rejects ") + name);
  }
  Linearizer miscounted;
  miscounted.linearize(plan, genType::C, true);
  miscounted.stage_specs[0].iterations = 24;
  expect_throw([&] { CodegenC().generate(miscounted, "k"); },
               "lanes: C rejects stage_specs that count outputs as iterations");
}

static void test_unroll_tail() {
  HostRandom rng(93);
  auto host_a = host_random(rng, {3, 5}), host_b = host_random(rng, {5, 5}), host_c = host_random(rng, {5});
  auto out = matmul(array(host_a.shape, host_a.values), array(host_b.shape, host_b.values)) +
             array(host_c.shape, host_c.values);
  const auto expected = host_binary('+', host_matmul(host_a, host_b), host_c);
  ComputationGraph cg;
  auto root = cg.lower(out);
  cg.optimize(root);
  auto plan = plan_stages(root, genType::C, ScheduleMode::Default);
  check(plan.stages.size() == 1, "tail: the bias fuses into the matmul's stage");
  auto scalar_plan = plan;
  scalar_plan.stages[0].schedule = {};
  plan.stages[0].schedule = {ScheduleKind::Scalar, 0, {{TransformKind::Unroll, 0, 4}}};
  for (bool nests : {false, true}) {
    Linearizer scalar, lin;
    scalar.linearize(scalar_plan, genType::C, nests);
    lin.linearize(plan, genType::C, nests);
    validate_stages(lin, "k");
    const auto &stage = lin.stage_specs.at(0);
    check(lin.stage_specs.size() == 1 && stage.output_numel == 15 && stage.iterations == 4 &&
              stage.loops.size() == 1 && stage.tail.size() == 1,
          "tail: 15 outputs in 3 iterations of 4 lanes and 1 of 3");
    auto count = [&](Op op) {
      return std::count_if(lin.iops.begin(), lin.iops.end(), [&](const IOpPtr &u) { return u->op == op; });
    };
    check(count(Op::STORE) == 7 && count(Op::DEFINE_ACC) == 7,
          "tail: one accumulator and one store per lane of each nest");
    const auto got = interpret(lin, expected.values.size());
    for (size_t i = 0; i < got.size(); i++)
      check(host_matches(got[i], expected.values[i], 0.0f), "tail: value " + std::to_string(i));
    check(got == interpret(scalar, expected.values.size()), "tail: the scalar stage's values");
  }
  using Mutation = std::function<void(Linearizer &)>;
  const std::pair<const char *, Mutation> mutations[] = {
    {"a missing tail store", [](Linearizer &l) {
       l.iops.erase(std::find(l.iops.begin(), l.iops.end(), find_op(l, Op::STORE, 6)));
     }},
    {"a tail store at a position of the nest",
     [](Linearizer &l) { find_op(l, Op::STORE, 4)->src[1] = find_op(l, Op::STORE, 0)->src[1]; }},
    {"two tail lanes at one position",
     [](Linearizer &l) { find_op(l, Op::STORE, 6)->src[1] = find_op(l, Op::STORE, 5)->src[1]; }},
    {"tail lanes out of order", [](Linearizer &l) {
       std::swap(find_op(l, Op::STORE, 5)->src[1], find_op(l, Op::STORE, 6)->src[1]);
     }},
    {"a nest lane at a tail position",
     [](Linearizer &l) { find_op(l, Op::STORE, 3)->src[1] = find_op(l, Op::STORE, 4)->src[1]; }},
    {"no tail", [](Linearizer &l) {
       const auto tail = std::find(l.iops.begin(), l.iops.end(), l.stage_specs[0].tail[0]);
       l.iops.erase(tail, l.iops.end());
     }},
  };
  for (const auto &[name, mutate] : mutations) {
    Linearizer bad;
    bad.linearize(plan, genType::C, true);
    validate_kernel(bad, "k");
    mutate(bad);
    expect_throw([&] { validate_kernel(bad, "k"); }, std::string("tail: verifier rejects ") + name);
  }
  for (bool rewrites : {false, true}) {
    Linearizer hand;
    hand.buffer_specs = {{BufferRole::Scratch, {6}, nullptr}, {BufferRole::Output, {6}, nullptr}};
    auto add = [&](Op op, Dtype dtype, Args arg, std::vector<IOpPtr> src) {
      auto u = std::make_shared<IOp>();
      u->op = op;
      u->dtype = dtype;
      u->arg = std::move(arg);
      u->id = static_cast<int>(hand.iops.size());
      u->src = std::move(src);
      hand.iops.push_back(u);
      return u;
    };
    auto integer = [&](int value) { return add(Op::CONST, Dtype::INT, value, {}); };
    auto loop = [&](const IOpPtr &bound) { return add(Op::LOOP, Dtype::INT, 0, {bound}); };
    auto store = [&](const IOpPtr &buffer, const IOpPtr &index, const IOpPtr &value) {
      add(Op::STORE, Dtype::FLOAT, 0, {buffer, index, value});
    };
    auto one = [&] { return add(Op::CONST, Dtype::FLOAT, 1.0f, {}); };
    const auto scratch = add(Op::DEFINE_GLOBAL, Dtype::FLOAT, 0, {});
    const auto output = add(Op::DEFINE_GLOBAL, Dtype::FLOAT, 1, {});
    const auto c1 = integer(1), c2 = integer(2), c3 = integer(3), c4 = integer(4), c5 = integer(5),
               c6 = integer(6);
    const auto o = loop(c2), i = loop(c2);
    store(scratch, add(Op::IADD, Dtype::INT, 0, {add(Op::IMUL, Dtype::INT, 0, {o, c2}), i}), one());
    add(Op::ENDLOOP, Dtype::FLOAT, 0, {i});
    if (rewrites) {
      const auto slice = add(Op::IMUL, Dtype::INT, 0, {o, c3});
      const auto read = add(Op::LOAD, Dtype::FLOAT, 0, {scratch, add(Op::IADD, Dtype::INT, 0, {slice, c2})});
      store(scratch, slice, read);
    }
    add(Op::ENDLOOP, Dtype::FLOAT, 0, {o});
    const auto t = loop(c1);
    store(scratch, c4, one());
    store(scratch, c5, one());
    add(Op::ENDLOOP, Dtype::FLOAT, 0, {t});
    const auto j = loop(c6);
    store(output, j, add(Op::LOAD, Dtype::FLOAT, 0, {scratch, j}));
    add(Op::ENDLOOP, Dtype::FLOAT, 0, {j});
    if (rewrites)
      expect_throw([&] { validate_kernel(hand, "k"); },
                   "tail: verifier rejects slice rewrites in a nest that a tail completes");
    else
      validate_kernel(hand, "k");
  }

  Linearizer lin;
  lin.linearize(plan, genType::C, true);
  auto records = lin;
  records.stage_specs[0].tail.clear();
  expect_throw([&] { validate_stages(records, "k"); }, "tail: a stage record without its tail");
  records = lin;
  records.stage_specs[0].iterations = 3;
  expect_throw([&] { validate_stages(records, "k"); }, "tail: a stage record without the tail's iteration");
}

static void test_padded_lanes() {
  HostRandom rng(57);
  auto host_x = host_random(rng, {2, 4, 3}), host_a = host_random(rng, {6, 3}), host_b = host_random(rng, {3, 4}),
       host_y = host_random(rng, {3, 5});
  const auto x = array(host_x.shape, host_x.values), a = array(host_a.shape, host_a.values),
             b = array(host_b.shape, host_b.values), y = array(host_y.shape, host_y.values);
  using T = TransformKind;
  struct Case {
    const char *name;
    TensorPtr out;
    HostTensor expected;
    std::vector<Transform> transforms;
  };
  const Case cases[] = {
      {"lanes that are the whole nest", sum(y, {1}), host_reduce(host_y, ReduceKind::Sum, {1}, false),
       {{T::Pad, 0, 4}, {T::Unroll, 0, 4}}},
      {"padded column lanes past every real column", sum(x, {2}), host_reduce(host_x, ReduceKind::Sum, {2}, false),
       {{T::Split, 0, 4}, {T::Pad, 1, 32}, {T::Split, 1, 16}, {T::Unroll, 1, 2}, {T::Unroll, 0, 2}}},
      {"padded column lanes 2 apart", sum(x, {2}), host_reduce(host_x, ReduceKind::Sum, {2}, false),
       {{T::Split, 0, 4}, {T::Pad, 1, 32}, {T::Split, 1, 2}, {T::Unroll, 1, 2}, {T::Unroll, 0, 2}}},
      {"a matmul's padded column lanes past every real column", matmul(a, b), host_matmul(host_a, host_b),
       {{T::Split, 0, 4}, {T::Pad, 1, 32}, {T::Split, 1, 16}, {T::Unroll, 1, 2}, {T::Split, 0, 2}, {T::Unroll, 1, 2}}},
  };
  for (const auto &c : cases) {
    const std::string tag = std::string("padded lanes: ") + c.name;
    ComputationGraph cg;
    auto root = cg.lower(c.out);
    cg.optimize(root);
    auto plan = plan_stages(root, genType::CUDA, ScheduleMode::Baseline);
    plan.stages.at(0).schedule = {};
    plan.stages[0].schedule.transforms = c.transforms;
    validate_plan(plan, genType::CUDA);
    Linearizer lin;
    lin.linearize(plan, genType::CUDA);
    validate_stages(lin, "k");
    const auto got = interpret(lin, c.expected.values.size());
    for (size_t i = 0; i < got.size(); i++)
      check(host_matches(got[i], c.expected.values[i], 0.0f), tag + ": value " + std::to_string(i));
    generate_cuda(plan, "k");
  }
}

static void test_index_dag() {
  Linearizer hand;
  hand.buffer_specs = {{BufferRole::Output, {6}, nullptr}};
  auto add = [&](Op op, Dtype dtype, Args arg, std::vector<IOpPtr> src) {
    auto u = std::make_shared<IOp>();
    u->op = op;
    u->dtype = dtype;
    u->arg = std::move(arg);
    u->id = static_cast<int>(hand.iops.size());
    u->src = std::move(src);
    hand.iops.push_back(u);
    return u;
  };
  auto integer = [&](int value) { return add(Op::CONST, Dtype::INT, value, {}); };
  auto op = [&](Op o, const IOpPtr &x, const IOpPtr &y) { return add(o, Dtype::INT, 0, {x, y}); };
  const auto output = add(Op::DEFINE_GLOBAL, Dtype::FLOAT, 0, {});
  const auto c0 = integer(0), c2 = integer(2), c3 = integer(3);
  auto double_paths_64_times = [&](IOpPtr x) {
    for (int k = 0; k < 64; k++)
      x = op(Op::IADD, op(Op::IMUL, x, c0), x);
    return x;
  };
  const auto row = add(Op::LOOP, Dtype::INT, 0, {c2}), column = add(Op::LOOP, Dtype::INT, 0, {c3});
  add(Op::STORE, Dtype::FLOAT, 0,
      {output, double_paths_64_times(op(Op::IADD, op(Op::IMUL, row, c3), column)),
       add(Op::CONST, Dtype::FLOAT, 1.0f, {})});
  add(Op::ENDLOOP, Dtype::FLOAT, 0, {column});
  const auto again = add(Op::LOOP, Dtype::INT, 0, {c3});
  const auto at = double_paths_64_times(op(Op::IADD, op(Op::IMUL, row, c3), again));
  add(Op::STORE, Dtype::FLOAT, 0, {output, at, add(Op::LOAD, Dtype::FLOAT, 0, {output, at})});
  add(Op::ENDLOOP, Dtype::FLOAT, 0, {again});
  add(Op::ENDLOOP, Dtype::FLOAT, 0, {row});
  validate_kernel(hand, "k");
}

static void test_asm_frame_limit() {
  auto kernel = [](int values) {
    Linearizer hand;
    hand.buffer_specs = {{BufferRole::Output, {1}, nullptr}};
    auto add = [&](Op op, Dtype dtype, Args arg, std::vector<IOpPtr> src) {
      auto u = std::make_shared<IOp>();
      u->op = op;
      u->dtype = dtype;
      u->arg = std::move(arg);
      u->id = static_cast<int>(hand.iops.size());
      u->src = std::move(src);
      hand.iops.push_back(u);
      return u;
    };
    const auto output = add(Op::DEFINE_GLOBAL, Dtype::FLOAT, 0, {});
    const auto zero = add(Op::CONST, Dtype::INT, 0, {}), one = add(Op::CONST, Dtype::INT, 1, {});
    const auto loop = add(Op::LOOP, Dtype::INT, 0, {one});
    for (int k = 0; k < values; k++)
      add(Op::IADD, Dtype::INT, 0, {loop, zero});
    add(Op::STORE, Dtype::FLOAT, 0, {output, loop, add(Op::CONST, Dtype::FLOAT, 1.0f, {})});
    add(Op::ENDLOOP, Dtype::FLOAT, 0, {loop});
    return hand;
  };
  const int output_pointer = 8, loop = 8, float_value = 4, sum = 8;
  const int sums_that_fit = (512 * 1024 - output_pointer - loop - float_value) / sum;
  CodegenX86(X86ABI::SystemV).generate(kernel(sums_that_fit), "k");
  std::string message;
  try {
    CodegenX86(X86ABI::SystemV).generate(kernel(sums_that_fit + 1), "k");
  } catch (const std::runtime_error &e) {
    message = e.what();
  }
  check(message.find("use the C or LLVM backend") != std::string::npos,
        "asm frame: a kernel past 512 KiB of stack slots is rejected: " + message);
}

static void test_wgsl_output_blocks() {
  HostRandom rng(90);
  auto host = [&](std::vector<int> shape) { return host_random(rng, std::move(shape)); };
  auto input = [](const HostTensor &h) { return array(h.shape, h.values); };
  struct Case {
    const char *name;
    TensorPtr out;
    HostTensor expected;
    Op compute;
    TestSchedule block;
  };
  std::vector<Case> cases;
  {
    auto a = host({8, 5}), b = host({5, 12});
    cases.push_back({"matmul 4x4", matmul(input(a), input(b)), host_matmul(a, b), Op::MATMUL,
                     wgsl_block_schedule(4, 4, 0, 1)});
    cases.push_back({"matmul rows only", matmul(input(a), input(b)), host_matmul(a, b), Op::MATMUL,
                     wgsl_block_schedule(8, 1, 0, 0)});
    cases.push_back({"matmul columns only", matmul(input(a), input(b)), host_matmul(a, b),
                     Op::MATMUL, wgsl_block_schedule(1, 2, 0, 1)});
  }
  {
    auto a = host({2, 1, 4, 3}), b = host({3, 6, 3}), bias = host({6});
    cases.push_back({"batched matmul with an epilogue",
                     matmul(input(a), permute(input(b), {0, 2, 1})) + input(bias),
                     host_binary('+', host_matmul(a, host_permute(b, {0, 2, 1})), bias), Op::MATMUL,
                     wgsl_block_schedule(2, 2, 2, 3)});
  }
  {
    auto x = host({2, 6, 5, 8}), w = host({4, 6, 3, 3}), bias = host({4});
    cases.push_back({"conv2d channels by columns",
                     nn::conv2d(input(x), input(w), input(bias), 1, 1),
                     host_conv2d(x, w, &bias, {3, 1, 1}, {3, 1, 1}, 1), Op::REDUCE,
                     wgsl_block_schedule(4, 8, 1, 3)});
    cases.push_back({"conv2d batches by rows", nn::conv2d(input(x), input(w), nullptr, 1, 1),
                     host_conv2d(x, w, nullptr, {3, 1, 1}, {3, 1, 1}, 1), Op::REDUCE,
                     wgsl_block_schedule(2, 1, 0, 0)});
  }
  {
    auto x = host({1, 4, 9, 8}), w = host({6, 2, 3, 3});
    cases.push_back({"strided grouped conv2d", nn::conv2d(input(x), input(w), nullptr, 2, 1, 1, 2),
                     host_conv2d(x, w, nullptr, {3, 2, 1}, {3, 2, 1}, 2), Op::REDUCE,
                     wgsl_block_schedule(2, 4, 1, 4)});
  }
  {
    auto x = host({4, 7, 6}), w = host({1, 7, 6}), bias = host({4, 1});
    cases.push_back({"mean of a product with an epilogue",
                     mean(input(x) * input(w), {1}) + input(bias),
                     host_binary('+', host_reduce(host_binary('*', x, w), ReduceKind::Mean, {1}, false), bias),
                     Op::REDUCE, wgsl_block_schedule(4, 2, 0, 1)});
    cases.push_back({"max", (max)(input(x), {1}), host_reduce(x, ReduceKind::Max, {1}, false),
                     Op::REDUCE, wgsl_block_schedule(2, 2, 0, 1)});
  }
  for (const auto &c : cases) {
    const std::string tag = std::string("output block ") + c.name + ": ";
    ComputationGraph cg;
    auto root = cg.lower(c.out);
    cg.optimize(root);
    auto plan = plan_stages(root, genType::WGSL, ScheduleMode::Baseline);
    size_t stage = plan.stages.size();
    for (size_t i = 0; i < plan.stages.size(); i++)
      if (plan.stages[i].compute && plan.stages[i].compute->op == c.compute)
        stage = i;
    check(stage < plan.stages.size(), tag + "has its compute stage");
    const int lanes = c.block.lanes[0] * c.block.lanes[1];
    const size_t numel = host_count(plan.stages[stage].value->shape);
    for (bool nests : {false, true}) {
      Linearizer scalar;
      scalar.linearize(plan, genType::WGSL, nests);
      auto blocked = plan;
      blocked.stages[stage].schedule = c.block.of(plan.stages[stage]);
      check(loop_nest(blocked.stages[stage]).lanes() == lanes, tag + "its lanes in the nest");
      Linearizer lin;
      lin.linearize(blocked, genType::WGSL, nests);
      validate_stages(lin, "k");
      size_t at = 0;
      for (size_t i = 0; i < stage; i++)
        at += host_count(plan.stages[i].value->shape) != 0;
      const auto &spec = lin.stage_specs.at(at);
      check(spec.output_numel == numel && spec.iterations == numel / lanes,
            tag + "one iteration per block");
      auto count = [&](Op op) {
        return std::count_if(lin.iops.begin() + spec.instruction_begin, lin.iops.begin() + spec.instruction_end,
                             [&](const IOpPtr &u) { return u->op == op; });
      };
      check(count(Op::STORE) == lanes && count(Op::DEFINE_ACC) == lanes,
            tag + "one accumulator and one store per lane");
      const auto got = interpret(lin, c.expected.values.size());
      for (size_t i = 0; i < got.size(); i++)
        check(host_matches(got[i], c.expected.values[i], 0.0f), tag + "value " + std::to_string(i));
      check(got == interpret(scalar, c.expected.values.size()), tag + "the scalar stage's values");
    }
  }

  auto a = host({2, 8, 3}), b = host({2, 3, 8});
  ComputationGraph cg;
  auto root = cg.lower(matmul(input(a), input(b)));
  cg.optimize(root);
  auto plan = plan_stages(root, genType::WGSL, ScheduleMode::Baseline);
  plan.stages[0].schedule = wgsl_block_schedule(4, 4, 1, 2).of(plan.stages[0]);
  using Mutation = std::function<void(Linearizer &)>;
  const std::pair<const char *, Mutation> mutations[] = {
    {"a missing lane store", [](Linearizer &l) {
       l.iops.erase(std::find(l.iops.begin(), l.iops.end(), find_op(l, Op::STORE, 15)));
     }},
    {"two lanes at one position", [](Linearizer &l) { find_op(l, Op::STORE, 9)->src[1] = find_op(l, Op::STORE, 5)->src[1]; }},
    {"rows out of order", [](Linearizer &l) {
       std::swap(find_op(l, Op::STORE, 0)->src[1], find_op(l, Op::STORE, 4)->src[1]);
     }},
    {"columns out of order", [](Linearizer &l) {
       std::swap(find_op(l, Op::STORE, 5)->src[1], find_op(l, Op::STORE, 6)->src[1]);
     }},
  };
  for (const auto &[name, mutate] : mutations) {
    Linearizer bad;
    bad.linearize(plan, genType::C, true);
    validate_kernel(bad, "k");
    mutate(bad);
    expect_throw([&] { validate_kernel(bad, "k"); }, std::string("output block: verifier rejects ") + name);
  }
}

static void test_group_placement() {
  auto ones = [](std::vector<int> shape) {
    return array(shape, std::vector<float>(static_cast<size_t>(checked_numel(shape)), 1.0f));
  };
  ComputationGraph cg;
  auto root = cg.lower(sum(ones({4, 100}), {1}));
  auto planned = [&](const IOpPtr &node, genType backend, std::vector<Transform> transforms) {
    auto plan = plan_stages(node, backend, ScheduleMode::Baseline);
    check(plan.stages.size() == 1, "groups: the fixture is one stage");
    plan.stages[0].schedule.transforms = std::move(transforms);
    return plan;
  };
  auto count = [](const Linearizer &lin, Op op) {
    const auto &stage = lin.stage_specs.at(0);
    size_t n = 0;
    for (size_t i = stage.instruction_begin; i < stage.instruction_end; i++)
      n += lin.iops[i]->op == op;
    return n;
  };
  auto bound = [](const IOpPtr &loop) { return std::get<int>(loop->src[0]->arg); };
  const std::vector<Transform> group{{TransformKind::Group, 1, 32}};

  for (bool nests : {false, true}) {
    Linearizer c;
    c.linearize(planned(root, genType::C, group), genType::C, nests);
    validate_stages(c, "k");
    check(count(c, Op::DEFINE_ACC) == 32 && !c.stage_specs[0].reduction,
          "groups: C keeps 32 accumulators, which no thread deals");
  }
  Linearizer scalar, cuda;
  scalar.linearize(planned(root, genType::CUDA, {}), genType::CUDA);
  cuda.linearize(planned(root, genType::CUDA, group), genType::CUDA);
  validate_stages(cuda, "k");
  check(cuda.pretty_print() == scalar.pretty_print(), "groups: a CUDA stage is the scalar reduction");
  const auto &dealt = cuda.stage_specs[0].reduction;
  check(dealt && dealt->loop && dealt->loop->op == Op::LOOP && bound(dealt->loop) == 100 &&
            dealt->acc->op == Op::DEFINE_ACC && dealt->update->op == Op::ADD &&
            count(cuda, Op::DEFINE_ACC) == 1 && cuda.stage_specs[0].loops.size() == 1 &&
            cuda.stage_specs[0].loops[0] != dealt->loop,
        "groups: the descriptor names the step loop, its accumulator and its update");

  auto grid = cg.lower(sum(ones({4, 4, 25}) * ones({4, 1}), {1, 2}));
  Linearizer nested, wgsl;
  nested.linearize(planned(grid, genType::WGSL, {}), genType::WGSL, true);
  wgsl.linearize(planned(grid, genType::WGSL, {{TransformKind::Group, 1, 64}}), genType::WGSL, true);
  check(count(nested, Op::LOOP) == 3 && !nested.stage_specs[0].reduction,
        "groups: a scalar WGSL sum over two axes nests its steps");
  check(count(wgsl, Op::LOOP) == 2 && wgsl.stage_specs[0].reduction &&
            bound(wgsl.stage_specs[0].reduction->loop) == 100,
        "groups: a grouped WGSL sum keeps one step loop");

  Linearizer one, maxima, elementwise;
  one.linearize(planned(cg.lower((min)(ones({4, 1}), {1})), genType::CUDA, {}), genType::CUDA);
  check(!one.stage_specs[0].reduction, "groups: a one-term min has no step loop, so no reduction");
  maxima.linearize(planned(cg.lower((max)(ones({4, 100}), {1})), genType::CUDA, {}), genType::CUDA);
  check(maxima.stage_specs[0].reduction && maxima.stage_specs[0].reduction->update->op == Op::MAXIMUM,
        "groups: a max updates with MAXIMUM");
  elementwise.linearize(planned(cg.lower(ones({4, 100}) * ones({4, 100})), genType::CUDA, {}),
                        genType::CUDA);
  check(!elementwise.stage_specs[0].reduction, "groups: an elementwise stage has no reduction");

  expect_error<std::invalid_argument>(
      [&] {
        Linearizer l;
        l.linearize(planned(root, genType::CUDA, {{TransformKind::Group, 1, 8}}), genType::CUDA);
      },
      "groups: 8 partials on CUDA");
  expect_error<std::invalid_argument>(
      [&] {
        Linearizer l;
        l.linearize(planned(root, genType::C, group), genType::ASM);
      },
      "groups: a group on assembly");
  expect_error<std::invalid_argument>(
      [&] {
        Linearizer l;
        l.linearize(planned(cg.lower((max)(ones({4, 100}), {1})), genType::C, group), genType::C);
      },
      "groups: partial maxima on C");
}

static void expect_writes_by_one_thread(const std::function<Linearizer()> &program,
                                          const std::string &name) {
  auto block = program();
  block.stage_specs[0].local = 1;
  expect_throw([&] { validate_stages(block, "k"); },
               name + ": verifier rejects a stage that writes from an inner loop run as one block");
  auto dealt = program();
  dealt.stage_specs[0].local = 1;
  dealt.stage_specs[0].dealt = {find_op(dealt, Op::LOOP, 1)};
  expect_throw([&] { validate_stages(dealt, "k"); },
               name + ": verifier rejects a stage whose copy is dealt over a block");
}

static void test_cpu_scatter() {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  HostTensor table{{3, 5, 2}, {}}, values{{3, 6, 2}, {}};
  for (int i = 0; i < 30; i++)
    table.values.push_back(i % 7 == 3 ? -0.0f : static_cast<float>(i) - 9.5f);
  for (int i = 0; i < 36; i++)
    values.values.push_back(i == 7 ? nan : i % 5 == 2 ? -0.0f : 0.25f * static_cast<float>(i - 11));
  HostTensor ids{{6}, {4.0f, 1.0f, 4.0f, -1.0f, 2.5f, 0.0f}};
  auto expected = host_scatter(table, ids, values, 1, true);
  auto out = scatter_add(array(table.shape, table.values), array(ids.shape, ids.values),
                         array(values.shape, values.values), 1);
  ComputationGraph cg;
  auto plan = plan_stages(cg.lower(out), genType::C);
  check(plan.stages.size() == 1 && plan.stages[0].schedule.kind == ScheduleKind::CpuScatter,
        "cpu scatter: Baseline C plan takes a CPU scatter");
  auto per_element = plan;
  per_element.stages[0].schedule = {};
  Linearizer scalar;
  scalar.linearize(per_element, genType::C, true);
  Linearizer lin;
  lin.linearize(plan, genType::C, true);
  const auto &stage = lin.stage_specs.at(0);
  check(stage.loops.size() == 1 && stage.iterations == 3 && stage.output_numel == 30 &&
            stage.read_buffers == std::vector<size_t>{0, 1, 2},
        "cpu scatter: three slice iterations that read only the inputs");
  const auto got = interpret(lin, expected.values.size());
  const auto want = interpret(scalar, expected.values.size());
  for (size_t i = 0; i < got.size(); i++) {
    check(host_matches(got[i], expected.values[i], 0.0f), "cpu scatter: value " + std::to_string(i));
    check(float_bits(got[i]) == float_bits(want[i]), "cpu scatter: per-element bits " + std::to_string(i));
  }
  validate_stages(lin, "k");
  CodegenC().generate(lin, "k");
  CodegenLLVM().generate(lin, "k");
  CodegenX86().generate(lin, "k");

  using Mutation = std::function<void(Linearizer &)>;
  const std::pair<const char *, Mutation> mutations[] = {
    {"a row index past the slice", [](Linearizer &l) { find_op(l, Op::INDEX)->arg = 6; }},
    {"a read of the destination before the copy", [](Linearizer &l) {
       find_op(l, Op::LOAD)->src[0] = find_op(l, Op::STORE)->src[0];
     }},
    {"a rewrite at the values' index, which spans other slices", [](Linearizer &l) {
       find_op(l, Op::STORE, 1)->src[1] = find_op(l, Op::LOAD, 3)->src[1];
     }},
    {"a copy that interleaves the slices", [](Linearizer &l) {
       auto make = [](Op op, std::vector<IOpPtr> src) {
         auto u = std::make_shared<IOp>();
         u->op = op;
         u->dtype = Dtype::INT;
         u->src = std::move(src);
         return u;
       };
       auto three = make(Op::CONST, {});
       three->arg = 3;
       auto scaled = make(Op::IMUL, {find_op(l, Op::LOOP, 1), three});
       auto at = make(Op::IADD, {scaled, find_op(l, Op::LOOP)});
       auto copy = find_op(l, Op::STORE);
       l.iops.insert(std::find(l.iops.begin(), l.iops.end(), copy), {three, scaled, at});
       copy->src[1] = at;
       renumber(l);
     }},
  };
  for (const auto &[name, mutate] : mutations) {
    Linearizer bad;
    bad.linearize(plan, genType::C, true);
    mutate(bad);
    expect_throw([&] { validate_kernel(bad, "k"); }, std::string("cpu scatter: verifier rejects ") + name);
  }
  Linearizer two_loops;
  two_loops.linearize(plan, genType::C, true);
  auto &copy_nest = two_loops.stage_specs[0];
  copy_nest.loops.push_back(find_op(two_loops, Op::LOOP, 1));
  copy_nest.iterations = 30;
  expect_throw([&] { CodegenC().generate(two_loops, "k"); },
               "cpu scatter: C rejects a rewriting stage split over two loops");
  expect_writes_by_one_thread([&] {
    Linearizer l;
    l.linearize(plan, genType::C, true);
    return l;
  }, "cpu scatter");

  ComputationGraph cuda_graph;
  auto cuda_per_element = plan_stages(cuda_graph.lower(out), genType::CUDA);
  check(cuda_per_element.stages.size() == 1 &&
            cuda_per_element.stages[0].schedule.kind == ScheduleKind::Scalar,
        "cuda scatter: narrow rows with few ids stay per element");
  auto rows_plan = cuda_per_element;
  rows_plan.stages[0].schedule = {ScheduleKind::CudaScatter};
  Linearizer rows, cuda_scalar;
  rows.linearize(rows_plan, genType::CUDA);
  cuda_scalar.linearize(cuda_per_element, genType::CUDA);
  check(rows.pretty_print() == cuda_scalar.pretty_print(),
        "cuda scatter: the stage's IR is the per-element program");
  auto cuda = generate(out, options_for(genType::CUDA, "k"));
  cuda.plan = rows_plan;
  render_test_plan(cuda);
  check(cuda.launches.size() == 1 && cuda.launches[0].grid_x == 2 && cuda.launches[0].block_x == 256 &&
            cuda.launches[0].output_numel == 30 && contains(cuda.source, "__ballot_sync") &&
            contains(cuda.source, "if (warp >= 15ull) return;"),
        "cuda scatter: one launch of warps over the 15 rows");
}

static Linearizer walk_program(const TensorPtr &out) {
  ComputationGraph cg;
  auto plan = plan_stages(cg.lower(out), genType::CUDA);
  plan.stages.back().schedule = {ScheduleKind::CudaWalk};
  Linearizer lin;
  lin.linearize(plan, genType::CUDA);
  return lin;
}

static void test_cuda_walk() {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  struct Table { std::vector<int> table, ids; int groups, axis = 0; };
  for (const Table &t : {Table{{7, 4}, {12}, 7}, Table{{6000, 1}, {40}, 3000}, Table{{12288, 3}, {5, 8}, 1024},
                         Table{{3, 7, 4}, {12}, 7, 1}, Table{{5, 6000}, {40}, 3000, 1},
                         Table{{2, 3, 1024, 2}, {5, 8}, 1024, 2}}) {
    const int rows = t.table[t.axis], numel = static_cast<int>(host_count(t.table));
    int width = 1;
    for (size_t d = static_cast<size_t>(t.axis) + 1; d < t.table.size(); d++)
      width *= t.table[d];
    HostTensor table{t.table, {}}, ids{t.ids, {}}, values{{}, {}};
    values.shape.assign(t.table.begin(), t.table.begin() + t.axis);
    values.shape.insert(values.shape.end(), t.ids.begin(), t.ids.end());
    values.shape.insert(values.shape.end(), t.table.begin() + t.axis + 1, t.table.end());
    for (int i = 0; i < numel; i++)
      table.values.push_back(i % 7 == 3 ? -0.0f : i == 5 ? nan : 0.5f * static_cast<float>(i % 23) - 4.0f);
    const float strays[] = {-1.0f, static_cast<float>(rows), 2.5f, nan, -0.0f};
    for (size_t p = 0; p < host_count(t.ids); p++)
      ids.values.push_back(p % 6 == 5 ? strays[p / 6 % 5] : static_cast<float>(p * 7 % 5 + rows / 2 * (p % 2)));
    for (size_t i = 0; i < host_count(values.shape); i++)
      values.values.push_back(i == 3 ? nan : i % 4 == 1 ? -0.0f : 0.25f * static_cast<float>(i % 13) - 1.5f);
    const std::string name = "cuda walk " + shape_to_str(t.table) + " along " + std::to_string(t.axis);
    for (bool add : {false, true}) {
      auto into = array(table.shape, table.values), at = array(ids.shape, ids.values),
           from = array(values.shape, values.values);
      auto out = add ? scatter_add(into, at, from, t.axis) : scatter(into, at, from, t.axis);
      auto lin = walk_program(out);
      const auto &stage = lin.stage_specs.at(0);
      check(stage.loops.size() == 1 && stage.iterations == static_cast<size_t>(t.groups * width),
            name + ": a thread for each column of each row group");
      validate_stages(lin, "k");
      const auto got = interpret(lin, static_cast<size_t>(numel));
      const auto want = host_scatter(table, ids, values, t.axis, add).values;
      for (size_t i = 0; i < got.size(); i++)
        check(same_float(got[i], want[i]), name + (add ? " add" : " write") + ": host bits " + std::to_string(i));
    }
  }

  auto table = array({8192, 2}, std::vector<float>(16384, 1.0f));
  std::vector<float> id_values;
  for (int p = 0; p < 40; p++) id_values.push_back(static_cast<float>(p * 37 % 8192));
  auto out = scatter_add(table, array({40}, id_values), array({40, 2}, std::vector<float>(80, 0.5f)), 0);
  validate_stages(walk_program(out), "k");
  auto make = [](Linearizer &l, Op op, std::vector<IOpPtr> src, int arg, const IOpPtr &before) {
    auto u = std::make_shared<IOp>();
    u->op = op;
    u->dtype = Dtype::INT;
    u->arg = arg;
    u->src = std::move(src);
    l.iops.insert(std::find(l.iops.begin(), l.iops.end(), before), u);
    return u;
  };
  auto own = [](Linearizer &l) {
    const IOpPtr home = find_op(l, Op::INDEX, 2);
    for (auto &u : l.iops)
      if (u->op == Op::IDIV && u->src[0] == home)
        return u;
    return IOpPtr{};
  };
  using Mutation = std::function<void(Linearizer &)>;
  const std::pair<const char *, Mutation> mutations[] = {
    {"a rewrite between the thread's rows, inside their span", [&](Linearizer &l) {
       const auto write = find_op(l, Op::STORE, 1);
       const auto half = make(l, Op::CONST, {}, 2048, write);
       const auto apart = make(l, Op::IMUL, {own(l), half}, 0, write);
       write->src[1] = make(l, Op::IADD, {find_op(l, Op::LOOP), apart}, 0, write);
       renumber(l);
     }},
    {"a rewrite past the thread's last row", [](Linearizer &l) { find_op(l, Op::INDEX, 2)->arg = 16384; }},
    {"a rewrite at the values' index, which spans other columns", [](Linearizer &l) {
       find_op(l, Op::STORE, 1)->src[1] = find_op(l, Op::LOAD, 3)->src[1];
     }},
    {"a copy whose threads share rows", [&](Linearizer &l) {
       const auto copy = find_op(l, Op::STORE);
       const auto half = make(l, Op::CONST, {}, 2048, copy);
       const auto step = make(l, Op::IMUL, {find_op(l, Op::LOOP, 1), half}, 0, copy);
       copy->src[1] = make(l, Op::IADD, {find_op(l, Op::LOOP), step}, 0, copy);
       renumber(l);
     }},
  };
  auto narrow = scatter_add(array({7, 4}, std::vector<float>(28, 1.0f)), array({3}, {6.0f, 0.0f, 6.0f}),
                            array({3, 4}, std::vector<float>(12, 0.5f)), 0);
  validate_stages(walk_program(narrow), "k");
  expect_writes_by_one_thread([&] { return walk_program(narrow); }, "cuda walk");
  auto copy_only = scatter_add(array({7, 4}, std::vector<float>(28, 1.0f)), array({0}, std::vector<float>{}),
                               array({0, 4}, std::vector<float>{}), 0);
  validate_stages(walk_program(copy_only), "k");
  expect_writes_by_one_thread([&] { return walk_program(copy_only); }, "cuda walk with no ids");
  for (const auto &[name, mutate] : mutations) {
    auto bad = walk_program(out);
    mutate(bad);
    expect_throw([&] { validate_kernel(bad, "k"); }, std::string("cuda walk: verifier rejects ") + name);
  }

  ComputationGraph cg;
  auto plan = plan_stages(cg.lower(out), genType::CUDA);
  plan.stages.back().schedule = {ScheduleKind::CudaWalk};
  auto cuda = generate(out, options_for(genType::CUDA, "k"));
  cuda.plan = plan;
  render_test_plan(cuda);
  check(cuda.launches.size() == 1 && cuda.launches[0].grid_x == 16 && cuda.launches[0].block_x == 256 &&
            cuda.launches[0].output_numel == 16384 && !contains(cuda.source, "__ballot_sync") &&
            contains(cuda.source, "if (tid >= 4096ull) return;"),
        "cuda walk: one launch of a thread for each column of each of 2048 row groups");
  check(contains(cuda.source, "? __fadd_rn("), "cuda walk: the sum is computed only where the id names the row");
  for (auto backend : {genType::C, genType::LLVM, genType::ASM, genType::WGSL})
    expect_throw([&] { validate_plan(plan, backend); }, "cuda walk: rejected off CUDA");
  auto across = scatter_add(array({3, 5, 2}, std::vector<float>(30, 0.0f)), array({2}, {1.0f, 4.0f}),
                            array({3, 2, 2}, std::vector<float>(12, 1.0f)), 1);
  auto later = generate(across, options_for(genType::CUDA, "k"));
  check(later.plan.stages.back().schedule.kind != ScheduleKind::CudaWalk,
        "cuda walk: Default leaves a scatter along a later axis on today's kernel");
  later.plan.stages.back().schedule = {ScheduleKind::CudaWalk};
  render_test_plan(later);
  check(later.launches.size() == 1 && later.launches[0].grid_x == 1 && contains(later.source, "if (tid >= 10ull) return;"),
        "cuda walk: a scatter along a later axis takes a thread for each of 5 rows by 2 columns");
}

static KernelPlan in_place_plan(const TensorPtr &out, genType backend) {
  ComputationGraph cg;
  StagePlan stage = plan_stages(cg.lower(out), backend).stages.back();
  stage.schedule = {ScheduleKind::ScatterInPlace};
  return schedule_detail::one_stage_plan(std::move(stage), backend, SumOrder::Strict);
}

static Linearizer in_place_program(const TensorPtr &out, genType backend) {
  Linearizer lin;
  lin.linearize(in_place_plan(out, backend), backend, backend != genType::CUDA);
  return lin;
}

static void test_scatter_in_place() {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  struct Table { std::vector<int> table, ids; int axis; };
  for (const Table &t : {Table{{7, 4}, {5}, 0}, Table{{3, 8, 4}, {1}, 1}, Table{{2, 3, 6}, {2, 3}, 2},
                         Table{{6}, {4}, 0}, Table{{4, 5, 1}, {5}, 1}}) {
    const int rows = t.table[t.axis], numel = static_cast<int>(host_count(t.table));
    int slices = 1;
    for (int d = 0; d < t.axis; d++)
      slices *= t.table[d];
    const int width = numel / (slices * rows);
    HostTensor table{t.table, {}}, ids{t.ids, {}}, values{{}, {}};
    values.shape.assign(t.table.begin(), t.table.begin() + t.axis);
    values.shape.insert(values.shape.end(), t.ids.begin(), t.ids.end());
    values.shape.insert(values.shape.end(), t.table.begin() + t.axis + 1, t.table.end());
    for (int i = 0; i < numel; i++)
      table.values.push_back(i % 7 == 3 ? -0.0f : i == 5 ? nan : 0.5f * static_cast<float>(i % 23) - 4.0f);
    const float strays[] = {-1.0f, static_cast<float>(rows), 2.5f, nan, -0.0f};
    for (size_t p = 0; p < host_count(t.ids); p++)
      ids.values.push_back(p % 3 == 2 ? strays[p / 3 % 5] : static_cast<float>((p * 5 + 1) % 3 * (rows / 3)));
    for (size_t i = 0; i < host_count(values.shape); i++)
      values.values.push_back(i == 3 ? nan : i % 4 == 1 ? -0.0f : 0.25f * static_cast<float>(i % 13) - 1.5f);
    const std::string name = "scatter in place " + shape_to_str(t.table) + " along " + std::to_string(t.axis);
    for (bool add : {false, true}) {
      auto out = add ? scatter_add(array(table.shape, table.values), array(ids.shape, ids.values),
                                   array(values.shape, values.values), t.axis)
                     : scatter(array(table.shape, table.values), array(ids.shape, ids.values),
                               array(values.shape, values.values), t.axis);
      const auto want = host_scatter(table, ids, values, t.axis, add).values;
      for (genType backend : {genType::C, genType::CUDA, genType::WGSL}) {
        const auto plan = in_place_plan(out, backend);
        check(plan.buffer_specs.size() == 3 && plan.stages[0].read_buffers == std::vector<size_t>{0, 1},
              name + ": the plan binds the ids, the values and the destination, and no table");
        auto lin = in_place_program(out, backend);
        const auto &stage = lin.stage_specs.at(0);
        const bool slice_each = backend == genType::C;
        const size_t loops = slice_each || slices == 1 ? 1 : 2;
        const std::vector<size_t> owned = slice_each    ? std::vector<size_t>{size_t(rows * width), 1}
                                          : slices == 1 ? std::vector<size_t>{1, size_t(width)}
                                                        : std::vector<size_t>{size_t(rows * width), 1, size_t(width)};
        check(stage.loops.size() == loops && stage.iterations == size_t(slice_each ? slices : slices * width) &&
                  stage.owned == owned && stage.read_buffers == std::vector<size_t>{0, 1},
              name + ": an iteration for each slice on C, and for each column of each slice on a GPU");
        validate_stages(lin, "k");
        const auto got = interpret(lin, static_cast<size_t>(numel), &table.values);
        for (size_t i = 0; i < got.size(); i++)
          check(same_float(got[i], want[i]), name + (add ? " add" : " write") + ": host bits " + std::to_string(i));
        size_t stores = 0;
        for (const auto &u : lin.iops)
          stores += u->op == Op::STORE;
        check(stores == 1, name + ": the stage's one STORE rewrites a named row's element");
      }
    }
  }

  auto table = array({3, 8, 4}, std::vector<float>(96, 1.0f));
  auto out = scatter_add(table, array({2}, {5.0f, 5.0f}), array({3, 2, 4}, std::vector<float>(24, 0.5f)), 1);
  using Mutation = std::function<void(Linearizer &)>;
  const std::pair<const char *, Mutation> mutations[] = {
    {"a stage that does not say it is in place", [](Linearizer &l) { l.stage_specs[0].owned.clear(); }},
    {"iterations whose elements overlap", [](Linearizer &l) { l.stage_specs[0].owned.back() *= 2; }},
    {"strides for another loop nest", [](Linearizer &l) { l.stage_specs[0].owned.push_back(1); }},
    {"a rewrite at the values' index, which another iteration owns", [](Linearizer &l) {
       find_op(l, Op::STORE)->src[1] = find_op(l, Op::LOAD, 2)->src[1];
     }},
    {"a read at the values' index, which another iteration owns", [](Linearizer &l) {
       auto read = find_op(l, Op::LOAD, 1), from = find_op(l, Op::LOAD, 2);
       auto &iops = l.iops;
       iops.erase(std::find(iops.begin(), iops.end(), read));
       iops.insert(std::find(iops.begin(), iops.end(), from), read);
       read->src[1] = from->src[1];
       renumber(l);
     }},
    {"a rewrite past the table's last row", [](Linearizer &l) { find_op(l, Op::INDEX)->arg = 16; }},
    {"a stage that rewrites nothing", [](Linearizer &l) {
       auto &iops = l.iops;
       iops.erase(std::find(iops.begin(), iops.end(), find_op(l, Op::STORE)));
     }},
  };
  for (genType backend : {genType::C, genType::CUDA, genType::WGSL}) {
    const std::string on = backend == genType::C ? "C" : backend == genType::CUDA ? "CUDA" : "WGSL";
    validate_stages(in_place_program(out, backend), "k");
    for (const auto &[name, mutate] : mutations) {
      auto bad = in_place_program(out, backend);
      mutate(bad);
      expect_throw([&] { validate_stages(bad, "k"); },
                   "scatter in place on " + on + ": verifier rejects " + name);
    }
    auto block = in_place_program(out, backend);
    block.stage_specs[0].local = 1;
    expect_throw([&] { validate_stages(block, "k"); },
                 "scatter in place on " + on + ": verifier rejects a stage run as one block");
  }

  const auto c = generate_c(in_place_plan(out, genType::C), "k");
  check(c.stages.size() == 1 && c.stages[0].iterations == 3 && c.stages[0].buffers == std::vector<size_t>{0, 1, 2} &&
            !contains(c.source, "buf2") && contains(c.source, "= output["),
        "scatter in place: the C stage reads the ids, the values and its own destination");
  const auto cuda = generate_cuda(in_place_plan(out, genType::CUDA), "k");
  check(cuda.launches.size() == 1 && cuda.launches[0].grid_x == 1 && cuda.launches[0].block_x == 256 &&
            cuda.launches[0].read_buffers == std::vector<size_t>{0, 1} &&
            contains(cuda.source, "if (tid >= 12ull) return;") && !contains(cuda.source, "__ballot_sync"),
        "scatter in place: one CUDA launch of a thread for each of 3 slices' 4 columns");
  check(contains(cuda.source, "? __fadd_rn("), "scatter in place: the sum is computed only where the id names the row");
  const auto wgsl = generate_wgsl(in_place_plan(out, genType::WGSL), "k");
  check(wgsl.launches.size() == 1 && wgsl_stage_bindings(wgsl.launches[0]) == std::vector<size_t>{0, 1, 2} &&
            contains(wgsl.source, "if (tid >= 12u) { return; }") && !contains(wgsl.source, "workgroupBarrier") &&
            !contains(wgsl.source, "var<workgroup>"),
        "scatter in place: one WGSL dispatch that binds no table and tiles no load");

  const auto plan = in_place_plan(out, genType::C);
  validate_plan(in_place_plan(out, genType::LLVM), genType::LLVM);
  const auto llvm = generate_llvm(in_place_plan(out, genType::LLVM), "k");
  check(llvm.starts_with("define void @k(ptr %buf0, ptr %buf1, ptr %output) {\n"),
        "scatter in place: the LLVM kernel takes the ids, the values and its destination, no table");
  expect_throw([&] { validate_plan(plan, genType::ASM); }, "scatter in place: rejected on assembly");
  ComputationGraph cg;
  auto copying = plan_stages(cg.lower(out), genType::C);
  copying.stages[0].schedule = {ScheduleKind::ScatterInPlace};
  expect_throw([&] { validate_plan(copying, genType::C); }, "scatter in place: a plan that binds the table is rejected");
  auto unbound = plan;
  unbound.stages[0].schedule = {ScheduleKind::CpuScatter};
  expect_throw([&] { validate_plan(unbound, genType::C); },
               "scatter in place: a copying scatter needs its table bound");
  auto no_ids = scatter(table, array({0}, std::vector<float>{}), array({3, 0, 4}, std::vector<float>{}), 1);
  expect_throw([&] { in_place_plan(no_ids, genType::C); }, "scatter in place: needs at least one id");
  auto reads_table = scatter(table, array({8}, {7, 6, 5, 4, 3, 2, 1, 0}), table, 1);
  expect_throw([&] { in_place_plan(reads_table, genType::C); },
               "scatter in place: values that read the table have no buffer to read it from");
  ComputationGraph two;
  auto doubled = plan_stages(two.lower(out * tensor(2.0f)), genType::C);
  for (auto &stage : doubled.stages)
    if (schedule_detail::is_scatter_stage(stage))
      stage.schedule = {ScheduleKind::ScatterInPlace};
  expect_throw([&] { validate_plan(doubled, genType::C); }, "scatter in place: is its plan's only stage");
  check(schedule_moves(plan, 0, genType::C).empty(), "scatter in place: the stage has no moves");
}

static void test_select_arms() {
  auto x = array({64}, std::vector<float>(64, 1.5f)), y = array({64}, std::vector<float>(64, -2.0f));
  const auto negative = less(x, tensor(0.0f));
  for (const auto &[what, once] : {std::pair{"update or keep", where(negative, x * y, x)},
                                   std::pair{"product or zero", where(negative, tensor(0.0f), x * y)}}) {
    check(!contains(generate(once, options_for(genType::C, "k")).source, "? (") &&
              !contains(generate(once, options_for(genType::CUDA, "k")).source, "? __fmul_rn("),
          std::string("select arms: a select each thread runs once keeps its ") + what + " product a statement");
  }
  auto rows = array({8, 64}, std::vector<float>(512, 1.5f)), other = array({8, 64}, std::vector<float>(512, -2.0f));
  const auto below = less(rows, tensor(0.0f));
  const auto product = rows * other;
  auto inside = [](const TensorPtr &t) {
    const auto c = generate(t, options_for(genType::C, "k")).source;
    const auto cuda = generate(t, options_for(genType::CUDA, "k")).source;
    return contains(c, "? (tmp") || contains(c, ": (tmp") || contains(cuda, "? __fmul_rn(") ||
           contains(cuda, ": __fmul_rn(");
  };
  check(inside(sum(where(below, product, rows), {1})),
        "select arms: a sum's update or keep is computed inside its select in the sum's loop");
  check(!inside(sum(where(below, product, other * tensor(3.0f)), {1})),
        "select arms: a product whose select keeps an unrelated value stays a statement");
  check(!inside(sum(where(below, product, rows) + product, {1})),
        "select arms: a product read again stays a statement");
  auto added = scatter_add(array({6, 2}, std::vector<float>(12, 1.0f)), array({3}, {4.0f, 1.0f, 4.0f}),
                           array({3, 2}, std::vector<float>(6, 0.5f)), 0);
  check(contains(generate(added, options_for(genType::C, "k")).source, "? (tmp") &&
            contains(generate(added, options_for(genType::CUDA, "k")).source, "? __fadd_rn("),
        "select arms: a scatter's sum at each id position is computed inside its select");
}

static void test_pad_bounds() {
  const int n = (1 << 24) + 1;
  auto out = slice(pad(expand(tensor(1.0f), {n}), {{0, 2}}, -1.0f), 0, n - 2, n + 2);
  auto lin = linearize_tensor(out);
  check(std::none_of(lin.iops.begin(), lin.iops.end(),
                     [](const IOpPtr &u) {
                       return u->op == Op::ITOF ||
                              (u->op == Op::CMPEQ && u->src[0]->dtype == Dtype::FLOAT);
                     }),
        "pad bounds: no float conversion or float compare");
  check(interpret(lin, 4) == std::vector<float>{1.0f, 1.0f, -1.0f, -1.0f},
        "pad bounds: the fill starts right after the source past 2^24, where float32 "
        "skips integers");
}

// Fast-math flags sit between an LLVM float opcode and its type or comparison condition.
static bool strict_llvm_arithmetic(const std::string &src) {
  static const std::set<std::string> conditions = {
      "oeq", "ogt", "oge", "olt", "ole", "one", "ord", "ueq",
      "ugt", "uge", "ult", "ule", "une", "uno", "true", "false"};
  for (std::string op : {" fadd ", " fsub ", " fmul ", " fdiv ", " fcmp "})
    for (size_t at = src.find(op); at != std::string::npos; at = src.find(op, at + 1)) {
      std::istringstream rest(src.substr(at + op.size(), 32));
      std::string word;
      rest >> word;
      bool ok = op == " fcmp " ? conditions.count(word) != 0
                               : word == "float" || word.rfind("<", 0) == 0;
      if (!ok)
        return false;
    }
  return true;
}

static void test_cpu_schedules() {
  size_t blocked = 0, laned = 0, scattered = 0;
  for (const auto &c : all_numeric_cases()) {
    const auto references = case_references(c);
    const size_t numel = references.sequential.values.size();
    Tensors inputs;
    for (auto &h : c.inputs) inputs.push_back(array(h.shape, h.values));
    for (bool opt : {false, true}) {
      std::map<std::string, std::vector<float>> interpreted;
      auto lower = [&](const KernelPlan &plan, genType backend, bool nests) -> const std::vector<float> & {
        Linearizer lin;
        lin.linearize(plan, backend, nests);
        auto [at, fresh] = interpreted.try_emplace(lin.pretty_print());
        if (fresh)
          at->second = interpret(lin, numel);
        return at->second;
      };
      for (genType backend : {genType::C, genType::LLVM}) {
        std::string tag = "blocks/" + c.name + "/" + backend_name(backend) + (opt ? "/opt" : "/noopt");
        auto k = generate(c.build(inputs), options_for(backend, "blk", opt));
        auto scalar = k;
        for (auto &stage : scalar.plan.stages) stage.schedule = {};
        render_test_plan(scalar);
        const auto &legacy = scalar.source;
        if (std::any_of(k.plan.stages.begin(), k.plan.stages.end(), [](const StagePlan &stage) {
              return stage.schedule.kind == ScheduleKind::CpuScatter;
            })) {
          ++scattered;
          check(k.source != legacy, tag + ": CPU scatter changes the source");
          const auto &want = lower(scalar.plan, backend, true);
          const auto &expected = references.of(k.plan);
          for (bool nests : {false, true}) {
            const auto &got = lower(k.plan, backend, nests);
            const std::string stag = tag + (nests ? "/scatter" : "/scatter/flat");
            for (size_t i = 0; i < got.size(); i++) {
              check(float_bits(got[i]) == float_bits(want[i]),
                    stag + ": scalar scatter bits " + std::to_string(i));
              check(host_matches(got[i], expected.values[i], c.tolerance()),
                    stag + ": scalar semantics " + std::to_string(i));
            }
          }
        }
        for (int width : {4, 8}) {
          auto forced = k;
          size_t n = force_test_blocks(forced, width);
          if (!n) continue;
          std::string wtag = tag + "/b" + std::to_string(width);
          ++blocked;
          check(forced.source != legacy, wtag + ": output blocks change the source");
          if (backend == genType::C) {
            size_t next = 0;
            for (const auto &stage : forced.plan.stages)
              if (const size_t numel = checked_numel(stage.value->shape)) {
                const size_t lanes = static_cast<size_t>(loop_nest(stage).lanes());
                check(forced.cpu_stages.at(next++).iterations == (numel + lanes - 1) / lanes,
                      wtag + ": stage iterations");
              }
          }
          auto src = lower_case(forced.source);
          for (const char *word : {"fma", "pragma", "llvm.minnum", "llvm.maxnum", "llvm.minimum",
                                   "llvm.maximum", "vector.reduce", "fast-math", "unsafe"})
            check(!contains(src, word), wtag + ": source contains '" + word + "'");
          if (backend == genType::LLVM)
            check(strict_llvm_arithmetic(forced.source), wtag + ": flagged LLVM float operation");
          const auto &expected = references.of(forced.plan);
          const auto &got = lower(forced.plan, backend, false);
          for (size_t i = 0; i < got.size(); i++)
            check(host_matches(got[i], expected.values[i], c.tolerance()),
                  wtag + ": scalar semantics " + std::to_string(i));
        }
        for (int width : {4, 8}) {
          auto forced = k;
          const size_t n = force_test_lanes(forced, width);
          if (!n) continue;
          ++laned;
          const std::string wtag = tag + "/l" + std::to_string(width);
          check(forced.source != legacy, wtag + ": lanes change the source");
          if (backend == genType::C) {
            size_t next = 0;
            for (const auto &stage : forced.plan.stages)
              if (const size_t numel = checked_numel(stage.value->shape)) {
                const size_t lanes = static_cast<size_t>(loop_nest(stage).lanes());
                check(forced.cpu_stages.at(next++).iterations == (numel + lanes - 1) / lanes,
                      wtag + ": stage iterations");
              }
          }
          auto src = lower_case(forced.source);
          for (const char *word : {"fma", "pragma", "vector.reduce", "fast-math", "unsafe"})
            check(!contains(src, word), wtag + ": source contains '" + word + "'");
          if (backend == genType::LLVM)
            check(strict_llvm_arithmetic(forced.source), wtag + ": flagged LLVM float operation");
          const auto &expected = references.of(forced.plan);
          for (bool nests : {false, true}) {
            const auto &got = lower(forced.plan, backend, nests);
            for (size_t i = 0; i < got.size(); i++)
              check(host_matches(got[i], expected.values[i], c.tolerance()),
                    wtag + (nests ? "" : "/flat") + ": scalar semantics " + std::to_string(i));
          }
        }
      }
      if (c.calls_math_library) {
        check_assembly_rejects_math(c, inputs, options_for(genType::ASM, "blk", opt), c.name);
        continue;
      }
      auto native_asm = generate(c.build(inputs), options_for(genType::ASM, "blk", opt));
      check(force_test_blocks(native_asm, 4) == 0, c.name + ": ASM stays scalar");
    }
  }
  const size_t expected_blocked = 788;
  check(blocked == expected_blocked, "blocks: " + std::to_string(blocked) +
        " forced kernels with full blocks, expected " + std::to_string(expected_blocked));
  const size_t expected_laned = 388;
  check(laned == expected_laned, "lanes: " + std::to_string(laned) + " forced kernels with lanes, expected " +
        std::to_string(expected_laned));
  const size_t expected_scattered = 88;
  check(scattered == expected_scattered, "scatter: " + std::to_string(scattered) +
        " kernels with CPU scatters, expected " + std::to_string(expected_scattered));
}

static size_t arithmetic_ops(const Linearizer &lin) {
  size_t n = 0;
  for (auto &u : lin.iops)
    n += u->op == Op::ADD || u->op == Op::SUB || u->op == Op::MUL ||
         u->op == Op::DIV;
  return n;
}

static TensorPtr chain_step(const TensorPtr &t, int i) {
  static const float c[] = {0.5f, 0.75f, 0.25f, 1.25f};
  switch (i % 4) {
  case 0: return t + tensor(c[0]);
  case 1: return t * tensor(c[1]);
  case 2: return t - tensor(c[2]);
  default: return t / tensor(c[3]);
  }
}

static float chain_step(float x, int i) {
  switch (i % 4) {
  case 0: return x + 0.5f;
  case 1: return x * 0.75f;
  case 2: return x - 0.25f;
  default: return x / 1.25f;
  }
}

static void deep_progress(const std::string &what) {
  std::cout << "deep: " << what << std::endl;
}

static void check_deep(const std::string &tag, const TensorPtr &out,
                       size_t inputs, bool optimize, size_t arithmetic,
                       const std::vector<float> &expect, size_t scratch = 0) {
  std::string mode = optimize ? " opt" : " noopt";
  {
    auto lin = linearize_tensor(out, optimize);
    check(arithmetic_ops(lin) == arithmetic,
          tag + mode + ": " + std::to_string(arithmetic_ops(lin)) +
              " arithmetic ops, expected " + std::to_string(arithmetic));
    check(lin.buffers.size() == inputs, tag + mode + ": input count");
    auto got = interpret(lin, expect.size());
    for (size_t e = 0; e < expect.size(); e++)
      check(same_float(got[e], expect[e]),
            tag + mode + ": element " + std::to_string(e) + " is " +
                std::to_string(got[e]) + ", expected " +
                std::to_string(expect[e]));
  }
  deep_progress(tag + mode + " linearized and interpreted");
  for (genType backend : {genType::C, genType::LLVM, genType::ASM}) {
    auto k = generate(out, options_for(backend, "deep", optimize));
    check(k.bindings.size() == inputs + scratch + 1 &&
              k.bindings.back().shape == out->shape &&
              contains(k.source, "deep"),
          tag + mode + ": " + backend_name(backend) + " kernel metadata");
    if (backend == genType::C) {
      size_t lines = 0;
      std::istringstream src(k.source);
      for (std::string line; std::getline(src, line);)
        lines += contains(line, "float tmp") &&
                 (contains(line, " + ") || contains(line, " - ") ||
                  contains(line, " * ") || contains(line, " / "));
      check(lines == arithmetic, tag + mode + ": C source has " +
                                     std::to_string(lines) +
                                     " arithmetic statements");
    }
    deep_progress(tag + mode + " generated " + backend_name(backend));
  }
}

static void deep_array_chain(int depth) {
  std::vector<float> x = {1.5f, -2.0f, 0.25f, 3000.0f};
  std::vector<float> expect = x;
  for (int i = 0; i < depth; i++)
    for (auto &v : expect)
      v = chain_step(v, i);
  std::weak_ptr<Tensor> leaf;
  {
    auto in = array({4}, x);
    leaf = in;
    TensorPtr y = in;
    for (int i = 0; i < depth; i++)
      y = chain_step(y, i);
    in.reset();
    deep_progress("built");
    check_deep("array_chain", y, 1, true, depth, expect);
    check_deep("array_chain", y, 1, false, depth, expect);
  }
  check(leaf.expired(), "array_chain: Tensor chain freed");
  deep_progress("destroyed");
}

static void deep_scalar_chain(int depth) {
  float expect = 1.0f;
  for (int i = 0; i < depth; i++)
    expect = chain_step(expect, i);
  {
    TensorPtr s = tensor(1.0f);
    for (int i = 0; i < depth; i++)
      s = chain_step(s, i);
    deep_progress("built");
    check_deep("scalar_chain", s, 0, true, 0, {expect});
    check_deep("scalar_chain", s, 0, false, depth, {expect});
  }
  deep_progress("destroyed");
}

static TensorPtr fibonacci_dag(const TensorPtr &p, const TensorPtr &q,
                               int depth) {
  TensorPtr a = p, b = q;
  for (int i = 0; i < depth; i++) {
    auto c = b - a;
    a = b;
    b = c;
  }
  return b;
}

static void deep_shared_dag(int depth) {
  std::vector<float> p = {1.5f, -0.1f, 7.0f}, q = {0.3f, 2.0f, -3.25f};
  std::vector<float> expect(3);
  for (size_t e = 0; e < 3; e++) {
    float a = p[e], b = q[e];
    for (int i = 0; i < depth; i++) {
      float c = b - a;
      a = b;
      b = c;
    }
    expect[e] = b;
  }
  std::weak_ptr<Tensor> leaf;
  {
    auto pt = array({3}, p), qt = array({3}, q);
    leaf = pt;
    auto out = fibonacci_dag(pt, qt, depth);
    pt.reset();
    qt.reset();
    deep_progress("built");
    check_deep("shared_dag", out, 2, true, depth, expect);
  }
  check(leaf.expired(), "shared_dag: Tensor DAG freed");
  deep_progress("destroyed");
}

static std::vector<float> transposed_2x2(const std::vector<float> &v) {
  return {v[0], v[2], v[1], v[3]};
}

static void deep_remap_chain(int depth) {
  std::vector<float> x = {1.5f, -2.0f, 0.25f, 3000.0f}, expect = x;
  for (int i = 0; i < depth; i++) {
    expect = transposed_2x2(expect);
    for (auto &v : expect)
      v = v + 0.5f;
  }
  {
    TensorPtr y = array({2, 2}, x);
    for (int i = 0; i < depth; i++)
      y = transpose(y) + tensor(0.5f);
    deep_progress("built");
    check_deep("remap_chain", y, 1, false, depth, expect);
  }
  deep_progress("destroyed");
}

static void deep_shared_remap(int depth) {
  std::vector<float> x = {1.5f, -2.0f, 0.25f, 3000.0f}, expect = x;
  for (int i = 0; i < depth; i++) {
    auto t = transposed_2x2(expect);
    for (size_t e = 0; e < 4; e++)
      expect[e] = (expect[e] + t[e]) * 0.5f;
  }
  {
    TensorPtr y = array({2, 2}, x);
    for (int i = 0; i < depth; i++)
      y = (y + transpose(y)) * tensor(0.5f);
    deep_progress("built");
    const size_t levels = static_cast<size_t>(depth), stored_levels = (levels + 1) / 2;
    const size_t operations = 2 * stored_levels + 4 * (levels - stored_levels);
    check_deep("shared_remap", y, 1, false, operations, expect, stored_levels - 1);
    for (genType backend : {genType::CUDA, genType::WGSL}) {
      const size_t stages = generate(y, options_for(backend, "deep", false)).plan.stages.size();
      check(stages >= levels / 3, "shared_remap: " + backend_name(backend) + " stores " +
                                      std::to_string(stages) + " of " + std::to_string(levels) + " levels");
    }
  }
  deep_progress("destroyed");
}

static void deep_tensor_teardown(int depth) {
  std::weak_ptr<Tensor> leaf;
  {
    auto in = tensor({2}, {1, 2});
    leaf = in;
    TensorPtr y = in;
    in.reset();
    for (int i = 0; i < depth; i++)
      y = chain_step(y, i);
    deep_progress("built array chain");
  }
  check(leaf.expired(), "tensor_teardown: array chain freed");
  deep_progress("destroyed array chain");
  {
    TensorPtr s = tensor(1.0f);
    leaf = s;
    for (int i = 0; i < depth; i++)
      s = chain_step(s, i);
    deep_progress("built scalar chain");
  }
  check(leaf.expired(), "tensor_teardown: scalar chain freed");
  deep_progress("destroyed scalar chain");
  {
    auto p = tensor({2}, {1, 2});
    leaf = p;
    auto out = fibonacci_dag(p, tensor({2}, {3, 4}), depth);
    p.reset();
    deep_progress("built shared DAG");
  }
  check(leaf.expired(), "tensor_teardown: shared DAG freed");
  deep_progress("destroyed shared DAG");
  {
    auto in = tensor({1}, {1});
    leaf = in;
    TensorPtr y = in;
    in.reset();
    for (int i = 0; i < depth; i++) {
      y = i % 3 == 0 ? relu(y) : i % 3 == 1 ? clamp(y, -1, 1) : cumsum(y, 0);
      if (i % 7 == 0) {
        y = custom_gradient(y + tensor(0.0f), {y},
                            [](const std::vector<TensorPtr> &, const TensorPtr &,
                               const TensorPtr &g) { return std::vector<TensorPtr>{g}; });
      }
    }
    deep_progress("built chain of gradient rules");
  }
  check(leaf.expired(), "tensor_teardown: chain of gradient rules freed");
  deep_progress("destroyed chain of gradient rules");
}

static IOpPtr raw_iop(Op op, std::vector<IOpPtr> src = {}) {
  auto u = std::make_shared<IOp>();
  u->op = op;
  u->dtype = Dtype::FLOAT;
  u->arg = op == Op::CONST ? Args{1.0f} : Args{0};
  u->src = std::move(src);
  return u;
}

static void deep_iop_teardown(int depth) {
  std::weak_ptr<IOp> leaf;
  {
    IOpPtr c = raw_iop(Op::CONST), cur = c;
    leaf = c;
    c.reset();
    for (int i = 0; i < depth; i++)
      cur = raw_iop(Op::ADD, {cur, cur});
    deep_progress("built chain");
  }
  check(leaf.expired(), "iop_teardown: chain freed");
  deep_progress("destroyed chain");
  {
    std::vector<IOpPtr> program{raw_iop(Op::CONST)};
    leaf = program[0];
    for (int i = 0; i < depth; i++)
      program.push_back(raw_iop(Op::MUL, {program.back(), program[0]}));
    deep_progress("built flat program");
  }
  check(leaf.expired(), "iop_teardown: flat program freed");
  deep_progress("destroyed flat program");
}

struct DeepCase {
  const char *name;
  void (*fn)(int depth);
};

static const DeepCase deep_cases[] = {
    {"array_chain", deep_array_chain},
    {"scalar_chain", deep_scalar_chain},
    {"shared_dag", deep_shared_dag},
    {"remap_chain", deep_remap_chain},
    {"shared_remap", deep_shared_remap},
    {"tensor_teardown", deep_tensor_teardown},
    {"iop_teardown", deep_iop_teardown},
};

static int run_deep(const std::string &name, int depth) {
  std::cout << std::unitbuf;
  for (const auto &c : deep_cases) {
    if (name != c.name)
      continue;
    deep_progress(name + " depth " + std::to_string(depth));
    try {
      c.fn(depth);
    } catch (const std::exception &e) {
      check(false, name + ": unexpected exception: " + e.what());
    }
    std::cout << checks - failures << " checks passed, " << failures
              << " failed\n";
    return failures != 0;
  }
  std::cerr << "intellect_tests: unknown deep case '" << name << "'\n";
  return 2;
}

static void test_locale_independent_sources() {
  std::vector<float> ids(64);
  for (size_t i = 0; i < ids.size(); i++) ids[i] = static_cast<float>(i * 31 % 2000);
  const std::pair<const char *, std::function<TensorPtr()>> graphs[] = {
      {"elementwise", [] { return ones({3, 5000}) * full({3, 5000}, 2.0f); }},
      {"matmul", [] { return matmul(full({64, 1200}, 0.5f), full({1200, 48}, 0.25f)); }},
      {"reduction", [] { return sum(ones({3, 5000}), {1}); }},
      {"gather", [&] { return gather(full({2000, 4}, 1.5f), array({64}, ids), 0); }},
      {"pad and slice", [] { return slice(pad(ones({40, 1000}), {{3, 5}, {1200, 7}}), 1, 1100, 2150, 3); }},
  };
  for (const auto &[graph, build] : graphs)
    for (genType backend : {genType::C, genType::LLVM, genType::ASM, genType::CUDA, genType::WGSL})
      for (ScheduleMode mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
        const std::string tag = std::string("locale/") + graph + "/" + backend_name(backend) +
                                (mode == ScheduleMode::Baseline ? "/baseline" : "/default");
        GenerateOptions options = options_for(backend, "grouped");
        options.schedule = mode;
        const auto [classic, grouped] = classic_and_grouped([&] { return generate(build(), options); });
        check(classic.source == grouped.source, tag + ": source");
        check(classic.launches.size() == grouped.launches.size(), tag + ": launch count");
        for (size_t i = 0; i < std::min(classic.launches.size(), grouped.launches.size()); i++)
          check(classic.launches[i].source == grouped.launches[i].source, tag + ": launch " + std::to_string(i));
      }
}

struct TestCase {
  const char *name;
  void (*fn)();
};

int main(int argc, char **argv) {
  std::string artifacts;
  if (argc == 4 && std::string(argv[1]) == "--deep") {
    int depth = std::atoi(argv[3]);
    if (depth > 0)
      return run_deep(argv[2], depth);
  }
  for (int i = 1; i < argc; i++) {
    std::string arg = argv[i];
    if (arg == "--artifacts" && i + 1 < argc) {
      artifacts = argv[++i];
    } else {
      std::cerr << "usage: intellect_tests [--artifacts DIR]\n"
                   "       intellect_tests --deep CASE DEPTH\n";
      return 2;
    }
  }

  const TestCase tests[] = {
      {"binding_metadata", test_binding_metadata},
      {"stage_buffers", test_stage_buffers},
      {"stage_restrict", test_stage_restrict},
      {"lane_loop_vectorizer", test_lane_loop_vectorizer},
      {"extremum_vrp", test_extremum_vrp},
      {"binding_ownership", test_binding_ownership},
      {"generator_reuse", test_generator_reuse},
      {"kernel_names", test_kernel_names},
      {"unsupported_options", test_unsupported_options},
      {"invalid_shapes", test_invalid_shapes},
      {"constructors", test_constructors},
      {"element_limits", test_element_limits},
      {"numeric_case_inventory", test_numeric_case_inventory},
      {"numeric_ir", test_numeric_ir},
      {"loop_nests", test_loop_nests},
      {"output_lanes", test_output_lanes},
      {"unroll_tail", test_unroll_tail},
      {"padded_lanes", test_padded_lanes},
      {"index_dag", test_index_dag},
      {"asm_frame_limit", test_asm_frame_limit},
      {"wgsl_output_blocks", test_wgsl_output_blocks},
      {"group_placement", test_group_placement},
      {"cpu_scatter", test_cpu_scatter},
      {"cuda_walk", test_cuda_walk},
      {"scatter_in_place", test_scatter_in_place},
      {"select_arms", test_select_arms},
      {"pad_bounds", test_pad_bounds},
      {"cpu_schedules", test_cpu_schedules},
      {"feature_validation", test_feature_validation},
      {"unsupported_tensor_graphs", test_unsupported_tensor_graphs},
      {"ir_validation", test_ir_validation},
      {"renderer_op_coverage", test_renderer_op_coverage},
      {"lowering_lifetime", test_lowering_lifetime},
      {"lowering_address_reuse", test_lowering_address_reuse},
      {"rewired_constness", test_rewired_constness},
      {"render_compat", test_render_compat},
      {"source_hygiene", test_source_hygiene},
      {"locale_independent_sources", test_locale_independent_sources},
  };
  for (const auto &t : tests) {
    int before = failures;
    try {
      t.fn();
    } catch (const std::exception &e) {
      check(false, std::string(t.name) + ": unexpected exception: " + e.what());
    }
    std::cout << (failures == before ? "ok   " : "FAIL ") << t.name << "\n";
  }

  if (!artifacts.empty()) {
    try {
      write_artifacts(artifacts);
    } catch (const std::exception &e) {
      check(false, std::string("artifacts: unexpected exception: ") + e.what());
    }
  }

  std::cout << checks - failures << " checks passed, " << failures
            << " failed\n";
  return failures != 0;
}
