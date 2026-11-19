// The in-memory loader on objects from the JIT's compilers: relocations
// across objects and to libm, page protections, unmapping, and objects it
// must refuse whole, damaged ones included.
#include "runtime/elf_loader.hpp"
#include "support/check.hpp"
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {
fs::path work;

std::string compile(const std::string &compiler, const std::string &name, const std::string &source) {
  const auto file = work / name, object = work / (name + ".o");
  std::ofstream(file) << source;
  const std::string command = "'" + compiler + "' -std=c11 -O2 -fno-fast-math -ffp-contract=off "
                              "-fno-math-errno -fPIC -c '" + file.string() + "' -o '" + object.string() + "'";
  check(std::system(command.c_str()) == 0, "compile " + name + " with " + compiler);
  std::ifstream in(object, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), {}};
}

// The permissions of the mapping that holds address, or empty when none does.
std::string protection(const void *address) {
  std::ifstream maps("/proc/self/maps");
  const auto at = reinterpret_cast<std::uintptr_t>(address);
  for (std::string line; std::getline(maps, line);) {
    std::istringstream fields(line);
    std::uintptr_t begin = 0, end = 0;
    char dash = 0;
    std::string perms;
    fields >> std::hex >> begin >> dash >> end >> perms;
    if (begin <= at && at < end) return perms.substr(0, 3);
  }
  return {};
}

const char *first = R"(#include <math.h>
static const float table[4] = {0.5f, 1.5f, 2.5f, 3.5f};
const float limits[2] = {-1.0f, 1.0f};
int counter = 7;
static int calls;
float scale(float x) { return x * table[(int)x & 3]; }
static float twice(float x) { return 2.0f * x; }
float (*const operations[3])(float) = {expf, scale, twice};
float apply(int which, float x) { calls++; return operations[which](x); }
int call_count(void) { return calls; }
)";

const char *second = R"(#include <math.h>
extern int counter;
float apply(int, float);
float scale(float);
float combined(float x) { counter += 1; return apply(0, x) + scale(x) + logf(x) + erff(x) + tanhf(x); }
int read_counter(void) { return counter; }
)";

template <class F> F *function(const elf_loader::Image &image, const char *name) {
  void *found = image.symbol(name);
  check(found != nullptr, std::string("the image exports ") + name);
  return reinterpret_cast<F *>(found);
}

void loads_and_runs(const std::string &compiler) {
  const auto a = compile(compiler, "first.c", first), b = compile(compiler, "second.c", second);
  const void *code = nullptr, *table = nullptr, *data = nullptr;
  {
    const elf_loader::Object objects[]{{"first.c", a}, {"second.c", b}};
    elf_loader::Image image(objects);
    const auto combined = function<float(float)>(image, "combined");
    const auto apply = function<float(int, float)>(image, "apply");
    volatile float x = 1.25f;
    const float expected = std::exp(x) + x * 1.5f + std::log(x) + std::erf(x) + std::tanh(x);
    check(std::bit_cast<std::uint32_t>(combined(x)) == std::bit_cast<std::uint32_t>(expected),
          compiler + ": calls across objects and into libm");
    check(apply(2, 3.0f) == 6.0f, compiler + ": a call through a table of local functions");
    check(function<int()>(image, "read_counter")() == 8, compiler + ": a variable another object defines");
    check(function<int()>(image, "call_count")() == 2, compiler + ": a zeroed variable");
    check(!image.symbol("twice") && !image.symbol("expf") && !image.symbol("missing"),
          compiler + ": only the objects' globals are exported");
    code = image.symbol("combined");
    table = image.symbol("limits");
    data = image.symbol("counter");
    check(protection(code) == "r-x", compiler + ": code is read and execute only, not " + protection(code));
    check(protection(table) == "r--", compiler + ": constants are read only, not " + protection(table));
    check(protection(data) == "rw-", compiler + ": variables are read and write, not " + protection(data));
  }
  check(protection(code).empty() && protection(data).empty(), compiler + ": destruction unmaps the image");
}

std::string refused(const std::vector<std::pair<std::string, std::string>> &named, const std::string &what) {
  std::vector<elf_loader::Object> objects;
  for (const auto &[name, bytes] : named) objects.push_back({name, bytes});
  return rejects<elf_loader::Rejected>([&] { elf_loader::Image image(objects); }, what);
}

void refuses(const std::string &compiler) {
  const auto a = compile(compiler, "first.c", first), b = compile(compiler, "second.c", second);
  auto contains = [&](const std::vector<std::pair<std::string, std::string>> &named, const std::string &part,
                      const std::string &what) {
    const auto message = refused(named, compiler + ": " + what);
    check(message.find(part) != std::string::npos, compiler + ": " + what + ": " + message);
  };
  contains({{"second.c", b}}, "which this process does not define", "an undefined symbol");
  contains({{"first.c", a}, {"again.c", a}}, "defined twice", "a function defined twice");
  contains({{"first.c", a}, {"text", "not an object"}}, "header lies outside", "a file too short");
  auto machine = a;
  machine[18] = 3;
  contains({{"first.c", machine}}, "x86-64", "another machine");
  const auto tls = compile(compiler, "tls.c", "static _Thread_local int t;\nint next(void) { return ++t; }\n");
  contains({{"tls.c", tls}}, "has type 6", "thread-local storage");
  const auto constructor = compile(compiler, "constructor.c", "#include <stdlib.h>\n__attribute__((constructor)) "
                                                              "static void start(void) { abort(); }\n");
  contains({{"constructor.c", constructor}}, "has type 14", "a constructor the loader would not run");
  const auto size = compile(compiler, "size.c",
                            "int f(void) { return 1; }\n__asm__(\".section .data.rel.ro,\\\"aw\\\"\\n"
                            ".p2align 3\\n.reloc ., R_X86_64_SIZE64, f\\n.quad 0\\n.text\");\n");
  contains({{"size.c", size}}, "relocation type 33", "an unknown relocation");

  // Damage anywhere must be refused or give an image, never read outside
  // the object; the sanitize preset checks the reads.
  size_t loaded = 0, damaged = 0;
  auto attempt = [&](const std::string &bytes) {
    const elf_loader::Object objects[]{{"first.c", bytes}, {"second.c", b}};
    try {
      elf_loader::Image image(objects);
      ++loaded;
    } catch (const elf_loader::Rejected &) {
      ++damaged;
    }
  };
  for (size_t length = 0; length < a.size(); ++length) attempt(a.substr(0, length));
  for (size_t at = 0; at < a.size(); ++at) {
    auto flipped = a;
    flipped[at] = static_cast<char>(~flipped[at]);
    attempt(flipped);
  }
  check(damaged >= a.size() && loaded > 0, compiler + ": " + std::to_string(damaged) +
                                               " damaged objects refused, " + std::to_string(loaded) + " loaded");
}
}

int main(int argc, char **argv) {
  try {
    std::vector<std::string> compilers;
    for (int i = 1; i < argc; ++i) {
      const std::string flag = argv[i];
      if (i + 1 < argc && flag == "--work-root") work = argv[++i];
      else if (i + 1 < argc && (flag == "--cc" || flag == "--clang")) compilers.push_back(argv[++i]);
      else throw std::runtime_error("unknown or incomplete argument: " + flag);
    }
    check(!work.empty() && !compilers.empty(), "--work-root and --cc are required");
    if (!elf_loader::supported) {
      std::cout << "the in-memory loader runs on Linux x86-64 only\n";
      return 77;
    }
    fs::remove_all(work);
    fs::create_directories(work);
    for (const auto &compiler : compilers) {
      loads_and_runs(compiler);
      refuses(compiler);
    }
    fs::remove_all(work);
    std::cout << checks << " in-memory loader checks passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
  }
}
