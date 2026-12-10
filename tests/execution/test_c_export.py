"""Check export_c end to end: `intellect export` writes an inference program
and an Adam training step as C, every gcc and clang on PATH builds them
with nothing but the export folder on its include path, and each call's
results and state match the host's jit() and TrainStep bit for bit. Results
and workspace are poisoned before every call, and each driver's checks are
counted against the references the host wrote."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

if not __debug__:
    raise SystemExit("this script checks with assert; run it without python -O or PYTHONOPTIMIZE")

PROGRAM = r"""
#include "intellect.hpp"
#include <bit>
#include <cmath>
#include <fstream>
#include <iostream>
#include <locale>
#include <sstream>

namespace fs = std::filesystem;
static fs::path refs;
static std::ofstream inventory;

static void save(const std::string &file, std::span<const std::byte> bytes) {
  std::ofstream out(refs / file, std::ios::binary);
  out.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  if (!out) throw std::runtime_error("cannot write " + file);
}
static void expect(const std::string &file, std::span<const std::byte> bytes) {
  save(file, bytes);
  inventory << file << '\n';
}
static void fill(const TensorPtr &t, float phase) {
  auto v = t->values();
  for (size_t i = 0; i < v.size(); ++i) v[i] = 2.0f * std::sin(phase + 1.37f * static_cast<float>(i));
}
static TensorPtr narrow(std::vector<int> shape, StorageType type) {
  std::vector<std::uint16_t> bits(static_cast<size_t>(checked_numel(shape)));
  for (size_t i = 0; i < bits.size(); ++i) {
    const float value = std::cos(0.5f + 0.9f * static_cast<float>(i));
    bits[i] = type == StorageType::BF16 ? static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(value) >> 16)
                                        : static_cast<std::uint16_t>((i % 2 ? 0x8000u : 0u) | (0x3000u + 97u * i));
  }
  constexpr std::uint16_t f16_subnormal = 0x0003;
  if (type == StorageType::F16) bits[1] = f16_subnormal;
  return std::make_shared<Tensor>(std::move(shape), type, std::move(bits));
}

static void inference(const fs::path &out) {
  auto x = zeros({3, 5}), ex = zeros({0, 3});
  fill(x, 0.1f);
  auto t = narrow({3, 8}, StorageType::BF16), b1 = narrow({8}, StorageType::F16);
  std::vector<std::uint8_t> codes(12), weight_codes(4);
  for (size_t i = 0; i < codes.size(); ++i) codes[i] = static_cast<std::uint8_t>(0x1F + 37 * i);
  for (size_t i = 0; i < weight_codes.size(); ++i) weight_codes[i] = static_cast<std::uint8_t>(0xE3 + 53 * i);
  auto q = packed({3, 8}, StorageType::U4, codes), qw = packed({8}, StorageType::U4, weight_codes);
  auto w1 = zeros({5, 8}), w2 = zeros({8, 4});
  fill(w1, 0.7f);
  fill(w2, 1.3f);
  auto sa = tensor({2}, {1, 2}), sb = tensor({2}, {3, 4}), count = tensor({1}, {0}), keep = tensor({3}, {5, 6, 7});
  auto a = matmul(x, w1) + b1 + t + (q - qw) * tensor(0.0625f);
  auto h = relu(a) + erf(a) * tensor(0.5f) + sin(a) * cos(a);
  auto centered = h - mean(h, {1}, true);
  auto n = centered / sqrt(mean(centered * centered, {1}, true) + tensor(1e-5f));
  auto y = nn::softmax(matmul(n, w2), -1);
  auto z = log(pow(abs(h) + tensor(1.0f), 1.5f)) + exp(tanh(a) * tensor(-1.0f));
  auto ez = ex * tensor(2.0f);
  auto spare = tensor({2}, {9, 9});
  // A sum long enough for 16 partials, one split into lanes, and a matmul
  // whose lanes take two rows at a time: the CPU defaults' own orders.
  auto u = zeros({4, 200}), v = zeros({4, 20}), xm = zeros({4, 16}), wm = zeros({16, 64});
  fill(u, 2.1f);
  fill(v, 2.2f);
  fill(xm, 2.3f);
  fill(wm, 2.4f);
  auto s_long = sum(u, {1}), s_mid = mean(v * v, {1}), rows2 = matmul(xm, wm);
  auto next_count = count + sum(x);
  export_c("infer",
           {.inputs = {{"x", x}, {"t", t}, {"ex", ex}, {"spare", spare}, {"q", q}},
            .results = {{"y", y}, {"h", h}, {"z", z}, {"echo", x}, {"y_again", y}, {"ez", ez},
                        {"s_long", s_long}, {"s_mid", s_mid}, {"rows2", rows2}},
            .state = {{"sa", sa, sb}, {"sb", sb, sa}, {"count", count, next_count}, {"keep", keep, keep}}},
           out);
  FunctionOptions options;
  options.write_back = {sa, sb, count, keep};
  auto f = jit([=](const TensorList &) { return TensorList{y, h, z, x, y, ez, s_long, s_mid, rows2, sb, sa, next_count, keep}; },
               options);
  const char *results[] = {"y", "h", "z", "echo", "y_again", "ez", "s_long", "s_mid", "rows2"};
  for (int call = 0; call < 2; ++call) {
    const std::string prefix = "infer." + std::to_string(call) + ".";
    fill(x, 0.1f + static_cast<float>(call));
    save(prefix + "x", x->bytes());
    save(prefix + "t", t->bytes());
    save(prefix + "ex", ex->bytes());
    save(prefix + "spare", spare->bytes());
    save(prefix + "q", q->bytes());
    const auto got = f({});
    for (size_t r = 0; r < got.size(); ++r) expect(prefix + results[r], got[r]->bytes());
    for (const auto &[name, state] : {std::pair{"sa", sa}, {"sb", sb}, {"count", count}, {"keep", keep}})
      expect(prefix + name, state->bytes());
  }
}

// Where glibc's powf differs from a square root (the first value) and from
// x * x (the second), as a compiler rewrites a libm call by its flags, and
// the special cases of pow(x, 0.5). Those powers are written out exactly;
// any other power is libm's powf, as general is.
static void power(const fs::path &out) {
  auto p = std::make_shared<Tensor>(
      std::vector<int>{5}, std::vector<float>{std::bit_cast<float>(0x40462168u), std::bit_cast<float>(0x3e912aa3u),
                                              -INFINITY, -0.0f, 0.75f});
  auto root = pow(p, 0.5f), square = pow(p, 2.0f), general = pow(abs(p), 1.5f);
  export_c("power", {.inputs = {{"p", p}}, .results = {{"root", root}, {"square", square}, {"general", general}}},
           out);
  auto f = jit([=](const TensorList &) { return TensorList{root, square, general}; });
  const auto got = f({});
  save("power.0.p", p->bytes());
  expect("power.0.root", got[0]->bytes());
  expect("power.0.square", got[1]->bytes());
  expect("power.0.general", got[2]->bytes());
}

static void training(const fs::path &out) {
  auto bx = zeros({4, 3}), by = zeros({4, 2});
  auto w1 = zeros({3, 5}), b1 = zeros({5}), w2 = zeros({5, 2});
  fill(w1, 0.3f);
  fill(b1, 0.9f);
  fill(w2, 1.1f);
  auto scale = tensor({2}, {0.5f, 2.0f});
  auto hidden = nn::dropout(relu(matmul(bx, w1) + b1), 0.25f);
  auto loss = nn::mse_loss(matmul(hidden, w2) * scale, by);
  nn::Adam adam({w1, b1, w2}, 0.05f);
  auto program = nn::step_program(adam, loss);
  program.inputs.insert(program.inputs.begin(), {{"x", bx}, {"target", by}});
  export_c("train", program, out);
  auto step = adam.compile(loss);
  for (int call = 0; call < 3; ++call) {
    const std::string prefix = "train." + std::to_string(call) + ".";
    fill(bx, 2.0f + static_cast<float>(call));
    fill(by, 5.0f + static_cast<float>(call));
    const float before = step();
    for (const auto &[name, input] : program.inputs)
      if (name.starts_with("correction")) expect(prefix + name, input->bytes());
      else save(prefix + name, input->bytes());
    expect(prefix + "loss", std::as_bytes(std::span(&before, 1)));
    for (const auto &state : program.state) expect(prefix + state.name, state.tensor->bytes());
  }
}

static size_t rejections(const fs::path &dir) {
  auto x = tensor({2}, {1, 2}), w = tensor({2}, {3, 4});
  auto y = x * w;
  auto empty = std::make_shared<Tensor>(Op::ARRAY, std::vector<int>{2});
  const std::pair<CProgram, const char *> cases[] = {
      {{.inputs = {{"2x", x}}, .results = {{"y", y}}}, "is not a C identifier"},
      {{.results = {{"int", y}}}, "is reserved"},
      {{.results = {{"class", y}}}, "is reserved"},
      {{.inputs = {{"weights", x}}, .results = {{"y", y}}}, "is reserved"},
      {{.inputs = {{"x", x}}, .results = {{"X", y}}}, "another name in capitals"},
      {{.results = {{"y", y}}, .state = {{"STATE", w, w * tensor(2.0f)}}}, "another name in capitals"},
      {{.results = {{"c_stage_1", y}}}, "starts with c_stage_"},
      {{.inputs = {{"a", x}, {"b", x}}, .results = {{"y", y}}}, "listed already"},
      {{.inputs = {{"y", y}}, .results = {{"z", y * tensor(2.0f)}}}, "is not an ARRAY tensor"},
      {{.results = {{"C_Y", y}}}, "starts with C_"},
      {{}, "no results and no state"},
      {{.results = {{"y", y}}, .state = {{"s", narrow({2}, StorageType::F16), w}}}, "is not a float32 ARRAY"},
      {{.results = {{"y", y}}, .state = {{"s", w, sum(w)}}}, "needs a new value of shape"},
      {{.results = {{"y", empty * x}}}, "has no storage"},
  };
  size_t rejected = 0;
  auto check = [&](const std::string &name, const CProgram &program, const char *reason) {
    try {
      export_c(name, program, dir);
      std::cerr << "export_c accepted a program it should reject for '" << reason << "'\n";
    } catch (const std::invalid_argument &error) {
      if (std::string(error.what()).find(reason) != std::string::npos && !fs::exists(dir)) ++rejected;
      else std::cerr << "expected '" << reason << "', got: " << error.what() << '\n';
    }
  };
  for (const auto &[program, reason] : cases) check("c", program, reason);
  check("intellect_model", {.results = {{"y", y}}}, "starts with intellect_");
  return rejected;
}

struct Plain : nn::Optimizer {
  using nn::Optimizer::Optimizer;
  std::vector<Assignment> assignments(const TensorPtr &p, const TensorPtr &g) override { return {{p, p - g}}; }
};

static std::string names(const CProgram &program) {
  std::string text;
  for (const auto &[name, input] : program.inputs) text += name + " ";
  text += "|";
  for (const auto &state : program.state) text += " " + state.name;
  return text;
}

// The names step_program gives each built-in optimizer's step; the Adam step
// in training() checks the values those names carry.
static bool step_names() {
  auto a = tensor({2}, {1, 2}), b = tensor({2}, {3, 4});
  auto loss = sum(a * b * a);
  nn::SGD sgd({{a}, {b}}, {0.1f, 0.2f}, 0.9f);
  sgd.accumulation_steps = 2;
  nn::RMSprop rmsprop({a, b}, 0.01f, 0.99f, 1e-8f, 0.0f, 0.5f, true);
  Plain plain({a});
  bool ok = true;
  auto expect_names = [&](const CProgram &program, const std::string &want) {
    if (names(program) == want) return;
    std::cerr << "step_program names '" << names(program) << "', expected '" << want << "'\n";
    ok = false;
  };
  expect_names(nn::step_program(sgd, loss),
               "lr_0 lr_1 apply | param_0_state_0 param_0 param_0_state_1 param_1_state_0 param_1 param_1_state_1");
  expect_names(nn::step_program(rmsprop, loss),
               "lr | param_0_state_0 param_0_state_1 param_0_state_2 param_0 param_1_state_0 param_1_state_1 "
               "param_1_state_2 param_1");
  try {
    nn::step_program(plain, loss);
    std::cerr << "step_program accepted a custom optimizer\n";
    ok = false;
  } catch (const std::invalid_argument &) {
  }
  return ok;
}

struct ScopedLocale {
  std::locale previous;
  explicit ScopedLocale(const std::locale &locale) : previous(std::locale::global(locale)) {}
  ~ScopedLocale() { std::locale::global(previous); }
};

static void locale_export(const fs::path &dir) {
  struct Grouping : std::numpunct<char> {
    char do_decimal_point() const override { return ','; }
    char do_thousands_sep() const override { return ','; }
    std::string do_grouping() const override { return "\1"; }
  };
  auto x = zeros({4, 64}), w = zeros({64, 64}), s = zeros({300});
  fill(x, 3.1f);
  fill(w, 3.2f);
  fill(s, 3.3f);
  auto h = relu(matmul(x, w));
  auto y = h / (sum(h, {1}, true) + tensor(1.0f));
  auto next = s + sum(y);
  const CProgram program{.inputs = {{"x", x}}, .results = {{"y", y}}, .state = {{"s", s, next}}};
  {
    ScopedLocale classic(std::locale::classic());
    export_c("locale_prog", program, dir / "locale_classic");
  }
  {
    ScopedLocale grouping(std::locale(std::locale::classic(), new Grouping));
    std::ostringstream probe;
    probe << 1234;
    std::cout << "locale probe " << probe.str() << '\n';
    export_c("locale_prog", program, dir / "locale_grouped");
  }
  auto f = jit([=](const TensorList &) { return TensorList{y, next}; });
  const auto got = f({});
  save("locale_prog.0.x", x->bytes());
  save("locale_prog.0.y", got[0]->bytes());
  save("locale_prog.0.s", got[1]->bytes());
}

int main(int argc, char **argv) {
  const auto out = export_directory();
  if (out.empty() || argc != 2) {
    std::cerr << "run through intellect export with a reference folder\n";
    return 2;
  }
  refs = argv[1];
  std::cout << "rejected " << rejections(refs / "rejected") << " programs\n";
  if (!step_names()) return 1;
  inventory.open(refs / "inventory.txt");
  inference(out);
  power(out);
  training(out);
  locale_export(refs);
  inventory.close();
  return inventory ? 0 : 1;
}
"""

DRIVER = r"""
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *refs;
static int failures;

static unsigned char *read_file(const char *path, size_t bytes, size_t skew) {
  unsigned char *block = malloc(bytes + skew + 1), *data = block + skew;
  FILE *file = fopen(path, "rb");
  if (!block || !file) {
    printf("cannot open %s\n", path);
    exit(1);
  }
  size_t got = fread(data, 1, bytes + 1, file);
  fclose(file);
  if (got != bytes) {
    printf("%s holds %lu bytes, expected %lu\n", path, (unsigned long)got, (unsigned long)bytes);
    exit(1);
  }
  return data;
}

static void *reference(const char *id, size_t bytes) {
  char path[4096];
  snprintf(path, sizeof path, "%s/%s", refs, id);
  return read_file(path, bytes, 0);
}

static void check(const char *id, const void *got, size_t bytes) {
  const unsigned char *want = reference(id, bytes), *have = got;
  size_t i;
  for (i = 0; i < bytes; i++)
    if (want[i] != have[i]) {
      printf("mismatch %s at byte %lu: %02x, expected %02x\n", id, (unsigned long)i, have[i], want[i]);
      failures++;
      return;
    }
  printf("match %s\n", id);
}

static void *poisoned(size_t bytes, size_t skew) {
  unsigned char *block = malloc(bytes + skew + 1);
  if (!block) exit(1);
  memset(block, 0xa5, bytes + skew + 1);
  return block + skew;
}

/* Past malloc's alignment, keeping only float alignment. */
#define FLOAT_ALIGNED_ONLY 4
#define ID(name) (snprintf(id, sizeof id, "%s.%d.%s", CASE, call, name), id)
"""

INFER = r"""
#define CASE "infer"
#include "infer.h"

int main(int argc, char **argv) {
  unsigned char *file;
  void *state, *workspace;
  float *y, *h, *z, *echo, *y_again, *ez, *s_long, *s_mid, *rows2;
  char id[256];
  int call;
  if (argc != 3) return 2;
  refs = argv[1];
  file = read_file(argv[2], INFER_FILE_BYTES, FLOAT_ALIGNED_ONLY);
  state = poisoned(INFER_STATE_BYTES, FLOAT_ALIGNED_ONLY);
  memcpy(state, file + INFER_STATE_OFFSET, INFER_STATE_BYTES);
  workspace = poisoned(INFER_WORKSPACE_BYTES, FLOAT_ALIGNED_ONLY);
  y = poisoned(INFER_Y_ELEMENTS * 4, 0);
  h = poisoned(INFER_H_ELEMENTS * 4, 0);
  z = poisoned(INFER_Z_ELEMENTS * 4, 0);
  echo = poisoned(INFER_ECHO_ELEMENTS * 4, 0);
  y_again = poisoned(INFER_Y_AGAIN_ELEMENTS * 4, 0);
  ez = poisoned(INFER_EZ_ELEMENTS * 4, 0);
  s_long = poisoned(INFER_S_LONG_ELEMENTS * 4, 0);
  s_mid = poisoned(INFER_S_MID_ELEMENTS * 4, 0);
  rows2 = poisoned(INFER_ROWS2_ELEMENTS * 4, 0);
  for (call = 0; call < 2; call++) {
    const float *x = reference(ID("x"), INFER_X_ELEMENTS * 4);
    const unsigned short *t = reference(ID("t"), INFER_T_ELEMENTS * 2);
    const float *ex = reference(ID("ex"), INFER_EX_ELEMENTS * 4);
    const float *spare = reference(ID("spare"), INFER_SPARE_ELEMENTS * 4);
    const unsigned char *q = reference(ID("q"), INFER_Q_ELEMENTS / 2);
    memset(y, 0xa5, INFER_Y_ELEMENTS * 4);
    memset(h, 0xa5, INFER_H_ELEMENTS * 4);
    memset(z, 0xa5, INFER_Z_ELEMENTS * 4);
    memset(echo, 0xa5, INFER_ECHO_ELEMENTS * 4);
    memset(y_again, 0xa5, INFER_Y_AGAIN_ELEMENTS * 4);
    memset(s_long, 0xa5, INFER_S_LONG_ELEMENTS * 4);
    memset(s_mid, 0xa5, INFER_S_MID_ELEMENTS * 4);
    memset(rows2, 0xa5, INFER_ROWS2_ELEMENTS * 4);
    memset(workspace, 0xa5, INFER_WORKSPACE_BYTES);
#ifndef SKIP_CALL
    infer(x, t, ex, spare, q, y, h, z, echo, y_again, ez, s_long, s_mid, rows2, file, state, workspace);
#endif
    check(ID("y"), y, INFER_Y_ELEMENTS * 4);
    check(ID("h"), h, INFER_H_ELEMENTS * 4);
    check(ID("z"), z, INFER_Z_ELEMENTS * 4);
    check(ID("echo"), echo, INFER_ECHO_ELEMENTS * 4);
    check(ID("y_again"), y_again, INFER_Y_AGAIN_ELEMENTS * 4);
    check(ID("ez"), ez, INFER_EZ_ELEMENTS * 4);
    check(ID("s_long"), s_long, INFER_S_LONG_ELEMENTS * 4);
    check(ID("s_mid"), s_mid, INFER_S_MID_ELEMENTS * 4);
    check(ID("rows2"), rows2, INFER_ROWS2_ELEMENTS * 4);
    check(ID("sa"), (unsigned char *)state + INFER_SA_OFFSET, INFER_SA_ELEMENTS * 4);
    check(ID("sb"), (unsigned char *)state + INFER_SB_OFFSET, INFER_SB_ELEMENTS * 4);
    check(ID("count"), (unsigned char *)state + INFER_COUNT_OFFSET, INFER_COUNT_ELEMENTS * 4);
    check(ID("keep"), (unsigned char *)state + INFER_KEEP_OFFSET, INFER_KEEP_ELEMENTS * 4);
  }
  return failures ? 1 : 0;
}
"""

TRAIN = r"""
#define CASE "train"
#include "train.h"

#define ADAM_BETA1 0.9f
#define ADAM_BETA2 0.999f
#define STATE(name) ((unsigned char *)state + TRAIN_##name##_OFFSET), TRAIN_##name##_ELEMENTS * 4

int main(int argc, char **argv) {
  unsigned char *file;
  void *state, *workspace;
  float loss[TRAIN_LOSS_ELEMENTS];
  char id[256];
  int call;
  if (argc != 3) return 2;
  refs = argv[1];
  file = read_file(argv[2], TRAIN_FILE_BYTES, FLOAT_ALIGNED_ONLY);
  state = poisoned(TRAIN_STATE_BYTES, FLOAT_ALIGNED_ONLY);
  memcpy(state, file + TRAIN_STATE_OFFSET, TRAIN_STATE_BYTES);
  workspace = poisoned(TRAIN_WORKSPACE_BYTES, FLOAT_ALIGNED_ONLY);
  for (call = 0; call < 3; call++) {
    const float *x = reference(ID("x"), TRAIN_X_ELEMENTS * 4);
    const float *target = reference(ID("target"), TRAIN_TARGET_ELEMENTS * 4);
    const float *lr = reference(ID("lr"), 4);
    const float *seed = reference(ID("seed_0"), 4);
    const int t = call + 1;
    float correction1 = (float)(1.0 / (1.0 - pow(ADAM_BETA1, t)));
    float correction2 = (float)(1.0 / (1.0 - pow(ADAM_BETA2, t)));
    check(ID("correction1"), &correction1, 4);
    check(ID("correction2"), &correction2, 4);
    memset(loss, 0xa5, sizeof loss);
    memset(workspace, 0xa5, TRAIN_WORKSPACE_BYTES);
#ifndef SKIP_CALL
    train(x, target, &correction1, &correction2, lr, seed, loss, file, state, workspace);
#endif
    check(ID("loss"), loss, sizeof loss);
    check(ID("param_0_state_0"), STATE(PARAM_0_STATE_0));
    check(ID("param_0_state_1"), STATE(PARAM_0_STATE_1));
    check(ID("param_0"), STATE(PARAM_0));
    check(ID("param_1_state_0"), STATE(PARAM_1_STATE_0));
    check(ID("param_1_state_1"), STATE(PARAM_1_STATE_1));
    check(ID("param_1"), STATE(PARAM_1));
    check(ID("param_2_state_0"), STATE(PARAM_2_STATE_0));
    check(ID("param_2_state_1"), STATE(PARAM_2_STATE_1));
    check(ID("param_2"), STATE(PARAM_2));
  }
  return failures ? 1 : 0;
}
"""

POWER = r"""
#define CASE "power"
#include "power.h"

int main(int argc, char **argv) {
  float root[POWER_ROOT_ELEMENTS], square[POWER_SQUARE_ELEMENTS], general[POWER_GENERAL_ELEMENTS];
  char id[256];
  int call = 0;
  if (argc != 3) return 2;
  refs = argv[1];
  memset(root, 0xa5, sizeof root);
  memset(square, 0xa5, sizeof square);
  memset(general, 0xa5, sizeof general);
#ifndef SKIP_CALL
  power(reference(ID("p"), POWER_P_ELEMENTS * 4), root, square, general);
#endif
  check(ID("root"), root, sizeof root);
  check(ID("square"), square, sizeof square);
  check(ID("general"), general, sizeof general);
  return failures ? 1 : 0;
}
"""

LOCALE = r"""
#define CASE "locale_prog"
#include "locale_prog.h"

int main(int argc, char **argv) {
  unsigned char *file;
  void *state, *workspace;
  float *y;
  char id[256];
  int call = 0;
  if (argc != 3) return 2;
  refs = argv[1];
  if ((LOCALE_PROG_WEIGHTS_BYTES) + (LOCALE_PROG_STATE_BYTES) != (LOCALE_PROG_FILE_BYTES)) {
    printf("weights and state are not the file\n");
    return 1;
  }
  file = read_file(argv[2], LOCALE_PROG_FILE_BYTES, FLOAT_ALIGNED_ONLY);
  state = poisoned(LOCALE_PROG_STATE_BYTES, FLOAT_ALIGNED_ONLY);
  memcpy(state, file + LOCALE_PROG_STATE_OFFSET, LOCALE_PROG_STATE_BYTES);
  workspace = malloc(LOCALE_PROG_WORKSPACE_BYTES);
  if (!workspace) return 1;
  y = poisoned(LOCALE_PROG_Y_ELEMENTS * 4, 0);
  memset(workspace, 0xa5, LOCALE_PROG_WORKSPACE_BYTES);
  locale_prog(reference(ID("x"), LOCALE_PROG_X_ELEMENTS * 4), y, file, state, workspace);
  check(ID("y"), y, LOCALE_PROG_Y_ELEMENTS * 4);
  check(ID("s"), (unsigned char *)state + LOCALE_PROG_S_OFFSET, LOCALE_PROG_S_ELEMENTS * 4);
  return failures ? 1 : 0;
}
"""

# A powf no libm has: what NAME.c gets from libm shows as a changed result.
OTHER_POWF = "float powf(float x, float y) { return x + y; }\n"

HEADERS_IN_CPP = '#include "infer.h"\n#include "train.h"\nint main() { return 0; }\n'

STRICT = ["-Wall", "-Wextra", "-Wpedantic", "-Wmissing-prototypes", "-Werror"]
# Clang's -ffp-contract=fast ignores every FP_CONTRACT pragma; GCC's still
# obeys NAME.c's #pragma GCC optimize("fp-contract=off").
FLAG_SETS = [["-std=c99", "-O2", *STRICT], ["-O2", "-march=native"], ["-std=c11", "-O0"]]
GCC_FLAG_SETS = [["-O3", "-march=native", "-ffp-contract=fast"]]


def compilers(given):
    names = set(given)
    for directory in os.environ.get("PATH", "").split(os.pathsep):
        if os.path.isdir(directory):
            names.update(entry for entry in os.listdir(directory) if re.fullmatch(r"(gcc|clang)(-\d+)?", entry))
    found = {}
    for name in sorted(names):
        path = shutil.which(name)
        if path and os.path.realpath(path) not in found.values():
            found[name] = os.path.realpath(path)
    return sorted(found)


def limited():
    """Some GCC releases use tens of gigabytes on generated C (#148)."""
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (8 << 30, 8 << 30))
    except (ImportError, ValueError):
        pass


def run(command, code=0, capped=False, **kwargs):
    result = subprocess.run([str(part) for part in command], capture_output=True, text=True, timeout=600,
                            preexec_fn=limited if capped and os.name == "posix" else None, **kwargs)
    if code is not None:
        assert result.returncode == code, (command, result.returncode, result.stdout[-4000:], result.stderr[-4000:])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--cc", action="append", default=[], help="a C compiler to use besides those on PATH")
    parser.add_argument("--cxx", help="a C++ compiler that must accept the headers")
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="c-export ", dir=args.scratch) as directory:
        root = Path(directory)
        out, refs = root / "out", root / "refs"
        refs.mkdir()
        (root / "program.cpp").write_text(PROGRAM, encoding="utf-8")
        exported = run([Path(args.cli).resolve(), "--config", Path(args.config).resolve(), "--cache-dir",
                        root / "cache", "export", root / "program.cpp", refs, "-o", out], cwd=root,
                       env=dict(os.environ, VIZ="0"))
        assert "rejected 15 programs" in exported.stdout, (exported.stdout, exported.stderr[-4000:])
        assert "locale probe 1,2,3,4" in exported.stdout, exported.stdout
        classic, grouped = refs / "locale_classic", refs / "locale_grouped"
        for name in ("locale_prog.h", "locale_prog.c", "locale_prog.bin"):
            assert (grouped / name).read_bytes() == (classic / name).read_bytes(), (
                name, "differs under a grouping locale", (grouped / name).read_bytes()[-3000:])
        sizes = dict(re.findall(r"^#define LOCALE_PROG_(\w+_BYTES) (\d+)$", (classic / "locale_prog.h").read_text(), re.M))
        assert all(int(sizes[key]) >= 1000 for key in ("WEIGHTS_BYTES", "STATE_BYTES", "WORKSPACE_BYTES")), sizes
        assert sorted(p.name for p in out.iterdir()) == [
            "infer.bin", "infer.c", "infer.h", "power.bin", "power.c", "power.h", "train.bin", "train.c", "train.h"], list(out.iterdir())
        inventory = (refs / "inventory.txt").read_text(encoding="utf-8").split()
        assert len(inventory) == 2 * 13 + 3 + 3 * 12, inventory
        for name, text in [("driver.h", DRIVER), ("infer_main.c", INFER), ("train_main.c", TRAIN), ("power_main.c", POWER), ("locale_main.c", LOCALE),
                           ("other_powf.c", OTHER_POWF),
                           ("headers.cpp", HEADERS_IN_CPP)]:
            (root / name).write_text(text, encoding="utf-8")
        if args.cxx:
            run([args.cxx, "-std=c++11", "-Wall", "-Wextra", "-Wpedantic", "-Werror", "-I", out, "-c",
                 root / "headers.cpp", "-o", root / "headers.o"])

        used = compilers(args.cc)
        assert used, "no C compiler found"
        for c, cc in enumerate(used):
            clang = "clang" in run([cc, "--version"]).stdout
            flag_sets = FLAG_SETS + ([] if clang else GCC_FLAG_SETS)
            for f, flags in enumerate(flag_sets):
                build = root / "build" / f"{c}-{f}"
                build.mkdir(parents=True)
                for case in ("infer", "train", "power"):
                    run([cc, *flags, "-I", out, "-c", out / f"{case}.c", "-o", build / f"{case}.o"], capped=True)
                    run([cc, *flags[:2], "-I", out, "-include", root / "driver.h", "-c", root / f"{case}_main.c",
                         "-o", build / f"{case}_main.o"])
                    program = build / case
                    run([cc, build / f"{case}_main.o", build / f"{case}.o", "-lm", "-o", program])
                    result = run([program, refs, out / f"{case}.bin"], code=None)
                    matched = re.findall(r"^match (\S+)$", result.stdout, re.M)
                    expected = [entry for entry in inventory if entry.startswith(case + ".")]
                    assert result.returncode == 0 and sorted(matched) == sorted(expected), (
                        cc, flags, case, result.returncode, result.stdout[-4000:], set(expected) - set(matched))
            print(f"{cc}: {len(flag_sets)} builds of each program matched all {len(inventory)} references")

            locale_build = root / "build" / f"{c}-locale"
            locale_build.mkdir()
            run([cc, "-O2", "-I", grouped, "-include", root / "driver.h", root / "locale_main.c",
                 grouped / "locale_prog.c", "-lm", "-o", locale_build / "locale_prog"], capped=True)
            result = run([locale_build / "locale_prog", refs, grouped / "locale_prog.bin"], code=None)
            assert result.returncode == 0 and sorted(re.findall(r"^match (\S+)$", result.stdout, re.M)) == [
                "locale_prog.0.s", "locale_prog.0.y"], (cc, result.returncode, result.stdout[-4000:])

            skipped = root / "build" / f"{c}-skip"
            skipped.mkdir()
            run([cc, "-I", out, "-include", root / "driver.h", "-DSKIP_CALL", root / "infer_main.c", out / "infer.c",
                 "-lm", "-o", skipped / "infer"])
            result = run([skipped / "infer", refs, out / "infer.bin"], code=None)
            assert result.returncode != 0 and "mismatch infer.0.y" in result.stdout, \
                ("a driver that never calls the program passed", cc, result.stdout[-2000:])
            run([cc, "-O2", "-I", out, "-include", root / "driver.h", root / "power_main.c", out / "power.c",
                 root / "other_powf.c", "-lm", "-o", skipped / "power"])
            result = run([skipped / "power", refs, out / "power.bin"], code=None)
            assert sorted(re.findall(r"^mismatch (power\.0\.\w+)", result.stdout, re.M)) == ["power.0.general"], \
                ("only the power by 1.5 may come from libm's powf", cc, result.stdout)
            rejected = run([cc, "-ffast-math", "-I", out, "-c", out / "infer.c", "-o", skipped / "fast.o"], code=None)
            assert rejected.returncode != 0 and "-ffast-math" in rejected.stderr, (cc, rejected.stderr[-2000:])
            for method in ("16", "32"):
                run([cc, "-Wno-builtin-macro-redefined", "-U__FLT_EVAL_METHOD__", f"-D__FLT_EVAL_METHOD__={method}",
                     "-I", out, "-c", out / "infer.c", "-o", skipped / f"eval_{method}.o"])
            bad_eval = run([cc, "-Wno-builtin-macro-redefined", "-U__FLT_EVAL_METHOD__", "-D__FLT_EVAL_METHOD__=2",
                            "-I", out, "-c", out / "infer.c", "-o", skipped / "eval_2.o"], code=None)
            assert bad_eval.returncode != 0 and "float arithmetic must round to float" in bad_eval.stderr, (
                cc, bad_eval.stderr[-2000:])
        print(f"compiled with {', '.join(used)}")


if __name__ == "__main__":
    main()
