// CUDA matmul schedules for retuning default_recipe's tile rules (#95), on
// the machine it runs on. Two sets of rows, each written to its own CSV:
//
// plain (<out>-plain.csv): operands stored, the union of the shapes of
// ../2026-11-12-cuda-shared-tiles/shared_sweep.cpp and
// ../2026-11-13-cuda-ragged-tiles/ragged_sweep.cpp. Variants: scalar (the
// empty schedule) and shared16, shared32, shared64 and shared128, which are
// shared_tile(stage, R) for R = 1, 2, 4 and 8, padded where 16 R does not
// divide M or N. Columns family,b,m,k,n,reps,scalar_ms,shared16_ms,shared64_ms
// mean what ../2026-11-13-default-recipe/cuda_matmul_rule.py reads; a family
// ending in "2d" multiplies rank 2 operands, every other has a batch axis.
// default_schedule and default_reason are Default's matmul stage.
//
// transposed (<out>-transposed.csv): 2D matmul(a, transpose(b)) (view right)
// and matmul(transpose(a), b) (view left), the transposed operand stored as
// its transpose. Each variant is the whole program, all its launches timed
// together: copy_scalar is the Baseline plan, which copies the view in a stage
// of its own; copy_tile is that plan with its matmul stage on the tile
// recipe.cpp picks for a tiled matmul of that M and N (copy_tile names it);
// inplace_tile is the Default plan when that is one stage tiling over the view
// in place, else nan, and the program says so on stderr. Where Default copies
// a left view and tiles the copy (card #107), default is that plan and
// inplace_tile is that plan with the copy dropped and the matmul on the 16x16
// tile over the view in place. default is nan elsewhere. copy_wide is the
// Baseline plan with its matmul on the 32x32 tile, where M and N are 32 or
// more, else nan.
//
// views (<out>-views.csv, card #146): matmuls that read transposed views, 2D
// or batched: left (transpose(a) @ b), right (a @ transpose(b)) and both
// (transpose(a) @ transpose(b)), each transposed operand stored as its
// transpose. Every variant is the whole program: copy_scalar is the Baseline
// plan, which copies every view in a stage of its own; copyR is that plan
// with its matmul on the tile shared_tile(stage, R / 16) (copy16, copy32,
// copy64); inplaceR drops the copies and tiles the views in place; lcopyR,
// where both operands are views, copies only the left one and reads the right
// one in place; default is the Default plan. Columns that do not apply, or
// that the schedule helpers reject, are nan.
//
// Every checked call must match, bit for bit, the host's matmul of that
// call's input set (ascending K from +0, a separate multiply and add), which
// every variant's order keeps. Two input sets alternate, the runtime fills
// the device output with a poison byte before each call (the CUDA runtime's
// test hook) and the host output is NaN, so a variant that writes nothing or
// reads the wrong set fails. A mismatch ends the program with exit 1. A
// variant the schedule helpers reject (std::invalid_argument) is nan.
// --self-test runs one view row with a variant bound to the wrong input set
// and one whose output is doubled, and fails unless both are caught.
// GPU-event medians of --samples samples after one warm-up, the variant order
// rotating, each sample a batch of launches sized to --target-ms. other_cpus
// is how many CPUs other processes kept busy while the row was timed.
//
// The program takes the machine's locks itself, per row: /tmp/intellect-quiet.lock
// shared while it compiles a row, and exclusive with /tmp/intellect-gpu.lock
// while it runs the row on the GPU; once exclusive it keeps both across rows
// for up to 240 s.
//
//   intellect matmuls.cpp --set all --out pass1     # pass1-plain.csv, pass1-transposed.csv
//   intellect matmuls.cpp --set smoke --out smoke
//   intellect matmuls.cpp --set all --list          # the shapes, nothing run
//   intellect matmuls.cpp --set below --part 1/3 --out below-p1
//   intellect matmuls.cpp --set below --plans       # Default's plan per row, nothing run
//   intellect matmuls.cpp --set beyond --only 64,65536,16 --samples 31 --out x   # those rows only
// --set is all, plain, transposed, below, beyond, wide, wideviews, aligned, smoke or none; --part
// P/N runs rows P, P + N, P + 2N, ... of the set (1-based), so a set splits
// into N parts that each run alone; --samples (7), --target-ms (3).
// all is plain and transposed, the sets of cards #95 and #107; below, beyond
// wide, wideviews and aligned are card #146's (README.md, "Card #146").
#include "intellect.hpp"
#include "backends/cuda/render.hpp"
#include "backends/cuda/runtime_test.hpp"
#include "compiler/kernel_internal.hpp"
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <ctime>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <sys/file.h>
#include <system_error>
#include <tuple>
#include <unistd.h>
#include <vector>

namespace {
int lock_file(const char *path) {
  const int fd = open(path, O_RDONLY | O_CREAT | O_CLOEXEC, 0666);
  if (fd < 0) throw std::system_error(errno, std::generic_category(), path);
  return fd;
}
const int quiet_lock = lock_file("/tmp/intellect-quiet.lock");
const int gpu_lock = lock_file("/tmp/intellect-gpu.lock");

void take(int fd, int op) {
  while (flock(fd, op) != 0)
    if (errno != EINTR) throw std::system_error(errno, std::generic_category(), "flock");
}

// Compiling: the quiet lock shared. Timing: the quiet lock, then the GPU
// lock, both exclusive; released in the other order. Once exclusive, both
// stay exclusive across rows for up to max_exclusive, so the sweep does not
// queue for them again behind every other job on each row; a compile within
// that window keeps them.
class MachineLock {
public:
  explicit MachineLock(bool timing) {
    const auto now = std::chrono::steady_clock::now();
    if (exclusive && (timing || now - exclusive_since < max_exclusive))
      return;
    if (exclusive) {
      flock(gpu_lock, LOCK_UN);
      flock(quiet_lock, LOCK_UN);
      exclusive = false;
    }
    take(quiet_lock, timing ? LOCK_EX : LOCK_SH);
    if (timing) {
      take(gpu_lock, LOCK_EX);
      exclusive = true;
      exclusive_since = std::chrono::steady_clock::now();
    }
  }
  ~MachineLock() {
    if (!exclusive) flock(quiet_lock, LOCK_UN);
  }
  MachineLock(const MachineLock &) = delete;
  MachineLock &operator=(const MachineLock &) = delete;

private:
  static constexpr auto max_exclusive = std::chrono::seconds(240);
  static inline bool exclusive = false;
  static inline std::chrono::steady_clock::time_point exclusive_since;
};

enum class View { None, Right, Left, Both };
// views: a row of the views CSV (card #146), else of the plain or transposed CSV.
// heads: attention's products over head views of [T, H * D] inputs, b = H:
// family qk is heads(q) @ transpose(heads(k)) (M = N = T, K = D) and pv is
// P @ heads(v) (M = K = T, N = D), heads(x) = permute(reshape(x, {T, H, D}),
// {1, 0, 2}), as nn::MultiheadAttention builds them.
struct Shape {
  std::string family;
  int b, m, k, n;
  View view = View::None;
  bool views = false, heads = false;
};

std::string name(const Shape &s) {
  return s.family + " b" + std::to_string(s.b) + " " + std::to_string(s.m) + "x" + std::to_string(s.k) + "x" +
         std::to_string(s.n);
}

std::vector<Shape> plain_shapes() {
  std::vector<Shape> r;
  using Triples = std::vector<std::tuple<int, int, int>>;
  // shared_sweep.cpp: attention, square, irregular, table.
  for (int h : {4, 8, 12, 16})
    for (int d : {32, 64, 128})
      for (int t : {32, 64, 128, 256, 512, 1024, 2048}) {
        r.push_back({"qk", h, t, d, t});
        r.push_back({"pv", h, t, t, d});
      }
  for (int b : {1, 2, 4, 8, 16})
    for (int s : {16, 32, 48, 64, 96, 127, 128, 192, 256, 384, 512})
      r.push_back({"square", b, s, s, s});
  for (int b : {1, 2, 4, 8, 16})
    for (auto [m, k, n] : Triples{{127, 129, 65}, {63, 127, 95}, {65, 97, 81}, {31, 47, 29}, {23, 37, 19},
                                  {129, 65, 127}, {200, 300, 100}, {7, 13, 11}, {1, 512, 512}, {512, 512, 1},
                                  {64, 784, 256}, {300, 17, 300}})
      r.push_back({"irregular", b, m, k, n});
  for (auto [m, k, n] : Triples{{256, 256, 256}, {512, 512, 512}, {1024, 1024, 1024}, {2048, 2048, 2048},
                                {1024, 128, 1024}, {4096, 64, 4096}, {512, 1024, 512}, {1024, 4096, 1024}})
    r.push_back({"2d", 1, m, k, n});
  // ragged_sweep.cpp: small, edges, large, batched, cited, chunks.
  for (int b : {1, 4, 16})
    for (auto [m, k, n] : Triples{{17, 64, 17}, {33, 64, 33}, {100, 100, 100}, {127, 129, 65},
                                  {65, 97, 81}, {63, 127, 95}, {31, 47, 29}, {23, 37, 19},
                                  {129, 65, 127}, {200, 300, 100}, {7, 13, 11}, {300, 17, 300},
                                  {127, 127, 127}, {127, 65, 129}, {50, 200, 70}, {90, 33, 150}})
      r.push_back({b == 1 ? "small-2d" : "small", b, m, k, n});
  for (int base : {256, 512, 1024})
    for (int past : {1, 8, 17, 63}) {
      r.push_back({"m-2d", 1, base + past, base, base});
      r.push_back({"n-2d", 1, base, base, base + past});
      r.push_back({"both-2d", 1, base + past, base, base + past});
    }
  for (auto [m, k, n] : Triples{{520, 500, 517}, {1000, 1000, 1000}, {1030, 512, 1030}, {1000, 64, 1000},
                                {2000, 2000, 2000}, {1500, 300, 700}, {700, 300, 1500}, {4000, 64, 4000},
                                {300, 3000, 300}, {777, 777, 777}})
    r.push_back({"large-2d", 1, m, k, n});
  for (int h : {4, 12})
    for (int d : {32, 64})
      for (int t : {100, 200, 300, 500, 1000}) {
        r.push_back({"qk", h, t, d, t});
        r.push_back({"pv", h, t, t, d});
      }
  for (int b : {2, 8})
    for (auto [m, k, n] : Triples{{520, 500, 517}, {250, 784, 250}, {65, 784, 256}, {64, 784, 250},
                                  {300, 300, 300}, {513, 64, 513}})
      r.push_back({"batched", b, m, k, n});
  for (auto [m, k, n] : Triples{{127, 65, 129}, {520, 500, 517}, {300, 300, 300}})
    r.push_back({"cited-2d", 1, m, k, n});
  for (auto [b, m, k, n] : std::vector<std::tuple<int, int, int, int>>{
           {8, 127, 127, 127}, {4, 127, 129, 65}, {2, 64, 784, 256}, {16, 300, 17, 300}})
    r.push_back({"cited", b, m, k, n});
  for (int k : {64, 65, 80, 81, 96, 97, 112, 113, 128, 129}) {
    r.push_back({"chunks-2d", 1, 64, k, 80});
    r.push_back({"chunks-2d", 1, 65, k, 81});
  }
  for (int k : {1, 2, 5, 13, 17, 18, 24, 31, 66, 72})
    r.push_back({"chunks-2d", 1, 65, k, 81});
  // A shape is its rank and extents, as cuda_matmul_rule.py keys it; the
  // first family that lists it names it.
  std::set<std::tuple<bool, int, int, int, int>> seen;
  std::erase_if(r, [&](const Shape &s) {
    return !seen.insert({s.family.ends_with("2d"), s.b, s.m, s.k, s.n}).second;
  });
  return r;
}

std::vector<Shape> transposed_shapes() {
  std::vector<Shape> r;
  for (View view : {View::Right, View::Left})
    for (int m : {16, 24, 31, 32, 64})
      for (int n : {16, 24, 31, 32, 64, 256, 1024})
        for (int k : {256, 1024, 4096, 16384})
          if (k != 256 || std::int64_t(m) * n * k >= std::int64_t(1) << 24)
            r.push_back({view == View::Right ? "right-2d" : "left-2d", 1, m, k, n, view});
  return r;
}

// Default's size threshold before card #146 (recipe.cpp's cuda_matmul): M and
// N of 16 or more, and 2^24 products or 24 blocks of the 64x64 tile.
bool sized(std::int64_t b, std::int64_t m, std::int64_t k, std::int64_t n) {
  return m >= 16 && n >= 16 && (b * m * n * k >= std::int64_t(1) << 24 || b * ((m + 63) / 64) * ((n + 63) / 64) >= 24);
}

// Card #146's sets. The host reference bounds M*N*K at 2^31.
constexpr std::int64_t max_products = std::int64_t(1) << 31;

// Item 1: matmuls under the size threshold: stored (plain), on powers of two
// and ragged, and 2D left and right views.
std::vector<Shape> below_shapes() {
  std::vector<Shape> r;
  auto plain = [&](int b, int m, int k, int n) {
    if (!sized(b, m, k, n)) r.push_back({b == 1 ? "below-2d" : "below", b, m, k, n});
  };
  for (int b : {1, 4, 16})
    for (int m : {16, 32, 64, 128, 256})
      for (int n : {16, 32, 64, 128, 256})
        for (int k : {128, 256, 512, 1024, 4096, 16384})
          if (b < 16 || (m <= 64 && n <= 64)) plain(b, m, k, n);
  for (int b : {1, 4})
    for (auto [m, n] : std::vector<std::pair<int, int>>{{17, 17}, {33, 65}, {65, 81}, {100, 100}, {127, 129}, {200, 70}})
      for (int k : {129, 200, 257, 300, 513, 1000, 2049}) plain(b, m, k, n);
  for (View view : {View::Left, View::Right})
    for (int m : {16, 24, 32, 64, 128, 256, 784})
      for (int n : {16, 24, 32, 64, 128, 256})
        for (int k : {16, 64, 128, 256, 1024, 4096})
          if (!sized(1, m, k, n) && (view == View::Left || m <= 256))
            r.push_back({view == View::Left ? "left-2d" : "right-2d", 1, m, k, n, view, true});
  return r;
}

// Item 2: 2D left views the size threshold tiles beyond the extents card
// #107 timed (M > 64, N > 1,024 or K > 16,384), batched left views, and
// matmuls whose operands are both views.
std::vector<Shape> beyond_shapes() {
  std::vector<Shape> r;
  auto add = [&](const char *family, int b, int m, int k, int n, View view) {
    if (std::int64_t(b) * m * n * k <= max_products) r.push_back({family, b, m, k, n, view, true});
  };
  for (int m : {128, 256, 784, 2048})
    for (int n : {64, 128, 1024, 4096})
      for (int k : {32, 128, 512, 4096})
        if (sized(1, m, k, n)) add("left-2d", 1, m, k, n, View::Left);
  for (int m : {16, 32, 64})
    for (int n : {16, 32, 64, 1024})
      for (int k : {32768, 65536})
        if (sized(1, m, k, n)) add("left-2d", 1, m, k, n, View::Left);
  for (int m : {16, 32, 64})
    for (int n : {2048, 4096})
      for (int k : {256, 1024, 4096})
        if (sized(1, m, k, n)) add("left-2d", 1, m, k, n, View::Left);
  // Attention's backward shapes: P^T dO and dS^T Q are T x T by T x d; a
  // head's x^T dY is d x T by T x d.
  for (int b : {4, 8})
    for (int t : {128, 256, 512, 1024})
      for (int d : {32, 64}) {
        add("left", b, t, t, d, View::Left);
        add("left", b, d, t, d, View::Left);
      }
  for (int m : {32, 128, 784})
    for (int n : {32, 128, 784})
      for (int k : {64, 512, 4096}) add("both-2d", 1, m, k, n, View::Both);
  for (auto [m, k, n] : std::vector<std::tuple<int, int, int>>{{256, 64, 256}, {64, 256, 64}, {512, 64, 512}})
    add("both", 4, m, k, n, View::Both);
  return r;
}

// Item 3: stored matmuls where Default takes the 32x32 tile: 17 or more of
// its blocks, fewer than 24 of the 64x64 tile's, up to 96 of its own.
std::vector<Shape> wide_shapes() {
  std::vector<Shape> r;
  for (int b : {1, 2, 4})
    for (int m : {32, 48, 64, 65, 96, 128, 160, 192})
      for (int n : {96, 160, 200, 256, 300, 384, 512, 640, 768, 1024})
        for (int k : {256, 1024, 4096, 16384}) {
          const std::int64_t wide = std::int64_t(b) * ((m + 31) / 32) * ((n + 31) / 32);
          const std::int64_t large = std::int64_t(b) * ((m + 63) / 64) * ((n + 63) / 64);
          if (wide >= 17 && wide <= 96 && large < 24 && sized(b, m, k, n) &&
              std::int64_t(b) * m * n * k <= max_products && (k < 16384 || m <= 64))
            r.push_back({b == 1 ? "wide-2d" : "wide", b, m, k, n});
        }
  return r;
}

// Rule 3 of card #146 (the 32x32 tile over views read in place) applies
// where no other set reads views in place on that tile's blocks: 2D and
// batched right views, and attention's head views. Shapes where cuda_matmul
// would take the 32x32 tile over them: 17 to 96 of its blocks, fewer than 24
// of the 64x64 tile's.
std::vector<Shape> wideviews_shapes() {
  std::vector<Shape> r;
  auto wide = [](std::int64_t b, std::int64_t m, std::int64_t n) {
    const std::int64_t blocks = b * ((m + 31) / 32) * ((n + 31) / 32);
    return blocks >= 17 && blocks <= 96 && b * ((m + 63) / 64) * ((n + 63) / 64) < 24;
  };
  for (int b : {1, 2, 4})
    for (int m : {32, 64, 96, 128, 160, 192})
      for (int n : {96, 160, 256, 384, 512, 768, 1024})
        for (int k : {256, 1024, 4096})
          if (wide(b, m, n) && std::int64_t(b) * m * n * k <= max_products)
            r.push_back({b == 1 ? "right-2d" : "right", b, m, k, n, View::Right, true});
  for (int h : {2, 4, 8})
    for (int t : {64, 128, 256, 512})
      for (int d : {32, 64, 128}) {
        if (wide(h, t, t)) r.push_back({"qk", h, t, d, t, View::Both, true, true});
        if (wide(h, t, d)) r.push_back({"pv", h, t, t, d, View::Right, true, true});
      }
  return r;
}

// Rule 1 of card #146 (a stored 2D matmul under the size threshold tiles
// where 16 divides M, N and K, K is 128 or more and M * N is 16,384 or more)
// reaches skinny shapes the below set does not time: M or N of 512 or more.
std::vector<Shape> aligned_shapes() {
  std::vector<Shape> r;
  for (int m : {16, 32, 64, 128, 256, 512, 1024})
    for (int n : {16, 32, 64, 128, 256, 512, 1024})
      for (int k : {128, 256, 512, 1024})
        if (std::int64_t(m) * n >= 16384 && (m >= 512 || n >= 512) && !sized(1, m, k, n))
          r.push_back({"aligned-2d", 1, m, k, n});
  return r;
}

std::vector<Shape> shapes(const std::string &set) {
  std::vector<Shape> r;
  if (set == "plain" || set == "all") r = plain_shapes();
  if (set == "transposed" || set == "all") {
    auto t = transposed_shapes();
    r.insert(r.end(), t.begin(), t.end());
  }
  if (set == "smoke") {
    r.push_back({"2d", 1, 1024, 1024, 1024});
    r.push_back({"irregular", 4, 127, 129, 65});
    r.push_back({"qk", 12, 512, 64, 512});
    r.push_back({"right-2d", 1, 16, 4096, 1024, View::Right});
    r.push_back({"left-2d", 1, 31, 16384, 64, View::Left});
    r.push_back({"right-2d", 1, 24, 1024, 24, View::Right});
  }
  if (set == "below") r = below_shapes();
  if (set == "beyond") r = beyond_shapes();
  if (set == "wide") r = wide_shapes();
  if (set == "wideviews") r = wideviews_shapes();
  if (set == "aligned") r = aligned_shapes();
  if (r.empty() && set != "none") throw std::invalid_argument("unknown --set " + set);
  return r;
}

const StagePlan &matmul_stage(const KernelPlan &plan) {
  const StagePlan *found = nullptr;
  for (const auto &s : plan.stages)
    if (s.compute && s.compute->op == Op::MATMUL) {
      if (found) throw std::runtime_error("expected exactly one matmul stage");
      found = &s;
    }
  if (!found) throw std::runtime_error("expected exactly one matmul stage");
  return *found;
}

// lanes 0 is the scalar stage. Throws std::invalid_argument when the tile is
// not legal for the stage.
GeneratedKernel forced(GeneratedKernel g, int lanes) {
  for (auto &s : g.plan.stages)
    if (s.compute && s.compute->op == Op::MATMUL) s.schedule = lanes ? shared_tile(s, lanes) : StageSchedule{};
  auto code = generate_cuda(g.plan, g.kernel_name);
  g.source = std::move(code.source);
  g.launches = std::move(code.launches);
  return g;
}

// The lanes of the tile src/compiler/recipe.cpp's cuda_matmul gives a 2D
// matmul it tiles: the 64x64 tile from 32 of its blocks where the padded
// output fits an int, else the 16x16 tile.
int recipe_lanes(int m, int n) {
  const std::int64_t blocks = std::int64_t((m + 63) / 64) * ((n + 63) / 64);
  const bool fits = std::int64_t((m + 63) / 64 * 64) * ((n + 63) / 64 * 64) <= INT_MAX;
  return blocks >= 32 && fits ? 4 : 1;
}

GeneratedKernel view_in_place(const GeneratedKernel &g) {
  KernelPlan plan = g.plan;
  if (plan.stages.size() != 2 || plan.stages[0].value->op != Op::PERMUTE)
    throw std::runtime_error("expected a copy of the view and a matmul");
  const size_t copy = plan.stages[0].destination_buffer;
  size_t source = plan.buffer_specs.size();
  for (size_t b = 0; b < plan.buffer_specs.size(); ++b)
    if (plan.buffer_specs[b].source == plan.stages[0].value->src[0]) source = b;
  if (source == plan.buffer_specs.size()) throw std::runtime_error("the view's source is not an input");
  StagePlan stage = plan.stages[1];
  stage.destination_buffer -= stage.destination_buffer > copy;
  for (auto &r : stage.read_buffers) r = r == copy ? source : r - (r > copy);
  std::sort(stage.read_buffers.begin(), stage.read_buffers.end());
  stage.schedule = shared_tile(stage, 1);
  plan.buffer_specs.erase(plan.buffer_specs.begin() + std::ptrdiff_t(copy));
  plan.stages = {stage};
  GenerateOptions options{genType::CUDA};
  options.kernel_name = g.kernel_name;
  return kernel_detail::render_plan(std::move(plan), options);
}

struct Operands {
  std::shared_ptr<Tensor> a, b;
  std::shared_ptr<const Tensor> sets[2][2];
};

Operands operands(std::vector<int> a_shape, std::vector<int> b_shape) {
  nn::manual_seed(42);
  auto a = nn::uniform(a_shape, -1.0f, 1.0f);
  auto b = nn::uniform(b_shape, -1.0f, 1.0f);
  return {a, b, {{a, b}, {nn::uniform(a_shape, -1.0f, 1.0f), nn::uniform(b_shape, -1.0f, 1.0f)}}};
}

void bind(CudaJitKernel &kernel, const Operands &x, int set) {
  for (const auto &binding : kernel.generated().bindings) {
    if (binding.role != BufferRole::Input) continue;
    const int operand = binding.input == x.a ? 0 : binding.input == x.b ? 1 : -1;
    if (operand < 0) throw std::runtime_error("unexpected input binding");
    kernel.bind_input(binding.argument_index, x.sets[set][operand]);
  }
}

struct Candidate {
  const char *name;
  CudaJitKernel kernel;
  // --self-test only: bind the other input set, or double the output.
  bool wrong_set = false, doubled = false;
};

// --self-test: a mismatch is counted instead of ending the program, and
// every checked call is counted, per candidate.
bool self_test = false;
std::map<std::string, std::pair<size_t, size_t>> self_test_counts; // name: {calls, mismatches}

// CPU seconds every process has used since boot, from /proc/stat; 0 where
// that file is missing.
double machine_cpu_seconds() {
  std::ifstream stat("/proc/stat");
  std::string cpu;
  double busy = 0, field = 0;
  if (!(stat >> cpu)) return 0;
  // user nice system idle iowait irq softirq steal: all but idle and iowait.
  for (int i = 0; i < 8 && stat >> field; ++i)
    if (i != 3 && i != 4) busy += field;
  return busy / 100.0;
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

struct Timed {
  std::vector<double> ms; // one per candidate
  size_t reps;
  double other_cpus;
};

struct Settings {
  int samples = 7;
  double target_ms = 3.0;
  // --plans: print each plain and view row's Default schedule, compile and
  // time nothing.
  bool plans = false;
};

// The host's matmul of input set `set` for shape s: per output, ascending K
// from +0, each product rounded before it is added, the order every variant
// keeps. A transposed operand is stored as its transpose.
std::vector<float> host_matmul(const Operands &x, int set, const Shape &s) {
  const auto a = x.sets[set][0]->values(), b = x.sets[set][1]->values();
  if (s.heads) {
    // qk: a and b are q and k, [T, H * D]; pv: a is P [H, T, T], b is v.
    const size_t h = size_t(s.b), m = size_t(s.m), k = size_t(s.k), n = size_t(s.n);
    const bool qk = s.family == "qk";
    const size_t d = qk ? k : n, width = h * d;
    std::vector<float> out(h * m * n, 0.0f);
    for (size_t head = 0; head < h; ++head)
      for (size_t i = 0; i < m; ++i)
        for (size_t t = 0; t < k; ++t) {
          const float av = qk ? a[i * width + head * d + t] : a[(head * m + i) * k + t];
          for (size_t j = 0; j < n; ++j) {
            const float product = av * (qk ? b[j * width + head * d + t] : b[t * width + head * d + j]);
            out[(head * m + i) * n + j] += product;
          }
        }
    return out;
  }
  const bool left = s.view == View::Left || s.view == View::Both;
  const bool right = s.view == View::Right || s.view == View::Both;
  const size_t m = size_t(s.m), k = size_t(s.k), n = size_t(s.n);
  if (a.size() != size_t(s.b) * m * k || b.size() != size_t(s.b) * k * n)
    throw std::runtime_error("operands of " + name(s) + " do not have its shape");
  std::vector<float> out(size_t(s.b) * m * n, 0.0f);
  for (size_t batch = 0; batch < size_t(s.b); ++batch) {
    const float *pa = a.data() + batch * m * k, *pb = b.data() + batch * k * n;
    float *pc = out.data() + batch * m * n;
    for (size_t i = 0; i < m; ++i)
      for (size_t t = 0; t < k; ++t) {
        const float av = left ? pa[t * m + i] : pa[i * k + t];
        for (size_t j = 0; j < n; ++j) {
          const float product = av * (right ? pb[j * k + t] : pb[t * n + j]);
          pc[i * n + j] += product;
        }
      }
  }
  return out;
}

Timed time_row(std::vector<Candidate> &candidates, const Operands &x, size_t count, const Shape &s,
               const Settings &settings) {
  // The reference is computed before the row takes the machine exclusively.
  const std::vector<float> reference[2] = {host_matmul(x, 0, s), host_matmul(x, 1, s)};
  if (reference[0].size() != count)
    throw std::runtime_error("the host reference of " + name(s) + " has the wrong size");
  if (std::memcmp(reference[0].data(), reference[1].data(), count * sizeof(float)) == 0)
    throw std::runtime_error("both input sets give the same result for " + name(s));
  MachineLock lock(true);
  std::vector<float> output(count);
  // The runtime poisons the device output before each call (main), and each
  // checked call reads the other input set than that kernel's call before
  // it, so a call that writes nothing or reads the wrong set fails.
  auto run = [&](size_t c, int set, size_t reps) {
    bind(candidates[c].kernel, x, candidates[c].wrong_set ? 1 - set : set);
    std::fill(output.begin(), output.end(), std::numeric_limits<float>::quiet_NaN());
    candidates[c].kernel.run_batched_into(output, reps);
    if (candidates[c].doubled)
      for (float &v : output) v *= 2;
    const bool mismatch = std::memcmp(output.data(), reference[set].data(), count * sizeof(float)) != 0;
    if (self_test) {
      ++self_test_counts[candidates[c].name].first;
      self_test_counts[candidates[c].name].second += mismatch;
    } else if (mismatch) {
      std::cerr << "MISMATCH " << candidates[c].name << ' ' << name(s) << '\n';
      std::exit(1);
    }
    return candidates[c].kernel.timings().execution_ms / double(reps);
  };
  double single = std::numeric_limits<double>::infinity();
  for (size_t c = 0; c < candidates.size(); ++c) single = std::min(single, run(c, 0, 1));
  const size_t reps = std::clamp<size_t>(size_t(settings.target_ms / std::max(single, 1e-4)), 1, 20000);
  const double machine0 = machine_cpu_seconds(), own0 = double(std::clock()) / CLOCKS_PER_SEC;
  const auto wall0 = std::chrono::steady_clock::now();
  std::vector<std::vector<double>> times(candidates.size());
  for (int i = -1; i < settings.samples; ++i)
    for (size_t p = 0; p < candidates.size(); ++p) {
      const size_t c = (size_t(i + 1) + p) % candidates.size();
      const double t = run(c, (i + 2) % 2, reps);
      if (i >= 0) times[c].push_back(t);
    }
  const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();
  // clock() counts every thread of this process, so the rest is others'.
  const double other_cpus =
      wall > 0 ? std::max(0.0, ((machine_cpu_seconds() - machine0) - (double(std::clock()) / CLOCKS_PER_SEC - own0)) / wall)
               : 0.0;
  Timed timed{{}, reps, other_cpus};
  for (auto &t : times) timed.ms.push_back(median(t));
  return timed;
}

// A CSV opened at its first row, so a set that is not run leaves no file.
struct Sink {
  std::string path, header;
  std::ofstream file;
  std::ostream &out() {
    if (!file.is_open()) {
      file.open(path);
      if (!file) throw std::runtime_error("cannot write " + path);
      file << header << '\n';
    }
    return file;
  }
};

double seconds_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

const char *const plain_variants[] = {"scalar", "shared16", "shared32", "shared64", "shared128"};
const int plain_lanes[] = {0, 1, 2, 4, 8};

void plain_row(const Shape &s, const Settings &settings, Sink &sink) {
  const auto t0 = std::chrono::steady_clock::now();
  const bool flat = s.family.ends_with("2d");
  Operands x;
  std::vector<Candidate> candidates;
  std::vector<size_t> column; // column[c] is the variant candidates[c] runs
  std::string schedule, reason;
  {
    MachineLock lock(false);
    x = operands(flat ? std::vector<int>{s.m, s.k} : std::vector<int>{s.b, s.m, s.k},
                 flat ? std::vector<int>{s.k, s.n} : std::vector<int>{s.b, s.k, s.n});
    GenerateOptions options{genType::CUDA};
    options.schedule = ScheduleMode::Default;
    GeneratedKernel g = generate(matmul(x.a, x.b), options);
    if (g.plan.stages.size() != 1) throw std::runtime_error("Default plan of " + name(s) + " is not one stage");
    schedule = schedule_text(matmul_stage(g.plan).schedule);
    reason = matmul_stage(g.plan).reason;
    if (settings.plans) {
      std::cout << "plain," << s.b << ',' << s.m << ',' << s.k << ',' << s.n << ",\"" << schedule << "\"\n";
      return;
    }
    for (size_t v = 0; v < std::size(plain_variants); ++v) try {
        candidates.push_back({plain_variants[v], CudaJitKernel::compile(forced(g, plain_lanes[v]))});
        column.push_back(v);
      } catch (const std::invalid_argument &) {
        if (v == 0) throw;
      }
  }
  const double compile_s = seconds_since(t0);
  const Timed t = time_row(candidates, x, size_t(s.b) * s.m * s.n, s, settings);
  double ms[std::size(plain_variants)];
  std::fill(std::begin(ms), std::end(ms), std::numeric_limits<double>::quiet_NaN());
  for (size_t c = 0; c < candidates.size(); ++c) ms[column[c]] = t.ms[c];
  std::ostream &csv = sink.out();
  csv << s.family << ',' << s.b << ',' << s.m << ',' << s.k << ',' << s.n << ',' << t.reps << std::fixed
      << std::setprecision(5);
  for (double v : ms) csv << ',' << v;
  csv << ",\"" << schedule << "\",\"" << reason << "\"," << std::setprecision(2) << t.other_cpus << '\n';
  csv.flush();
  std::cout << name(s) << std::setprecision(4);
  for (size_t v = 0; v < std::size(plain_variants); ++v) std::cout << ' ' << plain_variants[v] << ' ' << ms[v];
  std::cout << std::setprecision(1) << " compile " << compile_s << " s time " << seconds_since(t0) - compile_s
            << " s" << std::endl;
}

void transposed_row(const Shape &s, const Settings &settings, Sink &sink) {
  const auto t0 = std::chrono::steady_clock::now();
  const bool right = s.view == View::Right;
  const int lanes = recipe_lanes(s.m, s.n);
  Operands x;
  std::vector<Candidate> candidates;
  std::string stages, reasons;
  bool in_place = false, copied = false;
  {
    MachineLock lock(false);
    // The transposed operand is stored as its transpose.
    x = operands(right ? std::vector<int>{s.m, s.k} : std::vector<int>{s.k, s.m},
                 right ? std::vector<int>{s.n, s.k} : std::vector<int>{s.k, s.n});
    const auto product = right ? matmul(x.a, transpose(x.b)) : matmul(transpose(x.a), x.b);
    GenerateOptions options{genType::CUDA};
    options.schedule = ScheduleMode::Baseline;
    GeneratedKernel copy = generate(product, options);
    if (copy.plan.stages.size() != 2 || !matmul_stage(copy.plan).schedule.transforms.empty())
      throw std::runtime_error("Baseline plan of " + name(s) + " is not a copy and a scalar matmul:\n" +
                               pretty_print_plan(copy.plan));
    options.schedule = ScheduleMode::Default;
    GeneratedKernel fused = generate(product, options);
    for (const auto &stage : fused.plan.stages) {
      stages += (stages.empty() ? "" : "; ") + schedule_text(stage.schedule);
      reasons += (reasons.empty() ? "" : "; ") + stage.reason;
    }
    const bool tiled = block_local(matmul_stage(fused.plan).schedule);
    in_place = fused.plan.stages.size() == 1 && tiled;
    copied = !right && fused.plan.stages.size() == 2 && tiled;
    candidates.push_back({"copy_scalar", CudaJitKernel::compile(copy)});
    candidates.push_back({"copy_tile", CudaJitKernel::compile(forced(copy, lanes))});
    if (s.m >= 32 && s.n >= 32) candidates.push_back({"copy_wide", CudaJitKernel::compile(forced(copy, 2))});
    if (in_place) candidates.push_back({"inplace_tile", CudaJitKernel::compile(std::move(fused))});
    if (copied) {
      candidates.push_back({"inplace_tile", CudaJitKernel::compile(view_in_place(fused))});
      candidates.push_back({"default", CudaJitKernel::compile(std::move(fused))});
    }
  }
  if (!in_place && !copied) std::cerr << "Default does not tile " << name(s) << " in place: " << stages << '\n';
  const double compile_s = seconds_since(t0);
  const Timed t = time_row(candidates, x, size_t(s.m) * s.n, s, settings);
  const char *const columns[] = {"copy_scalar", "copy_tile", "copy_wide", "inplace_tile", "default"};
  std::ostream &csv = sink.out();
  csv << (right ? "right" : "left") << ',' << s.m << ',' << s.k << ',' << s.n << ',' << t.reps << std::fixed
      << std::setprecision(5);
  std::cout << name(s) << std::setprecision(4);
  for (const char *column : columns) {
    double ms = std::numeric_limits<double>::quiet_NaN();
    for (size_t c = 0; c < candidates.size(); ++c)
      if (std::string(candidates[c].name) == column) ms = t.ms[c];
    csv << ',' << ms;
    std::cout << ' ' << column << ' ' << ms;
  }
  csv << ",shared" << 16 * lanes << ",\"" << stages << "\",\"" << reasons << "\"," << std::setprecision(2)
      << t.other_cpus << '\n';
  csv.flush();
  std::cout << std::setprecision(1) << " compile " << compile_s << " s time " << seconds_since(t0) - compile_s
            << " s" << std::endl;
}

// The Baseline plan g with the copies of the views on the given sides
// dropped, so its matmul reads those views in place, and its matmul on
// schedule(stage) (lanes 0: scalar).
GeneratedKernel without_copies(const GeneratedKernel &g, bool left, bool right, int lanes) {
  KernelPlan plan = g.plan;
  for (;;) {
    const StagePlan &mm = plan.stages.back();
    size_t copy_stage = plan.stages.size();
    for (size_t i = 0; i + 1 < plan.stages.size(); ++i) {
      const auto &v = plan.stages[i].value;
      if (v->op == Op::PERMUTE && ((left && v == mm.compute->src[0]) || (right && v == mm.compute->src[1])))
        copy_stage = i;
    }
    if (copy_stage == plan.stages.size()) break;
    const StagePlan copied = plan.stages[copy_stage];
    const size_t copy = copied.destination_buffer;
    size_t source = plan.buffer_specs.size();
    // A head view permutes a reshape of its input.
    for (IOpPtr node = copied.value->src[0]; node && source == plan.buffer_specs.size();
         node = node->op == Op::RESHAPE || node->op == Op::PERMUTE ? node->src[0] : nullptr)
      for (size_t b = 0; b < plan.buffer_specs.size(); ++b)
        if (plan.buffer_specs[b].source == node) source = b;
    if (source == plan.buffer_specs.size()) throw std::runtime_error("the view's source is not an input");
    plan.stages.erase(plan.stages.begin() + std::ptrdiff_t(copy_stage));
    for (auto &stage : plan.stages) {
      stage.destination_buffer -= stage.destination_buffer > copy;
      for (auto &r : stage.read_buffers) r = r == copy ? source - (source > copy) : r - (r > copy);
      std::sort(stage.read_buffers.begin(), stage.read_buffers.end());
      stage.read_buffers.erase(std::unique(stage.read_buffers.begin(), stage.read_buffers.end()),
                               stage.read_buffers.end());
    }
    plan.buffer_specs.erase(plan.buffer_specs.begin() + std::ptrdiff_t(copy));
  }
  auto &mm = plan.stages.back();
  if (mm.compute->op != Op::MATMUL) throw std::runtime_error("expected the matmul last");
  mm.schedule = lanes ? shared_tile(mm, lanes) : StageSchedule{};
  GenerateOptions options{genType::CUDA};
  options.kernel_name = g.kernel_name;
  return kernel_detail::render_plan(std::move(plan), options);
}

const char *const view_variants[] = {"copy_scalar", "copy16", "copy32", "copy64", "inplace16", "inplace32",
                                     "inplace64", "lcopy16", "lcopy32", "lcopy64", "default"};

void view_row(const Shape &s, const Settings &settings, Sink &sink) {
  const auto t0 = std::chrono::steady_clock::now();
  const bool left = s.view == View::Left || s.view == View::Both;
  const bool right = s.view == View::Right || s.view == View::Both;
  const bool flat = s.family.ends_with("2d");
  Operands x;
  std::vector<Candidate> candidates;
  std::string stages, reasons;
  {
    MachineLock lock(false);
    auto dims = [&](int rows, int columns) {
      return flat ? std::vector<int>{rows, columns} : std::vector<int>{s.b, rows, columns};
    };
    std::shared_ptr<Tensor> product;
    if (s.heads) {
      const bool qk = s.family == "qk";
      const int t = s.m, d = qk ? s.k : s.n;
      x = operands(qk ? std::vector<int>{t, s.b * d} : std::vector<int>{s.b, t, t}, {t, s.b * d});
      auto heads = [&](const std::shared_ptr<Tensor> &v) { return permute(reshape(v, {t, s.b, d}), {1, 0, 2}); };
      product = qk ? matmul(heads(x.a), transpose(heads(x.b))) : matmul(x.a, heads(x.b));
    } else {
      // A transposed operand is stored as its transpose.
      x = operands(left ? dims(s.k, s.m) : dims(s.m, s.k), right ? dims(s.n, s.k) : dims(s.k, s.n));
      product = matmul(left ? transpose(x.a) : x.a, right ? transpose(x.b) : x.b);
    }
    GenerateOptions options{genType::CUDA};
    options.schedule = ScheduleMode::Baseline;
    GeneratedKernel copy = generate(product, options);
    if (copy.plan.stages.size() != 1 + size_t(left) + size_t(right) ||
        !matmul_stage(copy.plan).schedule.transforms.empty())
      throw std::runtime_error("Baseline plan of " + name(s) + " is not its copies and a scalar matmul:\n" +
                               pretty_print_plan(copy.plan));
    options.schedule = ScheduleMode::Default;
    GeneratedKernel fused = generate(product, options);
    for (const auto &stage : fused.plan.stages) {
      stages += (stages.empty() ? "" : "; ") + schedule_text(stage.schedule);
      reasons += (reasons.empty() ? "" : "; ") + stage.reason;
    }
    if (settings.plans) {
      std::cout << (s.heads ? s.family : s.view == View::Left ? "left" : s.view == View::Right ? "right" : "both")
                << ',' << s.b << ',' << s.m << ',' << s.k << ',' << s.n << ",\"" << stages << "\"\n";
      return;
    }
    auto add = [&](const char *variant, auto make) {
      try {
        candidates.push_back({variant, CudaJitKernel::compile(make())});
      } catch (const std::invalid_argument &) {
      }
    };
    candidates.push_back({"copy_scalar", CudaJitKernel::compile(copy)});
    const int lanes[] = {1, 2, 4};
    for (int i = 0; i < 3; ++i) {
      add(view_variants[1 + i], [&] { return without_copies(copy, false, false, lanes[i]); });
      add(view_variants[4 + i], [&] { return without_copies(copy, left, right, lanes[i]); });
      if (left && right) add(view_variants[7 + i], [&] { return without_copies(copy, false, true, lanes[i]); });
    }
    candidates.push_back({"default", CudaJitKernel::compile(std::move(fused))});
  }
  const double compile_s = seconds_since(t0);
  const Timed t = time_row(candidates, x, size_t(s.b) * s.m * s.n, s, settings);
  std::ostream &csv = sink.out();
  csv << (s.heads ? s.family : s.view == View::Left ? "left" : s.view == View::Right ? "right" : "both") << ','
      << s.b << ',' << s.m
      << ',' << s.k << ',' << s.n << ',' << t.reps << std::fixed << std::setprecision(5);
  std::cout << name(s) << std::setprecision(4);
  for (const char *column : view_variants) {
    double ms = std::numeric_limits<double>::quiet_NaN();
    for (size_t c = 0; c < candidates.size(); ++c)
      if (std::string(candidates[c].name) == column) ms = t.ms[c];
    csv << ',' << ms;
    std::cout << ' ' << column << ' ' << ms;
  }
  csv << ",\"" << stages << "\",\"" << reasons << "\"," << std::setprecision(2) << t.other_cpus << '\n';
  csv.flush();
  std::cout << std::setprecision(1) << " compile " << compile_s << " s time " << seconds_since(t0) - compile_s
            << " s" << std::endl;
}

// One view row with a good variant, one bound to the wrong input set and one
// whose output is doubled: the good one must match on every checked call and
// the other two must mismatch on every one.
int run_self_test(const Settings &settings) {
  self_test = true;
  const Shape s{"left-2d", 1, 64, 256, 96, View::Left, true};
  MachineLock lock(false);
  Operands x = operands({s.k, s.m}, {s.k, s.n});
  GenerateOptions options{genType::CUDA};
  options.schedule = ScheduleMode::Baseline;
  GeneratedKernel copy = generate(matmul(transpose(x.a), x.b), options);
  std::vector<Candidate> candidates;
  candidates.push_back({"good", CudaJitKernel::compile(without_copies(copy, true, false, 1))});
  candidates.push_back({"wrong_set", CudaJitKernel::compile(without_copies(copy, true, false, 1)), true, false});
  candidates.push_back({"doubled", CudaJitKernel::compile(copy), false, true});
  time_row(candidates, x, size_t(s.m) * s.n, s, settings);
  // Each candidate is checked once per sample, warm-up and single run
  // included.
  const size_t calls = size_t(settings.samples) + 2;
  bool ok = self_test_counts.size() == candidates.size();
  for (const auto &[candidate, counts] : self_test_counts) {
    const size_t expected = candidate == "good" ? 0 : calls;
    std::cout << "self-test " << candidate << ": " << counts.second << " of " << counts.first
              << " calls mismatched, expected " << expected << " of " << calls << '\n';
    ok = ok && counts.first == calls && counts.second == expected;
  }
  std::cout << "self-test: " << (ok ? "passed" : "FAILED") << '\n';
  return ok ? 0 : 1;
}
} // namespace

int main(int argc, char **argv) {
  std::string set = "all", out;
  bool list = false, test = false;
  int part = 1, parts = 1;
  std::vector<std::tuple<int, int, int>> only; // --only M,K,N: keep those rows
  Settings settings;
  for (int i = 1; i < argc; ++i) {
    const std::string o = argv[i];
    if (o == "--list") { list = true; continue; }
    if (o == "--self-test") { test = true; continue; }
    if (o == "--plans") { settings.plans = true; continue; }
    if (i + 1 == argc) { std::cerr << o << " needs a value\n"; return 2; }
    const std::string value = argv[++i];
    if (o == "--set") set = value;
    else if (o == "--samples") settings.samples = std::stoi(value);
    else if (o == "--target-ms") settings.target_ms = std::stod(value);
    else if (o == "--out") out = value;
    else if (o == "--only") {
      int m = 0, k = 0, n = 0;
      if (std::sscanf(value.c_str(), "%d,%d,%d", &m, &k, &n) != 3) { std::cerr << "--only takes M,K,N\n"; return 2; }
      only.emplace_back(m, k, n);
    }
    else if (o == "--part") {
      const auto slash = value.find('/');
      if (slash == std::string::npos) { std::cerr << "--part takes P/N\n"; return 2; }
      part = std::stoi(value.substr(0, slash)), parts = std::stoi(value.substr(slash + 1));
      if (parts < 1 || part < 1 || part > parts) { std::cerr << "--part takes P/N with 1 <= P <= N\n"; return 2; }
    }
    else { std::cerr << "unknown option " << o << '\n'; return 2; }
  }
  auto rows = shapes(set);
  for (size_t i = rows.size(); i-- > 0;)
    if (int(i % size_t(parts)) != part - 1) rows.erase(rows.begin() + std::ptrdiff_t(i));
  if (!only.empty())
    std::erase_if(rows, [&](const Shape &s) {
      return std::find(only.begin(), only.end(), std::tuple{s.m, s.k, s.n}) == only.end();
    });
  if (list) {
    size_t transposed = 0, views = 0;
    for (const auto &s : rows) {
      std::cout << name(s) << '\n';
      views += s.views;
      transposed += !s.views && s.view != View::None;
    }
    std::cout << rows.size() - transposed - views << " plain, " << transposed << " transposed, " << views
              << " views\n";
    return 0;
  }
  if (settings.plans) {
    std::cout << "view,b,m,k,n,default_schedule\n";
    Sink unused{"/dev/null", ""};
    for (const auto &s : rows)
      if (s.views) view_row(s, settings, unused);
      else if (s.view == View::None) plain_row(s, settings, unused);
    return 0;
  }
  if (!CudaJitKernel::availability(0).available) { std::cerr << "no CUDA\n"; return 77; }
  cuda_detail::test::poison_device_memory(true);
  if (test) return run_self_test(settings);
  if (out.empty()) { std::cerr << "--out is required\n"; return 2; }
  Sink plain{out + "-plain.csv",
             "family,b,m,k,n,reps,scalar_ms,shared16_ms,shared32_ms,shared64_ms,shared128_ms,"
             "default_schedule,default_reason,other_cpus"};
  Sink transposed{out + "-transposed.csv",
                  "view,m,k,n,reps,copy_scalar_ms,copy_tile_ms,copy_wide_ms,inplace_tile_ms,default_ms,copy_tile,default_schedule,"
                  "default_reason,other_cpus"};
  Sink views{out + "-views.csv", std::string("view,b,m,k,n,reps") + [] {
                std::string columns;
                for (const char *v : view_variants) columns += std::string(",") + v + "_ms";
                return columns;
              }() + ",default_schedule,default_reason,other_cpus"};
  for (const auto &s : rows) {
    if (s.views) view_row(s, settings, views);
    else if (s.view == View::None) plain_row(s, settings, plain);
    else transposed_row(s, settings, transposed);
  }
  return 0;
}
