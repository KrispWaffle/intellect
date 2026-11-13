#include "render/codegen.hpp"
#include <algorithm>
#include <climits>
#include <optional>
#include <stdexcept>
#include <unordered_set>

[[noreturn]] static void fail(const std::string &msg) {
  throw std::runtime_error("codegen: " + msg);
}

static std::string where(const IOp &u) {
  return op_to_str(u.op) + " %" + std::to_string(u.id);
}

static bool is_ascii_alpha(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

void validate_kernel_name(const std::string &name) {
  static const std::unordered_set<std::string> keywords = {
      "auto", "break", "case", "char", "const", "continue", "default", "do",
      "double", "else", "enum", "extern", "float", "for", "goto", "if",
      "inline", "int", "long", "register", "restrict", "return", "short",
      "signed", "sizeof", "static", "struct", "switch", "typedef", "union",
      "unsigned", "void", "volatile", "while", "alignas", "alignof", "bool",
      "constexpr", "false", "nullptr", "static_assert", "thread_local",
      "true", "typeof", "typeof_unqual"};
  if (name.empty())
    fail("kernel name must not be empty");
  if (!is_ascii_alpha(name[0]) && name[0] != '_')
    fail("kernel name '" + name +
         "' must start with an ASCII letter or underscore");
  for (char c : name) {
    if (!is_ascii_alpha(c) && !(c >= '0' && c <= '9') && c != '_')
      fail("kernel name '" + name +
           "' may only contain ASCII letters, digits and underscores");
  }
  if (name[0] == '_' && name.size() > 1 &&
      (name[1] == '_' || (name[1] >= 'A' && name[1] <= 'Z')))
    fail("kernel name '" + name + "' is reserved for the C implementation");
  if (keywords.count(name))
    fail("kernel name '" + name + "' is a C keyword");
  if (name == "expf" || name == "logf" || name == "sqrtf" || name == "fabsf" ||
      name == "tanhf" || name == "erff" || name == "powf" || name == "sinf" ||
      name == "cosf" || name == "sincosf")
    fail("kernel name '" + name + "' collides with a C math function");
  if (name == "main")
    fail("kernel name 'main' collides with the program entry point, which "
         "must return int");
}

static bool is_float_value(const IOp &u) {
  switch (u.op) {
  case Op::CONST:
    return u.dtype == Dtype::FLOAT;
  case Op::LOAD:
  case Op::ADD:
  case Op::SUB:
  case Op::MUL:
  case Op::DIV:
  case Op::MINIMUM:
  case Op::MAXIMUM:
  case Op::CMPLT:
  case Op::CMPEQ:
  case Op::WHERE:
  case Op::EXP:
  case Op::LOG:
  case Op::SQRT:
  case Op::ABS:
  case Op::TANH:
  case Op::ERF:
  case Op::POW:
  case Op::SIN:
  case Op::COS:
  case Op::RAND:
  case Op::READ_ACC:
  case Op::ITOF:
    return true;
  default:
    return false;
  }
}

static bool is_int_value(const IOp &u) {
  switch (u.op) {
  case Op::CONST:
    return u.dtype == Dtype::INT;
  case Op::LOOP:
  case Op::IADD:
  case Op::IMUL:
  case Op::IDIV:
  case Op::IREM:
  case Op::INDEX:
    return true;
  default:
    return false;
  }
}

static void expect_dtype(const IOp &u, Dtype dt) {
  if (u.dtype != dt)
    fail(where(u) + " must have dtype " + dtype_to_str(dt) + ", has " +
         dtype_to_str(u.dtype));
}

static void expect_arity(const IOp &u, size_t n) {
  if (u.src.size() != n)
    fail(where(u) + " needs " + std::to_string(n) + " operands, has " +
         std::to_string(u.src.size()));
}

static void expect_float(const IOp &u, const IOp &s) {
  if (!is_float_value(s))
    fail(where(u) + " operand must be a float value, got " + where(s));
}

// index as the coefficient of each of loops, then of each of atoms, then a
// constant, when it only adds loop indices and atoms and multiplies them by
// constants; nullopt otherwise.
static std::optional<std::vector<long long>> affine(const IOp &index,
                                                    const std::vector<const IOp *> &loops,
                                                    const std::vector<const IOp *> &atoms = {}) {
  std::vector<long long> form(loops.size() + atoms.size() + 1, 0);
  if (auto k = std::find(atoms.begin(), atoms.end(), &index); k != atoms.end()) {
    form[loops.size() + static_cast<size_t>(k - atoms.begin())] = 1;
    return form;
  }
  if (index.op == Op::CONST && index.dtype == Dtype::INT) {
    form.back() = std::get<int>(index.arg);
    return form;
  }
  if (index.op == Op::LOOP) {
    auto k = std::find(loops.begin(), loops.end(), &index);
    if (k == loops.end())
      return std::nullopt;
    form[static_cast<size_t>(k - loops.begin())] = 1;
    return form;
  }
  if ((index.op != Op::IADD && index.op != Op::IMUL) || index.src.size() != 2)
    return std::nullopt;
  auto a = affine(*index.src[0], loops, atoms), b = affine(*index.src[1], loops, atoms);
  if (!a || !b)
    return std::nullopt;
  if (index.op == Op::IADD) {
    for (size_t k = 0; k < form.size(); k++)
      form[k] = (*a)[k] + (*b)[k];
    return form;
  }
  auto constant = [](const std::vector<long long> &f) {
    return std::all_of(f.begin(), f.end() - 1, [](long long c) { return c == 0; });
  };
  if (!constant(*a) && !constant(*b))
    return std::nullopt;
  const long long factor = constant(*a) ? a->back() : b->back();
  const auto &scaled = constant(*a) ? *b : *a;
  for (size_t k = 0; k < form.size(); k++)
    form[k] = scaled[k] * factor;
  return form;
}

// Whether digits, each a coefficient and how many values it takes, are those
// of one mixed radix: sorted by coefficient, each coefficient is the product
// of the extents below it. Returns that product for all of them, nullopt if
// they are no mixed radix or the product passes limit.
static std::optional<long long> mixed_radix(std::vector<std::pair<long long, long long>> digits,
                                            long long limit) {
  std::sort(digits.begin(), digits.end());
  long long radix = 1;
  for (const auto &[coefficient, extent] : digits) {
    if (coefficient != radix || (radix && extent > limit / radix))
      return std::nullopt;
    radix *= extent;
  }
  return radix;
}

// How many elements the STOREs `stores`, all inside loops, write, when they
// write each element of a run from base on exactly once and the run has at
// most limit elements; nullopt otherwise. Every index is base plus a sum of
// digits of one mixed radix: each loop's index times its coefficient, and the
// lane's digits, where W lanes a stride S apart are a digit of W values with
// coefficient S and may again be groups of lanes further apart: lane g * W + l
// of V such groups a stride T apart adds g * T. Sorted by coefficient, each
// coefficient must be the product of the extents below it. Loops in row-major
// order with one STORE write base plus the row-major position; a GPU block's
// stage orders its loops by block and thread instead.
//
// A masked STORE names INDEXes after its value. Each selects a padded digit:
// INDEX(d, 0) with bound R is d where d < R and 0 elsewhere, and the STORE
// runs only where every d < R. Such a d must itself be the digits of a mixed
// radix over loops and lanes that no other digit and no term of the index
// reads, so over its loops and lanes it takes each value below some P >= R
// once, and the STOREs that run take each value below R once. The index reads
// those loops and lanes only through the INDEX, which then is a digit of R
// values: with the unpadded loops and lanes, the INDEXes must make the mixed
// radix of the run.
static std::optional<size_t> lane_positions(const std::vector<const IOp *> &stores,
                                            const std::vector<const IOp *> &loops, size_t limit,
                                            size_t base = 0) {
  const size_t lanes = stores.size();
  if (lanes == 0 || limit > static_cast<size_t>(LLONG_MAX))
    return std::nullopt;
  const size_t masks = stores[0]->src.size() - 3, nloops = loops.size();
  // Per lane: the index over loops and its own INDEXes, and each padded digit
  // over loops.
  std::vector<std::vector<long long>> forms;
  std::vector<std::vector<std::vector<long long>>> digit_forms(lanes);
  for (size_t l = 0; l < lanes; l++) {
    const IOp &store = *stores[l];
    if (store.src.size() != masks + 3)
      return std::nullopt;
    std::vector<const IOp *> selects;
    for (size_t j = 0; j < masks; j++) {
      const IOp *select = store.src[3 + j].get();
      if (std::find(selects.begin(), selects.end(), select) != selects.end() ||
          std::get<int>(select->arg) != std::get<int>(stores[0]->src[3 + j]->arg))
        return std::nullopt;
      selects.push_back(select);
      auto digit = affine(*select->src[0], loops);
      if (!digit)
        return std::nullopt;
      digit_forms[l].push_back(std::move(*digit));
    }
    auto form = affine(*store.src[1], loops, selects);
    if (!form)
      return std::nullopt;
    form->back() -= static_cast<long long>(base);
    forms.push_back(std::move(*form));
  }
  // What a lane adds to the index and to each padded digit.
  auto offsets = [&](size_t l) {
    std::vector<long long> at{forms[l].back()};
    for (const auto &digit : digit_forms[l])
      at.push_back(digit.back());
    return at;
  };
  // The lane digits, innermost first: how many lanes, and how far apart in
  // the index (entry 0) or in one padded digit (entry 1 + its number).
  struct LaneDigit {
    size_t owner;
    long long stride;
    size_t count;
  };
  std::vector<LaneDigit> lane_digits;
  for (size_t block = 1; block < lanes;) {
    const std::vector<long long> stride = offsets(block);
    size_t count = 1;
    auto steps = [&](size_t n) {
      const std::vector<long long> at = offsets(block * n);
      for (size_t c = 0; c < at.size(); c++)
        if (at[c] != static_cast<long long>(n) * stride[c])
          return false;
      return true;
    };
    while (block * count < lanes && steps(count))
      count++;
    const size_t owner =
        static_cast<size_t>(std::find_if(stride.begin(), stride.end(), [](long long s) { return s != 0; }) -
                            stride.begin());
    if (owner == stride.size() || stride[owner] <= 0 ||
        std::count(stride.begin(), stride.end(), 0) != static_cast<long long>(stride.size()) - 1 ||
        count < 2 || lanes % (block * count))
      return std::nullopt;
    lane_digits.push_back({owner, stride[owner], count});
    block *= count;
  }
  for (size_t l = 0; l < lanes; l++) {
    std::vector<long long> expected(masks + 1, 0);
    size_t rest = l;
    for (const LaneDigit &d : lane_digits) {
      expected[d.owner] += static_cast<long long>(rest % d.count) * d.stride;
      rest /= d.count;
    }
    if (offsets(l) != expected || !std::equal(forms[l].begin(), forms[l].end() - 1, forms[0].begin()))
      return std::nullopt;
    for (size_t j = 0; j < masks; j++)
      if (!std::equal(digit_forms[l][j].begin(), digit_forms[l][j].end() - 1, digit_forms[0][j].begin()))
        return std::nullopt;
  }
  // The digits of the run (entry 0) and of each padded digit.
  std::vector<std::vector<std::pair<long long, long long>>> digits(masks + 1);
  // What a unit of each padded digit adds to the index.
  std::vector<long long> unit{1};
  for (size_t j = 0; j < masks; j++) {
    unit.push_back(forms[0][nloops + j]);
    // An INDEX of one value is 0 whatever its coefficient.
    if (std::get<int>(stores[0]->src[3 + j]->arg) != 1 && unit.back() <= 0)
      return std::nullopt;
  }
  // Lanes count their inner digit fastest, so each digit lies further apart.
  long long last = 0;
  for (const LaneDigit &d : lane_digits) {
    digits[d.owner].push_back({d.stride, static_cast<long long>(d.count)});
    if (d.owner && std::get<int>(stores[0]->src[2 + d.owner]->arg) == 1)
      continue;
    const long long apart = d.stride * unit[d.owner];
    if (apart <= last)
      return std::nullopt;
    last = apart;
  }
  for (size_t k = 0; k < nloops; k++) {
    const int bound = std::get<int>(loops[k]->src[0]->arg);
    // A loop of one trip is always 0, whatever its coefficient.
    if (bound == 1)
      continue;
    size_t owner = 0;
    for (size_t j = 0; j < masks; j++)
      if (digit_forms[0][j][k] != 0) {
        // One padded digit reads the loop, and the index only through it.
        if (owner || forms[0][k] != 0)
          return std::nullopt;
        owner = j + 1;
      }
    digits[owner].push_back({owner ? digit_forms[0][owner - 1][k] : forms[0][k], bound});
  }
  for (size_t j = 0; j < masks; j++) {
    const long long real = std::get<int>(stores[0]->src[3 + j]->arg);
    const auto padded = mixed_radix(digits[j + 1], INT_MAX);
    if (!padded || real > *padded)
      return std::nullopt;
    if (real != 1)
      digits[0].push_back({unit[j + 1], real});
  }
  const auto written = mixed_radix(digits[0], static_cast<long long>(limit));
  if (!written)
    return std::nullopt;
  return static_cast<size_t>(*written);
}

// Whether each iteration of loops' outermost LOOP stores a slice of its own:
// index, the one STORE of a nest that writes count elements, moves by
// count / bound elements per outer iteration, so lane_positions makes the
// outer index the highest digit and iteration o writes exactly
// [o * count / bound, (o + 1) * count / bound).
static bool outer_slices(const IOp &index, const std::vector<const IOp *> &loops, size_t count) {
  const auto form = affine(index, loops);
  if (!form || loops.empty())
    return false;
  // One iteration's slice is the whole buffer, whatever its coefficient.
  const long long bound = std::get<int>(loops[0]->src[0]->arg);
  return bound == 1 || (bound > 0 && (*form)[0] * bound == static_cast<long long>(count));
}

// An index as a program over the LOOPs it reads: its distinct instructions in
// dependency order, so that one used twice is evaluated once.
struct IndexProgram {
  std::vector<const IOp *> nodes, loops;
  std::unordered_map<const IOp *, size_t> slot;
  // False when the index is more than CONSTs and LOOP indices under IADD,
  // IMUL, IDIV and IREM, or has more than limit instructions. Walks with a
  // stack of its own: an index may be a chain as long as the kernel.
  bool add(const IOp &index, size_t limit) {
    // An instruction and how many of its operands are placed.
    std::vector<std::pair<const IOp *, size_t>> pending{{&index, 0}};
    while (!pending.empty()) {
      const IOp &u = *pending.back().first;
      if (slot.count(&u)) {
        pending.pop_back();
        continue;
      }
      const bool binary = u.op == Op::IADD || u.op == Op::IMUL || u.op == Op::IDIV || u.op == Op::IREM;
      if (binary ? u.src.size() != 2 : u.op != Op::LOOP && (u.op != Op::CONST || u.dtype != Dtype::INT))
        return false;
      if (binary && pending.back().second < 2) {
        const IOp *operand = u.src[pending.back().second++].get();
        if (!slot.count(operand))
          pending.push_back({operand, 0});
        if (pending.size() > limit)
          return false;
        continue;
      }
      if (u.op == Op::LOOP)
        loops.push_back(&u);
      slot[&u] = nodes.size();
      nodes.push_back(&u);
      pending.pop_back();
      if (nodes.size() > limit)
        return false;
    }
    return true;
  }
  // The index's value where each LOOP it reads has the value in `at`. Index
  // arithmetic is on nonnegative values; unsigned, so that an index no real
  // iteration computes wraps instead of overflowing.
  long long run(const std::unordered_map<const IOp *, long long> &at,
                std::vector<unsigned long long> &values) const {
    values.resize(nodes.size());
    for (size_t k = 0; k < nodes.size(); k++) {
      const IOp &u = *nodes[k];
      if (u.op == Op::CONST) {
        values[k] = static_cast<unsigned long long>(std::get<int>(u.arg));
      } else if (u.op == Op::LOOP) {
        values[k] = static_cast<unsigned long long>(at.at(&u));
      } else {
        const unsigned long long x = values[slot.at(u.src[0].get())], y = values[slot.at(u.src[1].get())];
        values[k] = u.op == Op::IADD   ? x + y
                    : u.op == Op::IMUL ? x * y
                    : !y               ? 0
                    : u.op == Op::IDIV ? x / y
                                       : x % y;
      }
    }
    return static_cast<long long>(values.back());
  }
};

namespace {
// Every value an INT op can take while its loops run; lo > hi means the code
// is unreachable (inside a zero-trip loop).
struct Range {
  long long lo, hi;
  bool empty() const { return lo > hi; }
};

const char *role_name(BufferRole role) {
  switch (role) {
  case BufferRole::Input:
    return "input";
  case BufferRole::Scratch:
    return "scratch";
  default:
    return "output";
  }
}

class Verifier {
public:
  Verifier(const Linearizer &lin) : lin(lin) {}
  KernelInfo run();

private:
  const Linearizer &lin;
  KernelInfo info;
  bool legacy = false;
  bool globals_done = false;
  // Innermost LOOP whose body may use each op; a LOOP's index is visible only
  // in its own body, so a LOOP maps to itself.
  std::unordered_map<const IOp *, const IOp *> scope;
  std::unordered_map<const IOp *, Range> ranges;
  std::vector<const IOp *> loops;
  std::unordered_set<const IOp *> open;
  int stage_dest = -1;
  std::vector<const IOp *> stage_nest, stage_stores; // the LOOPs of its STOREs, and those
  // Set once the stage's STORE nest has closed back to its outermost LOOP:
  // this iteration has written its slice of the destination, which later
  // accesses in the iteration may read and rewrite (a CPU scatter).
  bool slice_written = false;
  size_t stages = 0;
  // Elements of each buffer that finished top-level LOOPs wrote: a stage
  // writes its destination from 0 on, in one LOOP or in two (its nest, then
  // its tail). pending is the destination a LOOP left unfinished, or -1.
  std::vector<size_t> covered;
  int pending = -1;
  std::vector<bool> complete;

  void finish_globals();
  void check_operands(const IOp &u);
  void check_int_op(const IOp &u);
  void check_loop(const IOp &u);
  void check_endloop(const IOp &u);
  void check_access(const IOp &u);
  std::optional<std::pair<long long, Range>> split_outer(const IOp &index) const;
  void check_in_slice(const IOp &u, int buffer);
  int buffer_of(const IOp &u);
  std::string describe(int buffer) const {
    return "buffer " + std::to_string(buffer) + " (" +
           role_name(info.roles[buffer]) + ")";
  }
};
} // namespace

void Verifier::finish_globals() {
  if (globals_done)
    return;
  globals_done = true;
  size_t n = info.num_globals;
  if (n == 0)
    fail("kernel has no DEFINE_GLOBAL for its output buffer");
  legacy = lin.buffer_specs.empty();
  info.roles.assign(n, BufferRole::Input);
  info.roles.back() = BufferRole::Output;
  info.capacity.assign(n, 0); // legacy capacities come from the loop
  covered.assign(n, 0);
  complete.assign(n, false);
  if (legacy)
    return;
  if (lin.buffer_specs.size() != n)
    fail("buffer_specs describes " + std::to_string(lin.buffer_specs.size()) +
         " buffers but the kernel defines " + std::to_string(n));
  for (size_t i = 0; i < n; i++) {
    const BufferDescriptor &d = lin.buffer_specs[i];
    BufferRole prev = i ? info.roles[i - 1] : BufferRole::Input;
    bool last = i + 1 == n;
    switch (d.role) {
    case BufferRole::Input:
    case BufferRole::Scratch:
      if (last)
        fail("buffer_specs must end with the output buffer, buffer " +
             std::to_string(i) + " is " + role_name(d.role));
      if (d.role == BufferRole::Input && prev != BufferRole::Input)
        fail("buffer_specs lists input buffer " + std::to_string(i) +
             " after a scratch buffer; order is inputs, scratch, output");
      break;
    case BufferRole::Output:
      if (!last)
        fail("buffer_specs has output buffer " + std::to_string(i) +
             " before the last position");
      break;
    default:
      fail("buffer_specs entry " + std::to_string(i) + " has unknown role " +
           std::to_string(static_cast<int>(d.role)));
    }
    info.roles[i] = d.role;
    try {
      info.capacity[i] = static_cast<size_t>(checked_numel(d.shape));
    } catch (const std::exception &e) {
      fail("buffer_specs entry " + std::to_string(i) + " has bad shape " +
           shape_to_str(d.shape) + ": " + e.what());
    }
  }
}

void Verifier::check_operands(const IOp &u) {
  for (size_t k = 0; k < u.src.size(); k++) {
    const IOp *s = u.src[k].get();
    if (!s)
      fail(where(u) + " operand " + std::to_string(k) + " is null");
    auto it = scope.find(s);
    if (it == scope.end())
      fail(where(u) + " uses %" + std::to_string(s->id) +
           " before it is defined in this program");
    if (it->second && !open.count(it->second))
      fail(where(u) + " uses %" + std::to_string(s->id) +
           " outside the loop that defines it");
  }
}

void Verifier::check_int_op(const IOp &u) {
  expect_dtype(u, Dtype::INT);
  expect_arity(u, 2);
  for (auto &s : u.src)
    if (!is_int_value(*s))
      fail(where(u) + " operand must be an int value, got " + where(*s));
  Range a = ranges.at(u.src[0].get()), b = ranges.at(u.src[1].get());
  if (a.empty() || b.empty()) {
    ranges[&u] = {1, 0};
    return;
  }
  if (a.lo < 0 || b.lo < 0)
    fail(where(u) + " operand can be negative; index arithmetic is on "
         "nonnegative values");
  Range r{};
  switch (u.op) {
  case Op::IADD:
    r = {a.lo + b.lo, a.hi + b.hi};
    break;
  case Op::IMUL:
    r = {a.lo * b.lo, a.hi * b.hi};
    break;
  case Op::INDEX:
    r = {0, std::get<int>(u.arg) - 1};
    break;
  default:
    if (b.lo < 1)
      fail(where(u) + " divisor %" + std::to_string(u.src[1]->id) +
           " can be zero");
    if (u.op == Op::IDIV)
      r = {a.lo / b.hi, a.hi / b.lo};
    else if (a.hi < b.lo)
      r = a;
    else
      r = {0, std::min(a.hi, b.hi - 1)};
    break;
  }
  if (r.hi > INT_MAX)
    fail(where(u) + " can reach " + std::to_string(r.hi) +
         ", beyond the int index range");
  ranges[&u] = r;
}

void Verifier::check_loop(const IOp &u) {
  expect_dtype(u, Dtype::INT);
  expect_arity(u, 1);
  const IOp &bound = *u.src[0];
  if (bound.op != Op::CONST || bound.dtype != Dtype::INT)
    fail(where(u) + " bound must be an int CONST");
  if (!std::holds_alternative<int>(u.arg))
    fail(where(u) + " has no int start value");
  int start = std::get<int>(u.arg), end = std::get<int>(bound.arg);
  if (end < 0)
    fail(where(u) + " has negative bound " + std::to_string(end));
  if (start < 0 || start > end)
    fail(where(u) + " start " + std::to_string(start) +
         " must lie in [0, " + std::to_string(end) + "]");
  if (legacy && (stages > 0 || !loops.empty()))
    fail(where(u) + ": IR without buffer_specs supports only a single "
         "non-nested loop");
  if (loops.empty()) {
    if (legacy) {
      if (start != 0)
        fail(where(u) + " must start at 0");
      info.capacity.assign(info.num_globals, static_cast<size_t>(end));
    }
    stages++;
    stage_dest = -1;
    stage_stores.clear();
    slice_written = false;
  }
  bool dead = false;
  for (const IOp *l : loops)
    dead = dead || ranges.at(l).empty();
  ranges[&u] = dead ? Range{1, 0} : Range{start, static_cast<long long>(end) - 1};
  scope[&u] = &u;
  loops.push_back(&u);
  open.insert(&u);
}

void Verifier::check_endloop(const IOp &u) {
  expect_dtype(u, Dtype::FLOAT);
  if (loops.empty())
    fail(where(u) + " has no matching LOOP");
  if (!(legacy && u.src.empty())) {
    expect_arity(u, 1);
    if (u.src[0].get() != loops.back())
      fail(where(u) + " names %" + std::to_string(u.src[0]->id) +
           " but the innermost open loop is %" +
           std::to_string(loops.back()->id));
  }
  if (loops.size() == 1) {
    if (stage_stores.empty())
      fail(where(*loops.back()) + " stage has no STORE");
    // What this LOOP writes: one element per STORE and iteration of its nest,
    // or fewer where its STOREs are masked.
    const size_t capacity = info.capacity[stage_dest], from = covered[stage_dest];
    const auto count = lane_positions(stage_stores, stage_nest, capacity - from, from);
    if (!count)
      fail(where(*loops.back()) + " stage's STOREs do not write each element of " +
           describe(stage_dest) + " once, at the lane positions of its loop nest");
    covered[stage_dest] = from + *count;
    complete[stage_dest] = from + *count == capacity;
    pending = complete[stage_dest] ? -1 : stage_dest;
  } else if (loops.size() == 2 && stage_nest.size() > 1 && loops.back() == stage_nest[1] &&
             stage_stores.size() == 1 && stage_stores[0]->src.size() == 3) {
    // check_in_slice divides the whole buffer into the outer LOOP's slices,
    // so the nest must write all of it, each outer iteration its own slice:
    // a nest that a tail completes, or whose loops interleave the slices,
    // may not read or rewrite its destination.
    size_t count = 1;
    for (const IOp *loop : stage_nest)
      count *= static_cast<size_t>(std::get<int>(loop->src[0]->arg));
    slice_written = covered[stage_dest] == 0 && count == info.capacity[stage_dest] &&
                    outer_slices(*stage_stores[0]->src[1], stage_nest, count);
  }
  open.erase(loops.back());
  loops.pop_back();
}

int Verifier::buffer_of(const IOp &u) {
  const IOp &buf = *u.src[0];
  if (buf.op != Op::DEFINE_GLOBAL)
    fail(where(u) + " buffer operand must be a DEFINE_GLOBAL");
  return std::get<int>(buf.arg);
}

// index as coef * the stage's outermost LOOP + a rest in a range, when it adds
// that LOOP only as a multiple of a constant; nullopt otherwise.
std::optional<std::pair<long long, Range>> Verifier::split_outer(const IOp &index) const {
  if (&index == loops.front())
    return std::pair<long long, Range>{1, {0, 0}};
  if ((index.op == Op::IADD || index.op == Op::IMUL) && index.src.size() == 2) {
    auto a = split_outer(*index.src[0]), b = split_outer(*index.src[1]);
    if (!a || !b)
      return std::nullopt;
    if (index.op == Op::IADD)
      return std::pair<long long, Range>{
          a->first + b->first, {a->second.lo + b->second.lo, a->second.hi + b->second.hi}};
    const IOp &lhs = *index.src[0], &rhs = *index.src[1];
    if (rhs.op != Op::CONST && lhs.op != Op::CONST)
      return a->first || b->first ? std::nullopt
                                  : std::optional<std::pair<long long, Range>>{
                                        {0, ranges.at(&index)}};
    const auto &x = rhs.op == Op::CONST ? *a : *b;
    const long long factor = std::get<int>((rhs.op == Op::CONST ? rhs : lhs).arg);
    return std::pair<long long, Range>{x.first * factor,
                                       {x.second.lo * factor, x.second.hi * factor}};
  }
  // Index arithmetic below here may still read the LOOP, but its range holds
  // for every value of it.
  if (index.op == Op::IDIV || index.op == Op::IREM || index.op == Op::INDEX ||
      index.op == Op::LOOP || index.op == Op::CONST)
    return std::pair<long long, Range>{0, ranges.at(&index)};
  return std::nullopt;
}

// An access after the stage's iteration wrote its slice: slices of S =
// capacity / bound elements, the outermost LOOP's iteration o owning [o * S,
// (o + 1) * S). The access must stay in o's slice, so iterations stay
// independent.
void Verifier::check_in_slice(const IOp &u, int buffer) {
  const long long bound = std::get<int>(loops.front()->src[0]->arg);
  const long long slice = static_cast<long long>(info.capacity[buffer]) / bound;
  const auto split = split_outer(*u.src[1]);
  if (!split || (bound > 1 && split->first != slice) || split->second.lo < 0 ||
      split->second.hi >= slice)
    fail(where(u) + " accesses " + describe(buffer) + " outside the slice of " +
         std::to_string(slice) + " elements its stage's iteration wrote");
}

void Verifier::check_access(const IOp &u) {
  bool load = u.op == Op::LOAD;
  expect_dtype(u, Dtype::FLOAT);
  // A STORE may name, after its value, the INDEXes that mask it: it runs only
  // where each of them, INDEX(d, 0), has d below its bound (see
  // lane_positions).
  const bool masked = !load && u.src.size() > 3;
  if (!masked)
    expect_arity(u, load ? 2 : 3);
  for (size_t k = 3; k < u.src.size(); k++) {
    const IOp &select = *u.src[k];
    if (select.op != Op::INDEX || select.src.size() != 2 || select.src[1]->op != Op::CONST ||
        select.src[1]->dtype != Dtype::INT || std::get<int>(select.src[1]->arg) != 0)
      fail(where(u) + " mask operand must be an INDEX of an int value from 0, got " + where(select));
  }
  if (masked && (u.src[0]->op == Op::DEFINE_SHARED || slice_written))
    fail(where(u) + " is masked; only the STOREs of a stage's loop nest are");
  if (u.src[0]->op == Op::DEFINE_SHARED) {
    // A block's own array. Its BARRIERs order the copies and the reads; the
    // index only has to stay inside it.
    const IOp &at = *u.src[1];
    if (!is_int_value(at))
      fail(where(u) + " index must be an int value, got " + where(at));
    if (!load)
      expect_float(u, *u.src[2]);
    const Range r = ranges.at(&at);
    if (!r.empty() && (r.lo < 0 || r.hi >= std::get<int>(u.src[0]->arg)))
      fail(where(u) + " index range [" + std::to_string(r.lo) + ", " + std::to_string(r.hi) +
           "] leaves its shared array of " + std::to_string(std::get<int>(u.src[0]->arg)));
    return;
  }
  int b = buffer_of(u);
  BufferRole role = info.roles[b];
  const IOp &index = *u.src[1];
  if (!is_int_value(index))
    fail(where(u) + " index must be an int value, got " + where(index));
  if (legacy && (loops.empty() || &index != loops.back()))
    fail(where(u) + " index must be the enclosing LOOP; loopless or "
         "constant indices are not supported without buffer_specs");
  if (slice_written && b == stage_dest) {
    if (!load)
      expect_float(u, *u.src[2]);
    check_in_slice(u, b);
  } else if (load) {
    if (role == BufferRole::Output)
      fail(where(u) + " reads the output buffer");
    if (role == BufferRole::Scratch && info.capacity[b] > 0 && !complete[b])
      fail(where(u) + " reads " + describe(b) +
           " before the stage that writes it has finished");
  } else {
    if (role == BufferRole::Input)
      fail(where(u) + " must write a scratch or output buffer, not " +
           describe(b));
    expect_float(u, *u.src[2]);
    if (stage_stores.empty()) {
      if (complete[b] || (covered[b] && b != pending))
        fail(where(u) + " writes " + describe(b) +
             ", which an earlier stage already wrote");
      if (pending >= 0 && b != pending)
        fail(where(u) + " writes " + describe(b) + " before the stage that writes " +
             describe(pending) + " has finished");
      stage_dest = b;
      stage_nest = loops;
    } else if (b != stage_dest || loops != stage_nest) {
      fail(where(u) + " must write " + describe(stage_dest) +
           " inside the same LOOPs as its stage's first STORE");
    }
    for (const IOp *loop : loops)
      if (std::get<int>(loop->arg) != 0)
        fail(where(*loop) + " starts at " + std::to_string(std::get<int>(loop->arg)) +
             " but a stage's loop nest starts at 0");
    stage_stores.push_back(&u);
  }
  Range r = ranges.at(&index);
  if (!r.empty() &&
      (r.lo < 0 || r.hi >= static_cast<long long>(info.capacity[b])))
    fail(where(u) + " index %" + std::to_string(index.id) + " spans [" +
         std::to_string(r.lo) + ", " + std::to_string(r.hi) + "] but " +
         describe(b) + " holds " + std::to_string(info.capacity[b]) +
         " elements");
}

KernelInfo Verifier::run() {
  for (size_t i = 0; i < lin.iops.size(); i++) {
    const IOp *u = lin.iops[i].get();
    if (!u)
      fail("iop at position " + std::to_string(i) + " is null");
    if (u->id < 0)
      fail(where(*u) + " has a negative id");
    if (i > 0 && u->id <= lin.iops[i - 1]->id)
      fail(where(*u) + " follows %" + std::to_string(lin.iops[i - 1]->id) +
           "; ids must be unique and increasing");
    check_operands(*u);
    if (u->op != Op::DEFINE_GLOBAL)
      finish_globals();
    if (loops.empty() && u->op != Op::DEFINE_GLOBAL && u->op != Op::CONST &&
        u->op != Op::LOOP && u->op != Op::ENDLOOP)
      fail(where(*u) + " must be inside a LOOP");

    switch (u->op) {
    case Op::DEFINE_GLOBAL:
      expect_dtype(*u, Dtype::FLOAT);
      expect_arity(*u, 0);
      if (globals_done)
        fail(where(*u) + " must come before every other op");
      if (!std::holds_alternative<int>(u->arg) ||
          std::get<int>(u->arg) != static_cast<int>(info.num_globals))
        fail(where(*u) + " must have buffer index " +
             std::to_string(info.num_globals));
      info.num_globals++;
      break;
    case Op::CONST:
      expect_arity(*u, 0);
      if (u->dtype == Dtype::FLOAT) {
        if (!std::holds_alternative<float>(u->arg))
          fail(where(*u) + " has dtype float but no float value");
      } else if (u->dtype == Dtype::INT) {
        if (!std::holds_alternative<int>(u->arg))
          fail(where(*u) + " has dtype int but no int value");
        long long v = std::get<int>(u->arg);
        ranges[u] = {v, v};
      } else {
        fail(where(*u) + " has unsupported dtype " + dtype_to_str(u->dtype));
      }
      break;
    case Op::LOOP:
      check_loop(*u);
      break;
    case Op::ENDLOOP:
      check_endloop(*u);
      break;
    case Op::IADD:
    case Op::IMUL:
    case Op::IDIV:
    case Op::IREM:
      check_int_op(*u);
      break;
    case Op::LOAD:
    case Op::STORE:
      check_access(*u);
      break;
    case Op::DEFINE_ACC:
      expect_dtype(*u, Dtype::FLOAT);
      expect_arity(*u, 1);
      expect_float(*u, *u->src[0]);
      break;
    case Op::DEFINE_SHARED:
      expect_dtype(*u, Dtype::FLOAT);
      expect_arity(*u, 0);
      if (!std::holds_alternative<int>(u->arg) || std::get<int>(u->arg) <= 0)
        fail(where(*u) + " needs a positive float count");
      break;
    case Op::BARRIER:
      expect_arity(*u, 0);
      break;
    case Op::READ_ACC:
    case Op::WRITE_ACC:
      expect_dtype(*u, Dtype::FLOAT);
      expect_arity(*u, u->op == Op::READ_ACC ? 1 : 2);
      if (u->src[0]->op != Op::DEFINE_ACC)
        fail(where(*u) + " accumulator operand must be a DEFINE_ACC, got " +
             where(*u->src[0]));
      if (u->op == Op::WRITE_ACC)
        expect_float(*u, *u->src[1]);
      break;
    case Op::CMPEQ:
      expect_dtype(*u, Dtype::FLOAT);
      expect_arity(*u, 2);
      if (!is_int_value(*u->src[0]) || !is_int_value(*u->src[1]))
        for (auto &s : u->src)
          expect_float(*u, *s);
      break;
    case Op::ADD:
    case Op::SUB:
    case Op::MUL:
    case Op::DIV:
    case Op::MINIMUM:
    case Op::MAXIMUM:
    case Op::CMPLT:
    case Op::POW:
      expect_dtype(*u, Dtype::FLOAT);
      expect_arity(*u, 2);
      for (auto &s : u->src)
        expect_float(*u, *s);
      break;
    case Op::WHERE:
      expect_dtype(*u, Dtype::FLOAT);
      expect_arity(*u, 3);
      for (auto &s : u->src)
        expect_float(*u, *s);
      break;
    case Op::EXP:
    case Op::LOG:
    case Op::SQRT:
    case Op::ABS:
    case Op::TANH:
    case Op::ERF:
    case Op::SIN:
    case Op::COS:
      expect_dtype(*u, Dtype::FLOAT);
      expect_arity(*u, 1);
      expect_float(*u, *u->src[0]);
      break;
    case Op::INDEX:
      if (!std::holds_alternative<int>(u->arg) || std::get<int>(u->arg) < 1)
        fail(where(*u) + " needs a positive int bound");
      if (u->src.size() == 2) {
        check_int_op(*u);
        break;
      }
      expect_dtype(*u, Dtype::INT);
      expect_arity(*u, 1);
      expect_float(*u, *u->src[0]);
      if (std::get<int>(u->arg) > max_gather_rows)
        fail(where(*u) + " of a float needs a bound of at most 2^24");
      ranges[u] = {0, std::get<int>(u->arg) - 1};
      break;
    case Op::ITOF:
      expect_dtype(*u, Dtype::FLOAT);
      expect_arity(*u, 1);
      if (!is_int_value(*u->src[0]))
        fail(where(*u) + " operand must be an int value, got " + where(*u->src[0]));
      break;
    case Op::RAND:
      expect_dtype(*u, Dtype::FLOAT);
      expect_arity(*u, 2);
      expect_float(*u, *u->src[0]);
      if (!is_int_value(*u->src[1]))
        fail(where(*u) + " index must be an int value, got " + where(*u->src[1]));
      if (!std::holds_alternative<int>(u->arg))
        fail(where(*u) + " has no int stream");
      break;
    default:
      fail("unsupported op " + where(*u) +
           "; renderers support DEFINE_GLOBAL, CONST, LOOP, ENDLOOP, IADD, "
           "IMUL, IDIV, IREM, INDEX, ITOF, LOAD, STORE, DEFINE_ACC, READ_ACC, "
           "WRITE_ACC, DEFINE_SHARED, BARRIER, ADD, SUB, MUL, DIV, MINIMUM, "
           "MAXIMUM, CMPLT, CMPEQ, WHERE, EXP, LOG, SQRT, ABS, TANH, ERF, POW, SIN, "
           "COS and RAND");
    }
    if (u->op != Op::LOOP)
      scope[u] = loops.empty() ? nullptr : loops.back();
  }

  finish_globals();
  if (!loops.empty())
    fail(where(*loops.back()) + " is never closed by ENDLOOP");
  for (size_t b = 0; b < info.num_globals; b++)
    if (info.roles[b] != BufferRole::Input && info.capacity[b] > 0 && !complete[b])
      fail(describe(static_cast<int>(b)) +
           (covered[b] ? " is only partly written" : " is never written"));
  return info;
}

KernelInfo validate_kernel(const Linearizer &lin,
                           const std::string &kernel_name) {
  validate_kernel_name(kernel_name);
  return Verifier(lin).run();
}

KernelInfo validate_stages(const Linearizer &lin,
                           const std::string &kernel_name) {
  KernelInfo info = validate_kernel(lin, kernel_name);
  if (lin.buffer_specs.empty())
    fail("staged rendering requires buffer_specs");
  std::unordered_map<const IOp *, size_t> positions;
  std::vector<bool> program_scope(lin.iops.size(), false);
  std::vector<std::pair<size_t, size_t>> intervals;
  size_t depth = 0, begin = 0;
  for (size_t i = 0; i < lin.iops.size(); i++) {
    const auto &u = lin.iops[i];
    positions.emplace(u.get(), i);
    program_scope[i] = depth == 0;
    if (u->op == Op::LOOP) {
      if (depth++ == 0)
        begin = i;
    } else if (u->op == Op::ENDLOOP && --depth == 0) {
      intervals.push_back({begin, i + 1});
    }
  }
  std::vector<bool> produced(info.num_globals, false);
  size_t next_interval = 0;
  for (size_t k = 0; k < lin.stage_specs.size(); k++) {
    const auto &stage = lin.stage_specs[k];
    // A stage is one outer LOOP, or two when its nest has a tail.
    const size_t outer = stage.tail.empty() ? 1 : 2;
    if (next_interval + outer > intervals.size())
      fail("stage_specs does not cover every outer LOOP");
    const size_t first = intervals[next_interval].first;
    const size_t tail_first = intervals[next_interval + outer - 1].first;
    const size_t end = intervals[next_interval + outer - 1].second;
    next_interval += outer;
    if (stage.instruction_begin != first || stage.instruction_end != end ||
        stage.loops.empty() || stage.loops[0] != lin.iops[first] ||
        (!stage.tail.empty() && stage.tail[0] != lin.iops[tail_first]))
      fail("stage_specs has incorrect LOOP boundaries or identity");
    auto nest_of = [&](const std::vector<IOpPtr> &loops, size_t &count) {
      std::vector<const IOp *> nest;
      count = 1;
      for (const auto &loop : loops) {
        if (!loop || loop->op != Op::LOOP || !positions.count(loop.get()))
          fail("stage_specs loops are not LOOPs of the kernel");
        count *= static_cast<size_t>(std::get<int>(loop->src[0]->arg));
        nest.push_back(loop.get());
      }
      return nest;
    };
    size_t count = 0, tail_count = 0;
    const auto nest = nest_of(stage.loops, count);
    const auto tail_nest = stage.tail.empty() ? std::vector<const IOp *>{}
                                              : nest_of(stage.tail, tail_count);
    if (count == 0 || stage.iterations != count + tail_count)
      fail("stage_specs has incorrect or empty iteration count");
    std::unordered_set<const IOp *> seen;
    std::vector<IOpPtr> dependencies;
    std::unordered_set<size_t> reads;
    size_t destination = info.num_globals;
    // The STOREs in the first STORE's nest write each element once; the
    // verifier allowed any others only as rewrites of the slice an iteration
    // of the outermost LOOP wrote. A tail's STOREs are those of its own nest.
    std::vector<const IOp *> open_loops, store_nest, stores, tail_stores;
    bool rewrites = false;
    // A block's shared arrays (see StageDescriptor::local). Between a STORE
    // and a LOAD of one array, in the order a thread meets them, lies a
    // BARRIER that every thread reaches, also from the end of a loop's body
    // back to its start: so none inside a loop the threads deal among
    // themselves, and one inside a loop without a trip does not count. The
    // block's threads together store every element one of them loads. To
    // check that, the verifier runs each shared index for every thread of a
    // block: the thread's Local loop indices, its own iterations of a dealt
    // loop around the access, and every iteration of the other loops the
    // index reads. Those may hold no BARRIER, and the index reads no loop
    // over blocks, so what it counts happens in one block between two
    // barriers. The elements stored since the array was last read must hold
    // each one loaded.
    enum class Access { None, Store, Load };
    struct SharedArray {
      Access last = Access::None;
      bool read = false;
      std::vector<bool> stored;
    };
    constexpr unsigned long long max_shared_index_work = 1ull << 24;
    constexpr size_t max_shared_index_nodes = size_t(1) << 16;
    // The checks below run every thread of a block and keep a flag per
    // shared float, so the descriptor's block and the arrays are bounded
    // before any of that: Local loops from 0, 1024 threads, 48 KiB.
    if (stage.local > stage.loops.size())
      fail("stage_specs has more Local loops than loops");
    long long block_threads = 1;
    for (size_t l = stage.loops.size() - stage.local; l < stage.loops.size(); l++) {
      const long long bound = std::get<int>(stage.loops[l]->src[0]->arg);
      if (std::get<int>(stage.loops[l]->arg) != 0 || bound < 1 || block_threads > max_local_threads / bound)
        fail("stage_specs Local loops must start at 0 and count at most " +
             std::to_string(max_local_threads) + " threads");
      block_threads *= bound;
    }
    // The LOOPs of the stage whose body holds a BARRIER.
    std::unordered_set<const IOp *> barrier_loops;
    {
      std::vector<const IOp *> open;
      for (size_t i = first; i < end; i++) {
        const auto &u = lin.iops[i];
        if (u->op == Op::LOOP)
          open.push_back(u.get());
        else if (u->op == Op::ENDLOOP)
          open.pop_back();
        else if (u->op == Op::BARRIER)
          barrier_loops.insert(open.begin(), open.end());
      }
    }
    const IOp *dealt_loop = nullptr;
    std::unordered_map<const IOp *, SharedArray> shared;
    // Per open LOOP that is not one of the stage's: each array's first access in its body.
    std::vector<std::unordered_map<const IOp *, Access>> bodies;
    size_t shared_floats = 0, open_dealt = 0;
    auto listed = [&](const std::vector<IOpPtr> &loops, const IOp *loop) {
      return std::any_of(loops.begin(), loops.end(), [&](const IOpPtr &l) { return l.get() == loop; });
    };
    if (!stage.local && (!stage.dealt.empty() || stage.shared_floats))
      fail("stage_specs has dealt loops or shared memory in a stage without Local loops");
    for (const auto *loops : {&stage.dealt, &stage.shared_steps})
      for (const auto &loop : *loops) {
        const auto at = loop ? positions.find(loop.get()) : positions.end();
        if (at == positions.end() || loop->op != Op::LOOP || at->second <= first || at->second >= end ||
            listed(stage.loops, loop.get()))
          fail("stage_specs dealt or shared step loops are not inner LOOPs of the stage");
      }
    // The steps of a chunk update accumulators every thread keeps for itself,
    // and a thread starts a dealt loop at its own index, so the loop is from 0.
    for (const auto &loop : stage.dealt)
      if (listed(stage.shared_steps, loop.get()) || std::get<int>(loop->arg) != 0)
        fail("stage_specs deals a shared chunk's steps or a loop that does not start at 0");
    size_t dead_loops = 0;
    auto trips = [](const IOp *loop) {
      return std::get<int>(loop->src[0]->arg) - static_cast<long long>(std::get<int>(loop->arg));
    };
    for (size_t i = first; i < end; i++) {
      const auto &u = lin.iops[i];
      if (u->op == Op::LOOP) {
        open_loops.push_back(u.get());
        if (!listed(stage.loops, u.get()))
          bodies.emplace_back();
        if (listed(stage.dealt, u.get())) {
          if (open_dealt++)
            fail(where(*u) + " is a dealt loop inside another");
          dealt_loop = u.get();
        }
        dead_loops += trips(u.get()) <= 0;
      } else if (u->op == Op::WRITE_ACC && open_dealt) {
        fail(where(*u) + " updates an accumulator inside a loop the block's threads deal among themselves");
      } else if (u->op == Op::ENDLOOP) {
        dead_loops -= trips(open_loops.back()) <= 0;
        if (!listed(stage.loops, open_loops.back())) {
          for (const auto &[array, began] : bodies.back())
            if (shared[array].last != Access::None && shared[array].last != began)
              fail("a loop over a shared array needs a BARRIER before it repeats");
          bodies.pop_back();
        }
        if (listed(stage.dealt, open_loops.back())) {
          open_dealt--;
          dealt_loop = nullptr;
        }
        open_loops.pop_back();
      } else if (u->op == Op::DEFINE_SHARED || u->op == Op::BARRIER) {
        if (!stage.local)
          fail(where(*u) + " needs a stage of GPU blocks");
        if (u->op == Op::DEFINE_SHARED) {
          const size_t floats = static_cast<size_t>(std::get<int>(u->arg));
          if (floats > max_shared_floats - shared_floats)
            fail(where(*u) + " takes the stage's shared arrays past 48 KiB");
          shared_floats += floats;
          shared[u.get()].stored.assign(floats, false);
        } else {
          if (open_dealt)
            fail(where(*u) + " is inside a loop the block's threads deal among themselves");
          if (!dead_loops)
            for (auto &[array, state] : shared)
              state.last = Access::None;
        }
      }
      for (const auto &s : u->src) {
        size_t p = positions.at(s.get());
        if (p >= first && p < end)
          continue;
        if (p >= first || !program_scope[p] ||
            (s->op != Op::DEFINE_GLOBAL && s->op != Op::CONST))
          fail("stage operand is not a preceding program-scope global or constant");
        if (seen.insert(s.get()).second)
          dependencies.push_back(s);
      }
      // A block's shared array is neither a buffer the stage reads nor its
      // destination.
      if ((u->op == Op::LOAD || u->op == Op::STORE) && u->src[0]->op == Op::DEFINE_SHARED) {
        // Inside a loop without a trip it neither stores nor loads.
        if (dead_loops)
          continue;
        const Access access = u->op == Op::LOAD ? Access::Load : Access::Store;
        SharedArray &state = shared[u->src[0].get()];
        if (state.last != Access::None && state.last != access)
          fail(where(*u) + " needs a BARRIER between writing and reading its shared array");
        state.last = access;
        // What the block stored for an earlier chunk is gone once it copies again.
        if (access == Access::Store && state.read) {
          std::fill(state.stored.begin(), state.stored.end(), false);
          state.read = false;
        }
        state.read = state.read || access == Access::Load;
        IndexProgram index;
        if (!index.add(*u->src[1], max_shared_index_nodes))
          fail(where(*u) + " shared index is not arithmetic on loop indices, or too long to check");
        // The loops the index reads besides the thread's own, and how often
        // the index runs: at most max_values times.
        std::vector<const IOp *> others;
        const unsigned long long max_values = max_shared_index_work / index.nodes.size();
        unsigned long long work = dealt_loop ? static_cast<unsigned long long>(trips(dealt_loop))
                                             : static_cast<unsigned long long>(block_threads);
        if (work > max_values)
          fail(where(*u) + " shared index takes too many values to check");
        for (const IOp *loop : index.loops) {
          const auto stage_loop = std::find_if(stage.loops.begin(), stage.loops.end(),
                                               [&](const IOpPtr &l) { return l.get() == loop; });
          if (stage_loop != stage.loops.end()) {
            if (static_cast<size_t>(stage.loops.end() - stage_loop) > stage.local)
              fail(where(*u) + " shared index reads a loop over blocks");
            continue;
          }
          if (loop == dealt_loop)
            continue;
          if (std::find(open_loops.begin(), open_loops.end(), loop) == open_loops.end() ||
              barrier_loops.count(loop))
            fail(where(*u) + " shared index reads a loop that is not open or holds a BARRIER");
          others.push_back(loop);
          const unsigned long long steps = static_cast<unsigned long long>(trips(loop));
          if (work && steps > max_values / work)
            fail(where(*u) + " shared index takes too many values to check");
          work *= steps;
        }
        bool unwritten = false;
        std::unordered_map<const IOp *, long long> at;
        std::vector<unsigned long long> values;
        for (long long thread = 0; thread < block_threads; thread++) {
          // The thread's Local indices: the digits of its index in the block.
          long long inner = block_threads;
          for (size_t l = stage.loops.size() - stage.local; l < stage.loops.size(); l++) {
            const long long bound = std::get<int>(stage.loops[l]->src[0]->arg);
            inner /= bound;
            at[stage.loops[l].get()] = thread / inner % bound;
          }
          // Of a dealt loop it runs iterations thread, thread + T, ...
          const long long dealt_end = dealt_loop ? std::get<int>(dealt_loop->src[0]->arg) : thread + 1;
          for (long long f = thread; f < dealt_end; f += block_threads) {
            if (dealt_loop)
              at[dealt_loop] = f;
            for (const IOp *loop : others)
              at[loop] = std::get<int>(loop->arg);
            for (bool more = true; more;) {
              const long long element = index.run(at, values);
              if (element >= 0 && static_cast<size_t>(element) < state.stored.size()) {
                if (access == Access::Store)
                  state.stored[static_cast<size_t>(element)] = true;
                else
                  unwritten = unwritten || !state.stored[static_cast<size_t>(element)];
              }
              more = false;
              for (const IOp *loop : others) {
                if (++at[loop] < std::get<int>(loop->src[0]->arg)) {
                  more = true;
                  break;
                }
                at[loop] = std::get<int>(loop->arg);
              }
            }
          }
        }
        if (unwritten)
          fail(where(*u) + " reads a shared element no thread of the block stored");
        for (auto &body : bodies)
          body.emplace(u->src[0].get(), access);
        continue;
      }
      if (u->op == Op::LOAD)
        reads.insert(static_cast<size_t>(std::get<int>(u->src[0]->arg)));
      if (u->op == Op::STORE) {
        if (destination != info.num_globals &&
            destination != static_cast<size_t>(std::get<int>(u->src[0]->arg)))
          fail("stage_specs stage writes two buffers");
        destination = static_cast<size_t>(std::get<int>(u->src[0]->arg));
        if (i >= tail_first && !stage.tail.empty()) {
          if (open_loops != tail_nest)
            fail("stage_specs tail is not the nest its STOREs index");
          tail_stores.push_back(u.get());
          continue;
        }
        if (stores.empty())
          store_nest = open_loops;
        if (open_loops == store_nest)
          stores.push_back(u.get());
        else
          rewrites = true;
      }
    }
    if (shared_floats != stage.shared_floats)
      fail("stage_specs shared_floats is not the sum of the stage's shared arrays");
    reads.erase(destination);
    // The stage's iterations run that nest, or only its outermost LOOP, each
    // iteration writing its own slice. Rewrites are inside a slice, so they
    // need the latter. A tail writes the elements after its nest's.
    const size_t whole = stage.output_numel - tail_stores.size() * tail_count;
    if (((rewrites || store_nest != nest) &&
         (nest.size() != 1 || store_nest.empty() || store_nest[0] != nest[0] ||
          !outer_slices(*stores[0]->src[1], store_nest, whole))) ||
        tail_stores.size() * tail_count > stage.output_numel ||
        lane_positions(stores, store_nest, whole) != whole ||
        (!stage.tail.empty() &&
         lane_positions(tail_stores, tail_nest, tail_stores.size() * tail_count, whole) !=
             tail_stores.size() * tail_count))
      fail("stage_specs loops are not the nest the STOREs index");
    std::sort(dependencies.begin(), dependencies.end(),
              [&](const IOpPtr &a, const IOpPtr &b) {
                return positions.at(a.get()) < positions.at(b.get());
              });
    if (stage.external_dependencies != dependencies)
      fail("stage_specs external dependencies are not exact and ordered");
    std::vector<size_t> read_buffers(reads.begin(), reads.end());
    std::sort(read_buffers.begin(), read_buffers.end());
    if (stage.read_buffers != read_buffers)
      fail("stage_specs read buffers are not exact and ordered");
    if (stage.destination_buffer != destination || destination >= info.num_globals ||
        info.roles[destination] == BufferRole::Input ||
        info.capacity[destination] != stage.output_numel || produced[destination])
      fail("stage_specs has incorrect destination or capacity");
    for (size_t b : read_buffers)
      if (info.roles[b] == BufferRole::Scratch && !produced[b])
        fail("stage_specs reads scratch without a preceding producer");
    produced[destination] = true;
  }
  if (next_interval != intervals.size())
    fail("stage_specs does not cover every outer LOOP");
  return info;
}
