#include "render/codegen.hpp"
#include "render/math.hpp"
#include <algorithm>
#include <climits>
#include <cstdlib>
#include <numeric>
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
  // C reserves every file-scope name that starts with an underscore, and
  // compilers take some, such as _cdecl and _int64, as keywords.
  if (!is_ascii_alpha(name[0]))
    fail("kernel name '" + name + "' must start with an ASCII letter");
  for (char c : name) {
    if (!is_ascii_alpha(c) && !(c >= '0' && c <= '9') && c != '_')
      fail("kernel name '" + name +
           "' may only contain ASCII letters, digits and underscores");
  }
  if (keywords.count(name))
    fail("kernel name '" + name + "' is a C keyword");
  if (name == "expf" || name == "logf" || name == "sqrtf" || name == "fabsf" ||
      name == "tanhf" || name == "erff" || name == "powf" || name == "sinf" ||
      name == "cosf" || name == "sincosf")
    fail("kernel name '" + name + "' collides with a C math function");
  if (is_widening_function_name(name) || defined_by_generated_c(name))
    fail("kernel name '" + name + "' collides with a name generated C defines");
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

static bool outside_int(long long v) {
  return v > INT_MAX || v < -INT_MAX;
}

using AffineForm = std::optional<std::vector<long long>>;
using AffineMemo = std::unordered_map<const IOp *, AffineForm>;

static const AffineForm &affine(const IOp &index, const std::vector<const IOp *> &loops,
                                const std::vector<const IOp *> &atoms, AffineMemo &memo);

static AffineForm affine_node(const IOp &index, const std::vector<const IOp *> &loops,
                              const std::vector<const IOp *> &atoms, AffineMemo &memo) {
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
  const AffineForm &a = affine(*index.src[0], loops, atoms, memo);
  const AffineForm &b = affine(*index.src[1], loops, atoms, memo);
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

static const AffineForm &affine(const IOp &index, const std::vector<const IOp *> &loops,
                                const std::vector<const IOp *> &atoms, AffineMemo &memo) {
  if (auto known = memo.find(&index); known != memo.end())
    return known->second;
  AffineForm form = affine_node(index, loops, atoms, memo);
  if (form && std::any_of(form->begin(), form->end(), outside_int))
    form.reset();
  return memo[&index] = std::move(form);
}

static AffineForm affine(const IOp &index, const std::vector<const IOp *> &loops,
                         const std::vector<const IOp *> &atoms = {}) {
  AffineMemo memo;
  return affine(index, loops, atoms, memo);
}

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

static std::optional<std::unordered_map<long long, long long>>
padded_index_coefficients(std::vector<std::pair<long long, long long>> digits,
                          const std::unordered_map<long long, long long> &padded_extent) {
  std::sort(digits.begin(), digits.end());
  std::unordered_map<long long, long long> padded_coefficient;
  long long radix = 1;
  for (const auto &[coefficient, extent] : digits) {
    padded_coefficient[coefficient] = radix;
    const auto padded = padded_extent.find(coefficient);
    const long long stretched = padded == padded_extent.end() ? extent : padded->second;
    if (stretched > LLONG_MAX / radix)
      return std::nullopt;
    radix *= stretched;
  }
  return padded_coefficient;
}

static std::optional<size_t> lane_positions(const std::vector<const IOp *> &stores,
                                            const std::vector<const IOp *> &loops, size_t limit,
                                            size_t base = 0) {
  const size_t lanes = stores.size();
  if (lanes == 0 || limit > static_cast<size_t>(LLONG_MAX))
    return std::nullopt;
  const size_t masks = stores[0]->src.size() - 3, nloops = loops.size();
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
  auto offsets = [&](size_t l) {
    std::vector<long long> at{forms[l].back()};
    for (const auto &digit : digit_forms[l])
      at.push_back(digit.back());
    return at;
  };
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
  std::vector<std::vector<std::pair<long long, long long>>> digits(masks + 1);
  std::vector<long long> unit{1};
  for (size_t j = 0; j < masks; j++) {
    unit.push_back(forms[0][nloops + j]);
    if (std::get<int>(stores[0]->src[3 + j]->arg) != 1 && unit.back() <= 0)
      return std::nullopt;
  }
  for (const LaneDigit &d : lane_digits)
    digits[d.owner].push_back({d.stride, static_cast<long long>(d.count)});
  for (size_t k = 0; k < nloops; k++) {
    const int bound = std::get<int>(loops[k]->src[0]->arg);
    if (bound == 1)
      continue;
    size_t owner = 0;
    for (size_t j = 0; j < masks; j++)
      if (digit_forms[0][j][k] != 0) {
        if (owner || forms[0][k] != 0)
          return std::nullopt;
        owner = j + 1;
      }
    digits[owner].push_back({owner ? digit_forms[0][owner - 1][k] : forms[0][k], bound});
  }
  std::unordered_map<long long, long long> padded_extent;
  for (size_t j = 0; j < masks; j++) {
    const long long real = std::get<int>(stores[0]->src[3 + j]->arg);
    const auto padded = mixed_radix(digits[j + 1], INT_MAX);
    if (!padded || real > *padded)
      return std::nullopt;
    if (real != 1) {
      digits[0].push_back({unit[j + 1], real});
      padded_extent[unit[j + 1]] = *padded;
    }
  }
  const auto written = mixed_radix(digits[0], static_cast<long long>(limit));
  if (!written)
    return std::nullopt;
  const auto padded_coefficient = padded_index_coefficients(digits[0], padded_extent);
  if (!padded_coefficient)
    return std::nullopt;
  long long last = 0;
  for (const LaneDigit &d : lane_digits) {
    if (d.owner && std::get<int>(stores[0]->src[2 + d.owner]->arg) == 1)
      continue;
    const long long padded_apart = d.owner ? d.stride * padded_coefficient->at(unit[d.owner])
                                           : padded_coefficient->at(d.stride);
    if (padded_apart <= last)
      return std::nullopt;
    last = padded_apart;
  }
  return static_cast<size_t>(*written);
}

// The elements one iteration of a stage's loops may read and rewrite: the
// sum of each loop's index times its stride, plus k * element_stride for k
// below count.
struct OwnedElements {
  std::vector<long long> iteration_strides;
  long long element_stride, count;
};

static std::optional<OwnedElements> owned_elements(const IOp &index,
                                                   const std::vector<const IOp *> &loops,
                                                   size_t count) {
  const auto form = affine(index, loops);
  if (!form || loops.size() != 2 || form->back() != 0)
    return std::nullopt;
  std::vector<std::pair<long long, long long>> digits;
  for (size_t k = 0; k < 2; k++)
    if (const int bound = std::get<int>(loops[k]->src[0]->arg); bound != 1)
      digits.push_back({(*form)[k], bound});
  if (mixed_radix(digits, static_cast<long long>(count)) != static_cast<long long>(count))
    return std::nullopt;
  const int extent = std::get<int>(loops[1]->src[0]->arg);
  return OwnedElements{{(*form)[0]}, extent == 1 ? 1 : (*form)[1], extent};
}

struct IndexProgram {
  std::vector<const IOp *> nodes, loops;
  std::unordered_map<const IOp *, size_t> slot;
  struct Operands {
    size_t lhs = 0, rhs = 0, loop = 0;
  };
  std::vector<Operands> operands;
  bool add(const IOp &index, size_t limit) {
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
      if (u.op == Op::LOOP) {
        operands.push_back({.loop = loops.size()});
        loops.push_back(&u);
      } else {
        operands.push_back(binary ? Operands{slot.at(u.src[0].get()), slot.at(u.src[1].get())}
                                  : Operands{});
      }
      slot[&u] = nodes.size();
      nodes.push_back(&u);
      pending.pop_back();
      if (nodes.size() > limit)
        return false;
    }
    return true;
  }
  long long run(const std::vector<long long> &loop_values,
                std::vector<unsigned long long> &values) const {
    values.resize(nodes.size());
    for (size_t k = 0; k < nodes.size(); k++) {
      const IOp &u = *nodes[k];
      if (u.op == Op::CONST) {
        values[k] = static_cast<unsigned long long>(std::get<int>(u.arg));
      } else if (u.op == Op::LOOP) {
        values[k] = static_cast<unsigned long long>(loop_values[operands[k].loop]);
      } else {
        const unsigned long long x = values[operands[k].lhs], y = values[operands[k].rhs];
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
  bool globals_done = false;
  std::unordered_map<const IOp *, const IOp *> scope;
  std::unordered_map<const IOp *, Range> ranges;
  std::vector<const IOp *> loops;
  std::unordered_set<const IOp *> open;
  int stage_dest = -1;
  std::vector<const IOp *> stage_nest, stage_stores;
  std::optional<OwnedElements> owned;
  // The stage being checked, when its destination held values before it ran,
  // and whether it has rewritten any of them yet.
  const StageDescriptor *in_place = nullptr;
  bool rewrote = false;
  size_t stages = 0;
  std::vector<size_t> covered;
  int pending = -1;
  std::vector<bool> complete;
  size_t next_stage = 0;

  void finish_globals();
  void write_hand_written(size_t position);
  void check_operands(const IOp &u);
  void check_int_op(const IOp &u);
  void check_loop(const IOp &u);
  void check_endloop(const IOp &u);
  void check_access(const IOp &u);
  // An index as the sum of each owning loop's index times its coefficient,
  // plus a rest that is a multiple of rest_divisor.
  struct Outer {
    std::vector<long long> loop_coefficients;
    Range rest;
    long long rest_divisor;
  };
  void begin_in_place(const IOp &loop);
  using OuterSplit = std::optional<Outer>;
  using OuterMemo = std::unordered_map<const IOp *, OuterSplit>;
  OuterSplit split_outer_node(const IOp &index, OuterMemo &memo) const;
  const OuterSplit &split_outer(const IOp &index, OuterMemo &memo) const;
  void check_owned(const IOp &u, int buffer);
  int buffer_of(const IOp &u);
  std::string describe(int buffer) const {
    return "buffer " + std::to_string(buffer) + " (" +
           role_name(info.roles[buffer]) + ")";
  }
};
}

void Verifier::finish_globals() {
  if (globals_done)
    return;
  globals_done = true;
  size_t n = info.num_globals;
  if (n == 0)
    fail("kernel has no DEFINE_GLOBAL for its output buffer");
  info.roles.assign(n, BufferRole::Input);
  info.roles.back() = BufferRole::Output;
  info.capacity.assign(n, 0);
  info.storage.assign(n, StorageType::F32);
  covered.assign(n, 0);
  complete.assign(n, false);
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
    info.storage[i] = buffer_storage(d);
    try {
      info.capacity[i] = static_cast<size_t>(checked_numel(d.shape));
    } catch (const std::exception &e) {
      fail("buffer_specs entry " + std::to_string(i) + " has bad shape " +
           shape_to_str(d.shape) + ": " + e.what());
    }
  }
}

void Verifier::write_hand_written(size_t position) {
  for (; next_stage < lin.stage_specs.size(); next_stage++) {
    const StageDescriptor &stage = lin.stage_specs[next_stage];
    if (!stage.hand_written)
      continue;
    if (stage.instruction_begin != position)
      return;
    const size_t b = stage.destination_buffer;
    if (!loops.empty() || b >= info.num_globals || info.roles[b] == BufferRole::Input ||
        covered[b] || pending >= 0)
      fail("hand-written stage " + std::to_string(next_stage) +
           " must write a whole scratch or output buffer that no other stage writes, between "
           "stages");
    covered[b] = info.capacity[b];
    complete[b] = true;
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
  if (loops.empty()) {
    stages++;
    stage_dest = -1;
    stage_stores.clear();
    owned.reset();
    in_place = nullptr;
    rewrote = false;
    begin_in_place(u);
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
  expect_arity(u, 1);
  if (u.src[0].get() != loops.back())
    fail(where(u) + " names %" + std::to_string(u.src[0]->id) +
         " but the innermost open loop is %" + std::to_string(loops.back()->id));
  if (loops.size() == 1 && in_place) {
    if (!rewrote)
      fail(where(*loops.back()) + " in-place stage has no STORE");
    covered[stage_dest] = info.capacity[stage_dest];
    complete[stage_dest] = true;
  } else if (loops.size() == 1) {
    if (stage_stores.empty())
      fail(where(*loops.back()) + " stage has no STORE");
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
    size_t count = 1;
    for (const IOp *loop : stage_nest)
      count *= static_cast<size_t>(std::get<int>(loop->src[0]->arg));
    if (covered[stage_dest] == 0 && count == info.capacity[stage_dest])
      owned = owned_elements(*stage_stores[0]->src[1], stage_nest, count);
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

void Verifier::begin_in_place(const IOp &loop) {
  for (const StageDescriptor &stage : lin.stage_specs)
    if (!stage.owned.empty() && !stage.loops.empty() && stage.loops[0].get() == &loop)
      in_place = &stage;
  if (!in_place)
    return;
  const size_t b = in_place->destination_buffer;
  if (b >= info.num_globals || info.roles[b] == BufferRole::Input || covered[b] || pending >= 0)
    fail(where(loop) + " in-place stage must rewrite a scratch or output buffer that no other stage writes");
  if (in_place->owned.size() != in_place->loops.size() + 1)
    fail(where(loop) + " in-place stage needs one stride per loop and one between an iteration's elements");
  const long long capacity = static_cast<long long>(info.capacity[b]);
  OwnedElements elements{{}, static_cast<long long>(in_place->owned.back()), capacity};
  std::vector<std::pair<long long, long long>> digits;
  for (size_t l = 0; l < in_place->loops.size(); l++) {
    const IOpPtr &nested = in_place->loops[l];
    if (!nested || nested->op != Op::LOOP || nested->src.size() != 1 || nested->src[0]->op != Op::CONST ||
        !std::holds_alternative<int>(nested->src[0]->arg))
      fail(where(loop) + " in-place stage lists a loop that is not a LOOP");
    const long long extent = std::get<int>(nested->src[0]->arg);
    if (extent < 1 || elements.count % extent)
      fail(where(loop) + " in-place stage's loops do not divide its destination");
    elements.count /= extent;
    elements.iteration_strides.push_back(static_cast<long long>(in_place->owned[l]));
    if (extent > 1)
      digits.push_back({elements.iteration_strides.back(), extent});
  }
  if (elements.count > 1)
    digits.push_back({elements.element_stride, elements.count});
  if (capacity == 0 || mixed_radix(digits, capacity) != capacity)
    fail(where(loop) + " in-place stage's iterations do not own each element of " +
         describe(static_cast<int>(b)) + " once");
  stage_dest = static_cast<int>(b);
  owned = std::move(elements);
}

Verifier::OuterSplit Verifier::split_outer_node(const IOp &index, OuterMemo &memo) const {
  const size_t owners = owned->iteration_strides.size();
  const std::vector<long long> none(owners, 0);
  for (size_t l = 0; l < owners; l++)
    if (&index == loops[l]) {
      Outer own{none, {0, 0}, 0};
      own.loop_coefficients[l] = 1;
      return own;
    }
  if ((index.op == Op::IADD || index.op == Op::IMUL) && index.src.size() == 2) {
    const OuterSplit &a = split_outer(*index.src[0], memo);
    const OuterSplit &b = split_outer(*index.src[1], memo);
    if (!a || !b)
      return std::nullopt;
    Outer result{none, {}, 0};
    if (index.op == Op::IADD) {
      for (size_t l = 0; l < owners; l++)
        result.loop_coefficients[l] = a->loop_coefficients[l] + b->loop_coefficients[l];
      result.rest = {a->rest.lo + b->rest.lo, a->rest.hi + b->rest.hi};
      result.rest_divisor = std::gcd(a->rest_divisor, b->rest_divisor);
      return result;
    }
    const IOp &lhs = *index.src[0], &rhs = *index.src[1];
    if (rhs.op != Op::CONST && lhs.op != Op::CONST)
      return a->loop_coefficients != none || b->loop_coefficients != none
                 ? std::nullopt
                 : OuterSplit{Outer{none, ranges.at(&index), 1}};
    const auto &x = rhs.op == Op::CONST ? *a : *b;
    const long long factor = std::get<int>((rhs.op == Op::CONST ? rhs : lhs).arg);
    for (size_t l = 0; l < owners; l++)
      result.loop_coefficients[l] = x.loop_coefficients[l] * factor;
    result.rest = {x.rest.lo * factor, x.rest.hi * factor};
    result.rest_divisor = x.rest_divisor * factor;
    return result;
  }
  if (index.op == Op::CONST)
    return Outer{none, ranges.at(&index), std::abs(static_cast<long long>(std::get<int>(index.arg)))};
  if (index.op == Op::IDIV || index.op == Op::IREM || index.op == Op::INDEX ||
      index.op == Op::LOOP)
    return Outer{none, ranges.at(&index), 1};
  return std::nullopt;
}

const Verifier::OuterSplit &Verifier::split_outer(const IOp &index, OuterMemo &memo) const {
  if (auto known = memo.find(&index); known != memo.end())
    return known->second;
  OuterSplit split = split_outer_node(index, memo);
  if (split && (std::any_of(split->loop_coefficients.begin(), split->loop_coefficients.end(), outside_int) ||
                outside_int(split->rest.lo) || outside_int(split->rest.hi) ||
                outside_int(split->rest_divisor)))
    split.reset();
  return memo[&index] = std::move(split);
}

void Verifier::check_owned(const IOp &u, int buffer) {
  const size_t owners = owned->iteration_strides.size();
  bool inside = loops.size() >= owners;
  for (size_t l = 0; inside && in_place && l < owners; l++)
    inside = loops[l] == in_place->loops[l].get();
  OuterMemo memo;
  const OuterSplit split = inside ? split_outer(*u.src[1], memo) : std::nullopt;
  inside = split && split->rest.lo >= 0 && split->rest.hi <= (owned->count - 1) * owned->element_stride &&
           split->rest_divisor % owned->element_stride == 0;
  for (size_t l = 0; inside && l < owners; l++)
    inside = std::get<int>(loops[l]->src[0]->arg) == 1 ||
             split->loop_coefficients[l] == owned->iteration_strides[l];
  if (!inside)
    fail(where(u) + " accesses " + describe(buffer) + " outside the " +
         std::to_string(owned->count) + " elements, " + std::to_string(owned->element_stride) +
         " apart, that its stage's iteration " + (in_place ? "owns" : "wrote"));
  rewrote = rewrote || u.op == Op::STORE;
}

void Verifier::check_access(const IOp &u) {
  bool load = u.op == Op::LOAD;
  expect_dtype(u, Dtype::FLOAT);
  const bool masked = !load && u.src.size() > 3;
  if (!masked)
    expect_arity(u, load ? 2 : 3);
  for (size_t k = 3; k < u.src.size(); k++) {
    const IOp &select = *u.src[k];
    if (select.op != Op::INDEX || select.src.size() != 2 || select.src[1]->op != Op::CONST ||
        select.src[1]->dtype != Dtype::INT || std::get<int>(select.src[1]->arg) != 0)
      fail(where(u) + " mask operand must be an INDEX of an int value from 0, got " + where(select));
  }
  if (masked && (u.src[0]->op == Op::DEFINE_SHARED || owned))
    fail(where(u) + " is masked; only the STOREs of a stage's loop nest are");
  if (u.src[0]->op == Op::DEFINE_SHARED) {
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
  if (owned && b == stage_dest) {
    if (!load)
      expect_float(u, *u.src[2]);
    check_owned(u, b);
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
    if (in_place)
      fail(where(u) + " writes " + describe(b) + ", but an in-place stage rewrites only " +
           describe(stage_dest));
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
    if (u->op != Op::DEFINE_GLOBAL) {
      finish_globals();
      write_hand_written(i);
    }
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
  write_hand_written(lin.iops.size());
  if (!loops.empty())
    fail(where(*loops.back()) + " is never closed by ENDLOOP");
  for (; next_stage < lin.stage_specs.size(); next_stage++)
    if (lin.stage_specs[next_stage].hand_written)
      fail("hand-written stage " + std::to_string(next_stage) + " lies outside the program");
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
  size_t next_interval = 0, previous_end = 0;
  for (size_t k = 0; k < lin.stage_specs.size(); k++) {
    const auto &stage = lin.stage_specs[k];
    if (stage.hand_written) {
      const size_t at = stage.instruction_begin, next = next_interval < intervals.size()
                                                            ? intervals[next_interval].first
                                                            : lin.iops.size();
      if (!stage.loops.empty() || !stage.tail.empty() || stage.iterations ||
          !stage.external_dependencies.empty() || stage.reduction || stage.local ||
          !stage.dealt.empty() || !stage.shared_steps.empty() || stage.shared_floats ||
          stage.instruction_end != at || at < previous_end || at > next)
        fail("stage_specs hand-written stage " + std::to_string(k) +
             " has IR or lies inside another stage");
      const size_t destination = stage.destination_buffer;
      if (destination >= info.num_globals || info.roles[destination] == BufferRole::Input ||
          info.capacity[destination] != stage.output_numel || produced[destination])
        fail("stage_specs has incorrect destination or capacity");
      for (size_t r = 0; r < stage.read_buffers.size(); r++) {
        const size_t b = stage.read_buffers[r];
        if ((r && b <= stage.read_buffers[r - 1]) || b >= info.num_globals || b == destination ||
            info.roles[b] == BufferRole::Output ||
            (info.roles[b] == BufferRole::Scratch && !produced[b]))
          fail("stage_specs hand-written stage " + std::to_string(k) +
               " reads a buffer out of order or without a preceding producer");
      }
      produced[destination] = true;
      previous_end = at;
      continue;
    }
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
    std::vector<const IOp *> open_loops, store_nest, stores, tail_stores;
    bool rewrites = false;
    enum class Access { None, Store, Load };
    struct SharedArray {
      Access last = Access::None;
      bool read = false;
      std::vector<bool> stored;
    };
    constexpr unsigned long long max_shared_index_work = 1ull << 24;
    constexpr size_t max_shared_index_nodes = size_t(1) << 16;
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
          if (open_loops != nest)
            fail(where(*u) + " must be declared at the stage's loop nest, not inside an inner loop");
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
      if ((u->op == Op::LOAD || u->op == Op::STORE) && u->src[0]->op == Op::DEFINE_SHARED) {
        if (dead_loops)
          continue;
        const Access access = u->op == Op::LOAD ? Access::Load : Access::Store;
        SharedArray &state = shared[u->src[0].get()];
        if (state.last != Access::None && state.last != access)
          fail(where(*u) + " needs a BARRIER between writing and reading its shared array");
        state.last = access;
        if (access == Access::Store && state.read) {
          std::fill(state.stored.begin(), state.stored.end(), false);
          state.read = false;
        }
        state.read = state.read || access == Access::Load;
        IndexProgram index;
        if (!index.add(*u->src[1], max_shared_index_nodes))
          fail(where(*u) + " shared index is not arithmetic on loop indices, or too long to check");
        struct Local {
          size_t slot;
          long long inner, bound;
        };
        std::vector<Local> locals;
        std::optional<size_t> dealt_slot;
        std::vector<size_t> others;
        const unsigned long long max_values = max_shared_index_work / index.nodes.size();
        unsigned long long work = dealt_loop ? static_cast<unsigned long long>(trips(dealt_loop))
                                             : static_cast<unsigned long long>(block_threads);
        if (work > max_values)
          fail(where(*u) + " shared index takes too many values to check");
        for (size_t k = 0; k < index.loops.size(); k++) {
          const IOp *loop = index.loops[k];
          const auto stage_loop = std::find_if(stage.loops.begin(), stage.loops.end(),
                                               [&](const IOpPtr &l) { return l.get() == loop; });
          if (stage_loop != stage.loops.end()) {
            if (static_cast<size_t>(stage.loops.end() - stage_loop) > stage.local)
              fail(where(*u) + " shared index reads a loop over blocks");
            long long inner = 1;
            for (auto l = stage_loop + 1; l != stage.loops.end(); ++l)
              inner *= std::get<int>((*l)->src[0]->arg);
            locals.push_back({k, inner, std::get<int>(loop->src[0]->arg)});
            continue;
          }
          if (loop == dealt_loop) {
            dealt_slot = k;
            continue;
          }
          if (std::find(open_loops.begin(), open_loops.end(), loop) == open_loops.end() ||
              barrier_loops.count(loop))
            fail(where(*u) + " shared index reads a loop that is not open or holds a BARRIER");
          others.push_back(k);
          const unsigned long long steps = static_cast<unsigned long long>(trips(loop));
          if (work && steps > max_values / work)
            fail(where(*u) + " shared index takes too many values to check");
          work *= steps;
        }
        bool unwritten = false;
        std::vector<long long> at(index.loops.size());
        std::vector<unsigned long long> values;
        for (long long thread = 0; thread < block_threads; thread++) {
          for (const Local &l : locals)
            at[l.slot] = thread / l.inner % l.bound;
          const long long dealt_end = dealt_loop ? std::get<int>(dealt_loop->src[0]->arg) : thread + 1;
          for (long long f = thread; f < dealt_end; f += block_threads) {
            if (dealt_slot)
              at[*dealt_slot] = f;
            for (size_t k : others)
              at[k] = std::get<int>(index.loops[k]->arg);
            for (bool more = true; more;) {
              const long long element = index.run(at, values);
              if (element >= 0 && static_cast<size_t>(element) < state.stored.size()) {
                if (access == Access::Store)
                  state.stored[static_cast<size_t>(element)] = true;
                else
                  unwritten = unwritten || !state.stored[static_cast<size_t>(element)];
              }
              more = false;
              for (size_t k : others) {
                if (++at[k] < std::get<int>(index.loops[k]->src[0]->arg)) {
                  more = true;
                  break;
                }
                at[k] = std::get<int>(index.loops[k]->arg);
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
    if ((rewrites || store_nest != nest) && stage.local)
      fail("stage_specs runs a stage that writes from an inner loop on a block's threads");
    reads.erase(destination);
    const size_t whole = stage.output_numel - tail_stores.size() * tail_count;
    if (!stage.owned.empty()) {
      if (stage.local || !stage.tail.empty() || stores.empty() || store_nest.size() <= nest.size() ||
          !std::equal(nest.begin(), nest.end(), store_nest.begin()))
        fail("stage_specs in-place stage must rewrite its destination from loops inside its nest");
    } else if (((rewrites || store_nest != nest) &&
         (nest.size() != 1 || store_nest.empty() || store_nest[0] != nest[0] ||
          !owned_elements(*stores[0]->src[1], store_nest, whole))) ||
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
    previous_end = end;
  }
  if (next_interval != intervals.size())
    fail("stage_specs does not cover every outer LOOP");
  return info;
}
