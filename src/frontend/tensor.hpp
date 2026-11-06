#ifndef Tensor_HPP
#define Tensor_HPP

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <future>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <thread>
#include <variant>
#include <vector>

class ComputationGraph;
struct IOp;
typedef std::shared_ptr<IOp> IOpPtr;

enum class Op {
  ADD,
  SUB,
  DIV,
  MUL,
  CONST,
  STORE,
  BUFFER,
  ARRAY,
  DEFINE_GLOBAL,
  LOAD,
  LOOP,
  ENDLOOP,
  DEFINE_ACC,
  // Appended so existing enumerator values stay stable.
  REDUCE,
  MATMUL,
  IADD,
  IMUL,
  IDIV,
  IREM,
  READ_ACC,
  WRITE_ACC,
  MINIMUM,
  MAXIMUM,
  EXP,
  LOG,
  SQRT,
  CMPLT,
  CMPEQ,
  RESHAPE,
  PERMUTE,
  EXPAND,
  WHERE,
  DETACH,
  // INDEX converts a float to an int index: (int)x for 0 <= x < arg, else 0.
  INDEX,
  ITOF,
  GATHER,
  // Sources {ids, values, table}: adds the values into the table rows their
  // ids name. Gather's gradient has no table and adds into +0.
  SCATTER_ADD,
  ABS,
  TANH,
  ERF,
  POW,
  SIN,
  COS,
  // Sources {ids, values, table}: overwrites the table rows the ids name.
  SCATTER,
  SLICE,
  PAD,
  RAND
};
// The ops whose `axis` names the table axis their ids index.
constexpr bool has_axis(Op op) {
  return op == Op::GATHER || op == Op::SCATTER || op == Op::SCATTER_ADD;
}
enum class ReduceKind { Sum, Mean, Min, Max };
// REDUCE metadata. Builders store axes normalized (nonnegative, sorted,
// unique); lowering re-normalizes and re-checks them since the field is public.
struct ReduceSpec {
  ReduceKind kind = ReduceKind::Sum;
  std::vector<int> axes;
  bool keepdims = false;
};
enum class genType{
  LLVM,
  C,
  ASM,
  CUDA
};
using Backend = genType;
struct Tensor;

extern int ids;

struct Tensor : std::enable_shared_from_this<Tensor> {
  std::vector<int> shape;
  std::vector<int> strides;
  std::variant<float *, float> data;
  int id;
  std::vector<std::shared_ptr<Tensor>> src;
  Op op;
  int numel = 1;
  float const_value = 0; // PAD only: the value outside the source
  ReduceSpec reduction; // REDUCE only
  // PERMUTE only
  std::vector<int> permutation;
  // SLICE: output index c on axis d reads source index starts[d] + steps[d] * c.
  // PAD: output index c on axis d reads source index c - starts[d] when that is
  // in range, else const_value; steps is empty.
  std::vector<int> starts, steps;
  // GATHER, SCATTER and SCATTER_ADD only: the table axis the ids index.
  int axis = 0;
  // RAND only: draws from one seed differ by stream.
  std::uint32_t stream = 0;
  // ARRAY only: refills the values once per optimizer step call, before the
  // call runs, so a random input such as a dropout mask is drawn again for
  // every step while that call's loss and gradients share one draw.
  std::function<void(std::span<float>)> resample;
  Tensor(std::vector<int> shape_, std::vector<float> data_);
  Tensor(float data_);

  std::shared_ptr<Tensor> add(const std::shared_ptr<Tensor> &other);
  std::shared_ptr<Tensor> mul(const std::shared_ptr<Tensor> &other);
  std::shared_ptr<Tensor> div(const std::shared_ptr<Tensor> &other);
  std::shared_ptr<Tensor> sub(const std::shared_ptr<Tensor> &other);
  std::shared_ptr<Tensor> matmul(const std::shared_ptr<Tensor> &other);
  // Omitted axes reduce every axis; an explicit empty list is the identity.
  std::shared_ptr<Tensor>
  reduce(ReduceKind kind,
         std::optional<std::vector<int>> axes = std::nullopt,
         bool keepdims = false);
  // (min)/(max) are parenthesized so a windows.h min/max macro cannot expand.
  std::shared_ptr<Tensor> sum();
  std::shared_ptr<Tensor> sum(const std::vector<int> &axes,
                              bool keepdims = false);
  std::shared_ptr<Tensor> mean();
  std::shared_ptr<Tensor> mean(const std::vector<int> &axes,
                               bool keepdims = false);
  std::shared_ptr<Tensor>(min)();
  std::shared_ptr<Tensor>(min)(const std::vector<int> &axes,
                               bool keepdims = false);
  std::shared_ptr<Tensor>(max)();
  std::shared_ptr<Tensor>(max)(const std::vector<int> &axes,
                               bool keepdims = false);
  std::shared_ptr<Tensor> exp();
  std::shared_ptr<Tensor> log();
  std::shared_ptr<Tensor> sqrt();
  std::shared_ptr<Tensor> abs();
  std::shared_ptr<Tensor> tanh();
  std::shared_ptr<Tensor> erf();
  std::shared_ptr<Tensor> sin();
  std::shared_ptr<Tensor> cos();
  // Forward identity; gradients do not propagate to this operand.
  std::shared_ptr<Tensor> detach();
  // maximum(x, 0)
  std::shared_ptr<Tensor> relu();
  // minimum(maximum(x, lo), hi)
  std::shared_ptr<Tensor> clamp(float lo, float hi);
  // One dimension may be -1.
  std::shared_ptr<Tensor> reshape(std::vector<int> new_shape);
  // Like torch.flatten.
  std::shared_ptr<Tensor> flatten(int start_dim = 0);
  std::shared_ptr<Tensor> permute(std::vector<int> order);
  std::shared_ptr<Tensor> transpose(int axis0 = -2, int axis1 = -1);
  std::shared_ptr<Tensor> expand(std::vector<int> new_shape);
  // a[start:stop:step] on axis, as in PyTorch: a negative start or stop counts
  // from the end, both clamp to [0, n], and step must be positive.
  std::shared_ptr<Tensor> slice(int axis, int start, int stop, int step = 1);
  // widths[d] = {before, after} copies of value around axis d, one pair per
  // axis; both are nonnegative and a padded axis holds at most 2^24 elements.
  std::shared_ptr<Tensor> pad(const std::vector<std::pair<int, int>> &widths,
                              float value = 0.0f);
  // ARRAY storage, read by kernels on every run.
  std::span<float> values();
  // Unsupported: generated kernels write only the caller-supplied output.
  std::shared_ptr<Tensor> store(const std::shared_ptr<Tensor> &other);
  // Prints generate()'s source; NOOPT=TRUE disables optimization only.
  void render(genType type = genType::C);
  void print_data();
  Tensor(const Tensor &other) = delete;

  // Releases sole-owned sources iteratively so deep chains cannot overflow
  // the stack through nested shared_ptr destructors.
  ~Tensor();
};

// Element count of a row-major shape; throws on negative dimensions or when
// the count does not fit the int loop index used by generated kernels.
int checked_numel(const std::vector<int> &shape);
std::vector<int> contiguous_strides(const std::vector<int> &shape);
// NumPy broadcast of two shapes: right-aligned dimensions must be equal or
// one of them 1 (so 0 with 1 gives 0). Throws when incompatible or when the
// result exceeds checked_numel's limit.
std::vector<int> broadcast_shape(const std::vector<int> &lhs,
                                 const std::vector<int> &rhs);
// Compatibility wrapper for broadcast_shape; the constness flags are ignored
// now that ARRAY operands broadcast too.
std::vector<int> elementwise_shape(const std::vector<int> &lhs,
                                   bool lhs_constant,
                                   const std::vector<int> &rhs,
                                   bool rhs_constant);
// nullopt means every axis. Negative axes count from the end; out-of-range or
// duplicate axes throw. Returns the axes sorted ascending.
std::vector<int> normalize_axes(const std::vector<int> &shape,
                                const std::optional<std::vector<int>> &axes);
// Shape after reducing already-normalized axes (throws if they are not).
std::vector<int> reduction_shape(const std::vector<int> &shape,
                                 const std::vector<int> &axes, bool keepdims);
// Number of elements each output of the reduction combines (1 for no axes).
int reduction_size(const std::vector<int> &shape, const std::vector<int> &axes);
// Checks spec against its operand shape (known kind, valid axes, Min/Max over
// a nonempty domain) and returns it with axes normalized.
ReduceSpec checked_reduce_spec(const std::vector<int> &shape,
                               const ReduceSpec &spec);
// NumPy matmul for rank >= 1: a vector lhs acts as [1,K], a vector rhs as
// [K,1], batch dimensions broadcast, and only the inserted dimensions are
// dropped from the result (vector @ vector is rank 0).
std::vector<int> matmul_shape(const std::vector<int> &lhs,
                              const std::vector<int> &rhs);
// float32 represents every integer up to 2^24, so a float id names any row of
// a table this long.
constexpr int max_gather_rows = 1 << 24;
// table[:axis] + ids + table[axis+1:] for a normalized axis. Throws when the
// axis is out of range or the table has more than max_gather_rows rows on it.
std::vector<int> gather_shape(const std::vector<int> &table,
                              const std::vector<int> &ids, int axis);
// The shape of gather's table gradient: values[:axis] + [rows] +
// values[axis+rank(ids):], where values[axis:axis+rank(ids)] must equal ids.
std::vector<int> scatter_add_shape(const std::vector<int> &ids,
                                   const std::vector<int> &values, int axis,
                                   int rows);
// Throws unless a SLICE of source with these starts and steps has this shape:
// equal ranks, steps >= 1, starts in [0, source[d]] and every read in range.
void check_slice(const std::vector<int> &source, const std::vector<int> &starts,
                 const std::vector<int> &steps, const std::vector<int> &shape);
// Throws unless a PAD of source placed at starts has this shape: equal ranks,
// starts >= 0, shape[d] >= source[d] + starts[d], and no padded axis longer
// than 2^24, which keeps its coordinates exact in float32.
void check_pad(const std::vector<int> &source, const std::vector<int> &starts,
               const std::vector<int> &shape);

std::shared_ptr<Tensor> tensor(std::vector<int> shape,
                               std::initializer_list<float> values);
std::shared_ptr<Tensor> tensor(float value);
std::shared_ptr<Tensor> tensor(std::vector<int> shape, std::vector<float> values);
std::shared_ptr<Tensor> zeros(std::vector<int> shape);
std::shared_ptr<Tensor> ones(std::vector<int> shape);
std::shared_ptr<Tensor> full(std::vector<int> shape, float value);
// torch.arange: the arguments are doubles, as torch's scalars are, so the
// length ceil((stop - start) / step) is computed in double and arange(0, 0.3,
// 0.1) has torch's 3 elements. Element i is start + i * step in double, rounded
// to float32. Throws on a nonfinite argument, a zero step, or a step pointing
// away from stop.
std::shared_ptr<Tensor> arange(double stop);
std::shared_ptr<Tensor> arange(double start, double stop, double step = 1);
std::shared_ptr<Tensor> eye(int n);
std::shared_ptr<Tensor> eye(int n, int m);
std::shared_ptr<Tensor> operator+(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b);
std::shared_ptr<Tensor> operator*(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b);
std::shared_ptr<Tensor> operator-(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b);
std::shared_ptr<Tensor> operator/(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b);
std::shared_ptr<Tensor> matmul(const std::shared_ptr<Tensor> &a,
                               const std::shared_ptr<Tensor> &b);
std::shared_ptr<Tensor>
reduce(const std::shared_ptr<Tensor> &a, ReduceKind kind,
       std::optional<std::vector<int>> axes = std::nullopt,
       bool keepdims = false);
std::shared_ptr<Tensor> sum(const std::shared_ptr<Tensor> &a);
std::shared_ptr<Tensor> sum(const std::shared_ptr<Tensor> &a,
                            const std::vector<int> &axes,
                            bool keepdims = false);
std::shared_ptr<Tensor> mean(const std::shared_ptr<Tensor> &a);
std::shared_ptr<Tensor> mean(const std::shared_ptr<Tensor> &a,
                             const std::vector<int> &axes,
                             bool keepdims = false);
std::shared_ptr<Tensor>(min)(const std::shared_ptr<Tensor> &a);
std::shared_ptr<Tensor>(min)(const std::shared_ptr<Tensor> &a,
                             const std::vector<int> &axes,
                             bool keepdims = false);
std::shared_ptr<Tensor>(max)(const std::shared_ptr<Tensor> &a);
std::shared_ptr<Tensor>(max)(const std::shared_ptr<Tensor> &a,
                             const std::vector<int> &axes,
                             bool keepdims = false);

// A NaN lhs wins and ties pick the rhs. less and equal return 1.0f or 0.0f.
std::shared_ptr<Tensor> maximum(const std::shared_ptr<Tensor> &a,
                                const std::shared_ptr<Tensor> &b);
std::shared_ptr<Tensor> minimum(const std::shared_ptr<Tensor> &a,
                                const std::shared_ptr<Tensor> &b);
std::shared_ptr<Tensor> less(const std::shared_ptr<Tensor> &a,
                             const std::shared_ptr<Tensor> &b);
std::shared_ptr<Tensor> equal(const std::shared_ptr<Tensor> &a,
                              const std::shared_ptr<Tensor> &b);
// Selects a for nonzero conditions (including NaN), otherwise b.
std::shared_ptr<Tensor> where(const std::shared_ptr<Tensor> &condition,
                              const std::shared_ptr<Tensor> &a,
                              const std::shared_ptr<Tensor> &b);
// The table rows along axis that float ids name, shaped gather_shape(). An id
// that is not an integer in [0, rows) gives a row of quiet NaN.
std::shared_ptr<Tensor> gather(const std::shared_ptr<Tensor> &table,
                               const std::shared_ptr<Tensor> &ids, int axis = 0);
// gather's inverses, torch.index_copy and torch.index_add for ids of any
// shape: table with the values written into the rows the ids name. values has
// gather(table, ids, axis)'s shape. Positions apply in row-major order over
// ids, so with repeated ids the last value wins in scatter, and scatter_add
// adds each to the table element in turn. An id that is not an integer in
// [0, rows) writes nothing.
std::shared_ptr<Tensor> scatter(const std::shared_ptr<Tensor> &table,
                                const std::shared_ptr<Tensor> &ids,
                                const std::shared_ptr<Tensor> &values, int axis = 0);
std::shared_ptr<Tensor> scatter_add(const std::shared_ptr<Tensor> &table,
                                    const std::shared_ptr<Tensor> &ids,
                                    const std::shared_ptr<Tensor> &values, int axis = 0);
// The float index of the first maximum (minimum) along axis, with no gradient.
// As in PyTorch, NaN counts as the maximum (minimum) and signed zeros tie.
// Throws when the axis is empty or longer than max_gather_rows.
std::shared_ptr<Tensor> argmax(const std::shared_ptr<Tensor> &a, int axis,
                               bool keepdims = false);
std::shared_ptr<Tensor> argmin(const std::shared_ptr<Tensor> &a, int axis,
                               bool keepdims = false);
// Running float32 sums along axis in ascending order, each starting at +0 like
// sum. It costs n^2 additions for an axis of length n.
std::shared_ptr<Tensor> cumsum(const std::shared_ptr<Tensor> &a, int axis);
std::shared_ptr<Tensor> operator-(const std::shared_ptr<Tensor> &a);
// exp, log, tanh, erf, pow, sin and cos round as the target's math library
// does, so they can differ by an ulp between backends.
std::shared_ptr<Tensor> exp(const std::shared_ptr<Tensor> &a);
std::shared_ptr<Tensor> log(const std::shared_ptr<Tensor> &a);
std::shared_ptr<Tensor> tanh(const std::shared_ptr<Tensor> &a);
std::shared_ptr<Tensor> erf(const std::shared_ptr<Tensor> &a);
// C's powf, broadcasting like the other binary operations: pow(x, 0) is 1 even
// for NaN x and pow(1, y) is 1 even for NaN y, and a negative base with a
// non-integer exponent is NaN.
std::shared_ptr<Tensor> pow(const std::shared_ptr<Tensor> &base,
                            const std::shared_ptr<Tensor> &exponent);
std::shared_ptr<Tensor> pow(const std::shared_ptr<Tensor> &base, float exponent);
std::shared_ptr<Tensor> sin(const std::shared_ptr<Tensor> &a);
std::shared_ptr<Tensor> cos(const std::shared_ptr<Tensor> &a);
std::shared_ptr<Tensor> sqrt(const std::shared_ptr<Tensor> &a);
// Clears the sign bit, so abs(-0) is +0. The gradient is sign(x), which is 0
// at both zeros and at NaN.
std::shared_ptr<Tensor> abs(const std::shared_ptr<Tensor> &a);
// Forward identity (stop_gradient); retains a live expression, not a copy.
std::shared_ptr<Tensor> detach(const std::shared_ptr<Tensor> &a);
// Uniform floats in [0, 1), each a multiple of 2^-24, that the kernel hashes
// from the seed's bits, the stream and each element's flat index in shape
// (see docs/operations.md). The same three give the same value on every
// backend and schedule. seed holds one element; an ARRAY seed whose value
// changes between runs draws anew. No gradient flows to seed.
std::shared_ptr<Tensor> stateless_uniform(const std::shared_ptr<Tensor> &seed,
                                          std::vector<int> shape,
                                          std::uint32_t stream = 0);
std::shared_ptr<Tensor> relu(const std::shared_ptr<Tensor> &a);
// A tie returns the bound and NaN propagates, so clamp(x, 0, inf) is relu(x).
// The gradient is 1 strictly inside (lo, hi) and 0 at a bound, as in PyTorch.
std::shared_ptr<Tensor> clamp(const std::shared_ptr<Tensor> &a, float lo, float hi);
std::shared_ptr<Tensor> reshape(const std::shared_ptr<Tensor> &a,
                                std::vector<int> shape);
std::shared_ptr<Tensor> flatten(const std::shared_ptr<Tensor> &a,
                                int start_dim = 0);
std::shared_ptr<Tensor> permute(const std::shared_ptr<Tensor> &a,
                                std::vector<int> order);
std::shared_ptr<Tensor> transpose(const std::shared_ptr<Tensor> &a,
                                  int axis0 = -2, int axis1 = -1);
std::shared_ptr<Tensor> expand(const std::shared_ptr<Tensor> &a,
                               std::vector<int> shape);
std::shared_ptr<Tensor> slice(const std::shared_ptr<Tensor> &a, int axis,
                              int start, int stop, int step = 1);
std::shared_ptr<Tensor> pad(const std::shared_ptr<Tensor> &a,
                            const std::vector<std::pair<int, int>> &widths,
                            float value = 0.0f);
// The tensors end to end along axis, as torch.cat: equal ranks and equal
// extents off that axis, with at most 2^24 elements along it. Each part is
// padded to the result with -0 and the parts are added, so every value keeps
// its bits, except that a NaN may come back as another NaN.
std::shared_ptr<Tensor> concat(const std::vector<std::shared_ptr<Tensor>> &tensors,
                               int axis = 0);
// Equal shapes joined along a new axis, as torch.stack: concat of each tensor
// with a size-1 axis inserted at axis.
std::shared_ptr<Tensor> stack(const std::vector<std::shared_ptr<Tensor>> &tensors,
                              int axis = 0);
// Consecutive slices along axis, as torch.split: chunks of size elements (the
// last may be shorter; an empty axis gives one empty chunk), or the given
// sizes, which must sum to the axis length.
std::vector<std::shared_ptr<Tensor>> split(const std::shared_ptr<Tensor> &a, int size,
                                           int axis = 0);
std::vector<std::shared_ptr<Tensor>> split(const std::shared_ptr<Tensor> &a,
                                           const std::vector<int> &sizes, int axis = 0);
std::vector<int> permuted_shape(const std::vector<int> &shape,
                                const std::vector<int> &order);

#endif
