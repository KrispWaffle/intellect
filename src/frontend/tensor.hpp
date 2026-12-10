#ifndef Tensor_HPP
#define Tensor_HPP

#include "runtime/device.hpp"
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <variant>
#include <vector>

enum class Op {
  ADD,
  SUB,
  DIV,
  MUL,
  CONST,
  // Kernel IR: STORE(buffer, index, value). In a CUDA stage with padded axes
  // it may name INDEX(d, 0) instructions after the value, and then runs only
  // where each d is below its INDEX's bound.
  STORE,
  ARRAY,
  DEFINE_GLOBAL,
  LOAD,
  LOOP,
  ENDLOOP,
  DEFINE_ACC,
  REDUCE,
  MATMUL,
  IADD,
  IMUL,
  IDIV,
  IREM,
  READ_ACC,
  WRITE_ACC,
  // Kernel IR of a GPU stage only. DEFINE_SHARED is an array of arg floats
  // that the threads of one block share, which LOAD and STORE index like a
  // global. BARRIER waits until every thread of the block has reached it.
  DEFINE_SHARED,
  BARRIER,
  MINIMUM,
  MAXIMUM,
  EXP,
  LOG,
  SQRT,
  CMPLT,
  // In kernel IR, CMPEQ also compares two ints, still giving 1.0 or 0.0.
  CMPEQ,
  RESHAPE,
  PERMUTE,
  EXPAND,
  WHERE,
  DETACH,
  // INDEX(x) converts a float to an int index: (int)x for 0 <= x < arg, else
  // 0. INDEX(c, s) of two ints is c - s for s <= c < s + arg, else 0.
  INDEX,
  ITOF,
  GATHER,
  // Sources {ids, values, table}: adds the values into the table rows their
  // ids name.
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
  RAND,
  CUDA_OP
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
enum class Backend {
  LLVM,
  C,
  ASM,
  CUDA,
  WGSL
};
using genType = Backend;

// How an ARRAY holds its elements. Every kernel load of a narrow element, any
// type but F32, widens it exactly to float32, so all arithmetic stays float32:
// no operation produces a narrow type, only an ARRAY built from its codes
// holds one. U8 and U4 hold unsigned integers, which widen to their values.
// E2M1, E4M3 and E8M0 are the OCP microscaling element and scale formats that
// NVFP4 and MXFP8 build on, and every code's value is a float32:
// - E2M1: sign, 2 exponent bits, 1 mantissa bit; +-0, 0.5, 1, 1.5, 2, 3, 4, 6.
// - E4M3: sign, 4 exponent bits, 3 mantissa bits, bias 7, PyTorch's
//   float8_e4m3fn: no infinity, and NaN where the other 7 bits are all ones,
//   which widens to the sign and 0x7FF00000, as PyTorch widens it.
// - E8M0: 2^(code - 127), so 0 widens to the float32 subnormal 2^-127, and 255
//   is NaN, which widens to 0x7FC00000.
enum class StorageType : std::uint8_t { F32, F16, BF16, U8, U4, E2M1, E4M3, E8M0 };
constexpr int storage_bits(StorageType type) {
  switch (type) {
  case StorageType::F32:
    return 32;
  case StorageType::F16:
  case StorageType::BF16:
    return 16;
  case StorageType::U8:
  case StorageType::E4M3:
  case StorageType::E8M0:
    return 8;
  case StorageType::U4:
  case StorageType::E2M1:
    return 4;
  }
  return 0;
}
// The bytes count elements take. Types narrower than a byte pack low bits
// first: element i of a U4 or E2M1 ARRAY is bits (i & 1) * 4 of byte i >> 1.
constexpr std::size_t storage_size(StorageType type, std::size_t count) {
  return (count * static_cast<std::size_t>(storage_bits(type)) + 7) / 8;
}
// "f32", "f16", "bf16", "u8", "u4", "e2m1", "e4m3" or "e8m0".
const char *storage_name(StorageType type);

struct Tensor;
class MappedFile;
namespace tensor_detail {
// A copy of an op node that reads other sources.
std::shared_ptr<Tensor> with_sources(const Tensor &node, std::vector<std::shared_ptr<Tensor>> src);
// An ARRAY of type whose storage is bytes of file, which it keeps mapped:
// its elements in host order, aligned for the type, at least one, and packed
// as packed() requires. Throws std::logic_error for other bytes.
std::shared_ptr<Tensor> mapped(std::vector<int> shape, StorageType type, std::span<std::byte> bytes,
                               std::shared_ptr<const MappedFile> file);
// For a device that keeps the copy it just made of array's storage: asks the
// OS to take back the whole pages of a mapped ARRAY, which it pages in from
// the file when something reads them again. Leaves an ARRAY that owns its
// storage alone, and one whose writable values() were ever handed out, since
// the file does not hold what was written.
void drop_host_pages(const Tensor &array);
// Whether drop_host_pages(array) asks for anything.
bool drops_host_pages(const Tensor &array);
bool storage_released(const Tensor &array) noexcept;
// The id the next tensor gets. Ids rise in the order tensors are made.
int next_id();
}
using TensorPtr = std::shared_ptr<Tensor>;

// A hand-written CUDA operation. source defines
//   __device__ void entry(const float *in0, ..., float *out)
// taking one contiguous float32 buffer per input, in order, then the output,
// which it must write in full. Each evaluation launches it once with this
// one-dimensional grid and block and shared_bytes of dynamic shared memory.
struct CudaOp {
  std::string source, entry;
  std::uint32_t grid = 0, block = 0, shared_bytes = 0;
};

// A node's own adjoint, which custom_gradient() installs: given the upstream
// gradient of the node that holds it, the {source, gradient} pairs to add.
using GradientRule = std::function<
    std::vector<std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
        const std::shared_ptr<Tensor> &)>;

struct Tensor : std::enable_shared_from_this<Tensor> {
  std::vector<int> shape;
  int id;
  std::vector<std::shared_ptr<Tensor>> src;
  Op op;
  // CONST: its value. PAD: the value outside the source.
  float const_value = 0;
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
  std::shared_ptr<const CudaOp> cuda_op;
  // ARRAY only: refills the values once per optimizer step call, before the
  // call runs, so a random input such as dropout's seed changes for every
  // step while that call's loss and gradients share one draw.
  std::function<void(std::span<float>)> resample;
  // gradients() calls it instead of this node's op rule and differentiates
  // nothing between this node and the sources it names. Set it only through
  // custom_gradient(), which checks the sources and the gradients' shapes.
  // Lowering and plans never read it.
  GradientRule gradient;
  // ARRAY only, set by place(): the device a jit() function keeps this tensor
  // on, and runs the operations that read it on.
  std::optional<Device> device;
  // An ARRAY holding values, which must have checked_numel(shape_) elements.
  Tensor(std::vector<int> shape_, std::vector<float> values);
  // An ARRAY holding checked_numel(shape_) F16 or BF16 bit patterns, kept as
  // given. Throws std::invalid_argument for another type or count.
  Tensor(std::vector<int> shape_, StorageType type, std::vector<std::uint16_t> bits);
  // packed()'s ARRAY, which throws as packed() documents.
  Tensor(std::vector<int> shape_, StorageType type, std::vector<std::uint8_t> bytes);
  // A CONST scalar.
  Tensor(float value);
  // An op node over src with no storage; the caller sets any op metadata.
  Tensor(Op op_, std::vector<int> shape_,
         std::vector<std::shared_ptr<Tensor>> src_ = {});

  // element_count(shape), which may exceed INT_MAX for a node nothing stores.
  // It throws only after shape is set to an invalid one.
  std::int64_t numel() const;
  // F32, except for an ARRAY built from narrow codes. Fixed at construction.
  StorageType storage_type() const { return stored; }
  // An ARRAY holding numel() elements of its storage type. False for other
  // ops and for an ARRAY placeholder, Tensor(Op::ARRAY, shape), which
  // allocates nothing; a zero-element placeholder is an empty array.
  bool has_storage() const;
  // float32 ARRAY storage, read by kernels on every run; both throw
  // std::logic_error unless has_storage(), and for a narrow ARRAY, which is
  // immutable: read its bytes() or widen() it. The writable overload
  // increments version, as does every other way intellect hands out writable
  // storage (an optimizer's in-place update), so an executor that keeps inputs
  // on a device re-uploads one only after it may have changed.
  std::span<float> values();
  std::span<const float> values() const;
  // ARRAY storage of any type, storage_size(storage_type(), numel()) bytes,
  // 16- and 32-bit elements in host order. Throws std::logic_error unless
  // has_storage().
  std::span<const std::byte> bytes() const;
  mutable std::uint64_t version = 0;
  // Prints generate()'s source; NOOPT=TRUE disables optimization only.
  void render(genType type = genType::C);
  Tensor &operator=(const Tensor &other) = delete;

  // Releases sole-owned sources iteratively so deep chains cannot overflow
  // the stack through nested shared_ptr destructors.
  ~Tensor();

private:
  friend struct TensorAccess;
  friend std::shared_ptr<Tensor> tensor_detail::with_sources(const Tensor &,
                                                             std::vector<std::shared_ptr<Tensor>>);
  friend std::shared_ptr<Tensor> tensor_detail::mapped(std::vector<int>, StorageType, std::span<std::byte>,
                                                       std::shared_ptr<const MappedFile>);
  friend void tensor_detail::drop_host_pages(const Tensor &);
  friend bool tensor_detail::drops_host_pages(const Tensor &);
  friend bool tensor_detail::storage_released(const Tensor &) noexcept;
  Tensor(const Tensor &) = default;
  StorageType stored = StorageType::F32;
  bool storage_released_ = false;
  std::vector<float> storage;
  // 16-bit patterns stay in the vector they were moved in with.
  std::variant<std::vector<std::uint8_t>, std::vector<std::uint16_t>> narrow;
  std::span<const std::byte> narrow_bytes() const;
  struct InFile {
    std::shared_ptr<const MappedFile> file;
    std::span<std::byte> bytes;
    bool written = false;
  };
  std::optional<InFile> in_file;
};

namespace tensor_detail {
inline bool storage_released(const Tensor &array) noexcept { return array.storage_released_; }
}

// Element count of a row-major shape; throws on negative dimensions or when
// the count does not fit in int64. A shape nobody stores may be this large.
std::int64_t element_count(const std::vector<int> &shape);
// element_count of a shape that is stored or iterated, which throws past
// INT_MAX: buffers and generated loops are indexed by int.
int checked_numel(const std::vector<int> &shape);
std::vector<std::int64_t> contiguous_strides(const std::vector<int> &shape);
// NumPy broadcast of two shapes: right-aligned dimensions must be equal or
// one of them 1 (so 0 with 1 gives 0). Throws when incompatible or when the
// result exceeds element_count's limit.
std::vector<int> broadcast_shape(const std::vector<int> &lhs,
                                 const std::vector<int> &rhs);
// nullopt means every axis. Negative axes count from the end; out-of-range or
// duplicate axes throw. Returns the axes sorted ascending.
std::vector<int> normalize_axes(const std::vector<int> &shape,
                                const std::optional<std::vector<int>> &axes);
// Shape after reducing already-normalized axes (throws if they are not).
std::vector<int> reduction_shape(const std::vector<int> &shape,
                                 const std::vector<int> &axes, bool keepdims);
// Number of elements each output of the reduction combines (1 for no axes).
// Throws past INT_MAX, since a generated loop adds the terms.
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
// Throws unless a SLICE of source with these starts and steps has this shape:
// equal ranks, steps >= 1, starts in [0, source[d]] and every read in range.
void check_slice(const std::vector<int> &source, const std::vector<int> &starts,
                 const std::vector<int> &steps, const std::vector<int> &shape);
// Throws unless a PAD of source placed at starts has this shape: equal ranks,
// starts >= 0 and shape[d] >= source[d] + starts[d].
void check_pad(const std::vector<int> &source, const std::vector<int> &starts,
               const std::vector<int> &shape);

std::shared_ptr<Tensor> tensor(float value);
std::shared_ptr<Tensor> tensor(std::vector<int> shape, std::vector<float> values);
std::shared_ptr<Tensor> tensor(std::vector<int> shape, StorageType type,
                               std::vector<std::uint16_t> bits);
// An ARRAY of a type of 8 bits or fewer, such as U8 or U4, holding bytes as
// given: storage_size(type, numel) of them, packed as storage_size() says.
// Throws std::invalid_argument for a wider type, another byte count, or a set
// bit past the last element, so equal bytes mean equal tensors.
std::shared_ptr<Tensor> packed(std::vector<int> shape, StorageType type,
                               std::vector<std::uint8_t> bytes);
// A new float32 ARRAY holding each element of array widened exactly, as every
// kernel load of it does: subnormals, -0, infinities and NaN payloads keep
// their values. Returns array itself when it holds float32. Throws
// std::invalid_argument unless array is an ARRAY with storage.
std::shared_ptr<Tensor> widen(const std::shared_ptr<Tensor> &array);
namespace tensor_detail {
std::uint32_t element_code(std::span<const std::byte> bytes, StorageType type, std::size_t i);
std::uint32_t widen_bits(std::uint32_t code, StorageType type);
constexpr bool kept_by_half_floats(StorageType type) {
  return type == StorageType::F16 || type == StorageType::BF16 || type == StorageType::E4M3;
}
}
// Says where a jit() function keeps an ARRAY tensor, such as a model's weight:
// the function runs each operation that reads it on that device, and a model
// whose weights are placed on two devices runs on both. The tensor keeps its
// host storage, whose memory the OS can take back once a GPU holds an
// unwritten tensor that nn::load() mapped from a file. Returns array. Throws
// std::invalid_argument unless array is an ARRAY.
std::shared_ptr<Tensor> place(const std::shared_ptr<Tensor> &array, Device device);
std::shared_ptr<Tensor> zeros(std::vector<int> shape);
std::shared_ptr<Tensor> ones(std::vector<int> shape);
std::shared_ptr<Tensor> full(std::vector<int> shape, float value);
// torch.arange: the arguments are doubles, as torch's scalars are, so the
// length ceil((stop - start) / step) is computed in double and arange(0, 0.3,
// 0.1) has torch's 3 elements. Element i is start + i * step in double, rounded
// to float32. Throws on a nonfinite argument, a zero step, a step pointing
// away from stop, or an element beyond float32's range.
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
// Omitted axes reduce every axis; an explicit empty list is the identity.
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
// (min)/(max) are parenthesized so a windows.h min/max macro cannot expand.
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
// Running float32 sums along axis, starting at +0 like sum.
std::shared_ptr<Tensor> cumsum(const std::shared_ptr<Tensor> &a, int axis);
std::shared_ptr<Tensor> operator-(const std::shared_ptr<Tensor> &a);
// exp, log, tanh, erf, pow, sin and cos round as the target's math library
// does, so they can differ by a few ulps between backends.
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
// One gradient per input, each of its input's shape or nullptr for an input
// that gets none, given the inputs, the output and the gradient of the output.
// It must not capture that output, which is passed in.
using CustomGradient = std::function<std::vector<TensorPtr>(
    const std::vector<TensorPtr> &inputs, const TensorPtr &output, const TensorPtr &upstream)>;
// Makes gradients() differentiate output through rule instead of through the
// operations between output and inputs, and returns output. Each input must
// lie below output through src without a detach between them. gradients()
// throws std::invalid_argument when rule returns another count or a gradient
// of another shape.
TensorPtr custom_gradient(const TensorPtr &output, std::vector<TensorPtr> inputs,
                          CustomGradient rule);
// op over inputs as one stage of output_shape that only CUDA and Nerve run;
// other backends refuse it at generate(). Every input must hold at least one
// element and be computed or a float32 ARRAY (not a CONST, nor narrow),
// and every output dimension must be at least 1. gradients() through it calls
// gradient, and without one throws when a requested parameter lies below it.
TensorPtr cuda_op(CudaOp op, std::vector<TensorPtr> inputs, std::vector<int> output_shape,
                  CustomGradient gradient = {});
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
// maximum(a, 0). The gradient is the upstream gradient where a > 0 or a is
// NaN and +0 elsewhere, as in PyTorch.
std::shared_ptr<Tensor> relu(const std::shared_ptr<Tensor> &a);
// A tie returns the bound and NaN propagates, so clamp(x, 0, inf) has relu(x)'s
// values. The gradient is 1 strictly inside (lo, hi) and 0 at a bound and for
// NaN, as in PyTorch.
std::shared_ptr<Tensor> clamp(const std::shared_ptr<Tensor> &a, float lo, float hi);
// One dimension may be -1.
std::shared_ptr<Tensor> reshape(const std::shared_ptr<Tensor> &a,
                                std::vector<int> shape);
// Like torch.flatten.
std::shared_ptr<Tensor> flatten(const std::shared_ptr<Tensor> &a,
                                int start_dim = 0);
std::shared_ptr<Tensor> permute(const std::shared_ptr<Tensor> &a,
                                std::vector<int> order);
std::shared_ptr<Tensor> transpose(const std::shared_ptr<Tensor> &a,
                                  int axis0 = -2, int axis1 = -1);
std::shared_ptr<Tensor> expand(const std::shared_ptr<Tensor> &a,
                               std::vector<int> shape);
// a[start:stop:step] on axis, as in PyTorch: a negative start or stop counts
// from the end, both clamp to [0, n], and step must be positive.
std::shared_ptr<Tensor> slice(const std::shared_ptr<Tensor> &a, int axis,
                              int start, int stop, int step = 1);
// widths[d] = {before, after} copies of value around axis d, one pair per
// axis; both are nonnegative.
std::shared_ptr<Tensor> pad(const std::shared_ptr<Tensor> &a,
                            const std::vector<std::pair<int, int>> &widths,
                            float value = 0.0f);
// The tensors end to end along axis, as torch.cat: equal ranks and equal
// extents off that axis. Each part is padded to the result with -0 and the
// parts are added, so every value keeps its bits, except that a NaN may come
// back as another NaN.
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
