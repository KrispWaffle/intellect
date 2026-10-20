#ifndef Tensor_HPP
#define Tensor_HPP

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <future>
#include <iostream>
#include <memory>
#include <optional>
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
  MAXIMUM
};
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
  float const_value = 0;
  ReduceSpec reduction; // REDUCE only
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

std::shared_ptr<Tensor> tensor(std::vector<int> shape,
                               std::initializer_list<float> values);
std::shared_ptr<Tensor> tensor(float value);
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

#endif
