#include "frontend/tensor.hpp"
#include "compiler/graph.hpp"
#include "compiler/kernel.hpp"
#include "compiler/kernel_internal.hpp"
#include "support/mapped_file.hpp"
#include <algorithm>
#include <atomic>
#include <bit>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <utility>
static std::atomic<int> ids = 0;

static std::int64_t count_within(const std::vector<int> &shape, std::int64_t limit,
                                 const char *limit_name) {
  std::int64_t bound = 1, numel = 1;
  for (int d : shape) {
    if (d < 0)
      throw std::invalid_argument("negative dimension in shape " +
                                  shape_to_str(shape));
    if (bound > limit / std::max(d, 1))
      throw std::overflow_error("element count of shape " +
                                shape_to_str(shape) + " exceeds " + limit_name);
    bound *= std::max(d, 1);
    numel *= d;
  }
  return numel;
}

std::int64_t element_count(const std::vector<int> &shape) {
  return count_within(shape, INT64_MAX, "INT64_MAX");
}

int checked_numel(const std::vector<int> &shape) {
  return static_cast<int>(count_within(shape, INT_MAX, "INT_MAX"));
}

std::vector<std::int64_t> contiguous_strides(const std::vector<int> &shape) {
  element_count(shape);
  std::vector<std::int64_t> strides(shape.size());
  std::int64_t stride = 1;
  for (int i = static_cast<int>(shape.size()) - 1; i >= 0; i--) {
    strides[i] = stride;
    stride *= std::max(shape[i], 1);
  }
  return strides;
}

std::vector<int> broadcast_shape(const std::vector<int> &lhs,
                                 const std::vector<int> &rhs) {
  element_count(lhs);
  element_count(rhs);
  size_t rank = std::max(lhs.size(), rhs.size());
  std::vector<int> out(rank);
  for (size_t i = 0; i < rank; i++) {
    int l = i < lhs.size() ? lhs[lhs.size() - 1 - i] : 1;
    int r = i < rhs.size() ? rhs[rhs.size() - 1 - i] : 1;
    if (l != r && l != 1 && r != 1)
      throw std::invalid_argument("cannot broadcast shapes " +
                                  shape_to_str(lhs) + " and " +
                                  shape_to_str(rhs));
    out[rank - 1 - i] = l == 1 ? r : l;
  }
  element_count(out);
  return out;
}

std::vector<int> normalize_axes(const std::vector<int> &shape,
                                const std::optional<std::vector<int>> &axes) {
  int rank = static_cast<int>(shape.size());
  std::vector<int> out(shape.size());
  if (!axes) {
    std::iota(out.begin(), out.end(), 0);
    return out;
  }
  out.clear();
  std::vector<bool> seen(shape.size());
  for (int axis : *axes) {
    int n = axis < 0 ? axis + rank : axis;
    if (n < 0 || n >= rank)
      throw std::invalid_argument("axis " + std::to_string(axis) +
                                  " is out of range for shape " +
                                  shape_to_str(shape));
    if (seen[n])
      throw std::invalid_argument("duplicate axis " + std::to_string(axis) +
                                  " for shape " + shape_to_str(shape));
    seen[n] = true;
    out.push_back(n);
  }
  std::sort(out.begin(), out.end());
  return out;
}

static void check_normalized_axes(const std::vector<int> &shape,
                                  const std::vector<int> &axes) {
  element_count(shape);
  for (size_t i = 0; i < axes.size(); i++)
    if (axes[i] < 0 || axes[i] >= static_cast<int>(shape.size()) ||
        (i > 0 && axes[i] <= axes[i - 1]))
      throw std::invalid_argument(
          "reduction axes " + shape_to_str(axes) +
          " must be sorted, unique and in range for shape " +
          shape_to_str(shape));
}

std::vector<int> reduction_shape(const std::vector<int> &shape,
                                 const std::vector<int> &axes, bool keepdims) {
  check_normalized_axes(shape, axes);
  std::vector<int> out;
  size_t next = 0;
  for (size_t i = 0; i < shape.size(); i++) {
    if (next < axes.size() && axes[next] == static_cast<int>(i)) {
      next++;
      if (keepdims)
        out.push_back(1);
    } else {
      out.push_back(shape[i]);
    }
  }
  return out;
}

int reduction_size(const std::vector<int> &shape,
                   const std::vector<int> &axes) {
  check_normalized_axes(shape, axes);
  std::int64_t size = 1;
  for (int axis : axes)
    size *= shape[axis];
  if (size > INT_MAX)
    throw std::overflow_error("reduction of " + shape_to_str(shape) + " over axes " +
                              shape_to_str(axes) + " adds " + std::to_string(size) +
                              " terms; a reduction adds at most INT_MAX");
  return static_cast<int>(size);
}

ReduceSpec checked_reduce_spec(const std::vector<int> &shape,
                               const ReduceSpec &spec) {
  if (spec.kind != ReduceKind::Sum && spec.kind != ReduceKind::Mean &&
      spec.kind != ReduceKind::Min && spec.kind != ReduceKind::Max)
    throw std::invalid_argument(
        "unsupported reduction kind ReduceKind(" +
        std::to_string(static_cast<int>(spec.kind)) + ")");
  ReduceSpec out{spec.kind, normalize_axes(shape, spec.axes), spec.keepdims};
  if ((out.kind == ReduceKind::Min || out.kind == ReduceKind::Max) &&
      reduction_size(shape, out.axes) == 0)
    throw std::invalid_argument(reduce_kind_to_str(out.kind) +
                                " over zero elements of shape " +
                                shape_to_str(shape) + " has no identity");
  return out;
}

std::vector<int> matmul_shape(const std::vector<int> &lhs,
                              const std::vector<int> &rhs) {
  if (lhs.empty() || rhs.empty())
    throw std::invalid_argument("matmul operands need rank >= 1, got " +
                                shape_to_str(lhs) + " and " +
                                shape_to_str(rhs));
  element_count(lhs);
  element_count(rhs);
  std::vector<int> a = lhs.size() == 1 ? std::vector<int>{1, lhs[0]} : lhs;
  std::vector<int> b = rhs.size() == 1 ? std::vector<int>{rhs[0], 1} : rhs;
  if (a.back() != b[b.size() - 2])
    throw std::invalid_argument("matmul inner dimensions differ for shapes " +
                                shape_to_str(lhs) + " and " +
                                shape_to_str(rhs));
  std::vector<int> out;
  try {
    out = broadcast_shape({a.begin(), a.end() - 2}, {b.begin(), b.end() - 2});
  } catch (const std::invalid_argument &) {
    throw std::invalid_argument("matmul batch dimensions of shapes " +
                                shape_to_str(lhs) + " and " +
                                shape_to_str(rhs) + " do not broadcast");
  }
  if (lhs.size() > 1)
    out.push_back(a[a.size() - 2]);
  if (rhs.size() > 1)
    out.push_back(b.back());
  element_count(out);
  return out;
}

std::vector<int> gather_shape(const std::vector<int> &table,
                              const std::vector<int> &ids, int axis) {
  element_count(table);
  element_count(ids);
  if (axis < 0 || axis >= static_cast<int>(table.size()))
    throw std::invalid_argument("gather axis " + std::to_string(axis) +
                                " is out of range for table " + shape_to_str(table));
  if (table[axis] > max_gather_rows)
    throw std::invalid_argument("gather table " + shape_to_str(table) + " has " +
                                std::to_string(table[axis]) +
                                " rows on axis " + std::to_string(axis) +
                                "; float ids address at most 2^24");
  std::vector<int> out(table.begin(), table.begin() + axis);
  out.insert(out.end(), ids.begin(), ids.end());
  out.insert(out.end(), table.begin() + axis + 1, table.end());
  element_count(out);
  return out;
}

void check_slice(const std::vector<int> &source, const std::vector<int> &starts,
                 const std::vector<int> &steps, const std::vector<int> &shape) {
  element_count(source);
  element_count(shape);
  bool valid = starts.size() == source.size() && steps.size() == source.size() &&
               shape.size() == source.size();
  for (size_t d = 0; valid && d < source.size(); d++)
    valid = steps[d] >= 1 && starts[d] >= 0 && starts[d] <= source[d] &&
            (shape[d] == 0 ||
             starts[d] + static_cast<long long>(steps[d]) * (shape[d] - 1) < source[d]);
  if (!valid)
    throw std::invalid_argument("slice of " + shape_to_str(source) + " with starts " +
                                shape_to_str(starts) + " and steps " + shape_to_str(steps) +
                                " cannot produce shape " + shape_to_str(shape));
}

void check_pad(const std::vector<int> &source, const std::vector<int> &starts,
               const std::vector<int> &shape) {
  element_count(source);
  element_count(shape);
  bool valid = starts.size() == source.size() && shape.size() == source.size();
  for (size_t d = 0; valid && d < source.size(); d++)
    valid = starts[d] >= 0 && shape[d] >= source[d] && shape[d] - source[d] >= starts[d];
  if (!valid)
    throw std::invalid_argument("pad of " + shape_to_str(source) + " at starts " +
                                shape_to_str(starts) + " cannot produce shape " +
                                shape_to_str(shape));
}

std::vector<int> permuted_shape(const std::vector<int> &shape,
                                const std::vector<int> &order) {
  element_count(shape);
  if (order.size() != shape.size())
    throw std::invalid_argument("permutation " + shape_to_str(order) +
                                " does not match the rank of shape " +
                                shape_to_str(shape));
  std::vector<bool> seen(shape.size());
  std::vector<int> out;
  for (int axis : order) {
    if (axis < 0 || axis >= static_cast<int>(shape.size()) || seen[axis])
      throw std::invalid_argument("permutation " + shape_to_str(order) +
                                  " is not a permutation of the axes of " +
                                  shape_to_str(shape));
    seen[axis] = true;
    out.push_back(shape[axis]);
  }
  return out;
}

std::shared_ptr<Tensor> tensor(float value) {
  return std::make_shared<Tensor>(value);
}
std::shared_ptr<Tensor> tensor(std::vector<int> shape,
                               std::vector<float> values) {
  return std::make_shared<Tensor>(std::move(shape), std::move(values));
}
std::shared_ptr<Tensor> tensor(std::vector<int> shape, StorageType type,
                               std::vector<std::uint16_t> bits) {
  return std::make_shared<Tensor>(std::move(shape), type, std::move(bits));
}
std::shared_ptr<Tensor> packed(std::vector<int> shape, StorageType type,
                               std::vector<std::uint8_t> bytes) {
  return std::make_shared<Tensor>(std::move(shape), type, std::move(bytes));
}

const char *storage_name(StorageType type) {
  switch (type) {
  case StorageType::F32:
    return "f32";
  case StorageType::F16:
    return "f16";
  case StorageType::BF16:
    return "bf16";
  case StorageType::U8:
    return "u8";
  case StorageType::U4:
    return "u4";
  case StorageType::E2M1:
    return "e2m1";
  case StorageType::E4M3:
    return "e4m3";
  case StorageType::E8M0:
    return "e8m0";
  }
  return "an unknown storage type";
}

std::uint32_t tensor_detail::element_code(std::span<const std::byte> bytes, StorageType type, size_t i) {
  const int bits = storage_bits(type);
  if (bits <= 8)
    return std::to_integer<std::uint32_t>(bytes[i * bits / 8]) >> (i * bits % 8) & (0xFFu >> (8 - bits));
  if (bits == 16) {
    std::uint16_t code;
    std::memcpy(&code, bytes.data() + i * sizeof code, sizeof code);
    return code;
  }
  std::uint32_t code;
  std::memcpy(&code, bytes.data() + i * sizeof code, sizeof code);
  return code;
}

std::uint32_t tensor_detail::widen_bits(std::uint32_t code, StorageType type) {
  switch (type) {
  case StorageType::F32:
    return code;
  case StorageType::BF16:
    return code << 16;
  case StorageType::F16: {
    const std::uint32_t sign = (code & 0x8000) << 16, exponent = (code >> 10) & 0x1F, mantissa = code & 0x3FF;
    if (exponent == 0)
      return sign | std::bit_cast<std::uint32_t>(static_cast<float>(mantissa) * 0x1p-24f);
    if (exponent == 0x1F)
      return sign | 0x7F800000 | mantissa << 13;
    return sign | (exponent + 112) << 23 | mantissa << 13;
  }
  case StorageType::U8:
  case StorageType::U4:
    return std::bit_cast<std::uint32_t>(static_cast<float>(code));
  case StorageType::E2M1: {
    const std::uint32_t sign = (code & 8) << 28, magnitude = code & 7;
    return sign | ((code & 6) ? (magnitude << 22) + (126u << 23) : magnitude * 0x3F000000u);
  }
  case StorageType::E4M3: {
    const std::uint32_t sign = (code & 0x80) << 24, magnitude = code & 0x7F;
    if (magnitude == 0x7F)
      return sign | 0x7FF00000;
    if (code & 0x78)
      return sign | ((magnitude << 20) + (120u << 23));
    return sign | std::bit_cast<std::uint32_t>(static_cast<float>(magnitude) * 0x1p-9f);
  }
  case StorageType::E8M0:
    return code << 23 | (code == 0 || code == 255 ? 0x400000u : 0);
  }
  throw std::logic_error(std::string("widen_bits of ") + storage_name(type) + " storage");
}

std::shared_ptr<Tensor> widen(const std::shared_ptr<Tensor> &array) {
  if (!array || array->op != Op::ARRAY || !array->has_storage())
    throw std::invalid_argument("widen() needs an ARRAY Tensor with storage");
  const StorageType type = array->storage_type();
  if (type == StorageType::F32)
    return array;
  const auto bytes = array->bytes();
  std::vector<float> values(static_cast<size_t>(array->numel()));
  for (size_t i = 0; i < values.size(); i++) {
    const std::uint32_t wide = tensor_detail::widen_bits(tensor_detail::element_code(bytes, type, i), type);
    std::memcpy(&values[i], &wide, sizeof wide);
  }
  return tensor(array->shape, std::move(values));
}
std::shared_ptr<Tensor> full(std::vector<int> shape, float value) {
  int numel = checked_numel(shape);
  return std::make_shared<Tensor>(std::move(shape),
                                  std::vector<float>(numel, value));
}
std::shared_ptr<Tensor> zeros(std::vector<int> shape) {
  return full(std::move(shape), 0.0f);
}
std::shared_ptr<Tensor> tensor_detail::with_sources(const Tensor &node,
                                                    std::vector<std::shared_ptr<Tensor>> src) {
  std::shared_ptr<Tensor> copy(new Tensor(node));
  copy->id = ids++;
  copy->src = std::move(src);
  return copy;
}
int tensor_detail::next_id() { return ids; }
std::shared_ptr<Tensor> place(const std::shared_ptr<Tensor> &array, Device device) {
  if (!array || array->op != Op::ARRAY)
    throw std::invalid_argument("place: only an ARRAY tensor has a device");
  array->device = device;
  return array;
}
std::shared_ptr<Tensor> ones(std::vector<int> shape) {
  return full(std::move(shape), 1.0f);
}
std::shared_ptr<Tensor> arange(double stop) { return arange(0, stop, 1); }
std::shared_ptr<Tensor> arange(double start, double stop, double step) {
  std::ostringstream call;
  call << "arange(" << start << ", " << stop << ", " << step << "): ";
  if (!std::isfinite(start) || !std::isfinite(stop) || !std::isfinite(step))
    throw std::invalid_argument(call.str() + "arguments must be finite");
  if (step == 0)
    throw std::invalid_argument(call.str() + "step must be nonzero");
  if (step > 0 ? stop < start : stop > start)
    throw std::invalid_argument(call.str() + "step points away from stop");
  const double count = std::ceil((stop - start) / step);
  if (!(count <= INT_MAX))
    throw std::overflow_error(call.str() + "element count exceeds INT_MAX");
  std::vector<float> values(static_cast<size_t>(count));
  for (size_t i = 0; i < values.size(); i++) {
    const double value = start + step * static_cast<double>(i);
    // Converting a double beyond FLT_MAX to float is undefined behavior.
    if (!(std::abs(value) <= FLT_MAX))
      throw std::overflow_error(call.str() + "element " + std::to_string(i) +
                                " is beyond float32's range");
    values[i] = static_cast<float>(value);
  }
  return tensor({static_cast<int>(count)}, std::move(values));
}
std::shared_ptr<Tensor> eye(int n) { return eye(n, n); }
std::shared_ptr<Tensor> eye(int n, int m) {
  std::vector<float> values(checked_numel({n, m}), 0.0f);
  for (int i = 0; i < std::min(n, m); i++)
    values[static_cast<size_t>(i) * m + i] = 1.0f;
  return tensor({n, m}, std::move(values));
}

Tensor::Tensor(float value) : id(ids++), op(Op::CONST), const_value(value) {}

Tensor::Tensor(Op op_, std::vector<int> shape_,
               std::vector<std::shared_ptr<Tensor>> src_)
    : shape(std::move(shape_)), id(ids++), src(std::move(src_)), op(op_) {
  element_count(shape);
}

Tensor::Tensor(std::vector<int> shape_, std::vector<float> values)
    : Tensor(Op::ARRAY, std::move(shape_)) {
  checked_numel(shape);
  if (values.size() != static_cast<size_t>(numel()))
    throw std::invalid_argument("tensor of shape " + shape_to_str(shape) +
                                " needs " + std::to_string(numel()) +
                                " values, got " + std::to_string(values.size()));
  storage = std::move(values);
}

Tensor::Tensor(std::vector<int> shape_, StorageType type, std::vector<std::uint16_t> bits)
    : Tensor(Op::ARRAY, std::move(shape_)) {
  checked_numel(shape);
  if (storage_bits(type) != 16)
    throw std::invalid_argument(std::string("a tensor of 16-bit patterns needs f16 or bf16 "
                                            "storage, not ") + storage_name(type));
  if (bits.size() != static_cast<size_t>(numel()))
    throw std::invalid_argument("tensor of shape " + shape_to_str(shape) + " needs " +
                                std::to_string(numel()) + " " + storage_name(type) +
                                " values, got " + std::to_string(bits.size()));
  stored = type;
  narrow = std::move(bits);
}

Tensor::Tensor(std::vector<int> shape_, StorageType type, std::vector<std::uint8_t> bytes)
    : Tensor(Op::ARRAY, std::move(shape_)) {
  const auto count = static_cast<size_t>(checked_numel(shape));
  const int bits = storage_bits(type);
  if (bits > 8)
    throw std::invalid_argument(std::string("packed() needs a storage type of 8 bits or fewer, not ") +
                                storage_name(type));
  if (bytes.size() != storage_size(type, count))
    throw std::invalid_argument("packed() of shape " + shape_to_str(shape) + " needs " +
                                std::to_string(storage_size(type, count)) + " bytes of " + storage_name(type) +
                                ", got " + std::to_string(bytes.size()));
  if (const size_t used = count * bits % 8; used && bytes.back() >> used)
    throw std::invalid_argument(std::string("packed(): the bits past the last ") + storage_name(type) +
                                " element of the last byte must be zero");
  stored = type;
  narrow = std::move(bytes);
}
static const std::shared_ptr<Tensor> &operand(const std::shared_ptr<Tensor> &a,
                                              const char *what) {
  if (!a)
    throw std::invalid_argument(std::string(what) + " operand is null");
  return a;
}

static std::shared_ptr<Tensor>
make_node(Op opcode, std::vector<std::shared_ptr<Tensor>> src,
          std::vector<int> shape) {
  return std::make_shared<Tensor>(opcode, std::move(shape), std::move(src));
}

static std::shared_ptr<Tensor> make_unary_op(Op opcode,
                                             const std::shared_ptr<Tensor> &a) {
  if (!a)
    throw std::invalid_argument(op_to_str(opcode) + " operand is null");
  return make_node(opcode, {a}, a->shape);
}

static std::shared_ptr<Tensor> make_binary_op(Op opcode,
                                              std::shared_ptr<Tensor> lhs,
                                              std::shared_ptr<Tensor> rhs) {
  if (!lhs || !rhs)
    throw std::invalid_argument(op_to_str(opcode) + " operand is null");
  std::vector<int> out_shape = opcode == Op::MATMUL
                                   ? matmul_shape(lhs->shape, rhs->shape)
                                   : broadcast_shape(lhs->shape, rhs->shape);
  return make_node(opcode, {lhs, rhs}, std::move(out_shape));
}

std::int64_t Tensor::numel() const { return element_count(shape); }

bool Tensor::has_storage() const {
  if (op != Op::ARRAY)
    return false;
  const size_t held = in_file                      ? in_file->bytes.size()
                      : stored == StorageType::F32 ? storage.size() * sizeof(float)
                                                   : narrow_bytes().size();
  return held == storage_size(stored, static_cast<size_t>(numel()));
}

std::span<const float> Tensor::values() const {
  if (op != Op::ARRAY)
    throw std::logic_error("values() needs an ARRAY Tensor, not " +
                           op_to_str(op));
  if (stored != StorageType::F32)
    throw std::logic_error(std::string("values() of a ") + storage_name(stored) +
                           " ARRAY, which holds no float32 values: read bytes(), or "
                           "widen() it to float32");
  if (!has_storage())
    throw std::logic_error("values() of an ARRAY placeholder without storage");
  if (in_file)
    return {reinterpret_cast<const float *>(in_file->bytes.data()), in_file->bytes.size() / sizeof(float)};
  return storage;
}

std::span<const std::byte> Tensor::bytes() const {
  if (op != Op::ARRAY)
    throw std::logic_error("bytes() needs an ARRAY Tensor, not " + op_to_str(op));
  if (!has_storage())
    throw std::logic_error("bytes() of an ARRAY placeholder without storage");
  if (in_file)
    return in_file->bytes;
  return stored == StorageType::F32 ? std::as_bytes(std::span(storage)) : narrow_bytes();
}

std::span<const std::byte> Tensor::narrow_bytes() const {
  return std::visit([](const auto &codes) { return std::as_bytes(std::span(codes)); }, narrow);
}

std::span<float> Tensor::values() {
  const auto held = std::as_const(*this).values();
  ++version;
  if (in_file)
    in_file->written = true;
  return {const_cast<float *>(held.data()), held.size()};
}

std::shared_ptr<Tensor> tensor_detail::mapped(std::vector<int> shape, StorageType type,
                                              std::span<std::byte> bytes,
                                              std::shared_ptr<const MappedFile> file) {
  auto array = std::make_shared<Tensor>(Op::ARRAY, std::move(shape));
  const size_t count = static_cast<size_t>(array->numel()), used = count * storage_bits(type) % 8;
  if (!file || bytes.empty() || bytes.size() != storage_size(type, count) ||
      reinterpret_cast<std::uintptr_t>(bytes.data()) % storage_size(type, 1) ||
      (used && std::to_integer<unsigned>(bytes.back()) >> used))
    throw std::logic_error("mapped() needs the aligned bytes of a nonempty tensor in a mapped file, "
                           "zero past its last element");
  array->stored = type;
  array->in_file = {std::move(file), bytes, false};
  return array;
}

bool tensor_detail::drops_host_pages(const Tensor &array) {
  return array.in_file && !array.in_file->written;
}

void tensor_detail::drop_host_pages(const Tensor &array) {
  if (drops_host_pages(array))
    array.in_file->file->drop(array.in_file->bytes);
}

void Tensor::render(genType type) {
  GenerateOptions options;
  options.backend = type;
  const char *noopt = std::getenv("NOOPT");
  options.optimize = !(noopt && std::strcmp(noopt, "TRUE") == 0);
  std::cout << generate(shared_from_this(), options).source;
}

Tensor::~Tensor() {
  gradient = nullptr;
  std::vector<std::shared_ptr<Tensor>> pending = std::move(src);
  while (!pending.empty()) {
    std::shared_ptr<Tensor> t = std::move(pending.back());
    pending.pop_back();
    if (t.use_count() == 1) {
      for (auto &s : t->src)
        pending.push_back(std::move(s));
      t->src.clear();
    }
  }
}

std::shared_ptr<Tensor> operator+(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  return make_binary_op(Op::ADD, a, b);
}

std::shared_ptr<Tensor> operator*(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  return make_binary_op(Op::MUL, a, b);
}

std::shared_ptr<Tensor> operator-(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  return make_binary_op(Op::SUB, a, b);
}

std::shared_ptr<Tensor> operator/(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  return make_binary_op(Op::DIV, a, b);
}

std::shared_ptr<Tensor> matmul(const std::shared_ptr<Tensor> &a,
                               const std::shared_ptr<Tensor> &b) {
  return make_binary_op(Op::MATMUL, a, b);
}

std::shared_ptr<Tensor> reduce(const std::shared_ptr<Tensor> &a,
                               ReduceKind kind,
                               std::optional<std::vector<int>> axes,
                               bool keepdims) {
  const auto &shape = operand(a, "REDUCE")->shape;
  ReduceSpec spec{kind, {}, keepdims};
  if (axes)
    spec.axes = std::move(*axes);
  else
    spec.axes = normalize_axes(shape, std::nullopt);
  spec = checked_reduce_spec(shape, spec);
  auto res = make_node(Op::REDUCE, {a},
                       reduction_shape(shape, spec.axes, spec.keepdims));
  res->reduction = std::move(spec);
  return res;
}

std::shared_ptr<Tensor> sum(const std::shared_ptr<Tensor> &a) {
  return reduce(a, ReduceKind::Sum);
}
std::shared_ptr<Tensor> sum(const std::shared_ptr<Tensor> &a,
                            const std::vector<int> &axes, bool keepdims) {
  return reduce(a, ReduceKind::Sum, axes, keepdims);
}
std::shared_ptr<Tensor> mean(const std::shared_ptr<Tensor> &a) {
  return reduce(a, ReduceKind::Mean);
}
std::shared_ptr<Tensor> mean(const std::shared_ptr<Tensor> &a,
                             const std::vector<int> &axes, bool keepdims) {
  return reduce(a, ReduceKind::Mean, axes, keepdims);
}
std::shared_ptr<Tensor>(min)(const std::shared_ptr<Tensor> &a) {
  return reduce(a, ReduceKind::Min);
}
std::shared_ptr<Tensor>(min)(const std::shared_ptr<Tensor> &a,
                             const std::vector<int> &axes, bool keepdims) {
  return reduce(a, ReduceKind::Min, axes, keepdims);
}
std::shared_ptr<Tensor>(max)(const std::shared_ptr<Tensor> &a) {
  return reduce(a, ReduceKind::Max);
}
std::shared_ptr<Tensor>(max)(const std::shared_ptr<Tensor> &a,
                             const std::vector<int> &axes, bool keepdims) {
  return reduce(a, ReduceKind::Max, axes, keepdims);
}

std::shared_ptr<Tensor> maximum(const std::shared_ptr<Tensor> &a,
                                const std::shared_ptr<Tensor> &b) {
  return make_binary_op(Op::MAXIMUM, a, b);
}
std::shared_ptr<Tensor> minimum(const std::shared_ptr<Tensor> &a,
                                const std::shared_ptr<Tensor> &b) {
  return make_binary_op(Op::MINIMUM, a, b);
}
std::shared_ptr<Tensor> less(const std::shared_ptr<Tensor> &a,
                             const std::shared_ptr<Tensor> &b) {
  return make_binary_op(Op::CMPLT, a, b);
}
std::shared_ptr<Tensor> equal(const std::shared_ptr<Tensor> &a,
                              const std::shared_ptr<Tensor> &b) {
  return make_binary_op(Op::CMPEQ, a, b);
}
std::shared_ptr<Tensor> where(const std::shared_ptr<Tensor> &condition,
                              const std::shared_ptr<Tensor> &a,
                              const std::shared_ptr<Tensor> &b) {
  if (!condition || !a || !b)
    throw std::invalid_argument("WHERE operand is null");
  auto shape = broadcast_shape(condition->shape,
                               broadcast_shape(a->shape, b->shape));
  return make_node(Op::WHERE, {condition, a, b}, std::move(shape));
}
std::shared_ptr<Tensor> gather(const std::shared_ptr<Tensor> &table,
                               const std::shared_ptr<Tensor> &ids, int axis) {
  if (!table || !ids)
    throw std::invalid_argument("GATHER operand is null");
  axis = normalize_axes(table->shape, std::vector<int>{axis})[0];
  auto res = make_node(Op::GATHER, {table, ids},
                       gather_shape(table->shape, ids->shape, axis));
  res->axis = axis;
  return res;
}
static std::shared_ptr<Tensor> scatter_node(Op op, const std::shared_ptr<Tensor> &table,
                                            const std::shared_ptr<Tensor> &ids,
                                            const std::shared_ptr<Tensor> &values,
                                            int axis) {
  if (!table || !ids || !values)
    throw std::invalid_argument(op_to_str(op) + " operand is null");
  axis = normalize_axes(table->shape, std::vector<int>{axis})[0];
  auto gathered = gather_shape(table->shape, ids->shape, axis);
  if (values->shape != gathered)
    throw std::invalid_argument(op_to_str(op) + " values " + shape_to_str(values->shape) +
                                " must have shape " + shape_to_str(gathered) +
                                ", which gather gives for these ids");
  auto res = make_node(op, {ids, values, table}, table->shape);
  res->axis = axis;
  return res;
}
std::shared_ptr<Tensor> scatter(const std::shared_ptr<Tensor> &table,
                                const std::shared_ptr<Tensor> &ids,
                                const std::shared_ptr<Tensor> &values, int axis) {
  return scatter_node(Op::SCATTER, table, ids, values, axis);
}
std::shared_ptr<Tensor> scatter_add(const std::shared_ptr<Tensor> &table,
                                    const std::shared_ptr<Tensor> &ids,
                                    const std::shared_ptr<Tensor> &values, int axis) {
  return scatter_node(Op::SCATTER_ADD, table, ids, values, axis);
}
static std::shared_ptr<Tensor> along(const std::shared_ptr<Tensor> &vector,
                                     int axis, size_t rank) {
  std::vector<int> shape(rank - static_cast<size_t>(axis), 1);
  shape[0] = vector->shape[0];
  return reshape(vector, std::move(shape));
}
static std::shared_ptr<Tensor> arg_extreme(const std::shared_ptr<Tensor> &a,
                                           ReduceKind kind, int axis,
                                           bool keepdims, const char *name) {
  if (!a)
    throw std::invalid_argument(std::string(name) + ": input is null");
  axis = normalize_axes(a->shape, std::vector<int>{axis})[0];
  const int n = a->shape[axis];
  if (n == 0 || n > max_gather_rows)
    throw std::invalid_argument(std::string(name) + ": axis " +
                                std::to_string(axis) + " of shape " +
                                shape_to_str(a->shape) +
                                " must hold 1 to 2^24 elements");
  auto extreme = reduce(a, kind, std::vector<int>{axis}, true);
  auto hit = where(equal(a, a), equal(a, extreme), tensor(1.0f));
  auto first = where(hit, along(arange(n), axis, a->shape.size()),
                     tensor(std::numeric_limits<float>::infinity()));
  return detach((min)(first, {axis}, keepdims));
}
std::shared_ptr<Tensor> argmax(const std::shared_ptr<Tensor> &a, int axis,
                               bool keepdims) {
  return arg_extreme(a, ReduceKind::Max, axis, keepdims, "argmax");
}
std::shared_ptr<Tensor> argmin(const std::shared_ptr<Tensor> &a, int axis,
                               bool keepdims) {
  return arg_extreme(a, ReduceKind::Min, axis, keepdims, "argmin");
}
static std::shared_ptr<Tensor> scan(const std::shared_ptr<Tensor> &a, int axis, bool reverse) {
  const int n = a->shape[axis];
  auto y = a;
  for (long long k = 1; k < n; k *= 2) {
    const int step = static_cast<int>(k);
    std::vector<std::pair<int, int>> widths(a->shape.size(), {0, 0});
    widths[axis] = reverse ? std::pair{0, step} : std::pair{step, 0};
    auto kept = reverse ? slice(y, axis, step, n) : slice(y, axis, 0, n - step);
    y = y + pad(kept, widths, -0.0f);
  }
  return custom_gradient(y + tensor(0.0f), {a},
                         [axis, reverse, n](const std::vector<TensorPtr> &, const TensorPtr &, const TensorPtr &g) {
                           return std::vector<TensorPtr>{n == 1 ? g : scan(g, axis, !reverse)};
                         });
}
std::shared_ptr<Tensor> cumsum(const std::shared_ptr<Tensor> &a, int axis) {
  if (!a)
    throw std::invalid_argument("cumsum: input is null");
  return scan(a, normalize_axes(a->shape, std::vector<int>{axis})[0], false);
}
std::shared_ptr<Tensor> operator-(const std::shared_ptr<Tensor> &a) {
  return a * tensor(-1.0f);
}

std::shared_ptr<Tensor> exp(const std::shared_ptr<Tensor> &a) {
  return make_unary_op(Op::EXP, a);
}
std::shared_ptr<Tensor> log(const std::shared_ptr<Tensor> &a) {
  return make_unary_op(Op::LOG, a);
}
std::shared_ptr<Tensor> sqrt(const std::shared_ptr<Tensor> &a) {
  return make_unary_op(Op::SQRT, a);
}
std::shared_ptr<Tensor> abs(const std::shared_ptr<Tensor> &a) {
  return make_unary_op(Op::ABS, a);
}
std::shared_ptr<Tensor> tanh(const std::shared_ptr<Tensor> &a) {
  return make_unary_op(Op::TANH, a);
}
std::shared_ptr<Tensor> erf(const std::shared_ptr<Tensor> &a) {
  return make_unary_op(Op::ERF, a);
}
std::shared_ptr<Tensor> pow(const std::shared_ptr<Tensor> &base,
                            const std::shared_ptr<Tensor> &exponent) {
  return make_binary_op(Op::POW, base, exponent);
}
std::shared_ptr<Tensor> pow(const std::shared_ptr<Tensor> &base, float exponent) {
  return make_binary_op(Op::POW, base, tensor(exponent));
}
std::shared_ptr<Tensor> sin(const std::shared_ptr<Tensor> &a) {
  return make_unary_op(Op::SIN, a);
}
std::shared_ptr<Tensor> cos(const std::shared_ptr<Tensor> &a) {
  return make_unary_op(Op::COS, a);
}
std::shared_ptr<Tensor> detach(const std::shared_ptr<Tensor> &a) {
  return make_unary_op(Op::DETACH, a);
}
std::shared_ptr<Tensor> stateless_uniform(const std::shared_ptr<Tensor> &seed,
                                          std::vector<int> shape, std::uint32_t stream) {
  if (checked_numel(operand(seed, "RAND")->shape) != 1)
    throw std::invalid_argument("stateless_uniform: seed " + shape_to_str(seed->shape) +
                                " must hold one element");
  auto res = make_node(Op::RAND, {seed->shape.empty() ? seed : reshape(seed, {})},
                       std::move(shape));
  res->stream = stream;
  return res;
}
TensorPtr cuda_op(CudaOp op, std::vector<TensorPtr> inputs, std::vector<int> output_shape,
                  CustomGradient gradient) {
  kernel_detail::check_cuda_launch("cuda_op", op.source, op.entry, op.grid, op.block, op.shared_bytes);
  const std::string who = "cuda_op " + op.entry + ": ";
  for (size_t i = 0; i < inputs.size(); ++i) {
    if (!inputs[i])
      throw std::invalid_argument(who + "input " + std::to_string(i) + " is null");
    if (inputs[i]->numel() == 0)
      throw std::invalid_argument(who + "input " + std::to_string(i) + " " +
                                  shape_to_str(inputs[i]->shape) + " holds no elements");
  }
  if (std::any_of(output_shape.begin(), output_shape.end(), [](int d) { return d < 1; }))
    throw std::invalid_argument(who + "output shape " + shape_to_str(output_shape) +
                                " needs every dimension to be at least 1");
  checked_numel(output_shape);
  auto res = make_node(Op::CUDA_OP, std::move(inputs), std::move(output_shape));
  res->cuda_op = std::make_shared<const CudaOp>(std::move(op));
  return gradient ? custom_gradient(res, res->src, std::move(gradient)) : res;
}
std::shared_ptr<Tensor> relu(const std::shared_ptr<Tensor> &a) {
  return custom_gradient(make_binary_op(Op::MAXIMUM, a, tensor(0.0f)), {a},
                         [](const std::vector<TensorPtr> &in, const TensorPtr &, const TensorPtr &g) {
                           auto at_most_zero = less(in[0], tensor(0.0f)) + equal(in[0], tensor(0.0f));
                           return std::vector<TensorPtr>{where(at_most_zero, tensor(0.0f), g)};
                         });
}
std::shared_ptr<Tensor> clamp(const std::shared_ptr<Tensor> &a, float lo, float hi) {
  auto y = make_binary_op(Op::MINIMUM, make_binary_op(Op::MAXIMUM, a, tensor(lo)),
                          tensor(hi));
  return custom_gradient(y, {a},
                         [lo, hi](const std::vector<TensorPtr> &in, const TensorPtr &, const TensorPtr &g) {
                           auto inside = less(tensor(lo), in[0]) * less(in[0], tensor(hi));
                           return std::vector<TensorPtr>{where(inside, g, tensor(0.0f))};
                         });
}

std::shared_ptr<Tensor> reshape(const std::shared_ptr<Tensor> &a,
                                std::vector<int> new_shape) {
  const auto &shape = operand(a, "RESHAPE")->shape;
  const std::int64_t numel = a->numel();
  int inferred = -1;
  std::vector<int> known_dims;
  for (size_t i = 0; i < new_shape.size(); i++) {
    if (new_shape[i] == -1) {
      if (inferred >= 0)
        throw std::invalid_argument("reshape to " + shape_to_str(new_shape) +
                                    " infers more than one dimension");
      inferred = static_cast<int>(i);
    } else {
      if (new_shape[i] < 0)
        throw std::invalid_argument("reshape to " + shape_to_str(new_shape) +
                                    " has a negative dimension");
      known_dims.push_back(new_shape[i]);
    }
  }
  if (inferred >= 0) {
    const std::int64_t known = element_count(known_dims);
    if (known == 0 || numel % known != 0 || numel / known > INT_MAX)
      throw std::invalid_argument("cannot reshape " + shape_to_str(shape) +
                                  " to " + shape_to_str(new_shape));
    new_shape[inferred] = static_cast<int>(numel / known);
  }
  if (element_count(new_shape) != numel)
    throw std::invalid_argument("cannot reshape " + shape_to_str(shape) +
                                " (" + std::to_string(numel) +
                                " elements) to " + shape_to_str(new_shape));
  if (new_shape == shape)
    return a;
  return make_node(Op::RESHAPE, {a}, std::move(new_shape));
}

std::shared_ptr<Tensor> flatten(const std::shared_ptr<Tensor> &a,
                                int start_dim) {
  const auto &shape = operand(a, "RESHAPE")->shape;
  int rank = static_cast<int>(shape.size());
  int start = start_dim < 0 ? start_dim + rank : start_dim;
  if (start < 0 || start > std::max(rank - 1, 0))
    throw std::invalid_argument("flatten start " + std::to_string(start_dim) +
                                " is out of range for shape " +
                                shape_to_str(shape));
  std::vector<int> merged(shape.begin(), shape.begin() + start);
  std::int64_t tail = 1;
  for (int d = start; d < rank; d++)
    tail *= shape[d];
  if (tail > INT_MAX)
    throw std::overflow_error("flatten of " + shape_to_str(shape) + " from axis " +
                              std::to_string(start) + " makes a dimension of " +
                              std::to_string(tail) + ", beyond INT_MAX");
  merged.push_back(static_cast<int>(tail));
  return reshape(a, std::move(merged));
}

std::shared_ptr<Tensor> permute(const std::shared_ptr<Tensor> &a,
                                std::vector<int> order) {
  const auto &shape = operand(a, "PERMUTE")->shape;
  int rank = static_cast<int>(shape.size());
  for (int &axis : order)
    if (axis < 0)
      axis += rank;
  auto out = permuted_shape(shape, order);
  bool identity = true;
  for (int d = 0; d < rank; d++)
    identity = identity && order[d] == d;
  if (identity)
    return a;
  auto res = make_node(Op::PERMUTE, {a}, std::move(out));
  res->permutation = std::move(order);
  return res;
}

std::shared_ptr<Tensor> transpose(const std::shared_ptr<Tensor> &a,
                                  int axis0, int axis1) {
  const auto &shape = operand(a, "PERMUTE")->shape;
  int rank = static_cast<int>(shape.size());
  auto axes = normalize_axes(shape, std::vector<int>{axis0});
  int first = axes[0];
  int second = normalize_axes(shape, std::vector<int>{axis1})[0];
  std::vector<int> order(rank);
  std::iota(order.begin(), order.end(), 0);
  std::swap(order[first], order[second]);
  return permute(a, std::move(order));
}

std::shared_ptr<Tensor> expand(const std::shared_ptr<Tensor> &a,
                               std::vector<int> new_shape) {
  const auto &shape = operand(a, "EXPAND")->shape;
  if (broadcast_shape(shape, new_shape) != new_shape)
    throw std::invalid_argument("cannot expand " + shape_to_str(shape) +
                                " to " + shape_to_str(new_shape));
  if (new_shape == shape)
    return a;
  return make_node(Op::EXPAND, {a}, std::move(new_shape));
}

std::shared_ptr<Tensor> slice(const std::shared_ptr<Tensor> &a, int axis,
                              int start, int stop, int step) {
  const auto &shape = operand(a, "SLICE")->shape;
  const int d = normalize_axes(shape, std::vector<int>{axis})[0];
  if (step < 1)
    throw std::invalid_argument("slice step " + std::to_string(step) +
                                " must be positive");
  const long long n = shape[d];
  auto bound = [n](long long i) { return std::clamp(i < 0 ? i + n : i, 0LL, n); };
  const long long first = bound(start), last = bound(stop);
  const int count = first < last ? static_cast<int>((last - first + step - 1) / step) : 0;
  if (count == shape[d])
    return a;
  auto out = shape;
  out[d] = count;
  auto res = make_node(Op::SLICE, {a}, std::move(out));
  res->starts.assign(shape.size(), 0);
  res->steps.assign(shape.size(), 1);
  res->starts[d] = count ? static_cast<int>(first) : 0;
  res->steps[d] = count > 1 ? step : 1;
  return res;
}

std::shared_ptr<Tensor> pad(const std::shared_ptr<Tensor> &a,
                            const std::vector<std::pair<int, int>> &widths, float value) {
  const auto &shape = operand(a, "PAD")->shape;
  if (widths.size() != shape.size())
    throw std::invalid_argument("pad of " + shape_to_str(shape) + " needs " +
                                std::to_string(shape.size()) +
                                " {before, after} pairs, got " +
                                std::to_string(widths.size()));
  std::vector<int> starts, out;
  for (size_t d = 0; d < shape.size(); d++) {
    auto [before, after] = widths[d];
    if (before < 0 || after < 0)
      throw std::invalid_argument("pad widths {" + std::to_string(before) + ", " +
                                  std::to_string(after) + "} on axis " +
                                  std::to_string(d) + " must be nonnegative");
    const long long extent = static_cast<long long>(shape[d]) + before + after;
    if (extent > INT_MAX)
      throw std::overflow_error("pad makes axis " + std::to_string(d) + " of " +
                                shape_to_str(shape) + " " + std::to_string(extent) +
                                " long, beyond INT_MAX");
    starts.push_back(before);
    out.push_back(static_cast<int>(extent));
  }
  if (out == shape)
    return a;
  check_pad(shape, starts, out);
  auto res = make_node(Op::PAD, {a}, std::move(out));
  res->starts = std::move(starts);
  res->const_value = value;
  return res;
}

std::shared_ptr<Tensor> concat(const std::vector<std::shared_ptr<Tensor>> &tensors,
                               int axis) {
  if (tensors.empty())
    throw std::invalid_argument("concat needs at least one tensor");
  for (const auto &t : tensors)
    operand(t, "concat");
  const auto &first = tensors[0]->shape;
  const int d = normalize_axes(first, std::vector<int>{axis})[0];
  long long total = 0;
  for (const auto &t : tensors) {
    bool same = t->shape.size() == first.size();
    for (size_t k = 0; same && k < first.size(); k++)
      same = static_cast<int>(k) == d || t->shape[k] == first[k];
    if (!same)
      throw std::invalid_argument("concat along axis " + std::to_string(d) + " of " +
                                  shape_to_str(first) + " and " + shape_to_str(t->shape) +
                                  " needs equal ranks and equal extents off that axis");
    total += t->shape[d];
  }
  if (total > INT_MAX)
    throw std::overflow_error("concat makes axis " + std::to_string(d) + " " +
                              std::to_string(total) + " long, beyond INT_MAX");
  std::shared_ptr<Tensor> result;
  int offset = 0;
  for (const auto &t : tensors) {
    const int n = t->shape[d];
    if (n == 0)
      continue;
    std::vector<std::pair<int, int>> widths(first.size(), {0, 0});
    widths[d] = {offset, static_cast<int>(total) - offset - n};
    auto part = pad(t, widths, -0.0f);
    result = result ? result + part : part;
    offset += n;
  }
  return result ? result : tensors[0];
}

std::shared_ptr<Tensor> stack(const std::vector<std::shared_ptr<Tensor>> &tensors,
                              int axis) {
  if (tensors.empty())
    throw std::invalid_argument("stack needs at least one tensor");
  for (const auto &t : tensors)
    operand(t, "stack");
  const auto &first = tensors[0]->shape;
  const int rank = static_cast<int>(first.size()) + 1;
  const int d = axis < 0 ? axis + rank : axis;
  if (d < 0 || d >= rank)
    throw std::invalid_argument("stack axis " + std::to_string(axis) +
                                " is out of range for the rank " + std::to_string(rank) +
                                " result of stacking " + shape_to_str(first));
  auto shape = first;
  shape.insert(shape.begin() + d, 1);
  std::vector<std::shared_ptr<Tensor>> parts;
  for (const auto &t : tensors) {
    if (t->shape != first)
      throw std::invalid_argument("stack needs equal shapes, got " + shape_to_str(first) +
                                  " and " + shape_to_str(t->shape));
    parts.push_back(reshape(t, shape));
  }
  return concat(parts, d);
}

std::vector<std::shared_ptr<Tensor>> split(const std::shared_ptr<Tensor> &a,
                                           const std::vector<int> &sizes, int axis) {
  const auto &shape = operand(a, "split")->shape;
  const int d = normalize_axes(shape, std::vector<int>{axis})[0];
  long long total = 0;
  for (int size : sizes) {
    if (size < 0)
      throw std::invalid_argument("split sizes " + shape_to_str(sizes) +
                                  " must be nonnegative");
    total += size;
  }
  if (total != shape[d])
    throw std::invalid_argument("split sizes " + shape_to_str(sizes) + " sum to " +
                                std::to_string(total) + ", not the " +
                                std::to_string(shape[d]) + " elements on axis " +
                                std::to_string(d) + " of " + shape_to_str(shape));
  std::vector<std::shared_ptr<Tensor>> parts;
  int start = 0;
  for (int size : sizes) {
    parts.push_back(slice(a, d, start, start + size));
    start += size;
  }
  return parts;
}

std::vector<std::shared_ptr<Tensor>> split(const std::shared_ptr<Tensor> &a, int size,
                                           int axis) {
  const auto &shape = operand(a, "split")->shape;
  const int d = normalize_axes(shape, std::vector<int>{axis})[0];
  const int n = shape[d];
  if (size < 0 || (size == 0 && n != 0))
    throw std::invalid_argument("split size " + std::to_string(size) +
                                " must be positive for the " + std::to_string(n) +
                                " elements on axis " + std::to_string(d));
  std::vector<int> sizes;
  for (long long start = 0; start < n; start += size)
    sizes.push_back(static_cast<int>(std::min<long long>(size, n - start)));
  if (sizes.empty())
    sizes.push_back(0);
  return split(a, sizes, d);
}
