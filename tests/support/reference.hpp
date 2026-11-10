#ifndef INTELLECT_TESTS_REFERENCE_HPP
#define INTELLECT_TESTS_REFERENCE_HPP

// Independent numeric reference: computes shapes and indices without library helpers.

#include "frontend/tensor.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

struct HostTensor {
  std::vector<int> shape;
  std::vector<float> values;
};

inline size_t host_count(const std::vector<int> &shape) {
  size_t n = 1;
  for (int d : shape)
    n *= static_cast<size_t>(d);
  return n;
}

// Advances coord through shape in row-major order; false after the last one.
inline bool host_next(std::vector<int> &coord, const std::vector<int> &shape) {
  for (size_t i = coord.size(); i-- > 0;) {
    if (++coord[i] < shape[i])
      return true;
    coord[i] = 0;
  }
  return false;
}

// Visits every coordinate of shape, none when it has a zero dimension.
template <class F>
inline void host_each(const std::vector<int> &shape, F &&visit) {
  if (host_count(shape) == 0)
    return;
  std::vector<int> coord(shape.size(), 0);
  do
    visit(coord);
  while (host_next(coord, shape));
}

inline size_t host_offset(const std::vector<int> &coord,
                          const std::vector<int> &shape) {
  size_t offset = 0;
  for (size_t i = 0; i < shape.size(); i++)
    offset = offset * static_cast<size_t>(shape[i]) +
             static_cast<size_t>(coord[i]);
  return offset;
}

// Offset in t of the trailing dimensions of a (possibly longer) coordinate,
// reading index 0 along t's size-1 dimensions.
inline size_t host_broadcast_offset(const HostTensor &t,
                                    const std::vector<int> &coord) {
  size_t skip = coord.size() - t.shape.size();
  std::vector<int> own(t.shape.size());
  for (size_t i = 0; i < own.size(); i++)
    own[i] = t.shape[i] == 1 ? 0 : coord[skip + i];
  return host_offset(own, t.shape);
}

inline float host_at_broadcast(const HostTensor &t,
                               const std::vector<int> &coord) {
  return t.values[host_broadcast_offset(t, coord)];
}

inline std::vector<int> host_broadcast_shape(const std::vector<int> &a,
                                             const std::vector<int> &b) {
  size_t rank = a.size() > b.size() ? a.size() : b.size();
  std::vector<int> out(rank);
  for (size_t i = 0; i < rank; i++) {
    int da = i < rank - a.size() ? 1 : a[i - (rank - a.size())];
    int db = i < rank - b.size() ? 1 : b[i - (rank - b.size())];
    if (da != db && da != 1 && db != 1)
      throw std::invalid_argument("host reference: shapes do not broadcast");
    out[i] = da == 1 ? db : da;
  }
  return out;
}

inline HostTensor host_binary(char op, const HostTensor &a, const HostTensor &b) {
  HostTensor out{host_broadcast_shape(a.shape, b.shape), {}};
  out.values.resize(host_count(out.shape));
  host_each(out.shape, [&](const std::vector<int> &coord) {
    float x = host_at_broadcast(a, coord), y = host_at_broadcast(b, coord);
    float r = 0;
    switch (op) {
    case '+': r = x + y; break;
    case '-': r = x - y; break;
    case '*': r = x * y; break;
    case '/': r = x / y; break;
    // MAXIMUM keeps x when it is greater or NaN and otherwise takes y.
    case 'M': r = x > y || x != x ? x : y; break;
    case '<': r = x < y ? 1.0f : 0.0f; break;
    default: throw std::invalid_argument("host reference: unknown op");
    }
    out.values[host_offset(coord, out.shape)] = r;
  });
  return out;
}

inline HostTensor host_where(const HostTensor &condition, const HostTensor &a, const HostTensor &b) {
  HostTensor out{host_broadcast_shape(condition.shape, host_broadcast_shape(a.shape, b.shape)), {}};
  out.values.resize(host_count(out.shape));
  host_each(out.shape, [&](const std::vector<int> &coord) {
    out.values[host_offset(coord, out.shape)] = host_at_broadcast(condition, coord) != 0.0f
                                                    ? host_at_broadcast(a, coord)
                                                    : host_at_broadcast(b, coord);
  });
  return out;
}

inline HostTensor host_scalar(float value) { return {{}, {value}}; }

inline bool host_matches(float got, float want, float tolerance) {
  if (std::isnan(want))
    return std::isnan(got);
  if (tolerance == 0 || std::isinf(want))
    return std::bit_cast<uint32_t>(got) == std::bit_cast<uint32_t>(want);
  double scale = std::max(1.0, std::fabs(static_cast<double>(want)));
  return std::fabs(static_cast<double>(got) - want) <= tolerance * scale;
}

// NaN in either operand gives NaN; on a tie the right-hand value wins, so
// min(+0, -0) is -0 and min(-0, +0) is +0.
inline float host_min(float acc, float value) {
  if (std::isnan(acc) || std::isnan(value))
    return std::numeric_limits<float>::quiet_NaN();
  return acc < value ? acc : value;
}

inline float host_max(float acc, float value) {
  if (std::isnan(acc) || std::isnan(value))
    return std::numeric_limits<float>::quiet_NaN();
  return acc > value ? acc : value;
}

// Default and Fast add a C or LLVM sum or mean of at least 32 terms over
// trailing axes in 8 lanes, unless its terms call the math library, which the
// cases that call it cover with their tolerance. Written out rather than read
// from the planner, so tests compare two answers. host_reduce adds that way
// while a HostSplitSums is alive.
inline bool host_split_sums = false;
struct HostSplitSums {
  bool saved = host_split_sums;
  HostSplitSums() { host_split_sums = true; }
  ~HostSplitSums() { host_split_sums = saved; }
  HostSplitSums(const HostSplitSums &) = delete;
  HostSplitSums &operator=(const HostSplitSums &) = delete;
};

// Term r adds into lane r % 8 from +0; lane j + half then adds into lane j
// for half = 4, 2 and 1 (docs/operations.md#reductions).
inline float host_split_sum(const std::vector<float> &terms) {
  float lanes[8] = {};
  for (size_t r = 0; r < terms.size(); r++)
    lanes[r % 8] = lanes[r % 8] + terms[r];
  for (int half = 4; half > 0; half /= 2)
    for (int j = 0; j < half; j++)
      lanes[j] = lanes[j] + lanes[j + half];
  return lanes[0];
}

// axes must be sorted, unique and nonnegative. The reduced coordinates are
// visited in row-major order; Sum starts from +0, Mean divides the final sum
// by float(R), and Min/Max start from the first element. Under HostSplitSums,
// a sum or mean of at least 32 terms over a run of axes followed only by axes
// of 1 adds them as host_split_sum does.
inline HostTensor host_reduce(const HostTensor &a, ReduceKind kind,
                              const std::vector<int> &axes, bool keepdims) {
  if (axes.empty())
    return a;
  std::vector<bool> reduced(a.shape.size(), false);
  for (int axis : axes)
    reduced.at(static_cast<size_t>(axis)) = true;
  std::vector<int> kept_shape, reduced_shape, out_shape;
  for (size_t i = 0; i < a.shape.size(); i++) {
    if (reduced[i]) {
      reduced_shape.push_back(a.shape[i]);
      if (keepdims)
        out_shape.push_back(1);
    } else {
      kept_shape.push_back(a.shape[i]);
      out_shape.push_back(a.shape[i]);
    }
  }
  size_t r = host_count(reduced_shape);
  HostTensor out{out_shape, std::vector<float>(host_count(out_shape))};
  if (r == 0 && !out.values.empty() &&
      (kind == ReduceKind::Min || kind == ReduceKind::Max))
    throw std::invalid_argument("host reference: min/max of nothing");
  bool trailing = true;
  for (size_t i = 0, seen = 0; i < a.shape.size(); i++) {
    seen += reduced[i];
    if (seen && seen < axes.size() && !reduced[i])
      trailing = false;
    if (seen == axes.size() && !reduced[i] && a.shape[i] != 1)
      trailing = false;
  }
  const bool split = host_split_sums && r >= 32 && trailing &&
                     (kind == ReduceKind::Sum || kind == ReduceKind::Mean);
  size_t next = 0;
  host_each(kept_shape, [&](const std::vector<int> &kept) {
    float acc = 0.0f;
    bool first = true;
    std::vector<int> full(a.shape.size());
    std::vector<float> terms;
    auto combine = [&](const std::vector<int> &red) {
      for (size_t i = 0, k = 0, j = 0; i < a.shape.size(); i++)
        full[i] = reduced[i] ? red[j++] : kept[k++];
      float v = a.values[host_offset(full, a.shape)];
      if (kind == ReduceKind::Min || kind == ReduceKind::Max) {
        acc = first ? v : kind == ReduceKind::Min ? host_min(acc, v)
                                                  : host_max(acc, v);
      } else if (split) {
        terms.push_back(v);
      } else {
        acc = acc + v;
      }
      first = false;
    };
    host_each(reduced_shape, combine);
    if (split)
      acc = host_split_sum(terms);
    if (kind == ReduceKind::Mean) {
      volatile float count = static_cast<float>(r);
      acc = acc / count;
    }
    out.values[next++] = acc;
  });
  return out;
}

inline HostTensor host_reduce_all(const HostTensor &a, ReduceKind kind,
                                  bool keepdims = false) {
  std::vector<int> axes;
  for (size_t i = 0; i < a.shape.size(); i++)
    axes.push_back(static_cast<int>(i));
  return host_reduce(a, kind, axes, keepdims);
}

// NumPy matmul: K products summed from +0 in increasing k, each product
// rounded to float before the add.
inline HostTensor host_matmul(const HostTensor &a, const HostTensor &b) {
  if (a.shape.empty() || b.shape.empty())
    throw std::invalid_argument("host reference: matmul of a scalar");
  bool a_vec = a.shape.size() == 1, b_vec = b.shape.size() == 1;
  std::vector<int> as = a_vec ? std::vector<int>{1, a.shape[0]} : a.shape;
  std::vector<int> bs = b_vec ? std::vector<int>{b.shape[0], 1} : b.shape;
  int m = as[as.size() - 2], k = as.back(), k2 = bs[bs.size() - 2],
      n = bs.back();
  if (k != k2)
    throw std::invalid_argument("host reference: matmul K mismatch");
  std::vector<int> a_batch(as.begin(), as.end() - 2),
      b_batch(bs.begin(), bs.end() - 2);
  std::vector<int> batch = host_broadcast_shape(a_batch, b_batch);
  std::vector<int> out_shape = batch;
  if (!a_vec)
    out_shape.push_back(m);
  if (!b_vec)
    out_shape.push_back(n);
  HostTensor out{out_shape, std::vector<float>(host_count(out_shape))};
  HostTensor av{as, a.values}, bv{bs, b.values};
  size_t next = 0;
  host_each(batch, [&](const std::vector<int> &bc) {
    // Only batch dimensions broadcast, so each matrix is contiguous from its origin.
    std::vector<int> origin = bc;
    origin.insert(origin.end(), {0, 0});
    const float *ab = av.values.data() + host_broadcast_offset(av, origin);
    const float *bb = bv.values.data() + host_broadcast_offset(bv, origin);
    for (int i = 0; i < m; i++)
      for (int j = 0; j < n; j++) {
        float acc = 0.0f;
        for (int p = 0; p < k; p++) {
          volatile float product = ab[size_t(i) * k + p] * bb[size_t(p) * n + j];
          acc = acc + product;
        }
        out.values[next++] = acc;
      }
  });
  return out;
}

// Output axis d is input axis order[d].
inline HostTensor host_permute(const HostTensor &a, const std::vector<int> &order) {
  HostTensor out{std::vector<int>(order.size()), {}};
  for (size_t d = 0; d < order.size(); d++)
    out.shape[d] = a.shape[order[d]];
  std::vector<int> source(order.size());
  host_each(out.shape, [&](const std::vector<int> &coord) {
    for (size_t d = 0; d < order.size(); d++)
      source[order[d]] = coord[d];
    out.values.push_back(a.values[host_offset(source, a.shape)]);
  });
  return out;
}

// a[start:stop:step] on axis with Python's negative-index and clamping rules.
inline HostTensor host_slice(const HostTensor &a, int axis, int start, int stop, int step) {
  const long long n = a.shape[axis];
  auto bound = [n](long long i) { return std::min(std::max(i < 0 ? i + n : i, 0LL), n); };
  std::vector<int> picked;
  for (long long i = bound(start); i < bound(stop); i += step)
    picked.push_back(static_cast<int>(i));
  HostTensor out{a.shape, {}};
  out.shape[axis] = static_cast<int>(picked.size());
  host_each(out.shape, [&](const std::vector<int> &coord) {
    std::vector<int> source = coord;
    source[axis] = picked[coord[axis]];
    out.values.push_back(a.values[host_offset(source, a.shape)]);
  });
  return out;
}

// A slice's gradient: upstream where the slice read shape, +0 elsewhere.
inline HostTensor host_unslice(const HostTensor &upstream, const std::vector<int> &shape,
                               int axis, int start, int stop, int step) {
  HostTensor offsets{shape, {}};
  for (size_t i = 0; i < host_count(shape); i++)
    offsets.values.push_back(static_cast<float>(i));
  const auto picked = host_slice(offsets, axis, start, stop, step);
  HostTensor out{shape, std::vector<float>(host_count(shape), 0.0f)};
  for (size_t i = 0; i < picked.values.size(); i++)
    out.values[static_cast<size_t>(picked.values[i])] = upstream.values[i];
  return out;
}

// widths[d] = {before, after} copies of fill around axis d.
inline HostTensor host_pad(const HostTensor &a, const std::vector<std::pair<int, int>> &widths,
                           float fill) {
  HostTensor out{a.shape, {}};
  for (size_t d = 0; d < widths.size(); d++)
    out.shape[d] += widths[d].first + widths[d].second;
  host_each(out.shape, [&](const std::vector<int> &coord) {
    std::vector<int> source(coord.size());
    bool inside = true;
    for (size_t d = 0; d < coord.size(); d++) {
      source[d] = coord[d] - widths[d].first;
      inside = inside && source[d] >= 0 && source[d] < a.shape[d];
    }
    out.values.push_back(inside ? a.values[host_offset(source, a.shape)] : fill);
  });
  return out;
}

// The parts laid end to end along axis, copied bit for bit.
inline HostTensor host_concat(const std::vector<HostTensor> &parts, int axis) {
  HostTensor out{parts.at(0).shape, {}};
  out.shape[axis] = 0;
  for (const auto &part : parts)
    out.shape[axis] += part.shape[axis];
  host_each(out.shape, [&](const std::vector<int> &coord) {
    std::vector<int> source = coord;
    size_t part = 0;
    while (source[axis] >= parts[part].shape[axis])
      source[axis] -= parts[part++].shape[axis];
    out.values.push_back(parts[part].values[host_offset(source, parts[part].shape)]);
  });
  return out;
}

inline bool host_valid_id(float id, int rows) {
  return id >= 0.0f && id < static_cast<float>(rows) && std::floor(id) == id;
}

inline HostTensor host_gather(const HostTensor &table, const HostTensor &ids, int axis,
                              float invalid = std::numeric_limits<float>::quiet_NaN()) {
  const size_t a = static_cast<size_t>(axis), rank = ids.shape.size();
  HostTensor out{{table.shape.begin(), table.shape.begin() + axis}, {}};
  out.shape.insert(out.shape.end(), ids.shape.begin(), ids.shape.end());
  out.shape.insert(out.shape.end(), table.shape.begin() + axis + 1, table.shape.end());
  std::vector<int> source(table.shape.size());
  host_each(out.shape, [&](const std::vector<int> &coord) {
    std::vector<int> at(coord.begin() + axis, coord.begin() + axis + rank);
    float id = ids.values[host_offset(at, ids.shape)];
    if (!host_valid_id(id, table.shape[a])) {
      out.values.push_back(invalid);
      return;
    }
    for (size_t d = 0; d < source.size(); d++)
      source[d] = d < a ? coord[d] : d == a ? static_cast<int>(id) : coord[d - 1 + rank];
    out.values.push_back(table.values[host_offset(source, table.shape)]);
  });
  return out;
}

// Applies the positions one after another in row-major order over ids, rather
// than per table element as the kernels do.
inline HostTensor host_scatter(HostTensor table, const HostTensor &ids,
                               const HostTensor &values, int axis, bool add) {
  const size_t a = static_cast<size_t>(axis), rank = ids.shape.size();
  std::vector<int> target(table.shape.size());
  host_each(values.shape, [&](const std::vector<int> &coord) {
    std::vector<int> at(coord.begin() + axis, coord.begin() + axis + rank);
    float id = ids.values[host_offset(at, ids.shape)];
    if (!host_valid_id(id, table.shape[a]))
      return;
    for (size_t d = 0; d < target.size(); d++)
      target[d] = d < a ? coord[d] : d == a ? static_cast<int>(id) : coord[d - 1 + rank];
    float &element = table.values[host_offset(target, table.shape)];
    float value = values.values[host_offset(coord, values.shape)];
    element = add ? element + value : value;
  });
  return table;
}

// Skips an id that differs from the row instead of adding +0, so a kernel that
// matches it shows the dense where+sum form equals the owner-computes sum.
inline HostTensor host_scatter_add(const HostTensor &ids, const HostTensor &values,
                                   int axis, int rows) {
  const size_t a = static_cast<size_t>(axis), rank = ids.shape.size();
  HostTensor out{{values.shape.begin(), values.shape.begin() + axis}, {}};
  out.shape.push_back(rows);
  out.shape.insert(out.shape.end(), values.shape.begin() + axis + rank, values.shape.end());
  std::vector<int> source(values.shape.size());
  host_each(out.shape, [&](const std::vector<int> &coord) {
    float acc = 0.0f;
    size_t p = 0;
    host_each(ids.shape, [&](const std::vector<int> &position) {
      if (ids.values[p++] != static_cast<float>(coord[a]))
        return;
      for (size_t d = 0; d < source.size(); d++)
        source[d] = d < a ? coord[d] : d < a + rank ? position[d - a] : coord[d - rank + 1];
      acc = acc + values.values[host_offset(source, values.shape)];
    });
    out.values.push_back(acc);
  });
  return out;
}

// Row r holds the flat offsets that output r of a reduction over axis combines.
inline std::vector<std::vector<size_t>> host_rows(const std::vector<int> &shape, int axis) {
  size_t outer = 1, inner = 1, n = static_cast<size_t>(shape[axis]);
  for (int d = 0; d < axis; d++)
    outer *= static_cast<size_t>(shape[d]);
  for (size_t d = static_cast<size_t>(axis) + 1; d < shape.size(); d++)
    inner *= static_cast<size_t>(shape[d]);
  std::vector<std::vector<size_t>> rows;
  for (size_t o = 0; o < outer; o++)
    for (size_t i = 0; i < inner; i++) {
      rows.emplace_back();
      for (size_t k = 0; k < n; k++)
        rows.back().push_back((o * n + k) * inner + i);
    }
  return rows;
}

inline double host_row_max(const HostTensor &x, const std::vector<size_t> &row) {
  double m = -std::numeric_limits<double>::infinity();
  for (size_t i : row)
    if (std::isnan(x.values[i]) || x.values[i] > m)
      m = x.values[i];
  return m;
}

inline double host_exp_sum(const HostTensor &x, const std::vector<size_t> &row, double shift) {
  double total = 0;
  for (size_t i : row)
    total += std::exp(x.values[i] - shift);
  return total;
}

inline HostTensor host_softmax(const HostTensor &x, int axis, bool log) {
  HostTensor out{x.shape, std::vector<float>(x.values.size())};
  for (const auto &row : host_rows(x.shape, axis)) {
    double m = host_row_max(x, row), total = host_exp_sum(x, row, m);
    for (size_t i : row) {
      double shifted = x.values[i] - m;
      out.values[i] = static_cast<float>(log ? shifted - std::log(total) : std::exp(shifted) / total);
    }
  }
  return out;
}

inline HostTensor host_softmax_grad(const HostTensor &x, const HostTensor &w, int axis, bool log) {
  HostTensor out{x.shape, std::vector<float>(x.values.size())};
  for (const auto &row : host_rows(x.shape, axis)) {
    double m = host_row_max(x, row), total = host_exp_sum(x, row, m), dot = 0, sum = 0;
    for (size_t i : row) {
      dot += w.values[i] * (std::exp(x.values[i] - m) / total);
      sum += w.values[i];
    }
    for (size_t i : row) {
      double y = std::exp(x.values[i] - m) / total;
      out.values[i] = static_cast<float>(log ? w.values[i] - y * sum : y * (w.values[i] - dot));
    }
  }
  return out;
}

inline double host_logsumexp_row(const HostTensor &x, const std::vector<size_t> &row) {
  double m = host_row_max(x, row), shift = std::isinf(m) ? 0.0 : m;
  return std::log(host_exp_sum(x, row, shift)) + shift;
}

inline HostTensor host_logsumexp(const HostTensor &x, int axis, bool keepdims) {
  HostTensor out{x.shape, {}};
  if (keepdims)
    out.shape[axis] = 1;
  else
    out.shape.erase(out.shape.begin() + axis);
  auto rows = host_rows(x.shape, axis);
  out.values.resize(rows.size());
  for (size_t r = 0; r < rows.size(); r++)
    out.values[r] = static_cast<float>(host_logsumexp_row(x, rows[r]));
  return out;
}

inline HostTensor host_logsumexp_grad(const HostTensor &x, const HostTensor &w, int axis) {
  HostTensor out{x.shape, std::vector<float>(x.values.size())};
  auto rows = host_rows(x.shape, axis);
  for (size_t r = 0; r < rows.size(); r++) {
    double total = host_logsumexp_row(x, rows[r]);
    for (size_t i : rows[r])
      out.values[i] = static_cast<float>(w.values[r] * std::exp(x.values[i] - total));
  }
  return out;
}

// One spatial axis of a 2D window op as PyTorch describes it: output o reads
// input index o * stride - padding + j * dilation for j < kernel.
struct HostAxis {
  int kernel, stride = 1, padding = 0, dilation = 1;
  bool ceil_mode = false;
  // PyTorch's pooling_output_shape, which conv2d shares without ceil_mode.
  int out(int size) const {
    long long span = size + 2LL * padding - static_cast<long long>(dilation) * (kernel - 1) - 1 +
                     (ceil_mode ? stride - 1 : 0);
    long long n = (span < 0 ? -((-span + stride - 1) / stride) : span / stride) + 1;
    if (ceil_mode && (n - 1) * stride >= size + padding)
      n--;
    return static_cast<int>(n);
  }
};

// conv2d's taps body: for each of the group's input channels, its kernel
// positions' products added in row-major order starting from the first
// product; those channel totals summed from +0 in channel order; then the
// bias. Padding reads +0. The axes' kernels are the weight's [kH, kW].
inline HostTensor host_conv2d_by_taps(const HostTensor &x, const HostTensor &w, const HostTensor *bias,
                                      const HostAxis &ah, const HostAxis &aw, int groups) {
  const int n = x.shape[0], c = x.shape[1], h = x.shape[2], wd = x.shape[3];
  const int o = w.shape[0], cg = w.shape[1];
  const int oh = ah.out(h), ow = aw.out(wd);
  HostTensor out{{n, o, oh, ow}, std::vector<float>(host_count({n, o, oh, ow}))};
  size_t next = 0;
  for (int b = 0; b < n; b++)
    for (int f = 0; f < o; f++)
      for (int y = 0; y < oh; y++)
        for (int z = 0; z < ow; z++) {
          float acc = 0.0f;
          for (int k = 0; k < cg; k++) {
            const int ch = f / (o / groups) * cg + k;
            float taps = 0.0f;
            for (int i = 0; i < ah.kernel; i++)
              for (int j = 0; j < aw.kernel; j++) {
                int ih = y * ah.stride - ah.padding + i * ah.dilation;
                int iw = z * aw.stride - aw.padding + j * aw.dilation;
                float input = ih < 0 || ih >= h || iw < 0 || iw >= wd
                                  ? 0.0f
                                  : x.values[((size_t(b) * c + ch) * h + ih) * wd + iw];
                volatile float product = input * w.values[((size_t(f) * cg + k) * ah.kernel + i) * aw.kernel + j];
                taps = i == 0 && j == 0 ? product : taps + product;
              }
            acc = acc + taps;
          }
          out.values[next++] = bias ? acc + bias->values[f] : acc;
        }
  return out;
}

// conv2d's matmul body: for each kernel position in row-major order, the
// group's channel products summed from +0 in channel order; the positions
// added left to right; then the bias. Padding reads +0.
inline HostTensor host_conv2d_by_matmul(const HostTensor &x, const HostTensor &w, const HostTensor *bias,
                                        const HostAxis &ah, const HostAxis &aw, int groups) {
  const int n = x.shape[0], c = x.shape[1], h = x.shape[2], wd = x.shape[3];
  const int o = w.shape[0], cg = w.shape[1];
  const int oh = ah.out(h), ow = aw.out(wd);
  HostTensor out{{n, o, oh, ow}, std::vector<float>(host_count({n, o, oh, ow}))};
  size_t next = 0;
  for (int b = 0; b < n; b++)
    for (int f = 0; f < o; f++)
      for (int y = 0; y < oh; y++)
        for (int z = 0; z < ow; z++) {
          float acc = 0.0f;
          for (int i = 0; i < ah.kernel; i++)
            for (int j = 0; j < aw.kernel; j++) {
              float term = 0.0f;
              for (int k = 0; k < cg; k++) {
                int ch = f / (o / groups) * cg + k;
                int ih = y * ah.stride - ah.padding + i * ah.dilation;
                int iw = z * aw.stride - aw.padding + j * aw.dilation;
                float input = ih < 0 || ih >= h || iw < 0 || iw >= wd
                                  ? 0.0f
                                  : x.values[((size_t(b) * c + ch) * h + ih) * wd + iw];
                volatile float product = w.values[((size_t(f) * cg + k) * ah.kernel + i) * aw.kernel + j] * input;
                term = term + product;
              }
              acc = i == 0 && j == 0 ? term : acc + term;
            }
          out.values[next++] = bias ? acc + bias->values[f] : acc;
        }
  return out;
}

inline HostTensor host_narrow(std::vector<int> shape, const std::vector<double> &values) {
  HostTensor t{std::move(shape), {}};
  for (double v : values)
    t.values.push_back(static_cast<float>(v));
  return t;
}

// Gradients of sum(conv2d(x, w, b) * g), accumulated in double. The cases
// that use them hold values whose sums are exact in float32 in any order.
struct HostConvGrads {
  HostTensor input, weight, bias;
};
inline HostConvGrads host_conv2d_grads(const HostTensor &x, const HostTensor &w, const HostTensor &g,
                                       const HostAxis &ah, const HostAxis &aw, int groups) {
  const int n = x.shape[0], c = x.shape[1], h = x.shape[2], wd = x.shape[3];
  const int o = w.shape[0], cg = w.shape[1], kh = w.shape[2], kw = w.shape[3];
  const int oh = g.shape[2], ow = g.shape[3];
  std::vector<double> dx(x.values.size()), dw(w.values.size()), db(static_cast<size_t>(o));
  for (int b = 0; b < n; b++)
    for (int f = 0; f < o; f++)
      for (int y = 0; y < oh; y++)
        for (int z = 0; z < ow; z++) {
          double up = g.values[((size_t(b) * o + f) * oh + y) * ow + z];
          db[f] += up;
          for (int i = 0; i < kh; i++)
            for (int j = 0; j < kw; j++)
              for (int k = 0; k < cg; k++) {
                int ih = y * ah.stride - ah.padding + i * ah.dilation;
                int iw = z * aw.stride - aw.padding + j * aw.dilation;
                if (ih < 0 || ih >= h || iw < 0 || iw >= wd)
                  continue;
                size_t xi = ((size_t(b) * c + f / (o / groups) * cg + k) * h + ih) * wd + iw;
                size_t wi = ((size_t(f) * cg + k) * kh + i) * kw + j;
                dx[xi] += up * w.values[wi];
                dw[wi] += up * x.values[xi];
              }
        }
  return {host_narrow(x.shape, dx), host_narrow(w.shape, dw), host_narrow({o}, db)};
}

// PyTorch's max_pool2d: each window starts at -inf on its first input
// position, and a greater value or a NaN takes over. Padding is never read.
// Returns the output and the flat input index each window chose.
inline std::pair<HostTensor, std::vector<size_t>> host_max_pool2d(const HostTensor &x, HostAxis ah,
                                                                  HostAxis aw) {
  const int n = x.shape[0] * x.shape[1], h = x.shape[2], wd = x.shape[3];
  const int oh = ah.out(h), ow = aw.out(wd);
  HostTensor out{{x.shape[0], x.shape[1], oh, ow}, {}};
  std::vector<size_t> chosen;
  for (int p = 0; p < n; p++)
    for (int y = 0; y < oh; y++)
      for (int z = 0; z < ow; z++) {
        int h0 = y * ah.stride - ah.padding, w0 = z * aw.stride - aw.padding;
        int h1 = std::min(h0 + (ah.kernel - 1) * ah.dilation + 1, h);
        int w1 = std::min(w0 + (aw.kernel - 1) * aw.dilation + 1, wd);
        while (h0 < 0)
          h0 += ah.dilation;
        while (w0 < 0)
          w0 += aw.dilation;
        size_t best = (size_t(p) * h + h0) * wd + w0;
        float top = -std::numeric_limits<float>::infinity();
        for (int ih = h0; ih < h1; ih += ah.dilation)
          for (int iw = w0; iw < w1; iw += aw.dilation) {
            size_t at = (size_t(p) * h + ih) * wd + iw;
            if (x.values[at] > top || std::isnan(x.values[at])) {
              top = x.values[at];
              best = at;
            }
          }
        out.values.push_back(top);
        chosen.push_back(best);
      }
  return {out, chosen};
}

inline HostTensor host_max_pool2d_grad(const HostTensor &x, const HostTensor &g, HostAxis ah,
                                       HostAxis aw) {
  HostTensor dx{x.shape, std::vector<float>(x.values.size(), 0.0f)};
  auto chosen = host_max_pool2d(x, ah, aw).second;
  for (size_t i = 0; i < chosen.size(); i++)
    dx.values[chosen[i]] += g.values[i];
  return dx;
}

// PyTorch's avg_pool2d: a float sum from +0 over the window's input positions
// in row-major order, divided by the window's size within the padded input
// (count_include_pad) or within the input.
struct HostAvgWindow {
  int h0, h1, w0, w1, divisor;
};
inline HostAvgWindow host_avg_window(int y, int z, int h, int wd, HostAxis ah, HostAxis aw,
                                     bool count_include_pad) {
  int h0 = y * ah.stride - ah.padding, w0 = z * aw.stride - aw.padding;
  int h1 = std::min(h0 + ah.kernel, h + ah.padding), w1 = std::min(w0 + aw.kernel, wd + aw.padding);
  int padded = (h1 - h0) * (w1 - w0);
  h0 = std::max(h0, 0);
  w0 = std::max(w0, 0);
  h1 = std::min(h1, h);
  w1 = std::min(w1, wd);
  return {h0, h1, w0, w1, count_include_pad ? padded : (h1 - h0) * (w1 - w0)};
}

inline HostTensor host_avg_pool2d(const HostTensor &x, HostAxis ah, HostAxis aw,
                                  bool count_include_pad) {
  const int n = x.shape[0] * x.shape[1], h = x.shape[2], wd = x.shape[3];
  const int oh = ah.out(h), ow = aw.out(wd);
  HostTensor out{{x.shape[0], x.shape[1], oh, ow}, {}};
  for (int p = 0; p < n; p++)
    for (int y = 0; y < oh; y++)
      for (int z = 0; z < ow; z++) {
        auto win = host_avg_window(y, z, h, wd, ah, aw, count_include_pad);
        float total = 0.0f;
        for (int ih = win.h0; ih < win.h1; ih++)
          for (int iw = win.w0; iw < win.w1; iw++)
            total = total + x.values[(size_t(p) * h + ih) * wd + iw];
        out.values.push_back(total / static_cast<float>(win.divisor));
      }
  return out;
}

// Each input position adds g / divisor for every window that averages it, in
// double. The cases that use it make every quotient and sum exact in float32.
inline HostTensor host_avg_pool2d_grad(const HostTensor &x, const HostTensor &g, HostAxis ah,
                                       HostAxis aw, bool count_include_pad) {
  const int n = x.shape[0] * x.shape[1], h = x.shape[2], wd = x.shape[3];
  const int oh = g.shape[2], ow = g.shape[3];
  std::vector<double> dx(x.values.size());
  for (int p = 0; p < n; p++)
    for (int y = 0; y < oh; y++)
      for (int z = 0; z < ow; z++) {
        auto win = host_avg_window(y, z, h, wd, ah, aw, count_include_pad);
        double share = g.values[(size_t(p) * oh + y) * ow + z] / static_cast<double>(win.divisor);
        for (int ih = win.h0; ih < win.h1; ih++)
          for (int iw = win.w0; iw < win.w1; iw++)
            dx[(size_t(p) * h + ih) * wd + iw] += share;
      }
  return host_narrow(x.shape, dx);
}

// Deterministic generator for the randomized cases (64-bit LCG).
struct HostRandom {
  uint64_t state;
  explicit HostRandom(uint64_t seed) : state(seed) {}
  uint32_t next() {
    state = state * 6364136223846793005ull + 1442695040888963407ull;
    return static_cast<uint32_t>(state >> 33);
  }
  int below(int n) { return static_cast<int>(next() % static_cast<uint32_t>(n)); }
  // Values that make sums order-sensitive: k / 7 is inexact in binary.
  float value() { return static_cast<float>(below(2001) - 1000) / 7.0f; }
};

inline HostTensor host_random(HostRandom &rng, std::vector<int> shape) {
  HostTensor t{std::move(shape), {}};
  t.values.resize(host_count(t.shape));
  for (float &v : t.values)
    v = rng.value();
  return t;
}

// lowbias32 from github.com/skeeto/hash-prospector.
inline uint32_t host_lowbias32(uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

// stateless_uniform's element at a flat index.
inline float host_uniform_at(float seed, uint32_t stream, uint32_t index) {
  const uint32_t key = host_lowbias32(host_lowbias32(std::bit_cast<uint32_t>(seed)) ^ stream);
  return static_cast<float>(host_lowbias32(host_lowbias32(index) ^ key) >> 8) * 0x1p-24f;
}

inline HostTensor host_uniform(float seed, uint32_t stream, std::vector<int> shape) {
  HostTensor t{std::move(shape), {}};
  t.values.resize(host_count(t.shape));
  for (size_t i = 0; i < t.values.size(); i++)
    t.values[i] = host_uniform_at(seed, stream, static_cast<uint32_t>(i));
  return t;
}

// The RAND tensors an expression reads.
inline std::vector<std::shared_ptr<Tensor>> host_draws(const std::shared_ptr<Tensor> &root) {
  std::vector<std::shared_ptr<Tensor>> found, pending{root};
  std::vector<const Tensor *> seen;
  while (!pending.empty()) {
    auto node = std::move(pending.back());
    pending.pop_back();
    if (std::find(seen.begin(), seen.end(), node.get()) != seen.end())
      continue;
    seen.push_back(node.get());
    if (node->op == Op::RAND)
      found.push_back(node);
    pending.insert(pending.end(), node->src.begin(), node->src.end());
  }
  return found;
}

// nn::dropout(x, p)'s mask for the draw it reads, at the seed's current value:
// 0 where the draw is below p, else PyTorch's float32 1 / (1 - p).
inline std::vector<float> host_dropout_mask(const Tensor &draw, float p) {
  const float seed = draw.src.at(0)->values()[0];
  const float scale = 1.0f / static_cast<float>(1.0 - p);
  std::vector<float> mask(host_count(draw.shape));
  for (size_t i = 0; i < mask.size(); i++)
    mask[i] = host_uniform_at(seed, draw.stream, static_cast<uint32_t>(i)) < p ? 0.0f : scale;
  return mask;
}

#endif
