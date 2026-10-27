#include "backends/cuda/render.hpp"
#include "backends/cuda/source_text.hpp"
#include <climits>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <unordered_map>

cuda_detail::CudaSourceLimit::CudaSourceLimit()
    : std::length_error("CUDA candidate source limit exceeded") {}

namespace {
using cuda_detail::CudaText;

void parameters(const KernelInfo &info, CudaText &out) {
  // The kernel ABI keeps inputs disjoint from writable storage. Read-only
  // inputs may alias each other; scratch slots may be reused across stages.
  for (size_t i = 0; i < info.num_globals; ++i) {
    if (i) out << ", ";
    out << (info.roles[i] == BufferRole::Input
                ? "const float *__restrict__ " : "float *")
        << param_name(info, i);
  }
}

void scalar_stage(const Linearizer &lin, const KernelInfo &info,
                   const StageDescriptor &stage,
                   const std::string &entry_name, CudaText &out) {
  std::unordered_map<int, std::string> val_map;
  size_t indent_level = 1;
  auto emit = [&](const auto &...parts) {
    if (indent_level > std::numeric_limits<size_t>::max() / 2)
      throw cuda_detail::CudaSourceLimit();
    out.spaces(indent_level * 2);
    (out << ... << parts);
    out << "\n";
  };

  auto int_literal = [](int value) {
    return value == INT_MIN ? std::string("(-2147483647 - 1)")
                            : std::to_string(value);
  };
  auto val = [&](const IOpPtr &u) -> const std::string & { return val_map.at(u->id); };
  auto constant = [&](const IOpPtr &u) {
    if (u->dtype == Dtype::FLOAT) {
      char bits[16];
      std::snprintf(bits, sizeof(bits), "0x%08xu", float_bits(std::get<float>(u->arg)));
      std::string name = "v" + std::to_string(u->id);
      emit("float ", name, " = __uint_as_float(", bits, ");");
      val_map[u->id] = name;
    } else {
      val_map[u->id] = int_literal(std::get<int>(u->arg));
    }
  };

  out << "extern \"C\" __global__ void "
      << entry_name << "(";
  parameters(info, out);
  out << ") {\n";
  emit("unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;");
  emit("if (tid >= ", stage.output_numel, "ull) return;");
  for (auto &u : lin.iops) {
    if (u->op == Op::DEFINE_GLOBAL)
      val_map[u->id] = param_name(info, std::get<int>(u->arg));
  }
  for (auto &u : stage.external_dependencies) {
    if (u->op == Op::CONST)
      constant(u);
  }

  for (size_t pos = stage.instruction_begin; pos < stage.instruction_end; pos++) {
    const auto &u = lin.iops[pos];
    std::string id = std::to_string(u->id);
    std::string name = "v" + id;
    switch (u->op) {
    case Op::CONST:
      constant(u);
      break;
    case Op::LOOP: {
      std::string index = "i" + id;
      val_map[u->id] = index;
      if (u == stage.outer_loop) {
        emit("int ", index, " = (int)tid;");
      } else {
        emit("for (int ", index, " = ", int_literal(std::get<int>(u->arg)),
             "; ", index, " < ", val(u->src[0]), "; ", index, "++) {");
        indent_level++;
      }
      break;
    }
    case Op::ENDLOOP:
      if (pos + 1 != stage.instruction_end) {
        indent_level--;
        emit("}");
      }
      break;
    case Op::IADD:
    case Op::IMUL:
    case Op::IDIV:
    case Op::IREM: {
      const char *symbol = u->op == Op::IADD ? " + "
                           : u->op == Op::IMUL ? " * "
                           : u->op == Op::IDIV ? " / " : " % ";
      emit("int ", name, " = ", val(u->src[0]), symbol, val(u->src[1]), ";");
      val_map[u->id] = name;
      break;
    }
    case Op::LOAD:
      emit("float ", name, " = ", val(u->src[0]), "[", val(u->src[1]), "];");
      val_map[u->id] = name;
      break;
    case Op::STORE:
      emit(val(u->src[0]), "[", val(u->src[1]), "] = ", val(u->src[2]), ";");
      break;
    case Op::DEFINE_ACC:
    case Op::READ_ACC:
      emit("float ", name, " = ", val(u->src[0]), ";");
      val_map[u->id] = name;
      break;
    case Op::WRITE_ACC:
      emit(val(u->src[0]), " = ", val(u->src[1]), ";");
      break;
    case Op::MINIMUM:
    case Op::MAXIMUM: {
      std::string a = val(u->src[0]), b = val(u->src[1]);
      emit("float ", name, " = (", a,
           (u->op == Op::MINIMUM ? " < " : " > "), b, " || ", a,
           " != ", a, ") ? ", a, " : ", b, ";");
      val_map[u->id] = name;
      break;
    }
    case Op::CMPLT:
    case Op::CMPEQ:
      emit("float ", name, " = (", val(u->src[0]),
           (u->op == Op::CMPLT ? " < " : " == "), val(u->src[1]),
           ") ? __uint_as_float(0x3f800000u) : __uint_as_float(0u);");
      val_map[u->id] = name;
      break;
    case Op::EXP:
    case Op::LOG:
    case Op::SQRT: {
      const char *fn = u->op == Op::EXP   ? "expf"
                       : u->op == Op::LOG ? "logf" : "__fsqrt_rn";
      emit("float ", name, " = ", fn, "(", val(u->src[0]), ");");
      val_map[u->id] = name;
      break;
    }
    case Op::ADD:
    case Op::SUB:
    case Op::MUL:
    case Op::DIV: {
      const char *intrinsic = u->op == Op::ADD ? "__fadd_rn"
                              : u->op == Op::SUB ? "__fsub_rn"
                              : u->op == Op::MUL ? "__fmul_rn" : "__fdiv_rn";
      emit("float ", name, " = ", intrinsic, "(", val(u->src[0]), ", ",
           val(u->src[1]), ");");
      val_map[u->id] = name;
      break;
    }
    default:
      throw std::runtime_error("CUDA: unsupported stage instruction");
    }
  }
  indent_level = 0;
  emit("}");
}

size_t buffer_index(const KernelPlan &plan, const IOpPtr &node) {
  for (size_t i = 0; i < plan.buffer_specs.size(); i++)
    if (plan.buffer_specs[i].source == node)
      return i;
  throw std::invalid_argument("CUDA: matmul operand has no buffer");
}

void batch_base(const std::vector<int> &shape,
                const std::vector<int> &output, CudaText &out) {
  auto strides = contiguous_strides(shape);
  std::vector<int> batch(output.begin(), output.end() - 2);
  auto batch_strides = contiguous_strides(batch);
  size_t lead = output.size() - shape.size();
  out << "0ull";
  for (size_t d = 0; d + 2 < shape.size(); d++)
    if (shape[d] != 1)
      out << " + ((batch / " << batch_strides[d + lead]
          << "ull) % " << output[d + lead] << "ull) * " << strides[d] << "ull";
}

void broadcast_offset(const std::vector<int> &shape,
                      const std::vector<int> &output, CudaText &out) {
  auto strides = contiguous_strides(shape);
  auto out_strides = contiguous_strides(output);
  size_t lead = output.size() - shape.size();
  out << "0ull";
  for (size_t d = 0; d < shape.size(); d++)
    if (shape[d] != 1)
      out << " + ((index / " << out_strides[d + lead]
          << "ull) % " << output[d + lead] << "ull) * " << strides[d] << "ull";
}

void tiled_stage(const KernelPlan &plan, const KernelInfo &info,
                  const StagePlan &stage, const KernelLaunch &launch,
                  CudaText &out) {
  const auto &compute = stage.compute;
  const auto &as = compute->src[0]->shape, &bs = compute->src[1]->shape;
  const auto &shape = stage.value->shape;
  uint64_t m = as[as.size() - 2], k = as.back(), n = bs.back();
  uint64_t rows = (m + 15) / 16, cols = (n + 15) / 16;
  auto name = [&](size_t index) { return param_name(info, index); };
  out << "extern \"C\" __global__ void " << launch.entry_name << "(";
  parameters(info, out);
  out << ") {\n"
      << "  extern __shared__ float tile[];\n"
      << "  float *a_tile = tile, *b_tile = tile + 256;\n"
      << "  const unsigned tx = threadIdx.x % 16, ty = threadIdx.x / 16;\n"
      << "  const unsigned long long block = (unsigned long long)blockIdx.x;\n"
      << "  const unsigned long long batch = block / " << rows * cols << "ull;\n"
      << "  const unsigned long long row = (block / " << cols << "ull % " << rows
      << "ull) * 16ull + ty;\n"
      << "  const unsigned long long col = (block % " << cols << "ull) * 16ull + tx;\n"
      << "  const unsigned long long a_base = ";
  batch_base(as, shape, out);
  out << ";\n  const unsigned long long b_base = ";
  batch_base(bs, shape, out);
  out << ";\n"
      << "  float acc = __uint_as_float(0u);\n"
      << "  for (unsigned long long base = 0; base < " << k << "ull; base += 16ull) {\n"
      << "    a_tile[ty * 16 + tx] = (row < " << m << "ull && base + tx < " << k
      << "ull) ? " << name(launch.lhs_buffer) << "[a_base + row * " << k
      << "ull + base + tx] : __uint_as_float(0u);\n"
      << "    b_tile[ty * 16 + tx] = (col < " << n << "ull && base + ty < " << k
      << "ull) ? " << name(launch.rhs_buffer) << "[b_base + (base + ty) * " << n
      << "ull + col] : __uint_as_float(0u);\n"
      << "    __syncthreads();\n"
      << "    const int valid = (" << k << "ull - base < 16ull) ? (int)(" << k
      << "ull - base) : 16;\n"
      << "    if (row < " << m << "ull && col < " << n << "ull) {\n"
      << "      for (int p = 0; p < valid; p++)\n"
      << "        acc = __fadd_rn(acc, __fmul_rn(a_tile[ty * 16 + p], b_tile[p * 16 + tx]));\n"
      << "    }\n"
      << "    __syncthreads();\n"
      << "  }\n"
      << "  if (row < " << m << "ull && col < " << n << "ull) {\n"
      << "    const unsigned long long index = (batch * " << m << "ull + row) * "
      << n << "ull + col;\n";
  if (stage.value != compute) {
    bool left = stage.value->src[0] != compute;
    const auto &bias = stage.value->src[left ? 0 : 1];
    auto bias_value = [&] {
      if (bias->op == Op::CONST) {
        char bits[32];
        std::snprintf(bits, sizeof(bits), "__uint_as_float(0x%08xu)",
                      float_bits(std::get<float>(bias->arg)));
        out << bits;
      } else {
        out << name(buffer_index(plan, bias)) << "[";
        broadcast_offset(bias->shape, shape, out);
        out << "]";
      }
    };
    out << "    acc = __fadd_rn(";
    if (left) bias_value(); else out << "acc";
    out << ", ";
    if (left) out << "acc"; else bias_value();
    out << ");\n";
  }
  out << "    " << name(stage.destination_buffer) << "[index] = acc;\n  }\n}\n";
}

// Stages 32 outputs x 32 consecutive terms; each owner keeps its scalar order.
void reduction_stage(const KernelPlan &plan, const KernelInfo &info,
                      const StagePlan &stage, const KernelLaunch &launch,
                      CudaText &out) {
  const auto &reduce = stage.compute;
  ReduceKind kind = reduce->reduction.kind;
  bool select = kind == ReduceKind::Min || kind == ReduceKind::Max;
  auto layout = contiguous_layout(*reduce);
  if (layout.inner != 1 || layout.extent <= 0 ||
      static_cast<size_t>(layout.outer) != launch.output_numel)
    throw std::invalid_argument("CUDA: staged reduction needs contiguous suffix axes");
  uint64_t count = layout.extent, outputs = layout.outer;
  std::string r = std::to_string(count) + "ull", o = std::to_string(outputs) + "ull";
  auto x = param_name(info, buffer_index(plan, reduce->src[0]));
  out << "extern \"C\" __global__ void " << launch.entry_name << "(";
  parameters(info, out);
  out << ") {\n"
      << "  extern __shared__ float tile[];\n"
      << "  const unsigned t = threadIdx.x;\n"
      << "  const unsigned long long first = (unsigned long long)blockIdx.x * 32ull;\n"
      << "  const bool owner = t < 32u && first + t < " << o << ";\n"
      << "  float acc = __uint_as_float(0u);\n"
      << "  for (unsigned long long base = 0; base < " << r << "; base += 32ull) {\n"
      << "    for (unsigned j = t; j < 1024u; j += 256u) {\n"
      << "      const unsigned long long row = first + j / 32u, col = base + j % 32u;\n"
      << "      tile[j / 32u * 33u + j % 32u] = (row < " << o << " && col < " << r
      << ") ? " << x << "[row * " << r << " + col] : __uint_as_float(0u);\n"
      << "    }\n"
      << "    __syncthreads();\n"
      << "    const int valid = (" << r << " - base < 32ull) ? (int)(" << r
      << " - base) : 32;\n"
      << "    if (owner) {\n";
  if (select) {
    // Seeded with the first element, so NaN and ties follow the scalar order.
    const char *less = kind == ReduceKind::Min ? " < " : " > ";
    out << "      int p = 0;\n"
        << "      if (base == 0ull) {\n"
        << "        acc = tile[t * 33u];\n"
        << "        p = 1;\n"
        << "      }\n"
        << "      for (; p < valid; p++) {\n"
        << "        float v = tile[t * 33u + p];\n"
        << "        acc = (acc" << less << "v || acc != acc) ? acc : v;\n"
        << "      }\n";
  } else {
    out << "      for (int p = 0; p < valid; p++)\n"
        << "        acc = __fadd_rn(acc, tile[t * 33u + p]);\n";
  }
  out << "    }\n"
      << "    __syncthreads();\n"
      << "  }\n";
  std::string value = "acc";
  if (kind == ReduceKind::Mean) {
    char bits[48];
    std::snprintf(bits, sizeof(bits), "__fdiv_rn(acc, __uint_as_float(0x%08xu))",
                  float_bits(static_cast<float>(count)));
    value = bits;
  }
  out << "  if (owner)\n"
      << "    " << param_name(info, stage.destination_buffer) << "[first + t] = "
      << value << ";\n}\n";
}
} // namespace

std::string CodegenCUDA::generate(const Linearizer &lin,
                                  const std::string &kernel_name) {
  auto info = validate_stages(lin, kernel_name);
  reset();
  CudaText text(std::numeric_limits<size_t>::max());
  for (size_t i = 0; i < lin.stage_specs.size(); i++)
    scalar_stage(lin, info, lin.stage_specs[i], cuda_stage_name(kernel_name, i), text);
  return text.take();
}

CudaCode generate_cuda(const KernelPlan &plan, const std::string &kernel_name) {
  return generate_cuda(plan, kernel_name, std::numeric_limits<size_t>::max());
}

CudaCode generate_cuda(const KernelPlan &plan, const std::string &kernel_name,
                       size_t max_source_bytes) {
  validate_kernel_name(kernel_name);
  validate_plan(plan, genType::CUDA);
  Linearizer lin;
  lin.linearize(plan);
  auto info = validate_stages(lin, kernel_name);
  CudaCode code;
  auto stages = lowered_stages(plan, lin);
  CudaText text(max_source_bytes);
  for (size_t emitted = 0; emitted < stages.size(); emitted++) {
    const auto &stage = *stages[emitted];
    const auto &scalar = lin.stage_specs[emitted];
    size_t count = scalar.output_numel;
    uint64_t grid = (static_cast<uint64_t>(count) + 255) / 256;
    CudaText entry(max_source_bytes);
    entry << kernel_name << "_stage_" << emitted;
    KernelLaunch launch{entry.take(), 0, 256, count,
                        stage.destination_buffer, stage.read_buffers};
    launch.schedule = stage.schedule;
    const auto &s = stage.schedule;
    if (s.kind != ScheduleKind::CudaReduction && (s.output_block || s.reduction_chunk))
      throw std::invalid_argument("CUDA: unexpected reduction schedule fields");
    if (stage.schedule.kind == ScheduleKind::CudaMatmul) {
      const auto &a = stage.compute->src[0]->shape, &b = stage.compute->src[1]->shape;
      if (a.size() < 2 || b.size() < 2)
        throw std::invalid_argument("CUDA: tiled matmul requires rank >= 2");
      uint64_t m = a[a.size() - 2], k = a.back(), n = b.back();
      if (!m || !n || !k ||
          stage.schedule.tile_m != 16 || stage.schedule.tile_n != 16 ||
          stage.schedule.tile_k != 16)
        throw std::invalid_argument("CUDA: unsupported tiled matmul shape or tile");
      uint64_t batches = static_cast<uint64_t>(count) / m / n;
      grid = batches * ((m + 15) / 16) * ((n + 15) / 16);
      launch.lhs_buffer = buffer_index(plan, stage.compute->src[0]);
      launch.rhs_buffer = buffer_index(plan, stage.compute->src[1]);
      launch.shared_bytes = 2048;
    } else if (s.kind == ScheduleKind::CudaReduction) {
      const auto &reduce = stage.compute;
      if (!reduce || reduce->op != Op::REDUCE || stage.value != reduce ||
          s.tile_m || s.tile_n || s.tile_k || s.output_block != 32 ||
          (s.reduction_chunk != 0 && s.reduction_chunk != 32))
        throw std::invalid_argument("CUDA: unsupported reduction schedule");
      grid = (static_cast<uint64_t>(count) + 31) / 32;
      launch.block_x = s.reduction_chunk ? 256 : 32;
      launch.shared_bytes = s.reduction_chunk ? 4224 : 0; // float tile[32][33]
    } else if (s.kind != ScheduleKind::Scalar) {
      throw std::invalid_argument("CUDA: unsupported stage schedule");
    }
    if (grid > std::numeric_limits<uint32_t>::max())
      throw std::overflow_error("CUDA stage grid exceeds uint32 range");
    launch.grid_x = static_cast<uint32_t>(grid);
    if (s.kind == ScheduleKind::CudaMatmul)
      tiled_stage(plan, info, stage, launch, text);
    else if (launch.shared_bytes)
      reduction_stage(plan, info, stage, launch, text);
    else
      scalar_stage(lin, info, scalar, launch.entry_name, text);
    code.launches.push_back(std::move(launch));
  }
  code.source = text.take();
  return code;
}
