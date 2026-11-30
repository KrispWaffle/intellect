#ifndef CODEGEN_HPP
#define CODEGEN_HPP

#include "compiler/linearize.hpp"
#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// What validate_kernel learned about an accepted program.
//
// Accepted programs start with DEFINE_GLOBALs (inputs, then scratch, then the
// output last) followed by stages. A stage is a nest of LOOPs from 0, one
// top-level. Its innermost body may hold further LOOPs and accumulators, and
// W >= 1 STOREs to its destination, whose numel the nest's bounds times W
// make. With p the row-major position in the nest, one STORE writes p, and
// lane l of W writes (p / S) * S * W + l * S + p % S, where S, lane 1's
// position at p = 0, is a product of the innermost bounds. Each STORE index
// is a sum of loop indices times constants. A padded nest's STOREs are
// masked: after the value they name INDEX(d, 0) digits, which their index may
// also sum, and they write only where each digit is below its INDEX's bound.
// A stage may instead write its destination from an inner loop, iteration o
// of its outer loop writing o * A + k * B for each k of that loop: its slice
// (B = 1) or a column of rows (A = 1). Then it may rewrite only the elements
// that iteration wrote. A stage may be two nests in a row: the first writes
// its destination from element 0 on and the second, its tail, the elements
// that follow. A GPU stage may also hold
// DEFINE_SHARED arrays, each LOAD or STORE of one inside its bounds;
// validate_stages checks them against the stage's block. A CUDA stage may
// also be hand-written: no IR, only its StageDescriptor, which writes its
// whole destination between two stages and reads its read_buffers. A
// scratch buffer is read only by stages after the one that writes it.
//
// Kernel ABI: one pointer per global in binding order. Each must address
// capacity[i] elements of storage[i]; scratch and output must not overlap any
// other buffer, while inputs are only read and may alias each other.
struct KernelInfo {
  size_t num_globals = 0;       // the last global is the output buffer
  std::vector<BufferRole> roles; // per global
  std::vector<size_t> capacity; // elements per global
  std::vector<StorageType> storage;
};

inline void require_float_globals(const KernelInfo &info, const std::string &renderer) {
  for (size_t i = 0; i < info.storage.size(); i++)
    if (info.storage[i] != StorageType::F32)
      throw std::logic_error(renderer + ": global " + std::to_string(i) + " is stored as " +
                             storage_name(info.storage[i]) + ", which its loads cannot read");
}

// A CudaOp stage has no IR, so a CPU renderer would emit a stage that writes nothing.
inline void require_ir_stages(const Linearizer &lin, const std::string &renderer) {
  for (size_t k = 0; k < lin.stage_specs.size(); k++)
    if (lin.stage_specs[k].hand_written)
      throw std::invalid_argument(renderer + ": stage " + std::to_string(k) + " runs hand-written CUDA source");
}

inline const char *c_load_type(StorageType storage) {
  const int bits = storage_bits(storage);
  return bits == 32 ? "float" : bits == 16 ? "unsigned short" : "unsigned char";
}

inline std::string c_element_code(const std::string &array, const std::string &index, StorageType storage) {
  const int bits = storage_bits(storage);
  if (bits >= 8)
    return array + "[" + index + "]";
  const int per_byte = 8 / bits;
  return "(" + array + "[(" + index + ") >> " + std::to_string(std::countr_zero(unsigned(per_byte))) + "] >> (((" +
         index + ") & " + std::to_string(per_byte - 1) + ") * " + std::to_string(bits) + ") & " +
         std::to_string((1 << bits) - 1) + ")";
}

// Throws std::runtime_error unless name is a plain C identifier usable as a
// symbol by every backend.
void validate_kernel_name(const std::string &name);
bool is_widening_function_name(const std::string &name);
// Throws std::runtime_error describing the first malformed or unsupported IOp.
KernelInfo validate_kernel(const Linearizer &lin,
                           const std::string &kernel_name);

KernelInfo validate_stages(const Linearizer &lin,
                           const std::string &kernel_name);

inline uint32_t float_bits(float f) { return std::bit_cast<uint32_t>(f); }

// RAND(seed, index) with stream s is (h >> 8) * 2^-24, an exact float below 1,
// where h = mix(mix(index) ^ mix(mix(seed bits) ^ s)) on uint32. mix is
// lowbias32 from github.com/skeeto/hash-prospector: x ^= x >> shift[0],
// x *= multiplier[0], x ^= x >> shift[1], x *= multiplier[1], x ^= x >> shift[2].
inline constexpr int rand_mix_shifts[3] = {16, 15, 16};
inline constexpr uint32_t rand_mix_multipliers[2] = {0x7feb352du, 0x846ca68bu};

inline std::string c_unsigned_literal(uint32_t value) {
  char text[16];
  std::snprintf(text, sizeof(text), "0x%08xu", value);
  return text;
}

// C statements, shared by the C and CUDA renderers, that declare the unsigned
// int h of RAND's definition from C expressions for the seed's bits and the
// index. They also declare h + "_key".
inline std::vector<std::string> c_rand_hash(const std::string &h, const std::string &seed_bits,
                                            const std::string &index, uint32_t stream) {
  auto mix = [](const std::string &x) {
    std::string text;
    for (int k = 0; k < 3; k++) {
      text += x + " ^= " + x + " >> " + std::to_string(rand_mix_shifts[k]) + ";";
      if (k < 2)
        text += " " + x + " *= " + c_unsigned_literal(rand_mix_multipliers[k]) + "; ";
    }
    return text;
  };
  const std::string key = h + "_key";
  return {"unsigned int " + key + " = " + seed_bits + ";",
          mix(key),
          key + " ^= " + c_unsigned_literal(stream) + ";",
          mix(key),
          "unsigned int " + h + " = (unsigned int)(" + index + ");",
          mix(h),
          h + " ^= " + key + ";",
          mix(h)};
}

// The C and CUDA renderers write these values inside the WHERE arm that reads
// them, so nvcc loads v only where the select takes it: c ? f(e, v) : e, in a
// loop of the stage's body, as a scatter's walk updates an element at each id
// position. Outside such a loop it only puts v's load behind c's.
inline std::unordered_set<const IOp *> arms_inside_selects(const Linearizer &lin,
                                                           const StageDescriptor &stage) {
  std::unordered_map<const IOp *, int> readers;
  for (size_t pos = stage.instruction_begin; pos < stage.instruction_end; pos++)
    for (const IOpPtr &operand : lin.iops[pos]->src)
      readers[operand.get()]++;
  auto in_nest = [&](const IOp *loop) {
    auto is = [&](const IOpPtr &l) { return l.get() == loop; };
    return std::any_of(stage.loops.begin(), stage.loops.end(), is) ||
           std::any_of(stage.tail.begin(), stage.tail.end(), is);
  };
  std::unordered_set<const IOp *> arms;
  int body_loops = 0;
  for (size_t pos = stage.instruction_begin; pos < stage.instruction_end; pos++) {
    const IOp &select = *lin.iops[pos];
    if (select.op == Op::LOOP && !in_nest(&select))
      body_loops++;
    else if (select.op == Op::ENDLOOP && !in_nest(select.src[0].get()))
      body_loops--;
    if (select.op != Op::WHERE || !body_loops)
      continue;
    const IOp &arm = *lin.iops[pos - 1];
    const IOp *kept = select.src[1].get() == &arm   ? select.src[2].get()
                      : select.src[2].get() == &arm ? select.src[1].get()
                                                    : nullptr;
    const bool arithmetic =
        arm.op == Op::ADD || arm.op == Op::SUB || arm.op == Op::MUL || arm.op == Op::DIV;
    if (kept && arithmetic && readers[&arm] == 1 &&
        std::any_of(arm.src.begin(), arm.src.end(), [&](const IOpPtr &s) { return s.get() == kept; }))
      arms.insert(&arm);
  }
  return arms;
}

// Parameter name of DEFINE_GLOBAL index i.
inline std::string param_name(BufferRole role, size_t i) {
  switch (role) {
  case BufferRole::Output:
    return "output";
  case BufferRole::Scratch:
    return "scratch" + std::to_string(i);
  default:
    return "buf" + std::to_string(i);
  }
}

inline std::string param_name(const KernelInfo &info, size_t i) {
  return param_name(info.roles[i], i);
}

class Codegen {
protected:
  std::ostringstream out;
  std::unordered_map<int, std::string> val_map;
  int indent_level = 0;

  void emit(const std::string &line) {
    out << std::string(indent_level * 2, ' ') << line << "\n";
  }
  void reset() {
    out.str("");
    out.clear();
    val_map.clear();
    indent_level = 0;
  }
};

#endif
