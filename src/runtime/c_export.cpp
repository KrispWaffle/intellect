#include "runtime/c_export.hpp"
#include "compiler/program_plan.hpp"
#include "render/cstyle.hpp"
#include "runtime/program_storage.hpp"
#include <algorithm>
#include <bit>
#include <cstdlib>
#include <fstream>
#include <locale>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>

namespace fs = std::filesystem;
using program_detail::no_value;
using program_detail::ValueId;

namespace {
[[noreturn]] void reject(const std::string &message) {
  throw std::invalid_argument("export_c: " + message);
}

constexpr size_t alignment = 64;

size_t aligned(size_t bytes) { return (bytes + alignment - 1) / alignment * alignment; }

std::string upper(std::string text) {
  for (char &c : text)
    if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
  return text;
}

// C23's and C++23's, since NAME.h compiles as both.
constexpr std::string_view keywords[]{
    "alignas", "alignof", "and", "and_eq", "asm", "auto", "bitand", "bitor", "bool", "break",
    "case", "catch", "char", "char8_t", "char16_t", "char32_t", "class", "co_await", "co_return",
    "co_yield", "compl", "concept", "const", "const_cast", "consteval", "constexpr", "constinit",
    "continue", "decltype", "default", "delete", "do", "double", "dynamic_cast", "else", "enum",
    "explicit", "export", "extern", "false", "float", "for", "friend", "goto", "if", "inline",
    "int", "long", "mutable", "namespace", "new", "noexcept", "not", "not_eq", "nullptr",
    "operator", "or", "or_eq", "private", "protected", "public", "register", "reinterpret_cast",
    "requires", "restrict", "return", "short", "signed", "sizeof", "static", "static_assert",
    "static_cast", "struct", "switch", "template", "this", "thread_local", "throw", "true", "try",
    "typedef", "typeid", "typename", "typeof", "typeof_unqual", "union", "unsigned", "using",
    "virtual", "void", "volatile", "wchar_t", "while", "xor", "xor_eq"};

// The parameters NAME.c names itself, and so NAME_WEIGHTS_BYTES and the other
// block macros.
constexpr std::string_view blocks[]{"weights", "state", "workspace"};

void check_identifier(const std::string &name, const std::string &what) {
  const bool identifier =
      !name.empty() && !(name[0] >= '0' && name[0] <= '9') &&
      std::all_of(name.begin(), name.end(), [](char c) {
        return c == '_' || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
      });
  if (!identifier) reject(what + " '" + name + "' is not a C identifier");
  if (name[0] == '_' || std::find(std::begin(keywords), std::end(keywords), name) != std::end(keywords) ||
      std::find(std::begin(blocks), std::end(blocks), name) != std::end(blocks))
    reject(what + " '" + name + "' is reserved in NAME.c");
}

const char *dtype(StorageType storage) {
  switch (storage) {
  case StorageType::F32:
    return "float32";
  case StorageType::F16:
    return "float16";
  case StorageType::BF16:
    return "bfloat16";
  case StorageType::U8:
    return "uint8";
  case StorageType::U4:
    return "uint4";
  case StorageType::E2M1:
    return "float4_e2m1fn";
  case StorageType::E4M3:
    return "float8_e4m3fn";
  case StorageType::E8M0:
    return "float8_e8m0fnu";
  }
  return storage_name(storage);
}

std::string shape_text(const std::vector<int> &shape) {
  std::string text = "[";
  for (size_t i = 0; i < shape.size(); ++i) text += (i ? ", " : "") + std::to_string(shape[i]);
  return text + "]";
}

void write(const fs::path &path, std::string_view bytes) {
  std::ofstream file(path, std::ios::binary | std::ios::trunc);
  file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  file.close();
  if (!file) throw std::runtime_error("export_c: cannot write " + path.string());
}

enum class Block { Argument, Weights, State, Workspace };

struct Place {
  Block block;
  std::string argument;
  size_t offset = 0;
};

std::string static_declarations(const GeneratedKernel &kernel) {
  auto parameters = [&](const std::vector<size_t> &buffers) {
    std::string text;
    for (size_t b : buffers)
      text += (text.empty() ? "" : ", ") + c_pointer_type(kernel.bindings[b].storage);
    return text;
  };
  std::string text;
  for (size_t s = 0; s < kernel.cpu_stages.size(); ++s)
    text += "static void " + stage_name(kernel.kernel_name, s) + "(" +
            parameters(kernel.cpu_stages[s].buffers) + ", int, int);\n";
  std::vector<size_t> all(kernel.bindings.size());
  for (size_t b = 0; b < all.size(); ++b) all[b] = b;
  return text + "static void " + kernel.kernel_name + "(" + parameters(all) + ");\n";
}

ValueId input_value_of(const program_detail::ProgramPlan &plan, const Tensor *tensor) {
  for (ValueId id = 0; id < plan.values.size(); ++id)
    if (plan.values[id].input.get() == tensor) return id;
  return no_value;
}

struct Writes {
  std::vector<ValueId> results, current, written;
};

// Gives every result argument a value no other argument holds, and appends
// the stages that write each state's next value over it. Those run last, when
// no stage reads an old state any more, and read no state themselves: a next
// value that is an input, such as another state in a swap, is first copied
// to the workspace.
Writes append_writes(program_detail::ProgramPlan &plan, const CProgram &program, const GenerateOptions &options) {
  const auto planned = plan.results;
  Writes writes;
  for (size_t j = 0; j < program.results.size(); ++j) {
    ValueId id = planned[j];
    if (plan.values[id].input || std::find(writes.results.begin(), writes.results.end(), id) != writes.results.end())
      id = program_detail::append_program_copy(plan, id, options);
    writes.results.push_back(id);
  }
  const size_t states = program.state.size();
  std::vector<ValueId> next(states, no_value);
  writes.written.assign(states, no_value);
  for (size_t j = 0; j < states; ++j) {
    ValueId current = input_value_of(plan, program.state[j].tensor.get());
    if (current == no_value) {
      current = plan.values.size();
      plan.values.push_back({program.state[j].tensor->shape, program.state[j].tensor});
    }
    writes.current.push_back(current);
    const ValueId id = planned[program.results.size() + j];
    if (id != current) next[j] = plan.values[id].input ? program_detail::append_program_copy(plan, id, options) : id;
  }
  for (size_t j = 0; j < states; ++j)
    if (next[j] != no_value) writes.written[j] = program_detail::append_program_copy(plan, next[j], options);
  plan.results = writes.results;
  for (ValueId id : writes.written)
    if (id != no_value) plan.results.push_back(id);
  program_detail::validate_program(plan);
  return writes;
}

const char *source_preamble = R"(#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__) || \
    defined(__ASSOCIATIVE_MATH__) || defined(__RECIPROCAL_MATH__) || defined(__NO_SIGNED_ZEROS__)
#error "build this file without -ffast-math or its parts: they change results"
#endif
/* 0, 16 and 32 (ISO C23 / TS 18661-3) evaluate float as float; GCC sets 16 on
 * x86-64 with AVX-512 FP16 (-march=native on Sapphire Rapids and newer). */
#if defined(__FLT_EVAL_METHOD__) && __FLT_EVAL_METHOD__ != 0 && \
    __FLT_EVAL_METHOD__ != 16 && __FLT_EVAL_METHOD__ != 32
#error "float arithmetic must round to float: on 32-bit x86, build with -msse2 -mfpmath=sse"
#endif
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "the weights and state hold little-endian values"
#endif
/* A fused multiply-add rounds once where the program rounds twice. */
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#else
#pragma STDC FP_CONTRACT OFF
#endif
)";
}

fs::path export_directory() {
  const char *dir = std::getenv("INTELLECT_EXPORT_DIR");
  return dir && *dir ? fs::path(dir) : fs::path();
}

void export_c(const std::string &name, const CProgram &program, const fs::path &dir) {
  if constexpr (std::endian::native != std::endian::little)
    reject("NAME.bin holds little-endian values, so export needs a little-endian host");
  check_identifier(name, "the function name");
  if (name.starts_with("intellect_"))
    reject("the function name '" + name + "' starts with intellect_, as NAME.c's helpers do");
  std::set<std::string> macros;
  for (auto block : blocks) macros.insert(upper(std::string(block)));
  auto check_name = [&](const std::string &argument, const std::string &what) {
    check_identifier(argument, what);
    if (argument.starts_with(name + "_stage_"))
      reject(what + " '" + argument + "' starts with " + name + "_stage_, as its stage functions do");
    if (argument.starts_with(upper(name) + "_"))
      reject(what + " '" + argument + "' starts with " + upper(name) + "_, as its macros do");
    if (!macros.insert(upper(argument)).second)
      reject(what + " '" + argument + "' is another name in capitals, which NAME.h's macros use");
  };
  std::set<const Tensor *> listed;
  auto list = [&](const Tensor *tensor, const std::string &argument) {
    if (!listed.insert(tensor).second) reject("'" + argument + "' names a tensor listed already");
  };
  for (const auto &[argument, tensor] : program.inputs) {
    check_name(argument, "input");
    if (!tensor || tensor->op != Op::ARRAY) reject("input '" + argument + "' is not an ARRAY tensor");
    list(tensor.get(), argument);
  }
  std::vector<std::shared_ptr<Tensor>> outputs;
  for (const auto &[argument, tensor] : program.results) {
    check_name(argument, "result");
    if (!tensor) reject("result '" + argument + "' is null");
    outputs.push_back(tensor);
  }
  for (const auto &state : program.state) {
    check_name(state.name, "state");
    if (!state.tensor || state.tensor->op != Op::ARRAY || !state.tensor->has_storage() ||
        state.tensor->storage_type() != StorageType::F32)
      reject("state '" + state.name + "' is not a float32 ARRAY tensor holding values");
    if (!state.next || state.next->shape != state.tensor->shape)
      reject("state '" + state.name + "' needs a new value of shape " + shape_to_str(state.tensor->shape));
    list(state.tensor.get(), state.name);
    outputs.push_back(state.next);
  }
  if (outputs.empty()) reject("the program has no results and no state");

  const GenerateOptions options{genType::C, name};
  auto plan = program_detail::plan_program(outputs, options);
  auto input_value = [&](const Tensor *tensor) { return input_value_of(plan, tensor); };

  const auto [results, current, written] = append_writes(plan, program, options);
  const size_t states = program.state.size();

  std::vector<std::optional<Place>> places(plan.values.size());
  for (const auto &[argument, tensor] : program.inputs) {
    if (const ValueId id = input_value(tensor.get()); id != no_value) places[id] = Place{Block::Argument, argument};
  }
  for (size_t j = 0; j < results.size(); ++j) places[results[j]] = Place{Block::Argument, program.results[j].first};

  size_t weight_bytes = 0, state_bytes = 0, workspace_bytes = 0;
  std::string weights_data, state_data, weights_list;
  for (ValueId id = 0; id < plan.values.size(); ++id) {
    const auto &tensor = plan.values[id].input;
    if (!tensor || places[id]) continue;
    const auto state = std::find_if(program.state.begin(), program.state.end(),
                                    [&](const auto &s) { return s.tensor == tensor; });
    if (state != program.state.end()) continue;
    const auto bytes = tensor->bytes();
    places[id] = Place{Block::Weights, {}, weight_bytes};
    weights_list += " *   byte " + std::to_string(weight_bytes) + ": " + dtype(tensor->storage_type()) + " " +
                    shape_text(tensor->shape) + "\n";
    weights_data.append(reinterpret_cast<const char *>(bytes.data()), bytes.size());
    weights_data.resize(aligned(weights_data.size()), '\0');
    weight_bytes = weights_data.size();
  }
  std::string state_macros;
  for (size_t j = 0; j < states; ++j) {
    const auto bytes = program.state[j].tensor->bytes();
    places[current[j]] = Place{Block::State, {}, state_bytes};
    if (written[j] != no_value) places[written[j]] = places[current[j]];
    const std::string macro = upper(name) + "_" + upper(program.state[j].name);
    state_macros += "#define " + macro + "_OFFSET " + std::to_string(state_bytes) + "\n#define " + macro +
                    "_ELEMENTS " + std::to_string(program.state[j].tensor->numel()) + " /* float32 " +
                    shape_text(program.state[j].tensor->shape) + " */\n";
    state_data.append(reinterpret_cast<const char *>(bytes.data()), bytes.size());
    state_data.resize(aligned(state_data.size()), '\0');
    state_bytes = state_data.size();
  }
  const auto storage = program_detail::plan_program_storage(plan);
  std::map<size_t, size_t> slot_offsets;
  for (ValueId id = 0; id < plan.values.size(); ++id) {
    if (places[id]) continue;
    const size_t slot = storage.value_slots[id];
    auto [entry, fresh] = slot_offsets.emplace(slot, workspace_bytes);
    if (fresh) workspace_bytes += aligned(storage.slot_bytes[slot]);
    places[id] = Place{Block::Workspace, {}, entry->second};
  }

  std::string calls, stages;
  std::set<std::string> used;
  for (const auto &stage : plan.stages) {
    const auto &kernel = stage.kernel;
    std::string arguments;
    for (const auto &binding : kernel.bindings) {
      if (binding.role == BufferRole::Scratch)
        throw std::logic_error("export_c: stage '" + kernel.kernel_name + "' has scratch of its own");
      const auto &place = *places[stage.binding_values[binding.argument_index]];
      const std::string type = c_pointer_type(binding.storage);
      std::string pointer;
      if (!binding.byte_size) {
        pointer = "(" + type + ")0";
      } else if (place.block == Block::Argument) {
        pointer = binding.role == BufferRole::Input && binding.storage == StorageType::F32
                      ? "(float *)" + place.argument : place.argument;
        used.insert(place.argument);
      } else {
        const char *block = place.block == Block::Weights ? "weights"
                            : place.block == Block::State ? "state"
                                                          : "workspace";
        pointer = "(" + type + ")((" + (place.block == Block::Weights ? "const " : "") + "unsigned char *)" +
                  block + " + " + std::to_string(place.offset) + ")";
        used.insert(block);
      }
      arguments += (arguments.empty() ? "" : ", ") + pointer;
    }
    calls += "  " + kernel.kernel_name + "(" + arguments + ");\n";
    stages += static_declarations(kernel) + kernel.source + "\n";
  }

  const std::string macro = upper(name);
  std::string parameters, documented, unused;
  auto parameter = [&](const std::string &type, const std::string &argument, const std::string &what) {
    parameters += (parameters.empty() ? "" : ", ") + type + argument;
    if (!used.count(argument)) unused += "  (void)" + argument + ";\n";
    documented += " *   " + argument + ": " + what + "\n";
  };
  std::string sizes;
  for (const auto &[argument, tensor] : program.inputs) {
    const auto storage_type = tensor->storage_type();
    const int bits = storage_bits(storage_type);
    parameter(std::string("const ") + c_load_type(storage_type) + " *", argument,
              std::string(dtype(storage_type)) + " " + shape_text(tensor->shape) +
                  (storage_type == StorageType::F32 ? ""
                   : bits == 16 ? " as raw 16-bit patterns"
                                : " as " + std::to_string(bits) + "-bit codes" +
                                      (bits < 8 ? ", low bits of each byte first" : "")) +
                  ", read");
    sizes += "#define " + macro + "_" + upper(argument) + "_ELEMENTS " + std::to_string(tensor->numel()) + "\n";
  }
  for (size_t j = 0; j < results.size(); ++j) {
    const auto &[argument, tensor] = program.results[j];
    parameter("float *", argument, "float32 " + shape_text(tensor->shape) + ", written in full");
    sizes += "#define " + macro + "_" + upper(argument) + "_ELEMENTS " + std::to_string(tensor->numel()) + "\n";
  }
  if (weight_bytes)
    parameter("const void *", "weights",
              macro + "_WEIGHTS_BYTES bytes: the start of " + name + ".bin, read");
  if (state_bytes)
    parameter("void *", "state",
              macro + "_STATE_BYTES bytes, first copied from " + name + ".bin at " + macro +
                  "_STATE_OFFSET; each call\n *     replaces every state value with its next one");
  if (workspace_bytes)
    parameter("void *", "workspace", macro + "_WORKSPACE_BYTES bytes, which each call overwrites");

  const std::string declaration = "void " + name + "(" + (parameters.empty() ? "void" : parameters) + ")";
  std::ostringstream header;
  header.imbue(std::locale::classic());
  header << "/* " << name << ".h: a program exported by intellect.\n *\n"
         << " * Build " << name << ".c as C99 or later at any optimization level and link\n"
         << " * libm, of which it calls only sqrtf, fabsf and powf. Without -ffast-math,\n"
         << " * and for a power by other than 1, 2, -1 or 0.5 with the libm the program\n"
         << " * was exported against, results match intellect's CPU results bit for bit;\n"
         << " * " << name << ".c turns off fused multiply-adds itself and stops a build under\n"
         << " * -ffast-math. Do not pass clang -ffp-contract=fast, -fassociative-math or\n"
         << " * -freciprocal-math, which it cannot detect. A thread that flushes subnormals\n"
         << " * to zero gets other results for subnormal values.\n *\n"
         << " * " << declaration << "\n * takes:\n" << documented
         << " * Each value starts at a multiple of " << macro << "_ALIGNMENT bytes from the start\n"
         << " * of its block; a block needs only float alignment. NAME.c reads each value\n"
         << " * through its own type, so back the blocks with memory that has no declared C\n"
         << " * type, such as malloc'd memory filled by fread or a linker section; an\n"
         << " * array declared with another type, even in another file, breaks C's aliasing\n"
         << " * rules. Results, state and\n"
         << " * workspace must not overlap each other or the\n"
         << " * inputs. A call keeps nothing between calls, so calls with their own results,\n"
         << " * state and workspace may run at once.\n";
  if (weight_bytes) header << " *\n * Weights, by offset in the weights:\n" << weights_list;
  header << " */\n#ifndef " << macro << "_H\n#define " << macro << "_H\n\n"
         << "#ifdef __cplusplus\nextern \"C\" {\n#endif\n\n"
         << "#define " << macro << "_ALIGNMENT " << alignment << "\n"
         << "#define " << macro << "_WEIGHTS_BYTES " << weight_bytes << "\n"
         << "#define " << macro << "_STATE_OFFSET " << weight_bytes << "\n"
         << "#define " << macro << "_STATE_BYTES " << state_bytes << "\n"
         << "#define " << macro << "_FILE_BYTES " << weight_bytes + state_bytes << "\n"
         << "#define " << macro << "_WORKSPACE_BYTES " << workspace_bytes << "\n"
         << sizes;
  if (!state_macros.empty()) header << "\n/* Each state value, by offset in the state. */\n" << state_macros;
  header << "\n" << declaration << ";\n\n#ifdef __cplusplus\n}\n#endif\n\n#endif\n";

  std::ostringstream source;
  source << "/* " << name << ".c: a program exported by intellect; see " << name << ".h. */\n"
         << "#include \"" << name << ".h\"\n\n" << source_preamble << "\n" << stages
         << declaration << " {\n" << unused << calls << "}\n";

  fs::create_directories(dir);
  write(dir / (name + ".h"), header.str());
  write(dir / (name + ".c"), source.str());
  write(dir / (name + ".bin"), weights_data + state_data);
}
