#include "backends/webgpu/render.hpp"
#include "render/codegen.hpp"
#include <algorithm>
#include <bit>
#include <climits>
#include <cstdio>
#include <limits>
#include <locale>
#include <map>
#include <set>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace {

// Helper functions a stage may call. WGSL bounds the error of sin and cos only
// absolutely and on [-pi, pi], has no erf, and leaves pow undefined for
// negative bases, so these replace the builtins.
enum Helper {
  Bits,
  IsNan,
  Erf,
  Pow,
  Trig,
  WidenBf16,
  WidenF16,
  WidenU8,
  WidenU4,
  WidenE2m1,
  WidenE4m3,
  WidenE8m0,
  HelperCount
};

constexpr const char *helper_source[HelperCount] = {
    // A bit pattern as a runtime value: a constant expression may not be an
    // infinity or NaN.
    "fn f32_bits(bits: u32) -> f32 { return bitcast<f32>(bits); }\n",
    "fn is_nan(x: f32) -> bool { return (bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u; }\n",
    // Within one float32 ulp; github.com/njuffa's erff.
    "fn erf_f32(a: f32) -> f32 {\n"
    "  let t = abs(a);\n"
    "  let s = a * a;\n"
    "  if (t > 0.927734375) {\n"
    "    var r = fma(-1.72853470e-5, t, 3.83197126e-4);\n"
    "    let u = fma(-3.88396438e-3, t, 2.42546219e-2);\n"
    "    r = fma(r, s, u);\n"
    "    r = fma(r, t, -1.06777877e-1);\n"
    "    r = fma(r, t, -6.34846687e-1);\n"
    "    r = fma(r, t, -1.28717512e-1);\n"
    "    r = fma(r, t, -t);\n"
    "    r = 1.0 - exp(r);\n"
    "    return select(r, -r, a < 0.0);\n"
    "  }\n"
    "  var r = -5.96761703e-4;\n"
    "  r = fma(r, s, 4.99119423e-3);\n"
    "  r = fma(r, s, -2.67681349e-2);\n"
    "  r = fma(r, s, 1.12819925e-1);\n"
    "  r = fma(r, s, -3.76125336e-1);\n"
    "  r = fma(r, s, 1.28379166e-1);\n"
    "  return fma(r, a, a);\n"
    "}\n",
    // C's powf where WGSL's exp2(y * log2(x)) is undefined or loses the sign:
    // a negative or negative-zero base, and the bases and exponents C fixes at 1.
    "fn pow_f32(x: f32, y: f32) -> f32 {\n"
    "  let ax = abs(x);\n"
    "  if (y == 0.0 || x == 1.0 || (ax == 1.0 && abs(y) == f32_bits(0x7f800000u))) { return 1.0; }\n"
    "  let r = pow(ax, y);\n"
    "  if ((bitcast<u32>(x) & 0x80000000u) == 0u || is_nan(x)) { return r; }\n"
    "  if (y != round(y)) {\n"
    "    return select(f32_bits(0x7fc00000u), r, ax == 0.0 || ax == f32_bits(0x7f800000u));\n"
    "  }\n"
    "  return select(r, -r, abs(y) < 16777216.0 && fract(y * 0.5) != 0.0);\n"
    "}\n",
    "fn trig_f32(x: f32, shift: i32) -> f32 {\n"
    "  if (abs(x) > 1e5) { return select(sin(x), cos(x), shift == 1); }\n"
    "  if (x == 0.0 && shift == 0) { return x; }\n"
    "  let q = round(x * 0.636619772);\n"
    "  var r = fma(-q, 1.57079637, x);\n"
    "  r = fma(-q, -4.37113883e-8, r);\n"
    "  r = fma(-q, -1.77635684e-15, r);\n"
    "  let z = r * r;\n"
    "  let s = fma(r * z, fma(fma(-1.9515295891e-4, z, 8.3321608736e-3), z, -1.6666654611e-1), r);\n"
    "  let c = fma(z * z, fma(fma(2.443315711809948e-5, z, -1.388731625493765e-3), z, 4.166664568298827e-2),\n"
    "              fma(-0.5, z, 1.0));\n"
    "  let quadrant = (i32(q) + shift) & 3;\n"
    "  let v = select(s, c, (quadrant & 1) == 1);\n"
    "  return select(v, -v, quadrant >= 2);\n"
    "}\n",
    // Float arithmetic could flush subnormals or assume no infinity or NaN, so
    // the widenings keep every pattern's bits with integer steps and bitcast.
    "fn widen_bf16(word: u32, i: u32) -> f32 {\n"
    "  return bitcast<f32>(select(word << 16u, word & 0xffff0000u, (i & 1u) == 1u));\n"
    "}\n",
    "fn widen_f16(word: u32, i: u32) -> f32 {\n"
    "  let h = (word >> ((i & 1u) * 16u)) & 0xffffu;\n"
    "  let n = (h & 0x7fffu) << 13u;\n"
    "  let e = h & 0x7c00u;\n"
    "  let wide = select(n + (112u << 23u), n + (224u << 23u), e == 0x7c00u);\n"
    "  let tiny = bitcast<u32>(f32(n >> 13u) * 0x1p-24f);\n"
    "  return bitcast<f32>(((h & 0x8000u) << 16u) | select(wide, tiny, e == 0u));\n"
    "}\n",
    "fn widen_u8(word: u32, i: u32) -> f32 { return f32((word >> ((i & 3u) * 8u)) & 0xffu); }\n",
    "fn widen_u4(word: u32, i: u32) -> f32 { return f32((word >> ((i & 7u) * 4u)) & 0xfu); }\n",
    "fn widen_e2m1(word: u32, i: u32) -> f32 {\n"
    "  let c = (word >> ((i & 7u) * 4u)) & 0xfu;\n"
    "  let wide = ((c & 7u) << 22u) + (126u << 23u);\n"
    "  return bitcast<f32>(((c & 8u) << 28u) | select(wide, (c & 1u) * 0x3f000000u, (c & 6u) == 0u));\n"
    "}\n",
    "fn widen_e4m3(word: u32, i: u32) -> f32 {\n"
    "  let c = (word >> ((i & 3u) * 8u)) & 0xffu;\n"
    "  let n = c & 0x7fu;\n"
    "  let wide = select((n << 20u) + (120u << 23u), 0x7ff00000u, n == 0x7fu);\n"
    "  let tiny = bitcast<u32>(f32(n) * 0x1p-9f);\n"
    "  return bitcast<f32>(((c & 0x80u) << 24u) | select(wide, tiny, (c & 0x78u) == 0u));\n"
    "}\n",
    "fn widen_e8m0(word: u32, i: u32) -> f32 {\n"
    "  let c = (word >> ((i & 3u) * 8u)) & 0xffu;\n"
    "  return bitcast<f32>((c << 23u) | select(0u, 0x400000u, c == 0u || c == 0xffu));\n"
    "}\n",
};

constexpr const char *helper_name[HelperCount] = {"f32_bits",   "is_nan",     "erf_f32",    "pow_f32",
                                                  "trig_f32",   "widen_bf16", "widen_f16",  "widen_u8",
                                                  "widen_u4",   "widen_e2m1", "widen_e4m3", "widen_e8m0"};

std::string call(Helper h, const std::string &args, bool (&used)[HelperCount]) {
  used[h] = true;
  if (h == Pow) used[Bits] = used[IsNan] = true;
  return std::string(helper_name[h]) + "(" + args + ")";
}

// A narrow input binding is an array<u32> holding 32 / b elements of b bits
// per word, element i in bits (i % (32 / b)) * b of word i / (32 / b): the
// tensor's bytes on a little-endian WebGPU buffer, so hosts upload them
// unchanged.
constexpr struct {
  StorageType storage;
  Helper widen;
} wgsl_widenings[] = {{StorageType::BF16, WidenBf16},
                      {StorageType::F16, WidenF16},
                      {StorageType::U8, WidenU8},
                      {StorageType::U4, WidenU4},
                      {StorageType::E2M1, WidenE2m1},
                      {StorageType::E4M3, WidenE4m3},
                      {StorageType::E8M0, WidenE8m0}};

std::string read_element(const std::string &name, StorageType storage, const std::string &index) {
  return storage == StorageType::F32 ? name + "[" + index + "]" : name + "_at(u32(" + index + "))";
}

std::string hex(uint32_t bits) {
  char text[16];
  std::snprintf(text, sizeof(text), "0x%08xu", bits);
  return text;
}

std::unordered_map<size_t, std::string> declare_bindings(const KernelInfo &info, const KernelLaunch &launch,
                                                         size_t index, std::ostringstream &out,
                                                         bool (&used)[HelperCount]) {
  std::unordered_map<size_t, std::string> names;
  const auto bindings = wgsl_stage_bindings(launch);
  for (size_t b = 0; b < bindings.size(); b++) {
    const size_t global = bindings[b];
    const std::string name = "s" + std::to_string(index) + "_" + param_name(info, global);
    const bool written = b + 1 == bindings.size();
    const StorageType storage = info.storage[global];
    out << "@group(0) @binding(" << b << ") var<storage, " << (written ? "read_write" : "read") << "> " << name
        << (storage == StorageType::F32 ? ": array<f32>;\n" : ": array<u32>;\n");
    const int per_word_shift = std::countr_zero(unsigned(32 / storage_bits(storage)));
    for (const auto &w : wgsl_widenings)
      if (w.storage == storage)
        out << "fn " << name << "_at(i: u32) -> f32 { return "
            << call(w.widen, name + "[i >> " + std::to_string(per_word_shift) + "u], i", used) << "; }\n";
    names[global] = name;
  }
  return names;
}

class Stage {
public:
  Stage(const Linearizer &lin, const KernelInfo &info, const StageDescriptor &spec,
        const KernelLaunch &launch, size_t index, std::ostringstream &out, bool (&used)[HelperCount])
      : lin(lin), info(info), spec(spec), launch(launch), index(index), out(out), used(used) {}

  void render() {
    if (groups_steps(launch.schedule)) {
      if (!spec.reduction)
        throw std::invalid_argument(
            "WGSL: a grouped reduction needs one step loop that updates one accumulator");
      tree_loop = spec.reduction->loop;
      tree_acc = spec.reduction->acc;
      tree_op = spec.reduction->update->op;
    }
    globals = declare_bindings(info, launch, index, out, used);
    if (tree_loop) {
      out << "var<workgroup> " << partial() << ": array<f32, " << launch.block_x << ">;\n";
      if (tree_op != Op::ADD)
        out << "var<workgroup> " << partial() << "_step: array<i32, " << launch.block_x << ">;\n";
    } else {
      plan_tiles();
    }
    for (const auto &tile : tiles)
      out << "var<workgroup> " << tile.name << ": array<f32, " << tile_entries(tile) << ">;\n";
    out << "@compute @workgroup_size(" << launch.block_x << ")\n"
        << "fn " << launch.entry_name
        << "(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n"
        << "    @builtin(local_invocation_index) lid: u32) {\n";
    if (tree_loop) {
      // One workgroup per output; the bound is uniform, so returning keeps
      // the barriers below in uniform control flow.
      emit("let tid = wid.y * nwg.x + wid.x;");
    } else if (tiles.empty()) {
      emit("let tid = (wid.y * nwg.x + wid.x) * ", launch.block_x, "u + lid;");
    } else {
      // A workgroup barrier needs every invocation of the workgroup, so the
      // invocations past the iterations stay, read as the last one does and
      // skip their stores.
      emit("let invocation = (wid.y * nwg.x + wid.x) * ", launch.block_x, "u + lid;");
      emit("let in_range = invocation < ", spec.iterations, "u;");
      emit("let tid = min(invocation, ", spec.iterations - 1, "u);");
    }
    if (tiles.empty())
      emit("if (tid >= ", spec.iterations, "u) { return; }");
    for (const auto &u : lin.iops)
      if (u->op == Op::DEFINE_GLOBAL) {
        const auto global = static_cast<size_t>(std::get<int>(u->arg));
        if (auto it = globals.find(global); it != globals.end())
          val_map[u->id] = it->second;
      }
    for (const auto &u : spec.external_dependencies)
      if (u->op == Op::CONST)
        constant(u);
    for (size_t pos = spec.instruction_begin; pos < spec.instruction_end; pos++)
      instruction(pos);
    indent = 0;
    emit("}");
  }

  bool tiled() const { return !tiles.empty(); }

private:
  const Linearizer &lin;
  const KernelInfo &info;
  const StageDescriptor &spec;
  const KernelLaunch &launch;
  size_t index;
  std::ostringstream &out;
  bool (&used)[HelperCount];
  std::unordered_map<size_t, std::string> globals;
  IOpPtr tree_loop, tree_acc;
  Op tree_op = Op::ADD;
  std::string selected_step;

  std::string partial() const { return "s" + std::to_string(index) + "_partial"; }
  static int bound(const IOpPtr &loop) { return std::get<int>(loop->src[0]->arg); }

  void tree_combine(const std::string &acc) {
    const std::string slot = partial() + "[lid]", other = partial() + "[lid + offset]";
    const std::string slot_step = partial() + "_step[lid]", other_step = partial() + "_step[lid + offset]";
    emit(slot, " = ", acc, ";");
    if (tree_op != Op::ADD)
      emit(slot_step, " = ", selected_step, ";");
    emit("workgroupBarrier();");
    emit("for (var offset = ", launch.block_x / 2, "u; offset > 0u; offset >>= 1u) {");
    emit("  if (lid < offset) {");
    if (tree_op == Op::ADD) {
      emit("    ", slot, " = ", slot, " + ", other, ";");
    } else {
      emit("    let mine = ", slot, ";");
      emit("    let theirs = ", other, ";");
      emit("    let mine_nan = ", helper(IsNan, "mine"), ";");
      emit("    let theirs_nan = ", helper(IsNan, "theirs"), ";");
      emit("    let later = ", other_step, " > ", slot_step, ";");
      emit("    let first_nan = theirs_nan && (!mine_nan || ", other_step, " < ", slot_step, ");");
      emit("    let better = !mine_nan && !theirs_nan && theirs", tree_op == Op::MINIMUM ? " < " : " > ", "mine;");
      emit("    let later_tie = !mine_nan && !theirs_nan && theirs == mine && later;");
      emit("    if (first_nan || better || later_tie) {");
      emit("      ", slot, " = theirs;");
      emit("      ", slot_step, " = ", other_step, ";");
      emit("    }");
    }
    emit("  }");
    emit("  workgroupBarrier();");
    emit("}");
    emit(acc, " = ", partial(), "[0];");
  }
  struct Affine {
    std::map<int, std::int64_t> coefficient_by_loop;
    std::int64_t constant = 0;
  };

  std::map<int, const IOp *> loop_by_id;

  std::optional<Affine> affine(const IOpPtr &u) {
    if (u->op == Op::CONST && u->dtype == Dtype::INT)
      return Affine{{}, std::get<int>(u->arg)};
    if (u->op == Op::LOOP) {
      loop_by_id[u->id] = u.get();
      return Affine{{{u->id, 1}}, 0};
    }
    if (u->op != Op::IADD && u->op != Op::IMUL)
      return std::nullopt;
    auto a = affine(u->src[0]), b = affine(u->src[1]);
    if (!a || !b)
      return std::nullopt;
    if (u->op == Op::IADD) {
      for (const auto &[loop, c] : b->coefficient_by_loop)
        a->coefficient_by_loop[loop] += c;
      a->constant += b->constant;
      return a;
    }
    if (!a->coefficient_by_loop.empty() && !b->coefficient_by_loop.empty())
      return std::nullopt;
    const auto &[scaled, factor] = a->coefficient_by_loop.empty() ? std::pair{*b, a->constant} : std::pair{*a, b->constant};
    Affine product{{}, scaled.constant * factor};
    for (const auto &[loop, c] : scaled.coefficient_by_loop)
      product.coefficient_by_loop[loop] = c * factor;
    return product;
  }

  size_t digit_stride(const IOp *loop) const {
    size_t inner = 1;
    for (auto l = spec.loops.rbegin(); l != spec.loops.rend() && l->get() != loop; ++l)
      inner *= static_cast<size_t>(bound(*l));
    return inner;
  }

  std::string digit(const IOp *loop, const std::string &t) const {
    const size_t inner = digit_stride(loop);
    std::string d = inner == 1 ? t : t + " / " + std::to_string(inner) + "u";
    if (loop != spec.loops.front().get())
      d = (inner == 1 ? d : "(" + d + ")") + " % " + std::to_string(std::get<int>(loop->src[0]->arg)) + "u";
    return "i32(" + d + ")";
  }

  static int start(const IOpPtr &loop) { return std::get<int>(loop->arg); }

  struct Tile {
    std::string name;
    size_t global;
    int index_id;
    Affine index;
    std::vector<IOpPtr> loops;
    std::uint32_t group_size, groups;
    size_t inner_steps;
  };
  std::vector<Tile> tiles;
  IOpPtr tiled_loop;
  bool in_tiled_loop = false;
  size_t tile_chunk = 0;
  static constexpr size_t tile_bytes = 16384;
  static std::optional<size_t> fewest_tile_sharers(StorageType storage) {
    switch (storage) {
    case StorageType::F16:
      return 2;
    case StorageType::BF16:
      return 64;
    case StorageType::F32:
    case StorageType::U8:
    case StorageType::U4:
    case StorageType::E2M1:
    case StorageType::E4M3:
    case StorageType::E8M0:
      return std::nullopt;
    }
    return std::nullopt;
  }

  bool whole_groups(size_t group) const {
    return group < launch.block_x ? launch.block_x % group == 0 : group == SIZE_MAX || group % launch.block_x == 0;
  }

  void plan_tiles() {
    // A tile holds what a buffer held when the workgroup began, and an
    // in-place stage reads back the elements it has rewritten.
    if (!spec.iterations || !spec.owned.empty())
      return;
    std::vector<IOpPtr> open;
    std::set<std::pair<size_t, int>> loaded_before;
    const auto in_nest = [&](const IOpPtr &loop) {
      return std::find(spec.loops.begin(), spec.loops.end(), loop) != spec.loops.end();
    };
    for (size_t pos = spec.instruction_begin; pos < spec.instruction_end; pos++) {
      const auto &u = lin.iops[pos];
      if (u->op == Op::LOOP && !in_nest(u))
        open.push_back(u);
      else if (u->op == Op::ENDLOOP && !in_nest(u->src[0]))
        open.pop_back();
      if (u->op != Op::LOAD)
        continue;
      const auto global = static_cast<size_t>(std::get<int>(u->src[0]->arg));
      if (open.empty())
        loaded_before.emplace(global, u->src[1]->id);
      if (open.empty() || (tiled_loop && open.front() != tiled_loop))
        continue;
      const auto smallest = fewest_tile_sharers(info.storage[global]);
      if (!smallest || loaded_before.count({global, u->src[1]->id}) ||
          std::any_of(tiles.begin(), tiles.end(),
                      [&](const Tile &t) { return t.global == global && t.index_id == u->src[1]->id; }))
        continue;
      auto at = affine(u->src[1]);
      if (!at)
        continue;
      size_t group = SIZE_MAX;
      for (const auto &[id, c] : at->coefficient_by_loop)
        if (c && std::any_of(spec.loops.begin(), spec.loops.end(), [&](const IOpPtr &l) { return l->id == id; }))
          group = std::min(group, digit_stride(loop_by_id.at(id)));
      if (group < *smallest || !whole_groups(group))
        continue;
      size_t inner_steps = 1;
      for (auto l = open.begin() + 1; l != open.end(); ++l)
        inner_steps *= static_cast<size_t>(bound(*l) - start(*l));
      const std::uint32_t groups = group >= launch.block_x ? 1 : launch.block_x / static_cast<std::uint32_t>(group);
      tiled_loop = open.front();
      tiles.push_back({"s" + std::to_string(index) + "_tile" + std::to_string(tiles.size()), global, u->src[1]->id,
                       std::move(*at), open, static_cast<std::uint32_t>(std::min<size_t>(group, launch.block_x)),
                       groups, inner_steps});
    }
    size_t per_step = 0;
    for (const auto &t : tiles)
      per_step += t.groups * t.inner_steps * sizeof(float);
    const size_t steps = tiled_loop ? static_cast<size_t>(bound(tiled_loop) - start(tiled_loop)) : 0;
    tile_chunk = per_step ? std::min(steps, tile_bytes / per_step) : 0;
    // WebGPU rounds each workgroup variable up to 16 bytes.
    const auto allocated = [&] {
      size_t bytes = 0;
      for (const auto &t : tiles)
        bytes += (tile_entries(t) * sizeof(float) + 15) / 16 * 16;
      return bytes;
    };
    while (tile_chunk && allocated() > tile_bytes)
      --tile_chunk;
    if (!tile_chunk) {
      tiles.clear();
      tiled_loop = nullptr;
    }
  }

  size_t tile_entries(const Tile &t) const { return t.groups * tile_chunk * t.inner_steps; }
  std::string chunk_name() const { return "c" + std::to_string(tiled_loop->id); }

  struct TileElement {
    std::string value, step;
  };

  TileElement tile_element(const Tile &t, const std::string &e, const std::string &chunk) {
    const std::string prefix = t.name + "_", per_group = std::to_string(tile_chunk * t.inner_steps) + "u";
    const std::string r = prefix + "r";
    emit("let ", r, " = ", e, " % ", per_group, ";");
    std::map<const IOp *, std::string> values;
    size_t stride = t.inner_steps;
    for (const auto &loop : t.loops) {
      const std::string name = prefix + std::to_string(loop->id);
      if (loop == t.loops.front()) {
        emit("let ", name, " = ", chunk, " + i32(", r, " / ", t.inner_steps, "u);");
      } else {
        const size_t steps = static_cast<size_t>(bound(loop) - start(loop));
        stride /= steps;
        emit("let ", name, " = ", start(loop) ? int_literal(start(loop)) + " + " : "", "i32(", r, " / ", stride, "u % ",
             steps, "u);");
      }
      values[loop.get()] = name;
    }
    const std::string thread = prefix + "t";
    emit("let ", thread, " = min((wid.y * nwg.x + wid.x) * ", launch.block_x, "u + ", e, " / ", per_group, " * ",
         t.group_size, "u, ", spec.iterations - 1, "u);");
    std::string sum = t.index.constant ? int_literal(static_cast<int>(t.index.constant)) : "";
    for (const auto &[id, c] : t.index.coefficient_by_loop) {
      if (!c)
        continue;
      const IOp *loop = loop_by_id.at(id);
      const auto found = values.find(loop);
      sum += (sum.empty() ? "" : " + ") + (found != values.end() ? found->second : digit(loop, thread)) +
             (c == 1 ? "" : " * " + int_literal(static_cast<int>(c)));
    }
    if (sum.empty())
      sum = "0";
    return {read_element(globals.at(t.global), info.storage[t.global], sum), values.at(t.loops.front().get())};
  }

  void open_tiled_loop(const IOpPtr &u, const std::string &i) {
    const std::string chunk = chunk_name(), end = val(u->src[0]);
    emit("for (var ", chunk, ": i32 = ", int_literal(start(u)), "; ", chunk, " < ", end, "; ", chunk, " += ",
         tile_chunk, ") {");
    indent++;
    emit("workgroupBarrier();");
    for (const auto &t : tiles) {
      const std::string e = t.name + "_e";
      emit("for (var ", e, ": u32 = lid; ", e, " < ", tile_entries(t), "u; ", e, " += ", launch.block_x, "u) {");
      indent++;
      const auto [value, step] = tile_element(t, e, chunk);
      emit("if (", step, " < ", end, ") { ", t.name, "[", e, "] = ", value, "; }");
      indent--;
      emit("}");
    }
    emit("workgroupBarrier();");
    emit("for (var ", i, ": i32 = ", chunk, "; ", i, " < min(", chunk, " + ", tile_chunk, ", ", end, "); ", i, "++) {");
    indent++;
  }

  std::string tile_read(const Tile &t) {
    std::string at;
    if (t.groups > 1)
      at += "lid / " + std::to_string(t.group_size) + "u * " + std::to_string(tile_chunk * t.inner_steps) + "u + ";
    size_t stride = t.inner_steps;
    for (const auto &loop : t.loops) {
      const bool outer = loop == t.loops.front();
      if (!outer)
        stride /= static_cast<size_t>(bound(loop) - start(loop));
      const std::string from = outer ? chunk_name() : int_literal(start(loop));
      at += "u32(" + val(loop) + (from == "0" ? "" : " - " + from) + ")" +
            (stride == 1 ? "" : " * " + std::to_string(stride) + "u") + (loop == t.loops.back() ? "" : " + ");
    }
    return t.name + "[" + at + "]";
  }

  std::unordered_map<int, std::string> val_map;
  size_t indent = 1;
  // The lanes of an output block load the same element; a shader compiler
  // merges repeated f32 loads but not repeated widenings.
  struct Widened {
    std::string value;
    size_t depth;
  };
  std::map<std::pair<size_t, int>, Widened> widened_by_global_and_index;

  template <class... Parts> void emit(const Parts &...parts) {
    out << std::string(indent * 2, ' ');
    (out << ... << parts);
    out << "\n";
  }

  const std::string &val(const IOpPtr &u) const {
    auto it = val_map.find(u->id);
    if (it == val_map.end())
      throw std::logic_error("WGSL: stage " + std::to_string(index) + " uses " + op_to_str(u->op) +
                             " %" + std::to_string(u->id) + " outside its bindings or scope");
    return it->second;
  }

  std::string helper(Helper h, const std::string &args) { return call(h, args, used); }

  // A runtime value, never a constant expression: WGSL evaluates those when
  // it creates the shader and rejects one that is or computes an infinity or
  // NaN, such as sqrt(-1.0) or exp(100.0).
  std::string float_literal(float value) { return helper(Bits, hex(float_bits(value))); }

  static std::string int_literal(int value) {
    return value == INT_MIN ? std::string("bitcast<i32>(0x80000000u)") : std::to_string(value);
  }

  void constant(const IOpPtr &u) {
    val_map[u->id] = u->dtype == Dtype::FLOAT ? float_literal(std::get<float>(u->arg))
                                              : int_literal(std::get<int>(u->arg));
  }

  std::string elementwise(const IOp &node, const std::vector<std::string> &a) {
    switch (node.op) {
    case Op::ADD:
      return a[0] + " + " + a[1];
    case Op::SUB:
      return a[0] + " - " + a[1];
    case Op::MUL:
      return a[0] + " * " + a[1];
    case Op::DIV:
      return a[0] + " / " + a[1];
    case Op::MINIMUM:
    case Op::MAXIMUM:
      return "select(" + a[1] + ", " + a[0] + ", " + a[0] + (node.op == Op::MINIMUM ? " < " : " > ") +
             a[1] + " || " + helper(IsNan, a[0]) + ")";
    case Op::CMPLT:
      return "select(0.0, 1.0, " + a[0] + " < " + a[1] + ")";
    case Op::CMPEQ:
      return "select(0.0, 1.0, " + a[0] + " == " + a[1] + ")";
    case Op::WHERE:
      return "select(" + a[2] + ", " + a[1] + ", " + a[0] + " != 0.0 || " + helper(IsNan, a[0]) + ")";
    case Op::EXP:
      return "exp(" + a[0] + ")";
    case Op::LOG:
      return "log(" + a[0] + ")";
    case Op::SQRT:
      return "sqrt(" + a[0] + ")";
    case Op::ABS:
      return "abs(" + a[0] + ")";
    case Op::TANH:
      return "tanh(" + a[0] + ")";
    case Op::ERF:
      return helper(Erf, a[0]);
    case Op::POW:
      return helper(Pow, a[0] + ", " + a[1]);
    case Op::SIN:
      return helper(Trig, a[0] + ", 0");
    case Op::COS:
      return helper(Trig, a[0] + ", 1");
    default:
      throw std::logic_error("WGSL: no elementwise spelling for " + op_to_str(node.op));
    }
  }

  void rand(const IOp &u, const std::string &name) {
    auto mix = [&](const std::string &x) {
      for (int k = 0; k < 3; k++) {
        emit(x, " ^= ", x, " >> ", rand_mix_shifts[k], "u;");
        if (k < 2)
          emit(x, " *= ", hex(rand_mix_multipliers[k]), ";");
      }
    };
    const std::string key = name + "_key", h = name + "_h";
    emit("var ", key, ": u32 = bitcast<u32>(", val(u.src[0]), ");");
    mix(key);
    emit(key, " ^= ", hex(static_cast<uint32_t>(std::get<int>(u.arg))), ";");
    mix(key);
    emit("var ", h, ": u32 = bitcast<u32>(", val(u.src[1]), ");");
    mix(h);
    emit(h, " ^= ", key, ";");
    mix(h);
    emit("let ", name, " = f32(", h, " >> 8u) * ", float_literal(0x1p-24f), ";");
  }

  void instruction(size_t pos) {
    const auto &u = lin.iops[pos];
    const std::string name = "v" + std::to_string(u->id);
    switch (u->op) {
    case Op::CONST:
      constant(u);
      break;
    case Op::LOOP: {
      const std::string i = "idx" + std::to_string(u->id);
      val_map[u->id] = i;
      if (std::find(spec.loops.begin(), spec.loops.end(), u) != spec.loops.end()) {
        emit("let ", i, " = ", digit(u.get(), "tid"), ";");
      } else if (u == tiled_loop) {
        open_tiled_loop(u, i);
        in_tiled_loop = true;
      } else if (u == tree_loop) {
        emit("for (var ", i, ": i32 = ", int_literal(std::get<int>(u->arg)), " + i32(lid); ", i, " < ",
             val(u->src[0]), "; ", i, " += ", launch.block_x, ") {");
        indent++;
      } else {
        emit("for (var ", i, ": i32 = ", int_literal(std::get<int>(u->arg)), "; ", i, " < ",
             val(u->src[0]), "; ", i, "++) {");
        indent++;
      }
      break;
    }
    case Op::ENDLOOP:
      if (std::find(spec.loops.begin(), spec.loops.end(), u->src[0]) == spec.loops.end()) {
        if (u->src[0] == tiled_loop)
          in_tiled_loop = false;
        for (int closed = u->src[0] == tiled_loop ? 2 : 1; closed > 0; closed--) {
          indent--;
          emit("}");
        }
        std::erase_if(widened_by_global_and_index, [&](const auto &entry) { return entry.second.depth > indent; });
      }
      if (tree_loop && u->src[0] == tree_loop)
        tree_combine(val(tree_acc));
      break;
    case Op::IADD:
    case Op::IMUL:
    case Op::IDIV:
    case Op::IREM: {
      const char *symbol = u->op == Op::IADD   ? " + "
                           : u->op == Op::IMUL ? " * "
                           : u->op == Op::IDIV ? " / "
                                               : " % ";
      emit("let ", name, ": i32 = ", val(u->src[0]), symbol, val(u->src[1]), ";");
      val_map[u->id] = name;
      break;
    }
    case Op::INDEX: {
      const std::string &x = val(u->src[0]);
      const int bound = std::get<int>(u->arg);
      if (u->src.size() == 2) {
        // Typed: two constant operands would make an abstract integer, and WGSL
        // rejects a bitcast of a negative one.
        const std::string d = name + "_d";
        emit("let ", d, ": i32 = ", x, " - ", val(u->src[1]), ";");
        emit("let ", name, " = select(0, ", d, ", bitcast<u32>(", d, ") < ", bound, "u);");
      } else {
        emit("let ", name, " = select(0, i32(", x, "), ", x, " >= 0.0 && ", x, " < ",
             float_literal(static_cast<float>(bound)), ");");
      }
      val_map[u->id] = name;
      break;
    }
    case Op::ITOF:
      emit("let ", name, " = f32(", val(u->src[0]), ");");
      val_map[u->id] = name;
      break;
    case Op::LOAD: {
      const auto global = static_cast<size_t>(std::get<int>(u->src[0]->arg));
      const StorageType storage = info.storage[global];
      const std::pair key{global, u->src[1]->id};
      if (const auto it = widened_by_global_and_index.find(key); it != widened_by_global_and_index.end()) {
        val_map[u->id] = it->second.value;
        break;
      }
      const auto tile = std::find_if(tiles.begin(), tiles.end(), [&](const Tile &t) {
        return in_tiled_loop && t.global == global && t.index_id == u->src[1]->id;
      });
      emit("let ", name, " = ",
           tile != tiles.end() ? tile_read(*tile) : read_element(val(u->src[0]), storage, val(u->src[1])), ";");
      if (storage != StorageType::F32) widened_by_global_and_index[key] = {name, indent};
      val_map[u->id] = name;
      break;
    }
    case Op::STORE:
      emit(tree_loop ? "if (lid == 0u) { " : tiles.empty() ? "" : "if (in_range) { ", val(u->src[0]), "[",
           val(u->src[1]), "] = ", val(u->src[2]), tree_loop || !tiles.empty() ? "; }" : ";");
      break;
    case Op::DEFINE_ACC:
      emit("var ", name, ": f32 = ", val(u->src[0]), ";");
      val_map[u->id] = name;
      if (u == tree_acc && tree_loop && tree_op != Op::ADD) {
        selected_step = name + "_step";
        emit("var ", selected_step, ": i32 = 0;");
      }
      break;
    case Op::READ_ACC:
      emit("let ", name, " = ", val(u->src[0]), ";");
      val_map[u->id] = name;
      break;
    case Op::WRITE_ACC:
      emit(val(u->src[0]), " = ", val(u->src[1]), ";");
      break;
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
    case Op::COS: {
      std::vector<std::string> args;
      for (const auto &operand : u->src)
        args.push_back(val(operand));
      if (!selected_step.empty() && u == spec.reduction->update) {
        emit("let ", name, "_keep = ", args[0], u->op == Op::MINIMUM ? " < " : " > ", args[1], " || ",
             helper(IsNan, args[0]), ";");
        emit("let ", name, " = select(", args[1], ", ", args[0], ", ", name, "_keep);");
        emit("if (!", name, "_keep) { ", selected_step, " = ", val(tree_loop), "; }");
        val_map[u->id] = name;
        break;
      }
      emit("let ", name, " = ", elementwise(*u, args), ";");
      val_map[u->id] = name;
      break;
    }
    case Op::RAND:
      rand(*u, name);
      val_map[u->id] = name;
      break;
    default:
      throw std::runtime_error("WGSL: unsupported stage instruction " + op_to_str(u->op));
    }
  }
};

// 16384 bytes is the workgroup storage WebGPU guarantees
// (maxComputeWorkgroupStorageSize).
std::uint32_t attention_tile(const Attention &a) {
  const std::uint32_t key_bytes = 16 * static_cast<std::uint32_t>((a.head() + 3) / 4 + (a.value_head() + 3) / 4);
  std::uint32_t tile = std::min<std::uint32_t>(64, std::bit_ceil(static_cast<std::uint32_t>(a.keys())));
  while (tile > 1 && tile * key_bytes > 16384)
    tile /= 2;
  return tile;
}

struct AttentionOperand {
  std::string buffer, offset;
  StorageType storage;
  std::vector<std::int64_t> strides;
  std::int64_t stride(size_t from_end) const { return strides[strides.size() - from_end]; }
  std::string at(const std::string &index) const { return read_element(buffer, storage, index); }
};

size_t buffer_of(const KernelPlan &plan, const IOpPtr &source) {
  size_t global = 0;
  while (plan.buffer_specs.at(global).source != source)
    global++;
  return global;
}

AttentionOperand attention_operand(const KernelPlan &plan, const KernelInfo &info, const IOp &matmul, int side,
                                   const std::unordered_map<size_t, std::string> &names) {
  auto view = matmul_operand(plan.buffer_specs, matmul.src[side]);
  const size_t global = buffer_of(plan, view.source);
  const std::int64_t matrix = static_cast<std::int64_t>(matmul.shape.end()[-2]) * matmul.shape.back();
  std::string offset;
  for (const MatmulTerm &t : matmul_terms(matmul, side, view.strides)) {
    if (t.divisor < matrix)
      continue;
    std::string term = "lead";
    if (t.divisor > matrix)
      term += " / " + std::to_string(t.divisor / matrix) + "u";
    if (t.extent)
      term += " % " + std::to_string(t.extent) + "u";
    if (t.stride != 1)
      term += " * " + std::to_string(t.stride) + "u";
    offset += (offset.empty() ? "" : " + ") + term;
  }
  return {names.at(global), offset.empty() ? "0u" : offset, info.storage[global], std::move(view.strides)};
}

AttentionOperand mask_operand(const KernelPlan &plan, const KernelInfo &info, const Attention &a,
                              const std::unordered_map<size_t, std::string> &names) {
  auto view = matmul_operand(plan.buffer_specs, a.mask);
  const size_t global = buffer_of(plan, view.source);
  const auto &shape = a.product->shape;
  std::vector<std::int64_t> strides(shape.size(), 0);
  const size_t skipped = shape.size() - a.mask->shape.size();
  for (size_t i = skipped; i < shape.size(); i++)
    if (a.mask->shape[i - skipped] != 1)
      strides[i] = view.strides[i - skipped];
  std::string offset;
  std::int64_t below = 1;
  for (size_t i = shape.size() - 2; i-- > 0;) {
    if (strides[i] && shape[i] != 1) {
      std::string term = "lead";
      if (below > 1)
        term += " / " + std::to_string(below) + "u";
      if (i > 0)
        term += " % " + std::to_string(shape[i]) + "u";
      if (strides[i] != 1)
        term += " * " + std::to_string(strides[i]) + "u";
      offset += (offset.empty() ? "" : " + ") + term;
    }
    below *= shape[i];
  }
  return {names.at(global), offset.empty() ? "0u" : offset, info.storage[global], strides};
}

void attention_stage(const KernelPlan &plan, const KernelInfo &info, const Attention &a,
                     const KernelLaunch &launch, size_t index, std::ostringstream &out,
                     bool (&used)[HelperCount]) {
  used[Bits] = true;
  const auto names = declare_bindings(info, launch, index, out, used);
  const std::string prefix = "s" + std::to_string(index) + "_";
  const std::string keys = prefix + "keys", values = prefix + "values";
  const std::string &output = names.at(launch.destination_buffer);
  const auto q = attention_operand(plan, info, *a.product, 0, names),
             k = attention_operand(plan, info, *a.product, 1, names),
             v = attention_operand(plan, info, *a.value, 1, names);
  const auto mask = a.mask ? std::optional(mask_operand(plan, info, a, names)) : std::nullopt;
  const int head = a.head(), width = a.value_head(), queries = a.queries(), count = a.keys();
  const int d4 = (head + 3) / 4, w4 = (width + 3) / 4;
  const std::uint32_t tile = attention_tile(a), tail = static_cast<std::uint32_t>(count) % tile;
  const std::uint64_t blocks = (static_cast<std::uint64_t>(queries) + wgsl_attention_rows - 1) / wgsl_attention_rows;
  auto u = [](auto n) { return std::to_string(n) + "u"; };
  auto times = [&](const std::string &x, std::int64_t n) { return n == 1 ? x : x + " * " + u(n); };
  auto f32 = [](float x) { return "f32_bits(" + hex(float_bits(x)) + ")"; };
  auto line = [&](int indent, const std::string &text) { out << std::string(2 * indent, ' ') << text << "\n"; };
  auto last_key = [&](const std::string &key) { return "min(" + key + ", " + u(count - 1) + ")"; };
  out << "var<workgroup> " << keys << ": array<vec4<f32>, " << tile * d4 << ">;\n";
  out << "var<workgroup> " << values << ": array<vec4<f32>, " << tile * w4 << ">;\n";
  out << "@compute @workgroup_size(" << launch.block_x << ")\n"
      << "fn " << launch.entry_name
      << "(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n"
      << "    @builtin(local_invocation_index) lid: u32) {\n";
  // g is the same across a workgroup, so returning keeps the barriers below
  // in uniform control flow.
  line(1, "let g = wid.y * nwg.x + wid.x;");
  line(1, "if (g >= " + u(launch.grid_x) + ") { return; }");
  line(1, "let lead = g / " + u(blocks) + ";");
  line(1, "let query = g % " + u(blocks) + " * " + u(wgsl_attention_rows) + " + lid;");
  line(1, "let row = min(query, " + u(queries - 1) + ");");
  line(1, "let qa = " + q.offset + " + " + times("row", q.stride(2)) + ";");
  for (int i = 0; i < d4; i++) {
    std::string lanes;
    for (int c = 4 * i; c < 4 * i + 4; c++)
      lanes += (c > 4 * i ? ", " : "") +
               (c < head ? q.at(c ? "qa + " + u(c * q.stride(1)) : "qa") : std::string("0.0"));
    line(1, "let q" + std::to_string(i) + " = vec4<f32>(" + lanes + ");");
  }
  line(1, "let ka = " + k.offset + ";");
  line(1, "let va = " + v.offset + ";");
  if (mask) {
    std::string ma = mask->offset == "0u" ? "" : mask->offset;
    if (mask->stride(2))
      ma += (ma.empty() ? "" : " + ") + times("row", mask->stride(2));
    line(1, "let ma = " + (ma.empty() ? std::string("0u") : ma) + ";");
  }
  line(1, "let neg_inf = " + f32(-std::numeric_limits<float>::infinity()) + ";");
  line(1, "var m = neg_inf;");
  line(1, "var l = 0.0;");
  for (int i = 0; i < w4; i++)
    line(1, "var a" + std::to_string(i) + " = vec4<f32>(0.0);");
  line(1, "for (var j0 = 0u; j0 < " + u(count) + "; j0 += " + u(tile) + ") {");
  line(2, "workgroupBarrier();");
  const int widest = std::max(d4, w4);
  line(2, "for (var e = lid; e < " + u(tile * widest) + "; e += " + u(wgsl_attention_rows) + ") {");
  auto load = [&](const std::string &tile_name, const AttentionOperand &x, const std::string &start,
                  std::int64_t key_stride, std::int64_t lane_stride, int extent, int vec4s) {
    const int indent = vec4s < widest ? 4 : 3;
    if (vec4s < widest)
      line(3, "if (e < " + u(tile * vec4s) + ") {");
    line(indent, "let j = " + (tail ? last_key("j0 + e / " + u(vec4s)) : "j0 + e / " + u(vec4s)) + ";");
    line(indent, "let h = e % " + u(vec4s) + " * 4u;");
    line(indent, "let x = " + start + " + " + times("j", key_stride) + ";");
    std::string lanes;
    for (int c = 0; c < 4; c++) {
      const std::string lane = c ? "h + " + u(c) : "h";
      const bool padded = extent % 4 && c >= extent % 4;
      const std::string element = padded ? "min(" + lane + ", " + u(extent - 1) + ")"
                                  : c && lane_stride != 1 ? "(" + lane + ")"
                                                          : lane;
      const std::string read = x.at("x + " + times(element, lane_stride));
      lanes += (c ? ", " : "") + (padded ? "select(0.0, " + read + ", " + lane + " < " + u(extent) + ")" : read);
    }
    line(indent, tile_name + "[e] = vec4<f32>(" + lanes + ");");
    if (vec4s < widest)
      line(3, "}");
  };
  line(3, "{");
  load(keys, k, "ka", k.stride(1), k.stride(2), head, d4);
  line(3, "}");
  line(3, "{");
  load(values, v, "va", v.stride(2), v.stride(1), width, w4);
  line(3, "}");
  line(2, "}");
  line(2, "workgroupBarrier();");
  for (std::uint32_t t = 0; t < tile; t++) {
    std::string dots;
    for (int i = 0; i < d4; i++)
      dots += (i ? " + " : "") + std::string("dot(q") + std::to_string(i) + ", " + keys + "[" + u(t * d4 + i) + "])";
    std::string score = a.scale == 1.0f && !a.divides ? dots
                        : "(" + dots + (a.divides ? ") / " : ") * ") + f32(a.scale);
    if (mask) {
      const std::string key = tail && t >= tail ? last_key("j0 + " + u(t))
                              : t               ? "j0 + " + u(t)
                                                : "j0";
      const std::int64_t stride = mask->stride(1);
      score += " + " + mask->at(stride == 0   ? "ma"
                                : stride == 1 ? "ma + " + key
                                              : "ma + (" + key + ") * " + u(stride));
    }
    line(2, "let x" + std::to_string(t) + " = " + score + ";");
  }
  line(2, "var top = m;");
  for (std::uint32_t t = 0; t < tile; t++)
    line(2, "top = max(top, x" + std::to_string(t) + ");");
  // exp(-inf - -inf) is NaN, so while every score so far is -inf the weights
  // shift by 0 instead and come out 0, as Baseline's do.
  line(2, "let shift = select(top, 0.0, top == neg_inf);");
  line(2, "let c = exp(m - shift);");
  line(2, "m = top;");
  line(2, "l = l * c;");
  for (int i = 0; i < w4; i++)
    line(2, "a" + std::to_string(i) + " = a" + std::to_string(i) + " * c;");
  for (std::uint32_t t = 0; t < tile; t++) {
    const bool masked = tail && t >= tail;
    line(2, masked ? "if (j0 + " + u(t) + " < " + u(count) + ") {" : "{");
    line(3, "let p = exp(x" + std::to_string(t) + " - shift);");
    line(3, "l = l + p;");
    for (int i = 0; i < w4; i++)
      line(3, "a" + std::to_string(i) + " = a" + std::to_string(i) + " + p * " + values + "[" + u(t * w4 + i) + "];");
    line(2, "}");
  }
  line(1, "}");
  line(1, "if (query < " + u(queries) + ") {");
  line(2, "let o = (lead * " + u(queries) + " + query) * " + u(width) + ";");
  for (int c = 0; c < width; c++)
    line(2, output + "[o + " + u(c) + "] = a" + std::to_string(c / 4) + "." + "xyzw"[c % 4] + " / l;");
  line(1, "}");
  out << "}\n";
}

}

std::vector<size_t> wgsl_stage_bindings(const KernelLaunch &launch) {
  std::vector<size_t> bindings = launch.read_buffers;
  bindings.push_back(launch.destination_buffer);
  return bindings;
}

constexpr std::size_t wgsl_small_tiled_stage = std::size_t(1) << 16;

WgslCode generate_wgsl(const KernelPlan &plan, const std::string &kernel_name) {
  validate_kernel_name(kernel_name);
  Linearizer lin;
  lin.linearize(plan, genType::WGSL, true);
  const auto info = validate_stages(lin, kernel_name);
  const auto stages = lowered_stages(plan, lin);
  WgslCode code;
  std::string body;
  bool used[HelperCount] = {};
  auto prelude = [](const bool (&helpers)[HelperCount]) {
    std::string text;
    for (int h = 0; h < HelperCount; h++)
      if (helpers[h])
        text += helper_source[h];
    return text + (text.empty() ? "" : "\n");
  };
  const auto fused = attentions(plan);
  for (size_t k = 0; k < stages.size(); k++) {
    const StagePlan &stage = *stages[k];
    const StageDescriptor &spec = lin.stage_specs[k];
    const bool attention = stage.schedule.kind == ScheduleKind::WgslAttention;
    if (stage.schedule.kind != ScheduleKind::Scalar && stage.schedule.kind != ScheduleKind::ScatterInPlace &&
        !attention)
      throw std::invalid_argument("WGSL: unsupported stage schedule " +
                                  schedule_name(stage.schedule.kind));
    const Attention *a = attention ? &fused[static_cast<size_t>(&stage - plan.stages.data())].value() : nullptr;
    const bool tree = groups_steps(stage.schedule);
    const std::uint32_t size = a      ? static_cast<std::uint32_t>(wgsl_attention_rows)
                               : tree ? static_cast<std::uint32_t>(loop_nest(stage).partials())
                                      : wgsl_workgroup_size;
    const uint64_t groups =
        a      ? a->leads() * ((static_cast<uint64_t>(a->queries()) + size - 1) / size)
        : tree ? spec.iterations
               : (static_cast<uint64_t>(spec.iterations) + size - 1) / size;
    if (groups > std::numeric_limits<uint32_t>::max())
      throw std::overflow_error("WGSL stage workgroup count exceeds uint32 range");
    KernelLaunch launch{stage_name(kernel_name, k), static_cast<uint32_t>(groups), size,
                        spec.output_numel, stage.destination_buffer, stage.read_buffers};
    launch.schedule = stage.schedule;
    std::ostringstream text;
    text.imbue(std::locale::classic());
    bool stage_used[HelperCount] = {};
    if (a) {
      attention_stage(plan, info, *a, launch, k, text, stage_used);
    } else {
      Stage scalar(lin, info, spec, launch, k, text, stage_used);
      scalar.render();
      if (scalar.tiled() && spec.iterations < wgsl_small_tiled_stage) {
        launch.block_x = wgsl_workgroup_size / 2;
        launch.grid_x = static_cast<std::uint32_t>((spec.iterations + launch.block_x - 1) / launch.block_x);
        text.str("");
        std::fill(std::begin(stage_used), std::end(stage_used), false);
        Stage(lin, info, spec, launch, k, text, stage_used).render();
      }
    }
    for (int h = 0; h < HelperCount; h++)
      used[h] = used[h] || stage_used[h];
    body += (k ? "\n" : "") + text.str();
    launch.source = prelude(stage_used) + text.str();
    code.launches.push_back(std::move(launch));
  }
  code.source = prelude(used) + body;
  return code;
}
