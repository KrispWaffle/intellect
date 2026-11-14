#include "viz/trace.hpp"
#include "viz/server.hpp"
#include "viz/system.hpp"
#include "compiler/graph.hpp"
#include "compiler/linearize.hpp"
#include "compiler/program_plan.hpp"
#include "compiler/schedule.hpp"
#include "support/json.hpp"
#include "viz_viewer.hpp" // generated from viewer.html by cmake/EmbedFile.cmake
#include <algorithm>
#include <atomic>
#include <bit>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string_view>
#include <thread>
#ifndef _WIN32
#include <unistd.h>
#endif
#include <unordered_map>
#include <unordered_set>

namespace viz {

namespace {

constexpr size_t max_kernels = 2000;
constexpr size_t max_events = 250000;
// A metric keeps this many buckets of steps, each twice as wide whenever it
// fills them, so a run of any length keeps its whole curve.
constexpr size_t max_metric_buckets = 4096;
constexpr size_t max_metric_names = 256;
// Events kept one by one per series; the rest of a series is only summarized.
constexpr size_t max_series_events = 500;
constexpr size_t max_series = 4096;
constexpr size_t max_checked = 4096;
constexpr std::uint32_t max_bins = 512;
// Node entries all rewrite snapshots of one kernel may write; later rewrites
// are listed without a graph.
constexpr size_t snapshot_budget = 400000;
constexpr std::string_view placeholder = "__INTELLECT_VIZ_TRACE__";
#if defined(__clang__)
constexpr const char *built_with = "Clang " __clang_version__;
#elif defined(__GNUC__)
constexpr const char *built_with = "GCC " __VERSION__;
#elif defined(_MSC_VER)
#define INTELLECT_TEXT_(x) #x
#define INTELLECT_TEXT(x) INTELLECT_TEXT_(x)
constexpr const char *built_with = "MSVC " INTELLECT_TEXT(_MSC_FULL_VER);
#else
constexpr const char *built_with = "";
#endif
constexpr std::string_view source_placeholder = "__INTELLECT_VIZ_SOURCE__";

// One box in a graph view. Graph steps list node indices, so a node shared by
// several snapshots is written once.
struct Node {
  std::string op, arg, detail;
  std::string tint; // op whose color to use, for STAGE nodes
  std::vector<int> shape;
  int id = -1;
  std::vector<int> src;
};

struct Step {
  std::string kind, name;
  int root = -1;
  std::vector<int> nodes;
  std::string extra; // further JSON members, each starting with ','
};

struct Event {
  std::string category, lane, label;
  double ts = 0, dur = 0;
  std::uint64_t kernel = 0;
  bool failed = false;
  std::vector<std::pair<std::string, double>> details;
};

// Every event of one kind: one category, lane, kernel and label, such as one
// kernel's runs. It counts all of them, however many are kept one by one, and
// places them in time: bin i covers [i, i + 1) * State::bin_us.
struct Series {
  std::string category, lane, label;
  std::uint64_t kernel = 0;
  std::uint64_t count = 0, failed = 0;
  double total = 0, min = 0, max = 0, end = 0;
  std::vector<std::pair<std::string, double>> details; // summed over events
  struct Bin {
    std::uint32_t index;
    std::uint32_t count; // events that start in the bin
    double busy;         // time events spend in the bin
    double max;          // longest event that starts in the bin
  };
  std::vector<Bin> bins; // by index; a bin nothing touched is left out
  // A live run's relay lacks the numbers above, and the bins from
  // first_unsent on, as they are now.
  bool dirty = true;
  std::uint32_t first_unsent = 0;

  Bin &bin(std::uint32_t index) {
    // Events arrive nearly in order, so the bin is usually the last.
    auto at = bins.end();
    while (at != bins.begin() && std::prev(at)->index >= index)
      --at;
    if (at == bins.end() || at->index != index)
      at = bins.insert(at, {index, 0, 0, 0});
    return *at;
  }
};

// What stays the same for the whole run, read once.
struct RunFacts {
  std::string command, directory, host, commit, branch, cpu;
};

// The commit and branch checked out in the repository around `from`, read
// from its files so no git is needed: HEAD names a branch or a commit, and a
// branch's commit is a loose ref or a line of packed-refs. A worktree's .git
// is a file that names its own directory, whose commondir holds the refs.
void read_git(std::filesystem::path from, RunFacts &facts) {
  namespace fs = std::filesystem;
  auto first_line = [](const fs::path &path) {
    std::ifstream file(path);
    std::string line;
    std::getline(file, line);
    while (!line.empty() && (line.back() == '\r' || line.back() == ' '))
      line.pop_back();
    return line;
  };
  std::error_code ec;
  fs::path git;
  for (;; from = from.parent_path()) {
    if (fs::exists(from / ".git", ec)) {
      git = from / ".git";
      break;
    }
    if (!from.has_parent_path() || from == from.parent_path())
      return;
  }
  if (fs::is_regular_file(git, ec)) {
    const std::string line = first_line(git);
    if (!line.starts_with("gitdir: "))
      return;
    git = (git.parent_path() / line.substr(8)).lexically_normal();
  }
  fs::path common = git;
  if (const std::string line = first_line(git / "commondir"); !line.empty())
    common = (git / line).lexically_normal();
  const std::string head = first_line(git / "HEAD");
  if (!head.starts_with("ref: ")) {
    facts.commit = head;
    return;
  }
  const std::string ref = head.substr(5);
  facts.branch = ref.starts_with("refs/heads/") ? ref.substr(11) : ref;
  for (const fs::path &base : {git, common})
    if (facts.commit.empty())
      facts.commit = first_line(base / ref);
  std::ifstream packed(common / "packed-refs");
  for (std::string line; facts.commit.empty() && std::getline(packed, line);)
    if (line.size() > 41 && line.compare(41, std::string::npos, ref) == 0)
      facts.commit = line.substr(0, 40);
}

RunFacts read_run_facts() {
  RunFacts f;
  std::error_code ec;
  f.directory = std::filesystem::current_path(ec).string();
  // The intellect command sets this for the program it compiles and runs,
  // whose own command line is a cache path.
  if (const char *command = std::getenv("INTELLECT_VIZ_COMMAND"); command && *command) {
    f.command = command;
  } else if (std::ifstream file("/proc/self/cmdline", std::ios::binary); file) {
    std::string all((std::istreambuf_iterator<char>(file)), {});
    for (size_t at = 0; at < all.size(); at += std::strlen(all.c_str() + at) + 1)
      f.command += (at ? " " : "") + std::string(all.c_str() + at);
  }
#ifdef _WIN32
  if (const char *name = std::getenv("COMPUTERNAME"))
    f.host = name;
#else
  char name[256]{};
  if (gethostname(name, sizeof name - 1) == 0)
    f.host = name;
#endif
  std::ifstream cpuinfo("/proc/cpuinfo");
  for (std::string line; f.cpu.empty() && std::getline(cpuinfo, line);)
    if (line.starts_with("model name") && line.find(':') != std::string::npos)
      f.cpu = line.substr(line.find_first_not_of(" \t", line.find(':') + 1));
  if (!f.directory.empty())
    read_git(f.directory, f);
  return f;
}

std::string float_text(float value) {
  char buf[32];
  // to_chars writes every NaN as "nan", but generated code keeps NaN payloads.
  if (const auto bits = std::bit_cast<std::uint32_t>(value);
      std::isnan(value) && (bits & 0x7fffffffu) != 0x7fc00000u) {
    std::snprintf(buf, sizeof buf, "nan(0x%08x)", static_cast<unsigned>(bits));
    return buf;
  }
  auto end = std::to_chars(buf, buf + sizeof buf, value).ptr;
  return std::string(buf, end);
}

void put_string(std::string &out, std::string_view s) {
  out += '"';
  for (unsigned char c : s) {
    switch (c) {
    case '"':
      out += "\\\"";
      break;
    case '\\':
      out += "\\\\";
      break;
    case '\n':
      out += "\\n";
      break;
    case '\r':
      out += "\\r";
      break;
    case '\t':
      out += "\\t";
      break;
    case '<': // keeps "</script>" out of the page
      out += "\\u003c";
      break;
    default:
      if (c < 0x20) {
        char buf[8];
        std::snprintf(buf, sizeof buf, "\\u%04x", c);
        out += buf;
      } else {
        out += static_cast<char>(c);
      }
    }
  }
  out += '"';
}

// A metric's value to seven significant digits, so a small loss keeps its
// digits; null when it is not finite, which JSON has no number for.
void put_metric(std::string &out, double value) {
  if (!std::isfinite(value)) {
    out += "null";
    return;
  }
  char buf[32];
  out.append(buf, std::to_chars(buf, buf + sizeof buf, value, std::chars_format::general, 7).ptr);
}

void put_number(std::string &out, double value) {
  if (!std::isfinite(value)) {
    out += '0';
    return;
  }
  char buf[64];
  auto end = std::to_chars(buf, buf + sizeof buf, value,
                           std::chars_format::fixed, 3).ptr;
  std::string_view text(buf, end - buf);
  if (text.find('.') != std::string_view::npos) {
    while (text.back() == '0')
      text.remove_suffix(1);
    if (text.back() == '.')
      text.remove_suffix(1);
  }
  out += text;
}

template <class Ints> void put_ints(std::string &out, const Ints &values) {
  out += '[';
  bool first = true;
  for (auto v : values) {
    if (!first)
      out += ',';
    first = false;
    out += std::to_string(v);
  }
  out += ']';
}

void put_key(std::string &out, std::string_view key) {
  out += ',';
  put_string(out, key);
  out += ':';
}

std::string reduce_text(const ReduceSpec &r) {
  return reduce_kind_to_str(r.kind) + " axes=" + shape_to_str(r.axes) +
         (r.keepdims ? " keepdims" : "");
}

std::string preview(const Tensor *t) {
  if (!t || !t->has_storage())
    return "";
  const auto values = t->values();
  const int shown = std::min(static_cast<int>(values.size()), 8);
  std::string out = "values [";
  for (int i = 0; i < shown; i++)
    out += (i ? ", " : "") + float_text(values[i]);
  if (values.size() > static_cast<size_t>(shown))
    out += ", ... " + std::to_string(values.size()) + " total";
  return out + "]";
}

std::string backend_text(genType backend) {
  switch (backend) {
  case genType::C:
    return "C";
  case genType::LLVM:
    return "LLVM";
  case genType::ASM:
    return "ASM";
  case genType::CUDA:
    return "CUDA";
  case genType::WGSL:
    return "WGSL";
  }
  return "unknown";
}

// The viewer's name for a backend's source language.
const char *lang_text(genType backend) {
  switch (backend) {
  case genType::C:
    return "c";
  case genType::LLVM:
    return "llvm";
  case genType::ASM:
    return "asm";
  case genType::CUDA:
    return "cuda";
  case genType::WGSL:
    return "wgsl";
  }
  return "unknown";
}

std::string role_text(BufferRole role) {
  switch (role) {
  case BufferRole::Input:
    return "input";
  case BufferRole::Scratch:
    return "scratch";
  case BufferRole::Output:
    return "output";
  }
  return "unknown";
}

std::string iop_arg(const IOp &n) {
  if (n.op == Op::REDUCE)
    return reduce_text(n.reduction);
  if (n.op == Op::PERMUTE)
    return "order=" + shape_to_str(n.permutation);
  if (has_axis(n.op))
    return "axis=" + std::to_string(n.axis);
  if (n.op == Op::SLICE)
    return "starts=" + shape_to_str(n.starts) + " steps=" + shape_to_str(n.steps);
  if (n.op == Op::PAD && std::holds_alternative<float>(n.arg))
    return "starts=" + shape_to_str(n.starts) + " fill=" + float_text(std::get<float>(n.arg));
  if (n.op == Op::RAND && std::holds_alternative<int>(n.arg))
    return "stream=" + std::to_string(std::bit_cast<uint32_t>(std::get<int>(n.arg)));
  if (std::holds_alternative<float>(n.arg))
    return float_text(std::get<float>(n.arg));
  if (std::holds_alternative<int>(n.arg)) {
    int v = std::get<int>(n.arg);
    if (v != 0 || n.op == Op::CONST || n.op == Op::DEFINE_GLOBAL ||
        n.op == Op::LOOP)
      return std::to_string(v);
    return "";
  }
  const auto &s = std::get<std::string>(n.arg);
  return s == "NONE" ? "" : s;
}

// "compiler/graph.cpp:710": a place in this library's source, from src/ on.
std::string source_text(const std::source_location &where) {
  std::string file = where.file_name();
  std::replace(file.begin(), file.end(), '\\', '/');
  if (const auto src = file.rfind("/src/"); src != std::string::npos)
    file.erase(0, src + 5);
  else if (const auto slash = file.rfind('/'); slash != std::string::npos)
    file.erase(0, slash + 1);
  return file + ':' + std::to_string(where.line());
}

// A loop nest as text, an axis to a line, outermost first:
// "loop    extent 8  stride 8". Axes are not numbered or indented, so an axis
// a transformation left alone keeps its line.
std::string nest_text(const LoopNest &nest) {
  auto name = [](AxisKind kind) {
    switch (kind) {
    case AxisKind::Loop:
      return "loop  ";
    case AxisKind::Local:
      return "local ";
    case AxisKind::Unroll:
      return "unroll";
    case AxisKind::Reduce:
      return "reduce";
    case AxisKind::Group:
      return "group ";
    case AxisKind::Shared:
      return "shared";
    }
    return "axis  ";
  };
  std::string out;
  for (const Axis &axis : nest.axes)
    out += std::string(name(axis.kind)) + "  extent " + std::to_string(axis.extent) +
           "  stride " + std::to_string(axis.stride) + "\n";
  if (nest.tail)
    out += "tail    the last " + std::to_string(nest.tail) + " outputs\n";
  for (const PaddedDigit &pad : nest.pads)
    out += "padded  extent " + std::to_string(pad.extent) + "  stride " + std::to_string(pad.stride) +
           "  of which " + std::to_string(pad.real) + " are outputs\n";
  return out;
}

// A few levels of the expression under n, one node per line.
void describe(std::string &out, const IOp &n, int depth, int indent = 0) {
  out.append(indent * 2, ' ');
  out += op_to_str(n.op);
  if (auto arg = iop_arg(n); !arg.empty())
    out += ' ' + arg;
  out += ' ' + shape_to_str(n.shape) + " %" + std::to_string(n.id) + '\n';
  for (const auto &s : n.src) {
    if (!s)
      continue;
    if (depth > 0) {
      describe(out, *s, depth - 1, indent + 1);
    } else {
      out.append((indent + 1) * 2, ' ');
      out += op_to_str(s->op) + " %" + std::to_string(s->id) + " ...\n";
    }
  }
}

} // namespace

struct KernelRecord {
  std::uint64_t id = 0;
  std::string name, scope, schedule, status = "ok", error, root_op;
  genType backend = genType::C;
  bool optimize = true;
  std::vector<int> shape;
  double start_us = 0, dur_us = 0;
  int rewrites = 0, stages = 0;
  // The compiler's passes in order, with the time each took.
  std::vector<std::pair<std::string, double>> passes;
  std::uint64_t parent = 0;
  std::vector<Node> nodes;
  std::unordered_map<std::string, int> index; // content key -> node
  std::vector<Step> steps;
  size_t snapshot_nodes = 0;
  std::vector<std::uint64_t> compiled_ids;
  std::vector<std::string> compiled_sources; // parallel to compiled_ids
  bool sent = false; // a live run's relay holds the record as it is now

  int intern(Node node, const std::string &key) {
    auto [it, added] = index.emplace(key, static_cast<int>(nodes.size()));
    if (added)
      nodes.push_back(std::move(node));
    return it->second;
  }

  // Interns the DAG below root in post-order and appends the nodes not yet in
  // order. children(h) lists the handles of h's sources; make(h, srcs) builds
  // h's Node and content key. Returns root's node index.
  template <class H, class Children, class Make>
  int serialize(H root, Children children, Make make,
                std::unordered_map<H, int> &memo, std::vector<int> &order) {
    std::unordered_set<int> listed(order.begin(), order.end());
    std::unordered_set<H> expanding;
    std::vector<std::pair<H, bool>> stack{{root, false}};
    while (!stack.empty()) {
      auto [h, expanded] = stack.back();
      stack.pop_back();
      if (memo.count(h))
        continue;
      std::vector<H> sources = children(h);
      if (!expanded) {
        if (!expanding.insert(h).second)
          throw std::logic_error("viz: graph has a cycle");
        stack.push_back({h, true});
        for (auto it = sources.rbegin(); it != sources.rend(); ++it)
          if (!memo.count(*it))
            stack.push_back({*it, false});
        continue;
      }
      std::vector<int> ids;
      for (const auto &s : sources)
        ids.push_back(memo.at(s));
      auto [node, key] = make(h, std::move(ids));
      int at = intern(std::move(node), key);
      memo[h] = at;
      if (listed.insert(at).second)
        order.push_back(at);
    }
    return memo.at(root);
  }

  // Interns an IOp graph whose node handles are pointers tagged in bit 0;
  // resolve maps a tagged handle to its IOp and source handles.
  template <class Resolve>
  int serialize_iops(std::uintptr_t root, Resolve resolve,
                     std::unordered_map<std::uintptr_t, int> &memo,
                     std::vector<int> &order) {
    auto children = [&](std::uintptr_t h) { return resolve(h).second; };
    auto make = [&](std::uintptr_t h, std::vector<int> srcs) {
      const IOp &n = *resolve(h).first;
      Node node;
      node.op = op_to_str(n.op);
      node.arg = iop_arg(n);
      node.shape = n.shape;
      node.id = n.id;
      node.src = std::move(srcs);
      std::string key = "I" + node.op + "|" + node.arg + "|" +
                        shape_to_str(node.shape) + "|";
      if (n.op == Op::ARRAY) {
        node.detail = preview(n.tensor.get());
        key += std::to_string(reinterpret_cast<std::uintptr_t>(
            n.tensor ? static_cast<const void *>(n.tensor.get())
                     : static_cast<const void *>(&n)));
      }
      for (int s : node.src)
        key += "," + std::to_string(s);
      return std::pair{std::move(node), std::move(key)};
    };
    return serialize<std::uintptr_t>(root, children, make, memo, order);
  }

  // Plain IOp graph; memo maps each IOp to its node.
  int serialize_graph(const IOpPtr &root,
                      std::unordered_map<std::uintptr_t, int> &memo,
                      std::vector<int> &order) {
    auto resolve = [](std::uintptr_t h) {
      const IOp *n = reinterpret_cast<const IOp *>(h);
      std::vector<std::uintptr_t> srcs;
      for (const auto &s : n->src)
        srcs.push_back(reinterpret_cast<std::uintptr_t>(s.get()));
      return std::pair{n, std::move(srcs)};
    };
    return serialize_iops(reinterpret_cast<std::uintptr_t>(root.get()),
                          resolve, memo, order);
  }

  // The IOp graphs under roots as one, shared nodes once. Returns the last
  // root's node, or -1 without roots.
  int serialize_roots(std::span<const IOpPtr> roots,
                      std::unordered_map<std::uintptr_t, int> &memo, std::vector<int> &order) {
    int last = -1;
    for (const IOpPtr &root : roots)
      last = serialize_graph(root, memo, order);
    return last;
  }

  // memo receives each Tensor's node.
  void add_tensor_graph(std::span<const std::shared_ptr<Tensor>> outputs,
                        std::unordered_map<const Tensor *, int> &memo) {
    Step step{"graph", "tensor graph"};
    auto children = [](const Tensor *t) {
      std::vector<const Tensor *> srcs;
      for (const auto &s : t->src)
        srcs.push_back(s.get());
      return srcs;
    };
    auto make = [](const Tensor *t, std::vector<int> srcs) {
      Node node;
      node.op = op_to_str(t->op);
      if (t->op == Op::CONST)
        node.arg = float_text(t->const_value);
      else if (t->op == Op::REDUCE)
        node.arg = reduce_text(t->reduction);
      else if (t->op == Op::PERMUTE)
        node.arg = "order=" + shape_to_str(t->permutation);
      else if (has_axis(t->op))
        node.arg = "axis=" + std::to_string(t->axis);
      else if (t->op == Op::SLICE)
        node.arg = "starts=" + shape_to_str(t->starts) + " steps=" + shape_to_str(t->steps);
      else if (t->op == Op::PAD)
        node.arg = "starts=" + shape_to_str(t->starts) + " fill=" + float_text(t->const_value);
      else if (t->op == Op::RAND)
        node.arg = "stream=" + std::to_string(t->stream);
      node.detail = preview(t);
      node.shape = t->shape;
      node.id = t->id;
      node.src = std::move(srcs);
      // Distinct Tensors stay distinct, as the user built them.
      std::string key =
          "T" + std::to_string(reinterpret_cast<std::uintptr_t>(t));
      return std::pair{std::move(node), std::move(key)};
    };
    for (const auto &output : outputs)
      step.root = serialize<const Tensor *>(output.get(), children, make, memo, step.nodes);
    steps.push_back(std::move(step));
  }

  // The Tensor graph and the graph it lowered to, which lists what lowering
  // changed: each Tensor whose node is another's. Lowering returns a
  // Tensor's operand for an operation that does nothing, and the node of an
  // earlier Tensor for the same expression built twice. A program's outputs
  // make one graph.
  void add_lowered(const ComputationGraph &graph,
                   std::span<const std::shared_ptr<Tensor>> outputs,
                   std::span<const IOpPtr> roots) {
    std::unordered_map<const Tensor *, int> tensors;
    add_tensor_graph(outputs, tensors);
    Step step{"graph", "lowered"};
    std::unordered_map<std::uintptr_t, int> memo;
    step.root = serialize_roots(roots, memo, step.nodes);
    std::string &out = step.extra;
    put_key(out, "changes");
    out += '[';
    bool first = true;
    // graph.computation is in lowering order, sources before users.
    for (const auto &t : graph.computation) {
      const auto node = tensors.find(t.get());
      const auto lowered = graph.lowered.find(t.get());
      if (node == tensors.end() || lowered == graph.lowered.end() || lowered->second->id == t->id)
        continue;
      const IOpPtr &into = lowered->second;
      const auto operand = t->src.empty() ? graph.lowered.end() : graph.lowered.find(t->src[0].get());
      std::string rule = "duplicate";
      if (operand != graph.lowered.end() && operand->second == into) {
        std::string op = op_to_str(t->op);
        // std::tolower follows the C locale, which can map 'I' outside ASCII.
        for (char &c : op)
          if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        rule = t->op == Op::DETACH ? op : t->op == Op::REDUCE ? "reduce of no axes" : "identity " + op;
      }
      out += first ? "{" : ",{";
      first = false;
      out += "\"rule\":";
      put_string(out, rule);
      put_key(out, "node");
      out += std::to_string(node->second);
      const auto at = memo.find(reinterpret_cast<std::uintptr_t>(into.get()));
      put_key(out, "into");
      out += std::to_string(at == memo.end() ? -1 : at->second);
      out += '}';
    }
    out += ']';
    steps.push_back(std::move(step));
  }

  // The nodes the stage storing value computes: everything under value up to
  // inputs and the other stored values. memo maps the graph's IOps to nodes.
  static std::vector<int> stage_members(const IOp *value,
                                        const std::unordered_set<const IOp *> &stored,
                                        const std::unordered_map<std::uintptr_t, int> &memo) {
    std::vector<int> members;
    std::unordered_set<const IOp *> seen;
    std::vector<const IOp *> pending{value};
    while (!pending.empty()) {
      const IOp *n = pending.back();
      pending.pop_back();
      if (!n || !seen.insert(n).second)
        continue;
      auto it = memo.find(reinterpret_cast<std::uintptr_t>(n));
      if (it != memo.end())
        members.push_back(it->second);
      for (const auto &src : n->src)
        if (src && src->op != Op::ARRAY && !stored.count(src.get()))
          pending.push_back(src.get());
    }
    return members;
  }

  // How a stage's schedule built its loop nest: "transforms" names each
  // transformation and "nests" has the nest before any and after each.
  // Nothing for a stage without transformations.
  static void put_nests(std::string &out, const StagePlan &stage) {
    const auto &transforms = stage.schedule.transforms;
    if (transforms.empty() || !stage.value)
      return;
    std::string names, nests;
    try {
      StagePlan prefix = stage;
      for (size_t applied = 0; applied <= transforms.size(); applied++) {
        prefix.schedule.transforms.assign(transforms.begin(), transforms.begin() + applied);
        nests += applied ? "," : "";
        put_string(nests, nest_text(loop_nest(prefix)));
        if (applied < transforms.size()) {
          names += applied ? "," : "";
          put_string(names, transforms_text({transforms[applied]}));
        }
      }
    } catch (const std::exception &) {
      // A schedule whose nest loop_nest rejects: the stage's row says so.
      return;
    }
    put_key(out, "transforms");
    out += '[' + names + ']';
    put_key(out, "nests");
    out += '[' + nests + ']';
  }

  // The stages a set of stored values makes of the graph under roots: the
  // nodes each would compute. "partition" is the planner's before fusion,
  // "stages" the ones a program runs.
  void add_partition(const char *name, std::span<const IOpPtr> roots,
                     const std::vector<IOpPtr> &stored) {
    Step step{"partition", name};
    std::unordered_map<std::uintptr_t, int> memo;
    step.root = serialize_roots(roots, memo, step.nodes);
    std::unordered_set<const IOp *> boundaries;
    for (const auto &value : stored)
      boundaries.insert(value.get());
    std::string &out = step.extra;
    put_key(out, "stages");
    out += '[';
    for (size_t i = 0; i < stored.size(); i++) {
      const auto value = memo.find(reinterpret_cast<std::uintptr_t>(stored[i].get()));
      out += i ? ",{" : "{";
      out += "\"index\":" + std::to_string(i);
      put_key(out, "value");
      out += std::to_string(value == memo.end() ? -1 : value->second);
      put_key(out, "nodes");
      put_ints(out, stage_members(stored[i].get(), boundaries, memo));
      out += '}';
    }
    out += ']';
    steps.push_back(std::move(step));
  }

  void add_plan(const KernelPlan &plan) {
    stages = static_cast<int>(plan.stages.size());
    Step step{"schedule", "schedule"};
    std::unordered_map<std::uintptr_t, int> memo;
    step.root = serialize_graph(plan.root, memo, step.nodes);
    auto node_of = [&](const IOpPtr &n) {
      auto it = memo.find(reinterpret_cast<std::uintptr_t>(n.get()));
      return it == memo.end() ? -1 : it->second;
    };

    std::unordered_set<const IOp *> boundaries;
    for (const auto &s : plan.stages)
      boundaries.insert(s.value.get());
    // The C, CUDA and WGSL renderers give each nonempty stage its own entry,
    // numbered among the nonempty ones.
    const bool entries = backend == genType::C || backend == genType::CUDA ||
                         backend == genType::WGSL;
    size_t emitted = 0;
    std::string &out = step.extra;
    put_key(out, "stages");
    out += '[';
    for (size_t i = 0; i < plan.stages.size(); i++) {
      const auto &s = plan.stages[i];
      const std::vector<int> members = stage_members(s.value.get(), boundaries, memo);
      out += i ? ",{" : "{";
      out += "\"index\":" + std::to_string(i);
      put_key(out, "buffer");
      out += std::to_string(s.destination_buffer);
      put_key(out, "value");
      out += std::to_string(s.value ? node_of(s.value) : -1);
      put_key(out, "compute");
      out += std::to_string(s.compute ? node_of(s.compute) : -1);
      put_key(out, "schedule");
      put_string(out, schedule_text(s.schedule));
      if (s.schedule.reduction_chunk) {
        put_key(out, "chunk");
        out += std::to_string(s.schedule.reduction_chunk);
      }
      put_nests(out, s);
      put_key(out, "reads");
      put_ints(out, s.read_buffers);
      put_key(out, "reason");
      put_string(out, s.reason);
      if (s.value) {
        put_key(out, "summary");
        put_string(out, program_detail::stage_summary(s));
        if (entries && checked_numel(s.value->shape)) {
          put_key(out, "entry");
          put_string(out, stage_name(name, emitted++));
        }
      }
      put_key(out, "nodes");
      put_ints(out, members);
      out += '}';
    }
    out += ']';
    put_key(out, "buffers");
    out += '[';
    for (size_t i = 0; i < plan.buffer_specs.size(); i++) {
      const auto &b = plan.buffer_specs[i];
      out += i ? ",{" : "{";
      out += "\"index\":" + std::to_string(i);
      put_key(out, "role");
      put_string(out, role_text(b.role));
      put_key(out, "shape");
      put_ints(out, b.shape);
      put_key(out, "bytes");
      out += std::to_string(static_cast<std::uint64_t>(checked_numel(b.shape)) *
                            sizeof(float));
      put_key(out, "source");
      out += std::to_string(b.source ? node_of(b.source) : -1);
      out += '}';
    }
    out += ']';
    steps.push_back(std::move(step));
    add_stage_graph(plan);
  }

  // Stages and input buffers as one DAG: an edge per buffer a stage reads.
  void add_stage_graph(const KernelPlan &plan) {
    if (plan.stages.empty())
      return;
    Step step{"graph", "stage graph"};
    std::unordered_map<size_t, int> writer; // buffer -> node
    for (size_t b = 0; b < plan.buffer_specs.size(); b++) {
      const auto &spec = plan.buffer_specs[b];
      if (spec.role != BufferRole::Input)
        continue;
      Node node;
      node.op = "BUFFER";
      node.arg = "buf" + std::to_string(b);
      node.shape = spec.shape;
      node.id = spec.source ? spec.source->id : -1;
      node.detail = spec.source ? preview(spec.source->tensor.get()) : "";
      int at = intern(std::move(node), "P|buffer|" + std::to_string(b));
      writer[b] = at;
      step.nodes.push_back(at);
    }
    for (size_t i = 0; i < plan.stages.size(); i++) {
      const auto &s = plan.stages[i];
      Node node;
      node.op = "STAGE";
      node.arg = "S" + std::to_string(i) + " " + schedule_text(s.schedule);
      const IOpPtr &op = s.compute ? s.compute : s.value;
      if (op)
        node.tint = op_to_str(op->op);
      if (s.value) {
        node.shape = s.value->shape;
        node.detail = op_to_str(s.value->op) + " %" +
                      std::to_string(s.value->id) + " -> buf" +
                      std::to_string(s.destination_buffer) + "; " + s.reason;
      }
      node.id = static_cast<int>(i);
      for (size_t b : s.read_buffers)
        if (auto it = writer.find(b); it != writer.end())
          node.src.push_back(it->second);
      int at = intern(std::move(node), "P|stage|" + std::to_string(i));
      writer[s.destination_buffer] = at;
      step.nodes.push_back(at);
      step.root = at;
    }
    steps.push_back(std::move(step));
  }

  void add_program_graph(const program_detail::ProgramPlan &plan) {
    Step step{"graph", "program graph"};
    std::unordered_map<program_detail::ValueId, int> producer;
    for (size_t k = 0; k < plan.stages.size(); k++) {
      const auto &stage = plan.stages[k];
      const auto &kernel = stage.kernel;
      Node node;
      node.op = "STAGE";
      node.arg = kernel.kernel_name;
      node.id = static_cast<int>(k);
      if (kernel.plan.root)
        node.shape = kernel.plan.root->shape;
      if (!kernel.plan.stages.empty()) {
        const auto &s = kernel.plan.stages[0];
        const IOpPtr &op = s.compute ? s.compute : s.value;
        if (op)
          node.tint = op_to_str(op->op);
        node.detail = s.reason;
      }
      auto output = program_detail::no_value;
      for (const auto &b : kernel.bindings) {
        const auto value = stage.binding_values.at(b.argument_index);
        if (b.role == BufferRole::Output)
          output = value;
        if (b.role != BufferRole::Input)
          continue;
        auto it = producer.find(value);
        if (it == producer.end()) {
          const auto &v = plan.values.at(value);
          Node input;
          input.op = "BUFFER";
          input.arg = "value " + std::to_string(value);
          input.shape = v.shape;
          if (v.input) {
            input.id = v.input->id;
            input.detail = preview(v.input.get());
          }
          int at = intern(std::move(input), "G|value|" + std::to_string(value));
          step.nodes.push_back(at);
          it = producer.emplace(value, at).first;
        }
        node.src.push_back(it->second);
      }
      int at = intern(std::move(node), "G|stage|" + std::to_string(k));
      producer[output] = at;
      step.nodes.push_back(at);
      step.root = at;
    }
    steps.push_back(std::move(step));
  }

  void add_linear(const KernelPlan &plan) {
    Linearizer lin;
    lin.linearize(plan, backend);
    Step step{"linear", "linearized IR"};
    std::vector<int> stage_of(lin.iops.size(), -1);
    for (size_t s = 0; s < lin.stage_specs.size(); s++) {
      const auto &spec = lin.stage_specs[s];
      for (size_t i = spec.instruction_begin;
           i < spec.instruction_end && i < stage_of.size(); i++)
        stage_of[i] = static_cast<int>(s);
    }
    std::string &out = step.extra;
    put_key(out, "lines");
    out += '[';
    int depth = 0;
    for (size_t i = 0; i < lin.iops.size(); i++) {
      const IOp &u = *lin.iops[i];
      if (u.op == Op::ENDLOOP)
        depth = std::max(0, depth - 1);
      out += i ? ",{" : "{";
      out += "\"id\":" + std::to_string(u.id);
      put_key(out, "op");
      put_string(out, op_to_str(u.op));
      put_key(out, "dtype");
      put_string(out, dtype_to_str(u.dtype));
      if (auto arg = iop_arg(u); !arg.empty()) {
        put_key(out, "arg");
        put_string(out, arg);
      }
      std::vector<int> srcs;
      for (const auto &s : u.src)
        if (s)
          srcs.push_back(s->id);
      put_key(out, "src");
      put_ints(out, srcs);
      put_key(out, "depth");
      out += std::to_string(depth);
      put_key(out, "stage");
      out += std::to_string(stage_of[i]);
      out += '}';
      if (u.op == Op::LOOP)
        depth++;
    }
    out += ']';
    // A GPU renderer deals a grouped reduction's steps among a block's
    // threads and folds their partials, which the scalar program leaves out.
    const bool threads = backend == genType::CUDA || backend == genType::WGSL;
    bool scalar = std::all_of(plan.stages.begin(), plan.stages.end(),
                              [&](const StagePlan &s) {
                                return (s.schedule.kind == ScheduleKind::Scalar &&
                                        !(threads && groups_steps(s.schedule))) ||
                                       s.schedule.kind == ScheduleKind::CpuScatter;
                              });
    if (!scalar) {
      put_key(out, "note");
      put_string(out, "Stages with a tiled, blocked or grouped schedule are rendered "
                      "from the stage plan; this is their scalar program.");
    }
    steps.push_back(std::move(step));
  }

  void add_source(const GeneratedKernel &kernel) {
    Step step{"code", backend_text(kernel.backend) + " source"};
    std::string &out = step.extra;
    put_key(out, "lang");
    put_string(out, lang_text(kernel.backend));
    put_key(out, "source");
    put_string(out, kernel.source);
    put_key(out, "bindings");
    out += '[';
    for (size_t i = 0; i < kernel.bindings.size(); i++) {
      const auto &b = kernel.bindings[i];
      out += i ? ",{" : "{";
      out += "\"index\":" + std::to_string(b.argument_index);
      put_key(out, "role");
      put_string(out, role_text(b.role));
      put_key(out, "shape");
      put_ints(out, b.shape);
      put_key(out, "bytes");
      out += std::to_string(b.byte_size);
      if (b.input) {
        put_key(out, "input");
        out += std::to_string(b.input->id);
      }
      out += '}';
    }
    out += ']';
    put_key(out, "launches");
    out += '[';
    for (size_t i = 0; i < kernel.launches.size(); i++) {
      const auto &l = kernel.launches[i];
      out += i ? ",{" : "{";
      out += "\"entry\":";
      put_string(out, l.entry_name);
      put_key(out, "grid");
      out += std::to_string(l.grid_x);
      put_key(out, "block");
      out += std::to_string(l.block_x);
      put_key(out, "shared");
      out += std::to_string(l.shared_bytes);
      put_key(out, "buffer");
      out += std::to_string(l.destination_buffer);
      put_key(out, "reads");
      put_ints(out, l.read_buffers);
      put_key(out, "schedule");
      put_string(out, schedule_text(l.schedule));
      out += '}';
    }
    out += ']';
    steps.push_back(std::move(step));
  }

  void write(std::string &out) const {
    out += "{\"id\":" + std::to_string(id);
    put_key(out, "name");
    put_string(out, name);
    put_key(out, "scope");
    put_string(out, scope);
    put_key(out, "backend");
    put_string(out, backend_text(backend));
    put_key(out, "schedule");
    put_string(out, schedule);
    put_key(out, "optimize");
    out += optimize ? "true" : "false";
    put_key(out, "status");
    put_string(out, status);
    if (!error.empty()) {
      put_key(out, "error");
      put_string(out, error);
    }
    put_key(out, "root_op");
    put_string(out, root_op);
    put_key(out, "shape");
    put_ints(out, shape);
    put_key(out, "start");
    put_number(out, start_us);
    put_key(out, "dur");
    put_number(out, dur_us);
    put_key(out, "rewrites");
    out += std::to_string(rewrites);
    if (!passes.empty()) {
      put_key(out, "passes");
      out += '[';
      for (size_t i = 0; i < passes.size(); i++) {
        out += i ? ",[" : "[";
        put_string(out, passes[i].first);
        out += ',';
        put_number(out, passes[i].second);
        out += ']';
      }
      out += ']';
    }
    put_key(out, "stages");
    out += std::to_string(stages);
    if (parent) {
      put_key(out, "parent");
      out += std::to_string(parent);
    }
    put_key(out, "compiled_ids");
    put_ints(out, compiled_ids);
    put_key(out, "compiled_sources");
    out += '[';
    for (size_t i = 0; i < compiled_sources.size(); i++) {
      if (i)
        out += ',';
      put_string(out, compiled_sources[i]);
    }
    out += ']';
    put_key(out, "nodes");
    out += '[';
    for (size_t i = 0; i < nodes.size(); i++) {
      const Node &n = nodes[i];
      out += i ? ",{\"op\":" : "{\"op\":";
      put_string(out, n.op);
      if (!n.arg.empty()) {
        put_key(out, "arg");
        put_string(out, n.arg);
      }
      if (!n.detail.empty()) {
        put_key(out, "detail");
        put_string(out, n.detail);
      }
      if (!n.tint.empty()) {
        put_key(out, "tint");
        put_string(out, n.tint);
      }
      put_key(out, "shape");
      put_ints(out, n.shape);
      if (n.id >= 0) {
        put_key(out, "id");
        out += std::to_string(n.id);
      }
      put_key(out, "src");
      put_ints(out, n.src);
      out += '}';
    }
    out += ']';
    put_key(out, "steps");
    out += '[';
    for (size_t i = 0; i < steps.size(); i++) {
      const Step &s = steps[i];
      out += i ? ",{\"kind\":" : "{\"kind\":";
      put_string(out, s.kind);
      put_key(out, "name");
      put_string(out, s.name);
      if (s.root >= 0) {
        put_key(out, "root");
        out += std::to_string(s.root);
        put_key(out, "nodes");
        put_ints(out, s.nodes);
      }
      out += s.extra;
      out += '}';
    }
    out += "]}";
  }
};

namespace {

int port_setting() {
  const char *text = std::getenv("VIZ_PORT");
  if (!text || !*text)
    return 8000;
  char *end = nullptr;
  long value = std::strtol(text, &end, 10);
  if (*end || value < 0 || value > 65535) {
    std::cerr << "viz: ignoring VIZ_PORT=" << text << "; using 8000\n";
    return 8000;
  }
  return static_cast<int>(value);
}

bool browser_setting() {
  const char *text = std::getenv("VIZ_BROWSER");
  return !text || std::strcmp(text, "0") != 0;
}

// What a relay lists for a run, gathered from the chunks sent to it: its
// counts, the program's file and its first top-level entries, titled as the
// viewer titles them.
struct RunSummary {
  std::unordered_set<long long> kernels;
  size_t events = 0, roots = 0;
  std::string program, entries;
  // From the run's details: its command line, commit and branch, the GPUs it
  // used (or its CPU), how long it has run, and whether it finished.
  std::string command, commit, branch, device;
  double seconds = 0;
  bool finished = false;
  // The first checked output or name to hold a value that was not finite, or
  // the loss that was not: what a relay warns about. bad_ts orders them.
  std::string bad;
  double bad_ts = std::numeric_limits<double>::infinity();
  std::unordered_map<long long, std::string> names; // every kernel's, by id

  void add(const std::string &chunk);
  std::string json() const;
};

struct State;

// A run sent to VIZ_RELAY while the program runs, a chunk at a time.
struct Live {
  std::string base;
  RelayRun run;
  bool open = false;   // the relay has the run
  bool failed = false; // the relay refused; the whole trace uploads at exit
  bool warned = false;
  RunSummary summary;
  // Chunks the relay does not hold yet, oldest first.
  struct Chunk {
    std::string json;
    bool checkpoint = false;
  };
  std::deque<Chunk> pending;
  // Chunks sent since the run began or since its last checkpoint. Each
  // repeats the summaries that changed, so they add up on the relay until a
  // checkpoint replaces them.
  size_t since_checkpoint = 0;
  std::mutex mutex;
  std::condition_variable wake;
  bool stop = false;
  std::thread thread;

  void halt() {
    {
      std::lock_guard lock(mutex);
      stop = true;
    }
    wake.notify_all();
    if (thread.joinable())
      thread.join();
  }
  ~Live() { halt(); }
};

void stream(State &s, Live &live);

// VIZ=1: a thread that samples the system each second for the Metrics tab.
struct Sampler {
  SystemSampler system;
  std::mutex mutex;
  std::condition_variable wake;
  bool stop = false;
  std::thread thread;

  ~Sampler() {
    {
      std::lock_guard lock(mutex);
      stop = true;
    }
    wake.notify_all();
    if (thread.joinable())
      thread.join();
  }
};

void sample_loop(State &s, Sampler &sampler);

// VIZ_RELAY without trailing slashes, or empty.
std::string relay_setting() {
  const char *text = std::getenv("VIZ_RELAY");
  std::string base = text ? text : "";
  while (base.ends_with('/'))
    base.pop_back();
  return base;
}

struct State {
  std::atomic<bool> on{false};
  std::atomic<std::uint64_t> next_kernel{1};
  const std::chrono::steady_clock::time_point epoch =
      std::chrono::steady_clock::now();
  std::mutex mutex;
  std::vector<std::unique_ptr<KernelRecord>> kernels;
  std::vector<Event> events;
  std::vector<ProfileRow> profile;
  // A training metric: its steps in buckets of `stride` consecutive ones.
  struct Metric {
    std::string name;
    // "value" for viz::metric, "loss" for a training step's own, and "sample"
    // for what the sampler reads each second, which is plotted against time.
    const char *kind = "value";
    std::uint64_t stride = 1, steps = 0;
    struct Bucket {
      double ts;                   // when its first step was recorded
      double sum = 0, min = 0, max = 0;
      std::uint32_t finite = 0, bad = 0; // steps with and without a finite value
    };
    std::vector<Bucket> buckets;
    // A live run's relay lacks the buckets from first_unsent on.
    size_t first_unsent = 0;

    void add(double ts, double value) {
      if (steps / stride == max_metric_buckets) {
        // Full: each bucket takes the two it replaces.
        for (size_t i = 0; i < buckets.size() / 2; i++) {
          Bucket merged = buckets[2 * i];
          const Bucket &second = buckets[2 * i + 1];
          merged.sum += second.sum;
          merged.min = !merged.finite ? second.min : !second.finite ? merged.min : std::min(merged.min, second.min);
          merged.max = !merged.finite ? second.max : !second.finite ? merged.max : std::max(merged.max, second.max);
          merged.finite += second.finite;
          merged.bad += second.bad;
          buckets[i] = merged;
        }
        buckets.resize(buckets.size() / 2);
        stride *= 2;
        first_unsent = 0;
      }
      const size_t at = static_cast<size_t>(steps / stride);
      if (at == buckets.size())
        buckets.push_back({ts});
      Bucket &bucket = buckets[at];
      if (std::isfinite(value)) {
        bucket.min = bucket.finite ? std::min(bucket.min, value) : value;
        bucket.max = bucket.finite ? std::max(bucket.max, value) : value;
        bucket.sum += value;
        bucket.finite++;
      } else {
        bucket.bad++;
      }
      steps++;
      first_unsent = std::min(first_unsent, at);
    }
  };
  std::vector<Metric> metrics;
  std::unordered_map<std::string, size_t> metric_index;
  int loss_series = 0; // training steps that named a loss curve
  // Values checked: a kernel's output after each run when `checks` is on, or
  // what the program handed to viz::check under a name.
  struct Checked {
    std::uint64_t kernel = 0;
    std::string name;
    std::uint64_t checks = 0, bad = 0; // checks made; values not finite, in all
    // Of the finite values: the lowest and highest of every check, and the
    // mean of the latest. `any` is false until a check had a finite value.
    double min = 0, max = 0, mean = 0;
    bool any = false;
    // The first check that had a value not finite: its number, from 1, and time.
    std::uint64_t first_bad = 0;
    double first_bad_ts = 0;
    bool sent = false;
  };
  std::vector<Checked> checked;
  std::unordered_map<std::string, size_t> checked_index;
  std::atomic<bool> checks{false}; // VIZ_CHECK=1 or viz::check_values()
  // Schedule searches: what each measured, batch by batch.
  struct Search {
    std::uint64_t kernel = 0;
    struct Batch {
      int round = 0;
      size_t stage = 0;
      std::vector<SearchPlan> plans;
    };
    std::vector<Batch> batches;
    double requested_ms = 0, selected_ms = 0;
    size_t measured = 0, rejected = 0;
    int rounds = 0;
    bool complete = true, cache_hit = false, done = false, sent = false;
  };
  std::vector<Search> searches; // a search's number is its place here, from 1
  // What the program and the runtime noted about the run, by group: devices,
  // compilers and params. finished is set when the program exits normally.
  std::map<std::string, std::map<std::string, std::string>> run_details;
  const double started_unix = std::chrono::duration<double>(
                                  std::chrono::system_clock::now().time_since_epoch())
                                  .count();
  bool finished = false, run_sent = false;
  // Read when the trace is first written. Kept here, not in a static of its
  // own: the trace is written once more as the program exits, after statics
  // made later than this one are gone.
  std::optional<RunFacts> facts;
  // A summary of every event recorded, by series, and the width of their
  // time bins, which doubles whenever the run outgrows max_bins of them.
  std::vector<Series> series;
  std::unordered_map<std::string, size_t> series_index;
  double bin_us = 1000;
  std::uint64_t recorded_events = 0;
  // dropped_events counts events neither kept nor summarized.
  size_t dropped_kernels = 0, dropped_events = 0, dropped_metrics = 0;
  // What a live run's relay holds: the first sent_events events, the profile
  // if profile_sent, each kernel marked sent, and the series and metrics up
  // to their own marks. cleared tells it to drop what it has, after clear().
  size_t sent_events = 0;
  bool profile_sent = true, cleared = false;
  // VIZ=1: at exit, serve the page (like tinygrad) or, with VIZ_PATH, write it.
  bool at_exit = false;
  std::filesystem::path exit_path;
  int port = 8000;
  bool browser = true;
  // VIZ=1 with VIZ_RELAY: the run streams there from its first second on.
  std::unique_ptr<Live> live;
  // VIZ=1: memory and GPU use, sampled each second.
  std::unique_ptr<Sampler> sampler;
  // A live run sends a checkpoint after this many chunks: at two seconds or
  // more a chunk, every ten minutes or so.
  std::atomic<size_t> checkpoint_every{300};

  // Marks everything as unknown to a live run's relay, so the next chunk is a
  // checkpoint: the whole trace, telling a viewer to drop what it has.
  void forget_sent() {
    std::lock_guard lock(mutex);
    cleared = true;
    sent_events = 0;
    profile_sent = profile.empty();
    run_sent = false;
    for (auto &kernel : kernels)
      kernel->sent = false;
    for (Series &r : series) {
      r.dirty = true;
      r.first_unsent = 0;
    }
    for (Metric &m : metrics)
      m.first_unsent = 0;
    for (Checked &c : checked)
      c.sent = false;
    for (Search &q : searches)
      q.sent = false;
  }

  State() {
    const char *flag = std::getenv("VIZ");
    if (!flag || !*flag || std::strcmp(flag, "0") == 0)
      return;
    on = true;
    at_exit = true;
    if (const char *check = std::getenv("VIZ_CHECK"); check && *check && std::strcmp(check, "0") != 0)
      checks = true;
    if (const char *path = std::getenv("VIZ_PATH"); path && *path)
      exit_path = path;
    port = port_setting();
    browser = browser_setting();
    sampler = std::make_unique<Sampler>();
    sampler->thread = std::thread(sample_loop, std::ref(*this), std::ref(*sampler));
    if (std::string relay = relay_setting(); exit_path.empty() && !relay.empty()) {
      live = std::make_unique<Live>();
      live->base = std::move(relay);
      live->thread = std::thread(stream, std::ref(*this), std::ref(*live));
    }
  }
  ~State();

  // Bins twice as wide: each takes the two it replaces.
  void widen() {
    bin_us *= 2;
    for (Series &s : series) {
      std::vector<Series::Bin> merged;
      for (const Series::Bin &bin : s.bins) {
        const std::uint32_t index = bin.index / 2;
        if (merged.empty() || merged.back().index != index) {
          merged.push_back({index, bin.count, bin.busy, bin.max});
        } else {
          merged.back().count += bin.count;
          merged.back().busy += bin.busy;
          merged.back().max = std::max(merged.back().max, bin.max);
        }
      }
      s.bins = std::move(merged);
      s.dirty = true;
      s.first_unsent = 0;
    }
  }

  // Adds the event to its series, or returns null when there are already
  // max_series others.
  Series *summarize(const Event &event) {
    std::string key = event.category;
    key += '\x1f';
    key += event.lane;
    key += '\x1f';
    key += std::to_string(event.kernel);
    key += '\x1f';
    key += event.label;
    auto found = series_index.find(key);
    if (found == series_index.end()) {
      if (series.size() >= max_series)
        return nullptr;
      found = series_index.emplace(std::move(key), series.size()).first;
      Series added;
      added.category = event.category;
      added.lane = event.lane;
      added.label = event.label;
      added.kernel = event.kernel;
      series.push_back(std::move(added));
    }
    Series &s = series[found->second];
    s.min = s.count ? std::min(s.min, event.dur) : event.dur;
    s.max = std::max(s.max, event.dur);
    s.count++;
    s.failed += event.failed;
    s.total += event.dur;
    for (const auto &[name, value] : event.details) {
      auto sum = std::find_if(s.details.begin(), s.details.end(),
                              [&](const auto &d) { return d.first == name; });
      if (sum == s.details.end())
        s.details.emplace_back(name, value);
      else
        sum->second += value;
    }
    const double start = std::max(0.0, event.ts), end = start + std::max(0.0, event.dur);
    s.end = std::max(s.end, end);
    while (end >= bin_us * max_bins)
      widen();
    const auto first = static_cast<std::uint32_t>(start / bin_us);
    const auto last = std::max(first, static_cast<std::uint32_t>(end / bin_us));
    for (std::uint32_t i = first; i <= last; i++) {
      const double busy = std::min(end, (i + 1) * bin_us) - std::max(start, i * bin_us);
      if (busy > 0 || i == first)
        s.bin(i).busy += std::max(0.0, busy);
    }
    Series::Bin &bin = s.bin(first);
    bin.count++;
    bin.max = std::max(bin.max, event.dur);
    s.dirty = true;
    s.first_unsent = std::min(s.first_unsent, first);
    return &s;
  }

  void add(Event event) {
    std::lock_guard lock(mutex);
    recorded_events++;
    const Series *summary = summarize(event);
    // A series keeps its first events one by one, and compiles and other
    // rare events never reach the limit, so a long run keeps its detail
    // where there is something to tell apart.
    if (summary && summary->count > max_series_events)
      return;
    if (events.size() >= max_events) {
      dropped_events += summary == nullptr;
      return;
    }
    events.push_back(std::move(event));
  }
};

State &state() {
  static State instance;
  return instance;
}

double now_us() {
  return std::chrono::duration<double, std::micro>(
             std::chrono::steady_clock::now() - state().epoch)
      .count();
}

thread_local std::vector<std::string> scopes;

std::string scope_path() {
  std::string path;
  for (const auto &s : scopes)
    path += (path.empty() ? "" : "/") + s;
  return path;
}

// The whole trace, or with delta only what a live run's relay lacks, which is
// then marked as sent; empty if it lacks nothing.
std::string trace_json(State &s, bool delta = false) {
  std::lock_guard lock(s.mutex);
  const size_t first_event = delta ? s.sent_events : 0;
  const bool with_profile = delta ? !s.profile_sent : !s.profile.empty();
  if (delta && s.run_sent && !s.cleared && !with_profile && first_event == s.events.size() &&
      std::all_of(s.checked.begin(), s.checked.end(), [](const State::Checked &c) { return c.sent; }) &&
      std::all_of(s.searches.begin(), s.searches.end(), [](const State::Search &q) { return q.sent; }) &&
      std::none_of(s.metrics.begin(), s.metrics.end(),
                   [](const State::Metric &m) { return m.first_unsent < m.buckets.size(); }) &&
      std::none_of(s.series.begin(), s.series.end(), [](const Series &r) { return r.dirty; }) &&
      std::all_of(s.kernels.begin(), s.kernels.end(), [](const auto &k) { return k->sent; }))
    return {};
  std::string out = "{\"version\":1";
  if (delta && s.cleared)
    out += ",\"reset\":true";
  put_key(out, "now");
  put_number(out, std::chrono::duration<double, std::micro>(
                      std::chrono::steady_clock::now() - s.epoch)
                      .count());
  if (!delta || !s.run_sent) {
    // The run's details. A viewer works out its duration from "now".
    if (!s.facts)
      s.facts = read_run_facts();
    const RunFacts &facts = *s.facts;
    out += ",\"run\":{\"started\":";
    put_number(out, s.started_unix);
    auto text = [&out](const char *key, const std::string &value) {
      if (value.empty())
        return;
      put_key(out, key);
      put_string(out, value);
    };
    text("command", facts.command);
    text("directory", facts.directory);
    text("host", facts.host);
    text("commit", facts.commit);
    text("branch", facts.branch);
    text("version", INTELLECT_VERSION);
    text("built_with", built_with);
    if (s.finished)
      text("ended", "finished");
    auto details = s.run_details;
    if (!facts.cpu.empty())
      details["devices"].emplace("CPU", facts.cpu);
    for (const auto &[group, values] : details) {
      put_key(out, group.c_str());
      out += '{';
      bool first_value = true;
      for (const auto &[key, value] : values) {
        if (!first_value)
          out += ',';
        first_value = false;
        put_string(out, key);
        out += ':';
        put_string(out, value);
      }
      out += '}';
    }
    out += '}';
    if (delta)
      s.run_sent = true;
  }
  put_key(out, "dropped_kernels");
  out += std::to_string(s.dropped_kernels);
  put_key(out, "dropped_events");
  out += std::to_string(s.dropped_events);
  put_key(out, "kernels");
  out += '[';
  bool first = true;
  for (const auto &kernel : s.kernels) {
    if (delta && kernel->sent)
      continue;
    if (!first)
      out += ',';
    first = false;
    kernel->write(out);
    if (delta)
      kernel->sent = true;
  }
  out += ']';
  if (with_profile) {
    put_key(out, "profile");
    out += '[';
    for (size_t i = 0; i < s.profile.size(); i++) {
      const ProfileRow &row = s.profile[i];
      out += i ? ",{\"kind\":" : "{\"kind\":";
      put_string(out, row.kind);
      put_key(out, "id");
      out += std::to_string(row.id);
      put_key(out, "last");
      out += std::to_string(row.last);
      put_key(out, "kernel");
      put_string(out, row.kernel);
      put_key(out, "backend");
      put_string(out, row.backend);
      put_key(out, "source");
      put_string(out, row.source);
      put_key(out, "calls");
      out += std::to_string(row.calls);
      put_key(out, "failures");
      out += std::to_string(row.failures);
      put_key(out, "total");
      put_number(out, row.total_us);
      put_key(out, "min");
      put_number(out, row.min_us);
      put_key(out, "max");
      put_number(out, row.max_us);
      out += '}';
    }
    out += ']';
  }
  put_key(out, "events");
  out += '[';
  for (size_t i = first_event; i < s.events.size(); i++) {
    const Event &e = s.events[i];
    out += i > first_event ? ",{\"cat\":" : "{\"cat\":";
    put_string(out, e.category);
    put_key(out, "lane");
    put_string(out, e.lane);
    if (!e.label.empty()) {
      put_key(out, "label");
      put_string(out, e.label);
    }
    put_key(out, "ts");
    put_number(out, e.ts);
    put_key(out, "dur");
    put_number(out, e.dur);
    if (e.kernel) {
      put_key(out, "kernel");
      out += std::to_string(e.kernel);
    }
    if (e.failed)
      out += ",\"failed\":true";
    if (!e.details.empty()) {
      put_key(out, "details");
      out += '{';
      for (size_t j = 0; j < e.details.size(); j++) {
        if (j)
          out += ',';
        put_string(out, e.details[j].first);
        out += ':';
        put_number(out, e.details[j].second);
      }
      out += '}';
    }
    out += '}';
  }
  out += ']';
  put_key(out, "event_count");
  out += std::to_string(s.recorded_events);
  put_key(out, "bin_us");
  put_number(out, s.bin_us);
  put_key(out, "rollups");
  out += '[';
  bool first_rollup = true;
  for (Series &r : s.series) {
    if (delta && !r.dirty)
      continue;
    out += first_rollup ? "{\"cat\":" : ",{\"cat\":";
    first_rollup = false;
    put_string(out, r.category);
    put_key(out, "lane");
    put_string(out, r.lane);
    if (!r.label.empty()) {
      put_key(out, "label");
      put_string(out, r.label);
    }
    if (r.kernel) {
      put_key(out, "kernel");
      out += std::to_string(r.kernel);
    }
    put_key(out, "count");
    out += std::to_string(r.count);
    if (r.failed) {
      put_key(out, "failed");
      out += std::to_string(r.failed);
    }
    put_key(out, "total");
    put_number(out, r.total);
    put_key(out, "min");
    put_number(out, r.min);
    put_key(out, "max");
    put_number(out, r.max);
    put_key(out, "end");
    put_number(out, r.end);
    if (!r.details.empty()) {
      put_key(out, "details");
      out += '{';
      for (size_t j = 0; j < r.details.size(); j++) {
        if (j)
          out += ',';
        put_string(out, r.details[j].first);
        out += ':';
        put_number(out, r.details[j].second);
      }
      out += '}';
    }
    // [index, events, busy time, longest event]
    put_key(out, "bins");
    out += '[';
    bool first_bin = true;
    for (const Series::Bin &bin : r.bins) {
      if (delta && bin.index < r.first_unsent)
        continue;
      out += first_bin ? "[" : ",[";
      first_bin = false;
      out += std::to_string(bin.index) + ',' + std::to_string(bin.count) + ',';
      put_number(out, bin.busy);
      out += ',';
      put_number(out, bin.max);
      out += ']';
    }
    out += "]}";
    if (delta) {
      r.dirty = false;
      r.first_unsent = std::numeric_limits<std::uint32_t>::max();
    }
  }
  out += ']';
  // {"loss":{"stride":1,"steps":3,"from":0,"points":[[ts,value],...]}}: from
  // `from` on, each bucket of `stride` steps. A bucket of one step is
  // [time, value]; a wider one is [time, mean, lowest, highest, steps that
  // were not finite]. A value or mean with nothing finite behind it is null.
  bool first_metric = true;
  for (State::Metric &m : s.metrics) {
    const size_t from = delta ? m.first_unsent : 0;
    if (from >= m.buckets.size())
      continue;
    if (first_metric)
      put_key(out, "metrics");
    out += first_metric ? '{' : ',';
    first_metric = false;
    put_string(out, m.name);
    out += ":{\"kind\":\"" + std::string(m.kind) + "\",\"stride\":" + std::to_string(m.stride) +
           ",\"steps\":" + std::to_string(m.steps) +
           ",\"from\":" + std::to_string(from) + ",\"points\":[";
    for (size_t i = from; i < m.buckets.size(); i++) {
      const State::Metric::Bucket &bucket = m.buckets[i];
      out += i > from ? ",[" : "[";
      put_number(out, bucket.ts);
      out += ',';
      const double none = std::numeric_limits<double>::quiet_NaN();
      put_metric(out, bucket.finite ? bucket.sum / bucket.finite : none);
      if (m.stride > 1) {
        out += ',';
        put_metric(out, bucket.finite ? bucket.min : none);
        out += ',';
        put_metric(out, bucket.finite ? bucket.max : none);
        out += ',' + std::to_string(bucket.bad);
      }
      out += ']';
    }
    out += "]}";
    // The last bucket may still gain steps, so it is sent again.
    if (delta)
      m.first_unsent = m.buckets.size();
  }
  if (!first_metric)
    out += '}';
  // "values": each checked output or name, as it stands now.
  bool first_checked = true;
  for (State::Checked &c : s.checked) {
    if (delta && c.sent)
      continue;
    if (first_checked)
      put_key(out, "values");
    out += first_checked ? "[{" : ",{";
    first_checked = false;
    if (c.kernel) {
      out += "\"kernel\":" + std::to_string(c.kernel);
    } else {
      out += "\"name\":";
      put_string(out, c.name);
    }
    out += ",\"checks\":" + std::to_string(c.checks) + ",\"bad\":" + std::to_string(c.bad);
    if (c.any) {
      put_key(out, "min");
      put_metric(out, c.min);
      put_key(out, "max");
      put_metric(out, c.max);
      put_key(out, "mean");
      put_metric(out, c.mean);
    }
    if (c.first_bad) {
      out += ",\"first_bad\":{\"check\":" + std::to_string(c.first_bad) + ",\"ts\":";
      put_number(out, c.first_bad_ts);
      out += '}';
    }
    out += '}';
    if (delta)
      c.sent = true;
  }
  if (!first_checked)
    out += ']';
  // "searches": each schedule search, whole, as it stands now.
  bool first_search = true;
  for (size_t at = 0; at < s.searches.size(); at++) {
    State::Search &q = s.searches[at];
    if (delta && q.sent)
      continue;
    if (first_search)
      put_key(out, "searches");
    out += first_search ? "[{" : ",{";
    first_search = false;
    out += "\"id\":" + std::to_string(at + 1) + ",\"kernel\":" + std::to_string(q.kernel) +
           ",\"done\":" + (q.done ? "true" : "false") + ",\"complete\":" + (q.complete ? "true" : "false") +
           ",\"cache_hit\":" + (q.cache_hit ? "true" : "false") + ",\"measured\":" +
           std::to_string(q.measured) + ",\"rejected\":" + std::to_string(q.rejected) + ",\"rounds\":" +
           std::to_string(q.rounds);
    put_key(out, "requested_ms");
    put_metric(out, q.requested_ms);
    put_key(out, "selected_ms");
    put_metric(out, q.selected_ms);
    put_key(out, "batches");
    out += '[';
    for (size_t b = 0; b < q.batches.size(); b++) {
      const State::Search::Batch &batch = q.batches[b];
      out += b ? ",{" : "{";
      out += "\"round\":" + std::to_string(batch.round) + ",\"stage\":" + std::to_string(batch.stage) +
             ",\"plans\":[";
      for (size_t i = 0; i < batch.plans.size(); i++) {
        const SearchPlan &plan = batch.plans[i];
        out += i ? ",{\"schedules\":[" : "{\"schedules\":[";
        for (size_t j = 0; j < plan.schedules.size(); j++) {
          if (j)
            out += ',';
          put_string(out, plan.schedules[j]);
        }
        out += "],\"ms\":";
        put_metric(out, plan.ms.value_or(std::numeric_limits<double>::quiet_NaN()));
        out += plan.kept ? ",\"kept\":true}" : "}";
      }
      out += "]}";
    }
    out += "]}";
    if (delta)
      q.sent = true;
  }
  if (!first_search)
    out += ']';
  if (s.dropped_metrics) {
    put_key(out, "dropped_metrics");
    out += std::to_string(s.dropped_metrics);
  }
  out += '}';
  if (delta) {
    s.sent_events = s.events.size();
    s.profile_sent = true;
    s.cleared = false;
  }
  return out;
}

// The viewer with json in its trace slot.
} // namespace

std::string page_of(const std::string &json, std::string_view source) {
  std::string_view viewer(reinterpret_cast<const char *>(intellect_viz_viewer),
                          sizeof intellect_viz_viewer);
  size_t slot = viewer.find(source_placeholder);
  size_t at = viewer.find(placeholder);
  if (slot == std::string_view::npos || at == std::string_view::npos || slot > at)
    throw std::logic_error("viz: the embedded viewer has no source or trace slot");
  std::string page(viewer.substr(0, slot));
  page += source;
  page += viewer.substr(slot + source_placeholder.size(),
                        at - slot - source_placeholder.size());
  page += json;
  page += viewer.substr(at + placeholder.size());
  return page;
}

namespace {

void RunSummary::add(const std::string &chunk) try {
  const json::Value root = json::parse(chunk);
  if (const json::Value *reset = root.find("reset"); reset && reset->boolean)
    *this = {};
  // A chunk counts every event recorded so far, listed one by one or not.
  if (const json::Value *count = root.find("event_count"); count)
    events = static_cast<size_t>(count->number);
  else if (const json::Value *list = root.find("events"); list)
    events += list->items.size();
  auto text = [](const json::Value &object, std::string_view key) {
    const json::Value *value = object.find(key);
    return value && value->is(json::Value::Kind::String) ? value->text : std::string();
  };
  if (const json::Value *now = root.find("now"); now)
    seconds = now->number / 1e6;
  if (const json::Value *run = root.find("run"); run) {
    command = text(*run, "command").substr(0, 240);
    commit = text(*run, "commit");
    branch = text(*run, "branch");
    finished = text(*run, "ended") == "finished";
    std::string gpus, cpu;
    if (const json::Value *devices = run->find("devices"); devices)
      for (const json::Member &member : devices->members)
        if (member.name == "CPU")
          cpu = member.value.text;
        else
          gpus += (gpus.empty() ? "" : ", ") + member.value.text;
    device = gpus.empty() ? cpu : gpus;
  }
  if (const json::Value *kernels = root.find("kernels"); kernels)
    for (const json::Value &k : kernels->items)
      if (const json::Value *id = k.find("id"); id)
        names[static_cast<long long>(id->number)] = text(k, "name");
  if (const json::Value *values = root.find("values"); values)
    for (const json::Value &v : values->items) {
      const json::Value *first = v.find("first_bad");
      const json::Value *at = first ? first->find("ts") : nullptr;
      if (!at || at->number >= bad_ts)
        continue;
      bad_ts = at->number;
      const json::Value *kernel = v.find("kernel");
      bad = kernel ? "#" + std::to_string(static_cast<long long>(kernel->number)) + " " +
                         names[static_cast<long long>(kernel->number)]
                   : text(v, "name");
    }
  // Without checks, a loss that is not finite is all there is to go on.
  if (const json::Value *metrics = root.find("metrics"); metrics && bad.empty())
    for (const json::Member &metric : metrics->members) {
      const json::Value *points = metric.value.find("points");
      if (text(metric.value, "kind") != "loss" || !points)
        continue;
      for (const json::Value &point : points->items)
        // A step's value, or a wider bucket's count of steps not finite.
        if (point.items.size() > 1 &&
            (point.items[1].is(json::Value::Kind::Null) || (point.items.size() > 4 && point.items[4].number > 0)))
          bad = metric.name;
    }
  const json::Value *list = root.find("kernels");
  if (!list || !list->is(json::Value::Kind::Array))
    return;
  constexpr size_t listed = 8;
  for (const json::Value &k : list->items) {
    // A kernel is sent again once it is compiled, and only then names the
    // line that compiled it, such as "train.cpp:12".
    if (program.empty())
      if (const json::Value *sources = k.find("compiled_sources");
          sources && sources->is(json::Value::Kind::Array))
        for (const json::Value &source : sources->items) {
          program = source.text.substr(0, source.text.rfind(':'));
          if (!program.empty())
            break;
        }
    const json::Value *id = k.find("id");
    const long long number = id ? static_cast<long long>(id->number) : 0;
    if (!kernels.insert(number).second || k.find("parent") || ++roots > listed)
      continue;
    std::string scope = text(k, "scope"), name = text(k, "name"), title;
    if (!scope.empty()) {
      title = scope.substr(scope.rfind('/') + 1);
    } else if (!name.empty() && name != "kernel") {
      title = name;
    } else {
      title = text(k, "root_op") + " [";
      if (const json::Value *shape = k.find("shape"); shape)
        for (size_t i = 0; i < shape->items.size(); i++)
          title += (i ? "," : "") + std::to_string(static_cast<long long>(shape->items[i].number));
      title += "]";
    }
    entries += entries.empty() ? "" : ",";
    entries += "{\"id\":" + std::to_string(number) + ",\"title\":" + json::quote(title) +
               ",\"backend\":" + json::quote(text(k, "backend")) + "}";
  }
} catch (const std::exception &) {
  // An unreadable chunk only leaves the list without its details.
}

std::string RunSummary::json() const {
  return "{\"kernels\":" + std::to_string(kernels.size()) + ",\"events\":" +
         std::to_string(events) + ",\"roots\":" + std::to_string(roots) + ",\"program\":" +
         json::quote(program) + ",\"command\":" + json::quote(command) + ",\"commit\":" +
         json::quote(commit) + ",\"branch\":" + json::quote(branch) + ",\"device\":" +
         json::quote(device) + ",\"seconds\":" + std::to_string(static_cast<long long>(seconds)) +
         (finished ? ",\"finished\":true" : "") + ",\"bad\":" + json::quote(bad.substr(0, 120)) +
         ",\"entries\":[" + entries + "]}";
}

void announce(std::string_view how, const std::string &what, const std::string &base,
              const std::string &code) {
  std::cerr << "viz: " << how << " " << what << "; open " << base << "/" << code
            << "\n     or enter " << code << " at " << base << "/\n";
}

// Sends the chunks the relay lacks, oldest first, starting the run with the
// first of them. Throws as the relay calls do, with the unsent chunks kept.
void send_pending(Live &live) {
  while (!live.pending.empty()) {
    if (!live.open) {
      live.run = relay_begin(live.base, live.pending.front().json, live.summary.json(), true);
      live.open = true;
      std::cerr << "viz: live at " << live.base << "/" << live.run.code << "\n     or enter "
                << live.run.code << " at " << live.base << "/" << std::endl;
      live.since_checkpoint = 0;
    } else {
      relay_append(live.base, live.run, live.pending.front().json, live.summary.json(), false,
                   live.pending.front().checkpoint);
      live.since_checkpoint = live.pending.front().checkpoint ? 0 : live.since_checkpoint + 1;
    }
    live.pending.pop_front();
  }
}

// The live run's thread: every few seconds, sends what was recorded since.
void stream(State &s, Live &live) {
  using namespace std::chrono;
  auto pause = milliseconds(1000);
  auto last_sent = steady_clock::now();
  for (;;) {
    {
      std::unique_lock lock(live.mutex);
      if (live.wake.wait_for(lock, pause, [&live] { return live.stop; }))
        return;
    }
    const auto started = steady_clock::now();
    try {
      // Time for a checkpoint: the next chunk is the whole trace again.
      const bool checkpoint = live.open && live.pending.empty() &&
                              live.since_checkpoint >= s.checkpoint_every;
      if (checkpoint)
        s.forget_sent();
      if (std::string chunk = trace_json(s, true); !chunk.empty()) {
        live.summary.add(chunk);
        live.pending.push_back({std::move(chunk), checkpoint});
      }
      if (!live.pending.empty()) {
        send_pending(live);
        last_sent = started;
      } else if (live.open && started - last_sent > seconds(10)) {
        // The relay takes a run that goes quiet for 30 seconds as stopped.
        relay_append(live.base, live.run, {}, {}, false);
        last_sent = started;
      }
      live.warned = false;
    } catch (const RelayRefused &e) {
      std::cerr << e.what() << "\nviz: live viewing ended; the whole trace uploads at exit"
                << std::endl;
      live.failed = true;
      return;
    } catch (const std::exception &e) {
      if (!live.warned)
        std::cerr << e.what() << "\nviz: live viewing will resume when the relay answers"
                  << std::endl;
      live.warned = true;
    }
    // Recording waits on the trace's lock while a chunk is written, so a
    // large or slow chunk makes the next one wait longer.
    pause = std::clamp(duration_cast<milliseconds>(10 * (steady_clock::now() - started)),
                       milliseconds(2000), milliseconds(30000));
  }
}

// Ends the live run with what was recorded last. False if the relay does not
// hold the whole run, which then uploads as a new one.
bool finish_live(State &s, const std::string &what) {
  std::unique_ptr<Live> live = std::move(s.live);
  live->halt();
  if (live->failed || (!live->open && live->pending.empty()))
    return false;
  try {
    if (std::string chunk = trace_json(s, true); !chunk.empty()) {
      live->summary.add(chunk);
      live->pending.push_back({std::move(chunk)});
    }
    send_pending(*live);
    relay_append(live->base, live->run, {}, live->summary.json(), true);
    announce("uploaded", what, live->base, live->run.code);
    return true;
  } catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return false;
  }
}

// Uploads to VIZ_RELAY when it is set, and otherwise serves here until the
// process is stopped. A failed upload saves the page so the run is not lost.
void publish(const std::string &json, const std::string &what, int port,
             bool browser) {
  const std::string base = relay_setting();
  if (base.empty()) {
    serve_http(page_of(json, "local"), json, port, browser, what);
    return;
  }
  try {
    RunSummary summary;
    summary.add(json);
    announce("uploaded", what, base, relay_begin(base, json, summary.json(), false).code);
  } catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    std::random_device random;
    auto path = std::filesystem::temp_directory_path() /
                ("intellect-viz-" + std::to_string(random()) + ".html");
    std::ofstream file(path, std::ios::binary);
    file << page_of(json, "file");
    file.close();
    if (!file)
      throw std::runtime_error("viz: cannot save the viewer to " + path.string());
    std::cerr << "viz: saved the viewer to " << path.string() << " instead\n";
  }
}

void write_trace(State &s, const std::filesystem::path &path) {
  std::string json = trace_json(s);
  std::ofstream file(path, std::ios::binary);
  if (!file)
    throw std::runtime_error("viz: cannot open '" + path.string() +
                             "' for writing");
  file << (path.extension() == ".json" ? json : page_of(json, "file"));
  file.close();
  if (!file)
    throw std::runtime_error("viz: failed to write '" + path.string() + "'");
}

void serve_trace(State &s, int port, bool browser) {
  std::string what;
  {
    std::lock_guard lock(s.mutex);
    what = std::to_string(s.kernels.size()) + " kernels and " +
           std::to_string(s.recorded_events) + " events";
  }
  if (s.live && finish_live(s, what))
    return;
  publish(trace_json(s), what, port, browser);
}

State::~State() {
  if (!at_exit)
    return;
  {
    std::lock_guard lock(mutex);
    finished = true;
    run_sent = false;
  }
  try {
    if (!exit_path.empty()) {
      write_trace(*this, exit_path);
      std::cerr << "viz: wrote " << kernels.size() << " kernels and "
                << recorded_events << " events to "
                << std::filesystem::absolute(exit_path).string() << "\n";
    } else if (kernels.empty() && events.empty()) {
      std::cerr << "viz: nothing was recorded\n";
    } else {
      serve_trace(*this, port, browser); // until the process is stopped
    }
  } catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
  }
}

void commit(std::unique_ptr<KernelRecord> record) {
  State &s = state();
  Event event;
  event.category = "codegen";
  event.lane = "host";
  event.ts = record->start_us;
  event.dur = record->dur_us;
  event.kernel = record->id;
  event.failed = record->status != "ok";
  {
    std::lock_guard lock(s.mutex);
    if (s.kernels.size() < max_kernels)
      s.kernels.push_back(std::move(record));
    else
      s.dropped_kernels++;
  }
  s.add(std::move(event));
}

} // namespace

bool enabled() { return state().on.load(std::memory_order_relaxed); }

void enable(bool on) { state().on = on; }

void save(const std::filesystem::path &path) { write_trace(state(), path); }

void serve(int port, bool open_browser) {
  State &s = state();
  serve_trace(s, port, open_browser);
  // Only an upload to VIZ_RELAY returns. The program has published its trace,
  // so VIZ=1 does not upload it again at exit.
  s.at_exit = false;
}

void clear() {
  State &s = state();
  std::lock_guard lock(s.mutex);
  s.kernels.clear();
  s.events.clear();
  s.profile.clear();
  s.metrics.clear();
  s.metric_index.clear();
  s.checked.clear();
  s.checked_index.clear();
  s.searches.clear();
  s.series.clear();
  s.series_index.clear();
  s.bin_us = 1000;
  s.recorded_events = 0;
  s.dropped_kernels = s.dropped_events = s.dropped_metrics = 0;
  s.sent_events = 0;
  s.profile_sent = true;
  s.cleared = true;
}

void run_detail(std::string_view group, std::string_view key, std::string_view value) {
  if (!enabled())
    return;
  State &s = state();
  std::lock_guard lock(s.mutex);
  std::string &held = s.run_details[std::string(group)][std::string(key)];
  if (held == value)
    return;
  held = value;
  s.run_sent = false;
}

void param(std::string_view name, std::string_view value) { run_detail("params", name, value); }

void param(std::string_view name, double value) {
  // Seven significant digits show a float setting as it was written (0.01,
  // not 0.009999999776); a whole number keeps all of its digits.
  char buf[32];
  const bool whole = std::isfinite(value) && value == std::trunc(value) && std::abs(value) < 1e15;
  const char *end = whole ? std::to_chars(buf, buf + sizeof buf, value, std::chars_format::fixed, 0).ptr
                          : std::to_chars(buf, buf + sizeof buf, value, std::chars_format::general, 7).ptr;
  run_detail("params", name, std::string_view(buf, end - buf));
}

namespace {

void record_metric(State &s, std::string_view name, double value, const char *kind) {
  const double ts =
      std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - s.epoch).count();
  std::lock_guard lock(s.mutex);
  auto found = s.metric_index.find(std::string(name));
  if (found == s.metric_index.end()) {
    if (s.metrics.size() >= max_metric_names) {
      s.dropped_metrics++;
      return;
    }
    found = s.metric_index.emplace(std::string(name), s.metrics.size()).first;
    s.metrics.emplace_back().name = name;
    s.metrics.back().kind = kind;
  }
  s.metrics[found->second].add(ts, value);
}

// The sampler's thread: each second, the process's memory, and each GPU's
// memory and utilization once the run has used CUDA.
void sample_loop(State &s, Sampler &sampler) {
  for (;;) {
    {
      std::unique_lock lock(sampler.mutex);
      if (sampler.wake.wait_for(lock, std::chrono::seconds(1), [&sampler] { return sampler.stop; }))
        return;
    }
    bool cuda = false;
    {
      std::lock_guard lock(s.mutex);
      if (auto devices = s.run_details.find("devices"); devices != s.run_details.end())
        for (const auto &[lane, name] : devices->second)
          cuda = cuda || lane.starts_with("CUDA device");
    }
    const SystemSample now = sampler.system.sample(cuda);
    if (now.host_mib >= 0)
      record_metric(s, "host memory (MiB)", now.host_mib, "sample");
    for (size_t i = 0; i < now.gpus.size(); i++) {
      const std::string gpu = "GPU " + std::to_string(i);
      record_metric(s, gpu + " memory (MiB)", now.gpus[i].memory_mib, "sample");
      record_metric(s, gpu + " utilization (%)", now.gpus[i].utilization, "sample");
    }
  }
}

} // namespace

namespace {

// Scans values once and adds what it finds to their entry: by kernel, or by
// name when kernel is 0.
void record_check(State &s, std::uint64_t kernel, std::string_view name, std::span<const float> values) {
  double low = 0, high = 0, sum = 0;
  std::uint64_t finite = 0;
  for (const float value : values) {
    if (!std::isfinite(value))
      continue;
    low = finite ? std::min<double>(low, value) : value;
    high = finite ? std::max<double>(high, value) : value;
    sum += value;
    finite++;
  }
  const double ts =
      std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - s.epoch).count();
  std::lock_guard lock(s.mutex);
  const std::string key = kernel ? "#" + std::to_string(kernel) : std::string(name);
  auto found = s.checked_index.find(key);
  if (found == s.checked_index.end()) {
    if (s.checked.size() >= max_checked)
      return;
    found = s.checked_index.emplace(key, s.checked.size()).first;
    s.checked.emplace_back().kernel = kernel;
    s.checked.back().name = name;
  }
  State::Checked &c = s.checked[found->second];
  c.checks++;
  if (finite) {
    c.min = c.any ? std::min(c.min, low) : low;
    c.max = c.any ? std::max(c.max, high) : high;
    c.mean = sum / static_cast<double>(finite);
    c.any = true;
  }
  if (finite != values.size()) {
    c.bad += values.size() - finite;
    if (!c.first_bad) {
      c.first_bad = c.checks;
      c.first_bad_ts = ts;
    }
  }
  c.sent = false;
}

} // namespace

std::uint64_t search_begin(std::uint64_t kernel) {
  if (!enabled() || !kernel)
    return 0;
  State &s = state();
  std::lock_guard lock(s.mutex);
  s.searches.emplace_back().kernel = kernel;
  return s.searches.size();
}

void search_batch(std::uint64_t search, int round, std::size_t stage, std::vector<SearchPlan> plans) {
  if (!search)
    return;
  State &s = state();
  std::lock_guard lock(s.mutex);
  // A search that outlived a clear() has no entry to add to.
  if (search > s.searches.size())
    return;
  State::Search &q = s.searches[search - 1];
  q.batches.push_back({round, stage, std::move(plans)});
  q.sent = false;
}

void search_end(std::uint64_t search, double requested_ms, double selected_ms, std::size_t measured,
                std::size_t rejected, int rounds, bool complete, bool cache_hit) {
  if (!search)
    return;
  State &s = state();
  std::lock_guard lock(s.mutex);
  if (search > s.searches.size())
    return;
  State::Search &q = s.searches[search - 1];
  q.requested_ms = requested_ms;
  q.selected_ms = selected_ms;
  q.measured = measured;
  q.rejected = rejected;
  q.rounds = rounds;
  q.complete = complete;
  q.cache_hit = cache_hit;
  q.done = true;
  q.sent = false;
}

bool checking() { return enabled() && state().checks.load(std::memory_order_relaxed); }

void check_output(std::uint64_t kernel, std::span<const float> values) {
  if (kernel && checking())
    record_check(state(), kernel, {}, values);
}

void check_values(bool on) { state().checks = on; }

void check(std::string_view name, std::span<const float> values) {
  if (enabled() && !name.empty())
    record_check(state(), 0, name, values);
}

void metric(std::string_view name, double value) {
  if (enabled())
    record_metric(state(), name, value, "value");
}

void checkpoint_every(size_t chunks) { state().checkpoint_every = chunks; }

void loss(std::string &series, double value) {
  if (!enabled())
    return;
  if (series.empty()) {
    State &s = state();
    std::lock_guard lock(s.mutex);
    const int number = ++s.loss_series;
    series = number == 1 ? "loss" : "loss " + std::to_string(number);
  }
  record_metric(state(), series, value, "loss");
}

Scope::Scope(std::string name) : active(enabled()) {
  if (!active)
    return;
  scopes.push_back(std::move(name));
  start_us = now_us();
}

Scope::~Scope() {
  if (!active)
    return;
  try {
    Event event;
    event.category = "scope";
    event.lane = "host";
    event.label = scope_path();
    event.ts = start_us;
    event.dur = now_us() - start_us;
    scopes.pop_back();
    state().add(std::move(event));
  } catch (...) {
  }
}

struct KernelTrace::Rewrites {
  // Latest replacement of each rewritten node of the lowered graph.
  std::unordered_map<const IOp *, const IOp *> current;
};

// Tracing must never change what generate() returns, so a recording error is
// noted on the kernel instead of propagating.
template <class F> static void guarded(std::unique_ptr<KernelRecord> &r, F f) {
  if (!r)
    return;
  try {
    f(*r);
  } catch (const std::exception &e) {
    r->error = std::string("viz: ") + e.what();
  }
}

static std::unique_ptr<KernelRecord> new_record(const GenerateOptions &options,
                                                std::string name) {
  auto record = std::make_unique<KernelRecord>();
  record->id = state().next_kernel++;
  record->start_us = now_us();
  record->name = std::move(name);
  record->scope = scope_path();
  record->backend = options.backend;
  record->schedule = options.schedule == ScheduleMode::Default ? "Default" : "Baseline";
  record->optimize = options.optimize;
  return record;
}

KernelTrace::KernelTrace(const GenerateOptions &options) {
  if (enabled()) {
    record = new_record(options, options.kernel_name);
    pass_start_us = record->start_us;
  }
}

// The next pass starts when its caller returns: the hooks call this before
// they record, and note the time again once they have, so that a pass's time
// leaves out the recording.
void KernelTrace::pass(const char *name) {
  if (record)
    record->passes.emplace_back(name, now_us() - pass_start_us);
}

KernelTrace::~KernelTrace() {
  if (!record)
    return;
  try {
    record->status = "failed";
    record->dur_us = now_us() - record->start_us;
    commit(std::move(record));
  } catch (...) {
  }
}

void KernelTrace::lowered(const ComputationGraph &graph,
                          std::span<const std::shared_ptr<Tensor>> outputs,
                          std::span<const IOpPtr> roots) {
  pass("lower");
  guarded(record, [&](KernelRecord &r) {
    // An empty program has nothing to draw.
    if (roots.empty())
      return;
    lowered_roots = roots;
    r.root_op = op_to_str(roots.back()->op);
    r.shape = roots.back()->shape;
    r.add_lowered(graph, outputs, roots);
  });
  pass_start_us = now_us();
}

void KernelTrace::optimized() {
  // The observer records while the optimizer runs, so with rewrites this
  // time includes their snapshots.
  pass("optimize");
  pass_start_us = now_us();
}

RewriteObserver KernelTrace::rewrites() {
  if (!record || lowered_roots.empty())
    return {};
  rewriting = std::make_unique<Rewrites>();
  return [this](const RewriteEvent &e) {
    guarded(record, [&](KernelRecord &r) {
      rewriting->current[&e.original] = e.after.get();
      r.rewrites++;
      Step step{"rewrite", e.rule.name};
      if (!e.rule.pattern.empty()) {
        put_key(step.extra, "pattern");
        put_string(step.extra, e.rule.pattern);
      }
      put_key(step.extra, "where");
      put_string(step.extra, source_text(e.rule.where));
      std::string before, after;
      describe(before, *e.before, 2);
      describe(after, *e.after, 2);
      put_key(step.extra, "before");
      put_string(step.extra, before);
      put_key(step.extra, "after");
      put_string(step.extra, after);
      if (r.snapshot_nodes < snapshot_budget) {
        // The lowered graph with every rewrite so far applied. Bit 0 marks a
        // node of the lowered graph, whose sources may have been replaced.
        const auto &current = rewriting->current;
        auto handle = [&](const IOp *n, bool original) {
          if (original) {
            if (auto it = current.find(n); it != current.end())
              return reinterpret_cast<std::uintptr_t>(it->second);
            return reinterpret_cast<std::uintptr_t>(n) | 1;
          }
          return reinterpret_cast<std::uintptr_t>(n);
        };
        auto resolve = [&](std::uintptr_t h) {
          bool original = h & 1;
          const IOp *n = reinterpret_cast<const IOp *>(h & ~std::uintptr_t(1));
          std::vector<std::uintptr_t> srcs;
          for (const auto &s : n->src)
            srcs.push_back(handle(s.get(), original));
          return std::pair{n, std::move(srcs)};
        };
        std::unordered_map<std::uintptr_t, int> memo;
        // The optimizer replaces the roots once it is done, so they are
        // still the lowered graph's.
        for (const IOpPtr &root : lowered_roots)
          step.root = r.serialize_iops(handle(root.get(), true), resolve, memo, step.nodes);
        r.snapshot_nodes += step.nodes.size();
        if (auto it = memo.find(handle(&e.original, true)); it != memo.end()) {
          put_key(step.extra, "focus");
          step.extra += std::to_string(it->second);
        }
      }
      r.steps.push_back(std::move(step));
    });
  };
}

PartitionObserver KernelTrace::partitions(std::span<const IOpPtr> roots) {
  if (!record || roots.empty())
    return {};
  return [this, roots](const std::vector<IOpPtr> &unfused) {
    // The planner is mid-pass: leave the time recording takes out of its own.
    const double began = now_us();
    guarded(record, [&](KernelRecord &r) { r.add_partition("partition", roots, unfused); });
    pass_start_us += now_us() - began;
  };
}

void KernelTrace::partitioned(std::span<const IOpPtr> roots, const std::vector<IOpPtr> &stages) {
  pass("plan");
  rewriting.reset();
  lowered_roots = {};
  if (!roots.empty())
    guarded(record, [&](KernelRecord &r) { r.add_partition("stages", roots, stages); });
  pass_start_us = now_us();
}

void KernelTrace::finish(program_detail::ProgramPlan &plan) {
  // Planning and rendering each stage's kernel.
  pass("stages");
  if (!record)
    return;
  record->dur_us = now_us() - record->start_us;
  plan.recorded = std::move(record);
}

void KernelTrace::planned(const KernelPlan &plan) {
  pass("plan");
  rewriting.reset();
  lowered_roots = {};
  guarded(record, [&](KernelRecord &r) { r.add_plan(plan); });
  guarded(record, [&](KernelRecord &r) { r.add_linear(plan); });
  pass_start_us = now_us();
}

void KernelTrace::finish(GeneratedKernel &kernel) {
  pass("render");
  guarded(record, [&](KernelRecord &r) { r.add_source(kernel); });
  if (!record)
    return;
  kernel.viz_id = record->id;
  record->dur_us = now_us() - record->start_us;
  try {
    commit(std::move(record));
  } catch (...) {
  }
  record.reset();
}

std::uint64_t program(program_detail::ProgramPlan &plan, const GenerateOptions &options) {
  if (!enabled() || plan.stages.empty())
    return 0;
  try {
    // The first entry of a plan takes the passes plan_program recorded, and
    // the number it was given then.
    auto parent = plan.recorded ? std::make_unique<KernelRecord>(*plan.recorded)
                                : new_record(options, options.kernel_name);
    plan.recorded.reset();
    parent->scope = scope_path();
    parent->root_op = "program";
    parent->shape.clear();
    parent->stages = static_cast<int>(plan.stages.size());
    guarded(parent, [&](KernelRecord &r) {
      r.add_program_graph(plan);
      // The program graph stays the entry's first step, the one it opens on.
      std::rotate(r.steps.begin(), r.steps.end() - 1, r.steps.end());
    });
    std::vector<std::unique_ptr<KernelRecord>> children;
    for (const auto &stage : plan.stages) {
      const auto &kernel = stage.kernel;
      auto child = new_record(options, kernel.kernel_name);
      child->parent = parent->id;
      child->backend = kernel.backend;
      if (kernel.plan.root) {
        child->root_op = op_to_str(kernel.plan.root->op);
        child->shape = kernel.plan.root->shape;
      }
      guarded(child, [&](KernelRecord &r) { r.add_plan(kernel.plan); });
      guarded(child, [&](KernelRecord &r) { r.add_linear(kernel.plan); });
      guarded(child, [&](KernelRecord &r) { r.add_source(kernel); });
      children.push_back(std::move(child));
    }
    // Past the limit, stages drop like any entry, but never outlive their program.
    State &s = state();
    std::lock_guard lock(s.mutex);
    const bool kept = s.kernels.size() < max_kernels;
    const std::uint64_t id = kept ? parent->id : 0;
    if (kept)
      s.kernels.push_back(std::move(parent));
    else
      s.dropped_kernels++;
    for (size_t k = 0; k < children.size(); k++) {
      const bool fits = kept && s.kernels.size() < max_kernels;
      plan.stages[k].kernel.viz_id = children[k]->id;
      if (fits)
        s.kernels.push_back(std::move(children[k]));
      else
        s.dropped_kernels++;
    }
    return id;
  } catch (...) {
    return 0;
  }
}

void compiled(const GeneratedKernel &kernel, std::uint64_t id,
              std::string_view source) {
  if (!enabled())
    return;
  try {
    State &s = state();
    if (kernel.viz_id) {
      std::lock_guard lock(s.mutex);
      for (auto it = s.kernels.rbegin(); it != s.kernels.rend(); ++it)
        if ((*it)->id == kernel.viz_id) {
          (*it)->compiled_ids.push_back(id);
          (*it)->compiled_sources.emplace_back(source);
          (*it)->sent = false;
          return;
        }
      return; // dropped or cleared
    }
    auto record = std::make_unique<KernelRecord>();
    record->id = s.next_kernel++;
    record->name = kernel.kernel_name;
    record->scope = scope_path();
    record->backend = kernel.backend;
    record->root_op = "untraced";
    if (!kernel.bindings.empty())
      record->shape = kernel.bindings.back().shape;
    record->start_us = now_us();
    record->error = "compiled without a generate() trace; only its source was recorded";
    record->compiled_ids.push_back(id);
    record->compiled_sources.emplace_back(source);
    record->add_source(kernel);
    std::lock_guard lock(s.mutex);
    if (s.kernels.size() < max_kernels)
      s.kernels.push_back(std::move(record));
    else
      s.dropped_kernels++;
  } catch (...) {
  }
}

void profiled(std::vector<ProfileRow> rows) {
  State &s = state();
  std::lock_guard lock(s.mutex);
  s.profile = std::move(rows);
  s.profile_sent = false;
}

void serve_saved(const std::string &json) {
  publish(json, "the trace", port_setting(), browser_setting());
}

Span::Span(std::string_view category, std::uint64_t kernel,
           std::string_view lane)
    : on(enabled()) {
  if (!on)
    return;
  exceptions = std::uncaught_exceptions();
  this->kernel = kernel;
  this->category = category;
  this->lane = lane;
  start_us = now_us();
}

Span::~Span() {
  if (!on)
    return;
  try {
    Event event;
    event.category = std::move(category);
    event.lane = std::move(lane);
    event.ts = start_us;
    event.dur = now_us() - start_us;
    event.kernel = kernel;
    event.failed = std::uncaught_exceptions() > exceptions;
    event.details = std::move(details);
    state().add(std::move(event));
  } catch (...) {
  }
}

void Span::detail(std::string name, double ms) {
  if (on)
    details.emplace_back(std::move(name), ms);
}

} // namespace viz
