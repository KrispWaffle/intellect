//   intellect where_select.cpp [--samples N] [--kernels a,b] [--reject C] > pass.csv
// Prints kernel,text,source_hash,output_hash,median_ms for KERNELS.md's
// graphs on C, in three texts compiled by the JIT's clang:
//   A  no arithmetic inside a select's arm, as main at 31d045b rendered it,
//   N  the narrowed rule this tree renders (src/render/codegen.hpp),
//   B  every arithmetic arm read only by the next select, the first rule.
// A and B are made from N's source by rewriting its text, so they are timed
// with this tree's JIT; analyze.py holds each text's source hash to the one
// ../../2026-11-19-where-select recorded for it. --samples 0 compiles and
// checks without timing. --reject C times sigmoid with the kernel of
// sigmoid(-x) in its place, which must fail. A copy of
// ../../2026-11-19-where-select/where_select.cpp without LLVM, CUDA and Nerve.
#include "intellect.hpp"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace nn;

namespace {
constexpr uint32_t host_poison = 0xffa5a5a5u;

uint64_t fnv1a(const void *data, size_t bytes, uint64_t h = 1469598103934665603ull) {
  for (size_t i = 0; i < bytes; i++) h = (h ^ static_cast<const unsigned char *>(data)[i]) * 1099511628211ull;
  return h;
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

size_t numel(const std::vector<int> &shape) {
  size_t n = 1;
  for (int d : shape) n *= size_t(d);
  return n;
}

TensorPtr values(std::vector<int> shape, uint32_t salt, bool nan) {
  std::vector<float> v(numel(shape));
  for (size_t i = 0; i < v.size(); i++) {
    const uint32_t h = (uint32_t(i) + salt * 0x9e3779b9u) * 2654435761u;
    v[i] = float(int(h % 2001) - 1000) / 397.0f;
    if (i % 4099 == 7) v[i] = -0.0f;
    if (nan && i % 65521 == 11) v[i] = std::numeric_limits<float>::quiet_NaN();
  }
  return tensor(std::move(shape), std::move(v));
}

TensorPtr input(std::vector<int> shape, uint32_t salt) { return values(std::move(shape), salt, true); }
TensorPtr input_without_nan(std::vector<int> shape, uint32_t salt) { return values(std::move(shape), salt, false); }

TensorPtr ids(int count, int rows) {
  std::vector<float> v(static_cast<size_t>(count));
  for (int i = 0; i < count; i++) v[size_t(i)] = float(i * 7919LL % std::max(1, rows / 3));
  return tensor({count}, std::move(v));
}

struct Graph {
  std::string name;
  std::vector<TensorPtr> outputs;
  TensorPtr wrong;
};

std::vector<Graph> kernels() {
  std::vector<Graph> g;
  const std::vector<int> square{1024, 1024};
  {
    auto x = input(square, 1);
    g.push_back({"sigmoid", {sigmoid(x)}, sigmoid(-x)});
  }
  {
    auto p = input(square, 2);
    g.push_back({"huber_grad", gradients(huber_loss(p, input(square, 3)), {p})});
  }
  {
    std::vector<float> t(numel(square));
    for (size_t i = 0; i < t.size(); i++) t[i] = float((i * 2654435761u + 5) % 1001) / 1000.0f;
    g.push_back({"bce_logits", {binary_cross_entropy_with_logits(input_without_nan(square, 4), tensor(square, t))}});
  }
  {
    auto a = input(square, 6), b = input(square, 7);
    g.push_back({"pow_grad", gradients(sum(pow(a, b)), {a, b})});
  }
  {
    auto a = input(square, 8);
    auto b = input(square, 9);
    const std::span<float> av = a->values(), bv = b->values();
    for (size_t i = 0; i < bv.size(); i += 7) bv[i] = av[i];
    g.push_back({"maximum_grad", gradients(sum(maximum(a, b)), {a, b})});
  }
  {
    auto x = input(square, 10);
    g.push_back({"relu_grad", gradients(sum(relu(x) * input(square, 11)), {x})});
  }
  {
    auto x = input(square, 12);
    g.push_back({"leaky_relu_grad", gradients(sum(leaky_relu(x) * input(square, 13)), {x})});
  }
  g.push_back({"dropout", {dropout(input(square, 14), 0.5f)}});
  {
    auto x = input({8, 64, 64, 64}, 15);
    g.push_back({"max_pool_grad", gradients(sum(max_pool2d(x, 2) * input({8, 64, 32, 32}, 16)), {x})});
  }
  {
    std::vector<float> causal(512 * 512);
    for (int i = 0; i < 512; i++)
      for (int j = 0; j < 512; j++) causal[size_t(i) * 512 + size_t(j)] = j <= i ? 1.0f : 0.0f;
    auto masked = where(tensor({512, 512}, causal), input({8, 512, 512}, 17),
                        tensor(-std::numeric_limits<float>::infinity()));
    g.push_back({"causal_softmax", {softmax(masked)}});
  }
  {
    auto z = input({512, 8192}, 18);
    std::vector<float> labels(512);
    for (int i = 0; i < 512; i++) labels[size_t(i)] = float(i * 7919 % 8192);
    g.push_back({"cross_entropy_grad",
                 gradients(sparse_categorical_crossentropy(z, tensor({512}, labels)), {z})});
  }
  {
    auto x = input(square, 19);
    g.push_back({"clamp_grad", gradients(sum(clamp(x, -1.0f, 1.0f) * input(square, 20)), {x})});
  }
  g.push_back({"scatter_narrow", {scatter_add(zeros({524288, 8}), ids(1024, 524288), input({1024, 8}, 21), 0)}});
  g.push_back({"scatter_axis1", {scatter_add(zeros({256, 4096}), ids(64, 4096), input({256, 64}, 22), 1)}});
  {
    auto table = input({8000, 64}, 23);
    g.push_back({"embedding_grad",
                 gradients(sum(gather(table, ids(1024, 8000)) * input({1024, 64}, 24)), {table})});
  }
  g.push_back({"pad", {pad(input({64, 256, 256}, 25), {{0, 0}, {1, 1}, {1, 1}})}});
  return g;
}

// The C renderer names its temporaries tmp0, tmp1, ... in emission order
// through the whole kernel, and a select's arm, when it is a statement, is
// the temporary just before the select's own.
std::vector<std::string> lines_of(const std::string &text) {
  std::vector<std::string> lines;
  std::stringstream in(text);
  for (std::string line; std::getline(in, line);) lines.push_back(line);
  return lines;
}

std::string joined(const std::vector<std::string> &lines, bool trailing_newline) {
  std::string text;
  for (size_t i = 0; i < lines.size(); i++) text += lines[i] + (i + 1 < lines.size() || trailing_newline ? "\n" : "");
  return text;
}

void renumber(std::vector<std::string> &lines, int from, int by) {
  static const std::regex name(R"(\btmp(\d+))");
  for (auto &line : lines) {
    std::string out;
    auto last = line.cbegin();
    for (std::sregex_iterator m(line.begin(), line.end(), name), end; m != end; ++m) {
      const int k = std::stoi((*m)[1]);
      out.append(last, (*m)[0].first);
      out += "tmp" + std::to_string(k >= from ? k + by : k);
      last = (*m)[0].second;
    }
    out.append(last, line.cend());
    line = out;
  }
}

const std::regex select_line(R"(^(\s*)float tmp(\d+) = \(([^ ]+) != 0\.0f\) \? (\([^()]+\)|[^ ()]+) : (\([^()]+\)|[^ ()]+);$)");
const std::regex arm_expression(R"(^\(([^ ()\[\]]+ [-+*/] [^ ()\[\]]+)\)$)");
const std::regex arm_statement(R"(^(\s*)float tmp(\d+) = ([^ ()\[\]]+ [-+*/] [^ ()\[\]]+);$)");

std::string compose_select(const std::smatch &m, const std::string &when, const std::string &otherwise) {
  return m[1].str() + "float tmp" + m[2].str() + " = (" + m[3].str() + " != 0.0f) ? " + when + " : " + otherwise + ";";
}

// N to A: each arm written inside a select becomes the statement before it.
std::string arms_as_statements(const std::string &text, int &count) {
  auto lines = lines_of(text);
  for (size_t i = 0; i < lines.size(); i++) {
    std::smatch m, arm;
    if (!std::regex_match(lines[i], m, select_line)) continue;
    const bool first = std::regex_match(m[4].first, m[4].second, arm, arm_expression);
    if (!first && !std::regex_match(m[5].first, m[5].second, arm, arm_expression)) continue;
    const int k = std::stoi(m[2]);
    renumber(lines, k, 1);
    const std::string select = lines[i];
    std::regex_match(select, m, select_line);
    std::regex_match(first ? m[4].first : m[5].first, first ? m[4].second : m[5].second, arm, arm_expression);
    const std::string name = "tmp" + std::to_string(k);
    const std::string statement = m[1].str() + "float " + name + " = " + arm[1].str() + ";";
    lines[i] = first ? compose_select(m, name, m[5]) : compose_select(m, m[4], name);
    lines.insert(lines.begin() + std::ptrdiff_t(i), statement);
    count++;
    i++;
  }
  return joined(lines, !text.empty() && text.back() == '\n');
}

// A to B: an arithmetic statement that only the next line's select reads, as
// one of its arms, moves inside that arm.
std::string arms_inside_every_select(const std::string &text, int &count) {
  auto lines = lines_of(text);
  for (size_t i = 0; i + 1 < lines.size(); i++) {
    std::smatch arm, m;
    if (!std::regex_match(lines[i], arm, arm_statement) || !std::regex_match(lines[i + 1], m, select_line)) continue;
    const std::string name = "tmp" + arm[2].str();
    const bool first = m[4] == name, second = m[5] == name;
    const std::regex use("\\b" + name + "(?!\\d)");
    const std::string current = joined(lines, false);
    const auto uses = std::distance(std::sregex_iterator(current.begin(), current.end(), use), std::sregex_iterator());
    if (first == second || m[3] == name || uses != 2) continue;
    const int k = std::stoi(arm[2]);
    const std::string expression = "(" + arm[3].str() + ")";
    lines[i + 1] = first ? compose_select(m, expression, m[5]) : compose_select(m, m[4], expression);
    lines.erase(lines.begin() + std::ptrdiff_t(i));
    renumber(lines, k + 1, -1);
    count++;
  }
  return joined(lines, !text.empty() && text.back() == '\n');
}

const char *const texts[] = {"A", "N", "B"};

struct Part {
  Kernel kernel;
  std::vector<float> out;
  std::vector<float> first;
};

struct Unit {
  std::string name;
  int text;
  std::vector<Part> parts;
  uint64_t source_hash = 0, output_hash = 0;
  int rewrites = 0;
  size_t calls = 1;
  std::vector<double> samples;
  std::string label() const { return name + " on C, text " + texts[text]; }
};

// The source of output in each text, and how many arms each rewrite moved.
std::vector<std::string> sources_of(const TensorPtr &output, int rewrites[3]) {
  GenerateOptions g;
  g.backend = genType::C;
  const std::string narrowed = generate(output, g).source;
  const std::string main_text = arms_as_statements(narrowed, rewrites[0]);
  const std::string first_rule = arms_inside_every_select(main_text, rewrites[2]);
  return {main_text, narrowed, first_rule};
}

Part compile_part(const TensorPtr &output, const std::string &source) {
  GenerateOptions g;
  g.backend = genType::C;
  GeneratedKernel generated = generate(output, g);
  generated.source = source;
  return {Kernel::compile(std::move(generated)), std::vector<float>(numel(output->shape)), {}};
}

double run(Unit &u, size_t calls) {
  double ms = 0;
  for (Part &p : u.parts) {
    std::fill(p.out.begin(), p.out.end(), std::bit_cast<float>(host_poison));
    const auto start = std::chrono::steady_clock::now();
    for (size_t c = 0; c < calls; c++) p.kernel.run_into(p.out);
    ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  }
  return ms / double(calls);
}

void check_written(const Unit &u, const Part &p) {
  for (float v : p.out)
    if (std::bit_cast<uint32_t>(v) == host_poison)
      throw std::runtime_error(u.label() + ": an output element was never written");
}

void check_same(const Unit &u) {
  for (const Part &p : u.parts)
    if (std::memcmp(p.out.data(), p.first.data(), p.out.size() * sizeof(float)) != 0)
      throw std::runtime_error(u.label() + ": a timed batch's output differs from its first output");
}

std::vector<std::string> split(const std::string &list) {
  std::vector<std::string> names;
  std::stringstream in(list);
  for (std::string name; std::getline(in, name, ',');) names.push_back(name);
  return names;
}
} // namespace

int main(int argc, char **argv) try {
  int samples = 9;
  std::vector<std::string> only;
  bool reject = false;
  for (int i = 1; i < argc; i++) {
    const std::string option = argv[i];
    if (option == "--samples" && i + 1 < argc) samples = std::stoi(argv[++i]);
    else if (option == "--kernels" && i + 1 < argc) only = split(argv[++i]);
    else if (option == "--reject" && i + 1 < argc) {
      if (std::string(argv[++i]) != "C") throw std::invalid_argument("--reject takes C");
      reject = true;
    } else if (option == "--none") return 0;
    else throw std::invalid_argument("unknown option " + option);
  }
  set_cpu_threads(1);
  if (cpu_threads() != 1) throw std::runtime_error("could not limit the CPU kernels to one thread");
  manual_seed(161);
  if (reject) {
    only = {"sigmoid"};
    samples = 1;
  }

  const std::vector<Graph> graphs = kernels();
  for (const std::string &name : only)
    if (std::none_of(graphs.begin(), graphs.end(), [&](const Graph &g) { return g.name == name; }))
      throw std::invalid_argument("no kernel named " + name);
  std::vector<Unit> units;
  for (const Graph &g : graphs) {
    if (!only.empty() && std::find(only.begin(), only.end(), g.name) == only.end()) continue;
    std::vector<Unit> variants;
    for (int t = 0; t < 3; t++) variants.push_back({g.name, t, {}});
    for (int t = 0; t < 3; t++) variants[size_t(t)].source_hash = fnv1a(nullptr, 0);
    for (const TensorPtr &out : g.outputs) {
      int rewrites[3] = {0, 0, 0};
      const auto sources = sources_of(out, rewrites);
      for (int t = 0; t < 3; t++) {
        Unit &u = variants[size_t(t)];
        u.source_hash = fnv1a(sources[size_t(t)].data(), sources[size_t(t)].size(), u.source_hash);
        u.rewrites += rewrites[t];
        u.parts.push_back(compile_part(out, sources[size_t(t)]));
      }
    }
    if (reject) variants.resize(2);
    for (Unit &u : variants) units.push_back(std::move(u));
  }

  for (Unit &u : units) {
    run(u, 1);
    u.output_hash = fnv1a(nullptr, 0);
    for (Part &p : u.parts) {
      check_written(u, p);
      p.first = p.out;
      u.output_hash = fnv1a(p.out.data(), p.out.size() * sizeof(float), u.output_hash);
    }
  }
  if (reject) {
    Part wrong = compile_part(graphs.front().wrong, [&] {
      GenerateOptions g;
      g.backend = genType::C;
      return generate(graphs.front().wrong, g).source;
    }());
    wrong.first = std::move(units[1].parts[0].first);
    units[1].parts[0] = std::move(wrong);
    units.erase(units.begin());
  }

  std::vector<Unit *> timed;
  for (Unit &u : units) timed.push_back(&u);
  if (samples > 0)
    for (Unit *u : timed) {
      run(*u, 1);
      check_same(*u);
      const double per_call = run(*u, 3);
      check_same(*u);
      u->calls = std::clamp<size_t>(size_t(20.0 / std::max(per_call, 1e-4)), 1, 20000);
    }
  for (int i = 0; i < samples; i++)
    for (size_t turn = 0; turn < timed.size(); turn++) {
      Unit &u = *timed[(turn + size_t(i)) % timed.size()];
      u.samples.push_back(run(u, u.calls));
      check_same(u);
    }

  std::printf("kernel,text,rewrites,source_hash,output_hash,median_ms\n");
  for (const Unit &u : units) {
    std::printf("%s,%s,%d,%016llx,%016llx,", u.name.c_str(), texts[u.text], u.rewrites,
                (unsigned long long)u.source_hash, (unsigned long long)u.output_hash);
    if (u.samples.empty()) std::printf("\n");
    else std::printf("%.5f\n", median(u.samples));
  }
  return 0;
} catch (const std::exception &e) {
  std::fprintf(stderr, "where_select: %s\n", e.what());
  return 1;
}
