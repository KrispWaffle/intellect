#include "intellect.hpp"
#include "support/check.hpp"
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <algorithm>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <vector>
#if defined(__unix__) || defined(__APPLE__)
#include <csignal>
#include <sys/resource.h>
#endif

namespace fs = std::filesystem;
using nn::TensorPtr;

namespace {
CompileOptions options;
fs::path files;

void same_bits(std::span<const float> a, std::span<const float> b, const std::string &what) {
  check(a.size() == b.size(), what + ": size " + std::to_string(a.size()) + " versus " +
                                  std::to_string(b.size()));
  for (size_t i = 0; i < a.size(); ++i)
    check(std::bit_cast<std::uint32_t>(a[i]) == std::bit_cast<std::uint32_t>(b[i]),
          what + ": element " + std::to_string(i) + " differs");
}

void same_dicts(const nn::StateDict &a, const nn::StateDict &b, const std::string &what) {
  check(a.size() == b.size(), what + ": key count");
  for (const auto &[key, value] : a) {
    const auto found = b.find(key);
    check(found != b.end(), what + ": missing " + key);
    check(found->second->shape == value->shape, what + ": shape of " + key);
    same_bits(value->values(), found->second->values(), what + " " + key);
  }
}

TensorPtr scalar(float value) { return tensor(std::vector<int>{}, std::vector<float>{value}); }

fs::path raw_file(const std::string &name, const std::string &header,
                  const std::vector<float> &data, std::uint64_t length = UINT64_MAX) {
  if (length == UINT64_MAX) length = header.size();
  std::string bytes;
  for (int b = 0; b < 8; ++b) bytes += static_cast<char>(length >> (8 * b));
  bytes += header;
  for (float value : data) {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    for (int b = 0; b < 4; ++b) bytes += static_cast<char>(bits >> (8 * b));
  }
  const auto path = files / name;
  std::ofstream(path, std::ios::binary).write(bytes.data(), std::streamsize(bytes.size()));
  return path;
}

std::string info(const std::string &dtype, const std::string &shape, int begin, int end) {
  return "{\"dtype\":\"" + dtype + "\",\"shape\":" + shape + ",\"data_offsets\":[" +
         std::to_string(begin) + "," + std::to_string(end) + "]}";
}

void file_round_trip() {
  const float inf = std::numeric_limits<float>::infinity();
  const nn::StateDict dict{
      {"scalar", scalar(-0.0f)},
      {"empty", zeros({0, 3})},
      {"special", tensor({6}, {std::numeric_limits<float>::quiet_NaN(), -0.0f, inf, -inf,
                               std::numeric_limits<float>::denorm_min(), -1.5f})},
      {"matrix", tensor({2, 3}, {1, 2, 3, 4, 5, 6})},
      {"quote \"and\" unicode \xc3\xa9 \xe2\x82\xac \xf0\x9f\x98\x80", tensor({1}, {7})}};
  const auto path = files / "round_trip.safetensors";
  nn::save(dict, path);
  same_dicts(dict, nn::load(path), "file round trip");
  nn::save({}, path);
  check(nn::load(path).empty(), "an empty state dict round-trips");
}

void file_accepts_valid_layouts() {
  const std::string header = "{\"b\":" + info("F32", "[2]", 4, 12) +
                             ",\"__metadata__\":{\"format\":\"pt\"},\"a\":" + info("F32", "[]", 0, 4) +
                             ",\"z\":" + info("F32", "[0,2]", 4, 4) + "}    ";
  const auto loaded = nn::load(raw_file("valid.safetensors", header, {-2, 3, 4}));
  check(loaded.size() == 3 && !loaded.contains("__metadata__"), "metadata is not a tensor");
  same_bits(loaded.at("a")->values(), std::vector<float>{-2}, "rank-0 tensor");
  check(loaded.at("a")->shape.empty(), "rank-0 shape");
  same_bits(loaded.at("b")->values(), std::vector<float>{3, 4}, "tensor stored second");
  check(loaded.at("z")->shape == std::vector<int>{0, 2}, "zero-size tensor shape");
}

void file_rejections() {
  auto rejected = [](const fs::path &path, const std::string &what) {
    return rejects_exactly<std::invalid_argument>([&] { nn::load(path); }, what, "load: ");
  };
  const auto dtype = rejected(
      raw_file("f16.safetensors", "{\"half\":" + info("F16", "[2]", 0, 4) + "}", {0}),
      "a non-F32 dtype");
  check(dtype.find("half") != std::string::npos && dtype.find("F16") != std::string::npos &&
            dtype.find("float32") != std::string::npos,
        "the dtype error names the tensor and dtype and asks for float32: " + dtype);
  check(rejected(raw_file("truncated.safetensors", "{\"a\":" + info("F32", "[2]", 0, 8) + "}", {1}),
                 "truncated data").find("truncated") != std::string::npos,
        "the error says the file may be truncated");
  rejected(raw_file("overlap.safetensors",
                    "{\"a\":" + info("F32", "[2]", 0, 8) + ",\"b\":" + info("F32", "[2]", 4, 12) + "}",
                    {1, 2, 3}),
           "overlapping offsets");
  rejected(raw_file("hole.safetensors",
                    "{\"a\":" + info("F32", "[1]", 0, 4) + ",\"b\":" + info("F32", "[1]", 8, 12) + "}",
                    {1, 2, 3}),
           "a hole between tensors");
  rejected(raw_file("trailing.safetensors", "{\"a\":" + info("F32", "[1]", 0, 4) + "}", {1, 2}),
           "data no tensor covers");
  rejected(raw_file("reversed.safetensors", "{\"a\":" + info("F32", "[1]", 4, 0) + "}", {1}),
           "an end offset before its begin");
  rejected(raw_file("shape.safetensors", "{\"a\":" + info("F32", "[3]", 0, 8) + "}", {1, 2}),
           "offsets disagreeing with the shape");
  check(rejected(raw_file("duplicate.safetensors",
                          "{\"a\":" + info("F32", "[1]", 0, 4) + ",\"a\":" + info("F32", "[1]", 4, 8) + "}",
                          {1, 2}),
                 "a duplicate name").find("duplicate name 'a'") != std::string::npos,
        "the error names the duplicate");
  check(rejected(raw_file("duplicate_dtype.safetensors",
                          "{\"a\":{\"dtype\":\"F16\",\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}",
                          {1}),
                 "a duplicate name inside a tensor's info").find("duplicate name 'dtype'") != std::string::npos,
        "the error names the duplicate inside the info");
  check(rejected(raw_file("past_eof.safetensors", "{}", {}, 1000),
                 "a header length past the end of the file").find("header length") != std::string::npos,
        "the error names the header length");
  rejected(raw_file("not_json.safetensors", "{\"a\":", {}), "a malformed header");
  rejected(raw_file("array.safetensors", "[]", {}), "a header that is not an object");
  rejected(raw_file("fraction.safetensors", "{\"a\":" + info("F32", "[1.5]", 0, 4) + "}", {1}),
           "a fractional dimension");
  {
    std::ofstream(files / "short.safetensors", std::ios::binary) << "abc";
  }
  rejected(files / "short.safetensors", "a file shorter than the header length");
  rejects_exactly<std::runtime_error>([&] { nn::load(files / "missing.safetensors"); },
                                      "a missing file", "load: ");
  rejects_exactly<std::invalid_argument>(
      [&] { nn::save({{"x", tensor({1}, {1}) + tensor({1}, {2})}}, files / "expr.safetensors"); },
      "saving an expression", "save: ");
  rejects_exactly<std::invalid_argument>(
      [&] { nn::save({{"x", nullptr}}, files / "null.safetensors"); }, "saving a null tensor", "save: ");
  rejects_exactly<std::invalid_argument>(
      [&] { nn::save({{"__metadata__", scalar(1)}}, files / "reserved.safetensors"); },
      "saving the reserved metadata name", "save: ");
  const auto latin1 = rejects_exactly<std::invalid_argument>(
      [&] { nn::save({{"caf\xe9", scalar(1)}}, files / "latin1.safetensors"); }, "saving a lone \\xe9",
      "save: ");
  check(latin1.find("caf\\xe9") != std::string::npos, "the error names the key: " + latin1);
  for (const std::string name : {"\xc0\xaf", "\xed\xa0\x80", "\xf4\x90\x80\x80", "\xe2\x82", "\x80"})
    rejects_exactly<std::invalid_argument>([&] { nn::save({{name, scalar(1)}}, files / "utf8.safetensors"); },
                                           "saving a malformed UTF-8 name", "save: ");
  check(!fs::exists(files / "latin1.safetensors") && !fs::exists(files / "utf8.safetensors"),
        "a rejected name writes no file");
  rejects_exactly<std::runtime_error>(
      [&] { nn::save({}, files / "no-such-directory" / "x.safetensors"); },
      "saving into a missing directory", "save: ");
}

// Resident memory now and its peak since reset_peak(), in bytes, read from
// Linux's /proc/self/status; -1 elsewhere.
long long memory(const std::string &field) {
  std::ifstream status("/proc/self/status");
  for (std::string line; std::getline(status, line);)
    if (line.rfind(field + ":", 0) == 0)
      return 1024 * std::stoll(line.substr(field.size() + 1));
  return -1;
}

bool reset_peak() {
  std::ofstream clear("/proc/self/clear_refs");
  return clear << "5" && clear.flush() && memory("VmHWM") >= 0;
}

#if defined(__SANITIZE_ADDRESS__)
#define ADDRESS_SANITIZER 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define ADDRESS_SANITIZER 1
#endif
#endif

// Save writes each tensor from its own storage and load reads each into its
// new storage, so neither holds the file in memory.
void files_stream_their_data() {
#ifdef ADDRESS_SANITIZER
  std::cout << "file memory checks skipped (AddressSanitizer keeps freed memory resident)\n";
#else
  if (!reset_peak()) {
    std::cout << "file memory checks skipped (no Linux peak-memory reset)\n";
    return;
  }
  const int tensors = 32, floats = 1 << 20;
  const long long bytes = 4LL * tensors * floats;
  nn::StateDict dict;
  for (int i = 0; i < tensors; ++i) {
    dict["t" + std::to_string(i)] = zeros({floats});
    dict["t" + std::to_string(i)]->values()[i] = static_cast<float>(i);
  }
  const auto path = files / "large.safetensors";
  reset_peak();
  long long before = memory("VmRSS");
  nn::save(dict, path);
  const long long saving = memory("VmHWM") - before;
  check(saving < bytes / 4, "saving " + std::to_string(bytes >> 20) + " MiB raised peak memory by " +
                                std::to_string(saving >> 20) + " MiB");
  reset_peak();
  before = memory("VmRSS");
  const auto loaded = nn::load(path);
  const long long loading = memory("VmHWM") - before;
  check(loading < bytes + bytes / 4, "loading " + std::to_string(bytes >> 20) + " MiB raised peak memory by " +
                                         std::to_string(loading >> 20) + " MiB");
  check(loaded.size() == dict.size(), "a streamed file round trip keeps every tensor");
  for (const auto &[key, value] : dict)
    check(loaded.at(key)->shape == value->shape &&
              std::memcmp(loaded.at(key)->values().data(), value->values().data(), 4LL * floats) == 0,
          "a streamed file round trip keeps " + key);
#endif
}

// A save that fails while writing leaves the previous checkpoint and no
// temporary file. A file size limit makes the write fail part way through.
void failed_save_keeps_the_old_file() {
#if defined(__unix__) || defined(__APPLE__)
  struct FileSizeLimit {
    rlimit old{};
    void (*handler)(int);
    explicit FileSizeLimit(rlim_t bytes) : handler(std::signal(SIGXFSZ, SIG_IGN)) {
      getrlimit(RLIMIT_FSIZE, &old);
      rlimit limited = old;
      limited.rlim_cur = bytes;
      setrlimit(RLIMIT_FSIZE, &limited);
    }
    ~FileSizeLimit() {
      setrlimit(RLIMIT_FSIZE, &old);
      std::signal(SIGXFSZ, handler);
    }
  };
  const auto dir = files / "atomic";
  fs::create_directories(dir);
  const auto path = dir / "model.safetensors";
  const nn::StateDict previous{{"a", tensor({2}, {1, 2})}};
  nn::save(previous, path);
  {
    FileSizeLimit limit(4096);
    rejects_exactly<std::runtime_error>([&] { nn::save({{"big", zeros({1 << 16})}}, path); },
                                        "a save past the file size limit", "save: ");
  }
  same_dicts(previous, nn::load(path), "a failed save keeps the previous checkpoint");
  check(std::distance(fs::directory_iterator(dir), fs::directory_iterator{}) == 1,
        "a failed save leaves no temporary file");
  nn::save({{"b", scalar(3)}}, path);
  check(nn::load(path).contains("b") && std::distance(fs::directory_iterator(dir), fs::directory_iterator{}) == 1,
        "a save replaces the previous checkpoint");
#else
  std::cout << "failed-save check skipped (no file size limit)\n";
#endif
}

std::vector<std::string> names(const std::vector<std::pair<std::string, TensorPtr>> &named) {
  std::vector<std::string> result;
  for (const auto &entry : named) result.push_back(entry.first);
  return result;
}

std::vector<std::string> keys(const nn::StateDict &dict) {
  std::vector<std::string> result;
  for (const auto &entry : dict) result.push_back(entry.first);
  return result;
}

nn::StateDict snapshot(const nn::StateDict &dict) {
  nn::StateDict copy;
  for (const auto &[key, value] : dict)
    copy[key] = tensor(value->shape, std::vector<float>(value->values().begin(), value->values().end()));
  return copy;
}

struct Block : nn::Module {
  TensorPtr scale = register_parameter("scale", tensor({2}, {1, 2}));
  std::shared_ptr<nn::Linear> first = register_module("first", std::make_shared<nn::Linear>(2, 3));
  TensorPtr shift = register_parameter("shift", zeros({3}));
  std::shared_ptr<nn::Linear> second = register_module("second", std::make_shared<nn::Linear>(3, 1, false));
};

struct Outer : nn::Module {
  std::shared_ptr<Block> block = register_module("block", std::make_shared<Block>());
  TensorPtr gain = register_parameter("gain", scalar(1));
};

struct Tied : nn::Module {
  std::shared_ptr<nn::Linear> encoder = register_module("encoder", std::make_shared<nn::Linear>(3, 3));
  std::shared_ptr<nn::Linear> decoder = register_module("decoder", std::make_shared<nn::Linear>(3, 3));
  TensorPtr tied = register_parameter("tied", encoder->weight);
};

struct Open : nn::Module {
  using Module::register_module;
  using Module::register_parameter;
};

std::unique_ptr<nn::Sequential> classifier(std::uint64_t seed) {
  nn::manual_seed(seed);
  return std::unique_ptr<nn::Sequential>(new nn::Sequential{
      std::make_shared<nn::Linear>(4, 8), relu, std::make_shared<nn::Linear>(8, 3)});
}

constexpr int rows = 6;

std::pair<std::vector<float>, std::vector<float>> batch(int step) {
  std::vector<float> x(rows * 4), y(rows);
  std::uint32_t state = 2654435761u * static_cast<std::uint32_t>(step + 1);
  auto next = [&] {
    state = state * 1664525u + 1013904223u;
    return static_cast<float>(state >> 8) * 0x1p-24f;
  };
  for (float &value : x) value = 4 * next() - 2;
  for (float &label : y) label = static_cast<float>(static_cast<int>(3 * next()));
  return {x, y};
}

void key_names_and_order() {
  nn::manual_seed(1);
  Block block;
  const std::vector<std::string> block_names{"scale", "shift", "first.weight", "first.bias",
                                             "second.weight"};
  check(names(block.named_parameters()) == block_names, "own parameters precede children's, in registration order");
  check(block.parameters() == std::vector<TensorPtr>{block.scale, block.shift, block.first->weight,
                                                     block.first->bias, block.second->weight},
        "parameters() follows named_parameters()");
  check(block.second->bias == nullptr && block.second->weight->shape == std::vector<int>{1, 3},
        "Linear without bias has weight [out, in] and no bias");
  Outer outer;
  check(names(outer.named_parameters()) ==
            std::vector<std::string>{"gain", "block.scale", "block.shift", "block.first.weight",
                                     "block.first.bias", "block.second.weight"},
        "nested names are prefixed and own parameters still come first");
  check(keys(outer.state_dict()) ==
            std::vector<std::string>{"block.first.bias", "block.first.weight", "block.scale",
                                     "block.second.weight", "block.shift", "gain"},
        "state_dict holds every nested name");
  check(outer.state_dict().at("block.scale") == outer.block->scale, "state_dict holds the live tensors");

  Tied tied;
  check(names(tied.named_parameters()) ==
            std::vector<std::string>{"tied", "encoder.bias", "decoder.weight", "decoder.bias"},
        "a tied tensor is listed once, under its first name");
  check(keys(tied.state_dict()) ==
            std::vector<std::string>{"decoder.bias", "decoder.weight", "encoder.bias", "encoder.weight", "tied"},
        "state_dict keeps every tied name");

  const auto net = classifier(1);
  const auto dict = net->state_dict();
  check(keys(dict) == std::vector<std::string>{"0.bias", "0.weight", "2.bias", "2.weight"},
        "Sequential{Linear, relu, Linear} has PyTorch's keys");
  check(dict.at("0.weight")->shape == std::vector<int>{8, 4} && dict.at("2.bias")->shape == std::vector<int>{3},
        "Sequential layer shapes");
  check(names(net->named_parameters()) == std::vector<std::string>{"0.weight", "0.bias", "2.weight", "2.bias"},
        "Sequential parameter order");
  const auto shared = std::make_shared<nn::Linear>(2, 2);
  nn::Sequential twice{shared, relu, shared};
  check(names(twice.named_parameters()) == std::vector<std::string>{"0.weight", "0.bias"} &&
            keys(twice.state_dict()) == std::vector<std::string>{"0.bias", "0.weight", "2.bias", "2.weight"},
        "a shared layer is listed once but saved under both indices");
  nn::Sequential functions{std::make_shared<nn::Linear>(2, 2), tanh, nn::silu, nn::sigmoid,
                           std::make_shared<nn::Sequential>(std::initializer_list<nn::Sequential::Layer>{
                               std::make_shared<nn::Linear>(2, 1)})};
  check(keys(functions.state_dict()) == std::vector<std::string>{"0.bias", "0.weight", "4.0.bias", "4.0.weight"},
        "functions take an index and nested Sequentials prefix theirs");

  Open open;
  open.register_parameter("p", scalar(1));
  open.register_module("child", std::make_shared<nn::Linear>(1, 1));
  for (const std::string name : {"", "a.b", "p", "child"})
    rejects_exactly<std::invalid_argument>([&] { open.register_parameter(name, scalar(1)); },
                                           "parameter name '" + name + "'", "Module:");
  rejects_exactly<std::invalid_argument>(
      [&] { open.register_module("p", std::make_shared<nn::Linear>(1, 1)); }, "child named like a parameter", "Module:");
  rejects_exactly<std::invalid_argument>([&] { open.register_parameter("sum", sum(scalar(1))); },
                                         "an expression parameter", "Module:");
  rejects_exactly<std::invalid_argument>(
      [&] { open.register_module("null", std::shared_ptr<nn::Linear>()); }, "a null child", "Module:");
  rejects_exactly<std::invalid_argument>(
      [&] { nn::Sequential{std::shared_ptr<nn::Linear>()}; }, "a null Sequential layer", "Sequential:");
  check(names(open.named_parameters()) == std::vector<std::string>{"p", "child.weight", "child.bias"},
        "rejected registrations add nothing");
}

void sequential_callables() {
  auto first = std::make_shared<nn::Linear>(2, 2), last = std::make_shared<nn::Linear>(2, 1);
  first->load_state_dict({{"weight", tensor({2, 2}, {1, 0, 0, -1})}, {"bias", tensor({2}, {0, 0})}});
  last->load_state_dict({{"weight", tensor({1, 2}, {1, 1})}, {"bias", tensor({1}, {0})}});
  const float scale = 3;
  const std::function<TensorPtr(const TensorPtr &)> halve = [](const TensorPtr &x) { return x / tensor(2.0f); };
  nn::Sequential model{first, [](const TensorPtr &x) { return nn::leaky_relu(x, 0.25f); },
                       [scale](const TensorPtr &x) { return x * tensor(scale); }, halve, last};
  check(keys(model.state_dict()) == std::vector<std::string>{"0.bias", "0.weight", "4.bias", "4.weight"} &&
            model.parameters().size() == 4,
        "lambdas and std::functions take an index and register nothing");
  // [2, 3] -> [2, -3] -> [2, -0.75] -> [6, -2.25] -> [3, -1.125] -> 1.875
  same_bits(Kernel::compile(model.forward(tensor({1, 2}, {2, 3})), options).run(), std::vector<float>{1.875f},
            "Sequential applies each callable in order");
  rejects_exactly<std::invalid_argument>(
      [] { nn::Sequential{std::function<TensorPtr(const TensorPtr &)>()}; }, "an empty std::function layer",
      "Sequential:");
  rejects_exactly<std::invalid_argument>(
      [] { nn::Sequential{static_cast<TensorPtr (*)(const TensorPtr &)>(nullptr)}; }, "a null function layer",
      "Sequential:");
}

void linear_values() {
  nn::manual_seed(3);
  nn::Linear layer(4, 2);
  const float bound = 0.5f;
  for (const auto &tensor : {layer.weight, layer.bias})
    for (float value : tensor->values())
      check(-bound <= value && value <= bound, "Linear(4, 2) draws within 1/sqrt(4)");
  nn::manual_seed(3);
  nn::Linear again(4, 2);
  same_bits(again.weight->values(), layer.weight->values(), "manual_seed repeats Linear's weight");
  nn::Linear empty(0, 3);
  check(empty.weight->shape == std::vector<int>{3, 0}, "in_features 0 gives an empty weight");
  same_bits(empty.bias->values(), std::vector<float>{0, 0, 0}, "in_features 0 gives a +0 bias");
  rejects_exactly<std::invalid_argument>([] { nn::Linear(-1, 2); }, "negative in_features");

  layer.load_state_dict({{"weight", tensor({2, 4}, {1, 2, 3, 4, -1, 0, 0.5f, 2})},
                         {"bias", tensor({2}, {0.25f, -3})}});
  auto x = tensor({2, 4}, {1, 0, -1, 2, 0.5f, 0.5f, 0.5f, 0.5f});
  same_bits(Kernel::compile(layer.forward(x), options).run(),
            std::vector<float>{6.25f, -0.5f, 5.25f, -2.25f}, "Linear computes x @ weight^T + bias");
  same_bits(Kernel::compile(layer.forward(tensor({4}, {1, 1, 1, 1})), options).run(),
            std::vector<float>{10.25f, -1.5f}, "Linear maps a vector");
  nn::Linear plain(2, 1, false);
  plain.load_state_dict({{"weight", tensor({1, 2}, {2, -1})}});
  same_bits(Kernel::compile(plain.forward(tensor({1, 2}, {3, 4})), options).run(),
            std::vector<float>{2}, "Linear without bias");
}

std::vector<float> run(const TensorPtr &e) { return Kernel::compile(e, options).run(); }

void normal_values() {
  nn::manual_seed(5);
  const auto first = nn::normal({3, 4});
  nn::manual_seed(5);
  same_bits(nn::normal({3, 4})->values(), first->values(), "manual_seed repeats normal");
  check(first->op == Op::ARRAY && first->shape == std::vector<int>{3, 4}, "normal makes an ARRAY of its shape");

  // A correct generator lands outside these 6-sigma bounds with probability
  // about 2e-9 each: the mean has sd std/sqrt(n), the sample std about
  // std/sqrt(2n), and the fraction within one std, p = 0.6827, sqrt(p(1-p)/n).
  constexpr int n = 200000;
  const float mean = 2.0f, std = 0.5f;
  const auto drawn = nn::normal({n}, mean, std);
  const auto sample = drawn->values();
  double total = 0, squares = 0;
  int within = 0, finite = 0;
  for (float v : sample) {
    finite += std::isfinite(v);
    total += v;
    within += std::abs(v - mean) < std;
  }
  check(finite == n, "normal draws finite values");
  const double sample_mean = total / n;
  for (float v : sample) squares += (v - sample_mean) * (v - sample_mean);
  const double sample_std = std::sqrt(squares / n), p = 0.682689492137;
  check(std::abs(sample_mean - mean) < 6 * std / std::sqrt(double(n)), "normal's sample mean");
  check(std::abs(sample_std - std) < 6 * std / std::sqrt(2.0 * n), "normal's sample std");
  check(std::abs(double(within) / n - p) < 6 * std::sqrt(p * (1 - p) / n), "normal's fraction within one std");

  same_bits(nn::normal({3}, -1.5f, 0.0f)->values(), std::vector<float>{-1.5f, -1.5f, -1.5f},
            "std 0 gives the mean");
  for (float bad : {-1.0f, std::numeric_limits<float>::quiet_NaN()})
    rejects_exactly<std::invalid_argument>([&] { nn::normal({2}, 0.0f, bad); }, "a negative or NaN std",
                                           "normal:");
}

void embedding_values() {
  nn::manual_seed(7);
  nn::Embedding table(1000, 16);
  check(keys(table.state_dict()) == std::vector<std::string>{"weight"} &&
            table.weight->shape == std::vector<int>{1000, 16},
        "Embedding has weight [num_embeddings, embedding_dim]");
  double total = 0, squares = 0;
  for (float v : table.weight->values()) total += v, squares += double(v) * v;
  const double n = 16000;
  check(std::abs(total / n) < 6 / std::sqrt(n) && std::abs(squares / n - 1) < 6 * std::sqrt(2 / n),
        "Embedding starts N(0, 1)");
  nn::manual_seed(7);
  same_bits(nn::Embedding(1000, 16).weight->values(), table.weight->values(), "manual_seed repeats Embedding");

  nn::Embedding small(3, 2);
  small.load_state_dict({{"weight", tensor({3, 2}, {1, 2, 3, 4, -0.0f, 6})}});
  const auto ids = tensor({2, 2}, {2, 0, 2, -0.0f});
  const auto rows = small.forward(ids);
  check(rows->shape == std::vector<int>{2, 2, 2}, "Embedding output is ids + [embedding_dim]");
  same_bits(run(rows), std::vector<float>{-0.0f, 6, 1, 2, -0.0f, 6, 1, 2}, "Embedding gathers rows by id");
  same_bits(run(small.forward(tensor(1.0f))), std::vector<float>{3, 4}, "a scalar id gives one row");
  const auto upstream = tensor({2, 2, 2}, {1, 2, 3, 4, 5, 6, 7, 8});
  same_bits(run(gradients(sum(rows * upstream), {small.weight})[0]), std::vector<float>{10, 12, 0, 0, 6, 8},
            "Embedding's weight gradient sums repeated ids");
  for (const float bad : run(small.forward(tensor({2}, {3, 0.5f}))))
    check(std::isnan(bad), "an id outside the table gives a NaN row");
  rejects_exactly<std::invalid_argument>([] { nn::Embedding(-1, 2); }, "negative num_embeddings");
}

void layer_norm_values() {
  check(keys(nn::LayerNorm(4).state_dict()) == std::vector<std::string>{"bias", "weight"} &&
            keys(nn::LayerNorm(4, 1e-5f, true, false).state_dict()) == std::vector<std::string>{"weight"} &&
            nn::LayerNorm(4, 1e-5f, false).state_dict().empty() &&
            nn::LayerNorm(4, 1e-5f, false, true).bias == nullptr,
        "LayerNorm's keys follow elementwise_affine and bias");
  nn::LayerNorm grid({2, 3});
  check(grid.normalized_shape == std::vector<int>{2, 3} && grid.eps == 1e-5f, "LayerNorm keeps its arguments");
  same_bits(grid.weight->values(), std::vector<float>(6, 1.0f), "LayerNorm's weight starts at ones");
  same_bits(grid.bias->values(), std::vector<float>(6, 0.0f), "LayerNorm's bias starts at +0");

  nn::LayerNorm exact(2, 0.0f);
  exact.load_state_dict({{"weight", tensor({2}, {2, 3})}, {"bias", tensor({2}, {0.5f, -1})}});
  same_bits(run(exact.forward(tensor({2, 2}, {1, 3, -4, -2}))), std::vector<float>{-1.5f, 2, -1.5f, 2},
            "LayerNorm divides by the biased standard deviation, then scales and shifts");
  same_bits(run(nn::LayerNorm(std::vector<int>{2, 2}, 0.0f, false).forward(
                tensor({2, 2, 2}, {1, 3, 1, 3, 5, 5, 7, 7}))),
            std::vector<float>{-1, 1, -1, 1, -1, -1, 1, 1}, "LayerNorm over two axes");

  nn::LayerNorm seven(7);
  const std::vector<float> bias{0.5f, -0.25f, 1, 0.75f, 2, 3, -4};
  seven.load_state_dict({{"weight", tensor({7}, std::vector<float>(7, 3))}, {"bias", tensor({7}, bias)}});
  same_bits(run(seven.forward(tensor({1, 7}, std::vector<float>(7, 0.1f)))), bias,
            "a constant row gives the bias");
  same_bits(run(seven.forward(tensor({1, 7}, std::vector<float>(7, 1e4f + 0.3f)))), bias,
            "a large constant row gives the bias");
  same_bits(run(nn::LayerNorm(1).forward(tensor({2, 1}, {3, -7}))), std::vector<float>{0, 0},
            "a single normalized element gives the bias");
  nn::LayerNorm four(4);
  four.load_state_dict({{"weight", tensor({4}, {2, 2, 2, 2})}, {"bias", tensor({4}, {1, -1, 0.5f, 3})}});
  same_bits(run(four.forward(tensor({4}, {1e20f, -1e20f, 0, 0}))), std::vector<float>{1, -1, 0.5f, 3},
            "a row whose float32 variance overflows gives the bias");
  same_bits(run(four.forward(tensor({4}, {3e38f, -1e38f, 0, 0}))), std::vector<float>{1, -1, 0.5f, 3},
            "a row whose range exceeds FLT_MAX gives the bias");
  check(run(nn::LayerNorm(4).forward(zeros({0, 4}))).empty() &&
            run(nn::LayerNorm(0).forward(zeros({2, 0}))).empty(),
        "LayerNorm of an empty batch or an empty row is empty");

  rejects_exactly<std::invalid_argument>([] { nn::LayerNorm(4).forward(zeros({2, 5})); },
                                         "an input that does not end in normalized_shape", "layer_norm:");
  rejects_exactly<std::invalid_argument>([] { nn::LayerNorm(std::vector<int>{}).forward(zeros({2})); },
                                         "an empty normalized_shape", "layer_norm:");
  rejects_exactly<std::invalid_argument>([] { nn::layer_norm(zeros({2, 4}), {4}, nullptr, zeros({3})); },
                                         "a bias of the wrong shape", "layer_norm:");
}

void rms_norm_values() {
  check(keys(nn::RMSNorm(4).state_dict()) == std::vector<std::string>{"weight"} &&
            nn::RMSNorm(4, std::nullopt, false).state_dict().empty(),
        "RMSNorm's keys follow elementwise_affine");
  nn::RMSNorm grid({2, 3});
  check(grid.normalized_shape == std::vector<int>{2, 3} && !grid.eps, "RMSNorm keeps its arguments");
  same_bits(grid.weight->values(), std::vector<float>(6, 1.0f), "RMSNorm's weight starts at ones");

  nn::RMSNorm exact(4, 0.0f);
  exact.load_state_dict({{"weight", tensor({4}, {2, 3, -1, 0.5f})}});
  same_bits(run(exact.forward(tensor({4}, {1, -1, -1, 1}))), std::vector<float>{2, -3, 1, 0.5f},
            "RMSNorm divides by the root mean square, then scales");
  same_bits(run(nn::RMSNorm(4).forward(zeros({1, 4}))), std::vector<float>(4, 0.0f), "a zero row stays zero");
  same_bits(run(exact.forward(tensor({4}, {1e20f, -1e20f, 1, 0}))), std::vector<float>{0, -0.0f, -0.0f, 0},
            "a row whose float32 mean square overflows gives zeros");
  const auto x = tensor({1, 4}, {1e-4f, -3e-4f, 2e-4f, 0});
  same_bits(run(nn::RMSNorm(4).forward(x)), run(nn::rms_norm(x, {4}, nullptr, FLT_EPSILON)),
            "RMSNorm's default eps is float32's epsilon");
  check(run(nn::RMSNorm(4).forward(x)) != run(nn::rms_norm(x, {4}, nullptr, 1e-6f)), "eps changes small rows");
  same_bits(run(nn::RMSNorm(4, 1e-6f).forward(x)), run(nn::rms_norm(x, {4}, nullptr, 1e-6f)),
            "RMSNorm passes its eps");
  rejects_exactly<std::invalid_argument>([] { nn::RMSNorm(4).forward(zeros({4, 2})); },
                                         "an input that does not end in normalized_shape", "rms_norm:");
}

void module_round_trip() {
  const auto source = classifier(11), target = classifier(12);
  const float inf = std::numeric_limits<float>::infinity();
  source->state_dict().at("2.bias")->values()[0] = -0.0f;
  source->state_dict().at("2.bias")->values()[1] = std::numeric_limits<float>::quiet_NaN();
  source->state_dict().at("2.bias")->values()[2] = -inf;
  const auto path = files / "classifier.safetensors";
  nn::save(source->state_dict(), path);
  const auto before = target->parameters();
  const auto keys_back = target->load_state_dict(nn::load(path));
  check(keys_back.missing_keys.empty() && keys_back.unexpected_keys.empty(), "strict load reports nothing");
  check(target->parameters() == before, "loading keeps the parameter tensors");
  same_dicts(source->state_dict(), target->state_dict(), "model file round trip");
}

void load_is_in_place() {
  const auto model = classifier(21), reference = classifier(22);
  auto x = zeros({rows, 4}), y = zeros({rows});
  const auto [inputs, labels] = batch(0);
  std::copy(inputs.begin(), inputs.end(), x->values().begin());
  std::copy(labels.begin(), labels.end(), y->values().begin());
  nn::SGD optim(model->parameters(), 0.1f);
  auto step = optim.compile(nn::sparse_categorical_crossentropy(model->forward(x), y), options);
  const float expected = Kernel::compile(
      nn::sparse_categorical_crossentropy(reference->forward(x), y), options).run().at(0);
  model->load_state_dict(reference->state_dict());
  same_bits(std::vector<float>{step()}, std::vector<float>{expected},
            "a step compiled before the load trains the loaded values");
}

void strict_and_atomic_loads() {
  const auto model = classifier(31), other = classifier(32);
  const auto original = snapshot(model->state_dict());
  auto with = [&](const std::string &drop, const std::string &extra, const std::string &reshape) {
    nn::StateDict dict = snapshot(other->state_dict());
    if (!drop.empty()) dict.erase(drop);
    if (!extra.empty()) dict[extra] = scalar(1);
    if (!reshape.empty()) dict[reshape] = zeros({5});
    return dict;
  };
  auto unchanged = [&](const std::string &what) { same_dicts(original, model->state_dict(), what); };
  rejects_exactly<std::invalid_argument>([&] { model->load_state_dict(with("2.bias", "", "")); },
                                         "strict load with a missing key", "Module::load_state_dict:");
  unchanged("a missing key leaves every parameter unchanged");
  rejects_exactly<std::invalid_argument>([&] { model->load_state_dict(with("", "3.weight", "")); },
                                         "strict load with an unexpected key", "Module::load_state_dict:");
  unchanged("an unexpected key leaves every parameter unchanged");
  for (bool strict : {true, false}) {
    rejects_exactly<std::invalid_argument>([&] { model->load_state_dict(with("", "", "2.bias"), strict); },
                                           "a shape mismatch", "Module::load_state_dict:");
    unchanged("a shape mismatch leaves every parameter unchanged");
  }
  auto expression = with("", "", "");
  expression["2.bias"] = expression["2.bias"] + scalar(0);
  rejects_exactly<std::invalid_argument>([&] { model->load_state_dict(expression); },
                                         "an expression value", "Module::load_state_dict:");
  unchanged("an expression value leaves every parameter unchanged");

  const auto result = model->load_state_dict(with("0.bias", "extra", ""), false);
  check(result.missing_keys == std::vector<std::string>{"0.bias"} &&
            result.unexpected_keys == std::vector<std::string>{"extra"},
        "non-strict load returns the missing and unexpected keys");
  same_bits(model->state_dict().at("0.bias")->values(), original.at("0.bias")->values(),
            "a missing key keeps its value");
  for (const std::string key : {"0.weight", "2.weight", "2.bias"})
    same_bits(model->state_dict().at(key)->values(), other->state_dict().at(key)->values(),
              "non-strict load copies " + key);
}

// b's dict holds a's own layers in the other order, so each source is the
// other target and the load must swap them.
void load_swaps_shared_storage() {
  nn::manual_seed(91);
  auto l1 = std::make_shared<nn::Linear>(3, 3), l2 = std::make_shared<nn::Linear>(3, 3);
  nn::Sequential a{l1, relu, l2}, b{l2, relu, l1};
  const auto first = snapshot(l1->state_dict()), second = snapshot(l2->state_dict());
  a.load_state_dict(b.state_dict());
  same_dicts(l1->state_dict(), second, "the first layer takes the second's values");
  same_dicts(l2->state_dict(), first, "the second layer takes the first's values");
}

struct Config {
  std::string name, optimizer;
  float lr, momentum = 0, weight_decay = 0;
  bool nesterov = false;
  float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
};

const std::vector<Config> &configs() {
  static const std::vector<Config> all{
      {"sgd_momentum", "sgd", 0.1f, 0.9f, 0.01f},
      {"sgd_nesterov", "sgd", 0.1f, 0.9f, 0.0f, true},
      {"adam", "adam", 0.01f},
      {"adamw", "adamw", 0.01f, 0.0f, 0.1f},
  };
  return all;
}

std::unique_ptr<nn::Optimizer> make(const Config &c, std::vector<TensorPtr> parameters) {
  if (c.optimizer == "sgd")
    return std::make_unique<nn::SGD>(std::move(parameters), c.lr, c.momentum, c.weight_decay, c.nesterov);
  if (c.optimizer == "adam")
    return std::make_unique<nn::Adam>(std::move(parameters), c.lr, c.b1, c.b2, c.eps);
  return std::make_unique<nn::AdamW>(std::move(parameters), c.lr, c.b1, c.b2, c.eps, c.weight_decay);
}

struct Session {
  std::unique_ptr<nn::Sequential> model;
  std::unique_ptr<nn::Optimizer> optim;
  TensorPtr x = zeros({rows, 4}), y = zeros({rows});
  TensorPtr loss;

  Session(const Config &c, std::uint64_t seed)
      : model(classifier(seed)), optim(make(c, model->parameters())),
        loss(nn::sparse_categorical_crossentropy(model->forward(x), y)) {}

  void feed(int step, const nn::StateDict *batches = nullptr) const {
    std::vector<float> inputs, labels;
    if (batches) {
      const auto all_x = batches->at("x")->values(), all_y = batches->at("y")->values();
      inputs.assign(all_x.begin() + step * rows * 4, all_x.begin() + (step + 1) * rows * 4);
      labels.assign(all_y.begin() + step * rows, all_y.begin() + (step + 1) * rows);
    } else {
      std::tie(inputs, labels) = batch(step);
    }
    std::copy(inputs.begin(), inputs.end(), x->values().begin());
    std::copy(labels.begin(), labels.end(), y->values().begin());
  }
  template <class Step>
  std::vector<float> train(Step &step, int first, int last, const nn::StateDict *batches = nullptr) const {
    std::vector<float> losses;
    for (int i = first; i < last; ++i) {
      feed(i, batches);
      losses.push_back(step());
    }
    return losses;
  }
  void save(const fs::path &prefix) const {
    nn::save(model->state_dict(), prefix.string() + ".model.safetensors");
    nn::save(optim->state_dict(), prefix.string() + ".optim.safetensors");
  }
  void load(const fs::path &model_file, const fs::path &optim_file) const {
    model->load_state_dict(nn::load(model_file));
    optim->load_state_dict(nn::load(optim_file));
  }
  void load(const fs::path &prefix) const {
    load(prefix.string() + ".model.safetensors", prefix.string() + ".optim.safetensors");
  }
};

void same_state(const Session &a, const Session &b, const std::string &what) {
  same_dicts(a.model->state_dict(), b.model->state_dict(), what + ": model");
  same_dicts(a.optim->state_dict(), b.optim->state_dict(), what + ": optimizer");
}

std::vector<float> joined(std::vector<float> a, const std::vector<float> &b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}

constexpr int before_save = 3, after_save = 3;

void resume_host_exactly() {
  for (const auto &c : configs()) {
    Session whole(c, 41);
    auto whole_step = whole.optim->compile(whole.loss, options);
    const auto expected = whole.train(whole_step, 0, before_save + after_save);

    Session first(c, 41);
    auto first_step = first.optim->compile(first.loss, options);
    const auto losses = first.train(first_step, 0, before_save);
    first.save(files / (c.name + ".host"));
    Session resumed(c, 42);
    auto resumed_step = resumed.optim->compile(resumed.loss, options);
    resumed.load(files / (c.name + ".host"));
    const auto rest = resumed.train(resumed_step, before_save, before_save + after_save);
    same_bits(joined(losses, rest), expected, c.name + " host losses across a checkpoint");
    same_state(resumed, whole, c.name + " host state across a checkpoint");
  }
}

void resume_resident_exactly() {
  for (const auto &c : configs()) {
    Session whole(c, 51);
    std::vector<float> expected;
    {
      auto step = nn::compile_resident(*whole.optim, whole.loss, options);
      expected = whole.train(step, 0, before_save + after_save);
      step.download_state();
    }
    Session first(c, 51);
    std::vector<float> losses;
    {
      auto step = nn::compile_resident(*first.optim, first.loss, options);
      losses = first.train(step, 0, before_save);
      rejects_exactly<std::logic_error>([&] { first.optim->state_dict(); },
                                        c.name + " saving resident state before download_state()", "Optimizer:");
      step.download_state();
      first.save(files / (c.name + ".resident"));
    }
    Session resumed(c, 52);
    resumed.load(files / (c.name + ".resident"));
    std::vector<float> rest;
    {
      auto step = nn::compile_resident(*resumed.optim, resumed.loss, options);
      rest = resumed.train(step, before_save, before_save + after_save);
      step.download_state();
    }
    same_bits(joined(losses, rest), expected, c.name + " resident losses across a checkpoint");
    same_state(resumed, whole, c.name + " resident state across a checkpoint");
  }
}

nn::StateDict edited(const nn::StateDict &dict, const std::function<void(nn::StateDict &)> &change) {
  auto copy = snapshot(dict);
  change(copy);
  return copy;
}

void resident_session_rejects_optimizer_loads() {
  for (const auto &c : configs()) {
    Session s(c, 53);
    const auto dict = edited(s.optim->state_dict(), [](auto &d) { d["param_groups.0.lr"] = scalar(0.5f); });
    {
      auto step = nn::compile_resident(*s.optim, s.loss, options);
      s.train(step, 0, 2);
      step.download_state();
      const auto model = snapshot(s.model->state_dict());
      const auto optim = s.optim->state_dict();
      rejects_exactly<std::logic_error>([&] { s.optim->load_state_dict(dict); },
                                        c.name + " loading into a live session", "Optimizer:");
      same_dicts(model, s.model->state_dict(), c.name + " a rejected load leaves the parameters");
      same_dicts(optim, s.optim->state_dict(), c.name + " a rejected load leaves lr, step and every array");
    }
    s.optim->load_state_dict(dict);
    same_bits(s.optim->state_dict().at("param_groups.0.lr")->values(), std::vector<float>{0.5f},
              c.name + " loading after the session ends");
  }
}

std::vector<std::string> sorted(std::vector<std::string> names) {
  std::sort(names.begin(), names.end());
  return names;
}

void optimizer_dict_format() {
  Session adam(configs()[2], 61);
  auto step = adam.optim->compile(adam.loss, options);
  const auto fresh = adam.optim->state_dict();
  std::vector<std::string> expected{"param_groups.0.params", "param_groups.0.lr", "param_groups.0.betas",
                                    "param_groups.0.eps", "param_groups.0.weight_decay"};
  for (int i = 0; i < 4; ++i)
    for (const std::string name : {"step", "exp_avg", "exp_avg_sq"})
      expected.push_back("state." + std::to_string(i) + "." + name);
  check(keys(fresh) == sorted(expected), "Adam's flattened torch.optim keys");
  same_bits(fresh.at("param_groups.0.params")->values(), std::vector<float>{0, 1, 2, 3},
            "params lists the parameter indices");
  for (int i = 0; i < 4; ++i) {
    const auto prefix = "state." + std::to_string(i) + ".";
    same_bits(fresh.at(prefix + "step")->values(), std::vector<float>{0}, "step 0 before the first update");
    check(fresh.at(prefix + "step")->shape.empty(), "the step is rank 0");
    for (const std::string name : {"exp_avg", "exp_avg_sq"})
      same_bits(fresh.at(prefix + name)->values(), std::vector<float>(fresh.at(prefix + name)->values().size(), 0.0f),
                "zero moments before the first update");
  }
  same_bits(fresh.at("param_groups.0.betas")->values(), std::vector<float>{0.9f, 0.999f}, "betas");
  same_bits(fresh.at("param_groups.0.eps")->values(), std::vector<float>{1e-8f}, "eps");
  same_bits(fresh.at("param_groups.0.lr")->values(), std::vector<float>{0.01f}, "lr");
  same_bits(fresh.at("param_groups.0.weight_decay")->values(), std::vector<float>{0}, "Adam's weight decay");
  adam.train(step, 0, 1);
  const auto saved = adam.optim->state_dict(), at_save = snapshot(saved);
  same_bits(saved.at("state.3.step")->values(), std::vector<float>{1}, "the step count after one update");
  adam.train(step, 1, 2);
  same_dicts(at_save, saved, "a saved dict holds copies that later updates leave alone");

  Session adamw(configs()[3], 62);
  same_bits(adamw.optim->state_dict().at("param_groups.0.weight_decay")->values(), std::vector<float>{0.1f},
            "AdamW's weight decay");
  Session nesterov(configs()[1], 63);
  const auto sgd = nesterov.optim->state_dict();
  expected = {"param_groups.0.params", "param_groups.0.lr", "param_groups.0.momentum", "param_groups.0.dampening",
              "param_groups.0.weight_decay", "param_groups.0.nesterov"};
  const auto groups = expected;
  for (int i = 0; i < 4; ++i)
    expected.push_back("state." + std::to_string(i) + ".momentum_buffer");
  check(keys(sgd) == sorted(expected), "SGD's flattened torch.optim keys");
  same_bits(sgd.at("param_groups.0.nesterov")->values(), std::vector<float>{1}, "nesterov is 1");
  same_bits(sgd.at("param_groups.0.dampening")->values(), std::vector<float>{0}, "dampening is 0");
  same_bits(sgd.at("param_groups.0.momentum")->values(), std::vector<float>{0.9f}, "momentum");
  nn::SGD plain(nesterov.model->parameters(), 0.1f);
  check(keys(plain.state_dict()) == sorted(groups), "SGD without momentum has no state");
}

void rejected_load(nn::Optimizer &optim, const nn::StateDict &before, const nn::StateDict &dict,
                   const std::string &what) {
  rejects_exactly<std::invalid_argument>([&] { optim.load_state_dict(dict); }, what,
                                         "Optimizer::load_state_dict:");
  same_dicts(before, optim.state_dict(), what + " leaves the state unchanged");
}

void optimizer_load_rejections() {
  Session s(configs()[2], 71);
  auto step = s.optim->compile(s.loss, options);
  s.train(step, 0, 1);
  const auto older = s.optim->state_dict();
  s.train(step, 1, 2);
  const auto before = s.optim->state_dict();
  auto rejected = [&](const nn::StateDict &dict, const std::string &what) {
    rejected_load(*s.optim, before, dict, what);
  };
  auto parameters = s.model->parameters();
  parameters.pop_back();
  rejected(nn::Adam(parameters, 0.01f).state_dict(), "a dict for three parameters");
  parameters = s.model->parameters();
  parameters.push_back(zeros({2}));
  rejected(nn::Adam(parameters, 0.01f).state_dict(), "a dict for five parameters");
  auto stateless = nn::Adam(parameters, 0.01f).state_dict();
  std::erase_if(stateless, [](const auto &entry) { return entry.first.starts_with("state."); });
  rejected(stateless, "a dict without state for five parameters");
  rejected(edited(older, [](auto &d) { d["param_groups.0.params"] = tensor({4}, {0, 1, 3, 2}); }),
           "parameter indices out of order");
  rejected(edited(older, [](auto &d) { d["state.2.exp_avg"] = zeros({3, 2}); }), "a state array of the wrong shape");
  rejected(edited(older, [](auto &d) { d["param_groups.0.betas"] = tensor({2}, {0.8f, 0.999f}); }),
           "different betas");
  rejected(edited(older, [](auto &d) { d["param_groups.0.betas"] = scalar(0.9f); }), "betas of the wrong shape");
  rejected(edited(older, [](auto &d) { d["param_groups.0.eps"] = scalar(1e-7f); }), "a different eps");
  rejected(edited(older, [](auto &d) { d["param_groups.0.weight_decay"] = scalar(0.01f); }),
           "a weight decay this Adam lacks");
  rejected(edited(older, [](auto &d) { d["state.1.step"] = scalar(2); }), "unequal step counts");
  for (float step_count : {2.5f, -1.0f, 3e9f})
    rejected(edited(older, [&](auto &d) {
               for (int i = 0; i < 4; ++i) d["state." + std::to_string(i) + ".step"] = scalar(step_count);
             }),
             "step " + std::to_string(step_count));
  rejected(edited(older, [](auto &d) { d.erase("state.1.exp_avg_sq"); }), "partial state");
  rejected(edited(older, [](auto &d) { d.erase("param_groups.0.eps"); }), "a missing hyperparameter");
  rejected(edited(older, [](auto &d) { d["state.0.exp_avg"] = d["state.0.exp_avg"] + scalar(0); }),
           "an expression value");
  rejected(nn::SGD(s.model->parameters(), 0.01f, 0.9f).state_dict(), "an SGD dict into Adam");

  auto &adam = static_cast<nn::Adam &>(*s.optim);
  s.optim->load_state_dict(edited(older, [](auto &d) { d["param_groups.0.lr"] = scalar(0.5f); }));
  check(adam.lr == 0.5f && adam.steps() == 1, "load_state_dict restores lr and the step count");
  same_dicts(edited(older, [](auto &d) { d["param_groups.0.lr"] = scalar(0.5f); }), s.optim->state_dict(),
             "load_state_dict restores every state array");

  auto empty = before;
  std::erase_if(empty, [](const auto &entry) { return entry.first.starts_with("state."); });
  s.optim->load_state_dict(empty);
  same_dicts(nn::Adam(s.model->parameters(), 0.01f).state_dict(), s.optim->state_dict(),
             "a dict without state loads as fresh state");
  check(adam.steps() == 0, "fresh state has step count 0");
  Session fresh(configs()[2], 71);
  fresh.model->load_state_dict(s.model->state_dict());
  auto fresh_step = fresh.optim->compile(fresh.loss, options);
  same_bits(s.train(step, 2, 4), fresh.train(fresh_step, 2, 4), "training from loaded fresh state");
  same_state(s, fresh, "state after training from loaded fresh state");

  Session g(configs()[1], 72);
  auto sgd_step = g.optim->compile(g.loss, options);
  g.train(sgd_step, 0, 1);
  const auto sgd_older = g.optim->state_dict();
  g.train(sgd_step, 1, 2);
  const auto sgd_before = g.optim->state_dict();
  auto sgd_rejected = [&](const std::string &key, float value) {
    rejected_load(*g.optim, sgd_before, edited(sgd_older, [&](auto &d) { d[key] = scalar(value); }),
                  "SGD with a different " + key);
  };
  sgd_rejected("param_groups.0.momentum", 0.8f);
  sgd_rejected("param_groups.0.nesterov", 0.0f);
  sgd_rejected("param_groups.0.dampening", 0.5f);
  sgd_rejected("param_groups.0.weight_decay", 0.01f);
  rejected_load(*g.optim, sgd_before, older, "an Adam dict into SGD");
  auto sgd_empty = sgd_before;
  std::erase_if(sgd_empty, [](const auto &entry) { return entry.first.starts_with("state."); });
  g.optim->load_state_dict(sgd_empty);
  for (const auto &buffer : static_cast<nn::SGD &>(*g.optim).momentum_buffer())
    same_bits(buffer->values(), std::vector<float>(buffer->values().size(), 0.0f),
              "a dict without state zeroes the momentum buffers");
}

class Plain : public nn::Optimizer {
public:
  using Optimizer::Optimizer;

protected:
  std::vector<Assignment> assignments(const TensorPtr &p, const TensorPtr &g) override {
    return {{p, p - g}};
  }
};

void optimizer_state_dict_timing() {
  Session s(configs()[2], 81);
  s.optim->accumulation_steps = 2;
  auto step = s.optim->compile(s.loss, options);
  const auto between = s.optim->state_dict();
  s.train(step, 0, 1);
  rejects_exactly<std::logic_error>([&] { s.optim->state_dict(); }, "saving mid-accumulation", "Optimizer:");
  const auto partial = snapshot({{"sum", s.optim->accumulated_gradients().at(0)}});
  rejects_exactly<std::logic_error>([&] { s.optim->load_state_dict(between); }, "loading mid-accumulation",
                                    "Optimizer:");
  check(s.optim->microsteps() == 1, "a rejected load keeps the microstep count");
  same_dicts(partial, {{"sum", s.optim->accumulated_gradients()[0]}}, "a rejected load keeps the partial sum");
  s.train(step, 1, 2);
  same_bits(s.optim->state_dict().at("state.0.step")->values(), std::vector<float>{1},
            "saving after the accumulated update");

  Plain plain(s.model->parameters());
  rejects_exactly<std::logic_error>([&] { plain.state_dict(); }, "a custom optimizer's state_dict", "Optimizer:");
  rejects_exactly<std::logic_error>([&] { plain.load_state_dict({}); }, "a custom optimizer's load_state_dict",
                                    "Optimizer:");
}

void describe(std::ostream &out, const Config &c) {
  out << std::setprecision(9) << "{\"name\":\"" << c.name << "\",\"optimizer\":\"" << c.optimizer
      << "\",\"lr\":" << c.lr << ",\"momentum\":" << c.momentum << ",\"weight_decay\":" << c.weight_decay
      << ",\"nesterov\":" << (c.nesterov ? "true" : "false") << ",\"b1\":" << c.b1 << ",\"b2\":" << c.b2
      << ",\"eps\":" << c.eps << '}';
}

void pytorch_worker(const std::string &name, const fs::path &dir, int resume_at, int steps) {
  const auto found = std::find_if(configs().begin(), configs().end(),
                                  [&](const Config &c) { return c.name == name; });
  if (found == configs().end()) throw std::invalid_argument("unknown case: " + name);
  const auto batches = nn::load(dir / "batches.safetensors");
  const int total = resume_at + 2 * steps;
  check(batches.at("x")->shape == std::vector<int>{total, rows, 4} &&
            batches.at("y")->shape == std::vector<int>{total, rows},
        "batches.safetensors holds x [steps, rows, 4] and y [steps, rows]");

  Session resumed(*found, 1001);
  auto step = resumed.optim->compile(resumed.loss, options);
  resumed.load(dir / "torch.model.safetensors", dir / "torch.optim.safetensors");
  const auto resume = resumed.train(step, resume_at, resume_at + steps, &batches);
  resumed.save(dir / "intellect");
  const auto more = resumed.train(step, resume_at + steps, total, &batches);
  resumed.save(dir / "continued");

  Session fresh(*found, 1002);
  auto fresh_step = fresh.optim->compile(fresh.loss, options);
  fresh.train(fresh_step, 0, 2, &batches);
  fresh.load(dir / "initial.model.safetensors", dir / "torch.fresh.optim.safetensors");
  const auto from_start = fresh.train(fresh_step, 0, steps, &batches);
  fresh.save(dir / "fresh");
  nn::save({{"resume", tensor({steps}, resume)}, {"continue", tensor({steps}, more)},
            {"fresh", tensor({steps}, from_start)}},
           dir / "losses.safetensors");
}

struct BuiltModule {
  std::shared_ptr<nn::Module> module;
  std::function<TensorPtr(const TensorPtr &)> forward;
};

template <class M, class... Args> BuiltModule built(Args &&...args) {
  auto module = std::make_shared<M>(std::forward<Args>(args)...);
  return {module, [module](const TensorPtr &x) { return module->forward(x); }};
}

// test_pytorch_modules.py builds the torch module of the same name.
const std::vector<std::pair<std::string, std::function<BuiltModule()>>> &module_cases() {
  static const std::vector<std::pair<std::string, std::function<BuiltModule()>>> cases{
      {"embedding", [] { return built<nn::Embedding>(1000, 64); }},
      {"layer_norm", [] { return built<nn::LayerNorm>(8); }},
      {"layer_norm_two_axes", [] { return built<nn::LayerNorm>(std::vector<int>{4, 5}, 1e-3f); }},
      {"layer_norm_no_bias", [] { return built<nn::LayerNorm>(6, 1e-5f, true, false); }},
      {"layer_norm_no_affine", [] { return built<nn::LayerNorm>(6, 1e-5f, false); }},
      {"rms_norm", [] { return built<nn::RMSNorm>(8); }},
      {"rms_norm_two_axes", [] { return built<nn::RMSNorm>(std::vector<int>{4, 5}, 1e-3f); }},
      {"rms_norm_no_affine", [] { return built<nn::RMSNorm>(6, std::nullopt, false); }},
      {"sequential", [] {
         return built<nn::Sequential>(std::initializer_list<nn::Sequential::Layer>{
             std::make_shared<nn::Embedding>(50, 8), std::make_shared<nn::LayerNorm>(8),
             std::make_shared<nn::Linear>(8, 8), std::make_shared<nn::RMSNorm>(8)});
       }},
      {"activations", [] {
         return built<nn::Sequential>(std::initializer_list<nn::Sequential::Layer>{
             std::make_shared<nn::Linear>(4, 8), [](const TensorPtr &x) { return nn::leaky_relu(x, 0.2f); },
             std::make_shared<nn::Linear>(8, 8), nn::gelu, std::make_shared<nn::Linear>(8, 3)});
       }},
  };
  return cases;
}

// Per case, reads <name>.in.safetensors (param.<key>, upstream, and input or
// ids) and writes <name>.out.safetensors: init.<key> before the load, output,
// and grad.<key> and grad.input of sum(output * upstream).
void module_worker(const fs::path &dir) {
  std::uint64_t seed = 100;
  for (const auto &[name, make] : module_cases()) {
    nn::manual_seed(seed++);
    const auto [module, forward] = make();
    const auto in = nn::load(dir / (name + ".in.safetensors"));
    nn::StateDict out, parameters;
    for (const auto &[key, value] : snapshot(module->state_dict())) out["init." + key] = value;
    for (const auto &[key, value] : in)
      if (key.starts_with("param.")) parameters[key.substr(6)] = value;
    module->load_state_dict(parameters);
    const bool ids = in.contains("ids");
    const auto x = in.at(ids ? "ids" : "input");
    const auto y = forward(x);
    auto named = module->named_parameters();
    if (!ids) named.emplace_back("input", x);
    std::vector<TensorPtr> wanted;
    for (const auto &[key, tensor] : named) wanted.push_back(tensor);
    const auto grads = gradients(sum(y * in.at("upstream")), wanted);
    out["output"] = tensor(y->shape, run(y));
    for (size_t i = 0; i < named.size(); ++i)
      out["grad." + named[i].first] = tensor(named[i].second->shape, run(grads[i]));
    nn::save(out, dir / (name + ".out.safetensors"));
  }
}
} // namespace

int main(int argc, char **argv) {
  try {
    fs::path root, dir;
    std::string compiler, worker;
    int resume_at = 0, steps = 0;
    bool list = false, module_list = false, modules = false;
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      if (i + 1 < argc && arg == "--work-root") root = argv[++i];
      else if (i + 1 < argc && arg == "--cc") compiler = argv[++i];
      else if (i + 1 < argc && arg == "--pytorch-worker") worker = argv[++i];
      else if (i + 1 < argc && arg == "--dir") dir = argv[++i];
      else if (i + 1 < argc && arg == "--resume-at") resume_at = std::stoi(argv[++i]);
      else if (i + 1 < argc && arg == "--steps") steps = std::stoi(argv[++i]);
      else if (arg == "--list") list = true;
      else if (arg == "--module-list") module_list = true;
      else if (arg == "--module-worker") modules = true;
      else throw std::invalid_argument("unknown/incomplete argument: " + arg);
    }
    if (list) {
      std::cout << '[';
      for (size_t i = 0; i < configs().size(); ++i) {
        if (i) std::cout << ',';
        describe(std::cout, configs()[i]);
      }
      std::cout << ']' << std::endl;
      return 0;
    }
    if (module_list) {
      std::cout << '[';
      for (size_t i = 0; i < module_cases().size(); ++i)
        std::cout << (i ? "," : "") << '"' << module_cases()[i].first << '"';
      std::cout << ']' << std::endl;
      return 0;
    }
    check(!root.empty() && !compiler.empty(), "required test arguments --work-root and --cc");
    root = fs::absolute(root);
    fs::remove_all(root);
    files = root / "files";
    fs::create_directories(files);
    options = CompileOptions{Device::cpu()};
    options.native.compiler = compiler;
    options.native.work_root = root / "jit";
    if (modules) {
      check(!dir.empty(), "--module-worker needs --dir");
      module_worker(dir);
      fs::remove_all(root);
      return 0;
    }
    if (!worker.empty()) {
      check(!dir.empty() && resume_at > 0 && steps > 0, "--pytorch-worker needs --dir, --resume-at and --steps");
      pytorch_worker(worker, dir, resume_at, steps);
      fs::remove_all(root);
      return 0;
    }
    file_round_trip();
    file_accepts_valid_layouts();
    file_rejections();
    files_stream_their_data();
    failed_save_keeps_the_old_file();
    key_names_and_order();
    sequential_callables();
    linear_values();
    normal_values();
    embedding_values();
    layer_norm_values();
    rms_norm_values();
    module_round_trip();
    load_is_in_place();
    strict_and_atomic_loads();
    load_swaps_shared_storage();
    optimizer_dict_format();
    optimizer_load_rejections();
    optimizer_state_dict_timing();
    resume_host_exactly();
    resume_resident_exactly();
    resident_session_rejects_optimizer_loads();
    fs::remove_all(root);
    std::cout << "Modules and state dicts: " << checks << " checks passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Module failure after " << checks << " checks: " << e.what() << '\n';
    return 1;
  }
}
