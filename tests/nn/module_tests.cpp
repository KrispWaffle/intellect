// Exact checks (tolerance 0) for modules, state dicts and their safetensors files.
#include "intellect.hpp"
#include "support/check.hpp"
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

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

// A safetensors file written byte by byte: the u64 header length, the header
// and the data, with `length` overriding the true header length.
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
      {"quote \"and\" unicode \xc3\xa9", tensor({1}, {7})}};
  const auto path = files / "round_trip.safetensors";
  nn::save(dict, path);
  same_dicts(dict, nn::load(path), "file round trip");
  nn::save({}, path);
  check(nn::load(path).empty(), "an empty state dict round-trips");
}

void file_accepts_valid_layouts() {
  // Space padding, ignored metadata, a header listing tensors in a different
  // order from their data, and zero-size tensors sharing an offset.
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
  // Valid but for the repeated name, so only the duplicate check can reject it.
  rejected(raw_file("duplicate.safetensors",
                    "{\"a\":" + info("F32", "[1]", 0, 4) + ",\"a\":" + info("F32", "[1]", 4, 8) + "}",
                    {1, 2}),
           "a duplicate name");
  // Without the length check the parser would read past the buffer, so the
  // diagnosis, not just the rejection, shows the check ran.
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
  rejects_exactly<std::runtime_error>(
      [&] { nn::save({}, files / "no-such-directory" / "x.safetensors"); },
      "saving into a missing directory", "save: ");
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

// Each value's own copy, so later updates do not change it.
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

// Registers whatever a test asks, to reach the name checks.
struct Open : nn::Module {
  using Module::register_module;
  using Module::register_parameter;
};

// The classifier the PyTorch cross-check trains.
std::unique_ptr<nn::Sequential> classifier(std::uint64_t seed) {
  nn::manual_seed(seed);
  return std::unique_ptr<nn::Sequential>(new nn::Sequential{
      std::make_shared<nn::Linear>(4, 8), relu, std::make_shared<nn::Linear>(8, 3)});
}

constexpr int rows = 6;

// Batch `step` of a fixed sequence: inputs [rows, 4] and labels [rows].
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
  // The faulty key sorts and registers last, so a load that copied as it
  // checked would already have written the others.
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
} // namespace

int main(int argc, char **argv) {
  try {
    fs::path root;
    std::string compiler;
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      if (i + 1 < argc && arg == "--work-root") root = argv[++i];
      else if (i + 1 < argc && arg == "--cc") compiler = argv[++i];
      else throw std::invalid_argument("unknown/incomplete argument: " + arg);
    }
    check(!root.empty() && !compiler.empty(), "required test arguments --work-root and --cc");
    root = fs::absolute(root);
    fs::remove_all(root);
    files = root / "files";
    fs::create_directories(files);
    options = CompileOptions{Device::cpu()};
    options.native.compiler = compiler;
    options.native.work_root = root / "jit";
    file_round_trip();
    file_accepts_valid_layouts();
    file_rejections();
    key_names_and_order();
    linear_values();
    module_round_trip();
    load_is_in_place();
    strict_and_atomic_loads();
    fs::remove_all(root);
    std::cout << "Modules and state dicts: " << checks << " checks passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Module failure after " << checks << " checks: " << e.what() << '\n';
    return 1;
  }
}
