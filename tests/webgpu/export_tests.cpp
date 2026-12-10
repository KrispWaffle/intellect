#include "intellect.hpp"
#include "backends/webgpu/render.hpp"
#include "support/check.hpp"
#include "support/grouping_locale.hpp"
#include "support/json.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <cstring>
#include <sstream>
#include <stdexcept>

namespace fs = std::filesystem;

static std::string read(const fs::path &path) {
  std::ifstream file(path, std::ios::binary);
  check(static_cast<bool>(file), "wrote " + path.string());
  std::ostringstream text;
  text << file.rdbuf();
  return text.str();
}

static const json::Value &member(const json::Value &value, std::string_view key) {
  const auto *found = value.find(key);
  check(found != nullptr, "has " + std::string(key));
  return *found;
}

static float half_to_float(std::uint16_t h) {
  const float sign = h & 0x8000 ? -1.0f : 1.0f;
  const int exponent = (h >> 10) & 0x1f, fraction = h & 0x3ff;
  if (exponent == 0) return sign * std::ldexp(static_cast<float>(fraction), -24);
  if (exponent == 31) return fraction ? std::numeric_limits<float>::quiet_NaN() : sign * INFINITY;
  return sign * std::ldexp(static_cast<float>(fraction + 1024), exponent - 25);
}

struct Safetensors {
  json::Value header;
  std::string data;
  std::string bytes(const std::string &name) const {
    const auto &offsets = member(member(header, name), "data_offsets").items;
    const auto begin = static_cast<size_t>(offsets[0].number), end = static_cast<size_t>(offsets[1].number);
    return data.substr(begin, end - begin);
  }
  std::vector<float> values(const std::string &name) const {
    const auto &info = member(header, name);
    const auto &offsets = member(info, "data_offsets").items;
    const auto begin = static_cast<size_t>(offsets[0].number), end = static_cast<size_t>(offsets[1].number);
    std::vector<float> out;
    if (member(info, "dtype").text == "F16") {
      for (size_t at = begin; at < end; at += 2) {
        std::uint16_t h;
        std::memcpy(&h, data.data() + at, 2);
        out.push_back(half_to_float(h));
      }
    } else {
      out.resize((end - begin) / 4);
      std::memcpy(out.data(), data.data() + begin, end - begin);
    }
    return out;
  }
};

static Safetensors parse_safetensors(const std::string &file) {
  check(file.size() >= 8, "safetensors length prefix");
  std::uint64_t length = 0;
  for (int byte = 7; byte >= 0; --byte) length = length << 8 | static_cast<unsigned char>(file[byte]);
  check((8 + length) % 8 == 0, "safetensors data starts 8-byte aligned");
  return {json::parse(file.substr(8, length)), file.substr(8 + length)};
}

static void grouping_locale(const fs::path &dir) {
  auto weights = full({3, 5000}, 0.75f), x = zeros({3, 5000});
  const auto kernel = generate(weights * x + tensor(1.0f), {genType::WGSL, "grouped"});
  auto s = full({300}, 1.0f);
  const std::pair<const char *, std::function<void()>> exports[] = {
      {"grouped", [&] { export_webgpu(kernel, dir, {{"x", x}}); }},
      {"grouped_program", [&] { export_webgpu("grouped_program", sum(s * s), {{s, s + tensor(1.0f)}}, dir); }},
  };
  for (const auto &[name, write] : exports) {
    const std::string base = name;
    const auto [classic, grouped] = classic_and_grouped([&] {
      fs::remove_all(dir);
      write();
      std::map<std::string, std::string> files;
      for (const auto &file : {base + ".json", base + ".safetensors", std::string("intellect-webgpu.js")})
        files[file] = read(dir / file);
      return files;
    });
    for (const auto &[file, text] : classic)
      check(grouped.at(file) == text, file + " ignores the global locale:\n" + grouped.at(file).substr(0, 2000));
    const auto meta = json::parse(grouped.at(base + ".json"));
    check(member(member(meta, "limits"), "maxBufferSize").number >= 1000, base + " has a buffer of 1000 bytes or more");
  }
  fs::remove_all(dir);
}

int main(int argc, char **argv) {
  try {
    if (argc != 2) throw std::runtime_error("usage: intellect_webgpu_export_tests DIR");
    const fs::path dir = argv[1];
    fs::remove_all(dir);
    const float inf = std::numeric_limits<float>::infinity();
    auto weights = tensor({8}, {0.5f, -2.0f, 65504.0f, 1.0f + 0x1p-10f, -0.0f, 0x1p-24f, -inf, 3.0f});
    auto unrepresentable_integer = tensor({2}, {4097.0f, 1.0f});
    auto float16_overflow = tensor({2}, {1e5f, -1.0f});
    auto rounded = tensor({2}, {1.0f + 0x1p-11f, 0.5f});
    auto not_a_number = tensor({2}, {std::bit_cast<float>(0x7fc00001u), 1.0f});
    auto tokens = tensor({8}, {0, 1, 2, 3, 4, 5, 6, 7});
    auto scale = tensor({1}, {2.0f});
    auto out = (weights + tokens) * scale + sum(unrepresentable_integer) + sum(float16_overflow) + sum(rounded) +
               sum(not_a_number);
    GenerateOptions options{genType::WGSL, "toy"};
    const auto kernel = generate(out, options);
    export_webgpu(kernel, dir, {{"tokens", tokens}, {"scale", scale}});

    for (const char *file : {"toy.json", "toy.safetensors", "intellect-webgpu.js"})
      check(fs::is_regular_file(dir / file), std::string("exported ") + file);
    check(read(dir / "intellect-webgpu.js").find("export async function loadKernel") != std::string::npos,
          "the runtime is the embedded loader");

    const auto meta = json::parse(read(dir / "toy.json"));
    check(member(meta, "kernel").text == "toy", "kernel name");
    const auto &buffers = member(meta, "buffers").items;
    const auto &launches = member(meta, "launches").items;
    check(launches.size() == kernel.launches.size(), "one launch per stage");
    for (size_t i = 0; i < launches.size(); ++i) {
      check(member(launches[i], "entry").text == kernel.launches[i].entry_name, "launch entry");
      check(member(launches[i], "wgsl").text == kernel.launches[i].source, "launch carries its stage's module");
      check(static_cast<std::uint32_t>(member(launches[i], "workgroups").number) == kernel.launches[i].grid_x,
            "launch workgroups");
      const auto &bound = member(launches[i], "buffers").items;
      check(bound.size() == wgsl_stage_bindings(kernel.launches[i]).size(), "launch binds its buffers");
      for (const auto &b : bound) check(b.number < buffers.size(), "launch buffer exists");
    }
    const auto &inputs = member(meta, "inputs");
    check(inputs.members.size() == 2, "two runtime inputs");
    for (const char *name : {"tokens", "scale"}) {
      const auto &buffer = buffers[static_cast<size_t>(member(member(inputs, name), "buffer").number)];
      check(member(buffer, "role").text == "input" && !buffer.find("weight"), std::string(name) + " is set per run");
    }
    const auto &token_shape = member(member(inputs, "tokens"), "shape").items;
    check(token_shape.size() == 1 && token_shape[0].number == 8, "an input's shape sizes the array run() takes");
    auto bytes = [&](const json::Value &entry) {
      return member(buffers[static_cast<size_t>(member(entry, "buffer").number)], "bytes").number;
    };
    check(bytes(member(inputs, "tokens")) == 32 && bytes(member(inputs, "scale")) == 4 &&
              bytes(member(meta, "output")) == 32,
          "a buffer's bytes are 4 per element, the size the loader allocates");
    for (const char *limit : {"maxStorageBufferBindingSize", "maxBufferSize", "maxStorageBuffersPerShaderStage"})
      check(member(member(meta, "limits"), limit).number > 0, std::string("the loader's requestDevice reads ") + limit);
    const auto &output = member(meta, "output");
    check(member(output, "shape").items.size() == 1 && member(output, "shape").items[0].number == 8, "output shape");
    check(member(buffers[static_cast<size_t>(member(output, "buffer").number)], "role").text == "output",
          "output buffer");

    const auto tensors = parse_safetensors(read(dir / "toy.safetensors"));
    std::map<std::string, std::string> dtypes;
    for (const auto &b : buffers)
      if (const auto *weight = b.find("weight"))
        dtypes[weight->text] = member(member(tensors.header, weight->text), "dtype").text;
    check(dtypes.size() == 5, "only the unnamed inputs are weights");
    for (const auto &[name, dtype] : dtypes) {
      const auto v = tensors.values(name);
      if (v.size() == 8) {
        check(dtype == "F16", "weights float16 holds exactly are float16");
        const auto want = weights->values();
        for (size_t i = 0; i < 8; ++i)
          check(std::bit_cast<std::uint32_t>(v[i]) == std::bit_cast<std::uint32_t>(want[i]),
                "float16 keeps weight " + std::to_string(i) + " bit for bit");
      } else {
        check(dtype == "F32",
              "an integer float16 cannot hold, an overflow, a rounded value or a NaN payload keeps float32");
        check(v[0] == 4097.0f || v[0] == 1e5f || v[0] == 1.0f + 0x1p-11f || std::isnan(v[0]),
              "float32 values are exact");
      }
    }

    auto eps = tensor({1}, {1e-8f}), small = tensor({2}, {3e-6f, -1e-6f}), mixed = tensor({2}, {0.5f, 1e-8f});
    auto v = zeros({2});
    export_webgpu(generate(v / (sqrt(v) + eps) + small + mixed, {genType::WGSL, "small"}), dir, {{"v", v}});
    const auto small_meta = json::parse(read(dir / "small.json"));
    const auto small_tensors = parse_safetensors(read(dir / "small.safetensors"));
    std::map<std::vector<float>, std::string> stored_as;
    for (const auto &b : member(small_meta, "buffers").items)
      if (const auto *weight = b.find("weight"))
        stored_as[small_tensors.values(weight->text)] = member(member(small_tensors.header, weight->text), "dtype").text;
    check(stored_as.size() == 3, "three small-value weights");
    check(stored_as.count({1e-8f}) && stored_as.at({1e-8f}) == "F32", "an epsilon float16 would make 0 keeps float32");
    check(stored_as.count({3e-6f, -1e-6f}) && stored_as.at({3e-6f, -1e-6f}) == "F32",
          "values below float16's normal range keep float32");
    check(stored_as.count({0.5f, 1e-8f}) && stored_as.at({0.5f, 1e-8f}) == "F32",
          "a tiny value beside a large one keeps the input float32");

    rejects<std::invalid_argument>([&] { export_webgpu(generate(out, {genType::C}), dir); }, "a C kernel");
    rejects<std::invalid_argument>([&] { export_webgpu(kernel, dir, {{"x", zeros({8})}}); },
                                   "a runtime input outside the kernel");
    rejects<std::invalid_argument>([&] { export_webgpu(kernel, dir, {{"t", tokens}, {"t", scale}}); },
                                   "a repeated runtime input name");
    rejects<std::invalid_argument>([&] { export_webgpu(kernel, dir, {{"t", tokens}, {"u", tokens}}); },
                                   "one tensor under two runtime input names");
    auto unbacked = kernel;
    for (auto &b : unbacked.bindings)
      if (b.input == weights) b.input = std::make_shared<Tensor>(Op::ARRAY, weights->shape);
    rejects<std::invalid_argument>([&] { export_webgpu(unbacked, dir); }, "a weight without storage");
    fs::remove_all(dir);

    auto w = tensor({3}, {1, 2, 3}), m = zeros({3}), s = tensor({2}, {4, 5}), x = zeros({3});
    auto total = sum(w * x) + sum(m) + sum(s);
    export_webgpu("stateful", total, {{w, w - x * tensor(0.5f)}, {m, m + w}, {s, s}}, dir, {{"x", x}});
    const auto program = json::parse(read(dir / "stateful.json"));
    check(member(program, "kernel").text == "stateful", "program name");
    const auto &pbuffers = member(program, "buffers").items;
    auto role = [&](double buffer) { return member(pbuffers.at(static_cast<size_t>(buffer)), "role").text; };
    const auto &state = member(program, "state").items;
    check(state.size() == 2, "a state entry for each tensor whose new value differs");
    for (const auto &entry : state) {
      check(role(member(entry, "buffer").number) == "input", "a state lives in an input buffer");
      check(role(member(entry, "next").number) == "state", "its new value has a buffer of its own");
      check(member(entry, "buffer").number != member(entry, "next").number, "state and new value differ");
      check(member(entry, "shape").items.size() == 1 && member(entry, "shape").items[0].number == 3, "state shape");
    }
    check(role(member(member(program, "output"), "buffer").number) == "output", "program output buffer");
    check(role(member(member(member(program, "inputs"), "x"), "buffer").number) == "input", "x is set per run");
    const auto ptensors = parse_safetensors(read(dir / "stateful.safetensors"));
    std::vector<std::vector<float>> stored;
    for (const auto &b : pbuffers)
      if (const auto *weight = b.find("weight")) stored.push_back(ptensors.values(weight->text));
    check(stored.size() == 2, "w and s are weights; m is all zero and x is set per run, so neither is");
    check(std::find(stored.begin(), stored.end(), std::vector<float>{1, 2, 3}) != stored.end() &&
              std::find(stored.begin(), stored.end(), std::vector<float>{4, 5}) != stored.end(),
          "weights hold the state's current values");
    for (const auto &launch : member(program, "launches").items)
      for (const auto &b : member(launch, "buffers").items) check(b.number < pbuffers.size(), "program launch buffer exists");
    auto a = tensor({2}, {1, 2}), b = tensor({2}, {3, 4});
    export_webgpu("swapped", sum(a), {{a, b}, {b, a}}, dir);
    const auto swapped = json::parse(read(dir / "swapped.json"));
    const auto &sbuffers = member(swapped, "buffers").items;
    const auto &sstate = member(swapped, "state").items;
    check(sstate.size() == 2 && member(sstate[0], "next").number != member(sstate[1], "next").number &&
              member(sbuffers[static_cast<size_t>(member(sstate[0], "next").number)], "role").text == "state",
          "swapped tensors copy their new values");
    std::vector<std::shared_ptr<Tensor>> parts;
    for (int i = 0; i < 12; ++i) parts.push_back(tensor({2}, {static_cast<float>(i), 1}));
    auto counter = tensor({1}, {0});
    export_webgpu("wide", concat(parts), {{counter, counter + tensor(1.0f)}}, dir);
    const auto wide = json::parse(read(dir / "wide.json"));
    check(member(member(wide, "limits"), "maxStorageBuffersPerShaderStage").number <= 8,
          "a program's stages bind at most the 8 storage buffers WebGPU guarantees");
    auto r = tensor({2}, {6, 7});
    export_webgpu("settable", sum(r), {{r, r + tensor(1.0f)}}, dir, {{"r", r}});
    const auto settable = json::parse(read(dir / "settable.json"));
    const auto r_buffer = member(member(member(settable, "inputs"), "r"), "buffer").number;
    check(member(member(settable, "state").items.at(0), "buffer").number == r_buffer, "r is set per run and kept");
    const auto *r_weight = member(settable, "buffers").items.at(static_cast<size_t>(r_buffer)).find("weight");
    check(r_weight && parse_safetensors(read(dir / "settable.safetensors")).values(r_weight->text) ==
                          std::vector<float>{6, 7},
          "a state a page may set starts with its current values");
    rejects<std::invalid_argument>([&] { export_webgpu("bad", total, {}, dir, {{"x", x}, {"y", x}}); },
                                   "one program input under two names");
    rejects<std::invalid_argument>([&] { export_webgpu("bad", total, {{w, sum(w)}}, dir); }, "a new value of another shape");
    rejects<std::invalid_argument>([&] { export_webgpu("bad", total, {{w, w}, {w, w}}, dir); }, "a state listed twice");
    rejects<std::invalid_argument>([&] { export_webgpu("bad", total, {{w * w, w}}, dir); }, "a lazy state");
    rejects<std::invalid_argument>([&] { export_webgpu("bad", total, {}, dir, {{"y", zeros({3})}}); },
                                   "a runtime input outside the program");
    fs::remove_all(dir);

    const std::vector<std::uint16_t> bf_bits{0x3F80, 0xFF81, 0x8001, 0x8000, 0x7F80}, f_bits{0x3C00, 0x7E01, 0x0001};
    auto as_bytes = [](const std::vector<std::uint16_t> &bits) {
      return std::string(reinterpret_cast<const char *>(bits.data()), bits.size() * 2);
    };
    auto bf = tensor({5}, StorageType::BF16, bf_bits), hf = tensor({3}, StorageType::F16, f_bits);
    auto zero_bf = tensor({4}, StorageType::BF16, {0, 0, 0, 0}), nx = zeros({5});
    auto narrow_kernel = generate(bf * nx + sum(hf) + sum(zero_bf), {genType::WGSL, "narrow"});
    export_webgpu(narrow_kernel, dir, {{"x", nx}});
    const auto narrow_meta = json::parse(read(dir / "narrow.json"));
    const auto narrow_tensors = parse_safetensors(read(dir / "narrow.safetensors"));
    std::map<std::string, const json::Value *> by_storage;
    for (const auto &b : member(narrow_meta, "buffers").items) {
      const auto *storage = b.find("storage");
      if (!storage) {
        check(!b.find("weight") || member(member(narrow_tensors.header, b.find("weight")->text), "dtype").text != "BF16",
              "a buffer without storage holds float32");
        continue;
      }
      check(member(b, "role").text == "input", "only inputs have a storage");
      by_storage[storage->text + (b.find("weight") ? "" : " zero")] = &b;
    }
    check(by_storage.size() == 3, "the bf16, f16 and all-zero bf16 inputs name their storage");
    auto kept = [&](const std::string &key, const char *dtype, const std::vector<std::uint16_t> &bits) {
      const auto &b = *by_storage.at(key);
      check(member(b, "bytes").number == (bits.size() * 2 + 3) / 4 * 4,
            key + " buffer holds 2 bytes an element, padded to a whole word");
      check(member(b, "elements").number == bits.size(), key + " buffer names its element count");
      const auto &weight = member(b, "weight").text;
      check(member(member(narrow_tensors.header, weight), "dtype").text == dtype, key + " is stored as " + dtype);
      check(narrow_tensors.bytes(weight) == as_bytes(bits), key + " keeps its bits, NaN payloads included");
    };
    kept("bf16", "BF16", bf_bits);
    kept("f16", "F16", f_bits);
    check(!by_storage.at("bf16 zero")->find("weight") && member(*by_storage.at("bf16 zero"), "bytes").number == 8,
          "an all-zero bf16 input is not stored");
    const auto refused = [&](auto call, const std::string &what) {
      const auto message = rejects_exactly<std::invalid_argument>(call, what, "export_webgpu: ");
      check(message.find("bf16") != std::string::npos, what + " names the storage: " + message);
    };
    refused([&] { export_webgpu(narrow_kernel, dir, {{"w", bf}}); }, "a bf16 runtime input");

    const std::vector<std::uint8_t> u4_bytes{0x21, 0x43, 0x05}, u8_bytes{7, 0, 255}, e2m1_bytes{0x8F, 0x19, 0x07},
        e4m3_bytes{0x7F, 0x80, 0x01}, e8m0_bytes{0, 127, 255};
    auto q4 = packed({5}, StorageType::U4, u4_bytes), q8 = packed({3}, StorageType::U8, u8_bytes);
    auto e2m1 = packed({5}, StorageType::E2M1, e2m1_bytes), e4m3 = packed({3}, StorageType::E4M3, e4m3_bytes),
         e8m0 = packed({3}, StorageType::E8M0, e8m0_bytes);
    export_webgpu(generate((q4 + e2m1) * nx + sum(q8) + sum(e4m3) + sum(e8m0), {genType::WGSL, "packed"}), dir,
                  {{"x", nx}});
    const auto packed_meta = json::parse(read(dir / "packed.json"));
    const auto packed_tensors = parse_safetensors(read(dir / "packed.safetensors"));
    std::map<std::string, const json::Value *> packed_by_storage;
    for (const auto &b : member(packed_meta, "buffers").items)
      if (const auto *storage = b.find("storage")) packed_by_storage[storage->text] = &b;
    check(packed_by_storage.size() == 5, "the u4, u8, e2m1, e4m3 and e8m0 inputs name their storage");
    auto kept_bytes = [&](const std::string &key, const std::vector<std::uint8_t> &bytes, size_t elements) {
      const auto &b = *packed_by_storage.at(key);
      check(member(b, "bytes").number == 4 && member(b, "elements").number == elements,
            key + " buffer holds its bytes padded to a word and names its element count");
      const auto &weight = member(b, "weight").text;
      check(member(member(packed_tensors.header, weight), "dtype").text == "U8", key + " is stored as U8 bytes");
      check(packed_tensors.bytes(weight) == std::string(bytes.begin(), bytes.end()), key + " keeps its bytes");
    };
    kept_bytes("u4", u4_bytes, 5);
    kept_bytes("u8", u8_bytes, 3);
    kept_bytes("e2m1", e2m1_bytes, 5);
    kept_bytes("e4m3", e4m3_bytes, 3);
    kept_bytes("e8m0", e8m0_bytes, 3);
    refused([&] { export_webgpu("bad", sum(bf), {{bf, bf + tensor(1.0f)}}, dir); }, "a bf16 state");

    auto step = tensor({1}, {0});
    export_webgpu("narrow_program", sum(hf * hf) + step, {{step, step + tensor(1.0f)}}, dir);
    const auto narrow_program = json::parse(read(dir / "narrow_program.json"));
    const auto program_tensors = parse_safetensors(read(dir / "narrow_program.safetensors"));
    size_t f16_buffers = 0;
    for (const auto &b : member(narrow_program, "buffers").items)
      if (const auto *storage = b.find("storage")) {
        ++f16_buffers;
        check(storage->text == "f16" && member(b, "bytes").number == 8 &&
                  program_tensors.bytes(member(b, "weight").text) == as_bytes(f_bits),
              "a program's f16 input keeps its storage and bits");
      }
    check(f16_buffers == 1, "the program has one f16 buffer");

    export_webgpu("narrow_output", hf, {{step, step + tensor(1.0f)}}, dir);
    const auto narrow_output = json::parse(read(dir / "narrow_output.json"));
    const auto &output_buffer =
        member(narrow_output, "buffers").items.at(static_cast<size_t>(member(member(narrow_output, "output"), "buffer").number));
    check(!output_buffer.find("storage") && member(output_buffer, "bytes").number == 12,
          "a program that returns an f16 input reads back its float32 copy");
    fs::remove_all(dir);
    grouping_locale(dir);
    std::cout << "webgpu export tests passed: " << checks << " checks\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
  }
}
