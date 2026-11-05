// Worker for test_pytorch_modules.py. --list prints the case names. --case NAME
// --dir DIR loads DIR/model.safetensors into the case's model with strict keys
// and DIR/data.safetensors ("input", "upstream"), then saves
// DIR/output.safetensors: "output" and, for each parameter key, "grad.<key>",
// the gradient of sum(output * upstream).
#include "intellect.hpp"
#include <cstdio>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <string>

namespace fs = std::filesystem;
using nn::TensorPtr;

namespace {
using Model = std::shared_ptr<nn::Sequential>;

const std::map<std::string, std::function<Model()>> &cases() {
  static const std::map<std::string, std::function<Model()>> all{
      {"activations", [] {
         return std::make_shared<nn::Sequential>(std::initializer_list<nn::Sequential::Layer>{
             std::make_shared<nn::Linear>(4, 8), [](const TensorPtr &x) { return nn::leaky_relu(x, 0.2f); },
             std::make_shared<nn::Linear>(8, 8), nn::gelu, std::make_shared<nn::Linear>(8, 3)});
       }},
  };
  return all;
}

void run_case(const std::string &name, const fs::path &dir, const CompileOptions &options) {
  const auto model = cases().at(name)();
  model->load_state_dict(nn::load(dir / "model.safetensors"));
  const auto data = nn::load(dir / "data.safetensors");
  const auto output = model->forward(data.at("input"));
  const auto named = model->named_parameters();
  const auto grads = gradients(sum(output * data.at("upstream")), model->parameters());
  auto values = [&](const TensorPtr &e) { return tensor(e->shape, Kernel::compile(e, options).run()); };
  nn::StateDict saved{{"output", values(output)}};
  for (size_t i = 0; i < named.size(); ++i)
    saved["grad." + named[i].first] = values(grads[i]);
  nn::save(saved, dir / "output.safetensors");
}
} // namespace

int main(int argc, char **argv) try {
  CompileOptions options{Device::cpu()};
  options.native.work_root = fs::temp_directory_path() / "intellect-pytorch-modules";
  std::string name;
  fs::path dir;
  bool list = false;
  for (int i = 1; i < argc; i++) {
    const std::string a = argv[i];
    if (a == "--list")
      list = true;
    else if (i + 1 < argc && a == "--case")
      name = argv[++i];
    else if (i + 1 < argc && a == "--dir")
      dir = argv[++i];
    else if (i + 1 < argc && a == "--work-root")
      options.native.work_root = argv[++i];
    else if (i + 1 < argc && a == "--cc")
      options.native.compiler = argv[++i];
    else {
      std::fprintf(stderr, "usage: intellect_pytorch_modules --list | --case NAME --dir DIR "
                           "[--work-root DIR] [--cc CC]\n");
      return 2;
    }
  }
  if (list) {
    std::printf("[");
    for (const char *separator = ""; const auto &entry : cases()) {
      std::printf("%s\"%s\"", separator, entry.first.c_str());
      separator = ", ";
    }
    std::printf("]\n");
    return 0;
  }
  if (name.empty() || dir.empty())
    throw std::invalid_argument("--case and --dir are required");
  fs::create_directories(options.native.work_root);
  run_case(name, dir, options);
  return 0;
} catch (const std::exception &e) {
  std::fprintf(stderr, "intellect_pytorch_modules: %s\n", e.what());
  return 1;
}
