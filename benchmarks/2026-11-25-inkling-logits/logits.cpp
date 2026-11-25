// Decodes the ids in WORK/ids.txt one position at a time and writes the
// logits [positions, vocab] at every position into WORK/OUT.
// usage: logits MODEL_DIR WORK OUT [--cpu|--cuda|--webgpu] [--gpu-layers N|BEGIN:END [--gpu-head]]
#include "../../examples/inkling/inkling.hpp"
#include <chrono>
#include <cstdio>
#include <iostream>

int main(int argc, char **argv)
{
  try
  {
    const char *usage =
        "usage: logits MODEL_DIR WORK OUT [--cpu|--cuda|--webgpu] [--gpu-layers N|BEGIN:END [--gpu-head]]";
    if (argc < 4)
      throw std::runtime_error(usage);
    const std::filesystem::path dir = argv[1], work = argv[2];
    Device device = Device::cpu();
    std::string gpu_layers;
    bool gpu_head = false;
    for (int i = 4; i < argc; ++i)
    {
      const std::string arg = argv[i];
      if (arg == "--cuda")
        device = Device::cuda();
      else if (arg == "--webgpu")
        device = Device::webgpu();
      else if (arg == "--gpu-layers" && i + 1 < argc)
        gpu_layers = argv[++i];
      else if (arg == "--gpu-head")
        gpu_head = true;
      else if (arg != "--cpu")
        throw std::runtime_error(usage);
    }
    std::vector<int> ids;
    std::ifstream in(work / "ids.txt");
    for (int id; in >> id;)
      ids.push_back(id);
    if (ids.empty())
      throw std::runtime_error("ids.txt holds no ids");

    const auto config = inkling::Config::read(dir);
    const auto weights = inkling::load(dir);
    if (gpu_head && gpu_layers.empty())
      throw std::runtime_error(usage);
    if (!gpu_layers.empty())
      inkling::place_layers(weights, config, inkling::parse_layers(gpu_layers, config.layers), device);
    if (gpu_head)
      inkling::place_head(weights, device);
    const int context = int(ids.size());
    const inkling::Model model(weights, config, context);
    CompileOptions options{gpu_layers.empty() ? device : Device::cpu()};
    auto start = std::chrono::steady_clock::now();
    inkling::Session session(model, context, options);
    std::printf("compiled in %.0f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());

    std::vector<float> all;
    start = std::chrono::steady_clock::now();
    for (size_t n = 1; n <= ids.size(); ++n)
    {
      const auto logits = session.next({ids.begin(), ids.begin() + n});
      all.insert(all.end(), logits.begin(), logits.end());
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::printf("%zu positions in %.1f s, %.2f positions/s\n", ids.size(), seconds, ids.size() / seconds);
    nn::save({{"logits", tensor({context, config.vocab}, all)}}, work / argv[3]);
    return 0;
  }
  catch (const std::exception &e)
  {
    std::cerr << "logits: " << e.what() << '\n';
    return 1;
  }
}
