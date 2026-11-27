// drift.cpp: why the documented example ends at another loss with the search
// on. It trains examples/training/transformer.cpp's model as the example does
// (seed 7, Adam at 0.002, the corpus's windows in order) under one setting:
//   intellect drift.cpp cpu|cuda default|search|baseline DIR [STEPS]
//   default    Default schedules, the search off
//   search     Default schedules, the search on (beam 2, its cache in DIR)
//   baseline   Baseline schedules, the search off: every sum in the strict order
// It prints the first step's loss against a double-precision host reference,
// the loss of steps 10, 100, 500, 1000 and the last, and the mean
// loss over the windows at the end, computed by one Baseline loss kernel on
// the CPU for every setting. It writes the parameters after the first step to
// DIR/<device>-<setting>.bin, and
//   intellect drift.cpp compare DIR A B
// prints how many parameters two such files hold differently and the largest
// difference, relative to the largest parameter.
#include "../suite/training.hpp"
#include <cstring>
#include <fstream>
#include <iostream>

namespace {
using namespace transformer;

struct Data {
  std::string vocabulary;
  int windows = 0, context = 0;
  std::vector<float> inputs, targets;
};

Data data(int context) {
  Data d;
  d.context = context;
  d.vocabulary = corpus;
  std::sort(d.vocabulary.begin(), d.vocabulary.end());
  d.vocabulary.erase(std::unique(d.vocabulary.begin(), d.vocabulary.end()), d.vocabulary.end());
  d.windows = int(corpus.size());
  for (int start = 0; start < d.windows; ++start)
    for (int t = 0; t < context; ++t) {
      d.inputs.push_back(float(d.vocabulary.find(corpus[(start + t) % d.windows])));
      d.targets.push_back(float(d.vocabulary.find(corpus[(start + t + 1) % d.windows])));
    }
  return d;
}

std::vector<float> flat(const std::vector<std::shared_ptr<Tensor>> &parameters) {
  std::vector<float> all;
  for (const auto &p : parameters) all.insert(all.end(), p->values().begin(), p->values().end());
  return all;
}

int compare(const std::string &dir, const std::string &a, const std::string &b) {
  auto read = [&](const std::string &name) {
    std::ifstream in(dir + "/" + name + ".bin", std::ios::binary);
    const std::vector<char> raw((std::istreambuf_iterator<char>(in)), {});
    std::vector<float> values(raw.size() / sizeof(float));
    std::memcpy(values.data(), raw.data(), values.size() * sizeof(float));
    return values;
  };
  const auto x = read(a), y = read(b);
  if (x.empty() || x.size() != y.size()) throw std::runtime_error("parameter files differ in size");
  double scale = 0, largest = 0;
  size_t differing = 0;
  for (size_t i = 0; i < x.size(); ++i) {
    scale = std::max(scale, double(std::abs(x[i])));
    largest = std::max(largest, double(std::abs(x[i] - y[i])));
    differing += x[i] != y[i];
  }
  std::cout << a << " against " << b << ": " << differing << " of " << x.size()
            << " parameters differ after the first step, the largest by " << largest / scale
            << " of the largest parameter (" << largest / 0x1p-24 / scale << " float32 ulps of it)\n";
  return 0;
}
} // namespace

int main(int argc, char **argv) try {
  const std::vector<std::string> args(argv + 1, argv + argc);
  if (args.size() == 4 && args[0] == "compare") return compare(args[1], args[2], args[3]);
  if (args.size() < 3 || (args[0] != "cpu" && args[0] != "cuda") ||
      (args[1] != "default" && args[1] != "search" && args[1] != "baseline")) {
    std::cerr << "usage: drift cpu|cuda default|search|baseline DIR [STEPS] | drift compare DIR A B\n";
    return 2;
  }
  const bool cuda = args[0] == "cuda";
  const std::string dir = args[2];
  const int steps = args.size() > 3 ? std::stoi(args[3]) : 2000;
  if (args[1] == "search") {
    ScheduleSearchOptions search;
    search.cache_directory = dir + "/schedules-" + args[0];
    set_compile_search(search);
  } else {
    set_compile_search(std::nullopt);
  }
  Config config;
  const auto d = data(config.context);
  nn::manual_seed(7);
  auto x = zeros({1, config.context}), y = zeros({1, config.context});
  nn::Batches text({tensor({d.windows, config.context}, d.inputs), tensor({d.windows, config.context}, d.targets)},
                   {x, y}, false);
  Transformer model(int(d.vocabulary.size()), config);
  auto loss = nn::sparse_categorical_crossentropy(model.forward(reshape(x, {config.context})),
                                                  reshape(y, {config.context}));
  CompileOptions options{cuda ? Device::cuda(0) : Device::cpu()};
  if (args[1] == "baseline") options.graph = GraphCompileOptions{.schedule = ScheduleMode::Baseline};
  // The example reads one batch, then every window once for its first mean
  // loss, which brings the batches back to the second window.
  text.next();
  nn::Adam optimizer(model.parameters(), 0.002f);
  auto train = optimizer.compile(loss, options);
  const auto parameters = model.parameters();
  text.next();
  std::vector<float> ids(x->values().begin(), x->values().end()), next(y->values().begin(), y->values().end());
  const double want = host::host_transformer_loss(model, ids, next);
  const float first = train();
  {
    const auto after = flat(parameters);
    std::ofstream(dir + "/" + args[0] + "-" + args[1] + ".bin", std::ios::binary)
        .write(reinterpret_cast<const char *>(after.data()), std::streamsize(after.size() * sizeof(float)));
  }
  std::cout << args[0] << ' ' << args[1] << ": step 1 loss " << first << ", host reference " << want
            << ", relative error " << std::abs(first - want) / want << '\n';
  for (int i = 2; i <= steps; ++i) {
    text.next();
    const float value = train();
    if (!std::isfinite(value)) throw std::runtime_error("non-finite loss");
    if (i == 10 || i == 100 || i == 500 || i == 1000 || i == steps)
      std::cout << args[0] << ' ' << args[1] << ": step " << i << " loss " << value << '\n';
  }
  set_compile_search(std::nullopt);
  CompileOptions host{Device::cpu()};
  host.graph = GraphCompileOptions{.schedule = ScheduleMode::Baseline};
  auto measure = Kernel::compile(loss, host);
  double total = 0;
  for (int i = 0; i < d.windows; ++i) {
    text.next();
    total += measure.run().at(0);
  }
  std::cout << args[0] << ' ' << args[1] << ": mean loss over the windows " << total / d.windows << '\n';
  return 0;
} catch (const std::exception &e) {
  std::cerr << "drift: " << e.what() << '\n';
  return 1;
}
