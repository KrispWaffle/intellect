// The stages two runs of stability.cpp selected differently: each pair of
// alternatives timed with Bench against the stage's requested plan in 20
// batches, as medians of their ratios to it.
//   intellect stage_ties.cpp > stage-ties.csv
#include "intellect.hpp"
#include "compiler/program_plan.hpp"
#include "runtime/schedule_search_internal.hpp"
#include <algorithm>
#include <iostream>
#include <numeric>
namespace {
using T = std::shared_ptr<Tensor>;
#include "transformer_model.inc"
StageSchedule parse(const std::string &text) {
  StageSchedule s;
  if (text == "scalar") return s;
  size_t at = 0;
  while (at < text.size()) {
    size_t end = text.find('+', at); if (end == std::string::npos) end = text.size();
    std::string t = text.substr(at, end - at); at = end + 1;
    const auto open = t.find('('), comma = t.find(','), close = t.find(')');
    const std::string kind = t.substr(0, open);
    const TransformKind k = kind == "split" ? TransformKind::Split : kind == "unroll" ? TransformKind::Unroll : TransformKind::Group;
    s.transforms.push_back({k, std::stoi(t.substr(open + 1, comma - open - 1)), std::stoi(t.substr(comma + 1, close - comma - 1))});
  }
  return s;
}
}
int main() {
  nn::manual_seed(7);
  constexpr int vocab = 24, context = 16;
  Transformer model(vocab, context, 32, 2, 1);
  std::vector<float> ids(context), next(context);
  for (int t = 0; t < context; ++t) { ids[t] = float((t * 5) % vocab); next[t] = float((t * 5 + 5) % vocab); }
  auto x = tensor({context}, ids), y = tensor({context}, next);
  auto logits = model.forward(x);
  auto loss = nn::sparse_categorical_crossentropy(logits, y);
  struct Case { const char *kernel; size_t stage; std::string a, b; };
  std::vector<Case> cases = {
    {"predict", 3, "unroll(0,8)", "unroll(0,2)"}, {"predict", 29, "scalar", "unroll(0,2)"},
    {"predict", 34, "group(1,4)", "group(1,8)"}, {"predict", 40, "unroll(0,2)", "scalar"},
    {"loss", 8, "group(1,8)", "group(1,4)"}, {"loss", 39, "split(0,32)+unroll(0,2)+unroll(2,32)", "unroll(0,32)+unroll(0,2)"},
    {"loss", 49, "scalar", "unroll(0,2)"}, {"loss", 51, "unroll(0,16)", "unroll(0,2)"}, {"loss", 54, "group(1,2)", "scalar"}};
  std::cout << "kernel,stage,requested,a,b,ms,a/requested,b/requested\n";
  for (const auto &c : cases) {
    GenerateOptions o{Backend::C};
    auto g = generate(std::string(c.kernel) == "loss" ? loss : logits, o);
    auto program = program_detail::kernel_program(g.plan, o);
    auto stage = program.stages[c.stage].kernel;
    // inputs from earlier stages: run them as kernels.
    std::vector<std::shared_ptr<const Tensor>> held(program.values.size());
    std::vector<size_t> producer(program.values.size(), 0);
    for (size_t s = 0; s < program.stages.size(); ++s) producer[program.stages[s].binding_values.back()] = s;
    std::function<std::shared_ptr<const Tensor>(size_t)> value = [&](size_t id) -> std::shared_ptr<const Tensor> {
      if (held[id]) return held[id];
      if (program.values[id].input) return held[id] = program.values[id].input;
      auto &st = program.stages[producer[id]];
      auto k = st.kernel;
      for (size_t i = 0; i < k.bindings.size(); ++i)
        if (k.bindings[i].role == BufferRole::Input) {
          auto v = value(st.binding_values[i]);
          k.plan.buffer_specs[i].source->tensor = v; k.bindings[i].input = v;
        }
      return held[id] = tensor(program.values[id].shape, Kernel::compile(k, Device::cpu()).run());
    };
    for (size_t i = 0; i < stage.bindings.size(); ++i)
      if (stage.bindings[i].role == BufferRole::Input) {
        auto v = value(program.stages[c.stage].binding_values[i]);
        stage.plan.buffer_specs[i].source->tensor = v; stage.bindings[i].input = v;
      }
    schedule_search_detail::Bench bench(stage, Device::cpu(), [] { return false; });
    KernelPlan pa = stage.plan, pb = stage.plan;
    pa.stages[0].schedule = parse(c.a); pb.stages[0].schedule = parse(c.b);
    std::vector<double> ra, rb, req;
    for (int r = 0; r < 20; ++r) {
      auto t = bench.measure({stage.plan, pa, pb});
      req.push_back(*t[0]); ra.push_back(*t[1] / *t[0]); rb.push_back(*t[2] / *t[0]);
    }
    auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    std::cout << c.kernel << ',' << c.stage << ',' << schedule_text(stage.plan.stages[0].schedule) << ",\"" << c.a << "\",\"" << c.b << "\","
              << med(req) << ',' << med(ra) << ',' << med(rb) << std::endl;
  }
}
