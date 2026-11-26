// The matmul stages real training programs run on CUDA under Default, and
// which of their operands each reads through a transposed view in place
// (card #146). It plans the loss and every parameter's gradient as one
// program, as Optimizer::compile does, and prints one CSV row per matmul
// stage; nothing runs on the GPU.
//
//   intellect programs.cpp > programs.csv
//
// Columns: program, the stage's batch, M, K and N, left and right (view: a
// transposed view read in place; copy: a transposed view stored by an
// earlier stage; stored: any other stored value), the stage's schedule and
// reason.
#include "intellect.hpp"
#include "compiler/program_plan.hpp"
#include "compiler/schedule_internal.hpp"
#include "../../examples/training/mnist.hpp"
#include "../../examples/training/transformer.hpp"
#include <iostream>
#include <string>
#include <vector>

namespace {
using program_detail::ProgramPlan;
using program_detail::ValueId;

// The op of the stage that writes value id, or nullptr for an input.
const IOp *producer(const ProgramPlan &plan, ValueId id) {
  for (const auto &stage : plan.stages)
    for (const auto &binding : stage.kernel.bindings)
      if (binding.role == BufferRole::Output && stage.binding_values[binding.argument_index] == id)
        return stage.kernel.plan.root.get();
  return nullptr;
}

// view: a transposed view the stage reads in place; copy: a value an earlier
// stage wrote by permuting another; stored: any other value.
const char *operand_kind(const ProgramPlan &plan, const program_detail::ProgramStage &stage,
                         const IOpPtr &operand) {
  if (schedule_detail::transposed_view(operand))
    return "view";
  if (!schedule_detail::is_leaf(*operand))
    return "stored";
  for (const auto &binding : stage.kernel.bindings)
    if (binding.role == BufferRole::Input && binding.input == operand->tensor) {
      const IOp *op = producer(plan, stage.binding_values[binding.argument_index]);
      return op && op->op == Op::PERMUTE ? "copy" : "stored";
    }
  return "stored";
}

void list(const std::string &program, const TensorPtr &loss, const std::vector<TensorPtr> &parameters) {
  auto outputs = gradients(loss, parameters);
  outputs.insert(outputs.begin(), loss);
  const auto plan = program_detail::plan_program(outputs, GenerateOptions{genType::CUDA});
  for (const auto &stage : plan.stages)
    for (const auto &s : stage.kernel.plan.stages) {
      if (!s.compute || s.compute->op != Op::MATMUL)
        continue;
      const auto &a = s.compute->src[0]->shape, &b = s.compute->src[1]->shape;
      if (a.size() < 2 || b.size() < 2)
        continue;
      const int m = a[a.size() - 2], k = a.back(), n = b.back();
      size_t batch = 1;
      for (int d : s.value->shape)
        batch *= size_t(d);
      batch /= size_t(m) * size_t(n);
      std::cout << program << ',' << batch << ',' << m << ',' << k << ',' << n << ','
                << operand_kind(plan, stage, s.compute->src[0]) << ','
                << operand_kind(plan, stage, s.compute->src[1]) << ",\"" << schedule_text(s.schedule)
                << "\",\"" << s.reason << "\"\n";
    }
}

void mnist_mlp(int batch) {
  nn::manual_seed(0);
  auto model = mnist::mlp();
  auto x = zeros({batch, 1, 28, 28}); // an input array, as train() binds batches into
  std::vector<float> labels(static_cast<size_t>(batch));
  for (int i = 0; i < batch; ++i)
    labels[size_t(i)] = float(i % 10);
  auto loss = nn::sparse_categorical_crossentropy(model.forward(flatten(x, 1)), tensor({batch}, labels));
  list("mnist-b" + std::to_string(batch), loss, model.parameters());
}

// An MLP whose input is a 2D array, so the first layer's weight gradient
// x^T dY reads x through a transposed view: mnist's layers without its
// flatten, and the MLP card #107 added.
void mlp_2d(int batch, int in, int hidden, int out) {
  nn::manual_seed(0);
  nn::Sequential model{std::make_shared<nn::Linear>(in, hidden), relu, std::make_shared<nn::Linear>(hidden, out)};
  auto x = zeros({batch, in});
  auto loss = nn::mse_loss(model.forward(x), zeros({batch, out}));
  list("mlp2d-b" + std::to_string(batch) + "-" + std::to_string(in) + "-" + std::to_string(hidden) + "-" +
           std::to_string(out),
       loss, model.parameters());
}

// examples/training/transformer.cpp's model and loss, at its defaults and
// at larger sizes.
void transformer_lm(int context, int width, int heads, int layers) {
  nn::manual_seed(7);
  const int vocab = 20;
  transformer::Config config{context, width, heads, layers};
  transformer::Transformer model(vocab, config);
  std::vector<float> ids(static_cast<size_t>(context)), next(static_cast<size_t>(context));
  for (int t = 0; t < context; ++t)
    ids[size_t(t)] = float(t % vocab), next[size_t(t)] = float((t + 1) % vocab);
  auto loss = nn::sparse_categorical_crossentropy(model.forward(tensor({context}, ids)), tensor({context}, next));
  list("transformer-c" + std::to_string(context) + "-w" + std::to_string(width) + "-h" + std::to_string(heads) +
           "-l" + std::to_string(layers),
       loss, model.parameters());
}
} // namespace

int main() {
  std::cout << "program,batch,m,k,n,left,right,schedule,reason\n";
  mnist_mlp(4);
  mnist_mlp(128);
  for (int batch : {32, 128, 512})
    mlp_2d(batch, 784, 128, 10);
  mlp_2d(256, 64, 1024, 64);
  transformer_lm(16, 32, 2, 2);
  transformer_lm(256, 64, 4, 1);
  transformer_lm(512, 256, 8, 1);
  transformer_lm(1024, 512, 8, 1);
  return 0;
}
