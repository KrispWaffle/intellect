#include "bench.hpp"
#include "../../examples/webgpu/stable_diffusion.hpp"
#include <array>
#include <utility>

namespace {
using TensorPtr = std::shared_ptr<Tensor>;
using Shapes = std::vector<std::pair<std::string, std::vector<int>>>;

Shapes unet_shapes(std::array<int, 4> channels, int context_width) {
  Shapes shapes;
  const int time = 4 * channels[0];
  auto add = [&](const std::string &name, std::vector<int> shape) { shapes.emplace_back(name, std::move(shape)); };
  auto with_bias = [&](const std::string &name, std::vector<int> shape) {
    add(name + ".bias", {shape[0]});
    add(name + ".weight", std::move(shape));
  };
  auto norm = [&](const std::string &name, int c) { with_bias(name, {c}); };
  auto resnet = [&](const std::string &p, int in, int out) {
    norm(p + "norm1", in);
    with_bias(p + "conv1", {out, in, 3, 3});
    with_bias(p + "time_emb_proj", {out, time});
    norm(p + "norm2", out);
    with_bias(p + "conv2", {out, out, 3, 3});
    if (in != out) with_bias(p + "conv_shortcut", {out, in, 1, 1});
  };
  auto transformer = [&](const std::string &p, int c) {
    norm(p + "norm", c);
    with_bias(p + "proj_in", {c, c, 1, 1});
    const std::string b = p + "transformer_blocks.0.";
    for (const char *n : {"norm1", "norm2", "norm3"}) norm(b + n, c);
    for (const char *n : {"attn1.to_q", "attn1.to_k", "attn1.to_v", "attn2.to_q"}) add(b + n + ".weight", {c, c});
    for (const char *n : {"attn2.to_k", "attn2.to_v"}) add(b + n + ".weight", {c, context_width});
    with_bias(b + "attn1.to_out.0", {c, c});
    with_bias(b + "attn2.to_out.0", {c, c});
    with_bias(b + "ff.net.0.proj", {8 * c, c});
    with_bias(b + "ff.net.2", {c, 4 * c});
    with_bias(p + "proj_out", {c, c, 1, 1});
  };
  with_bias("time_embedding.linear_1", {time, 2 * 160});
  with_bias("time_embedding.linear_2", {time, time});
  with_bias("conv_in", {channels[0], 4, 3, 3});
  int previous = channels[0];
  for (int i = 0; i < 4; ++i) {
    const std::string p = "down_blocks." + std::to_string(i) + ".";
    for (int j = 0; j < 2; ++j) {
      resnet(p + "resnets." + std::to_string(j) + ".", j ? channels[i] : previous, channels[i]);
      if (i < 3) transformer(p + "attentions." + std::to_string(j) + ".", channels[i]);
    }
    if (i < 3) with_bias(p + "downsamplers.0.conv", {channels[i], channels[i], 3, 3});
    previous = channels[i];
  }
  resnet("mid_block.resnets.0.", channels[3], channels[3]);
  transformer("mid_block.attentions.0.", channels[3]);
  resnet("mid_block.resnets.1.", channels[3], channels[3]);
  for (int i = 0; i < 4; ++i) {
    const std::string p = "up_blocks." + std::to_string(i) + ".";
    const int out = channels[3 - i], in = channels[std::max(2 - i, 0)];
    for (int j = 0; j < 3; ++j) {
      resnet(p + "resnets." + std::to_string(j) + ".", (j ? out : previous) + (j == 2 ? in : out), out);
      if (i > 0) transformer(p + "attentions." + std::to_string(j) + ".", out);
    }
    if (i < 3) with_bias(p + "upsamplers.0.conv", {out, out, 3, 3});
    previous = out;
  }
  norm("conv_norm_out", channels[0]);
  with_bias("conv_out", {4, channels[0], 3, 3});
  return shapes;
}

stable_diffusion::Weights random_weights(const Shapes &shapes) {
  nn::StateDict state;
  for (const auto &[name, shape] : shapes) {
    const bool scale = shape.size() == 1 && name.ends_with(".weight") && name.find("norm") != name.npos;
    state[name] = nn::normal(shape, scale ? 1 : 0, scale ? 0.1f : 0.02f);
  }
  return {std::move(state), "random UNet"};
}

double unet_step(bench::Run &run) {
  {
    const auto w = random_weights(unet_shapes({32, 32, 64, 64}, 16));
    const auto latent = nn::normal({1, 4, 8, 8}), t = tensor({1}, {500.0f}), context = nn::normal({2, 3, 16});
    const double alpha = 0.3, alpha_prev = 0.5, guidance = 7.5;
    const auto noise =
        Kernel::compile(stable_diffusion::unet(w, expand(latent, {2, 4, 8, 8}), t, context), Device::cpu()).run();
    const auto x = latent->values();
    std::vector<float> want(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
      const double e = noise[i] + guidance * (double(noise[x.size() + i]) - noise[i]);
      const double x0 = (x[i] - std::sqrt(1 - alpha) * e) / std::sqrt(alpha);
      want[i] = float(std::sqrt(alpha_prev) * x0 + std::sqrt(1 - alpha_prev) * e);
    }
    const auto kernel = Kernel::compile(
        stable_diffusion::diffusor(w, latent, t, context, tensor({1}, {float(alpha)}), tensor({1}, {float(alpha_prev)}),
                                   tensor({1}, {float(guidance)})),
        run.device());
    run.check("diffusor-32-channels-8x8", [&](std::span<float> out) { kernel.run_into(out); }, want, 2e-4f);
  }
  const auto w = random_weights(unet_shapes({320, 640, 1280, 1280}, 768));
  auto latent = nn::normal({1, 4, 64, 64}), t = tensor({1}, {981.0f}), alpha = tensor({1}, {0.0047f}),
       alpha_prev = tensor({1}, {0.0060f});
  const auto step = Kernel::compile(
      stable_diffusion::diffusor(w, latent, t, nn::normal({2, 77, 768}), alpha, alpha_prev, tensor({1}, {7.5f})),
      run.device());
  std::vector<float> out(latent->numel());
  return run.seconds(out, [&](std::span<float> o) {
    step.run_into(o);
    std::copy(o.begin(), o.end(), latent->values().begin());
  });
}

constexpr bench::Workload workloads[]{
    {"unet-step", "s", bench::Better::lower, unet_step, "webgpu"},
};
}

int main(int argc, char **argv) { return bench::main("diffusion", workloads, argc, argv); }
