#ifndef INTELLECT_EXAMPLES_TRANSFORMER_HPP
#define INTELLECT_EXAMPLES_TRANSFORMER_HPP
#include "intellect.hpp"
#include <memory>
#include <numeric>
#include <string>
#include <vector>

namespace transformer
{
  using T = std::shared_ptr<Tensor>;
  inline const std::string corpus =
      "the cat sat on the mat.\n"
      "the dog sat on the log.\n"
      "a cat and a dog ran to the mat.\n"
      "the dog saw the cat on the log.\n"
      "a small cat sat by a big dog.\n";

  struct Config
  {
    int context = 16, width = 32, heads = 2, layers = 2;
  };

  struct Block : nn::Module
  {
    std::shared_ptr<nn::MultiheadAttention> self_attn;
    std::shared_ptr<nn::Linear> linear1, linear2;
    std::shared_ptr<nn::LayerNorm> norm1, norm2;
    Block(int width, int heads)
        : self_attn(register_module("self_attn", std::make_shared<nn::MultiheadAttention>(width, heads))),
          linear1(register_module("linear1", std::make_shared<nn::Linear>(width, 4 * width))),
          linear2(register_module("linear2", std::make_shared<nn::Linear>(4 * width, width))),
          norm1(register_module("norm1", std::make_shared<nn::LayerNorm>(width))),
          norm2(register_module("norm2", std::make_shared<nn::LayerNorm>(width)))
    {
    }
    T forward(const T &x) const
    {
      auto n = norm1->forward(x);
      auto attended = x + self_attn->forward(n, n, n, nullptr, true);
      return attended + linear2->forward(relu(linear1->forward(norm2->forward(attended))));
    }
  };

  struct Transformer : nn::Module
  {
    std::shared_ptr<nn::Embedding> token, position;
    std::vector<std::shared_ptr<Block>> blocks;
    std::shared_ptr<nn::LayerNorm> norm;
    std::shared_ptr<nn::Linear> output;
    T positions;
    Transformer(int vocab, const Config &c)
        : token(register_module("token", std::make_shared<nn::Embedding>(vocab, c.width))),
          position(register_module("position", std::make_shared<nn::Embedding>(c.context, c.width)))
    {
      for (int l = 0; l < c.layers; ++l)
        blocks.push_back(register_module("block" + std::to_string(l), std::make_shared<Block>(c.width, c.heads)));
      norm = register_module("norm", std::make_shared<nn::LayerNorm>(c.width));
      output = register_module("output", std::make_shared<nn::Linear>(c.width, vocab));
      std::vector<float> ids(c.context);
      std::iota(ids.begin(), ids.end(), 0.0f);
      positions = tensor({c.context}, ids);
    }
    T forward(const T &tokens) const
    {
      auto x = token->forward(tokens) + position->forward(positions);
      for (const auto &block : blocks)
        x = block->forward(x);
      return output->forward(norm->forward(x));
    }
  };
}

#endif
