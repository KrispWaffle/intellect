#ifndef INTELLECT_EXAMPLES_MNIST_HPP
#define INTELLECT_EXAMPLES_MNIST_HPP
#include "intellect.hpp"

namespace mnist {
inline nn::Sequential mlp() {
  return {std::make_shared<nn::Linear>(784, 128), relu, std::make_shared<nn::Linear>(128, 10)};
}
}

#endif
