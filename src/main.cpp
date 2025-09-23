#include <iostream>
#include <vector>
#include <memory>
#include "tensor.hpp"
#include "graph.hpp"

int main() {
    auto a = std::make_shared<Tensor>(std::vector<int>{2,3});
    auto b = std::make_shared<Tensor>(std::vector<int>{2,3});
    auto c = std::make_shared<Tensor>(std::vector<int>{2,3});
    auto h = a->mul(b);

    h->compute();
    
}   

    