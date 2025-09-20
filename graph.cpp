#include "graph.hpp"
#include "tensor.hpp"
#include <iostream>

void ComputationGraph::add_computation(Op op, std::shared_ptr<Tensor> a, std::shared_ptr<Tensor> b) {
    computation.emplace_back(op, a, b);
}

size_t ComputationGraph::size() const {
    return computation.size();
}

void ComputationGraph::clear() {
    computation.clear();
}

void ComputationGraph::print() const {
    for (const auto& comp : computation) {
        std::cout << "Op: " << static_cast<int>(std::get<0>(comp)) 
                  << ", Tensor1 ID: " << std::get<1>(comp)->id
                  << ", Tensor2 ID: " << std::get<2>(comp)->id << std::endl;
    }
}
