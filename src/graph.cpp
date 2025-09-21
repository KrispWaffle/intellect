#include "graph.hpp"
#include "tensor.hpp"
#include <iostream>
#include <chrono>
#include <thread>


size_t ComputationGraph::size() const {
    return computation.size();
}

void ComputationGraph::clear() {
    computation.clear();
}

int ComputationGraph::print() const {
    std::this_thread::sleep_for(std::chrono::seconds(3));
    std::cout << "\r";
    for (const auto& comp : computation) {
        std::cout << "Op: " << static_cast<int>(comp->op) 
                  << ", Tensor1 ID: " << comp->id
                  << ", Tensor2 ID: " << comp->id << std::endl;
    }
    return 0;
}
