#include <iostream>
#include <vector>
#include <memory>
#include "tensor.hpp"
#include "graph.hpp"


void print_graph(const std::shared_ptr<Tensor>& t, int depth = 0) {
    std::string indent(depth*2, ' ');
    std::cout << indent << "Tensor op=" << static_cast<int>(t->op) << " id=" << t->id<< "\n";
    for (auto& s : t->src) {
        print_graph(s, depth+1);
    }
}

int main() {
    auto a = std::make_shared<Tensor>(std::vector<int>{2,3});
    auto b = std::make_shared<Tensor>(std::vector<int>{2,3});
    auto c = std::make_shared<Tensor>(std::vector<int>{2,3});
    
    auto H = a + b;
  
    H->compute();
 
}   

