#ifndef GRAPH_HPP
#define GRAPH_HPP

#include <vector>
#include <memory>
#include <tuple>

enum class Op;
struct Tensor;

class ComputationGraph {
public:
    std::vector<std::shared_ptr<Tensor>> computation;
    

    size_t size() const;
    void clear();
    int print() const;
};

#endif