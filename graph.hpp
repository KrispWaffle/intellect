#ifndef GRAPH_HPP
#define GRAPH_HPP

#include <vector>
#include <memory>
#include <tuple>

enum class Op;
struct Tensor;

class ComputationGraph {
public:
    std::vector<std::tuple<Op, std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>> computation;
    
    void add_computation(Op op, std::shared_ptr<Tensor> a, std::shared_ptr<Tensor> b);
    size_t size() const;
    void clear();
    void print() const;
};

#endif