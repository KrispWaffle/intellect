#ifndef GRAPH_HPP
#define GRAPH_HPP

#include <vector>
#include <memory>
#include <tuple>
#include <unordered_map>
enum class Op;
enum class Dtype{
    FLOAT
};
struct Tensor;
struct IOp;
using IOpPtr = std::shared_ptr<IOp>;
struct IOp {
    Op op;
    Dtype dtype;
    std::string arg;             // keep arg simple (can store a name, number as string, etc)
    std::vector<IOpPtr> src;     // children
    std::string name;            // optional: for debugging/pretty_print-print
};

class ComputationGraph {
public:
    std::vector<std::shared_ptr<Tensor>> computation;
    std::unordered_map<int, IOpPtr> lowered;
    size_t size() const;
    void clear();
    int print(const std::shared_ptr<Tensor> &t, int depth=0);  
    IOpPtr lower(const std::shared_ptr<Tensor> &t);
    void render();
    std::string pretty_print(IOp *root);
    std::string pretty_print(IOp *x, std::unordered_map<IOp *, std::tuple<int, int, bool>> &cache, int d);
  
};

#endif