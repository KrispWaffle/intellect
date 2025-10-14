#ifndef GRAPH_HPP
#define GRAPH_HPP

#include <vector>
#include <memory>
#include <tuple>
#include <unordered_map>
#include <variant>

enum class Op;


enum class Dtype {
    FLOAT
};

struct Tensor;
struct IOp;
using IOpPtr = std::shared_ptr<IOp>;
using Args = std::variant<float, std::string, int>;
struct IOp {
    Op op;
    Dtype dtype;
    Args arg{
        "NONE"
    };            
    std::vector<IOpPtr> src{};    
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
    void optimize();
    void optimize2();
};

#endif