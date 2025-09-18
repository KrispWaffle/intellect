#include <iostream>
#include <vector>
#include <memory>

enum class Op { ADD, SUB, DIV, MUL };

struct Tensor : std::enable_shared_from_this<Tensor> {
    std::vector<int> shape;
    std::vector<int> strides;   
    void* data;
    std::vector<std::shared_ptr<Tensor>> src;
    Op op;

    Tensor(std::vector<int> shape_) : shape(shape_) {
        strides.resize(shape.size());
        int stride = 1;
        for (int i = shape.size() - 1; i >= 0; i--) {
            strides[i] = stride;
            stride *= shape[i];
        }
        int numel = stride;
        data = malloc(numel * sizeof(float));
    }

    std::shared_ptr<Tensor> add(const std::shared_ptr<Tensor>& other) {
        auto x = std::make_shared<Tensor>(shape);
        x->op = Op::ADD;
        x->src.push_back(shared_from_this());
        x->src.push_back(other);
        return x;
    }
    std::shared_ptr<Tensor> mul(const std::shared_ptr<Tensor>& other) {
        auto x = std::make_shared<Tensor>(shape);
        x->op = Op::MUL;
        x->src.push_back(shared_from_this());
        x->src.push_back(other);
        return x;
    }

    ~Tensor() { free(data); }
};
std::shared_ptr<Tensor> operator+(const std::shared_ptr<Tensor>& a, const std::shared_ptr<Tensor>& b) {
    return a->add(b);
}
std::shared_ptr<Tensor> operator*(const std::shared_ptr<Tensor>& a, const std::shared_ptr<Tensor>& b) {
    return a->mul(b);
}
void print_graph(const std::shared_ptr<Tensor>& t, int depth = 0) {
    std::string indent(depth*2, ' ');
    std::cout << indent << "Tensor op=" << static_cast<int>(t->op) << "\n";
    for (auto& s : t->src) {
        print_graph(s, depth+1);
    }
}

int main() {
    auto a = std::make_shared<Tensor>(std::vector<int>{2,3});
    auto b = std::make_shared<Tensor>(std::vector<int>{2,3});
    auto H = a+b*b;
    print_graph(H);
}
