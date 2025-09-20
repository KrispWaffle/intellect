#include "tensor.hpp"
#include <cstdlib>

int ids = 0;

Tensor::Tensor(std::vector<int> shape_) : shape(shape_), op(Op::ADD) {
    strides.resize(shape.size());
    int stride = 1;
    for (int i = shape.size() - 1; i >= 0; i--) {
        strides[i] = stride;
        stride *= shape[i];
    }
    numel = stride;
    data = malloc(numel * sizeof(float));
    if (data == nullptr) {
        throw std::bad_alloc();
    }
    id = ids++;
}

std::shared_ptr<Tensor> Tensor::add(const std::shared_ptr<Tensor>& other) {
    auto x = std::make_shared<Tensor>(shape);
    x->op = Op::ADD;
    x->src.push_back(shared_from_this());
    x->src.push_back(other);
    return x;
}

std::shared_ptr<Tensor> Tensor::mul(const std::shared_ptr<Tensor>& other) {
    auto x = std::make_shared<Tensor>(shape);
    x->op = Op::MUL;
    x->src.push_back(shared_from_this());
    x->src.push_back(other);
    return x;
}

std::shared_ptr<Tensor> Tensor::div(const std::shared_ptr<Tensor>& other) {
    auto x = std::make_shared<Tensor>(shape);
    x->op = Op::DIV;
    x->src.push_back(shared_from_this());
    x->src.push_back(other);
    return x;
}

std::shared_ptr<Tensor> Tensor::sub(const std::shared_ptr<Tensor>& other) {
    auto x = std::make_shared<Tensor>(shape);
    x->op = Op::SUB;
    x->src.push_back(shared_from_this());
    x->src.push_back(other);
    return x;
}

// Destructor implementation
Tensor::~Tensor() { 
    if (data != nullptr) {
        free(data); 
    }
}

// Operator overloading implementations
std::shared_ptr<Tensor> operator+(const std::shared_ptr<Tensor>& a, const std::shared_ptr<Tensor>& b) {
    return a->add(b);
}

std::shared_ptr<Tensor> operator*(const std::shared_ptr<Tensor>& a, const std::shared_ptr<Tensor>& b) {
    return a->mul(b);
}

std::shared_ptr<Tensor> operator-(const std::shared_ptr<Tensor>& a, const std::shared_ptr<Tensor>& b) {
    return a->sub(b);
}

std::shared_ptr<Tensor> operator/(const std::shared_ptr<Tensor>& a, const std::shared_ptr<Tensor>& b) {
    return a->div(b);
}
