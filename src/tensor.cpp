#include "tensor.hpp"
#include "graph.hpp"
#include <cstdlib>
int ids = 0;
std::shared_ptr<Tensor> make_tensor(std::vector<int>&& shape) {
    return std::make_shared<Tensor>(std::move(shape));
}
//std::unique_ptr<ComputationGraph> Graph = std::make_unique<ComputationGraph>();
Tensor::Tensor(std::vector<int> shape_) : shape(shape_), op(Op::CONST), src({}) {
    strides.resize(shape.size());
    int stride = 1;
    for (int i = shape.size() - 1; i >= 0; i--) {
        strides[i] = stride;
        stride *= shape[i];
    }
    numel = stride;
    data = new float[numel];
    if (data == nullptr) {
        throw std::bad_alloc();
    }
    id = ids++;
    
    //Graph->computation.push_back(shared_from_this());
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

std::shared_ptr<Tensor> Tensor::store(const std::shared_ptr<Tensor> &other)
{
    auto x =  std::make_shared<Tensor>(other->shape);
    x->op = Op::STORE;
    return x;
}




/*
Renders the ast 
*/
void Tensor::render()
{
    ComputationGraph cg; 
    auto root = cg.lower(shared_from_this());
    cg.optimize();
    std::cout << cg.pretty_print(root.get()) << std::endl;
}

/*
std::shared_ptr<Tensor> Tensor::operator=(const std::shared_ptr<Tensor> &other)
{

    return shared_from_this()->store(other);
}
*/
Tensor::~Tensor() { 
    if (data != nullptr) {
        delete[] data; 
    }
}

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

