#include "tensor.hpp"
#include <cstdlib>
int ids = 0;
std::unique_ptr<ComputationGraph> Graph = std::make_unique<ComputationGraph>();
Tensor::Tensor(std::vector<int> shape_) : shape(shape_), op(Op::CONST) {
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
    Graph->computation.push_back(x);
    return x;
}

std::shared_ptr<Tensor> Tensor::mul(const std::shared_ptr<Tensor>& other) {
    auto x = std::make_shared<Tensor>(shape);
    x->op = Op::MUL;
    x->src.push_back(shared_from_this());
    x->src.push_back(other);
    Graph->computation.push_back(x);
    return x;
}            

std::shared_ptr<Tensor> Tensor::div(const std::shared_ptr<Tensor>& other) {
    auto x = std::make_shared<Tensor>(shape);
    x->op = Op::DIV;
    x->src.push_back(shared_from_this());
    x->src.push_back(other);
    Graph->computation.push_back(x);
    return x;
}

std::shared_ptr<Tensor> Tensor::sub(const std::shared_ptr<Tensor>& other) {
    auto x = std::make_shared<Tensor>(shape);
    x->op = Op::SUB;
    x->src.push_back(shared_from_this());
    x->src.push_back(other);
    Graph->computation.push_back(x); 
    return x;
}

void Tensor::compute()
{
    std::reverse(Graph->computation.begin(), Graph->computation.end());

    IOpPtr root{};
    std::future<int> res = std::async(std::launch::async, [this, &root]() { root  = Graph->lower(Graph->computation[0]); return 0; });
    const char* base = "computing";
    int i =0;
    while(res.wait_for(std::chrono::milliseconds(500)) != std::future_status:: ready){
        int dots = i % 4;            
        std::cout << "\r" << base;   
        for (int j = 0; j < dots; j++) std::cout << ".";
        std::cout << "   ";         
        std::cout.flush();
        i++;
    }
 
 
    std::cout << Graph->pretty_print(root.get()) << "\n";
}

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
