#include "tensor.hpp"
#include "graph.hpp"

int ids = 0;
std::shared_ptr<Tensor> tensor(float value) {
    return std::make_shared<Tensor>(value);
}
std::shared_ptr<Tensor> tensor(std::vector<int> shape, std::initializer_list<float> values) {
    return std::make_shared<Tensor>(shape, std::vector<float>(values));
}

Tensor::Tensor(float data_) :  src({}), op(Op::CONST) {
    data = data_;
    id = ids++;


}

Tensor::Tensor(std::vector<int> shape_, std::vector<float> data_)
    : shape(shape_), op(Op::ARRAY)
{
    strides.resize(shape.size());
    int stride = 1;
    for (int i = shape.size() - 1; i >= 0; i--) {
        strides[i] = stride;
        stride *= shape[i];
    }
    numel = stride;
    if (data_.size() != numel) {
       
        throw std::runtime_error("Tensor data size does not match shape");
    }

    data = new float[numel];
    std::copy(data_.begin(), data_.end(), std::get<float*>(data));
    id = ids++;
  
}
static std::vector<float> copy_data_from_variant(const std::variant<float*, float>& data, int numel) {
    std::vector<float> copy;

    if (std::holds_alternative<float*>(data)) {
        float* ptr = std::get<float*>(data);
        copy.assign(ptr, ptr + numel);
    } else {
        copy = { std::get<float>(data) };
    }

    return copy;
}

std::shared_ptr<Tensor> make_binary_op(Op opcode, std::shared_ptr<Tensor> lhs, std::shared_ptr<Tensor> rhs) {
    std::vector<int> out_shape;
    if (lhs->shape.size() >= rhs->shape.size()) {
        out_shape = lhs->shape; 
    } else {
        out_shape = rhs->shape;
    }

    auto res = std::make_shared<Tensor>(0.0f); 
    res->shape = out_shape; 
    res->op = opcode;
    res->src = { lhs, rhs };
    

    return res;
}

std::shared_ptr<Tensor> Tensor::add(const std::shared_ptr<Tensor>& other) {
    return make_binary_op(Op::ADD, shared_from_this(), other);
}

std::shared_ptr<Tensor> Tensor::sub(const std::shared_ptr<Tensor>& other) {
    return make_binary_op(Op::SUB, shared_from_this(), other);
}
std::shared_ptr<Tensor> Tensor::div(const std::shared_ptr<Tensor>& other) {
    return make_binary_op(Op::DIV, shared_from_this(), other);
}

std::shared_ptr<Tensor> Tensor::mul(const std::shared_ptr<Tensor>& other) {
    return make_binary_op(Op::MUL, shared_from_this(), other);
}
/*

std::shared_ptr<Tensor> Tensor::add(const std::shared_ptr<Tensor>& other) {
    bool is_other_scalar = (other->op == Op::CONST && op != Op::ARRAY);
    bool is_self_scalar  = (op == Op::CONST && other->op != Op::ARRAY);
    if(is_other_scalar || is_self_scalar){
        auto x = std::make_shared<Tensor>(std::get<float>(other->data));
        x->op = Op::ADD;
        x->src = {shared_from_this(), other};
        return x;
    }
    auto x = std::make_shared<Tensor>(shape, copy_data_from_variant(data, numel));
    x->op = Op::ADD;
    x->src = {shared_from_this(), other};
    return x;
}

std::shared_ptr<Tensor> Tensor::mul(const std::shared_ptr<Tensor>& other) {
    bool is_other_scalar = (other->op == Op::CONST && op != Op::ARRAY);
    bool is_self_scalar  = (op == Op::CONST && other->op != Op::ARRAY);
    if(is_other_scalar || is_self_scalar){
        auto x = std::make_shared<Tensor>(std::get<float>(other->data));
        x->op = Op::MUL;
        x->src = {shared_from_this(), other};
        return x;
    }
    auto x = std::make_shared<Tensor>(shape, copy_data_from_variant(data, numel));
    x->op = Op::MUL;
    x->src = {shared_from_this(), other};
    return x;
}

std::shared_ptr<Tensor> Tensor::div(const std::shared_ptr<Tensor>& other) {
    bool is_other_scalar = (other->op == Op::CONST && op != Op::ARRAY);
    bool is_self_scalar  = (op == Op::CONST && other->op != Op::ARRAY);
    if(is_other_scalar || is_self_scalar){
        auto x = std::make_shared<Tensor>(std::get<float>(other->data));
        x->op = Op::DIV;
        x->src = {shared_from_this(), other};
        return x;
    }
    auto x = std::make_shared<Tensor>(shape, copy_data_from_variant(data, numel));
    x->op = Op::DIV;
    x->src = {shared_from_this(), other};
    return x;
}

std::shared_ptr<Tensor> Tensor::sub(const std::shared_ptr<Tensor>& other) {
    bool is_other_scalar = (other->op == Op::CONST && op != Op::ARRAY);
    bool is_self_scalar  = (op == Op::CONST && other->op != Op::ARRAY);
    if(is_other_scalar || is_self_scalar){
        auto x = std::make_shared<Tensor>(std::get<float>(other->data));
        x->op = Op::SUB;
        x->src = {shared_from_this(), other};
        return x;
    }
    auto x = std::make_shared<Tensor>(shape, copy_data_from_variant(data, numel));
    x->op = Op::SUB;
    x->src = {shared_from_this(), other};
    return x;
}
// FIX 
std::shared_ptr<Tensor> Tensor::store(const std::shared_ptr<Tensor>& other) {
    if(op  == Op::CONST && other->op == Op::CONST){
        auto x = std::make_shared<Tensor>(std::get<float>(other->data));
        x->op = Op::STORE;
        x->src.push_back(shared_from_this());
        x->src.push_back(other);
        return x;
    }
    auto x = std::make_shared<Tensor>(shape, copy_data_from_variant(data, numel));
    x->op = Op::STORE;
    x->src = {shared_from_this(), other};
    return x;
}
    */
/*
Renders the ast 
*/
void Tensor::render()
{
    ComputationGraph cg; 
    auto root = cg.lower(shared_from_this());
    const char* noopt = std::getenv("NOOPT");
    if(noopt && std::strcmp(noopt, "TRUE") == 0){
        std::cout << cg.pretty_print(root.get()) << std::endl;
        return;
    }else{
        cg.optimize(root);
        std::cout << cg.pretty_print(root.get()) << std::endl;
    }
    

}

void Tensor::print_data()
{
    if(std::holds_alternative<float*>(data)){
        for(int i = 0; i<numel; i++){
            std::cout << std::get<float*>(data)[i] << "\n";
        }
    }
}

Tensor::~Tensor() {
    if(std::holds_alternative<float*>(data)){
        if (std::get<float*>(data) != nullptr ) {
        delete[] std::get<float*>(data); 
    }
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

