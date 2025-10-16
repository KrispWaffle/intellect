#include "tensor.hpp"
#include "graph.hpp"

int ids = 0;
std::shared_ptr<Tensor> make_tensor(std::vector<int>&& shape, std::variant<float*, float> data) {
    return std::make_shared<Tensor>(std::move(shape),data);
}
//std::unique_ptr<ComputationGraph> Graph = std::make_unique<ComputationGraph>();
Tensor::Tensor(std::vector<int> shape_, std::variant<float*, float> data_) : shape(shape_),   src({}), op(Op::CONST) {
    strides.resize(shape.size());
    int stride = 1;
    for (int i = shape.size() - 1; i >= 0; i--) {
        strides[i] = stride;
        stride *= shape[i];
    }
    numel = stride;

    if(std::holds_alternative<float*>(data_)){
        std::get<float*>(data) = new float[numel];
        if (std::get<float*>(data) == nullptr) {
            throw std::bad_alloc();
        }
        op = Op::ARRAY;
    }else if(std::holds_alternative<float>(data_)){
        data = std::get<float>(data_);
    }else{
        std::cout << "ERROR operation type not supported " << static_cast<int>(op) << "\n";
        throw std::bad_variant_access();
    }
    
    id = ids++;
    
    //Graph->computation.push_back(shared_from_this());
}


std::shared_ptr<Tensor> Tensor::add(const std::shared_ptr<Tensor> &other)
{
    auto x = std::make_shared<Tensor>(shape, data);
    x->op = Op::ADD;
    x->src.push_back(shared_from_this());
    x->src.push_back(other);
    return x;
}

std::shared_ptr<Tensor> Tensor::mul(const std::shared_ptr<Tensor>& other) {
    auto x = std::make_shared<Tensor>(shape,data);
    x->op = Op::MUL;
    x->src.push_back(shared_from_this());
    x->src.push_back(other);
    return x;
}            

std::shared_ptr<Tensor> Tensor::div(const std::shared_ptr<Tensor>& other) {
    auto x = std::make_shared<Tensor>(shape,data);
    x->op = Op::DIV;
    x->src.push_back(shared_from_this());
    x->src.push_back(other);
    return x;
}

std::shared_ptr<Tensor> Tensor::sub(const std::shared_ptr<Tensor>& other) {
    auto x = std::make_shared<Tensor>(shape,data);
    x->op = Op::SUB;
    x->src.push_back(shared_from_this());
    x->src.push_back(other);
    return x;
}

std::shared_ptr<Tensor> Tensor::store(const std::shared_ptr<Tensor> &other)
{
    auto x =  std::make_shared<Tensor>(shape,data);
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

/*
std::shared_ptr<Tensor> Tensor::operator=(const std::shared_ptr<Tensor> &other)
{

    return shared_from_this()->store(other);
}
*/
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

