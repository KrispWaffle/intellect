#ifndef Tensor_HPP
#define Tensor_HPP

#include <memory>
#include <vector>
#include <stdexcept>
#include <iostream>
#include <thread>
#include <chrono>
#include <future> 
#include <variant>
#include <cstdlib>
#include <cstring>

class ComputationGraph;

enum class Op { ADD, SUB, DIV, MUL, CONST, STORE,BUFFER,ARRAY};

struct Tensor;

extern int ids;

struct Tensor : std::enable_shared_from_this<Tensor> {
    std::vector<int> shape;
    std::vector<int> strides;   
    std::variant<float*, float>data;
    int id; 
    std::vector<std::shared_ptr<Tensor>> src;
    Op op;
    int numel;
    float const_value = 0;
    Tensor(std::vector<int> shape_, std::vector<float> data_);
    Tensor(float data_);

    std::shared_ptr<Tensor> add(const std::shared_ptr<Tensor>& other);
    std::shared_ptr<Tensor> mul(const std::shared_ptr<Tensor>& other);
    std::shared_ptr<Tensor> div(const std::shared_ptr<Tensor>& other);
    std::shared_ptr<Tensor> sub(const std::shared_ptr<Tensor>& other);
    std::shared_ptr<Tensor> store(const std::shared_ptr<Tensor>& other);
    void render();
    void print_data();
    Tensor(const Tensor& other) = delete;
    
    ~Tensor();
};

std::shared_ptr<Tensor> make_tensor(std::vector<int> shape, std::initializer_list<float> values);
std::shared_ptr<Tensor> make_tensor(float value);
std::shared_ptr<Tensor> operator+(const std::shared_ptr<Tensor>& a, const std::shared_ptr<Tensor>& b);
std::shared_ptr<Tensor> operator*(const std::shared_ptr<Tensor>& a, const std::shared_ptr<Tensor>& b);
std::shared_ptr<Tensor> operator-(const std::shared_ptr<Tensor>& a, const std::shared_ptr<Tensor>& b);
std::shared_ptr<Tensor> operator/(const std::shared_ptr<Tensor>& a, const std::shared_ptr<Tensor>& b);

#endif 