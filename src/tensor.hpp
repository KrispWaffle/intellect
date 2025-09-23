#ifndef Tensor_HPP
#define Tensor_HPP
#include "graph.hpp"
#include <memory>
#include <vector>
#include <stdexcept>
#include <iostream>
#include <thread>
#include <chrono>
#include <future>
enum class Op { ADD, SUB, DIV, MUL, CONST};

struct Tensor;

extern int ids;
class ComputationGraph;
struct Tensor : std::enable_shared_from_this<Tensor> {
    std::vector<int> shape;
    std::vector<int> strides;   
    float* data;
    int id; 
    std::vector<std::shared_ptr<Tensor>> src;
    Op op;
    int numel;
    float const_value =0;
    Tensor(std::vector<int> shape_);

    std::shared_ptr<Tensor> add(const std::shared_ptr<Tensor>& other);
    std::shared_ptr<Tensor> mul(const std::shared_ptr<Tensor>& other);
    std::shared_ptr<Tensor> div(const std::shared_ptr<Tensor>& other);
    std::shared_ptr<Tensor> sub(const std::shared_ptr<Tensor>& other);
    void compute();
    Tensor(const Tensor& other) = delete;
    Tensor& operator=(const Tensor& other) = delete;
    
    ~Tensor();
};

std::shared_ptr<Tensor> operator+(const std::shared_ptr<Tensor>& a, const std::shared_ptr<Tensor>& b);
std::shared_ptr<Tensor> operator*(const std::shared_ptr<Tensor>& a, const std::shared_ptr<Tensor>& b);
std::shared_ptr<Tensor> operator-(const std::shared_ptr<Tensor>& a, const std::shared_ptr<Tensor>& b);
std::shared_ptr<Tensor> operator/(const std::shared_ptr<Tensor>& a, const std::shared_ptr<Tensor>& b);

#endif 