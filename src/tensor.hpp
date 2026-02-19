#ifndef Tensor_HPP
#define Tensor_HPP

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <future>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <thread>
#include <variant>
#include <vector>

class ComputationGraph;
struct IOp;
typedef std::shared_ptr<IOp> IOpPtr;

enum class Op {
  ADD,
  SUB,
  DIV,
  MUL,
  CONST,
  STORE,
  BUFFER,
  ARRAY,
  DEFINE_GLOBAL,
  LOAD,
  LOOP,
  ENDLOOP,
  DEFINE_ACC
};
enum class genType{
  LLVM,
  C,
  ASM
};
struct Tensor;

extern int ids;

struct Tensor : std::enable_shared_from_this<Tensor> {
  std::vector<int> shape;
  std::vector<int> strides;
  std::variant<float *, float> data;
  int id;
  std::vector<std::shared_ptr<Tensor>> src;
  Op op;
  int numel;
  float const_value = 0;
  Tensor(std::vector<int> shape_, std::vector<float> data_);
  Tensor(float data_);

  std::shared_ptr<Tensor> add(const std::shared_ptr<Tensor> &other);
  std::shared_ptr<Tensor> mul(const std::shared_ptr<Tensor> &other);
  std::shared_ptr<Tensor> div(const std::shared_ptr<Tensor> &other);
  std::shared_ptr<Tensor> sub(const std::shared_ptr<Tensor> &other);
  std::shared_ptr<Tensor> store(const std::shared_ptr<Tensor> &other);
  void render(genType type = genType::C);
  void print_data();
  Tensor(const Tensor &other) = delete;

  ~Tensor();
};

std::shared_ptr<Tensor> tensor(std::vector<int> shape,
                               std::initializer_list<float> values);
std::shared_ptr<Tensor> tensor(float value);
std::shared_ptr<Tensor> operator+(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b);
std::shared_ptr<Tensor> operator*(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b);
std::shared_ptr<Tensor> operator-(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b);
std::shared_ptr<Tensor> operator/(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b);

#endif