#include "intellect.hpp"
#include <iostream>
#include <vector>
#include <fstream>

void run_neuron_example() {
  std::cout << "=== Example: Neuron Forward Pass (x * w + b) ===" << std::endl;

  // x = [1.5, 2.0, 3.5]
  auto inputs = tensor({3}, {1.5f, 2.0f, 3.5f});

  // w = [0.5, 0.1, -0.5]
  auto weights = tensor({3}, {0.5f, 0.1f, -0.5f});

  // b = [0.1, 0.1, 0.1]
  auto bias = tensor({3}, {0.1f, 0.1f, 0.1f});

  auto weighted_sum = inputs * weights;
  auto output = weighted_sum + bias;

  ComputationGraph cg;
  
  auto ir_root = cg.lower(output);
  cg.optimize(ir_root);

  std::cout << "\n[1] Optimized IR:" << std::endl;
  output->render();

  Linearizer lin;
  lin.linearize(ir_root);

  std::cout << "\n[2] Linearized Operations:" << std::endl;
  std::cout << lin.pretty_print() << std::endl;

  CodegenC codegen_c;
  std::string c_src = codegen_c.generate(lin, "forward_pass");

  std::cout << "\n[3] Generated C Kernel:" << std::endl;
  std::cout << "---------------------------------------------------" << std::endl;
  std::cout << c_src << std::endl;
  std::cout << "---------------------------------------------------" << std::endl;

  CodegenLLVM codegen_llvm;
  std::string llvm_src = codegen_llvm.generate(lin, "forward_pass");

  std::cout << "\n[4] Generated LLVM IR:" << std::endl;
  std::cout << "---------------------------------------------------" << std::endl;
  std::cout << llvm_src << std::endl;
  std::cout << "---------------------------------------------------" << std::endl;

  std::cout << "\n[5] Running JIT Kernel (via C source)..." << std::endl;
  
  // Prepare arguments: inputs (3) + output (1)
  // The linearizer found 3 input buffers. Based on graph traversal of ((inputs * weights) + bias):
  // buf0 = inputs
  // buf1 = weights
  // buf2 = bias
  // buf3 = output (implied store destination)
  
  std::vector<float*> args;
  args.push_back(std::get<float*>(inputs->data));
  args.push_back(std::get<float*>(weights->data));
  args.push_back(std::get<float*>(bias->data));

  auto result = tensor({3}, {0.0f, 0.0f, 0.0f});
  args.push_back(std::get<float*>(result->data));

 std::ofstream outputFile("kernel.ll");
 outputFile << llvm_src;
 outputFile.close();
 std::system("clang -c kernel.ll -o kernel.o");
  std::system("clang++ kernel.o -o kernel");
  // Expected: 
  // (1.5 * 0.5) + 0.1 = 0.75 + 0.1 = 0.85
  // (2.0 * 0.1) + 0.1 = 0.20 + 0.1 = 0.30
  // (3.5 * -0.5) + 0.1 = -1.75 + 0.1 = -1.65
}

int main() {
  //run_neuron_example();
  auto a = tensor({4}, {1, 2, 3, 4});
  auto b = tensor({4}, {5, 6, 7, 8});
  auto c = (a * b) + a;
  c->render(genType::LLVM);
  c->render(genType::C);
  c->render(genType::ASM);
  return 0;
}
