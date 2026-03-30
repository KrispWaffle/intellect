#include "../intellect.hpp"


void test_basic_cse() {
  std::cout << "test_basic_cse" << std::endl;
  auto a = tensor(1.0);
  auto b = tensor(2.0);

  auto x = a + b;
  auto y = a + b;
  auto z = x + y;

  z->render();
}

void test_non_const() {
  std::cout << "test_non_const" << std::endl;
  auto a = tensor({2, 3}, {1, 3, 4, 5, 3, 4});
  auto b = tensor({2, 3}, {1, 3, 4, 5, 3, 4});
  auto c = a + b;
  auto x = a + b;
  auto z = c + x;
  z->render();
}

void test_mul_zero() {
  std::cout << "test_mul_zero" << std::endl;
  auto a = tensor({2, 3}, {1, 3, 4, 5, 3, 4});
  auto b = tensor(0.0f);
  auto c = a * b;
  c->render();
}

void test_add_zero() {
  std::cout << "test_add_zero" << std::endl;
  auto a = tensor({2, 3}, {1, 3, 4, 5, 3, 4});
  auto b = tensor(0.0f);
  auto c = a + b;
  c->render();
}

void test_mul_one() {
  std::cout << "test_mul_one" << std::endl;
  auto a = tensor({2, 3}, {1, 3, 4, 5, 3, 4});
  auto b = tensor(1.0f);
  auto c = a * b;
  c->render();
}

void test_self_sub() {
  std::cout << "test_self_sub" << std::endl;
  auto a = tensor({2, 3}, {1, 3, 4, 5, 3, 4});
  auto c = a - a;
  c->render();
}

void test_codegen_pipeline() {
  std::cout << "\nCODEGEN TESTING\n";
  auto a = tensor({2, 3}, {1, 3, 4, 5, 3, 4});
  auto b = tensor({2, 3}, {2, 4, 6, 8, 10, 12});
  auto c = a + b;



  std::cout << "\n--- Optimized IR ---" << std::endl;
  c->render();
  Linearizer lin;
  lin.linearize(c);

  std::cout << "\n--- Linearized UOps ---" << std::endl;
  std::cout << lin.pretty_print() << std::endl;

  CodegenX86 codegen;
  std::string asm_code = codegen.generate(lin);

  std::cout << "\n--- Generated Assembly ---" << std::endl;
  std::cout << asm_code << std::endl;

  CodegenC codegen_c;
  std::string c_code = codegen_c.generate(lin);

  std::cout << "\n--- Generated C ---" << std::endl;
  std::cout << c_code << std::endl;
}

void test_codegen_mul_add() {
  std::cout << "c = (a * b) + a" << std::endl;
  auto a = tensor({4}, {1, 2, 3, 4});
  auto b = tensor({4}, {5, 6, 7, 8});
  auto c = (a * b) + a;

  std::cout << "\n--- Optimized IR ---" << std::endl;
  c->render();

  Linearizer lin;
  lin.linearize(c);

  std::cout << "\n--- Linearized UOps ---" << std::endl;
  std::cout << lin.pretty_print() << std::endl;

  CodegenX86 codegen;
  std::string asm_code = codegen.generate(lin);

  std::cout << "\n--- Generated x86-64 Assembly ---" << std::endl;
  std::cout << asm_code << std::endl;

  CodegenC codegen_c;
  std::string c_code = codegen_c.generate(lin);

  std::cout << "\n--- Generated C Code ---" << std::endl;
  std::cout << c_code << std::endl;
}