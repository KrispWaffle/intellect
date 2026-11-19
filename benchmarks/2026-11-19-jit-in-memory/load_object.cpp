// Times the in-memory loader on one object, five times:
//   intellect load_object.cpp OBJECT
#include "runtime/elf_loader.hpp"
#include <chrono>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
int main(int argc, char **argv) {
  auto t0 = std::chrono::steady_clock::now();
  std::ifstream in(argv[1], std::ios::binary);
  std::string bytes{std::istreambuf_iterator<char>(in), {}};
  auto t1 = std::chrono::steady_clock::now();
  for (int i = 0; i < 5; ++i) {
    auto a = std::chrono::steady_clock::now();
    elf_loader::Object o[]{{"p.o", bytes}};
    elf_loader::Image image(o);
    auto b = std::chrono::steady_clock::now();
    std::cout << "load " << std::chrono::duration<double, std::milli>(b - a).count() << " ms\n";
  }
  std::cout << "read " << std::chrono::duration<double, std::milli>(t1 - t0).count() << " ms\n";
}
