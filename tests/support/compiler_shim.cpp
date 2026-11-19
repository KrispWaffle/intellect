// A compiler stand-in for test_source_runner.py, an executable because the CLI
// refuses batch files on Windows. It runs the program named in <itself>.target
// with its own arguments, or every step after the identity check (--version or
// /Bv) runs the program named in <itself>.steps when that file exists. While
// <itself>.gate exists, a dependency scan (an argument naming deps.*) first
// creates <itself>.waiting and then waits for the gate to go.
#include "support/process.hpp"
#include <chrono>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

int main(int argc, char **argv) {
  const auto self = fs::absolute(argv[0]).string();
  auto beside = [&](const char *suffix) { return fs::path(self + suffix); };
  const bool identity = argc == 2 && (std::string(argv[1]) == "--version" || std::string(argv[1]) == "/Bv");
  std::string target;
  std::getline(std::ifstream(beside(!identity && fs::exists(beside(".steps")) ? ".steps" : ".target")), target);
  std::vector<std::string> args{target};
  bool scan = false;
  for (int i = 1; i < argc; ++i) {
    args.emplace_back(argv[i]);
    scan = scan || args.back().find("deps.") != std::string::npos;
  }
  if (scan && fs::exists(beside(".gate"))) {
    std::ofstream(beside(".waiting")).close();
    while (fs::exists(beside(".gate"))) std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  try {
    return process::Child({args}).wait().status();
  } catch (const std::exception &e) {
    std::cerr << "compiler shim: " << e.what() << '\n';
    return 1;
  }
}
