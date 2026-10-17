// Generates a complete C program: the kernel followed by a main() that fills
// every input from the kernel's bindings, calls it and prints the output.
//
//   emit_program program.c
//   gcc -std=c11 program.c -o program
//   ./program
#include "intellect.hpp"
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

static std::string float_text(float value) {
  char text[32];
  std::snprintf(text, sizeof text, "%.9g", value);
  return text;
}

static std::string c_program(const GeneratedKernel &kernel) {
  std::ostringstream out;
  out << "#include <stdio.h>\n\n" << kernel.source << "\nint main(void) {\n";

  std::string call = kernel.kernel_name + "(";
  for (const BufferBinding &binding : kernel.bindings) {
    std::string name = "arg" + std::to_string(binding.argument_index);
    out << "  static float " << name << "[" << (binding.numel ? binding.numel : 1) << "]";
    if (binding.role == BufferRole::Input) {
      const float *data = std::get<float *>(binding.input->data);
      out << " = {";
      for (size_t i = 0; i < binding.numel; i++)
        out << (i ? ", " : "") << float_text(data[i]);
      out << "}";
    }
    out << ";\n";
    call += (binding.argument_index ? ", " : "") + name;
  }

  const BufferBinding &output = kernel.bindings.back();
  out << "  " << call << ");\n"
      << "  for (int i = 0; i < " << output.numel << "; i++)\n"
      << "    printf(\"%g%c\", arg" << output.argument_index << "[i], i + 1 < "
      << output.numel << " ? ' ' : '\\n');\n"
      << "  return 0;\n}\n";
  return out.str();
}

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "usage: emit_program OUTPUT.c\n";
    return 2;
  }

  // Standardize x with a fixed mean and scale, then apply a per-element
  // scale and shift.
  auto x = tensor({5}, {0.0f, 1.25f, 2.5f, 3.75f, 5.0f});
  auto gamma = tensor({5}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f});
  auto beta = tensor({5}, {0.0f, 0.0f, 10.0f, 0.0f, 0.0f});
  auto y = (x - tensor(2.5f)) / tensor(1.25f) * gamma + beta;

  GenerateOptions options;
  options.kernel_name = "normalize";
  std::string program = c_program(generate(y, options));

  std::ofstream file(argv[1], std::ios::binary);
  file << program;
  file.close();
  if (!file) {
    std::cerr << "emit_program: cannot write '" << argv[1] << "'\n";
    return 1;
  }
  return 0;
}
