#include "render/math.hpp"
#include "frontend/tensor.hpp"
#include "render/cstyle.hpp"
#include "render/math_functions.hpp"
#include <algorithm>
#include <array>
#include <concepts>
#include <cstdio>
#include <functional>
#include <iterator>
#include <map>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

namespace intellect_math {

enum class Kind { F, I, U, B };
enum class Code {
  Param, Const, FAdd, FSub, FMul, FDiv, FNeg, FLt, FLe, FGt, FGe, FEq, FNe, Select,
  IAdd, ISub, IMul, IAnd, IShl, IShr, ILt, IGt, IEq, UAdd, UAnd, UOr, UXor, UShl, UShr, UEq,
  BAnd, BOr, BNe, BNot, Bits, FloatOf, ToInt, ToFloat, AsSigned, AsUnsigned, Table
};

struct Node {
  Code code;
  Kind kind;
  std::array<int, 3> args{-1, -1, -1};
  std::uint32_t immediate = 0;
};

struct Recording {
  std::vector<Node> nodes;
  std::map<std::tuple<Code, Kind, int, int, int, std::uint32_t>, int> node_of;
};
thread_local Recording *recording = nullptr;

struct NodeId {
  int id;
};

NodeId record(Code code, Kind kind, std::array<int, 3> args = {-1, -1, -1}, std::uint32_t immediate = 0) {
  auto &nodes = recording->nodes;
  const auto [at, added] =
      recording->node_of.try_emplace({code, kind, args[0], args[1], args[2], immediate}, static_cast<int>(nodes.size()));
  if (added) nodes.push_back({code, kind, args, immediate});
  return {at->second};
}

template <Kind K, class Literal> struct Recorded {
  int id;
  Recorded(NodeId node) : id(node.id) {}
  template <std::same_as<Literal> L> Recorded(L v) : id(record(Code::Const, K, {}, std::bit_cast<std::uint32_t>(v)).id) {}
};

using RF = Recorded<Kind::F, float>;
using RI = Recorded<Kind::I, std::int32_t>;
using RU = Recorded<Kind::U, std::uint32_t>;
using RB = Recorded<Kind::B, bool>;

template <class R, class A, class B> R binary(Code c, Kind k, A a, B b) { return R(record(c, k, {a.id, b.id})); }

#define FLOAT_OPERATOR(op, code)                                                     \
  inline RF operator op(RF a, RF b) { return binary<RF>(Code::code, Kind::F, a, b); } \
  inline RF operator op(RF a, float b) { return a op RF(b); }                        \
  inline RF operator op(float a, RF b) { return RF(a) op b; }
FLOAT_OPERATOR(+, FAdd)
FLOAT_OPERATOR(-, FSub)
FLOAT_OPERATOR(*, FMul)
FLOAT_OPERATOR(/, FDiv)
#define FLOAT_COMPARE(op, code)                                                      \
  inline RB operator op(RF a, RF b) { return binary<RB>(Code::code, Kind::B, a, b); } \
  inline RB operator op(RF a, float b) { return a op RF(b); }
FLOAT_COMPARE(<, FLt)
FLOAT_COMPARE(<=, FLe)
FLOAT_COMPARE(>, FGt)
FLOAT_COMPARE(>=, FGe)
FLOAT_COMPARE(==, FEq)
FLOAT_COMPARE(!=, FNe)
inline RF operator-(RF a) { return RF(record(Code::FNeg, Kind::F, {a.id})); }

#define INT_OPERATOR(R, Literal, op, code, kind)                                     \
  inline R operator op(R a, R b) { return binary<R>(Code::code, Kind::kind, a, b); }  \
  inline R operator op(R a, Literal b) { return a op R(b); }
INT_OPERATOR(RI, std::int32_t, +, IAdd, I)
INT_OPERATOR(RI, std::int32_t, -, ISub, I)
INT_OPERATOR(RI, std::int32_t, *, IMul, I)
INT_OPERATOR(RI, std::int32_t, &, IAnd, I)
INT_OPERATOR(RU, std::uint32_t, +, UAdd, U)
INT_OPERATOR(RU, std::uint32_t, &, UAnd, U)
INT_OPERATOR(RU, std::uint32_t, |, UOr, U)
INT_OPERATOR(RU, std::uint32_t, ^, UXor, U)
inline RI operator<<(RI a, int n) { return binary<RI>(Code::IShl, Kind::I, a, RI(n)); }
inline RI operator>>(RI a, int n) { return binary<RI>(Code::IShr, Kind::I, a, RI(n)); }
inline RU operator<<(RU a, int n) { return binary<RU>(Code::UShl, Kind::U, a, RI(n)); }
inline RU operator>>(RU a, int n) { return binary<RU>(Code::UShr, Kind::U, a, RI(n)); }
inline RB operator<(RI a, std::int32_t b) { return binary<RB>(Code::ILt, Kind::B, a, RI(b)); }
inline RB operator>(RI a, std::int32_t b) { return binary<RB>(Code::IGt, Kind::B, a, RI(b)); }
inline RB operator==(RI a, std::int32_t b) { return binary<RB>(Code::IEq, Kind::B, a, RI(b)); }
inline RB operator==(RU a, std::uint32_t b) { return binary<RB>(Code::UEq, Kind::B, a, RU(b)); }
inline RB operator&&(RB a, RB b) { return binary<RB>(Code::BAnd, Kind::B, a, b); }
inline RB operator||(RB a, RB b) { return binary<RB>(Code::BOr, Kind::B, a, b); }
inline RB operator!=(RB a, RB b) { return binary<RB>(Code::BNe, Kind::B, a, b); }
inline RB operator!(RB a) { return RB(record(Code::BNot, Kind::B, {a.id})); }

template <class R> R select(RB c, R a, R b) {
  return R(record(Code::Select, recording->nodes[a.id].kind, {c.id, a.id, b.id}));
}
inline RU bits(RF f) { return RU(record(Code::Bits, Kind::U, {f.id})); }
inline RF float_of(RU u) { return RF(record(Code::FloatOf, Kind::F, {u.id})); }
inline RI to_int(RF f) { return RI(record(Code::ToInt, Kind::I, {f.id})); }
inline RF to_float(RI i) { return RF(record(Code::ToFloat, Kind::F, {i.id})); }
inline RI as_signed(RU u) { return RI(record(Code::AsSigned, Kind::I, {u.id})); }
inline RU as_unsigned(RI i) { return RU(record(Code::AsUnsigned, Kind::U, {i.id})); }
inline RF rempi_entry(RI i) { return RF(record(Code::Table, Kind::F, {i.id})); }

struct RecordedMath {
  using F = RF;
  using I = RI;
  using U = RU;
  using B = RB;
};

}

namespace {

using namespace intellect_math;

const char *inline_macro = "intellect_inline";
using Functions = MathFunctions<RecordedMath>;

const struct {
  Op op;
  const char *name;
  int arity;
  RF (*body)(RF, RF);
} functions[] = {
    {Op::EXP, "intellect_expf", 1, [](RF x, RF) { return Functions::expf(x); }},
    {Op::LOG, "intellect_logf", 1, [](RF x, RF) { return Functions::logf(x); }},
    {Op::TANH, "intellect_tanhf", 1, [](RF x, RF) { return Functions::tanhf(x); }},
    {Op::ERF, "intellect_erff", 1, [](RF x, RF) { return Functions::erff(x); }},
    {Op::POW, "intellect_powf", 2, [](RF x, RF y) { return Functions::powf(x, y); }},
    {Op::SIN, "intellect_sinf", 1, [](RF x, RF) { return Functions::sinf(x); }},
    {Op::COS, "intellect_cosf", 1, [](RF x, RF) { return Functions::cosf(x); }},
};

using Function = std::remove_cvref_t<decltype(functions[0])>;

struct Body {
  std::vector<Node> nodes;
  // Depends only on what the function computes, not on the order in which the
  // compiler that built this library evaluated the template's subexpressions.
  std::vector<int> order;
  int result;
};

Body body_of(const Function &f) {
  Body b;
  Recording r;
  recording = &r;
  const RF x(record(Code::Param, Kind::F, {}, 0u)), y(record(Code::Param, Kind::F, {}, 1u));
  b.result = f.body(x, y).id;
  recording = nullptr;
  b.nodes = std::move(r.nodes);
  std::vector<bool> seen(b.nodes.size());
  std::function<void(int)> visit = [&](int n) {
    if (seen[n]) return;
    seen[n] = true;
    for (int a : b.nodes[n].args)
      if (a >= 0) visit(a);
    b.order.push_back(n);
  };
  visit(b.result);
  return b;
}

bool uses_table(const Body &b) {
  return std::any_of(b.order.begin(), b.order.end(), [&](int n) { return b.nodes[n].code == Code::Table; });
}

std::vector<const Function *> called(const std::vector<Op> &ops) {
  std::vector<const Function *> out;
  for (const auto &f : functions)
    if (std::find(ops.begin(), ops.end(), f.op) != ops.end()) out.push_back(&f);
  return out;
}

std::string c_type(Kind k) { return k == Kind::F ? "float" : k == Kind::U ? "unsigned" : "int"; }

std::string c_function(const char *name, int arity, const Body &b) {
  std::vector<std::string> names(b.nodes.size());
  std::string out = std::string(inline_macro) + " float " + name + (arity == 1 ? "(float x) {\n" : "(float x, float y) {\n");
  int next = 0;
  for (int n : b.order) {
    const Node &node = b.nodes[n];
    auto a = [&](int i) { return names[node.args[i]]; };
    std::string value;
    switch (node.code) {
    case Code::Param: names[n] = node.immediate ? "y" : "x"; continue;
    case Code::Const:
      if (node.kind == Kind::F) {
        const std::string literal = CodegenC::float_literal(std::bit_cast<float>(node.immediate));
        names[n] = literal[0] == '-' ? "(" + literal + ")" : literal;
      } else if (node.kind == Kind::U) {
        char buf[16];
        std::snprintf(buf, sizeof buf, "0x%08xu", node.immediate);
        names[n] = buf;
      } else {
        const auto v = static_cast<std::int32_t>(node.immediate);
        names[n] = v < 0 ? "(" + std::to_string(v) + ")" : std::to_string(v);
      }
      continue;
    case Code::FAdd: case Code::IAdd: case Code::UAdd: value = a(0) + " + " + a(1); break;
    case Code::FSub: case Code::ISub: value = a(0) + " - " + a(1); break;
    case Code::FMul: case Code::IMul: value = a(0) + " * " + a(1); break;
    case Code::FDiv: value = a(0) + " / " + a(1); break;
    case Code::FNeg: value = "-" + a(0); break;
    case Code::FLt: case Code::ILt: value = a(0) + " < " + a(1); break;
    case Code::FLe: value = a(0) + " <= " + a(1); break;
    case Code::FGt: case Code::IGt: value = a(0) + " > " + a(1); break;
    case Code::FGe: value = a(0) + " >= " + a(1); break;
    case Code::FEq: case Code::IEq: case Code::UEq: value = a(0) + " == " + a(1); break;
    case Code::FNe: case Code::BNe: value = a(0) + " != " + a(1); break;
    case Code::Select: value = a(0) + " ? " + a(1) + " : " + a(2); break;
    case Code::IAnd: case Code::UAnd: case Code::BAnd: value = a(0) + " & " + a(1); break;
    case Code::UOr: case Code::BOr: value = a(0) + " | " + a(1); break;
    case Code::UXor: value = a(0) + " ^ " + a(1); break;
    // C leaves shifting a negative int left undefined.
    case Code::IShl: value = "(int)((unsigned)" + a(0) + " << " + a(1) + ")"; break;
    case Code::IShr: case Code::UShr: value = a(0) + " >> " + a(1); break;
    case Code::UShl: value = a(0) + " << " + a(1); break;
    case Code::BNot: value = "!" + a(0); break;
    case Code::ToInt: case Code::AsSigned: value = "(int)" + a(0); break;
    case Code::ToFloat: value = "(float)" + a(0); break;
    case Code::AsUnsigned: value = "(unsigned)" + a(0); break;
    case Code::Table: value = "intellect_rempi_table[" + a(0) + "]"; break;
    case Code::Bits:
    case Code::FloatOf: {
      const bool to_bits = node.code == Code::Bits;
      const std::string t = "t" + std::to_string(next++);
      out += std::string("  union { ") + (to_bits ? "float f; unsigned u;" : "unsigned u; float f;") + " } " + t +
             " = {" + a(0) + "};\n";
      names[n] = t + (to_bits ? ".u" : ".f");
      continue;
    }
    }
    names[n] = "t" + std::to_string(next++);
    out += "  " + c_type(node.kind) + " " + names[n] + " = " + value + ";\n";
  }
  return out + "  return " + names[b.result] + ";\n}\n";
}

const char *licence = R"(/* intellect's math functions below derive from SLEEF 4.0.0
   (github.com/shibatch/sleef), under this licence:

   Copyright Naoki Shibata and contributors 2010 - 2025.

   Boost Software License - Version 1.0 - August 17th, 2003

   Permission is hereby granted, free of charge, to any person or organization
   obtaining a copy of the software and accompanying documentation covered by
   this license (the "Software") to use, reproduce, display, distribute,
   execute, and transmit the Software, and to prepare derivative works of the
   Software, and to permit third-parties to whom the Software is furnished to
   do so, all subject to the following:

   The copyright notices in the Software and this entire statement, including
   the above license grant, this restriction and the following disclaimer,
   must be included in all copies of the Software, in whole or in part, and
   all derivative works of the Software, unless such copies or derivative
   works are solely in the form of machine-executable object code generated by
   a source language processor.

   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
   FITNESS FOR A PARTICULAR PURPOSE, TITLE AND NON-INFRINGEMENT. IN NO EVENT
   SHALL THE COPYRIGHT HOLDERS OR ANYONE DISTRIBUTING THE SOFTWARE BE LIABLE
   FOR ANY DAMAGES OR OTHER LIABILITY, WHETHER IN CONTRACT, TORT OR OTHERWISE,
   ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
   DEALINGS IN THE SOFTWARE. */
)";


}

bool defined_by_generated_c(const std::string &name) {
  return name == inline_macro || name == "intellect_rempi_table" ||
         std::any_of(std::begin(functions), std::end(functions), [&](const auto &f) { return name == f.name; });
}

const char *math_function_name(Op op) {
  for (const auto &f : functions)
    if (f.op == op) return f.name;
  return nullptr;
}

std::string c_math_source(const std::vector<Op> &ops) {
  const auto used = called(ops);
  if (used.empty()) return "";
  const std::string macro = inline_macro;
  std::string out = std::string(licence) + "#ifndef " + macro + "\n#if defined(__GNUC__)\n#define " + macro +
                    " static inline __attribute__((always_inline))\n#else\n#define " + macro +
                    " static inline\n#endif\n#endif\n";
  bool table = false;
  for (const auto *f : used) {
    const Body b = body_of(*f);
    if (uses_table(b) && !table) {
      table = true;
      out += "#ifndef intellect_rempi_table\n#define intellect_rempi_table intellect_rempi_table\n"
             "static const float intellect_rempi_table[] = {";
      for (size_t i = 0; i < std::size(rempi_table); i++)
        out += std::string(i % 4 ? " " : "\n    ") + CodegenC::float_literal(rempi_table[i]) + ",";
      out += "\n};\n#endif\n";
    }
    out += std::string("#ifndef ") + f->name + "\n#define " + f->name + " " + f->name + "\n" +
           c_function(f->name, f->arity, b) + "#endif\n";
  }
  return out;
}
