#include "codegen.hpp"
#include <stdexcept>
#include <unordered_set>

[[noreturn]] static void fail(const std::string &msg) {
  throw std::runtime_error("codegen: " + msg);
}

static std::string where(const IOp &u) {
  return op_to_str(u.op) + " %" + std::to_string(u.id);
}

static bool is_ascii_alpha(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

void validate_kernel_name(const std::string &name) {
  static const std::unordered_set<std::string> keywords = {
      "auto", "break", "case", "char", "const", "continue", "default", "do",
      "double", "else", "enum", "extern", "float", "for", "goto", "if",
      "inline", "int", "long", "register", "restrict", "return", "short",
      "signed", "sizeof", "static", "struct", "switch", "typedef", "union",
      "unsigned", "void", "volatile", "while", "alignas", "alignof", "bool",
      "constexpr", "false", "nullptr", "static_assert", "thread_local",
      "true", "typeof", "typeof_unqual"};
  if (name.empty())
    fail("kernel name must not be empty");
  if (!is_ascii_alpha(name[0]) && name[0] != '_')
    fail("kernel name '" + name +
         "' must start with an ASCII letter or underscore");
  for (char c : name) {
    if (!is_ascii_alpha(c) && !(c >= '0' && c <= '9') && c != '_')
      fail("kernel name '" + name +
           "' may only contain ASCII letters, digits and underscores");
  }
  if (name[0] == '_' && name.size() > 1 &&
      (name[1] == '_' || (name[1] >= 'A' && name[1] <= 'Z')))
    fail("kernel name '" + name + "' is reserved for the C implementation");
  if (keywords.count(name))
    fail("kernel name '" + name + "' is a C keyword");
  if (name == "main")
    fail("kernel name 'main' collides with the program entry point, which "
         "must return int");
}

static bool is_float_value(const IOp &u) {
  switch (u.op) {
  case Op::CONST:
    return u.dtype == Dtype::FLOAT;
  case Op::LOAD:
  case Op::ADD:
  case Op::SUB:
  case Op::MUL:
  case Op::DIV:
    return true;
  default:
    return false;
  }
}

static void expect_dtype(const IOp &u, Dtype dt) {
  if (u.dtype != dt)
    fail(where(u) + " must have dtype " + dtype_to_str(dt) + ", has " +
         dtype_to_str(u.dtype));
}

static void expect_arity(const IOp &u, size_t n) {
  if (u.src.size() != n)
    fail(where(u) + " needs " + std::to_string(n) + " operands, has " +
         std::to_string(u.src.size()));
}

KernelInfo validate_kernel(const Linearizer &lin,
                           const std::string &kernel_name) {
  validate_kernel_name(kernel_name);
  KernelInfo info;
  std::unordered_set<const IOp *> defined;
  std::unordered_set<const IOp *> loop_scope; // defined inside the loop
  const IOp *open_loop = nullptr;
  bool globals_done = false;
  size_t stores = 0;
  bool needs_store = false;

  for (size_t i = 0; i < lin.iops.size(); i++) {
    const IOp *u = lin.iops[i].get();
    if (!u)
      fail("iop at position " + std::to_string(i) + " is null");
    if (u->id < 0)
      fail(where(*u) + " has a negative id");
    if (i > 0 && u->id <= lin.iops[i - 1]->id)
      fail(where(*u) + " follows %" + std::to_string(lin.iops[i - 1]->id) +
           "; ids must be unique and increasing");
    for (size_t k = 0; k < u->src.size(); k++) {
      const IOp *s = u->src[k].get();
      if (!s)
        fail(where(*u) + " operand " + std::to_string(k) + " is null");
      if (!defined.count(s))
        fail(where(*u) + " uses %" + std::to_string(s->id) +
             " before it is defined in this program");
      if (!open_loop && loop_scope.count(s))
        fail(where(*u) + " uses %" + std::to_string(s->id) +
             " outside the loop that defines it");
    }
    if (u->op != Op::DEFINE_GLOBAL)
      globals_done = true;

    switch (u->op) {
    case Op::DEFINE_GLOBAL:
      expect_dtype(*u, Dtype::FLOAT);
      expect_arity(*u, 0);
      if (globals_done)
        fail(where(*u) + " must come before every other op");
      if (!std::holds_alternative<int>(u->arg) ||
          std::get<int>(u->arg) != static_cast<int>(info.num_globals))
        fail(where(*u) + " must have buffer index " +
             std::to_string(info.num_globals));
      info.num_globals++;
      break;
    case Op::CONST:
      expect_arity(*u, 0);
      if (u->dtype == Dtype::FLOAT) {
        if (!std::holds_alternative<float>(u->arg))
          fail(where(*u) + " has dtype float but no float value");
      } else if (u->dtype == Dtype::INT) {
        if (!std::holds_alternative<int>(u->arg))
          fail(where(*u) + " has dtype int but no int value");
      } else {
        fail(where(*u) + " has unsupported dtype " + dtype_to_str(u->dtype));
      }
      break;
    case Op::LOOP: {
      expect_dtype(*u, Dtype::INT);
      expect_arity(*u, 1);
      if (info.loop)
        fail(where(*u) + ": only a single non-nested loop is supported");
      const IOp &bound = *u->src[0];
      if (bound.op != Op::CONST || bound.dtype != Dtype::INT)
        fail(where(*u) + " bound must be an int CONST");
      if (std::get<int>(bound.arg) < 0)
        fail(where(*u) + " has negative bound " +
             std::to_string(std::get<int>(bound.arg)));
      info.loop = open_loop = u;
      info.loop_bound = std::get<int>(bound.arg);
      needs_store = true;
      break;
    }
    case Op::ENDLOOP:
      expect_arity(*u, 0);
      if (!open_loop)
        fail(where(*u) + " has no matching LOOP");
      open_loop = nullptr;
      break;
    case Op::LOAD:
    case Op::STORE: {
      bool load = u->op == Op::LOAD;
      expect_dtype(*u, Dtype::FLOAT);
      expect_arity(*u, load ? 2 : 3);
      const IOp &buf = *u->src[0];
      if (buf.op != Op::DEFINE_GLOBAL)
        fail(where(*u) + " buffer operand must be a DEFINE_GLOBAL");
      bool is_output =
          std::get<int>(buf.arg) == static_cast<int>(info.num_globals) - 1;
      if (load && is_output)
        fail(where(*u) + " reads the output buffer");
      if (!load && !is_output)
        fail(where(*u) + " must write the output buffer (the last global)");
      // Elementwise: every access uses the enclosing loop's flat index.
      if (!open_loop || u->src[1].get() != open_loop)
        fail(where(*u) +
             " index must be the enclosing LOOP; loopless or constant "
             "indices are not supported");
      if (!load) {
        if (!is_float_value(*u->src[2]))
          fail(where(*u) + " value must be a float value, got " +
               where(*u->src[2]));
        stores++;
      }
      needs_store = true;
      break;
    }
    case Op::ADD:
    case Op::SUB:
    case Op::MUL:
    case Op::DIV:
      expect_dtype(*u, Dtype::FLOAT);
      expect_arity(*u, 2);
      for (auto &s : u->src) {
        if (!is_float_value(*s))
          fail(where(*u) + " operand must be a float value, got " + where(*s));
      }
      needs_store = true;
      break;
    default:
      fail("unsupported op " + where(*u) +
           "; renderers support DEFINE_GLOBAL, CONST, LOOP, ENDLOOP, LOAD, "
           "STORE, ADD, SUB, MUL and DIV");
    }
    defined.insert(u);
    if (open_loop)
      loop_scope.insert(u);
  }

  if (info.num_globals == 0)
    fail("kernel has no DEFINE_GLOBAL for its output buffer");
  if (open_loop)
    fail(where(*open_loop) + " is never closed by ENDLOOP");
  if (needs_store && stores != 1)
    fail("kernel must contain exactly one STORE, has " +
         std::to_string(stores));
  return info;
}
