#ifndef INTELLECT_TESTS_CHECK_HPP
#define INTELLECT_TESTS_CHECK_HPP

// Fail-fast assertions shared by the C++ test programs. check() throws on the
// first failure; each program's main() catches it, prints the message and
// exits nonzero, and on success reports `checks` in its summary line.
#include <cstddef>
#include <exception>
#include <stdexcept>
#include <string>
#include <typeinfo>

inline size_t checks = 0;

inline void check(bool ok, const std::string &what) {
  ++checks;
  if (!ok) throw std::runtime_error(what);
}

// f must throw E (or a type derived from it) with a nonempty message.
template <class E = std::exception, class F>
std::string rejects(F &&f, const std::string &what) {
  try { f(); } catch (const E &e) {
    check(*e.what() != '\0', what);
    return e.what();
  }
  throw std::runtime_error("accepted " + what);
}

// f must throw exactly E, with a nonempty message that starts with prefix.
template <class E, class F>
std::string rejects_exactly(F &&f, const std::string &what, const std::string &prefix = {}) {
  try { f(); } catch (const std::exception &e) {
    std::string message = e.what();
    check(typeid(e) == typeid(E), what + ": expected " + typeid(E).name() + ", got " +
                                  typeid(e).name() + ": " + message);
    check(!message.empty(), what + ": empty diagnostic");
    check(message.rfind(prefix, 0) == 0, what + ": expected '" + prefix + "' diagnostic, got: " + message);
    return message;
  }
  throw std::runtime_error(what + ": accepted invalid operation");
}

#endif
