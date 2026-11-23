#ifndef INTELLECT_TESTS_CHECK_HPP
#define INTELLECT_TESTS_CHECK_HPP

#include <cstddef>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <typeinfo>

inline size_t checks = 0;

inline void check(bool ok, const std::string &what) {
  ++checks;
  if (!ok) throw std::runtime_error(what);
}

template <class F>
void each_case(size_t &failures, const std::string &name, F &&body) {
  try {
    body();
  } catch (const std::exception &e) {
    ++failures;
    std::cerr << "FAIL " << name << ": " << e.what() << '\n';
  }
}

template <class E = std::exception, class F>
std::string rejects(F &&f, const std::string &what) {
  try { f(); } catch (const E &e) {
    check(*e.what() != '\0', what);
    return e.what();
  }
  throw std::runtime_error("accepted " + what);
}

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
