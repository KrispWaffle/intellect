#ifndef INTELLECT_TESTS_GROUPING_LOCALE_HPP
#define INTELLECT_TESTS_GROUPING_LOCALE_HPP

#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

class GroupingLocale {
  struct Grouping : std::numpunct<char> {
    char do_decimal_point() const override { return ','; }
    char do_thousands_sep() const override { return ','; }
    std::string do_grouping() const override { return "\1"; }
  };
  std::locale previous_;

public:
  GroupingLocale() : previous_(std::locale::global(std::locale(std::locale::classic(), new Grouping))) {
    std::ostringstream probe;
    probe << 1234;
    if (probe.str() != "1,2,3,4") {
      std::locale::global(previous_);
      throw std::runtime_error("the grouping locale did not take effect: 1234 streams as " + probe.str());
    }
  }
  ~GroupingLocale() { std::locale::global(previous_); }
  GroupingLocale(const GroupingLocale &) = delete;
  GroupingLocale &operator=(const GroupingLocale &) = delete;
};

template <class F> auto classic_and_grouped(F &&f) {
  struct Restore {
    std::locale previous;
    ~Restore() { std::locale::global(previous); }
  } restore{std::locale::global(std::locale::classic())};
  auto classic = f();
  GroupingLocale grouping;
  return std::pair{std::move(classic), f()};
}

#endif
