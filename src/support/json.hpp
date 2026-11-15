#ifndef INTELLECT_SUPPORT_JSON_HPP
#define INTELLECT_SUPPORT_JSON_HPP

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace json {
struct Member;

struct Value {
  enum class Kind { Null, Bool, Number, String, Array, Object };
  Kind kind = Kind::Null;
  bool boolean = false;
  double number = 0;
  bool integer = false;
  std::string text;
  std::vector<Value> items;
  std::vector<Member> members;

  bool is(Kind k) const { return kind == k; }
  const Value *find(std::string_view key) const;
};

// A named struct rather than std::pair: libstdc++ cannot instantiate
// std::pair<std::string, Value> while Value is still incomplete.
struct Member {
  std::string name;
  Value value;
};

// Throws std::runtime_error past max_values values, counting every array
// item, member value and the document itself.
Value parse(std::string_view text, size_t max_values = SIZE_MAX);
std::string quote(std::string_view text);
}

#endif
