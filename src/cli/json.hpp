#ifndef INTELLECT_CLI_JSON_HPP
#define INTELLECT_CLI_JSON_HPP

#include <string>
#include <string_view>
#include <vector>

// The JSON the CLI reads (build manifests, cache metadata, saved traces) and
// the header of nn::load's safetensors files.
namespace cli_json {
struct Member;

struct Value {
  enum class Kind { Null, Bool, Number, String, Array, Object };
  Kind kind = Kind::Null;
  bool boolean = false;
  double number = 0;
  bool integer = false; // a number written without fraction or exponent
  std::string text;
  std::vector<Value> items;
  std::vector<Member> members; // in document order

  bool is(Kind k) const { return kind == k; }
  // The last member with this key, as most JSON readers resolve duplicates.
  const Value *find(std::string_view key) const;
};

// A named struct rather than std::pair: libstdc++ cannot instantiate
// std::pair<std::string, Value> while Value is still incomplete.
struct Member {
  std::string name;
  Value value;
};

Value parse(std::string_view text);
std::string quote(std::string_view text);
} // namespace cli_json

#endif
