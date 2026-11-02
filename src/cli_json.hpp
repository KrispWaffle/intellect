#ifndef INTELLECT_CLI_JSON_HPP
#define INTELLECT_CLI_JSON_HPP

#include <string>
#include <string_view>
#include <utility>
#include <vector>

// The JSON the CLI reads: build manifests, cache metadata, and saved traces.
namespace cli_json {
struct Value {
  enum class Kind { Null, Bool, Number, String, Array, Object };
  Kind kind = Kind::Null;
  bool boolean = false;
  double number = 0;
  bool integer = false; // a number written without fraction or exponent
  std::string text;
  std::vector<Value> items;
  std::vector<std::pair<std::string, Value>> members;

  bool is(Kind k) const { return kind == k; }
  // The last member with this key, as most JSON readers resolve duplicates.
  const Value *find(std::string_view key) const;
};

Value parse(std::string_view text);
std::string quote(std::string_view text);
} // namespace cli_json

#endif
