#include "support/json.hpp"
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace json {
namespace {
class Parser {
public:
  Parser(std::string_view text, size_t max_values) : text(text), max_values(max_values) {}

  Value document() {
    Value value = parse_value(0);
    skip_space();
    if (at < text.size()) fail("unexpected trailing data");
    return value;
  }

private:
  std::string_view text;
  size_t at = 0;
  const size_t max_values;
  size_t values = 0;

  [[noreturn]] void fail(const std::string &what) const {
    throw std::runtime_error("invalid JSON at offset " + std::to_string(at) + ": " + what);
  }

  void skip_space() {
    while (at < text.size() && (text[at] == ' ' || text[at] == '\t' || text[at] == '\n' || text[at] == '\r'))
      ++at;
  }

  bool take(std::string_view word) {
    if (text.substr(at, word.size()) != word) return false;
    at += word.size();
    return true;
  }

  Value parse_value(int depth) {
    if (depth > 256) fail("nesting is too deep");
    if (++values > max_values)
      throw std::runtime_error("JSON holds more than " + std::to_string(max_values) + " values");
    skip_space();
    if (at == text.size()) fail("unexpected end");
    Value value;
    const char c = text[at];
    if (c == '{') {
      value.kind = Value::Kind::Object;
      ++at;
      skip_space();
      if (at < text.size() && text[at] == '}') { ++at; return value; }
      for (;;) {
        skip_space();
        if (at == text.size() || text[at] != '"') fail("expected a member name");
        std::string key = parse_string();
        skip_space();
        if (at == text.size() || text[at++] != ':') fail("expected ':'");
        value.members.push_back({std::move(key), parse_value(depth + 1)});
        skip_space();
        if (at < text.size() && text[at] == ',') { ++at; continue; }
        if (at < text.size() && text[at] == '}') { ++at; return value; }
        fail("expected ',' or '}'");
      }
    }
    if (c == '[') {
      value.kind = Value::Kind::Array;
      ++at;
      skip_space();
      if (at < text.size() && text[at] == ']') { ++at; return value; }
      for (;;) {
        value.items.push_back(parse_value(depth + 1));
        skip_space();
        if (at < text.size() && text[at] == ',') { ++at; continue; }
        if (at < text.size() && text[at] == ']') { ++at; return value; }
        fail("expected ',' or ']'");
      }
    }
    if (c == '"') {
      value.kind = Value::Kind::String;
      value.text = parse_string();
      return value;
    }
    if (take("true")) { value.kind = Value::Kind::Bool; value.boolean = true; return value; }
    if (take("false")) { value.kind = Value::Kind::Bool; return value; }
    if (take("null")) return value;
    return parse_number();
  }

  Value parse_number() {
    const size_t start = at;
    if (at < text.size() && text[at] == '-') ++at;
    auto digits = [&] {
      const size_t first = at;
      while (at < text.size() && text[at] >= '0' && text[at] <= '9') ++at;
      return at - first;
    };
    const size_t integral = digits();
    if (!integral || (integral > 1 && text[at - integral] == '0')) fail("invalid number");
    bool integer = true;
    if (at < text.size() && text[at] == '.') {
      ++at;
      integer = false;
      if (!digits()) fail("invalid number");
    }
    if (at < text.size() && (text[at] == 'e' || text[at] == 'E')) {
      ++at;
      integer = false;
      if (at < text.size() && (text[at] == '+' || text[at] == '-')) ++at;
      if (!digits()) fail("invalid number");
    }
    Value value;
    value.kind = Value::Kind::Number;
    value.integer = integer;
    const std::string literal(text.substr(start, at - start));
    value.number = std::strtod(literal.c_str(), nullptr);
    return value;
  }

  unsigned hex4() {
    if (text.size() - at < 4) fail("truncated escape");
    unsigned code = 0;
    const auto result = std::from_chars(text.data() + at, text.data() + at + 4, code, 16);
    if (result.ptr != text.data() + at + 4) fail("invalid escape");
    at += 4;
    return code;
  }

  static void append_utf8(std::string &out, uint32_t code) {
    if (code < 0x80) {
      out += static_cast<char>(code);
    } else if (code < 0x800) {
      out += static_cast<char>(0xC0 | (code >> 6));
      out += static_cast<char>(0x80 | (code & 0x3F));
    } else if (code < 0x10000) {
      out += static_cast<char>(0xE0 | (code >> 12));
      out += static_cast<char>(0x80 | ((code >> 6) & 0x3F));
      out += static_cast<char>(0x80 | (code & 0x3F));
    } else {
      out += static_cast<char>(0xF0 | (code >> 18));
      out += static_cast<char>(0x80 | ((code >> 12) & 0x3F));
      out += static_cast<char>(0x80 | ((code >> 6) & 0x3F));
      out += static_cast<char>(0x80 | (code & 0x3F));
    }
  }

  std::string parse_string() {
    ++at;
    std::string out;
    for (;;) {
      if (at == text.size()) fail("unterminated string");
      const char c = text[at++];
      if (c == '"') return out;
      if (static_cast<unsigned char>(c) < 0x20) fail("control character in string");
      if (c != '\\') { out += c; continue; }
      if (at == text.size()) fail("unterminated escape");
      switch (text[at++]) {
      case '"': out += '"'; break;
      case '\\': out += '\\'; break;
      case '/': out += '/'; break;
      case 'b': out += '\b'; break;
      case 'f': out += '\f'; break;
      case 'n': out += '\n'; break;
      case 'r': out += '\r'; break;
      case 't': out += '\t'; break;
      case 'u': {
        uint32_t code = hex4();
        if (code >= 0xD800 && code < 0xDC00 && text.substr(at, 2) == "\\u") {
          const size_t mark = at;
          at += 2;
          const uint32_t low = hex4();
          if (low >= 0xDC00 && low < 0xE000) code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
          else at = mark;
        }
        append_utf8(out, code);
        break;
      }
      default: fail("invalid escape");
      }
    }
  }
};
}

const Value *Value::find(std::string_view key) const {
  const Value *found = nullptr;
  for (const auto &[name, value] : members)
    if (name == key) found = &value;
  return found;
}

Value parse(std::string_view text, size_t max_values) { return Parser(text, max_values).document(); }

std::string quote(std::string_view text) {
  std::string out = "\"";
  for (char c : text) {
    switch (c) {
    case '"': out += "\\\""; break;
    case '\\': out += "\\\\"; break;
    case '\n': out += "\\n"; break;
    case '\r': out += "\\r"; break;
    case '\t': out += "\\t"; break;
    default:
      if (static_cast<unsigned char>(c) < 0x20) {
        char escape[8];
        std::snprintf(escape, sizeof escape, "\\u%04x", static_cast<unsigned>(c));
        out += escape;
      } else {
        out += c;
      }
    }
  }
  return out + '"';
}
}
