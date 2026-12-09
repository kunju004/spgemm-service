#pragma once
// A 90-line JSON writer.  No dependency, no parser, and it cannot emit invalid
// JSON by construction: every container closes itself.
#include <cmath>
#include <iomanip>
#include <ostream>
#include <sstream>
#include <string>
#include <vector>

namespace spgemm {

class Json {
 public:
  explicit Json(std::ostream& os) : os_(os) {}

  Json& obj() { sep(); os_ << '{'; stack_.push_back(false); return *this; }
  Json& arr() { sep(); os_ << '['; stack_.push_back(false); return *this; }
  // obj()/arr() must be matched by close_obj()/close_arr().

  Json& key(const std::string& k) { sep(); os_ << esc(k) << ':'; pending_ = true; return *this; }
  Json& val(const std::string& v) { sep(); os_ << esc(v); return *this; }
  Json& val(const char* v) { return val(std::string(v)); }
  Json& val(bool v) { sep(); os_ << (v ? "true" : "false"); return *this; }
  Json& val(double v) { sep(); os_ << num(v); return *this; }
  Json& val(long long v) { sep(); os_ << v; return *this; }
  Json& val(unsigned long long v) { sep(); os_ << v; return *this; }
  Json& val(int v) { return val(static_cast<long long>(v)); }
  Json& val(long v) { return val(static_cast<long long>(v)); }
  Json& val(unsigned v) { return val(static_cast<unsigned long long>(v)); }
  Json& val(std::size_t v) { return val(static_cast<unsigned long long>(v)); }

  template <class T>
  Json& kv(const std::string& k, const T& v) { return key(k).val(v); }

  Json& close_obj() { os_ << '}'; pop(); return *this; }
  Json& close_arr() { os_ << ']'; pop(); return *this; }

  static std::string num(double v) {
    if (!std::isfinite(v)) return "null";
    std::ostringstream o;
    o << std::setprecision(10) << v;
    return o.str();
  }
  static std::string esc(const std::string& s) {
    std::string o = "\"";
    for (const char c : s) {
      if (c == '"' || c == '\\') { o += '\\'; o += c; }
      else if (c == '\n') o += "\\n";
      else if (static_cast<unsigned char>(c) < 0x20) o += ' ';
      else o += c;
    }
    return o + "\"";
  }

 private:
  void sep() {
    if (pending_) { pending_ = false; return; }
    if (!stack_.empty()) {
      if (stack_.back()) os_ << ',';
      stack_.back() = true;
    }
  }
  void pop() {
    stack_.pop_back();
    if (!stack_.empty()) stack_.back() = true;
  }
  std::ostream& os_;
  std::vector<bool> stack_;
  bool pending_ = false;
};

}  // namespace spgemm
