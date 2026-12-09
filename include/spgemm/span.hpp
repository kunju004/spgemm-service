#pragma once
// A minimal non-owning view over contiguous memory.
//
// std::span is C++20; this project is C++17, so we ship the small subset we
// need with the same interface and semantics.  When the project moves to
// C++20 this file can become `template <class T> using Span = std::span<T>;`
// and nothing else changes.
//
// A span is a (pointer, length) pair.  It does NOT own the memory: it is valid
// only while the owner (e.g. the CsrMatrix's std::vector) is alive and not
// reallocated.  Passing a Span by value is two machine words - cheap - and it
// replaces the C idiom of "pointer + separate length" with one type that
// cannot get the two out of sync.
#include <cassert>
#include <cstddef>

namespace spgemm {

template <class T>
class Span {
 public:
  using element_type = T;
  using size_type = std::size_t;

  constexpr Span() noexcept = default;
  constexpr Span(T* data, size_type size) noexcept : data_(data), size_(size) {}

  constexpr T* data() const noexcept { return data_; }
  constexpr size_type size() const noexcept { return size_; }
  constexpr bool empty() const noexcept { return size_ == 0; }
  constexpr T* begin() const noexcept { return data_; }
  constexpr T* end() const noexcept { return data_ + size_; }
  constexpr T& operator[](size_type i) const noexcept {
    assert(i < size_);  // debug-only bounds check, free in Release
    return data_[i];
  }

 private:
  T* data_ = nullptr;
  size_type size_ = 0;
};

}  // namespace spgemm
