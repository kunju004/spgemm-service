#pragma once
// Compressed Sparse Row (CSR) matrix.
//
//   vals    [nnz]      the stored numbers, row after row
//   col_idx [nnz]      the column of each stored number
//   row_ptr [rows+1]   row i owns positions [row_ptr[i], row_ptr[i+1])
//
// Invariants (checked by is_valid()):
//   * row_ptr.size() == rows + 1, row_ptr[0] == 0, row_ptr is non-decreasing
//   * row_ptr[rows] == col_idx.size() == vals.size()
//   * inside each row, column indices are strictly increasing and in [0, cols)
// "Strictly increasing" (sorted, no duplicates) is the canonical form.  It makes
// two matrices with the same entries bit-for-bit identical, which is what lets
// the correctness gate compare against scipy with == instead of "close enough".
//
// Ownership: all storage is std::vector, so this struct follows the "rule of
// zero".  The compiler-generated copy duplicates the arrays, the generated move
// steals the three heap buffers in O(1), and the destructor frees them (RAII).
// Returning a CsrMatrix by value from the kernel therefore never copies.
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "spgemm/span.hpp"

namespace spgemm {

using index_t = std::int32_t;   // column index / matrix dimension (4 bytes)
using offset_t = std::int64_t;  // row_ptr entry and nnz count (8 bytes, nnz of C can exceed 2^31)
using value_t = double;

struct Triplet {
  index_t row;
  index_t col;
  value_t val;
};

struct CsrMatrix {
  index_t rows = 0;
  index_t cols = 0;
  std::vector<offset_t> row_ptr{0};
  std::vector<index_t> col_idx;
  std::vector<value_t> vals;

  CsrMatrix() = default;
  CsrMatrix(index_t r, index_t c);  // empty r x c matrix (all rows empty)

  offset_t nnz() const noexcept { return row_ptr.back(); }
  index_t row_nnz(index_t i) const noexcept {
    return static_cast<index_t>(row_ptr[static_cast<std::size_t>(i) + 1] - row_ptr[static_cast<std::size_t>(i)]);
  }
  // Views of one row.  Valid while this matrix is alive and unmodified.
  Span<const index_t> row_cols(index_t i) const noexcept {
    return {col_idx.data() + row_ptr[static_cast<std::size_t>(i)], static_cast<std::size_t>(row_nnz(i))};
  }
  Span<const value_t> row_vals(index_t i) const noexcept {
    return {vals.data() + row_ptr[static_cast<std::size_t>(i)], static_cast<std::size_t>(row_nnz(i))};
  }

  // Bytes of the arrays under the model used everywhere in this project:
  // 4 B per column index + 8 B per value + 8 B per row_ptr entry.
  // (12 B per nonzero - the same figure SpGEMM Studio's simulator assumed.)
  std::size_t model_bytes() const noexcept {
    return static_cast<std::size_t>(nnz()) * (sizeof(index_t) + sizeof(value_t)) +
           row_ptr.size() * sizeof(offset_t);
  }

  // Returns true if every invariant above holds; otherwise false and, if `why`
  // is non-null, a short explanation.
  bool is_valid(std::string* why = nullptr) const;

  // Build a canonical CSR matrix from unordered (row, col, val) triplets.
  // Duplicate (row, col) pairs are summed in input order.  Explicit zeros are
  // kept (they are "structural" entries), matching scipy's COO -> CSR.
  // Throws std::invalid_argument on an out-of-range index.
  static CsrMatrix from_triplets(index_t rows, index_t cols, std::vector<Triplet> t);

  // Copy of this matrix without explicitly stored zero values.
  CsrMatrix without_explicit_zeros() const;
};

// Exact equality: same shape, same structure, values equal under IEEE ==.
bool operator==(const CsrMatrix& a, const CsrMatrix& b);
inline bool operator!=(const CsrMatrix& a, const CsrMatrix& b) { return !(a == b); }

}  // namespace spgemm
