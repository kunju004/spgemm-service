#include "spgemm/csr.hpp"

#include <algorithm>
#include <stdexcept>

namespace spgemm {

CsrMatrix::CsrMatrix(index_t r, index_t c) : rows(r), cols(c), row_ptr(static_cast<std::size_t>(r) + 1, 0) {
  if (r < 0 || c < 0) throw std::invalid_argument("CsrMatrix: negative dimension");
}

bool CsrMatrix::is_valid(std::string* why) const {
  auto fail = [&](const char* msg) {
    if (why) *why = msg;
    return false;
  };
  if (rows < 0 || cols < 0) return fail("negative dimension");
  if (row_ptr.size() != static_cast<std::size_t>(rows) + 1) return fail("row_ptr.size() != rows+1");
  if (row_ptr.front() != 0) return fail("row_ptr[0] != 0");
  if (col_idx.size() != vals.size()) return fail("col_idx.size() != vals.size()");
  if (static_cast<std::size_t>(row_ptr.back()) != col_idx.size()) return fail("row_ptr[rows] != nnz");
  for (index_t i = 0; i < rows; ++i) {
    const offset_t b = row_ptr[static_cast<std::size_t>(i)], e = row_ptr[static_cast<std::size_t>(i) + 1];
    if (e < b) return fail("row_ptr decreases");
    for (offset_t p = b; p < e; ++p) {
      const index_t c = col_idx[static_cast<std::size_t>(p)];
      if (c < 0 || c >= cols) return fail("column index out of range");
      if (p > b && col_idx[static_cast<std::size_t>(p) - 1] >= c) return fail("columns not strictly increasing within a row");
    }
  }
  return true;
}

CsrMatrix CsrMatrix::from_triplets(index_t rows, index_t cols, std::vector<Triplet> t) {
  CsrMatrix m(rows, cols);
  for (const Triplet& x : t) {
    if (x.row < 0 || x.row >= rows || x.col < 0 || x.col >= cols)
      throw std::invalid_argument("from_triplets: index out of range");
  }
  // stable_sort keeps duplicates in input order, so their sum is order-deterministic.
  std::stable_sort(t.begin(), t.end(), [](const Triplet& a, const Triplet& b) {
    return a.row != b.row ? a.row < b.row : a.col < b.col;
  });
  m.col_idx.reserve(t.size());
  m.vals.reserve(t.size());
  index_t cur_row = 0;
  for (std::size_t k = 0; k < t.size();) {
    const Triplet& x = t[k];
    value_t sum = x.val;
    std::size_t j = k + 1;
    while (j < t.size() && t[j].row == x.row && t[j].col == x.col) sum += t[j++].val;
    while (cur_row < x.row) m.row_ptr[static_cast<std::size_t>(++cur_row)] = static_cast<offset_t>(m.col_idx.size());
    m.col_idx.push_back(x.col);
    m.vals.push_back(sum);
    k = j;
  }
  while (cur_row < rows) m.row_ptr[static_cast<std::size_t>(++cur_row)] = static_cast<offset_t>(m.col_idx.size());
  return m;
}

CsrMatrix CsrMatrix::without_explicit_zeros() const {
  CsrMatrix out(rows, cols);
  out.col_idx.reserve(col_idx.size());
  out.vals.reserve(vals.size());
  for (index_t i = 0; i < rows; ++i) {
    for (offset_t p = row_ptr[static_cast<std::size_t>(i)]; p < row_ptr[static_cast<std::size_t>(i) + 1]; ++p) {
      if (vals[static_cast<std::size_t>(p)] != 0.0) {
        out.col_idx.push_back(col_idx[static_cast<std::size_t>(p)]);
        out.vals.push_back(vals[static_cast<std::size_t>(p)]);
      }
    }
    out.row_ptr[static_cast<std::size_t>(i) + 1] = static_cast<offset_t>(out.col_idx.size());
  }
  return out;
}

bool operator==(const CsrMatrix& a, const CsrMatrix& b) {
  return a.rows == b.rows && a.cols == b.cols && a.row_ptr == b.row_ptr && a.col_idx == b.col_idx &&
         a.vals == b.vals;
}

}  // namespace spgemm
