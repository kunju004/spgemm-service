#include "spgemm/gustavson.hpp"

#include <algorithm>
#include <stdexcept>

namespace spgemm {

void GustavsonWorkspace::prepare(index_t cols) {
  const std::size_t n = static_cast<std::size_t>(cols);
  if (acc_.size() < n) {
    acc_.assign(n, 0.0);
    occupied_.assign(n, 0);
  }
  touched_.clear();
  if (touched_.capacity() < n) touched_.reserve(n);  // a row of C can touch at most `cols` slots: no growth in the hot loop
}

offset_t count_products(const CsrMatrix& A, const CsrMatrix& B) {
  if (A.cols != B.rows) throw std::invalid_argument("count_products: A.cols != B.rows");
  offset_t total = 0;
  for (offset_t p = 0; p < A.nnz(); ++p) total += B.row_nnz(A.col_idx[static_cast<std::size_t>(p)]);
  return total;
}

CsrMatrix multiply_gustavson(const CsrMatrix& A, const CsrMatrix& B, GustavsonWorkspace& ws) {
  if (A.cols != B.rows) throw std::invalid_argument("multiply_gustavson: A.cols != B.rows");
  ws.prepare(B.cols);

  CsrMatrix C(A.rows, B.cols);
  // One-pass construction: the output size is unknown until we are done, so
  // reserve an upper bound (number of products, capped) and let the vectors grow
  // beyond that only if the cap was hit.  Unused reserved memory is never touched.
  const offset_t products = count_products(A, B);
  constexpr offset_t kReserveCap = offset_t{1} << 25;
  const offset_t reserve_n = std::min<offset_t>(products, kReserveCap);
  C.col_idx.reserve(static_cast<std::size_t>(reserve_n));
  C.vals.reserve(static_cast<std::size_t>(reserve_n));

  // Raw pointers in the hot loop: no bounds checks, no repeated .data() calls.
  const offset_t* a_ptr = A.row_ptr.data();
  const index_t* a_col = A.col_idx.data();
  const value_t* a_val = A.vals.data();
  const offset_t* b_ptr = B.row_ptr.data();
  const index_t* b_col = B.col_idx.data();
  const value_t* b_val = B.vals.data();
  value_t* acc = ws.acc_.data();
  unsigned char* occ = ws.occupied_.data();
  std::vector<index_t>& touched = ws.touched_;

  for (index_t i = 0; i < A.rows; ++i) {
    touched.clear();
    for (offset_t p = a_ptr[i]; p < a_ptr[i + 1]; ++p) {
      const index_t k = a_col[p];
      const value_t a = a_val[p];
      for (offset_t q = b_ptr[k]; q < b_ptr[k + 1]; ++q) {
        const index_t j = b_col[q];
        if (!occ[j]) {  // first touch of column j in this output row
          occ[j] = 1;
          touched.push_back(j);
        }
        acc[j] += a * b_val[q];
      }
    }
    std::sort(touched.begin(), touched.end());  // canonical (sorted) output row
    for (const index_t j : touched) {
      // Drop sums that are exactly 0.0 (cancellation), as scipy's csr_matmat does,
      // so that "matches scipy exactly" includes the sparsity pattern.
      if (acc[j] != 0.0) {
        C.col_idx.push_back(j);
        C.vals.push_back(acc[j]);
      }
      acc[j] = 0.0;  // restore the invariant: workspace is clean between rows
      occ[j] = 0;
    }
    C.row_ptr[static_cast<std::size_t>(i) + 1] = static_cast<offset_t>(C.col_idx.size());
  }
  return C;  // NRVO / move: the three vectors' buffers are handed over, not copied
}

CsrMatrix multiply_gustavson(const CsrMatrix& A, const CsrMatrix& B) {
  GustavsonWorkspace ws;
  return multiply_gustavson(A, B, ws);
}

}  // namespace spgemm
