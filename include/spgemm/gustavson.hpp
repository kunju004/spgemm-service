#pragma once
// Stage 1 kernel: single-threaded row-wise SpGEMM (Gustavson) with a DENSE
// accumulator.  C = A * B, all CSR.
//
// For each row i of A:
//     for each stored a_ik in row i:            (k = column of a_ik)
//         for each stored b_kj in row k of B:   (j = column of b_kj)
//             acc[j] += a_ik * b_kj             <- one multiply + one add = 2 FLOPs
//     gather the touched columns of acc, sorted, into row i of C; clear them.
//
// Dense accumulator = an array of B.cols doubles plus an "occupied" flag per
// slot and a list of touched slots.  Cost per output row is proportional to the
// work done in that row, NOT to B.cols, because only touched slots are cleared.
#include <vector>

#include "spgemm/csr.hpp"

namespace spgemm {

// Scratch memory for one worker.  Reuse it across requests: allocating a
// B.cols-sized array per request would put the allocator inside the latency
// we are trying to measure.  Move-only on purpose - two threads must never
// share one (it is mutable state), and copying it would hide a large memcpy.
class GustavsonWorkspace {
 public:
  GustavsonWorkspace() = default;
  GustavsonWorkspace(const GustavsonWorkspace&) = delete;
  GustavsonWorkspace& operator=(const GustavsonWorkspace&) = delete;
  GustavsonWorkspace(GustavsonWorkspace&&) noexcept = default;
  GustavsonWorkspace& operator=(GustavsonWorkspace&&) noexcept = default;

  // Ensure capacity for output width `cols`.  Grows, never shrinks; slots are
  // always left zero / unoccupied between calls (the kernel restores them).
  void prepare(index_t cols);

 private:
  friend CsrMatrix multiply_gustavson(const CsrMatrix&, const CsrMatrix&, GustavsonWorkspace&);
  std::vector<value_t> acc_;
  std::vector<unsigned char> occupied_;
  std::vector<index_t> touched_;
};

// Number of scalar multiplications the product performs:
//   products = sum over stored a_ik of nnz(row k of B).
// Useful FLOPs = 2 * products (one multiply and one add each).  Cost: O(nnz(A)).
offset_t count_products(const CsrMatrix& A, const CsrMatrix& B);

// Throws std::invalid_argument if A.cols != B.rows.
// Result is canonical CSR (sorted columns).  Entries whose accumulated sum is
// exactly 0.0 (cancellation) are NOT stored - this is scipy.sparse's behavior
// (csr_matmat skips zero sums), and it is what "matches scipy exactly" requires.
CsrMatrix multiply_gustavson(const CsrMatrix& A, const CsrMatrix& B, GustavsonWorkspace& ws);

// Convenience overload that allocates a temporary workspace.
CsrMatrix multiply_gustavson(const CsrMatrix& A, const CsrMatrix& B);

}  // namespace spgemm
