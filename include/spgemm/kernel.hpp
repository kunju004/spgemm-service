#pragma once
// SpGEMM kernel variants.  All of them compute the same canonical CSR product;
// they differ only in HOW the partial sums of one output row are accumulated and
// in how the columns of B are traversed.  Every variant is checked against the
// same scipy reference set, so a performance claim can never come from a kernel
// that quietly computes something else.
//
// ACCUMULATORS (Stage 4)
//   kDense       array of B.cols doubles + occupied flags + touched list.
//                O(1) per update; memory 9 B x width per worker; the touched
//                slots are scattered, so a wide matrix misses cache on nearly
//                every write.
//   kHash        open-addressed table (linear probing, power-of-two capacity
//                sized per row).  Memory follows the row's work, not the matrix
//                width.  Costs a hash and a probe per update, and a sort of the
//                collected entries per row.
//   kSortedList  keeps the output row as a sorted (col, val) list and MERGES
//                each scaled row of B into it.  No hashing, perfectly
//                sequential memory, but O(result_length) per merge - it wins
//                only when rows are very short.
//
// BLOCKING (Stage 5)
//   block_cols > 0 splits B's columns into panels of that width and finishes one
//   panel of the output row at a time, so the accumulator's working set is
//   `block_cols` instead of `B.cols`.  Panels are visited in ascending order and
//   each A-nonzero keeps a cursor into its B row, so the total traversal cost is
//   unchanged (each B entry is still visited once) - only the locality changes.
//
// The tuning switches (prefetch, 64-byte alignment, arena) are Stage 7 and are
// off by default; each is kept only where it measurably helps.
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "spgemm/csr.hpp"

namespace spgemm {

enum class Accumulator { kDense, kHash, kSortedList };
const char* accumulator_name(Accumulator a) noexcept;
bool parse_accumulator(const std::string& s, Accumulator* out) noexcept;

struct KernelConfig {
  Accumulator acc = Accumulator::kDense;
  index_t block_cols = 0;  // 0 = no column blocking
  bool prefetch = false;   // Stage 7: prefetch the next B row
  bool arena = false;      // Stage 7: bump-allocate the output instead of vector growth
};

// Per-worker scratch.  Move-only: copying would duplicate a width-sized buffer,
// and two threads sharing one would be a data race.  Both are compile errors.
class Workspace {
 public:
  Workspace();
  ~Workspace();
  Workspace(const Workspace&) = delete;
  Workspace& operator=(const Workspace&) = delete;
  Workspace(Workspace&&) noexcept;
  Workspace& operator=(Workspace&&) noexcept;

  std::size_t bytes() const noexcept;        // resident scratch, for the memory report
  std::uint64_t allocations() const noexcept;  // growth events since construction

 private:
  friend CsrMatrix multiply(const CsrMatrix&, const CsrMatrix&, Workspace&, const KernelConfig&);
  friend struct WorkspaceAccess;

 public:
  struct Impl;  // defined in kernel.cpp; public only so the free row_* helpers there can name it

 private:
  std::unique_ptr<Impl> p_;
};

// C = A * B.  Throws std::invalid_argument if A.cols != B.rows.
CsrMatrix multiply(const CsrMatrix& A, const CsrMatrix& B, Workspace& ws, const KernelConfig& cfg);
CsrMatrix multiply(const CsrMatrix& A, const CsrMatrix& B, const KernelConfig& cfg = {});

// Per-row upper bound on distinct output columns = sum of B row lengths.
// Used to size the hash table and as the shortest-job-first key.
offset_t row_work(const CsrMatrix& A, const CsrMatrix& B, index_t i) noexcept;

// Same as count_products() in gustavson.hpp; declared here to keep kernel.cpp
// free of a dependency on the Stage 1 header.
offset_t count_products_fast(const CsrMatrix& A, const CsrMatrix& B);

}  // namespace spgemm
