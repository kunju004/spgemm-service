#pragma once
// Multi-threaded SpGEMM: the rows of C are independent, so they can be shared
// out between worker threads.  WHICH rows go to WHICH thread is the entire
// question, because power-law matrices make row cost wildly uneven - in our
// generated inputs the busiest 5% of rows carry most of the work, so a naive
// equal split leaves most threads idle waiting for one straggler.
//
// POLICIES
//   kStaticBlock   equal CONTIGUOUS row ranges, decided before any work starts.
//                  Zero coordination; worst case on skewed input.
//   kDynamicChunk  one shared atomic cursor; a free thread grabs the next chunk.
//                  Self-balancing, one fetch_add per chunk.
//   kHeavyFirst    rows sorted by estimated work descending, then handed out
//                  dynamically, so the long poles start first and the short rows
//                  fill the tail.  (SpGEMM Studio modelled this; here it is run.)
//   kWorkStealing  each thread owns a contiguous range and takes rows from its
//                  front; when its range is empty it steals from the BACK of
//                  another thread's range.  No shared cursor in the common case.
//
// MEMORY ORDERING.  A stealing deque is a 64-bit word holding (cursor, end) and
// is advanced with one compare_exchange_weak(acq_rel).  Packing both counters
// into ONE word is what makes it correct: with two separate atomics, an owner
// taking the front item and a thief taking the back item can both succeed on the
// last remaining row and the row is computed twice.  One word, one CAS, no race.
// The per-thread result buffers need no ordering at all - each thread writes to
// rows no other thread touches - and the join at the end is the release/acquire
// edge that publishes everything to the assembling thread.
#include <cstdint>
#include <string>
#include <vector>

#include "spgemm/csr.hpp"
#include "spgemm/kernel.hpp"

namespace spgemm {

enum class RowPolicy { kStaticBlock, kDynamicChunk, kHeavyFirst, kWorkStealing };
const char* row_policy_name(RowPolicy p) noexcept;
bool parse_row_policy(const std::string& s, RowPolicy* out) noexcept;

struct ParallelStats {
  std::vector<std::uint64_t> busy_ns;   // per thread
  std::vector<std::uint64_t> rows;      // per thread
  std::vector<offset_t> work;           // per thread, in products
  std::uint64_t steals = 0;             // kWorkStealing only
  std::uint64_t assemble_ns = 0;        // final copy into one CSR
  // max(busy) / mean(busy); 1.0 is perfect balance.  The number that says
  // whether a policy worked.
  double imbalance() const noexcept;
};

CsrMatrix multiply_parallel(const CsrMatrix& A, const CsrMatrix& B, int threads, RowPolicy policy,
                            const KernelConfig& cfg, ParallelStats* stats = nullptr,
                            index_t chunk = 64, bool pin = false);

}  // namespace spgemm
