#include "spgemm/parallel.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <numeric>
#include <stdexcept>
#include <thread>

#include "spgemm/sysinfo.hpp"

namespace spgemm {

const char* row_policy_name(RowPolicy p) noexcept {
  switch (p) {
    case RowPolicy::kStaticBlock: return "static_block";
    case RowPolicy::kDynamicChunk: return "dynamic_chunk";
    case RowPolicy::kHeavyFirst: return "heavy_first";
    case RowPolicy::kWorkStealing: return "work_stealing";
  }
  return "?";
}

bool parse_row_policy(const std::string& s, RowPolicy* out) noexcept {
  if (s == "static_block" || s == "static") { *out = RowPolicy::kStaticBlock; return true; }
  if (s == "dynamic_chunk" || s == "dynamic") { *out = RowPolicy::kDynamicChunk; return true; }
  if (s == "heavy_first" || s == "heavy") { *out = RowPolicy::kHeavyFirst; return true; }
  if (s == "work_stealing" || s == "steal") { *out = RowPolicy::kWorkStealing; return true; }
  return false;
}

double ParallelStats::imbalance() const noexcept {
  if (busy_ns.empty()) return 1.0;
  const double sum = static_cast<double>(std::accumulate(busy_ns.begin(), busy_ns.end(), std::uint64_t{0}));
  if (sum <= 0) return 1.0;
  const double mean = sum / static_cast<double>(busy_ns.size());
  return static_cast<double>(*std::max_element(busy_ns.begin(), busy_ns.end())) / mean;
}

namespace {

// (cursor, end) packed into one 64-bit word; see the header for why one word.
class StealDeque {
 public:
  void reset(index_t lo, index_t hi) noexcept { w_.store(pack(lo, hi), std::memory_order_relaxed); }
  // Owner takes from the front.  Returns false when the range is empty.
  bool take_front(index_t* out) noexcept {
    std::uint64_t w = w_.load(std::memory_order_acquire);
    for (;;) {
      const index_t c = cur(w), e = end(w);
      if (c >= e) return false;
      if (w_.compare_exchange_weak(w, pack(c + 1, e), std::memory_order_acq_rel, std::memory_order_acquire)) {
        *out = c;
        return true;
      }
    }
  }
  // Thief takes from the back.
  bool steal_back(index_t* out) noexcept {
    std::uint64_t w = w_.load(std::memory_order_acquire);
    for (;;) {
      const index_t c = cur(w), e = end(w);
      if (c >= e) return false;
      if (w_.compare_exchange_weak(w, pack(c, e - 1), std::memory_order_acq_rel, std::memory_order_acquire)) {
        *out = e - 1;
        return true;
      }
    }
  }

 private:
  static std::uint64_t pack(index_t c, index_t e) noexcept {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(c)) << 32) | static_cast<std::uint32_t>(e);
  }
  static index_t cur(std::uint64_t w) noexcept { return static_cast<index_t>(static_cast<std::uint32_t>(w >> 32)); }
  static index_t end(std::uint64_t w) noexcept { return static_cast<index_t>(static_cast<std::uint32_t>(w)); }
  // 64 bytes apart from anything else: two threads CAS-ing neighbouring deques
  // would otherwise ping-pong one cache line between cores.
  alignas(64) std::atomic<std::uint64_t> w_{0};
  char pad_[64 - sizeof(std::atomic<std::uint64_t>)]{};
};

struct RowLoc {
  int thread = -1;
  std::size_t off = 0;
  index_t len = 0;
};

}  // namespace

CsrMatrix multiply_parallel(const CsrMatrix& A, const CsrMatrix& B, int threads, RowPolicy policy,
                            const KernelConfig& cfg, ParallelStats* stats, index_t chunk, bool pin) {
  if (A.cols != B.rows) throw std::invalid_argument("multiply_parallel: A.cols != B.rows");
  if (threads < 1) threads = 1;
  if (chunk < 1) chunk = 1;
  const index_t n = A.rows;

  // Heavy-first needs the per-row cost up front.  O(nnz(A)), i.e. cheap next to
  // the multiply, and it is INCLUDED in the measured time - the policy pays for
  // its own bookkeeping.
  std::vector<index_t> order;
  if (policy == RowPolicy::kHeavyFirst) {
    std::vector<offset_t> w(static_cast<std::size_t>(n));
    order.resize(static_cast<std::size_t>(n));
    for (index_t i = 0; i < n; ++i) { w[i] = row_work(A, B, i); order[i] = i; }
    std::sort(order.begin(), order.end(), [&w](index_t a, index_t b) { return w[a] > w[b]; });
  }

  std::vector<RowLoc> loc(static_cast<std::size_t>(n));
  std::vector<std::vector<index_t>> tc(static_cast<std::size_t>(threads));
  std::vector<std::vector<value_t>> tv(static_cast<std::size_t>(threads));
  std::vector<std::uint64_t> busy(static_cast<std::size_t>(threads), 0), rows_done(static_cast<std::size_t>(threads), 0);
  std::vector<offset_t> work_done(static_cast<std::size_t>(threads), 0);
  std::atomic<index_t> cursor{0};
  std::atomic<std::uint64_t> steals{0};
  std::vector<StealDeque> deques(static_cast<std::size_t>(threads));
  if (policy == RowPolicy::kWorkStealing)
    for (int t = 0; t < threads; ++t)
      deques[static_cast<std::size_t>(t)].reset(static_cast<index_t>(static_cast<std::int64_t>(n) * t / threads),
                                                static_cast<index_t>(static_cast<std::int64_t>(n) * (t + 1) / threads));

  auto worker = [&](int t) {
    if (pin) pin_current_thread_to_cpu(static_cast<unsigned>(t));
    const auto t0 = std::chrono::steady_clock::now();
    Workspace ws;
    KernelConfig one = cfg;
    std::vector<index_t>& myc = tc[static_cast<std::size_t>(t)];
    std::vector<value_t>& myv = tv[static_cast<std::size_t>(t)];
    std::uint64_t my_rows = 0, my_steals = 0;
    offset_t my_work = 0;

    auto do_row = [&](index_t i) {
      // One row of C.  Building a 1-row CsrMatrix keeps every policy on exactly
      // the same kernel code path as the single-threaded build, so a scheduling
      // comparison is never confounded by a different inner loop.
      CsrMatrix Arow(1, A.cols);
      const offset_t b = A.row_ptr[static_cast<std::size_t>(i)], e = A.row_ptr[static_cast<std::size_t>(i) + 1];
      Arow.row_ptr[1] = e - b;
      Arow.col_idx.assign(A.col_idx.begin() + b, A.col_idx.begin() + e);
      Arow.vals.assign(A.vals.begin() + b, A.vals.begin() + e);
      const CsrMatrix Crow = multiply(Arow, B, ws, one);
      RowLoc& L = loc[static_cast<std::size_t>(i)];
      L.thread = t;
      L.off = myc.size();
      L.len = static_cast<index_t>(Crow.nnz());
      myc.insert(myc.end(), Crow.col_idx.begin(), Crow.col_idx.end());
      myv.insert(myv.end(), Crow.vals.begin(), Crow.vals.end());
      ++my_rows;
      my_work += e - b;
    };

    switch (policy) {
      case RowPolicy::kStaticBlock: {
        const index_t lo = static_cast<index_t>(static_cast<std::int64_t>(n) * t / threads);
        const index_t hi = static_cast<index_t>(static_cast<std::int64_t>(n) * (t + 1) / threads);
        for (index_t i = lo; i < hi; ++i) do_row(i);
        break;
      }
      case RowPolicy::kDynamicChunk:
      case RowPolicy::kHeavyFirst: {
        for (;;) {
          const index_t s = cursor.fetch_add(chunk, std::memory_order_relaxed);
          if (s >= n) break;
          const index_t e = std::min<index_t>(s + chunk, n);
          for (index_t k = s; k < e; ++k) do_row(policy == RowPolicy::kHeavyFirst ? order[static_cast<std::size_t>(k)] : k);
        }
        break;
      }
      case RowPolicy::kWorkStealing: {
        index_t i = 0;
        for (;;) {
          if (deques[static_cast<std::size_t>(t)].take_front(&i)) { do_row(i); continue; }
          bool stole = false;
          for (int v = 1; v < threads; ++v) {
            const int victim = (t + v) % threads;
            if (deques[static_cast<std::size_t>(victim)].steal_back(&i)) { do_row(i); ++my_steals; stole = true; break; }
          }
          if (!stole) break;  // every deque empty: all rows are accounted for
        }
        break;
      }
    }
    busy[static_cast<std::size_t>(t)] = ns_since(t0);
    rows_done[static_cast<std::size_t>(t)] = my_rows;
    work_done[static_cast<std::size_t>(t)] = my_work;
    steals.fetch_add(my_steals, std::memory_order_relaxed);
  };

  std::vector<std::thread> pool;
  pool.reserve(static_cast<std::size_t>(threads));
  for (int t = 1; t < threads; ++t) pool.emplace_back(worker, t);
  worker(0);
  for (auto& th : pool) th.join();  // the acquire edge that publishes every thread's buffers

  const auto a0 = std::chrono::steady_clock::now();
  CsrMatrix C(A.rows, B.cols);
  for (index_t i = 0; i < n; ++i)
    C.row_ptr[static_cast<std::size_t>(i) + 1] = C.row_ptr[static_cast<std::size_t>(i)] + loc[static_cast<std::size_t>(i)].len;
  C.col_idx.resize(static_cast<std::size_t>(C.row_ptr.back()));
  C.vals.resize(static_cast<std::size_t>(C.row_ptr.back()));
  for (index_t i = 0; i < n; ++i) {
    const RowLoc& L = loc[static_cast<std::size_t>(i)];
    if (!L.len) continue;
    std::copy_n(tc[static_cast<std::size_t>(L.thread)].begin() + static_cast<std::ptrdiff_t>(L.off), L.len,
                C.col_idx.begin() + static_cast<std::ptrdiff_t>(C.row_ptr[static_cast<std::size_t>(i)]));
    std::copy_n(tv[static_cast<std::size_t>(L.thread)].begin() + static_cast<std::ptrdiff_t>(L.off), L.len,
                C.vals.begin() + static_cast<std::ptrdiff_t>(C.row_ptr[static_cast<std::size_t>(i)]));
  }
  if (stats) {
    stats->busy_ns = busy;
    stats->rows = rows_done;
    stats->work = work_done;
    stats->steals = steals.load(std::memory_order_relaxed);
    stats->assemble_ns = ns_since(a0);
  }
  return C;
}

}  // namespace spgemm
