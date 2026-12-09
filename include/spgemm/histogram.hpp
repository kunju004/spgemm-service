#pragma once
// Lock-free, HdrHistogram-style latency histogram.
//
// WHY A HISTOGRAM AND NOT A VECTOR OF SAMPLES  (see docs/stage1_notes.md §3)
//   * push_back occasionally reallocates and copies every sample recorded so
//     far.  That copy lands inside one request's recording path and manufactures
//     an outlier - in the p99, which is the number we care about.
//   * A shared vector needs a mutex; lock wait time becomes latency, and the
//     instrumentation serializes exactly under the load that matters.
//   * Memory grows without bound (8 B/sample x 100k req/s = 2.9 GB/hour) and
//     evicts the working set of the kernel it is timing.
//
// HOW THE BUCKETING WORKS
//   Values are nanoseconds in [0, 2^40).  `kPrecisionBits` = P (default 11)
//   gives S = 2^P sub-buckets and a bounded RELATIVE error of 2^-(P-1)
//   (0.098% at P=11) across the whole range - unlike fixed-width buckets, which
//   are either too coarse at 1 ms or waste memory at 1 us.
//     v <  S : index = v                                   (linear region)
//     v >= S : shift = floor(log2 v) - (P-1)
//              index = (shift + 1) * S/2 + ((v >> shift) - S/2)
//   Each successive binade gets S/2 buckets, so index is contiguous and
//   monotone in v.  Total: 31,744 counters = 254 KB at P=11.
//
// CONCURRENCY
//   record() is one index computation plus counts_[i].fetch_add(1, relaxed).
//   `relaxed` is correct here: a counter needs atomicity, not ordering - no
//   other memory is published through it, and readers only run after the
//   workers have been joined (which is itself an acquire/release edge).
//   min/max use a compare_exchange_weak loop (no fetch_min exists before C++26).
//
//   A SHARED histogram is correct but every worker writes the same hot cache
//   lines.  Per-worker histograms merged at the end avoid that; the cost of
//   each is measured in apps/bench_pipeline.cpp rather than assumed.
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace spgemm {

class Histogram {
 public:
  static constexpr int kPrecisionBits = 11;                  // P
  static constexpr std::uint64_t kSub = 1ULL << kPrecisionBits;  // S = 2048
  static constexpr int kMaxShift = 40 - kPrecisionBits + 1;      // covers ~18 minutes
  static constexpr std::size_t kBuckets = static_cast<std::size_t>(kMaxShift + 2) * (kSub / 2);

  Histogram();
  Histogram(const Histogram&) = delete;
  Histogram& operator=(const Histogram&) = delete;
  // Movable, but NOT atomically: std::atomic is not movable precisely because
  // a move is not a single atomic step.  These are safe only when no other
  // thread is touching the histogram - true at the merge point, which happens
  // after every worker has been joined.  Needed so PipelineMetrics (which holds
  // four histograms by value) can be returned from stop_and_join().
  Histogram(Histogram&& other) noexcept;
  Histogram& operator=(Histogram&& other) noexcept;

  // Index of the bucket holding `v` nanoseconds.  Saturates at the last bucket.
  static std::size_t bucket_index(std::uint64_t v) noexcept;
  // Inclusive lower / exclusive upper bound of bucket `i`.
  static std::uint64_t bucket_lower(std::size_t i) noexcept;
  static std::uint64_t bucket_upper(std::size_t i) noexcept;

  void record(std::uint64_t ns) noexcept;        // the hot path
  void merge(const Histogram& other) noexcept;   // counts add element-wise
  void reset() noexcept;

  std::uint64_t count() const noexcept { return count_.load(std::memory_order_relaxed); }
  std::uint64_t min() const noexcept;
  std::uint64_t max() const noexcept { return max_.load(std::memory_order_relaxed); }
  double mean() const noexcept;
  // Nearest-rank percentile, q in [0,1].  Returns the bucket's representative
  // value (its midpoint), accurate to +/- 2^-(P-1) relative.  0 if empty.
  std::uint64_t percentile(double q) const noexcept;
  // Fraction of recorded values strictly greater than `ns` - used for SLO
  // breach rates without a second pass over the data.
  double fraction_above(std::uint64_t ns) const noexcept;

  // (lower_ns, count) for every non-empty bucket; for plotting the distribution.
  std::vector<std::pair<std::uint64_t, std::uint64_t>> nonempty() const;

 private:
  std::vector<std::atomic<std::uint64_t>> counts_;
  std::atomic<std::uint64_t> count_{0};
  std::atomic<std::uint64_t> total_{0};
  std::atomic<std::uint64_t> min_{UINT64_MAX};
  std::atomic<std::uint64_t> max_{0};
};

}  // namespace spgemm
