#include "spgemm/histogram.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace spgemm {
namespace {
// floor(log2(v)) for v >= 1.
inline int floor_log2(std::uint64_t v) noexcept { return 63 - __builtin_clzll(v); }
}  // namespace

Histogram::Histogram() : counts_(kBuckets) {
  for (auto& c : counts_) c.store(0, std::memory_order_relaxed);
}

Histogram::Histogram(Histogram&& o) noexcept
    : counts_(std::move(o.counts_)),
      count_(o.count_.load(std::memory_order_relaxed)),
      total_(o.total_.load(std::memory_order_relaxed)),
      min_(o.min_.load(std::memory_order_relaxed)),
      max_(o.max_.load(std::memory_order_relaxed)) {
  o.count_.store(0, std::memory_order_relaxed);
  o.total_.store(0, std::memory_order_relaxed);
  o.min_.store(UINT64_MAX, std::memory_order_relaxed);
  o.max_.store(0, std::memory_order_relaxed);
}

Histogram& Histogram::operator=(Histogram&& o) noexcept {
  if (this != &o) {
    counts_ = std::move(o.counts_);
    count_.store(o.count_.load(std::memory_order_relaxed), std::memory_order_relaxed);
    total_.store(o.total_.load(std::memory_order_relaxed), std::memory_order_relaxed);
    min_.store(o.min_.load(std::memory_order_relaxed), std::memory_order_relaxed);
    max_.store(o.max_.load(std::memory_order_relaxed), std::memory_order_relaxed);
    o.count_.store(0, std::memory_order_relaxed);
    o.total_.store(0, std::memory_order_relaxed);
    o.min_.store(UINT64_MAX, std::memory_order_relaxed);
    o.max_.store(0, std::memory_order_relaxed);
  }
  return *this;
}

std::size_t Histogram::bucket_index(std::uint64_t v) noexcept {
  if (v < kSub) return static_cast<std::size_t>(v);
  const int shift = floor_log2(v) - (kPrecisionBits - 1);
  if (shift > kMaxShift) return kBuckets - 1;  // saturate rather than overflow
  const std::uint64_t sub = (v >> shift) - kSub / 2;
  return static_cast<std::size_t>(shift + 1) * (kSub / 2) + static_cast<std::size_t>(sub);
}

std::uint64_t Histogram::bucket_lower(std::size_t i) noexcept {
  if (i < kSub) return i;
  const std::size_t half = kSub / 2;
  const int shift = static_cast<int>(i / half) - 1;
  const std::uint64_t sub = i % half + half;
  return sub << shift;
}

std::uint64_t Histogram::bucket_upper(std::size_t i) noexcept {
  if (i + 1 >= kBuckets) return UINT64_MAX;
  return bucket_lower(i + 1);
}

void Histogram::record(std::uint64_t ns) noexcept {
  counts_[bucket_index(ns)].fetch_add(1, std::memory_order_relaxed);
  count_.fetch_add(1, std::memory_order_relaxed);
  total_.fetch_add(ns, std::memory_order_relaxed);
  // No fetch_min/fetch_max before C++26: CAS loop, and it only spins while a
  // genuinely smaller/larger value is racing, which is rare after warm-up.
  std::uint64_t m = min_.load(std::memory_order_relaxed);
  while (ns < m && !min_.compare_exchange_weak(m, ns, std::memory_order_relaxed)) {}
  std::uint64_t M = max_.load(std::memory_order_relaxed);
  while (ns > M && !max_.compare_exchange_weak(M, ns, std::memory_order_relaxed)) {}
}

void Histogram::merge(const Histogram& other) noexcept {
  for (std::size_t i = 0; i < kBuckets; ++i) {
    const std::uint64_t c = other.counts_[i].load(std::memory_order_relaxed);
    if (c) counts_[i].fetch_add(c, std::memory_order_relaxed);
  }
  count_.fetch_add(other.count(), std::memory_order_relaxed);
  total_.fetch_add(other.total_.load(std::memory_order_relaxed), std::memory_order_relaxed);
  std::uint64_t m = min_.load(std::memory_order_relaxed), om = other.min_.load(std::memory_order_relaxed);
  while (om < m && !min_.compare_exchange_weak(m, om, std::memory_order_relaxed)) {}
  std::uint64_t M = max_.load(std::memory_order_relaxed), oM = other.max_.load(std::memory_order_relaxed);
  while (oM > M && !max_.compare_exchange_weak(M, oM, std::memory_order_relaxed)) {}
}

void Histogram::reset() noexcept {
  for (auto& c : counts_) c.store(0, std::memory_order_relaxed);
  count_.store(0, std::memory_order_relaxed);
  total_.store(0, std::memory_order_relaxed);
  min_.store(UINT64_MAX, std::memory_order_relaxed);
  max_.store(0, std::memory_order_relaxed);
}

std::uint64_t Histogram::min() const noexcept {
  const std::uint64_t m = min_.load(std::memory_order_relaxed);
  return m == UINT64_MAX ? 0 : m;
}

double Histogram::mean() const noexcept {
  const std::uint64_t n = count();
  return n ? static_cast<double>(total_.load(std::memory_order_relaxed)) / static_cast<double>(n) : 0.0;
}

std::uint64_t Histogram::percentile(double q) const noexcept {
  const std::uint64_t n = count();
  if (!n) return 0;
  q = std::min(1.0, std::max(0.0, q));
  // Nearest rank, matching spgemm::percentile_sorted so offline and online
  // percentiles mean the same thing.
  const std::uint64_t want = q <= 0.0 ? 1 : static_cast<std::uint64_t>(std::ceil(q * static_cast<double>(n)));
  std::uint64_t seen = 0;
  for (std::size_t i = 0; i < kBuckets; ++i) {
    seen += counts_[i].load(std::memory_order_relaxed);
    if (seen >= want) {
      const std::uint64_t lo = bucket_lower(i), hi = bucket_upper(i);
      return hi == UINT64_MAX ? lo : lo + (hi - lo) / 2;  // bucket midpoint
    }
  }
  return max();
}

double Histogram::fraction_above(std::uint64_t ns) const noexcept {
  const std::uint64_t n = count();
  if (!n) return 0.0;
  std::uint64_t above = 0;
  for (std::size_t i = bucket_index(ns) + 1; i < kBuckets; ++i)
    above += counts_[i].load(std::memory_order_relaxed);
  return static_cast<double>(above) / static_cast<double>(n);
}

std::vector<std::pair<std::uint64_t, std::uint64_t>> Histogram::nonempty() const {
  std::vector<std::pair<std::uint64_t, std::uint64_t>> out;
  for (std::size_t i = 0; i < kBuckets; ++i) {
    const std::uint64_t c = counts_[i].load(std::memory_order_relaxed);
    if (c) out.emplace_back(bucket_lower(i), c);
  }
  return out;
}

}  // namespace spgemm
