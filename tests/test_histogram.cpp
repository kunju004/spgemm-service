#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <random>
#include <thread>
#include <numeric>
#include <vector>

#include "spgemm/histogram.hpp"
#include "spgemm/stats.hpp"

using namespace spgemm;

TEST(Histogram, BucketIndexIsMonotoneAndRoundTrips) {
  std::size_t prev = 0;
  for (std::uint64_t v = 0; v < 100000; ++v) {
    const std::size_t i = Histogram::bucket_index(v);
    EXPECT_GE(i, prev) << "non-monotone at " << v;
    prev = i;
    EXPECT_LE(Histogram::bucket_lower(i), v);
    EXPECT_GT(Histogram::bucket_upper(i), v);
  }
  // Lower bound of a bucket maps back to that bucket, over the whole range.
  for (std::size_t i = 0; i < Histogram::kBuckets - 1; ++i)
    EXPECT_EQ(Histogram::bucket_index(Histogram::bucket_lower(i)), i) << "bucket " << i;
}

TEST(Histogram, ErrorIsBoundedByOneNsOrTheRelativePrecision) {
  // The HdrHistogram guarantee: a bucket is never wider than
  // max(1, value * 2^-(P-1)).  Below 2^P the buckets are exactly 1 ns wide
  // (the linear region, where absolute precision is already perfect); above it
  // each bucket is at most 0.0977% of the value at P = 11.
  const double rel = std::pow(2.0, -(Histogram::kPrecisionBits - 1));
  for (std::uint64_t v = 1; v < (1ULL << 34); v = v + 1 + v / 7) {
    const std::size_t i = Histogram::bucket_index(v);
    const double lo = static_cast<double>(Histogram::bucket_lower(i));
    const double hi = static_cast<double>(Histogram::bucket_upper(i));
    EXPECT_LE(hi - lo, std::max(1.0, static_cast<double>(v) * rel) + 1e-9) << "v=" << v;
    if (v < Histogram::kSub) EXPECT_EQ(hi - lo, 1.0) << "linear region, v=" << v;
  }
}

TEST(Histogram, PercentilesAgreeWithExactOrderStatistics) {
  std::mt19937_64 rng(42);
  std::lognormal_distribution<double> d(10.0, 1.0);  // skewed, like real latency
  std::vector<double> samples;
  Histogram h;
  for (int i = 0; i < 200000; ++i) {
    const auto v = static_cast<std::uint64_t>(d(rng));
    h.record(v);
    samples.push_back(static_cast<double>(v));
  }
  std::sort(samples.begin(), samples.end());
  for (const double q : {0.5, 0.95, 0.99, 0.999}) {
    const double exact = percentile_sorted(samples, q);
    const double got = static_cast<double>(h.percentile(q));
    EXPECT_NEAR(got, exact, 0.002 * exact + 1.0) << "q=" << q;
  }
  EXPECT_EQ(h.count(), 200000u);
  EXPECT_NEAR(h.mean(), std::accumulate(samples.begin(), samples.end(), 0.0) / samples.size(), 1.0);
}

TEST(Histogram, FractionAboveMatchesACount) {
  Histogram h;
  for (std::uint64_t v = 1; v <= 1000; ++v) h.record(v * 1000);
  EXPECT_NEAR(h.fraction_above(500000), 0.5, 0.01);
  EXPECT_NEAR(h.fraction_above(1), 1.0, 1e-9);
  EXPECT_NEAR(h.fraction_above(10000000), 0.0, 1e-9);
}

TEST(Histogram, ConcurrentRecordLosesNoSamples) {
  // The point of the relaxed fetch_add: atomic, so no count is lost, even with
  // every thread hammering the same few buckets.
  Histogram h;
  constexpr int kThreads = 8, kPer = 50000;
  std::vector<std::thread> ts;
  for (int t = 0; t < kThreads; ++t)
    ts.emplace_back([&h, t] {
      for (int i = 0; i < kPer; ++i) h.record(1000 + static_cast<std::uint64_t>((i + t) % 50));
    });
  for (auto& t : ts) t.join();
  EXPECT_EQ(h.count(), static_cast<std::uint64_t>(kThreads) * kPer);
  EXPECT_GE(h.max(), 1000u);
}

TEST(Histogram, MergeIsEquivalentToRecordingIntoOne) {
  Histogram a, b, both;
  std::mt19937_64 rng(7);
  for (int i = 0; i < 20000; ++i) {
    const std::uint64_t v = rng() % 1000000 + 1;
    (i % 2 ? a : b).record(v);
    both.record(v);
  }
  Histogram merged;
  merged.merge(a);
  merged.merge(b);
  EXPECT_EQ(merged.count(), both.count());
  EXPECT_EQ(merged.min(), both.min());
  EXPECT_EQ(merged.max(), both.max());
  for (const double q : {0.5, 0.9, 0.99}) EXPECT_EQ(merged.percentile(q), both.percentile(q));
}

TEST(Histogram, EmptyAndResetAreSafe) {
  Histogram h;
  EXPECT_EQ(h.count(), 0u);
  EXPECT_EQ(h.percentile(0.99), 0u);
  EXPECT_EQ(h.min(), 0u);
  EXPECT_EQ(h.mean(), 0.0);
  h.record(5);
  h.reset();
  EXPECT_EQ(h.count(), 0u);
  EXPECT_EQ(h.nonempty().size(), 0u);
}
