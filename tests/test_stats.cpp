#include <gtest/gtest.h>

#include <algorithm>
#include <numeric>
#include <random>
#include <stdexcept>

#include "spgemm/stats.hpp"

using namespace spgemm;

TEST(Stats, MedianOddEvenAndUnsortedInput) {
  EXPECT_DOUBLE_EQ(median({3.0, 1.0, 2.0}), 2.0);
  EXPECT_DOUBLE_EQ(median({4.0, 1.0, 3.0, 2.0}), 2.5);
  EXPECT_THROW(median({}), std::invalid_argument);
}

TEST(Stats, NearestRankPercentiles) {
  std::vector<double> v(100);
  std::iota(v.begin(), v.end(), 1.0);  // 1..100
  EXPECT_DOUBLE_EQ(percentile_sorted(v, 0.50), 50.0);
  EXPECT_DOUBLE_EQ(percentile_sorted(v, 0.95), 95.0);
  EXPECT_DOUBLE_EQ(percentile_sorted(v, 0.99), 99.0);
  EXPECT_DOUBLE_EQ(percentile_sorted(v, 0.999), 100.0);  // ceil(99.9) = 100th value
  EXPECT_DOUBLE_EQ(percentile_sorted(v, 0.0), 1.0);
  EXPECT_DOUBLE_EQ(percentile_sorted(v, 1.0), 100.0);
}

TEST(Stats, BootstrapCiBracketsTheMedianAndIsDeterministic) {
  std::mt19937_64 rng(1);
  std::normal_distribution<double> d(100.0, 5.0);
  std::vector<double> v(200);
  for (double& x : v) x = d(rng);
  const Interval a = bootstrap_median_ci95(v);
  const Interval b = bootstrap_median_ci95(v);
  EXPECT_EQ(a.lo, b.lo);
  EXPECT_EQ(a.hi, b.hi);
  const double m = median(v);
  EXPECT_LT(a.lo, m);
  EXPECT_GT(a.hi, m);
  EXPECT_LT(a.hi - a.lo, 5.0);  // n=200, sd=5: CI half-width ~ 1.2, far below 2.5
}

TEST(Stats, ConstantSamplesGiveZeroWidthInterval) {
  const Interval i = bootstrap_median_ci95(std::vector<double>(50, 7.0));
  EXPECT_EQ(i.lo, 7.0);
  EXPECT_EQ(i.hi, 7.0);
}
