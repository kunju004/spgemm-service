#include "spgemm/stats.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

namespace spgemm {

double percentile_sorted(const std::vector<double>& sorted, double q) {
  if (sorted.empty()) throw std::invalid_argument("percentile_sorted: empty sample set");
  if (q <= 0.0) return sorted.front();
  if (q >= 1.0) return sorted.back();
  const double rank = std::ceil(q * static_cast<double>(sorted.size()));  // 1-based
  return sorted[static_cast<std::size_t>(rank) - 1];
}

double median(std::vector<double> v) {
  if (v.empty()) throw std::invalid_argument("median: empty sample set");
  std::sort(v.begin(), v.end());
  const std::size_t n = v.size();
  return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

Interval bootstrap_median_ci95(const std::vector<double>& v, int resamples, std::uint64_t seed) {
  if (v.empty()) throw std::invalid_argument("bootstrap_median_ci95: empty sample set");
  std::mt19937_64 rng(seed);
  std::uniform_int_distribution<std::size_t> pick(0, v.size() - 1);
  std::vector<double> meds;
  meds.reserve(static_cast<std::size_t>(resamples));
  std::vector<double> re(v.size());
  for (int r = 0; r < resamples; ++r) {
    for (double& x : re) x = v[pick(rng)];
    meds.push_back(median(re));
  }
  std::sort(meds.begin(), meds.end());
  return {percentile_sorted(meds, 0.025), percentile_sorted(meds, 0.975)};
}

}  // namespace spgemm
