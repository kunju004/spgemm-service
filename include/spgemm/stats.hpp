#pragma once
// Offline statistics for benchmark trials (NOT the lock-free histogram that
// arrives in Stage 2 - that is for the live request path).  Here we have a
// small, complete set of samples, so exact order statistics are right.
#include <cstdint>
#include <vector>

namespace spgemm {

// Nearest-rank percentile of an ascending-sorted sample set, q in [0,1]:
// the ceil(q*n)-th smallest value (q=0 -> min).  Throws on empty input.
double percentile_sorted(const std::vector<double>& sorted, double q);

double median(std::vector<double> v);  // by value: sorts a copy

struct Interval {
  double lo = 0.0;
  double hi = 0.0;
};

// Percentile-bootstrap 95% confidence interval for the MEDIAN: resample the data
// with replacement `resamples` times, take each resample's median, report the
// 2.5th and 97.5th percentiles of those medians.  Deterministic for a given seed.
Interval bootstrap_median_ci95(const std::vector<double>& v, int resamples = 2000, std::uint64_t seed = 0x5eed5eedULL);

}  // namespace spgemm
