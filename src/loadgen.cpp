#include "spgemm/loadgen.hpp"

#include <algorithm>
#include <cmath>
#include <random>

namespace spgemm {

const char* arrival_name(Arrival a) noexcept {
  switch (a) {
    case Arrival::kConstant: return "constant";
    case Arrival::kPoisson: return "poisson";
    case Arrival::kBursty: return "bursty";
  }
  return "?";
}

bool parse_arrival(const std::string& s, Arrival* out) noexcept {
  if (s == "constant") { *out = Arrival::kConstant; return true; }
  if (s == "poisson") { *out = Arrival::kPoisson; return true; }
  if (s == "bursty") { *out = Arrival::kBursty; return true; }
  return false;
}

std::vector<double> arrival_offsets(const LoadSpec& spec) {
  std::vector<double> out;
  if (spec.rate_rps <= 0 || spec.duration_s <= 0) return out;
  std::mt19937_64 rng(spec.seed);

  if (spec.arrival == Arrival::kConstant) {
    const double gap = 1.0 / spec.rate_rps;
    for (double t = 0; t < spec.duration_s; t += gap) out.push_back(t);
    return out;
  }
  if (spec.arrival == Arrival::kPoisson) {
    std::exponential_distribution<double> gap(spec.rate_rps);
    for (double t = gap(rng); t < spec.duration_s; t += gap(rng)) out.push_back(t);
    return out;
  }
  // Bursty: alternate on/off windows of one "period" so the duty cycle is exact.
  const double duty = std::min(0.95, std::max(0.01, spec.burst_duty));
  const double period = std::max(0.01, 20.0 / spec.rate_rps);  // ~20 requests per cycle at the mean rate
  const double on_rate = spec.rate_rps / duty;                 // mean rate preserved: on_rate * duty == rate
  std::exponential_distribution<double> gap(on_rate);
  double cycle_start = 0;
  while (cycle_start < spec.duration_s) {
    const double on_end = cycle_start + period * duty;
    for (double t = cycle_start + gap(rng); t < on_end && t < spec.duration_s; t += gap(rng)) out.push_back(t);
    cycle_start += period;
  }
  std::sort(out.begin(), out.end());
  return out;
}

}  // namespace spgemm
