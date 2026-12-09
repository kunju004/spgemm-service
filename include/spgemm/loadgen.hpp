#pragma once
// Open-loop load generator.
//
// THE SCHEDULE IS COMPUTED BEFORE THE RUN STARTS.  Every request's
// `intended_send` time is fixed in advance from the arrival process alone, so a
// slow service can never slow down the generator.  A closed-loop driver (send,
// await reply, send again) stops sending while the system is stalled, so the
// stall never appears in the data and the tail is understated - coordinated
// omission.  Here, if the generator falls behind its own schedule, the gap is
// visible in `corrected_ns` (finish time measured from intended_send), which is
// reported alongside `total_ns`.
//
// ARRIVAL PROCESSES
//   kConstant  deterministic 1/rate spacing.  The friendliest case.
//   kPoisson   exponential gaps, mean 1/rate.  Memoryless, the standard model
//              for independent clients; produces real queueing even below
//              capacity.
//   kBursty    on/off.  The "on" fraction is `burst_duty`; inside it the rate is
//              rate/burst_duty, outside it zero.  MEAN rate is unchanged, so a
//              bursty run and a constant run at the same nominal rate offer the
//              same work - only the variance differs, which isolates the effect
//              of burstiness on the tail.
#include <cstdint>
#include <string>
#include <vector>

namespace spgemm {

enum class Arrival { kConstant, kPoisson, kBursty };
const char* arrival_name(Arrival a) noexcept;
bool parse_arrival(const std::string& s, Arrival* out) noexcept;

struct LoadSpec {
  Arrival arrival = Arrival::kPoisson;
  double rate_rps = 100.0;
  double duration_s = 2.0;
  double burst_duty = 0.2;  // kBursty only
  std::uint64_t seed = 12345;
};

// Offsets in seconds from t0, ascending.  Deterministic for a given seed.
std::vector<double> arrival_offsets(const LoadSpec& spec);

}  // namespace spgemm
