#pragma once
// One unit of work travelling through the service.
#include <chrono>
#include <cstdint>

#include "spgemm/csr.hpp"

namespace spgemm {

using Clock = std::chrono::steady_clock;
using TimePoint = Clock::time_point;

inline std::uint64_t ns_between(TimePoint a, TimePoint b) noexcept {
  const auto d = std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count();
  return d < 0 ? 0 : static_cast<std::uint64_t>(d);
}

enum class Priority : std::uint8_t { kHigh = 0, kNormal = 1, kLow = 2 };
inline constexpr int kPriorityCount = 3;
const char* priority_name(Priority p) noexcept;

struct Request {
  std::uint64_t id = 0;
  // A and B are shared, read-only, and outlive the request: the pipeline never
  // copies a matrix.  Raw pointers rather than shared_ptr because the lifetime
  // is owned by the benchmark driver and an atomic refcount per request would
  // be measurable overhead on the path being measured.
  const CsrMatrix* A = nullptr;
  const CsrMatrix* B = nullptr;
  Priority priority = Priority::kNormal;
  double slo_ms = 500.0;      // same target QoSense used, but measured here
  offset_t est_work = 0;      // count_products(A,B); the SJF key
  TimePoint intended_send{};  // when the ARRIVAL PROCESS said to send it
  TimePoint enqueued{};       // when it actually entered the queue
  TimePoint dequeued{};       // when a worker picked it up
};

struct Response {
  std::uint64_t id = 0;
  Priority priority = Priority::kNormal;
  offset_t nnz_c = 0;
  double checksum = 0.0;
  std::uint64_t queue_ns = 0;    // dequeued - enqueued
  std::uint64_t service_ns = 0;  // finished - dequeued
  std::uint64_t total_ns = 0;    // finished - enqueued
  // finished - intended_send.  Larger than total_ns whenever the generator fell
  // behind its own schedule; reporting only total_ns is coordinated omission.
  std::uint64_t corrected_ns = 0;
  bool slo_met = false;
};

}  // namespace spgemm
