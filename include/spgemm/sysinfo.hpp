#pragma once
// Machine / build provenance written into every results file (hard rule 3:
// "report machine specs").  Whatever the OS cannot tell us is reported as
// "unknown" or false rather than guessed.
#include <chrono>
#include <cstdint>
#include <string>

namespace spgemm {

struct SystemInfo {
  std::string os;
  std::string cpu_model;
  unsigned logical_cpus = 0;
  std::uint64_t memory_bytes = 0;
  std::string compiler;
  std::string build_type;
  std::string git_sha;
  bool thread_pinning_supported = false;  // true on Linux (sched_setaffinity); false on macOS
};

SystemInfo collect_system_info();

// Pin the calling thread to one logical CPU.  Returns true on success; false if
// unsupported on this OS (macOS gives no hard affinity) or the call failed.
bool pin_current_thread_to_cpu(unsigned cpu);

// Peak resident set size of this process in bytes (getrusage; normalizes the
// Linux-KB / macOS-bytes difference).  0 if unavailable.
std::uint64_t peak_rss_bytes();

}  // namespace spgemm

namespace spgemm {
// Nanoseconds elapsed since `t0` on the steady clock.
std::uint64_t ns_since(std::chrono::steady_clock::time_point t0) noexcept;
}  // namespace spgemm
