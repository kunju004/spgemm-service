#pragma once
// Bounded multi-producer / multi-consumer request queue.
//
// Deliberately mutex + condition_variable, NOT lock-free.  The lock-free piece
// of this project is the metrics collector (where every worker writes on every
// request); the queue is touched twice per request and its cost is measured in
// results/stage2, not assumed.  A blocking queue also gives exactly what a
// service needs and a lock-free ring does not: a consumer that sleeps instead
// of spinning (spinning would burn a core that the kernel wants) and a clean
// shutdown handshake.
//
// Bounded on purpose: an unbounded queue converts overload into unbounded
// latency and then into an OOM kill.  try_push fails when full, and the caller
// counts the drop - that is load shedding, and the drop count is a reported
// metric, not an error.
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <vector>

#include "spgemm/request.hpp"

namespace spgemm {

enum class QueuePolicy {
  kFcfs,      // first come, first served
  kSjf,       // shortest estimated work first (est_work ascending)
  kPriority,  // Priority ascending, then arrival order
};
const char* queue_policy_name(QueuePolicy p) noexcept;
bool parse_queue_policy(const std::string& s, QueuePolicy* out) noexcept;

class RequestQueue {
 public:
  RequestQueue(std::size_t capacity, QueuePolicy policy);

  // Returns false if the queue is full (caller counts a drop) or closed.
  bool try_push(const Request& r);
  // Blocks until a request is available or the queue is closed and drained.
  bool pop(Request* out);
  // Non-blocking: false if empty right now.  Used by work-stealing workers.
  bool try_pop(Request* out);
  // Blocks for at most `us` microseconds.  Lets a stealing worker sleep on its
  // own queue without going deaf to its victims' arrivals.
  bool pop_for(Request* out, std::uint64_t us);
  // Wake every blocked consumer; pop() then drains what is left and returns false.
  void close();

  std::size_t size() const;
  std::size_t capacity() const noexcept { return capacity_; }
  std::uint64_t dropped() const;
  std::uint64_t max_depth() const;
  // Nanoseconds the queue spent exactly at capacity (measured by the pushers,
  // so it needs no sampler thread and cannot miss a short spike).
  std::uint64_t ns_at_capacity() const;

 private:
  Request take_locked();

  mutable std::mutex m_;
  std::condition_variable cv_;
  std::deque<Request> q_;  // FCFS pops the front; SJF/priority scan for the best
  const std::size_t capacity_;
  const QueuePolicy policy_;
  bool closed_ = false;
  std::uint64_t dropped_ = 0;
  std::size_t max_depth_ = 0;
  std::uint64_t ns_at_cap_ = 0;
  TimePoint became_full_{};
  bool full_ = false;
};

}  // namespace spgemm
