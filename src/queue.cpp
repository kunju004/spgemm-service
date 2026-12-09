#include "spgemm/queue.hpp"

#include <algorithm>
#include <chrono>

namespace spgemm {

const char* priority_name(Priority p) noexcept {
  switch (p) {
    case Priority::kHigh: return "high";
    case Priority::kNormal: return "normal";
    case Priority::kLow: return "low";
  }
  return "?";
}

const char* queue_policy_name(QueuePolicy p) noexcept {
  switch (p) {
    case QueuePolicy::kFcfs: return "fcfs";
    case QueuePolicy::kSjf: return "sjf";
    case QueuePolicy::kPriority: return "priority";
  }
  return "?";
}

bool parse_queue_policy(const std::string& s, QueuePolicy* out) noexcept {
  if (s == "fcfs") { *out = QueuePolicy::kFcfs; return true; }
  if (s == "sjf") { *out = QueuePolicy::kSjf; return true; }
  if (s == "priority") { *out = QueuePolicy::kPriority; return true; }
  return false;
}

RequestQueue::RequestQueue(std::size_t capacity, QueuePolicy policy)
    : capacity_(capacity ? capacity : 1), policy_(policy) {}

bool RequestQueue::try_push(const Request& r) {
  {
    std::lock_guard<std::mutex> lock(m_);
    if (closed_) return false;
    if (q_.size() >= capacity_) {
      ++dropped_;
      if (!full_) { full_ = true; became_full_ = Clock::now(); }
      return false;
    }
    if (full_) { ns_at_cap_ += ns_between(became_full_, Clock::now()); full_ = false; }
    q_.push_back(r);
    q_.back().enqueued = Clock::now();
    max_depth_ = std::max(max_depth_, q_.size());
    if (q_.size() >= capacity_ && !full_) { full_ = true; became_full_ = Clock::now(); }
  }
  cv_.notify_one();
  return true;
}

Request RequestQueue::take_locked() {
  if (policy_ == QueuePolicy::kFcfs) {
    Request r = q_.front();
    q_.pop_front();
    return r;
  }
  // SJF and priority scan the whole queue.  O(depth) per pop: acceptable because
  // depth is bounded by `capacity`, and the scan cost is inside the measured
  // queue_ns, so the policy pays for itself honestly in the results.
  auto best = q_.begin();
  for (auto it = q_.begin() + 1; it != q_.end(); ++it) {
    const bool better = policy_ == QueuePolicy::kSjf
                            ? it->est_work < best->est_work
                            : static_cast<int>(it->priority) < static_cast<int>(best->priority);
    if (better) best = it;  // ties keep the earlier element: arrival order within a class
  }
  Request r = *best;
  q_.erase(best);
  return r;
}

bool RequestQueue::pop(Request* out) {
  std::unique_lock<std::mutex> lock(m_);
  cv_.wait(lock, [this] { return !q_.empty() || closed_; });
  if (q_.empty()) return false;  // closed and drained
  if (full_) { ns_at_cap_ += ns_between(became_full_, Clock::now()); full_ = false; }
  *out = take_locked();
  out->dequeued = Clock::now();
  return true;
}

bool RequestQueue::try_pop(Request* out) {
  std::lock_guard<std::mutex> lock(m_);
  if (q_.empty()) return false;
  if (full_) { ns_at_cap_ += ns_between(became_full_, Clock::now()); full_ = false; }
  *out = take_locked();
  out->dequeued = Clock::now();
  return true;
}

bool RequestQueue::pop_for(Request* out, std::uint64_t us) {
  std::unique_lock<std::mutex> lock(m_);
  cv_.wait_for(lock, std::chrono::microseconds(us), [this] { return !q_.empty() || closed_; });
  if (q_.empty()) return false;
  if (full_) { ns_at_cap_ += ns_between(became_full_, Clock::now()); full_ = false; }
  *out = take_locked();
  out->dequeued = Clock::now();
  return true;
}

void RequestQueue::close() {
  {
    std::lock_guard<std::mutex> lock(m_);
    closed_ = true;
    if (full_) { ns_at_cap_ += ns_between(became_full_, Clock::now()); full_ = false; }
  }
  cv_.notify_all();
}

std::size_t RequestQueue::size() const { std::lock_guard<std::mutex> l(m_); return q_.size(); }
std::uint64_t RequestQueue::dropped() const { std::lock_guard<std::mutex> l(m_); return dropped_; }
std::uint64_t RequestQueue::max_depth() const { std::lock_guard<std::mutex> l(m_); return max_depth_; }
std::uint64_t RequestQueue::ns_at_capacity() const { std::lock_guard<std::mutex> l(m_); return ns_at_cap_; }

}  // namespace spgemm
