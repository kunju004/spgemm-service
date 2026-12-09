#pragma once
// The request pipeline: bounded queue -> scheduler -> worker pool -> kernel,
// with a lock-free metrics collector on the side.
//
// OPEN LOOP.  submit() never waits for a response.  A closed-loop driver (send,
// wait for the reply, send the next) cannot overload the service and silently
// understates the tail - the classic coordinated-omission error.  Here the
// generator pushes on its own schedule and the queue absorbs or sheds.
//
// WHAT IS MEASURED PER REQUEST
//   queue_ns      dequeued - enqueued          (waiting)
//   service_ns    finished  - dequeued         (working)
//   total_ns      finished  - enqueued         (what the queue saw)
//   corrected_ns  finished  - intended_send    (what the CLIENT saw, including
//                                               time the generator was late)
// Splitting wait from service is the whole point: a p99 that doubles tells you
// nothing until you know whether the kernel got slower or the queue got longer.
#include <atomic>
#include <memory>
#include <string>
#include <vector>

#include "spgemm/histogram.hpp"
#include "spgemm/kernel.hpp"
#include "spgemm/queue.hpp"
#include "spgemm/request.hpp"

namespace spgemm {

struct PipelineConfig {
  int threads = 4;
  std::size_t queue_capacity = 1024;
  QueuePolicy queue_policy = QueuePolicy::kFcfs;
  bool work_stealing = false;  // per-worker queues + steal, instead of one shared queue
  KernelConfig kernel{};
  bool pin_threads = false;
  // false: one histogram per worker, merged at the end (no shared cache lines).
  // true:  one shared histogram for everybody.  Both are correct; the cost
  //        difference is measured in results/stage2, not assumed.
  bool shared_histogram = false;
};

struct ClassMetrics {
  std::uint64_t completed = 0;
  std::uint64_t slo_breached = 0;
  double breach_rate() const noexcept { return completed ? static_cast<double>(slo_breached) / static_cast<double>(completed) : 0.0; }
};

struct PipelineMetrics {
  std::uint64_t submitted = 0, completed = 0, dropped = 0;
  std::uint64_t max_queue_depth = 0, ns_at_capacity = 0;
  std::uint64_t wall_ns = 0;
  double throughput_rps = 0;
  double gflops = 0;                // useful FLOPs / wall time
  offset_t total_products = 0;
  double total_bytes = 0;           // compulsory bytes moved
  std::uint64_t peak_rss_bytes = 0;
  std::uint64_t allocations = 0;    // workspace growth events across all workers
  double checksum = 0;              // sum over responses; a determinism check
  Histogram total, queue, service, corrected;
  std::vector<ClassMetrics> by_priority{static_cast<std::size_t>(kPriorityCount)};
  std::vector<std::uint64_t> rows_per_worker;
  std::vector<std::uint64_t> busy_ns_per_worker;
  double worker_imbalance() const noexcept;
};

class Pipeline {
 public:
  explicit Pipeline(const PipelineConfig& cfg);
  ~Pipeline();
  Pipeline(const Pipeline&) = delete;
  Pipeline& operator=(const Pipeline&) = delete;

  void start();
  // False means the queue was full and the request was shed (counted as a drop).
  bool submit(const Request& r);
  // Closes the queue, drains it, joins every worker, merges the histograms.
  PipelineMetrics stop_and_join();

  std::size_t queue_depth() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};

}  // namespace spgemm
