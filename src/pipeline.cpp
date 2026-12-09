#include "spgemm/pipeline.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <memory>
#include <numeric>
#include <thread>

#include "spgemm/sysinfo.hpp"

namespace spgemm {

double PipelineMetrics::worker_imbalance() const noexcept {
  if (busy_ns_per_worker.empty()) return 1.0;
  const double sum = static_cast<double>(std::accumulate(busy_ns_per_worker.begin(), busy_ns_per_worker.end(), std::uint64_t{0}));
  if (sum <= 0) return 1.0;
  return static_cast<double>(*std::max_element(busy_ns_per_worker.begin(), busy_ns_per_worker.end())) /
         (sum / static_cast<double>(busy_ns_per_worker.size()));
}

namespace {
// Each worker's mutable counters live on their own cache line.  Without the
// padding, two workers incrementing neighbouring counters would bounce one line
// between cores on every request - false sharing, invisible in the code and
// very visible in the throughput.
struct alignas(64) WorkerState {
  std::unique_ptr<Histogram> total, queue, service, corrected;
  std::uint64_t rows = 0, busy_ns = 0, completed = 0;
  offset_t products = 0;
  double bytes = 0, checksum = 0;
  std::uint64_t breached[kPriorityCount] = {0, 0, 0};
  std::uint64_t done[kPriorityCount] = {0, 0, 0};
  std::uint64_t allocations = 0;
  char pad[16]{};
};
}  // namespace

struct Pipeline::Impl {
  PipelineConfig cfg;
  std::vector<std::unique_ptr<RequestQueue>> queues;  // 1 shared, or one per worker
  std::vector<std::thread> workers;
  std::vector<WorkerState> state;
  std::unique_ptr<Histogram> shared_total, shared_queue, shared_service, shared_corrected;
  std::atomic<std::uint64_t> submitted{0}, dropped{0}, next_queue{0};
  TimePoint started{}, stopped{};
  bool running = false;

  explicit Impl(const PipelineConfig& c) : cfg(c), state(static_cast<std::size_t>(std::max(1, c.threads))) {
    const std::size_t nq = cfg.work_stealing ? static_cast<std::size_t>(std::max(1, cfg.threads)) : 1;
    const std::size_t cap = std::max<std::size_t>(1, cfg.queue_capacity / nq);
    for (std::size_t i = 0; i < nq; ++i) queues.push_back(std::make_unique<RequestQueue>(cap, cfg.queue_policy));
    if (cfg.shared_histogram) {
      shared_total = std::make_unique<Histogram>();
      shared_queue = std::make_unique<Histogram>();
      shared_service = std::make_unique<Histogram>();
      shared_corrected = std::make_unique<Histogram>();
    } else {
      for (auto& s : state) {
        s.total = std::make_unique<Histogram>();
        s.queue = std::make_unique<Histogram>();
        s.service = std::make_unique<Histogram>();
        s.corrected = std::make_unique<Histogram>();
      }
    }
  }
};

Pipeline::Pipeline(const PipelineConfig& cfg) : p_(new Impl(cfg)) {}
Pipeline::~Pipeline() {
  if (p_->running) stop_and_join();
}

void Pipeline::start() {
  Impl& P = *p_;
  P.started = Clock::now();
  P.running = true;
  const int T = std::max(1, P.cfg.threads);
  for (int t = 0; t < T; ++t) {
    P.workers.emplace_back([&P, t, T] {
      if (P.cfg.pin_threads) pin_current_thread_to_cpu(static_cast<unsigned>(t));
      WorkerState& S = P.state[static_cast<std::size_t>(t)];
      Workspace ws;
      Request r;
      Histogram* h_total = P.cfg.shared_histogram ? P.shared_total.get() : S.total.get();
      Histogram* h_queue = P.cfg.shared_histogram ? P.shared_queue.get() : S.queue.get();
      Histogram* h_service = P.cfg.shared_histogram ? P.shared_service.get() : S.service.get();
      Histogram* h_corr = P.cfg.shared_histogram ? P.shared_corrected.get() : S.corrected.get();

      auto next = [&](Request* out) -> bool {
        if (!P.cfg.work_stealing) return P.queues[0]->pop(out);
        if (P.queues[static_cast<std::size_t>(t)]->try_pop(out)) return true;
        for (int v = 1; v < T; ++v)  // steal before sleeping
          if (P.queues[static_cast<std::size_t>((t + v) % T)]->try_pop(out)) return true;
        return P.queues[static_cast<std::size_t>(t)]->pop_for(out, 200);
      };

      for (;;) {
        if (!next(&r)) {
          // With per-worker queues a timeout is not proof of shutdown: check
          // every queue is empty AND closed before leaving.
          if (!P.cfg.work_stealing) break;
          bool any = false;
          for (auto& q : P.queues) any = any || q->size() > 0;
          if (!any && !P.running) break;
          if (!any) continue;
          continue;
        }
        const auto t0 = Clock::now();
        const CsrMatrix C = multiply(*r.A, *r.B, ws, P.cfg.kernel);
        const auto t1 = Clock::now();

        const std::uint64_t q_ns = ns_between(r.enqueued, r.dequeued);
        const std::uint64_t s_ns = ns_between(t0, t1);
        const std::uint64_t tot = ns_between(r.enqueued, t1);
        const std::uint64_t corr = ns_between(r.intended_send, t1);
        h_queue->record(q_ns);
        h_service->record(s_ns);
        h_total->record(tot);
        h_corr->record(corr);

        const auto pi = static_cast<std::size_t>(r.priority);
        ++S.done[pi];
        if (static_cast<double>(corr) / 1e6 > r.slo_ms) ++S.breached[pi];
        ++S.completed;
        S.busy_ns += s_ns;
        S.products += r.est_work;
        S.bytes += static_cast<double>(r.A->model_bytes() + r.B->model_bytes() + C.model_bytes());
        S.rows += static_cast<std::uint64_t>(r.A->rows);
        for (const double v : C.vals) S.checksum += v;
        S.allocations = ws.allocations();
      }
    });
  }
}

bool Pipeline::submit(const Request& r) {
  Impl& P = *p_;
  P.submitted.fetch_add(1, std::memory_order_relaxed);
  const std::size_t n = P.queues.size();
  const std::size_t i = n == 1 ? 0 : P.next_queue.fetch_add(1, std::memory_order_relaxed) % n;
  if (P.queues[i]->try_push(r)) return true;
  P.dropped.fetch_add(1, std::memory_order_relaxed);
  return false;
}

std::size_t Pipeline::queue_depth() const {
  std::size_t d = 0;
  for (const auto& q : p_->queues) d += q->size();
  return d;
}

PipelineMetrics Pipeline::stop_and_join() {
  Impl& P = *p_;
  P.running = false;
  for (auto& q : P.queues) q->close();
  for (auto& w : P.workers) w.join();  // acquire edge: every worker's counters are now visible
  P.stopped = Clock::now();
  P.workers.clear();

  PipelineMetrics m;
  m.submitted = P.submitted.load();
  m.dropped = P.dropped.load();
  m.wall_ns = ns_between(P.started, P.stopped);
  for (const auto& q : P.queues) {
    m.max_queue_depth = std::max(m.max_queue_depth, q->max_depth());
    m.ns_at_capacity += q->ns_at_capacity();
  }
  for (const WorkerState& S : P.state) {
    m.completed += S.completed;
    m.total_products += S.products;
    m.total_bytes += S.bytes;
    m.checksum += S.checksum;
    m.allocations += S.allocations;
    m.rows_per_worker.push_back(S.rows);
    m.busy_ns_per_worker.push_back(S.busy_ns);
    for (int c = 0; c < kPriorityCount; ++c) {
      m.by_priority[static_cast<std::size_t>(c)].completed += S.done[c];
      m.by_priority[static_cast<std::size_t>(c)].slo_breached += S.breached[c];
    }
  }
  if (P.cfg.shared_histogram) {
    m.total.merge(*P.shared_total);
    m.queue.merge(*P.shared_queue);
    m.service.merge(*P.shared_service);
    m.corrected.merge(*P.shared_corrected);
  } else {
    for (const WorkerState& S : P.state) {
      m.total.merge(*S.total);
      m.queue.merge(*S.queue);
      m.service.merge(*S.service);
      m.corrected.merge(*S.corrected);
    }
  }
  const double secs = static_cast<double>(m.wall_ns) / 1e9;
  m.throughput_rps = secs > 0 ? static_cast<double>(m.completed) / secs : 0.0;
  m.gflops = m.wall_ns ? 2.0 * static_cast<double>(m.total_products) / static_cast<double>(m.wall_ns) : 0.0;
  m.peak_rss_bytes = peak_rss_bytes();
  return m;
}

}  // namespace spgemm
