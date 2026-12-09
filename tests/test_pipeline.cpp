#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <vector>
#include <thread>

#include "spgemm/gustavson.hpp"
#include "spgemm/loadgen.hpp"
#include "spgemm/mtx_io.hpp"
#include "spgemm/pipeline.hpp"

using namespace spgemm;

namespace {
CsrMatrix small() {
  return CsrMatrix::from_triplets(60, 60, [] {
    std::vector<Triplet> t;
    for (index_t i = 0; i < 60; ++i)
      for (index_t j = 0; j < 6; ++j) t.push_back({i, static_cast<index_t>((i * 7 + j * 11) % 60), 1.0});
    return t;
  }());
}

std::uint64_t run(const PipelineConfig& cfg, int n, const CsrMatrix& A, PipelineMetrics* out) {
  Pipeline p(cfg);
  p.start();
  const auto t0 = Clock::now();
  std::uint64_t accepted = 0;
  for (int i = 0; i < n; ++i) {
    Request r;
    r.id = static_cast<std::uint64_t>(i);
    r.A = &A;
    r.B = &A;
    r.est_work = count_products(A, A);
    r.intended_send = t0;
    r.priority = i % 5 == 0 ? Priority::kHigh : Priority::kNormal;
    if (p.submit(r)) ++accepted;
  }
  *out = p.stop_and_join();
  return accepted;
}
}  // namespace

TEST(Pipeline, EveryAcceptedRequestCompletesExactlyOnce) {
  const CsrMatrix A = small();
  for (const int threads : {1, 2, 4}) {
    PipelineConfig cfg;
    cfg.threads = threads;
    cfg.queue_capacity = 4096;
    PipelineMetrics m;
    const std::uint64_t accepted = run(cfg, 500, A, &m);
    EXPECT_EQ(m.submitted, 500u);
    EXPECT_EQ(m.completed + m.dropped, 500u) << "threads=" << threads;
    EXPECT_EQ(m.completed, accepted);
    EXPECT_EQ(m.total.count(), m.completed);
  }
}

TEST(Pipeline, ResultIsIndependentOfThreadCountAndPolicy) {
  const CsrMatrix A = small();
  double expect = -1;
  for (const int threads : {1, 2, 4})
    for (const QueuePolicy q : {QueuePolicy::kFcfs, QueuePolicy::kSjf, QueuePolicy::kPriority})
      for (const bool steal : {false, true}) {
        PipelineConfig cfg;
        cfg.threads = threads;
        cfg.queue_capacity = 4096;
        cfg.queue_policy = q;
        cfg.work_stealing = steal;
        PipelineMetrics m;
        run(cfg, 200, A, &m);
        ASSERT_EQ(m.completed, 200u) << queue_policy_name(q) << " steal=" << steal;
        if (expect < 0) expect = m.checksum;
        // Scheduling changes the ORDER, never the arithmetic.
        EXPECT_NEAR(m.checksum, expect, 1e-9 * std::abs(expect)) << queue_policy_name(q) << " T=" << threads;
      }
}

TEST(Pipeline, FullQueueShedsLoadAndCountsIt) {
  const CsrMatrix A = small();
  PipelineConfig cfg;
  cfg.threads = 1;
  cfg.queue_capacity = 4;  // deliberately tiny
  PipelineMetrics m;
  run(cfg, 2000, A, &m);
  EXPECT_GT(m.dropped, 0u);                       // shed, rather than grow without bound
  EXPECT_EQ(m.completed + m.dropped, 2000u);      // and nothing vanished
  EXPECT_LE(m.max_queue_depth, 4u);
}

TEST(Pipeline, BothHistogramModesAgreeOnTheCount) {
  const CsrMatrix A = small();
  for (const bool shared : {false, true}) {
    PipelineConfig cfg;
    cfg.threads = 4;
    cfg.queue_capacity = 4096;
    cfg.shared_histogram = shared;
    PipelineMetrics m;
    run(cfg, 400, A, &m);
    EXPECT_EQ(m.total.count(), 400u) << "shared=" << shared;
    EXPECT_EQ(m.service.count(), 400u);
    EXPECT_GT(m.total.percentile(0.5), 0u);
  }
}

TEST(Pipeline, PerPriorityAccountingAddsUp) {
  const CsrMatrix A = small();
  PipelineConfig cfg;
  cfg.threads = 2;
  cfg.queue_capacity = 4096;
  PipelineMetrics m;
  run(cfg, 500, A, &m);
  std::uint64_t sum = 0;
  for (const ClassMetrics& c : m.by_priority) sum += c.completed;
  EXPECT_EQ(sum, m.completed);
  EXPECT_EQ(m.by_priority[0].completed, 100u);  // every 5th request
}

TEST(LoadGen, ScheduleIsAscendingAndRateIsApproximatelyRight) {
  for (const Arrival a : {Arrival::kConstant, Arrival::kPoisson, Arrival::kBursty}) {
    LoadSpec s;
    s.arrival = a;
    s.rate_rps = 1000;
    s.duration_s = 4.0;
    const std::vector<double> v = arrival_offsets(s);
    ASSERT_FALSE(v.empty()) << arrival_name(a);
    EXPECT_TRUE(std::is_sorted(v.begin(), v.end())) << arrival_name(a);
    EXPECT_LT(v.back(), s.duration_s + 1e-9);
    // Bursty preserves the MEAN rate - that is what makes it comparable to
    // constant at the same nominal rate.
    const double rate = static_cast<double>(v.size()) / s.duration_s;
    EXPECT_NEAR(rate, s.rate_rps, 0.25 * s.rate_rps) << arrival_name(a);
  }
}

TEST(LoadGen, DeterministicForAGivenSeed) {
  LoadSpec s;
  s.arrival = Arrival::kPoisson;
  s.rate_rps = 500;
  s.duration_s = 1.0;
  EXPECT_EQ(arrival_offsets(s), arrival_offsets(s));
  s.seed = 999;
  EXPECT_NE(arrival_offsets(s), arrival_offsets(LoadSpec{Arrival::kPoisson, 500, 1.0, 0.2, 12345}));
}

TEST(LoadGen, BurstyIsBurstierThanConstantAtTheSameMeanRate) {
  LoadSpec c{Arrival::kConstant, 1000, 4.0, 0.2, 7};
  LoadSpec b{Arrival::kBursty, 1000, 4.0, 0.2, 7};
  auto spread = [](const std::vector<double>& v) {
    double mean = 0, var = 0;
    for (std::size_t i = 1; i < v.size(); ++i) mean += v[i] - v[i - 1];
    mean /= static_cast<double>(v.size() - 1);
    for (std::size_t i = 1; i < v.size(); ++i) { const double d = (v[i] - v[i - 1]) - mean; var += d * d; }
    return var / static_cast<double>(v.size() - 1);
  };
  EXPECT_GT(spread(arrival_offsets(b)), spread(arrival_offsets(c)));
}
