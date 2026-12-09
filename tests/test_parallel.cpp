#include <gtest/gtest.h>

#include <random>
#include <set>

#include "spgemm/gustavson.hpp"
#include "spgemm/mtx_io.hpp"
#include "spgemm/parallel.hpp"

using namespace spgemm;

namespace {
CsrMatrix skewed(std::mt19937_64& rng, index_t n) {
  // Power-law rows: a few very heavy rows, which is what breaks a static split.
  std::vector<Triplet> t;
  std::uniform_int_distribution<index_t> col(0, n - 1);
  std::uniform_real_distribution<double> u(1e-6, 1.0);
  for (index_t i = 0; i < n; ++i) {
    const auto len = static_cast<index_t>(std::min<double>(2.0 * std::pow(u(rng), -1.0 / 1.2), n));
    for (index_t k = 0; k < std::max<index_t>(1, len); ++k) t.push_back({i, col(rng), 1.0});
  }
  return CsrMatrix::from_triplets(n, n, std::move(t));
}
}  // namespace

TEST(Parallel, EveryPolicyAndThreadCountMatchesTheSerialResult) {
  std::mt19937_64 rng(2026);
  const CsrMatrix A = skewed(rng, 400), B = skewed(rng, 400);
  const CsrMatrix ref = multiply_gustavson(A, B);
  for (const RowPolicy p : {RowPolicy::kStaticBlock, RowPolicy::kDynamicChunk, RowPolicy::kHeavyFirst, RowPolicy::kWorkStealing})
    for (const int T : {1, 2, 3, 8}) {
      KernelConfig cfg;
      ParallelStats st;
      const CsrMatrix C = multiply_parallel(A, B, T, p, cfg, &st, 8);
      ASSERT_TRUE(C.is_valid()) << row_policy_name(p) << " T=" << T;
      ASSERT_EQ(C, ref) << row_policy_name(p) << " T=" << T;
      std::uint64_t rows = 0;
      for (const std::uint64_t r : st.rows) rows += r;
      // The real stealing hazard: a row computed twice, or not at all.
      EXPECT_EQ(rows, static_cast<std::uint64_t>(A.rows)) << row_policy_name(p) << " T=" << T;
    }
}

TEST(Parallel, WorkStealingActuallyStealsOnSkewedInput) {
  std::mt19937_64 rng(5);
  const CsrMatrix A = skewed(rng, 600), B = skewed(rng, 600);
  KernelConfig cfg;
  ParallelStats st;
  (void)multiply_parallel(A, B, 4, RowPolicy::kWorkStealing, cfg, &st, 1);
  EXPECT_GT(st.steals, 0u);  // otherwise the deque is never exercised
}

TEST(Parallel, EachAccumulatorWorksInParallelToo) {
  std::mt19937_64 rng(9);
  const CsrMatrix A = skewed(rng, 200), B = skewed(rng, 200);
  const CsrMatrix ref = multiply_gustavson(A, B);
  for (const Accumulator a : {Accumulator::kDense, Accumulator::kHash, Accumulator::kSortedList}) {
    KernelConfig cfg;
    cfg.acc = a;
    EXPECT_EQ(multiply_parallel(A, B, 4, RowPolicy::kWorkStealing, cfg), ref) << accumulator_name(a);
  }
}

TEST(Parallel, EmptyMatrixAndMoreThreadsThanRows) {
  CsrMatrix Z(0, 5), B(5, 3);
  KernelConfig cfg;
  EXPECT_EQ(multiply_parallel(Z, B, 8, RowPolicy::kWorkStealing, cfg).rows, 0);
  const CsrMatrix A = CsrMatrix::from_triplets(2, 2, {{0, 0, 1.0}, {1, 1, 2.0}});
  EXPECT_EQ(multiply_parallel(A, A, 16, RowPolicy::kDynamicChunk, cfg), multiply_gustavson(A, A));
}
