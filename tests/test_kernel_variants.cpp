// Every accumulator and every block width must produce the SAME canonical CSR.
// This is what makes a Stage 4/5 performance comparison meaningful: the variants
// differ in how they compute, never in what they compute.
#include <gtest/gtest.h>

#include <array>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "spgemm/gustavson.hpp"
#include "spgemm/kernel.hpp"
#include "spgemm/mtx_io.hpp"

using namespace spgemm;

namespace {
std::vector<std::array<std::string, 3>> manifest_cases() {
  const std::string dir = SPGEMM_TEST_DATA_DIR;
  std::ifstream in(dir + "/manifest.csv");
  std::vector<std::array<std::string, 3>> out;
  std::string line;
  std::getline(in, line);
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    std::stringstream ss(line);
    std::string f[5];
    for (auto& s : f) std::getline(ss, s, ',');
    out.push_back({f[0], dir + "/" + f[1], dir + "/" + f[2]});
  }
  return out;
}

CsrMatrix random_matrix(std::mt19937& rng, index_t r, index_t c, double density) {
  std::bernoulli_distribution keep(density);
  std::uniform_int_distribution<int> val(-4, 4);
  std::vector<Triplet> t;
  for (index_t i = 0; i < r; ++i)
    for (index_t j = 0; j < c; ++j)
      if (keep(rng)) {
        const int v = val(rng);
        if (v) t.push_back({i, j, static_cast<double>(v)});
      }
  return CsrMatrix::from_triplets(r, c, std::move(t));
}
}  // namespace

TEST(KernelVariants, AllAccumulatorsAgreeOnTheReferenceSet) {
  for (const auto& c : manifest_cases()) {
    SCOPED_TRACE(c[0]);
    const CsrMatrix A = read_matrix_market(c[1]), B = read_matrix_market(c[2]);
    const CsrMatrix ref = multiply_gustavson(A, B);  // the Stage 1 kernel is the oracle
    for (const Accumulator a : {Accumulator::kDense, Accumulator::kHash, Accumulator::kSortedList}) {
      KernelConfig cfg;
      cfg.acc = a;
      const CsrMatrix got = multiply(A, B, cfg);
      ASSERT_TRUE(got.is_valid()) << accumulator_name(a);
      ASSERT_EQ(got, ref) << accumulator_name(a);
    }
  }
}

TEST(KernelVariants, BlockingDoesNotChangeTheResult) {
  for (const auto& c : manifest_cases()) {
    SCOPED_TRACE(c[0]);
    const CsrMatrix A = read_matrix_market(c[1]), B = read_matrix_market(c[2]);
    const CsrMatrix ref = multiply_gustavson(A, B);
    for (const index_t w : {1, 7, 64, 256, 4096}) {
      for (const Accumulator a : {Accumulator::kDense, Accumulator::kHash, Accumulator::kSortedList}) {
        KernelConfig cfg;
        cfg.acc = a;
        cfg.block_cols = w;
        const CsrMatrix got = multiply(A, B, cfg);
        ASSERT_TRUE(got.is_valid()) << accumulator_name(a) << " w=" << w;
        ASSERT_EQ(got, ref) << accumulator_name(a) << " w=" << w;
      }
    }
  }
}

TEST(KernelVariants, PrefetchAndArenaDoNotChangeTheResult) {
  std::mt19937 rng(3);
  for (int t = 0; t < 12; ++t) {
    const index_t m = 1 + rng() % 30, k = 1 + rng() % 30, n = 1 + rng() % 40;
    const CsrMatrix A = random_matrix(rng, m, k, 0.2), B = random_matrix(rng, k, n, 0.2);
    const CsrMatrix ref = multiply_gustavson(A, B);
    for (const bool pf : {false, true})
      for (const bool ar : {false, true})
        for (const index_t w : {0, 8}) {
          KernelConfig cfg;
          cfg.prefetch = pf;
          cfg.arena = ar;
          cfg.block_cols = w;
          ASSERT_EQ(multiply(A, B, cfg), ref) << "pf=" << pf << " arena=" << ar << " w=" << w;
        }
  }
}

TEST(KernelVariants, WorkspaceReuseAcrossShapesAndConfigs) {
  std::mt19937 rng(11);
  Workspace ws;  // ONE workspace, many shapes and accumulators, as a worker would
  for (int t = 0; t < 30; ++t) {
    const index_t m = 1 + rng() % 20, k = 1 + rng() % 20, n = 1 + rng() % 50;
    const CsrMatrix A = random_matrix(rng, m, k, 0.25), B = random_matrix(rng, k, n, 0.25);
    const CsrMatrix ref = multiply_gustavson(A, B);
    KernelConfig cfg;
    cfg.acc = static_cast<Accumulator>(t % 3);
    cfg.block_cols = (t % 4) ? 0 : 5;
    ASSERT_EQ(multiply(A, B, ws, cfg), ref) << "t=" << t;
  }
}

TEST(KernelVariants, RowWorkMatchesTheSumOfBRowLengths) {
  std::mt19937 rng(5);
  const CsrMatrix A = random_matrix(rng, 20, 20, 0.3), B = random_matrix(rng, 20, 20, 0.3);
  offset_t total = 0;
  for (index_t i = 0; i < A.rows; ++i) total += row_work(A, B, i);
  EXPECT_EQ(total, count_products(A, B));
}
