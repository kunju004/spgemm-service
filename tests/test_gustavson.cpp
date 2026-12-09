#include <gtest/gtest.h>

#include <random>
#include <stdexcept>
#include <vector>

#include "spgemm/gustavson.hpp"

using namespace spgemm;

namespace {

// Textbook O(m*k*n) dense reference.  Independent of CSR and of Gustavson, so a
// bug in the kernel cannot also hide in the oracle.
CsrMatrix dense_reference(const CsrMatrix& A, const CsrMatrix& B) {
  const std::size_t m = A.rows, k = A.cols, n = B.cols;
  std::vector<double> a(m * k, 0.0), b(k * n, 0.0);
  for (index_t i = 0; i < A.rows; ++i)
    for (offset_t p = A.row_ptr[i]; p < A.row_ptr[i + 1]; ++p) a[i * k + A.col_idx[p]] = A.vals[p];
  for (index_t i = 0; i < B.rows; ++i)
    for (offset_t p = B.row_ptr[i]; p < B.row_ptr[i + 1]; ++p) b[i * n + B.col_idx[p]] = B.vals[p];
  std::vector<Triplet> t;
  for (std::size_t i = 0; i < m; ++i)
    for (std::size_t j = 0; j < n; ++j) {
      double s = 0;
      for (std::size_t x = 0; x < k; ++x) s += a[i * k + x] * b[x * n + j];
      if (s != 0.0) t.push_back({static_cast<index_t>(i), static_cast<index_t>(j), s});
    }
  return CsrMatrix::from_triplets(A.rows, B.cols, std::move(t));
}

CsrMatrix random_int_matrix(std::mt19937& rng, index_t rows, index_t cols, double density) {
  std::bernoulli_distribution keep(density);
  std::uniform_int_distribution<int> val(-4, 4);
  std::vector<Triplet> t;
  for (index_t i = 0; i < rows; ++i)
    for (index_t j = 0; j < cols; ++j)
      if (keep(rng)) {
        const int v = val(rng);
        if (v != 0) t.push_back({i, j, static_cast<double>(v)});
      }
  return CsrMatrix::from_triplets(rows, cols, std::move(t));
}

}  // namespace

TEST(Gustavson, HandComputedExample) {
  // A = [1 2 0; 0 0 3]   B = [4 0; 0 5; 6 0]   C = [4 10; 18 0]
  CsrMatrix A = CsrMatrix::from_triplets(2, 3, {{0, 0, 1}, {0, 1, 2}, {1, 2, 3}});
  CsrMatrix B = CsrMatrix::from_triplets(3, 2, {{0, 0, 4}, {1, 1, 5}, {2, 0, 6}});
  CsrMatrix C = multiply_gustavson(A, B);
  ASSERT_TRUE(C.is_valid());
  EXPECT_EQ(C.row_ptr, (std::vector<offset_t>{0, 2, 3}));
  EXPECT_EQ(C.col_idx, (std::vector<index_t>{0, 1, 0}));
  EXPECT_EQ(C.vals, (std::vector<value_t>{4, 10, 18}));
  EXPECT_EQ(count_products(A, B), 3);  // the three multiplications 1*4, 2*5, 3*6
}

TEST(Gustavson, IdentityIsNeutral) {
  std::mt19937 rng(7);
  CsrMatrix A = random_int_matrix(rng, 30, 30, 0.15);
  std::vector<Triplet> t;
  for (index_t i = 0; i < 30; ++i) t.push_back({i, i, 1.0});
  CsrMatrix I = CsrMatrix::from_triplets(30, 30, t);
  EXPECT_EQ(multiply_gustavson(A, I), A);
  EXPECT_EQ(multiply_gustavson(I, A), A);
}

TEST(Gustavson, EmptyAndDegenerateShapes) {
  CsrMatrix Z(4, 5), B = CsrMatrix::from_triplets(5, 3, {{0, 0, 1.0}});
  CsrMatrix C = multiply_gustavson(Z, B);
  EXPECT_TRUE(C.is_valid());
  EXPECT_EQ(C.rows, 4);
  EXPECT_EQ(C.cols, 3);
  EXPECT_EQ(C.nnz(), 0);

  CsrMatrix zero_rows(0, 5), zero_cols = CsrMatrix(5, 0);
  EXPECT_EQ(multiply_gustavson(zero_rows, B).rows, 0);
  EXPECT_EQ(multiply_gustavson(B, CsrMatrix(3, 0)).cols, 0);
  (void)zero_cols;

  CsrMatrix one = CsrMatrix::from_triplets(1, 1, {{0, 0, 3.0}});
  EXPECT_EQ(multiply_gustavson(one, one).vals, (std::vector<value_t>{9.0}));
}

TEST(Gustavson, ShapeMismatchThrows) {
  CsrMatrix A(2, 3), B(4, 2);
  EXPECT_THROW(multiply_gustavson(A, B), std::invalid_argument);
  EXPECT_THROW(count_products(A, B), std::invalid_argument);
}

TEST(Gustavson, CancellationDropsExactZeros) {
  // Row 0 of C = 1*[1 0] + (-1)*[1 0] = [0 0]: the column was touched but sums to 0.
  CsrMatrix A = CsrMatrix::from_triplets(1, 2, {{0, 0, 1}, {0, 1, -1}});
  CsrMatrix B = CsrMatrix::from_triplets(2, 2, {{0, 0, 1}, {1, 0, 1}});
  CsrMatrix C = multiply_gustavson(A, B);
  EXPECT_TRUE(C.is_valid());
  EXPECT_EQ(C.nnz(), 0);
}

TEST(Gustavson, MatchesDenseOracleOnRandomMatrices) {
  // Integer values in [-4,4]: all sums are exact in double, so == is legitimate.
  std::mt19937 rng(12345);
  for (int trial = 0; trial < 60; ++trial) {
    const index_t m = 1 + rng() % 25, k = 1 + rng() % 25, n = 1 + rng() % 25;
    const double da = 0.02 + 0.4 * (rng() % 100) / 100.0, db = 0.02 + 0.4 * (rng() % 100) / 100.0;
    CsrMatrix A = random_int_matrix(rng, m, k, da), B = random_int_matrix(rng, k, n, db);
    CsrMatrix C = multiply_gustavson(A, B);
    ASSERT_TRUE(C.is_valid()) << "trial " << trial;
    ASSERT_EQ(C, dense_reference(A, B)) << "trial " << trial << " shape " << m << "x" << k << "x" << n;
  }
}

TEST(Gustavson, WorkspaceReuseAcrossDifferentWidthsIsClean) {
  std::mt19937 rng(99);
  GustavsonWorkspace ws;  // one workspace, many requests of different shapes
  for (int trial = 0; trial < 40; ++trial) {
    const index_t m = 1 + rng() % 20, k = 1 + rng() % 20, n = 1 + rng() % 60;
    CsrMatrix A = random_int_matrix(rng, m, k, 0.3), B = random_int_matrix(rng, k, n, 0.3);
    ASSERT_EQ(multiply_gustavson(A, B, ws), dense_reference(A, B)) << "trial " << trial;
  }
}

TEST(Gustavson, ResultIsDeterministic) {
  std::mt19937 rng(5);
  CsrMatrix A = random_int_matrix(rng, 40, 40, 0.1);
  GustavsonWorkspace ws;
  EXPECT_EQ(multiply_gustavson(A, A, ws), multiply_gustavson(A, A, ws));
}
