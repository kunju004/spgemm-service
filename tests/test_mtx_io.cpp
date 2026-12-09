#include <gtest/gtest.h>

#include <cstdio>
#include <fstream>
#include <string>

#include "spgemm/mtx_io.hpp"

using namespace spgemm;

namespace {
std::string write_tmp(const std::string& name, const std::string& body) {
  const std::string path = ::testing::TempDir() + name;
  std::ofstream(path) << body;
  return path;
}
}  // namespace

TEST(MtxIo, RoundTripIsExact) {
  CsrMatrix m = CsrMatrix::from_triplets(4, 5, {{0, 1, 0.1}, {2, 4, -1.0 / 3.0}, {3, 0, 1e-300}, {3, 3, 12345678.901234567}});
  const std::string p = ::testing::TempDir() + "rt.mtx";
  write_matrix_market(m, p);
  EXPECT_EQ(read_matrix_market(p), m);  // %.17g survives the round trip bit for bit
}

TEST(MtxIo, SymmetricIsMirrored) {
  const std::string p = write_tmp("sym.mtx",
      "%%MatrixMarket matrix coordinate real symmetric\n% comment\n3 3 3\n2 1 5\n3 3 7\n3 1 2\n");
  CsrMatrix m = read_matrix_market(p);
  ASSERT_TRUE(m.is_valid());
  EXPECT_EQ(m.nnz(), 5);  // (2,1),(1,2),(3,3),(3,1),(1,3); the diagonal is not doubled
  EXPECT_EQ(m.row_cols(0).size(), 2u);
  EXPECT_EQ(m.row_vals(0)[0], 5.0);  // (1,2)
}

TEST(MtxIo, SkewSymmetricNegatesTheMirror) {
  const std::string p = write_tmp("skew.mtx", "%%MatrixMarket matrix coordinate real skew-symmetric\n2 2 1\n2 1 4\n");
  CsrMatrix m = read_matrix_market(p);
  ASSERT_EQ(m.nnz(), 2);
  EXPECT_EQ(m.row_vals(0)[0], -4.0);  // (1,2) = -(2,1)
  EXPECT_EQ(m.row_vals(1)[0], 4.0);
}

TEST(MtxIo, PatternGetsValueOne) {
  const std::string p = write_tmp("pat.mtx", "%%MatrixMarket matrix coordinate pattern general\n2 2 2\n1 2\n2 1\n");
  CsrMatrix m = read_matrix_market(p);
  EXPECT_EQ(m.vals, (std::vector<value_t>{1.0, 1.0}));
}

TEST(MtxIo, RejectsMalformedFiles) {
  EXPECT_THROW(read_matrix_market(::testing::TempDir() + "does_not_exist.mtx"), std::runtime_error);
  EXPECT_THROW(read_matrix_market(write_tmp("nobanner.mtx", "3 3 0\n")), std::runtime_error);
  EXPECT_THROW(read_matrix_market(write_tmp("array.mtx", "%%MatrixMarket matrix array real general\n2 2\n1\n2\n3\n4\n")), std::runtime_error);
  EXPECT_THROW(read_matrix_market(write_tmp("oob.mtx", "%%MatrixMarket matrix coordinate real general\n2 2 1\n3 1 1\n")), std::runtime_error);
  EXPECT_THROW(read_matrix_market(write_tmp("short.mtx", "%%MatrixMarket matrix coordinate real general\n2 2 2\n1 1 1\n")), std::runtime_error);
}
