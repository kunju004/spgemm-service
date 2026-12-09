// THE CORRECTNESS GATE (hard rule 1).
//
// For every case in tests/data/manifest.csv, the product computed by our kernel
// is compared with the product scipy.sparse computed (tools/make_testset.py).
//   exact=1 : integer-valued inputs - every sum is an integer < 2^53, so the
//             result does not depend on summation order.  We demand IDENTICAL
//             row_ptr, col_idx and values (operator==), i.e. an exact match.
//   exact=0 : real-valued inputs - identical structure is still required, values
//             must agree to a relative 1e-12 (scipy's wheel may use fused
//             multiply-add on some platforms; we compile with -ffp-contract=off).
// Any optimization added in later stages must keep this test green first.
#include <gtest/gtest.h>

#include <cmath>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "spgemm/gustavson.hpp"
#include "spgemm/mtx_io.hpp"

using namespace spgemm;

namespace {
struct Case {
  std::string name, a, b, c;
  bool exact;
};

std::vector<Case> load_manifest() {
  const std::string dir = SPGEMM_TEST_DATA_DIR;
  std::ifstream in(dir + "/manifest.csv");
  std::vector<Case> cases;
  std::string line;
  std::getline(in, line);  // header
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    std::stringstream ss(line);
    std::string f[5];
    for (auto& s : f) std::getline(ss, s, ',');
    cases.push_back({f[0], dir + "/" + f[1], dir + "/" + f[2], dir + "/" + f[3], f[4] == "1"});
  }
  return cases;
}
}  // namespace

TEST(ScipyReference, ManifestIsPresent) { EXPECT_GE(load_manifest().size(), 8u); }

TEST(ScipyReference, EveryCaseMatches) {
  for (const Case& c : load_manifest()) {
    SCOPED_TRACE(c.name);
    const CsrMatrix A = read_matrix_market(c.a), B = read_matrix_market(c.b), ref = read_matrix_market(c.c);
    const CsrMatrix got = multiply_gustavson(A, B);
    ASSERT_TRUE(got.is_valid());
    if (c.exact) {
      EXPECT_EQ(got, ref);
    } else {
      ASSERT_EQ(got.rows, ref.rows);
      ASSERT_EQ(got.cols, ref.cols);
      ASSERT_EQ(got.row_ptr, ref.row_ptr);
      ASSERT_EQ(got.col_idx, ref.col_idx);
      double worst = 0;
      for (std::size_t i = 0; i < got.vals.size(); ++i)
        worst = std::max(worst, std::fabs(got.vals[i] - ref.vals[i]) / std::max(1e-300, std::fabs(ref.vals[i])));
      EXPECT_LT(worst, 1e-12);
    }
  }
}
