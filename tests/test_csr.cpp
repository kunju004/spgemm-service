#include <gtest/gtest.h>

#include <stdexcept>
#include <utility>

#include "spgemm/csr.hpp"

using namespace spgemm;

TEST(Csr, DefaultIsValidEmpty) {
  CsrMatrix m;
  EXPECT_TRUE(m.is_valid());
  EXPECT_EQ(m.nnz(), 0);
  EXPECT_EQ(m.rows, 0);
}

TEST(Csr, FromTripletsSortsAndSumsDuplicates) {
  // Unsorted input, one duplicate (1,2) that must be summed: 3 + 4 = 7.
  CsrMatrix m = CsrMatrix::from_triplets(3, 4, {{2, 0, 5.0}, {1, 2, 3.0}, {0, 3, 1.0}, {1, 2, 4.0}, {1, 0, 2.0}});
  ASSERT_TRUE(m.is_valid());
  EXPECT_EQ(m.nnz(), 4);
  EXPECT_EQ(m.row_ptr, (std::vector<offset_t>{0, 1, 3, 4}));
  EXPECT_EQ(m.col_idx, (std::vector<index_t>{3, 0, 2, 0}));
  EXPECT_EQ(m.vals, (std::vector<value_t>{1.0, 2.0, 7.0, 5.0}));
}

TEST(Csr, EmptyRowsAreCheap) {
  CsrMatrix m = CsrMatrix::from_triplets(5, 5, {{4, 4, 1.0}});
  ASSERT_TRUE(m.is_valid());
  for (index_t i = 0; i < 4; ++i) EXPECT_EQ(m.row_nnz(i), 0);
  EXPECT_EQ(m.row_nnz(4), 1);
}

TEST(Csr, RowSpansViewTheOwnersMemory) {
  CsrMatrix m = CsrMatrix::from_triplets(2, 3, {{0, 1, 9.0}, {0, 2, 8.0}, {1, 0, 7.0}});
  auto cols = m.row_cols(0);
  auto vals = m.row_vals(0);
  ASSERT_EQ(cols.size(), 2u);
  EXPECT_EQ(cols[0], 1);
  EXPECT_EQ(cols[1], 2);
  EXPECT_EQ(vals[1], 8.0);
  EXPECT_EQ(cols.data(), m.col_idx.data());  // a view, not a copy
  EXPECT_TRUE(m.row_cols(1).size() == 1u);
}

TEST(Csr, OutOfRangeTripletThrows) {
  EXPECT_THROW(CsrMatrix::from_triplets(2, 2, {{2, 0, 1.0}}), std::invalid_argument);
  EXPECT_THROW(CsrMatrix::from_triplets(2, 2, {{0, -1, 1.0}}), std::invalid_argument);
}

TEST(Csr, ValidatorCatchesEveryInvariant) {
  std::string why;
  CsrMatrix m = CsrMatrix::from_triplets(2, 3, {{0, 0, 1.0}, {0, 2, 2.0}, {1, 1, 3.0}});
  ASSERT_TRUE(m.is_valid(&why)) << why;

  CsrMatrix unsorted = m;
  std::swap(unsorted.col_idx[0], unsorted.col_idx[1]);
  EXPECT_FALSE(unsorted.is_valid(&why));
  EXPECT_NE(why.find("strictly increasing"), std::string::npos);

  CsrMatrix dup = m;
  dup.col_idx[1] = dup.col_idx[0];
  EXPECT_FALSE(dup.is_valid());

  CsrMatrix range = m;
  range.col_idx[1] = 3;  // cols == 3, so 3 is out of range
  EXPECT_FALSE(range.is_valid(&why));

  CsrMatrix badptr = m;
  badptr.row_ptr[1] = 5;
  EXPECT_FALSE(badptr.is_valid());

  CsrMatrix shortptr = m;
  shortptr.row_ptr.pop_back();
  EXPECT_FALSE(shortptr.is_valid());
}

TEST(Csr, MoveStealsTheBuffersCopyDuplicatesThem) {
  CsrMatrix a = CsrMatrix::from_triplets(3, 3, {{0, 0, 1.0}, {1, 1, 2.0}, {2, 2, 3.0}});
  const value_t* buf = a.vals.data();

  CsrMatrix copy = a;  // deep copy: new buffer
  EXPECT_NE(copy.vals.data(), buf);
  EXPECT_EQ(copy, a);

  CsrMatrix moved = std::move(a);  // O(1): same heap buffer, new owner
  EXPECT_EQ(moved.vals.data(), buf);
  EXPECT_EQ(moved.nnz(), 3);
}

TEST(Csr, ModelBytesIs12PerNonzeroPlusRowPointers) {
  CsrMatrix m = CsrMatrix::from_triplets(4, 4, {{0, 0, 1.0}, {1, 1, 1.0}, {2, 2, 1.0}});
  EXPECT_EQ(m.model_bytes(), 3u * 12u + 5u * 8u);
}

TEST(Csr, WithoutExplicitZeros) {
  CsrMatrix m = CsrMatrix::from_triplets(2, 2, {{0, 0, 0.0}, {0, 1, 2.0}, {1, 0, 0.0}});
  CsrMatrix z = m.without_explicit_zeros();
  ASSERT_TRUE(z.is_valid());
  EXPECT_EQ(z.nnz(), 1);
  EXPECT_EQ(z.col_idx[0], 1);
}
