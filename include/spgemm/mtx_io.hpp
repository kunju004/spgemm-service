#pragma once
// Matrix Market (.mtx) coordinate-format reader and writer.
//
// Reader supports: "matrix coordinate" with field real | integer | pattern and
// symmetry general | symmetric | skew-symmetric.  Symmetric files store one
// triangle; the reader mirrors it (like scipy.io.mmread), so A really is the
// full matrix.  Pattern entries get value 1.0.  Throws std::runtime_error with
// a message that names the file and the problem.
//
// Writer emits "coordinate real general" with %.17g, which round-trips every
// double exactly.
#include <string>

#include "spgemm/csr.hpp"

namespace spgemm {

CsrMatrix read_matrix_market(const std::string& path);
void write_matrix_market(const CsrMatrix& m, const std::string& path);

}  // namespace spgemm
