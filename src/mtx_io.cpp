#include "spgemm/mtx_io.hpp"

#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace spgemm {
namespace {

[[noreturn]] void bad(const std::string& path, const std::string& msg) {
  throw std::runtime_error("matrix market: " + path + ": " + msg);
}

std::string lower(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

}  // namespace

CsrMatrix read_matrix_market(const std::string& path) {
  std::ifstream in(path);
  if (!in) bad(path, "cannot open file");

  std::string line;
  if (!std::getline(in, line)) bad(path, "empty file");
  std::istringstream banner(line);
  std::string tag, object, format, field, symmetry;
  banner >> tag >> object >> format >> field >> symmetry;
  if (lower(tag) != "%%matrixmarket") bad(path, "missing %%MatrixMarket banner");
  object = lower(object); format = lower(format); field = lower(field); symmetry = lower(symmetry);
  if (object != "matrix" || format != "coordinate") bad(path, "only 'matrix coordinate' files are supported");
  if (field != "real" && field != "integer" && field != "pattern") bad(path, "unsupported field '" + field + "'");
  if (symmetry != "general" && symmetry != "symmetric" && symmetry != "skew-symmetric")
    bad(path, "unsupported symmetry '" + symmetry + "'");

  while (std::getline(in, line)) {
    if (!line.empty() && line[0] != '%') break;
  }
  long long rows = 0, cols = 0, entries = 0;
  if (std::sscanf(line.c_str(), "%lld %lld %lld", &rows, &cols, &entries) != 3) bad(path, "bad size line");
  if (rows < 0 || cols < 0 || entries < 0 || rows > INT32_MAX || cols > INT32_MAX) bad(path, "bad dimensions");

  const bool pattern = field == "pattern";
  const bool mirror = symmetry != "general";
  const double mirror_sign = symmetry == "skew-symmetric" ? -1.0 : 1.0;
  std::vector<Triplet> t;
  t.reserve(static_cast<std::size_t>(entries) * (mirror ? 2 : 1));
  long long seen = 0;
  while (seen < entries && std::getline(in, line)) {
    if (line.empty() || line[0] == '%') continue;
    char* p = nullptr;
    errno = 0;
    const long long r = std::strtoll(line.c_str(), &p, 10);
    const long long c = std::strtoll(p, &p, 10);
    double v = 1.0;
    if (!pattern) {
      char* q = nullptr;
      v = std::strtod(p, &q);
      if (q == p) bad(path, "missing value on entry " + std::to_string(seen + 1));
    }
    if (errno != 0 || r < 1 || r > rows || c < 1 || c > cols) bad(path, "entry " + std::to_string(seen + 1) + " out of range");
    t.push_back({static_cast<index_t>(r - 1), static_cast<index_t>(c - 1), v});
    if (mirror && r != c) t.push_back({static_cast<index_t>(c - 1), static_cast<index_t>(r - 1), mirror_sign * v});
    ++seen;
  }
  if (seen != entries) bad(path, "expected " + std::to_string(entries) + " entries, found " + std::to_string(seen));
  return CsrMatrix::from_triplets(static_cast<index_t>(rows), static_cast<index_t>(cols), std::move(t));
}

void write_matrix_market(const CsrMatrix& m, const std::string& path) {
  std::FILE* f = std::fopen(path.c_str(), "w");
  if (!f) bad(path, "cannot open for writing");
  std::fprintf(f, "%%%%MatrixMarket matrix coordinate real general\n%d %d %lld\n", m.rows, m.cols,
               static_cast<long long>(m.nnz()));
  for (index_t i = 0; i < m.rows; ++i)
    for (offset_t p = m.row_ptr[static_cast<std::size_t>(i)]; p < m.row_ptr[static_cast<std::size_t>(i) + 1]; ++p)
      std::fprintf(f, "%d %d %.17g\n", i + 1, m.col_idx[static_cast<std::size_t>(p)] + 1, m.vals[static_cast<std::size_t>(p)]);
  if (std::fclose(f) != 0) bad(path, "write failed");
}

}  // namespace spgemm
