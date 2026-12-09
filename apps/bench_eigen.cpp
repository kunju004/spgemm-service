// Stage 8 baseline: our kernel against Eigen's sparse product, on identical
// inputs, in the same process, on the same machine, with the same warm-up and
// trial count.  The cases where we LOSE are reported with the same prominence
// as the cases where we win - an honest baseline is the only kind worth having.
//
// Eigen's A*B on ColMajor sparse matrices is Gustavson too, column-wise rather
// than row-wise.  To keep the comparison about the kernel and not about layout,
// the Eigen matrices are RowMajor, so both sides compute C row by row.
#include <algorithm>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include <Eigen/Sparse>

#include "spgemm/gustavson.hpp"
#include "spgemm/json.hpp"
#include "spgemm/kernel.hpp"
#include "spgemm/mtx_io.hpp"
#include "spgemm/stats.hpp"
#include "spgemm/sysinfo.hpp"

using namespace spgemm;
using ESparse = Eigen::SparseMatrix<double, Eigen::RowMajor, int>;

namespace {

ESparse to_eigen(const CsrMatrix& m) {
  ESparse e(m.rows, m.cols);
  std::vector<Eigen::Triplet<double>> t;
  t.reserve(static_cast<std::size_t>(m.nnz()));
  for (index_t i = 0; i < m.rows; ++i)
    for (offset_t p = m.row_ptr[static_cast<std::size_t>(i)]; p < m.row_ptr[static_cast<std::size_t>(i) + 1]; ++p)
      t.emplace_back(i, m.col_idx[static_cast<std::size_t>(p)], m.vals[static_cast<std::size_t>(p)]);
  e.setFromTriplets(t.begin(), t.end());
  e.makeCompressed();
  return e;
}

double checksum(const ESparse& e) {
  double s = 0;
  for (int k = 0; k < e.outerSize(); ++k)
    for (ESparse::InnerIterator it(e, k); it; ++it) s += it.value();
  return s;
}

}  // namespace

int main(int argc, char** argv) {
  int trials = 30, warmup = 3;
  std::string json_path = "results/stage8/eigen_baseline.json", csv_path = "results/stage8/eigen_baseline.csv";
  std::vector<std::string> cases;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--trials" && i + 1 < argc) trials = std::atoi(argv[++i]);
    else if (a == "--warmup" && i + 1 < argc) warmup = std::atoi(argv[++i]);
    else if (a == "--json" && i + 1 < argc) json_path = argv[++i];
    else if (a == "--csv" && i + 1 < argc) csv_path = argv[++i];
    else cases.push_back(a);
  }
  if (cases.empty()) { std::cerr << "usage: bench_eigen [--trials N] NAME=A.mtx[,B.mtx] ...\n"; return 2; }

  struct Row {
    std::string name;
    double ours_ms, ours_lo, ours_hi, eigen_ms, eigen_lo, eigen_hi, ratio;
    offset_t nnz_c;
    bool agree;
  };
  std::vector<Row> rows;

  for (const std::string& spec : cases) {
    const auto eq = spec.find('=');
    const std::string name = spec.substr(0, eq), paths = spec.substr(eq + 1);
    const auto comma = paths.find(',');
    const CsrMatrix A = read_matrix_market(paths.substr(0, comma));
    const CsrMatrix B = comma == std::string::npos ? A : read_matrix_market(paths.substr(comma + 1));
    const ESparse EA = to_eigen(A), EB = to_eigen(B);

    Workspace ws;
    KernelConfig cfg;
    CsrMatrix C;
    for (int i = 0; i < warmup; ++i) C = multiply(A, B, ws, cfg);
    std::vector<double> ours;
    for (int i = 0; i < trials; ++i) {
      const auto t0 = std::chrono::steady_clock::now();
      C = multiply(A, B, ws, cfg);
      ours.push_back(static_cast<double>(ns_since(t0)));
    }
    ESparse EC;
    for (int i = 0; i < warmup; ++i) EC = (EA * EB).pruned();
    std::vector<double> eig;
    for (int i = 0; i < trials; ++i) {
      const auto t0 = std::chrono::steady_clock::now();
      EC = (EA * EB).pruned();
      eig.push_back(static_cast<double>(ns_since(t0)));
    }
    const double om = median(ours), em = median(eig);
    const Interval oc = bootstrap_median_ci95(ours), ec2 = bootstrap_median_ci95(eig);
    double ours_sum = 0;
    for (const double v : C.vals) ours_sum += v;
    const double eig_sum = checksum(EC);
    const bool agree = C.nnz() == static_cast<offset_t>(EC.nonZeros()) &&
                       std::abs(ours_sum - eig_sum) <= 1e-9 * std::max(1.0, std::abs(eig_sum));
    rows.push_back({name, om / 1e6, oc.lo / 1e6, oc.hi / 1e6, em / 1e6, ec2.lo / 1e6, ec2.hi / 1e6, em / om, C.nnz(), agree});
    const Row& r = rows.back();
    std::printf("%-16s ours %9.2f ms [%.2f,%.2f]   eigen %9.2f ms [%.2f,%.2f]   ratio %5.2fx %-6s  agree=%s\n",
                name.c_str(), r.ours_ms, r.ours_lo, r.ours_hi, r.eigen_ms, r.eigen_lo, r.eigen_hi, r.ratio,
                r.ratio >= 1.0 ? "(win)" : "(LOSS)", r.agree ? "yes" : "NO");
  }

  std::ofstream f(json_path);
  Json j(f);
  j.obj().kv("stage", 8).kv("subcommand", "eigen_baseline");
  const SystemInfo s = collect_system_info();
  j.key("system").obj().kv("os", s.os).kv("cpu_model", s.cpu_model).kv("logical_cpus", s.logical_cpus)
      .kv("compiler", s.compiler).kv("build_type", s.build_type).kv("git_sha", s.git_sha).close_obj();
  j.key("config").obj().kv("trials", trials).kv("warmup", warmup).kv("eigen_version",
      std::to_string(EIGEN_WORLD_VERSION) + "." + std::to_string(EIGEN_MAJOR_VERSION) + "." + std::to_string(EIGEN_MINOR_VERSION))
      .kv("note", "both sides are single-threaded, RowMajor, same process, same inputs; ratio > 1 means ours is faster")
      .close_obj();
  j.key("cases").arr();
  for (const Row& r : rows)
    j.obj().kv("name", r.name).kv("nnz_c", r.nnz_c).kv("ours_ms", r.ours_ms).kv("ours_ci95_lo_ms", r.ours_lo)
        .kv("ours_ci95_hi_ms", r.ours_hi).kv("eigen_ms", r.eigen_ms).kv("eigen_ci95_lo_ms", r.eigen_lo)
        .kv("eigen_ci95_hi_ms", r.eigen_hi).kv("speedup_vs_eigen", r.ratio).kv("results_agree", r.agree).close_obj();
  j.close_arr().close_obj();
  f << "\n";
  std::ofstream c(csv_path);
  c << "name,nnz_c,ours_ms,ours_ci95_lo_ms,ours_ci95_hi_ms,eigen_ms,eigen_ci95_lo_ms,eigen_ci95_hi_ms,speedup_vs_eigen,results_agree\n";
  for (const Row& r : rows)
    c << r.name << ',' << r.nnz_c << ',' << Json::num(r.ours_ms) << ',' << Json::num(r.ours_lo) << ','
      << Json::num(r.ours_hi) << ',' << Json::num(r.eigen_ms) << ',' << Json::num(r.eigen_lo) << ','
      << Json::num(r.eigen_hi) << ',' << Json::num(r.ratio) << ',' << (r.agree ? 1 : 0) << '\n';
  return 0;
}
