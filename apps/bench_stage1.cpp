// Stage 1 benchmark: ONE request at a time through the single-threaded Gustavson
// kernel.  Answers "what is the baseline GFLOP/s, and what does the latency
// distribution of a single request look like?"
//
// Method (hard rule 3):
//   * `--warmup` calls are run and DISCARDED (page faults, cache and branch
//     predictor warm-up, CPU frequency ramp).  Fixed count; see docs.
//   * `--trials` timed calls follow (>= 30 enforced).  Each trial is one full
//     multiply on a reused workspace, timed with std::chrono::steady_clock.
//     The result matrix is destroyed AFTER the clock stops (a service returns
//     the response before freeing it).
//   * Reported: median and 95% bootstrap CI of the median, plus p50/p95/p99/
//     p99.9/max.  p99.9 is flagged invalid when trials < 1000 (it would just be
//     the max).
//   * `--pin CPU` pins the thread on Linux; macOS has no hard affinity, which is
//     recorded in the output rather than hidden.
//   * Every number in the output was produced by this run.  Derived quantities
//     (GFLOP/s, effective GB/s, arithmetic intensity) are computed from the
//     measured time and from counts of work/bytes stated in docs/stage1_notes.md;
//     effective GB/s uses COMPULSORY bytes (read A and B once, write C once), so
//     it is a lower bound on real memory traffic, not a hardware counter.
//
// Usage:
//   bench_stage1 [--trials N] [--warmup N] [--pin CPU] [--json F] [--csv F]
//                [--samples F] NAME=A.mtx[,B.mtx] ...
//   (B defaults to A, i.e. the product A*A.)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "spgemm/gustavson.hpp"
#include "spgemm/mtx_io.hpp"
#include "spgemm/stats.hpp"
#include "spgemm/sysinfo.hpp"

using namespace spgemm;
using Clock = std::chrono::steady_clock;

namespace {

struct Options {
  int trials = 200;
  int warmup = 20;
  int pin_cpu = -1;
  std::string json_path, csv_path, samples_path;
  std::vector<std::string> cases;
};

struct Summary {
  double median = 0, lo = 0, hi = 0, min = 0, max = 0;
};

Summary summarize(const std::vector<double>& v) {
  Summary s;
  s.median = median(v);
  const Interval ci = bootstrap_median_ci95(v);
  s.lo = ci.lo;
  s.hi = ci.hi;
  s.min = *std::min_element(v.begin(), v.end());
  s.max = *std::max_element(v.begin(), v.end());
  return s;
}

std::string jnum(double x) {
  if (!std::isfinite(x)) return "null";
  std::ostringstream o;
  o << std::setprecision(10) << x;
  return o.str();
}
std::string jstr(const std::string& s) {
  std::string o = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\') o += '\\';
    o += (c == '\n') ? ' ' : c;
  }
  return o + "\"";
}

// Empty clock-read cost: the floor under every latency we report.
double timer_overhead_ns() {
  std::vector<double> d;
  for (int i = 0; i < 2000; ++i) {
    const auto a = Clock::now();
    const auto b = Clock::now();
    d.push_back(static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count()));
  }
  return median(d);
}

struct CaseResult {
  std::string name, a_path, b_path;
  index_t m = 0, k = 0, n = 0;
  offset_t nnz_a = 0, nnz_b = 0, nnz_c = 0, products = 0;
  double flops = 0, bytes_model = 0, intensity = 0, checksum = 0;
  int trials = 0, warmup = 0;
  std::vector<double> ns;  // per-trial latency, in run order
  Summary t, gflops, gbps;
  double p50 = 0, p95 = 0, p99 = 0, p999 = 0;
  bool p999_valid = false;
};

CaseResult run_case(const std::string& spec, const Options& opt) {
  CaseResult r;
  const auto eq = spec.find('=');
  if (eq == std::string::npos) throw std::runtime_error("case must look like NAME=A.mtx[,B.mtx]: " + spec);
  r.name = spec.substr(0, eq);
  const std::string paths = spec.substr(eq + 1);
  const auto comma = paths.find(',');
  r.a_path = paths.substr(0, comma);
  r.b_path = comma == std::string::npos ? r.a_path : paths.substr(comma + 1);

  const CsrMatrix A = read_matrix_market(r.a_path);
  const CsrMatrix B = (r.b_path == r.a_path) ? A : read_matrix_market(r.b_path);
  r.m = A.rows; r.k = A.cols; r.n = B.cols;
  r.nnz_a = A.nnz(); r.nnz_b = B.nnz();
  r.products = count_products(A, B);
  r.flops = 2.0 * static_cast<double>(r.products);

  GustavsonWorkspace ws;
  volatile double sink = 0;  // keeps the optimizer from deleting the multiply
  for (int i = 0; i < opt.warmup; ++i) {
    CsrMatrix C = multiply_gustavson(A, B, ws);
    sink = sink + static_cast<double>(C.nnz());
  }

  r.trials = opt.trials;
  r.warmup = opt.warmup;
  r.ns.reserve(static_cast<std::size_t>(opt.trials));  // reserved BEFORE timing starts
  for (int i = 0; i < opt.trials; ++i) {
    const auto t0 = Clock::now();
    CsrMatrix C = multiply_gustavson(A, B, ws);
    const auto t1 = Clock::now();
    r.ns.push_back(static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()));
    if (i == 0) {
      r.nnz_c = C.nnz();
      for (const double v : C.vals) r.checksum += v;
      std::string why;
      if (!C.is_valid(&why)) throw std::runtime_error("kernel produced invalid CSR: " + why);
      r.bytes_model = static_cast<double>(A.model_bytes() + B.model_bytes() + C.model_bytes());
      r.intensity = r.flops / r.bytes_model;
    }
    sink = sink + static_cast<double>(C.nnz());
  }  // C destroyed here, after t1

  std::vector<double> gf, gb;
  for (const double ns : r.ns) {
    gf.push_back(r.flops / ns);          // FLOP / ns == GFLOP/s
    gb.push_back(r.bytes_model / ns);    // byte / ns == GB/s
  }
  r.t = summarize(r.ns);
  r.gflops = summarize(gf);
  r.gbps = summarize(gb);
  std::vector<double> sorted = r.ns;
  std::sort(sorted.begin(), sorted.end());
  r.p50 = percentile_sorted(sorted, 0.50);
  r.p95 = percentile_sorted(sorted, 0.95);
  r.p99 = percentile_sorted(sorted, 0.99);
  r.p999 = percentile_sorted(sorted, 0.999);
  r.p999_valid = opt.trials >= 1000;
  return r;
}

std::string summary_json(const Summary& s, const char* unit) {
  std::ostringstream o;
  o << "{\"unit\":" << jstr(unit) << ",\"median\":" << jnum(s.median) << ",\"ci95_lo\":" << jnum(s.lo)
    << ",\"ci95_hi\":" << jnum(s.hi) << ",\"min\":" << jnum(s.min) << ",\"max\":" << jnum(s.max) << "}";
  return o.str();
}

}  // namespace

int main(int argc, char** argv) {
  Options opt;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto need = [&](const char* flag) -> const char* {
      if (i + 1 >= argc) { std::cerr << flag << " needs a value\n"; std::exit(2); }
      return argv[++i];
    };
    if (a == "--trials") opt.trials = std::atoi(need("--trials"));
    else if (a == "--warmup") opt.warmup = std::atoi(need("--warmup"));
    else if (a == "--pin") opt.pin_cpu = std::atoi(need("--pin"));
    else if (a == "--json") opt.json_path = need("--json");
    else if (a == "--csv") opt.csv_path = need("--csv");
    else if (a == "--samples") opt.samples_path = need("--samples");
    else if (!a.empty() && a[0] == '-') { std::cerr << "unknown option " << a << "\n"; return 2; }
    else opt.cases.push_back(a);
  }
  if (opt.cases.empty()) { std::cerr << "usage: bench_stage1 [options] NAME=A.mtx[,B.mtx] ...\n"; return 2; }
  if (opt.trials < 30) { std::cerr << "--trials must be >= 30 (hard rule 3)\n"; return 2; }
  if (opt.warmup < 1) { std::cerr << "--warmup must be >= 1\n"; return 2; }

  const SystemInfo sys = collect_system_info();
  bool pinned = false;
  if (opt.pin_cpu >= 0) {
    pinned = pin_current_thread_to_cpu(static_cast<unsigned>(opt.pin_cpu));
    if (!pinned) std::cerr << "warning: could not pin to CPU " << opt.pin_cpu << " (unsupported on this OS or failed)\n";
  }
  const double clk = timer_overhead_ns();

  std::vector<CaseResult> results;
  try {
    for (const auto& c : opt.cases) {
      results.push_back(run_case(c, opt));
      const CaseResult& r = results.back();
      std::printf("%-22s nnz(C)=%-9lld flops=%-11.0f median %10.1f us [%.1f, %.1f]  %6.3f GFLOP/s  p99 %.1f us\n",
                  r.name.c_str(), static_cast<long long>(r.nnz_c), r.flops, r.t.median / 1e3, r.t.lo / 1e3,
                  r.t.hi / 1e3, r.gflops.median, r.p99 / 1e3);
    }
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
  const std::uint64_t rss = peak_rss_bytes();

  if (!opt.json_path.empty()) {
    std::ofstream j(opt.json_path);
    j << "{\n  \"stage\": 1,\n  \"system\": {\"os\":" << jstr(sys.os) << ",\"cpu_model\":" << jstr(sys.cpu_model)
      << ",\"logical_cpus\":" << sys.logical_cpus << ",\"memory_bytes\":" << sys.memory_bytes
      << ",\"compiler\":" << jstr(sys.compiler) << ",\"build_type\":" << jstr(sys.build_type)
      << ",\"git_sha\":" << jstr(sys.git_sha) << "},\n  \"method\": {\"warmup_discarded\":" << opt.warmup
      << ",\"trials\":" << opt.trials << ",\"threads\":1,\"pin_requested_cpu\":" << opt.pin_cpu
      << ",\"pinned\":" << (pinned ? "true" : "false") << ",\"pinning_supported\":"
      << (sys.thread_pinning_supported ? "true" : "false") << ",\"timer\":\"std::chrono::steady_clock\""
      << ",\"timer_overhead_ns\":" << jnum(clk) << ",\"ci\":\"percentile bootstrap of the median, 2000 resamples\""
      << ",\"percentile_definition\":\"nearest-rank\",\"peak_rss_bytes\":" << rss << "},\n  \"cases\": [\n";
    for (std::size_t i = 0; i < results.size(); ++i) {
      const CaseResult& r = results[i];
      j << "    {\"name\":" << jstr(r.name) << ",\"a\":" << jstr(r.a_path) << ",\"b\":" << jstr(r.b_path)
        << ",\"shape\":{\"m\":" << r.m << ",\"k\":" << r.k << ",\"n\":" << r.n << "},\"nnz_a\":" << r.nnz_a
        << ",\"nnz_b\":" << r.nnz_b << ",\"nnz_c\":" << r.nnz_c << ",\"products\":" << r.products
        << ",\"flops\":" << jnum(r.flops) << ",\"compulsory_bytes_model\":" << jnum(r.bytes_model)
        << ",\"arithmetic_intensity_flop_per_byte\":" << jnum(r.intensity) << ",\"checksum_sum_vals\":"
        << jnum(r.checksum) << ",\"trials\":" << r.trials << ",\"latency_ns\":" << summary_json(r.t, "ns")
        << ",\"latency_percentiles_ns\":{\"p50\":" << jnum(r.p50) << ",\"p95\":" << jnum(r.p95)
        << ",\"p99\":" << jnum(r.p99) << ",\"p99_9\":" << jnum(r.p999) << ",\"p99_9_valid\":"
        << (r.p999_valid ? "true" : "false") << ",\"max\":" << jnum(r.t.max) << "},\"gflops\":"
        << summary_json(r.gflops, "GFLOP/s") << ",\"effective_gbps\":" << summary_json(r.gbps, "GB/s") << "}"
        << (i + 1 < results.size() ? "," : "") << "\n";
    }
    j << "  ]\n}\n";
  }
  if (!opt.csv_path.empty()) {
    std::ofstream c(opt.csv_path);
    c << "name,m,k,n,nnz_a,nnz_b,nnz_c,products,flops,compulsory_bytes,flop_per_byte,trials,"
         "median_us,ci95_lo_us,ci95_hi_us,p50_us,p95_us,p99_us,p99_9_us,p99_9_valid,max_us,"
         "gflops_median,gflops_ci95_lo,gflops_ci95_hi,gbps_median\n";
    for (const CaseResult& r : results)
      c << r.name << ',' << r.m << ',' << r.k << ',' << r.n << ',' << r.nnz_a << ',' << r.nnz_b << ',' << r.nnz_c << ','
        << r.products << ',' << jnum(r.flops) << ',' << jnum(r.bytes_model) << ',' << jnum(r.intensity) << ',' << r.trials
        << ',' << jnum(r.t.median / 1e3) << ',' << jnum(r.t.lo / 1e3) << ',' << jnum(r.t.hi / 1e3) << ','
        << jnum(r.p50 / 1e3) << ',' << jnum(r.p95 / 1e3) << ',' << jnum(r.p99 / 1e3) << ',' << jnum(r.p999 / 1e3) << ','
        << (r.p999_valid ? 1 : 0) << ',' << jnum(r.t.max / 1e3) << ',' << jnum(r.gflops.median) << ','
        << jnum(r.gflops.lo) << ',' << jnum(r.gflops.hi) << ',' << jnum(r.gbps.median) << '\n';
  }
  if (!opt.samples_path.empty()) {
    std::ofstream s(opt.samples_path);
    s << "name,trial,latency_ns\n";
    for (const CaseResult& r : results)
      for (std::size_t i = 0; i < r.ns.size(); ++i) s << r.name << ',' << i << ',' << jnum(r.ns[i]) << '\n';
  }
  return 0;
}
