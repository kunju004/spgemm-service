// spgemm_bench - one binary, one subcommand per stage.
//
//   pipeline      Stage 2  queue + worker pool; latency split; histogram cost
//   loadcurve     Stage 3  offered-load sweep; saturation knee
//   accumulators  Stage 4  dense vs hash vs sorted list, swept over density
//   blocking      Stage 5  B-column panel width sweep
//   scaling       Stage 6  threads x row-scheduling policy; speedup, imbalance
//   policies      Stage 6  queue policies under mixed priority load; SLO rates
//   memory        Stage 7  arena / prefetch on-off matrix; RSS, allocs, bytes
//
// Every subcommand writes JSON and CSV, embeds machine and build provenance,
// discards warm-up, and reports a median with a 95% bootstrap CI over >= 30
// trials (or the request count, for the load-driven ones).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "spgemm/gustavson.hpp"
#include "spgemm/histogram.hpp"
#include "spgemm/json.hpp"
#include "spgemm/kernel.hpp"
#include "spgemm/loadgen.hpp"
#include "spgemm/mtx_io.hpp"
#include "spgemm/parallel.hpp"
#include "spgemm/pipeline.hpp"
#include "spgemm/stats.hpp"
#include "spgemm/sysinfo.hpp"

using namespace spgemm;

// ---------------------------------------------------------------------------
// Allocation counting (Stage 7).  Replacing global operator new/delete is the
// only way to count allocations the kernel's own containers make, including the
// ones inside std::vector growth.  Counters are relaxed atomics: no ordering is
// published through them.
// ---------------------------------------------------------------------------
namespace alloc_count {
std::atomic<std::uint64_t> allocs{0};
std::atomic<std::uint64_t> bytes{0};
std::atomic<bool> on{false};
inline void reset() { allocs.store(0); bytes.store(0); }
}  // namespace alloc_count

void* operator new(std::size_t n) {
  if (alloc_count::on.load(std::memory_order_relaxed)) {
    alloc_count::allocs.fetch_add(1, std::memory_order_relaxed);
    alloc_count::bytes.fetch_add(n, std::memory_order_relaxed);
  }
  void* p = std::malloc(n ? n : 1);
  if (!p) throw std::bad_alloc();
  return p;
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

// ---------------------------------------------------------------------------
namespace {

struct Args {
  std::map<std::string, std::string> kv;
  std::vector<std::string> positional;

  std::string str(const std::string& k, const std::string& d = "") const {
    auto it = kv.find(k);
    return it == kv.end() ? d : it->second;
  }
  double num(const std::string& k, double d) const {
    auto it = kv.find(k);
    return it == kv.end() ? d : std::atof(it->second.c_str());
  }
  int integer(const std::string& k, int d) const { return static_cast<int>(num(k, d)); }
  bool flag(const std::string& k) const { return kv.count(k) > 0; }
};

Args parse_args(int argc, char** argv, int from) {
  Args a;
  for (int i = from; i < argc; ++i) {
    std::string s = argv[i];
    if (s.rfind("--", 0) == 0) {
      const auto eq = s.find('=');
      if (eq != std::string::npos) a.kv[s.substr(2, eq - 2)] = s.substr(eq + 1);
      else if (i + 1 < argc && argv[i + 1][0] != '-') a.kv[s.substr(2)] = argv[++i];
      else a.kv[s.substr(2)] = "1";
    } else {
      a.positional.push_back(s);
    }
  }
  return a;
}

void write_system(Json& j, const SystemInfo& s) {
  j.key("system").obj();
  j.kv("os", s.os).kv("cpu_model", s.cpu_model).kv("logical_cpus", s.logical_cpus);
  j.kv("memory_bytes", s.memory_bytes).kv("compiler", s.compiler).kv("build_type", s.build_type);
  j.kv("git_sha", s.git_sha).kv("thread_pinning_supported", s.thread_pinning_supported);
  j.close_obj();
}

void write_hist(Json& j, const std::string& name, const Histogram& h) {
  j.key(name).obj();
  j.kv("count", h.count()).kv("min_ns", h.min()).kv("mean_ns", h.mean());
  j.kv("p50_ns", h.percentile(0.50)).kv("p95_ns", h.percentile(0.95));
  j.kv("p99_ns", h.percentile(0.99)).kv("p99_9_ns", h.percentile(0.999));
  j.kv("max_ns", h.max());
  j.kv("p99_9_valid", h.count() >= 1000);
  j.close_obj();
}

struct Pair {
  std::string name;
  CsrMatrix A, B;
};

Pair load_pair(const std::string& spec) {
  const auto eq = spec.find('=');
  if (eq == std::string::npos) throw std::runtime_error("expected NAME=A.mtx[,B.mtx], got: " + spec);
  Pair p;
  p.name = spec.substr(0, eq);
  const std::string paths = spec.substr(eq + 1);
  const auto comma = paths.find(',');
  p.A = read_matrix_market(paths.substr(0, comma));
  p.B = comma == std::string::npos ? p.A : read_matrix_market(paths.substr(comma + 1));
  return p;
}

// Median + 95% bootstrap CI of a set of timings, in nanoseconds.
struct Stat {
  double median = 0, lo = 0, hi = 0, min = 0;
};
Stat stat_of(std::vector<double> v) {
  Stat s;
  s.median = median(v);
  const Interval ci = bootstrap_median_ci95(v);
  s.lo = ci.lo;
  s.hi = ci.hi;
  s.min = *std::min_element(v.begin(), v.end());
  return s;
}
void write_stat(Json& j, const std::string& name, const Stat& s) {
  j.key(name).obj().kv("median_ns", s.median).kv("ci95_lo_ns", s.lo).kv("ci95_hi_ns", s.hi).kv("min_ns", s.min).close_obj();
}

// Time `fn` `trials` times after `warmup` discarded calls.
std::vector<double> time_it(int warmup, int trials, const std::function<void()>& fn) {
  for (int i = 0; i < warmup; ++i) fn();
  std::vector<double> out;
  out.reserve(static_cast<std::size_t>(trials));
  for (int i = 0; i < trials; ++i) {
    const auto t0 = Clock::now();
    fn();
    out.push_back(static_cast<double>(ns_between(t0, Clock::now())));
  }
  return out;
}

std::ofstream open_out(const std::string& path) {
  std::ofstream f(path);
  if (!f) throw std::runtime_error("cannot write " + path);
  return f;
}

// Random synthetic matrices for the density sweep (Stage 4), seeded.
CsrMatrix synth(std::mt19937_64& rng, index_t n, double per_row, bool powerlaw) {
  std::vector<Triplet> t;
  std::uniform_int_distribution<index_t> col(0, n - 1);
  std::uniform_real_distribution<double> val(0.5, 2.0);
  for (index_t i = 0; i < n; ++i) {
    double L = per_row;
    if (powerlaw) {
      std::uniform_real_distribution<double> u(1e-6, 1.0);
      L = std::min<double>(per_row * std::pow(u(rng), -1.0 / 1.3), n);  // Pareto(1.3)
    }
    const auto len = static_cast<index_t>(std::max(1.0, L));
    for (index_t k = 0; k < len; ++k) t.push_back({i, col(rng), val(rng)});
  }
  return CsrMatrix::from_triplets(n, n, std::move(t));
}

// =========================================================================
// Stage 2: pipeline
// =========================================================================
int cmd_pipeline(const Args& a) {
  const int threads = a.integer("threads", 2);
  const int requests = a.integer("requests", 400);
  const double rate = a.num("rate", 200.0);
  const std::size_t cap = static_cast<std::size_t>(a.num("queue", 256));
  Pair p = load_pair(a.positional.at(0));
  const offset_t work = count_products(p.A, p.B);

  struct Row {
    std::string hist_mode;
    PipelineMetrics m;
  };
  std::vector<Row> rows;

  for (const bool shared : {false, true}) {
    PipelineConfig cfg;
    cfg.threads = threads;
    cfg.queue_capacity = cap;
    cfg.shared_histogram = shared;
    cfg.pin_threads = a.flag("pin");
    Pipeline pipe(cfg);
    pipe.start();

    LoadSpec spec;
    spec.arrival = Arrival::kConstant;
    spec.rate_rps = rate;
    spec.duration_s = requests / rate;
    const std::vector<double> sched = arrival_offsets(spec);
    const auto t0 = Clock::now();
    std::uint64_t id = 0;
    for (const double off : sched) {
      const auto due = t0 + std::chrono::nanoseconds(static_cast<std::int64_t>(off * 1e9));
      std::this_thread::sleep_until(due);
      Request r;
      r.id = id++;
      r.A = &p.A;
      r.B = &p.B;
      r.est_work = work;
      r.intended_send = due;  // the SCHEDULE, not "now": that is the anti-omission bit
      r.slo_ms = a.num("slo_ms", 500.0);
      pipe.submit(r);
    }
    rows.push_back({shared ? "shared" : "per_worker", pipe.stop_and_join()});
  }

  const SystemInfo sys = collect_system_info();
  for (const Row& r : rows)
    std::printf("hist=%-11s completed=%-5llu drops=%-4llu rps=%8.1f  queue p99=%8.1fus  service p99=%9.1fus  total p99=%9.1fus\n",
                r.hist_mode.c_str(), static_cast<unsigned long long>(r.m.completed),
                static_cast<unsigned long long>(r.m.dropped), r.m.throughput_rps,
                r.m.queue.percentile(0.99) / 1e3, r.m.service.percentile(0.99) / 1e3, r.m.total.percentile(0.99) / 1e3);

  auto f = open_out(a.str("json", "results/stage2/pipeline.json"));
  Json j(f);
  j.obj().kv("stage", 2).kv("subcommand", "pipeline");
  write_system(j, sys);
  j.key("config").obj().kv("threads", threads).kv("requests", requests).kv("offered_rate_rps", rate)
      .kv("queue_capacity", cap).kv("workload", p.name).kv("products_per_request", work)
      .kv("arrival", "constant").kv("pinned", a.flag("pin")).close_obj();
  j.key("runs").arr();
  for (const Row& r : rows) {
    j.obj().kv("histogram_mode", r.hist_mode);
    j.kv("submitted", r.m.submitted).kv("completed", r.m.completed).kv("dropped", r.m.dropped);
    j.kv("throughput_rps", r.m.throughput_rps).kv("gflops", r.m.gflops);
    j.kv("max_queue_depth", r.m.max_queue_depth).kv("ns_at_capacity", r.m.ns_at_capacity);
    j.kv("worker_imbalance", r.m.worker_imbalance()).kv("peak_rss_bytes", r.m.peak_rss_bytes);
    j.kv("checksum", r.m.checksum);
    write_hist(j, "queue_wait", r.m.queue);
    write_hist(j, "service_time", r.m.service);
    write_hist(j, "total_latency", r.m.total);
    write_hist(j, "corrected_latency", r.m.corrected);
    j.close_obj();
  }
  j.close_arr().close_obj();
  f << "\n";

  auto c = open_out(a.str("csv", "results/stage2/pipeline.csv"));
  c << "histogram_mode,completed,dropped,throughput_rps,queue_p50_us,queue_p99_us,service_p50_us,service_p99_us,"
       "total_p50_us,total_p99_us,corrected_p99_us,max_queue_depth\n";
  for (const Row& r : rows)
    c << r.hist_mode << ',' << r.m.completed << ',' << r.m.dropped << ',' << Json::num(r.m.throughput_rps) << ','
      << r.m.queue.percentile(0.5) / 1e3 << ',' << r.m.queue.percentile(0.99) / 1e3 << ','
      << r.m.service.percentile(0.5) / 1e3 << ',' << r.m.service.percentile(0.99) / 1e3 << ','
      << r.m.total.percentile(0.5) / 1e3 << ',' << r.m.total.percentile(0.99) / 1e3 << ','
      << r.m.corrected.percentile(0.99) / 1e3 << ',' << r.m.max_queue_depth << '\n';
  return 0;
}

// =========================================================================
// Stage 3: load curve + knee
// =========================================================================
int cmd_loadcurve(const Args& a) {
  const int threads = a.integer("threads", 2);
  const double seconds = a.num("seconds", 1.5);
  const std::size_t cap = static_cast<std::size_t>(a.num("queue", 512));
  const double slo_ms = a.num("slo_ms", 500.0);
  Pair p = load_pair(a.positional.at(0));
  const offset_t work = count_products(p.A, p.B);

  std::vector<double> rates;
  if (a.kv.count("rates")) {
    std::string s = a.str("rates");
    for (std::size_t i = 0, j2; i < s.size(); i = j2 + 1) {
      j2 = std::min(s.find(',', i), s.size());
      rates.push_back(std::atof(s.substr(i, j2 - i).c_str()));
    }
  } else {
    rates = {100, 400, 1600, 6400, 12800, 25600, 51200};
  }
  std::vector<Arrival> arrivals = {Arrival::kConstant, Arrival::kPoisson, Arrival::kBursty};
  if (a.kv.count("arrival")) {
    Arrival one;
    if (!parse_arrival(a.str("arrival"), &one)) { std::cerr << "bad --arrival\n"; return 2; }
    arrivals = {one};
  }

  struct Row {
    Arrival arrival;
    double offered;
    PipelineMetrics m;
  };
  std::vector<Row> rows;

  for (const Arrival arr : arrivals) {
    for (const double rate : rates) {
      PipelineConfig cfg;
      cfg.threads = threads;
      cfg.queue_capacity = cap;
      cfg.pin_threads = a.flag("pin");
      Pipeline pipe(cfg);
      pipe.start();
      LoadSpec spec;
      spec.arrival = arr;
      spec.rate_rps = rate;
      spec.duration_s = seconds;
      spec.seed = 991;
      const std::vector<double> sched = arrival_offsets(spec);
      const auto t0 = Clock::now();
      std::uint64_t id = 0;
      for (const double off : sched) {
        const auto due = t0 + std::chrono::nanoseconds(static_cast<std::int64_t>(off * 1e9));
        // Sleep only when the wait is worth a syscall; otherwise spin, so the
        // generator can hold a high rate without drifting behind its schedule.
        if (due - Clock::now() > std::chrono::microseconds(200)) std::this_thread::sleep_until(due);
        else while (Clock::now() < due) {}
        Request r;
        r.id = id++;
        r.A = &p.A;
        r.B = &p.B;
        r.est_work = work;
        r.intended_send = due;
        r.slo_ms = slo_ms;
        pipe.submit(r);
      }
      rows.push_back({arr, rate, pipe.stop_and_join()});
      const Row& R = rows.back();
      std::printf("%-9s offered=%7.0f  achieved=%8.1f rps  drop=%5.1f%%  p50=%8.1f  p99=%9.1f us  corr p99=%9.1f us  depth=%llu\n",
                  arrival_name(arr), R.offered, R.m.throughput_rps,
                  100.0 * static_cast<double>(R.m.dropped) / std::max<double>(1, static_cast<double>(R.m.submitted)),
                  R.m.total.percentile(0.5) / 1e3, R.m.total.percentile(0.99) / 1e3,
                  R.m.corrected.percentile(0.99) / 1e3, static_cast<unsigned long long>(R.m.max_queue_depth));
    }
  }

  // Knee: the highest offered rate at which p99 is still below 2x the p99 of
  // the lightest load AND nothing was dropped.  Stated as a rule, not an eyeball.
  std::map<std::string, double> knee, knee_tput;
  for (const Arrival arr : arrivals) {
    double base = 0, best = 0, best_t = 0;
    for (const Row& r : rows) {
      if (r.arrival != arr) continue;
      const double p99 = static_cast<double>(r.m.total.percentile(0.99));
      if (base == 0) base = p99;
      if (p99 <= 2.0 * base && r.m.dropped == 0) { best = r.offered; best_t = r.m.throughput_rps; }
    }
    knee[arrival_name(arr)] = best;
    knee_tput[arrival_name(arr)] = best_t;
  }
  const double top_rate = *std::max_element(rates.begin(), rates.end());
  for (const auto& k : knee) {
    const bool unfound = k.second >= top_rate;
    std::printf("knee[%s]: offered <= %.0f rps (achieved %.1f rps)%s\n", k.first.c_str(), k.second,
                knee_tput[k.first], unfound ? "  -- EQUALS THE TOP OF THE SWEEP: knee not located, raise --rates" : "");
  }

  auto f = open_out(a.str("json", "results/stage3/loadcurve.json"));
  Json j(f);
  j.obj().kv("stage", 3).kv("subcommand", "loadcurve");
  write_system(j, collect_system_info());
  j.key("config").obj().kv("threads", threads).kv("seconds_per_point", seconds).kv("queue_capacity", cap)
      .kv("workload", p.name).kv("products_per_request", work).kv("slo_ms", slo_ms)
      .kv("knee_rule", "highest offered rate with zero drops and p99 <= 2x the p99 at the lightest load").close_obj();
  const double top_rate2 = *std::max_element(rates.begin(), rates.end());
  j.key("knee").obj();
  for (const auto& k : knee)
    j.key(k.first).obj().kv("offered_rps", k.second).kv("achieved_rps", knee_tput[k.first])
        .kv("located", k.second < top_rate2)
        .kv("note", k.second < top_rate2 ? "knee found inside the swept range"
                                         : "knee equals the highest rate swept: not located, raise --rates")
        .close_obj();
  j.close_obj();
  j.key("points").arr();
  for (const Row& r : rows) {
    j.obj().kv("arrival", arrival_name(r.arrival)).kv("offered_rps", r.offered);
    j.kv("submitted", r.m.submitted).kv("completed", r.m.completed).kv("dropped", r.m.dropped);
    j.kv("achieved_rps", r.m.throughput_rps).kv("gflops", r.m.gflops);
    j.kv("max_queue_depth", r.m.max_queue_depth).kv("ns_at_capacity", r.m.ns_at_capacity);
    j.kv("slo_breach_rate", r.m.by_priority[1].breach_rate());
    write_hist(j, "queue_wait", r.m.queue);
    write_hist(j, "service_time", r.m.service);
    write_hist(j, "total_latency", r.m.total);
    write_hist(j, "corrected_latency", r.m.corrected);
    j.close_obj();
  }
  j.close_arr().close_obj();
  f << "\n";

  auto c = open_out(a.str("csv", "results/stage3/loadcurve.csv"));
  c << "arrival,offered_rps,achieved_rps,submitted,completed,dropped,drop_pct,queue_p50_us,queue_p99_us,"
       "service_p50_us,service_p99_us,total_p50_us,total_p99_us,corrected_p99_us,max_queue_depth,ns_at_capacity\n";
  for (const Row& r : rows)
    c << arrival_name(r.arrival) << ',' << r.offered << ',' << Json::num(r.m.throughput_rps) << ',' << r.m.submitted
      << ',' << r.m.completed << ',' << r.m.dropped << ','
      << Json::num(100.0 * static_cast<double>(r.m.dropped) / std::max<double>(1, static_cast<double>(r.m.submitted)))
      << ',' << r.m.queue.percentile(0.5) / 1e3 << ',' << r.m.queue.percentile(0.99) / 1e3 << ','
      << r.m.service.percentile(0.5) / 1e3 << ',' << r.m.service.percentile(0.99) / 1e3 << ','
      << r.m.total.percentile(0.5) / 1e3 << ',' << r.m.total.percentile(0.99) / 1e3 << ','
      << r.m.corrected.percentile(0.99) / 1e3 << ',' << r.m.max_queue_depth << ',' << r.m.ns_at_capacity << '\n';
  return 0;
}

// =========================================================================
// Stage 4: accumulator crossover
// =========================================================================
int cmd_accumulators(const Args& a) {
  const int trials = a.integer("trials", 30);
  const int warmup = a.integer("warmup", 3);
  const index_t n = static_cast<index_t>(a.num("n", 4000));
  const bool powerlaw = a.flag("powerlaw");
  std::vector<double> densities;
  {
    std::string s = a.str("per_row", "1,2,4,8,16,32,64");
    for (std::size_t i = 0, j2; i < s.size(); i = j2 + 1) {
      j2 = std::min(s.find(',', i), s.size());
      densities.push_back(std::atof(s.substr(i, j2 - i).c_str()));
    }
  }
  struct Row {
    double per_row;
    std::string acc;
    offset_t nnz_a, nnz_c, products;
    Stat t;
    double gflops;
  };
  std::vector<Row> rows;
  const CsrMatrix* ref_check = nullptr;
  (void)ref_check;

  for (const double d : densities) {
    std::mt19937_64 rng(777);
    const CsrMatrix A = synth(rng, n, d, powerlaw), B = synth(rng, n, d, powerlaw);
    const offset_t prod = count_products(A, B);
    CsrMatrix expect;
    for (const Accumulator acc : {Accumulator::kDense, Accumulator::kHash, Accumulator::kSortedList}) {
      KernelConfig cfg;
      cfg.acc = acc;
      Workspace ws;
      CsrMatrix C;
      const std::vector<double> ns = time_it(warmup, trials, [&] { C = multiply(A, B, ws, cfg); });
      // Same input, three accumulators: if they disagree, the timings are void.
      if (acc == Accumulator::kDense) expect = C;
      else if (!(C == expect)) { std::cerr << "FATAL: " << accumulator_name(acc) << " disagrees with dense\n"; return 1; }
      const Stat s = stat_of(ns);
      rows.push_back({d, accumulator_name(acc), A.nnz(), C.nnz(), prod, s, 2.0 * static_cast<double>(prod) / s.median});
      std::printf("per_row=%5.0f %-12s median %10.2f ms  [%.2f, %.2f]  %6.3f GFLOP/s  nnzC=%lld\n", d,
                  accumulator_name(acc), s.median / 1e6, s.lo / 1e6, s.hi / 1e6, rows.back().gflops,
                  static_cast<long long>(C.nnz()));
    }
  }
  // Crossover: the first density at which a non-dense accumulator wins.
  std::map<std::string, double> crossover;
  for (const std::string& who : {std::string("hash"), std::string("sorted_list")}) {
    double cx = -1;
    for (std::size_t i = 0; i + 2 < rows.size(); i += 3) {
      const Row& dense = rows[i];
      for (std::size_t k = i; k < i + 3; ++k)
        if (rows[k].acc == who && rows[k].t.median < dense.t.median && cx < 0) cx = dense.per_row;
    }
    crossover[who] = cx;
  }
  for (const auto& c : crossover)
    std::printf("crossover[%s]: %s\n", c.first.c_str(),
                c.second < 0 ? "never beats dense in this sweep" : ("first wins at per_row=" + Json::num(c.second)).c_str());

  auto f = open_out(a.str("json", "results/stage4/accumulators.json"));
  Json j(f);
  j.obj().kv("stage", 4).kv("subcommand", "accumulators");
  write_system(j, collect_system_info());
  j.key("config").obj().kv("n", n).kv("powerlaw", powerlaw).kv("trials", trials).kv("warmup", warmup)
      .kv("note", "all three accumulators are checked against each other on every point before timing is reported").close_obj();
  j.key("crossover_per_row").obj();
  for (const auto& c : crossover) j.kv(c.first, c.second);
  j.close_obj();
  j.key("points").arr();
  for (const Row& r : rows) {
    j.obj().kv("per_row", r.per_row).kv("accumulator", r.acc).kv("nnz_a", r.nnz_a).kv("nnz_c", r.nnz_c)
        .kv("products", r.products).kv("gflops", r.gflops);
    write_stat(j, "time", r.t);
    j.close_obj();
  }
  j.close_arr().close_obj();
  f << "\n";
  auto c = open_out(a.str("csv", "results/stage4/accumulators.csv"));
  c << "per_row,accumulator,nnz_a,nnz_c,products,median_ms,ci95_lo_ms,ci95_hi_ms,gflops\n";
  for (const Row& r : rows)
    c << r.per_row << ',' << r.acc << ',' << r.nnz_a << ',' << r.nnz_c << ',' << r.products << ','
      << Json::num(r.t.median / 1e6) << ',' << Json::num(r.t.lo / 1e6) << ',' << Json::num(r.t.hi / 1e6) << ','
      << Json::num(r.gflops) << '\n';
  return 0;
}

// =========================================================================
// Stage 5: blocking sweep
// =========================================================================
int cmd_blocking(const Args& a) {
  const int trials = a.integer("trials", 30);
  const int warmup = a.integer("warmup", 3);
  Pair p = load_pair(a.positional.at(0));
  std::vector<index_t> widths;
  {
    std::string s = a.str("widths", "0,64,256,1024,4096,16384");
    for (std::size_t i = 0, j2; i < s.size(); i = j2 + 1) {
      j2 = std::min(s.find(',', i), s.size());
      widths.push_back(static_cast<index_t>(std::atol(s.substr(i, j2 - i).c_str())));
    }
  }
  Accumulator acc = Accumulator::kDense;
  if (a.kv.count("acc") && !parse_accumulator(a.str("acc"), &acc)) { std::cerr << "bad --acc\n"; return 2; }

  const offset_t prod = count_products(p.A, p.B);
  struct Row { index_t w; Stat t; double gflops; std::size_t acc_bytes; };
  std::vector<Row> rows;
  CsrMatrix expect;
  for (const index_t w : widths) {
    KernelConfig cfg;
    cfg.acc = acc;
    cfg.block_cols = w;
    Workspace ws;
    CsrMatrix C;
    const std::vector<double> ns = time_it(warmup, trials, [&] { C = multiply(p.A, p.B, ws, cfg); });
    if (expect.rows == 0) expect = C;
    else if (!(C == expect)) { std::cerr << "FATAL: block width " << w << " changed the result\n"; return 1; }
    const Stat s = stat_of(ns);
    const std::size_t width = w > 0 ? static_cast<std::size_t>(std::min(w, p.B.cols)) : static_cast<std::size_t>(p.B.cols);
    rows.push_back({w, s, 2.0 * static_cast<double>(prod) / s.median, width * 9});
    std::printf("width=%-7d accumulator working set %7.1f KiB  median %9.2f ms [%.2f, %.2f]  %6.3f GFLOP/s\n",
                w, static_cast<double>(rows.back().acc_bytes) / 1024.0, s.median / 1e6, s.lo / 1e6, s.hi / 1e6,
                rows.back().gflops);
  }
  // A width >= B.cols collapses to a SINGLE panel, so it computes the same
  // products as unblocked - but it still runs the blocked code path, which resets
  // one cursor per A-nonzero on every output row.  The gap between width 0 and a
  // single-panel width is therefore the fixed OVERHEAD of the blocking machinery,
  // not noise, and blocking only pays when the locality it buys exceeds it.
  const Row* best = nullptr;
  double single_panel_ms = rows[0].t.median;  // best single-panel time, if any width collapses
  for (const Row& r : rows) {
    const bool effectively_unblocked = r.w == 0 || r.w >= p.B.cols;
    if (effectively_unblocked) {
      if (r.w > 0) single_panel_ms = std::min(single_panel_ms, r.t.median);
    } else if (!best || r.t.median < best->t.median) {
      best = &r;
    }
  }
  const double unblocked = rows[0].t.median;
  const double overhead_pct = 100.0 * (single_panel_ms - unblocked) / unblocked;
  const double gain_pct = best ? 100.0 * (unblocked - best->t.median) / unblocked : 0.0;
  // Significant only if the confidence intervals do not overlap: a median that
  // beats another by less than the spread of either is not a result.
  const bool significant = best && best->t.hi < rows[0].t.lo;
  std::printf("unblocked %.2f ms; single-panel (same products, blocked code path) %.2f ms = %+.1f%% fixed overhead\n",
              unblocked / 1e6, single_panel_ms / 1e6, overhead_pct);
  if (best)
    std::printf("best genuinely-blocked width: %d (%.2f ms, %+.1f%% vs unblocked) -> %s\n", best->w,
                best->t.median / 1e6, gain_pct,
                significant ? "SIGNIFICANT (95%% CIs disjoint)" : "NOT significant (95%% CIs overlap)");

  auto f = open_out(a.str("json", "results/stage5/blocking.json"));
  Json j(f);
  j.obj().kv("stage", 5).kv("subcommand", "blocking");
  write_system(j, collect_system_info());
  j.key("config").obj().kv("workload", p.name).kv("accumulator", accumulator_name(acc)).kv("trials", trials)
      .kv("b_cols", p.B.cols).kv("products", prod)
      .kv("note", "0 = unblocked; the result is compared against the unblocked product at every width").close_obj();
  j.kv("unblocked_ms", unblocked / 1e6);
  j.kv("blocking_path_overhead_pct", overhead_pct);
  j.kv("blocking_path_overhead_definition",
       "single-panel width (>= B.cols) vs width 0: same products, but the blocked code path resets one cursor per "
       "A-nonzero per output row; this fixed cost is what any locality gain must first repay");
  j.kv("significance_rule", "95% bootstrap CIs of the two medians must be disjoint");
  j.kv("best_blocked_width", best ? best->w : 0);
  j.kv("best_gain_vs_unblocked_pct", gain_pct);
  j.kv("gain_is_significant", significant);
  j.key("points").arr();
  for (const Row& r : rows) {
    j.obj().kv("block_cols", r.w).kv("accumulator_bytes", r.acc_bytes).kv("gflops", r.gflops)
        .kv("effectively_unblocked", r.w == 0 || r.w >= p.B.cols);
    write_stat(j, "time", r.t);
    j.close_obj();
  }
  j.close_arr().close_obj();
  f << "\n";
  auto c = open_out(a.str("csv", "results/stage5/blocking.csv"));
  c << "block_cols,accumulator_bytes,median_ms,ci95_lo_ms,ci95_hi_ms,gflops\n";
  for (const Row& r : rows)
    c << r.w << ',' << r.acc_bytes << ',' << Json::num(r.t.median / 1e6) << ',' << Json::num(r.t.lo / 1e6) << ','
      << Json::num(r.t.hi / 1e6) << ',' << Json::num(r.gflops) << '\n';
  return 0;
}

// =========================================================================
// Stage 6a: thread scaling x row policy
// =========================================================================
int cmd_scaling(const Args& a) {
  const int trials = a.integer("trials", 30);
  const int warmup = a.integer("warmup", 2);
  Pair p = load_pair(a.positional.at(0));
  std::vector<int> threads;
  {
    std::string s = a.str("threads", "1,2,4,8,16");
    for (std::size_t i = 0, j2; i < s.size(); i = j2 + 1) {
      j2 = std::min(s.find(',', i), s.size());
      threads.push_back(std::atoi(s.substr(i, j2 - i).c_str()));
    }
  }
  const unsigned cores = collect_system_info().logical_cpus;
  const offset_t prod = count_products(p.A, p.B);
  const CsrMatrix ref = multiply_gustavson(p.A, p.B);

  struct Row { int t; std::string policy; Stat s; double imbalance; std::uint64_t steals, assemble_ns; bool oversubscribed; };
  std::vector<Row> rows;
  std::map<std::string, double> base;
  for (const RowPolicy pol : {RowPolicy::kStaticBlock, RowPolicy::kDynamicChunk, RowPolicy::kHeavyFirst, RowPolicy::kWorkStealing}) {
    for (const int T : threads) {
      KernelConfig cfg;
      ParallelStats ps;
      CsrMatrix C;
      const std::vector<double> ns = time_it(warmup, trials, [&] { C = multiply_parallel(p.A, p.B, T, pol, cfg, &ps); });
      if (!(C == ref)) { std::cerr << "FATAL: " << row_policy_name(pol) << " T=" << T << " wrong result\n"; return 1; }
      const Stat s = stat_of(ns);
      const std::string name = row_policy_name(pol);
      if (T == threads.front()) base[name] = s.median;
      rows.push_back({T, name, s, ps.imbalance(), ps.steals, ps.assemble_ns, static_cast<unsigned>(T) > cores});
      std::printf("%-14s T=%-3d median %9.2f ms  speedup %5.2fx  efficiency %5.1f%%  imbalance %4.2f  steals %6llu%s\n",
                  name.c_str(), T, s.median / 1e6, base[name] / s.median, 100.0 * base[name] / s.median / T,
                  ps.imbalance(), static_cast<unsigned long long>(ps.steals),
                  rows.back().oversubscribed ? "   [OVERSUBSCRIBED]" : "");
    }
  }

  auto f = open_out(a.str("json", "results/stage6/scaling.json"));
  Json j(f);
  j.obj().kv("stage", 6).kv("subcommand", "scaling");
  write_system(j, collect_system_info());
  j.key("config").obj().kv("workload", p.name).kv("products", prod).kv("trials", trials).kv("logical_cpus", cores)
      .kv("note", "speedup is relative to this policy at the smallest thread count; points above logical_cpus are oversubscribed and are reported, not hidden")
      .close_obj();
  j.key("points").arr();
  for (const Row& r : rows) {
    const double sp = base[r.policy] / r.s.median;
    j.obj().kv("policy", r.policy).kv("threads", r.t).kv("speedup", sp).kv("parallel_efficiency_pct", 100.0 * sp / r.t)
        .kv("imbalance", r.imbalance).kv("steals", r.steals).kv("assemble_ns", r.assemble_ns)
        .kv("oversubscribed", r.oversubscribed).kv("gflops", 2.0 * static_cast<double>(prod) / r.s.median);
    write_stat(j, "time", r.s);
    j.close_obj();
  }
  j.close_arr().close_obj();
  f << "\n";
  auto c = open_out(a.str("csv", "results/stage6/scaling.csv"));
  c << "policy,threads,median_ms,ci95_lo_ms,ci95_hi_ms,speedup,efficiency_pct,imbalance,steals,assemble_ms,oversubscribed,gflops\n";
  for (const Row& r : rows) {
    const double sp = base[r.policy] / r.s.median;
    c << r.policy << ',' << r.t << ',' << Json::num(r.s.median / 1e6) << ',' << Json::num(r.s.lo / 1e6) << ','
      << Json::num(r.s.hi / 1e6) << ',' << Json::num(sp) << ',' << Json::num(100.0 * sp / r.t) << ','
      << Json::num(r.imbalance) << ',' << r.steals << ',' << Json::num(static_cast<double>(r.assemble_ns) / 1e6) << ','
      << (r.oversubscribed ? 1 : 0) << ',' << Json::num(2.0 * static_cast<double>(prod) / r.s.median) << '\n';
  }
  return 0;
}

// =========================================================================
// Stage 6b: queue policies under mixed-priority load
// =========================================================================
int cmd_policies(const Args& a) {
  const int threads = a.integer("threads", 2);
  const double rate = a.num("rate", 0);  // 0 = pick ~the knee automatically
  const double seconds = a.num("seconds", 2.0);
  const std::size_t cap = static_cast<std::size_t>(a.num("queue", 512));
  const double slo_ms = a.num("slo_ms", 500.0);

  // Two workloads of very different cost: SJF only has something to do when the
  // queue holds a mix of short and long jobs.
  Pair big = load_pair(a.positional.at(0));
  Pair small = load_pair(a.positional.at(1));
  const offset_t wbig = count_products(big.A, big.B), wsmall = count_products(small.A, small.B);

  struct Row { std::string policy; PipelineMetrics m; };
  std::vector<Row> rows;
  struct Cfg { std::string name; QueuePolicy q; bool steal; };
  const std::vector<Cfg> cfgs = {{"fcfs", QueuePolicy::kFcfs, false},
                                 {"sjf", QueuePolicy::kSjf, false},
                                 {"priority", QueuePolicy::kPriority, false},
                                 {"work_stealing", QueuePolicy::kFcfs, true}};

  double use_rate = rate;
  if (use_rate <= 0) {
    // Measure one big request's service time and offer ~85% of the pool's
    // capacity for the mix, rather than guessing a number.
    Workspace ws;
    KernelConfig kc;
    const std::vector<double> ns = time_it(1, 5, [&] { (void)multiply(big.A, big.B, ws, kc); });
    const double big_s = median(ns) / 1e9;
    const std::vector<double> ns2 = time_it(1, 5, [&] { (void)multiply(small.A, small.B, ws, kc); });
    const double small_s = median(ns2) / 1e9;
    const double mean_s = 0.2 * big_s + 0.8 * small_s;  // the mix below
    use_rate = 0.85 * threads / mean_s;
    std::printf("auto rate: big=%.3f ms small=%.3f ms mix mean=%.3f ms -> offering %.0f rps (85%% of %d-worker capacity)\n",
                big_s * 1e3, small_s * 1e3, mean_s * 1e3, use_rate, threads);
  }

  for (const Cfg& cf : cfgs) {
    PipelineConfig cfg;
    cfg.threads = threads;
    cfg.queue_capacity = cap;
    cfg.queue_policy = cf.q;
    cfg.work_stealing = cf.steal;
    cfg.pin_threads = a.flag("pin");
    Pipeline pipe(cfg);
    pipe.start();
    LoadSpec spec;
    spec.arrival = Arrival::kPoisson;
    spec.rate_rps = use_rate;
    spec.duration_s = seconds;
    spec.seed = 4242;
    const std::vector<double> sched = arrival_offsets(spec);
    std::mt19937_64 rng(31337);  // same mix for every policy
    const auto t0 = Clock::now();
    std::uint64_t id = 0;
    for (const double off : sched) {
      const auto due = t0 + std::chrono::nanoseconds(static_cast<std::int64_t>(off * 1e9));
      if (due - Clock::now() > std::chrono::microseconds(200)) std::this_thread::sleep_until(due);
      else while (Clock::now() < due) {}
      const bool is_big = (rng() % 100) < 20;  // 20% long jobs, 80% short
      Request r;
      r.id = id++;
      r.A = is_big ? &big.A : &small.A;
      r.B = is_big ? &big.B : &small.B;
      r.est_work = is_big ? wbig : wsmall;
      // High priority is the minority class, as in a real tiered service.
      r.priority = (rng() % 100) < 20 ? Priority::kHigh : Priority::kNormal;
      r.intended_send = due;
      r.slo_ms = slo_ms;
      pipe.submit(r);
    }
    rows.push_back({cf.name, pipe.stop_and_join()});
    const PipelineMetrics& m = rows.back().m;
    std::printf("%-14s rps=%8.1f  p50=%8.1f  p99=%9.1f us  drops=%-5llu  SLO breach: high %5.1f%%  normal %5.1f%%\n",
                cf.name.c_str(), m.throughput_rps, m.total.percentile(0.5) / 1e3, m.total.percentile(0.99) / 1e3,
                static_cast<unsigned long long>(m.dropped), 100.0 * m.by_priority[0].breach_rate(),
                100.0 * m.by_priority[1].breach_rate());
  }

  auto f = open_out(a.str("json", "results/stage6/policies.json"));
  Json j(f);
  j.obj().kv("stage", 6).kv("subcommand", "policies");
  write_system(j, collect_system_info());
  j.key("config").obj().kv("threads", threads).kv("offered_rps", use_rate).kv("seconds", seconds)
      .kv("queue_capacity", cap).kv("slo_ms", slo_ms).kv("arrival", "poisson")
      .kv("mix", "20% long jobs / 80% short; 20% high priority / 80% normal; identical seed for every policy")
      .kv("long_workload", big.name).kv("short_workload", small.name).close_obj();
  j.key("runs").arr();
  for (const Row& r : rows) {
    j.obj().kv("policy", r.policy).kv("submitted", r.m.submitted).kv("completed", r.m.completed)
        .kv("dropped", r.m.dropped).kv("throughput_rps", r.m.throughput_rps).kv("gflops", r.m.gflops)
        .kv("max_queue_depth", r.m.max_queue_depth).kv("worker_imbalance", r.m.worker_imbalance())
        .kv("checksum", r.m.checksum);
    j.key("slo_by_priority").arr();
    for (int c = 0; c < kPriorityCount; ++c)
      j.obj().kv("priority", priority_name(static_cast<Priority>(c)))
          .kv("completed", r.m.by_priority[static_cast<std::size_t>(c)].completed)
          .kv("breached", r.m.by_priority[static_cast<std::size_t>(c)].slo_breached)
          .kv("breach_rate", r.m.by_priority[static_cast<std::size_t>(c)].breach_rate())
          .close_obj();
    j.close_arr();
    write_hist(j, "queue_wait", r.m.queue);
    write_hist(j, "service_time", r.m.service);
    write_hist(j, "total_latency", r.m.total);
    write_hist(j, "corrected_latency", r.m.corrected);
    j.close_obj();
  }
  j.close_arr().close_obj();
  f << "\n";
  auto c = open_out(a.str("csv", "results/stage6/policies.csv"));
  c << "policy,throughput_rps,completed,dropped,queue_p99_us,service_p99_us,total_p50_us,total_p99_us,"
       "corrected_p99_us,breach_high_pct,breach_normal_pct,max_queue_depth\n";
  for (const Row& r : rows)
    c << r.policy << ',' << Json::num(r.m.throughput_rps) << ',' << r.m.completed << ',' << r.m.dropped << ','
      << r.m.queue.percentile(0.99) / 1e3 << ',' << r.m.service.percentile(0.99) / 1e3 << ','
      << r.m.total.percentile(0.5) / 1e3 << ',' << r.m.total.percentile(0.99) / 1e3 << ','
      << r.m.corrected.percentile(0.99) / 1e3 << ',' << Json::num(100.0 * r.m.by_priority[0].breach_rate()) << ','
      << Json::num(100.0 * r.m.by_priority[1].breach_rate()) << ',' << r.m.max_queue_depth << '\n';
  return 0;
}

// =========================================================================
// Stage 7: memory work
// =========================================================================
int cmd_memory(const Args& a) {
  const int trials = a.integer("trials", 30);
  const int warmup = a.integer("warmup", 3);
  Pair p = load_pair(a.positional.at(0));
  const offset_t prod = count_products(p.A, p.B);
  const CsrMatrix ref = multiply_gustavson(p.A, p.B);

  struct Row { bool arena, prefetch; Stat t; double gflops, allocs_per_req, bytes_per_flop; std::size_t ws_bytes; std::uint64_t rss; };
  std::vector<Row> rows;
  for (const bool arena : {false, true}) {
    for (const bool prefetch : {false, true}) {
      KernelConfig cfg;
      cfg.arena = arena;
      cfg.prefetch = prefetch;
      Workspace ws;
      CsrMatrix C;
      const std::vector<double> ns = time_it(warmup, trials, [&] { C = multiply(p.A, p.B, ws, cfg); });
      if (!(C == ref)) { std::cerr << "FATAL: arena/prefetch changed the result\n"; return 1; }
      // Count allocations over a few steady-state calls only.
      alloc_count::reset();
      alloc_count::on.store(true);
      constexpr int kCount = 5;
      for (int i = 0; i < kCount; ++i) C = multiply(p.A, p.B, ws, cfg);
      alloc_count::on.store(false);
      const double apr = static_cast<double>(alloc_count::allocs.load()) / kCount;
      const Stat s = stat_of(ns);
      const double bytes = static_cast<double>(p.A.model_bytes() + p.B.model_bytes() + C.model_bytes());
      rows.push_back({arena, prefetch, s, 2.0 * static_cast<double>(prod) / s.median, apr,
                      bytes / (2.0 * static_cast<double>(prod)), ws.bytes(), peak_rss_bytes()});
      std::printf("arena=%d prefetch=%d  median %9.2f ms [%.2f, %.2f]  %6.3f GFLOP/s  allocs/req %7.1f  ws %6.1f KiB\n",
                  arena, prefetch, s.median / 1e6, s.lo / 1e6, s.hi / 1e6, rows.back().gflops, apr,
                  static_cast<double>(ws.bytes()) / 1024.0);
    }
  }
  const Row& base = rows[0];
  const Row* best = &rows[0];
  for (const Row& r : rows) if (r.t.median < best->t.median) best = &r;
  std::printf("baseline (no arena, no prefetch): %.2f ms; best: arena=%d prefetch=%d %.2f ms (%+.1f%%)\n",
              base.t.median / 1e6, best->arena, best->prefetch, best->t.median / 1e6,
              100.0 * (base.t.median - best->t.median) / base.t.median);

  auto f = open_out(a.str("json", "results/stage7/memory.json"));
  Json j(f);
  j.obj().kv("stage", 7).kv("subcommand", "memory");
  write_system(j, collect_system_info());
  j.key("config").obj().kv("workload", p.name).kv("trials", trials).kv("products", prod)
      .kv("alignment", "accumulator buffers are 64-byte aligned in every configuration")
      .kv("note", "allocations are counted by replacing global operator new; bytes_per_flop uses compulsory traffic").close_obj();
  j.kv("baseline_ms", base.t.median / 1e6).kv("best_gain_pct", 100.0 * (base.t.median - best->t.median) / base.t.median);
  j.key("points").arr();
  for (const Row& r : rows) {
    j.obj().kv("arena", r.arena).kv("prefetch", r.prefetch).kv("gflops", r.gflops)
        .kv("allocations_per_request", r.allocs_per_req).kv("compulsory_bytes_per_flop", r.bytes_per_flop)
        .kv("workspace_bytes", r.ws_bytes).kv("peak_rss_bytes", r.rss);
    write_stat(j, "time", r.t);
    j.close_obj();
  }
  j.close_arr().close_obj();
  f << "\n";
  auto c = open_out(a.str("csv", "results/stage7/memory.csv"));
  c << "arena,prefetch,median_ms,ci95_lo_ms,ci95_hi_ms,gflops,allocations_per_request,bytes_per_flop,workspace_bytes,peak_rss_bytes\n";
  for (const Row& r : rows)
    c << (r.arena ? 1 : 0) << ',' << (r.prefetch ? 1 : 0) << ',' << Json::num(r.t.median / 1e6) << ','
      << Json::num(r.t.lo / 1e6) << ',' << Json::num(r.t.hi / 1e6) << ',' << Json::num(r.gflops) << ','
      << Json::num(r.allocs_per_req) << ',' << Json::num(r.bytes_per_flop) << ',' << r.ws_bytes << ',' << r.rss << '\n';
  return 0;
}

const char* kUsage =
    "spgemm_bench <subcommand> [options] [NAME=A.mtx[,B.mtx] ...]\n"
    "  pipeline      --threads --requests --rate --queue --slo_ms --pin\n"
    "  loadcurve     --threads --seconds --rates 25,50,.. --arrival --queue --pin\n"
    "  accumulators  --n --per_row 1,2,4,.. --powerlaw --trials\n"
    "  blocking      --widths 0,64,256,.. --acc dense|hash|sorted_list --trials\n"
    "  scaling       --threads 1,2,4,8,16 --trials\n"
    "  policies      --threads --rate --seconds --slo_ms   BIG=.. SMALL=..\n"
    "  memory        --trials\n"
    "Common: --json PATH --csv PATH\n";

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) { std::cerr << kUsage; return 2; }
  const std::string cmd = argv[1];
  const Args a = parse_args(argc, argv, 2);
  try {
    if (cmd == "pipeline") return cmd_pipeline(a);
    if (cmd == "loadcurve") return cmd_loadcurve(a);
    if (cmd == "accumulators") return cmd_accumulators(a);
    if (cmd == "blocking") return cmd_blocking(a);
    if (cmd == "scaling") return cmd_scaling(a);
    if (cmd == "policies") return cmd_policies(a);
    if (cmd == "memory") return cmd_memory(a);
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
  std::cerr << kUsage;
  return 2;
}
