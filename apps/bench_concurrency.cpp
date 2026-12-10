// Two experiments that demonstrate, rather than assert, the two concurrency
// decisions in this codebase.
//
//   race          The work-stealing deque's single-word CAS vs the obvious
//                 two-atomic version.  Shows the two-atomic version handing the
//                 SAME item to an owner and a thief.
//   falsesharing  Per-worker counters on their own cache line vs packed
//                 adjacent.  Shows what the alignas(64) in WorkerState buys.
//
// Both print a verdict and write JSON.  Neither is a claim about SpGEMM; they
// isolate one mechanism each.
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "spgemm/json.hpp"
#include "spgemm/stats.hpp"
#include "spgemm/sysinfo.hpp"

using namespace spgemm;
using Clock = std::chrono::steady_clock;

namespace {

// ---------------------------------------------------------------------------
// Experiment 1: the stealing deque
// ---------------------------------------------------------------------------

// CORRECT: cursor and end live in one 64-bit word, advanced by one CAS, so the
// pair is indivisible.
class PackedDeque {
 public:
  void reset(int lo, int hi) noexcept { w_.store(pack(lo, hi), std::memory_order_relaxed); }
  bool take_front(int* out) noexcept {
    std::uint64_t w = w_.load(std::memory_order_acquire);
    for (;;) {
      const int c = cur(w), e = end(w);
      if (c >= e) return false;
      if (w_.compare_exchange_weak(w, pack(c + 1, e), std::memory_order_acq_rel, std::memory_order_acquire)) {
        *out = c;
        return true;
      }
    }
  }
  bool steal_back(int* out) noexcept {
    std::uint64_t w = w_.load(std::memory_order_acquire);
    for (;;) {
      const int c = cur(w), e = end(w);
      if (c >= e) return false;
      if (w_.compare_exchange_weak(w, pack(c, e - 1), std::memory_order_acq_rel, std::memory_order_acquire)) {
        *out = e - 1;
        return true;
      }
    }
  }

 private:
  static std::uint64_t pack(int c, int e) noexcept {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(c)) << 32) | static_cast<std::uint32_t>(e);
  }
  static int cur(std::uint64_t w) noexcept { return static_cast<int>(static_cast<std::uint32_t>(w >> 32)); }
  static int end(std::uint64_t w) noexcept { return static_cast<int>(static_cast<std::uint32_t>(w)); }
  alignas(64) std::atomic<std::uint64_t> w_{0};
};

// BROKEN ON PURPOSE: two separate atomics.  Each side checks the other's
// counter, then advances its own.  Both checks can pass on the LAST remaining
// item, and both sides then believe they own it.  This is the version a
// reasonable person writes first; it is here to be caught, not shipped.
class SplitDeque {
 public:
  void reset(int lo, int hi) noexcept {
    cur_.store(lo, std::memory_order_relaxed);
    end_.store(hi, std::memory_order_relaxed);
  }
  bool take_front(int* out) noexcept {
    int c = cur_.load(std::memory_order_relaxed);
    for (;;) {
      if (c >= end_.load(std::memory_order_acquire)) return false;   // check
      if (cur_.compare_exchange_weak(c, c + 1, std::memory_order_acq_rel, std::memory_order_relaxed)) {
        *out = c;                                                     // ...then advance
        return true;
      }
    }
  }
  bool steal_back(int* out) noexcept {
    int e = end_.load(std::memory_order_relaxed);
    for (;;) {
      if (e <= cur_.load(std::memory_order_acquire)) return false;
      if (end_.compare_exchange_weak(e, e - 1, std::memory_order_acq_rel, std::memory_order_relaxed)) {
        *out = e - 1;
        return true;
      }
    }
  }

 private:
  alignas(64) std::atomic<int> cur_{0};
  alignas(64) std::atomic<int> end_{0};
};

struct RaceResult {
  std::uint64_t rounds = 0, duplicates = 0, lost = 0, first_failure = 0;
};

// One round: fill a deque with `items`, let one owner and `thieves` thieves
// drain it, then count how many times each index was claimed.
template <class Deque>
RaceResult stress(int items, int thieves, std::uint64_t rounds) {
  RaceResult r;
  r.rounds = rounds;
  std::vector<std::atomic<int>> claims(static_cast<std::size_t>(items));
  for (std::uint64_t round = 0; round < rounds; ++round) {
    Deque d;
    d.reset(0, items);
    for (auto& c : claims) c.store(0, std::memory_order_relaxed);
    std::atomic<bool> go{false};
    std::vector<std::thread> ts;
    auto body = [&](bool owner) {
      while (!go.load(std::memory_order_acquire)) {}  // start together: maximize overlap
      int i = 0;
      while (owner ? d.take_front(&i) : d.steal_back(&i))
        claims[static_cast<std::size_t>(i)].fetch_add(1, std::memory_order_relaxed);
    };
    ts.emplace_back(body, true);
    for (int t = 0; t < thieves; ++t) ts.emplace_back(body, false);
    go.store(true, std::memory_order_release);
    for (auto& t : ts) t.join();

    bool bad = false;
    for (const auto& c : claims) {
      const int n = c.load(std::memory_order_relaxed);
      if (n > 1) { r.duplicates += static_cast<std::uint64_t>(n - 1); bad = true; }
      if (n == 0) { ++r.lost; bad = true; }
    }
    if (bad && !r.first_failure) r.first_failure = round + 1;
  }
  return r;
}

int cmd_race(int items, int thieves, std::uint64_t rounds, const std::string& json_path) {
  std::printf("stealing-deque stress: %d items, 1 owner + %d thieves, %llu rounds\n\n", items, thieves,
              static_cast<unsigned long long>(rounds));
  const RaceResult packed = stress<PackedDeque>(items, thieves, rounds);
  const RaceResult split = stress<SplitDeque>(items, thieves, rounds);

  auto show = [](const char* name, const RaceResult& r) {
    std::printf("  %-28s duplicates=%-8llu lost=%-8llu %s", name,
                static_cast<unsigned long long>(r.duplicates), static_cast<unsigned long long>(r.lost),
                (r.duplicates || r.lost) ? "FAILS" : "clean");
    if (r.first_failure) std::printf("  (first failure at round %llu)", static_cast<unsigned long long>(r.first_failure));
    std::printf("\n");
  };
  show("packed (cursor,end) 1x CAS", packed);
  show("split, two atomics", split);
  std::printf("\n");
  if (split.duplicates || split.lost)
    std::printf("The two-atomic version hands the same item to an owner and a thief: each side\n"
                "checks the other's counter, then advances its own, and both checks can pass on\n"
                "the last remaining item. In the SpGEMM kernel that is an output row computed\n"
                "twice and emitted twice.\n");
  else
    std::printf("The two-atomic version did not fail in this run. It is still wrong: the window is\n"
                "one instruction wide. Raise --rounds or --thieves, or run on more cores.\n");

  std::ofstream f(json_path);
  Json j(f);
  j.obj().kv("experiment", "work_stealing_deque_race");
  const SystemInfo s = collect_system_info();
  j.key("system").obj().kv("cpu_model", s.cpu_model).kv("logical_cpus", s.logical_cpus)
      .kv("compiler", s.compiler).kv("build_type", s.build_type).close_obj();
  j.key("config").obj().kv("items", items).kv("thieves", thieves).kv("rounds", rounds).close_obj();
  for (const auto& e : {std::make_pair("packed_single_word_cas", &packed), std::make_pair("split_two_atomics", &split)})
    j.key(e.first).obj().kv("duplicate_claims", e.second->duplicates).kv("lost_items", e.second->lost)
        .kv("first_failing_round", e.second->first_failure)
        .kv("correct", e.second->duplicates == 0 && e.second->lost == 0).close_obj();
  j.kv("conclusion", (split.duplicates || split.lost)
                         ? "two separate atomics duplicate work on the last item; one packed word does not"
                         : "no failure observed this run; the split version remains incorrect by construction");
  j.close_obj();
  f << "\n";
  return 0;
}

// ---------------------------------------------------------------------------
// Experiment 2: false sharing
// ---------------------------------------------------------------------------
// Mimics the pipeline's per-worker counters: each thread increments only its
// OWN counter, so there is no logical contention at all.  The only difference
// between the two layouts is whether those counters share a cache line.

// The counters are std::atomic and advanced with fetch_add(relaxed), exactly as
// Histogram::record and WorkerState do.  This matters: a plain volatile store is
// absorbed by the core's store buffer, so one core keeps the line for many
// iterations and false sharing looks mild.  An atomic read-modify-write is a
// locked operation - it cannot be batched, so every single increment needs the
// line in exclusive state and the cost is paid in full.
struct PackedCounter {
  std::atomic<std::uint64_t> v{0};
};
struct alignas(64) PaddedCounter {
  std::atomic<std::uint64_t> v{0};
  char pad[64 - sizeof(std::atomic<std::uint64_t>)]{};
};

template <class Counter>
double run_counters(int threads, std::uint64_t iters) {
  std::vector<Counter> c(static_cast<std::size_t>(threads));
  for (auto& x : c) x.v.store(0, std::memory_order_relaxed);
  std::atomic<bool> go{false};
  std::vector<std::thread> ts;
  for (int t = 0; t < threads; ++t)
    ts.emplace_back([&, t] {
      while (!go.load(std::memory_order_acquire)) {}
      std::atomic<std::uint64_t>& v = c[static_cast<std::size_t>(t)].v;
      for (std::uint64_t i = 0; i < iters; ++i) v.fetch_add(1, std::memory_order_relaxed);
    });
  const auto t0 = Clock::now();
  go.store(true, std::memory_order_release);
  for (auto& t : ts) t.join();
  return static_cast<double>(ns_since(t0));
}

int cmd_false_sharing(int threads, std::uint64_t iters, int trials, const std::string& json_path) {
  std::printf("false sharing: %d threads x %llu relaxed fetch_add, each to its OWN counter\n",
              threads, static_cast<unsigned long long>(iters));
  std::printf("sizeof(packed)=%zu  sizeof(padded)=%zu (one cache line)\n\n", sizeof(PackedCounter), sizeof(PaddedCounter));
  std::vector<double> packed, padded;
  for (int i = 0; i < 2; ++i) { run_counters<PackedCounter>(threads, iters); run_counters<PaddedCounter>(threads, iters); }
  for (int i = 0; i < trials; ++i) {
    packed.push_back(run_counters<PackedCounter>(threads, iters));
    padded.push_back(run_counters<PaddedCounter>(threads, iters));
  }
  const double pm = median(packed), dm = median(padded);
  const Interval pc = bootstrap_median_ci95(packed), dc = bootstrap_median_ci95(padded);
  const double ratio = pm / dm;
  std::printf("  packed (same cache line)  %9.2f ms  [%.2f, %.2f]\n", pm / 1e6, pc.lo / 1e6, pc.hi / 1e6);
  std::printf("  padded (own cache line)   %9.2f ms  [%.2f, %.2f]\n", dm / 1e6, dc.lo / 1e6, dc.hi / 1e6);
  std::printf("  padding is %.2fx faster%s\n\n", ratio, pc.lo > dc.hi ? "  (95% CIs disjoint)" : "  (CIs OVERLAP: not significant)");
  std::printf("No two threads touch the same counter, so every cycle of the difference is the\n"
              "cache-coherence protocol moving one line between cores. This is why WorkerState\n"
              "in the pipeline is alignas(64) and padded.\n");

  std::ofstream f(json_path);
  Json j(f);
  j.obj().kv("experiment", "false_sharing");
  const SystemInfo s = collect_system_info();
  j.key("system").obj().kv("cpu_model", s.cpu_model).kv("logical_cpus", s.logical_cpus)
      .kv("compiler", s.compiler).kv("build_type", s.build_type).close_obj();
  j.key("config").obj().kv("threads", threads).kv("increments_per_thread", iters).kv("trials", trials)
      .kv("packed_struct_bytes", sizeof(PackedCounter)).kv("padded_struct_bytes", sizeof(PaddedCounter)).close_obj();
  j.key("packed").obj().kv("median_ns", pm).kv("ci95_lo_ns", pc.lo).kv("ci95_hi_ns", pc.hi).close_obj();
  j.key("padded").obj().kv("median_ns", dm).kv("ci95_lo_ns", dc.lo).kv("ci95_hi_ns", dc.hi).close_obj();
  j.kv("padding_speedup", ratio).kv("significant", pc.lo > dc.hi);
  j.kv("note", "each thread fetch_adds only its own counter: the whole difference is cache-line ping-pong");
  j.kv("why_atomic", "a relaxed fetch_add is a locked RMW and cannot be absorbed by the store buffer, so every "
                     "increment needs the line exclusive; plain volatile stores batch and understate the effect");
  j.close_obj();
  f << "\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string usage =
      "bench_concurrency race         [--items N] [--thieves N] [--rounds N] [--json PATH]\n"
      "bench_concurrency falsesharing [--threads N] [--iters N] [--trials N] [--json PATH]\n";
  if (argc < 2) { std::cerr << usage; return 2; }
  const std::string cmd = argv[1];
  int items = 2, thieves = 1, threads = static_cast<int>(collect_system_info().logical_cpus), trials = 15;
  std::uint64_t rounds = 200000, iters = 20000000;
  std::string json_path;
  for (int i = 2; i < argc - 1; ++i) {
    const std::string a = argv[i];
    if (a == "--items") items = std::atoi(argv[++i]);
    else if (a == "--thieves") thieves = std::atoi(argv[++i]);
    else if (a == "--rounds") rounds = std::strtoull(argv[++i], nullptr, 10);
    else if (a == "--threads") threads = std::atoi(argv[++i]);
    else if (a == "--iters") iters = std::strtoull(argv[++i], nullptr, 10);
    else if (a == "--trials") trials = std::atoi(argv[++i]);
    else if (a == "--json") json_path = argv[++i];
  }
  if (threads < 2) threads = 2;
  if (cmd == "race") return cmd_race(items, thieves, rounds, json_path.empty() ? "results/concurrency/race.json" : json_path);
  if (cmd == "falsesharing")
    return cmd_false_sharing(threads, iters, trials, json_path.empty() ? "results/concurrency/false_sharing.json" : json_path);
  std::cerr << usage;
  return 2;
}
