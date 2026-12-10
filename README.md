# spgemm-service

A C++17 sparse matrix–matrix multiplication service, executed under load through a request
pipeline, with every stage measured rather than asserted.

```
load generator -> bounded queue -> scheduler -> worker pool -> SpGEMM kernel
                                                                   |
                                              lock-free metrics collector
```

**The point of the project:** it is the *measured* counterpart to a simulator I wrote earlier
(SpGEMM Studio, an event-driven model of 16 processing elements over a serialized DRAM service).
The simulator reports modeled cycles. This one reports what the hardware actually did. Where they
disagree, the delta is reported as a finding rather than quietly dropped — see
[§9 of the results](docs/RESULTS.md#9-measured-vs-simulated).

---

## What this demonstrates

| | |
|---|---|
| **Concurrency** | lock-free work-stealing deque on a packed single-word CAS, lock-free histogram, bounded queue, worker pool |
| **Correctness** | 52 GoogleTest cases; every multiply diffed against `scipy.sparse`, integer cases bit-identically |
| **Measurement** | bootstrap CIs, p50/p95/p99/p99.9, warm-up discarded, timer overhead measured, git SHA and machine specs in every result |
| **Judgement** | the harness says `SIGNIFICANT` and I show below why that was not good enough |
| **CI** | correctness gate on gcc, clang and macOS clang; scipy references regenerated and diffed so they cannot drift |

---

## Two results I would want to be asked about

### 1. A race the obvious implementation has, found by measuring for it

The natural work-stealing deque uses two atomics, one for each end. Under contention it hands the
same item to the owner and a thief. Measured: **108 duplicate claims over 200,000 rounds, first
failure at round 2,026.** Packing `(cursor, end)` into one 64-bit word behind a single
`compare_exchange_weak` is clean across all 200,000.

A test that ran a few hundred rounds would have passed.

### 2. A benchmark that was wrong in an instructive way

First version of the false-sharing benchmark used a plain `volatile` store and measured **1.11×,
not significant** — the conclusion would have been "false sharing does not matter here."

But the real code (`Histogram::record`, `WorkerState`) uses `fetch_add`, and a relaxed `fetch_add`
is a locked read-modify-write that cannot be absorbed by the store buffer: every increment needs
the cache line exclusive. Matching the benchmark to the actual access pattern moved the result to:

| layout | struct size | median | 95% CI |
|---|---|---|---|
| packed, same line | 8 B | 1017.74 ms | [906.22, 1172.62] |
| padded, own line (`alignas(64)`) | 64 B | **128.30 ms** | [123.71, 136.63] |

**7.93×.** A re-run of the same experiment on the same container later gave 877.60 ms → 132.28 ms,
a 6.63× ratio ([`results/concurrency/false_sharing.json`](results/concurrency/false_sharing.json)).
Both are reported. The spread between two runs of an identical experiment is exactly the effect
described next, and it is why I do not quote a single run as a point estimate.

---

## The caveat that shapes every number here

Everything was measured on a **shared 2-core container**, not a quiet machine. I measured what that
costs. The same comparison, repeated as four independent runs:

| run | unblocked | blocked | gain |
|---|---|---|---|
| 1 | 5.73 ms | 5.88 ms | −2.50% |
| 2 | 5.93 ms | 5.92 ms | +0.04% |
| 3 | 5.87 ms | 5.42 ms | **+7.68%** |
| 4 | 5.62 ms | 5.69 ms | −1.23% |

A **10.2 percentage-point range with the sign flipping** — while each individual run's bootstrap
CIs were disjoint and the harness printed `SIGNIFICANT`. Within-run CIs capture trial-to-trial
variance; they do not capture what the container's neighbours were doing between runs.

**Consequence: no effect below roughly 10% is resolvable here.** Large effects (Eigen ratios, the
arena, thread scaling at 2) clear that bar. Small ones (cache blocking, heavy-first) do not, and
are marked inconclusive instead of being reported as wins. The fix is repeated independent runs,
not more trials inside one run — [§0](docs/RESULTS.md#0-read-this-before-quoting-any-percentage).

---

## Status — all eight stages measured

| Stage | Contents | Results |
|---|---|---|
| 1 | CSR, Gustavson kernel, scipy correctness gate, single-request baseline | [`results/stage1/`](results/stage1/) |
| 2 | Request pipeline: bounded queue, worker pool, lock-free histogram | [`results/stage2/`](results/stage2/) |
| 3 | Load generator (constant / Poisson / bursty), latency-vs-load curve, knee | [`results/stage3/`](results/stage3/) |
| 4 | Hash vs sorted-list accumulators, crossover by sparsity | [`results/stage4/`](results/stage4/) |
| 5 | Cache blocking over B rows — **inconclusive, and reported as such** | [`results/stage5/`](results/stage5/) |
| 6 | FCFS / SJF / priority / work-stealing, imbalance and steal counts | [`results/stage6/`](results/stage6/) |
| 7 | Arena allocation — gain real, **stated mechanism disproved by its own counters** | [`results/stage7/`](results/stage7/) |
| 8 | Eigen 3.4 baseline with verified output equality | [`results/stage8/`](results/stage8/) |

Headline measured result: **work-stealing beats a static row split by 9.6% at 2 threads**, imbalance
1.00 vs 1.25, CIs [3.17, 3.41] against [3.47, 3.58], disjoint — 88.7% parallel efficiency against
80.9%. This is the scheduling result the simulator did not predict at all.

Thread counts above 2 are oversubscribed on a 2-core box. They are flagged `oversubscribed: true`
in the JSON rather than dropped, and should not be quoted.

---

## The correctness gate

[`tests/test_scipy_reference.cpp`](tests/test_scipy_reference.cpp) multiplies every case in
`tests/data/manifest.csv` and compares against the product **scipy.sparse** computed. Integer cases
must match *exactly* — same `row_ptr`, same `col_idx`, bit-identical values — because every partial
sum is an integer below 2^53 and therefore order-independent. The real-valued case requires
identical structure and 1e-12 relative tolerance.

Coverage: uniform, power-law, rectangular, an exact-cancellation case (317 entries summing to zero
that must not be stored), and three real graphs (`karate`, `les_miserables`,
`davis_southern_women`), each as A·A.

CI regenerates the references with scipy and diffs them, so the committed files cannot drift from
what scipy actually produces.

---

## Build and run

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure      # the correctness gate
```

GoogleTest is fetched by CMake. Requires CMake ≥ 3.20 and a C++17 compiler.

```bash
# benchmark
./build/bench_stage1 --trials 1000 --warmup 20 --pin 0 \
    --json results/stage1/run.json --csv results/stage1/run.csv \
    uniform_20k=bench_data/uniform_20k_A.mtx,bench_data/uniform_20k_B.mtx

# the two concurrency experiments above
./build/bench_concurrency race          --json results/concurrency/race.json
./build/bench_concurrency false-sharing --json results/concurrency/false_sharing.json

python tools/make_testset.py            # regenerate scipy references
```

Warm-up is discarded, ≥ 30 trials enforced, and output carries the median with a 95% bootstrap CI,
p50/p95/p99/p99.9 (p99.9 flagged invalid below 1000 trials), machine specs, compiler, git SHA and
measured timer overhead.

---

## What is *not* measured

* **Cache miss rates.** `perf` is unavailable in this container, so the blocking and arena results
  rest on an unverified cache explanation. Named rather than papered over.
* **`effective_gbps`** counts compulsory traffic only (A and B read once, C written once at
  12 B/nonzero). Real traffic is higher: B rows are re-read.
* **Thread scaling above 2 cores.**

Full method, every caveat, and the measured-vs-simulated comparison:
[`docs/RESULTS.md`](docs/RESULTS.md) · [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) ·
[`docs/CONCURRENCY_EXPERIMENTS.md`](docs/CONCURRENCY_EXPERIMENTS.md) ·
[`docs/CPP_NOTES.md`](docs/CPP_NOTES.md)
