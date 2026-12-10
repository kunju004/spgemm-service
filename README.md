# spgemm-service

A C++17 SpGEMM compute service: sparse matrix–matrix multiplication executed under
load through a request pipeline, with every stage instrumented.

It is the **measured** counterpart to two simulators:
[SpGEMM Studio](https://github.com/kunju004/spgemm-studio) (modeled cycles) and
[QoSense](https://github.com/kunju004/QoSense) (simulated LLM request scheduling).
Both report numbers that were never measured on hardware. Where this project's
measurements disagree with those models, the delta is reported as a finding.

```
load generator -> bounded queue -> scheduler -> worker pool -> SpGEMM kernel
                                                                    |
                                               lock-free metrics collector
```

## Status

| Stage | Contents | State |
|---|---|---|
| 1 | CSR, Gustavson kernel (dense accumulator), scipy correctness gate, single-request baseline | **done** |
| 2 | Request pipeline: bounded queue, worker pool, lock-free HdrHistogram | next |
| 3 | Load generator (constant / Poisson / bursty), latency-vs-load curve, knee | |
| 4 | Hash vs sorted-list accumulators, crossover by sparsity | |
| 5 | Cache blocking over B rows, miss rate vs block size, vs simulator prediction | |
| 6 | FCFS / SJF / priority / work-stealing, p99 and SLO violations per policy | |
| 7 | Arena allocation, prefetch, alignment — keep only what measurably helps | |
| 8 | One-command reproduction harness, Eigen baseline, model-error write-up | |

## Build and test

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure      # the correctness gate
```

GoogleTest is fetched by CMake. Requires CMake ≥ 3.20 and a C++17 compiler.

## The correctness gate

`tests/test_scipy_reference.cpp` multiplies every case in `tests/data/manifest.csv`
and compares against the product **scipy.sparse** computed. Integer-valued cases
must match *exactly* — same `row_ptr`, same `col_idx`, bit-identical values —
because every partial sum is an integer below 2⁵³ and so is order-independent.
The real-valued case requires identical structure and a relative 1e-12 on values.
CI regenerates the references with scipy and diffs them, so the committed files
cannot drift from what scipy actually produces.

The set covers uniform, power-law, rectangular, exact-cancellation (317 entries
that sum to zero and must not be stored) and three real graphs (`karate`,
`les_miserables`, `davis_southern_women`, each as A·A).

```bash
python tools/make_testset.py            # regenerate references (needs scipy)
python tools/make_testset.py --bench    # also the 20k×20k benchmark inputs
```

## Benchmark

```bash
./build/bench_stage1 --trials 1000 --warmup 20 --pin 0 \
    --json results/stage1/run.json --csv results/stage1/run.csv \
    uniform_20k=bench_data/uniform_20k_A.mtx,bench_data/uniform_20k_B.mtx \
    digits_AA=data/graphs/uci_digits_knn12_binary.mtx
```

Warm-up is discarded, ≥ 30 trials is enforced, and the output carries the median
with a 95 % bootstrap CI, p50/p95/p99/p99.9 (p99.9 flagged invalid below 1000
trials), machine specs, compiler, git SHA and the measured timer overhead.

## Stage 1 result (2-core Xeon @ 2.30 GHz container, gcc 13.3, 1000 trials, pinned)

| case | nnz(C) | FLOP/byte | median | p99/p50 | GFLOP/s |
|---|---|---|---|---|---|
| uniform_20k | 7,919,537 | 0.152 | 278.6 ms | 1.37 | 0.057 |
| powerlaw_20k | 6,002,159 | 0.177 | 198.5 ms | 1.13 | 0.072 |
| digits_AA | 152,915 | 0.403 | 4.83 ms | 1.18 | 0.215 |
| karate_AA | 698 | 0.187 | 4.3 µs | 1.51 | 0.559 |

Arithmetic intensity is 0.15–0.40 FLOP/byte, two orders of magnitude below the
ratio at which a core becomes compute-bound. **This is a memory and scheduling
problem, not an arithmetic one** — which is what the remaining stages are about.
`uniform_20k` shows a 37 % p99/p50 spread on an otherwise idle single thread,
before any queueing exists.

Full method and caveats: [`docs/stage1_notes.md`](docs/stage1_notes.md),
[`docs/METHODOLOGY.md`](docs/METHODOLOGY.md).

## Concurrency experiments

Two mechanisms measured rather than asserted — see
[`docs/CONCURRENCY_EXPERIMENTS.md`](docs/CONCURRENCY_EXPERIMENTS.md):

* **The stealing deque's single-word CAS.** The obvious two-atomic version hands
  the same item to an owner and a thief: 108 duplicate claims, first failure at
  round 2,026. The packed version is clean over 200,000 rounds.
* **False sharing.** Per-worker counters on their own cache line vs packed
  adjacent: **7.93× faster**, CIs disjoint, with no logical contention at all.

## Caveats (Stage 1)

* Single-threaded, one request at a time: this is **service time**, not latency
  under load.
* `effective_gbps` counts *compulsory* bytes (A and B read once, C written once
  at 12 B/nonzero). Real traffic is higher; Stage 5 replaces it with `perf`.
* These numbers are from a shared 2-core container, not a quiet machine. Rerun on
  your own hardware before quoting them.
