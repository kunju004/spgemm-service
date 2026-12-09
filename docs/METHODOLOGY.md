# Measurement rules (apply to every stage)

1. **Correctness first.** `ctest` must pass before any optimization lands. The
   gate compares against scipy.sparse on the committed .mtx set; CI regenerates
   the references and diffs them, so the gate cannot drift.
2. **Measured, never estimated.** Every number in `results/` came from a run on
   the named machine. Regressions stay in the results with the configuration
   that produced them.
3. **Steady state.** Warm-up discarded; >= 30 trials (>= 1000 before p99.9 is
   reported); median + 95% bootstrap CI, never a single best run; threads pinned
   where the OS allows it; machine specs recorded in every file.
4. **JSON and CSV** out of every harness, so plots are regenerated, not redrawn.

## Reading `results/stage1/*.json`

`system` — OS, CPU, cores, RAM, compiler, build type, git SHA of the binary.
`method` — warm-up, trials, pinning (requested vs achieved), timer and its
measured overhead, CI definition, percentile definition, peak RSS.
`cases[]` — per case: shapes, nnz of A/B/C, product count, FLOPs, compulsory
bytes, arithmetic intensity, a checksum of C, latency summary and percentiles,
GFLOP/s and effective GB/s.

`checksum_sum_vals` is the sum of C's values. Two runs of the same case on any
machine must agree on it; if they do not, the kernel is not deterministic and
the performance numbers are meaningless.

## Caveats carried forward

* `effective_gbps` uses compulsory bytes (A and B read once, C written once at
  12 B/nonzero). Real traffic is higher — B rows are re-read. Stage 5 replaces
  this with `perf` counters.
* `p99_9_valid: false` means fewer than 1000 trials; ignore the p99.9 field.
* Stage 1 is single-threaded with an empty queue: it reports *service time*, not
  latency under load. Queueing arrives in Stage 2 and 3.
