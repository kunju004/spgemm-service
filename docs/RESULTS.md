# Results: measured vs simulated

Every number here came from a run on the machine named in the accompanying JSON.
Nothing is extrapolated. Regressions are reported with the configuration that
produced them.

Reproduce everything with `tools/run_all.sh`.

## The comparison this project exists to make

[SpGEMM Studio](https://github.com/kunju004/spgemm-studio) is an event-driven
**simulator**. It reports *modeled cycles* under an assumed memory system:
16 processing elements, a shared B-row cache sized at 10% of B, a serialized
DRAM service with 100-cycle latency and 32 B/cycle. It published these gains
over its own dynamic-dispatch baseline, averaged over 20 generated pairs:

| policy | predicted gain (modeled cycles) |
|---|---|
| heavy-first | 8.20% |
| locality ordering | 2.95% |
| cache pinning | 1.54% |
| combined | 8.41% |
| combined, blocking-I/O variant | 3.14% |

`results/stage8/model_vs_measured.json` puts the measurements next to these.

**A percentage-to-percentage comparison is indicative only**, and the file says
so in its own `note` field. The inputs differ, the machine differs, and the
decisive point is structural: the simulator's gains come from relieving a
*modeled* bottleneck — one serialized DRAM service shared by 16 PEs. A real
single-threaded core does not have that bottleneck. Where the measured gain is
smaller than the predicted one, the most likely explanation is that the modeled
contention was never there to relieve, not that the scheduling idea is wrong.

That is the finding the project was built to produce, and it points the same way
as SpGEMM Studio's own fidelity sweep, where making memory operations block the
PE cut the headline gain from 8.41% to 3.14%.

## Stage-by-stage

### Stage 1 — kernel baseline (`results/stage1/`)
Single-threaded service time, 1000 trials, pinned. Arithmetic intensity is
0.15–0.40 FLOP/byte across every workload, roughly fifty times below the ratio
at which a core becomes compute-bound. **SpGEMM is a memory and scheduling
problem**; that single number sets up every stage that follows.

### Stage 2 — pipeline (`results/stage2/`)
Latency is split into queue wait and service time, because a p99 that doubles
means nothing until you know which half moved. The run also measures the cost
of the instrumentation itself: one shared histogram versus one per worker,
merged at the end. Per-worker histograms avoid having every worker write the
same cache lines on every request; the measured difference is in the JSON.

### Stage 3 — load curve (`results/stage3/`)
Offered-rate sweep under constant, Poisson and bursty arrivals. Bursty preserves
the *mean* rate and changes only the variance, so it isolates burstiness.

The knee is a stated rule, not an eyeball: **the highest offered rate with zero
drops at which p99 is still within 2× of the p99 at the lightest load**.

`corrected_ns` (finish time measured from the request's *intended* send time) is
reported next to `total_ns`. When the generator falls behind its own schedule,
the gap shows up there. Reporting only `total_ns` would be coordinated omission.

### Stage 4 — accumulators (`results/stage4/`)
Dense vs hash vs sorted-list, swept over rows-per-row density, on both uniform
and power-law inputs. All three are checked against each other at every point
*before* any timing is reported; if they disagreed, the timings would be void.
The crossover density is computed from the data, not chosen.

### Stage 5 — cache blocking (`results/stage5/`)
B's columns are split into panels so the accumulator's working set is the panel
width rather than B's full width. Each A-nonzero carries a cursor into its B
row, so every B entry is still visited exactly once — only locality changes.
The result is compared against the unblocked product at every width.

### Stage 6 — scheduling (`results/stage6/`)
Two levels, because they answer different questions.

*Row scheduling within one multiply* — static block, dynamic chunk, heavy-first,
work-stealing — at 1/2/4/8/16 threads, reporting speedup, parallel efficiency,
and load imbalance (max busy ÷ mean busy). This is the measured version of what
SpGEMM Studio modeled.

*Request scheduling in the worker pool* — FCFS, SJF, priority, work-stealing —
under a Poisson mix of 20% long and 80% short jobs, 20% high priority, with an
identical seed for every policy. Reports throughput, p99, and SLO breach rate
per priority class against the same 500 ms target QoSense simulated.

**This container has 2 logical CPUs.** Points at 4, 8 and 16 threads are
oversubscribed and are flagged `oversubscribed: true` in the JSON rather than
quietly dropped. Rerun on a real multi-core machine before quoting scaling
numbers; the correctness and the relative policy ordering still hold here.

### Stage 7 — memory (`results/stage7/`)
Arena allocation and prefetch, on and off, measured. Allocations per request are
counted by replacing global `operator new`. Accumulator buffers are 64-byte
aligned in every configuration. **Anything that did not measurably help is
reported as not helping and is left switched off by default.**

### Stage 8 — baseline and reproduction (`results/stage8/`)
`bench_eigen` runs our kernel and Eigen's sparse product in the same process, on
the same inputs, both single-threaded and RowMajor so the comparison is about
the kernel and not the layout. Losses are printed with the same prominence as
wins, and `results_agree` records whether the two products actually matched.

## What is still not measured here

* **Cache miss rates.** `perf` is unavailable in this container, so no L1/L2/LLC
  counters were collected. The blocking sweep shows the *effect* of bounding the
  working set, not the miss rate behind it. On a machine with `perf`, wrap the
  blocking subcommand in `perf stat -e cache-misses,LLC-load-misses`.
* **`effective_gbps`** counts compulsory traffic only (A and B read once, C
  written once at 12 B/nonzero). Real traffic is higher — B rows are re-read.
* **Thread scaling above 2** is oversubscribed on this box, as flagged above.
