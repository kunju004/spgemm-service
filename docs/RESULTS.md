# Results

Every number here came from a run on the machine named in the accompanying JSON.
Nothing is extrapolated. Negative results and inconclusive results are reported
with the same prominence as the wins.

**Machine for every number below:** Intel Xeon @ 2.30 GHz, **2 logical CPUs**,
shared container, gcc 13.3, Release, `-ffp-contract=off`. Reproduce with
`tools/run_all.sh`.

---

## 0. Read this before quoting any percentage

A single run's 95% bootstrap CI is **not** sufficient evidence on this hardware.
Measured directly: the same comparison (digits_AA, unblocked vs 1024-column
panels, 30 trials each) repeated as four independent runs gave

| run | unblocked | blocked | gain |
|---|---|---|---|
| 1 | 5.73 ms | 5.88 ms | −2.50% |
| 2 | 5.93 ms | 5.92 ms | +0.04% |
| 3 | 5.87 ms | 5.42 ms | **+7.68%** |
| 4 | 5.62 ms | 5.69 ms | −1.23% |

**A 10.2 percentage-point range, with the sign flipping**, while each individual
run's CIs were disjoint and the harness duly printed `SIGNIFICANT`. Within-run
bootstrap CIs capture trial-to-trial variance; they do not capture whatever the
container's neighbours were doing between runs.

Consequence: **no effect smaller than about 10% is resolvable here.** The large
effects below (Eigen ratios, the arena, thread scaling at 2) survive that bar.
The small ones (blocking, heavy-first) do not and are marked inconclusive.

The fix is repeated independent runs, not more trials inside one run. That is
the first thing to do on quiet hardware.

---

## 1. Kernel baseline (`results/stage1/`)

Single-threaded service time, 1000 trials, pinned.

| case | nnz(C) | FLOP/byte | median | p99/p50 | GFLOP/s |
|---|---|---|---|---|---|
| uniform_20k | 7,919,537 | 0.152 | 278.6 ms | 1.37 | 0.057 |
| powerlaw_20k | 6,002,159 | 0.177 | 198.5 ms | 1.13 | 0.072 |
| digits_AA | 152,915 | 0.403 | 4.83 ms | 1.18 | 0.215 |
| karate_AA | 698 | 0.187 | 4.3 µs | 1.51 | 0.559 |

Arithmetic intensity is **0.15–0.40 FLOP/byte**, roughly fifty times below where
a core becomes compute-bound. SpGEMM is a memory and scheduling problem. That
one number motivates every stage after this.

## 2. Pipeline (`results/stage2/`)

600 requests at 150 rps, 2 workers, digits_AA.

| histogram | throughput | service p50 | service p99 | queue p99 | total p99 |
|---|---|---|---|---|---|
| per-worker | 150.0 rps | 4.98 ms | 10.27 ms | 0.49 ms | 11.30 ms |
| shared | 150.0 rps | 5.05 ms | 11.02 ms | 0.49 ms | 11.10 ms |

**Inconclusive, and expected to be.** Service time here is ~5 ms; a relaxed
`fetch_add` is nanoseconds. The instrumentation cannot show up against a kernel
four orders of magnitude slower. The per-worker design is kept because it is
free, not because this measured it. To actually measure histogram contention,
the request would have to be microseconds — that is a dedicated microbenchmark,
not this one.

What the split *does* show: queue wait is 0.49 ms against 10 ms of service, so
this load is service-bound, not queue-bound. That is the question the split
exists to answer.

## 3. Load curve (`results/stage3/`)

les_miserables A·A, 2 workers, 512-deep queue, 1.5 s per point.

Knee rule: *highest offered rate with zero drops whose p99 stays within 2× of
the p99 at the lightest load.*

| arrival | knee (offered) | achieved | located? |
|---|---|---|---|
| constant | 12,800 rps | 12,797 | yes |
| poisson | 25,600 rps | 25,571 | yes |
| bursty | 25,600 rps | 25,611 | yes |

At 51,200 rps offered: 3.8% dropped, p99 12.7 ms, queue pinned at its 512 cap.

**The first sweep was wrong and the harness now catches it.** It topped out at
1,600 rps, every arrival "kneed" at exactly 1,600, and that is the signature of
a range that is too narrow rather than a knee. The JSON now carries
`"located": false` and says to raise `--rates` when the knee equals the top of
the sweep.

Constant kneeing *below* Poisson is counterintuitive and I do not trust it — see
§0. The low-rate p99s are non-monotonic (1.02 ms at 25 rps, 0.21 ms at 400 rps),
which says those points are dominated by cold caches rather than queueing, and
the knee rule divides by that noisy baseline.

`corrected_ns` (measured from intended send time) tracks `total_ns` closely until
51,200 rps, where it diverges by 0.7 ms — the generator falling behind its own
schedule, which is exactly what reporting only `total_ns` would have hidden.

## 4. Accumulators (`results/stage4/`)

n = 2000, all three verified identical at every point before timing.

| rows/row | uniform: dense / hash / sorted | power-law: dense / hash / sorted |
|---|---|---|
| 1 | 0.02 / 0.03 / 0.02 ms | 0.42 / 0.55 / 2.33 ms |
| 8 | 2.59 / 3.73 / **2.45** ms | 26.8 / 34.0 / 69.3 ms |
| 32 | 53.1 / 63.4 / 69.2 ms | 160.8 / 241.0 / 668.3 ms |

**The dense accumulator wins almost everywhere, and the hash table never wins.**
That is a negative result for a technique the literature likes, and the reason
is visible in the numbers: at these widths the dense array is 9 B × 2000 = 18 KiB,
which sits in L1, so a hash's per-update hash-and-probe buys nothing and costs a
sort of the collected entries per row.

Sorted-merge edges ahead at 8 entries/row on uniform input (2.45 vs 2.59 ms —
inside the noise bar from §0, so treat it as a tie) and is **catastrophic on
power-law input**: 668 ms vs 161 ms at 32/row, 4.2× worse, because merging into
a long running list is O(result length) per B row and power-law rows make that
list long.

The practical conclusion: pick the accumulator by matrix width, not by density.
Hash should only win when B.cols is large enough that the dense array leaves
cache — which n = 2000 never reaches.

## 5. Cache blocking (`results/stage5/`)

| workload | B.cols | unblocked | best blocked | gain | verdict |
|---|---|---|---|---|---|
| digits_AA | 1,797 | 6.01 ms | 5.69 ms (w=1024) | +5.3% | **inconclusive** (§0) |
| powerlaw_20k | 20,000 | 238.4 ms | 232.4 ms (w=4096) | +2.5% | not significant |

**Blocking is not demonstrated to help on this hardware.** Both effects are
below the 10 pp resolution bar.

Two things the sweep did establish, independent of the noise:

**Small widths actively hurt.** On digits, w=64 took 9.99 ms against 5.20 ms
unblocked — 92% worse. Panels that narrow make each A-nonzero's cursor restart
dominate the inner loop.

**The blocked code path has a fixed overhead.** A width ≥ B.cols collapses to one
panel and computes identical products, yet still resets one cursor per A-nonzero
per output row. That overhead is what any locality gain must repay first, and it
is now reported separately rather than being folded into the "gain". Measuring it
is also what exposed the §0 variance: it came out +23% in one run and −24% in the
next, for configurations that differ only in bookkeeping.

## 6. Scheduling (`results/stage6/`)

### Row scheduling within one multiply — digits_AA

| policy | T=1 | T=2 | speedup | efficiency | imbalance | steals |
|---|---|---|---|---|---|---|
| static_block | 5.71 ms | 3.53 ms | 1.62× | 80.9% | 1.25 | 0 |
| dynamic_chunk | 6.23 ms | 3.81 ms | 1.64× | 81.8% | 1.01 | 0 |
| heavy_first | 5.93 ms | 3.66 ms | 1.62× | 80.9% | 1.02 | 0 |
| **work_stealing** | 5.72 ms | **3.22 ms** | **1.77×** | **88.7%** | **1.00** | 133 |

**Work-stealing wins, and this one clears the bar**: CI [3.17, 3.41] against
static_block's [3.47, 3.58], disjoint, with perfect balance (1.00) where the
static split sits at 1.25. 88.7% parallel efficiency on 2 cores.

T = 4, 8, 16 are **oversubscribed on a 2-core box** and are flagged
`oversubscribed: true` in the JSON rather than dropped. They degrade as you would
expect (work_stealing falls to 39% efficiency at T=4) and should not be quoted.

### Request scheduling in the worker pool

| policy | throughput | p99 | drops | SLO breach (high / normal) |
|---|---|---|---|---|
| fcfs | 1735.0 rps | 49.7 ms | 0 | 0.0% / 0.0% |
| sjf | 1733.9 rps | 68.3 ms | 0 | 0.0% / 0.0% |
| priority | 1737.5 rps | 85.2 ms | 0 | 0.0% / 0.0% |
| work_stealing | 1727.6 rps | 71.8 ms | 0 | 0.0% / 0.0% |

**This experiment failed to discriminate and the reason is a design error in the
driver, not in the policies.** The auto-rate picked 85% of capacity, nothing
queued meaningfully, nothing dropped, and a 500 ms SLO against a 50–85 ms p99
means no class could ever breach. Four policies, four identical outcomes.

Scheduling policy only matters when the queue is deep. The rerun needs an offered
rate at or past the knee, and an SLO target near the observed p99 rather than
QoSense's 500 ms, which was set for a different workload.

## 7. Memory (`results/stage7/`)

digits_AA, 30 trials.

| arena | prefetch | median | 95% CI | allocs/request |
|---|---|---|---|---|
| off | off | 6.66 ms | [6.58, 6.73] | 3.0 |
| off | on | 6.33 ms | [5.84, 6.69] | 3.0 |
| on | off | 5.21 ms | [5.09, 5.46] | 3.0 |
| **on** | **on** | **5.02 ms** | **[4.99, 5.07]** | 3.0 |

**The arena is the largest clean win in the project: −24.6%**, CIs [6.58, 6.73]
against [4.99, 5.07], disjoint by a wide margin and above the §0 bar.

**But the stated mechanism is wrong.** Allocation count is 3.0 per request in
*every* configuration — the arena did not remove a single allocation. The gain
must come from reusing a warm, already-sized buffer rather than from allocating
less, and the final `assign()` out of the arena still allocates. Reporting this
as "fewer allocations per request" would have been wrong; the counter is what
caught it. Confirming the real mechanism needs the cache counters in §9.

Prefetch alone gives −5.0% with a CI that overlaps the baseline — not
significant. It is kept only because it costs nothing alongside the arena.

## 8. Eigen baseline (`results/stage8/`)

Eigen 3.4.0, both sides single-threaded and RowMajor, same process, same inputs.
`results_agree` verified on all three.

| case | ours | Eigen | ratio |
|---|---|---|---|
| digits_AA | 5.80 ms | 12.88 ms | **2.22× faster** |
| lesmis_AA | 0.02 ms | 0.03 ms | 1.19× faster |
| powerlaw_20k | 200.29 ms | 1043.87 ms | **5.21× faster** |

We win everywhere, decisively on the large power-law matrix. These ratios are
large enough to survive §0.

Honesty about what this does and does not show: Eigen's sparse product is
general-purpose and builds a result that supports further Eigen operations. Our
kernel does one thing, with a workspace reused across calls and an output format
we chose. A 5× margin on a specialised kernel against a general library is a
reasonable outcome, not evidence that Eigen is poorly written. The comparison is
in the repo so anyone can check it, including the lesmis case where the margin
is 1.19× and essentially a tie.

## 9. Measured vs simulated — the question this project exists to answer

[SpGEMM Studio](https://github.com/kunju004/spgemm-studio) is an event-driven
**simulator**: 16 processing elements, a shared B-row cache at 10% of B, a
serialized DRAM service at 100-cycle latency and 32 B/cycle. It reports *modeled
cycles*. Its published gains over its own dynamic baseline, and what this service
measured:

| quantity | predicted | measured | delta |
|---|---|---|---|
| heavy-first, 1 thread | 8.20% | 4.91% | −3.29 pp |
| heavy-first, 2 threads | 8.20% | 3.82% | −4.38 pp |
| heavy-first, 4 threads* | 8.20% | 7.69% | −0.51 pp |
| heavy-first, 8 threads* | 8.20% | −13.11% | −21.31 pp |
| heavy-first, 16 threads* | 8.20% | −23.23% | −31.43 pp |
| bounding the accumulator working set | 8.41% | 5.25% (not significant) | −3.16 pp |

\* oversubscribed on 2 cores; not quotable.

**The honest reading.** At 1 and 2 threads the measured heavy-first gain is
roughly half the predicted one — but 3–4 pp is inside the §0 resolution bar, so
the right statement is *"consistent with the prediction, and not resolved by this
hardware,"* not *"the model overstated by half."*

The structural argument is firmer than the arithmetic. The simulator's gains come
from relieving a *modeled* bottleneck: one serialized DRAM service shared by 16
PEs. A real core running one thread does not have that bottleneck, so there is
less for heavy-first to relieve. Where the measured gain is smaller, the most
likely explanation is that the contention was never there — not that the
scheduling idea is wrong. SpGEMM Studio's own fidelity sweep points the same way:
making memory operations block the PE cut its headline gain from 8.41% to 3.14%.

The strongest *measured* scheduling result is the one the simulator did not
predict at all: **work-stealing beating a static split by 9.6% with imbalance
1.00 vs 1.25** (§6), which clears the resolution bar.

## 10. Not measured

* **Cache miss rates.** `perf` is unavailable in this container. The blocking and
  arena results both now hinge on a cache explanation that is unverified. On
  Linux: `perf stat -e cache-misses,LLC-load-misses ./build/spgemm_bench blocking …`.
  macOS has no `perf`; `xcrun xctrace record --template 'CPU Counters'` is the
  nearest equivalent, and Apple Silicon's published counter set is narrower, so
  a per-level L1/L2/LLC breakdown may simply not be available — in which case the
  right move is to record what it does give and say the breakdown is unavailable,
  not to substitute a derived number.
* **`effective_gbps`** counts compulsory traffic only (A and B read once, C
  written once at 12 B/nonzero). Real traffic is higher: B rows are re-read.
* **Thread scaling above 2**, as flagged throughout.

## 11. What to fix first on quiet hardware

1. **Repeated independent runs** (§0). Everything else depends on it. Add an
   outer repeat loop reporting between-run spread, not just within-run CIs.
2. **Rerun §6 request scheduling at or past the knee**, with an SLO near the
   observed p99. As run, it proves nothing.
3. **Collect cache counters** (§9) to confirm or kill the cache explanations for
   the arena win and the blocking non-result.
4. Re-sweep §5 blocking and §4 accumulators at B.cols large enough for the dense
   array to leave cache — around 100k columns — where hash should finally win.
