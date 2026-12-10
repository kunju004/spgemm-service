# Continue here

## State

All 8 stages are written, compiling and **fully run**; 52 tests pass (gcc,
clang `-Werror`, ASan+UBSan). `results/` is complete and `docs/RESULTS.md` is
written from the real numbers.

**Read docs/RESULTS.md section 0 first.** Measured on the container: the same
comparison repeated as four independent runs ranged over 10.2 percentage points
and flipped sign, while each run's own bootstrap CI said "significant". Nothing
below ~10% is resolvable on that hardware. That is why several results are
marked inconclusive rather than reported as gains.

| stage | code | tests | results/ |
|---|---|---|---|
| 1 kernel + scipy gate | done | done | complete |
| 2 pipeline, queue, histogram | done | done | complete |
| 3 load curve, knee | done | done | complete |
| 4 accumulators | done | done | complete |
| 5 blocking | done | done | complete |
| 6 scaling + queue policies | done | done | scaling complete; **policies inconclusive by design error** |
| 7 memory | done | done | complete |
| 8 Eigen baseline + model compare | done | n/a | complete |

## First thing to run

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build --parallel
ctest --test-dir build --output-on-failure     # must be 52/52 before anything else
tools/run_all.sh                               # regenerates every results/ file
```

`tools/run_all.sh` is the Stage 8 deliverable: one command, every number,
`results/*/**.json` + `.csv`, plus `results/stage8/model_vs_measured.json`.

Needs `python3 -m pip install numpy scipy` once (for the reference set) and
`libeigen3-dev` / `brew install eigen` for the Stage 8 baseline. Without Eigen
the baseline is reported as *not measured* rather than estimated.

## What survived the container, and what did not

**Clear wins** (large enough to beat the noise floor):
* 2.22x / 5.21x faster than Eigen 3.4 on digits and powerlaw_20k, results verified equal
* arena allocation: -24.6%, disjoint CIs -- but allocations/request did NOT drop
  (3.0 either way), so the stated mechanism is wrong and needs cache counters
* work-stealing beats a static row split by 9.6% at 2 threads, imbalance 1.00 vs 1.25

**Inconclusive, needs quiet hardware:**
* cache blocking (+5.3% and +2.5%, both inside the noise bar)
* heavy-first vs the simulator's 8.20% prediction (measured 3.8-4.9%, delta
  inside the bar; the structural argument in RESULTS.md section 9 is firmer than
  the arithmetic)
* shared vs per-worker histogram (service time is 5 ms; the instrumentation is
  nanoseconds and cannot show up)

**Known broken:** the Stage 6 *request*-scheduling experiment offered only 85% of
capacity against a 500 ms SLO, so nothing queued, nothing dropped, and all four
policies tied at 0% breach. Rerun at or past the knee with an SLO near the
observed p99.

**Still unmeasured:** cache miss rates (`perf` unavailable; macOS needs
`xcrun xctrace record --template 'CPU Counters'`, and Apple Silicon's counter set
may not give a per-level breakdown -- if so, say so rather than deriving one).
Thread scaling above 2 is oversubscribed and flagged in the JSON.

## Next prompt to paste

> Continuing the spgemm-service project (C++17 SpGEMM compute service, the
> measured counterpart to my SpGEMM Studio and QoSense simulators). All 8 stages
> are implemented and 52 tests pass; read CONTINUE.md and docs/RESULTS.md first.
>
> The results in results/ came from a shared 2-core container whose run-to-run
> variance is +/-10 percentage points (RESULTS.md section 0), so most of the
> small effects are unresolved. On this machine:
> 1. Build, run ctest, confirm 52/52.
> 2. Add an outer repeat loop to the benchmarks: report between-run spread across
>    N independent runs, not just the within-run bootstrap CI. This is the most
>    important change -- every inconclusive result depends on it.
> 3. Run tools/run_all.sh and regenerate everything.
> 4. Fix the Stage 6 request-scheduling experiment: offer load at or past the
>    measured knee and set the SLO near the observed p99, so the four queue
>    policies can actually differentiate.
> 5. Collect cache counters for Stage 5 and Stage 7 to confirm or kill the cache
>    explanations for the arena win and the blocking non-result.
> 6. Rewrite docs/RESULTS.md from the new numbers, keeping the negative and
>    inconclusive results as prominent as the wins.
>
> Hard rules still apply: correctness gate before any optimization; measured,
> never estimated; warm-up discarded, >=30 trials, median + 95% CI, machine
> specs recorded; regressions stay in the results.

## Where things live

```
include/spgemm/   csr, span, mtx_io, gustavson, kernel (accumulators+blocking),
                  parallel (work-stealing), histogram, queue, pipeline, loadgen,
                  stats, sysinfo, json
src/              implementations
apps/             bench_stage1 (Stage 1), bench.cpp (all subcommands), bench_eigen
tests/            52 tests incl. the scipy gate and the steal-duplication check
tools/            make_testset.py, run_all.sh, model_compare.py
docs/             stage1_notes.md, METHODOLOGY.md, RESULTS.md, CPP_NOTES.md
```

`docs/CPP_NOTES.md` is the interview-defense note: RAII, move semantics,
`std::span`, atomics and memory ordering, each tied to a line that would break
without it. The sharpest point is why the work-stealing deque packs
`(cursor, end)` into one 64-bit word — with two separate atomics an owner and a
thief can both win the last row and compute it twice.
