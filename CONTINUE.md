# Continue here

## State

All 8 stages are **written and compiling**; 52 tests pass (gcc, clang `-Werror`,
ASan+UBSan). What is incomplete is only the *benchmark output* in `results/`:
the suite was still running when the session ended, and every number in it came
from a shared 2-core container, which is the wrong machine for scaling data.

| stage | code | tests | results/ |
|---|---|---|---|
| 1 kernel + scipy gate | done | done | complete |
| 2 pipeline, queue, histogram | done | done | complete |
| 3 load curve, knee | done | done | complete |
| 4 accumulators | done | done | complete |
| 5 blocking | done | done | complete |
| 6 scaling + queue policies | done | done | scaling done; policies may be partial |
| 7 memory | done | done | rerun |
| 8 Eigen baseline + model compare | done | n/a | rerun |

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

## Known gaps, deliberately left visible

1. **Thread scaling above 2 is oversubscribed** on the container. Points are
   flagged `oversubscribed: true` in the JSON. Rerun on real hardware.
2. **No cache miss rates.** `perf` was unavailable. The code is ready; wrap the
   blocking sweep: `perf stat -e cache-misses,LLC-load-misses ./build/spgemm_bench blocking ...`
3. **`effective_gbps` is compulsory traffic**, not measured traffic (B rows are
   re-read). Replace with perf counters when available.
4. `docs/RESULTS.md` has the prose write-up; its numbers need refreshing from a
   clean run.

## Next prompt to paste

> Continuing the spgemm-service project (C++17 SpGEMM compute service, the
> measured counterpart to my SpGEMM Studio and QoSense simulators). All 8 stages
> are implemented and 52 tests pass; read CONTINUE.md and docs/RESULTS.md first.
>
> The benchmark results in results/ came from a shared 2-core container and are
> incomplete past Stage 6. On this machine I want you to:
> 1. Build, run ctest, confirm 52/52.
> 2. Run tools/run_all.sh and regenerate every results file.
> 3. Rewrite docs/RESULTS.md from the new numbers — including the
>    measured-vs-simulated deltas in results/stage8/model_vs_measured.json, and
>    the cases where we lose to Eigen.
> 4. Add perf cache-miss collection to the Stage 5 blocking sweep if perf works
>    here, and record L1/L2/LLC miss rates against block width.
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
