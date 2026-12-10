# Two concurrency decisions, demonstrated rather than asserted

`bench_concurrency` isolates the two concurrency choices in this codebase and
measures each. Neither is a claim about SpGEMM; each tests one mechanism.

Machine for the numbers below: Intel Xeon @ 2.30 GHz, 2 **physical** cores
(`core id` 0 and 1, not hyperthread siblings), gcc 13.3, Release.

---

## 1. Why the stealing deque packs `(cursor, end)` into one word

```bash
./build/bench_concurrency race --items 2 --thieves 1 --rounds 200000
```

Two implementations drain a deque from both ends at once; every index is claimed
into an atomic counter, so a duplicate or a loss is visible.

| implementation | duplicate claims | lost items | verdict |
|---|---|---|---|
| packed `(cursor,end)`, one CAS | **0** | 0 | clean over 200,000 rounds |
| two separate atomics | **108** | 0 | **first failure at round 2,026** |

The split version is what a reasonable person writes first. Each side checks the
other's counter, then advances its own:

```
owner:  if (cur >= end) return false;   cur.compare_exchange(c, c+1)
thief:  if (end <= cur) return false;   end.compare_exchange(e, e-1)
```

With one item left, `cur == e-1`. The owner reads `end` and sees room. The thief
reads `cur` and sees room. Both CASes then succeed on *different* variables, so
neither fails, and both threads believe they own the item. The check and the
advance are not one atomic step.

Packing both counters into a single `uint64_t` advanced by one
`compare_exchange_weak(acq_rel)` makes the pair indivisible, and the race cannot
be constructed.

In the kernel the consequence is an output row computed twice and emitted twice —
a wrong matrix, not a slow one. `Parallel.EveryPolicyAndThreadCountMatchesTheSerialResult`
asserts that total rows processed equals `A.rows`, which is the test that catches it.

---

## 2. What the `alignas(64)` in `WorkerState` buys

```bash
./build/bench_concurrency falsesharing --threads 2 --iters 20000000 --trials 15
```

Each thread increments **only its own** counter, so there is no logical
contention whatsoever. The sole difference is whether the counters share a cache
line.

| layout | struct size | median | 95% CI |
|---|---|---|---|
| packed, same line | 8 B | 1017.74 ms | [906.22, 1172.62] |
| padded, own line | 64 B | **128.30 ms** | [123.71, 136.63] |

**7.93× faster, CIs disjoint.** Every cycle of that difference is the cache
coherence protocol moving one line between two cores.

### The first version of this benchmark was wrong, and the way it was wrong is the point

It used a plain `volatile` store (`*p = *p + 1`) and measured **1.11×, not
significant**. The conclusion "false sharing does not matter here" would have
been wrong.

A plain store is absorbed by the core's store buffer. One core acquires the line,
drains many buffered stores while holding it, and only then loses it — so the
ping-pong is amortised over a burst and barely shows.

A relaxed `fetch_add` is a *locked* read-modify-write. It cannot be batched: every
single increment needs the line in exclusive state, so the full coherence cost is
paid each time.

`Histogram::record` and `WorkerState` both use `fetch_add`. Measuring a plain
store would have measured something the code never does. Matching the benchmark
to the real access pattern moved the result from 1.11× to 7.93×.

---

## Reproducing

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build --parallel
./build/bench_concurrency race         --json results/concurrency/race.json
./build/bench_concurrency falsesharing --json results/concurrency/false_sharing.json
```

Both write JSON with machine and compiler provenance. The race test is
probabilistic: if the split version happens not to fail, it is still incorrect by
construction — raise `--rounds` or `--thieves`, or run on more cores.
