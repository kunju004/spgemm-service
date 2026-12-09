# Stage 1 — kernel, correctness gate, baseline measurement

## 1. CSR layout

Three arrays for `nnz` stored entries:

| array | length | meaning |
|---|---|---|
| `vals` | nnz | the stored numbers, row after row |
| `col_idx` | nnz | the column of each stored number |
| `row_ptr` | rows+1 | row `i` owns positions `[row_ptr[i], row_ptr[i+1])` |

```
[ 5 0 0 2 ]      vals    = [5, 2, 3, 1, 4]
[ 0 0 0 0 ]      col_idx = [0, 3, 1, 0, 2]
[ 0 3 0 0 ]      row_ptr = [0, 2, 2, 3, 5]
[ 1 0 4 0 ]
```

Row 1 is empty because its start and end pointers are both 2. `row_ptr[i+1]-row_ptr[i]` gives a row's length in O(1) — later stages use exactly this as the shortest-job-first estimate, with no extra pass.

**Canonical form.** Column indices are strictly increasing within a row (sorted, no duplicates), and sums that come out exactly `0.0` are not stored. This is what scipy produces, and it is what lets the correctness gate use `==` rather than a fuzzy comparison.

**Index widths.** `index_t` is `int32_t` (columns and dimensions), `offset_t` is `int64_t`. `nnz(C)` can exceed 2³¹ even when the inputs are small, so row pointers must be 64-bit. Memory model: 12 B per nonzero (4 B index + 8 B value) plus 8 B per row pointer — the same accounting SpGEMM Studio's simulator used, so Stage 5's model-vs-measured comparison is apples to apples.

## 2. Gustavson's algorithm

Row `i` of C is a linear combination of rows of B:

```
C[i,:] = Σ_k A[i,k] · B[k,:]
```

```
for each row i of A:
    for each stored a_ik in row i:              # k = that entry's column
        for each stored b_kj in row k of B:     # walk row k of B
            acc[j] += a_ik * b_kj               # 1 multiply + 1 add = 2 FLOPs
    emit the touched columns of acc, sorted; clear only those slots
```

**Why row-wise.** The loop reads A once in storage order, reads whole rows of B (contiguous), and produces one finished row of C at a time. It never materializes the dense result and never needs a transpose. Each output row is independent, which is the whole reason the service can hand rows to a worker pool in Stage 6.

**The dense accumulator.** `acc` is a `B.cols`-long array of doubles plus an `occupied` byte per slot and a list of touched slots. Clearing only the touched slots keeps per-row cost proportional to the work in that row, not to `B.cols`. Its weakness is memory: it costs 9 B × `B.cols` per worker and the touched slots are scattered, so a very wide and very sparse matrix pays cache misses on nearly every write. Stage 4 measures that against hash and sorted-list accumulators and finds the crossover.

**Work counting.** `count_products(A,B) = Σ over stored a_ik of nnz(row k of B)`, computed in O(nnz(A)). Useful FLOPs = 2 × products. Every GFLOP/s number in the results comes from this count and the measured time — never from a vendor figure or an estimate.

**Zero sums.** When the entries of a column cancel exactly, the slot was touched but the sum is `0.0`. scipy's `csr_matmat` drops those, so we drop them too; otherwise the structure of C would differ and the gate would fail. The `cancel_int` test case is built to produce 317 of these.

## 3. Why percentiles under load need a histogram, not a vector of samples

The naive approach, `samples.push_back(latency)` and sort at the end, is exactly right for Stage 1 (a few hundred offline trials in one thread) and exactly wrong for Stage 2 onwards.

1. **The measurement creates the tail it is measuring.** `push_back` amortizes to O(1) but a single call occasionally reallocates and copies every sample so far. That copy lands inside one request's recording path, so the measurement itself manufactures an outlier — in the p99, which is what we care about.
2. **Many threads need a lock.** A shared vector needs a mutex and every worker contends for it on every request. Lock wait time shows up as latency; the instrumentation becomes a serialization point under exactly the load where the numbers matter. Per-thread vectors avoid the lock but need an unbounded merge.
3. **Memory is unbounded and cache-hostile.** 8 B per sample at 100k req/s is 2.9 GB/hour. The buffer evicts the working set of the kernel it is timing.
4. **The histogram makes all three go away.** HdrHistogram-style bucketing stores *counts*, not samples. A value's bucket index comes from its exponent plus a fixed number of mantissa bits, so every bucket has a bounded *relative* error (e.g. 0.1%) across the whole range — unlike fixed-width buckets, which are either too coarse at 1 ms or waste memory at 1 µs. Recording is one index calculation plus one `fetch_add(relaxed)`. Memory is fixed and known in advance. Per-thread histograms merge by adding counts element-wise, and a percentile is a cumulative scan.

The cost is quantization: a reported p99 is the bucket, accurate to the configured precision, not the exact sample. That is a known bound, which is better than an unknown distortion.

**Related, and separate: coordinated omission.** A load generator that waits for a slow response before sending the next request stops sending during the stall, so the stall never appears in the data and the tail is understated. That is a Stage 3 problem (schedule by intended send time), not a storage problem. Noted here so the two are not confused.

## 4. Measurement method (Stage 1)

- **Warm-up:** `--warmup` calls run and are discarded — page faults on first touch of the workspace, cache and branch-predictor warm-up, CPU frequency ramp.
- **Trials:** `--trials` timed calls, minimum 30 enforced in code. Each trial is one full multiply on a reused workspace; the result matrix is destroyed *after* the clock stops, because a service returns the response before freeing it.
- **Clock:** `std::chrono::steady_clock`. The run records its own empty-call overhead (`timer_overhead_ns`) as the floor under any reported latency.
- **Reported:** median with a 95% percentile-bootstrap CI (2000 resamples, fixed seed, so it is reproducible), plus p50/p95/p99/p99.9/max by nearest rank. **p99.9 is flagged invalid below 1000 trials** — with 200 samples it is just the max wearing a different name.
- **Pinning:** `--pin CPU` uses `sched_setaffinity` on Linux. macOS has no hard affinity; the JSON records `pinned: false` and `pinning_supported: false` rather than pretending.
- **Effective GB/s** is computed from *compulsory* bytes (read A and B once, write C once, under the 12 B/nonzero model). It is a lower bound on real traffic, not a hardware counter — the accumulator re-reads B rows many times. Stage 5 replaces it with measured cache miss rates from `perf`.
- **Arithmetic intensity** = useful FLOPs ÷ those compulsory bytes. SpGEMM lands around 0.1–0.2 FLOP/B, far below the ~10 FLOP/B where a modern core becomes compute-bound. That number is the reason this project is about memory and scheduling rather than about the multiply.

## 5. C++ features doing real work here

Kept as a running note for interview defense.

**RAII** — `CsrMatrix` holds three `std::vector`s and declares no destructor, no copy and no move (the "rule of zero"). The compiler generates all five, each correct. Memory is released when the matrix leaves scope, including when the kernel throws `std::invalid_argument` halfway through: the vectors already constructed unwind themselves. No `free` is reachable in the codebase.

**Move semantics** — `return C;` from `multiply_gustavson` hands over three heap buffers by copying pointers, not data. NRVO usually elides even that. Measurable consequence: returning a 30 MB result costs nanoseconds, so the benchmark times the kernel rather than a copy. `GustavsonWorkspace` is deliberately **move-only** (copy deleted): copying it would silently duplicate a `B.cols`-sized buffer, and sharing one between threads would be a data race — deleting the copy makes both mistakes compile errors.

**`Span<T>`** (`std::span` in C++20, a 2-word subset here) — `row_cols(i)` and `row_vals(i)` return a view, not a copy. One type carries pointer and length together, so they cannot drift apart the way a C-style pointer-plus-count pair can. Lifetime is the catch and it is stated in the header: a span is valid only while the owning matrix is alive and unmodified.

**`const` correctness** — A and B enter the kernel as `const CsrMatrix&`, the workspace as a mutable `&`. The signature alone says which argument the call mutates, which is what makes "share A and B across workers, one workspace each" obviously safe in Stage 2.

**Not yet in play:** atomics and memory ordering. They arrive in Stage 2 with the lock-free histogram (`fetch_add` with `memory_order_relaxed` for counts, `acquire`/`release` for the queue handoff). Claiming them now would be claiming knowledge the code does not yet contain.

## 6. What Stage 1 does not claim

- One thread, one request at a time. No throughput-under-load number exists yet; the latency distribution here is service time with an empty queue.
- `effective GB/s` is compulsory traffic, not measured traffic.
- No comparison against Eigen yet (Stage 8's baseline ratio).
- No comparison against SpGEMM Studio's predicted cycles yet. That is Stage 5 and 6, and the delta is the finding, whichever way it falls.
