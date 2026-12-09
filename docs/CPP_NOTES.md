# C++ in this codebase, and where it is doing real work

A running note for defending the code under questioning. Each entry points at a
line that would break if the feature were removed — not a textbook definition.

## RAII

`CsrMatrix` holds three `std::vector`s and declares no destructor, no copy and
no move: the **rule of zero**. The compiler generates all five special members
correctly. Memory is released when a matrix leaves scope, *including* when the
kernel throws `std::invalid_argument` on a shape mismatch halfway through — the
vectors already constructed unwind themselves. There is no reachable `free()`
in the whole library except inside `AlignedBuf`, which exists precisely because
`std::aligned_alloc` has no container wrapper in C++17; it is a destructor-owning
class for exactly that reason.

`Pipeline`'s destructor calls `stop_and_join()` if the pipeline is still
running. Workers are joined on every exit path, normal or exceptional.

## Move semantics

`return C;` from `multiply()` hands over three heap buffers by copying pointers.
NRVO usually elides even that. The measurable consequence: returning a 30 MB
result costs nanoseconds, so the benchmark times the kernel rather than a copy.

`Workspace` is **move-only, copy deleted** (`kernel.hpp`). Two mistakes become
compile errors instead of bugs: copying it would silently duplicate a
`B.cols`-sized buffer inside the hot path, and sharing one between threads would
be a data race on the accumulator.

`Histogram` is move-constructible but **not** copyable, and the move is written
by hand because `std::atomic` is not movable — a move is not a single atomic
step. The header says where it is safe: only at the merge point, after every
worker has been joined. Without it, `PipelineMetrics` (four histograms by value)
could not be returned from `stop_and_join()`.

## `Span<T>` (a C++17 stand-in for `std::span`)

`row_cols(i)` and `row_vals(i)` return a two-word view, not a copy. One type
carries pointer and length together, so they cannot drift apart the way a
pointer-plus-count pair can. The lifetime rule is stated in the header: valid
only while the owning matrix is alive and unmodified. When the project moves to
C++20 the file becomes a one-line alias and nothing else changes.

## `const` correctness

A and B enter the kernel as `const CsrMatrix&`, the workspace as a mutable `&`.
The signature alone says which argument is mutated — which is what makes "share
A and B across all workers, one workspace each" obviously safe in the pipeline.

## Atomics and memory ordering

Three distinct uses, with three different justifications.

**`Histogram::record` — `fetch_add(1, memory_order_relaxed)`.** A counter needs
atomicity, not ordering. No other memory is published through it, and readers
only run after the workers are joined, which is itself an acquire/release edge.
Using `seq_cst` here would add a fence on every request for nothing.
`min`/`max` use a `compare_exchange_weak` loop because there is no `fetch_min`
before C++26; it only spins while a genuinely smaller value is racing.

**The work-stealing deque — one 64-bit word, `compare_exchange_weak(acq_rel)`.**
This is the subtle one. `(cursor, end)` are packed into a single `uint64_t`.
With *two separate atomics*, an owner taking the front item and a thief taking
the back item can both read a non-empty range and both succeed on the **last
remaining row** — the row is then computed twice and the output row is
duplicated. One word and one CAS makes the pair indivisible, so the race cannot
exist. `Parallel.EveryPolicyAndThreadCountMatchesTheSerialResult` asserts that
the total rows processed equals `A.rows`, which is the test that would fail.

**False sharing.** `WorkerState` is `alignas(64)` and padded; the steal deque is
`alignas(64)` with a trailing pad. Without it, two workers incrementing
neighbouring counters bounce one cache line between cores on every request —
invisible in the source, very visible in the throughput.

**Where ordering is deliberately absent:** per-thread result buffers in
`multiply_parallel` need none. Each thread writes to rows no other thread
touches, and `join()` is the release/acquire edge that publishes everything to
the assembling thread.

## Why the queue is *not* lock-free

The queue is a `std::mutex` + `condition_variable`. That is a choice, not an
oversight. It is touched twice per request, whereas the histogram is written by
every worker on every request — so the lock-free work went where the contention
is. A blocking queue also gives two things a lock-free ring does not: a consumer
that **sleeps** instead of spinning (spinning burns a core the kernel wants) and
a clean shutdown handshake. Its cost appears in the measured `queue_ns`, so the
decision is visible in the results rather than argued about.

## Bounded, not unbounded

`RequestQueue` has a fixed capacity and `try_push` returns false when full. An
unbounded queue converts overload into unbounded latency and then into an OOM
kill. The drop count is a reported metric, not an error path.

## Templates and dispatch

The accumulator variants are plain functions selected by a `switch` on an enum,
once per output row — not virtual calls per update, and not templates
instantiated per call site. The branch is outside the inner loop, so it costs
nothing measurable while keeping one binary that can sweep every variant in a
single run.
