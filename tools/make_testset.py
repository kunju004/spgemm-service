#!/usr/bin/env python3
"""Generate the correctness-gate test set and (optionally) the benchmark set.

Every reference product C = A @ B is computed by scipy.sparse and written next to
its inputs in Matrix Market format with %.17g, so the C++ tests can compare
without needing Python at test time.

Committed set  (tests/data):  small, seeded, integer-valued where noted.
  * integer-valued cases (exact=1): every product and every partial sum is an
    integer below 2**53, so the result is independent of summation order and
    the C++ output must equal scipy's EXACTLY (structure and values).
  * real-valued case (exact=0): compared with a tight relative tolerance,
    because scipy's wheel may be built with fused multiply-add on some platforms.

Benchmark set (bench_data, git-ignored, regenerated on demand with --bench):
  uniform_20k   : 20000 x 20000, ~400k nnz, uniform random pattern
  powerlaw_20k  : 20000 x 20000, ~400k nnz, Pareto row lengths + skewed column
                  popularity (a few very heavy rows - the load-imbalance case)
Seeds are fixed; rerunning reproduces the files bit for bit.
"""
import argparse, os, sys
import numpy as np
import scipy.sparse as sp
import scipy.io


def write_mtx(path, m):
    m = sp.coo_matrix(m)
    order = np.lexsort((m.col, m.row))
    with open(path, "w") as f:
        f.write("%%MatrixMarket matrix coordinate real general\n")
        f.write(f"{m.shape[0]} {m.shape[1]} {m.nnz}\n")
        for r, c, v in zip(m.row[order], m.col[order], m.data[order]):
            f.write(f"{r + 1} {c + 1} {float(v):.17g}\n")


def uniform(rng, m, n, nnz, values="int"):
    flat = rng.choice(m * n, size=nnz, replace=False)
    r, c = np.divmod(flat, n)
    return sp.csr_matrix((make_vals(rng, nnz, values), (r, c)), shape=(m, n))


def powerlaw(rng, m, n, nnz, alpha=1.3, pop=0.7, values="int"):
    """Pareto row lengths scaled to ~nnz; columns drawn from a skewed popularity."""
    raw = rng.pareto(alpha, m) + 1.0
    lens = np.minimum(np.floor(raw * (nnz / raw.sum())).astype(np.int64), n)
    weights = 1.0 / np.arange(1, n + 1) ** pop
    rng.shuffle(weights)
    cdf = np.cumsum(weights / weights.sum())
    rows, cols = [], []
    for i, L in enumerate(lens):
        if L == 0:
            continue
        cs = np.unique(np.searchsorted(cdf, rng.random(L)).clip(0, n - 1))
        rows.append(np.full(cs.size, i)); cols.append(cs)
    r, c = np.concatenate(rows), np.concatenate(cols)
    return sp.csr_matrix((make_vals(rng, r.size, values), (r, c)), shape=(m, n))


def make_vals(rng, k, kind):
    if kind == "int":
        return rng.integers(1, 10, k).astype(np.float64)
    if kind == "signed":
        v = rng.integers(-2, 3, k).astype(np.float64)
        v[v == 0] = 1.0
        return v
    return rng.standard_normal(k)


def emit(outdir, name, A, B, exact, manifest):
    C = (A @ B).tocsr()
    C.sort_indices()
    for suffix, M in (("A", A), ("B", B), ("C", C)):
        write_mtx(os.path.join(outdir, f"{name}_{suffix}.mtx"), M)
    manifest.append(f"{name},{name}_A.mtx,{name}_B.mtx,{name}_C.mtx,{1 if exact else 0}")
    print(f"  {name:14s} A {A.shape} nnz={A.nnz:<7d} B {B.shape} nnz={B.nnz:<7d} C nnz={C.nnz}")


def graph_case(outdir, gdir, name, fname, manifest):
    A = scipy.io.mmread(os.path.join(gdir, fname)).tocsr()
    A.sort_indices()
    C = (A @ A).tocsr()
    C.sort_indices()
    # inputs are the original .mtx files (symmetric storage) - only C is new
    write_mtx(os.path.join(outdir, f"{name}_C.mtx"), C)
    manifest.append(f"{name},../../data/graphs/{fname},../../data/graphs/{fname},{name}_C.mtx,1")
    print(f"  {name:14s} A {A.shape} nnz={A.nnz:<7d} (A*A) C nnz={C.nnz}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tests/data")
    ap.add_argument("--graphs", default="data/graphs")
    ap.add_argument("--bench", action="store_true", help="also write the benchmark set")
    ap.add_argument("--bench-out", default="bench_data")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    man = ["name,a,b,c,exact"]
    print("correctness set ->", a.out)
    rng = np.random.default_rng(20261121)
    emit(a.out, "uniform_int", uniform(rng, 1200, 1200, 6000), uniform(rng, 1200, 1200, 6000), True, man)
    emit(a.out, "powerlaw_int", powerlaw(rng, 1500, 1500, 6000), powerlaw(rng, 1500, 1500, 6000), True, man)
    emit(a.out, "rect_int", uniform(rng, 300, 500, 3000), uniform(rng, 500, 200, 2500), True, man)
    emit(a.out, "cancel_int", uniform(rng, 60, 60, 900, "signed"), uniform(rng, 60, 60, 900, "signed"), True, man)
    emit(a.out, "real_uniform", uniform(rng, 1000, 1000, 5000, "real"), uniform(rng, 1000, 1000, 5000, "real"), False, man)
    for name, fname in (("karate_AA", "karate_club.mtx"), ("lesmis_AA", "les_miserables.mtx"), ("davis_AA", "davis_southern_women.mtx")):
        graph_case(a.out, a.graphs, name, fname, man)
    with open(os.path.join(a.out, "manifest.csv"), "w") as f:
        f.write("\n".join(man) + "\n")

    if a.bench:
        os.makedirs(a.bench_out, exist_ok=True)
        print("benchmark set ->", a.bench_out)
        rng = np.random.default_rng(20261209)
        for name, gen in (("uniform_20k", uniform), ("powerlaw_20k", powerlaw)):
            A = gen(rng, 20000, 20000, 400000)
            B = gen(rng, 20000, 20000, 400000)
            write_mtx(os.path.join(a.bench_out, f"{name}_A.mtx"), A)
            write_mtx(os.path.join(a.bench_out, f"{name}_B.mtx"), B)
            print(f"  {name:14s} nnz A={A.nnz} B={B.nnz}")


if __name__ == "__main__":
    sys.exit(main())
