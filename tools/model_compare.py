#!/usr/bin/env python3
"""Stage 5/6 deliverable: measured result vs what SpGEMM Studio predicted.

SpGEMM Studio is an event-driven SIMULATOR: it reports MODELED CYCLES under an
assumed memory model (100-cycle DRAM latency, 32 B/cycle, 16 PEs, shared B-row
cache at 10% of B).  It never measured hardware.  This script puts its published
predictions next to the measurements in results/ and reports the delta per
policy.  Where the model was wrong, that is the finding.

Predictions are hard-coded from the simulator's published results so this script
has no dependency on that repo being checked out; each carries its source.
"""
import json, os, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# --- SpGEMM Studio predictions (modeled cycle reductions vs its own baseline) --
PREDICTED = {
    "heavy_first":   {"gain_pct":  8.20, "source": "20-pair mean, original memory model"},
    "locality":      {"gain_pct":  2.95, "source": "20-pair mean, original memory model"},
    "pinning":       {"gain_pct":  1.54, "source": "20-pair mean, original memory model"},
    "combined":      {"gain_pct":  8.41, "source": "20-pair mean, original memory model"},
    "combined_blocking_io": {"gain_pct": 3.14, "source": "20-pair mean, blocking-I/O variant"},
}
PREDICTED_NOTE = (
    "SpGEMM Studio's gains are reductions in MODELED CYCLES on its own generated "
    "20-pair corpus, not wall-clock on hardware. A direct percentage comparison is "
    "indicative only: different inputs, different machine, no simulated DRAM bottleneck "
    "in a real single-threaded CPU run."
)

def load(p):
    f = os.path.join(HERE, p)
    return json.load(open(f)) if os.path.exists(f) else None

def pct(a, b):
    return 100.0 * (a - b) / a if a else float("nan")

def main():
    out = {"note": PREDICTED_NOTE, "predicted": PREDICTED, "measured": {}, "deltas": []}

    # --- scheduling: heavy_first vs the dynamic baseline, measured -------------
    sc = load("results/stage6/scaling.json")
    if sc:
        best = {}
        for p in sc["points"]:
            key = (p["policy"], p["threads"])
            best[key] = p["time"]["median_ns"]
        threads = sorted({t for (_, t) in best})
        rows = []
        for T in threads:
            base = best.get(("dynamic_chunk", T))
            hv = best.get(("heavy_first", T))
            ws = best.get(("work_stealing", T))
            st = best.get(("static_block", T))
            if not base:
                continue
            rows.append({
                "threads": T,
                "measured_heavy_first_gain_pct": pct(base, hv) if hv else None,
                "measured_work_stealing_gain_pct": pct(base, ws) if ws else None,
                "measured_static_block_gain_pct": pct(base, st) if st else None,
            })
        out["measured"]["scheduling_vs_dynamic_baseline"] = rows
        for r in rows:
            m = r["measured_heavy_first_gain_pct"]
            if m is None:
                continue
            out["deltas"].append({
                "quantity": f"heavy-first gain, {r['threads']} threads",
                "predicted_pct": PREDICTED["heavy_first"]["gain_pct"],
                "measured_pct": round(m, 2),
                "delta_pct_points": round(m - PREDICTED["heavy_first"]["gain_pct"], 2),
            })

    # --- cache blocking: measured optimum vs the model's cache assumption ------
    bl = load("results/stage5/blocking.json")
    if bl:
        sig = bl.get("gain_is_significant", False)
        measured = round(bl["best_gain_vs_unblocked_pct"], 2) if sig else 0.0
        out["measured"]["blocking"] = {
            "best_blocked_width": bl.get("best_blocked_width"),
            "raw_gain_vs_unblocked_pct": round(bl["best_gain_vs_unblocked_pct"], 2),
            "blocking_path_overhead_pct": round(bl.get("blocking_path_overhead_pct", 0.0), 2),
            "gain_is_significant": sig,
            "b_cols": bl["config"]["b_cols"],
        }
        out["deltas"].append({
            "quantity": "benefit of bounding the B-row/accumulator working set",
            "predicted_pct": PREDICTED["combined"]["gain_pct"],
            "measured_pct": measured,
            "delta_pct_points": round(measured - PREDICTED["combined"]["gain_pct"], 2),
            "measured_note": ("significant" if sig else
                              "NOT significant: the 95% CIs of the blocked and unblocked medians overlap, so the measured benefit is recorded as 0"),
            "caveat": "simulator modeled a shared B-row cache with a serialized DRAM service; "
                      "a real single-threaded core has neither",
        })

    # --- queue policies -------------------------------------------------------
    po = load("results/stage6/policies.json")
    if po:
        out["measured"]["queue_policies"] = [
            {"policy": r["policy"], "throughput_rps": round(r["throughput_rps"], 1),
             "p99_us": round(r["total_latency"]["p99_ns"] / 1e3, 1),
             "slo_breach_high_pct": round(100 * r["slo_by_priority"][0]["breach_rate"], 2),
             "slo_breach_normal_pct": round(100 * r["slo_by_priority"][1]["breach_rate"], 2)}
            for r in po["runs"]]

    eg = load("results/stage8/eigen_baseline.json")
    if eg:
        out["measured"]["eigen_baseline"] = [
            {"case": c["name"], "ours_ms": round(c["ours_ms"], 3), "eigen_ms": round(c["eigen_ms"], 3),
             "speedup_vs_eigen": round(c["speedup_vs_eigen"], 3), "results_agree": c["results_agree"]}
            for c in eg["cases"]]

    os.makedirs(os.path.join(HERE, "results/stage8"), exist_ok=True)
    path = os.path.join(HERE, "results/stage8/model_vs_measured.json")
    json.dump(out, open(path, "w"), indent=2)
    print(f"wrote {path}")
    for d in out["deltas"]:
        print(f"  {d['quantity']:45s} predicted {d['predicted_pct']:6.2f}%  measured {d['measured_pct']:7.2f}%  "
              f"delta {d['delta_pct_points']:+7.2f} pp")
    return 0

if __name__ == "__main__":
    sys.exit(main())
