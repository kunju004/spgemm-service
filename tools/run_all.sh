#!/usr/bin/env bash
# Stage 8: one command reproduces every number in results/.
#   tools/run_all.sh [build_dir]
set -euo pipefail
cd "$(dirname "$0")/.."
B="${1:-build}"
[ -x "$B/spgemm_bench" ] || { cmake -S . -B "$B" -DCMAKE_BUILD_TYPE=Release; cmake --build "$B" --parallel; }
command -v python3 >/dev/null && [ -d bench_data ] || python3 tools/make_testset.py --bench
mkdir -p results/stage{1,2,3,4,5,6,7,8}

echo "== correctness gate =="; ctest --test-dir "$B" --output-on-failure

D=data/graphs/uci_digits_knn12_binary.mtx
K=data/graphs/karate_club.mtx
L=data/graphs/les_miserables.mtx

echo "== stage 1: single-request baseline =="
"$B/bench_stage1" --trials 1000 --warmup 20 --pin 0 \
  --json results/stage1/stage1.json --csv results/stage1/stage1.csv --samples results/stage1/samples.csv \
  uniform_20k=bench_data/uniform_20k_A.mtx,bench_data/uniform_20k_B.mtx \
  powerlaw_20k=bench_data/powerlaw_20k_A.mtx,bench_data/powerlaw_20k_B.mtx \
  digits_AA=$D karate_AA=$K

echo "== stage 2: pipeline =="
"$B/spgemm_bench" pipeline --threads 2 --requests 600 --rate 150 --queue 256 \
  --json results/stage2/pipeline.json --csv results/stage2/pipeline.csv digits_AA=$D

echo "== stage 3: load curve =="
"$B/spgemm_bench" loadcurve --threads 2 --seconds 1.5 --queue 512 --rates 25,50,100,200,400,800,1600 \
  --json results/stage3/loadcurve.json --csv results/stage3/loadcurve.csv lesmis_AA=$L

echo "== stage 4: accumulators =="
"$B/spgemm_bench" accumulators --n 2000 --per_row 1,2,4,8,16,32 --trials 30 \
  --json results/stage4/accumulators.json --csv results/stage4/accumulators.csv
"$B/spgemm_bench" accumulators --n 2000 --per_row 1,2,4,8,16,32 --powerlaw --trials 30 \
  --json results/stage4/accumulators_powerlaw.json --csv results/stage4/accumulators_powerlaw.csv

echo "== stage 5: blocking =="
"$B/spgemm_bench" blocking --widths 0,64,256,1024,4096,16384 --trials 30 \
  --json results/stage5/blocking.json --csv results/stage5/blocking.csv digits_AA=$D
"$B/spgemm_bench" blocking --widths 0,256,1024,4096,20000 --trials 30 \
  --json results/stage5/blocking_powerlaw.json --csv results/stage5/blocking_powerlaw.csv \
  powerlaw_20k=bench_data/powerlaw_20k_A.mtx,bench_data/powerlaw_20k_B.mtx

echo "== stage 6: thread scaling =="
"$B/spgemm_bench" scaling --threads 1,2,4,8,16 --trials 30 \
  --json results/stage6/scaling.json --csv results/stage6/scaling.csv digits_AA=$D
"$B/spgemm_bench" scaling --threads 1,2,4,8 --trials 30 \
  --json results/stage6/scaling_powerlaw.json --csv results/stage6/scaling_powerlaw.csv \
  powerlaw_20k=bench_data/powerlaw_20k_A.mtx,bench_data/powerlaw_20k_B.mtx

echo "== stage 6: queue policies =="
"$B/spgemm_bench" policies --threads 2 --seconds 2 --queue 512 \
  --json results/stage6/policies.json --csv results/stage6/policies.csv big=$D small=$L

echo "== stage 7: memory =="
"$B/spgemm_bench" memory --trials 30 --json results/stage7/memory.json --csv results/stage7/memory.csv digits_AA=$D

echo "== stage 8: Eigen baseline =="
if [ -x "$B/bench_eigen" ]; then
  "$B/bench_eigen" --trials 30 --json results/stage8/eigen_baseline.json --csv results/stage8/eigen_baseline.csv \
    digits_AA=$D lesmis_AA=$L powerlaw_20k=bench_data/powerlaw_20k_A.mtx,bench_data/powerlaw_20k_B.mtx
else
  echo "Eigen not available in this build: baseline NOT MEASURED (not estimated)."
fi

echo "== model comparison vs SpGEMM Studio =="
python3 tools/model_compare.py || echo "(skipped)"
echo "done -> results/"
