#!/usr/bin/env bash
# Autonomous downstream pipeline: waits for the two main trainings, then runs
# sweep-eval, ablations (split across both GPUs), efficiency benchmark, figures,
# and results aggregation. Launch in background AFTER the two main trainings start.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src
L=experiments/logs; mkdir -p "$L"

wait_done(){ echo "[pipe] waiting on $1"; while ! grep -q "^done in" "$1" 2>/dev/null; do sleep 60; done; echo "[pipe] $1 finished"; }
sweep(){ CUDA_VISIBLE_DEVICES=$1 uv run python scripts/sweep_eval.py --ckpt experiments/$2/ckpt.pt --ref data/cache/ref_d6_val.npz --n 391 > "$L/eval_$2.out" 2>&1; echo "[pipe] eval $2 done"; }
trn(){ CUDA_VISIBLE_DEVICES=$1 uv run python -m foar.train --config configs/ablations/$2.yaml > "$L/$2.out" 2>&1; echo "[pipe] train $2 done"; }

# ---- GPU1 branch: flat finishes first; then run half the ablations on GPU1 ----
( wait_done "$L/flat_d6.out"
  sweep 1 flat_d6
  for a in foar_full foar_noglobal foar_local; do trn 1 "$a"; sweep 1 "$a"; done
  touch "$L/.b1_done"
) &

# ---- GPU0 branch: foar finishes later; then the other ablations on GPU0 ----
( wait_done "$L/foar_d6.out"
  sweep 0 foar_d6
  for a in foar_noguide foar_neighbors foar_noshare; do trn 0 "$a"; sweep 0 "$a"; done
  touch "$L/.b0_done"
) &

wait
echo "[pipe] both branches done; efficiency + figures + collect"
CUDA_VISIBLE_DEVICES=0 uv run python scripts/benchmark_efficiency.py > "$L/efficiency.out" 2>&1 || echo "[pipe] efficiency failed"
uv run python scripts/make_sample_figures.py > "$L/figures.out" 2>&1 || echo "[pipe] figures failed"
uv run python scripts/collect_results.py > "$L/collect.out" 2>&1 || echo "[pipe] collect failed"
touch "$L/.pipeline_done"
echo "[pipe] ALL DONE"
