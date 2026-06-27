#!/usr/bin/env bash
# Sweep-eval every trained checkpoint (auto ref by depth), then efficiency + figures + collect.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src
GPU="${1:-0}"
for d in experiments/*/ckpt.pt; do
  name=$(basename "$(dirname "$d")")
  [ "$name" = "overfit" ] && continue
  echo "=== eval $name ==="
  CUDA_VISIBLE_DEVICES=$GPU uv run python scripts/sweep_eval.py --ckpt "$d" --n 391 || echo "eval $name FAILED"
done
CUDA_VISIBLE_DEVICES=$GPU uv run python scripts/benchmark_efficiency.py || true
uv run python scripts/make_sample_figures.py || true
uv run python scripts/collect_results.py
