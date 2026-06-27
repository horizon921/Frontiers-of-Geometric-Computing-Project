#!/usr/bin/env bash
# Full reproduction pipeline for FOAR vs Flat-AR on ShapeNet airplane.
# Assumes: data prepared (scripts/prepare_data.py), reference built (build_reference.py).
set -e
cd "$(dirname "$0")/.."
export PYTHONPATH=src

# 1) Data
uv run python scripts/prepare_data.py
uv run python scripts/build_reference.py --split val --depth 6
uv run python scripts/build_reference.py --split test --depth 6

# 2) Train main models (one per GPU)
CUDA_VISIBLE_DEVICES=0 uv run python -m foar.train --config configs/foar_d6.yaml --set epochs=400 &
CUDA_VISIBLE_DEVICES=1 uv run python -m foar.train --config configs/flat_d6.yaml --set epochs=400 &
wait

# 3) Ablations (FOAR variants, 250 epochs)
for cfg in foar_noglobal foar_noguide foar_neighbors foar_noshare foar_local; do
  CUDA_VISIBLE_DEVICES=0 uv run python -m foar.train --config configs/ablations/$cfg.yaml
done

# 4) Sample + evaluate every model
for name in foar_d6 flat_d6 foar_noglobal foar_noguide foar_neighbors foar_noshare foar_local; do
  uv run python -m foar.sample --ckpt experiments/$name/ckpt.pt --n 391 \
      --out experiments/$name --temperature 1.0
  uv run python scripts/evaluate.py --gen experiments/$name/samples.npz \
      --ref data/cache/ref_d6_val.npz --name $name
done

# 5) Efficiency benchmark + results table
CUDA_VISIBLE_DEVICES=0 uv run python scripts/benchmark_efficiency.py
uv run python scripts/collect_results.py
