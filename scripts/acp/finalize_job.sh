#!/usr/bin/env bash
set -u
REPO=/mnt/home/huangrunzhong/code/PKU/FGC-project
cd "$REPO"
export PYTHONPATH=src
PY=./.venv/bin/python
MODELS="foar_d6 flat_d6 foar_d5 flat_d5 foar_full foar_noglobal foar_noguide foar_neighbors foar_noshare foar_local"
echo "=== finalize on $(hostname); waiting for all trainings ==="
for m in $MODELS; do
  while ! grep -q "^done in" "experiments/$m/train.log" 2>/dev/null; do sleep 60; done
  echo "[finalize] $m training done"
done
echo "=== all trainings done; sweep-eval each ==="
for m in $MODELS; do
  echo "--- eval $m ---"
  $PY scripts/sweep_eval.py --ckpt "experiments/$m/ckpt.pt" --n 391 2>&1 | tail -3 || echo "eval $m FAILED"
done
echo "=== figures + collect ==="
$PY scripts/make_sample_figures.py 2>&1 | tail -3 || true
$PY scripts/collect_results.py 2>&1 | tail -40 || true
echo "=== FINALIZE_DONE ==="
