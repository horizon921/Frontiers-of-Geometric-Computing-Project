#!/usr/bin/env bash
set -e
REPO=/mnt/home/huangrunzhong/code/PKU/FGC-project
cd "$REPO"
NAME="$1"; CONFIG="$2"; EPOCHS="${3:-400}"; WORKERS="${4:-16}"
echo "=== ACP train: name=$NAME config=$CONFIG epochs=$EPOCHS host=$(hostname) ==="
nvidia-smi -L | head -1
PYTHONPATH=src ./.venv/bin/python -m foar.train --config "$CONFIG" \
  --set name="$NAME" epochs="$EPOCHS" num_workers="$WORKERS" device=cuda
echo "=== TRAIN_DONE $NAME ==="
