#!/usr/bin/env bash
set -e
echo "=== ACP node: $(hostname) ==="
nvidia-smi -L || true
REPO=/mnt/home/huangrunzhong/code/PKU/FGC-project
cd "$REPO"
echo "=== verify our .venv torch + ocnn ==="
PYTHONPATH=src ./.venv/bin/python - <<'PY'
import torch, ocnn
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
a = torch.randn(2048, 2048, device="cuda"); print("matmul ok", float((a@a).mean()))
from ocnn.octree import Octree, Points
import torch.nn.functional as F
p = Points(torch.rand(500,3)*1.8-0.9, F.normalize(torch.randn(500,3), dim=1))
o = Octree(5,2); o.build_octree(p); print("ocnn octree ok, leaves", int(o.nnum_nempty[5]))
PY
echo "=== 1-epoch FOAR training smoke ==="
PYTHONPATH=src ./.venv/bin/python -m foar.train --config configs/foar_d6.yaml \
  --set name=_acp_smoke epochs=1 num_workers=8 log_interval=20
echo "=== SMOKE_OK ==="
