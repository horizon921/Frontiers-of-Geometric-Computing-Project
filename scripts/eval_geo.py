"""Evaluate the tokenizer-free leaf-geometry head: in the reconstruction setting
(give real coarse up to depth D-1, predict the finest occupancy + per-leaf
normal/displacement), compare surface fidelity (paired Chamfer to the true input
surface) of (a) blocky voxel-center points vs (b) predicted sub-voxel oriented
points. Lower CD = sharper surface.

Usage: CUDA_VISIBLE_DEVICES=0 uv run python scripts/eval_geo.py \
    --ckpt experiments/foar_hybrid_geo/ckpt.pt --n 200
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from foar.config import Config  # noqa: E402
from foar.train import build_model  # noqa: E402
from foar.data import shapenetpart as sp  # noqa: E402
from foar.data.octree_dataset import collate_octrees  # noqa: E402
from foar import octree_utils as ou  # noqa: E402
from foar import eval_metrics as em  # noqa: E402

DATA_ROOT = os.path.join(os.path.dirname(__file__), "..", "data", "raw",
                         "shapenetcore_partanno_segmentation_benchmark_v0_normal")


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--K", type=int, default=5, help="give real coarse up to depth K; reconstruct D")
    args = ap.parse_args()
    device = "cuda"
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = Config(**{k: v for k, v in ck["cfg"].items() if k in Config().__dataclass_fields__})
    model = build_model(cfg).to(device); model.load_state_dict(ck["model"]); model.eval()
    name = os.path.basename(os.path.dirname(args.ckpt))
    D = cfg.depth
    paths = sp.load_split(DATA_ROOT, split="val")[:args.n]

    vox, sub, raw = [], [], []
    for s in range(0, len(paths), args.bs):
        octs, raws = [], []
        for p in paths[s:s + args.bs]:
            xyz, nr = sp.load_pointcloud(p); xyz = sp.normalize(xyz)
            octs.append(ou.build_octree(xyz, nr, D, cfg.full_depth))
            ri = np.random.default_rng(0).choice(len(xyz), 2048, replace=len(xyz) < 2048)
            raws.append(xyz[ri].astype(np.float32))
        real = collate_octrees(octs).to(device)
        gen = model.generate_sr(real, start_depth=args.K, temperature=0.7)
        for i in range(real.batch_size):
            vox.append(ou.octree_to_points(gen, D, 2048, batch_idx=i, seed=i))
            feat = gen.features[D]
            pos, _ = ou.leaves_to_oriented_points(gen, D, feat, batch_idx=i)
            idx = np.random.default_rng(i).choice(len(pos), 2048, replace=len(pos) < 2048)
            sub.append(pos[idx].astype(np.float32))
        raw.extend(raws)
    vox, sub, raw = np.stack(vox), np.stack(sub), np.stack(raw)
    cd_vox = em.paired_chamfer(vox, raw, device=device)
    cd_sub = em.paired_chamfer(sub, raw, device=device)
    res = {"name": name, "K": args.K,
           "CD_voxel_center_x1e3": round(cd_vox * 1e3, 4),
           "CD_subvoxel_geo_x1e3": round(cd_sub * 1e3, 4),
           "improvement_pct": round((1 - cd_sub / cd_vox) * 100, 1)}
    print(json.dumps(res, indent=2))
    json.dump(res, open(os.path.join(os.path.dirname(args.ckpt), "geo_eval.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
