"""Super-resolution / completion eval: given a real coarse octree truncated at depth
K, the model synthesizes fine detail K..D; we score paired (per-shape) fidelity to
the SAME shape's full octree. Sweeps K. Zero-shot on trained checkpoints.

Usage: CUDA_VISIBLE_DEVICES=0 uv run python scripts/eval_sr.py \
    --ckpt experiments/foar_hybrid/ckpt.pt --Ks 2 3 4 5 --n 200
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
    ap.add_argument("--Ks", type=int, nargs="*", default=[2, 3, 4, 5])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--tau", type=float, default=0.03)
    args = ap.parse_args()
    device = "cuda"
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = Config(**{k: v for k, v in ck["cfg"].items()
                    if k in Config().__dataclass_fields__})
    model = build_model(cfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    name = os.path.basename(os.path.dirname(args.ckpt))
    D = cfg.depth

    paths = sp.load_split(DATA_ROOT, split="val")[:args.n]
    results = {}
    for K in args.Ks:
        cds, fss, gen_all, gt_all = [], [], [], []
        for s in range(0, len(paths), args.bs):
            octs = []
            for p in paths[s:s + args.bs]:
                xyz, nrm = sp.load_pointcloud(p)
                octs.append(ou.build_octree(sp.normalize(xyz), nrm, D, cfg.full_depth))
            real = collate_octrees(octs).to(device)
            gen = model.generate_sr(real, start_depth=K, temperature=args.temperature)
            g = ou.octree_points_all(gen, D, 2048, seed=s)
            r = ou.octree_points_all(real, D, 2048, seed=s)
            gen_all.append(g); gt_all.append(r)
        gen_all = np.concatenate(gen_all); gt_all = np.concatenate(gt_all)
        cd = em.paired_chamfer(gen_all, gt_all, device=device)
        fs = em.fscore(gen_all, gt_all, tau=args.tau, device=device)
        results[K] = {"paired_CD": cd, "Fscore": fs}
        print(f"{name} K={K}: paired-CD {cd*1e3:.3f}(x1e-3)  F@{args.tau} {fs*100:.1f}",
              flush=True)
    out = os.path.join(os.path.dirname(args.ckpt), "sr_eval.json")
    json.dump({"name": name, "results": results}, open(out, "w"), indent=2)
    print("saved", out)


if __name__ == "__main__":
    main()
