"""Correctness gate: overfit K airplanes; teacher-forced occupancy accuracy must
climb to ~1.0 and generation must materialize non-degenerate octrees.

Usage: uv run python scripts/overfit.py --model foar --k 4 --steps 600 --depth 6
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from foar.data import shapenetpart as sp  # noqa: E402
from foar.data.octree_dataset import collate_octrees  # noqa: E402
from foar import octree_utils as ou  # noqa: E402
from foar.models.flat_baseline import FlatAR  # noqa: E402
from foar.models.foar import FOAR  # noqa: E402

DATA_ROOT = os.path.join(os.path.dirname(__file__), "..", "data", "raw",
                         "shapenetcore_partanno_segmentation_benchmark_v0_normal")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="foar", choices=["foar", "flat"])
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--full_depth", type=int, default=2)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--out", default="experiments/overfit")
    args = ap.parse_args()
    device = "cuda"
    base = args.full_depth - 1
    os.makedirs(args.out, exist_ok=True)

    paths = sp.load_split(DATA_ROOT, split="train")[:args.k]
    octs = []
    for p in paths:
        xyz, nrm = sp.load_pointcloud(p)
        xyz = sp.normalize(xyz)
        octs.append(ou.build_octree(xyz, nrm, args.depth, args.full_depth))
    octree = collate_octrees(octs).to(device)

    common = dict(dim=args.dim, layers=args.layers, heads=8,
                  base_depth=base, depth=args.depth)
    model = (FOAR(**common) if args.model == "foar" else FlatAR(**common)).to(device)
    nparams = sum(p.numel() for p in model.parameters())
    print(f"model={args.model} params={nparams/1e6:.2f}M k={args.k} depth={args.depth}",
          flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.0)

    t0 = time.time()
    model.train()
    for step in range(args.steps):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(octree)
        opt.zero_grad(set_to_none=True)
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        opt.step()
        if (step + 1) % 50 == 0:
            print(f"step {step+1:4d} loss {out['loss'].item():.4f} "
                  f"acc {out['acc'].item():.4f} {(time.time()-t0):.0f}s", flush=True)

    # generation
    model.eval()
    gen = model.generate(batch_size=args.k, device=device, temperature=0.7)
    gen_counts = [int(gen.nnum_nempty[d]) for d in range(args.depth + 1)]
    print("generated nnum_nempty per depth:", gen_counts, flush=True)
    # save GT + generated point clouds for visual inspection
    ref = np.stack([ou.octree_to_points(o.to(device), args.depth, 2048, seed=0)
                    for o in octs])
    gens = []
    for b in range(args.k):
        # extract single-shape octree points: regenerate per-sample to isolate
        g1 = model.generate(batch_size=1, device=device, temperature=0.7)
        gens.append(ou.octree_to_points(g1, args.depth, 2048, seed=b))
    gens = np.stack(gens)
    np.savez(os.path.join(args.out, f"{args.model}_overfit.npz"), ref=ref, gen=gens)
    print(f"final acc {out['acc'].item():.4f}; saved samples to {args.out}", flush=True)
    print("GATE:", "PASS" if out["acc"].item() > 0.9 and gen_counts[-1] > 0 else "FAIL",
          flush=True)


if __name__ == "__main__":
    main()
