"""Efficiency benchmark: FOAR vs Flat forward+backward memory/time and the
per-shape token/attention cost, across octree depths. Demonstrates P2 (FOAR's
recursion never serializes the tree -> cost scales with active nodes, not L^2).

Usage: CUDA_VISIBLE_DEVICES=0 uv run python scripts/benchmark_efficiency.py
"""
import argparse
import json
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


def make_batch(depth, full_depth, bs, device):
    paths = sp.load_split(DATA_ROOT, split="train")[:bs]
    octs = []
    for p in paths:
        xyz, nrm = sp.load_pointcloud(p)
        xyz = sp.normalize(xyz)
        octs.append(ou.build_octree(xyz, nrm, depth, full_depth))
    return collate_octrees(octs).to(device)


def bench_one(Model, kw, octree, device, iters=5):
    model = Model(**kw).to(device)
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    torch.cuda.reset_peak_memory_stats(device)
    # warmup
    for _ in range(2):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(octree)["loss"]
        opt.zero_grad(); loss.backward(); opt.step()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(iters):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(octree)["loss"]
        opt.zero_grad(); loss.backward(); opt.step()
    torch.cuda.synchronize()
    dt = (time.time() - t0) / iters
    peak = torch.cuda.max_memory_allocated(device) / 1e9
    del model, opt
    torch.cuda.empty_cache()
    return params, dt, peak


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--depths", type=int, nargs="*", default=[5, 6, 7])
    ap.add_argument("--full_depth", type=int, default=2)
    ap.add_argument("--out", default="experiments/efficiency.json")
    args = ap.parse_args()
    device = "cuda"
    rows = []
    for depth in args.depths:
        octree = make_batch(depth, args.full_depth, args.bs, device)
        base = args.full_depth - 1
        # token / parent counts (per batch)
        n_parents = sum(int(octree.nnum_nempty[d]) for d in range(base, depth))
        common = dict(dim=256, layers=8, heads=8, base_depth=base, depth=depth)
        for name, Model, kw in [
            ("flat", FlatAR, common),
            ("foar", FOAR, dict(common, share_weights=True, use_global=True,
                                use_guiding=True, use_checkpoint=True)),
        ]:
            try:
                p, dt, peak = bench_one(Model, kw, octree, device)
                rows.append(dict(model=name, depth=depth, bs=args.bs,
                                 params_M=round(p / 1e6, 2), sec_per_step=round(dt, 4),
                                 peak_GB=round(peak, 2), n_parent_tokens=n_parents))
                print(rows[-1], flush=True)
            except RuntimeError as e:
                rows.append(dict(model=name, depth=depth, bs=args.bs,
                                 error=str(e)[:80], n_parent_tokens=n_parents))
                print(rows[-1], flush=True)
                torch.cuda.empty_cache()
    json.dump(rows, open(args.out, "w"), indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
