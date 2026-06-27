"""Scaling stress test: increase the effective sequence length (batch x per-shape
tokens) until the flat baseline's O(L^2) attention OOMs, while FOAR's O(8^2 . N)
recursion survives. Demonstrates P2 (FOAR scales to regimes flat cannot).

Usage: CUDA_VISIBLE_DEVICES=1 uv run python scripts/benchmark_scaling.py
"""
import argparse
import json
import os
import sys
import time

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
    paths = (sp.load_split(DATA_ROOT, split="train") * 4)[:bs]
    octs = []
    for p in paths:
        xyz, nrm = sp.load_pointcloud(p)
        octs.append(ou.build_octree(sp.normalize(xyz), nrm, depth, full_depth))
    return collate_octrees(octs).to(device)


def try_run(Model, kw, octree, device):
    try:
        model = Model(**kw).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        torch.cuda.reset_peak_memory_stats(device)
        for _ in range(3):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(octree)["loss"]
            opt.zero_grad(); loss.backward(); opt.step()
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(3):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(octree)["loss"]
            opt.zero_grad(); loss.backward(); opt.step()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated(device) / 1e9
        dt = (time.time() - t0) / 3
        del model, opt
        torch.cuda.empty_cache()
        return {"ok": True, "peak_GB": round(peak, 2), "sec_per_step": round(dt, 4)}
    except RuntimeError as e:
        torch.cuda.empty_cache()
        return {"ok": False, "error": "OOM" if "out of memory" in str(e) else str(e)[:60]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=int, default=7)
    ap.add_argument("--full_depth", type=int, default=2)
    ap.add_argument("--batches", type=int, nargs="*", default=[16, 32, 48, 64, 96])
    ap.add_argument("--out", default="experiments/scaling.json")
    args = ap.parse_args()
    device = "cuda"
    base = args.full_depth - 1
    rows = []
    for bs in args.batches:
        octree = make_batch(args.depth, args.full_depth, bs, device)
        L = sum(int(octree.nnum_nempty[d]) for d in range(base, args.depth))
        common = dict(dim=256, layers=8, heads=8, base_depth=base, depth=args.depth)
        flat = try_run(FlatAR, common, octree, device)
        foar = try_run(FOAR, dict(common, share_weights=True, use_global=True,
                                  use_guiding=True, use_checkpoint=True), octree, device)
        row = {"depth": args.depth, "bs": bs, "L_tokens": L, "flat": flat, "foar": foar}
        rows.append(row)
        print(f"bs={bs:3d} L={L:6d} | flat {flat} | foar {foar}", flush=True)
        del octree
        torch.cuda.empty_cache()
    json.dump(rows, open(args.out, "w"), indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
