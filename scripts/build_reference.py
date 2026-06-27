"""Build the evaluation reference set: val/test airplanes -> octree-voxelized
2048-point clouds (same extraction as generated samples, for a fair comparison).

Usage: uv run python scripts/build_reference.py --split val --depth 6
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from foar.data import shapenetpart as sp  # noqa: E402
from foar import octree_utils as ou  # noqa: E402

DATA_ROOT = os.path.join(os.path.dirname(__file__), "..", "data", "raw",
                         "shapenetcore_partanno_segmentation_benchmark_v0_normal")
CACHE = os.path.join(os.path.dirname(__file__), "..", "data", "cache")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--full_depth", type=int, default=2)
    ap.add_argument("--n", type=int, default=2048)
    args = ap.parse_args()
    paths = sp.load_split(DATA_ROOT, split=args.split)
    pts = []
    for k, p in enumerate(paths):
        xyz, nrm = sp.load_pointcloud(p)
        xyz = sp.normalize(xyz)
        oct = ou.build_octree(xyz, nrm, args.depth, args.full_depth)
        pts.append(ou.octree_to_points_clean(oct, args.depth, args.n, seed=k))
    pts = np.stack(pts)
    out = os.path.join(CACHE, f"ref_d{args.depth}_{args.split}.npz")
    np.savez(out, ref=pts)
    print(f"{args.split}: {len(pts)} reference clouds (depth {args.depth}) -> {out}",
          flush=True)


if __name__ == "__main__":
    main()
