"""Preprocess ShapeNetPart airplane .txt -> normalized .npy point clouds (fast load).

Usage:
    uv run python scripts/prepare_data.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from foar.data import shapenetpart as sp  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
DATA_ROOT = os.path.join(
    ROOT, "data", "raw", "shapenetcore_partanno_segmentation_benchmark_v0_normal")
CACHE = os.path.join(ROOT, "data", "cache", "airplane")


def main():
    for split in ["train", "val", "test"]:
        out = os.path.join(CACHE, split)
        os.makedirs(out, exist_ok=True)
        paths = sp.load_split(DATA_ROOT, split=split)
        n = 0
        for p in paths:
            sid = os.path.splitext(os.path.basename(p))[0]
            dst = os.path.join(out, sid + ".npy")
            if os.path.exists(dst):
                n += 1
                continue
            xyz, nrm = sp.load_pointcloud(p)
            xyz = sp.normalize(xyz)
            arr = np.concatenate([xyz, nrm], axis=1).astype(np.float32)
            np.save(dst, arr)
            n += 1
        print(f"{split}: cached {n} shapes -> {out}", flush=True)


if __name__ == "__main__":
    main()
