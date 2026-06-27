"""Render a grid of point clouds from an npz with arrays of shape (K,N,3).

Usage: uv run python scripts/viz_points.py experiments/overfit/foar_overfit.npz out.png
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render(npz_path, out_png, keys=("ref", "gen"), elev=20, azim=-60):
    d = np.load(npz_path)
    keys = [k for k in keys if k in d]
    arrs = {k: d[k] for k in keys}
    K = max(a.shape[0] for a in arrs.values())
    rows = len(keys)
    fig = plt.figure(figsize=(3 * K, 3 * rows))
    for r, k in enumerate(keys):
        a = arrs[k]
        for j in range(a.shape[0]):
            ax = fig.add_subplot(rows, K, r * K + j + 1, projection="3d")
            p = a[j]
            ax.scatter(p[:, 0], p[:, 2], p[:, 1], s=1.2, c=p[:, 1], cmap="viridis")
            ax.set_title(f"{k}[{j}]", fontsize=8)
            ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_zlim(-1, 1)
            ax.set_axis_off()
            ax.view_init(elev=elev, azim=azim)
    plt.tight_layout()
    plt.savefig(out_png, dpi=110)
    print("saved", out_png)


if __name__ == "__main__":
    render(sys.argv[1], sys.argv[2])
