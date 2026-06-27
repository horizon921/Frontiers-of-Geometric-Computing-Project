"""Qualitative figures: reference vs flat vs FOAR sample grid; and FOAR coarse-to-fine
recursion. Uses the best-temperature samples saved by sweep_eval.

Usage: uv run python scripts/make_sample_figures.py
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
OUT = os.path.join(os.path.dirname(__file__), "..", "report", "figures")
EXP = os.path.join(os.path.dirname(__file__), "..", "experiments")
REF = os.path.join(os.path.dirname(__file__), "..", "data", "cache", "ref_d6_val.npz")
os.makedirs(OUT, exist_ok=True)


def _scatter(ax, p):
    ax.scatter(p[:, 0], p[:, 2], p[:, 1], s=0.8, c=p[:, 1], cmap="viridis")
    ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_zlim(-1, 1)
    ax.set_axis_off(); ax.view_init(elev=18, azim=-65)


def comparison(n=8, seed=1):
    rows = [("Reference (val)", np.load(REF)["ref"])]
    for name, label in [("flat_d6", "Flat-AR baseline"), ("foar_d6", "FOAR (ours)")]:
        f = os.path.join(EXP, name, "samples.npz")
        if os.path.exists(f):
            rows.append((label, np.load(f)["gen"]))
    rng = np.random.default_rng(seed)
    fig = plt.figure(figsize=(2.0 * n, 2.1 * len(rows)))
    for r, (label, arr) in enumerate(rows):
        idx = rng.choice(len(arr), n, replace=False)
        for j in range(n):
            ax = fig.add_subplot(len(rows), n, r * n + j + 1, projection="3d")
            _scatter(ax, arr[idx[j]])
            if j == 0:
                ax.text2D(-0.1, 0.5, label, transform=ax.transAxes, rotation=90,
                          va="center", fontsize=11)
    plt.tight_layout()
    out = os.path.join(OUT, "samples.png")
    plt.savefig(out, dpi=120, bbox_inches="tight"); plt.close()
    print("saved", out)


def coarse_to_fine(ckpt=None):
    """Render the same FOAR sample truncated at increasing depths."""
    import torch
    from foar.config import Config
    from foar.train import build_model
    from foar import octree_utils as ou
    ckpt = ckpt or os.path.join(EXP, "foar_d6", "ckpt.pt")
    if not os.path.exists(ckpt):
        print("no foar ckpt; skip coarse_to_fine"); return
    ck = torch.load(ckpt, map_location="cuda", weights_only=False)
    cfg = Config(**{k: v for k, v in ck["cfg"].items()
                    if k in Config().__dataclass_fields__})
    model = build_model(cfg).to("cuda"); model.load_state_dict(ck["model"]); model.eval()
    torch.manual_seed(3)
    with torch.no_grad():
        oct = model.generate(batch_size=1, device="cuda", temperature=0.8)
    depths = list(range(cfg.base_depth + 1, cfg.depth + 1))
    fig = plt.figure(figsize=(2.2 * len(depths), 2.4))
    for k, d in enumerate(depths):
        ax = fig.add_subplot(1, len(depths), k + 1, projection="3d")
        p = ou.octree_to_points(oct, d, n=2048, seed=0)
        _scatter(ax, p)
        ax.set_title(f"depth {d}  ($ {2**d}^3 $)", fontsize=9)
    plt.tight_layout()
    out = os.path.join(OUT, "coarse_to_fine.png")
    plt.savefig(out, dpi=120, bbox_inches="tight"); plt.close()
    print("saved", out)


if __name__ == "__main__":
    comparison()
    try:
        coarse_to_fine()
    except Exception as e:
        print("coarse_to_fine skipped:", e)
