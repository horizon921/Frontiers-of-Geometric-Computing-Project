"""Generate samples from a trained checkpoint -> point clouds (npz) + meshes + render."""
from __future__ import annotations

import argparse
import os

import numpy as np
import torch

from .config import Config
from .train import build_model
from . import octree_utils as ou


@torch.no_grad()
def sample(ckpt_path: str, n: int, out_dir: str, batch_size: int = 16,
           temperature: float = 1.0, device: str = "cuda", n_meshes: int = 8,
           seed: int = 0):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = Config(**{k: v for k, v in ck["cfg"].items()
                    if k in Config().__dataclass_fields__})
    model = build_model(cfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    os.makedirs(out_dir, exist_ok=True)

    pcs = []
    meshes = []
    torch.manual_seed(seed)
    while len(pcs) < n:
        bs = min(batch_size, n - len(pcs))
        octree = model.generate(batch_size=bs, device=device, temperature=temperature)
        pts = ou.octree_points_all(octree, cfg.depth, n=2048, seed=len(pcs))
        for i in range(bs):
            pcs.append(pts[i])
            if len(meshes) < n_meshes:
                meshes.append(ou.octree_to_mesh(octree, cfg.depth, batch_idx=i))
    pcs = np.stack(pcs[:n])
    np.savez(os.path.join(out_dir, "samples.npz"), gen=pcs)
    print(f"saved {len(pcs)} samples -> {out_dir}/samples.npz", flush=True)

    # export a few meshes
    for i, (v, f) in enumerate(meshes):
        if len(v) == 0:
            continue
        _save_obj(os.path.join(out_dir, f"mesh_{i:02d}.obj"), v, f)
    # a render grid of the first samples
    _render_grid(pcs[:min(16, n)], os.path.join(out_dir, "samples.png"))
    return pcs


def _save_obj(path, verts, faces):
    with open(path, "w") as fh:
        for v in verts:
            fh.write(f"v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}\n")
        for fc in faces:
            fh.write(f"f {fc[0]+1} {fc[1]+1} {fc[2]+1}\n")


def _render_grid(pcs, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    K = len(pcs)
    cols = min(8, K)
    rows = (K + cols - 1) // cols
    fig = plt.figure(figsize=(2.4 * cols, 2.4 * rows))
    for j in range(K):
        ax = fig.add_subplot(rows, cols, j + 1, projection="3d")
        p = pcs[j]
        ax.scatter(p[:, 0], p[:, 2], p[:, 1], s=1.0, c=p[:, 1], cmap="viridis")
        ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_zlim(-1, 1)
        ax.set_axis_off(); ax.view_init(elev=20, azim=-60)
    plt.tight_layout(); plt.savefig(out_png, dpi=100); plt.close()
    print("saved", out_png, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=391)
    ap.add_argument("--out", required=True)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--batch_size", type=int, default=16)
    args = ap.parse_args()
    sample(args.ckpt, args.n, args.out, batch_size=args.batch_size,
           temperature=args.temperature)


if __name__ == "__main__":
    main()
