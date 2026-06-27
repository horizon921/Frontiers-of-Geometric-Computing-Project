"""Generate at several sampling temperatures, evaluate each, report the best by
1-NNA-CD (closest to 0.5). Writes the chosen samples + metrics into the run dir.

Usage: CUDA_VISIBLE_DEVICES=0 uv run python scripts/sweep_eval.py \
    --ckpt experiments/foar_d6/ckpt.pt --ref data/cache/ref_d6_val.npz --n 391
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
from foar import octree_utils as ou  # noqa: E402
from foar import eval_metrics as em  # noqa: E402


@torch.no_grad()
def gen_samples(model, cfg, n, temperature, device, bs=32):
    pcs = []
    while len(pcs) < n:
        b = min(bs, n - len(pcs))
        oct = model.generate(batch_size=b, device=device, temperature=temperature)
        pts = ou.octree_points_all(oct, cfg.depth, n=2048, seed=len(pcs))
        pcs.extend(pts[i] for i in range(b))
    return np.stack(pcs[:n])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ref", default=None,
                    help="defaults to data/cache/ref_d{depth}_val.npz from the ckpt")
    ap.add_argument("--n", type=int, default=391)
    ap.add_argument("--temps", type=float, nargs="*",
                    default=[0.4, 0.55, 0.7, 0.85, 1.0])
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    device = "cuda"
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = Config(**{k: v for k, v in ck["cfg"].items()
                    if k in Config().__dataclass_fields__})
    model = build_model(cfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    run_dir = os.path.dirname(args.ckpt)
    name = args.name or os.path.basename(run_dir)
    ref_path = args.ref or f"data/cache/ref_d{cfg.depth}_val.npz"
    ref = np.load(ref_path)["ref"].astype(np.float32)
    print(f"eval {name} (depth {cfg.depth}) vs {ref_path}")

    results = []
    best = None
    for T in args.temps:
        gen = gen_samples(model, cfg, args.n, T, device)
        K = min(len(gen), len(ref))
        rng = np.random.default_rng(0)
        m = em.compute_all_metrics(gen[rng.choice(len(gen), K, False)],
                                   ref[rng.choice(len(ref), K, False)], device=device)
        m["temperature"] = T
        results.append(m)
        print(f"T={T}: 1-NNA {m['1-NNA-CD']:.4f} MMD {m['MMD-CD']:.5f} "
              f"COV {m['COV-CD']:.3f} JSD {m['JSD']:.4f}", flush=True)
        score = abs(m["1-NNA-CD"] - 0.5)
        if best is None or score < best[0]:
            best = (score, T, m, gen)
    _, T, m, gen = best
    m["name"] = name
    m["params"] = ck.get("params")
    np.savez(os.path.join(run_dir, "samples.npz"), gen=gen)
    json.dump(m, open(os.path.join(run_dir, "samples_metrics.json"), "w"), indent=2)
    json.dump(results, open(os.path.join(run_dir, "sweep.json"), "w"), indent=2)
    print(f"BEST T={T}: {json.dumps({k: m[k] for k in ['1-NNA-CD','MMD-CD','COV-CD','JSD']})}")
    print(f"saved best samples + metrics to {run_dir}")


if __name__ == "__main__":
    main()
