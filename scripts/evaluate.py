"""Evaluate generated samples against the reference set.

Usage:
  uv run python scripts/evaluate.py --gen experiments/foar_d6/samples.npz \
      --ref data/cache/ref_d6_val.npz [--name foar_d6]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from foar import eval_metrics as em  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True)
    ap.add_argument("--ref", default="data/cache/ref_d6_val.npz")
    ap.add_argument("--name", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    gen = np.load(args.gen)["gen"].astype(np.float32)
    ref = np.load(args.ref)["ref"].astype(np.float32)
    K = min(len(gen), len(ref))
    rng = np.random.default_rng(0)
    gi = rng.choice(len(gen), K, replace=False)
    ri = rng.choice(len(ref), K, replace=False)
    m = em.compute_all_metrics(gen[gi], ref[ri], device=args.device)
    m["name"] = args.name or os.path.basename(os.path.dirname(args.gen))
    m["n_gen"] = int(len(gen))
    m["n_ref"] = int(len(ref))
    m["|S|=|R|"] = int(K)
    print(json.dumps(m, indent=2))
    out = args.out or (os.path.splitext(args.gen)[0] + "_metrics.json")
    json.dump(m, open(out, "w"), indent=2)
    print("saved", out)


if __name__ == "__main__":
    main()
