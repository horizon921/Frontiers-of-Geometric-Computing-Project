"""Unified trainer for FlatAR and FOAR (model-agnostic, fair comparison)."""
from __future__ import annotations

import argparse
import math
import os
import time

import torch

from .config import Config
from .data.octree_dataset import make_loader
from .models.flat_baseline import FlatAR
from .models.foar import FOAR


def build_model(cfg: Config):
    common = dict(dim=cfg.dim, layers=cfg.layers, heads=cfg.heads,
                  base_depth=cfg.base_depth, depth=cfg.depth,
                  mlp_ratio=cfg.mlp_ratio, dropout=cfg.dropout,
                  use_leaf_geometry=cfg.use_leaf_geometry, lambda_geo=cfg.lambda_geo)
    if cfg.model == "flat":
        return FlatAR(**common)
    elif cfg.model == "foar":
        return FOAR(**common, share_weights=cfg.share_weights,
                    use_global=cfg.use_global, use_guiding=cfg.use_guiding,
                    use_neighbors=cfg.use_neighbors, flip_prob=cfg.flip_prob,
                    use_coarse_grid=cfg.use_coarse_grid,
                    coarse_grid_depth=cfg.coarse_grid_depth,
                    use_coarse_attn=cfg.use_coarse_attn,
                    coarse_attn_depth=cfg.coarse_attn_depth,
                    coarse_attn_layers=cfg.coarse_attn_layers)
    raise ValueError(cfg.model)


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def lr_at(cfg, epoch, n_epochs):
    if epoch < cfg.warmup_epochs:
        return cfg.lr * (epoch + 1) / max(cfg.warmup_epochs, 1)
    t = (epoch - cfg.warmup_epochs) / max(n_epochs - cfg.warmup_epochs, 1)
    return cfg.lr * 0.5 * (1 + math.cos(math.pi * t))


def train(cfg: Config):
    torch.manual_seed(cfg.seed)
    os.makedirs(cfg.run_dir, exist_ok=True)
    device = cfg.device
    loader = make_loader(cfg.cache_dir, "train", cfg.depth, cfg.full_depth,
                         cfg.batch_size, shuffle=True, num_workers=cfg.num_workers,
                         augment=cfg.augment)
    model = build_model(cfg).to(device)
    if cfg.init_from and os.path.exists(cfg.init_from):
        sd = torch.load(cfg.init_from, map_location=device, weights_only=False)["model"]
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"[{cfg.name}] warm-start from {cfg.init_from} "
              f"(new params: {missing})", flush=True)
    nparams = count_params(model)
    print(f"[{cfg.name}] model={cfg.model} params={nparams/1e6:.2f}M "
          f"steps/epoch={len(loader)}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay,
                            betas=(0.9, 0.95))
    amp_dtype = torch.bfloat16 if cfg.amp else torch.float32
    log = open(os.path.join(cfg.run_dir, "train.log"), "a")

    def logline(s):
        print(s, flush=True)
        log.write(s + "\n"); log.flush()

    logline(f"# params={nparams}")
    step = 0
    t0 = time.time()
    for epoch in range(cfg.epochs):
        lr = lr_at(cfg, epoch, cfg.epochs)
        for g in opt.param_groups:
            g["lr"] = lr
        model.train()
        opt.zero_grad(set_to_none=True)
        for it, octree in enumerate(loader):
            octree = octree.to(device)
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=cfg.amp):
                out = model(octree)
                loss = out["loss"] / cfg.grad_accum
            loss.backward()
            if (it + 1) % cfg.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                opt.step()
                opt.zero_grad(set_to_none=True)
            step += 1
            if step % cfg.log_interval == 0:
                logline(f"ep{epoch} it{it} step{step} lr{lr:.2e} "
                        f"loss {out['loss'].item():.4f} acc {out['acc'].item():.4f} "
                        f"{(time.time()-t0):.0f}s")
        if (epoch + 1) % cfg.ckpt_interval == 0 or epoch + 1 == cfg.epochs:
            ckpt = os.path.join(cfg.run_dir, "ckpt.pt")
            torch.save({"model": model.state_dict(), "cfg": cfg.to_dict(),
                        "epoch": epoch, "params": nparams}, ckpt)
            logline(f"saved {ckpt} @ep{epoch}")
    logline(f"done in {(time.time()-t0):.0f}s")
    log.close()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])  # key=value overrides
    args = ap.parse_args()
    overrides = {}
    for kv in args.set:
        k, v = kv.split("=", 1)
        try:
            v = eval(v, {}, {})
        except Exception:
            pass
        overrides[k] = v
    cfg = Config.load(args.config, overrides)
    train(cfg)


if __name__ == "__main__":
    main()
