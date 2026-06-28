"""Experiment configuration."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

import yaml


@dataclass
class Config:
    # identity
    name: str = "run"
    model: str = "foar"            # "foar" | "flat"
    # data / octree
    cache_dir: str = "data/cache/airplane"
    depth: int = 6
    full_depth: int = 2            # ocnn build full_depth; base_depth = full_depth-1
    augment: bool = True
    # model
    dim: int = 256
    layers: int = 4
    heads: int = 8
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    # foar-specific
    share_weights: bool = True
    use_global: bool = True
    use_guiding: bool = True
    use_neighbors: bool = False
    use_coarse_grid: bool = False
    coarse_grid_depth: int | None = None
    use_coarse_attn: bool = False
    coarse_attn_depth: int | None = None
    coarse_attn_layers: int = 4
    use_leaf_geometry: bool = False
    lambda_geo: float = 1.0
    init_from: str = ""          # ckpt to warm-start from (fine-tuning)
    flip_prob: float = 0.0
    # optim
    lr: float = 3e-4
    weight_decay: float = 0.05
    epochs: int = 400
    batch_size: int = 16
    grad_accum: int = 1
    grad_clip: float = 3.0
    warmup_epochs: int = 10
    num_workers: int = 8
    amp: bool = True
    # io / logging
    out_dir: str = "experiments"
    log_interval: int = 20
    ckpt_interval: int = 50
    sample_interval: int = 50
    sample_n: int = 8
    seed: int = 0
    device: str = "cuda"

    @property
    def base_depth(self) -> int:
        return self.full_depth - 1

    @property
    def run_dir(self) -> str:
        import os
        return os.path.join(self.out_dir, self.name)

    @classmethod
    def load(cls, path: str, overrides: dict | None = None) -> "Config":
        d = yaml.safe_load(open(path)) or {}
        if overrides:
            d.update(overrides)
        valid = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in valid})

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)
