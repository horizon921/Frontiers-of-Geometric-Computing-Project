"""Flat multiscale-AR baseline (OctGPT-lite, occupancy-only).

ONE transformer over all non-empty parent nodes across all octree depths, with
global cross-scale attention (depth-causal: a parent attends to all parents at
depths <= its own, within the same shape). Each parent token predicts its 8-bit
child-occupancy. This is the "flat" counterpart to FOAR; same tokenization and
prediction task, differing only in that attention is global rather than a
recursive parent->child hand-off.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .. import octree_utils as ou
from .blocks import TransformerBlock, posenc_3d


class FlatAR(nn.Module):
    def __init__(self, dim=384, layers=10, heads=6, base_depth=1, depth=6,
                 mlp_ratio=4.0, dropout=0.1, use_leaf_geometry=False, lambda_geo=1.0,
                 **_):
        super().__init__()
        self.dim = dim
        self.base_depth = base_depth
        self.depth = depth
        self.max_grid = 2 ** depth
        self.use_leaf_geometry = use_leaf_geometry
        self.lambda_geo = lambda_geo
        self.depth_emb = nn.Embedding(depth + 1, dim)
        self.in_proj = nn.Linear(dim, dim)
        self.blocks = nn.ModuleList(
            [TransformerBlock(dim, heads, mlp_ratio, dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 8 * 2)  # 8 octants x 2-way
        if use_leaf_geometry:
            self.geo_head = nn.Linear(dim, 8 * 4)  # per-parent 8 children x [n(3),disp(1)]
        self.apply(_init)

    # ---- token construction ----
    def _tokens(self, octree, depths):
        """Return (coords[L,3], depth_id[L], batch_id[L]) for non-empty parents."""
        coords, depth_id, batch_id = [], [], []
        for d in depths:
            n = int(octree.nnum_nempty[d])
            if n == 0:
                continue
            coords.append(ou.nonempty_octant_coords(octree, d))
            depth_id.append(torch.full((n,), d, dtype=torch.long, device=octree.device))
            batch_id.append(ou.nonempty_batch_id(octree, d))
        if not coords:
            z = torch.zeros(0, device=octree.device, dtype=torch.long)
            return torch.zeros(0, 3, device=octree.device, dtype=torch.long), z, z
        return torch.cat(coords), torch.cat(depth_id), torch.cat(batch_id)

    def _embed(self, coords, depth_id):
        # rescale coords of each depth to a common grid for comparable positions
        scale = (self.max_grid // (2 ** depth_id)).unsqueeze(1)  # (L,1)
        pe = posenc_3d(coords * scale, self.dim, self.max_grid)
        return self.in_proj(pe + self.depth_emb(depth_id))

    def _run(self, x, depth_id, batch_id):
        # attn mask (L,L): same shape AND key depth <= query depth
        same = batch_id[:, None] == batch_id[None, :]
        causal = depth_id[None, :] <= depth_id[:, None]
        mask = (same & causal)
        x = x[None]  # (1,L,dim)
        for blk in self.blocks:
            x = blk(x, attn_mask=mask)
        return self.norm(x)[0]  # (L,dim)

    # ---- training ----
    def forward(self, octree):
        depths = list(range(self.base_depth, self.depth))
        coords, depth_id, batch_id = self._tokens(octree, depths)
        x = self._embed(coords, depth_id)
        h = self._run(x, depth_id, batch_id)
        logits = self.head(h).view(-1, 8, 2)  # (L,8,2)
        target = torch.cat([ou.child_occupancy(octree, d) for d in depths])  # (L,8)
        loss = nn.functional.cross_entropy(logits.reshape(-1, 2), target.reshape(-1))
        with torch.no_grad():
            acc = (logits.argmax(-1) == target).float().mean()
        out = {"loss": loss, "acc": acc}
        if self.use_leaf_geometry:
            from .foar import _geo_loss
            cur = depth_id == (self.depth - 1)          # finest parents
            gp = _flat_geo(self.geo_head, h[cur])        # (n,8,4)
            geo = _geo_loss(gp, octree, self.depth)
            out["loss"] = loss + self.lambda_geo * geo
            out["geo"] = float(geo)
        return out

    # ---- generation ----
    @torch.no_grad()
    def generate(self, batch_size, device, temperature=1.0):
        octree = ou.new_gen_octree(self.depth, self.base_depth, batch_size, device)
        for d in range(self.base_depth, self.depth):
            depths = list(range(self.base_depth, d + 1))
            coords, depth_id, batch_id = self._tokens(octree, depths)
            x = self._embed(coords, depth_id)
            h = self._run(x, depth_id, batch_id)
            logits = self.head(h).view(-1, 8, 2)
            cur = depth_id == d  # predictions for the current finest parents
            occ = _sample_occ(logits[cur], temperature)
            mask = ou.grow_and_split(octree, occ, d)
            if self.use_leaf_geometry and d == self.depth - 1:
                octree.features[self.depth] = _flat_geo(self.geo_head, h[cur]).reshape(-1, 4)[mask]
        return octree

    # ---- super-resolution: real coarse (d<K) given, synthesize fine (d>=K) ----
    @torch.no_grad()
    def generate_sr(self, real_octree, start_depth, temperature=1.0):
        device = real_octree.device
        octree = ou.new_gen_octree(self.depth, self.base_depth, real_octree.batch_size, device)
        for d in range(self.base_depth, self.depth):
            geo_here = self.use_leaf_geometry and d == self.depth - 1
            h = cur = None
            if d >= start_depth or geo_here:          # need the transformer
                coords, depth_id, batch_id = self._tokens(
                    octree, list(range(self.base_depth, d + 1)))
                h = self._run(self._embed(coords, depth_id), depth_id, batch_id)
                cur = depth_id == d
            if d < start_depth:                       # teacher-force the GIVEN coarse
                occ = ou.child_occupancy(real_octree, d)
            else:                                     # synthesize fine detail
                occ = _sample_occ(self.head(h).view(-1, 8, 2)[cur], temperature)
            mask = ou.grow_and_split(octree, occ, d)
            if geo_here:
                octree.features[self.depth] = _flat_geo(self.geo_head, h[cur]).reshape(-1, 4)[mask]
        return octree


def _flat_geo(geo_head, h):
    """(n,dim) -> (n,8,4) = [unit normal(3), tanh disp(1)] per child octant."""
    raw = geo_head(h).view(-1, 8, 4)
    n = nn.functional.normalize(raw[..., :3], dim=-1)
    disp = torch.tanh(raw[..., 3:4])
    return torch.cat([n, disp], dim=-1)


def _sample_occ(logits, temperature):
    """logits (M,8,2) -> (M,8) {0,1}, guaranteeing >=1 occupied child per parent."""
    if temperature <= 0:
        occ = logits.argmax(-1)
    else:
        p = torch.softmax(logits / temperature, dim=-1)[..., 1]  # (M,8) P(occupied)
        occ = (torch.rand_like(p) < p).long()
    empty = occ.sum(1) == 0
    if empty.any():
        # force the most-likely child for parents that ended up empty
        best = logits[..., 1].argmax(1)
        occ[empty, best[empty]] = 1
    return occ


def _init(m):
    if isinstance(m, nn.Linear):
        nn.init.trunc_normal_(m.weight, std=0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.Embedding):
        nn.init.trunc_normal_(m.weight, std=0.02)
