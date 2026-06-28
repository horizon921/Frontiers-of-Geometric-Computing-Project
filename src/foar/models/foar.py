"""FOAR — Fractal Octree AutoRegressive generator.

A weight-shared sub-generator (``FOARNode``) expands each non-empty octree node
into its 8 children: it runs a tiny bidirectional transformer over 8 octant
tokens conditioned on the parent's hidden state ``h_v`` (+ optional global
summary / guiding-voxel / neighbors), predicts the 8-bit child occupancy, and
emits 8 per-octant hidden states that become the children's parent contexts.
This is FGM's *model-calls-model* recursion ported to the octree: no global
cross-scale attention, the tree is never serialized.

Training is vectorized per depth (each depth = a batch of length-8 sequences);
sampling is depth-first and never instantiates empty subtrees.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.utils.checkpoint

from .. import octree_utils as ou
from .blocks import TransformerBlock, posenc_3d, octant_offsets


def _scatter_mean_sum(values, batch_id, B):
    """Return (sum[B,dim], count[B,1]) for per-shape pooling."""
    dim = values.shape[1]
    s = torch.zeros(B, dim, device=values.device, dtype=values.dtype)
    s.index_add_(0, batch_id, values)
    c = torch.zeros(B, 1, device=values.device, dtype=values.dtype)
    c.index_add_(0, batch_id, torch.ones(len(batch_id), 1, device=values.device,
                                         dtype=values.dtype))
    return s, c


class FOARNode(nn.Module):
    """Shared per-node sub-generator: (M parents) -> 8-octant occupancy + contexts."""

    def __init__(self, dim, layers, heads, mlp_ratio=4.0, dropout=0.0,
                 use_global=True, use_guiding=True, use_neighbors=False,
                 use_checkpoint=False):
        super().__init__()
        self.dim = dim
        self.use_global = use_global
        self.use_guiding = use_guiding
        self.use_neighbors = use_neighbors
        self.use_checkpoint = use_checkpoint
        self.h_proj = nn.Linear(dim, dim)        # parent context -> cond token
        if use_global:
            self.g_proj = nn.Linear(dim, dim)
        if use_neighbors:
            self.n_proj = nn.Linear(dim, dim)    # pooled neighbor context -> cond token
        if use_guiding:
            self.guide_head = nn.Linear(dim, 9)  # predict #occupied children (0..8)
            self.guide_emb = nn.Embedding(9, dim)
        self.blocks = nn.ModuleList(
            [TransformerBlock(dim, heads, mlp_ratio, dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(dim)
        self.occ_head = nn.Linear(dim, 2)
        self.ctx_proj = nn.Linear(dim, dim)

    def forward(self, tok, h_v, g=None, guide_count=None, neigh=None):
        """tok: (M,8,dim) octant tokens. h_v: (M,dim). g: (M,dim) or None.
        guide_count: (M,) GT #occupied for teacher-forcing the guiding token, or None.
        neigh: (M,dim) pooled neighbor context or None.
        Returns occ_logits (M,8,2), ctx (M,8,dim), guide_logits (M,9) or None.
        """
        conds = [self.h_proj(h_v).unsqueeze(1)]  # (M,1,dim)
        guide_logits = None
        if self.use_global and g is not None:
            conds.append(self.g_proj(g).unsqueeze(1))
        if self.use_neighbors and neigh is not None:
            conds.append(self.n_proj(neigh).unsqueeze(1))
        if self.use_guiding:
            guide_logits = self.guide_head(h_v)  # (M,9) from parent context
            if guide_count is None:
                gc = guide_logits.argmax(-1)
            else:
                gc = guide_count
            conds.append(self.guide_emb(gc).unsqueeze(1))
        x = torch.cat(conds + [tok], dim=1)  # (M, n_cond+8, dim)
        n_cond = len(conds)
        for blk in self.blocks:
            if self.use_checkpoint and self.training:
                x = torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        x = self.norm(x)
        z = x[:, n_cond:, :]               # (M,8,dim)
        occ_logits = self.occ_head(z)      # (M,8,2)
        ctx = self.ctx_proj(z)             # (M,8,dim)
        return occ_logits, ctx, guide_logits


class FOAR(nn.Module):
    def __init__(self, dim=256, layers=4, heads=8, base_depth=1, depth=6,
                 mlp_ratio=4.0, dropout=0.0, share_weights=True,
                 use_global=True, use_guiding=True, use_neighbors=False,
                 flip_prob=0.0, use_checkpoint=False, use_coarse_grid=False,
                 coarse_grid_depth=None, use_coarse_attn=False,
                 coarse_attn_depth=None, coarse_attn_layers=4,
                 use_leaf_geometry=False, lambda_geo=1.0, **_):
        super().__init__()
        self.dim = dim
        self.base_depth = base_depth
        self.depth = depth
        self.max_grid = 2 ** depth
        self.share_weights = share_weights
        self.use_global = use_global or use_coarse_grid
        self.use_guiding = use_guiding
        self.use_neighbors = use_neighbors
        self.flip_prob = flip_prob
        # coarse-silhouette global conditioning: every deep node sees the coarse
        # occupancy grid (a strong GLOBAL structure signal; cost O(N x R^3), cheap).
        self.use_coarse_grid = use_coarse_grid
        self.coarse_grid_depth = coarse_grid_depth or (base_depth + 2)
        if use_coarse_grid:
            R3 = (2 ** self.coarse_grid_depth) ** 3
            self.grid_embed = nn.Sequential(nn.Linear(R3, dim), nn.GELU(),
                                            nn.Linear(dim, dim))
        # HYBRID: cross-parent attention at coarse depths (<= coarse_attn_depth) so
        # coarse nodes COORDINATE (e.g. left/right wing), then efficient recursion at
        # fine depths. Coarse levels are small -> O(M^2) here is cheap.
        self.coarse_attn_depth = coarse_attn_depth if coarse_attn_depth is not None \
            else (base_depth + 2)
        self.use_coarse_attn = use_coarse_attn
        if use_coarse_attn:
            from .blocks import TransformerBlock as _TB
            self.coarse_pos = nn.Linear(dim, dim)
            self.coarse_blocks = nn.ModuleList(
                [_TB(dim, heads, mlp_ratio, dropout) for _ in range(coarse_attn_layers)])
        self.use_leaf_geometry = use_leaf_geometry
        self.lambda_geo = lambda_geo
        if use_leaf_geometry:
            self.geo_head = nn.Linear(dim, 4)  # per-octant [normal(3), disp(1)]
        self.depth_emb = nn.Embedding(depth + 1, dim)
        self.octant_emb = nn.Embedding(8, dim)
        self.root = nn.Parameter(torch.zeros(dim))  # learned root context
        n_nodes = 1 if share_weights else (depth - base_depth)
        self.nodes = nn.ModuleList([
            FOARNode(dim, layers, heads, mlp_ratio, dropout, use_global, use_guiding,
                     use_neighbors, use_checkpoint)
            for _ in range(n_nodes)])
        self.apply(_init)

    def _neighbor_ctx(self, octree, d, H):
        """Mean-pool the 26 local-neighbor parent contexts (-1 entries masked)."""
        neigh = octree.get_neigh(d, "333", 1, nempty=True)  # (M,27) nonempty idx
        neigh = torch.cat([neigh[:, :13], neigh[:, 14:]], dim=1)  # drop center
        mask = (neigh >= 0)
        idx = neigh.clamp(min=0)
        gathered = H[idx] * mask.unsqueeze(-1)              # (M,26,dim)
        cnt = mask.sum(1, keepdim=True).clamp(min=1)
        return gathered.sum(1) / cnt                        # (M,dim)

    def _node(self, d):
        return self.nodes[0] if self.share_weights else self.nodes[d - self.base_depth]

    def _coarse_coordinate(self, H, bid, B):
        """Cross-parent self-attention within each shape (coarse coordination)."""
        x = (H + self.coarse_pos(H)).unsqueeze(0)          # (1,M,dim)
        mask = (bid[:, None] == bid[None, :])              # (M,M) same shape
        for blk in self.coarse_blocks:
            x = blk(x, attn_mask=mask)
        return x[0]                                        # (M,dim)

    def _coarse_grid_g(self, octree):
        """(B, dim) embedding of the coarse occupancy grid at coarse_grid_depth."""
        import ocnn
        cd = self.coarse_grid_depth
        occ = (octree.children[cd] >= 0).float().unsqueeze(1)        # (nnum[cd],1)
        vox = ocnn.nn.octree2voxel(occ, octree, cd, nempty=False)     # (B,R,R,R,1)
        return self.grid_embed(vox.reshape(vox.shape[0], -1))         # (B,dim)

    def _octant_tokens(self, parent_coords, child_depth):
        """parent_coords (M,3) at depth d -> (M,8,dim) octant tokens for depth d+1."""
        off = octant_offsets(parent_coords.device)  # (8,3)
        child = parent_coords[:, None, :] * 2 + off[None, :, :]  # (M,8,3)
        M = parent_coords.shape[0]
        scale = self.max_grid // (2 ** child_depth)
        pe = posenc_3d((child.reshape(-1, 3) * scale), self.dim, self.max_grid).view(M, 8, -1)
        tok = pe + self.octant_emb.weight[None] + self.depth_emb(
            torch.full((1,), child_depth, device=parent_coords.device, dtype=torch.long))
        return tok

    # ---- training (teacher-forced, vectorized per depth) ----
    def forward(self, octree):
        device = octree.device
        B = octree.batch_size
        # root contexts for the base-depth parents
        nb = int(octree.nnum_nempty[self.base_depth])
        H = self.root[None].expand(nb, self.dim).contiguous()
        g_sum = torch.zeros(B, self.dim, device=device)
        g_cnt = torch.zeros(B, 1, device=device)
        g_grid = None
        total_loss = 0.0
        total_acc = 0.0
        geo_loss = 0.0
        n_terms = 0
        for d in range(self.base_depth, self.depth):
            pcoords = ou.nonempty_octant_coords(octree, d)
            bid = ou.nonempty_batch_id(octree, d)
            tok = self._octant_tokens(pcoords, d + 1)
            if self.use_coarse_attn and d <= self.coarse_attn_depth:
                H = self._coarse_coordinate(H, bid, B)  # coordinate coarse parents
            g = None
            if self.use_coarse_grid and d > self.coarse_grid_depth:
                if g_grid is None:
                    g_grid = self._coarse_grid_g(octree)
                g = g_grid[bid]
            elif self.use_global:
                g = torch.where(g_cnt > 0, g_sum / g_cnt.clamp(min=1), self.root[None])[bid]
            target = ou.child_occupancy(octree, d)  # (M,8)
            Hin = H
            if self.training and self.flip_prob > 0:  # context self-correction noise
                Hin = H + self.flip_prob * torch.randn_like(H)
            gc = target.sum(1) if self.use_guiding else None
            neigh = self._neighbor_ctx(octree, d, H) if self.use_neighbors else None
            occ_logits, ctx, guide_logits = self._node(d)(tok, Hin, g, gc, neigh)
            loss = nn.functional.cross_entropy(occ_logits.reshape(-1, 2), target.reshape(-1))
            if guide_logits is not None:
                loss = loss + 0.1 * nn.functional.cross_entropy(guide_logits, target.sum(1))
            total_loss = total_loss + loss
            total_acc += (occ_logits.argmax(-1) == target).float().mean()
            n_terms += 1
            if self.use_leaf_geometry and d == self.depth - 1:
                geo_loss = _geo_loss(_geo_pred(self.geo_head, ctx), octree, self.depth)
            # update global accumulator (causal: summarizes decided coarser levels)
            if self.use_global:
                pooled = ctx.mean(1).detach()
                s, c = _scatter_mean_sum(pooled, bid, B)
                g_sum = g_sum + s
                g_cnt = g_cnt + c
            # scatter contexts to non-empty children at d+1
            H = ou.scatter_child_contexts(ctx, octree, d)
        out = {"loss": total_loss / n_terms + self.lambda_geo * geo_loss,
               "acc": total_acc / n_terms}
        if self.use_leaf_geometry:
            out["geo"] = float(geo_loss)
        return out

    # ---- generation (depth-first; empty subtrees never expanded) ----
    @torch.no_grad()
    def generate(self, batch_size, device, temperature=1.0):
        octree = ou.new_gen_octree(self.depth, self.base_depth, batch_size, device)
        nb = int(octree.nnum_nempty[self.base_depth])
        H = self.root[None].expand(nb, self.dim).contiguous()
        g_sum = torch.zeros(batch_size, self.dim, device=device)
        g_cnt = torch.zeros(batch_size, 1, device=device)
        g_grid = None
        for d in range(self.base_depth, self.depth):
            pcoords = ou.nonempty_octant_coords(octree, d)
            bid = ou.nonempty_batch_id(octree, d)
            tok = self._octant_tokens(pcoords, d + 1)
            if self.use_coarse_attn and d <= self.coarse_attn_depth:
                H = self._coarse_coordinate(H, bid, batch_size)
            g = None
            if self.use_coarse_grid and d > self.coarse_grid_depth:
                if g_grid is None:
                    g_grid = self._coarse_grid_g(octree)
                g = g_grid[bid]
            elif self.use_global:
                g = torch.where(g_cnt > 0, g_sum / g_cnt.clamp(min=1), self.root[None])[bid]
            neigh = self._neighbor_ctx(octree, d, H) if self.use_neighbors else None
            occ_logits, ctx, _ = self._node(d)(tok, H, g, None, neigh)
            occ = _sample_occ(occ_logits, temperature)
            if self.use_global:
                s, c = _scatter_mean_sum(ctx.mean(1), bid, batch_size)
                g_sum = g_sum + s
                g_cnt = g_cnt + c
            mask = ou.grow_and_split(octree, occ, d)
            H = ctx.reshape(-1, self.dim)[mask]
            if self.use_leaf_geometry and d == self.depth - 1:
                octree.features[self.depth] = _geo_pred(self.geo_head, ctx).reshape(-1, 4)[mask]
        return octree

    # ---- super-resolution / completion: given real coarse (depths < K),
    # recursively synthesize fine detail (depths K..D). Zero-shot on trained models. ----
    @torch.no_grad()
    def generate_sr(self, real_octree, start_depth, temperature=1.0):
        device = real_octree.device
        B = real_octree.batch_size
        octree = ou.new_gen_octree(self.depth, self.base_depth, B, device)
        nb = int(octree.nnum_nempty[self.base_depth])
        H = self.root[None].expand(nb, self.dim).contiguous()
        g_sum = torch.zeros(B, self.dim, device=device)
        g_cnt = torch.zeros(B, 1, device=device)
        g_grid = None
        for d in range(self.base_depth, self.depth):
            bid = ou.nonempty_batch_id(octree, d)
            tok = self._octant_tokens(ou.nonempty_octant_coords(octree, d), d + 1)
            if self.use_coarse_attn and d <= self.coarse_attn_depth:
                H = self._coarse_coordinate(H, bid, B)
            g = None
            if self.use_coarse_grid and d > self.coarse_grid_depth:
                if g_grid is None:
                    g_grid = self._coarse_grid_g(octree)
                g = g_grid[bid]
            elif self.use_global:
                g = torch.where(g_cnt > 0, g_sum / g_cnt.clamp(min=1), self.root[None])[bid]
            neigh = self._neighbor_ctx(octree, d, H) if self.use_neighbors else None
            occ_logits, ctx, _ = self._node(d)(tok, H, g, None, neigh)
            if d < start_depth:                       # teacher-force the GIVEN coarse
                occ = ou.child_occupancy(real_octree, d)
            else:                                     # synthesize fine detail
                occ = _sample_occ(occ_logits, temperature)
            if self.use_global:
                s, c = _scatter_mean_sum(ctx.mean(1), bid, B)
                g_sum = g_sum + s
                g_cnt = g_cnt + c
            mask = ou.grow_and_split(octree, occ, d)
            H = ctx.reshape(-1, self.dim)[mask]
            if self.use_leaf_geometry and d == self.depth - 1:
                octree.features[self.depth] = _geo_pred(self.geo_head, ctx).reshape(-1, 4)[mask]
        return octree


def _geo_pred(geo_head, Z):
    """(...,dim) -> (...,4) = [unit normal(3), tanh displacement(1)]."""
    raw = geo_head(Z)
    n = nn.functional.normalize(raw[..., :3], dim=-1)
    disp = torch.tanh(raw[..., 3:4])
    return torch.cat([n, disp], dim=-1)


def _geo_loss(geo_pred, octree, depth):
    """geo_pred: (n_{depth-1}, 8, 4). Signed-cosine normal + smooth-L1 displacement."""
    mask = (octree.children[depth] >= 0)
    pred = geo_pred.reshape(-1, 4)[mask]
    tgt = octree.get_input_feature("ND", nempty=True)
    loss_n = (1.0 - (pred[:, :3] * tgt[:, :3]).sum(1)).mean()
    loss_d = nn.functional.smooth_l1_loss(pred[:, 3], tgt[:, 3])
    return loss_n + loss_d


def _sample_occ(logits, temperature):
    if temperature <= 0:
        occ = logits.argmax(-1)
    else:
        p = torch.softmax(logits / temperature, dim=-1)[..., 1]
        occ = (torch.rand_like(p) < p).long()
    empty = occ.sum(1) == 0
    if empty.any():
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
