"""Point-cloud generation metrics (PointFlow / OctGPT lineage), GPU, CD-based.

Implements the standard set on Chamfer Distance:
  - 1-NNA-CD  (1-nearest-neighbor accuracy; ideal 50%)
  - MMD-CD    (minimum matching distance; fidelity; lower better)
  - COV-CD    (coverage; diversity; higher better)
  - JSD       (marginal voxel-occupancy Jensen-Shannon divergence; lower better)

Definitions match OctGPT's metrics/evaluation_metrics.py (lgan_mmd_cov / compute_1_nna)
but Chamfer is computed batched on the GPU (no CUDA EMD kernel needed). EMD-based
variants are intentionally omitted (require a compiled kernel); we report CD, with
1-NNA-CD as the primary number.
"""
from __future__ import annotations

import numpy as np
import torch


def _chamfer_sq(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Symmetric Chamfer (mean of bidirectional squared NN distances).

    a: (Sa, N, 3), b: (Sb, N, 3) -> (Sa, Sb) CD matrix. Computed in chunks.
    """
    Sa, N, _ = a.shape
    Sb = b.shape[0]
    out = torch.empty(Sa, Sb, device=a.device)
    chunk = max(1, int(2e8 // (N * N)))  # bound memory per block
    for i in range(0, Sa, 1):
        ai = a[i:i + 1]  # (1,N,3)
        for j in range(0, Sb, chunk):
            bj = b[j:j + chunk]  # (c,N,3)
            d = torch.cdist(ai.expand(bj.shape[0], N, 3), bj)  # (c,N,N) euclidean
            d2 = d ** 2
            cd = d2.min(2).values.mean(1) + d2.min(1).values.mean(1)  # (c,)
            out[i, j:j + bj.shape[0]] = cd
    return out


def paired_chamfer(A, B, device="cuda") -> float:
    """Mean per-shape (paired, diagonal) symmetric Chamfer between A[i] and B[i].

    A, B: (K, N, 3). Used for super-resolution fidelity (gen vs the SAME shape's GT).
    """
    A = _to_tensor(A, device)
    B = _to_tensor(B, device)
    out = []
    for i in range(A.shape[0]):
        d = torch.cdist(A[i:i + 1], B[i:i + 1])[0] ** 2  # (N,N)
        out.append((d.min(1).values.mean() + d.min(0).values.mean()).item())
    return float(np.mean(out))


def fscore(A, B, tau=0.02, device="cuda") -> float:
    """Mean per-shape F-score@tau between A[i] (pred) and B[i] (gt)."""
    A = _to_tensor(A, device)
    B = _to_tensor(B, device)
    fs = []
    for i in range(A.shape[0]):
        d = torch.cdist(A[i:i + 1], B[i:i + 1])[0]  # (N,N) euclidean
        prec = (d.min(1).values < tau).float().mean()      # pred close to gt
        rec = (d.min(0).values < tau).float().mean()       # gt covered by pred
        f = (2 * prec * rec / (prec + rec + 1e-9)).item()
        fs.append(f)
    return float(np.mean(fs))


def _to_tensor(pcs, device):
    if isinstance(pcs, np.ndarray):
        pcs = torch.from_numpy(pcs).float()
    return pcs.to(device)


def lgan_mmd_cov(all_dist: torch.Tensor) -> dict:
    """all_dist: (n_sample, n_ref). MMD over refs' nearest sample; COV fraction."""
    _, n_ref = all_dist.shape
    min_from_smp, min_idx = all_dist.min(1)   # each sample -> nearest ref
    min_val, _ = all_dist.min(0)              # each ref -> nearest sample
    return {
        "mmd": min_val.mean().item(),
        "cov": min_idx.unique().numel() / n_ref,
        "mmd_smp": min_from_smp.mean().item(),
    }


def compute_1_nna(Mxx, Mxy, Myy) -> float:
    """Leave-one-out 1-NN accuracy on S(=x) vs R(=y); ideal 0.5."""
    n0, n1 = Mxx.shape[0], Myy.shape[0]
    label = torch.cat([torch.ones(n0), torch.zeros(n1)]).to(Mxx.device)
    M = torch.cat([torch.cat([Mxx, Mxy], 1), torch.cat([Mxy.t(), Myy], 1)], 0)
    M = M + torch.diag(torch.full((n0 + n1,), float("inf"), device=M.device))  # exclude self
    nn_idx = M.min(0).indices
    pred = label[nn_idx]
    acc = (pred == label).float().mean().item()
    return acc


def jsd(sample, ref, res: int = 28) -> float:
    """Jensen-Shannon divergence of marginal voxel-occupancy histograms."""
    def occ(pcs):
        idx = ((pcs.reshape(-1, 3) * 0.5 + 0.5) * res).clamp(0, res - 1e-3).long()
        flat = (idx[:, 0] * res + idx[:, 1]) * res + idx[:, 2]
        h = torch.bincount(flat, minlength=res ** 3).float()
        return h / h.sum()
    p = occ(sample).cpu().numpy()
    q = occ(ref).cpu().numpy()
    m = 0.5 * (p + q)

    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log(a[mask] / b[mask])))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def compute_all_metrics(sample_pcs, ref_pcs, device="cuda") -> dict:
    """sample_pcs, ref_pcs: (K, N, 3) arrays, |S| should == |R|."""
    S = _to_tensor(sample_pcs, device)
    R = _to_tensor(ref_pcs, device)
    Mxy = _chamfer_sq(S, R)
    Mxx = _chamfer_sq(S, S)
    Myy = _chamfer_sq(R, R)
    res = {}
    cov_mmd = lgan_mmd_cov(Mxy)
    res["MMD-CD"] = cov_mmd["mmd"]
    res["COV-CD"] = cov_mmd["cov"]
    res["1-NNA-CD"] = compute_1_nna(Mxx, Mxy, Myy)
    res["JSD"] = jsd(S, R)
    return res
