# 07 — Tokenizer-free Smooth Leaf Geometry (oriented normal + displacement)

Goal: replace blocky occupancy export with a **surface** representation per finest-depth
leaf — an averaged unit **normal** (3) plus a signed **displacement** (1) of the true
surface from the voxel center along that normal. From the predicted (normal, displacement)
per occupied leaf we emit **oriented points** → smooth mesh (screened Poisson or marching
cubes), **without a VAE**. This is exactly the per-leaf signal that ocnn's `AutoEncoder`
regresses; we port only that head onto FOAR's recursion.

---

## 1. The exact per-leaf target (ocnn `'ND'` feature)

At the finest depth `d = octree.depth`, ocnn stores, for each **non-empty** leaf:
- `octree.points[d]`  — the **average** of member points, in grid units `[0, 2^d]`
  (built in `octree.py:274-275`: `scatter_add(points, idx)/counts`).
- `octree.normals[d]` — the **normalized sum** of member normals, i.e. the averaged
  *unit* normal (`octree.py:276-278`: `F.normalize(scatter_add(normals, idx))`).

The regression target is the `'ND'` input feature, produced by
`Octree.get_input_feature('ND', nempty=True)` (`octree.py:540-583`):

```python
# octree.py:562-567
local_points = self.points[depth].frac() - 0.5          # offset from voxel center, voxel units, in [-0.5, 0.5)
if 'D' in feature:
    dis = torch.sum(local_points * self.normals[depth], dim=1, keepdim=True)   # signed scalar
# N -> self.normals[depth]   (3 ch);  D -> dis  (1 ch)  =>  'ND' is (N, 4)
```

So per leaf the **target vector** is `[nx, ny, nz, disp]` where:

- **normal** `n = normals[d]` (unit, 3 ch).
- **displacement** `disp = <p_local, n>`, with `p_local = frac(p_avg) - 0.5`
  = projection, onto the normal, of the offset of the average member point from the
  **voxel center** (the center is at the half-integer `floor(p)+0.5`). `disp` is in voxel
  units, theoretically in `(-√3/2, √3/2)`, in practice small (|disp| < 0.5 for most leaves).

**Decode / use (build the oriented point), `autoencoder.py:89-105` `octree2pts`):**

```python
signal       = octree.features[depth]            # predicted (N,4) = [n(3), disp(1)]
normal       = F.normalize(signal[:, :3])        # autoencoder.py:94
displacement = signal[:, 3:]                     # autoencoder.py:95
x, y, z, _   = octree.xyzb(depth, nempty=True)   # integer voxel coords in [0,2^d)
xyz = torch.stack([x,y,z],1) + 0.5 + displacement*normal   # voxel_center + disp*n  (autoencoder.py:98)
xyz = xyz / 2**(depth-1) - 1.0                   # grid [0,2^d] -> [-1,1]      (autoencoder.py:99)
point_cloud = torch.cat([xyz, normal], dim=1)    # ORIENTED POINT (pos+normal) (autoencoder.py:100)
```

i.e. **surface point = voxel_center + disp·n**, rescaled to `[-1,1]`; the **oriented
normal** is `n`. (Note ocnn's `/2**(depth-1)-1` halves to `[0,2]` then shifts: it maps
the integer-grid `[0,2^d]` to `[-1,1]`.)

**Training loss (`autoencoder.py:44-46`):** plain L2 on the 4-vector
`mean(sum((signal_gt - signal)**2, dim=1))`, with `signal_gt = get_input_feature('ND',
nempty=True)`. The decoder output is `tanh`-squashed (`autoencoder.py:116`) so it lives in
`[-1,1]^4` — fine since unit normals and small displacements are all in range.

**Verified empirically** (`.venv/bin/python`, depth-4 toy cloud): `get_input_feature('ND')`
returns `[n, <frac(p)-0.5, n>]`; reconstructing `voxel_center+disp·n` recovers the surface
position along the normal axis exactly (the cross-normal components collapse to the voxel
center, which is the whole point — displacement is a *1-D along-normal* correction).

### Contrast: OctGPT / DualOctreeGNN MPU+SDF (what we are NOT doing)
`external/octgpt/models/vae.py` regresses a **4-channel MPU signal at multiple depths**
(`Decoder.regress` heads, 4 ch, `vae.py:105-107`) and reconstructs a *continuous implicit*
via `ognn.mpu.NeuralMPU` (`vae.py:171-178`), trained from dense **SDF samples**
(`tools/sample_sdf.py`: 4 samples/node, trilinear-interpolated SDF + finite-difference
gradient as the normal). That path needs a watertight mesh → `mesh2sdf`/`torchcumesh2sdf`
SDF volume, an octree-conv encoder/decoder, **and a VAE/VQ bottleneck**. Our ND-leaf path
needs **none of that**: targets come directly from the oriented input point cloud, and the
"implicit" is just Poisson over the predicted oriented points. We keep MPU/SDF only as a
mental contrast.

---

## 2. Getting the targets from a point cloud WITH normals (ShapeNetPart airplane)

We already have per-point normals (`shapenetpart.load_pointcloud` →
`arr[:,3:6]`) and already build the octree with them
(`data/octree_dataset.py:44-48`: `Points(xyz, normalize(nrm))` → `build_octree`). So the
targets are **free** — ocnn computes them during `build_octree`. For each finest-depth
leaf `v`:

```
n_v    = normalize( Σ_{p∈v} n_p )                      # = octree.normals[d]   (octree.py:276-278)
p̄_v   = mean_{p∈v} p_grid                              # = octree.points[d]    (octree.py:274-275), grid units [0,2^d]
disp_v = < frac(p̄_v) - 0.5 , n_v >                     # signed dist of avg member pt to voxel CENTER, along n_v
target_v = [ n_v (3) , disp_v (1) ]                     # == octree.get_input_feature('ND', nempty=True)[v]
```

Fields to use (all at `d = octree.depth`, `nempty=True` order — the same order FOAR's
finest-level non-empty nodes are in):
- `octree.normals[d]`            (N,3) averaged unit normal.
- `octree.points[d]`             (N,3) averaged member position in `[0,2^d]`.
- `octree.xyzb(d, nempty=True)`  integer voxel coords + batch id (for decode/positional enc).
- `octree.get_input_feature('ND', nempty=True)` (N,4) — **the ready-made target**; just slice.

Practical: precompute and cache `targets = get_input_feature('ND', nempty=True)` once per
sample, OR (cheaper, no recompute) read `normals[d]`/`points[d]` directly. Both are in the
**non-empty node order**, which is exactly the order FOAR materializes leaves at the last
recursion step (`grow_and_split` mask, `octree_utils.py:101-110`).

---

## 3. Predicted (normal, displacement) → smooth mesh

### (a) Build oriented points (do this regardless of mesher)
Mirror `octree2pts` but feed our **predicted** signal:

```python
def leaves_to_oriented_points(octree, depth, signal, batch_idx=0):
    # signal: (N,4) predicted [n(3), disp(1)] in non-empty order at `depth`
    n    = torch.nn.functional.normalize(signal[:, :3], dim=1)
    disp = signal[:, 3:4]
    x, y, z, b = octree.xyzb(depth, nempty=True)
    xyz = torch.stack([x, y, z], 1).float() + 0.5 + disp * n        # voxel_center + disp·n
    xyz = xyz / 2 ** (depth - 1) - 1.0                              # -> [-1,1]
    sel = (b == batch_idx)
    return xyz[sel].cpu().numpy(), n[sel].cpu().numpy()             # (M,3), (M,3)
```

### (b1) Screened Poisson — RECOMMENDED for "smooth". Library: **open3d** (NOT yet installed).
```python
import open3d as o3d
pcd = o3d.geometry.PointCloud()
pcd.points  = o3d.utility.Vector3dVector(pos)
pcd.normals = o3d.utility.Vector3dVector(nrm)
mesh, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
    pcd, depth=8, scale=1.1, linear_fit=False)          # depth≈8-9 for 2^6..2^8 leaves
# trim low-density (spurious) triangles
import numpy as np
keep = dens > np.quantile(dens, 0.02)
mesh.remove_vertices_by_mask(~keep)
mesh.compute_vertex_normals()
o3d.io.write_triangle_mesh("out.ply", mesh)
```
Install: `uv add open3d` (adds ~300MB wheel; pure-pip, no system deps). Poisson **needs
oriented normals** — which we have — and is the natural smooth counterpart to ocnn's
oriented-point AE output.

### (b2) No-open3d fallback — **trimesh + pymeshlab** screened Poisson.
`trimesh` (4.12) and `pymcubes` are already installed; add `pymeshlab`:
```python
import pymeshlab, numpy as np
ms = pymeshlab.MeshSet()
ms.add_mesh(pymeshlab.Mesh(vertex_matrix=pos, v_normals_matrix=nrm))
ms.generate_surface_reconstruction_screened_poisson(depth=8)
ms.save_current_mesh("out.ply")
```
Install: `uv add pymeshlab`. (pymeshlab bundles its own libs; no system deps.)

### (b3) Cheapest, zero new deps — marching cubes from a **splatted occupancy/iso grid.**
We already have `octree_to_mesh` (`octree_utils.py:186-198`, `skimage.measure.marching_cubes`
on the occupancy grid — blocky). To make it *smooth* without Poisson, splat each oriented
point as a signed-distance / Gaussian contribution into a dense `R×R×R` field and run
marching cubes at level 0; but this loses Poisson's global watertightness. Use only as a
quick visual; prefer (b1)/(b2) for the deliverable.

**Recommendation:** ship **(b1) open3d screened Poisson** as primary (cleanest API, density
trimming, well-tested), keep **(b3)** as the dependency-free smoke-test path that already
exists in `octree_utils.py`.

---

## 4. Tokenizer-free FGM-style LEAF HEAD

FOAR already emits, per node, a per-octant hidden state `ctx` (`models/foar.py:88-90`,
`ctx = self.ctx_proj(z)`), and at the **last** recursion step (`d == depth-1`) those 8
contexts are scattered to the finest leaves. We attach a small **leaf head** on the
finest-level leaf hidden states (the `H` after the final `scatter_child_contexts`, in
non-empty order — same order as the ND target).

### Head design
```python
class LeafGeometryHead(nn.Module):
    """h (M,dim) -> normal (M,3, unit) + displacement (M,1)."""
    def __init__(self, dim, hidden=64, disp_bins=0):  # disp_bins=0 -> continuous
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(dim, hidden), nn.GELU())
        self.normal = nn.Linear(hidden, 3)
        self.disp_bins = disp_bins
        if disp_bins:                      # categorical (FGM PixelLoss style)
            self.disp = nn.Linear(hidden, disp_bins)
        else:                              # continuous regression
            self.disp = nn.Linear(hidden, 1)
    def forward(self, h):
        x = self.trunk(h)
        n = torch.nn.functional.normalize(self.normal(x), dim=1)
        if self.disp_bins:
            return n, self.disp(x)         # logits (M,bins)
        return n, torch.tanh(self.disp(x)) # (M,1) in (-1,1)  (disp is small)
```

### Loss
- **Normal — cosine + (optional) L2.** Primary: `loss_n = (1 - <n_pred, n_gt>).mean()`
  (orientation-aware; ShapeNetPart normals are consistently oriented, so do **not** use the
  sign-ambiguous `|cos|`). Optionally add `λ·‖n_pred - n_gt‖²` for stability.
- **Displacement.**
  - *Continuous (RECOMMENDED):* `loss_d = smooth_l1(disp_pred, disp_gt)` (or L2, matching
    ocnn `autoencoder.py:46`). Displacement is a smooth 1-D scalar with a unimodal residual
    distribution → regression is the right inductive bias, 1 output channel, no bin
    boundaries, no quantization error in the final mesh.
  - *Categorical (FGM PixelLoss analogue), only if you want a tokenizer-free likelihood:*
    bucket `disp ∈ [-0.5, 0.5]` into 256 bins, `loss_d = cross_entropy(logits, bin_gt)`,
    decode by bin-center (or soft-argmax expectation). This mirrors FGM's per-pixel 256-way
    softmax and gives a proper sampling distribution, but adds ±1/512 quantization noise to
    the surface and 256 output channels.

**Recommendation: CONTINUOUS for both** (cosine normal + smooth-L1 displacement). It is what
ocnn uses, is deterministic, and yields the smoothest mesh. Reserve the **256-way
categorical** displacement for later, only if FOAR must produce a *sampled, multi-modal*
geometry distribution (then it is the faithful FGM-style per-leaf head: discrete softmax
exactly like FGM's `PixelLoss`).

### Wiring into FOAR (training)
At depth `d == depth` leaves (after the loop's final `H = scatter_child_contexts(ctx, ...)`),
run the head on `H`, fetch `target = octree.get_input_feature('ND', nempty=True)`
(non-empty order at `depth`, identical ordering to `H`), and add
`loss_geo = loss_n + λ_d·loss_d` to the occupancy loss. **Mask:** only finest-depth
non-empty leaves contribute (they are exactly the rows of `H`/targets). During
`generate()`, after the final `grow_and_split`, run the head on the surviving `H`, write
`octree.features[depth] = cat([n, disp], 1)` and call `leaves_to_oriented_points` →
Poisson.

---

## 5. Risks / gotchas
- **Order alignment.** `H` at the finest level, `octree.normals[d]`, and
  `get_input_feature('ND', nempty=True)` are all in **non-empty node order** at `depth`.
  Verify with a shape-and-count assert (same as `octree_utils.child_occupancy`’s assert).
- **Generated octree has no `points[d]`.** After `generate()`, `octree.points[depth] is
  None`; `to_points` then falls back to voxel centers (`octree.py:600-603`). Our decode uses
  the **predicted** `disp`/`n` (not `points[d]`), so this is fine — but never call
  `get_input_feature('ND')` on a generated octree (it would read `points[d]=None`).
- **Displacement only corrects along the normal.** Cross-normal surface position inside a
  voxel is *not* represented (by construction). This is acceptable at depth ≥ 6; at coarse
  depth the surface is under-resolved. Match ocnn: use depth 6–8.
- **Poisson needs consistent normal orientation.** ShapeNetPart normals are oriented; FOAR
  must not flip them. Cosine (signed) loss preserves orientation; `|cos|` would break Poisson.
- **open3d not installed** (and not in `pyproject.toml`); needs `uv add open3d`. If that
  wheel is undesirable, use `pymeshlab` (also needs adding) or the existing skimage marching
  -cubes fallback.
- **tanh squashing** of displacement caps it at ±1 voxel; ND displacements are well within,
  but if you scale displacement units differently, re-check the range.
- **Empty / tiny shapes.** A leaf with a single member point still has a valid normal but a
  noisy displacement; smooth-L1 (not L2) limits the damage.
