# O-CNN / ocnn-pytorch: Octree Data Structure & Operations

Source studied: `external/ocnn-pytorch` (Peng-Shuai Wang, version **2.3.2**, pure-PyTorch O-CNN).
Goal: understand the octree data structure and ops we will reuse for a 3D octree generative model.

All file paths below are relative to
`/mnt/home/huangrunzhong/code/PKU/FGC-project/external/ocnn-pytorch/`.

---

## 0. TL;DR mental model

- An **octree** is a *hierarchy of sparse voxel grids*, one grid per depth `d`.
  At depth `d` the world is a `2^d x 2^d x 2^d` grid; only the voxels intersecting
  the surface are kept ("non-empty").
- **Key invariant**: if an octree node has children, it has *exactly 8* (a 2x2x2
  block). Some of those 8 are empty, some non-empty. The split pattern of a node
  is therefore an **8-bit occupancy mask**.
- Each depth stores **flat 1-D tensors** indexed by node id. Two id spaces exist:
  *all nodes* (length `nnum[d]`, always a multiple of 8 above `full_depth`) and
  *non-empty nodes* (length `nnum_nempty[d]`). `children[d]` is the bridge between
  them.
- Construction is purely arithmetic on **Morton / "shuffled" keys**: scale points
  to `[0, 2^depth]`, interleave bits into a 64-bit key, sort & unique, then derive
  parents by `key >> 3`.

---

## 1. The `Octree` class (`ocnn/octree/octree.py`)

`Octree(depth, full_depth=2, batch_size=1, device='cpu')`.

- `depth`: finest octree depth (e.g. 6 -> 64^3 grid).
- `full_depth`: depths `0..full_depth` are forced **dense/full** (every node
  exists & is non-empty). This guarantees the decoder always has a fixed-size
  "root" tensor of `batch_size * 8^full_depth` nodes (e.g. full_depth=2 -> 64
  nodes/sample). Convolutions/pooling never go below `full_depth`.
- **Coordinate convention (critical)**: the input point cloud MUST be in
  `[-1, 1]`; a good practice is `[-0.99, 0.99]` to keep a margin (docstring lines
  37-40). Internally scaled to `[0, 2^depth]`.

### 1.1 Per-depth storage (lists indexed `[0 .. depth]`)

Set in `reset()` (lines 55-77). Each is a Python list of length `depth+1`; entry
`[d]` is a 1-D / 2-D tensor for that depth (or `None`):

| field | dtype/shape | covers | meaning |
|---|---|---|---|
| `keys[d]` | int64 `(nnum[d],)` | **all** nodes | shuffled (Morton) key + batch id in high bits |
| `children[d]` | int32 `(nnum[d],)` | **all** nodes | `-1` if empty; else the **row index of this node within the non-empty list** at depth `d` (i.e. the pointer used to address children at `d+1` and to gather features). This *is* the occupancy/split encoding. |
| `neighs[d]` | int32 `(nnum[d], 27)` | **all** nodes | indices of the 3x3x3 neighborhood (into all-nodes id space at `d`), `-1` = out of range |
| `features[d]` | float `(nnum_nempty[depth], C)` | **non-empty**, usually only at `depth` | extra per-point signals (e.g. colors) averaged per leaf |
| `normals[d]` | float `(nnum_nempty[depth], 3)` | **non-empty**, only at `depth` | averaged & renormalized normals per leaf |
| `points[d]`  | float `(nnum_nempty[depth], 3)` | **non-empty**, only at `depth` | average xyz of the points falling in each leaf, in `[0, 2^depth]` |
| `nnum` | int64 `(depth+1,)` | — | number of *all* nodes at each depth |
| `nnum_nempty` | int64 `(depth+1,)` | — | number of *non-empty* nodes at each depth |
| `batch_nnum`, `batch_nnum_nempty` | `(depth+1, B)` | — | per-sample counts (valid after `merge_octrees`) |

Lazily-built helper caches (`nempty_masks`, `nempty_indices`, `nempty_neighs`),
filled on demand by `nempty_mask/_index/_neigh`.

> **The "x","y","z","f" fields**: ocnn-pytorch does **not** store x/y/z/f as
> separate Octree members. xyz lives *implicitly inside the shuffled `keys`* and is
> decoded on demand via `xyzb()` / `key2xyz`. The "signal" fields are
> `points`, `normals`, and `features` (the latter = the "f" channel, e.g. color).
> The original C++ O-CNN exposed `x/y/z/feature` arrays; here they are `keys`
> (xyz) and `features` (f).

### 1.2 Shuffled / Morton key encoding (`ocnn/octree/shuffled_key.py`)

A node at depth `d` with integer coords `(x,y,z)` in `[0, 2^d)` and batch `b`
encodes to a 64-bit int64 key:

```
key = b << 48 | interleave(x, y, z)     # x,y,z each up to 16 bits
```

`interleave` packs bits as `... x_i y_i z_i ...` (3 bits per level, z is the LSB
of each triple). Bits 0..47 hold the Morton code (16 levels max), bits 48..62
hold the batch id (`b < 32768`).

- Encoding is table-driven (`KeyLUT`, lines 12-57): pre-computed `EX/EY/EZ` LUTs
  of size 256/512 make `xyz2key` a few indexed-ORs instead of a per-bit loop —
  fast & vectorized on GPU.
- `xyz2key(x, y, z, b=None, depth=16)` -> `key`  (lines 60-90).
- `key2xyz(key, depth=16)` -> `(x, y, z, b)`  (lines 93-115).
- Round-trip is bit-exact; `test/test_shuffled_key.py` verifies for 10k random
  coords up to 65536 and `b<32768` that `key2xyz(xyz2key(...)) == identity`.
- **Why "shuffled"**: the key bit-interleaves (shuffles) the x/y/z bits so that
  sorting by key == Z-order (Morton) traversal, which groups the 8 children of a
  parent contiguously. A parent's key is simply `child_key >> 3`; the child's
  local index within its 8 siblings is `child_key & 7`.

`Octree` accessors built on this:
- `key(depth, nempty=False)` — keys (optionally non-empty subset).
- `xyzb(depth, nempty=False)` -> `(x, y, z, b)` decoded ints (used by
  `octree2voxel`, upsampling, point export).
- `batch_id(depth, nempty=False)` = `keys[d] >> 48`.

### 1.3 Occupancy / split bits per node — the `children` array

This is the single most important structure for a generative model.

`children[d]` is an int32 array over **all** nodes at depth `d`:
- `children[d][i] == -1`  -> node `i` is **empty** (not split / not on surface).
- `children[d][i] == j >= 0` -> node `i` is the `j`-th **non-empty** node at depth
  `d`. That `j` is exactly the compaction index used to (a) gather the leaf
  features and (b) locate its 8 children at depth `d+1`, which occupy rows
  `8*j .. 8*j+7` of the all-nodes arrays at `d+1` (because each non-empty parent
  spawns 8 children; see `octree_grow`, lines 396-413).

So **the 8-bit child occupancy pattern of a node** is read from the *children
layer*:

```python
# node `i` at depth d is non-empty (children[d][i] = j >= 0).
# Its 8 children live at rows 8*j .. 8*j+7 at depth d+1.
# Occupancy = which of those 8 children are themselves non-empty:
def child_occupancy(octree, d, i):
    j = octree.children[d][i].item()          # parent's non-empty index
    assert j >= 0
    child_rows = slice(8 * j, 8 * j + 8)
    occ8 = (octree.children[d + 1][child_rows] >= 0)   # bool[8] in z-order
    bits = sum(int(b) << k for k, b in enumerate(occ8))  # 8-bit int if wanted
    return occ8, bits
```

The local index `k` (0..7) corresponds to `child_key & 7`, i.e. z-order
`(x_lsb, y_lsb, z_lsb)`. For the whole layer at once:

```python
nempty_d1 = octree.children[d + 1] >= 0       # bool[nnum[d+1]]
occ8_per_parent = nempty_d1.view(-1, 8)       # (num_nempty_parents_at_d, 8)
```

This `.view(-1, 8)` factorization is used everywhere (e.g. max-pool, line 34 of
`octree_pool.py`): every group of 8 consecutive nodes = one parent's children.

`nempty_mask(d)` = `children[d] >= 0` is exactly the per-node binary
split/occupancy label — and indeed the **AutoEncoder/OUNet training target**
(`projects/autoencoder.py:39`, `label_gt = octree.nempty_mask(d).long()`).

### 1.4 `build_octree` from `ocnn.octree.Points` (lines 201-287)

Signature: `build_octree(point_cloud: Points, bbmin=-1.0, bbmax=1.0) -> idx`.

Algorithm:
1. **Normalize** points from `[bbmin, bbmax]` to `[0, 2^depth]`
   (`point_cloud.normalize(..., scale=2**depth)`).
2. **Key + sort/unique**: `key = xyz2key(x, y, z, b, depth)`; then
   `torch.unique(key, sorted=True, return_inverse, return_counts)` -> `node_key`
   (unique leaf keys, sorted = Morton order), `idx` (point->leaf map), `counts`
   (points per leaf).
3. **Full layers** `0..full_depth`: `octree_grow_full(d)` builds dense grids.
4. **Build from `depth` down to `full_depth+1`** (loop lines 235-259): repeatedly
   compute parent keys `pkey = node_key >> 3`, `unique_consecutive` them, build the
   *augmented* all-nodes key array `(pkey<<3) + arange(8)` (so every parent gets
   its full 8-child block), and fill `children[d]` by scattering non-empty indices
   to address `(pidx<<3)|(node_key%8)`.
5. **full_depth layer**: scatter non-empty indices into the dense children array.
6. **Average the signal at the finest depth** (lines 272-281):
   `points[depth] = (scatter_add of scaled xyz) / counts`,
   `normals[depth] = F.normalize(scatter_add of normals)`,
   `features[depth] = scatter_add(features)/counts`.
   These are stored **only at `depth`** and only for non-empty leaves.

Returns `idx` (per input point, which leaf it landed in).

> Note: per-depth `neighs` are **not** built by `build_octree`. They are built
> lazily via `construct_neigh(d)` / `construct_all_neigh()`. In the standard
> pipeline `CollateBatch.__call__` (`ocnn/dataset.py:152`) calls
> `octree.construct_all_neigh()` after merging — **you must construct neighbors
> before any convolution**.

### 1.5 Neighbor lookup (`construct_neigh`, lines 419-454; `get_neigh`, 505-538)

- For `d <= full_depth` (dense): neighbors are computed directly from coords —
  decode key to xyz, add the 27-offset grid `range_grid(-1,1)`, re-encode, mark
  out-of-bounds as `-1`.
- For `d > full_depth` (sparse): neighbors are derived hierarchically from the
  parent's 27-neighborhood using two LUTs built in `reset()`:
  `lut_parent (8,27)` and `lut_child (8,27)`. For each of the 8 children, the
  candidate neighbor = `child_of(parent_neighbor) * 8 + child_local_offset`.
- `neighs[d]` has shape `(nnum[d], 27)` (full 3x3x3); `-1` marks missing.
- `get_neigh(depth, kernel='333', stride=1, nempty=False)` slices the 27 columns
  down to the requested kernel via `lut_kernel` (e.g. `'222'`,`'311'`,...);
  `stride=2` takes every 8th row (`[::8]`) = the first sibling, used for
  downsampling convs/pools.
- `search_key` / `search_xyzb` (lines 463-503) do `torch.searchsorted` on the
  sorted keys -> O(log n) point/voxel queries, returning `-1` for misses. Used by
  interpolation (`octree_interp.py`).

### 1.6 Growing / splitting an octree (generative side)

These are what a generative model calls to *materialize* a predicted octree:
- `octree_grow_full(d)` — make depth `d` a full dense grid (used for `0..full_depth`).
- `octree_split(split, d)` — given a per-node 0/1 tensor over **all** nodes at
  `d`, set `children[d]` accordingly via an exclusive cumsum (lines 326-363). `1`
  = node is non-empty/split. Guarantees at least one split node (boundary case).
- `octree_grow(d)` — allocate depth `d` as `8 * nnum_nempty[d-1]` nodes (each
  non-empty parent -> 8 children), set keys/children, optionally build neighbors
  (lines 365-417). Increases `self.depth` if `d == depth+1`.

Generation loop (see `AutoEncoder.decoder`, autoencoder.py:89-121):
for `d` from `full_depth` up to `depth`: predict 2-way split logits per node ->
`split = logit.argmax(1)` -> `octree.octree_split(split, d)` -> if `d < depth`:
`octree.octree_grow(d+1)`. At the finest depth, predict the per-leaf signal
(normals/displacement) and store into `octree.features[depth]`.

### 1.7 Batching & device

- `merge_octrees(list)` concatenates per-depth arrays, OR-ing batch id into key
  high bits and offsetting child indices by cumulative non-empty counts
  (lines 668-732). `Octree.init_like(octrees[0]).merge_octrees(...)` or the
  module-level `merge_octrees` wrapper.
- `to(device)/cuda()/cpu()` move all tensor lists; small count tensors stay on CPU.
- `init_octree(depth, full_depth, batch_size, device)` builds an empty full octree
  to `full_depth` (the decoder's starting point).

---

## 2. Octree NN operations (`ocnn/nn/`, exported via `ocnn.nn`)

### 2.1 `octree2col` / `col2octree` (`octree2col.py`)
- `octree2col(data, octree, depth, kernel_size='333', stride=1, nempty=False)`
  -> `(N, K, C)`: gathers, for each node, the features of its K neighbors
  (`K = product(kernel)`), using `get_neigh`; missing neighbors -> 0. This is the
  im2col that turns sparse conv into a single GEMM.
- `col2octree(...)` is the scatter-add adjoint (for backward / deconv).

### 2.2 Octree convolution (`octree_conv.py`)
- `OctreeConv(in_channels, out_channels, kernel_size=[3], stride=1, nempty=False,
  method='triton', use_bias=False, max_buffer=2e8)`.
  - weight shape `(kdim, in_c, out_c)`, `kdim = prod(kernel_size)`.
  - `forward(data, octree, depth) -> features`. Feature layout is `(N, C)` where N
    is `nnum[depth]` (or `nnum_nempty` if `nempty=True`).
  - `stride=2` downsamples `depth -> depth-1` (conv) ; for deconv `depth->depth+1`.
  - Three backends: `explicit_gemm` (full octree2col + one big GEMM, high memory),
    `block_gemm` (chunked GEMM, bounded by `max_buffer`, the portable default), and
    `triton` (implicit-GEMM CUDA kernel; **only** `kernel=[3,3,3]`, `stride=1`,
    CUDA, PyTorch>=2.7/2.8 — else auto-falls back to `block_gemm`, see
    `check_method`, lines 347-357). Pure Python/PyTorch, **no C++/CUDA build**.
- `OctreeDeconv(...)` — transposed conv (`is_conv_layer()=False`), upsampling.
- `nempty=True` => behaves like SparseConvNet/MinkowskiNet (compute only on
  non-empty nodes); `nempty=False` => computes on all nodes (needed for
  generation/reconstruction).
- Convenience blocks in `ocnn/modules/modules.py`: `OctreeConvBnRelu`,
  `OctreeConvBn`, `OctreeDeconvBnRelu`, `OctreeConvGnRelu`, `Conv1x1*` (1x1 conv =
  `torch.nn.Linear` over channels), `FcBnRelu`, `InputFeature` (wraps
  `get_input_feature`). Res blocks in `ocnn/modules/resblocks.py`.

### 2.3 Octree pooling (`octree_pool.py`)
- `octree_max_pool(data, octree, depth, nempty=False, return_indices=False)`:
  kernel 2 / stride 2; reshapes to `(-1, 8, C)` and maxes over the 8 children →
  `depth-1`. `octree_max_unpool` is the inverse.
- `octree_avg_pool(data, octree, depth, kernel, stride=2, nempty=False)` — sparse
  matrix average over the neighborhood.
- `octree_global_pool(data, octree, depth, nempty=False)` — per-sample mean
  (scatter_add over batch id) → `(B, C)`.
- Module forms: `OctreeMaxPool`, `OctreeMaxUnpool`, `OctreeAvgPool`,
  `OctreeGlobalPool`.

### 2.4 `octree_pad` / `octree_depad` (`octree_pad.py`)
Convert between the **non-empty** id space (`nnum_nempty`) and the **all-nodes**
id space (`nnum`):
- `octree_pad(data_nempty, octree, depth, val=0.0)` -> all-nodes tensor (empty
  rows filled with `val`).
- `octree_depad(data_all, octree, depth)` -> non-empty subset.
These are how features move between "dense per-layer" and "sparse leaf" layouts.

### 2.5 `octree2voxel` (`octree2vox.py`) — the visualization/export op
- `octree2voxel(data, octree, depth, nempty=False)` ->
  dense tensor `(B, 2^depth, 2^depth, 2^depth, C)`.
  Internally: `x,y,z,b = octree.xyzb(depth, nempty)`; `vox[b,x,y,z] = data`.
  Empty voxels stay 0. This is the bridge to a regular voxel grid (for
  marching cubes / `skimage`/`trimesh` meshing, or for saving a `.vox`).
- `Octree2Voxel(nempty)` module form.

### 2.6 Interpolation / upsampling (`octree_interp.py`)
- `octree_nearest_pts` / `octree_linear_pts(data, octree, depth, pts, nempty)`:
  trilinear/nearest sampling of octree features at arbitrary query points `pts`
  `(N,4)=(x,y,z,b)` scaled to `[0,2^depth)` (uses `search_xyzb`). `OctreeInterp`
  module rescales from `[bbmin,bbmax]`.
- `octree_nearest_upsample` / `OctreeUpsample` — feature upsampling `d -> d+1`.

### 2.7 Other (`ocnn/nn/__init__.py`)
`OctreeGroupConv`, `OctreeDWConv`, `OctreeBatchNorm/GroupNorm/InstanceNorm/Norm`,
`OctreeDropPath`, `search_value`/`octree_align` (resamples features from one octree
to another — used for OUNet skip connections across input/output octrees).

---

## 3. End-to-end pipelines

### 3.1 mesh / point cloud -> Points -> Octree -> per-node features

```python
import torch, ocnn
from ocnn.octree import Points, Octree

# 1) sample a point cloud with normals (e.g. trimesh.sample.sample_surface +
#    nearest-face normals), as float tensors:
xyz     = torch.from_numpy(pts).float()      # (N,3), MUST be in [-1, 1]
normals = torch.from_numpy(nrm).float()      # (N,3)
pc = Points(xyz, normals)                    # optionally features=colors (N,C)

# (optional augmentation: pc.rotate / pc.scale / pc.flip / pc.clip(-1,1))
inbox = pc.clip(min=-1, max=1)               # ensure strictly inside the box

# 2) build the octree
octree = Octree(depth=6, full_depth=2)       # 64^3 finest grid, dense to 4^3
octree.build_octree(pc)                      # bbmin=-1, bbmax=1 by default

# 3) (batch) merge + neighbors  — REQUIRED before convolutions
octree = ocnn.octree.merge_octrees([octree]) # or use ocnn.dataset.CollateBatch
octree.construct_all_neigh()

# 4) per-node input features at the finest depth (all nodes, padded)
feat = octree.get_input_feature('NDF', nempty=False)  # (nnum[depth], C)
#   'N' normals(3), 'D' surface displacement(1), 'L' local coord(3),
#   'P' global coord in [-1,1](3), 'F' extra features(k). See get_input_feature.
```

`ocnn.dataset.Transform` (`ocnn/dataset.py`) is the canonical wrapper: dict ->
`Points` -> augment -> `clip(-1,1)` -> `Octree.build_octree`. `CollateBatch`
merges a list and calls `construct_all_neigh`.

### 3.2 inverse: octree -> voxels / points / mesh

- **-> voxel grid** (visualization / marching cubes):
  ```python
  occ = (octree.children[depth] >= 0).float().unsqueeze(1)  # (nnum,1) occupancy
  vox = ocnn.nn.octree2voxel(occ, octree, depth, nempty=False)  # (B,D,D,D,1)
  # or export a feature volume by passing any (nnum, C) tensor.
  # then: skimage.measure.marching_cubes(vox[0,...,0].cpu().numpy(), level=0.5)
  ```
- **-> point cloud**: `octree.to_points(rescale=True)` returns a `Points` using the
  stored leaf `points`/`normals`/`features`, rescaled to `[-1,1]`. If `points` are
  absent (octree predicted by a net), it falls back to voxel centers
  `xyzb(depth, nempty=True)+0.5`.
- **-> oriented points then mesh** (the AE eval path,
  `projects/autoencoder.py:89-105`): decode normals + signed displacement from
  `octree.features[depth]`, place each surface point at
  `voxel_center + 0.5 + displacement*normal`, rescale to `[-1,1]`, then run Poisson
  / marching-cubes externally. (Meshing itself is done with `trimesh`/`scikit-image`
  outside ocnn — see `projects/requirements.txt`.)

---

## 4. Key APIs we'd call

**(a) Build an octree from a sampled point cloud**
```python
pc = ocnn.octree.Points(xyz, normals)          # xyz in [-1,1]
octree = ocnn.octree.Octree(depth, full_depth)
octree.build_octree(pc, bbmin=-1.0, bbmax=1.0)
octree = ocnn.octree.merge_octrees([octree]); octree.construct_all_neigh()
```

**(b) Read a node's 8 children occupancy**
```python
# per-node split/occupancy label for a whole depth (training target):
label = octree.nempty_mask(d).long()           # == (octree.children[d] >= 0)
# 8-bit pattern grouped by parent at depth d+1:
occ8 = (octree.children[d+1] >= 0).view(-1, 8)  # (#nonempty_parents_at_d, 8)
# single node i (see §1.3 child_occupancy helper)
```

**(c) Export to voxel grid for visualization**
```python
occ = (octree.children[depth] >= 0).float().unsqueeze(1)
vox = ocnn.nn.octree2voxel(occ, octree, depth)   # (B, 2^depth ,^3, 1)
```

**(d) Generative materialize (predict octree top-down)**
```python
octree = ocnn.octree.init_octree(depth, full_depth, batch_size, device)
for d in range(full_depth, depth+1):
    split = split_logits[d].argmax(1).int()     # 0/1 per node at depth d
    octree.octree_split(split, d)
    if d < depth: octree.octree_grow(d+1)        # builds neighbors too
octree.features[depth] = predicted_signal        # (nnum_nempty[depth], C)
```

---

## 5. Version / install / dependencies

- **Package**: `ocnn` v2.3.2 (`setup.py`). Install: **`pip install ocnn`** (PyPI),
  or `pip install .` from source. **No CUDA/C++ build step** — it is *pure
  PyTorch*; that is the headline benefit vs spconv/MinkowskiEngine.
- **Runtime deps** (`install_requires`): `torch`, `torchvision`, `numpy`,
  `packaging`. `python_requires>=3.6`.
- **PyTorch**: `>=1.6` works; docs say `>=1.9` recommended. **Triton-accelerated
  convs require PyTorch>=2.8.0 + CUDA + `triton`** and only kick in for
  `kernel=[3,3,3], stride=1`; otherwise it silently falls back to the pure-PyTorch
  `block_gemm`, so CPU-only / older-Torch usage is fully supported. On Windows you
  must `pip install triton-windows` manually for the Triton path. Set
  `OCNN_DISABLE_TRITON=1` to force-disable Triton.
- **Project examples** (`projects/`, autoencoder/completion/segmentation) also need
  `thsolver`, `tqdm`, `yacs`, `scipy`, `plyfile`, `tensorboard`, `scikit-image`,
  `trimesh`, `wget` (`projects/requirements.txt`) — these are NOT required by the
  `ocnn` library itself, only the example training scripts.

---

## 6. Relevance to our octree generative model

- The **split/occupancy bit per node = `children[d] >= 0`** is exactly the
  binary label O-CNN's AutoEncoder/OUNet predict per depth
  (`F.cross_entropy(logits[d], octree.nempty_mask(d).long())`,
  `projects/autoencoder.py:33-51`). An autoregressive/diffusion octree generator
  would predict these split bits coarse-to-fine and call
  `octree_split` + `octree_grow` to materialize the tree, then predict the leaf
  `features[depth]` (normals + displacement) for the surface.
- `OUNet` (completion) adds `octree_align` skip connections between an input octree
  and the growing output octree — directly relevant if we condition generation on a
  partial observation.
- For visualization at any stage: `octree2voxel` -> dense grid -> marching cubes;
  or `to_points` -> oriented point cloud -> Poisson meshing.
