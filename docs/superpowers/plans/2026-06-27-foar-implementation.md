# FOAR Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans. Steps use checkbox (`- [ ]`) syntax. Tests are real `pytest` files where invariants are checkable; ML training loops are validated by smoke runs + overfit sanity, not unit tests.

**Goal:** Implement and validate FOAR (Fractal Octree AutoRegressive) vs a flat multiscale-AR baseline for unconditional ShapeNet-airplane shape generation on occupancy octrees.

**Architecture:** Shared octree primitives (ocnn) + two generators sharing data/eval: (1) flat OctGPT-lite transformer over a serialized multiscale occupancy sequence; (2) FOAR weight-shared per-node recursive sub-generator. Train on 2×4090, evaluate with point-cloud metrics (1-NNA/MMD/COV).

**Tech Stack:** Python 3.10, PyTorch 2.5.1+cu124, ocnn 2.3.2, numpy, trimesh, scikit-image, einops, pytest.

---

## File structure

```
src/foar/
  __init__.py
  data/
    shapenetpart.py      # parse .txt point clouds + splits -> normalized (xyz,normals)
    octree_dataset.py    # build ocnn octrees, occupancy targets, collate, cache
  octree_utils.py        # occupancy gather/scatter, parent<->child index maps, points/mesh export
  models/
    blocks.py            # TransformerBlock, RoPE3D, embeddings (octant/depth/pos), MLP head
    flat_baseline.py     # OctGPT-lite: serialized multiscale-AR over occupancy
    foar.py              # FOARNode + recursion (train per-depth, sample depth-first)
  train.py               # unified trainer (model-agnostic), AMP, ckpt, tb
  sample.py              # generate N octrees -> point clouds + meshes
  eval_metrics.py        # wrap octgpt evaluation_metrics (1-NNA/MMD/COV/JSD)
  config.py              # dataclass configs
configs/
  flat_d6.yaml, foar_d6.yaml, foar_d6_ablations/*.yaml, foar_d7.yaml
tests/
  test_octree_roundtrip.py
  test_occupancy_targets.py
  test_foar_context_maps.py
  test_sampling_validity.py
scripts/
  prepare_data.py        # extract + cache octrees
  download_data.py        # documents/repeats the HF download
```

---

### Task 1: ShapeNetPart airplane data loader

**Files:** Create `src/foar/data/shapenetpart.py`, `tests/test_data.py`

- [ ] **Step 1**: Implement `load_split(root, synset='02691156', split='train') -> list[str]` reading `train_test_split/shuffled_{split}_file_list.json` (entries like `shape_data/02691156/<id>`), filtering to the synset, returning absolute `.txt` paths under `root/<synset>/<id>.txt`.
- [ ] **Step 2**: Implement `load_pointcloud(path) -> (xyz[N,3] float32, normals[N,3] float32)` via `np.loadtxt` (cols 0-2 xyz, 3-5 normals); ignore seglabel col 6.
- [ ] **Step 3**: Implement `normalize(xyz) -> xyz` : center by bbox center `(min+max)/2`, scale by `0.95/max_half_extent` so coords ∈ [-0.95,0.95].
- [ ] **Step 4**: Test: counts per split > 0 (train ~2000), a loaded cloud has shape (N,3) with N≥1024 and normalized coords within [-0.96,0.96]. Run `pytest tests/test_data.py -v`.
- [ ] **Step 5**: Commit.

### Task 2: Octree build + occupancy targets

**Files:** Create `src/foar/octree_utils.py`, `src/foar/data/octree_dataset.py`, `tests/test_octree_roundtrip.py`, `tests/test_occupancy_targets.py`

- [ ] **Step 1**: `build_octree(xyz, normals, depth, full_depth) -> ocnn Octree` (Points → Octree.build_octree → merge_octrees([o]) → construct_all_neigh).
- [ ] **Step 2**: `occupancy_targets(octree, full_depth, depth) -> dict[d] = LongTensor[(n_nonempty_parents_d, 8)]` = `(octree.children[d+1] >= 0).view(-1,8).long()`; assert `n_nonempty_parents_d == octree.nnum_nempty[d]`.
- [ ] **Step 3**: `parent_child_index(octree, d)` returning, for each occupied octant at depth d (in `.view(-1,8)` order), the row index of its child node at depth d+1 (for context scatter). Use `children[d+1]>=0` mask + cumulative arange.
- [ ] **Step 4 (roundtrip test)**: build octree from a cloud at D=5; assert sum over depths of occupied-octant counts equals `nnum_nempty[D]`; re-materialize via `init_octree`+`octree_split`(GT occupancy)+`octree_grow` reproduces identical `nnum_nempty` per depth. Run pytest.
- [ ] **Step 5 (targets test)**: assert each `occupancy_targets[d]` has rows == `nnum_nempty[d]` and values ∈ {0,1}, and at least one 1 per row above full_depth. Commit.

### Task 3: Octree → points/mesh export

**Files:** modify `src/foar/octree_utils.py`, `tests/test_sampling_validity.py`

- [ ] **Step 1**: `octree_to_points(octree, depth, n=2048) -> np.ndarray[n,3]` from `xyzb(depth, nempty=True)` voxel centers rescaled to [-1,1]; random subsample/repeat to n.
- [ ] **Step 2**: `octree_to_mesh(octree, depth) -> (verts,faces)` via `ocnn.nn.octree2voxel` occupancy grid → `skimage.measure.marching_cubes(level=0.5)`.
- [ ] **Step 3**: Test: from a real airplane octree D=6, `octree_to_points` returns (2048,3) in [-1,1]; mesh has >0 verts. Commit.

### Task 4: Shared model blocks

**Files:** Create `src/foar/models/blocks.py`, `tests/test_blocks.py`

- [ ] **Step 1**: `RoPE3D` precompute for octant coords; `TransformerBlock(dim,heads,mlp_ratio,causal=False, cross=False)` (pre-norm, MHA with optional RoPE + optional cross-attn to cond, SwiGLU MLP).
- [ ] **Step 2**: Embeddings: `OctantPosEmb` (8 learned, indexed by z-order octant 0..7), `DepthEmb(nn.Embedding(max_depth+1,dim))`, `AbsPosEmb3D` (sinusoidal over rescaled coords).
- [ ] **Step 3**: Test: block forward on (B,8,dim) returns same shape; gradients flow. Commit.

### Task 5: Flat baseline (OctGPT-lite)

**Files:** Create `src/foar/models/flat_baseline.py`, `tests/test_flat_forward.py`

- [ ] **Step 1**: Serializer: `octree_to_sequence(octree, full_depth, depth) -> (split_bits[L], depth_ids[L], coords[L,3])` concatenating per-node split bits across depths `F..D-1` with z-order; split bit = `(children[d]>=0)` at depth d (per-node, all-nodes space → depad to nonempty).
- [ ] **Step 2**: `FlatAR(dim,layers,heads,max_depth)`: token = `Embedding(3,dim)`(0/1/mask) + depth-emb + pos-emb; transformer with **depth-causal mask** (attend depths ≤ own); MaskGIT training (random mask ratio truncnorm, CE on masked).
- [ ] **Step 3**: `forward(batch) -> loss`; `generate(batch_size)` outer loop depths F→D-1, per-depth MaskGIT decode then octree_split/grow.
- [ ] **Step 4**: Test: forward on a small batch returns finite scalar loss; generate(2) returns 2 valid octrees (nnum_nempty[D]>0). Commit.

### Task 6: FOAR model

**Files:** Create `src/foar/models/foar.py`, `tests/test_foar_context_maps.py`

- [ ] **Step 1**: `FOARNode(dim,layers,heads)`: input (M,8,dim) octant tokens + cond tokens [proj(h_v), proj(global), guiding]; bidirectional blocks; outputs per-octant hidden `Z (M,8,dim)` and occupancy logits `(M,8,2)`.
- [ ] **Step 2**: `FOAR.forward(octree_batch)`: per-depth loop F..D-1; gather parent contexts `H_d` (root = learned embed at F); run FOARNode; CE vs occupancy targets; scatter occupied-octant `Z` → `H_{d+1}` using `parent_child_index`. Sum weighted CE. Include global-summary pool of depth-F features and optional neighbor cond (configurable flags).
- [ ] **Step 3**: `FOAR.generate(batch_size)`: depth-first/per-depth materialization (init_octree → loop: decode occupancy → octree_split/grow → scatter contexts to children).
- [ ] **Step 4 (context map test)**: on a real octree, verify `H_{d+1}` rows align with the actual child nodes: the count of scattered contexts == `nnum_nempty[d+1]`, and a synthetic "context = parent node id" round-trips so child's stored parent id == its true parent (via `children`/Morton `>>3`). Run pytest.
- [ ] **Step 5**: Test: forward returns finite loss; generate(2) yields valid octrees. Commit.

### Task 7: Trainer

**Files:** Create `src/foar/train.py`, `src/foar/config.py`

- [ ] **Step 1**: Config dataclasses (data depth/full_depth, model type+dims, optim lr/epochs/bs, flags for FOAR ablations).
- [ ] **Step 2**: Trainer: dataset+collate (batch octrees via merge), AMP, AdamW, cosine/constant lr, grad-clip, checkpointing, tensorboard, periodic sample dump. Model-agnostic (`build_model(cfg)`).
- [ ] **Step 3 (overfit sanity)**: script `scripts/overfit.py` trains on 4 airplanes for 300 steps; assert occupancy accuracy > 0.95 and a generated sample resembles input (Chamfer to nearest train shape below threshold). This is the key correctness gate before full training.
- [ ] **Step 4**: Commit.

### Task 8: Sampling + eval

**Files:** Create `src/foar/sample.py`, `src/foar/eval_metrics.py`, `scripts/prepare_eval_ref.py`

- [ ] **Step 1**: `sample.py`: load ckpt, generate N octrees, export 2048-pt clouds (npz) + a few meshes (obj) + a render grid (matplotlib 3D scatter).
- [ ] **Step 2**: `eval_metrics.py`: wrap `external/octgpt/metrics/evaluation_metrics.py` (`compute_all_metrics`, `jsd_between_point_cloud_sets`); build reference set = val airplanes sampled to 2048 pts, same normalization; compute 1-NNA/MMD/COV (CD&EMD)+JSD for a generated npz.
- [ ] **Step 3**: Test: metrics on (ref vs ref) give 1-NNA≈0.5 region sanity; on identical sets MMD≈0. Commit.

### Task 9: Configs + run scripts

- [ ] **Step 1**: Write `configs/flat_d6.yaml`, `configs/foar_d6.yaml`, ablation configs (A1 no-global, A2 no-neighbors, A3 no-guiding, A4 no-sharing, A5 octant-AR), `configs/foar_d7.yaml`.
- [ ] **Step 2**: `scripts/run_all.sh` documenting training+sampling+eval per config. README with full reproduction. Commit.

### Task 10: Experiments + report

- [ ] Run overfit sanity (gate) → train B + F0 (parallel on 2 GPUs) → samples + metrics → ablations → D=7 stretch → collect results table + figures → write LaTeX report.

---

## Self-review notes
- Spec coverage: data(T1), repr/targets(T2), export(T3), blocks(T4), baseline(T5), FOAR(T6), train(T7), eval(T8), configs/ablations(T9), experiments+report(T10) — all spec sections mapped.
- Key correctness gates: octree roundtrip (T2), context-map alignment (T6.4), overfit-4 (T7.3) — these catch the high-risk bugs (occupancy indexing, parent→child context scatter) before expensive training.
- Fairness: T7 trainer is model-agnostic; B and F0 share data/optim/eval; param budgets matched in configs.
