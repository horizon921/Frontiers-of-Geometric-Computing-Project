# FOAR Round-2 Plan — Two New Contributions

Date: 2026-06-28. Author: PI. Scope: ShapeNet airplane (`02691156`), occupancy+normals data, 2x4090 + H100.

## 0. Where round-1 left us
- Basic FOAR loses to flat (global coherence; COV 4% vs 12%).
- Hybrid-FOAR (coarse cross-parent attention + fine recursion) MATCHES flat.
- FOAR has a memory-scalability edge (flat OOM near L~35k; FOAR runs L~73k at 4.2 vs 7.8 GB).
- Two open gaps: (i) occupancy-only -> blocky surfaces; (ii) we only MATCH, no clear WIN.

Round-2 closes both with two orthogonal contributions:
- **IDEA A (P1 / quality leap, helps ALL models): tokenizer-free smooth leaf geometry.**
  Per finest-leaf normal + signed displacement (ocnn `ND`), no VAE -> oriented points -> screened-Poisson smooth mesh.
- **IDEA B (the WIN regime): FOAR coarse-to-fine super-resolution / completion.**
  Condition on a real coarse octree truncated at depth K, recursively synthesize fine levels K+1..D; FOAR vs flat on paired CD/IoU + efficiency.

Both reuse existing code heavily and need no gated/watertight meshes — only the occupancy+normals we already have.

---

## IDEA A — Tokenizer-free smooth leaf geometry (no VAE)

### A.1 Exact per-leaf target (verified)
At finest depth `d = octree.depth`, for each NON-EMPTY leaf (order == `nnum_nempty[d]`):
- `n_v = normals[d]` — averaged unit normal (3).
- `disp_v = <frac(points[d]) - 0.5, n_v>` — signed along-normal offset of the average member point from the voxel center, in voxel units (1).
- `target_v = [n_v, disp_v]` == `octree.get_input_feature('ND', nempty=True)` (N,4).

Verified empirically in `.venv` on a depth-6 cloud: `get_input_feature('ND', nempty=True)` returns shape `(nnum_nempty[6], 4)`, normals unit, **disp range ~[-0.69, 0.80]** (NOTE: disp exceeds +-0.5, so a categorical bin grid, if ever used, must span ~[-0.9,0.9], not [-0.5,0.5]; the continuous tanh-x-cap path is fine because tanh caps at +-1). Targets are FREE — ocnn precomputes them in `build_octree`; we just slice. They live in the same non-empty node order that FOAR materializes finest leaves in (the `grow_and_split`/`scatter_child_contexts` mask).

### A.2 Leaf head (FGM-style, continuous; tokenizer-free)
`LeafGeometryHead(dim, hidden=64, disp_bins=0)` in `src/foar/models/blocks.py`:
- trunk: `Linear(dim, hidden) -> GELU`
- normal: `Linear(hidden, 3)` then `F.normalize(dim=1)` (unit)
- displacement (default continuous): `tanh(Linear(hidden, 1))` -> in (-1,1)
- optional categorical (reserved): `Linear(hidden, disp_bins)` with bins over `[-0.9, 0.9]` (FGM PixelLoss analogue); only if a sampled distribution is later wanted.

### A.3 Loss
- normal: `loss_n = (1 - (n_pred * n_gt).sum(1)).mean()` (signed cosine — orientation must be preserved for Poisson; do NOT use |cos|). Optional `+ 0.1 * ((n_pred-n_gt)**2).sum(1).mean()` for stability.
- displacement: `loss_d = F.smooth_l1_loss(disp_pred, disp_gt)` (smooth-L1 > L2: single-member leaves have noisy disp).
- total: `loss = occ_loss + lambda_geo * (loss_n + lambda_d * loss_d)`, default `lambda_geo=1.0`, `lambda_d=1.0`. Log mean-cosine and disp-MAE.

### A.4 Wiring into FOAR / Hybrid / flat (helps ALL models)
The leaf head is model-agnostic: it consumes per-finest-leaf hidden states `H` (in non-empty order at `depth`). Plumb a `use_leaf_geometry` flag through `Config` + `build_model`.
- **FOAR / Hybrid** (`models/foar.py`): the finest-level `H` is exactly the last `scatter_child_contexts(ctx, octree, depth-1)` (training) and the post-`grow_and_split` survivors (generation). Run the head on that `H`; same path works for hybrid (coarse-attn only changes coarse `H`, not the finest leaf order).
- **flat** (`models/flat_baseline.py`): after `_run`, slice the `depth_id == depth-1` tokens' hidden states... NOTE: flat predicts children FROM parents at `depth-1`, so it has no per-finest-leaf token. Two clean options:
  (a) **Recommended, minimal:** give flat (and FOAR) the head at the PARENT level: predict an 8x4 leaf-geometry tensor per `depth-1` parent (one 4-vector per child octant), masked to occupied children. This is symmetric across all three models (parent emits 8 occupancy logits AND 8 leaf 4-vectors), needs no new finest-level token, and the target is `get_input_feature('ND')` reshaped per parent via the same children mask.
  (b) FOAR-only finest-`H` head (note's original); skip flat geometry. Use only if (a) is awkward.
  -> **Go with (a)**: a per-parent `Linear(dim, 8*4)` head, gather the 4-vectors of occupied children via `children[depth] >= 0`, train against ND targets. Identical for FOAR/Hybrid/flat -> the smooth-mesh quality leap applies to every model and keeps the comparison fair.

### A.5 Generation + meshing
- After the final occupancy step, run the leaf head; `octree.features[depth] = cat([n_pred, disp_pred], 1)` (NEVER call `get_input_feature('ND')` on a generated octree — `points[depth] is None`).
- `leaves_to_oriented_points(octree, depth, signal, batch_idx)` in `octree_utils.py` (mirror ocnn `octree2pts`):
  `n=normalize(signal[:,:3]); disp=signal[:,3:4]; xyz=stack(xyzb)+0.5+disp*n; xyz=xyz/2**(depth-1)-1`; return `pos[b==idx], n[b==idx]`.
- `octree_to_smooth_mesh(octree, depth, batch_idx, method='poisson')`:
  - primary: `open3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=8, scale=1.1)` + density-quantile trim (`dens > quantile(dens, 0.02)`), `compute_vertex_normals()`.
  - fallback: existing `octree_to_mesh` (skimage marching cubes, blocky) — keep as debug/no-dep path.
- **DEP GAP:** `open3d>=0.19.0` is listed in `pyproject.toml` but NOT installed in `.venv` (verified `import open3d` fails). Run `uv sync` / `uv add open3d` first; if the wheel is problematic on the cluster, `uv add pymeshlab` (screened Poisson) is the drop-in alternative. `trimesh`, `scikit-image`, `pymcubes`, `scipy` are already installed.
- Wire into `sample.py`: when `use_leaf_geometry`, export `octree_to_smooth_mesh`; keep blocky export behind a flag.

### A.6 Tests
- assert leaf-target count/order == `nnum_nempty[depth]` (already verified).
- round-trip: decoding `get_input_feature('ND')` reproduces along-normal surface position.
- generate -> head -> oriented-points -> Poisson smoke test produces a non-empty mesh.

---

## IDEA B — FOAR coarse-to-fine super-resolution / completion (the WIN regime)

### B.1 Why this is the regime where recursion structurally fits
FOAR's only documented weakness is a deep child lacking a path to the global root (symmetry/thin wings degrade). Under coarse conditioning the depth-K octree IS the global skeleton; fine detail becomes bounded, order-free, 8-token LOCAL problems that weight-shared recursion solves in parallel at O(8) attention and O(active-nodes) memory, never serializing the tree. Hypothesis: FOAR-SR matches flat on CD/F-score at D=6 and strictly WINS on memory/scaling at D=7 (where flat OOMs), reproducing the hybrid result WITHOUT the coarse-attention crutch (testable via FOAR-SR-local ablation).

### B.2 Data construction (truncate real octrees — no rebuild)
Reuse `AirplaneOctreeDataset` to build each shape to depth D (full_depth=2). The SAME tree serves both as GT (depths <=D) and as the condition source (its levels <=K). Truncate by only iterating depths `< D` and scoring only `d >= K`. Sweep `K in {2,3,4}`; **K=2 is the near-unconditional control that should reproduce the round-1 gap (the crossover)**; K=3-4 should close/reverse it. D=6 primary, D=7 for the scaling plot.

### B.3 Conditional FOAR (what changes)
- **forward** (add effective `start_depth=K`): initialize finest `H` not from `self.root` but by teacher-forcing `FOARNode` over the GIVEN coarse levels `base_depth..K-1` (derive the depth-K parent contexts `h_v` from real geometry) WITHOUT adding their occupancy loss; compute occ loss + acc only for `d in [K, D-1]`. Keep `use_global` accumulator running over the given coarse levels so `g` summarizes the real skeleton.
- **generate_sr(coarse_octree, device, temperature)**: take the REAL coarse octree already grown/split to depth K, recover depth-K non-empty contexts by teacher-forcing `FOARNode` over its real children, then loop `d=K..D-1` exactly like current `generate` (`_sample_occ` -> `grow_and_split` -> `scatter_child_contexts`) but starting from the real tree and never re-sampling levels <=K.

### B.4 Conditional flat (matched control)
- **forward**: include depths `base_depth..K` as REAL given tokens; build the CE loss only over `d >= K` (mask out `d < K`). The existing depth-causal mask in `_run` already lets fine attend to given coarse.
- **generate_sr**: pre-populate the octree to depth K from the real coarse octree; loop `d=K..D-1` with `tokens = all depths <= d` (coarse given + so-far generated), predict only the `depth_id==d` slice (the existing `cur` slice already does this), `grow_and_split`.
- ROUND-TRIP CORRECTNESS TEST: truncate a real tree to K, regenerate K..D teacher-forced, assert it reproduces tree_full (validates seeding/`construct_all_neigh`/children consistency).

### B.5 Evaluation (paired, fine depth) — extend `eval_metrics.py`
- **Paired CD**: mean over shapes of `_chamfer_sq` DIAGONAL (same shape index) of generated-fine vs the SAME airplane's `tree_full`. Sample with `octree_to_points_clean` for both (fairness).
- **F-score@tau**: precision/recall at threshold (sweep tau on val; default 0.02 in [-1,1]).
- **IoU**: `octree_to_voxel_grid(gen)` vs `octree_to_voxel_grid(gt_full)` at depth D (secondary — interior-dominated; lead with paired CD + F-score).
- **Per-depth fidelity curve** K+1..D (headline plot, FOAR-SR vs FlatAR-SR).
- **Memory + wall-clock** at D=6 and D=7 (reuse scaling benchmark) — the DECISIVE plot if CD merely ties at D=6 (flat OOM near L~35k, FOAR ~4.2 vs 7.8 GB).
- Lock tau, val-tuned binarization threshold, normalization, and point-sampling identically across both models or paired CD is not comparable.
- Keep set-level COV/MMD/1-NNA as a diversity sanity.

### B.6 Ablations
- (a) **FOAR-SR-local** (`use_global=false`, `use_coarse_attn=false`): should now be COMPETITIVE because the coarse condition supplies global structure — the core scientific claim.
- (b) **K-sweep crossover**: K=2 reproduces the unconditional gap (FOAR loses); K=3-4 closes/reverses it.
- (c) **model-generated coarse** (robustness): feed the unconditional model's coarse octree (compounding errors) — favors recursion less but still neutralizes the global-coherence deficit only partially.

---

## RANKED ACTIONS (1-2 days, 2x4090 + H100)

Ordered by value x feasibility, reusing existing code, no gated meshes.

1. **[~2-3 h, low risk] Idea A targets + per-parent leaf head + losses + fine-tune (P1 quality leap, helps ALL models).**
   Add `leaf_geometry_targets()`, `LeafGeometryHead` (per-parent 8x4, option (a)), plumb `use_leaf_geometry`, add `loss_geo` to FOAR + Hybrid + flat. Fine-tune the EXISTING depth-6 checkpoints (occupancy frozen-ish or low-LR) for ~50-150 epochs to learn the geometry head — fast, since occupancy is already trained. Highest value: a visible qualitative win for every model with the smallest code change and free targets.

2. **[~1 h, low risk] Idea A meshing + sample wiring + smoke test.**
   `uv add open3d` (or pymeshlab fallback), `leaves_to_oriented_points`, `octree_to_smooth_mesh` (Poisson + density trim, skimage fallback), wire `sample.py`, render before/after grids. Produces the headline before/after smooth-vs-blocky figure.

3. **[~3-4 h, medium risk] Idea B conditional forward/generate for FOAR + flat + round-trip test.**
   Add `super_res` config (K, D), refactor `FOAR.forward`/`generate_sr` and `FlatAR.forward`/`generate_sr` for `start_depth=K`, add the truncate->regenerate round-trip correctness test. This is the scaffolding for the WIN; medium risk because the depth-K teacher-forcing of `h_v` and loss masking must be exactly aligned.

4. **[~2 h, low risk] Idea B paired eval + K-sweep training/fine-tune at D=6.**
   Extend `eval_metrics.py` (paired CD, F-score@tau, IoU); fine-tune existing D=6 checkpoints with `d<K` loss masked (cheaper than from-scratch) for K in {2,3,4}; produce the per-depth curve + crossover table. Delivers the CD/F-score comparison and the K=2 control.

5. **[~1-2 h, medium risk, H100] Idea B D=7 scaling plot — the decisive WIN.**
   Reuse the scaling benchmark to log peak GPU mem + wall-clock for FOAR-SR vs FlatAR-SR at D=6 and D=7 (expect flat OOM, FOAR runs). On the H100 push D=7 to a larger L. This is the clean "matches at D=6, wins on cost at D=7" headline; medium risk = D=7 octree build + flat OOM handling.

6. **[~1 h, low risk] Idea B FOAR-SR-local ablation + model-generated-coarse robustness.**
   The scientific claim (recursion needs no global crutch once coarse is given) + the realism check. Cheap given 3-4 are done.

7. **[~30 min, low risk] Novelty framing in the report.**
   Reframe as "first TOKENIZER-FREE fractal octree AR" + "first controlled fractal-vs-flat study at matched compute"; cite Fractal3DGen (OpenReview JP7UMnzOqc) as concurrent fractal-but-VAE work; add Idea A (VAE-free smooth surface) and Idea B (recursion's super-res sweet spot) as the two pillars.

---

## RISKS (cross-cutting)
- **open3d not installed** despite being in `pyproject.toml` (`import open3d` fails in `.venv`) — `uv sync`/`uv add open3d`, else pymeshlab; skimage blocky fallback always available.
- **Order alignment (A):** finest `H`, `normals[d]`, `get_input_feature('ND')` are all non-empty-order at depth — assert equal length/order or geometry scrambles. Per-parent option (a) sidesteps the need for a finest-level token and keeps flat in scope.
- **Generated octree `points[depth] is None` (A):** decode MUST use predicted disp/n; never call `get_input_feature('ND')` post-generation.
- **disp exceeds +-0.5** (measured ~[-0.69,0.80]): continuous tanh-cap at +-1 is fine; a categorical grid (if ever used) must span ~[-0.9,0.9], not [-0.5,0.5].
- **Poisson needs consistent normal orientation (A):** signed cosine loss preserves it; |cos| breaks Poisson (holes/inversions).
- **Conditioning helps BOTH models (B):** FOAR may only TIE flat on CD at D=6 — lean the contribution on memory/scaling at D=7; frame D=6 as "matches at lower cost."
- **K too small (B)** collapses to the unconditional regime (FOAR loses) — report K=2 honestly as the controlled crossover, not a failure.
- **Train/gen distribution shift (A & B):** heads/recursion trained on GT-leaf contexts, applied to generated-leaf contexts; mitigate with existing `flip_prob` context noise + low temperature + (B) the shorter K+1..D depth span.
- **Metric drift (B):** lock tau, val threshold, normalization, point-sampling across both models.
- **Novelty erosion:** Fractal3DGen (ICLR 2026 sub.) claims first-fractal-in-3D and beats OctGPT — but is VAE-based; our defensible niche is tokenizer-free + the controlled study. Monitor OpenReview JP7UMnzOqc decision.

## Pointers
- `src/foar/models/foar.py` (FOAR.forward/generate, FOARNode), `models/flat_baseline.py`, `models/blocks.py`.
- `src/foar/octree_utils.py` (new_gen_octree, grow_and_split, child_occupancy, scatter_child_contexts, octree_to_points_clean, octree_to_voxel_grid, octree_to_mesh).
- `src/foar/eval_metrics.py`, `src/foar/sample.py`, `src/foar/config.py`, `src/foar/train.py:build_model`.
- `external/ocnn-pytorch/ocnn/octree/octree.py` (get_input_feature ND, build_octree avg signal), `projects/autoencoder.py` (octree2pts).
- Notes: `research/notes/07_leaf_geometry.md`, `08_superres_survey.md`, `09_newer_3dAR.md`.
