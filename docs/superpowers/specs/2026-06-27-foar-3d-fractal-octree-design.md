# Design — FOAR: Fractal Octree AutoRegressive 3D Shape Generation

**Date**: 2026-06-27
**Project**: 几何计算前沿 课程大作业 — 选题「3D 分形自回归模型」
**Team**: 黄闰中, 王宇泽, 郁凯文
**Hardware**: 2× RTX 4090 (24 GB), CUDA 12.8 · **Deadline**: 2026-07-05

---

## 1. Problem & contribution

Extend Kaiming He et al.'s **Fractal Generative Model (FGM)** — whose signature is *model-calls-model* recursion (a generator recursively invokes smaller generators per spatial sub-region, bottoming out in a tokenizer-free categorical head) — from 2D images to **3D shape generation over octrees**.

**Key observation** (from the literature survey, `research/RESEARCH_SYNTHESIS.md`): every published 3D autoregressive generator (OctGPT, G3PT, Uni-3DAR, …) is **flat** — *one* transformer over the whole serialized multiscale token sequence, scaled with windowed/dilated attention, and almost all need a **separately-trained VAE/VQ tokenizer**. **No published 3D model does true FGM-style per-node recursion over an octree.** An octree is itself a recursive data structure, so a recursive *model* matches the data's own factorization.

**Our contribution** — **FOAR (Fractal Octree AutoRegressive)**:
1. **(P1) Tokenizer-free / VAE-free** octree generation: model the raw per-node occupancy directly (no BSQ/VQ-VAE), the 3D analogue of FGM dropping the image tokenizer.
2. **(P2) Recursion that never serializes the whole tree**: each octree node is expanded by a **weight-shared** sub-generator over only its **8 children** (sequence length 8), conditioned on the parent's hidden state — attention is `O(8²·#nodes)` per depth instead of `O((Σ nodes)²)` global. Resolution = "recurse one depth deeper", not "longer sequence".
3. A **controlled scientific comparison** isolating *fractal recursion vs. flat AR*: FOAR vs. a self-built **flat multiscale-AR baseline (OctGPT-lite)** on the **same** occupancy-octree representation, **same** data, **same** compute budget. (Avoids the confound of a separately-trained VAE.)

This is explicitly a *different point in design space*, not a claim to beat OctGPT's FID. Success = FOAR **matches** flat-AR quality on equal footing while being VAE-free and structurally cheaper, with measured ablations on the central risk (global coherence under locality).

---

## 2. Data & representation

### 2.1 Dataset
- **ShapeNetPart airplane** (synset `02691156`), from `zhangtao-whu/point_cloud_datasets` (ungated, `shapenetcore_partanno_segmentation_benchmark_v0_normal.zip`). ~2690 airplane shapes, each a point cloud with **XYZ + per-point normals** and official **train/val/test** splits. Count is comparable to the PC15k airplane-train (2832) used by LION/PointFlow; same underlying ShapeNet airplanes.
- Rationale: fully self-contained (no gated ShapeNet license), normals available (enable a nicer surface + an optional leaf normal head), standard splits.
- Secondary reference (optional): the 256 PC15k airplane **test** clouds (`Sy-SU/ShapeNetCore.v2.PC15k`) for cross-checking normalization only.

### 2.2 Preprocessing → octree
For each shape:
1. Normalize points to `[-0.95, 0.95]^3` (center by bbox center, scale by max half-extent; ocnn requires `[-1,1]`).
2. Build an `ocnn.octree.Octree(depth=D, full_depth=F)` from `ocnn.octree.Points(xyz, normals)` (`build_octree`, then `construct_all_neigh`).
3. **Main config**: `D = 6` (64³), `F = 2` (dense 4³ = 64 root nodes). Stretch: `D = 7` (128³) to showcase P2.
4. The **generation target** is the octree *occupancy structure*: for every node at depths `F … D-1`, the per-octant child-occupancy bits = `(octree.children[d+1] >= 0).view(-1, 8)`. Leaves at depth `D` = surface voxels. (Optional leaf head: per-leaf averaged normal from `octree.normals[D]`.)
5. Cache built octrees / occupancy tensors to disk (`data/cache/airplane_d{D}/`) for fast training.

### 2.3 Output → points/mesh (for eval & viz)
- **Points**: occupied leaf voxel centers at depth `D` (`octree.xyzb(D, nempty=True)` → rescale to `[-1,1]`), optionally jittered onto the surface; subsample/upsample to 2048 for metrics.
- **Mesh (viz)**: `ocnn.nn.octree2voxel` → dense occupancy grid → `skimage.measure.marching_cubes`.

---

## 3. Shared backbone & representation primitives

- **Octree ops** via `ocnn` (pure PyTorch, `pip install ocnn`): `build_octree`, `octree_split`, `octree_grow`, `nempty_mask`, `children[d]`, `keys[d]`/`xyzb`, `octree2voxel`, `construct_all_neigh`.
- **Per-node features**: octant position embedding (the 3 LSB bits of the Morton key → `(x,y,z) ∈ {0,1}^3`), node depth embedding, node absolute position (Morton-decoded coords rescaled to a common grid).
- **3D RoPE** over octant `(x,y,z)` inside attention (extend FGM's `precompute_freqs_cis_2d` to 3D); plus a learnable **depth/scale embedding** (OctGPT ablations show both matter ~10 FID each).
- Shared transformer block: pre-norm, multi-head self-attention (+ optional cross-attention to conditioning), SwiGLU MLP — small.

---

## 4. Baseline — Flat multiscale-AR (OctGPT-lite)

A faithful "one flat transformer over the serialized occupancy octree", i.e. OctGPT minus the VAE/BSQ branch (we model occupancy only).

- **Sequence**: concatenate, over depths `d = F … D-1`, one **split token per node** (binary: does this node split?), z-order sorted within each depth. Token embedding = `Embedding(2, C)` + 3D pos-emb + depth-emb.
- **Attention**: bidirectional within a depth, **depth-causal across depths** (a token at depth `d` attends only to depths `≤ d`) — exactly OctGPT's teacher-forcing depth mask. (No windowing needed; airplane `D=6` sequence is a few thousand tokens.)
- **Training**: MaskGIT-style masked prediction of split bits (random mask ratio, truncated-normal centered high), cross-entropy on masked tokens. Optionally also a simpler next-scale teacher-forced CE on all tokens.
- **Sampling**: outer loop depths `F → D-1`; per depth, MaskGIT iterative parallel decode of that depth's split bits, then `octree_split` + `octree_grow` to materialize the next depth's nodes. (`num_iters` per depth, cosine mask, temperature.)
- **Size**: ~`C=384`, 8–12 layers, 6 heads (~10–20 M params). Matched in param budget to FOAR for fairness.

---

## 5. FOAR — Fractal Octree AutoRegressive (our method)

### 5.1 The recursive unit (`FOARNode`)
One **weight-shared** small transformer, reused at every interior depth, that expands a single node into its 8 children:

```
FOARNode(node at depth d):
  inputs : parent context h_v (R^C), node depth d, node coords (x,y,z),
           [optional] ≤6 face-neighbor contexts, [optional] global summary g
  tokens : 8 octant slots (octant-position-emb + depth-emb), 3D-RoPE
           + conditioning tokens: proj(h_v), proj(g), guiding-voxel token
  body   : L_node bidirectional transformer blocks over the (8 + cond) tokens
  outputs: (a) per-octant occupancy logits (2-way) → 8-bit child pattern
           (b) per-octant hidden state z_i (R^C) → context h_v' for child i
```

- **Occupancy head**: per-octant 2-way CE vs GT `(children[d+1] >= 0).view(-1,8)`. (Config: parallel 8-way, AR-over-8 causal, or single 256-way categorical over the byte — default parallel-8, the FGM-MAR analogue.)
- **Context handoff**: the 8 octant hidden states are the children's parent contexts — *this is the model-calls-model link* (FGM's conditioning contract, ported to octants).
- **Depth conditioning**: a learnable depth embedding (additive + FiLM γ,β) lets the *single shared* module specialize per scale without N parameter sets — our efficiency lever distinct from FGM (which uses independent per-level weights). Ablate "shared+depth-emb" vs "independent per-depth weights".

### 5.2 Conditioning options (each an ablation knob)
- **`h_v`** (always on): parent octant hidden state, `Linear(C→C)`.
- **Guiding-voxel** (FGM guiding-pixel → 3D): predict the node's coarse occupancy count / sign first as a stabilizing DC condition fed back into the node.
- **Face-neighbors** (MAR self+4 → self+6): gather ≤6 face-neighbor parent contexts via `octree.get_neigh` and inject as cond tokens. Recovers cross-node coherence.
- **Global summary token `g`**: mean/attention pool of the dense full-depth (`F`) root level, broadcast into **every** node — a direct path to global context to counter the locality risk.

### 5.3 Training (no Python per-node recursion — vectorized per depth)
The recursion is realized as **per-depth batched passes** (FGM's "flatten parent-patches into batch"):
```
g = pool(root features at depth F)              # global summary (optional)
H_F = learned root contexts for the 64 full-depth nodes
for d = F … D-1:
    inputs_d = build (N_d, 8) octant tokens, condition on H_d (+ neighbors,+g,+guiding)
    Z_d, occ_logits_d = FOARNode(inputs_d, depth=d)     # Z_d: (N_d, 8, C)
    loss += CE(occ_logits_d, GT_occ_d)                   # teacher-forced on real octree
    H_{d+1} = gather Z_d at the OCCUPIED octants          # contexts for real children
```
- All `N_d` nodes at a depth are one batch of length-8 sequences → fully parallel, no recursion blow-up. Contexts flow parent→child via the octree's `children[d]` index map.
- **Self-correction**: random occupancy bit-flip on `H` inputs / context dropout (OctGPT `random_flip`) to close the per-level teacher-forcing gap (recursion compounds exposure bias).
- Loss = `Σ_d w_d · occ_CE_d` (+ `λ·guiding_CE`, + leaf normal loss if enabled), `w_d` slightly down-weighting deep levels (OctGPT-style).

### 5.4 Sampling (depth-first, prunes empty subtrees = conditional compute, P2)
```
octree = init_octree(D, F); g, H_F = root
for d = F … D-1:
    Z_d, occ_d = FOARNode(H_d, depth=d)         # decode occupancy for all current depth-d nodes
    octree.octree_split(occ_d.flatten(), d); octree.octree_grow(d+1)
    H_{d+1} = gather Z_d at occupied octants     # only occupied children get contexts
# occupied leaves at depth D = surface; export points / marching-cubes mesh
```
Empty octants are never expanded — the child `FOARNode` is simply not called → attention bounded at `O(8)` per call, total `O(active nodes)`. (Within a depth we can iterate MaskGIT-style for sharper joint occupancy if needed.)

### 5.5 What makes it "fractal", not flat
- **Model-calls-model**: per-octant hidden states *are* the children's conditioning — a recursion of generators, not one transformer over a concatenated sequence.
- **Never serializes the tree**: each call is a bounded 8-token sub-problem; no global cross-scale attention.
- **Tokenizer-free**: no BSQ/VAE (P1).
- **Conditional compute**: empty subtrees never instantiated (P2).

---

## 6. Experiment matrix

| # | Run | Purpose |
|---|---|---|
| B | Flat multiscale-AR (OctGPT-lite), `D=6` | Baseline (flat vs fractal) |
| F0 | **FOAR** full (`h_v`+neighbors+global+guiding), `D=6` | Main method |
| A1 | FOAR − global token | Quantify global-coherence cost (P-risk) |
| A2 | FOAR − face-neighbors | Coherence contribution |
| A3 | FOAR − guiding-voxel | DC-condition contribution |
| A4 | FOAR independent-per-depth weights (no sharing) | Value of weight-sharing+depth-emb |
| A5 | FOAR octant-AR vs parallel-8 head | Intra-node dependency |
| S | FOAR `D=7` (128³) | Showcase adaptive-depth scaling (P2) |

Each model also reports **efficiency**: #params, peak sequence length / attention cost, samples/sec, training time.

---

## 7. Evaluation

Reuse `external/octgpt/metrics/evaluation_metrics.py` (PointFlow/DPM lineage; no eval code to write):
- Sample 2048 points from each generated shape (occupied leaf centers, surface-jittered) and from each reference (val set), with a **single documented normalization** (per-shape: center + scale to unit bbox).
- **Primary**: **1-NNA** (CD & EMD) — ideal 50%. **Secondary**: MMD, COV (CD & EMD), JSD.
- `|S| = |R| =` val-set size (~400). Evaluate against **validation** split (LION convention; airplane test split is distribution-shifted).
- **Qualitative**: voxel/mesh renders of generated airplanes per model + coarse-to-fine growth visualization (depths F→D).
- **Reproducibility note in report**: dataset (ShapeNetPart airplane), split, `D/F`, |S|, N points=2048, normalization, seed. Numbers are **internally comparable** (our controlled study); not directly vs. published PC15k numbers (different sampling).

---

## 8. Deliverables (assignment requirements)
- **Code** (`src/`): reproducible, README with env (uv) + run commands. Modules: `data/` (octree dataset), `models/` (`flat_baseline.py`, `foar.py`, shared blocks), `train.py`, `sample.py`, `eval.py`, `configs/`.
- **Report** (`report/`): LaTeX (method, related work, experiments, results, ablations, analysis, limitations). Not compiled (user compiles on Overleaf).
- **Data**: download script + links (ShapeNetPart airplane) + preprocessing description.
- **Model params**: trained checkpoints (`experiments/*/checkpoints/`), uploaded to 北大网盘 if large.
- Git history throughout.

---

## 9. Risks & mitigations
1. **Global coherence under locality** (highest): children see only `h_v`+neighbors+global, no full cross-node attention → degraded symmetry/thin wings. *Mitigate*: global summary token + 6 neighbors + guiding-voxel; **measure** via A1–A3. This ablation is itself the headline scientific result.
2. **Re-deriving OctGPT** (octree recursion ≈ coarse-to-fine already): *Mitigate*: lean on P1 (VAE-free) + P2 (never-serialize/adaptive-depth); report them as the contribution, not FID wins.
3. **Occupancy-only surfaces are blocky**: acceptable for a controlled study; optional leaf normal head + higher `D=7` for nicer viz.
4. **Exposure bias compounding per level**: random bit-flip / context dropout self-correction.
5. **Fairness of comparison**: match param budget, data, depth, compute, normalization between B and F0; document.

---

## 10. Timeline (≤ deadline 2026-07-05)
1. Data + octree dataset + caching; overfit-4-shapes sanity for both models. (build now)
2. Implement shared blocks, flat baseline, FOAR; unit tests (octree round-trip, context gather/scatter, sampling materializes valid octree).
3. Train B + F0 on 2×4090 (one per GPU); first samples + cheap 1-NNA.
4. Ablations A1–A5; stretch S (`D=7`).
5. Generate sample sets, full metrics, figures.
6. Write LaTeX report; finalize README + checkpoints.
