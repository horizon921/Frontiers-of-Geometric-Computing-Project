# Survey: Evaluation & Data Practices for Single-Class 3D Shape Generation on ShapeNet (esp. Airplane)

Goal of this note: a concrete, cheap, reproducible **eval + data plan** for single-class
(airplane) 3D shape generation, feasible on **2x RTX 4090 within days**. Grounded in the
code already vendored in this repo (`external/octgpt/metrics/`, `external/octgpt/tools/`)
plus the reference protocols (PointFlow, DPM/Luo&Hu, LION, SDF-StyleGAN, OctGPT).

There are **two essentially independent evaluation worlds** in this literature, and which
one you use is dictated by what your model outputs:

1. **Point-cloud world** (PointFlow / DPM / LION): model outputs / is sampled into N-point
   clouds. Metrics: MMD, COV, **1-NNA** (CD & EMD), JSD. Data = PointFlow's precomputed
   `ShapeNetCore.v2.PC15k`. **Light, no mesh processing.**
2. **Mesh / SDF world** (SDF-StyleGAN / LAS-Diffusion / OctFusion / **OctGPT**): model
   outputs a continuous SDF -> marching cubes -> mesh. Metric: **shading-image FID** over
   rendered views (Inception-v3, 2D FID), optionally also COV/MMD/1-NNA on points sampled
   from the generated meshes. Data = ShapeNetCore.v1/v2 meshes -> watertight -> SDF (heavy
   preprocessing). This is the world OctGPT (and therefore our FGC project) lives in.

Pick the metric set that matches the baseline you compare against. For an OctGPT-style /
SDF-based model, **shading-image FID is the primary number**; for a point-based model,
**1-NNA-CD/EMD is the primary number**.

---

## 1. The standard metrics

### 1.1 Point-cloud distribution metrics (PointFlow lineage)

All built on two base distances between two N-point clouds (typically N = 2048):
- **Chamfer Distance (CD)**: sum of nearest-neighbor squared distances both directions.
  Cheap, O(N^2) but GPU-batchable.
- **Earth Mover's Distance (EMD)**: optimal bipartite matching cost (needs equal-size
  clouds). Expensive; usually an approximate/CUDA EMD (`match_cost`) is used.

From these, four set-level metrics (let S = generated set, R = reference set):

- **MMD (Minimum Matching Distance)** — for each reference shape, distance to its nearest
  generated shape, averaged. Measures **fidelity**. Caveat: insensitive to low-quality
  outliers (a few bad samples barely move it). Lower = better.
- **COV (Coverage)** — fraction of reference shapes that are the nearest neighbor of at
  least one generated shape. Detects **mode collapse / diversity**. Does NOT measure
  quality. Higher = better.
- **1-NNA (1-Nearest-Neighbor Accuracy)** — train a leave-one-out 1-NN classifier on
  S ∪ R; report its accuracy. **50% is ideal** (the two distributions are
  indistinguishable). >50% = generated set distinguishable (too far); <50% = overfit /
  too clustered. This is the **most reliable / preferred** metric (Yang et al. 2019:
  robust, correlates with quality, captures both fidelity AND diversity in one number).
  Reported as **1-NNA-CD** and **1-NNA-EMD**.
- **JSD (Jensen-Shannon Divergence)** — voxelize all points of S into one marginal
  occupancy histogram, same for R, compare distributions. Coarse, order-independent,
  largely deprecated as a primary metric (still often reported). Lower = better.

Standard convention: **|S| = |R|** (equal sample and reference set sizes) for COV/MMD/1-NNA;
the metrics assume this.

> Repo code: `external/octgpt/metrics/evaluation_metrics.py` is exactly this PointFlow/DPM
> lineage code (borrowed from AtlasNet + pcgan-pytorch). Key fns:
> `lgan_mmd_cov()` (MMD+COV), `compute_1_nna()` (1-NNA via `knn`), `_pairwise_EMD_CD_()`,
> `distChamfer` / `distChamferCUDA`, `emd_approx` / `emd_approx_cuda`. It also has JSD
> helpers. CUDA CD/EMD come from optional `StructuralLosses` ext; falls back to slow pure
> torch if not compiled (fine for airplane at 405 ref shapes).

### 1.2 Shading-image FID (SDF-StyleGAN lineage) — PRIMARY for SDF/mesh models

Introduced by **SDF-StyleGAN (Zheng et al., CGF 2022)** and adopted by LAS-Diffusion,
OctFusion, **OctGPT**:

- Render each generated mesh from **20 fixed/evenly-distributed viewpoints** under simple
  shading.
- Render the **training-set** meshes from the same 20 viewpoints (reference images).
- Compute a standard 2D **FID** (Inception-v3 features) **per view**, then **average the
  20 per-view FIDs**. Lower = better.

This is a **2D image FID using Inception-v3**, NOT a PointNet/point feature FID. It
captures visual fidelity + diversity and is sensitive to surface artifacts that point
metrics miss.

> Repo code, exactly the OctGPT protocol:
> - `metrics/generate_synth_image.py` -> renders each generated mesh into
>   `fid_images_<cat>/view_j/<id>.png` for j in 0..19 (20 views), 20 worker processes,
>   uses EGL off-screen GL. Same script renders the training meshes to build the reference
>   image bank `data/ShapeNet/fid_images/<cat>`.
> - `metrics/render_utils.py::generate_image_for_fid()` -> **render_resolution = 299**
>   (Inception-v3 input), `scale_to_unit_sphere` normalization before rendering, 20 views.
> - `metrics/calc_fid.py` -> uses **`cleanfid`** (`from cleanfid import fid;
>   fid.compute_fid(view1_path, view2_path)`), loops over the 20 view-folders, averages.
>   `batch_size=128`. Synset map in code: airplane `02691156`, car `02958343`,
>   chair `03001627`, table `04379243`, rifle `04090263`.
> - `metrics/diversity_analysis.py` -> extra diversity stats.
>
> Practical dep: `pip install clean-fid trimesh pyrender/EGL torchvision`. The render
> backend needs working EGL (headless GL) on the 4090 box.

### 1.3 Other FID-style variants you'll see (context, not required)

- **FPD (Fréchet PointNet Distance)** — FID computed on features of a **PointNet**
  (often the PointNet trained for ShapeNet classification, à la "1-NN" feature extractor
  used in TreeGAN/PointFlow follow-ups). Point-cloud analogue of FID. Less standardized
  than 1-NNA; extractor checkpoint matters a lot for comparability.
- **Rendered-image FID/KID** — same idea as 1.2; KID sometimes reported for small N
  (lower variance than FID at small sample counts).

---

## 2. Reference eval protocols (who does what)

| Protocol | Output | Primary metric | Ref set | #gen samples | Norm |
|---|---|---|---|---|---|
| **PointFlow** (NeurIPS'19) | point cloud | 1-NNA-CD/EMD (+MMD,COV,JSD) | test/val split | = |ref| | **global** (per-axis mean, single std) |
| **DPM / Luo&Hu** (CVPR'21) | point cloud | MMD,COV,1-NNA,JSD | test set | = |ref| | per PointFlow |
| **LION** (NeurIPS'22) | point cloud | **1-NNA-CD/EMD** (main) | **validation** set | = |ref| | reports both global & per-shape; "LION split" variant too |
| **SDF-StyleGAN** (CGF'22) | SDF->mesh | **shading-image FID** (20 views) + COV/MMD/1-NNA | train imgs / test pts | ~2000 meshes | unit sphere/cube |
| **LAS-Diffusion / OctFusion** | SDF->mesh | shading-image FID | train imgs | ~2000 meshes | unit cube |
| **OctGPT** (SIGGRAPH'25) | SDF->mesh | **shading-image FID** (20 views, Inception-v3) | train-set renders | (per category) | rescaled to unit cube; `scale_to_unit_sphere` at render |

Key protocol facts:
- **1-NNA is computed against the validation set** in LION (not test), because the
  official ShapeNet **airplane test split is distribution-shifted** (train/val = passenger
  jets; test = fighters/spaceships). For a generative model fitting the training
  distribution this mismatch is undesirable — so prefer val (LION) or a random split.
- **#generated samples**: point world uses **|S| = |R|** (so ~405 for airplane val,
  ~808 for test). Mesh/FID world typically generates **~2000 meshes** per category for
  FID (SDF-StyleGAN / LAS-Diffusion convention), rendered x20 views.
- **Normalization mismatch is the #1 reproducibility trap.** Global (PointFlow original;
  per-axis mean + single global std, coords exceed [-1,1]) vs per-shape (per-axis mean,
  scale = max axis length -> coords in [-1,1]). Numbers are **not comparable across
  schemes**. Always state which you used. For SDF models everything is rescaled to a unit
  cube ([-1,1]^3, with small padding) before SDF computation anyway.

---

## 3. Where to get ShapeNet & how to preprocess

### 3.1 Sources

- **ShapeNetCore v1/v2 meshes (official, now on HuggingFace, no Stanford server needed):**
  - `ShapeNet/ShapeNetCore-archive` (HF): `ShapeNetCore.v1.zip` (**32.2 GB**),
    `ShapeNetCore.v2.zip` (**26.8 GB**). Gated — accept the license on HF.
  - `ShapeNet/ShapeNetCore` (HF): extracted v2 tree.
  - **OctGPT uses ShapeNetCore.v1.zip (31G)** + a `filelist` it ships on HF
    (`https://huggingface.co/wst2001/OctGPT`, also has VQVAE ckpts). This is the path our
    project should follow for an OctGPT-style model.
- **PointFlow precomputed point clouds (LIGHT, ~ a few GB):**
  `ShapeNetCore.v2.PC15k.zip` — 15k points/shape, sampled from v2 meshes, official split.
  From the PointFlow repo (`github.com/stevenygd/PointFlow`). **This is the cheapest data
  path** and the de-facto standard for the point-cloud metric world.
- **Airplane-only download trick:** you don't need all 55 categories. Pull only synset
  `02691156` from the HF tree (per-folder download), or only the airplane subdir of
  PC15k. Airplane mesh subset is ~**4,045 models** (ShapeNetCore), which under the
  PointFlow split = **2,832 train / 405 val / 808 test**.

### 3.2 Mesh -> watertight -> SDF / points (for the SDF/OctGPT world)

OctGPT's pipeline (already vendored): **`external/octgpt/tools/sample_sdf.py`**, run via
`python tools/sample_sdf.py --mode cpu --dataset ShapeNet`. What it does (read from code):
- `mesh_scale = 0.8`, normalize mesh to unit cube (`scale_to_unit_cube`), grid `size = 2^depth`
  (depth 8 -> **256^3**), `level = 1/size`.
- Repairs/converts mesh to SDF using **`mesh2sdf`** (and `torchcumesh2sdf` for GPU mode).
  `mesh2sdf` (wang-ps) is robust to **non-watertight** ShapeNet meshes (computes unsigned
  DF via fast sweeping then signs it) — no separate watertighting step needed.
- Samples **200k SDF values** (`num_samples=200000`) and surface **points + oriented
  normals** (`trimesh.sample.sample_surface`, OctGPT paper says 100k surface pts) for
  octree construction. Saves `.npz` of points/normals + sdf grid samples (4 samples per
  octree node, depths full_depth..depth).

Alternative watertighting tools (if you ever need true watertight meshes, e.g. for
occupancy or a different SDF gen):
- **mesh2sdf** (`wang-ps/mesh2sdf`) — simplest, handles raw ShapeNet directly. **Recommended.**
- **ManifoldPlus** (`hjwdzh/ManifoldPlus`) — robust 2-manifold watertight conversion.
- **SDFGen** (`christopherbatty/SDFGen`) / **libigl** — SDF on a 256^3 grid from a
  watertight mesh.
- **TSDF fusion** (Occupancy Networks / 3DShape2VecSet style) — depth-render + fuse;
  slightly alters exterior, fills gaps.
- **mesh_fusion_simple** (`paschalidoud`) — python wrapper for several datasets.

For the **point-cloud world** you skip all of this: PC15k already gives you 15k points;
just subsample 2048 at eval and apply the chosen normalization.

---

## 4. Concrete, cheap, reproducible plan for 2x RTX 4090 (airplane, days)

### Plan A (RECOMMENDED for an OctGPT-style / SDF model — matches our project)
1. **Data**: download only airplane (`02691156`) from ShapeNetCore.v1 (HF) + OctGPT
   filelist from `wst2001/OctGPT`. ~4045 meshes -> a few GB. (Or grab OctGPT's
   precomputed/processed airplane data + VQVAE ckpt from the same HF repo to skip SDF
   sampling entirely.)
2. **Preprocess** with `tools/sample_sdf.py --dataset ShapeNet` (depth 8 = 256^3). One-time
   CPU/GPU job; airplane-only keeps it to hours, not days.
3. **Train** stage-1 VQVAE (or reuse OctGPT's pretrained airplane VQVAE) + stage-2 model.
   OctGPT full 5-cat run is ~3 days on 4x4090, 170M params; **single category airplane on
   2x4090 is well within days** (roughly 1/5 the data, smaller config).
4. **Sample** ~**2000 meshes** (marching cubes from decoded SDF).
5. **Evaluate (primary = shading-image FID)**:
   - `python metrics/generate_synth_image.py` to render 2000 gen meshes x20 views @299px
     into `fid_images_airplane/view_*`.
   - One-time: render the **train-set** airplane meshes the same way ->
     `data/ShapeNet/fid_images/airplane`.
   - `python metrics/calc_fid.py` (cleanfid, averages 20 per-view FIDs).
   - Optional secondary: sample 2048 pts from gen+ref meshes, run
     `evaluation_metrics.py` for 1-NNA/MMD/COV.
   - Cost: rendering 2000x20 = 40k images is the bottleneck; parallel EGL across both
     GPUs / 20 procs -> ~1 hour. FID compute -> minutes.

### Plan B (CHEAPEST sanity/baseline — point-cloud world)
1. **Data**: PointFlow `ShapeNetCore.v2.PC15k`, airplane only (~few hundred MB).
2. **Normalization**: pick **global** (PointFlow original) to compare to PointFlow/DPM, or
   **per-shape** for LION-comparable numbers. **Document it.** Eval against **validation**
   split (405 airplane shapes) à la LION, 2048 pts each.
3. **Metric**: `compute_1_nna` + `compute_cov_mmd` from `evaluation_metrics.py`. |S|=|R|=405.
4. Cost: trivial — CD on 405x405 at 2048 pts is seconds–minutes on one 4090; EMD slower but
   still minutes. No mesh processing at all.

### Reproducibility checklist (state all of these in the paper/report)
- Dataset version (v1 vs v2), category synset (`02691156`), split (random vs official vs
  LION), train/val/test counts (2832/405/808 for airplane).
- Eval target set (val vs test) and **|S|** (≈405 for points; ~2000 meshes for FID).
- N points (2048), normalization scheme (global vs per-shape vs unit-cube).
- FID: 20 views, 299px, Inception-v3 via cleanfid, per-view average; same renderer for
  gen and ref.
- Marching-cubes resolution / SDF depth (256^3).
- Fixed random seed for sampling; report mean over a few seeds if feasible.

---

## 5. Pointers (repo + external)

In-repo (already vendored — use these directly):
- `external/octgpt/metrics/calc_fid.py` — cleanfid shading-image FID (primary).
- `external/octgpt/metrics/generate_synth_image.py` — 20-view renderer for gen + ref meshes.
- `external/octgpt/metrics/render_utils.py` — 299px render, unit-sphere norm, 20 views.
- `external/octgpt/metrics/evaluation_metrics.py` — PointFlow/DPM MMD/COV/1-NNA/JSD (CD+EMD).
- `external/octgpt/metrics/diversity_analysis.py` — diversity stats.
- `external/octgpt/tools/sample_sdf.py` — mesh2sdf preprocessing (256^3, 200k SDF samples).

External:
- PointFlow repo + PC15k: `github.com/stevenygd/PointFlow`
- DPM (Luo&Hu) + metrics: `github.com/luost26/diffusion-point-cloud`
- SDF-StyleGAN (shading-FID origin): arXiv 2206.12055
- OctGPT: arXiv 2504.09975, code `github.com/octree-nn/octgpt`, data/ckpts `hf.co/wst2001/OctGPT`
- mesh2sdf: `github.com/wang-ps/mesh2sdf`; ManifoldPlus: `github.com/hjwdzh/ManifoldPlus`
- ShapeNetCore on HF: `huggingface.co/datasets/ShapeNet/ShapeNetCore-archive`

---

## 6. Bottom line

- Our project is **SDF/octree-based (OctGPT lineage) -> primary metric is shading-image
  FID** (20 views, Inception-v3, cleanfid), with optional COV/MMD/1-NNA on sampled points.
  All scripts are already in `external/octgpt/metrics/`.
- Cheapest reproducible path: **airplane-only**, reuse OctGPT's processed data + VQVAE ckpt
  from HF, generate ~2000 meshes, render+FID. Fits 2x4090 in days.
- For a quick decoupled sanity baseline, the **PointFlow PC15k + 1-NNA** path needs no mesh
  processing and runs in minutes.
- The two non-negotiables for fair numbers: **match the normalization scheme** and
  **match the reference/eval split** (val vs test) of whatever baseline you cite.
