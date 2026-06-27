# Survey: Autoregressive & Next-Scale 3D Shape / Asset Generation (2023–2026)

Compiled 2026-06-27. Scope: autoregressive (AR) and coarse-to-fine / next-scale paradigms for
3D shape and asset generation, with the supporting representation lineage. Emphasis on
(a) representation, (b) AR order (next-token vs next-scale vs masked vs diffusion-loss),
(c) key result. Closes with open problems and opportunities for a fractal-recursive octree AR model.

---

## 0. Mental map / taxonomy

Two axes organize the field:

**Representation axis**
- Dense voxel / SDF grid (does not scale: O(N^3), quadratic attention) → 3DILG's motivation.
- VecSet / latent-set (3DShape2VecSet) — irregular set of latents, transformer-friendly. Now the
  dominant *diffusion* backbone (CLAY, TripoSG, Hunyuan3D, Dora, Direct3D, CraftsMan).
- Sparse voxel hierarchy / octree (XCube, TRELLIS-SS, OctGPT, Uni-3DAR, OAT, Direct3D-S2, Ultra3D).
- Wavelet-tree (Make-A-Shape).
- Explicit mesh as token sequence (MeshGPT lineage: MeshAnything, MeshXL, BPT, Meshtron, TreeMeshGPT).

**Generation-order axis**
- Next-token AR (raster/serialized): 3DILG, Argus3D/ImAM, MeshGPT family, Uni-3DAR (masked next-token).
- Next-scale AR (coarse-to-fine pyramid): VAR (2D), G3PT, OctGPT, OAT/OctreeGPT (residual), MAR-3D (cascaded).
- Masked / parallel AR: MaskGIT-style; MAR (2D), MAR-3D, Uni-3DAR (masked next-token), OctGPT token-parallel.
- Continuous-token AR with diffusion loss: MAR (2D), MAR-3D (3D).
- Cascaded latent diffusion (coarse-to-fine, not strictly AR but same coarse-to-fine spirit): XCube, TRELLIS, Ultra3D.

Key tension throughout: **3D data is unordered/sparse**, which fights the sequential inductive bias of
next-token AR. Next-scale and masked orderings are the two main escape hatches; the octree gives a
*natural* coarse-to-fine hierarchy that several 2025 works exploit.

---

## 1. Representation lineage (enables the AR/diffusion models)

### 3DILG — Irregular Latent Grids for 3D Generative Modeling (NeurIPS 2022, Zhang, Nießner, Wonka)
- **Repr:** neural field conditioned on latents placed on an *irregular* (sparse, adaptive) grid of
  point locations, transformer-friendly. Motivated explicitly by: a 16^3 *regular* grid is too big to
  train under quadratic attention, and low-res regular grids cause detail artifacts.
- **Order:** two-stage VQ + next-token AR transformer over discrete indices (VQGAN-style).
- **Result:** first to make AR probabilistic models give clean-surface 3D generation; the canonical
  *baseline* AR method that later octree AR works beat (OctGPT reports ~42.8 avg FID improvement over 3DILG).

### 3DShape2VecSet — VecSet representation (SIGGRAPH/TOG 2023, Zhang, Tang, Nießner, Wonka)
- **Repr:** shape encoded as a *set* of latent vectors (cross-attention/self-attention, RBF-like),
  decoded to occupancy/SDF neural field. Not a grid — an unordered set.
- **Order:** primarily used with **diffusion** (DDPM/flow) over the latent set, not AR.
- **Result:** foundational. The "VecSet" latent is the backbone of nearly every modern *diffusion*
  3D generator: CLAY, Michelangelo (semantic-aligned), TripoSG (flow matching), Dora, Hunyuan3D 2.0/2.1/2.5,
  CraftsMan, part-gen (HoloPart). Sets the "two-stage VAE + latent generative model" template.

---

## 2. Next-token AR over latents / grids

### Argus3D / ImAM — Pushing AR Models for 3D at Capacity and Scale (ImAM 2023; Argus3D 2024)
- **Repr:** project 3D volume onto 3 orthogonal axis-aligned planes, then couple into a compact 1D
  latent via a coupling network; discrete representation learning in 1D (not 3D volumetric). Cubic→quadratic cost.
- **Order:** next-token AR over the 1D discrete latent (tractable order, avoids ambiguous 3D scan order).
- **Result:** scaled AR 3D to **3.6B params** (largest AR 3D at the time); trained on Objaverse-Mix (~900K
  objects); multimodal conditioning (cat/image/text/point cloud). Demonstrated AR-3D *can* scale.

---

## 3. Mesh-as-sequence AR (artist meshes)

### MeshGPT (CVPR 2024, Siddiqui et al.)
- **Repr:** mesh = sequence of triangles; geometric "triangle vocabulary" learned via graph-conv
  encoder + residual VQ; direct triangle decoding (no marching cubes).
- **Order:** decoder-only next-token AR over triangle tokens (GPT-style), conditionable on class/image/voxel.
- **Result:** sharp-edged, compact, human-like topology; +9% coverage, +30 FID over prior mesh gen.
  Established the dominant "AR artist-mesh" paradigm.

### MeshAnything / MeshAnything V2 (2024, Chen et al.)
- **Repr:** VQ-VAE mesh vocabulary + shape-conditioned decoder-only transformer; point cloud condition.
- **Order:** shape-conditioned next-token AR; V2 adds **adjacent mesh tokenization** (~halves seq length,
  doubles face limit). Noise-resistant decoder to tolerate bad AR tokens.
- **Result:** converts any shape into efficient artist topology; hundreds× fewer faces than iso-surfacing.

### MeshXL (2024, Chen et al.)
- **Repr:** Neural Coordinate Field (NeurCF) — explicit coordinates + implicit neural embeddings; pre-defined
  ordering → mesh as plain sequence.
- **Order:** GPT-style next-token AR foundation models (family of sizes).
- **Result:** "foundation-model" framing; scales mesh AR with LLM-style pretraining.

### Scaling follow-ups (context)
- **BPT** (Blocked-and-Patchified Tokenization) and **Meshtron** (2024): hourglass/hierarchical
  transformers + compressive tokenization → tens of thousands of faces, sliding-window inference.
- **TreeMeshGPT** (2025): DFS tree-sequencing, 2 tokens/face, seq length ~22% of naive, retrieves next
  token from a growing adjacency tree (not flat next-token); up to ~5,500 triangles under PC condition.
- **Nautilus** (2025): locality-aware autoencoder for scalable mesh generation.

---

## 4. Next-scale / coarse-to-fine AR (the core of this survey)

### VAR — Visual Autoregressive Modeling (NeurIPS 2024 Best Paper, PKU + ByteDance) [2D, the template]
- **Repr:** multi-scale VQVAE → K token maps at increasing resolutions (residual quantization across scales).
- **Order:** **next-scale prediction** — predict the entire next-higher-resolution token map conditioned on
  all coarser maps; tokens within a scale generated in parallel. Avoids 2D→1D flattening.
- **Result:** first GPT-style AR to **beat diffusion (DiT)** on ImageNet 256 (FID 18.65→1.73, IS→350.2),
  ~20× faster inference; clean **power-law scaling laws** and zero-shot inpaint/outpaint/edit.
  The conceptual seed for all 3D next-scale work. (Caveat: high token count / compute → many efficiency follow-ups.)

### G3PT — AR 3D via Cross-scale Querying Transformer (IJCAI 2025; arXiv 2409.06322)
- **Repr:** point-based 3D → discrete tokens at multiple levels of detail (cross-scale VQ); output is
  per-query SDF.
- **Order:** **cross-scale / next-scale AR**, but unlike VAR avoids pooling/bilinear (ill-suited to unordered
  data). Uses a **Cross-scale Querying Transformer (CQT)**: cross-attention with learnable up/down-sample
  queries to connect tokens globally across scales *without manual ordering*. Causal masking + progressive
  (coarse-first) training.
- **Result:** "for the first time in 3D generation, scaling up reveals distinct **power-law scaling**."
  Key idea: next-scale ordering is the *natural* fix for the unordered-3D problem.

### OctGPT — Octree-based Multiscale AR for 3D Shape Generation (SIGGRAPH 2025, PKU; arXiv 2504.09975)
- **Repr:** serialized **octree** → multiscale **binary** sequences. Coarse geometry = octree binary
  split signals; fine detail = binarized latent codes from an octree VQVAE. Compact multiscale binary tokens.
- **Order:** multiscale AR, coarse-to-fine (depth 3 → D). **Chain-of-thought decomposition**: predict
  binary split classifications rather than raw coordinates (mitigates error / eases convergence).
  **Token-parallel** generation within scale. Octree transformer with dilated + shifted-window attention,
  **RoPE3D**, scale embeddings.
- **Result:** **13× faster training, 69× faster generation** vs prior AR; trains 1024^3 on 4× RTX 4090 in days;
  *rivals or surpasses SOTA diffusion*. Text/sketch/image-conditioned + scene-level. Strong evidence AR can
  match diffusion in 3D when paired with octree + next-scale.

### OAT / OctreeGPT — Efficient AR via Octree-Based Adaptive Tokenization (2025; arXiv 2504.02817)
- **Repr:** **adaptive** octree (depth follows local geometric complexity) → tree of latent codes via a
  Perceiver encoder; **variable-length** tokenization. **Residual quantization**: child encodes only the
  quantized residual relative to parent (root → leaves).
- **Order:** AR over variable-length octree tokens with hierarchical coarse-to-fine ordering induced by
  residual quantization.
- **Result:** text-conditioned OctreeGPT; ablation shows **hierarchy itself improves generation** (removing
  it degrades downstream quality even at equal reconstruction). Adaptive length = compute spent where geometry is hard.

### Uni-3DAR — Unified Cross-Scale 3D Generation & Understanding via AR (2025; arXiv 2503.16278)
- **Repr:** **octree** coarse-to-fine tokenizer compressing diverse 3D (micro→macro scale) into compact 1D
  tokens; **two-level subtree compression** (~8× shorter sequences).
- **Order:** **masked next-token prediction** — because pruning empty octree cells makes token *positions*
  dynamic, they first infer the next position from the octree hierarchy, place a `[MASK]`, then predict only
  content (occupancy/attributes). Decouples "where" from "what."
- **Result:** single AR model spanning generation *and* understanding across scales (molecules → objects →
  scenes/crystals). Notable for the position/content decoupling trick.

### MAR-3D — Progressive Masked Auto-regressor for High-Res 3D (CVPR 2025; arXiv 2503.20519)
- **Repr:** **Pyramid VAE** producing continuous latent tokens at low- and high-resolution; VecSet-style latents.
- **Order:** **continuous-token AR with diffusion loss** (extends 2D MAR). Random masking in training,
  random-order AR denoising in inference (handles unordered 3D). **Cascaded MAR**: MAR-LR (global) →
  MAR-HR (detail), i.e., coarse-to-fine *resolution* upscaling. Lightweight MLP diffusion head per token.
- **Result:** avoids VQ compression loss; decomposes joint distribution into temporal(diffusion)×spatial(AR);
  better scaling than DiT-style joint modeling. Marching cubes on occupancy for final mesh.

---

## 5. Coarse-to-fine *diffusion* (not strictly AR, same coarse-to-fine spirit; key competitors)

### XCube (X^3) — Large-Scale 3D Gen via Sparse Voxel Hierarchies (CVPR 2024 Highlight, NVIDIA)
- **Repr:** sparse voxel hierarchy (coarse→fine sparse grids, each fine voxel nested in a coarse one);
  sparse-structure VAE; VDB data structure.
- **Order:** **cascaded latent diffusion** — each hierarchy level is a latent diffusion model conditioned
  on the coarser level (coarse-to-fine, feed-forward, no SDS).
- **Result:** up to **1024^3**, millions of voxels in <30s; large outdoor scenes (100m×100m, 10cm voxels);
  editing/completion/text-to-3D. The reference for hierarchical sparse-voxel coarse-to-fine generation.

### TRELLIS — Structured 3D Latents (SLAT) for Scalable & Versatile 3D Gen (Microsoft, 2024; arXiv 2412.01506)
- **Repr:** **SLAT** = local latents anchored on *active surface voxels*, fused from multiview DINOv2 features
  (sparse structure + rich visual features). Decodes to NeRF / 3D Gaussians / mesh.
- **Order:** two-stage **rectified-flow** (not AR): stage 1 generates 64^3 sparse occupancy structure,
  stage 2 a sparse flow transformer fills SLAT latents on active voxels (coarse-structure-then-detail).
- **Result:** up to **2B params**, 500K assets; flexible output formats + local editing; strong image-to-3D.
  **TRELLIS.2** (O-Voxel: arbitrary topology incl. open/non-manifold + PBR; 4B params; sparse compression VAE).

### Direct3D (NeurIPS 2024) & Direct3D-S2 (NeurIPS 2025)
- **Direct3D:** **triplane** latent via D3D-VAE (semi-continuous surface sampling, direct geometry supervision)
  + image-conditioned diffusion transformer (D3D-DiT). First native 3D generative model scalable to
  in-the-wild images without multiview diffusion or SDS.
- **Direct3D-S2:** **sparse volume** SDF; unified sparse VAE (consistent sparse format in/latent/out);
  **Spatial Sparse Attention (SSA)** (NSA-inspired blockwise selection over geometrically coherent blocks).
  3.9× fwd / 9.6× bwd speedup vs FlashAttention-2 at 1024^3; trains **1024^3 on just 8 GPUs**.

### Ultra3D — Efficient High-Fidelity 3D Gen with Part Attention (2025; arXiv 2507.17745)
- **Repr:** sparse voxels; stage-1 VecSet layout → stage-2 per-voxel latent.
- **Order:** two-stage diffusion. **Part Attention**: localized attention within semantic *part* groups
  (PartField-derived part labels) — better than fixed window attention for irregular sparse voxels.
- **Result:** up to 6.7× attention speedup, 3.3× overall, 1024 resolution, SOTA fidelity/preference.

### Make-A-Shape — Ten-Million-scale 3D Shape Model (ICML 2024)
- **Repr:** **wavelet-tree** of a 256^3 TSDF (coarse subband + multiscale detail subbands); subband
  filtering + packing into a low-res grid so a diffusion model can generate it.
- **Order:** diffusion with **subband-adaptive** training (learn coarse and detail coefficients effectively).
- **Result:** trained on **10M** shapes; multimodal conditioning (single/multi-view, point cloud, low-res
  voxels); high-quality shapes in **<2s**. Demonstrates a *frequency/multiscale* coarse-to-fine alternative to octrees.

### Hunyuan3D 2.0 / 2.1 / 2.5 (Tencent, 2025)
- **Repr:** VecSet-latent (3DShape2VecSet lineage); two-stage geometry DiT (Hunyuan3D-DiT) + texture
  (Hunyuan3D-Paint, PBR in 2.1/2.5).
- **Order:** flow-matching / diffusion (not AR); FlashVDM acceleration faster than feedforward.
- **Result:** open large-scale 3D foundation suite; turbo/mini variants; multiview variant. The strongest
  open *diffusion* baseline the AR camp must beat. (Their report explicitly notes AR mesh models —
  MeshGPT/BPT/Meshtron — as the complementary "human-topology" track.)

---

## 6. The 2D continuous-token reference (informs 3D)

### MAR — Autoregressive Image Generation without Vector Quantization (NeurIPS 2024, Li et al.)
- **Diffusion Loss:** model per-token distribution with a small diffusion head → AR in *continuous* latent
  space, no VQ. Unifies standard AR + masked generative (predict multiple tokens, random order).
- **Why it matters for 3D:** VQ is hard to train and lossy; 3D meshes/SDF suffer large VQ compression loss.
  MAR-3D and molecular InertialAR adopt diffusion-loss to keep continuous geometry. This is the main
  argument for *continuous-token* 3D AR.

---

## 7. Comparison table (representation / order / headline)

| Model | Year | Representation | AR order | Headline |
|---|---|---|---|---|
| 3DILG | 2022 | irregular latent grid | next-token (VQ) | clean-surface AR; canonical baseline |
| 3DShape2VecSet | 2023 | VecSet (latent set) | diffusion | backbone of modern 3D diffusion |
| MeshGPT | 2024 | triangle VQ vocab | next-token | sharp artist meshes |
| MeshAnything/V2 | 2024 | mesh VQ + adj. token | next-token (shape-cond) | efficient topology, 2× faces (V2) |
| MeshXL | 2024 | NeurCF coordinates | next-token | mesh foundation models |
| Argus3D/ImAM | 2023/24 | tri-plane → 1D latent | next-token | 3.6B param AR 3D |
| VAR (2D) | 2024 | multi-scale VQ maps | **next-scale** | AR beats DiT; scaling laws |
| G3PT | 2024/25 | cross-scale VQ (SDF) | **next-scale (CQT)** | first power-law scaling in 3D AR |
| OctGPT | 2025 | serialized octree binary | **next-scale**, token-parallel, CoT | 13×/69× speed; rivals diffusion; 1024^3 |
| OAT/OctreeGPT | 2025 | adaptive octree, residual VQ | **next-scale (residual)** | variable-length; hierarchy aids gen |
| Uni-3DAR | 2025 | octree, subtree compress | **masked next-token** | unified gen+understanding, cross-scale |
| MAR-3D | 2025 | pyramid VecSet (continuous) | **masked + cascaded, diffusion-loss** | no-VQ, beats DiT scaling |
| XCube | 2024 | sparse voxel hierarchy | cascaded diffusion | 1024^3 scenes, <30s |
| TRELLIS / .2 | 2024/25 | SLAT (surface voxels) | rectified flow (2-stage) | multi-format, 2B/4B params |
| Direct3D / -S2 | 2024/25 | triplane / sparse SDF | diffusion (SSA) | 1024^3 on 8 GPUs |
| Ultra3D | 2025 | sparse voxel + parts | 2-stage diffusion | part attention, 1024 res |
| Make-A-Shape | 2024 | wavelet-tree | diffusion | 10M shapes, <2s |
| Hunyuan3D 2.x | 2025 | VecSet | flow/diffusion | strongest open diffusion baseline |

---

## 8. OPEN PROBLEMS in 3D AR generation

1. **Long sequences.** Octree/voxel tokenizations blow up: Direct3D-S2 hits >100k tokens at 1024^3;
   mesh AR hits tens of thousands of faces. Quadratic attention is the bottleneck. Partial fixes
   (windowed/dilated attention — OctGPT; Part Attention — Ultra3D; SSA — Direct3D-S2; subtree compression —
   Uni-3DAR; residual/adjacent tokenization) are point solutions; no general long-context 3D AR recipe.

2. **Scale / resolution.** 1024^3 is the current frontier and still strains hardware. Going to scenes
   (multi-object, 100m) or finer detail multiplies cost. Next-scale helps amortize but the finest scale
   still dominates token budget.

3. **Error accumulation in coarse-to-fine.** Each scale conditions on the (imperfect) coarser prediction;
   mistakes compound at fine scales. OctGPT's chain-of-thought (binary classification instead of coordinate
   regression) and progressive training (G3PT) are *mitigations*, not principled solutions. No standard way
   to quantify or correct cross-scale drift; teacher-forcing vs. inference-time mismatch (exposure bias) is
   under-studied in 3D.

4. **Unordered data vs. sequential AR.** The central conflict. Fixes diverge: next-scale ordering (VAR/G3PT/
   OctGPT), masked/random-order (MAR-3D, Uni-3DAR), cross-attention queries (G3PT-CQT), position/content
   decoupling (Uni-3DAR). No consensus on the "right" canonical 3D ordering, and each choice trades off
   parallelism, quality, and conditioning flexibility.

5. **Continuous vs. discrete tokens.** VQ is lossy and hard to train for 3D (large compression loss on
   SDF/mesh); binary tokens (OctGPT) and residual VQ (OAT) reduce but don't remove this. Continuous +
   diffusion-loss (MAR-3D) avoids VQ but adds a per-token diffusion head (sampling cost) and complicates
   exact-likelihood / KV-cache reasoning. The discrete↔continuous trade-off is unresolved.

6. **Evaluation.** Field leans on FID/KID-style metrics borrowed from 2D plus Chamfer/coverage/MMD; these
   poorly capture topology correctness, surface quality, multi-scale fidelity, and conditioning alignment.
   No widely-agreed benchmark for AR-3D specifically; comparisons across representations (mesh vs voxel vs SDF)
   are apples-to-oranges. Scaling-law evaluation (G3PT, VAR) is promising but rarely reported in 3D.

7. **Conditioning & controllability.** Image/text conditioning is strong in diffusion (DINOv2 features, MV
   diffusion) but AR conditioning (especially fine, local, editable control) lags. Local editing largely a
   diffusion/SLAT strength (TRELLIS) so far.

8. **Topology / manifoldness guarantees.** AR mesh models can emit invalid topology; only tree-structured
   schemes (TreeMeshGPT) enforce local manifold growth. Octree/voxel AR sidesteps but then needs
   iso-surfacing (marching cubes) → loses artist topology.

9. **Unified gen + understanding across scales.** Uni-3DAR gestures at this; mostly open. A single AR prior
   spanning molecules→objects→scenes with shared tokenization is largely unrealized.

---

## 9. OPPORTUNITIES for a fractal-recursive octree AR model

The octree is already the field's favorite coarse-to-fine substrate (OctGPT, OAT, Uni-3DAR). A *fractal-
recursive* formulation — where the same AR sub-model is applied self-similarly at every octree node/level,
generating a node's 8 children conditioned on its latent — is a natural, under-explored direction. Concrete
opportunities:

1. **Self-similar weight sharing → sub-linear parameter & context growth.** Reuse one "expand a node into
   8 children" module recursively (cf. fractal generative models). Avoids the per-scale parameter blowup of
   VAR/OctGPT and turns global O(N) sequences into many short *local* AR problems (one per node), directly
   attacking Open Problems #1 (long sequences) and #2 (scale). Each node's children prediction is a tiny
   fixed-size AR (8 occupancy/latent tokens), parallelizable across nodes at a given depth.

2. **Locality controls error accumulation (#3).** Conditioning a child only on its *parent latent + local
   context* (not the entire coarse map) bounds how far an error can propagate, and makes exposure bias a
   *local* problem. A residual/parent-relative latent (as in OAT) fits naturally: child predicts a quantized
   or continuous (diffusion-loss) *residual* over the parent's decoded field.

3. **Adaptive depth = adaptive compute.** Recurse deeper only where geometry is complex (OAT-style),
   spending tokens where detail lives. Fractal recursion makes "stop / continue subdividing" a per-node AR
   decision — a clean variable-length scheme without global re-tokenization.

4. **Hybrid discrete-coarse / continuous-fine (#5).** Use binary split signals (OctGPT) for coarse octree
   structure and a continuous diffusion-loss head (MAR-3D) for the finest leaf latents — letting the recursion
   switch token type with depth. Best of both: cheap structure, lossless detail.

5. **Position/content decoupling at every level (#4, from Uni-3DAR).** Octree child positions are determined
   by the parent cell, so the model only predicts *content* (occupancy + residual latent). Fractal recursion
   makes this decoupling structural rather than a special-cased mask.

6. **Built-in multi-resolution / zero-shot LOD.** A recursive model can stop at any depth → free level-of-
   detail, progressive streaming, and coarse previews. Enables new *evaluation* (#6): report fidelity vs. depth,
   per-scale FID, and scaling-law curves over recursion depth — a more honest multi-scale benchmark.

7. **Scaling laws & RoPE3D.** Carry over OctGPT's RoPE3D + scale embeddings and test whether *recursive depth*
   (rather than width/data) yields power-law gains (G3PT/VAR found laws; recursion is a new axis to probe).

8. **Scenes & cross-scale unification.** Self-similarity is scale-agnostic, so the same recursive prior could
   span object → scene (XCube's 100m scenes) and even object → part → micro-detail, advancing the unified
   gen+understanding goal (#9) without separate models per scale.

**Risks to design against:** (a) recursion can over-share capacity (a single module may underfit the diversity
of coarse vs. fine statistics — mitigate with depth-conditioned FiLM/scale-embeddings); (b) error in a parent
latent still poisons its whole subtree — needs a correction/refinement pass or overlap between sibling contexts;
(c) sampling cost if every leaf uses a diffusion head — amortize with parallel leaf sampling and few-step heads;
(d) marching-cubes iso-surfacing still loses artist topology — consider a tree-mesh decoder (TreeMeshGPT-style)
at the leaves if artist meshes are the goal.

---

## 10. Key references (URLs)

- VAR (2D, next-scale): https://arxiv.org/abs/2404.02905
- G3PT (next-scale 3D, CQT): https://arxiv.org/abs/2409.06322
- OctGPT (octree multiscale AR): https://arxiv.org/abs/2504.09975
- OAT / OctreeGPT (adaptive octree tokenization): https://arxiv.org/abs/2504.02817
- Uni-3DAR (octree masked next-token, unified): https://arxiv.org/abs/2503.16278
- MAR-3D (continuous, masked, cascaded, diffusion-loss): https://arxiv.org/abs/2503.20519
- MAR (2D, diffusion loss, no-VQ): https://arxiv.org/abs/2406.11838
- 3DILG: https://arxiv.org/abs/2205.13914
- 3DShape2VecSet: https://arxiv.org/abs/2301.11445
- Argus3D / "Pushing AR Models...": https://arxiv.org/abs/2402.12225 (ImAM: 2303.14700; Argus3D page: https://argus-3d.github.io/)
- MeshGPT: https://arxiv.org/abs/2311.15475
- MeshAnything: https://arxiv.org/abs/2406.10163 ; V2: https://arxiv.org/abs/2408.02555
- MeshXL: https://arxiv.org/abs/2405.20853
- TreeMeshGPT: https://arxiv.org/abs/2503.11629
- XCube: https://arxiv.org/abs/2312.03806
- TRELLIS: https://arxiv.org/abs/2412.01506 ; TRELLIS.2: https://microsoft.github.io/TRELLIS.2/
- Direct3D: https://arxiv.org/abs/2405.14832 ; Direct3D-S2: https://arxiv.org/abs/2505.17412
- Ultra3D: https://arxiv.org/abs/2507.17745
- Make-A-Shape: https://arxiv.org/abs/2401.11067
- CraftsMan3D: https://arxiv.org/abs/2405.14979
- Hunyuan3D 2.0: https://arxiv.org/abs/2501.12202 ; 2.5: https://arxiv.org/abs/2506.16504
