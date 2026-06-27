# OctGPT: Octree-based Multiscale Autoregressive Models for 3D Shape Generation

- **Paper**: Wei, Wang, Zhou, Chen, Wang. SIGGRAPH 2025 / ACM TOG. arXiv:2504.09975.
- **Code**: `external/octgpt/` (this repo). Author code from `octree-nn`. Depends on `ocnn`, `ognn` (dual-octree GNN), `thsolver` (training harness).
- **One-line**: A two-stage generator. Stage 1 = an octree-VQVAE with **Binary Spherical Quantization (BSQ)** turning a shape's SDF into multiscale binary tokens. Stage 2 = a **MaskGIT-style masked autoregressive transformer** (OctFormer backbone) that generates, coarse-to-fine across octree depths, (a) the octree split/occupancy bits and (b) the BSQ binary latent codes at the finest octree level. The continuous SDF is recovered by the VQVAE decoder + Multi-level Partition of Unity (MPU), then marching cubes.

> Important naming clarification: despite "GPT", this is **NOT** a causal next-token transformer. It is **bidirectional masked AR (MaskGIT/MAGE-style)** with iterative parallel decoding, applied **scale-by-scale (coarse-to-fine across octree depths)**. Within a depth it is masked-parallel; across depths it is autoregressive (each depth conditions on all coarser depths). There are **no diffusion heads**; the continuous latent is discretized by BSQ and predicted as binary classification.

---

## 1. Octree multiscale representation: shape -> octree -> multiscale binary tokens

### Octree basics (ocnn)
A shape is voxelized adaptively. An octree of depth `D` recursively subdivides `[-1,1]^3`. Nodes from `full_depth` up are stored. A node at depth `d` either splits (has 8 children at `d+1`) or not. `octree.nnum[d]` = number of nodes at depth `d`; `octree.children[d]` gives child pointers; `octree.xyzb(d)` gives integer voxel coords (x,y,z) and batch id at depth `d`.

Two depth knobs used in OctGPT (ShapeNet config):
- `full_depth = 3` -> the coarsest, **fully populated** level = `8^3 = 512` nodes (a dense `8^3` grid). Generation *starts* here.
- `depth_stop = 6` -> the level where the octree structure stops being predicted as split bits and instead BSQ latent codes are attached (`64^3` grid level). This is the "finest token level" of the AR transformer.
- `depth = 8` -> the SDF resolution the VQVAE decoder reconstructs (`256^3`). The VQVAE encoder downsamples by 2 (`delta_depth = stage_num-1 = 2`), so latent codes live at depth `8-2 = 6`.
- Scene/Objaverse push `depth` to 9 (`512^3`); paper reports `1024^3` scene generation.

### What is a "token" at each scale
Two token *types*, both predicted by the transformer:

1. **Split tokens (occupancy bits), depths `full_depth .. depth_stop-1` (i.e. 3,4,5)**
   - For each existing node at depth `d`, a single **binary bit**: 1 = split (node has children at `d+1`), 0 = leaf/empty. Vocabulary size 2.
   - Built by `utils.octree2seq(octree, full_depth, depth_stop)`: `seq = cat(octree.children[3:6]); seq = (seq >= 0).long()` -> one 0/1 per node per depth, concatenated across depths.
   - Embedded via `self.split_emb = nn.Embedding(2, num_embed)`. Predicted by `self.split_head = nn.Linear(num_embed, 2)` with cross-entropy.
   - This is exactly the "coarse geometry encoded via octree structure" — a *next-scale* sequence of occupancy bits.

2. **VQ/BSQ latent tokens at `depth_stop` (=6, `64^3` level)**
   - For each node at depth 6, the VQVAE produces a continuous code `z in R^32`; BSQ binarizes it into **32 binary bits** (sign per channel). So each finest-level node = a group of 32 binary tokens.
   - `num_vq_embed = vqvae embedding_channels = 32`; `vq_groups = 32`, `vq_size = 2` (binary per group).
   - Embedded by `self.vq_proj = nn.Linear(32, num_embed)` after dequantizing the bits to `±1/sqrt(32)`. Predicted by `self.vq_head = nn.Linear(num_embed, vq_size*vq_groups = 64)`, reshaped to (N,32,2), cross-entropy per bit.

So the full token sequence the transformer sees/produces is:
`[ split bits @d3, split bits @d4, split bits @d5,  |  32-bit BSQ codes @d6 ]`,
concatenated (`x_token_embeddings = cat([split_token_embeddings, vq_token_embeddings])`). Z-order (Morton) ordering within each depth preserves locality (ablation: removing z-order hurts FID 27.5 -> 43.7).

---

## 2. The VAE (`main_vae.py`, `models/vae.py`) — what it trains

`main_vae.py` trains the **octree VQVAE** (stage 1), independent of and *before* OctGPT. OctGPT loads it frozen.

- **Input**: octree built from oriented surface point cloud (feature `'ND'` = normal + displacement, `in_channels=4`) at depth 8.
- **Encoder** (`Encoder`, O-CNN res blocks + strided downsample): compresses octree, reducing depth by `delta_depth=2`. Output `code` lives at depth 6, projected by `pre_proj` to `embedding_channels=32`.
- **Quantizer**: config uses `quantizer_type: bsq` -> `BinarySphericalQuantizer(D=32)`.
  - `z = F.normalize(z)` (project to unit hypersphere); `zhat = sign(z)` (straight-through); scaled by `1/sqrt(32)`.
  - Index = `(zhat+1)/2` per channel -> **32-bit code, no learned codebook** (codebook is implicit = vertices of hypercube). Entropy penalty (`gamma0`/`gamma1`) encourages uniform bit usage.
  - This is what produces "per-leaf (depth-6) 32-bit latent codes". Each depth-6 octree node => one 32-dim BSQ code => a patch-level latent for that `4^3`-ish SDF region.
- **Decoder** (`Decoder`, **dual-octree graph network** from ognn): tiny U-Net of `GraphResBlocks`. Predicts (a) per-depth octree split logits to *grow* the octree back to depth 8, and (b) MPU signals (`regress` heads, 4-dim) used to build a continuous SDF via `ognn.mpu.NeuralMPU`. Output: `neural_mpu(pos)` -> SDF at arbitrary query points.
- **Losses** (`ognn.loss.shapenet_loss`): SDF L2 + gradient loss across depths (weights `wo = [1.0]*8 + [0.1]*3`, deeper layers down-weighted) + octree split CE + `vae_loss` (BSQ entropy penalty, weight `LOSS.vae_weight=1.0`).
- **Token vocabulary**: with BSQ there is no discrete codebook of K entries; the "vocabulary" is binary-per-channel. (Repo also ships VectorQuantizer / VectorQuantizerG / DiagonalGaussian VAE variants, but ShapeNet uses BSQ-32.)
- **VQVAE sizes** (`utils/builder.py`): `vqvae_large` ~33.9M params (used for most ShapeNet ckpts), `vqvae_huge` ~76.3M, `vqvae_big` ~8M. Config trains it at lr 5e-4 poly decay, 300 epochs, points_scale 0.5.

The decoder is shared at OctGPT generation time via `vqvae.decode_code(vq_code, depth_stop, doctree_out, ...)`.

---

## 3. The autoregressive transformer (`models/octgpt.py`, `models/octformer.py`)

### Backbone: OctFormer (octree windowed attention)
- Encoder + Decoder, each an `OctFormer` of `num_blocks/2 = 12` blocks (so 24 total), `num_embed=768`, `num_heads=8`, mlp_ratio 4. (Config also shows a 256-dim default in code.) `~170M` params for ShapeNet OctGPT.
- **Windowed attention**: tokens partitioned into windows of `patch_size` (2048 uncond / 1024 cond), alternating with **dilated attention** (`dilation`, e.g. 2/16) every other block, plus **shifted-window (swin)** every other pair (`use_swin`). This is the key to scaling to long sequences (160k tokens) — the source of the 13x training / 69x generation speedups vs global attention.
- Attention masks (`OctreeT`): a **patch mask** (same window/batch) plus a **teacher-forcing depth mask** (`build_teacher_forcing_mask`, condition `le`): a token at depth `d` may only attend to tokens at depths `<= d`. This enforces coarse-to-fine causality *across scales* while staying bidirectional *within* a scale.

### Masking / training objective (MaskGIT/MAGE-style, `OctGPT.forward`)
- Concatenate split-bit embeddings + BSQ-code embeddings into one sequence.
- Draw a random mask ratio from a truncated normal (`mask_ratio_min=0.5..1.0`, loc 1.0, scale 0.25); randomly mask that fraction (`get_mask`, random `orders`).
- Masked positions replaced by a learned/condition token (`random_masking`); a **buffer** of `buffer_size=64` condition/cls tokens is prepended (`add_buffer`).
- Encoder runs over **unmasked** tokens only; decoder runs over the **full** (re-inserted mask tokens) sequence -> MAE-like asymmetric enc/dec.
- Heads + CE losses: `split_loss` on masked split bits; `vq_loss` on (all bits if `random_flip>0`, else masked) BSQ bits. `random_flip=0.1` randomly flips some BSQ bits during training for robustness (a denoising-style augmentation).
- Accuracy trackers: split top-1, BSQ top-5.

### Generation order & sampling (`OctGPT.generate`)
Outer loop over depths `d = full_depth..depth_stop` (3,4,5,6) = **coarse-to-fine, next-scale AR**. For each depth:
- Start fully masked at that depth; run **MaskGIT iterative parallel decoding** for `num_iters[d-full_depth]` steps with cosine mask schedule (`mask_ratio = cos(pi/2 * (i+1)/num_iters)`).
- Per iteration: forward transformer (conditioned on all already-generated coarser tokens), sample the most-confident subset of currently-masked tokens (temperature schedule `start_temperature = [1.0,1.2,0.5,0.5]`, decayed `*(num_iters-i)/num_iters`).
- **Remasking / self-correction** after `remask_stage*num_iters` (0.7): low-confidence already-decoded tokens are remasked and re-predicted (`get_remask`, prob 0.2 for split / 0.1 for vq).
- For depths 3..5: sampled split bits grow the octree (`seq2octree`). For depth 6: sampled BSQ indices are dequantized (`vqvae.quantizer.extract_code`) into `vq_code`.
- `num_iters = [64,128,128,256]` per depth (ablation: 64/128/256/512 iters -> FID 35.95/33.60/31.90/27.47; more iters = better but slower, 6.4s..34.5s).

### Positional embedding (`models/positional_embedding.py`)
Two additive components, both depth- and 3D-aware:
- **Position**: sinusoidal/absolute 3D PE over rescaled integer voxel coords (`OctreeT.build_xyz` rescales each depth's coords to a common `2^(MAX_DEPTH+1)` grid so positions across scales are comparable). Config ShapeNet uses `SinPosEmb`; code default `AbsPosEmb`. `theta=100`.
- **Depth/scale embedding**: learnable `nn.Embedding(max_depth-full_depth+1, C)` indexed by node depth — "scale embeddings". Ablation: removing scale-emb FID 27.5 -> 34.4.
- **RoPE3D** inside attention (`RotaryPosEmb`, `rope_mixed=True`, learnable per-head 3D frequencies, theta 100) applied to q,k. Ablation: removing RoPE3D FID 27.5 -> 38.0.

### Conditioning (`models/condition.py`)
- `none` / `category`: a class embedding (`class_emb`) broadcast into the buffer tokens (concat policy).
- `image` (ViT/DINOv2/CLIP-L) or `text` (CLIP-L text, 77 tokens, ctx_dim 768): features projected and injected via **cross-attention** every `ctx_interval=2` blocks (`condition_policy: cross_attn`), buffer holds a learned mask token. Category-cond ShapeNet uses `num_classes=5`.

---

## 4. Training & data

### Data preprocessing (`tools/sample_sdf.py`)
1. ShapeNetCore.v1 meshes -> scale to unit cube, `*mesh_scale=0.8`.
2. `mesh2sdf.compute(..., size=2^depth)` -> watertight mesh + voxel SDF grid (`size=256` default; Objaverse `depth=9` -> 512). (CUDA path via `torchcumesh2sdf` also available.)
3. Build octree from 200k sampled surface points (+normals), and for each octree node from `full_depth..depth` sample 4 jittered points, trilinearly interpolate SDF + finite-difference gradient. Save `pointcloud.npz` (points+normals) and `sdf.npz` (points, grad, sdf, truncated to band 0.05). Up to 400k SDF samples/mesh.
4. Same pipeline as DualOctreeGNN / OctFusion.

### Categories / splits (`shapenet_utils.py`)
- 5-class set ("im_5"): airplane (`02691156`), car, chair, table, rifle. Per-class generated mesh counts (eval set sizes): airplane 2831, car 5247, chair 4744, table 5956, rifle 1660. Also a 13-class map exists.

### Config (ShapeNet uncond, `configs/ShapeNet/shapenet_uncond.yaml`)
- octree `depth=8`, `full_depth=3`, `depth_stop=6`; SDF marching-cubes `resolution=256`, `sdf_scale=0.9`, mc level 0.002.
- OctGPT: `num_embed=768`, heads 8, blocks 24, patch_size 2048 (uncond) / 1024 (cond), dilation 2 (uncond) / 16 (cond), buffer 64, dropout 0.1, `pos_emb=SinPosEmb`, `norm=LayerNorm`, swin on, random_flip 0.1, mask_ratio_min 0.5, remask_stage 0.7.
- Optim: AdamW, **lr 1e-4 constant**, wd 0.01, AMP on, **max_epoch 400** (paper says ~200 epochs to converge), batch_size 1 per GPU (octree batching), 4 GPUs in README (`SOLVER.gpu 0,1,2,3`). VQVAE: lr 5e-4 poly, 300 epochs.
- Paper resources: ShapeNet OctGPT **170M params, 4x RTX 4090, ~3 days**; VQVAE 200 epochs, 4x4090, ~5 days. Objaverse: 440M, 8x4090, ~7 days. (vs 3DILG 316M/4xA100/400ep, MeshGPT 213M/4xA100/2000ep.)

---

## 5. Sampling pipeline end-to-end (`main_octgpt.py`)

1. `ocnn.octree.init_octree(depth=8, full_depth=3, batch)` -> empty coarse octree.
2. `OctGPT.generate(...)` -> iteratively (depths 3..6, MaskGIT) grows octree split structure to depth 6 and produces `vq_code` (BSQ latents) at depth 6.
3. `export_results`: optionally export the predicted octree shells (`export_octree`, depths 4..6). Then **grow octree from depth_stop(6) to depth(8)** with zero splits as placeholders and wrap in `OctreeD`.
4. `vqvae.decode_code(vq_code, depth_stop=6, doctree, update_octree=True)` -> dual-octree GNN decoder refines octree to depth 8 and outputs `neural_mpu` (continuous SDF function).
5. `utils.create_mesh`: sample SDF on a `resolution^3` (256^3) grid in `[-sdf_scale, sdf_scale]`, `skimage.measure.marching_cubes` at level 0.002, rescale, clean (keep watertight components), export `.obj`.

`tools/sample_sdf.py` is **only data prep** (mesh->SDF->octree samples for training the VQVAE), not part of inference.

---

## 6. Reported metrics (ShapeNet)

Primary metric in the paper is **Shading-Image FID** (render generated meshes, compute FID on shaded images). Lower = better. Repo `metrics/` also implements point-cloud COV / MMD / 1-NNA (`evaluation_metrics.py`: Chamfer + EMD, `compute_all_metrics`) and `calc_fid.py`.

**Shading-FID, single-category training** (OctGPT vs previous best AR):
| | Chair | Airplane | Car | Table | Rifle |
|---|---|---|---|---|---|
| OctGPT | 31.05 | 27.47 | 64.45 | 19.64 | 21.91 |

**Shading-FID, multi-category (5-class) training**:
| | Chair | Airplane | Car | Table | Rifle |
|---|---|---|---|---|---|
| OctGPT | 28.28 | 29.27 | 62.40 | 20.64 | 27.21 |
| 3DILG | 31.64 | 54.38 | 164.15 | 54.13 | 77.74 |

Reported avg improvement over 3DILG (prev SOTA AR): **+42.84 FID**. Text-cond Objaverse (Table 3): FID-Inception 59.91 (vs OctFusion 81.25), FID-CLIP 6.45 (vs 9.09).

Ablations (airplane, FID): w/o RoPE3D 38.03; w/o scale-emb 34.41; w/o z-order 43.71; full 27.47. Iters 64/128/256/512 -> 35.95/33.60/31.90/27.47 at 6.4/9.7/17.1/34.5s.

(COV/MMD/1-NNA per-class CD/EMD tables exist in the supplement; exact numbers not captured from the HTML here — see paper Tables / supplement and recompute with `metrics/evaluation_metrics.py` + `calc_fid.py` for our own runs.)

---

## 7. Reproduction cost on 2x RTX 4090 (single class, airplane)

- Paper used **4x 4090 for ~3 days** for OctGPT (multi-class, 200 epochs) plus a **frozen pretrained VQVAE** (4x4090, 200ep, ~5 days). Single-class airplane is much smaller (2831 train shapes) and the released pretrained BSQ-32 VQVAE can be reused, so you do **not** need to retrain the VQVAE.
- On **2x 4090** for one class:
  - VQVAE: reuse released `vqvae_large_im5_uncond_bsq32.pth` -> ~0 extra cost. If you must retrain on one class, expect roughly 1.5-2x the paper's 5-day VQVAE time on half the GPUs (~a few days); avoid it.
  - OctGPT airplane: per-iter time is ~0.4-0.7s at 10-20k token sequences (Table 4). With batch_size 1/GPU x 2 GPUs and ~2.8k shapes, one epoch is fast; reaching the ~200-epoch quality on 2 (vs 4) GPUs ~ **roughly doubles wall-clock vs 4-GPU 3-day -> on the order of 2-4 days** for single-class (single class converges faster than the 5-class run; paper notes "high-quality shapes after ~10 epochs"). A usable model in **~1-2 days**, polished in **~3-4 days**.
  - Memory: AMP + gradient checkpointing (`use_checkpoint=True`) keeps it within 24GB; `max_points`/`patch_size` cap sequence length.
- Generation: ~6-35s per batch depending on `num_iters`; full eval set (2831 meshes) at ~17s each is a few hours, parallelizable across the 2 GPUs (`generate` shards by rank).

**Practical plan for our baseline**: download HF pretrained BSQ-32 VQVAE; train OctGPT on `train_airplane.txt` with `SOLVER.gpu 0,1`, `patch_size 2048`, `dilation 2`, mask/iters as config; generate with `num_iters=[64,128,128,256]`; evaluate Shading-FID + COV/MMD/1-NNA via `metrics/`.

---

## 8. Extension hooks (for our project)
- New conditioning: add a branch in `OctGPT.forward`/`generate` + `condition.py` encoder; cross-attn injection already generic (`use_ctx`, `ctx_interval`).
- Different latent: swap `quantizer_type` (plain/normalize/project/group VQ, or Gaussian VAE) in VQVAE config; transformer `vq_size`/`vq_groups` auto-adapt only for BSQ (other quantizers would need head changes — currently asserts bsq).
- Resolution: bump `depth`/`depth_stop`/`full_depth`; windowed attention scales to 160k tokens.
- Sampling control: `num_iters`, `start_temperature`, `remask_stage`, `random_flip`, top-k/top-p in `utils.sample`.
