# Fractal Generative Models (FGM / FractalGen) — Method Notes

Paper: *Fractal Generative Models*, Tianhong Li, Qinyi Sun, Lijie Fan, Kaiming He. arXiv 2502.17437 (TMLR 2025).
Code read in full: `external/fractalgen/{README.md, models/fractalgen.py, models/ar.py, models/mar.py, models/pixelloss.py, main_fractalgen.py, engine_fractalgen.py}` and the MAR base it builds on: `external/mar/models/{mar.py, diffloss.py}`.

This note is written for re-implementation and for porting the idea from 2D images to 3D octrees.

---

## 0. One-paragraph TL;DR

FGM treats a generative model as an **atomic module** and builds a bigger generative model by **recursively calling generative models inside generative models** — a self-similar ("fractal") architecture. Concretely, an image is modeled as a coarse grid of patches; a generator at level `l` autoregressively (AR or masked-AR) produces, for each patch position, a **conditioning vector** `h` (a context embedding); that vector is handed down to a *separate, smaller* generator at level `l+1`, which models the **finer subdivision of that single patch** as its own autoregressive sequence. Recursion bottoms out at the **pixel level**, where a tiny autoregressive head (`PixelLoss`) emits each pixel's RGB as **three categorical softmaxes over 256 values** (R then G then B, causally). The whole thing factorizes the joint pixel distribution so that no single transformer ever sees more than `~256` tokens, which is what makes true **pixel-by-pixel** ImageNet-256 generation tractable. The key difference from MAR (the predecessor) is that MAR's per-token head is a **diffusion MLP over a VAE latent**; FractalGen replaces that head with **another full generative transformer recursing down to raw pixels**, removing the VAE entirely.

---

## 1. Core idea: "generative model calling generative model"

### 1.1 What a "fractal level" is
A fractal level is one **atomic generator** (an `AR` or `MAR` transformer) that:
1. takes an input "image" (a square tensor, `[B, 3, S, S]`) at its level,
2. splits it into a grid of patches of size `p×p`,
3. runs an autoregressive transformer over the `(S/p)²` patch sequence,
4. for each patch position outputs a **context/condition vector** `h` (dim = that level's `embed_dim`),
5. **delegates** the actual modeling of each patch's pixels to the *next* fractal level by passing `h` as conditioning.

The recursion is literally built in the constructor (`FractalGen.__init__`): each `FractalGen` instance owns one `self.generator` for its level and a `self.next_fractal` which is **either another `FractalGen`** (deeper level) **or a `PixelLoss`** (the leaf). See `fractalgen.py:70-95`.

So the model is a **chain** of generators of decreasing spatial extent and decreasing width/depth, ending in a pixel head. "Fractal" = each level has the *same internal structure* (patchify → transformer → produce conditions → call a sub-generator), just at a different scale.

### 1.2 Level configs (from `fractalgen.py:142-199`)

The architecture is parameterized by `img_size_list` (the spatial size *at each level*, where consecutive ratios define the patch grid), `embed_dim_list`, `num_blocks_list`, `num_heads_list`, `generator_type_list`.

**ImageNet 64 (`fractalar_in64`, `fractalmar_in64`) — 2 generator levels + pixel head:**
- `img_size_list = (64, 4, 1)`
- Level 0: input 64×64, patch size `= img_size_list[1] = 4` ⇒ grid `(64/4)² = 16×16 = 256` patches; each patch is `3·4·4 = 48`-dim. `embed_dim=1024`, `num_blocks=32`, `num_heads=16`.
- Level 1: input 4×4 (a single patch from level 0), patch size `= img_size_list[2] = 1` ⇒ grid `(4/1)² = 4×4 = 16` "patches" = 16 pixels; each is `3·1·1 = 3`-dim. `embed_dim=512`, `num_blocks=8`, `num_heads=8`.
- Leaf (PixelLoss): per-pixel RGB head. `width = embed_dim_list[2] = 128`, `depth = num_blocks_list[2] = 3`, `num_heads = 4`.
- `fractalar_in64`: all levels `"ar"`. `fractalmar_in64`: `("mar","mar","ar")` — note the last `"ar"` is unused as a generator because level index 1 is the last generator level (the leaf is PixelLoss); the third entry only feeds PixelLoss depth/width.

**ImageNet 256 (`fractalmar_{base,large,huge}_in256`) — 3 generator levels + pixel head:**
- `img_size_list = (256, 16, 4, 1)`
- Level 0: 256×256, patch `=16` ⇒ `(256/16)² = 16×16 = 256` patches (each `3·16·16 = 768`-dim). MAR.
- Level 1: 16×16, patch `=4` ⇒ `(16/4)² = 4×4 = 16` patches (each `3·4·4 = 48`-dim). MAR.
- Level 2: 4×4, patch `=1` ⇒ `(4/1)² = 4×4 = 16` pixels (each `3`-dim). MAR.
- Leaf: PixelLoss per-pixel RGB head (AR over 3 channels).
- `generator_type_list = ("mar","mar","mar","ar")`.
- Widths (base/large/huge): `embed_dim_list = (768,384,192,64) / (1024,512,256,64) / (1280,640,320,64)`; depths `(24,6,3,1)/(32,8,4,1)/(40,10,5,1)`.

**Key recursion sizing fact:** every level's autoregressive sequence length is `(img_size_list[l]/img_size_list[l+1])²`, which is **256 for level 0 and 16 for the inner levels** in IN256. No transformer ever processes more than 256 tokens, even though the full image is 256×256×3 = 196,608 numbers. This is the divide-and-conquer / complexity argument: instead of one length-`N` AR over all pixels (cost `O(N²)` attention), you nest generators so total attention cost is roughly the sum over levels of `(#patches_at_parent) × (seq_len_at_level)²` — linear-ish in pixels rather than quadratic.

---

## 2. How autoregression and recursion interact (per level)

Two atomic generator types, sharing the same I/O contract:
`generator(imgs, cond_list) -> (patches, cond_list_next, guiding_pixel_loss)` for training, and `generator.sample(cond_list, num_iter, cfg, cfg_schedule, temperature, filter_threshold, next_level_sample_function, ...)` for generation.

### 2.1 The conditioning contract (`cond_list`)
- `cond_list` is a **list of condition tensors** passed *into* a level.
- At the top (`fractal_level==0`), `cond_list` is built from the **class embedding** (`nn.Embedding(1000, embed_dim0)`), with classifier-free-guidance label dropout to a learned `fake_latent`. It is replicated into a list of length 5: `cond_list = [class_embedding]*5` (`fractalgen.py:112`). The `*5` is because MAR returns 5 spatial conditions (see 2.3); AR only uses `cond_list[0]`.
- A level consumes `cond_list`, runs its transformer, and **produces `cond_list_next`** — a list of context vectors, one set per patch position. These become the `cond_list` of the next (deeper) level.
- Crucially, after a level produces conditions, the patches are **flattened along the sequence dim into the batch dim** so the next level treats every patch of every image as an *independent sample*. Each patch becomes a fresh sub-image for the child generator. (`ar.py:447-451`, `mar.py:258-264`.)

### 2.2 AR level (`ar.py`, `class AR`)
- LlamaGen-style **causal** transformer with RMSNorm, SwiGLU FFN, **2D RoPE** (`precompute_freqs_cis_2d`), KV-cache for sampling.
- `patchify`: `[B,3,S,S] -> [B, seq_len, 3·p²]` row-major patch tokens.
- `predict(x, cond_list, input_pos)`: `patch_emb` (Linear `3p² -> embed_dim`), **prepend one condition token** `cond_emb(cond_list[0])` at position 0, add learned pos-emb, run causal blocks. Returns `middle_cond = x[:, :-1]` during training (the hidden state *before* each token predicts the *next* token — standard AR teacher forcing) → list `[middle_cond]`, i.e. **one** condition per position.
- Training `forward`: patchify GT, `predict` to get next-level conditions for all positions, flatten `(B·seq_len)` into batch, hand `(patches, [cond], 0)` to the child. Guiding-pixel loss = 0 for AR.
- Sampling: classic AR loop, `num_iter = seq_len` (one token at a time, row-major), KV-cache, linear CFG schedule `cfg_iter = 1 + (cfg-1)*(step+1)/seq_len`. For each step it calls `next_level_sample_function` to actually realize the patch from the produced condition.

### 2.3 MAR level (`mar.py`, `class MAR`) — the main workhorse for IN256
- **Bidirectional** ViT-style transformer (full attention, not causal), masked-autoregressive à la MAR/MAGE.
- Masking: training uses a **truncated-normal mask ratio** centered at 1.0 (`stats.truncnorm(-4, 0, loc=1.0, scale=0.25)`), i.e. mask most tokens. Masked positions are replaced by a learned `mask_token` (`mar.py:88, 195`).
- `predict` prepends conditions: `num_conds` condition tokens (`cond_emb(cond_list[i])`, default `num_conds=5` for MAR, `1` for the IN64-AR top) plus optionally a **guiding-pixel** token (see 2.4). Then it runs the blocks and **returns 5 conditions per position**: `[middle, top, right, bottom, left]` (`mar.py:210-231`). The 4 directional ones are spatial **shifts** of the `middle` hidden grid (so a child patch is conditioned not only on its own parent hidden state but also on its 4 neighbors' hidden states). This is the analog of giving each sub-image its local neighborhood context.
- Training `forward` (`mar.py:233-266`): patchify GT → sample order → `random_masking` → optional guiding pixel → `predict` → keep only **masked** positions' conditions and patches (those are the ones being "generated") → flatten to batch → hand to child. The child computes the reconstruction loss only on masked patches; this is the masked-AR training signal.
- Sampling (`mar.py:268-342`): MaskGIT-style iterative decoding. `num_iter` steps (e.g. 64 or 16). Cosine mask schedule `mask_ratio = cos(π/2 · (step+1)/num_iter)`; at each step a subset of positions is revealed; their conditions are fed to `next_level_sample_function` to produce patches. CFG schedule linear in fraction-revealed: `cfg_iter = 1 + (cfg-1)*(seq_len-mask_len)/seq_len`. CFG is done by duplicating the batch (cond + uncond halves), generated upstream by concatenating `fake_latent`.

### 2.4 Guiding pixel (`mar.py:96-117, 246-252, 276-282`)
Optional, used for IN256 (`--guiding_pixel`). At each MAR level the **mean color of the patch** (`imgs.mean(-1).mean(-1)`, a 3-vector) is itself predicted by a small `PixelLoss` head conditioned on the incoming `cond_list`, and the realized/ground-truth guiding pixel is appended to `cond_list` (projected by `pix_proj: Linear(3->embed_dim)`) so the rest of that level is conditioned on the patch's average color. It acts as a coarse "DC component" that stabilizes high-resolution generation. Its loss is added to the level loss; `r_weight=5.0`, width 128, depth 3.

---

## 3. The finest-level loss (`pixelloss.py`, `class PixelLoss`)

**It is a categorical softmax over 256 values per channel — NOT a diffusion head.** This is the single biggest departure from MAR.

- Inputs: a per-pixel condition `cond = cond_list[0]` (dim `c_channels = embed_dim of the last generator level`) and the target pixel's 3 channel values.
- Target prep (`predict`, `pixelloss.py:165-178`): de-normalize from ImageNet mean/std back to `[0,1]`, scale to `[0,255]`, add tiny noise to dodge banker's-rounding bias, round to `long` in `{0,...,255}`.
- It is an **autoregressive model over the 3 channels** (R→G→B): a tiny **causal** transformer (`CausalBlock`, depth `= num_blocks_list[last]`, width `= embed_dim_list[last]`, e.g. IN64: depth 3 width 128; IN256 leaf: depth 1 width 64). Sequence = `[cond_proj(cond), R_emb, G_emb, B_emb]` using three 256-entry codebooks (`r/g/b_codebook = nn.Embedding(256, width)`). Causal attention means R is predicted from `cond`, G from `cond,R`, B from `cond,R,G`.
- Output: `MlmLayer` ties logits to the codebook (`logits = x @ codebook.weightᵀ + bias`), giving **256-way logits per channel**. Loss = sum of 3 cross-entropies. Training weights the **red channel** by `r_weight` (default 5.0 via `--r_weight`, but note `fractalgen.py` passes the model-level `r_weight=1.0` default unless overridden): `loss = (r_weight·loss_r + loss_g + loss_b)/(r_weight+2)`. For NLL eval it is the unweighted mean `/3` (so bits/dim is meaningful).
- Sampling (`pixelloss.py:208-244`): generate R, G, B sequentially with `multinomial`; temperature scales logits; CFG mixes cond/uncond logits with a low-probability filter (`filter_threshold`, default `1e-4`) that rescues conditional modes the unconditional branch would zero out, then `logits = uncond + cfg·(cond-uncond)`. Returns normalized pixel values.

### 3.1 Both FractalGen variants use the **same** categorical pixel loss
- `fractalar_in64` (AR backbone) and `fractalmar_*` (MAR backbone) **both** terminate in this categorical `PixelLoss`. The "AR" vs "MAR" distinction is only the *backbone generator type at the upper levels*, not the leaf. There is **no diffusion head anywhere in FractalGen**. (Contrast: MAR in `external/mar` uses `DiffLoss`, a `SimpleMLPAdaLN` denoiser over continuous VAE latents — `diffloss.py`. FractalGen drops the VAE and the diffusion head, modeling raw pixels with discrete softmax instead.)

---

## 4. Conditioning passed between levels (shapes)

Let level `l` have `B_l` samples (after flattening), `seq_len_l = (S_l/p_l)²` patches, width `d_l`.

- A level's `predict` returns `cond_list_next`, a list of `K` tensors each `[B_l, seq_len_l, d_l]` (K=1 for AR, K=5 for MAR: middle+4 neighbors).
- Before recursion, each is reshaped to `[B_l · seq_len_l, d_l]` and (for MAR) **filtered to masked positions only**, and the patches are reshaped to `[B_l · seq_len_l, 3, p_l, p_l]`. So the child sees batch `B_{l+1} = B_l · seq_len_l` (training MAR: `= B_l · #masked`), each item a `3×p_l×p_l` sub-image with its `K` condition vectors of dim `d_l`.
- The child's `cond_emb` is `Linear(cond_embed_dim=d_l -> d_{l+1})`. So the **context handed down is the parent transformer's per-patch hidden state**, dimension = parent `embed_dim` (`cond_embed_dim = embed_dim_list[l-1]` for level l>0; see `fractalgen.py:57`). For MAR the child gets 5 such vectors (its own cell + 4 neighbors) injected as 5 prepended tokens.
- At the leaf, `PixelLoss.cond_proj: Linear(c_channels=d_{last} -> width)` and only `cond_list[0]` (the middle condition) is used.

So "h_v" (the context) = **the normalized output hidden state of a level's transformer at each patch position**, carrying everything that level learned about global/class/coarse structure, compressed to a single (or 5) `d_l`-dim vector(s) per child.

---

## 5. Sampling / inference unrolling

`FractalGen.sample` (`fractalgen.py:120-139`) builds a nested `partial` of `next_fractal.sample` and calls `self.generator.sample(...)` with `num_iter_list[fractal_level]`. The recursion unrolls top-down: level 0 reveals patches; for each revealed patch it calls level 1's sampler (which reveals sub-patches), …, down to PixelLoss which emits RGB. Each parent step thus triggers a *full* child generation for the patches it reveals that step.

Key knobs (from README scripts + `engine_fractalgen.evaluate`):
- `--num_iter_list`: AR steps per level. IN64: `64,16` (top MAR/AR does 64 of its 256? — note AR forces `num_iter=seq_len` internally, so for AR the count is the full sequence; MAR caps at `min(seq_len, num_iter)`). IN256: `64,16,16`.
- `--cfg`: classifier-free guidance. IN64: AR 11.0 / MAR 6.5. IN256: base 29.0, large 21.0, huge 19.0 (best-FID values from README).
- `--cfg_schedule`: `linear` at the top level; **inner levels are forced to `"constant"`** (`fractalgen.py:129`).
- `--temperature`: IN64 AR 1.03 / MAR 1.02; IN256 ~1.1.
- `--filter_threshold`: default `1e-4`, used in the pixel-level CFG.
- CFG batching: at level 0 (`engine_fractalgen.py:146-152`) the class embedding is concatenated with `fake_latent` to form `[cond; uncond]`; every level then halves the batch (`bsz = cond_list[0].size(0)//2`).

---

## 6. Compute, params, schedule, results (from README + scripts)

**Params / FID-50K / IS (ImageNet, class-conditional):**
| Model | Res | #params | FID-50K | IS |
|---|---|---|---|---|
| FractalAR | 64 | 432M | 5.30 | 56.8 |
| FractalMAR | 64 | 432M | 2.72 | 87.9 |
| FractalMAR-Base | 256 | 186M | 11.80 | 274.3 |
| FractalMAR-Large | 256 | 438M | 7.30 | 334.9 |
| FractalMAR-Huge | 256 | 848M | 6.15 | 348.9 |

**Training (README, tested on 4×8 = 32 H100):** 800 epochs, 40 warmup, AdamW (β=0.9,0.95), base lr `5e-5` with `lr = blr · eff_bsz/256`, cosine schedule, weight_decay 0.05, attn/proj dropout 0.1, grad clip 3.0, grad checkpointing. Per-GPU batch 64 (IN64) / 32 (IN256). Mixed precision (autocast). NLL reported in bits/dim (`engine_fractalgen.compute_nll`), with `N` forward passes averaged for MAR (random mask each pass).

**Why it scales (divide & conquer):** modeling 256×256×3 ≈ 2×10⁵ pixels directly with one AR transformer is `O(N²)` attention and intractable. FGM factorizes into nested generators each over ≤256 tokens, so the per-pixel cost is dominated by small transformers and the leaf 3-token head. This is what enables the paper's headline: **first practical pixel-by-pixel ImageNet-256 generation** without a VAE/tokenizer.

---

## 7. Porting to 3D octrees — implications & mapping

- **Spatial subdivision → octree branching.** Replace the 2D patch grid `(S/p)²` with octree children. A natural analog of `img_size_list` ratios of 4 (16² → 4² → 1²) is octree subdivision factor 2 per axis ⇒ **8 children per node** (`2³`). So a level's AR/MAR sequence length becomes 8 (one node → 8 octants) or `k³` for a `k`-ary subdivision. 2D RoPE (`precompute_freqs_cis_2d`) must become **3D positional encoding** over `(x,y,z)` octant coordinates; `grid_size**2 == seq_len` assertions become `grid_size**3 == seq_len`.
- **`patchify`/`unpatchify`** (currently `nchpwq` einsums over H,W) must gain a depth axis (`nc(d)hpwq`-style over D,H,W) — or operate directly on octree node tensors.
- **Leaf head.** For occupancy octrees the categorical leaf is even more natural: replace the RGB 256-way softmaxes with a categorical over **occupancy / child-occupancy bitmask (e.g. 2-way per child, or 256-way over the 8-bit child mask)**, or keep per-voxel attributes (color/SDF) as categorical/continuous. The `r_weight` channel-weighting trick maps to weighting whichever attribute matters most.
- **MAR's 5 conditions (middle + 4 neighbors)** generalize to **middle + 6 face-neighbors** in 3D (±x,±y,±z), so `num_conds` would become 7; the neighbor-shift code (`top/right/bottom/left_cond`) becomes 6 shifts of a `[B, D, H, W, c]` grid.
- **Guiding pixel** generalizes to a "guiding voxel/occupancy summary" — e.g. mean attribute or coarse occupancy of the node — predicted by a small categorical head and fed back as a condition.
- **Conditioning contract is dimension-agnostic:** `cond_list` of per-node hidden vectors flattened into batch is unchanged; only the spatial-neighbor construction and positional encodings are 3D-specific.

---

## 8. Re-implementation checklist (entry points)

- `FractalGen.__init__` / `.forward` / `.sample` — the recursion driver (`models/fractalgen.py`).
- `AR` (causal, RoPE, KV-cache) and `MAR` (bidirectional, masked, 5 neighbor conds, guiding pixel) — the atomic generators (`models/ar.py`, `models/mar.py`).
- `PixelLoss` — categorical RGB leaf (`models/pixelloss.py`).
- `main_fractalgen.get_args_parser` — all hyperparameters; `engine_fractalgen.{train_one_epoch, evaluate, compute_nll}` — train/sample/NLL loops.
- Model presets: `fractalar_in64`, `fractalmar_in64`, `fractalmar_{base,large,huge}_in256` (`models/fractalgen.py:142-199`).
- Contrast baseline (diffusion head, VAE latents): `external/mar/models/mar.py` + `diffloss.py` (`DiffLoss`, `SimpleMLPAdaLN`).
