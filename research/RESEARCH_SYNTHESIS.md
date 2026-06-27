# Research Synthesis — 3D Fractal Autoregressive Model (FGM × OctGPT × O-CNN)

**Project**: Extend Kaiming He's Fractal Generative Model (FGM/FractalGen) to 3D shape generation by combining its *model-calls-model* recursion with OctGPT's octree representation; validate on ShapeNet **airplane** (synset `02691156`).
**Hardware**: 2× RTX 4090 (24 GB), CUDA 12.8. **Deadline**: ~1 week. **Constraint**: reproduction must be feasible at small scale.
**Author / date**: PI synthesis, 2026-06-27.

---

## 0. Executive summary

Three building blocks are now fully understood from source:

1. **FGM/FractalGen** is a *recursion of generators*: each level is an AR or MAR transformer that, per spatial patch, emits a conditioning vector `h` handed to a **separate, smaller** generator that models that patch's subdivision as its own short (≤256-token) AR problem, bottoming out in a **tokenizer-free categorical pixel head** (256-way softmax per channel — no VAE, no diffusion head). The key property: divide-and-conquer keeps every transformer tiny, enabling pixel-by-pixel ImageNet-256.
2. **OctGPT** is a *flat* next-scale model: **one** OctFormer over the whole serialized multiscale octree sequence (split bits at depths 3–5 + 32-bit BSQ latent codes at depth 6), MaskGIT decoding, cross-scale (depth-`≤`) windowed/dilated/swin attention, plus a **separately pretrained BSQ-VAE** (stage 1). It rivals diffusion and its full eval + data pipeline is already vendored in `external/octgpt/`.
3. **O-CNN / ocnn-pytorch** gives us the octree data structure for free (pure PyTorch, `pip install ocnn`): Morton-key sparse voxel hierarchy where `children[d] >= 0` is exactly the per-node split/occupancy label, and `octree_split` / `octree_grow` materialize a predicted tree top-down. 8 children per node = a natural `2³` "patch."

**The genuinely novel, defensible space** (from survey notes 04/05): no published 3D model does **true per-node recursion** (model-calls-model) over an octree. The two strongest novelty pillars are **(P1) tokenizer-free / VAE-free 3D generation** (FGM's signature, unclaimed in 3D) and **(P2) adaptive-depth recursion that never serializes the whole tree** (matches the octree's own recursive structure; sidesteps OctFormer's long-sequence engineering). The dominant risk is **re-deriving OctGPT with worse global coherence**, because octree-depth recursion *is already* coarse-to-fine divide-and-conquer.

**Recommendation**: Build a **Fractal Octree Autoregressive (FOAR)** model = recursive, weight-shared-across-depth sub-transformers that each expand one node into its 8 children (occupancy) plus a tokenizer-free categorical SDF/normal leaf, conditioned on parent context `h` + face-neighbors. Reproduce OctGPT-airplane as the baseline (reusing the released BSQ-VAE) and benchmark head-to-head with **Shading-Image FID** (already coded in repo) + a cheap PointFlow 1-NNA sanity path. Scope to airplane-only; both the baseline and a small FOAR are feasible on 2×4090 in days.

---

## 1. Precise mechanisms (the three pillars)

### 1.1 FGM / FractalGen (`external/fractalgen/`)

- **Recursion driver** (`fractalgen.py:70-95`): each `FractalGen` owns one `self.generator` (AR or MAR) for its level and `self.next_fractal` = either another `FractalGen` or a leaf `PixelLoss`. Recursion stops at `fractal_level == num_fractal_levels-2`.
- **Level sizing**: per-level AR sequence length = `(img_size_list[l] // img_size_list[l+1])²`, patch_size = `img_size_list[l+1]`. IN64 `(64,4,1)` → seq 256 then 16; IN256 `(256,16,4,1)` → 256,16,16. **No transformer ever sees >256 tokens.**
- **Conditioning contract**: a level's `predict` returns `cond_list_next`, a list of per-patch hidden vectors `[B, seq_len, d_l]` (K=1 for AR; **K=5 for MAR**: middle + top/right/bottom/left, the 4 directional ones being spatial **shifts** of the hidden grid). Before recursing, patches+conds are **flattened from seq into batch** so each parent patch becomes an independent child sub-image (`ar.py:447-451`, `mar.py:258-264`); MAR keeps only **masked** positions. Child `cond_emb = Linear(d_l → d_{l+1})`.
- **AR backbone** (`ar.py`): LlamaGen-style causal transformer, RMSNorm + SwiGLU, **2D RoPE** (`precompute_freqs_cis_2d`), KV-cache; prepends 1 cond token, returns `x[:,:-1]` as conditions.
- **MAR backbone** (`mar.py`): bidirectional ViT, truncnorm mask ratio centered at 1.0, learned `mask_token`; prepends `num_conds=5` cond tokens (+ optional **guiding pixel**); MaskGIT cosine reveal at sampling.
- **Guiding pixel** (`mar.py:96-117`): patch mean color (3-vec) predicted by a tiny `PixelLoss` head and fed back via `pix_proj` as a stabilizing DC condition (IN256 only).
- **Leaf = categorical, no VAE/diffusion** (`pixelloss.py`): a tiny **causal** transformer over the 3-token sequence `[cond_proj(cond), R_emb, G_emb, B_emb]` with three 256-entry codebooks and tied `MlmLayer` logits → 256-way softmax per channel, CE loss (red ×`r_weight`). Pixel-level CFG with a low-prob filter (`filter_threshold=1e-4`). **Both** FractalAR and FractalMAR end in this same categorical head; AR/MAR only changes the upper backbone.
- **Sampling** (`fractalgen.py:120-139`): top-down nested `partial(next_fractal.sample)`; top level linear CFG, inner levels forced to **constant** CFG; `num_iter_list` like 64,16 (IN64) / 64,16,16 (IN256).
- **Results / cost**: FractalMAR-64 FID 2.72; IN256 Base/Large/Huge 11.80/7.30/6.15 (186/438/848M); trained 800 epochs on 32 H100s.

### 1.2 OctGPT (`external/octgpt/`)

- **Stage 1 — octree BSQ-VAE** (`models/vae.py`): O-CNN encoder downsamples depth-8 (256³) → depth-6 (64³), where **Binary Spherical Quantizer** `z=F.normalize(z); zhat=sign(z); /√32` turns each node's code into **32 sign bits** (no learned codebook; entropy penalty for uniform bit usage). Dual-octree GNN decoder + Neural MPU reconstructs continuous SDF. `vqvae_large ≈ 33.9M`.
- **Stage 2 — flat masked-AR transformer** (`models/octgpt.py`, `octformer.py`, ~170M): one sequence = `[split bits @d3,d4,d5 (vocab 2) | 32-bit BSQ codes @d6]`, z-order sorted per depth. MAE-asymmetric encoder/decoder, `split_head` (2-way CE) + `vq_head` (32×2-bit CE), `random_flip=0.1` (bitwise self-correction à la Infinity), 64 buffer/cond tokens.
- **Attention**: windowed (patch_size 2048/1024) + dilated (every other block) + shifted-window, with a **teacher-forcing depth mask** (token at depth `d` attends to depths `≤ d`) → bidirectional within scale, causal across scales. This windowing is what gives 13×/69× speedups to ~160k tokens.
- **PosEnc**: additive 3D sinusoidal PE (coords rescaled to a common grid) + learnable per-depth scale embedding + **RoPE3D** in attention. Ablations (airplane FID 27.47): −RoPE3D 38.0, −scale-emb 34.4, −z-order 43.7.
- **Generation** (`OctGPT.generate`): outer loop depths 3→6; per depth MaskGIT iterative decode (`num_iters=[64,128,128,256]`, cosine mask, temperature `[1.0,1.2,0.5,0.5]`, confidence remasking after 0.7); split bits grow octree via `seq2octree`; BSQ codes dequantized; `vqvae.decode_code` → Neural MPU → marching cubes at 256³.
- **Cost**: ShapeNet 5-class 170M, 4×4090 ~3 days (+ BSQ-VAE 4×4090 ~5 days). **Released checkpoints exist**; single-class airplane reusing the released VAE is ~1–2 days usable.

### 1.3 O-CNN octree (`external/ocnn-pytorch/`, v2.3.2)

- Octree = hierarchy of sparse voxel grids; **a node with children has exactly 8** (2×2×2) → split pattern = **8-bit occupancy mask**. Per-depth flat tensors; `children[d] >= 0` is the per-node split/occupancy label (the AE/OUNet training target).
- **Morton/shuffled key**: `key = (b<<48) | interleave(x,y,z)`; parent = `child_key>>3`, local octant = `child_key&7`; sorting == Z-order. 8 children of a parent are contiguous rows; whole-layer occupancy = `(children[d+1] >= 0).view(-1,8)`.
- **Materialize a predicted tree**: `init_octree` → per depth predict split, `octree_split(split,d)`, `octree_grow(d+1)` (also builds neighbors), then write `features[depth]`.
- **Inverse**: `octree2voxel` → dense grid → marching cubes; or `to_points` → oriented points → Poisson.
- Pure PyTorch, `pip install ocnn`, no C++/CUDA build. **Gotcha**: `build_octree` does NOT populate neighbors — must call `construct_all_neigh()` (or use `CollateBatch`) before any conv.

### 1.4 Comparison table

| Axis | FGM (FractalGen) | OctGPT (flat) | O-CNN octree | **FOAR (proposed)** |
|---|---|---|---|---|
| # models | N nested, model-calls-model | 1 flat OctFormer | n/a (data struct) | N recursive calls, **weight-shared across depth** |
| Domain | 2D pixels | 3D SDF/octree | 3D octree ops | 3D octree |
| Token / leaf | categorical RGB (no VAE) | split bits + 32-bit BSQ (VAE) | `children[d]>=0` bit | **occupancy 8-bit + categorical SDF/normal (no VAE)** |
| Subdivision | `(S/p)²` patch grid | octree depth (serialized) | 8 children/node | **8 children/node = the AR unit** |
| Attention scope | local ≤256/call | global windowed cross-scale | n/a | local: parent ctx + 8 octants + 6 face-neighbors |
| Cross-scale link | hidden vector `h` parent→child | residual + depth-mask attn | parent key `>>3` | hidden `h` + guiding-voxel parent→child |
| PosEnc | 2D RoPE | 3D sin + scale-emb + RoPE3D | Morton key | 3D RoPE over octant + depth-emb |
| Resolution scaling | recurse deeper | longer sequence (windowed) | — | **recurse deeper (never serialize tree)** |
| Tokenizer | none | BSQ-VAE | — | **none (P1)** |
| Self-correction | per-level CFG | remask + random_flip | — | per-level remask + bit-flip |

---

## 2. Field open problems relevant to us

From surveys 04/05/06, the problems a fractal octree model must engage:

1. **Long sequences (>100k tokens)**: octree/voxel tokenizations blow up; only point solutions exist (OctGPT windowed/dilated, Direct3D-S2 SSA, Ultra3D part-attention, Uni-3DAR subtree compression). **Recursion attacks this structurally** (never serialize the whole tree).
2. **Error accumulation in coarse-to-fine**: fine scales condition on imperfect coarse predictions; teacher-forcing vs inference exposure bias is under-studied in 3D. Recursion *multiplies* the places this can compound (a bad `h` poisons an entire subtree).
3. **Unordered data vs sequential AR**: octree structure resolves ordering via z-order + next-scale; recursion gets order-freeness from the parent's fixed octant layout.
4. **Continuous vs discrete tokens**: VQ is lossy and hard to train for 3D; binary (BSQ/Infinity) and residual VQ help but don't remove it; continuous + diffusion-loss (MAR-3D) avoids VQ at sampling cost. **Tokenizer-free categorical leaves (FGM-style) sidestep the VAE entirely** — our P1.
5. **Global coherence under locality** (the central risk for us): a child seeing only `h` + neighbors lacks a direct path to the global root that every VAR/OctGPT fine token has; symmetry, large-scale topology, and thin structures (wings, tails) may degrade.
6. **Evaluation**: 2D-borrowed FID/KID + Chamfer/COV/MMD/1-NNA poorly capture topology/surface/multi-scale fidelity; normalization (global vs per-shape vs unit-cube) and the **distribution-shifted airplane test split** (jets in train/val, fighters/spaceships in test → LION evaluates on val) make cross-paper numbers incomparable unless matched.
7. **Recursion fan-out at train time**: FGM flattens (parent patches × batch) into batch; at octree depth 8–10 with millions of leaves this can explode even with MAR masking.

---

## 3. Recommended architecture — **FOAR (Fractal Octree AutoRegressive)**

A concrete model genuinely different from flat OctGPT. The defining property: **one recursive sub-generator module is invoked per octree node to expand it into its 8 children**, i.e. *model-calls-model* over the tree, never serializing the whole sequence — instead of OctGPT's single flat transformer over the concatenated multiscale sequence.

### 3.1 Token definitions (tokenizer-free, no VAE — pillar P1)

For each octree node we model two things, both **categorical / discrete**, end-to-end, no learned latent:

- **Occupancy token**: the node's **8-bit child-occupancy mask** = `(children[d+1] >= 0).view(-1,8)`. Modeled either as 8 independent 2-way bits (per-octant occupancy, like OctGPT split bits but predicted by the *node's own* sub-generator) **or** a single 256-way categorical over the byte (FGM's RGB-style head; lets octants be jointly dependent). Start with 8×2-way (simpler, matches `octree_split`).
- **Leaf geometry token** (only at the finest predicted depth, e.g. depth 6 over occupied nodes): the per-node SDF / surface attribute quantized to **K-way categorical** (e.g. signed-distance band quantized to 256 levels and/or normal direction quantized) — a direct 3D analog of FGM's `PixelLoss` RGB head, with a tiny causal head over the attribute channels (SDF → nx → ny → nz). The geometrically critical channel (SDF) carries the FGM `r_weight` emphasis. **No BSQ, no MPU, no VAE.**

This is the cleanest novelty: **raw per-node occupancy + categorical geometry, no tokenizer**, which no flat 3D next-scale model does.

### 3.2 Recursion structure (model-calls-model)

```
FOARNode(depth d):
  input  : parent context h_v (dim D), node coords (x,y,z,d), face-neighbor contexts (≤6)
  body   : small bidirectional MAR transformer over the 8 octant "tokens"
           (seq_len = 8; + cond tokens for h_v, guiding-voxel, neighbors)
  output : (a) 8-way occupancy prediction  -> octree_split / octree_grow
           (b) per-occupied-octant hidden vector h_v'  -> passed DOWN to that child's FOARNode
  stop   : at depth_stop, call the categorical LEAF head instead of recursing
```

- **Weight sharing across depth** (key efficiency lever vs FGM, which uses independent per-level weights): one shared `FOARNode` transformer reused at every interior depth, conditioned on a **learnable depth/scale embedding** (FiLM or additive, à la OctGPT scale-emb) so it can still specialize behavior per scale without N parameter sets. This caps params, cuts the tuning surface, and is what makes a 1-week project tractable. (Candidate idea #1.)
- **Conditioning `h_v`** = the parent transformer's hidden state at that octant (FGM contract), projected by `Linear(D→D)`. Generalize MAR's self+4-neighbor trick to **self + 6 face-neighbors** (`num_conds=7`) using shifts on the octree neighbor grid (`get_neigh` gives the 27-neighborhood; take the 6 faces).
- **Guiding-voxel** (FGM guiding-pixel → 3D): predict the node's coarse occupancy count / mean SDF sign first as a stabilizing DC condition fed back into the node's transformer.
- **Adaptive-depth / conditional compute** (pillar P2): empty octants are never expanded — the child `FOARNode` is simply not called (depth-first sampling), exactly matching octree sparsity. Resolution = "recurse one depth deeper," not "make the sequence longer." This structurally bounds attention at `O(8)` per call and total cost at `O(active nodes)`.

### 3.3 Positional encoding & backbone

- **3D RoPE** over octant `(x,y,z)` (extend `precompute_freqs_cis_2d` → 3D), plus a **depth/scale embedding**. (OctGPT ablations show both RoPE3D and scale-emb are worth ~10 FID each — keep them.)
- Backbone per node = a **bidirectional MAR transformer** (8 tokens + ≤8 cond tokens is tiny; use MaskGIT iterative decode with few iters since seq_len=8). An AR variant (causal over a fixed octant order) is the cheaper fallback.

### 3.4 Losses

- **Occupancy CE** per octant (2-way) at every interior depth, computed teacher-forced against `octree.nempty_mask(d+1).view(-1,8)`.
- **Leaf categorical CE** on quantized SDF/normal at `depth_stop`, SDF channel up-weighted (`r_weight`).
- **Guiding-voxel CE** (small) for the DC condition.
- **Self-correction**: random bit-flip on occupancy / remasking at sampling (OctGPT `random_flip`/remask) to close the per-level teacher-forcing gap — important because recursion compounds exposure bias.
- Total = `Σ_depth occ_CE + leaf_CE + λ·guiding_CE`, weighted so deeper levels are slightly down-weighted (OctGPT uses `[1.0]*8+[0.1]*3` depth weights).

### 3.5 What makes it "fractal" rather than flat multiscale AR

- It is **model-calls-model**: a node-expansion sub-generator emits per-octant `h_v'` that is the *conditioning* for a recursive call on each occupied child — not one transformer over a concatenated sequence. (FGM's defining move, ported to the octree.)
- It **never serializes the whole tree**; each call is a bounded 8-token sub-problem. OctGPT serializes and windows.
- It is **tokenizer-free** (no BSQ-VAE); OctGPT requires a pretrained VAE.
- Empty subtrees are **never instantiated** (true conditional compute), vs OctGPT carrying masked tokens.

### 3.6 Honest caveat / scope guard

Octree-depth recursion *is* coarse-to-fine divide-and-conquer, so FOAR risks "OctGPT with awkward batching + worse global coherence." We mitigate with (i) weight-sharing+depth-emb to keep it small and distinct, (ii) richer `h_v` + 6 face-neighbors + a **threaded global summary token** (the depth-`full_depth` dense root state injected into every node) to recover global context, and (iii) explicit ablations on `h` richness / neighbor count / global token as the headline scientific result. The thesis to defend: **drop the VAE without quality loss (P1)** and/or **scale depth more cheaply than OctFormer (P2)**.

---

## 4. Ranked candidate novel ideas

Ordering favors implementable-and-verifiable-at-small-scale on 2×4090 within the deadline.

### #1 — Weight-shared recursive per-node sub-AR over octree depth (the core FOAR)
- **Novelty**: High. No published model does true per-node recursive (model-calls-model) generation over an octree; weight-sharing-across-depth + depth-embedding is FGM-novel (FGM uses independent per-level weights). Cuts sequence length to 8/call and params dramatically.
- **Feasibility**: High. seq_len=8 transformers are tiny; one shared module trains fast; airplane-only on 2×4090 is days. Reuses ocnn `octree_split`/`octree_grow` and `nempty_mask` targets directly.
- **Risk**: Medium — global coherence (thin wings/tails) and recursion fan-out at train time. Mitigate with global-summary token + breadth-first batching with subtree subsampling.
- **Description**: One shared `FOARNode` MAR (8 octant tokens + cond), depth-FiLM, parent-`h` + 6 face-neighbors + guiding-voxel; depth-first sampling prunes empties. This is the primary deliverable.

### #2 — Tokenizer-free categorical SDF/normal leaf (drop the BSQ-VAE)
- **Novelty**: High (pillar P1). FGM's signature "no tokenizer" claim ported to 3D; unclaimed by any flat 3D next-scale model (all need a VAE).
- **Feasibility**: Medium-High. Reuse FGM `PixelLoss` structure as a 3D leaf (SDF→normal causal head, 256-way). Avoids retraining a VAE entirely. Risk is reconstruction fidelity vs BSQ.
- **Risk**: Medium — categorical SDF may be lossier than BSQ's 32 continuous-ish bits; banding artifacts. Verify by overfitting a few airplanes first (reconstruction sanity).
- **Description**: Replace OctGPT stage-1 + BSQ entirely with a per-node categorical geometry head at depth_stop; compare Shading-FID to OctGPT-with-VAE. Strongest paper-novelty if it holds.

### #3 — Hybrid: AR coarse occupancy + tiny shared diffusion/MAR detail head per node
- **Novelty**: Medium-High. FGM's finest-level idea but with a **continuous** per-node leaf (MAR-3D-style diffusion loss over a small SDF latent) instead of categorical — "discrete-coarse / continuous-fine," switching token type with depth.
- **Feasibility**: Medium. A tiny shared diffusion MLP head (à la MAR `DiffLoss`/`SimpleMLPAdaLN`) per occupied node; few-step sampling. More moving parts than #2.
- **Risk**: Medium-High — per-node diffusion sampling cost at inference; harder to debug in 1 week. Good as a stretch ablation against #2, not the main path.
- **Description**: Keep #1's recursion; swap the categorical leaf for a small diffusion head conditioned on `h_v`. Tests whether continuous fine detail beats categorical at equal coarse model.

### #4 — Adaptive-depth recursion with per-node "stop vs subdivide" as a learned decision
- **Novelty**: Medium-High. Variable-length tokenization without global re-tokenization; recursion depth becomes adaptive compute (deeper only where geometry is complex), and a clean LOD / progressive-streaming story for free.
- **Feasibility**: Medium. Add a learned stop bit per node; train against octree's natural adaptive depth (ocnn already stores variable depth). Sampling honors stop bits.
- **Risk**: Medium — training the stop decision stably; evaluating LOD fairly (need per-depth FID curves). Partly overlaps #1's pruning.
- **Description**: Make "subdivide" a per-node Bernoulli the model predicts, yielding adaptive octrees and zero-shot LOD. Verifiable via fidelity-vs-depth curves on a handful of shapes.

### #5 — Curriculum / efficiency: progressive depth growing + global-summary token ablation
- **Novelty**: Low-Medium (method-engineering, but a clean scientific contribution). Train depths 3→4→5→6 progressively (warm-start each level) and ablate a threaded global-summary token vs `h`-only to *quantify the global-coherence cost of recursion* — the field's open question for fractal 3D.
- **Feasibility**: Very High. Pure training-schedule + one extra cond token; cheap on 2×4090; directly de-risks #1.
- **Risk**: Low. Worst case it's a solid ablation section rather than a headline.
- **Description**: A curriculum + the global-token ablation that makes the global-coherence risk a *measured result* rather than a hope. Run this alongside #1.

### #6 — Guiding-voxel + 6-face-neighbor conditioning ablation (FGM 2D-trick → 3D)
- **Novelty**: Low-Medium. Generalize FGM guiding-pixel → guiding-voxel and MAR self+4-neighbor → self+6-face-neighbor; quantify each.
- **Feasibility**: Very High. Small code deltas on top of #1.
- **Risk**: Low. Pure ablation value.
- **Description**: Isolate how much the DC guiding-voxel and neighbor context each recover coherence; cheap, strengthens the story.

**Recommended bundle for 1 week**: ship **#1 + #2** as the model (FOAR, tokenizer-free), run **#5 + #6** as the de-risking ablations, keep **#3/#4** as stretch goals if time remains.

---

## 5. Baseline reproduction + cheap data & eval plan

### 5.1 Baseline (OctGPT-airplane) — reuse everything vendored

1. **Data**: download ShapeNetCore.v1 **airplane only** (synset `02691156`, ~4045 models) or reuse OctGPT's processed data + filelist from `hf.co/wst2001/OctGPT`. SDF prep via `external/octgpt/tools/sample_sdf.py` (mesh2sdf, mesh_scale 0.8, 256³ grid) **only if not reusing processed data**.
2. **VAE**: **reuse the released BSQ-32 `vqvae_large` checkpoint** — do NOT retrain (~saves ~5 GPU-days).
3. **Train OctGPT**: `train_airplane.txt`, `SOLVER.gpu 0,1`, `patch_size 2048`, `dilation 2`, config masking/iters, AdamW lr 1e-4. Expect **~1–2 days usable, ~3–4 days polished** on 2×4090 single-class (paper: 5 classes 4×4090 ~3 days; "high-quality after ~10 epochs").
4. **Sample**: `num_iters=[64,128,128,256]`, then VAE decode → Neural MPU → marching cubes 256³.

### 5.2 FOAR (our model)

- Build octrees with `ocnn` from the same airplane SDF/point data (depth 8, full_depth 3, depth_stop 6). Targets: `octree.nempty_mask(d).view(-1,8)` for occupancy; quantized SDF/normal at depth_stop for the leaf.
- Train the shared `FOARNode` + leaf with AMP + gradient checkpointing; per-GPU batch governed by subtree subsampling to bound fan-out. Sanity first: **overfit 4 airplanes** to verify recursion + leaf reconstruct a recognizable mesh before scaling.

### 5.3 Evaluation — reuse `external/octgpt/metrics/` (no eval code to write)

- **Headline (mesh world)**: **Shading-Image FID** — `metrics/generate_synth_image.py` (20 views, 299px, EGL, 20 procs) + `metrics/calc_fid.py` (clean-fid, airplane synset). Generate ~2000 meshes, render 2000×20 views (the only real bottleneck, ~1 hr parallel across both 4090s), FID compute is minutes. Compare FOAR vs OctGPT-airplane (target neighborhood: OctGPT single-cat airplane **27.47**; OctFusion **19.63**).
- **Cheap sanity (point world)**: PointFlow **PC15k** airplane + **1-NNA (CD & EMD)** via `metrics/evaluation_metrics.py` — minutes, no mesh processing, great for fast iteration. Evaluate against the **validation** split (LION convention) to avoid the distribution-shifted test split.
- **Reproducibility checklist to lock in the report**: dataset version (v1) + synset `02691156` + split + |S| + N points + normalization scheme + 20 views/299px/clean-fid + MC resolution 256³ + fixed seed.

### 5.4 Time budget (1 week, 2×4090)

| Day | Task |
|---|---|
| 1 | Data + reuse VAE; overfit-4-shapes sanity for FOAR; wire ocnn targets |
| 2–3 | Train OctGPT-airplane baseline (background) **and** FOAR #1+#2 in parallel on the 2 GPUs |
| 4 | First samples; cheap 1-NNA iteration; fix coherence (global token #5, neighbors #6) |
| 5 | Ablations (#5/#6); generate ~2000 meshes each |
| 6 | Render 20-view + Shading-FID for baseline vs FOAR |
| 7 | Write-up, figures, fidelity-vs-depth (#4 if reached) |

---

## 6. Risks

1. **Global coherence (highest)**: children see only `h` + neighbors, no direct path to the global root → degraded symmetry / thin wings / tails. *Mitigate*: threaded global-summary token, richer `h`, 6 face-neighbors, guiding-voxel; **measure** via #5/#6 ablations.
2. **Re-deriving OctGPT**: octree recursion already is coarse-to-fine; if `h` carries everything and weights collapse, FOAR ≈ "OctGPT with batching." *Mitigate*: lean on the two real differentiators — tokenizer-free (P1) and never-serialize/adaptive-depth (P2) — and report them as the contribution.
3. **Recursion fan-out at train time**: (parent patches × batch) flatten can explode at depth 8–10. *Mitigate*: subtree subsampling, MAR masking (only masked octants recurse), small shared net, gradient checkpointing, breadth-first with capped batch.
4. **Tokenizer-free leaf fidelity (for #2)**: categorical SDF may be lossier than BSQ. *Mitigate*: overfit-reconstruction sanity first; fall back to hybrid #3 (continuous diffusion leaf) if banding is severe.
5. **Compounding exposure bias per level**: a bad `h` poisons a whole subtree. *Mitigate*: random bit-flip / remasking self-correction (OctGPT machinery) and per-level CFG.
6. **Tuning surface / time**: even with weight-sharing, num_iter/temperature/CFG per depth + leaf knobs. *Mitigate*: weight-sharing collapses most per-level knobs; start from OctGPT/FGM defaults; airplane-only scope.
7. **Eval traps**: normalization mismatch and the distribution-shifted airplane test split make numbers incomparable. *Mitigate*: lock the reproducibility checklist; evaluate 1-NNA on val; reuse the vendored clean-fid pipeline unchanged.
8. **Beating a strong baseline**: OctGPT is already fast/scalable (13×/69×) and SIGGRAPH-validated. *Mitigate*: position FOAR as a *different point in design space* (no-VAE, adaptive-depth), not strictly a FID win; a competitive FID at no-VAE cost is a publishable result.

---

## 7. Pointers (absolute paths)

- FGM internals: `/mnt/home/huangrunzhong/code/PKU/FGC-project/research/notes/01_fgm_method.md`; code `external/fractalgen/models/{fractalgen,ar,mar,pixelloss}.py`.
- OctGPT internals: `.../research/notes/02_octgpt.md`; code `external/octgpt/models/{octgpt,octformer,vae,positional_embedding}.py`; eval `external/octgpt/metrics/{calc_fid,generate_synth_image,evaluation_metrics}.py`; data `external/octgpt/tools/sample_sdf.py`.
- Octree ops: `.../research/notes/03_ocnn_octree.md`; code `external/ocnn-pytorch/ocnn/octree/octree.py` (`build_octree`, `octree_split`, `octree_grow`, `nempty_mask`).
- Surveys: `.../research/notes/04_survey_3dAR.md`, `05_survey_fractal_nextscale.md`, `06_survey_eval_data.md`.
