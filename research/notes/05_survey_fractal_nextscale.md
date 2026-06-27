# Survey: Fractal/Recursive Generative Modeling vs Next-Scale Autoregression, and the Octree Mapping

Scope: conceptual link between (a) **fractal / recursive** generative modeling (model-calls-model, per-node sub-generators) and (b) **next-scale autoregression** (coarse-to-fine token-map prediction by one flat transformer), and what this implies for a **3D fractal autoregressive octree** model. The central question: where does *true fractal recursion* add value over a single flat transformer over a serialized multiscale token sequence (OctGPT, a hypothetical 3D-VAR)?

Companion notes in this repo: `01_fgm_method.md` (FractalGen internals, read from source), `02_octgpt.md` (OctGPT internals, read from source), `03_ocnn_octree.md` (octree representation).

---

## 0. The two paradigms in one paragraph each

**Next-scale autoregression (VAR family).** Represent an image (or shape) as a *pyramid* of token maps `r_1 (1x1), r_2 (2x2), ..., r_K (HxW)` produced by a **multi-scale residual VQ** autoencoder (each scale quantizes the residual left after upsampling+accumulating all coarser scales). Then **one flat transformer** ingests the concatenation of all scales as a single serialized sequence and predicts them coarse-to-fine with **block-causal attention**: tokens within a scale see each other and all coarser scales, but not finer scales. Within a scale, all tokens are sampled **in parallel** (independently from the predicted distribution), then upsampled (bicubic) to seed the next scale's input embeddings. There is **no recursion**: it is a single autoregressive model whose "tokens" happen to be whole token-maps. (Confirmed: VAR "simply flatten[s] all tokens into a one-dimensional sequence and train[s] a Transformer on that sequence.")

**Fractal / recursive generative modeling (FGM / FractalGen).** Abstract an entire autoregressive generator into an **atomic module**, then build a bigger generator by **recursively invoking generative modules inside generative modules** (self-similar / "fractal"). A level-`l` generator runs an AR/MAR transformer over its patch sequence and, per patch, emits a **conditioning vector `h`** that is handed *down* to a **separate, smaller** level-`l+1` generator which models that single patch's finer subdivision **as its own autoregressive problem**, recursing until a tiny pixel head. The joint distribution is factorized by **divide-and-conquer**: no transformer ever sees more than ~256 tokens, even for a 256x256x3 image. Each level is **independently parameterized** (not weight-shared) so it can specialize per scale — "conceptual" fractal, not strict mathematical self-similarity.

**The paper's own one-sentence contrast (FGM, Li & He 2025):** scale-space AR models "use a *single* autoregressive model to predict tokens scale-by-scale. In contrast, the fractal framework adopts a *divide-and-conquer* strategy to recursively model raw pixels with generative submodules." That sentence is the entire thesis of this note.

---

## 1. The lineage (what builds on what)

```
next-token AR over VQ tokens (VQGAN, LlamaGen)
        |
        |  (a) drop VQ, model each continuous token by a small DIFFUSION head
        v
   MAR  (Li et al., NeurIPS 2024)  -- masked-AR + diffusion loss, continuous tokens, no VQ
        |
        |  (b) replace the per-token head with ANOTHER full generative transformer,
        |      recurse to raw pixels  => "model calls model"
        v
   FractalGen / FGM (Li, Sun, Fan, He; arXiv 2502.17437, TMLR 2025)

next-token AR over a flat raster of VQ tokens
        |
        |  (c) re-define AR unit as a whole TOKEN MAP; predict coarse->fine
        v
   VAR (Tian et al., NeurIPS 2024 Best Paper) -- next-scale prediction, one flat transformer
        |
        |  (d) bitwise/infinite-vocab tokenizer + bitwise self-correction
        v
   Infinity (Han et al., CVPR 2025 Oral) -- bitwise VAR, vocab up to 2^64, T2I
```

3D adaptations of the **next-scale** branch:
- **OctGPT** (Wei et al., SIGGRAPH 2025): octree multiscale binary tokens, *one* OctFormer with cross-scale (depth `<=` mask) attention. Flat. (See `02_octgpt.md`.)
- **G3PT** (Zhang et al., IJCAI 2025): point-based cross-scale VQ + a **Cross-scale Querying Transformer (CQT)** that uses cross-attention with variable #queries to connect scales *without* an imposed order; outputs SDF. Flat (single transformer, next-scale).
- **PointNSP** (2025, *withdrawn* Nov 2025 / superseded by arXiv:2503.08594): next-scale LOD for point clouds, permutation-invariant. Flat multiscale factorization.

There is, to our reading, **no published "3D fractal autoregressive" model** that does *true recursion* (per-node sub-generators / model-calls-model) over an octree. The 3D field so far is entirely the flat next-scale branch.

---

## 2. Paper-by-paper, the load-bearing mechanism

### VAR (Tian et al. 2024, arXiv:2404.02905, NeurIPS Best Paper)
- AR unit = a **token map**, not a token. Pyramid `1x1, 2x2, ..., 16x16` from a **residual** multi-scale VQ (each scale encodes what coarser scales + upsampling failed to capture).
- **One transformer**, serialized multiscale sequence, **block-causal** attention; **parallel** within-scale sampling; bicubic upsample to seed next scale.
- Result: first GPT-style AR to **beat DiT** on ImageNet-256 (FID 18.65 -> 1.73, IS -> 350.2), ~20x faster inference, clean **power-law scaling**.
- Key property: 2D spatial structure preserved (no raster flattening), `O(scales)` AR steps instead of `O(HxW)`.

### MAR (Li et al. 2024, arXiv:2406.11838, NeurIPS)
- **No VQ.** Models each **continuous** token by a small **diffusion MLP** ("diffusion loss") conditioned on the transformer's hidden state; unifies AR + masked generation (MaskGIT-style).
- This is the *predecessor abstraction* FGM generalizes: MAR already treats "a diffusion model" as the atomic per-token module. FGM's move is to swap that atomic module for *another full AR transformer* and recurse.
- FractalGen drops the diffusion head AND the VAE: its leaf is a **categorical softmax over 256 values per RGB channel** (see `01_fgm_method.md` Sec 3).

### Infinity (Han et al. 2024/2025, arXiv:2412.04431, CVPR Oral)
- VAR but **bitwise**: multi-scale **residual** quantizer where each token is a `d`-bit code; vocabulary scaled to `2^64`. Predicts **bits**, not an index.
- **Infinite-Vocabulary Classifier**: predict `d` bits (e.g. 0.13M params) instead of a `2^d`-way softmax (8.8T params). Bit labels are robust to near-zero feature perturbations (vs index labels that flip catastrophically).
- **Bitwise self-correction**: inject/flip bits during training to close the AR train/test (teacher-forcing) gap.
- Directly relevant to 3D: **OctGPT's BSQ-32 latent is exactly this bitwise idea** (32-bit per-node code, per-bit CE, `random_flip=0.1` self-correction). So Infinity's machinery is *already* in the flat 3D octree branch.

### FGM / FractalGen (Li, Sun, Fan, He 2025, arXiv:2502.17437)
- Recursion built into the constructor: each level owns one `generator` and one `next_fractal` that is **either another FractalGen or the pixel head**.
- Per-patch conditioning vector `h` = parent transformer's hidden state at that patch (MAR passes 5: self + 4 neighbors), flattened into the **batch** dim so each parent patch becomes an independent sub-image for the child.
- **Breadth-first** traversal for training loss, **depth-first** for sampling (each revealed parent patch triggers a full child generation).
- Headline: first practical **pixel-by-pixel** ImageNet-256 generation without a VAE/tokenizer; divide-and-conquer keeps every transformer `<=256` tokens.

---

## 3. The core conceptual distinction: flat next-scale vs divide-and-conquer recursion

| Axis | Flat next-scale (VAR / OctGPT / G3PT / 3D-VAR) | Fractal recursion (FGM-style) |
|---|---|---|
| # of models | **One** transformer over a serialized multiscale sequence | **N** independently-parameterized generators, nested (model-calls-model) |
| What an "AR step" predicts | a whole token-map / depth-level (parallel within scale) | one patch's *conditioning vector*, delegating its content to a child generator |
| Attention scope | global across *all* scales (block-causal), `O((sum of tokens)^2)` unless windowed | strictly *local*: each call sees only its own `<=256`-token sub-problem |
| Cross-scale link | residual-VQ accumulation + upsample-as-input; attention to coarser tokens | explicit hidden-state `h` handed parent->child as conditioning |
| Capacity allocation | shared weights across scales (one budget) | **per-scale specialized** modules (coarse-structure net != fine-detail net) |
| Complexity story | `O(#scales)` steps; long sequence, needs windowed/dilated attn (OctGPT) | factorized joint; per-call cost bounded; total ~linear in leaves |
| Long-range global coherence | strong (every fine token can attend to the 1x1 global token) | **weaker** — children are conditioned only through `h` and a few neighbors; no direct fine-to-global attention |
| Parallelism | high (whole scale in parallel) | high within a call, but recursion fan-out is large (one child gen per parent patch) |

The crisp way to say it: **flat next-scale keeps one global context and slices the OUTPUT into scales; fractal recursion slices the PROBLEM into independent sub-problems and gives each its own model.** VAR refactors *what a token is*; FGM refactors *what a model is*.

A subtle but important point for novelty framing: OctGPT's "coarse-to-fine across octree depths" is **already** a divide-and-conquer over space (each parent node's 8 children are a localized sub-problem). The octree *structure* gives you the hierarchy for free. So a naive "3D fractal" that merely recurses over octree depth risks **re-deriving OctGPT** with extra plumbing and worse global coherence. The recursion has to buy something OctGPT's single flat transformer cannot.

---

## 4. Where does TRUE fractal recursion add value over a flat 3D-VAR / OctGPT?

These are the only places where model-calls-model / per-node sub-generators plausibly beat a single flat multiscale transformer. Each is a candidate thesis for "3D fractal autoregressive."

1. **Unbounded / adaptive depth without sequence-length blow-up.** A flat transformer's sequence = sum over depths of node counts; pushing to `512^3`/`1024^3` forces windowed+dilated+swin attention (OctGPT's entire engineering burden) and still caps context. A recursive design **never serializes the whole tree** — each node-expansion is a fresh bounded sub-problem (8 octants), so attention cost is structurally `O(active nodes)` with a *constant* per-call window. This is the strongest principled win for octrees specifically: octrees are *already* a recursive data structure, so a recursive *model* matches the data's own factorization, and resolution becomes "recurse deeper" rather than "make the sequence longer."

2. **Per-scale / per-region specialized sub-models.** FGM uses *independently parameterized* levels (coarse net big & wide, fine nets tiny). For 3D this maps to: a heavy **topology/occupancy** generator at coarse depths, and cheap, possibly *shared-but-small* **local-detail** generators at leaves (per-node SDF/attribute/normal sub-generator). A flat transformer must spend one weight budget on both the global layout and the millions of leaf details. Heterogeneous leaves (occupancy vs color vs SDF band vs normals) are also more natural as **separate leaf sub-generators** than as one head over a concatenated token.

3. **Conditional compute / early stopping per branch.** In a true recursion, a flat/empty region's subtree is never expanded — the child generator is simply not called (FGM's depth-first sampling only realizes revealed patches). A flat transformer still carries (masked) tokens for absent regions and pays attention over them. For sparse 3D this is a real FLOP saving and matches octree sparsity exactly.

4. **A genuinely VQ-free / tokenizer-free 3D pipeline.** Every flat 3D next-scale model leans on a learned latent: OctGPT/G3PT need a (BSQ/VQ) VAE stage 1. FGM's signature is **dropping the tokenizer** and modeling raw values with a categorical leaf. A "3D FractalGen" could model **raw per-node geometry** (occupancy bits + quantized SDF/offset/normal as categorical) **end-to-end, no VAE** — directly porting FGM's "no tokenizer" claim to 3D. This is arguably the cleanest *novel* contribution: nobody has shown tokenizer-free, pixel/voxel-by-voxel 3D generation.

5. **Composable/transferable sub-generators.** Because each level is a standalone generative module with a clean `h`-in / sub-shape-out contract, the leaf detail generator could be **reused across datasets/resolutions** or swapped (occupancy-only vs textured) without retraining the coarse model — modularity FGM explicitly motivates and a flat monolith cannot offer.

---

## 5. Concrete differentiators for a "3D Fractal Autoregressive Octree" (what to actually build)

- **Recursion axis = octree subdivision.** Each level's AR/MAR sequence = the **8 children** of a node (or `k^3` for k-ary). 2D RoPE -> **3D positional encoding** over octant `(x,y,z)`; `grid**2==seq_len` asserts -> `grid**3`. (See `01_fgm_method.md` Sec 7 for the port checklist.)
- **Conditioning `h` per node**, with MAR's neighbor trick generalized to **self + 6 face-neighbors** (`num_conds=7`) instead of self + 4.
- **Guiding-pixel -> guiding-voxel**: predict a node's coarse occupancy / mean attribute first as a stabilizing "DC" condition.
- **Leaf = categorical**, no VAE: per-child occupancy bit (2-way) and/or quantized SDF-offset/normal (256-way), R-channel-weight trick -> weight the geometrically critical attribute.
- **Depth-first sampling** prunes empty subtrees for free (conditional compute, point 3 above).

What makes it *not* OctGPT: OctGPT = **one** OctFormer over the **whole serialized** multiscale sequence with global windowed attention and a **BSQ VAE**. The fractal version = **many small nested generators**, **no VAE**, **strictly local** per-node attention, **per-scale specialized** weights, **adaptive-depth recursion** instead of a fixed serialized length.

---

## 6. Risks / why the flat baseline is hard to beat

1. **Loss of global coherence (the big one).** A child node only sees `h` + a few neighbor vectors; it cannot directly attend to the global 1x1 root the way every VAR/OctGPT fine token can. Symmetry, large-scale topology, and thin-structure continuity (exactly where point/voxel AR historically fails) may *degrade*. VAR/PointNSP explicitly chose next-scale *because* flat next-scale gives every fine token a path to global context. Mitigations (richer `h`, more neighbors, a global summary token threaded into every child) start to re-introduce the global attention you were trying to avoid.

2. **Recursion fan-out cost at train time.** FGM flattens (parent patches x batch) into the batch dim; for an octree with millions of leaves the child batch explodes. FGM controls this via MAR masking (only masked patches recurse) and small leaf nets, but 3D sparsity + depth 8-10 could still be brutal. Breadth-first training memory is a real concern.

3. **You may just be re-deriving OctGPT.** Octree depth recursion *is* coarse-to-fine divide-and-conquer. If the sub-generators end up weight-shared and the `h` carries most context, the model collapses toward "OctGPT with awkward batching." The recursion must demonstrably enable something flat cannot (unbounded depth, tokenizer-free, conditional compute, specialized leaves) or it has no reason to exist.

4. **Engineering vs payoff.** OctFormer's windowed/dilated/swin attention already delivers the 13x/69x speedups and scales to 160k tokens / `1024^3`. The flat approach's scaling problem is *largely solved*. The fractal approach must beat an already-fast, already-scalable, NeurIPS/SIGGRAPH-validated baseline.

5. **Train/test (teacher-forcing) gap, per level.** Each recursion level inherits the AR exposure-bias problem; Infinity/OctGPT spend real effort on bitwise self-correction / remasking. A nested model multiplies the number of places this gap can compound (errors in `h` propagate to entire subtrees).

6. **Evaluation & tuning surface.** N independently-parameterized levels = N sets of widths/depths/CFG/temperature/num_iter to tune (FGM already has per-level `num_iter_list`, `cfg`, forced `constant` cfg-schedule on inner levels). More moving parts than a single transformer.

---

## 7. Net assessment (the key question, answered)

**Genuinely novel space** for a "3D fractal autoregressive" model vs OctGPT / a 3D-VAR, in decreasing order of defensibility:

1. **Tokenizer-free, VAE-free 3D generation** (raw per-node occupancy + categorical geometry, end-to-end). No flat 3D next-scale model does this; it is FGM's signature move and is unclaimed in 3D. **Strongest novelty.**
2. **Adaptive-depth recursion that never serializes the whole tree** — resolution = "recurse deeper," not "longer sequence." Matches the octree's own recursive structure; sidesteps OctFormer's long-sequence attention engineering. **Strong, octree-specific.**
3. **Per-scale specialized + conditional-compute sub-generators** (heavy coarse topology net, cheap pruned leaf nets; empty subtrees never instantiated). **Moderate; partly achievable by flat sparse models too.**
4. **Composable/swappable leaf generators** (modularity). **Niche but real.**

Where fractal recursion is **unlikely** to beat flat: raw global coherence / symmetry / long-range geometric consistency at fixed resolution — there the single flat transformer with global (windowed) cross-scale attention (OctGPT) is the safer bet, and that is exactly what VAR's authors optimized for.

**Recommendation for the project:** frame the contribution as **"tokenizer-free, adaptive-depth recursive octree generation"** (novelty pillars 1+2), benchmark head-to-head against OctGPT (flat, BSQ-VAE) on the same ShapeNet classes, and treat global coherence as the primary risk to instrument (ablate `h` richness / neighbor count / a global summary token). If the recursion can't be shown to either (a) drop the VAE without quality loss or (b) scale depth more cheaply than OctFormer, the project is at risk of being "OctGPT with extra steps."

---

## 8. Sources

- VAR: Tian, Jiang, Yuan, Peng, Wang. *Visual Autoregressive Modeling: Scalable Image Generation via Next-Scale Prediction.* arXiv:2404.02905, NeurIPS 2024 Best Paper. Mechanics confirmed via zhouyifan.net/blog-en VAR analysis (one flat transformer, block-causal, parallel within scale).
- MAR: Li, Tian, He, Deng, He. *Autoregressive Image Generation without Vector Quantization.* arXiv:2406.11838, NeurIPS 2024 (diffusion loss, continuous tokens, no VQ).
- Infinity: Han et al. *Infinity: Scaling Bitwise AutoRegressive Modeling for High-Resolution Image Synthesis.* arXiv:2412.04431, CVPR 2025 Oral (bitwise VAR, infinite-vocab classifier, bitwise self-correction).
- FGM: Li, Sun, Fan, He. *Fractal Generative Models.* arXiv:2502.17437, TMLR 2025 (divide-and-conquer recursion; explicit contrast to scale-space single-model AR).
- OctGPT: Wei, Wang, Zhou, Chen, Wang. *OctGPT: Octree-based Multiscale Autoregressive Models for 3D Shape Generation.* arXiv:2504.09975, SIGGRAPH 2025 (flat, BSQ VAE, OctFormer; see `02_octgpt.md`).
- G3PT: Zhang et al. *G3PT: Unleash the Power of Autoregressive Modeling in 3D Generation via Cross-scale Querying Transformer.* arXiv:2409.06322, IJCAI 2025 (cross-scale VQ + CQT, SDF; flat, next-scale, order-free).
- PointNSP: *Autoregressive 3D Point Cloud Generation with Next-Scale Level-of-Detail Prediction.* arXiv:2510.05613 (withdrawn Nov 2025; superseded by arXiv:2503.08594). Flat next-scale, permutation-invariant point clouds.
