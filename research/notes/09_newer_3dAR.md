# Survey: Newest (2025–2026) 3D AR / Octree / Next-Scale & Tokenizer-Free 3D Generation — Novelty Re-check for FOAR

Date: 2026-06-28. Companion to `04_survey_3dAR.md`, `05_survey_fractal_nextscale.md`.
Purpose: re-validate FOAR's positioning against papers that appeared *after* our initial survey, with emphasis on
(1) model-calls-model / recursive / fractal generation in 3D (novelty check),
(2) tokenizer-free / VAE-free 3D shape generation,
(3) recent octree-AR improvements,
(4) what currently beats OctGPT,
(5) FGM (Li & He 2025) follow-ups.

---

## 0. TL;DR — does our positioning still hold?

- **"FOAR = first fractal recursion in 3D" — NO LONGER SAFE AS-WRITTEN.** A concurrent anonymous **ICLR 2026 submission, Fractal3DGen** (forum `JP7UMnzOqc`, posted 2025-10-08; authors de-anonymized on OpenReview as **Xingqiao An, Chaokun Wang, Zi-Xin Zou, Xinyang Zheng, Yan-Pei Cao** — the VAST/Tripo group) *explicitly* claims "for the first time, we introduce fractal theory ... into 3D shape generation," ports FractalGen's divide-and-conquer to a hierarchical fractal-AR over sparse-voxel latents, adds adaptive empty-region pruning, and **beats OctGPT** on ShapeNet (lowest avg FID, +15% over 5 categories, 1.85× faster: 54.1s→29.3s/shape). **We must drop the bare "first fractal in 3D" claim.**
- **BUT our differentiator survives and sharpens: P1 (tokenizer-free / VAE-free).** Fractal3DGen still **encodes into a VQ-VAE sparse-voxel latent** (and even reuses VQ-VAE decoder at the finest level). It is *fractal-over-a-learned-latent*, exactly the flat-branch dependency FGM dropped. **No 2025–2026 3D paper does FGM-style tokenizer-free raw-occupancy recursion.** That is now our cleanest, defensible novelty.
- **P2 (recursion never serializes the whole tree; super-res as recursion's sweet spot) — SUPPORTED and partly corroborated.** Fractal3DGen's own headline wins are *exactly* the divide-and-conquer + adaptive-pruning efficiency we predicted (shorter effective sequence, prune empty subtrees, parallel sub-tasks). Independent corroboration that recursion's payoff is the coarse→fine refinement / efficiency axis, not raw FID.
- **"Hybrid FOAR matches flat" — SUPPORTED.** OctGPT remains the flat baseline; nothing overturns "a careful flat multiscale AR is strong." Our framing (match flat on equal footing, win on VAE-free + structural cost) is unharmed and arguably reinforced (Fractal3DGen needed a VAE to win on FID; we trade FID-chasing for the cleaner scientific VAE-free comparison).

**Action items for the report:** (a) reframe novelty as "*tokenizer-free* fractal octree recursion" and cite Fractal3DGen as concurrent work that is fractal-but-VAE-based; (b) add Fractal3DGen, OAT, Uni-3DAR, PointNSP/PointARU, Direct3D-S2/Ultra3D/TRELLIS-2/Hunyuan3D-2.5 to related work; (c) position FOAR as the *controlled, VAE-free, occupancy-only* point in the design space Fractal3DGen leaves open.

---

## 1. THE THREAT — Fractal3DGen (concurrent, ICLR 2026 submission)

- **Fractal3DGen: Coarse-to-Fine 3D Generation via Fractal Hierarchical Transformers.** An, Wang, Zou, Zheng, Cao. OpenReview `JP7UMnzOqc`, submitted ICLR 2026, posted 2025-10-08. Keywords: 3D shape generation, autoregressive, fractal architecture, voxel pruning, Hausdorff dimension.
- **Mechanism:** shapes → **sparse SDF grids** → encoded into a **compact low-res sparse-voxel VQ-VAE latent**. A single **self-similar "fractal-generator" Transformer unit is reused** across scales (8³ → 64³ → 256³). At each level it predicts/refines voxel blocks conditioned on the parent level's features (divide-and-conquer: each node attends only to its parent-level feature); coarse level = global silhouette, finest level decoded by the **VQ-VAE decoder**. **Adaptive spatial pruning** halts processing of empty regions at higher scales (77.6% pruning efficiency) — saves train+inference compute and memory. Reports a stable average **Hausdorff dimension 2.272** as evidence "fractal characteristics" are preserved.
- **Results:** lowest avg FID vs all baselines, **+15%** across 5 ShapeNet categories; **1.85× speedup vs OctGPT** (54.1→29.3 s/shape); also does text-/image-conditioned generation.
- **How it threatens us:** kills the bare "first fractal recursion in 3D" claim; demonstrates fractal-AR > OctGPT on ShapeNet FID; uses the *same* empty-subtree-pruning conditional-compute argument (our P2).
- **How our positioning still differs (write these into the paper):**
  1. **They are VAE-based; we are VAE-/tokenizer-free.** Their fractal recursion sits *on top of* a VQ-VAE sparse-voxel latent and reuses its decoder — precisely the latent dependency FGM eliminated. FOAR models **raw per-node occupancy** with a categorical leaf (no VQ/BSQ). This is now the headline novelty.
  2. **They share ONE generator across scales; FGM and our ablation study contrast shared+depth-emb vs independent-per-scale.** They do not isolate this; our A4 ablation does.
  3. **They operate over dense voxel *blocks* in a latent; FOAR recurses over the *native octree* (8 children per node), matching the data's own recursive structure** — no separate latent grid, occupancy bits direct.
  4. **They chase FID with a VAE; we run a *controlled* fractal-vs-flat study on the SAME occupancy-octree representation, same data, same compute** — a cleaner scientific contribution they do not provide.
  5. Their "model-calls-model" is weaker than FGM's: conditioning is parent-level *features*, single shared unit — closer to next-scale-on-voxel-blocks. FOAR keeps FGM's explicit per-node hidden-state handoff (`h_v` as child context) and neighbor/global conditioning ablations.

**Net:** treat Fractal3DGen as **concurrent work**, cite generously, and pivot our novelty statement to **"first *tokenizer-free* fractal octree AR; first controlled fractal-vs-flat study at matched compute; recursion's sweet spot = VAE-free super-resolution/coarse-to-fine."**

---

## 2. FGM (Li & He 2025) FOLLOW-UPS

| Paper | Venue/date | Mechanism | Relevance to FOAR |
|---|---|---|---|
| **FGM-HD: Boosting Generation Diversity of Fractal Generative Models through Hausdorff Dimension Induction** (Zhang, Zhao, Zhou, Li) | arXiv 2511.08945, Nov 2025 | Learnable **Hausdorff-Dimension estimator** from image embeddings; HD-based loss with monotonic momentum scheduling; **HD-guided rejection sampling** at inference. +39% diversity on ImageNet, quality preserved. First to bring HD into FGM. | FGMs' self-similarity *limits diversity* — a known FGM failure mode we will inherit. Borrow **HD-guided rejection sampling** and/or a diversity-regularized sampler for FOAR (3D analogue: HD of the occupied-voxel point set). Note Fractal3DGen *also* tracks Hausdorff dimension — HD is becoming the standard "is it still fractal/diverse?" diagnostic. **Supports us** (gives a mitigation for the diversity risk). |
| **Fractal Autoregressive Depth Estimation with Continuous Token Diffusion** (Zhang, Kang, Lu; SUNY Binghamton) | arXiv 2603.14702, 2026 | Reformulates monocular depth as coarse-to-fine **next-scale fractal-AR**; reuses one base visual-AR unit in a self-similar hierarchy; **conditional denoising-diffusion loss in continuous space** (MAR-style) instead of discrete tokens; cross-modal feature fusion (VCFR); uncertainty-aware multi-sample consensus. | Shows fractal-AR generalizing to **continuous 3D-adjacent outputs without quantization** via a per-node diffusion loss. Optional FOAR leaf upgrade: replace categorical occupancy/normal head with a small **diffusion head (MAR/FGM "diffloss")** for continuous leaf attributes (SDF offset, normal) — still tokenizer-free. **Neutral-to-supportive.** |
| **Autoregressive Image Generation with Masked Bit Modeling** | arXiv 2602.09024, 2026 | Bitwise masked AR (Infinity lineage). | Reinforces bit-level self-correction; mirrors OctGPT's BSQ `random_flip`. Tangential. |

No 2025–2026 follow-up makes FGM tokenizer-*ful* in a way that pre-empts our VAE-free 3D claim.

---

## 3. RECENT OCTREE / NEXT-SCALE 3D AR IMPROVEMENTS

| Paper | Venue/year | Core mechanism | Threat/Support |
|---|---|---|---|
| **OctGPT** (Wei, Wang, Zhou, Chen, Wang) | arXiv 2504.09975, **SIGGRAPH 2025** | Serialized octree + **BSQ VQ-VAE** binary tokens; one OctFormer; 3D RoPE, scale embeddings, token-parallel (MaskGIT) decode; depth≤ causal mask. 13× train / 69× gen speedup; 1024³ on 4×4090. Our flat baseline reference. | Our **flat baseline (OctGPT-lite)**. Still the canonical flat-VAE competitor. Two-stage (VAE→AR) not end-to-end — a weakness we exploit. **Supports** (it is the thing we ablate against). |
| **Uni-3DAR** (Lu, Lin, Yao, Gao, Ji, E, Zhang, Ke; DP Tech) | arXiv 2503.16278 (v3 Oct 2025) "Unified Cross-Scale 3D Generation and Understanding via AR" | Octree hierarchical tokenization + fine-grained attribute tokenization; **two-level subtree compression (group 8 children → 1 token, up to 8× shorter sequence)**; **masked next-token prediction for dynamically-varying token positions**. Unifies gen+understanding for molecules/proteins/crystals; +256% over diffusion SOTA, 21.8× faster. | **Flat** AR over compressed octree tokens (not recursive). Microscopic-science domain, not ShapeNet/Objaverse shapes. Borrow the **two-level subtree compression** idea (group children to shorten sequences) — orthogonal to FOAR but relevant to our flat baseline. **Supports** (different domain + flat). |
| **OAT: Efficient AR Shape Generation via Octree-Based Adaptive Tokenization** (Deng, Liu, Zhu, Sun, Shang, Bhat, Ramanan, Zhu, Agrawala, Zhou; Roblox/CMU/Stanford) | arXiv 2504.02817, **ICCV 2025** | **Quadric-error-based adaptive octree** (terminate subdivision where geometry is locally planar) → variable token count by complexity (avg 439 vs 512, −50% tokens at equal IoU); query/Perceiver transformer encodes **child = quantized residual relative to parent**; downstream AR over the tree via **BFS coarse-to-fine** with **structural tokens** for variable-size trees. | Still **VAE/tokenizer-based** (query-transformer + VQ). But the **quadric-error adaptive-depth criterion** and **residual-to-parent encoding** are directly portable. **Supports** (adaptive depth = our P2; gives us a principled stop criterion). |
| **G3PT** (Zhang et al.) | arXiv 2409.06322, **IJCAI 2025** | Point cross-scale VQ + Cross-scale Querying Transformer (order-free next-scale), SDF out. Flat. | Flat next-scale, VAE-based. (Already in `05`.) |
| **PointNSP** (Meng et al.) | arXiv 2503.08594 | Next-scale **level-of-detail** point-cloud AR; permutation-invariant multi-scale factorization; SOTA CD/EMD on ShapeNet single- & 55-class; scales to 8192 pts. (2510.05613 withdrawn.) | Flat next-scale on point clouds, no octree recursion. Confirms "next-scale fixes AR's global-structure weakness" — the risk we instrument. **Supports.** |
| **PointARU: 3D Point Cloud Generation via Autoregressive Up-sampling** | arXiv 2503.xxxx (2025) | VAR-style two-stage: multi-scale discrete point representations, then next-scale AR up-sampling (coarse→fine). | Flat next-scale, two-stage VQ. **Supports.** |

---

## 4. WHAT CURRENTLY BEATS OctGPT (and how) — for related-work / baseline honesty

OctGPT (SIGGRAPH 2025) is itself recent; the things that beat it on quality are mostly **diffusion** (different paradigm) plus the concurrent **Fractal3DGen** (AR):

- **Fractal3DGen** (ICLR 2026 sub.): beats OctGPT on ShapeNet FID (+15%, 1.85× faster) — *via fractal-AR over a VQ latent + pruning*. (See §1.)
- **Direct3D-S2** (Wu et al., **NeurIPS 2025**, arXiv 2505.17412): **Spatial Sparse Attention (SSA)** DiT on sparse SDF volumes; unified sparse-volume VAE (same format in/latent/out); 3.9× fwd / 9.6× bwd speedup; **1024³ on 8 GPUs**. Diffusion, image-to-3D, Objaverse-scale.
- **Ultra3D** (arXiv 2507.17745, 2025): VecSet generator + **Part-Attention** sparse DiT, 1.8B params, voxel 128 → mesh 1024; user study 68.5% vs Direct3D-S2 7.2%. Diffusion.
- **TRELLIS-2** (Microsoft, follow-up to TRELLIS): **Omni-Voxel (O-Voxel)** structured latents + **Sparse-Compression VAE** (fully-conv, 16× downsample), 4B params, up to **1536³ in ~60s on one H100**, native PBR. Diffusion over structured latents.
- **Hunyuan3D-2.1 / 2.5** (Tencent, 2025): 2.1 = first production-ready open PBR (DiT shape + paint); 2.5 = scaled-up "ultimate detail," multi-channel material embeddings. Diffusion.
- **VoxSet** (OpenReview, Oct 2025): sparse-voxel-set tokenizer — sparse voxels (outer) + vector-set bottleneck (fixed-length latent) → single-stage generation. *Tokenizer improvement*, not elimination.

**Takeaway for the report:** SOTA *quality* on Objaverse-scale is diffusion (Direct3D-S2, Ultra3D, TRELLIS-2, Hunyuan3D-2.5) — all **VAE-based, image/text-conditioned, gigascale**. We are NOT competing there; we explicitly target a **controlled, VAE-free, occupancy-only, class-conditional ShapeNet study**. Among AR methods, OctGPT is the right flat baseline; Fractal3DGen is concurrent fractal-but-VAE work. Our niche (tokenizer-free fractal octree, controlled study) is unoccupied.

---

## 5. TOKENIZER-FREE / VAE-FREE 3D — the gap is still open

- **No 2025–2026 paper does FGM-style tokenizer-free, raw-occupancy, voxel-by-voxel 3D recursion.** The field is moving *toward better tokenizers* (VoxSet; "3D in 512 bytes: Variational tokenizer is the key", arXiv 2412.02202; OAT) not away. Fractal3DGen, OctGPT, OAT, Uni-3DAR all keep a VQ/VAE/learned latent.
- Closest non-tokenized lines are **pre-2025** direct-on-occupancy/SDF diffusion (Zheng 2023, Zhang 2023) and continuous **Shape Tokens / 3D flow-matching** (still a learned conditioning vector).
- **Therefore P1 (tokenizer-free octree occupancy) is FOAR's strongest, still-unclaimed novelty.** Sharpen the claim to: *"the first tokenizer-/VAE-free fractal-recursive 3D generator, modeling raw per-node octree occupancy end-to-end."*

---

## 6. Net re-assessment of FOAR's three positioning claims

1. **"First fractal recursion in 3D"** → **RETIRE.** Replace with **"first *tokenizer-free* fractal octree recursion"** + **"first controlled fractal-vs-flat study at matched compute on a shared occupancy representation."** Cite Fractal3DGen (concurrent, fractal-but-VAE) and Fractal Depth-AR (fractal in 3D-adjacent task).
2. **"Hybrid FOAR matches flat"** → **HOLDS.** OctGPT is still the flat reference; our equal-footing match-not-beat framing is intact and looks *more* defensible now that the only fractal-beats-flat result needed a VAE.
3. **"Super-res / coarse-to-fine is recursion's sweet spot"** → **STRENGTHENED.** Fractal3DGen's wins are exactly the coarse→fine + adaptive-pruning efficiency we predicted; adopt its (and OAT's) adaptive-depth pruning as concrete evidence the sweet spot is structural efficiency, not FID.

---

## 7. Sources (URLs)
- Fractal3DGen: https://openreview.net/forum?id=JP7UMnzOqc (ICLR 2026 sub., pdf 41a16…46b3)
- FGM-HD: https://arxiv.org/abs/2511.08945
- Fractal AR Depth Estimation w/ Continuous Token Diffusion: https://arxiv.org/pdf/2603.14702
- Uni-3DAR: https://arxiv.org/abs/2503.16278 · https://uni-3dar.github.io · github.com/dptech-corp/Uni-3DAR
- OAT: https://oat-3d.github.io · https://arxiv.org/abs/2504.02817 (ICCV 2025)
- OctGPT: https://arxiv.org/abs/2504.09975 (SIGGRAPH 2025) · github.com/octree-nn/octgpt
- PointNSP: https://arxiv.org/abs/2503.08594 · PointARU (3D PC Gen via AR Up-sampling, 2025)
- Direct3D-S2: https://arxiv.org/abs/2505.17412 (NeurIPS 2025) · Ultra3D: https://arxiv.org/pdf/2507.17745
- TRELLIS-2 / Omni-Voxels (Microsoft, 2025–26); Hunyuan3D-2.1/2.5: https://huggingface.co/papers/2506.16504
- VoxSet: https://openreview.net/forum?id=7cLvFw1ZGu ; "3D in 512 bytes" arXiv 2412.02202
