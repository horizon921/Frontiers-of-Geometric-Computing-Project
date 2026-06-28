# 08 — Coarse→Fine Octree Super-Resolution / Detail Completion with FOAR

**New idea (this note positions it).** Repurpose our per-node *recursive* octree generator
(**FOAR**) for **conditional coarse→fine octree super-resolution / shape detail completion**:
given a real coarse octree truncated to depth `K` (e.g. K=3–4), recursively generate the fine
levels `K+1..D` (D=6–7). This plays to recursion's strengths — *local* detail, embarrassingly
parallel per-node expansion, memory-cheap (never serialize the tree) — and **avoids** its one
documented weakness — *global coherence* — because the global structure is **given** by the
coarse condition. **Hypothesis:** in this conditional regime FOAR **matches or beats** a flat
global-attention model, reversing our unconditional result (commit `2411bcd`/`802d389`: basic
FOAR loses, COV 4% vs flat 12%; only Hybrid-FOAR with coarse cross-parent attention recovered
flat-level quality). If true, the cleaner scientific story is: *recursion is the right inductive
bias when coarse-to-fine conditioning, not coarse-to-fine generation from scratch, is the task.*

Date: 2026-06-28. Author: PI synthesis. Scope: airplane (`02691156`), 2×4090.

---

## 1. Why this is a good repositioning of FOAR

Our own honest unconditional results (README, report) say FOAR's flat-attention competitor wins
because a deep child node lacks a direct path to the global root (symmetry, thin wings/tails
degrade). **But that failure mode is exactly what disappears under coarse conditioning:** the
depth-K octree *is* the global skeleton (fuselage axis, wing span, tail position). Each fine
subtree then only has to hallucinate *local* surface detail inside a parent voxel — a bounded,
order-free, 8-token problem that recursion solves natively and in parallel. This is the same
observation HSP made in 2017 (only near-surface voxels need fine resolution) and that XCube /
Uni-3DAR / HierOctFusion exploit: coarse-to-fine is the dominant paradigm, and the *conditioning*
direction (fine | coarse) is where octree locality pays off. FOAR's `O(8)` attention per call and
`O(active nodes)` total cost are a structural win precisely at the fine levels where the flat
model's sequence (and `O(L²)` attention) explodes.

---

## 2. Survey — 2024–2026 coarse→fine / SR / completion on 3D structure

### 2.1 Direct comparables (hierarchical, conditional coarse→fine)

- **XCube** (NVIDIA, CVPR 2024 Highlight; arXiv 2312.03806; `nv-tlabs/XCube`). Hierarchy of
  **sparse-voxel latent diffusion** models on a VDB structure; "generate each level **conditioned
  on the coarser level** in a cascaded fashion." Finest effective res up to **1024³**, feed-forward
  (no test-time opt). Crucially it demonstrates **scene completion from a single LiDAR scan** and
  **user-guided editing** — i.e. *conditional coarse/partial → fine*, which is precisely our regime.
  Mechanism: the coarse sparse grid defines the active-voxel mask; the fine diffusion is run only on
  the subdivided active set, conditioned on coarse latents. This is the closest prior art and the
  baseline philosophy to cite — but it is **diffusion + VAE on VDB**, not per-node recursion and not
  tokenizer-free.
- **HierOctFusion** (arXiv 2508.11106, 2025). Octree diffusion (OctFusion lineage) where the octree
  **subdivision depth increases gradually during generation**, aligned to a part-whole hierarchy via
  message passing. Literal coarse→fine octree refinement; diffusion, not AR/recursion.
- **OctFusion** (SGP 2025, CGF; `octree-nn/octfusion`). Octree latent diffusion + octree-VAE; SDF via
  per-leaf latent → MLP; arbitrary-resolution mesh in ~2.5 s on a 4090. Category- and sketch-conditioned
  checkpoints exist (conditioning is on a class/sketch embedding, not on a coarse octree).
- **HSP — Hierarchical Surface Prediction** (Häne et al., 2017; arXiv 1704.00710). The ancestor: predicts
  an octree coarse→fine, only refining near-surface ("boundary") voxels. Important for our **eval protocol**
  (see §3): IoU + symmetric Chamfer, threshold chosen on val, boundary-focused highest-res evaluation.

### 2.2 Next-scale / residual AR octree (VAR-style)

- **OctGPT** (SIGGRAPH 2025; arXiv 2504.09975; `octree-nn/octgpt`). The flat next-scale baseline we
  already vendored. One OctFormer over the serialized multiscale sequence (split bits @d3–5 + 32-bit
  BSQ codes @d6), depth-causal windowed/dilated attention, RoPE3D + scale-emb (each ≈10 FID in
  ablation). 13×/69× train/gen speedups. Does **text/sketch/image-conditioned** and scene-level — but
  *not* explicit coarse-octree→fine super-resolution as a task. Our `FlatAR` is OctGPT-lite (occupancy
  only, no BSQ-VAE).
- **G3PT** (arXiv 2409.06322, 2024). Cross-scale querying transformer, VAR next-scale for 3D via
  multiscale VQ-VAE. Next-scale residual but global-attention, VAE-based.
- **Uni-3DAR** (arXiv 2503.16278, 2025; `dptech-corp/Uni-3DAR`). Coarse-to-fine **octree tokenizer** +
  **2-level subtree compression** (merge a parent+8 children into one token, ≤8× shorter sequence) +
  **masked next-token prediction** that explicitly predicts the *next position* (because compressed
  token positions are dynamic). ~21.8× faster than diffusion, beats it on QM9/DRUG/crystals + macro
  shapes. Their subtree compression is conceptually adjacent to FOAR's per-node 8-octant unit, but it
  is still **one flat AR transformer** over the compressed 1D sequence, not model-calls-model recursion.
- **Make-A-Shape** (Hui et al., 2024). Wavelet-tree compact representation + diffusion; "compactness of
  the input representation" line of work. Not octree-recursive; cited as the compact-representation family.

### 2.3 Point-cloud upsampling lineage (the SR analogue in point world)

- **PU-Net → MPU/PU-GCN → PU-GAN → Dis-PU → Grad-PU** (Grad-PU arXiv 2304.11846). Grad-PU is the modern
  reference: **two-stage coarse-to-fine** = midpoint-interpolate low-res → patch-wise **gradient descent
  on a learned distance field** to refine. Arbitrary scale. **Eval protocol = CD + Hausdorff (HD) + P2F
  (point-to-surface)**, units 1e-3; train R=4 (256→1024 pts/patch), test 2048→2048·R. This is the
  cleanest *super-resolution metric* template (CD/HD/P2F vs GT high-res), and the coarse→fine refine
  philosophy directly parallels ours. Newer: PU-Gaussian, APU-LDI, PUCRN push CD lower.

### 2.4 Takeaway on positioning

No published method does **per-node recursive (model-calls-model) octree super-resolution that is
tokenizer-free**. XCube/HierOctFusion (diffusion+VAE), OctGPT/G3PT/Uni-3DAR (flat AR on a serialized/
compressed sequence) all use a global model and a learned latent. **Our niche = recursive + no-VAE +
conditional fine|coarse**, with the explicit scientific claim that *recursion's locality is an
advantage once coarse structure is given* (and the head-to-head vs our own flat model proves it).

---

## 3. Evaluation protocol for SR/completion (what the field uses)

Standard trio (HSP, RocNet, recent 2025–26 completion papers): **Chamfer Distance (CD)**, **F-score@τ
(precision/recall = accuracy/completeness)**, **IoU**. Key protocol facts to adopt:

- **IoU caveat:** for solid voxels IoU is dominated by interior; poorly reflects surface. Use it as a
  secondary number; binarize at a **threshold tuned on val** (HSP: threshold choice drastically changes
  the number).
- **F-score is the most balanced surface metric** (CD alone is outlier-sensitive). Pick τ explicitly
  (common: τ=0.02 in normalized [-1,1] units; PU lineage uses CD/HD/P2F at 1e-3).
- **Cross-representation fairness:** densely sample points from boundary voxels (occupied-leaf centers)
  *and* from GT, then compute CD/F-score — exactly what our `octree_to_points_clean` + `eval_metrics`
  already do. We add **paired** CD (vs the *same shape's* true fine octree) — this is the SR/completion
  metric (per-instance fidelity), distinct from our existing *set-level* COV/MMD/1-NNA (generative).
- **Per-depth fidelity curve** (CD/F-score/IoU as a function of generated depth K+1..D) is the headline
  plot, à la HSP's multi-resolution tables and RocNet's 64/128/256/512 scaling.

---

## 4. Our experiment design (conditional super-resolution)

**Data path:** for each real airplane, build the octree to depth **D** (=6, optionally 7) with the
existing `AirplaneOctreeDataset` (`full_depth=2`). Two octrees per shape conceptually:
- `tree_full` — depth D (ground-truth fine), gives the paired GT.
- `tree_coarse` — the **same** octree but only levels ≤ **K** are treated as *given*; levels K+1..D are
  to be regenerated. We do **not** rebuild; we reuse `tree_full` and (a) teacher-force levels ≤K, (b)
  only predict/score levels K..D-1.

**Condition = the real coarse octree at depth K** (a truncation of a real airplane). Sweep K∈{3,4} (and
report K=2 as the near-unconditional control that should reproduce our unconditional gap).

**Two models, conditioned identically:**
1. **FOAR-SR** (recursion): seed recursion at depth K with the **real** depth-K nodes; for each given
   coarse node, run the shared `FOARNode` on its real children to obtain the parent contexts `h_v` (the
   coarse subtree is teacher-forced, *not* sampled), then recurse to generate K+1..D. Global coherence
   is now carried by the real coarse skeleton, so we expect the `use_global/coarse_attn` crutches to
   matter far less (an ablation: FOAR-SR-local should now be competitive).
2. **FlatAR-SR** (global attention): feed the real coarse tokens (depths ≤K) as **context tokens that
   are never masked/scored**; the transformer attends to them globally and predicts only depth-≥K
   children. This is the "flat conditioned the same way" control.

**Evaluation at depth D**, paired per shape, on the held-out split:
- **CD↓ / F-score@τ↑ / IoU↑** of generated fine octree vs `tree_full` (the *same* airplane).
- **Per-depth curve** K+1..D.
- **Memory & wall-clock** at D=6,7 (FOAR's structural win; reuse the existing scaling benchmark).
- Secondary: set-level COV/MMD/1-NNA over the regenerated set (sanity that diversity isn't collapsed).

**Why recursion should win here (the argument):** (i) global coherence is supplied by the condition, so
FOAR's only known disadvantage is neutralized; (ii) fine detail is local — bounded 8-token problems that
weight-shared recursion handles in parallel with `O(8)` attention; (iii) memory: flat must hold the whole
multiscale sequence (`L≈70k+` at D=7) under `O(L²)` attention and OOMs (our benchmark: flat OOM @ L≈35k,
FOAR runs L≈73k at 4.2 vs 7.8 GB), whereas FOAR never serializes the tree. The expected result: **FOAR-SR
≈ FlatAR-SR on CD/F-score at D=6, and FOAR-SR strictly better on memory/scaling at D=7** — matching our
unconditional Hybrid result *without* needing the coarse-attention crutch.

---

## 5. Risks

1. **Exposure bias still compounds** (a wrong fine occupancy poisons its subtree), but only *within* a
   coarse voxel now — bounded depth K+1..D, so far milder than unconditional. Mitigate with `flip_prob`
   context noise (already in FOAR) + low sampling temperature.
2. **The flat model also gets easier.** Conditioning helps *both*; FOAR must win on *memory/scaling* even
   if CD merely ties. Frame ties at D=6 as "matches at lower cost," and make D=7 (where flat OOMs) the
   decisive plot.
3. **Truncating a real octree ≠ a model-generated coarse octree.** A clean *given-coarse* condition is the
   honest SR setup; if a reviewer wants realism, add a variant where the coarse octree is produced by the
   *unconditional* model (compounding errors) — expected to favor flat less, recursion more.
4. **Metric definition drift.** Lock τ, threshold-on-val, normalization (already unit-cube), and the
   point-sampling (`octree_to_points_clean`) so paired CD is comparable across models.
5. **K too small ⇒ back to unconditional regime** (FOAR loses) — that's the *control*, report it as the
   crossover, not a failure.

---

## 6. Pointers

- Models: `src/foar/models/foar.py` (`FOAR.forward/generate`, `FOARNode`), `models/flat_baseline.py`
  (`FlatAR.forward/generate`, `_run` attn mask).
- Octree seeding/scoring: `src/foar/octree_utils.py` (`new_gen_octree`, `grow_and_split`,
  `child_occupancy`, `scatter_child_contexts`, `octree_to_points_clean`).
- Eval: `src/foar/eval_metrics.py` (add paired-CD / F-score / IoU); `src/foar/sample.py`.
- Prior surveys: `research/notes/02_octgpt.md`, `04_survey_3dAR.md`, `05_survey_fractal_nextscale.md`,
  `06_survey_eval_data.md`; synthesis `research/RESEARCH_SYNTHESIS.md`.
- External: `external/octgpt/`, `external/ocnn-pytorch/ocnn/octree/octree.py`.
</content>
</invoke>
