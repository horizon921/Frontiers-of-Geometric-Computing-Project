"""Generate the architecture comparison figure (flat baseline vs FOAR)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = os.path.join(os.path.dirname(__file__), "..", "report", "figures")
os.makedirs(OUT, exist_ok=True)


def box(ax, x, y, w, h, text, fc="#dce6f5", ec="#2c5aa0", fs=8.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012",
                                fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def arrow(ax, p0, p1, color="#444", style="-|>", lw=1.1, rad=0.0):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, color=color, lw=lw,
                                 mutation_scale=11,
                                 connectionstyle=f"arc3,rad={rad}"))


fig, (axL, axR) = plt.subplots(1, 2, figsize=(11.5, 5.0))
for ax in (axL, axR):
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")

# ---------------- LEFT: flat baseline ----------------
axL.set_title("(a) Flat multiscale-AR baseline (OctGPT-lite)", fontsize=11)
# multiscale parent tokens across depths
ys = {3: 7.6, 4: 5.9, 5: 4.2}
for d, y in ys.items():
    axL.text(0.4, y + 0.35, f"depth {d}", fontsize=8, color="#666")
    for i in range(5 if d == 3 else (7 if d == 4 else 9)):
        box(axL, 1.6 + i * 0.78, y, 0.62, 0.55, "", fc="#eef3fb")
# one global transformer
box(axL, 1.4, 1.7, 7.4, 1.4,
    "Single Transformer\nglobal cross-scale attention  (depth-causal,  $O(L^2)$)",
    fc="#f6e4c8", ec="#c08a2a", fs=9.5)
for d, y in ys.items():
    arrow(axL, (5.0, y), (5.0, 3.15), color="#999", rad=0.0)
box(axL, 3.2, 0.3, 3.6, 0.9, "per-parent 8-bit occupancy", fc="#dff0df", ec="#3a8a3a")
arrow(axL, (5.0, 1.65), (5.0, 1.2))
axL.text(5.0, 9.2, "all parent nodes of all depths\nflattened into one sequence",
         ha="center", fontsize=8.5, color="#333")

# ---------------- RIGHT: FOAR ----------------
axR.set_title("(b) FOAR: recursive node expansion (ours)", fontsize=11)
# a node -> 8 children via shared FOARNode
box(axR, 4.1, 8.4, 1.8, 0.9, "node $v$\n(ctx $h_v$)", fc="#dce6f5")
box(axR, 3.0, 5.9, 4.0, 1.2, "shared FOARNode\n(8 octant tokens, $O(8^2)$ attn)",
    fc="#f6e4c8", ec="#c08a2a", fs=9)
arrow(axR, (5.0, 8.35), (5.0, 7.15))
# conditioning
axR.text(1.0, 6.5, "+ $h_v$\n+ global $g$\n+ guiding\n+ neighbors", fontsize=8,
         color="#2c5aa0", ha="left")
arrow(axR, (2.95, 6.5), (3.0, 6.5))
# 8 children
for i in range(8):
    box(axR, 1.5 + i * 0.95, 3.9, 0.78, 0.7, f"$c_{i}$", fc="#eef3fb", fs=8)
    arrow(axR, (5.0, 5.85), (1.89 + i * 0.95, 4.62), color="#aaa", lw=0.8,
          rad=(i - 3.5) * 0.04)
axR.text(5.0, 3.4, "8-bit occupancy  +  per-octant hidden $z_i$", ha="center",
         fontsize=8.5, color="#333")
# recurse: occupied child -> its own FOARNode
box(axR, 3.0, 1.4, 4.0, 0.95, "occupied child $\\to$ recurse\n($z_i$ becomes its $h_v$)",
    fc="#dff0df", ec="#3a8a3a", fs=8.5)
arrow(axR, (4.4, 3.85), (4.4, 2.4), color="#3a8a3a", rad=-0.15)
arrow(axR, (5.6, 1.45), (5.6, 0.7), color="#3a8a3a")
axR.text(5.6, 0.45, "depth-first; empty subtrees never expanded",
         ha="center", fontsize=8, color="#3a8a3a")

plt.tight_layout()
out = os.path.join(OUT, "arch.png")
plt.savefig(out, dpi=140, bbox_inches="tight")
print("saved", out)
