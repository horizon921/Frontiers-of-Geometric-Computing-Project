"""Aggregate all experiment metrics + efficiency into a markdown table and a LaTeX
snippet for the report.

Usage: uv run python scripts/collect_results.py
"""
import glob
import json
import os

EXP = "experiments"
ORDER = ["flat_d6", "foar_d6", "foar_noglobal", "foar_noguide", "foar_neighbors",
         "foar_noshare", "foar_local"]
PRETTY = {
    "flat_d6": "Flat-AR (baseline)", "foar_d6": "FOAR (full)",
    "foar_noglobal": "FOAR -- global", "foar_noguide": "FOAR -- guiding",
    "foar_neighbors": "FOAR + neighbors", "foar_noshare": "FOAR (no weight share)",
    "foar_local": "FOAR (local only)",
}


def load_metrics():
    out = {}
    for f in glob.glob(f"{EXP}/*/samples_metrics.json"):
        m = json.load(open(f))
        out[m.get("name", os.path.basename(os.path.dirname(f)))] = m
    return out


def params_of(name):
    ck = f"{EXP}/{name}/ckpt.pt"
    if not os.path.exists(ck):
        return None
    import torch
    d = torch.load(ck, map_location="cpu", weights_only=False)
    return d.get("params")


def main():
    M = load_metrics()
    names = [n for n in ORDER if n in M] + [n for n in M if n not in ORDER]
    cols = ["1-NNA-CD", "MMD-CD", "COV-CD", "JSD"]
    # markdown
    lines = ["| Model | #Params | 1-NNA-CD↓(→50) | MMD-CD↓ | COV-CD↑ | JSD↓ |",
             "|---|---|---|---|---|---|"]
    for n in names:
        m = M[n]
        p = params_of(n)
        pm = f"{p/1e6:.2f}M" if p else "-"
        lines.append(f"| {PRETTY.get(n,n)} | {pm} | "
                     f"{m['1-NNA-CD']*100:.2f} | {m['MMD-CD']*1e3:.3f} | "
                     f"{m['COV-CD']*100:.1f} | {m['JSD']*100:.2f} |")
    md = "\n".join(lines)
    print(md)
    os.makedirs("report", exist_ok=True)
    open("report/results_table.md", "w").write(md + "\n")

    # efficiency
    eff_path = f"{EXP}/efficiency.json"
    if os.path.exists(eff_path):
        eff = json.load(open(eff_path))
        el = ["", "## Efficiency (bs=8, fwd+bwd)", "",
              "| Model | Depth | #ParentTok | Params | sec/step | Peak GB |",
              "|---|---|---|---|---|---|"]
        for r in eff:
            if "error" in r:
                el.append(f"| {r['model']} | {r['depth']} | {r['n_parent_tokens']} | - | - | OOM |")
            else:
                el.append(f"| {r['model']} | {r['depth']} | {r['n_parent_tokens']} | "
                          f"{r['params_M']}M | {r['sec_per_step']} | {r['peak_GB']} |")
        md2 = "\n".join(el)
        print(md2)
        open("report/results_table.md", "a").write(md2 + "\n")
    print("\nsaved report/results_table.md")


if __name__ == "__main__":
    main()
