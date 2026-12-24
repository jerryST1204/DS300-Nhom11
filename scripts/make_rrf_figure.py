"""Generate 2-panel RRF sweep figure matching ablation.pdf style."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PDF_OUT = ROOT / "reports/paper/figures/rrf_sweep.pdf"
PNG_OUT = ROOT / "reports/slides/assets/rrf_sweep.png"
PDF_OUT.parent.mkdir(parents=True, exist_ok=True)
PNG_OUT.parent.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

BLUE = "#2E5B88"
TEAL = "#1F8A70"
ORANGE = "#C86D3B"

sel = json.loads((ROOT / "reports/full_28k/selection_val.json").read_text(encoding="utf8"))
sweep = json.loads((ROOT / "reports/full_28k/full_hyperparam_sweep.json").read_text(encoding="utf8"))

fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.58))

# Left panel: rrf_k sweep (dual-axis NDCG@10 & Recall@100)
rrf_k_rows = sel["rrf_k_sweep"]
ks = [r["rrf_k"] for r in rrf_k_rows]
k_labels = [f"k={k}" + (" (chọn)" if k == 10 else "") for k in ks]
k_ndcg = [r["val"]["ndcg10"] for r in rrf_k_rows]
k_rec = [r["val"]["recall100"] * 100 for r in rrf_k_rows]
xk = np.arange(len(ks))

ax = axes[0]
ax.plot(xk, k_ndcg, "o-", color=BLUE, linewidth=1.7, markersize=5, label="NDCG@10")
ax.scatter([0], [k_ndcg[0]], s=80, facecolors="none", edgecolors=BLUE, linewidths=1.6, zorder=5)
ax.set_xticks(xk, k_labels, fontsize=7.6)
ax.set_ylabel("Pipeline NDCG@10", color=BLUE)
ax.tick_params(axis="y", labelcolor=BLUE)
ax.set_ylim(0.388, 0.428)
ax.grid(alpha=0.22)
ax.set_title("Quét tham số rrf_k (Validation 341)", fontsize=9, fontweight="bold")
for i, v in enumerate(k_ndcg):
    dy, va = (-0.0024, "top") if ks[i] == 40 else (0.0022, "bottom")
    ax.text(i, v + dy, f"{v:.4f}", ha="center", va=va, fontsize=6.8,
            color=BLUE, fontweight="bold" if i == 0 else "normal")

ax2 = ax.twinx()
ax2.spines["top"].set_visible(False)
ax2.plot(xk, k_rec, "s--", color=ORANGE, linewidth=1.4, markersize=4.2, label="Recall@100")
ax2.set_ylabel("Pipeline Recall@100 (%)", color=ORANGE)
ax2.tick_params(axis="y", labelcolor=ORANGE)
ax2.set_ylim(58.0, 58.85)
for i, v in enumerate(k_rec):
    dy, va = (0.048, "bottom") if ks[i] == 40 else (-0.055, "top")
    ax2.text(i, v + dy, f"{v:.2f}%", ha="center", va=va, fontsize=6.4, color=ORANGE)

# Right panel: Weighted RRF horizontal bar chart
w_rows = sweep["weighted_rrf"]
names = [
    f"{r['name']}\n[{','.join(str(int(v) if float(v).is_integer() else v) for v in r['weights'])}]"
    for r in w_rows
]
w_ndcg = [r["val"]["ndcg10"] for r in w_rows]
colors = [TEAL if r["name"] == "equal" else "#94A3B8" for r in w_rows]
yw = np.arange(len(w_rows))

ax = axes[1]
ax.barh(yw, w_ndcg, color=colors, height=0.62)
ax.set_yticks(yw, names, fontsize=6.9)
ax.invert_yaxis()
ax.set_xlim(0.28, 0.458)
ax.set_xlabel("Pipeline NDCG@10 (Validation 341)")
ax.set_title("Quét trọng số RRF [KNN, ALS, CB, TT]", fontsize=9, fontweight="bold")
ax.grid(axis="x", alpha=0.22)
ax.set_axisbelow(True)
for i, v in enumerate(w_ndcg):
    ax.text(v + 0.0025, i, f"{v:.4f}", va="center", fontsize=6.9,
            fontweight="bold" if w_rows[i]["name"] == "equal" else "normal")

fig.tight_layout(w_pad=2.2)
fig.savefig(PDF_OUT)
fig.savefig(PNG_OUT, dpi=300)
plt.close(fig)
print("Saved:", PDF_OUT, "and", PNG_OUT)
