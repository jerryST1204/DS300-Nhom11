"""Tạo 4 hình PDF chất lượng xuất bản từ kết quả VieMuse 28k đã khóa."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)


def read(rel_path):
    return json.loads((ROOT / rel_path).read_text(encoding="utf8"))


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
SLATE = "#64748B"

final_eval = read("reports/full_28k/final_locked_evaluation.json")
sweep = read("reports/full_28k/full_hyperparam_sweep.json")

# ------------------------------------------------------------------
# 1. retrieval.pdf: V7 vs VieMuse 28k NDCG@10 across all 4 eval sets
# ------------------------------------------------------------------
sets = [
    ("Validation\n(341)", final_eval["validation"]),
    ("Test đầy đủ\n(158)", final_eval["test"]),
    ("Test J<0,8\n(147)", final_eval["test_without_jaccard_ge_0_8"]),
    ("Fresh\n(205)", final_eval["fresh"]),
]
labels = [s[0] for s in sets]
v7_vals = [s[1]["metrics"]["V7"]["ndcg10"] for s in sets]
vm_vals = [s[1]["metrics"]["VieMuse 28k"]["ndcg10"] for s in sets]

x = np.arange(len(labels))
w = 0.36
fig, ax = plt.subplots(figsize=(3.75, 2.35))
b1 = ax.bar(x - w / 2, v7_vals, w, label="Text-Only Hybrid", color=SLATE)
b2 = ax.bar(x + w / 2, vm_vals, w, label="VieMuse", color=BLUE)
for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.006, f"{h:.3f}",
                ha="center", va="bottom", fontsize=6.7, fontweight="bold")
ax.set_xticks(x, labels, fontsize=7.4)
ax.set_ylabel("NDCG@10")
ax.set_ylim(0.28, 0.505)
ax.grid(axis="y", alpha=0.22)
ax.set_axisbelow(True)
ax.legend(fontsize=7.5, frameon=False, loc="upper left", ncol=2)
fig.tight_layout()
fig.savefig(OUT / "retrieval.pdf")
plt.close(fig)

# ------------------------------------------------------------------
# 2. ablation.pdf: Content Cosine sweep & Two-Tower 7-weight sweep
# ------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.55))

# Left: Content Cosine (Pipeline NDCG@10 and Recall@100)
cc = sweep["content_cosine"]
cc_labels = [f"{int(r['lyrics_weight']*100)}/{int(r['audio_weight']*100)}" for r in cc]
cc_ndcg = [r["pipeline_val"]["ndcg10"] for r in cc]
cc_rec = [r["pipeline_val"]["recall100"] for r in cc]
xc = np.arange(len(cc_labels))
ax = axes[0]
ax.plot(xc, cc_ndcg, "o-", color=BLUE, linewidth=1.6, markersize=4.5, label="NDCG@10")
ax.set_xticks(xc, cc_labels, rotation=28, ha="right", fontsize=7.2)
ax.set_xlabel("Trọng số Lyrics / Audio (%)")
ax.set_ylabel("Pipeline NDCG@10", color=BLUE)
ax.tick_params(axis="y", labelcolor=BLUE)
ax.set_ylim(0.36, 0.432)
ax.grid(alpha=0.22)
ax.set_title("Content Cosine (không học)", fontsize=9)
ax2 = ax.twinx()
ax2.spines["top"].set_visible(False)
ax2.plot(xc, [v * 100 for v in cc_rec], "s--", color=ORANGE, linewidth=1.3, markersize=3.8, label="Recall@100")
ax2.set_ylabel("Pipeline Recall@100 (%)", color=ORANGE)
ax2.tick_params(axis="y", labelcolor=ORANGE)
ax2.set_ylim(53.0, 61.0)
ax.scatter([0], [cc_ndcg[0]], s=55, facecolors="none", edgecolors=BLUE, linewidths=1.5, zorder=5)

# Right: Two-Tower 7 weight sets
tt = sweep["two_tower"]
tt_labels = ["/".join(str(int(round(v * 100))) for v in r["feature_weights"]) for r in tt]
tt_ndcg = [r["pipeline_val"]["ndcg10"] for r in tt]
colors_tt = [TEAL if r["feature_weights"] == [0.8, 0.1, 0.1] else "#94A3B8" for r in tt]
ax = axes[1]
xt = np.arange(len(tt_labels))
bars = ax.barh(xt, tt_ndcg, color=colors_tt, height=0.62)
ax.set_yticks(xt, tt_labels, fontsize=7.3)
ax.invert_yaxis()
ax.set_xlim(0.405, 0.424)
ax.set_xlabel("Pipeline NDCG@10 (Validation 341)")
ax.set_title("Two-Tower (SongText / Audio / Lyrics)", fontsize=9)
ax.grid(axis="x", alpha=0.22)
ax.set_axisbelow(True)
for i, v in enumerate(tt_ndcg):
    ax.text(v + 0.0003, i, f"{v:.4f}", va="center", fontsize=6.9,
            fontweight="bold" if tt[i]["feature_weights"] == [0.8, 0.1, 0.1] else "normal")

fig.tight_layout(w_pad=2.0)
fig.savefig(OUT / "ablation.pdf")
plt.close(fig)

# ------------------------------------------------------------------
# 3. diversity.pdf: MMR lambda trade-off (NDCG@10 vs ILD@10)
# ------------------------------------------------------------------
mmr_rows = sweep["mmr_lambda"]
lams = [r["lambda"] for r in mmr_rows]
m_ndcg = [r["val"]["ndcg10"] for r in mmr_rows]
m_ild = [r["val"]["ild10"] for r in mmr_rows]

fig, ax = plt.subplots(figsize=(3.65, 2.38))
ax.plot(m_ild, m_ndcg, "o-", color=TEAL, linewidth=1.6, markersize=5)
offsets = {
    1.00: (0.0, 0.0018, "center"),
    0.95: (0.0018, 0.0016, "left"),
    0.90: (-0.0005, -0.0036, "center"),
    0.80: (0.0008, 0.0015, "left"),
    0.70: (0.0008, 0.0015, "left"),
    0.50: (-0.0004, 0.0018, "center"),
}
for lam, ild, nd in zip(lams, m_ild, m_ndcg):
    key = round(lam, 2)
    dx, dy, ha = offsets[key]
    is_sel = abs(lam - 0.90) < 1e-6
    label = f"λ={lam:.2f}" + (" (chọn)" if is_sel else "")
    if is_sel:
        ax.scatter([ild], [nd], s=65, color=ORANGE, zorder=6)
    ax.text(ild + dx, nd + dy, label, ha=ha, fontsize=6.7,
            fontweight="bold" if is_sel else "normal",
            color=ORANGE if is_sel else "#334155")
ax.set_xlabel("ILD@10 (Độ đa dạng Top 10)")
ax.set_ylabel("NDCG@10 (Validation 341)")
ax.set_xlim(0.3465, 0.3718)
ax.set_ylim(0.398, 0.4258)
ax.grid(alpha=0.22)
fig.tight_layout()
fig.savefig(OUT / "diversity.pdf")
plt.close(fig)

# ------------------------------------------------------------------
# 4. architecture.pdf: Clean 3-tier VieMuse 28k architecture diagram
# ------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.2, 3.05))
ax.set(xlim=(0, 11.2), ylim=(0, 4.7))
ax.axis("off")


def panel(x, y, w, h, facecolor, edgecolor, title, title_color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.18",
                                facecolor=facecolor, edgecolor=edgecolor, linewidth=1.2))
    ax.text(x + w / 2, y + h - 0.30, title, ha="center", va="center",
            color=title_color, fontsize=7.6, fontweight="bold")


def box(x, y, w, h, text, color, fs=7.1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12",
                                facecolor=color, edgecolor="none"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            color="white", fontsize=fs, fontweight="bold", linespacing=1.35)


def arrow(x1, y1, x2, y2, color="#475569"):
    ax.annotate("", (x2, y2), (x1, y1),
                arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.35, "mutation_scale": 10})


# Soft-tinted tier containers
panel(0.18, 0.28, 2.55, 4.15, "#EFF6FF", "#BFDBFE", "TẦNG 1: HỘI THOẠI", "#1E40AF")
panel(3.08, 0.28, 4.95, 4.15, "#ECFDF5", "#A7F3D0", "TẦNG 2: TRUY XUẤT & XẾP HẠNG (28.665 BÀI)", "#065F46")
panel(8.38, 0.28, 2.64, 4.15, "#FFF7ED", "#FED7AA", "TẦNG 3: PHẢN HỒI", "#9A3412")

# Tier 1 cards
box(0.36, 2.48, 2.19, 1.22, "Yêu cầu tiếng Việt\nBài mẫu, điều kiện,\nngữ cảnh phiên", BLUE, 7.1)
box(0.36, 0.72, 2.19, 1.26, "Rule-based NLU &\nDialogue State Tracking\n(Hard / Soft Constraints)", BLUE, 6.7)
arrow(1.455, 2.42, 1.455, 2.04, "#2563EB")

# Tier 2: 4 retrieval sources (left column inside panel 2)
sources = [
    ("Item-KNN (k=200)\nMemory-based CF", 3.12),
    ("Implicit ALS (64d, α=40)\nModel-based CF", 2.26),
    ("Content Cosine (50/50)\nSong Text + Summary", 1.40),
    ("Two-Tower (80/10/10)\nSong Text + Audio + Lyrics", 0.54),
]
for txt, yy in sources:
    box(3.26, yy, 2.24, 0.68, txt, TEAL, 6.75)

# RRF & MMR (right column inside panel 2)
box(5.96, 2.34, 1.88, 1.26, "RRF (k=10)\nTrọng số đều [1,1,1,1]\nTop 100 ứng viên", TEAL, 6.85)
box(5.96, 0.72, 1.88, 1.18, "MMR (λ=0,90)\nCân bằng liên quan\n& đa dạng (Song Text)", TEAL, 6.75)

for _, yy in sources:
    arrow(5.55, yy + 0.34, 5.91, 2.97, "#0F766E")
arrow(6.90, 2.28, 6.90, 1.96, "#0F766E")

# Tier 3 cards
box(8.56, 2.48, 2.28, 1.22, "Lọc Hard Constraints,\nloại bài đã xem/chặn,\nArtist Diversification", ORANGE, 6.8)
box(8.56, 0.72, 2.28, 1.26, "Danh sách gợi ý\nkèm giải thích bằng chứng\nhoặc hỏi làm rõ", ORANGE, 6.85)
arrow(9.70, 2.42, 9.70, 2.04, "#C2410C")

# Clean inter-tier arrows (left-to-right only, NO return arrow)
arrow(2.77, 1.35, 3.04, 1.35, "#334155")
arrow(8.07, 2.25, 8.34, 2.25, "#334155")

fig.tight_layout()
fig.savefig(OUT / "architecture.pdf")
plt.close(fig)

print("Generated all 4 PDF figures in", OUT)
