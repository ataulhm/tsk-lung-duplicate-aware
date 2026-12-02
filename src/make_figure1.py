"""Fig. 1: accuracy under naive and grouped CV (mean of three seeds), from summary_metrics.csv.
usage: python3 make_figure1.py RESULTS_MAIN_DIR OUTDIR   -> Fig1.png (300 dpi), Fig1.tif (600 dpi), Fig1.eps
"""
import os, sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

IN, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
MODELS = ["LogReg", "DT", "RF", "SVM", "MLP", "TSK-R4", "TSK-R8", "TSK-R16", "ANFIS-grid4"]
s = pd.read_csv(os.path.join(IN, "summary_metrics.csv"))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12})
fig, axes = plt.subplots(1, 2, figsize=(7, 3.5), sharey=True)
for ax, ds, tag in zip(axes, ("D1", "D2"), ("a", "b")):
    d = s[s.dataset == ds].set_index(["protocol", "model"])["acc_mean"]
    for i, m in enumerate(MODELS):
        n, g = d[("naive", m)], d[("grouped", m)]
        ax.plot([g, n], [i, i], color="#aaaaaa", lw=2, zorder=1)
        ax.scatter(n, i, s=45, color="#8a8a8a", zorder=2, label="Naive CV" if i == 0 else None)
        ax.scatter(g, i, s=45, marker="D", color="#1f5fbf", zorder=3, label="Grouped CV" if i == 0 else None)
        if ds == "D1":
            ax.text(g - 0.008, i, f"−{(n - g) * 100:.1f}", ha="right", va="center", fontsize=9, color="#444444")
    ax.set_xlim(0.81, 1.005); ax.set_xticks([0.85, 0.90, 0.95, 1.00]); ax.set_xlabel("Accuracy")
    ax.grid(axis="x", color="#e5e5e5"); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.text(-0.02 if ds == "D2" else -0.38, 1.04, tag, transform=ax.transAxes, fontsize=14, fontweight="bold")
axes[0].set_yticks(range(len(MODELS))); axes[0].set_yticklabels(MODELS); axes[0].invert_yaxis()
h, l = axes[1].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=10)
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(os.path.join(OUT, "Fig1.png"), dpi=300)
fig.savefig(os.path.join(OUT, "Fig1.tif"), dpi=600, pil_kwargs={"compression": "tiff_lzw"})
fig.savefig(os.path.join(OUT, "Fig1.eps"))
print("saved", OUT)
