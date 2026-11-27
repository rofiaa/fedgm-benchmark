"""Figure for docs/prognostic_privacy.md (phase 1 DP levels): accuracy of the control-outcome
model among the treated (median R² over datasets) against ε, per model, labelled with the
number of features p (the release per fold is about p²/2 numbers).

Reads results/checks/prognostic_screen/rows (no new run). Noise: analytic Gaussian on the
per-fold sums with the conservative sensitivity of prognostic_private.sums_ridge (it counts
all p² entries of F'F; only the upper triangle is released, so σ is ≈ √2 too large).

    python -m experiments.privacy.plot_dp_utility   # -> results/privacy/dp_utility.png (+ .pdf)
"""

import glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODELS = {"tcal": ("Treated-model calibration", "#2a78d6", "o"),
          "main": ("Main effects", "#eb6834", "s"),
          "binned_t": ("Binned score (used now)", "#1baf7a", "D"),
          "quad_ridge": ("Quadratic ridge", "#eda100", "^")}
LEVELS = ["1.0", "3.0", "10.0", "L1"]
XLAB = ["ε = 1", "ε = 3", "ε = 10", "no noise"]
FLOOR = -1.0
TITLES = {"acic": "ACIC 2016, 770 datasets", "ihdp": "IHDP, 100 datasets"}


def load():
    fs = []
    for fam in TITLES:
        fs += glob.glob(f"results/checks/prognostic_screen/rows/{fam}/*.csv")
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    d = d[d.candidate.isin(list(MODELS))]
    d["level"] = d.level.astype(str)
    return d[d.level.isin(LEVELS)]


def main():
    d = load()
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9,
                         "axes.edgecolor": "#8a8984", "xtick.color": "#52514e",
                         "ytick.color": "#52514e"})
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0), sharey=True)
    x = np.arange(len(LEVELS))
    ps = d.groupby(["candidate", "family"]).p.median().astype(int)
    for ax, fam in zip(axes, TITLES):
        g = d[d.family == fam]
        ax.axhline(0, color="#8a8984", lw=1, zorder=1)
        ax.axhspan(FLOOR - 0.15, FLOOR + 0.02, color="#efeee9", zorder=0)
        for c, (lab, col, mk) in MODELS.items():
            r = g[g.candidate == c]
            med = r.groupby("level").r2_t.median().reindex(LEVELS).to_numpy()
            y = np.maximum(med, FLOOR)
            ax.plot(x, y, color=col, lw=2, marker=mk, ms=6, mec="#fcfcfb", mew=1.5,
                    label=f"{lab} (p = {ps[c, 'acic']} ACIC, {ps[c, 'ihdp']} IHDP)",
                    zorder=3)
        ax.set_xticks(x, XLAB)
        ax.set_xlim(-0.3, len(LEVELS) - 0.7)
        ax.set_yticks([-1, -0.5, 0, 0.5, 1], ["≤ −1", "−0.5", "0", "0.5", "1"])
        ax.set_ylim(FLOOR - 0.15, 1.0)
        ax.set_title(TITLES[fam], loc="left", fontsize=10)
        ax.set_xlabel("Privacy level (smaller ε = more noise, stronger guarantee)")
        ax.grid(True, axis="y", color="#e6e5e0", lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("Median R² among the treated\n(0 = no better than the average)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Prognostic score under DP noise: models with more features collapse "
                 "first (p = number of features)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0.11, 1, 0.97))
    for ext in ("png", "pdf"):
        fig.savefig(f"results/privacy/dp_utility.{ext}", dpi=200, bbox_inches="tight",
                    facecolor="#fcfcfb")


if __name__ == "__main__":
    main()
