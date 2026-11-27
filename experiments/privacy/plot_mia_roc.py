"""Figure for E5 (docs/prognostic_privacy.md): membership-attack ROC curves on log axes,
full sums vs coefficients only, with the DP limits TPR = e^eps * FPR for eps = 1, 3.

Recomputes the attacks' per-target scores on E5's datasets and splits (same seeds as
experiments/privacy/e5_bt_membership.py), averages TPR over datasets at each FPR
(vertical averaging), and plots each family down to FPR = 1 / (non-members per dataset).

    python -m experiments.privacy.plot_mia_roc
    # -> results/privacy/e5_roc.csv, results/privacy/e5_roc.png (+ .pdf)
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.privacy.e5_bt_membership import attack_coefs, attack_tables, setup

FPR = np.logspace(-3, 0, 61)
ATTACKS = {"A": "Full sums (released now)",
           "B1": "Coefficients only: loss attack",
           "B2n": "Coefficients only: fold-gap attack"}
COLORS = {"A": "#2a78d6", "B1": "#eb6834", "B2n": "#1baf7a"}   # categorical slots 1-3
STYLES = {"A": "-", "B1": "--", "B2n": ":"}
TITLES = {"acic": "ACIC 2016", "ihdp": "IHDP", "ist": "IST single-arm"}


def scores(df, split_seed, data_seed):
    """As e5_bt_membership.one, but returns the scores (members first)."""
    X = df[[c for c in df if c[0] == "X" and c[1:].isdigit()]].to_numpy(float)
    Y, W, H = df.Y.to_numpy(float), df.W.to_numpy(), df.H.to_numpy()
    rng = np.random.default_rng(split_seed)
    ctrl = np.flatnonzero(W == 0)
    inside = rng.permutation(ctrl)[: len(ctrl) // 2]
    mem = W == 1
    mem[inside] = True
    F, C, fold, ctrl_m, y = setup(X, Y, W, H, mem, data_seed)
    members, nonmem = np.flatnonzero(ctrl_m), np.flatnonzero((W == 0) & ~mem)
    targets = np.r_[members, nonmem]
    sA = attack_tables(C, fold, ctrl_m, targets)
    b1, b2, _, _ = attack_coefs(F, y, fold, ctrl_m, targets)
    return len(members), {"A": sA, "B1": b1, "B2n": -b2}


def roc_at(s_mem, s_non, fpr):
    """TPR at each FPR: threshold = the (1 - fpr) quantile of the non-members' scores,
    'member' iff score > threshold (ties count as non-member: conservative for TPR)."""
    t = np.quantile(s_non, 1 - fpr, method="higher")
    return np.array([(s_mem > ti).mean() for ti in t])


def main():
    from experiments.configs import feddsm_acic_att, fedgm_ps_prog, ihdp_att
    jobs = [("ist", s, r) for s in fedgm_ps_prog.SCENARIOS[:1] for r in (350, 351, 352)]
    jobs += [("ihdp", s, r) for s in ihdp_att.SCENARIOS for r in (0, 1, 2)]
    jobs += [("acic", s, 30) for s in feddsm_acic_att.SCENARIOS[::8]]
    rows = []
    for fam, s, rep in jobs:
        k, sc = scores(s.generate(rep), split_seed=rep, data_seed=rep)
        for a, v in sc.items():
            v = np.where(np.isneginf(v), -1e12, v)
            n_non = len(v) - k
            tpr = roc_at(v[:k], v[k:], FPR)
            rows += [dict(family=fam, scenario=s.name, rep=rep, attack=a, fpr=f, tpr=t,
                          n_nonmembers=n_non) for f, t in zip(FPR, tpr)]
        print(fam, s.name, rep, flush=True)
    d = pd.DataFrame(rows)
    os.makedirs("results/privacy", exist_ok=True)
    d.to_csv("results/privacy/e5_roc.csv", index=False)
    plot(d)


def plot(d):
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9,
                         "axes.edgecolor": "#8a8984", "axes.labelcolor": "#0b0b0b",
                         "xtick.color": "#52514e", "ytick.color": "#52514e"})
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.8), sharey=True)
    for ax, fam in zip(axes, ("acic", "ihdp", "ist")):
        g = d[d.family == fam]
        fmin = 1 / g.n_nonmembers.min()
        x = np.logspace(np.log10(fmin), 0, 50)
        ax.plot(x, x, color="#8a8984", lw=1, zorder=1)
        ax.text(0.35, 0.16, "chance", color="#52514e", fontsize=8, rotation=38)
        for eps in (1, 3):
            ax.plot(x, np.minimum(np.exp(eps) * x, 1), color="#b4b3ad", lw=1,
                    ls=(0, (4, 3)), zorder=1,
                    label="DP limit (no ε-DP release can beat it)" if eps == 1 else None)
            if fam == "acic":              # labelled once, where no curve runs
                xl = {1: 0.035, 3: 0.0035}[eps]
                ax.text(xl, np.exp(eps) * xl * 1.35, f"ε = {eps}", color="#52514e",
                        fontsize=8, rotation=38)
        m = g[g.fpr >= fmin].groupby(["attack", "fpr"]).tpr.mean().reset_index()
        for a, lab in ATTACKS.items():
            r = m[m.attack == a]
            ax.plot(r.fpr, np.maximum(r.tpr, 1e-3), color=COLORS[a], ls=STYLES[a], lw=2,
                    label=lab, zorder=3)
        n = g[["scenario", "rep"]].drop_duplicates().shape[0]
        ax.set_title(f"{TITLES[fam]}, {n} datasets", fontsize=10, loc="left",
                     color="#0b0b0b")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(1e-3, 1); ax.set_ylim(1e-3, 1.05)
        ax.set_xlabel("False-positive rate (non-members flagged)")
        ax.grid(True, which="major", color="#e6e5e0", lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("True-positive rate (members caught)")
    axes[0].axvline(0.01, color="#e6e5e0", lw=0.6)
    h, l = axes[0].get_legend_handles_labels()
    order = [l.index(v) for v in list(ATTACKS.values()) + [l[0]]]   # attacks first, DP last
    h, l = [h[i] for i in order], [l[i] for i in order]
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Membership attack on the prognostic-score release (higher = more patients "
                 "identified as in the data)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0.11, 1, 0.97))
    for ext in ("png", "pdf"):
        fig.savefig(f"results/privacy/e5_roc.{ext}", dpi=200, bbox_inches="tight",
                    facecolor="#fcfcfb")


if __name__ == "__main__":
    import sys
    if "--plot-only" in sys.argv:          # redraw from results/privacy/e5_roc.csv
        plot(pd.read_csv("results/privacy/e5_roc.csv"))
    else:
        main()
