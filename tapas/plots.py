"""Figures of the cluster mode."""

import numpy as np

from .common import warn


def plot_clusters(res, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        warn("matplotlib not available; skipping the plot")
        return
    P, reps, S, coul = res["P"], res["reps"], res["S"], res["coul"]
    sub = np.random.default_rng(0).choice(len(S), min(len(S), 50000), replace=False)
    nn_cnt = res["nn_any"][S[sub]].sum(1)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    sc = ax[0].scatter(P[sub, 0], P[sub, 1], c=nn_cnt, s=2, cmap="viridis", alpha=0.4)
    ax[0].scatter(P[reps, 0], P[reps, 1], s=14, c="red", label="representatives")
    ax[0].set_xlabel("PC1"); ax[0].set_ylabel("PC2"); ax[0].legend(fontsize=7)
    fig.colorbar(sc, ax=ax[0], label="reduced cations in first shell")
    bins = np.linspace(coul.min(), coul.max(), 40)      # density: 200 representatives vs 100000 samples
    ax[1].hist(coul, bins=bins, density=True, color="#aaa", label="samples")
    ax[1].hist(coul[reps], bins=bins, density=True, histtype="step", color="red", lw=1.8,
               label="representatives")
    ax[1].set_xlabel("Coulomb proxy"); ax[1].set_ylabel("density"); ax[1].legend(fontsize=7)
    ax[2].hist(res["sizes"], bins=30, color="#2b6cb0")
    ax[2].set_xlabel("cluster size"); ax[2].set_ylabel("clusters")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
