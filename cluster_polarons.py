#!/usr/bin/env python
"""Pick a small set of representative Ce3+ arrangements around a FIXED set of oxygen vacancies.

Input: a VASP file with species Ce (Ce4+), Ra (Ce3+ of a reference pattern), O and F (F marks the vacancy sites).
Ce3+ are indistinguishable, but a given arrangement is a specific choice of sites, so the space is C(N_Ce, 2*nvac) sets.
This script:
  1. samples the space (stratified by the number of Ce3+ in the first shell, NN, of any vacancy, uniform across strata, as TAPAS does;
     optional filter: every vacancy must be able to give its 2 electrons to Ce of its own NN+NNN shells, disjoint),
  2. describes every sample with a permutation-invariant descriptor (Ce3+ per Ce layer, Ce3+ per vacancy shell, Ce3+-vacancy and
     Ce3+-Ce3+ distance histograms, number of adjacent Ce3+, Coulomb-like proxy energy),
  3. clusters the descriptors (k-means in PCA space) and takes the sample closest to every centroid as representative, with the cluster size as weight,
  4. checks the reference pattern (Ra) against the representatives and reports how much of the variance of the Coulomb proxy the clusters explain.
Writes <out>_reps.csv, <out>_reps.xyz (extxyz, Ce3+ = tag 1, F removed, Ra -> Ce), <out>_samples.npz and <out>_clusters.png.

Usage:
  python cluster_polarons.py --poscar CONTCAR_visualizar --nsamples 100000 --k 200 --out slabX
Needs numpy, scipy, scikit-learn, ase, matplotlib.
"""
import argparse
import csv
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ase.geometry import find_mic
from ase.io import read, write
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA


def load(path):
    txt = open(path).read().split("\n")
    start = next((i for i, l in enumerate(txt) if l.strip().startswith("Ce3+")), 0)  # drop a leading 'cat ...' line if any
    open("/tmp/_cp_tmp.vasp", "w").write("\n".join(txt[start:]))
    return read("/tmp/_cp_tmp.vasp", format="vasp")


def mic(a, p, q):
    return find_mic(q - p, a.cell, [True, True, False])[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--poscar", required=True)
    ap.add_argument("--nsamples", type=int, default=100000)
    ap.add_argument("--k", type=int, default=200, help="number of representatives")
    ap.add_argument("--r_nn", type=float, default=3.0, help="first shell vacancy-Ce (A); relaxed Ce sit ~2.6 A from the ideal O site")
    ap.add_argument("--r_nnn", type=float, default=5.0)
    ap.add_argument("--no_local", action="store_true", help="do not require 2 own-shell Ce3+ per vacancy")
    ap.add_argument("--holdout", type=int, default=20000, help="fresh independent sets to test the coverage of the representatives")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="clusters")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    a = load(args.poscar)
    sym = np.array(a.get_chemical_symbols())
    ce = np.where((sym == "Ce") | (sym == "Ra"))[0]
    vac = np.where(sym == "F")[0]
    ref = np.array([i for i, c in enumerate(ce) if sym[c] == "Ra"])
    N, V, K = len(ce), len(vac), 2 * len(vac)
    assert len(ref) == K, f"{len(ref)} Ra for {V} vacancies"
    Dcv = np.array([mic(a, a.positions[v], a.positions[ce]) for v in vac])  # V x N
    Dcc = np.array([mic(a, a.positions[c], a.positions[ce]) for c in ce])  # N x N
    NN, NNN = Dcv <= args.r_nn, (Dcv > args.r_nn) & (Dcv <= args.r_nnn)
    SH = NN | NNN
    nn_any = NN.any(0)
    pool_nn, pool_nnn = np.where(nn_any)[0], np.where(~nn_any & SH.any(0))[0]
    z = a.positions[ce, 2]
    order = np.argsort(z)
    layer = np.zeros(N, int)
    L = 0
    for i in range(1, N):
        if z[order[i]] - z[order[i - 1]] > 1.5:
            L += 1
        layer[order[i]] = L
    nl = L + 1
    print(f"[sys] {N} Ce ({len(pool_nn)} first-shell of some vacancy, {len(pool_nnn)} only second shell), {V} vacancies, {K} Ce3+, {nl} Ce layers; C({N},{K}) = {math.comb(N, K):.3e}")

    # ---- 1. stratified sampling
    ks = [k for k in range(K + 1) if k <= len(pool_nn) and K - k <= len(pool_nnn)]

    def draw(nsamp, rg):
        per = int(np.ceil(nsamp / len(ks) * (1.0 if args.no_local else 1.4)))
        out = []
        for k in ks:
            a1 = np.argsort(rg.random((per, len(pool_nn))), axis=1)[:, :k]
            a2 = np.argsort(rg.random((per, len(pool_nnn))), axis=1)[:, : K - k]
            out.append(np.sort(np.concatenate([pool_nn[a1], pool_nnn[a2]], axis=1), axis=1))
        U = np.unique(np.concatenate(out), axis=0)
        if not args.no_local:
            keep = np.zeros(len(U), bool)
            for t, s_ in enumerate(U):
                rows, cols = [], []
                for i, c in enumerate(s_):
                    for v in np.where(SH[:, c])[0]:
                        rows += [i, i]
                        cols += [2 * v, 2 * v + 1]
                m = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(K, 2 * V))
                keep[t] = (maximum_bipartite_matching(m, perm_type="column") >= 0).sum() == K
            print(f"[sample] {len(U)} unique sets, {keep.sum()} admit 2 Ce3+ per vacancy from its own shells")
            U = U[keep]
        else:
            print(f"[sample] {len(U)} unique sets")
        return U[rg.permutation(len(U))[:nsamp]]

    S = draw(args.nsamples, rng)
    print(f"[sample] {len(S)} sets used out of C({N},{K}) = {math.comb(N, K):.3e} ({len(S) / math.comb(N, K):.1e} of the space), strata n first-shell Ce3+ = {ks[0]}..{ks[-1]}")

    # ---- 2. descriptor
    def describe(S):
        n = len(S)
        oh = np.zeros((n, N), np.float32)
        np.put_along_axis(oh, S, 1.0, axis=1)
        lay = np.stack([oh[:, layer == l].sum(1) for l in range(nl)], 1)                      # Ce3+ per layer
        pv = np.concatenate([oh @ NN.T.astype(np.float32), oh @ NNN.T.astype(np.float32)], 1)  # per vacancy: NN, NNN counts
        cvb = np.digitize(Dcv, [3.5, 5.0, 6.5, 8.0, 10.0, 13.0])                               # Ce3+-vacancy distance histogram
        Fcv = np.stack([(cvb == b).sum(0) for b in range(7)], 1).astype(np.float32)              # N x 7
        hv = oh @ Fcv
        ccb = np.digitize(Dcc, [3.5, 4.5, 5.5, 6.5, 7.5, 9.0, 11.0, 14.0])                    # Ce3+-Ce3+ distance histogram
        hc = np.zeros((n, 9), np.float32)
        for b in range(1, 9):
            M = ((ccb == b) & (Dcc > 0)).astype(np.float32)
            hc[:, b] = 0.5 * ((oh @ M) * oh).sum(1)
        hc = hc[:, 1:]
        invD = np.where(Dcc > 0, 1.0 / np.where(Dcc > 0, Dcc, 1), 0).astype(np.float32)
        e_ee = 0.5 * ((oh @ invD) * oh).sum(1)
        e_ev = (oh @ (1.0 / Dcv).sum(0).astype(np.float32))
        coul = e_ee - 2.0 * e_ev                                                                # Ce3+ (-1) repel, vacancy (+2) attracts
        adj = hc[:, 0]
        blocks = [lay, pv, hv, hc, np.stack([coul, adj], 1)]
        return blocks, coul

    def full(S):
        out, coul = [], None
        for i in range(0, len(S), 20000):
            b, c = describe(S[i:i + 20000])
            out.append(np.concatenate(b, 1))
            coul = c if coul is None else np.concatenate([coul, c])
        return np.concatenate(out), coul

    X, coul = full(S)
    blocks_sizes = [nl, 2 * V, 7, 8, 2]
    mu, sd = X.mean(0), X.std(0) + 1e-9
    w = np.concatenate([np.full(b, 1.0 / math.sqrt(b)) for b in blocks_sizes])                # every block weighs the same
    Z = (X - mu) / sd * w
    pca = PCA(n_components=0.97, svd_solver="full").fit(Z)
    P = pca.transform(Z)
    print(f"[descriptor] {X.shape[1]} features -> {P.shape[1]} PCA components (97 % of the variance)")

    # ---- 3. clustering
    def r2_coul(lab, k):
        tot = ((coul - coul.mean()) ** 2).sum()
        within = sum(((coul[lab == c] - coul[lab == c].mean()) ** 2).sum() for c in range(k))
        return 1 - within / tot
    for kk in sorted({max(10, args.k // 4), args.k // 2, args.k, args.k * 2}):
        km_ = KMeans(kk, n_init=2, random_state=args.seed).fit(P)
        print(f"[kmeans] k={kk:4d}: share of the variance of the Coulomb proxy explained by the clusters {r2_coul(km_.labels_, kk):.3f}")
    km = KMeans(args.k, n_init=4, random_state=args.seed).fit(P)
    lab = km.labels_
    reps, sizes = [], []
    for c in range(args.k):
        idx = np.where(lab == c)[0]
        d = ((P[idx] - km.cluster_centers_[c]) ** 2).sum(1)
        reps.append(idx[np.argmin(d)])
        sizes.append(len(idx))
    reps, sizes = np.array(reps), np.array(sizes)

    # ---- 4. reference pattern and coverage
    Xr, cr = full(np.sort(ref)[None, :])
    Pr = pca.transform((Xr - mu) / sd * w)
    dnear = lambda Q: np.sqrt(((Q[:, None, :] - P[reps][None, :, :]) ** 2).sum(2)).min(1)
    dh = dnear(P[rng.choice(len(P), min(5000, len(P)), replace=False)])
    fresh = draw(args.holdout, np.random.default_rng(args.seed + 1))
    seen = {tuple(r) for r in S}
    fresh = np.array([r for r in fresh if tuple(r) not in seen])
    Xf, _ = full(fresh)
    dfresh = dnear(pca.transform((Xf - mu) / sd * w))
    print(f"[coverage] distance to the nearest representative: sets used for the clustering median {np.median(dh):.2f}, 90th percentile {np.percentile(dh, 90):.2f}; "
          f"{len(fresh)} NEW independent sets median {np.median(dfresh):.2f}, 90th percentile {np.percentile(dfresh, 90):.2f}, max {dfresh.max():.2f}")
    dr = dnear(Pr)[0]
    kref = int(np.argmin(((Pr[0] - km.cluster_centers_) ** 2).sum(1)))
    print(f"[reference] distance of the Ra pattern to the nearest representative: {dr:.2f}; for random samples median {np.median(dh):.2f}; "
          f"(the reference is closer than {100 * (dh > dr).mean():.0f} % of the samples); "
          f"it belongs to cluster {kref} (size {sizes[kref]}, weight {100 * sizes[kref] / len(S):.2f} %), Coulomb proxy {cr[0]:.2f} against the representative's {coul[reps[kref]]:.2f}")

    # ---- outputs
    nn_cnt = nn_any[S].sum(1)
    with open(f"{args.out}_reps.csv", "w", newline="") as fh:
        w_ = csv.writer(fh)
        w_.writerow(["rep", "cluster_size", "weight_%", "n_first_shell", "n_second_shell_only", "per_layer", "coulomb_proxy", "Ce3_atom_numbers_in_input_file_1based"])
        for r, (i, sz) in enumerate(zip(reps, sizes)):
            w_.writerow([r, sz, f"{100 * sz / len(S):.3f}", nn_cnt[i], K - nn_cnt[i], ";".join(str(int((layer[S[i]] == l).sum())) for l in range(nl)),
                         f"{coul[i]:.3f}", ";".join(str(int(ce[j]) + 1) for j in S[i])])
    base = a.copy()
    sy = np.array(base.get_chemical_symbols())
    sy[sy == "Ra"] = "Ce"
    base.set_chemical_symbols(list(sy))
    base = base[[i for i in range(len(base)) if sy[i] != "F"]]
    frames = []
    ceidx = np.array([i for i in range(len(a)) if sym[i] in ("Ce", "Ra")])
    pos_in_base = {int(c): int(np.where(np.array([i for i in range(len(a)) if sym[i] != "F"]) == c)[0][0]) for c in ceidx}
    for r, i in enumerate(reps):
        f = base.copy()
        tags = np.zeros(len(f), int)
        for j in S[i]:
            tags[pos_in_base[int(ce[j])]] = 1
        f.set_tags(tags)
        f.info.update({"rep": r, "cluster_size": int(sizes[r])})
        frames.append(f)
    write(f"{args.out}_reps.xyz", frames, format="extxyz")
    np.savez_compressed(f"{args.out}_samples.npz", samples=S, labels=lab, reps=reps, ce_index=ce)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    sc = ax[0].scatter(P[:, 0], P[:, 1], c=nn_cnt, s=2, cmap="viridis", alpha=0.4)
    ax[0].scatter(P[reps, 0], P[reps, 1], s=14, c="red", label="representatives")
    ax[0].scatter(Pr[:, 0], Pr[:, 1], marker="*", s=160, c="gold", edgecolor="k", label="reference (Ra)")
    ax[0].set_xlabel("PC1"); ax[0].set_ylabel("PC2"); ax[0].legend(fontsize=7)
    fig.colorbar(sc, ax=ax[0], label="Ce3+ in first shell")
    ax[1].hist(coul, bins=60, color="#aaa", label="samples"); ax[1].hist(coul[reps], bins=60, color="red", alpha=0.7, label="representatives")
    ax[1].axvline(cr[0], color="gold"); ax[1].set_xlabel("Coulomb proxy"); ax[1].legend(fontsize=7)
    ax[2].hist(sizes, bins=30, color="#2b6cb0"); ax[2].set_xlabel("cluster size"); ax[2].set_ylabel("clusters")
    fig.tight_layout(); fig.savefig(f"{args.out}_clusters.png", dpi=150)
    print(f"[out] {args.out}_reps.csv, {args.out}_reps.xyz ({len(reps)} structures), {args.out}_samples.npz, {args.out}_clusters.png")


if __name__ == "__main__":
    main()
