"""Clustering of reduced-cation arrangements.

For a FIXED set of anion vacancies, the number of ways to place the
red_per_vac * n_vac reduced cations (polarons) among the N host cations,
C(N, K), is far too large to enumerate or to run with a MLIP/DFT. This module
reduces it to a small set of representative arrangements, each with the fraction of the
sample it stands for:

  1. sample arrangements (`sampling.ArrangementSpace`), stratified by the number
     of reduced cations in the first shell (NN) of any vacancy; optional filters:
     local neutrality and a minimum reduced/reduced distance; or enumerate all of
     them when they are few enough;
  2. describe each arrangement with a permutation-invariant descriptor
     (`descriptor.Descriptor`);
  3. K-means in PCA space; the sample closest to each centroid is the
     representative and the cluster size gives its sample fraction;
  4. check the coverage with independent hold-out samples.

Reduced cations are indistinguishable: arrangements are sets (sorted index
tuples) and the descriptor does not depend on how they are labelled. When the
pristine slab has symmetry operations that map the vacancy set onto itself,
the descriptor is also computed on the canonical (lex-min) image of each set,
so symmetry-equivalent arrangements get the same descriptor and fall in the
same cluster.

The core (`cluster_arrangements`) works on plain arrays and does not depend on
the file format; `tapas.cluster` is the front-end that reads config_info.txt
and writes the output folders.
"""

import math

import numpy as np
from scipy.spatial import cKDTree

from .common import die, warn
from .descriptor import Descriptor
from .sampling import ArrangementSpace, row_keys


def _standardise_pca(X, wt, weights):
    """Weighted standardisation, block weights and PCA keeping 97 % of the variance.
    Returns (proj function, fitted PCA, PCA coordinates of X)."""
    from sklearn.decomposition import PCA
    mu = np.average(X, axis=0, weights=wt)
    sd = np.sqrt(np.average((X - mu) ** 2, axis=0, weights=wt))
    sd[sd < 1e-9] = 1.0                   # constant features carry no information
    proj = lambda A: (A - mu) / sd * weights
    pca = PCA(n_components=0.97, svd_solver="full").fit(proj(X))
    return proj, pca, pca.transform(proj(X))


def _kmeans_representatives(P, wt, coul, k, seed, r2_diagnostic, log):
    """K-means in PCA space. Returns (k, labels, reps, sizes, r2 per k).

    The representative of a cluster is the sample closest to its centroid. As a
    diagnostic, the share of the variance of the Coulomb proxy explained by the
    clusters is logged for k/4, k/2, k and 2k (a self-consistency check, the
    proxy is a descriptor feature; it costs about 4 extra K-means fits).
    """
    from sklearn.cluster import KMeans, MiniBatchKMeans
    n = len(P)
    if n < k:
        warn(f"only {n} sets for k={k}; using k={n}")
        k = n

    def r2_coul(lab, kk):
        tot = ((coul - coul.mean()) ** 2).sum()
        within = sum(((coul[lab == c] - coul[lab == c].mean()) ** 2).sum()
                     for c in range(kk) if (lab == c).any())
        return 1 - within / tot if tot > 0 else 1.0

    big = n > 200000

    def fit_km(kk, n_init):
        if big:
            return MiniBatchKMeans(kk, n_init=n_init, batch_size=20000, random_state=seed).fit(P, sample_weight=wt)
        return KMeans(kk, n_init=n_init, random_state=seed).fit(P, sample_weight=wt)

    r2 = {}
    if big and r2_diagnostic:
        log("[kmeans] mini-batch K-means (more than 200000 sets); Coulomb-proxy diagnostic skipped")
    if r2_diagnostic and not big:
        for kk in sorted({max(2, k // 4), k // 2, k, 2 * k}):
            if kk < 2 or kk > n:
                continue
            km_ = fit_km(kk, 2)
            r2[kk] = r2_coul(km_.labels_, kk)
            log(f"[kmeans] k={kk:4d}: variance of the Coulomb proxy explained by the clusters {r2[kk]:.3f} (self-consistency, the proxy is a descriptor feature)")
    km = fit_km(k, 1 if big else 4)
    lab = km.labels_
    reps, sizes = [], []
    for c in range(k):
        idx = np.where(lab == c)[0]
        reps.append(idx[np.argmin(((P[idx] - km.cluster_centers_[c]) ** 2).sum(1))])
        sizes.append(int(round(wt[idx].sum())))
    return k, lab, np.array(reps), np.array(sizes), r2


def _funnel(N, K, total_space, pool_space, exhaustive, n_adm, n_sym, use_sym, S, wt, k,
            est_adm, se_adm, est_exact):
    """Lines of the funnel summary: size of the space after every reduction step."""
    W = 46
    fun = [f"total C({N},{K})".ljust(W) + f"{total_space:.3e}",
           "inside the NN/NNN pools and strata".ljust(W) + f"{pool_space:.3e}"]
    if exhaustive:
        fun.append("after the filters (exact)".ljust(W) + f"{n_adm}")
        if use_sym:
            fun.append(f"unique under symmetry (|Stab| = {n_sym}, exact)".ljust(W) + f"{len(S)}")
        fun.append("clustered".ljust(W) + "all of them")
    else:
        fun.append("after the filters ".ljust(W)
                   + (f"{est_adm:.0f} (exact)" if est_exact
                      else f"~{est_adm:.2e} (+-{100 * se_adm / est_adm:.0f} %, estimated)"))
        if use_sym:
            fun.append(f"unique under symmetry (>= admissible / {n_sym})".ljust(W) + f"~{est_adm / n_sym:.2e}")
        fun.append("sampled".ljust(W) + f"{len(S)} ({len(S) / est_adm:.1e} of the admissible)")
    fun.append("representatives".ljust(W) + f"{k} (mean cluster size {wt.sum() / k:.0f} "
               + ("configurations)" if exhaustive else "sampled sets)"))
    return fun


def cluster_arrangements(cat_pos, cell, vac_pos, NN, NNN, red_per_vac, *,
                         nsamples=100000, k=200, balanced=True, holdout=20000, seed=42,
                         red_shell="both", min_red_dist=0.0, layer_gap=None,
                         bin_scale=None, strata="quota", site_perms=None, exhaustive_max=1000000,
                         r2_diagnostic=True, periodic=True, layer_labels=None, dopant_pos=None,
                         log=print):
    """Sample, describe and cluster the reduced-cation arrangements.

    Parameters
    ----------
    cat_pos : (N, 3) positions of the host cations (the sites a polaron can occupy)
    vac_pos : (V, 3) positions of the vacancies
    NN, NNN : (V, N) bool, cation c is in the first / second shell of vacancy v
    red_per_vac : reduced cations per vacancy (K = red_per_vac * V)
    strata : "quota" (equal quota per stratum) or "natural" (pool all the unique
        draws and truncate at random)
    site_perms : optional (n_ops, N) int array, symmetry operations of the host
        cation sites that map the vacancy set onto itself (symmetry.stabiliser_site_perms);
        the descriptor is computed on the canonical image of every set
    exhaustive_max : if the number of admissible sets (estimated before sampling)
        is at most this, every one of them is enumerated, deduplicated under
        site_perms and clustered with exact weights instead of sampling; 0 always samples
    r2_diagnostic : log the Coulomb-proxy variance explained for k/4..2k (costs ~4 extra K-means fits)
    periodic, layer_labels : isolated particle instead of a slab (periodic=False: plain
        distances; layer_labels: depth of every host cation in place of the z layers)
    dopant_pos : optional (D, 3) positions of non-reducible dopant atoms; adds the
        distance-to-nearest-dopant block to the descriptor (see descriptor.Descriptor)

    Returns a dict with the sampled (or enumerated) sets S (indices into cat_pos), cluster
    labels, representatives, sizes, PCA coordinates and diagnostics.
    """
    rng = np.random.default_rng(seed)
    N, V = len(cat_pos), len(vac_pos)
    K = red_per_vac * V
    if K > N:
        die(f"{K} reduced cations requested but only {N} host cations")

    desc = Descriptor(cat_pos, cell, vac_pos, NN, NNN, red_per_vac, bin_scale=bin_scale,
                      layer_gap=layer_gap, site_perms=site_perms, periodic=periodic,
                      layer_labels=layer_labels, dopant_pos=dopant_pos)
    space = ArrangementSpace(desc.Dcc, NN, NNN, red_per_vac, red_shell=red_shell, balanced=balanced,
                             min_red_dist=min_red_dist, strata=strata, log=log)
    total_space = math.comb(N, K)
    log(f"[sys] {N} host cations ({len(space.pool_nn)} first-shell of some vacancy, "
        f"{len(space.pool_nnn)} only second shell), {V} vacancies, {K} reduced, {desc.nl} cation "
        f"{'layers' if layer_labels is None else 'depth classes'}; "
        f"C({N},{K}) = {total_space:.3e}")
    log(f"[sys] nearest cation-cation {desc.d_cc:.2f} A -> descriptor bins x{desc.scale:.3f}"
        + (f", layer gap {desc.gap:.2f} A" if desc.gap is not None else ""))

    # ---- 1. strata, filters and size of the admissible space
    if not space.ks:
        die("No viable NN/NNN stratum for these pools and --red-shell")
    use_sym = desc.use_sym
    n_sym = len(site_perms) if use_sym else 1
    if use_sym:
        log(f"[symmetry] {n_sym} symmetry operations map the vacancy set onto itself; the descriptor "
            "is computed on the canonical image of every set")

    pool_space, est_adm, se_adm, est_exact = space.estimate_admissible(seed)
    if est_adm <= 0:
        die("No admissible arrangement for these pools and filters")
    exhaustive = (exhaustive_max > 0 and pool_space <= 10 * exhaustive_max
                  and est_adm + 3 * se_adm <= exhaustive_max)
    log(f"[funnel] inside the NN/NNN pools and strata {pool_space:.3e}; admissible after the filters "
        + (f"{est_adm:.0f} (exact)" if est_exact else f"~{est_adm:.2e} (+-{100 * se_adm / est_adm:.0f} %)"))

    n_adm = None
    if exhaustive:
        S, wt, n_adm = space.enumerate_all(site_perms)
        S_str = None
        log(f"[mode] exhaustive: all {n_adm} admissible sets enumerated"
            + (f", {len(S)} unique under symmetry (orbit sizes are the weights)" if use_sym else ""))
    else:
        S, S_str = space.draw(nsamples, rng)
        wt = np.ones(len(S))
        why = ("--exhaustive-max 0" if exhaustive_max <= 0
               else f"~{est_adm:.2e} admissible sets exceed --exhaustive-max {exhaustive_max}")
        log(f"[mode] sampling ({why})")
    if len(S) < 3:
        die(f"Only {len(S)} admissible arrangement(s): nothing to cluster. Relax --red-shell / "
            "--min-red-dist or use --refine without --cluster to enumerate them")
    if not exhaustive:
        log(f"[sample] {len(S)} sets used out of C({N},{K}) = {total_space:.3e} "
            f"({len(S) / total_space:.1e} of the space), strata n first-shell reduced = {space.ks[0]}..{space.ks[-1]}")
        if len(S) < nsamples:
            log(f"[sample] fewer sets than requested ({nsamples}); the admissible space is nearly "
                "exhausted, consider --exhaustive-max to enumerate it")

    # ---- 2. permutation-invariant descriptor and PCA
    X, coul = desc(S)
    proj, pca, P = _standardise_pca(X, wt, desc.block_weights())
    log(f"[descriptor] {X.shape[1]} features -> {P.shape[1]} PCA components (97 % of the variance)")

    # ---- 3. clustering
    k, lab, reps, sizes, r2 = _kmeans_representatives(P, wt, coul, k, seed, r2_diagnostic, log)

    # ---- 4. coverage
    tree = cKDTree(P[reps])

    def dnear(Q):
        """Distance of every row of Q to the nearest representative (no n x k x d temporary)."""
        return tree.query(Q)[0]

    if exhaustive:
        dh = dnear(P)
        cov = dict(in_median=float(np.median(dh)), in_p90=float(np.percentile(dh, 90)),
                   in_max=float(dh.max()))
        log(f"[coverage] distance to the nearest representative over ALL {len(P)} unique "
            f"configurations: median {cov['in_median']:.2f}, 90th percentile {cov['in_p90']:.2f}, "
            f"max {cov['in_max']:.2f}")
    else:
        dh = dnear(P[rng.choice(len(P), min(5000, len(P)), replace=False)])
        cov = dict(in_median=float(np.median(dh)), in_p90=float(np.percentile(dh, 90)))
    if holdout > 0 and not exhaustive:
        fresh, _ = space.draw(holdout, np.random.default_rng(seed + 1), verbose=False)
        fresh = fresh[~np.isin(row_keys(fresh, N), row_keys(S, N))]
        if len(fresh):
            Xf, _ = desc(fresh)
            dfresh = dnear(pca.transform(proj(Xf)))
            cov.update(n_new=len(fresh), new_median=float(np.median(dfresh)),
                       new_p90=float(np.percentile(dfresh, 90)), new_max=float(dfresh.max()))
            log(f"[coverage] distance to the nearest representative: sets used for the clustering "
                f"median {cov['in_median']:.2f}, 90th percentile {cov['in_p90']:.2f}; "
                f"{len(fresh)} NEW independent sets median {cov['new_median']:.2f}, "
                f"90th percentile {cov['new_p90']:.2f}, max {cov['new_max']:.2f}")
        else:
            log("[coverage] no new independent sets were found (the admissible space is exhausted "
                "by the sample); the exhaustive --refine mode is feasible")

    fun = _funnel(N, K, total_space, pool_space, exhaustive, n_adm, n_sym, use_sym, S, wt, k,
                  est_adm, se_adm, est_exact)
    for line in fun:
        log("[funnel] " + line)

    return dict(S=S, S_strata=S_str, wt=wt, total_weight=float(wt.sum()), exhaustive=exhaustive,
                funnel=fun, labels=lab, reps=reps, sizes=sizes, P=P, coul=coul,
                nn_any=space.nn_any, layer=desc.layer, nl=desc.nl, K=K, ks=space.ks, coverage=cov, r2=r2,
                total_space=total_space)
