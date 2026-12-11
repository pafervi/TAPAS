"""Representative vacancy sets (general mode, `--cluster-vac M`).

Enumerating every vacancy set is only possible for a few vacancies. Here the sets
that pass the filters (--min-vac-dist, --min/--max-bonds-lost) are drawn at random with a
sequential importance sampler, merged under the symmetry group, described by a
permutation- and symmetry-invariant descriptor, clustered with K-means, and the
set nearest to each centroid is kept as the representative of its cluster, with
the estimated number of sets the cluster stands for.

The sampler picks the vacancies one by one among the sites still allowed; a set
drawn this way has probability proportional to 1 / prod(number of allowed sites at
each step), so every draw carries the weight prod(allowed) / n! / nsamples, and the
sum of the weights of any group of sets estimates how many sets (before symmetry
reduction) the group holds.
"""

import importlib.util
import math

import numpy as np

from .common import die
from .symmetry import canonical_sets

# vacancy-vacancy distance bins (A), scaled by (nearest anion-anion distance / REF_DOO)
REF_DOO = 2.7
VV_EDGES = np.array([3.5, 4.5, 5.5, 6.5, 8.0, 10.0, 13.0])


def sample_vacancy_sets(Dm, nn_mat, n, min_vac_dist, max_bonds_lost, nsamples, rng,
                        min_bonds_lost=None):
    """Draw random admissible vacancy sets.

    Dm : (A, A) distances between the eligible anion sites
    nn_mat : (A, N) bool, host cation c is in the first shell of site a
    Returns (rows, weights): rows (m, n) sorted indices into the eligible sites
    (with repeats), weights (m,) = estimated number of sets each draw stands for
    (the weights of all draws add up to the estimate of the number of admissible sets).

    `min_bonds_lost` is a property of the whole set (some cation must be in the first
    shell of >= that many vacancies), so it cannot be enforced while choosing the
    vacancies one by one: finished draws that fail it get weight 0 (rejection).
    """
    A, N = nn_mat.shape
    close = (Dm < min_vac_dist) if min_vac_dist > 0 else np.zeros((A, A), bool)
    nn_i = nn_mat.astype(np.int16)
    rows = np.empty((nsamples, n), int)
    wts = np.zeros(nsamples)
    m = 0
    norm = math.factorial(n) * nsamples
    for _ in range(nsamples):
        blocked = np.zeros(A, bool)
        lost = np.zeros(N, np.int16)
        chosen, wt = [], 1.0
        for _k in range(n):
            avail = ~blocked
            if max_bonds_lost is not None:
                avail &= ~(((lost[None, :] + nn_i) > max_bonds_lost) & nn_mat).any(axis=1)
            idx = np.flatnonzero(avail)
            if len(idx) == 0:
                wt = 0.0
                break
            wt *= len(idx)
            v = int(idx[rng.integers(len(idx))])
            chosen.append(v)
            blocked |= close[v]
            blocked[v] = True
            lost += nn_i[v]
        if wt > 0.0 and min_bonds_lost is not None and lost.max() < min_bonds_lost:
            wt = 0.0
        if wt > 0.0:
            rows[m] = sorted(chosen)
            wts[m] = wt / norm
            m += 1
    return rows[:m], wts[:m]


def vacancy_descriptor(R, Dm, nn_mat, shell_mat, tag_id, n_tags, pos, doo):
    """Features of vacancy sets, invariant to the order of the vacancies and to the
    symmetry of the host. Blocks of equal weight: number of vacancies in each anion
    class (tag); histogram of vacancy-vacancy distances; histogram of the number of
    first-shell host cations of each vacancy (its coordination); number of vacancy
    pairs sharing a host cation and number of host cations in the first and in the
    first+second shells of the set; radius of gyration of the set.

    R : (m, n) rows (indices into the eligible sites) of the sets
    shell_mat : (A, N) bool, host cation in the first or second shell of the site
    tag_id : (A,) integer class of every eligible site; pos : (A, 3) positions
    """
    m, n = R.shape
    scale = doo / REF_DOO
    edges = VV_EDGES * scale
    iu = np.triu_indices(n, 1)
    tags = np.stack([(tag_id[R] == t).sum(1) for t in range(n_tags)], 1)
    dv = Dm[R[:, :, None], R[:, None, :]][:, iu[0], iu[1]]                # (m, n(n-1)/2)
    b = np.digitize(dv, edges)
    vv = np.stack([(b == k).sum(1) for k in range(len(edges) + 1)], 1)
    cn = nn_mat.sum(1)
    cvals = np.unique(cn)
    cnh = np.stack([(cn[R] == c).sum(1) for c in cvals], 1)
    ov = ((nn_mat.astype(np.int16) @ nn_mat.T.astype(np.int16)) > 0)
    share = ov[R[:, :, None], R[:, None, :]][:, iu[0], iu[1]].sum(1)
    n1 = np.empty(m)
    n12 = np.empty(m)
    for i0 in range(0, m, 5000):
        blk = R[i0:i0 + 5000]
        n1[i0:i0 + 5000] = nn_mat[blk].any(1).sum(1)
        n12[i0:i0 + 5000] = shell_mat[blk].any(1).sum(1)
    P = pos[R]
    rg = np.sqrt(((P - P.mean(1, keepdims=True)) ** 2).sum(2).mean(1))
    blocks = [tags, vv, cnh, np.stack([share, n1, n12], 1), rg[:, None]]
    out = []
    for B in blocks:
        B = B.astype(float)
        sd = B.std(0)
        B = (B - B.mean(0)) / np.where(sd > 1e-9, sd, 1.0)
        out.append(B / math.sqrt(B.shape[1]))
    return np.concatenate(out, 1)


def cluster_vacancy_sets(allowed, Dm, nn_mat, shell_mat, tag_id, n_tags, pos, doo, n, k,
                         min_vac_dist, max_bonds_lost, nsamples, perms, seed, log=print,
                         min_bonds_lost=None):
    """Pick `k` representative vacancy sets (see the module docstring).

    allowed : atom index of every eligible anion site (row order of Dm, nn_mat, ...)
    perms : symmetry permutations of the whole structure (or None); sampled sets are
        replaced by their canonical image and merged
    Returns a dict: reps (k', n) atom indices; sizes (k',) estimated number of sets
    (symmetry-unique) each representative stands for; total (estimated number of
    admissible symmetry-unique sets); n_unique (distinct sampled sets).
    """
    if importlib.util.find_spec("sklearn") is None:
        die("--cluster-vac needs scikit-learn (pip install scikit-learn)")
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA

    rng = np.random.default_rng(seed)
    allowed = np.asarray(allowed)
    rows, wts = sample_vacancy_sets(Dm, nn_mat, n, min_vac_dist, max_bonds_lost, nsamples, rng,
                                    min_bonds_lost)
    if len(rows) == 0:
        die("No admissible vacancy set found by the sampler: check --min-vac-dist / "
            "--min-bonds-lost / --max-bonds-lost")
    ng = len(perms) if perms is not None else 1
    atoms_sets = allowed[rows]
    if perms is not None and ng > 1:
        atoms_sets = canonical_sets(atoms_sets, np.asarray(perms))
    uniq, inv = np.unique(atoms_sets, axis=0, return_inverse=True)
    w = np.bincount(inv.ravel(), weights=wts, minlength=len(uniq))     # sets, before symmetry
    if perms is not None and ng > 1:
        # every set of an orbit is drawn with the same chance, so the weight collected by
        # a canonical set is its orbit size (|G| / |stabiliser|) times that of one set
        P = np.asarray(perms)
        stab = np.zeros(len(uniq), int)
        for g in range(ng):
            stab += (np.sort(P[g][uniq], axis=1) == uniq).all(1)
        w = w * stab / ng
    row_of = {int(a): i for i, a in enumerate(allowed)}
    R = np.vectorize(row_of.get)(uniq)
    total = float(w.sum())
    log(f"[vacancy sets] {len(rows)} admissible draws -> {len(uniq)} distinct sets under the "
        f"{ng} symmetry operations; estimated {total:.3e} symmetry-unique sets pass the filters")
    if len(uniq) <= k:
        log(f"[vacancy sets] only {len(uniq)} distinct sets sampled (<= {k}): all kept")
        return dict(reps=uniq, sizes=w, total=total, n_unique=len(uniq))
    X = vacancy_descriptor(R, Dm, nn_mat, shell_mat, tag_id, n_tags, pos, doo)
    Z = PCA(n_components=0.95, svd_solver="full").fit_transform(X)
    km = KMeans(n_clusters=k, n_init=3, random_state=seed).fit(Z, sample_weight=w)
    reps, sizes = [], []
    for c in range(k):
        mem = np.flatnonzero(km.labels_ == c)
        if len(mem) == 0:
            continue
        d = ((Z[mem] - km.cluster_centers_[c]) ** 2).sum(1)
        reps.append(uniq[mem[int(d.argmin())]])
        sizes.append(w[mem].sum())
    log(f"[vacancy sets] {Z.shape[1]} PCA components, {len(reps)} clusters; representative = "
        "the sampled set nearest to each centroid")
    return dict(reps=np.array(reps), sizes=np.array(sizes), total=total, n_unique=len(uniq))
