"""Sampling and enumeration of reduced-cation arrangements.

Primitives shared by the general mode (stratum rules) and the cluster mode
(stratified sampling, local-neutrality filter, exhaustive enumeration).
Arrangements are sets of host-cation sites, stored as sorted integer rows
(index into the list of host cations).
"""

import itertools
import math

import numpy as np

from .symmetry import canonical_sets


def strata_for(n_nn_pool, n_nnn_pool, K, n_vac, red_shell):
    """Allowed numbers k of reduced cations taken from the NN pool (same rules
    as the general mode)."""
    ks = []
    for k in range(K + 1):
        n2 = K - k
        if k > n_nn_pool or n2 > n_nnn_pool:
            continue
        if red_shell == "nn" and n2 > 0:
            continue
        if red_shell in ("nnn", "nnn_strict") and k > 0:
            continue
        if red_shell == "nnn_pref" and k > n_vac:
            continue
        ks.append(k)
    return ks


def waterfill(avail, n):
    """Equal quota per stratum; strata with fewer sets than the quota give all
    of them and the remainder is shared by the others."""
    take = np.zeros(len(avail), int)
    rem = n
    for pos, i in enumerate(np.argsort(avail)):
        share = rem // (len(avail) - pos)
        take[i] = min(avail[i], share)
        rem -= take[i]
    return take


def _admits_local_matching(S, SH, r):
    """Reference implementation: one bipartite matching per set."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_bipartite_matching
    K = S.shape[1]
    keep = np.zeros(len(S), bool)
    for t, s in enumerate(S):
        M = np.repeat(SH[:, s].T, r, axis=1).astype(np.int8)       # K x (r * n_vac)
        keep[t] = (maximum_bipartite_matching(csr_matrix(M), perm_type="column") >= 0).sum() == K
    return keep


def admits_local(S, SH, r):
    """True for the sets whose K reduced cations can be assigned to the r slots
    of each vacancy using only cations of that vacancy's own NN+NNN shell.

    With K = r * n_vac the assignment is a perfect matching, which exists iff
    (Hall) for every subset W of vacancies the number of cations whose shell
    vacancies all lie inside W is at most r * |W|. That is checked for all W at
    once with a subset-sum over the 2^n_vac masks, vectorised over the sets;
    for many vacancies (or K != r * n_vac) the per-set matching is used.
    """
    V = SH.shape[0]
    K = S.shape[1]
    if V > 10 or K != r * V or len(S) == 0:
        return _admits_local_matching(S, SH, r)
    nm = 1 << V
    cmask = (SH.T.astype(np.int64) * (1 << np.arange(V, dtype=np.int64))).sum(1)   # N: shell vacancies of each cation
    pop = np.array([bin(i).count("1") for i in range(nm)])
    limit = r * pop
    keep = np.empty(len(S), bool)
    step = max(1, 4_000_000 // nm)
    for i0 in range(0, len(S), step):
        blk = S[i0:i0 + step]
        n = len(blk)
        idx = (np.arange(n)[:, None] * nm + cmask[blk]).ravel()
        cnt = np.bincount(idx, minlength=n * nm).reshape(n, nm)
        for b in range(V):                                  # subset-sum (zeta) transform
            c = cnt.reshape(n, -1, 2, 1 << b)
            c[:, :, 1, :] += c[:, :, 0, :]
        keep[i0:i0 + n] = (cnt <= limit[None, :]).all(1)
    return keep


def row_keys(S, N):
    """One hashable key per sorted set (bitmask when N <= 63), to compare sets
    with np.isin instead of Python tuples."""
    S = np.asarray(S)
    if len(S) == 0:
        return np.empty(0, np.uint64 if N <= 63 else "S1")
    if N <= 63:
        return np.bitwise_or.reduce(np.left_shift(np.uint64(1), S.astype(np.uint64)), axis=1)
    return np.array([r.astype(np.int32).tobytes() for r in S])


def draw_stratum(rg, pool_nn, pool_nnn, kk, per, K):
    """`per` random sorted sets with kk cations from pool_nn and K - kk from pool_nnn."""
    a1 = np.argsort(rg.random((per, len(pool_nn))), axis=1)[:, :kk]
    a2 = np.argsort(rg.random((per, len(pool_nnn))), axis=1)[:, :K - kk]
    return np.sort(np.concatenate([pool_nn[a1], pool_nnn[a2]], axis=1), axis=1)


def enum_stratum(pool_nn, pool_nnn, kk, K, chunk=200000):
    """Yield, in blocks, every sorted set with kk cations from pool_nn and K - kk from pool_nnn."""
    def combos(pool, r):
        if r == 0:
            return np.empty((1, 0), np.int32)
        n = math.comb(len(pool), r)
        flat = np.fromiter(itertools.chain.from_iterable(itertools.combinations(pool.tolist(), r)),
                           dtype=np.int32, count=n * r)
        return flat.reshape(n, r)
    A, B = combos(pool_nn, kk), combos(pool_nnn, K - kk)
    step = max(1, chunk // max(len(B), 1))
    for i in range(0, len(A), step):
        a = A[i:i + step]
        blk = np.concatenate([np.repeat(a, len(B), axis=0), np.tile(B, (len(a), 1))], axis=1)
        yield np.sort(blk, axis=1)


class ArrangementSpace:
    """The admissible arrangements of K reduced cations among N host cations.

    Parameters
    ----------
    Dcc : (N, N) cation-cation distances (minimum image in x and y)
    NN, NNN : (V, N) bool, cation c is in the first / second shell of vacancy v
    red_per_vac : reduced cations per vacancy (K = red_per_vac * V)
    red_shell : "both", "nn", "nnn", "nnn_pref" or "nnn_strict" (as in the general mode)
    balanced : apply the local-neutrality filter (every vacancy gives its
        electrons to cations of its own NN+NNN shells, without sharing)
    min_red_dist : minimum reduced/reduced distance (A); 0 disables
    strata : "quota" (equal quota per stratum) or "natural" (pool all the
        unique draws and truncate at random)
    """

    def __init__(self, Dcc, NN, NNN, red_per_vac, red_shell="both", balanced=True,
                 min_red_dist=0.0, strata="quota", log=print):
        self.Dcc, self.NN, self.NNN = Dcc, NN, NNN
        self.SH = NN | NNN
        self.N, self.V = NN.shape[1], NN.shape[0]
        self.red_per_vac = red_per_vac
        self.K = red_per_vac * self.V
        self.balanced, self.min_red_dist = balanced, min_red_dist
        self.strata, self.log = strata, log
        self.nn_any = NN.any(0)
        self.pool_nn = np.where(self.nn_any)[0]
        self.pool_nnn = np.where(~self.nn_any & self.SH.any(0))[0]
        self.ks = strata_for(len(self.pool_nn), len(self.pool_nnn), self.K, self.V, red_shell)

    def filt(self, U):
        """Apply the distance and local-neutrality filters to the sets U.
        Returns (U filtered, n before, n after the distance filter)."""
        n0 = len(U)
        K = self.K
        if self.min_red_dist > 0 and len(U):
            ok = np.empty(len(U), bool)
            for i in range(0, len(U), 5000):
                B = U[i:i + 5000]
                Dm = self.Dcc[B[:, :, None], B[:, None, :]]
                Dm[:, np.arange(K), np.arange(K)] = np.inf
                ok[i:i + 5000] = Dm.min(axis=(1, 2)) >= self.min_red_dist
            U = U[ok]
        n1 = len(U)
        if self.balanced and len(U):
            U = U[admits_local(U, self.SH, self.red_per_vac)]
        return U, n0, n1

    def estimate_admissible(self, seed):
        """Sets inside the pools and strata, and how many pass the filters (exact for
        small strata, Monte Carlo acceptance rate for the rest).
        Returns (pool_space, estimate, standard error, exact?)."""
        pool_nn, pool_nnn, K = self.pool_nn, self.pool_nnn, self.K
        raw = {kk: math.comb(len(pool_nn), kk) * math.comb(len(pool_nnn), K - kk) for kk in self.ks}
        est, var, exact = 0.0, 0.0, True
        rgf = np.random.default_rng(seed + 7)
        for kk in self.ks:
            if raw[kk] <= 5000:
                est += sum(len(self.filt(blk)[0]) for blk in enum_stratum(pool_nn, pool_nnn, kk, K))
            else:
                exact = False
                m = 2000
                a = len(self.filt(draw_stratum(rgf, pool_nn, pool_nnn, kk, m, K))[0]) / m
                est += raw[kk] * a
                var += raw[kk] ** 2 * a * (1 - a) / m
        return sum(raw.values()), est, math.sqrt(var), exact

    def draw(self, nsamp, rg, verbose=True):
        """Random admissible sets, stratified by the number of first-shell cations.
        Returns (sets, stratum of each set or None for strata="natural")."""
        pool_nn, pool_nnn, K, ks = self.pool_nn, self.pool_nnn, self.K, self.ks
        N, log, filt = self.N, self.log, self.filt
        base = (1.4 if self.balanced else 1.0) * (1.5 if self.min_red_dist > 0 else 1.0)

        def one(kk, per):
            return draw_stratum(rg, pool_nn, pool_nnn, kk, per, K)

        if self.strata == "natural":
            per = int(np.ceil(nsamp / len(ks) * base))
            U, n0, n1 = filt(np.unique(np.concatenate([one(kk, per) for kk in ks]), axis=0))
            if verbose:
                log(f"[sample] {n0} unique sets" + (f", {n1} after the distance filter" if self.min_red_dist > 0 else "")
                    + (f", {len(U)} admit {self.red_per_vac} reduced cations per vacancy from its own shells" if self.balanced else ""))
            return U[rg.permutation(len(U))[:nsamp]], None

        # quota: draw per stratum, keep drawing (doubling) until every stratum can
        # fill its quota or the yield saturates
        seen = [np.empty((0, K), int) for _ in ks]
        kept = [np.empty((0, K), int) for _ in ks]
        per = int(np.ceil(nsamp / len(ks) * base * 1.5))
        saturated = [False] * len(ks)
        for attempt in range(6):
            added = 0
            for i, kk in enumerate(ks):
                if saturated[i]:
                    continue
                u = np.unique(one(kk, per), axis=0)
                if len(seen[i]):
                    u = u[~np.isin(row_keys(u, N), row_keys(seen[i], N))]
                if len(u):
                    seen[i] = np.concatenate([seen[i], u])
                    f = filt(u)[0]
                    if attempt > 0 and len(f) < 0.05 * max(len(kept[i]), 1):
                        saturated[i] = True       # this stratum has (almost) no new sets left
                    kept[i] = np.concatenate([kept[i], f])
                    added += len(f)
                elif attempt > 0:
                    saturated[i] = True
            avail = np.array([len(x) for x in kept])
            take = waterfill(avail, nsamp)
            if take.sum() >= nsamp or all(saturated) or added < 0.05 * max(avail.sum(), 1):
                break
            per *= 2
        out = np.concatenate([x[rg.permutation(len(x))[:t]] for x, t in zip(kept, take)])
        lab = np.concatenate([np.full(t, kk) for kk, t in zip(ks, take)])
        if verbose:
            log(f"[sample] admissible sets found per stratum (n first-shell: sets) "
                f"{dict(zip(ks, avail.tolist()))}")
        p = rg.permutation(len(out))
        return out[p], lab[p]

    def enumerate_all(self, site_perms=None):
        """Every admissible set (blocks of the strata are filtered one by one).
        With `site_perms` the sets are replaced by their canonical image and
        deduplicated, and the orbit sizes returned as weights.
        Returns (sets, weights, number of admissible sets before dedup)."""
        parts, n_adm = [], 0
        for kk in self.ks:
            for blk in enum_stratum(self.pool_nn, self.pool_nnn, kk, self.K):
                f = self.filt(blk)[0]
                if len(f):
                    parts.append(f.astype(np.int32))
                    n_adm += len(f)
        Sx = np.concatenate(parts) if parts else np.empty((0, self.K), np.int32)
        if site_perms is not None and len(site_perms) > 1 and len(Sx):
            Sx = canonical_sets(Sx, site_perms)
            Sx, cnt = np.unique(Sx, axis=0, return_counts=True)
        else:
            cnt = np.ones(len(Sx), int)
        return Sx, cnt.astype(float), n_adm
