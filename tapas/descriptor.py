"""Permutation-invariant descriptor of a reduced-cation arrangement.

Five blocks of equal importance: reduced cations per cation layer; NN and NNN
counts per vacancy; histogram of reduced-vacancy distances; histogram of
reduced-reduced distances; a Coulomb-like proxy and the number of adjacent
reduced cations. With dopants (--dopant) a sixth block is added: histogram of the
distance from each reduced cation to its nearest dopant. Distances use the minimum
image in x and y only.
"""

import math

import numpy as np

from .geometry import xy_distances
from .symmetry import canonical_sets

# Bin edges (A) tuned for the nearest cation-cation distance of CeO2 (3.8 A);
# they are rescaled by d_cc / REF_DCC for other hosts.
REF_DCC = 3.8
CV_EDGES = np.array([3.5, 5.0, 6.5, 8.0, 10.0, 13.0])            # reduced-vacancy
CC_EDGES = np.array([3.5, 4.5, 5.5, 6.5, 7.5, 9.0, 11.0, 14.0])  # reduced-reduced


class Descriptor:
    """Geometry-dependent tables and the descriptor of arbitrary sets.

    Parameters
    ----------
    cat_pos : (N, 3) positions of the host cations; vac_pos : (V, 3) vacancies
    NN, NNN : (V, N) bool shells; red_per_vac : reduced cations per vacancy
    bin_scale, layer_gap : overrides of the distance-bin scale and of the z gap
        that starts a new cation layer (default from the nearest cation-cation distance)
    periodic : True for a slab (minimum image in x and y); False for an isolated
        particle (plain distances)
    layer_labels : optional integer label per host cation that replaces the z
        layers (e.g. the depth below the surface of a particle, see
        geometry.cation_depth_labels)
    site_perms : optional symmetry operations of the cation sites that map the
        vacancy set onto itself; the descriptor is computed on the canonical
        image of every set, so symmetry-equivalent sets share one descriptor
    dopant_pos : optional (D, 3) positions of non-reducible dopant atoms. Adds a block
        with the number of reduced cations in each bin of the distance to their nearest
        dopant (same bins as the reduced-vacancy distances). Dopants are fixed under the
        symmetry operations, so the block is invariant under `site_perms`
    """

    def __init__(self, cat_pos, cell, vac_pos, NN, NNN, red_per_vac, bin_scale=None,
                 layer_gap=None, site_perms=None, periodic=True, layer_labels=None,
                 dopant_pos=None):
        self.N, self.V = len(cat_pos), len(vac_pos)
        self.NN, self.NNN, self.red_per_vac = NN, NNN, red_per_vac
        self.Dcv = xy_distances(cell, vac_pos, cat_pos, periodic)     # V x N
        self.Dcc = xy_distances(cell, cat_pos, cat_pos, periodic)     # N x N
        self.d_cc = float(np.median(np.sort(self.Dcc, axis=1)[:, 1]))
        self.scale = bin_scale if bin_scale else self.d_cc / REF_DCC
        self.gap = layer_gap if layer_gap else 0.4 * self.d_cc
        self.cv_edges, self.cc_edges = CV_EDGES * self.scale, CC_EDGES * self.scale
        self.site_perms = site_perms
        self.use_sym = site_perms is not None and len(site_perms) > 1

        if layer_labels is not None:
            self.gap = None
            _, layer = np.unique(np.asarray(layer_labels), return_inverse=True)
            self.layer, self.nl = layer, int(layer.max()) + 1
        else:
            z = cat_pos[:, 2]
            order = np.argsort(z)
            layer = np.zeros(self.N, int)
            L = 0
            for i in range(1, self.N):
                if z[order[i]] - z[order[i - 1]] > self.gap:
                    L += 1
                layer[order[i]] = L
            self.layer, self.nl = layer, L + 1
        self.block_sizes = [self.nl, 2 * self.V, len(self.cv_edges) + 1, len(self.cc_edges), 2]
        self.Mdop = None
        if dopant_pos is not None and len(dopant_pos):
            self.d_dop = xy_distances(cell, cat_pos, dopant_pos, periodic).min(1)     # N
            nb = len(self.cv_edges) + 1
            self.Mdop = (np.digitize(self.d_dop, self.cv_edges)[:, None]
                         == np.arange(nb)[None, :]).astype(np.float32)               # N x nb
            self.block_sizes.append(nb)

    def _describe(self, Sx):
        N, Dcc, Dcv, NN, NNN = self.N, self.Dcc, self.Dcv, self.NN, self.NNN
        n = len(Sx)
        oh = np.zeros((n, N), np.float32)
        np.put_along_axis(oh, Sx, 1.0, axis=1)
        lay = np.stack([oh[:, self.layer == l].sum(1) for l in range(self.nl)], 1)
        pv = np.concatenate([oh @ NN.T.astype(np.float32), oh @ NNN.T.astype(np.float32)], 1)
        cvb = np.digitize(Dcv, self.cv_edges)
        Fcv = np.stack([(cvb == b).sum(0) for b in range(len(self.cv_edges) + 1)], 1).astype(np.float32)
        hv = oh @ Fcv
        ccb = np.digitize(Dcc, self.cc_edges)
        hc = np.zeros((n, len(self.cc_edges) + 1), np.float32)
        for b in range(1, len(self.cc_edges) + 1):
            M = ((ccb == b) & (Dcc > 0)).astype(np.float32)
            hc[:, b] = 0.5 * ((oh @ M) * oh).sum(1)
        hc = hc[:, 1:]
        invD = np.where(Dcc > 0, 1.0 / np.where(Dcc > 0, Dcc, 1), 0).astype(np.float32)
        e_ee = 0.5 * ((oh @ invD) * oh).sum(1)
        e_ev = oh @ (1.0 / Dcv).sum(0).astype(np.float32)
        coul = e_ee - self.red_per_vac * e_ev   # reduced (-1) repel, vacancy (+red_per_vac) attracts
        blocks = [lay, pv, hv, hc, np.stack([coul, hc[:, 0]], 1)]
        if self.Mdop is not None:
            blocks.append(oh @ self.Mdop)
        return blocks, coul

    def __call__(self, Sx):
        """Descriptor matrix (n, n_features) and Coulomb proxy (n,) of the sets Sx."""
        out, coul = [], []
        for i in range(0, len(Sx), 20000):
            blk = Sx[i:i + 20000]
            if self.use_sym:
                blk = canonical_sets(blk, self.site_perms)
            b, c = self._describe(blk)
            out.append(np.concatenate(b, 1))
            coul.append(c)
        return np.concatenate(out), np.concatenate(coul)

    def block_weights(self):
        """Per-feature weight 1/sqrt(block size), so that every block weighs the same."""
        return np.concatenate([np.full(b, 1.0 / math.sqrt(b)) for b in self.block_sizes])
