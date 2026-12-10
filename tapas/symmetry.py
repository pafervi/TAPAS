"""Space-group symmetry: build atom-index permutations from spglib
operations, canonical labels for exact deduplication, and a distance /
depth fingerprint fallback for the no-spglib case."""

import numpy as np
from ase.geometry import get_distances

try:
    import spglib
    HAVE_SPGLIB = True
except ImportError:
    HAVE_SPGLIB = False


def spglib_version():
    """spglib version string for the provenance headers, or "NO" if missing."""
    return spglib.__version__ if HAVE_SPGLIB else "NO"


def point_group_permutations(atoms, tol, max_ops=480):
    """Atom-index permutations induced by the point group of an isolated particle.

    spglib sees the particle as a crystal in its box, so it only finds the
    operations compatible with the box axes and misses the rest (a particle whose
    symmetry axes are not along a, b, c would look nearly asymmetric). Here the
    group is searched in the particle's own frame, with no reference to the cell:
    positions are taken relative to the centre of mass (fixed by every operation
    that preserves the species); two reference atoms A, B (far from the centre, not
    collinear with it) fix an orthogonal operation once their images A', B' are
    chosen among the atoms of the same species with the same distance to the
    centre and to each other, and the operation is kept if it maps every atom onto
    an atom of the same species within `tol` (A). Proper and improper operations
    are both tried. The set is closed under composition, so it is a group.

    Returns a list of permutation arrays (identity included), the same form as
    `symmetry_permutations`.
    """
    pos = atoms.positions - atoms.get_center_of_mass()
    num = atoms.get_atomic_numbers()
    n = len(atoms)
    r = np.linalg.norm(pos, axis=1)
    ident = np.arange(n)
    if n < 3 or r.max() < 1e-6:
        return [ident]
    ia = int(r.argmax())
    cross = np.linalg.norm(np.cross(pos[ia], pos), axis=1)
    ib = int(cross.argmax())
    if cross[ib] < 1e-3:                      # all atoms on one line through the centre
        return [ident]
    A, B = pos[ia], pos[ib]
    F = np.column_stack([A, B, np.cross(A, B)])
    Finv = np.linalg.inv(F)
    dab = np.linalg.norm(A - B)
    tc = 2.0 * tol + 1e-6                     # prefilter tolerance on distances
    cand_a = np.flatnonzero((num == num[ia]) & (np.abs(r - r[ia]) < tc))
    cand_b = np.flatnonzero((num == num[ib]) & (np.abs(r - r[ib]) < tc))
    found = {tuple(ident)}
    for ja in cand_a:
        for jb in cand_b:
            if ja == jb or abs(np.linalg.norm(pos[ja] - pos[jb]) - dab) > tc:
                continue
            nrm = np.cross(pos[ja], pos[jb])
            for sgn in (1.0, -1.0):
                R = np.column_stack([pos[ja], pos[jb], sgn * nrm]) @ Finv
                U, _, Vt = np.linalg.svd(R)                    # nearest orthogonal matrix
                R = U @ Vt
                new = pos @ R.T
                d = np.linalg.norm(new[:, None, :] - pos[None, :, :], axis=2)
                d[num[:, None] != num[None, :]] = np.inf
                perm = d.argmin(axis=1)
                if d[ident, perm].max() <= tol and len(np.unique(perm)) == n:
                    found.add(tuple(int(x) for x in perm))
    # close under composition (a tolerance can leave the set not quite a group)
    group = {k: np.array(k) for k in found}
    frontier = list(group.values())
    while frontier and len(group) <= max_ops:
        nxt = []
        for p in frontier:
            for q in list(group.values()):
                for c in (p[q], q[p]):
                    k = tuple(int(x) for x in c)
                    if k not in group:
                        group[k] = c
                        nxt.append(c)
        frontier = nxt
    if len(group) > max_ops:
        return [ident]
    return sorted(group.values(), key=lambda p: tuple(p))


def symmetry_permutations(atoms, symprec):
    """Build the index permutations induced by the pristine slab's symmetry
    operations (for an isolated particle, by its point group, see
    `point_group_permutations`).

    Each spglib symmetry operation (rotation R, translation t) is applied to
    the fractional coordinates and matched back to the original atoms
    (minimum image) to produce a permutation of atom indices. The set of
    permutations includes lateral supercell translations and, if the slab is
    mirror-symmetric, the top <-> bottom flip. These permutations are the
    group used to deduplicate configurations exactly.

    Returns a list of integer permutation arrays, or None if spglib is
    missing or finds nothing usable (caller then falls back to a distance
    fingerprint).
    """
    if not np.asarray(atoms.pbc).any():          # isolated particle: point group, no spglib needed
        return point_group_permutations(atoms, symprec)
    if not HAVE_SPGLIB:
        return None
    numbers = atoms.get_atomic_numbers()
    frac = atoms.get_scaled_positions(wrap=True)
    cell = (atoms.cell.array, frac, numbers)
    sym = spglib.get_symmetry(cell, symprec=symprec)
    if sym is None:
        return None
    perms = []
    L = atoms.cell.array
    n = len(atoms)
    tol = max(symprec * 10, 1e-3)
    chunk = max(1, 2_000_000 // max(n, 1))     # rows per block, bounds the n x n x 3 temporary
    for R, t in zip(sym["rotations"], sym["translations"]):
        new = (frac @ R.T + t) % 1.0
        # Match each transformed position to an original atom (minimum image).
        perm = np.empty(n, dtype=int)
        dmin = np.empty(n)
        for i0 in range(0, n, chunk):
            delta = frac[None, :, :] - new[i0:i0 + chunk, None, :]
            delta -= np.round(delta)
            dcart = np.linalg.norm(delta @ L, axis=2)          # (block, n)
            j = dcart.argmin(axis=1)
            perm[i0:i0 + chunk] = j
            dmin[i0:i0 + chunk] = dcart[np.arange(len(j)), j]
        # reject if no atom matches closely or species differ; keep only true bijections
        if (dmin <= tol).all() and (numbers[perm] == numbers).all() and len(np.unique(perm)) == n:
            perms.append(perm)
    return perms if perms else None


def canonical_label(vac, red, perms):
    """Canonical key of a configuration: the lex-min over all symmetry
    operations of (sorted vacancy indices, sorted reduced-cation indices).

    Two configurations related by any host symmetry operation map to the
    same canonical label, so hashing this label deduplicates them exactly.

    `perms` is the list returned by `symmetry_permutations` or the same as an
    (n_ops, n_atoms) integer array; passing the array avoids a conversion on
    every call.
    """
    P = perms if isinstance(perms, np.ndarray) else np.asarray(perms)
    nv = len(vac)
    M = np.concatenate([np.sort(P[:, list(vac)], axis=1),
                        np.sort(P[:, list(red)], axis=1)], axis=1)
    best = M[np.lexsort(M.T[::-1])[0]]
    return (tuple(int(x) for x in best[:nv]), tuple(int(x) for x in best[nv:]))


def fingerprint_fallback(atoms, vac_sites, red_sites, ndec=2):
    """Distance + depth fingerprint, used ONLY when spglib is unavailable
    or found no usable operations.

    Builds a rounded, sorted tuple of intra/inter-group distances
    (vac-vac, vac-red, red-red) plus the (min, max) depth of each site
    from the two surfaces (for an isolated particle, the distance from its
    centroid). This is an approximate invariant; exact spglib deduplication is
    strongly preferred.
    """
    pos, cell, pbc = atoms.positions, atoms.cell, atoms.pbc
    finite = not np.asarray(pbc).any()
    z_top, z_bot = pos[:, 2].max(), pos[:, 2].min()
    radius = np.linalg.norm(pos - pos.mean(axis=0), axis=1)
    groups = []
    for A, B in [(vac_sites, vac_sites), (vac_sites, red_sites), (red_sites, red_sites)]:
        if not A or not B:
            groups.append(())
            continue
        _, D = get_distances(pos[list(A)], pos[list(B)], cell=cell, pbc=pbc)
        vals = (
            sorted(round(float(x), ndec) for x in np.unique(np.triu(D, 1)) if x > 1e-6)
            if A is B
            else sorted(round(float(x), ndec) for x in D.flatten())
        )
        groups.append(tuple(vals))
    for sites in (vac_sites, red_sites):
        if finite:
            depths = sorted((round(float(radius[s]), ndec),) * 2 for s in sites)
        else:
            depths = sorted(
                (round(min(z_top - pos[s, 2], pos[s, 2] - z_bot), ndec),
                 round(max(z_top - pos[s, 2], pos[s, 2] - z_bot), ndec)) for s in sites
            )
        groups.append(tuple(depths))
    return tuple(groups)


def stabiliser_site_perms(perms, vac, cat_atoms):
    """Permutations of the host-cation sites (local indices) induced by the
    symmetry operations of the pristine slab that map the vacancy set onto
    itself.

    perms : atom-index permutations of the whole slab (symmetry_permutations)
    vac : atom indices of the vacancies
    cat_atoms : atom index of every host cation (local index -> atom index)
    """
    vset = sorted(int(v) for v in vac)
    col = {int(c): j for j, c in enumerate(cat_atoms)}
    out = []
    for p in perms or []:
        if sorted(int(p[v]) for v in vset) != vset:
            continue
        cp = np.array([col.get(int(p[c]), -1) for c in cat_atoms])
        if (cp >= 0).all():
            out.append(cp)
    return np.unique(np.array(out), axis=0) if out else np.empty((0, len(cat_atoms)), int)


def canonical_sets(S, site_perms):
    """Lex-min image of every sorted set in S under the site permutations."""
    best = S
    rows = np.arange(len(S))
    for cp in site_perms:
        cand = np.sort(cp[S], axis=1)
        diff = cand != best
        first = diff.argmax(1)
        less = diff.any(1) & (cand[rows, first] < best[rows, first])
        best = np.where(less[:, None], cand, best)
    return best
