"""Slab and nanoparticle geometry: vacuum detection, centering, anion layer
(slab) or depth (nanoparticle) tagging, radii auto-calibration, coordination
checks and NN/NNN shell lookups."""

import numpy as np
from ase.geometry import get_distances

from .common import die, warn


def is_finite(atoms):
    """True for an isolated particle (no periodic direction, see
    `validate_and_center(..., nanoparticle=True)`), False for a periodic slab."""
    return not np.asarray(atoms.pbc).any()


def _center_particle(atoms, min_gap=6.0):
    """Centre an isolated particle in its box and make the structure non-periodic.

    For every cell axis the largest empty gap (cyclic, along the perpendicular
    height of the cell) is located and its centre is moved to the cell edge, so
    a particle that wraps across the boundary is made contiguous and sits in the
    middle of the box. The particle must be isolated: every axis needs a gap of
    at least `min_gap` A. The returned atoms have pbc = False, so every later
    distance is a plain Euclidean distance (a minimum image would be wrong for
    a particle larger than half the box).

    Returns (atoms, smallest gap over the three axes in A).
    """
    cell = atoms.cell.array
    vol = abs(np.linalg.det(cell))
    frac = atoms.cell.scaled_positions(atoms.positions) % 1.0
    new = frac.copy()
    gaps_A = []
    for ax in range(3):
        j, k = [i for i in range(3) if i != ax]
        height = vol / np.linalg.norm(np.cross(cell[j], cell[k]))
        f = np.sort(frac[:, ax])
        gaps = np.diff(np.append(f, f[0] + 1.0))
        imax = int(gaps.argmax())
        gaps_A.append(float(gaps[imax] * height))
        new[:, ax] = (frac[:, ax] - (f[imax] + gaps[imax] / 2.0)) % 1.0
    if min(gaps_A) < min_gap:
        die("The structure is not an isolated particle: largest empty gap along a, b, c = "
            + ", ".join(f"{g:.2f}" for g in gaps_A)
            + f" A (< {min_gap:g} A). --nanoparticle needs vacuum around the particle in all "
              "three directions; use the slab mode (without --nanoparticle) for periodic slabs.")
    atoms = atoms.copy()
    atoms.positions = new @ cell
    atoms.pbc = False
    return atoms, min(gaps_A)


def _check_bulk(atoms, min_vacuum=6.0):
    """Return a periodic copy of a bulk crystal and (vacuum = 0.0).

    Warns when the cell has an empty gap of at least `min_vacuum` A along an axis (the
    structure then looks like a slab or a particle) and when the cell is so small that
    the host-anion shells would see the same atom through several periodic images."""
    atoms = atoms.copy()
    atoms.pbc = True
    cell = atoms.cell.array
    vol = abs(np.linalg.det(cell))
    frac = atoms.cell.scaled_positions(atoms.positions) % 1.0
    for ax in range(3):
        j, k = [i for i in range(3) if i != ax]
        height = vol / np.linalg.norm(np.cross(cell[j], cell[k]))
        f = np.sort(frac[:, ax])
        gap = float(np.diff(np.append(f, f[0] + 1.0)).max() * height)
        if gap >= min_vacuum:
            warn(f"--bulk: empty gap of {gap:.1f} A along axis {'abc'[ax]}; the structure looks "
                 "like a slab or a particle, not a bulk crystal")
    return atoms, 0.0


def cell_heights(atoms):
    """Perpendicular height of the cell along each axis (A)."""
    cell = atoms.cell.array
    vol = abs(np.linalg.det(cell))
    return [vol / np.linalg.norm(np.cross(cell[(i + 1) % 3], cell[(i + 2) % 3])) for i in range(3)]


def validate_and_center(atoms, host, proxy, anion, strict=True, nanoparticle=False, dopants=(),
                        bulk=False):
    """Validate the structure contains the expected species and re-center it so
    the vacuum gap lies at the cell boundary along z (slab) or around the
    particle in the three directions (nanoparticle).

    Re-centering matters because layer detection and the top/bottom mirror
    rely on the slab being contiguous in z; a slab that wraps across the
    periodic boundary would be split into spurious layers.

    Parameters
    ----------
    atoms : ase.Atoms
    host, proxy, anion : str
        Chemical symbols for the host cation, proxy species and anion.
    strict : bool
        If True, abort when host or anion are missing. If False, tolerate
        either absence (used by the refinement path when the input POSCAR
        is pristine and we only need it to anchor the symmetry group and
        atomic positions).
    nanoparticle : bool
        The structure is an isolated particle in a box (vacuum in all three
        directions), not a slab. It is centred in the box and returned with
        pbc = False (see `_center_particle`).
    dopants : sequence of str
        Non-reducible substituent cations present in the structure (e.g. Zr in
        Zr-doped CeO2). They are accepted without warning; they are never vacancy
        neighbours to be reduced, but they take part in the radii calibration and in
        the coordination check (see `cation_indices`).
    bulk : bool
        The structure is a fully periodic crystal (no vacuum). It is returned unchanged
        (periodic in the three directions); `vacuum` is 0.0.

    Returns
    -------
    atoms : ase.Atoms
        Re-centered copy of the input (the original is not modified).
    vacuum : float
        Detected vacuum thickness in Angstrom (smallest gap over the three
        axes for a nanoparticle).
    """
    syms = set(atoms.get_chemical_symbols())
    if strict:
        if host not in syms or anion not in syms:
            die(f"The POSCAR must contain {host} and {anion}; it contains {sorted(syms)}")
    extra = syms - {host, anion, proxy, *dopants}
    if extra:
        warn(f"unexpected species in the structure: {sorted(extra)} (ignored)")
    for d in dopants:
        if d in (host, proxy, anion):
            die(f"--dopant {d} is the host, proxy or anion species")
        if strict and d not in syms:
            warn(f"--dopant {d} is not present in the structure")

    if nanoparticle and bulk:
        die("--nanoparticle and --bulk exclude each other")
    if nanoparticle:
        return _center_particle(atoms)
    if bulk:
        return _check_bulk(atoms)

    c = atoms.cell[2, 2]
    if (abs(atoms.cell[2, 0]) > 1e-3 or abs(atoms.cell[2, 1]) > 1e-3
            or abs(atoms.cell[0, 2]) > 1e-3 or abs(atoms.cell[1, 2]) > 1e-3):
        warn("the c axis is not orthogonal to the ab plane; assuming surface normal is ~z")

    # Largest cyclic gap in z = vacuum region.
    z = np.sort(atoms.positions[:, 2] % c)
    gaps = np.diff(np.append(z, z[0] + c))
    imax = int(gaps.argmax())
    vacuum = float(gaps[imax])
    if vacuum < 6.0:
        die(f"No clear vacuum gap detected along z (largest gap {vacuum:.2f} A < 6 A).")

    # Shift so the centre of the vacuum lands on the cell edge.
    gap_start = z[imax]
    shift = -(gap_start + vacuum / 2.0)
    atoms = atoms.copy()
    atoms.positions[:, 2] = (atoms.positions[:, 2] + shift) % c
    return atoms, vacuum


def classify_anion_layers(atoms, anion, layer_tol=None):
    """Group anion atoms into atomic layers along z.

    If `layer_tol` is None the threshold is chosen adaptively: anion atoms are
    sorted by z, consecutive separations are computed, and the threshold is
    placed at the largest jump in the sorted list of separations (i.e. the
    natural divide between "same plane" and "different plane" spacings). This
    avoids a brittle fixed tolerance.

    Layer tags encode position relative to BOTH surfaces:
      - outermost layers      -> surf_top / surf_bottom
      - second-outermost       -> subsurf_top / subsurf_bottom
      - everything in between  -> inner_{layer_index}

    Returns
    -------
    info : dict[int, tuple[int, str]]
        Maps each anion atom index to (layer_index, tag).
    layers : list[list[int]]
        List of layers, each a list of anion atom indices, ordered by
        increasing z.
    """
    o_idx = np.array([a.index for a in atoms if a.symbol == anion])
    zs = atoms.positions[o_idx, 2]
    order = np.argsort(zs)
    zs_sorted = zs[order]
    dz = np.diff(zs_sorted)

    if layer_tol is None:
        nz = np.sort(dz)
        if len(nz) == 0:
            die("Only one anion position found.")
        jumps = np.diff(nz)
        if nz[-1] < 0.15:
            die("All z separations between anion atoms are < 0.15 A.")
        k = int(jumps.argmax())
        layer_tol = float((nz[k] + nz[k + 1]) / 2.0)
        layer_tol = max(layer_tol, 0.15)  # floor to avoid splitting a buckled plane
    splits = np.where(dz > layer_tol)[0]

    layers, start = [], 0
    for s in splits:
        layers.append(o_idx[order[start:s + 1]].tolist())
        start = s + 1
    layers.append(o_idx[order[start:]].tolist())

    n = len(layers)
    info = {}
    for li, lay in enumerate(layers):
        if li == n - 1:
            tag = "surf_top"
        elif li == n - 2 and n >= 4:
            tag = "subsurf_top"
        elif li == 0:
            tag = "surf_bottom"
        elif li == 1 and n >= 4:
            tag = "subsurf_bottom"
        else:
            tag = f"inner_{li}"
        for idx in lay:
            info[idx] = (li, tag)

    return info, layers


def classify_anion_bulk(atoms, anion):
    """Same output as `classify_anion_layers` for a bulk crystal: no surfaces, so every
    anion site is in one group tagged "bulk"."""
    idx = [a.index for a in atoms if a.symbol == anion]
    return {i: (0, "bulk") for i in idx}, [idx]


def _anion_depth(atoms, host, anion, r_nn, dopants=()):
    """Cation-anion bond matrix and the depth of every anion of an isolated particle.

    An anion is bonded to the cations (host and dopants) closer than `r_nn`. Anions
    with fewer cation neighbours than the bulk value (the largest coordination found)
    are on the surface, depth 0. Depth d + 1 are the anions that share a cation
    with an anion of depth d and are not yet classified, so the depth counts
    the cation hops to the nearest surface anion.

    Returns (anion indices, cation indices, bool bond matrix (anions x cations), depth array).
    """
    an, ce = host_indices(atoms, anion), cation_indices(atoms, host, dopants)
    _, D = get_distances(atoms.positions[an], atoms.positions[ce], cell=atoms.cell, pbc=atoms.pbc)
    B = D < r_nn
    cn = B.sum(1)
    if (cn == 0).any():
        die(f"{int((cn == 0).sum())} {anion} atom(s) have no cation neighbour within r_nn = "
            f"{r_nn} A; check --r-nn.")
    bulk = int(cn.max())
    depth = np.full(len(an), -1)
    depth[cn < bulk] = 0
    if not (depth == 0).any():
        die(f"Every {anion} atom has {bulk} cation neighbours within r_nn = {r_nn} A: no "
            "surface anion found, so the structure does not look like a finite particle "
            "(check --r-nn).")
    adj = (B.astype(np.int32) @ B.T.astype(np.int32)) > 0           # share a host cation
    d = 0
    while True:
        new = adj[depth == d].any(axis=0) & (depth < 0)
        if not new.any():
            break
        depth[new] = d + 1
        d += 1
    depth[depth < 0] = depth.max() + 1                             # disconnected pieces, if any
    return an, ce, B, depth


def classify_anion_depth(atoms, host, anion, r_nn, dopants=()):
    """Tag the anion sites of an isolated particle by their depth below the surface.

    Same output as `classify_anion_layers`, so the `--vac-layers` groups work the
    same way, but the tag follows the host-anion coordination instead of the z
    layers: `surf` (fewer host neighbours than in the bulk), `subsurf` (fully
    coordinated and bonded to a host cation that also binds a surface anion),
    `inner_{d}` (d host-cation hops from the surface, d >= 2). Dopant cations count
    as cations here, so replacing a host atom by a dopant does not change the classes.

    Returns
    -------
    info : dict[int, tuple[int, str]]
        Maps each anion atom index to (depth, tag).
    layers : list[list[int]]
        Anion atom indices of every depth, from the surface inwards.
    """
    an, _, _, depth = _anion_depth(atoms, host, anion, r_nn, dopants)
    info, layers = {}, [[] for _ in range(int(depth.max()) + 1)]
    for a, d in zip(an, depth):
        d = int(d)
        info[int(a)] = (d, "surf" if d == 0 else "subsurf" if d == 1 else f"inner_{d}")
        layers[d].append(int(a))
    return info, layers


def cation_depth_labels(atoms, host, anion, r_nn, dopants=()):
    """Depth of every host cation of an isolated particle (array in the order of
    `host_indices`): the smallest depth of the anions it is bonded to, so 0 are the
    cations that bind a surface anion. Used as the "layer" feature of the
    cluster-mode descriptor, where a slab uses the z layers. Dopants take part in the
    depth of the anions but are not returned."""
    _, ce, B, depth = _anion_depth(atoms, host, anion, r_nn, dopants)
    out = np.full(len(ce), int(depth.max()) + 1)
    for j in range(len(ce)):
        if B[:, j].any():
            out[j] = depth[B[:, j]].min()
    return out[np.asarray(atoms.get_chemical_symbols())[ce] == host]


def layer_tag_allowed(tag, keys):
    """True if the anion layer tag (surf_*, subsurf_*, inner_*) belongs to one of
    the --vac-layers groups in `keys`."""
    return tag == "bulk" or any(tag.startswith(k) for k in keys)


def suggest_radii(atoms, host, anion, dopants=()):
    """Suggest r_nn and r_nnn from the real cation-anion distance distribution.

    The first large gap after the first coordination shell defines r_nn;
    the next gap defines r_nnn. Returned values are only suggestions;
    explicit --r-nn/--r-nnn override them. Dopant cations count as cations here.
    """
    ce = cation_indices(atoms, host, dopants).tolist()
    o = [a.index for a in atoms if a.symbol == anion]
    _, D = get_distances(atoms.positions[o], atoms.positions[ce],
                         cell=atoms.cell, pbc=atoms.pbc)
    d = np.sort(D[D < 6.5])
    gaps = np.diff(d)
    cand = np.where((d[:-1] > 2.0) & (gaps > 0.3))[0]
    r_nn = float(d[cand[0]] + gaps[cand[0]] / 2.0) if len(cand) else 2.7
    cand2 = np.where((d[:-1] > r_nn + 1.0) & (gaps > 0.2))[0]
    r_nnn = float(d[cand2[0]] + gaps[cand2[0]] / 2.0) if len(cand2) else r_nn + 2.2
    return round(r_nn, 3), round(r_nnn, 3)


def coordination_check(atoms, allowed_o, r_nn, host, allowed_coord, force=False, dopants=()):
    """Sanity-check that each candidate anion has a cation coordination in the
    allowed set (e.g. {3, 4} for fluorite). Aborts on failure unless force.
    Dopant cations count as cations here.

    Returns
    -------
    coord : dict[int, int]
        anion index -> number of host cations within r_nn.
    """
    ce_idx = cation_indices(atoms, host, dopants)
    bad = []
    coord = {}
    for o in allowed_o:
        d = atoms.get_distances(o, ce_idx, mic=True)
        nnn = int((d < r_nn).sum())
        coord[o] = nnn
        if nnn not in allowed_coord:
            bad.append((o, nnn))
    if bad:
        msg = (f"{len(bad)} anion site(s) have an anomalous host coordination "
               f"(expected {sorted(allowed_coord)}).")
        if force:
            warn(msg + " Continuing anyway.")
        else:
            r1, r2 = suggest_radii(atoms, host, atoms[allowed_o[0]].symbol, dopants)
            die(msg + f"\nSuggested: --r-nn {r1} --r-nnn {r2}.")
    return coord


def host_indices(atoms, host):
    """Indices of all host-cation atoms (int array, ascending)."""
    return np.flatnonzero(np.asarray(atoms.get_chemical_symbols()) == host)


def cation_indices(atoms, host, dopants=()):
    """Indices of all cations, host and dopants (int array, ascending)."""
    syms = np.asarray(atoms.get_chemical_symbols())
    return np.flatnonzero(np.isin(syms, [host, *dopants]))


def shells_for_vacancy(atoms, o_index, r_nn, r_nnn, host):
    """Return (nn, nnn) host-atom indices for the anion site at `o_index`,
    using minimum-image distances. Host atoms beyond r_nnn are excluded by
    construction (never reduced-cation candidates). Dopant cations are never
    returned: they are not reducible, so they are not candidate polaron sites."""
    ce_idx = host_indices(atoms, host)
    d = atoms.get_distances(o_index, ce_idx, mic=True)
    nn = ce_idx[d < r_nn].tolist()
    nnn = ce_idx[(d >= r_nn) & (d < r_nnn)].tolist()
    return nn, nnn


def xy_distances(cell, p, q, periodic=True):
    """Distance matrix (len(p) x len(q)), minimum image in x and y only (slab with
    the surface normal along z), plain distances with `periodic=False` (isolated particle),
    or minimum image in the three directions with `periodic="bulk"` (bulk crystal)."""
    if periodic == "bulk":
        pbc = True
    else:
        pbc = [True, True, False] if periodic else False
    return get_distances(p, q, cell=cell, pbc=pbc)[1]
